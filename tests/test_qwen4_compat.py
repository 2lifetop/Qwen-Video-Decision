"""Qwen4 compatibility tests (no 35B weights required; pure logic + tiny fakes).

Covers the model-family detection, Qwen4 video-budget injection, input-key
contract, LoRA target regex, FP8 device-map decision, collate without
``second_per_grid_ts`` and the Colab override mapping.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qwen_video_decision import colab_sync as S  # noqa: E402
from qwen_video_decision import model_compat as MC  # noqa: E402
from qwen_video_decision import vlm as V  # noqa: E402
from qwen_video_decision.train import collate_fn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Qwen4VLProcessor:
    """Minimal stand-in for the remote-code Qwen4VLProcessor (class name matters)."""

    def __init__(self):
        self.tokenizer = SimpleNamespace(pad_token_id=248044, eos_token_id=248046)
        self.calls: list[dict] = []
        self.template_calls: list[dict] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.template_calls.append(
            {"messages": messages, "tokenize": tokenize, "add_generation_prompt": add_generation_prompt, **kwargs}
        )
        if tokenize:
            return [10, 11, 12, 13]
        return "rendered"

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        ids = kwargs.get("input_ids", [10, 11, 12, 13])
        if not isinstance(ids, list):
            ids = ids.tolist()
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "pixel_values_videos": torch.zeros(4, 8),
            "video_grid_thw": torch.tensor([[2, 2, 2]]),
            "mm_token_type_ids": torch.zeros(1, len(ids), dtype=torch.long),
        }


class FakeQwen25Processor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(pad_token_id=151643)


class ModelCompatTests(unittest.TestCase):
    def test_model_type_detection(self):
        orig = MC.load_config
        try:
            MC.load_config = lambda *a, **k: SimpleNamespace(model_type="qwen4_moe")
            self.assertTrue(MC.needs_remote_code("fake-qwen4"))
            self.assertTrue(MC.is_qwen4_family("fake-qwen4"))
            MC.load_config = lambda *a, **k: SimpleNamespace(model_type="qwen2_5_vl")
            self.assertFalse(MC.needs_remote_code("fake-qwen25"))
        finally:
            MC.load_config = orig

    def test_unknown_config_is_not_remote_code(self):
        orig = MC.load_config
        try:
            def boom(*a, **k):
                raise OSError("offline")

            MC.load_config = boom
            self.assertFalse(MC.needs_remote_code("missing/model"))
            self.assertEqual(MC.model_type_of("missing/model"), "")
        finally:
            MC.load_config = orig

    def test_processor_detection(self):
        self.assertTrue(MC.is_qwen4_processor(Qwen4VLProcessor()))
        self.assertFalse(MC.is_qwen4_processor(FakeQwen25Processor()))

    def test_lora_target_regex_matches_qwen4_layers_only(self):
        names = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
        rx = re.compile(MC.lora_target_pattern(names))
        self.assertRegex("model.language_model.layers.3.self_attn.q_proj", rx)
        self.assertRegex("model.language_model.layers.0.linear_attn.in_proj_qkv", rx)
        self.assertRegex("model.language_model.layers.0.linear_attn.out_proj", rx)
        self.assertRegex("model.language_model.layers.0.mlp.shared_expert.gate_proj", rx)
        # vision tower must never be wrapped
        self.assertNotRegex("model.visual.blocks.0.attn.q_proj", rx)
        # indexer.index_qk_proj must not be matched by k_proj (literal dot boundary)
        self.assertNotRegex("model.language_model.layers.3.self_attn.indexer.index_qk_proj", rx)

    def test_lora_target_pattern_string_passthrough(self):
        self.assertEqual(MC.lora_target_pattern(".*q_proj$"), ".*q_proj$")

    def test_fp8_device_map_decisions(self):
        orig = MC.load_config
        try:
            MC.load_config = lambda *a, **k: SimpleNamespace(
                model_type="qwen4_moe", quantization_config={"quant_method": "fp8"}
            )
            self.assertEqual(MC.checkpoint_quantization("fp8-ckpt"), "fp8")
            self.assertTrue(MC.needs_cuda_device_map("fp8-ckpt", None, "cuda"))
            self.assertTrue(MC.needs_cuda_device_map("bf16-ckpt", "fp8", "cuda"))
            self.assertFalse(MC.needs_cuda_device_map("fp8-ckpt", None, "cpu"))
            MC.load_config = lambda *a, **k: SimpleNamespace(model_type="qwen4_moe", quantization_config=None)
            self.assertFalse(MC.needs_cuda_device_map("bf16-ckpt", None, "cuda"))
            self.assertFalse(MC.needs_cuda_device_map("bf16-ckpt", "none", "cuda"))
        finally:
            MC.load_config = orig

    def test_quantization_config_rejects_bnb_for_moe(self):
        orig = MC.load_config
        try:
            MC.load_config = lambda *a, **k: SimpleNamespace(model_type="qwen4_moe", quantization_config=None)
            with self.assertRaises(ValueError):
                MC._quantization_config("4bit", "fake")
            with self.assertRaises(ValueError):
                MC._quantization_config("int8", "fake")
            with self.assertRaises(ValueError):
                MC._quantization_config("weird", "fake")
            self.assertIsNone(MC._quantization_config("bf16", "fake"))
        finally:
            MC.load_config = orig


class VideoBudgetTests(unittest.TestCase):
    def test_with_video_pixels_is_immutable_and_preserves_existing(self):
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "a.mp4", "min_pixels": 5},
                    {"type": "text", "text": "hi"},
                ],
            },
        ]
        out = V.with_video_pixels(msgs, 100, 200)
        self.assertEqual(msgs[1]["content"][0].get("min_pixels"), 5)
        self.assertEqual(out[1]["content"][0]["min_pixels"], 5)
        self.assertEqual(out[1]["content"][0]["max_pixels"], 200)
        self.assertEqual(out[0], msgs[0])
        # string content is passed through untouched
        plain = [{"role": "user", "content": "text only"}]
        self.assertIs(V.with_video_pixels(plain, 100, 200), plain)

    def test_without_budget_returns_same_object(self):
        msgs = [{"role": "user", "content": [{"type": "video", "video": "a.mp4"}]}]
        self.assertIs(V.with_video_pixels(msgs, None, None), msgs)


class Qwen4EncodeTests(unittest.TestCase):
    def test_model_input_keys_for(self):
        self.assertEqual(
            V.model_input_keys_for(Qwen4VLProcessor()),
            ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids"),
        )
        self.assertIn("second_per_grid_ts", V.model_input_keys_for(FakeQwen25Processor()))

    def test_unwrap_video_metadata_drops_key(self):
        inputs = {"input_ids": torch.zeros(1, 2), "video_metadata": [{"fps": 2.0}]}
        out = V.unwrap_video_metadata(inputs)
        self.assertNotIn("video_metadata", out)
        self.assertIn("input_ids", out)

    def test_encode_qwen4_uses_ids_and_reasoning_off(self):
        proc = Qwen4VLProcessor()
        orig = V.process_vision_info

        def fake_vision(messages, **kwargs):
            return None, [(torch.zeros(4, 3, 8, 8), {"fps": 2.0})], None

        V.process_vision_info = fake_vision
        try:
            msgs = [
                {"role": "user", "content": [{"type": "video", "video": "a.mp4", "fps": 2.0}, {"type": "text", "text": "hi"}]}
            ]
            out = V.encode_conversation(proc, msgs, add_generation_prompt=True, video_min_pixels=200704, video_max_pixels=401408)
        finally:
            V.process_vision_info = orig
        self.assertEqual(len(proc.template_calls), 1)
        tc = proc.template_calls[0]
        self.assertTrue(tc["tokenize"])
        self.assertEqual(tc["reasoning_effort"], "off")
        self.assertEqual(tc["messages"][0]["content"][0]["min_pixels"], 200704)
        self.assertEqual(tc["messages"][0]["content"][0]["max_pixels"], 401408)
        # original messages not mutated
        self.assertNotIn("min_pixels", msgs[0]["content"][0])
        self.assertEqual(len(proc.calls), 1)
        call = proc.calls[0]
        self.assertIn("input_ids", call)
        self.assertIn("video_metadata", call)
        self.assertIn("videos", call)
        self.assertTrue(call["do_sample_frames"] is False)
        self.assertEqual(sorted(out.keys()), sorted([
            "input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids"
        ]))


class CollateTests(unittest.TestCase):
    def _item(self, n, *, with_second=False):
        item = {
            "input_ids": torch.arange(n),
            "attention_mask": torch.ones(n, dtype=torch.long),
            "labels": torch.full((n,), -100, dtype=torch.long),
            "pixel_values_videos": torch.zeros(2, 8),
            "video_grid_thw": torch.tensor([[2, 2, 2]]),
            "mm_token_type_ids": torch.zeros(n, dtype=torch.long),
        }
        if with_second:
            item["second_per_grid_ts"] = torch.tensor([0.5])
        return item

    def test_qwen4_batch_has_no_second_per_grid_ts(self):
        batch = collate_fn([self._item(4), self._item(6)], pad_token_id=248044)
        self.assertNotIn("second_per_grid_ts", batch)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 6))
        self.assertEqual(tuple(batch["mm_token_type_ids"].shape), (2, 6))
        self.assertEqual(int(batch["labels"][0, 0]), -100)
        self.assertEqual(int(batch["input_ids"][0, 0]), 248044)
        self.assertEqual(tuple(batch["pixel_values_videos"].shape), (4, 8))

    def test_qwen25_batch_keeps_second_per_grid_ts(self):
        batch = collate_fn([self._item(4, with_second=True), self._item(6, with_second=True)], pad_token_id=0)
        self.assertIn("second_per_grid_ts", batch)
        self.assertEqual(tuple(batch["second_per_grid_ts"].shape), (2,))


class ConfigAndOverrideTests(unittest.TestCase):
    def test_train_qwen4_config_is_consistent(self):
        cfg = yaml.safe_load((ROOT / "configs" / "train_qwen4.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["model"]["base"], "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(cfg["model"]["quantization"], "fp8")
        self.assertEqual(cfg["model"]["attn_implementation"], "sdpa")
        targets = cfg["lora"]["target_modules"]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            self.assertIn(name, targets)
        self.assertNotIn("index_qk_proj", targets)
        self.assertEqual(cfg["train"]["output_dir"], "outputs/qwen4-35b-a3b-lora-v1")
        self.assertTrue(cfg["model"]["gradient_checkpointing"])

    def test_colab_overrides_support_model_switch(self):
        cfg = {
            "model": {"base": "Qwen/Qwen2.5-VL-3B-Instruct", "min_pixels": 1, "max_pixels": 2},
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj"]},
            "train": {"num_train_epochs": 3},
        }
        S.apply_overrides(cfg, {
            "model_base": "Qwen/Qwen4-35B-A3B-FP8",
            "quantization": "fp8",
            "lora_target_modules": ["q_proj", "in_proj_qkv"],
            "min_pixels": 100,
            "lora_r": 8,
        })
        self.assertEqual(cfg["model"]["base"], "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(cfg["model"]["quantization"], "fp8")
        self.assertEqual(cfg["model"]["min_pixels"], 100)
        self.assertEqual(cfg["lora"]["target_modules"], ["q_proj", "in_proj_qkv"])
        self.assertEqual(cfg["lora"]["r"], 8)

    def test_colab_train_config_unchanged_default(self):
        cfg = yaml.safe_load((ROOT / "configs" / "train_colab.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["model"]["base"], "Qwen/Qwen2.5-VL-3B-Instruct")


if __name__ == "__main__":
    unittest.main()
