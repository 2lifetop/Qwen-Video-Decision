"""LoRA SFT for Qwen2.5-VL-3B on the synthetic video-decision dataset.

Usage:
    python -m qwen_video_decision.train --train-config configs/train.yaml --data-config configs/data.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from .vlm import MODEL_INPUT_KEYS, encode_conversation


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_messages(sample: dict[str, Any], root: Path, fps: float, max_frames: int) -> list[dict[str, Any]]:
    video_path = str((root / sample["video"]).resolve())
    video_content: dict[str, Any] = {"type": "video", "video": video_path, "fps": fps}
    if max_frames and max_frames > 0:
        video_content["max_frames"] = max_frames
    user_content: list[dict[str, Any]] = [
        video_content,
        {"type": "text", "text": sample["instruction"]},
    ]
    return [{"role": "user", "content": user_content}]


class VideoDecisionDataset(Dataset):
    def __init__(self, rows, root, processor, system_prompt, fps, max_frames):
        self.rows = rows
        self.root = root
        self.processor = processor
        self.system_prompt = system_prompt
        self.fps = fps
        self.max_frames = max_frames

    def __len__(self):
        return len(self.rows)

    def _encode(self, messages, assistant_text: str | None):
        full = [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]}] + messages
        if assistant_text is not None:
            full = full + [{"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}]
        return encode_conversation(
            self.processor, full, add_generation_prompt=(assistant_text is None)
        )

    def __getitem__(self, idx):
        sample = self.rows[idx]
        answer_text = json.dumps(sample["answer"], ensure_ascii=False)
        messages = build_messages(sample, self.root, self.fps, self.max_frames)
        full_inputs = self._encode(messages, answer_text)
        prompt_inputs = self._encode(messages, None)

        prompt_ids = prompt_inputs["input_ids"][0]
        full_ids = full_inputs["input_ids"][0]
        labels = full_ids.clone()
        labels[: len(prompt_ids)] = -100

        item = {
            "input_ids": full_ids,
            "attention_mask": full_inputs["attention_mask"][0],
            "labels": labels,
        }
        for key in MODEL_INPUT_KEYS:
            if key in full_inputs and full_inputs[key] is not None:
                value = full_inputs[key]
                # mm_token_type_ids is (batch, seq); other keys are
                # flattened across the batch (pixel_values) or per-video (grid/ts).
                if key == "mm_token_type_ids":
                    value = value[0]
                item[key] = value
        return item


def collate_fn(batch: list[dict[str, Any]], pad_token_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    out: dict[str, list[torch.Tensor]] = {
        "input_ids": [], "attention_mask": [], "labels": [],
        "pixel_values": [], "image_grid_thw": [], "pixel_values_videos": [],
        "video_grid_thw": [], "second_per_grid_ts": [], "mm_token_type_ids": [],
    }
    for x in batch:
        pad = max_len - len(x["input_ids"])
        out["input_ids"].append(torch.nn.functional.pad(x["input_ids"], (pad, 0), value=pad_token_id))
        out["attention_mask"].append(torch.nn.functional.pad(x["attention_mask"], (pad, 0), value=0))
        out["labels"].append(torch.nn.functional.pad(x["labels"], (pad, 0), value=-100))
        for key in MODEL_INPUT_KEYS:
            if key in x:
                out[key].append(x[key])
    res = {
        "input_ids": torch.stack(out["input_ids"]),
        "attention_mask": torch.stack(out["attention_mask"]),
        "labels": torch.stack(out["labels"]),
    }
    # pixel_values (image + video patches) are concatenated along dim 0
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if out[key]:
            res[key] = torch.cat(out[key], dim=0)
    # second_per_grid_ts: one scalar per video -> flatten to 1-D
    if out["second_per_grid_ts"]:
        res["second_per_grid_ts"] = torch.cat(
            [t.reshape(-1) for t in out["second_per_grid_ts"]], dim=0
        ).float()
    # mm_token_type_ids has the same (batch, seq) shape as input_ids
    if out["mm_token_type_ids"]:
        res["mm_token_type_ids"] = torch.stack(
            [torch.nn.functional.pad(t, (pad, 0), value=0) for t, pad in
             zip(out["mm_token_type_ids"], [max_len - len(x["input_ids"]) for x in batch])]
        )
    return res


def move_to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, n = 0.0, 0
    for batch in loader:
        batch = move_to_device(batch, device)
        outputs = model(**batch)
        total_loss += float(outputs.loss.detach().cpu())
        n += 1
    model.train()
    return total_loss / max(1, n)


def train(train_config: str, data_config: str, root: str | None = None) -> None:
    root_path = Path(root) if root else Path(__file__).resolve().parents[2]
    tcfg = yaml.safe_load(Path(train_config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(data_config).read_text(encoding="utf-8"))
    mcfg, lcfg, tr = tcfg["model"], tcfg["lora"], tcfg["train"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}")

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(
        mcfg["base"], min_pixels=int(mcfg["min_pixels"]), max_pixels=int(mcfg["max_pixels"])
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        mcfg["base"],
        dtype=dtype,
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
        # transformers 5.x otherwise auto-loads hub kernels (liger/triton),
        # which fail on this Windows env where triton is unavailable.
        use_kernels=False,
    )
    if mcfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            raise RuntimeError("model lacks enable_input_require_grads(); cannot combine gradient checkpointing with LoRA")
    model.config.use_cache = False

    # Restrict LoRA to the language model's attention/MLP projections. A plain
    # list of names would also match the vision tower's MLP (gate/up/down),
    # and exclude_modules=["visual"] did not filter it in PEFT 0.22.
    tm = lcfg["target_modules"]
    if isinstance(tm, str):
        target_modules: Any = tm
    else:
        names = "|".join(re.escape(str(x)) for x in tm)
        target_modules = rf".*language_model\..*({names})$"
    lora_config = LoraConfig(
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["alpha"]),
        lora_dropout=float(lcfg["dropout"]),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.to(device)

    system_prompt = (root_path / "prompts" / "decision_system.txt").read_text(encoding="utf-8").strip()
    split_dir = root_path / dcfg["paths"]["splits"]
    train_rows = load_jsonl(split_dir / "train.jsonl")
    val_rows = load_jsonl(split_dir / "val.jsonl")
    fps = float(mcfg.get("fps", 1.0))
    max_frames = int(mcfg.get("max_video_frames", 16))

    train_ds = VideoDecisionDataset(train_rows, root_path, processor, system_prompt, fps, max_frames)
    val_ds = VideoDecisionDataset(val_rows, root_path, processor, system_prompt, fps, max_frames)
    pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0

    g = torch.Generator()
    g.manual_seed(int(tr.get("seed", 42)))
    train_loader = DataLoader(
        train_ds, batch_size=int(tr["per_device_train_batch_size"]), shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id), num_workers=0, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(tr.get("per_device_eval_batch_size", 1)), shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id), num_workers=0,
    )

    epochs = int(tr["num_train_epochs"])
    grad_accum = int(tr["gradient_accumulation_steps"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * float(tr.get("warmup_ratio", 0.03)))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tr["learning_rate"]), weight_decay=float(tr.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, total_steps))
    out_dir = root_path / tr["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "train_log.jsonl"
    step, micro = 0, 0
    accum_loss = 0.0
    pending = 0
    optimizer.zero_grad()
    model.train()
    t0 = time.time()

    def _optimizer_step(epoch_idx: int) -> None:
        nonlocal step, accum_loss, pending
        if pending == 0:
            return
        # Every micro-batch was scaled by 1/grad_accum. If this window has
        # fewer than grad_accum micro-batches (tail/epoch end), rescale so the
        # step is still the mean over the micro-batches actually accumulated.
        if pending < grad_accum:
            scale = grad_accum / pending
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("max_grad_norm", 1.0)))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        if step % int(tr.get("logging_steps", 5)) == 0:
            rec = {
                "step": step,
                "epoch": epoch_idx,
                "loss": round(accum_loss / pending, 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(rec)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        if step % int(tr.get("eval_steps", 40)) == 0:
            val_loss = evaluate(model, val_loader, device)
            rec = {"step": step, "val_loss": round(val_loss, 4)}
            print(rec)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if tr.get("eval_strategy", "steps") != "no":
                ckpt = out_dir / f"checkpoint-{step}"
                model.save_pretrained(ckpt)
                processor.save_pretrained(ckpt)
        accum_loss = 0.0
        pending = 0

    for epoch in range(epochs):
        for batch in train_loader:
            batch = move_to_device(batch, device)
            outputs = model(**batch)
            raw_loss = outputs.loss
            (raw_loss / grad_accum).backward()
            accum_loss += float(raw_loss.detach().cpu())
            pending += 1
            micro += 1
            if pending == grad_accum:
                _optimizer_step(epoch)
        # flush any leftover micro-batches at the end of the epoch
        _optimizer_step(epoch)
        ckpt = out_dir / f"checkpoint-epoch{epoch + 1}"
        model.save_pretrained(ckpt)
        processor.save_pretrained(ckpt)
    final_dir = out_dir / "final"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print(f"done: {final_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT for Qwen2.5-VL-3B")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    train(args.train_config, args.data_config, args.root)


if __name__ == "__main__":
    main()
