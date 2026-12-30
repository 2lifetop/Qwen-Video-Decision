"""LoRA SFT for Qwen-VL video-decision models (Qwen2.5-VL-3B / Qwen4-35B-A3B).

Usage:
    python -m qwen_video_decision.train --train-config configs/train.yaml --data-config configs/data.yaml

Resume after an interruption (e.g. Colab disconnect):
    python -m qwen_video_decision.train --train-config configs/train_colab.yaml --resume
The latest checkpoint under <output_dir>/checkpoint-* is loaded and training
continues from its step; optimizer/scheduler/early-stopping state is restored
from <checkpoint>/train_state.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from peft import LoraConfig, PeftModel, get_peft_model

from .model_compat import load_model, load_processor, lora_target_pattern, needs_cuda_device_map
from .vlm import encode_conversation, model_input_keys_for


def _resolve_drive_root(candidate: str | None) -> str | None:
    """Validate a Drive sync directory; disable syncing if Colab Drive is not mounted."""
    if not candidate:
        return None
    raw = str(candidate)
    candidate = str(Path(raw).expanduser())
    # On Colab, never silently create /content/drive/MyDrive if the mount failed:
    # that would write to ephemeral local disk and look like Drive.
    is_colab_drive = raw.startswith("/content/drive") or raw.startswith("\\content\\drive")
    if is_colab_drive and not Path("/content/drive/MyDrive").is_dir():
        print(
            "[warn] Google Drive is not mounted (/content/drive/MyDrive missing); "
            "Drive sync is disabled for this run. Training continues and saves "
            "locally to outputs/; re-run drive.mount() and use export_to_drive later."
        )
        return None
    return candidate


def _sync_to_drive(path: Path, drive_root: str | None, keep_checkpoints: int = 2) -> None:
    """Best-effort copy of a checkpoint/log to a Google Drive mount (Colab).

    After copying, writes/updates ``<drive_root>/_drive_manifest.json`` recording
    which artifacts are on Drive (name, kind, size, updated_at, source).
    """
    if not drive_root:
        return
    try:
        drive = Path(drive_root)
        drive.mkdir(parents=True, exist_ok=True)
        dst = drive / path.name
        if path.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(path, dst)
        else:
            shutil.copy2(path, dst)
        # Prune old checkpoint-<step> dirs on Drive to save quota.
        if path.is_dir() and re.fullmatch(r"checkpoint-\d+", path.name) and keep_checkpoints > 0:
            drive_ckpts = sorted(
                [(int(m.group(1)), p) for p in drive.glob("checkpoint-*")
                 if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and p.is_dir()],
                key=lambda x: x[0],
            )
            for _, old in drive_ckpts[:-keep_checkpoints]:
                shutil.rmtree(old, ignore_errors=True)
        _update_drive_manifest(drive, dst)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] drive sync failed for {path}: {exc}")


def _update_drive_manifest(drive: Path, item: Path) -> None:
    """Record synced artifacts in a small manifest for verification."""
    manifest_path = drive / "_drive_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    except (OSError, ValueError):
        manifest = {}
    artifacts = manifest.setdefault("artifacts", {})
    if item.is_dir():
        size = sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
        kind = "dir"
    else:
        size = item.stat().st_size if item.exists() else 0
        kind = "file"
    artifacts[item.name] = {
        "kind": kind,
        "size_bytes": size,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "drive_path": str(item),
    }
    manifest["drive_root"] = str(drive)
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[warn] failed to update drive manifest: {exc}")


def _drive_run_root(drive_root: str | None, out_dir: Path) -> str | None:
    """Namespace the Drive sync dir by run name (output_dir's last segment).

    Each run then keeps its own checkpoints/manifest on Drive, so switching
    ``output_dir`` starts a fresh run instead of restoring another run's
    checkpoints, and two runs never prune each other's checkpoints.
    """
    if not drive_root:
        return None
    root = Path(drive_root)
    if root.name == out_dir.name:
        return str(root)
    return str(root / out_dir.name)


def _latest_checkpoint(out_dir: Path) -> Path | None:
    ckpts = []
    for p in out_dir.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if m and p.is_dir():
            ckpts.append((int(m.group(1)), p))
    return max(ckpts, key=lambda x: x[0])[1] if ckpts else None


def _restore_checkpoints_from_drive(out_dir: Path, drive_root: str | None, keep: int = 2) -> None:
    """If local has no checkpoint but Drive does (fresh Colab runtime), copy
    the newest Drive checkpoints back so --resume can continue."""
    if not drive_root:
        return
    drive = Path(drive_root)
    if not drive.is_dir():
        return
    drive_ckpts = sorted(
        [(int(m.group(1)), p) for p in drive.glob("checkpoint-*")
         if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and p.is_dir()],
        key=lambda x: x[0],
    )
    if not drive_ckpts:
        return
    for _, src in drive_ckpts[-max(1, keep):]:
        dst = out_dir / src.name
        if not dst.exists():
            shutil.copytree(src, dst)
            print(f"[drive] restored checkpoint from Drive: {src.name}", flush=True)
    # Also restore the latest train_log / state for continuity, and best/final
    # adapters so evaluation/export works even if training already finished.
    for name in ("train_log.jsonl", "state.json"):
        src = drive / name
        if src.exists() and not (out_dir / name).exists():
            shutil.copy2(src, out_dir / name)
            print(f"[drive] restored {name} from Drive", flush=True)
    for name in ("best", "final"):
        src = drive / name
        if src.is_dir() and not (out_dir / name).exists():
            shutil.copytree(src, out_dir / name)
            print(f"[drive] restored {name} from Drive", flush=True)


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
    def __init__(self, rows, root, processor, system_prompt, fps, max_frames,
                 min_pixels: int | None = None, max_pixels: int | None = None):
        self.rows = rows
        self.root = root
        self.processor = processor
        self.system_prompt = system_prompt
        self.fps = fps
        self.max_frames = max_frames
        self.input_keys = model_input_keys_for(processor)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

    def __len__(self):
        return len(self.rows)

    def _encode(self, messages, assistant_text: str | None):
        full = [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]}] + messages
        if assistant_text is not None:
            full = full + [{"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}]
        return encode_conversation(
            self.processor,
            full,
            add_generation_prompt=(assistant_text is None),
            video_min_pixels=self.min_pixels,
            video_max_pixels=self.max_pixels,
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
        for key in self.input_keys:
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
    present_keys = set().union(*(x.keys() for x in batch))
    # input_ids/attention_mask/labels are appended explicitly below; only
    # collate the optional multimodal keys from the batch.
    present_keys -= {"input_ids", "attention_mask", "labels"}
    for x in batch:
        pad = max_len - len(x["input_ids"])
        out["input_ids"].append(torch.nn.functional.pad(x["input_ids"], (pad, 0), value=pad_token_id))
        out["attention_mask"].append(torch.nn.functional.pad(x["attention_mask"], (pad, 0), value=0))
        out["labels"].append(torch.nn.functional.pad(x["labels"], (pad, 0), value=-100))
        for key in present_keys:
            if key in x and key in out:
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


def _gpu_snapshot() -> dict[str, Any]:
    """Best-effort GPU memory/utilisation snapshot for heartbeat logs."""
    info: dict[str, Any] = {"gpu_used_gb": None, "gpu_total_gb": None, "gpu_util_pct": None}
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu_used_gb"] = round((total - free) / 1e9, 2)
            info["gpu_total_gb"] = round(total / 1e9, 2)
            try:
                info["gpu_util_pct"] = int(torch.cuda.utilization())
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return info


def _fmt_minutes(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f} 秒"
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} 小时"
    return f"{seconds / 60:.1f} 分钟"


def _heartbeat_schedule(env: dict[str, str] | None = None) -> tuple[float, float] | None:
    """Return ``(first_delay, interval)`` seconds for heartbeat output.

    The first heartbeat fires after ``QVD_HEARTBEAT_FIRST_SECONDS`` (default 60s)
    so the user does not wait 5 minutes for the first sign of life; later ones
    every ``QVD_HEARTBEAT_SECONDS`` (default 300s). Set ``QVD_HEARTBEAT_SECONDS=0``
    to disable heartbeats entirely. If only a small interval is configured (e.g.
    tests or a user wanting frequent updates), the first delay follows it.
    """
    source = os.environ if env is None else env
    every = float(source.get("QVD_HEARTBEAT_SECONDS", "300"))
    if every <= 0:
        return None
    raw_first = source.get("QVD_HEARTBEAT_FIRST_SECONDS")
    first = float(raw_first) if raw_first not in (None, "") else min(60.0, every)
    if first <= 0:
        first = every
    return min(first, every), every


def _estimate_eta(
    *,
    elapsed: float,
    step: int,
    total_steps: int,
    micro: int,
    micro_total: int,
    micro_times: list[float],
) -> tuple[float | None, str]:
    """Estimate remaining training seconds and the basis used.

    Prefers the average of the last few microbatch durations times the number
    of remaining microbatches (accurate even at step 0, right after the first
    microbatch, and unaffected by model loading or checkpoint saves). Falls back
    to elapsed/step when no microbatch timing exists yet.
    """
    recent = micro_times[-10:]
    if recent and micro_total > 0:
        avg_micro = sum(recent) / len(recent)
        remaining_micro = max(0, micro_total - micro)
        return remaining_micro * avg_micro, "micro"
    if step > 0 and elapsed > 0 and total_steps > 0:
        return max(0.0, elapsed / step * (total_steps - step)), "step"
    return None, "none"


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, n = 0.0, 0
    total = len(loader)
    print(f"[eval] 开始验证：{total} 个 batch", flush=True)
    for i, batch in enumerate(loader, 1):
        batch = move_to_device(batch, device)
        outputs = model(**batch)
        total_loss += float(outputs.loss.detach().cpu())
        n += 1
        if i % 10 == 0 or i == total:
            print(f"[eval] {i}/{total} batch，累计平均 loss {total_loss / n:.4f}", flush=True)
    model.train()
    return total_loss / max(1, n)


def train(train_config: str, data_config: str, root: str | None = None, resume: bool = False) -> None:
    root_path = Path(root) if root else Path(__file__).resolve().parents[2]
    tcfg = yaml.safe_load(Path(train_config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(data_config).read_text(encoding="utf-8"))
    mcfg, lcfg, tr = tcfg["model"], tcfg["lora"], tcfg["train"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}", flush=True)

    out_dir = root_path / tr["output_dir"]
    print(f"[setup] 输出目录: {out_dir}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best"
    state_path = out_dir / "state.json"
    drive_root = tr.get("drive_sync_dir")
    if not drive_root:
        drive_root = os.environ.get("QVD_DRIVE_SYNC_DIR") or None
    drive_root = _resolve_drive_root(drive_root)
    # Namespace each run by its output_dir name so changing output_dir starts a
    # fresh run instead of restoring another run's checkpoints from Drive.
    drive_root = _drive_run_root(drive_root, out_dir)
    if drive_root:
        print(f"[setup] Drive 同步目录: {drive_root}", flush=True)
    if resume and _latest_checkpoint(out_dir) is None and drive_root:
        _restore_checkpoints_from_drive(out_dir, drive_root)
    resume_ckpt = _latest_checkpoint(out_dir) if resume else None
    if resume and resume_ckpt is None:
        print("[resume] no checkpoint-* found, starting from scratch", flush=True)

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_name = mcfg["base"]
    print(
        f"[setup] 正在加载处理器与模型（{model_name}；首次运行需从 HuggingFace 下载权重，"
        "3B 约 6GB，35B-A3B 约 114GB，可能几十分钟）...",
        flush=True,
    )
    # Heartbeat during model loading/download: first line after ~60s, then every
    # 5 minutes, so a long download never looks like a hung cell.
    setup_schedule = _heartbeat_schedule()
    setup_started = time.time()
    setup_stop = threading.Event()

    def _setup_heartbeat() -> None:
        assert setup_schedule is not None
        first, every = setup_schedule
        delay = first
        while not setup_stop.is_set():
            if setup_stop.wait(delay):
                break
            elapsed = time.time() - setup_started
            print(
                f"[心跳 {time.strftime('%H:%M:%S')}] 阶段=加载模型/下载权重 | 已用 {_fmt_minutes(elapsed)} | "
                f"输出目录 {out_dir} | 模型 {mcfg['base']}",
                flush=True,
            )
            delay = every

    setup_hb_thread = None
    if setup_schedule is not None:
        setup_hb_thread = threading.Thread(target=_setup_heartbeat, daemon=True, name="qvd-setup-heartbeat")
        setup_hb_thread.start()
    processor = load_processor(
        model_name, min_pixels=int(mcfg["min_pixels"]), max_pixels=int(mcfg["max_pixels"])
    )
    quantization = mcfg.get("quantization")
    device_map = mcfg.get("device_map")
    if device_map is None and needs_cuda_device_map(model_name, quantization, device):
        device_map = "cuda"
    if quantization and str(quantization).strip().lower() not in ("none", "bf16", "bfloat16"):
        print(f"[setup] 量化加载: {quantization}", flush=True)
    model = load_model(
        model_name,
        dtype=dtype,
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
        quantization=quantization,
        device_map=device_map,
    )
    setup_stop.set()
    print(f"[setup] 模型加载完成，用时 {_fmt_minutes(time.time() - setup_started)}", flush=True)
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
    target_modules = lora_target_pattern(tm)
    lora_config = LoraConfig(
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["alpha"]),
        lora_dropout=float(lcfg["dropout"]),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if resume_ckpt is not None:
        # Load the saved adapter weights on top of the freshly built model.
        model = PeftModel.from_pretrained(model, str(resume_ckpt), is_trainable=True)
        print(f"[resume] loaded adapter from {resume_ckpt}", flush=True)
    else:
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if device_map is None:
        model.to(device)
    print(f"[setup] 模型已加载到 {device}，正在构建数据集...", flush=True)

    system_prompt = (root_path / "prompts" / "decision_system.txt").read_text(encoding="utf-8").strip()
    split_dir = root_path / dcfg["paths"]["splits"]
    train_rows = load_jsonl(split_dir / "train.jsonl")
    val_rows = load_jsonl(split_dir / "val.jsonl")
    print(f"[setup] 训练样本 {len(train_rows)} 条 / 验证样本 {len(val_rows)} 条", flush=True)
    fps = float(mcfg.get("fps", 1.0))
    max_frames = int(mcfg.get("max_video_frames", 16))

    video_min_pixels = int(mcfg["min_pixels"])
    video_max_pixels = int(mcfg["max_pixels"])
    train_ds = VideoDecisionDataset(
        train_rows, root_path, processor, system_prompt, fps, max_frames,
        min_pixels=video_min_pixels, max_pixels=video_max_pixels,
    )
    val_ds = VideoDecisionDataset(
        val_rows, root_path, processor, system_prompt, fps, max_frames,
        min_pixels=video_min_pixels, max_pixels=video_max_pixels,
    )
    pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0

    g = torch.Generator()
    g.manual_seed(int(tr.get("seed", 42)))
    # On Windows (spawn) the lambda collate_fn cannot be pickled for worker
    # processes, so keep workers at 0 there; on Linux/Colab honor the config.
    num_workers = int(tr.get("dataloader_num_workers", 0))
    if os.name == "nt" and num_workers > 0:
        print(f"[warn] dataloader_num_workers={num_workers} ignored on Windows; using 0")
        num_workers = 0
    train_loader = DataLoader(
        train_ds, batch_size=int(tr["per_device_train_batch_size"]), shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id), num_workers=num_workers,
        persistent_workers=num_workers > 0, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(tr.get("per_device_eval_batch_size", 1)), shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id), num_workers=0,
    )

    epochs = int(tr["num_train_epochs"])
    grad_accum = int(tr["gradient_accumulation_steps"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    print(
        f"[setup] 每步有效 batch={tr['per_device_train_batch_size']}x{grad_accum}={int(tr['per_device_train_batch_size']) * grad_accum}，"
        f"每个 epoch {steps_per_epoch} 步，共 {epochs} 个 epoch = {total_steps} 步；"
        f"每 {tr.get('logging_steps', 5)} 步打印一次 loss，每 {tr.get('eval_steps', 40)} 步验证并保存",
        flush=True,
    )
    _hb = _heartbeat_schedule()
    if _hb is not None:
        print(
            f"[setup] 进度心跳：首次约 {_fmt_minutes(_hb[0])}后输出，之后每 {_fmt_minutes(_hb[1])}输出一行；"
            f"预计剩余时间会随已完成的微批耗时自动更新",
            flush=True,
        )
    else:
        print("[setup] 进度心跳已关闭（QVD_HEARTBEAT_SECONDS=0）", flush=True)
    warmup_steps = int(total_steps * float(tr.get("warmup_ratio", 0.03)))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tr["learning_rate"]), weight_decay=float(tr.get("weight_decay", 0.01)),
    )
    # LR scale is mutable so a plateau can lower the learning rate without
    # rebuilding the cosine schedule.
    lr_state = {"scale": 1.0}

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            warm = float(current_step) / max(1, warmup_steps)
        else:
            sched_progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            warm = 0.5 * (1.0 + math.cos(math.pi * min(1.0, sched_progress)))
        return warm * lr_state["scale"]

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # Early stopping / LR plateau configuration
    es_patience = int(tr.get("early_stopping_patience", 6))
    es_min_delta = float(tr.get("early_stopping_min_delta", 0.0005))
    lr_patience = int(tr.get("lr_reduce_patience", 3))
    lr_factor = float(tr.get("lr_reduce_factor", 0.5))
    min_lr = float(tr.get("min_lr", 1e-6))
    best_val = float("inf")
    evals_since_best = 0
    evals_since_lr = 0
    best_step = 0
    stopped_early = False

    log_path = out_dir / "train_log.jsonl"
    step, micro = 0, 0
    accum_loss = 0.0
    pending = 0
    optimizer.zero_grad()
    model.train()
    t0 = time.time()

    # ---- live progress shared with the heartbeat thread ----
    hb_schedule = _heartbeat_schedule()
    hb_first = hb_schedule[0] if hb_schedule else 0.0
    hb_interval = hb_schedule[1] if hb_schedule else 0.0
    progress: dict[str, Any] = {
        "phase": "准备",
        "epoch": 0,
        "micro": 0,
        "pending": 0,
        "accum_loss": 0.0,
        "last_loss": None,
        "last_micro_s": None,
        "micro_total": len(train_loader) * epochs,
        "train_started": None,
        "micro_times": [],
    }

    # ---- restore training state when resuming from a checkpoint ----
    resume_micro = 0
    if resume_ckpt is not None:
        resume_state_path = resume_ckpt / "train_state.pt"
        if resume_state_path.exists():
            st = torch.load(resume_state_path, map_location="cpu", weights_only=False)
            step = int(st.get("step", 0))
            best_val = float(st.get("best_val", float("inf")))
            best_step = int(st.get("best_step", 0))
            evals_since_best = int(st.get("evals_since_best", 0))
            evals_since_lr = int(st.get("evals_since_lr", 0))
            lr_state["scale"] = float(st.get("lr_scale", 1.0))
            try:
                optimizer.load_state_dict(st["optimizer"])
                scheduler.load_state_dict(st["scheduler"])
            except Exception as exc:  # noqa: BLE001
                print(f"[resume][warn] optimizer/scheduler state not restored: {exc}")
            t0 = time.time() - float(st.get("elapsed_s", 0.0))
            resume_micro = step * grad_accum
            micro = resume_micro
            print(f"[resume] restored state: step={step}, best_val={best_val:.4f}, best_step={best_step}, lr_scale={lr_state['scale']}")
        else:
            print(f"[resume][warn] {resume_state_path} missing; adapter loaded but counters reset")

    def _prune_checkpoints(keep: int) -> None:
        if keep <= 0:
            return
        ckpts = sorted(
            [(int(m.group(1)), p) for p in out_dir.glob("checkpoint-*")
             if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and p.is_dir()],
            key=lambda x: x[0],
        )
        for _, old in ckpts[:-keep]:
            shutil.rmtree(old, ignore_errors=True)

    def _write_state(status: str, epoch_idx: int, loss: float | None) -> None:
        elapsed = time.time() - t0
        gpu = _gpu_snapshot()
        eta_s, eta_basis = _estimate_eta(
            elapsed=elapsed,
            step=step,
            total_steps=total_steps,
            micro=micro,
            micro_total=progress["micro_total"],
            micro_times=progress["micro_times"],
        )
        if status != "running":
            eta_s = 0.0
            eta_basis = "done"
        state = {
            "status": status,
            "phase": progress["phase"],
            "step": step,
            "total_steps": total_steps,
            "epoch": epoch_idx,
            "epochs": epochs,
            "micro": micro,
            "micro_total": progress["micro_total"],
            "pending": pending,
            "grad_accum": grad_accum,
            "loss": round(loss, 4) if loss is not None else None,
            "last_micro_loss": round(progress["last_loss"], 4) if progress["last_loss"] is not None else None,
            "last_micro_s": round(progress["last_micro_s"], 2) if progress["last_micro_s"] is not None else None,
            "val_loss": round(best_val, 4) if best_val != float("inf") else None,
            "elapsed_s": round(elapsed, 1),
            "eta_s": round(eta_s, 1) if eta_s is not None else None,
            "eta_basis": eta_basis,
            "eta_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + eta_s)) if eta_s is not None and status == "running" else None,
            "heartbeat_first_s": hb_first,
            "heartbeat_interval_s": hb_interval,
            "gpu_used_gb": gpu["gpu_used_gb"],
            "gpu_total_gb": gpu["gpu_total_gb"],
            "gpu_util_pct": gpu["gpu_util_pct"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        try:
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            _sync_to_drive(state_path, drive_root)
        except OSError:
            pass

    def _save_train_state(ckpt: Path) -> None:
        """Persist optimizer/scheduler/early-stopping counters next to adapter."""
        try:
            torch.save({
                "step": step,
                "best_val": best_val,
                "best_step": best_step,
                "evals_since_best": evals_since_best,
                "evals_since_lr": evals_since_lr,
                "lr_scale": lr_state["scale"],
                "elapsed_s": time.time() - t0,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, ckpt / "train_state.pt")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to save train_state: {exc}")

    def _log(rec: dict[str, Any]) -> None:
        print(rec, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _heartbeat_loop() -> None:
        """Print a rolling progress line: first after ~1 min, then every 5 min.

        Runs even while a single forward/backward pass is still in flight, so a
        long first microbatch never looks like a hung cell.
        """
        delay = hb_first
        while not progress.get("stop"):
            time.sleep(min(5.0, max(0.2, delay / 6.0)))
            if progress.get("stop"):
                break
            now = time.time()
            if now - progress.get("_hb_last", 0.0) < delay:
                continue
            progress["_hb_last"] = now
            delay = hb_interval
            elapsed = now - t0
            gpu = _gpu_snapshot()
            if gpu["gpu_used_gb"] is not None:
                gpu_txt = f"GPU {gpu['gpu_used_gb']}/{gpu['gpu_total_gb']}GB"
                if gpu["gpu_util_pct"] is not None:
                    gpu_txt += f" 利用率 {gpu['gpu_util_pct']}%"
            else:
                gpu_txt = "GPU n/a"
            pct = 100.0 * step / total_steps if total_steps else 0.0
            if pending > 0:
                cur_loss = accum_loss / pending
            else:
                cur_loss = progress["last_loss"]
            eta_s, eta_basis = _estimate_eta(
                elapsed=elapsed,
                step=step,
                total_steps=total_steps,
                micro=progress["micro"],
                micro_total=progress["micro_total"],
                micro_times=progress["micro_times"],
            )
            times = progress["micro_times"][-10:]
            avg_micro = sum(times) / len(times) if times else None
            loss_txt = f"{cur_loss:.4f}" if cur_loss is not None else "等待首个微批"
            micro_txt = f"{avg_micro:.1f}s" if avg_micro is not None else "?"
            eta_txt = _fmt_minutes(eta_s)
            if eta_s is not None and eta_basis == "micro":
                eta_txt += f"（{time.strftime('%H:%M', time.localtime(now + eta_s))} 左右）"
            line = (
                f"[心跳 {time.strftime('%H:%M:%S')}] 阶段={progress['phase']} | "
                f"epoch {progress['epoch']}/{epochs} | 优化步 {step}/{total_steps} ({pct:.1f}%) | "
                f"微批 {progress['micro']}/{progress['micro_total']} (累积 {pending}/{grad_accum}) | "
                f"loss={loss_txt} | 已用 {_fmt_minutes(elapsed)} | 预计剩余 {eta_txt} | "
                f"最近微批 {micro_txt} | {gpu_txt}"
            )
            print(line, flush=True)
            try:
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "heartbeat": True,
                        "phase": progress["phase"],
                        "step": step,
                        "total_steps": total_steps,
                        "epoch": progress["epoch"],
                        "epochs": epochs,
                        "micro": progress["micro"],
                        "micro_total": progress["micro_total"],
                        "pending": pending,
                        "grad_accum": grad_accum,
                        "loss": round(cur_loss, 4) if cur_loss is not None else None,
                        "elapsed_s": round(elapsed, 1),
                        "eta_s": round(eta_s, 1) if eta_s is not None else None,
                        "eta_basis": eta_basis,
                        **gpu,
                    }) + "\n")
            except OSError:
                pass
            _write_state("running", max(0, progress["epoch"] - 1), cur_loss)

    hb_thread: threading.Thread | None = None
    progress["_hb_last"] = time.time()
    if hb_schedule is not None:
        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name="qvd-heartbeat")
        hb_thread.start()

    def _optimizer_step(epoch_idx: int) -> bool:
        """Run one optimizer step; return True if training should stop early."""
        nonlocal step, accum_loss, pending, best_val, evals_since_best
        nonlocal evals_since_lr, best_step, stopped_early
        if pending == 0:
            return False
        progress["phase"] = "训练（优化步）"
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
        elapsed = time.time() - t0
        step_loss = accum_loss / pending
        eta_s, eta_basis = _estimate_eta(
            elapsed=elapsed,
            step=step,
            total_steps=total_steps,
            micro=micro,
            micro_total=progress["micro_total"],
            micro_times=progress["micro_times"],
        )
        eta_txt = _fmt_minutes(eta_s)
        if eta_s is not None:
            eta_txt += f"（约 {time.strftime('%H:%M', time.localtime(time.time() + eta_s))} 完成）"
        gpu = _gpu_snapshot()
        gpu_txt = (
            f" | GPU {gpu['gpu_used_gb']}/{gpu['gpu_total_gb']}GB"
            if gpu["gpu_used_gb"] is not None else ""
        )
        print(
            f"[step {step}/{total_steps} {100.0 * step / total_steps:.1f}%] "
            f"epoch {epoch_idx + 1}/{epochs} | loss {step_loss:.4f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e} | 已用 {_fmt_minutes(elapsed)} | "
            f"预计剩余 {eta_txt}{gpu_txt}",
            flush=True,
        )
        if step % int(tr.get("logging_steps", 5)) == 0:
            _log({
                "step": step,
                "epoch": epoch_idx,
                "loss": round(accum_loss / pending, 4),
                "lr": round(optimizer.param_groups[0]["lr"], 8),
                "elapsed_s": round(time.time() - t0, 1),
                "progress_pct": round(100.0 * step / total_steps, 1) if total_steps else None,
            })
            _write_state("running", epoch_idx, accum_loss / pending)
        if step % int(tr.get("eval_steps", 40)) == 0:
            progress["phase"] = "验证中"
            val_loss = evaluate(model, val_loader, device)
            progress["phase"] = "保存 checkpoint"
            improved = val_loss < best_val - es_min_delta
            if improved:
                best_val = val_loss
                best_step = step
                evals_since_best = 0
                evals_since_lr = 0
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
                _sync_to_drive(best_dir, drive_root)
            else:
                evals_since_best += 1
                evals_since_lr += 1
            _log({
                "step": step,
                "val_loss": round(val_loss, 4),
                "best_val_loss": round(best_val, 4),
                "best_step": best_step,
                "evals_since_best": evals_since_best,
                "lr": round(optimizer.param_groups[0]["lr"], 8),
                "progress_pct": round(100.0 * step / total_steps, 1) if total_steps else None,
            })
            _write_state("running", epoch_idx, accum_loss / pending)
            if tr.get("eval_strategy", "steps") != "no":
                ckpt = out_dir / f"checkpoint-{step}"
                print(f"[save] 正在保存 checkpoint-{step} 并同步到 Google Drive...", flush=True)
                model.save_pretrained(ckpt)
                processor.save_pretrained(ckpt)
                _save_train_state(ckpt)
                _sync_to_drive(ckpt, drive_root, int(tr.get("save_total_limit", 2)))
                _prune_checkpoints(int(tr.get("save_total_limit", 0)))
                print(f"[save] checkpoint-{step} 已保存并同步完成", flush=True)
            # LR plateau adaptation: lower the LR when validation stalls.
            if lr_patience > 0 and evals_since_lr >= lr_patience:
                cur_lr = optimizer.param_groups[0]["lr"]
                if cur_lr > min_lr:
                    lr_state["scale"] *= lr_factor
                    for group in optimizer.param_groups:
                        group["lr"] = max(min_lr, group["lr"] * lr_factor)
                    evals_since_lr = 0
                    _log({"step": step, "lr_reduced_to": round(optimizer.param_groups[0]["lr"], 8)})
            # Early stopping: stop when validation has not improved for N evals.
            if es_patience > 0 and evals_since_best >= es_patience:
                stopped_early = True
                _log({"step": step, "early_stop": True, "best_val_loss": round(best_val, 4), "best_step": best_step})
            progress["phase"] = "训练（微批前向/反向）"
        accum_loss = 0.0
        pending = 0
        return stopped_early

    for epoch in range(epochs):
        if resume_ckpt is not None and step >= (epoch + 1) * steps_per_epoch:
            # This epoch was already completed before the interruption.
            continue
        for batch in train_loader:
            if micro < resume_micro:
                # Skip batches already consumed before the interruption so a
                # resumed run continues exactly where it stopped.
                micro += 1
                continue
            progress["phase"] = "训练（微批前向/反向）"
            progress["epoch"] = epoch + 1
            progress["pending"] = pending
            t_micro = time.time()
            batch = move_to_device(batch, device)
            outputs = model(**batch)
            raw_loss = outputs.loss
            (raw_loss / grad_accum).backward()
            accum_loss += float(raw_loss.detach().cpu())
            pending += 1
            micro += 1
            micro_s = time.time() - t_micro
            progress.update({
                "micro": micro,
                "pending": pending,
                "accum_loss": accum_loss,
                "last_loss": float(raw_loss.detach().cpu()),
                "last_micro_s": micro_s,
                "micro_times": (progress["micro_times"] + [micro_s])[-20:],
            })
            print(
                f"[train] epoch {epoch + 1}/{epochs} | 累积 {pending}/{grad_accum} | "
                f"loss {float(raw_loss.detach().cpu()):.4f} | 本微批 {micro_s:.1f}s | "
                f"已用 {time.time() - t0:.0f}s | 已优化 {step}/{total_steps} 步",
                flush=True,
            )
            if pending == grad_accum:
                if _optimizer_step(epoch):
                    break
        if stopped_early:
            break
        _optimizer_step(epoch)
        if stopped_early:
            break
        ckpt = out_dir / f"checkpoint-{step}"
        if not ckpt.exists():
            # Save an epoch-end checkpoint under the same checkpoint-<step>
            # name so resume, Drive restore and pruning all recognize it.
            print(f"[save] epoch {epoch + 1} 结束，保存 checkpoint-{step} 并同步到 Google Drive...", flush=True)
            model.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)
            _save_train_state(ckpt)
            _sync_to_drive(ckpt, drive_root, int(tr.get("save_total_limit", 2)))
            _prune_checkpoints(int(tr.get("save_total_limit", 0)))
            print(f"[save] checkpoint-{step} 已保存并同步完成", flush=True)

    # Export the best validation weights as the final adapter.
    progress["phase"] = "导出 final"
    final_dir = out_dir / "final"
    if best_step > 0 and best_dir.exists():
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.copytree(best_dir, final_dir)
        _log({"exported_final_from_best_step": best_step, "best_val_loss": round(best_val, 4)})
    else:
        model.save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
    _sync_to_drive(final_dir, drive_root)
    _sync_to_drive(best_dir, drive_root)
    _sync_to_drive(log_path, drive_root)
    progress["stop"] = True
    _write_state("finished", epochs - 1, None)
    print(f"done: {final_dir} (best_step={best_step}, best_val_loss={best_val:.4f}, early_stopped={stopped_early})", flush=True)
    if drive_root:
        print(f"[drive] final artifacts synced to {drive_root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT for Qwen-VL video-decision models")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--root", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint-<step> in output_dir")
    args = parser.parse_args()
    train(args.train_config, args.data_config, args.root, resume=args.resume)


if __name__ == "__main__":
    main()
