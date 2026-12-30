"""Smoke-test inference with the base model or a trained LoRA adapter.

Short video (same as training, 16 frames):
    python -m qwen_video_decision.infer --video data/videos/structured_decision_0000.mp4 \
        --instruction "请找出画面中蓝色的三角形，并输出它所在的位置。" --max-frames 16

Long video (auto-fit the full 128K context; per-frame pixels shrink first,
then frame count, to stay inside --max-context-tokens):
    python -m qwen_video_decision.infer --video path/to/24min_anime.mp4 \
        --instruction "总结这一集的主要剧情。" --fps 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .model_compat import load_model, load_processor, needs_cuda_device_map
from .vlm import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_TEXT_RESERVE,
    MIN_FRAME_PIXELS,
    encode_conversation,
    plan_video_budget,
    unwrap_video_metadata,
)

# token per pixel factor: 1 token per (14*14*8) pixels
PIXELS_PER_TOKEN = 14 * 14 * 8


def _video_duration(path: Path) -> float | None:
    """Return clip duration in seconds using OpenCV, or None if unknown."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    finally:
        cap.release()
    if fps <= 0 or n <= 0:
        return None
    return float(n) / float(fps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Video decision inference")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--video", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--fps", type=float, default=2.0, help="requested sampling fps (auto-budget may lower it)")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 = auto: fit the video into --max-context-tokens; >0 = fixed cap (training uses 16)",
    )
    parser.add_argument("--max-context-tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    parser.add_argument("--text-reserve", type=int, default=DEFAULT_TEXT_RESERVE)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--min-pixels", type=int, default=MIN_FRAME_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--duration", type=float, default=None, help="override clip duration in seconds")
    parser.add_argument("--plan-only", action="store_true", help="print the token budget plan and exit")
    parser.add_argument("--quantization", default=None, help="Optional: fp8 (Qwen4 on sm89+ GPU) or none")
    parser.add_argument("--device-map", default=None, help="Optional transformers device_map (e.g. auto)")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        parser.error(f"video not found: {video_path}")

    # ---- token budget planning (long-context inference) ----
    plan = None
    effective_fps = args.fps
    effective_max_frames = args.max_frames
    video_min_pixels, video_max_pixels = args.min_pixels, args.max_pixels
    if args.max_frames <= 0:
        duration = args.duration if args.duration is not None else _video_duration(video_path)
        if duration is None:
            parser.error("cannot determine video duration; pass --duration or --max-frames")
        try:
            plan = plan_video_budget(
                duration,
                fps=args.fps,
                max_context_tokens=args.max_context_tokens,
                text_reserve=args.text_reserve,
                max_pixels=args.max_pixels,
                min_pixels=args.min_pixels,
            )
        except ValueError as exc:
            parser.error(str(exc))
        effective_fps = plan["fps"]
        effective_max_frames = plan["max_frames"]
        video_min_pixels, video_max_pixels = plan["min_pixels"], plan["max_pixels"]
        print("[budget] " + json.dumps(plan, ensure_ascii=False), file=sys.stderr)
        if args.plan_only:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = load_processor(
        args.model, min_pixels=video_min_pixels, max_pixels=video_max_pixels
    )
    device_map = args.device_map
    if device_map is None and needs_cuda_device_map(args.model, args.quantization, device):
        device_map = "cuda"
    model = load_model(
        args.model,
        dtype=dtype,
        attn_implementation="sdpa",
        quantization=args.quantization,
        device_map=device_map,
    )
    if device_map is None:
        model = model.to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        if device_map is None:
            model = model.to(device)
    model.eval()

    root = Path(__file__).resolve().parents[2]
    system_prompt = (root / "prompts" / "decision_system.txt").read_text(encoding="utf-8").strip()
    video_content = {
        "type": "video",
        "video": str(video_path),
        "fps": effective_fps,
        "min_pixels": video_min_pixels,
        "max_pixels": video_max_pixels,
    }
    if effective_max_frames:
        video_content["max_frames"] = effective_max_frames
    if plan is not None:
        # Allow qwen_vl_utils to use the full planned token budget instead of
        # its default 128K * 0.9 cap when many frames are sampled.
        video_content["total_pixels"] = plan["max_context_tokens"] * PIXELS_PER_TOKEN
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                video_content,
                {"type": "text", "text": args.instruction},
            ],
        },
    ]
    inputs = unwrap_video_metadata(
        encode_conversation(
            processor,
            messages,
            add_generation_prompt=True,
            video_min_pixels=video_min_pixels,
            video_max_pixels=video_max_pixels,
        )
    )
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    n_input_tokens = int(inputs["input_ids"].shape[1])
    print(f"[tokens] input_ids={n_input_tokens} (context limit {args.max_context_tokens})", file=sys.stderr)
    try:
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    except torch.OutOfMemoryError:
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0
        print(
            f"[oom] 输入 {n_input_tokens} token 超出本机显存（GPU {gpu_gb:.1f} GB）。"
            f"模型上下文上限是 {args.max_context_tokens}，但实际可承受的 token 数取决于显存。"
            "可降低 --max-context-tokens 或 --fps，或换更大显存的卡。",
            file=sys.stderr,
        )
        raise SystemExit(2)
    out = processor.batch_decode(generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    print(out)
    try:
        print("\nParsed JSON:")
        print(json.dumps(json.loads(out), ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        print("\n[warn] output is not strict JSON")


if __name__ == "__main__":
    main()
