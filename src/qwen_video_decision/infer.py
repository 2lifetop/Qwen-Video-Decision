"""Smoke-test inference with the base model or a trained LoRA adapter.

Usage:
    python -m qwen_video_decision.infer --video data/videos/structured_decision_0000.mp4 \
        --instruction "请找出画面中红色的圆形，并输出它所在的位置。" [--adapter outputs/.../final]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .vlm import encode_conversation


def main() -> None:
    parser = argparse.ArgumentParser(description="Video decision inference")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--video", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", use_kernels=False
    ).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).to(device)
    model.eval()

    root = Path(__file__).resolve().parents[2]
    system_prompt = (root / "prompts" / "decision_system.txt").read_text(encoding="utf-8").strip()
    video_content = {"type": "video", "video": str(Path(args.video).resolve()), "fps": args.fps}
    if args.max_frames:
        video_content["max_frames"] = args.max_frames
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
    inputs = encode_conversation(processor, messages, add_generation_prompt=True).to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    out = processor.batch_decode(generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    print(out)
    try:
        print("\nParsed JSON:")
        print(json.dumps(json.loads(out), ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        print("\n[warn] output is not strict JSON")


if __name__ == "__main__":
    main()
