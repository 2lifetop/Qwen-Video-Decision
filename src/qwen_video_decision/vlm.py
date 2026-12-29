"""Shared Qwen2.5-VL input-preparation helpers.

Works with transformers>=5.x where passing the ``fps`` list returned by
qwen_vl_utils to the processor raises a validation error. Videos are decoded
by qwen_vl_utils (decord backend) and passed to the processor as frame
tensors with ``do_sample_frames=False``.

Video metadata (source fps, total frames, sampled frame indices) is forwarded
to the processor so that ``second_per_grid_ts`` -- and therefore the temporal
positions in mRoPE -- reflect the real sampled fps instead of a fallback.
"""

from __future__ import annotations

import math
import os
from typing import Any

# torchvision>=0.26 removed io.read_video; force qwen_vl_utils to use decord.
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")

from qwen_vl_utils import process_vision_info


def encode_conversation(
    processor: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool = False,
) -> Any:
    """Tokenize a chat (with video/image content) into model inputs.

    Returns the processor ``BatchFeature`` with batch size 1.
    """
    image_inputs, video_inputs, _video_kwargs = process_vision_info(
        messages, return_video_kwargs=True, return_video_metadata=True
    )

    # With return_video_metadata=True each video entry is (tensor, metadata).
    video_tensors: list[Any] = []
    video_metadata: list[Any] = []
    for item in video_inputs or []:
        if isinstance(item, tuple) and len(item) == 2:
            tensor, meta = item
        else:
            tensor, meta = item, None
        video_tensors.append(tensor)
        if meta is not None:
            video_metadata.append(meta)

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    kwargs: dict[str, Any] = {
        "text": [text],
        "images": image_inputs,
        "videos": video_tensors if video_tensors else None,
        "padding": True,
        "return_tensors": "pt",
        "do_sample_frames": False,
    }
    if video_metadata:
        kwargs["video_metadata"] = video_metadata
    inputs = processor(**kwargs)
    return inputs


# Keys produced by the processor that must be forwarded to the model.
MODEL_INPUT_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
    "mm_token_type_ids",
)


# ---------------------------------------------------------------------------
# Long-context video budget planning (inference only; training is untouched)
# ---------------------------------------------------------------------------
# Qwen2.5-VL-3B: max_position_embeddings = 128000.
DEFAULT_MAX_CONTEXT_TOKENS = 128000
# Each video token comes from a 2x2 spatial merge and a temporal merge of
# `temporal_patch_size` (2) frames: tokens ~= nframes * H * W / (14*14*8).
IMAGE_FACTOR = 14
MERGE_FACTOR = 8  # merge_size(2) * merge_size(2) * temporal_patch_size(2)
# qwen_vl_utils enforces >= 100352 pixels per frame (128 tokens) by default;
# a tiny per-frame floor lets long videos spread across more frames.
MIN_FRAME_PIXELS = 3136  # 56 x 56
# Reserved text tokens: system prompt + instruction + JSON answer.
DEFAULT_TEXT_RESERVE = 2048


def video_tokens_for(nframes: int, pixels_per_frame: int) -> int:
    """Estimated visual tokens for a clip (matches Qwen2.5-VL patching)."""
    return int(round(nframes * pixels_per_frame / (IMAGE_FACTOR * IMAGE_FACTOR * MERGE_FACTOR)))


def plan_video_budget(
    duration_s: float,
    *,
    fps: float,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    text_reserve: int = DEFAULT_TEXT_RESERVE,
    max_pixels: int = 401408,
    min_pixels: int = MIN_FRAME_PIXELS,
    max_frames: int = 0,
) -> dict[str, Any]:
    """Pick frames / per-frame pixels that fit the context budget.

    Strategy: keep the requested fps (frame count) and shrink per-frame
    resolution down to ``min_pixels``; only if that is still too large, drop
    frames (even count, >= 4).  Returns a plan dict with the effective
    ``fps``/``max_frames`` and ``min_pixels``/``max_pixels`` to pass both to
    the processor and to each video content item.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    budget = max_context_tokens - text_reserve
    if budget <= 0:
        raise ValueError("text_reserve leaves no room for video tokens")

    # qwen_vl_utils samples floor(duration*fps) frames (min 4, even).
    wanted = max(4, int(math.floor(duration_s * fps)))
    if max_frames and max_frames > 0:
        wanted = min(wanted, max_frames)
    wanted = max(2, wanted - (wanted % 2))

    # Largest per-frame pixel budget that keeps all `wanted` frames in context.
    pixels = min(max_pixels, int(budget * (IMAGE_FACTOR * IMAGE_FACTOR * MERGE_FACTOR) / wanted))
    nframes = wanted
    if pixels < min_pixels:
        # Resolution floor reached: reduce frame count instead (never above
        # the requested number of frames for the clip).
        pixels = min_pixels
        nframes = min(wanted, int(budget * (IMAGE_FACTOR * IMAGE_FACTOR * MERGE_FACTOR) // pixels))
        nframes = max(0, nframes - (nframes % 2))
        if nframes < 4:
            raise ValueError(
                f"cannot fit even 4 frames at {min_pixels} px/frame into "
                f"{budget} video tokens; lower fps or raise max_context_tokens"
            )

    # smart_resize outputs H,W as multiples of 28, so round pixels to a
    # multiple of 784 to keep the estimate honest.
    pixels = max(min_pixels, (pixels // 784) * 784)
    effective_fps = nframes / duration_s
    video_tokens = video_tokens_for(nframes, pixels)
    return {
        "duration_s": round(duration_s, 3),
        "requested_fps": fps,
        "fps": round(effective_fps, 4),
        "max_frames": nframes,
        "min_pixels": min_pixels,
        "max_pixels": pixels,
        "max_context_tokens": max_context_tokens,
        "text_reserve": text_reserve,
        "estimated_video_tokens": video_tokens,
        "estimated_total_tokens": video_tokens + text_reserve,
        "fits": True,
    }
