"""Shared Qwen-VL input-preparation helpers (Qwen2.5-VL and Qwen4 families).

Two processor contracts are supported, selected from the model config's
``model_type`` (see :mod:`qwen_video_decision.model_compat`):

* **Qwen2.5-VL / Qwen2-VL** (``qwen2_5_vl`` / ``qwen2_vl``): Jinja chat template
  rendered with ``processor.apply_chat_template(messages, tokenize=False, ...)``
  and passed to the processor together with the decoded frames.  Works with
  transformers>=5.x where passing the ``fps`` list returned by qwen_vl_utils to
  the processor raises a validation error: videos are decoded by qwen_vl_utils
  (decord backend) and passed as frame tensors with ``do_sample_frames=False``.
  Video metadata (source fps, total frames, sampled frame indices) is forwarded
  so that ``second_per_grid_ts`` -- and therefore the temporal positions in
  mRoPE -- reflect the real sampled fps.

* **Qwen4 family** (``qwen4`` / ``qwen4_moe`` / ``qwen4_exp``): the remote-code
  ``Qwen4VLProcessor`` renders chat with a Python encoder (no Jinja) and takes
  pre-tokenized ``input_ids``.  ``reasoning_effort="off"`` keeps the model in
  non-thinking mode (the project trains on plain JSON answers, no ``<think>``
  block).  Videos are decoded here with qwen_vl_utils (decord) and passed with
  ``video_metadata`` because Qwen4 emits ``<t seconds>`` timestamps per frame.
  Its model forward takes ``mm_token_type_ids`` (no ``second_per_grid_ts``).
  Qwen4's processor-level ``min_pixels``/``max_pixels`` only affect images: video
  frames are resized by qwen_vl_utils from the per-video-item ``min_pixels``/
  ``max_pixels`` keys.  :func:`encode_conversation` therefore injects the
  configured budget into each Qwen4 video item (Qwen2.5-VL keeps its original
  path untouched).
"""

from __future__ import annotations

import math
import os
from typing import Any

# torchvision>=0.26 removed io.read_video; force qwen_vl_utils to use decord.
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")

from qwen_vl_utils import process_vision_info


# Model types that use the remote-code Qwen4 processor (input_ids path).
QWEN4_MODEL_TYPES = {"qwen4", "qwen4_moe", "qwen4_exp"}

# Reasoning effort used for Qwen4 chat rendering.  "off" = non-thinking mode:
# the assistant turn is just the JSON answer (no <think> block), which matches
# the training targets.
QWEN4_REASONING_EFFORT = "off"


def _is_qwen4(processor: Any) -> bool:
    """True when the processor is a Qwen4 remote-code processor."""
    from .model_compat import is_qwen4_processor

    return is_qwen4_processor(processor)


def _video_parts(video_inputs: Any) -> tuple[list[Any], list[Any]]:
    """Split qwen_vl_utils video outputs into (tensors, metadata) lists."""
    tensors: list[Any] = []
    metadata: list[Any] = []
    for item in video_inputs or []:
        if isinstance(item, tuple) and len(item) == 2:
            tensor, meta = item
        else:
            tensor, meta = item, None
        tensors.append(tensor)
        if meta is not None:
            metadata.append(meta)
    return tensors, metadata


def with_video_pixels(
    messages: list[dict[str, Any]],
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` with video-item pixel budgets filled in.

    ``qwen_vl_utils`` resizes each video frame from the ``min_pixels`` /
    ``max_pixels`` keys of its video content item (not from the processor).
    Existing per-item values are preserved; the input messages are not mutated.
    """
    if min_pixels is None and max_pixels is None:
        return messages
    out: list[dict[str, Any]] = []
    any_changed = False
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            out.append(message)
            continue
        new_content: list[Any] = []
        changed = False
        for item in content:
            if isinstance(item, dict) and item.get("type") == "video":
                updated = dict(item)
                if min_pixels is not None:
                    updated.setdefault("min_pixels", int(min_pixels))
                if max_pixels is not None:
                    updated.setdefault("max_pixels", int(max_pixels))
                new_content.append(updated)
                changed = True
            else:
                new_content.append(item)
        if changed:
            any_changed = True
            new_message = dict(message)
            new_message["content"] = new_content
            out.append(new_message)
        else:
            out.append(message)
    return out if any_changed else messages


def _encode_qwen2_5(processor: Any, messages: list[dict[str, Any]], add_generation_prompt: bool) -> Any:
    image_inputs, video_inputs, _video_kwargs = process_vision_info(
        messages, return_video_kwargs=True, return_video_metadata=True
    )
    video_tensors, video_metadata = _video_parts(video_inputs)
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
    return processor(**kwargs)


def _encode_qwen4(
    processor: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool,
    *,
    reasoning_effort: str | None = None,
    video_min_pixels: int | None = None,
    video_max_pixels: int | None = None,
) -> Any:
    """Qwen4 path: tokenize ids with the Python encoder, then process visuals.

    ``process_vision_info`` decodes videos with decord and returns
    ``(frames_tensor, metadata)`` per video; ``processor(input_ids=...)`` expands
    the single placeholder pad per visual into the real token run (with
    ``<t seconds>`` timestamps for video).
    """
    messages = with_video_pixels(messages, video_min_pixels, video_max_pixels)
    image_inputs, video_inputs, _video_kwargs = process_vision_info(
        messages, return_video_kwargs=True, return_video_metadata=True
    )
    video_tensors, video_metadata = _video_parts(video_inputs)
    effort = QWEN4_REASONING_EFFORT if reasoning_effort is None else reasoning_effort
    ids = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=effort,
    )
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    kwargs: dict[str, Any] = {
        "input_ids": ids,
        "padding": True,
        "return_tensors": "pt",
        "do_sample_frames": False,
    }
    if image_inputs:
        kwargs["images"] = image_inputs
    if video_tensors:
        kwargs["videos"] = video_tensors
        if video_metadata:
            kwargs["video_metadata"] = video_metadata
    return processor(**kwargs)


def encode_conversation(
    processor: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool = False,
    *,
    reasoning_effort: str | None = None,
    video_min_pixels: int | None = None,
    video_max_pixels: int | None = None,
) -> Any:
    """Tokenize a chat (with video/image content) into model inputs.

    Returns the processor ``BatchFeature`` with batch size 1.  The model family
    is detected from the processor type: Qwen4 uses its Python chat encoder and
    ``input_ids`` path; everything else uses the Qwen2.5-VL Jinja path.
    """
    if _is_qwen4(processor):
        return _encode_qwen4(
            processor,
            messages,
            add_generation_prompt,
            reasoning_effort=reasoning_effort,
            video_min_pixels=video_min_pixels,
            video_max_pixels=video_max_pixels,
        )
    return _encode_qwen2_5(processor, messages, add_generation_prompt)


def unwrap_video_metadata(inputs: Any) -> dict[str, Any]:
    """Return a plain dict of model kwargs from a processor BatchFeature.

    Drops ``video_metadata`` (only needed while the processor renders the
    timestamped prompt) and converts every tensor to a plain value; the result
    can be moved to a device with ``.to(device)``.
    """
    out: dict[str, Any] = {}
    for key, value in dict(inputs).items():
        if key == "video_metadata":
            continue
        out[key] = value
    return out


# Keys produced by the processor that must be forwarded to the model.
MODEL_INPUT_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
    "mm_token_type_ids",
)

# Keys forwarded to the model for the Qwen4 family (no second_per_grid_ts).
QWEN4_MODEL_INPUT_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "mm_token_type_ids",
)


def model_input_keys_for(processor: Any) -> tuple[str, ...]:
    """Processor output keys to forward to ``model(**batch)``."""
    return QWEN4_MODEL_INPUT_KEYS if _is_qwen4(processor) else MODEL_INPUT_KEYS


# ---------------------------------------------------------------------------
# Long-context video budget planning (inference only; training is untouched)
# ---------------------------------------------------------------------------
# Qwen2.5-VL-3B: max_position_embeddings = 128000.
# Qwen4-35B-A3B: native 1,048,576-token context (max_position_embeddings).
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
