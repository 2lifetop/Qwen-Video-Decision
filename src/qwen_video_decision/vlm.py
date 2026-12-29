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
