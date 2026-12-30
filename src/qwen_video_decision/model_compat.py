"""Model-family detection and loading helpers shared by train/evaluate/infer.

The project started on Qwen2.5-VL (transformers native class
``Qwen2_5_VLForConditionalGeneration``).  Qwen4-35B-A3B is a different
architecture (``Qwen4MoeForConditionalGeneration`` / ``model_type: qwen4_moe``)
whose processor is remote code (``Qwen4VLProcessor``) with a Python chat encoder
and a very different input contract:

* ``AutoProcessor.from_pretrained(model, trust_remote_code=True)``
* tokenizer/processor render chat with ``reasoning_effort="off"`` (no Jinja);
  ids are produced with ``processor.apply_chat_template(messages, tokenize=True,
  add_generation_prompt=...)`` and passed to the processor as ``input_ids``
* video is decoded by qwen_vl_utils (decord) and passed as frame tensors plus
  ``video_metadata`` (fps / frame indices) because Qwen4 emits
  ``<t seconds>`` timestamps per frame
* model forward takes ``input_ids, attention_mask, labels, pixel_values_videos,
  video_grid_thw, mm_token_type_ids`` (no ``second_per_grid_ts``)

The helpers below keep the Qwen2.5-VL path byte-for-byte unchanged while adding
the Qwen4 path, selected from the model config's ``model_type``.
"""

from __future__ import annotations

import os
import re
from typing import Any


# Model types whose processor needs ``trust_remote_code=True`` and whose
# tokenizer/processor exposes a Python (non-Jinja) chat encoder.
REMOTE_CODE_MODEL_TYPES = {"qwen4", "qwen4_moe", "qwen4_exp"}


def load_config(model_name: str, **kwargs: Any) -> Any:
    """Load a transformers config without downloading weights."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_name, **kwargs)


def model_type_of(model_name: str) -> str:
    """Return the HF ``model_type`` for a model id/path (empty on failure)."""
    try:
        cfg = load_config(model_name)
        return str(getattr(cfg, "model_type", "") or "")
    except Exception:  # noqa: BLE001 - offline / invalid id: treat as unknown
        return ""


def needs_remote_code(model_name: str) -> bool:
    return model_type_of(model_name) in REMOTE_CODE_MODEL_TYPES


def is_qwen4_family(model_name: str) -> bool:
    return model_type_of(model_name) in REMOTE_CODE_MODEL_TYPES


def checkpoint_quantization(model_name: str) -> str | None:
    """Return the quantization method baked into a checkpoint config, if any."""
    try:
        cfg = load_config(model_name)
    except Exception:  # noqa: BLE001 - offline / invalid id
        return None
    q = getattr(cfg, "quantization_config", None)
    if q is None:
        return None
    if isinstance(q, dict):
        return str(q.get("quant_method") or "unknown")
    return str(getattr(q, "quant_method", None) or type(q).__name__)


def needs_cuda_device_map(model_name: str, quantization: str | None, device: str = "cuda") -> bool:
    """True when the model should be loaded straight to CUDA via ``device_map``.

    Fine-grained FP8 layers (on-the-fly or pre-quantized) must be materialized on
    the GPU; loading a ~60GB FP8 checkpoint on CPU first is wasteful and can OOM
    host RAM.  Returns False on CPU-only runs.
    """
    if device != "cuda":
        return False
    if (quantization or "").strip().lower() == "fp8":
        return True
    return checkpoint_quantization(model_name) == "fp8"


def lora_target_pattern(target_modules: Any) -> Any:
    """Build the PEFT ``target_modules`` regex from a YAML list/string.

    The regex restricts adapters to the language model so vision-tower layers
    (whose MLP also has gate/up/down projections) are not wrapped.
    The literal dot before the projection name prevents ``k_proj`` from also
    matching Qwen4's ``indexer.index_qk_proj``.
    """
    if isinstance(target_modules, str):
        return target_modules
    names = "|".join(re.escape(str(x)) for x in target_modules)
    return rf".*language_model\..*\.({names})$"


def is_qwen4_processor(processor: Any) -> bool:
    """True when the processor is a Qwen4 remote-code processor."""
    if type(processor).__name__ == "Qwen4VLProcessor":
        return True
    tok = getattr(processor, "tokenizer", None)
    return tok is not None and "Qwen4" in type(tok).__name__


def load_processor(model_name: str, *, min_pixels: int | None = None, max_pixels: int | None = None) -> Any:
    """Load the HF processor, enabling remote code only for Qwen4-family models.

    Qwen2.5-VL accepts ``min_pixels``/``max_pixels`` at load time (baked into
    the image processor); Qwen4's ``Qwen4VLProcessor`` also accepts them, but
    its video processor uses a separate ``size`` budget and is handled by
    qwen_vl_utils (decord) before reaching the processor.
    """
    from transformers import AutoProcessor

    kwargs: dict[str, Any] = {}
    if min_pixels is not None:
        kwargs["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        kwargs["max_pixels"] = int(max_pixels)
    if needs_remote_code(model_name):
        kwargs["trust_remote_code"] = True
    return AutoProcessor.from_pretrained(model_name, **kwargs)


def _quantization_config(quantization: str, model_name: str) -> Any | None:
    """Build a transformers quantization config for on-the-fly quantized loading.

    * ``fp8``: transformers' fine-grained FP8 (``FP8Linear`` + ``FP8Experts``),
      requires a GPU with compute capability >= 8.9 (H100/L4/4090/RTX PRO 6000).
      If the checkpoint already ships a ``quantization_config`` (e.g.
      ``Qwen/Qwen4-35B-A3B-FP8``) we return ``None`` and let the checkpoint's
      own config drive loading.
    * ``4bit`` / ``8bit``: bitsandbytes only replaces ``nn.Linear`` modules;
      Qwen4's routed experts are 3-D ``nn.Parameter`` tensors, so plain
      transformers/PEFT cannot 4-bit quantize them.  Use Unsloth's
      pre-quantized ``unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`` instead.
    """
    quant = (quantization or "").strip().lower()
    if quant in ("", "none", "bf16", "bfloat16"):
        return None
    if quant in ("4bit", "8bit", "int4", "int8", "bnb"):
        raise ValueError(
            "bitsandbytes 4/8-bit quantization is not supported for Qwen4 MoE in plain "
            "transformers/PEFT (routed experts are 3-D parameters, not nn.Linear). "
            "Use the official FP8 checkpoint (Qwen/Qwen4-35B-A3B-FP8) on an sm89+ GPU, "
            "or Unsloth's pre-quantized bnb-4bit build."
        )
    if quant == "fp8":
        cfg = load_config(model_name)
        if getattr(cfg, "quantization_config", None):
            return None
        from transformers import FineGrainedFP8Config

        return FineGrainedFP8Config()
    raise ValueError(f"unknown quantization: {quantization!r} (supported: fp8)")


def load_model(
    model_name: str,
    *,
    dtype: Any,
    attn_implementation: str = "sdpa",
    quantization: str | None = None,
    device_map: str | None = None,
) -> Any:
    """Load the vision-language model for a model id/path.

    Qwen4-family models are loaded through the generic
    ``AutoModelForImageTextToText`` (resolves to
    ``Qwen4MoeForConditionalGeneration`` for ``qwen4_moe``); Qwen2.5-VL keeps
    using its explicit class so existing behaviour is unchanged.

    ``quantization="fp8"`` enables fine-grained FP8 on-the-fly quantization for
    Qwen4 (or lets a pre-quantized FP8 checkpoint's own config take over).
    ``device_map`` is forwarded to ``from_pretrained`` (useful for large models
    or CPU offload); callers must not ``.to(device)`` afterwards in that case.
    """
    from transformers import AutoModelForImageTextToText, Qwen2_5_VLForConditionalGeneration

    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": attn_implementation,
        "use_kernels": False,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    if needs_remote_code(model_name):
        kwargs["trust_remote_code"] = True
        qcfg = _quantization_config(quantization or "", model_name)
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
        return AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
    if quantization and quantization.strip().lower() not in ("none", "bf16", "bfloat16"):
        qcfg = _quantization_config(quantization, model_name)
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **kwargs)


def load_adapter(model: Any, adapter: str, *, trainable: bool = False) -> Any:
    """Attach a PEFT LoRA adapter to a loaded model."""
    from peft import PeftModel

    if trainable:
        return PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    return PeftModel.from_pretrained(model, str(adapter))


def model_input_keys(model_name: str) -> tuple[str, ...]:
    """Processor output keys to forward to ``model(**batch)`` for a family."""
    if needs_remote_code(model_name):
        return (
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "mm_token_type_ids",
        )
    return (
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
        "second_per_grid_ts",
        "mm_token_type_ids",
    )


def ensure_remote_code_env() -> None:
    """Best-effort env tweaks for Qwen4 remote-code models."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
