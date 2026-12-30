"""Teacher-model labelling scaffold for real videos.

Reads a manifest JSONL where each line describes one real video, asks a
teacher model to produce a decision answer that follows
``prompts/decision_system.txt``, parses + validates the answer with
``schema.validate_answer`` and writes a result JSONL.

Two pluggable backends are provided:

* ``openai_compatible`` (default): talks to any OpenAI-compatible
  ``/chat/completions`` endpoint via the standard library (``urllib``).
  Works with llama.cpp server, Ollama (``/v1``), vLLM, etc. Frames are
  extracted with OpenCV and sent as base64 ``image_url`` data URIs.
* ``local_transformers``: optional, lazily imported, runs a Qwen-VL model
  (e.g. ``Qwen/Qwen2.5-VL-7B-Instruct``) on the sampled frames through
  ``transformers``. Requires ``torch`` + ``transformers`` and a GPU in
  practice; if those are not installed the backend fails gracefully.

Nothing in this module imports heavy ML dependencies at import time:
``cv2`` is imported lazily inside the frame extractor and the local
backend is imported only when it is actually selected.

Manifest format (JSONL, one object per line)::

    {"id": "real_0001", "video": "data/real/0001.mp4",
     "task": "content_review", "instruction": "请审核这段视频内容是否安全..."}

``task`` is optional. When absent it is inferred from the instruction text
(see ``infer_task``); when present it overrides the answer's ``task`` field
if the model disagrees. ``video`` may be absolute or relative to the
project root (``--root``).

Output format (JSONL, one object per input line)::

    {"id": ..., "video": ..., "task": ..., "instruction": ...,
     "backend": "openai_compatible", "model": "...",
     "answer": {...},          # parsed + validated answer, null on failure
     "raw": "...",             # last raw model output (truncated to 4000 chars)
     "attempts": 1,            # number of model calls (max 2)
     "valid": true,            # schema.validate_answer returned []
     "errors": [],             # validation errors on the final attempt
     "error": null,            # request/parse/schema failure summary
     "meta": {"n_frames": 12, "fps": 1.0, "max_frames": 16, "elapsed_s": 0.42}}

The script never crashes on a single bad sample: request errors, JSON
parse errors and schema validation errors are recorded in ``error`` and
the loop continues. Exit code is 0 unless the manifest itself cannot be
read or the backend name is invalid.

Usage::

    # OpenAI-compatible teacher (llama.cpp / Ollama / vLLM)
    set TEACHER_BASE_URL=http://127.0.0.1:8000/v1
    set TEACHER_API_KEY=not-needed
    set TEACHER_MODEL=Qwen2.5-VL-7B-Instruct
    python -m qwen_video_decision.teacher_label ^
        --input data/real/manifest.jsonl --output data/real/labels.jsonl

    # Optional local transformers backend (Qwen2.5-VL)
    python -m qwen_video_decision.teacher_label ^
        --input data/real/manifest.jsonl --output data/real/labels.jsonl ^
        --backend local_transformers --model Qwen/Qwen2.5-VL-7B-Instruct
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .schema import TASKS, validate_answer

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_API_KEY = "not-needed"
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_FPS = 1.0
DEFAULT_MAX_FRAMES = 16
DEFAULT_MAX_TOKENS = 512
DEFAULT_TIMEOUT = 180.0
MAX_ATTEMPTS = 2  # first try + one retry on parse/validation failure
RAW_MAX_CHARS = 4000

# Chinese/English hints used to infer the task when the manifest omits it.
# Order matters: more specific tasks are checked first.
_TASK_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("content_review", ("审核", "合规", "违规", "放行", "verdict", "category", "review")),
    ("recommendation_ranking", ("排序", "推荐", "排名", "ranking", "rank", "从高到低", "从低到高")),
    ("multiple_choice", ("a.", "b.", "c.", "d.", "选项", "哪一个", "multiple", "choice")),
    ("structured_decision", ("定位", "位置", "目标", "找出", "选择", "target", "position", "select")),
)


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines; raises ValueError on bad JSON."""
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object")
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def infer_task(instruction: str) -> str:
    """Best-effort task inference from the instruction text."""
    lowered = (instruction or "").lower()
    for task, hints in _TASK_HINTS:
        if any(h in lowered for h in hints):
            return task
    # Fallback: structured decision is the most generic "look and answer" task.
    return "structured_decision"


def project_root(root: str | Path | None = None) -> Path:
    if root:
        return Path(root).resolve()
    return Path(__file__).resolve().parents[2]


def resolve_video_path(video: str, root: Path) -> Path:
    p = Path(video)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def load_system_prompt(root: Path) -> str:
    prompt_path = root / "prompts" / "decision_system.txt"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8").strip()
    # Fallback so the scaffold still works from another cwd.
    return (
        "你是一个视频决策助手。请观看输入的视频帧，并根据用户的指令完成任务。"
        "只输出一个合法的 JSON 对象，不要输出 Markdown 代码块或额外解释。"
        "JSON 必须包含 task、confidence（0 到 1 之间的小数）、reason（简短中文理由），"
        "并按任务给出额外字段：structured_decision -> decision=\"select\", "
        "target={\"color\",\"shape\",\"position\"}；multiple_choice -> answer=\"A\"|\"B\"|\"C\"|\"D\"；"
        "content_review -> verdict=\"approve\"|\"reject\", category=\"safe\"|\"violence\"|\"spam\"|\"privacy\"；"
        "recommendation_ranking -> ranking=[item_id,...]。"
    )


# ---------------------------------------------------------------------------
# frame extraction (OpenCV, lazy import)
# ---------------------------------------------------------------------------
def extract_frames(
    video_path: str | Path,
    fps: float = DEFAULT_FPS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    jpeg_quality: int = 85,
) -> list[dict[str, Any]]:
    """Decode a video with OpenCV and return sampled frames as base64 JPEG data URIs.

    Returns a list of ``{"frame_index": int, "timestamp_s": float, "data_uri": str}``.
    ``fps`` is the *target sampling rate*: a 4 fps / 16-frame clip at
    ``fps=1.0`` yields ~4 frames; at ``fps=4.0`` all 16 frames. The returned
    count is capped at ``max_frames`` and the indices are spread uniformly
    over the whole clip so the first/last content is always represented.
    """
    import cv2  # lazy: heavy optional dependency

    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    try:
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames: list[Any] = []
        # Streaming decode is more robust than random seeking for mp4v/mp4.
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        n_frames = len(frames)
        if n_frames == 0:
            return []
        if video_fps <= 0:
            video_fps = 1.0
        # Target count: `fps` frames per second of video, capped by max_frames.
        target = int(round(n_frames * float(fps) / video_fps))
        target = max(1, min(int(max_frames), target, n_frames))
        # Uniform indices over the whole clip (includes first and last frame).
        if target == 1:
            indices = [n_frames // 2]
        else:
            indices = sorted({round(i * (n_frames - 1) / (target - 1)) for i in range(target)})

        out: list[dict[str, Any]] = []
        for i in indices:
            frame = frames[i]
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                continue
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            out.append(
                {
                    "frame_index": int(i),
                    "timestamp_s": round(i / video_fps, 3),
                    "data_uri": f"data:image/jpeg;base64,{b64}",
                }
            )
        return out
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# JSON parsing of model output
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from model output.

    Handles raw JSON, Markdown fenced code blocks and leading/trailing
    chatter. Returns ``None`` if no object can be parsed.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    candidates: list[str] = [stripped]
    for m in _FENCE_RE.finditer(stripped):
        candidates.append(m.group(1).strip())
    # Also try the span from the first '{' to the last '}'.
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    # Last resort: scan for the first decodable object inside surrounding text.
    dec = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------
@dataclass
class LabelRequest:
    sample_id: str
    instruction: str
    task: str
    system_prompt: str
    frames: list[dict[str, Any]] = field(default_factory=list)


class Backend:
    """Interface for teacher backends."""

    name = "base"

    def generate(self, req: LabelRequest) -> str:
        raise NotImplementedError


class OpenAICompatibleBackend(Backend):
    """POST /chat/completions to any OpenAI-compatible server (stdlib only)."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or os.environ.get("TEACHER_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("TEACHER_API_KEY") or DEFAULT_API_KEY
        self.model = model or os.environ.get("TEACHER_MODEL") or DEFAULT_MODEL
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = float(timeout)

    def _endpoint(self) -> str:
        # Accept both "http://host:port/v1" and "http://host:port" bases.
        base = self.base_url
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _payload(self, req: LabelRequest, extra_user_note: str = "") -> dict[str, Any]:
        user_text = req.instruction
        if req.task and req.task in TASKS:
            # Tell the teacher which task schema is expected; the system prompt
            # already enumerates all four, this just removes ambiguity.
            user_text = f"[任务类型: {req.task}]\n{user_text}"
        if extra_user_note:
            user_text = f"{user_text}\n\n{extra_user_note}"
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f["data_uri"]}} for f in req.frames
        ]
        content.append({"type": "text", "text": user_text})
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }

    def _post(self, payload: dict[str, Any]) -> str:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self._endpoint(), data=data, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(body)
        if isinstance(parsed, dict) and "error" in parsed and "choices" not in parsed:
            raise RuntimeError(f"teacher API error: {parsed['error']}")
        try:
            message = parsed["choices"][0]["message"]
            content = message.get("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected teacher response shape: {body[:300]}") from exc
        if isinstance(content, list):
            # Some servers return content as a list of parts.
            parts = [p.get("text", "") for p in content if isinstance(p, dict)]
            content = "".join(parts)
        if not isinstance(content, str):
            raise RuntimeError(f"teacher returned no text content: {body[:300]}")
        return content

    def generate(self, req: LabelRequest) -> str:
        return self._post(self._payload(req))

    def generate_with_retry(self, req: LabelRequest, previous_error: str) -> str:
        """Second attempt: remind the teacher why the previous output failed."""
        note = (
            "你上一次的输出未通过 JSON/Schema 校验，错误信息："
            f"{previous_error}。请重新只输出一个合法的 JSON 对象，不要输出任何额外文字。"
        )
        return self._post(self._payload(req, extra_user_note=note))


class LocalTransformersBackend(Backend):
    """Optional local Qwen-VL backend via transformers (lazy import).

    Loads a Qwen2.5-VL (or other Qwen-VL) model with ``AutoProcessor`` +
    ``AutoModelForImageTextToText`` (falling back to
    ``Qwen2_5_VLForConditionalGeneration`` / ``Qwen2VLForConditionalGeneration``).
    Sampled frames are passed as images; ``model`` defaults to
    ``Qwen/Qwen2.5-VL-7B-Instruct`` and should be a local path or HF id.
    Needs ``torch`` + ``transformers`` + a GPU with enough VRAM in practice.
    """

    name = "local_transformers"

    def __init__(
        self,
        model: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_TOKENS,
        device: str | None = None,
        dtype: str = "auto",
        attn_implementation: str = "sdpa",
    ) -> None:
        self.model_id = model or os.environ.get("TEACHER_MODEL") or DEFAULT_MODEL
        self.max_new_tokens = int(max_new_tokens)
        self.device = device
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        self._model = None
        self._processor = None
        self._torch = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor
        except Exception as exc:  # ImportError or broken install
            raise RuntimeError(
                "local_transformers backend requires torch and transformers "
                "(pip install torch transformers). Use --backend openai_compatible otherwise."
            ) from exc
        from .model_compat import is_qwen4_processor, needs_remote_code

        remote = needs_remote_code(self.model_id)
        try:
            from transformers import AutoModelForImageTextToText as _AutoModel
        except Exception:
            try:
                from transformers import AutoModelForVision2Seq as _AutoModel
            except Exception:
                from transformers import Qwen2_5_VLForConditionalGeneration as _AutoModel
        proc_kwargs: dict[str, Any] = {}
        if remote:
            proc_kwargs["trust_remote_code"] = True
        processor = AutoProcessor.from_pretrained(self.model_id, **proc_kwargs)
        kwargs: dict[str, Any] = {"attn_implementation": self.attn_implementation}
        if remote:
            kwargs["trust_remote_code"] = True
        if self.dtype == "auto":
            kwargs["torch_dtype"] = "auto"
        else:
            kwargs["torch_dtype"] = getattr(torch, self.dtype)
        if self.device:
            kwargs["device_map"] = self.device
        else:
            kwargs["device_map"] = "auto"
        try:
            model = _AutoModel.from_pretrained(self.model_id, **kwargs)
        except Exception as exc:
            # `device_map="auto"` needs accelerate; retry without it so the
            # scaffold still works in a minimal transformers install.
            if "device_map" in kwargs:
                kwargs.pop("device_map")
                model = _AutoModel.from_pretrained(self.model_id, **kwargs)
            else:
                raise exc
        model.eval()
        self._torch = torch
        self._processor = processor
        self._model = model

    def generate(self, req: LabelRequest) -> str:
        self._load()
        assert self._torch is not None and self._processor is not None and self._model is not None
        torch = self._torch
        processor = self._processor
        model = self._model

        from PIL import Image  # lazy; pillow is a project dependency

        images = []
        for f in req.frames:
            uri = f.get("data_uri", "")
            if "," not in uri:
                continue
            raw = base64.b64decode(uri.split(",", 1)[1])
            images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        messages = [
            {"role": "system", "content": [{"type": "text", "text": req.system_prompt}]},
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images]
                + [{"type": "text", "text": f"[任务类型: {req.task}]\n{req.instruction}"}],
            },
        ]
        if is_qwen4_processor(processor):
            # Qwen4 renders chat with a Python encoder and takes input_ids;
            # pass plain PIL images (the tokenizer emits one pad per image).
            ids = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, reasoning_effort="off"
            )
            if isinstance(ids, list) and ids and isinstance(ids[0], list):
                ids = ids[0]
            inputs = processor(input_ids=ids, images=images, padding=True, return_tensors="pt")
        else:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def make_backend(name: str, args: argparse.Namespace) -> Backend:
    name = (name or "openai_compatible").strip().lower()
    if name in ("openai_compatible", "openai", "api"):
        return OpenAICompatibleBackend(
            base_url=getattr(args, "base_url", None),
            api_key=getattr(args, "api_key", None),
            model=getattr(args, "model", None),
            max_tokens=getattr(args, "max_tokens", DEFAULT_MAX_TOKENS),
            temperature=getattr(args, "temperature", 0.0),
            timeout=getattr(args, "timeout", DEFAULT_TIMEOUT),
        )
    if name in ("local_transformers", "local", "transformers"):
        return LocalTransformersBackend(
            model=getattr(args, "model", None),
            max_new_tokens=getattr(args, "max_tokens", DEFAULT_MAX_TOKENS),
            device=getattr(args, "device", None),
        )
    raise ValueError(f"unknown backend: {name!r} (choose openai_compatible or local_transformers)")


# ---------------------------------------------------------------------------
# labelling loop
# ---------------------------------------------------------------------------
def normalize_answer(answer: dict[str, Any], expected_task: str | None) -> dict[str, Any]:
    """Force ``answer.task`` to the expected task and normalise string fields."""
    out = dict(answer)
    if expected_task in TASKS:
        out["task"] = expected_task
    if isinstance(out.get("reason"), str):
        out["reason"] = out["reason"].strip()
    if isinstance(out.get("target"), dict):
        out["target"] = {
            k: (v.strip() if isinstance(v, str) else v) for k, v in out["target"].items()
        }
    if isinstance(out.get("ranking"), list):
        out["ranking"] = [x.strip() if isinstance(x, str) else x for x in out["ranking"]]
    if isinstance(out.get("answer"), str):
        out["answer"] = out["answer"].strip().upper()
    for key in ("verdict", "category", "decision"):
        if isinstance(out.get(key), str):
            out[key] = out[key].strip().lower()
    return out


def _fallback_id(row: dict[str, Any]) -> str:
    digest = hashlib.md5(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return f"sample_{digest}"


def label_one(
    row: dict[str, Any],
    backend: Backend,
    root: Path,
    system_prompt: str,
    fps: float,
    max_frames: int,
    jpeg_quality: int = 85,
) -> dict[str, Any]:
    """Label a single manifest row; never raises for per-sample failures."""
    t0 = time.time()
    sample_id = str(row.get("id") or _fallback_id(row))
    video = str(row.get("video") or "")
    instruction = str(row.get("instruction") or "").strip()
    expected_task = row.get("task")
    if expected_task not in TASKS:
        expected_task = infer_task(instruction)
    result: dict[str, Any] = {
        "id": sample_id,
        "video": video,
        "task": expected_task,
        "instruction": instruction,
        "backend": backend.name,
        "model": getattr(backend, "model", None) or getattr(backend, "model_id", None),
        "answer": None,
        "raw": "",
        "attempts": 0,
        "valid": False,
        "errors": [],
        "error": None,
        "meta": {"fps": float(fps), "max_frames": int(max_frames), "n_frames": 0, "elapsed_s": 0.0},
    }
    if not video:
        result["error"] = "missing video path"
        result["meta"]["elapsed_s"] = round(time.time() - t0, 3)
        return result
    if not instruction:
        result["error"] = "missing instruction"
        result["meta"]["elapsed_s"] = round(time.time() - t0, 3)
        return result

    video_path = resolve_video_path(video, root)
    if not video_path.exists():
        result["error"] = f"video not found: {video_path}"
        result["meta"]["elapsed_s"] = round(time.time() - t0, 3)
        return result
    try:
        frames = extract_frames(video_path, fps=fps, max_frames=max_frames, jpeg_quality=jpeg_quality)
    except Exception as exc:  # cv2 missing, decode error, ...
        result["error"] = f"frame extraction failed: {type(exc).__name__}: {exc}"
        result["meta"]["elapsed_s"] = round(time.time() - t0, 3)
        return result
    if not frames:
        result["error"] = "no frames extracted from video"
        result["meta"]["elapsed_s"] = round(time.time() - t0, 3)
        return result
    result["meta"]["n_frames"] = len(frames)

    req = LabelRequest(
        sample_id=sample_id,
        instruction=instruction,
        task=expected_task,
        system_prompt=system_prompt,
        frames=frames,
    )

    last_raw = ""
    last_errors: list[str] = []
    last_error: str | None = None
    answer: dict[str, Any] | None = None
    attempts = 0
    retry_note: str | None = None  # set only when the previous output was bad JSON/schema
    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempts = attempt
        try:
            if attempt > 1 and retry_note is not None and hasattr(backend, "generate_with_retry"):
                raw = backend.generate_with_retry(req, retry_note)
            else:
                raw = backend.generate(req)
        except Exception as exc:
            last_error = f"backend error: {type(exc).__name__}: {exc}"
            last_raw = ""
            last_errors = []
            retry_note = None  # transport error: retry the same plain request
            if attempt == MAX_ATTEMPTS:
                break
            continue
        last_raw = raw
        parsed = parse_json_object(raw)
        if parsed is None:
            last_error = "model output is not valid JSON"
            last_errors = []
            retry_note = "输出不是合法的 JSON 对象"
            if attempt == MAX_ATTEMPTS:
                break
            continue
        candidate = normalize_answer(parsed, expected_task)
        errs = validate_answer(candidate)
        if not errs:
            answer = candidate
            last_error = None
            last_errors = []
            break
        last_error = "schema validation failed: " + "; ".join(errs)
        last_errors = errs
        retry_note = last_error
        if attempt == MAX_ATTEMPTS:
            break

    result["attempts"] = attempts
    result["raw"] = last_raw[:RAW_MAX_CHARS]
    result["answer"] = answer
    result["errors"] = last_errors
    result["valid"] = answer is not None
    result["error"] = last_error
    result["meta"]["elapsed_s"] = round(time.time() - t0, 3)
    return result


def run(
    input_path: str | Path,
    output_path: str | Path,
    backend: Backend,
    root: str | Path | None = None,
    fps: float = DEFAULT_FPS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    jpeg_quality: int = 85,
    limit: int | None = None,
) -> dict[str, Any]:
    root_path = project_root(root)
    system_prompt = load_system_prompt(root_path)
    rows = read_jsonl(Path(input_path))
    if limit is not None and limit > 0:
        rows = rows[: int(limit)]
    results: list[dict[str, Any]] = []
    n_valid = n_error = 0
    for i, row in enumerate(rows, 1):
        res = label_one(
            row, backend, root_path, system_prompt,
            fps=fps, max_frames=max_frames, jpeg_quality=jpeg_quality,
        )
        results.append(res)
        if res["valid"]:
            n_valid += 1
        else:
            n_error += 1
        status = "ok" if res["valid"] else f"FAIL({res['error']})"
        print(f"[{i}/{len(rows)}] {res['id']}: {status}", file=sys.stderr)
    write_jsonl(Path(output_path), results)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "backend": backend.name,
        "model": getattr(backend, "model", None) or getattr(backend, "model_id", None),
        "total": len(results),
        "valid": n_valid,
        "invalid": n_error,
        "fps": float(fps),
        "max_frames": int(max_frames),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Teacher-model labelling scaffold for real video manifests (JSONL).",
    )
    parser.add_argument("--input", required=True, help="manifest jsonl: {id, video, instruction|task}")
    parser.add_argument("--output", required=True, help="output labels jsonl")
    parser.add_argument(
        "--backend", default="openai_compatible",
        choices=["openai_compatible", "local_transformers"],
        help="teacher backend (default: openai_compatible)",
    )
    parser.add_argument("--model", default=None, help="teacher model id/name (overrides TEACHER_MODEL)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (overrides TEACHER_BASE_URL)")
    parser.add_argument("--api-key", default=None, help="API key (overrides TEACHER_API_KEY)")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="target sampling fps (default 1.0)")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES, help="max frames per video (default 16)")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality for sampled frames (default 85)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="max new tokens (default 512)")
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0.0)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="HTTP timeout seconds (default 180)")
    parser.add_argument("--device", default=None, help="local backend device_map (default auto)")
    parser.add_argument("--root", default=None, help="project root for relative video paths (default repo root)")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N rows (debugging)")
    parser.add_argument("--summary", default=None, help="optional path to write a JSON run summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        backend = make_backend(args.backend, args)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    try:
        summary = run(
            args.input, args.output, backend,
            root=args.root, fps=args.fps, max_frames=args.max_frames,
            jpeg_quality=args.jpeg_quality, limit=args.limit,
        )
    except (OSError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
