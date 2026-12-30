"""Offline evaluation for the video-decision model.

Usage:
    # (a) score predictions saved as JSONL ({"id": ..., "prediction": ...})
    python -m qwen_video_decision.evaluate --predictions reports/eval_predictions.jsonl

    # (b) run the base model / LoRA adapter on the test split, then score it
    python -m qwen_video_decision.evaluate --model Qwen/Qwen2.5-VL-3B-Instruct \\
        --adapter outputs/qwen2.5-vl-3b-lora/final

Metric definitions
------------------
* structured_decision: ``target_exact_accuracy`` (color + shape + position all
  match), plus per-field ``color_accuracy`` / ``shape_accuracy`` /
  ``position_accuracy``.
* multiple_choice: ``accuracy`` (predicted letter == gold letter).
* content_review: ``verdict_accuracy``, ``category_accuracy`` and
  ``joint_accuracy`` (both correct).
* recommendation_ranking: ``exact_match`` (predicted list == gold list),
  ``top1_accuracy`` and ``ndcg@3`` / ``ndcg@4``.  NDCG uses binary relevance:
  at predicted rank i (1-based), rel = 1 when the predicted item equals the
  gold item at rank i, else 0; gain = rel / log2(i + 1) and
  IDCG@k = sum_{i=1..min(k, len(gold))} 1 / log2(i + 1).
* ``accuracy`` at task level is the task's primary metric (target exact match /
  letter / verdict+category joint / ranking exact match).  Overall accuracy is
  the micro average over all samples.  Parse failures and missing predictions
  count as wrong in the ``*_accuracy`` metrics (denominator = all samples);
  ``accuracy_parsed`` uses parsed predictions only.

The offline path only uses the Python standard library.  The optional
``--model`` path imports torch / transformers / peft / qwen_vl_utils lazily
inside :func:`generate_predictions`, so importing this module never requires a
GPU stack.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

try:  # package import: python -m qwen_video_decision.evaluate
    from .schema import TASKS, validate_answer
except ImportError:  # direct script execution: python src/qwen_video_decision/evaluate.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qwen_video_decision.schema import TASKS, validate_answer


TASK_ORDER: tuple[str, ...] = tuple(TASKS)
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
NDCG_KS: tuple[int, ...] = (3, 4)

# Internal per-sample indicator key -> key reported in the JSON / Markdown.
_TASK_METRIC_KEYS: dict[str, dict[str, str]] = {
    "structured_decision": {
        "target_exact": "target_exact_accuracy",
        "color": "color_accuracy",
        "shape": "shape_accuracy",
        "position": "position_accuracy",
    },
    "multiple_choice": {"accuracy": "accuracy"},
    "content_review": {
        "verdict": "verdict_accuracy",
        "category": "category_accuracy",
        "joint": "joint_accuracy",
    },
    "recommendation_ranking": {
        "exact_match": "exact_match",
        "top1": "top1_accuracy",
        "ndcg@3": "ndcg@3",
        "ndcg@4": "ndcg@4",
        "kendall_tau": "kendall_tau",
    },
}
_TASK_REPORT_METRICS: dict[str, tuple[str, ...]] = {
    task: tuple(mapping.values()) for task, mapping in _TASK_METRIC_KEYS.items()
}

_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*(.*?)\s*```$", flags=re.DOTALL)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_samples(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL split file (one sample object per line)."""
    path = Path(path)
    samples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: sample must be a JSON object")
            samples.append(row)
    return samples


def load_predictions(path: str | Path) -> tuple[dict[str, Any], dict[str, int]]:
    """Load a predictions JSONL file.

    Each line should look like ``{"id": "...", "prediction": <str or dict>}``.
    Malformed lines are skipped and counted instead of aborting the run.
    Returns ``(predictions_by_id, stats)`` where ``stats`` has
    ``invalid_lines`` and ``duplicate_ids`` counters.
    """
    path = Path(path)
    predictions: dict[str, Any] = {}
    stats = {"invalid_lines": 0, "duplicate_ids": 0}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid_lines"] += 1
                continue
            if not isinstance(row, dict) or "id" not in row:
                stats["invalid_lines"] += 1
                continue
            sid = str(row["id"])
            if sid in predictions:
                stats["duplicate_ids"] += 1
            predictions[sid] = row.get("prediction")
    return predictions, stats


def save_predictions(path: str | Path, predictions: dict[str, Any], order: list[str] | None = None) -> None:
    """Write raw predictions as JSONL so they can be re-scored offline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = order if order is not None else list(predictions)
    with path.open("w", encoding="utf-8") as fh:
        for sid in ids:
            if sid not in predictions:
                continue
            row = {"id": sid, "prediction": predictions[sid]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Prediction parsing
# ---------------------------------------------------------------------------
def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first balanced ``{...}`` substring that parses as an object."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    try:
                        obj = json.loads(candidate)
                    except (json.JSONDecodeError, ValueError):
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
        start = text.find("{", start + 1)
    return None


def parse_prediction(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a raw model prediction into a dict.

    Accepts an already-decoded dict, a JSON string, a fenced ```json block, or
    a JSON object embedded in extra prose.  Returns ``(obj, None)`` on success
    and ``(None, error_message)`` on failure.
    """
    if isinstance(raw, dict):
        return raw, None
    if raw is None:
        return None, "prediction is null or missing"
    if not isinstance(raw, str):
        return None, f"prediction must be a JSON object or string, got {type(raw).__name__}"
    text = raw.strip()
    if not text:
        return None, "prediction is empty"

    candidates: list[str] = [text]
    match = _FENCE_RE.match(text)
    if match:
        candidates.insert(0, match.group(1).strip())
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj, None

    obj = _extract_json_object(text)
    if obj is not None:
        return obj, None
    return None, "prediction is not a valid JSON object"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return float(numerator) / float(denominator) if denominator else default


def _field_match(predicted: Any, gold: Any) -> float:
    """1.0 when the predicted field equals the gold field, else 0.0."""
    if gold is None:
        return 0.0
    return 1.0 if predicted == gold else 0.0


def compute_ndcg(pred_ranking: list[str], gold_ranking: list[str], k: int) -> float:
    """Standard graded-relevance NDCG@k for a ranking task.

    Relevance is graded by gold position: the gold item at rank j (1-based)
    has relevance ``len(gold) - j + 1`` (higher for better positions).  DCG@k
    sums ``rel(pred_i) / log2(i + 1)``; IDCG@k is the DCG of the gold ranking
    itself.  Duplicate or unknown predicted items contribute 0 and are skipped,
    so an illegal repeated list cannot beat a legitimate permutation.
    """
    if k <= 0 or not gold_ranking:
        return 0.0
    n = len(gold_ranking)
    relevance = {item: n - idx for idx, item in enumerate(gold_ranking)}
    seen: set[str] = set()
    dcg = 0.0
    for idx, item in enumerate(pred_ranking[:k]):
        if item in seen:
            continue
        seen.add(item)
        dcg += relevance.get(item, 0) / math.log2(idx + 2)
    idcg = sum((n - idx) / math.log2(idx + 2) for idx in range(min(k, n)))
    return dcg / idcg if idcg > 0 else 0.0


def compute_kendall_tau(pred_ranking: list[str], gold_ranking: list[str]) -> float:
    """Kendall tau-b over the items present in both rankings (0.0 if <2 common)."""
    common = [x for x in gold_ranking if x in pred_ranking]
    if len(common) < 2:
        return 0.0
    gold_pos = {item: i for i, item in enumerate(gold_ranking)}
    pred_pos = {item: i for i, item in enumerate(pred_ranking)}
    concordant = discordant = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            g = gold_pos[a] - gold_pos[b]
            p = pred_pos[a] - pred_pos[b]
            if g * p > 0:
                concordant += 1
            elif g * p < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 0.0


def score_prediction(task: str, answer: dict[str, Any], prediction: dict[str, Any]) -> dict[str, float]:
    """Score one parsed prediction against the gold ``answer`` object.

    Returns a dict of 0.0/1.0 (or NDCG/tau float) indicators including
    ``correct`` (the task's primary correctness) and ``schema_valid`` (whether
    the prediction satisfies the output schema).  Missing/mistyped prediction
    fields simply score 0 instead of raising.
    """
    schema_valid = 1.0 if not validate_answer(prediction) else 0.0

    if task == "structured_decision":
        gold_target = answer.get("target") if isinstance(answer.get("target"), dict) else {}
        pred_target = prediction.get("target") if isinstance(prediction.get("target"), dict) else {}
        color = _field_match(pred_target.get("color"), gold_target.get("color"))
        shape = _field_match(pred_target.get("shape"), gold_target.get("shape"))
        position = _field_match(pred_target.get("position"), gold_target.get("position"))
        exact = 1.0 if (color and shape and position) else 0.0
        return {
            "correct": exact, "target_exact": exact, "color": color, "shape": shape,
            "position": position, "schema_valid": schema_valid,
        }

    if task == "multiple_choice":
        acc = _field_match(prediction.get("answer"), answer.get("answer"))
        return {"correct": acc, "accuracy": acc, "schema_valid": schema_valid}

    if task == "content_review":
        verdict = _field_match(prediction.get("verdict"), answer.get("verdict"))
        category = _field_match(prediction.get("category"), answer.get("category"))
        joint = 1.0 if (verdict and category) else 0.0
        return {
            "correct": joint, "verdict": verdict, "category": category,
            "joint": joint, "schema_valid": schema_valid,
        }

    if task == "recommendation_ranking":
        gold_ranking = [str(x) for x in answer.get("ranking", [])] if isinstance(answer.get("ranking"), list) else []
        pred_ranking = (
            [str(x) for x in prediction.get("ranking", [])] if isinstance(prediction.get("ranking"), list) else []
        )
        # A prediction with duplicate/unknown ids is invalid and gets no credit.
        valid_ranking = schema_valid == 1.0 and isinstance(prediction.get("ranking"), list)
        if not valid_ranking:
            pred_ranking = []
        exact = 1.0 if (gold_ranking and pred_ranking == gold_ranking) else 0.0
        top1 = 1.0 if (gold_ranking and pred_ranking and pred_ranking[0] == gold_ranking[0]) else 0.0
        scores: dict[str, float] = {
            "correct": exact, "exact_match": exact, "top1": top1,
            "schema_valid": schema_valid,
        }
        for k in NDCG_KS:
            scores[f"ndcg@{k}"] = compute_ndcg(pred_ranking, gold_ranking, k)
        scores["kendall_tau"] = compute_kendall_tau(pred_ranking, gold_ranking)
        return scores

    return {"correct": 0.0, "schema_valid": schema_valid}


def _new_accumulator(task: str) -> dict[str, Any]:
    keys = ("correct", "schema_valid", *_TASK_METRIC_KEYS[task].keys())
    return {"n": 0, "n_parsed": 0, "parse_errors": 0, "sums": {key: 0.0 for key in keys}}


def evaluate_predictions(
    samples: list[dict[str, Any]],
    predictions: dict[str, Any],
    *,
    split: str = "",
    mode: str = "predictions",
    metadata: dict[str, Any] | None = None,
    invalid_prediction_lines: int = 0,
) -> dict[str, Any]:
    """Evaluate raw predictions (strings or dicts) against gold samples.

    Every gold sample is counted exactly once.  A missing prediction or a
    prediction that cannot be parsed into a JSON object is recorded as a parse
    error and scored as incorrect; evaluation continues for all other samples.
    """
    accumulators: dict[str, dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    parse_errors = 0
    missing_predictions = 0
    unsupported_tasks = 0
    correct_total = 0
    n_parsed_total = 0
    schema_valid_total = 0

    for sample in samples:
        sid = str(sample.get("id", ""))
        sample_ids.add(sid)
        task = sample.get("task")
        answer = sample.get("answer") if isinstance(sample.get("answer"), dict) else {}
        detail: dict[str, Any] = {
            "id": sid,
            "task": task,
            "status": "ok",
            "correct": False,
            "parse_error": None,
        }

        if task not in _TASK_METRIC_KEYS:
            unsupported_tasks += 1
            detail["status"] = "unsupported_task"
            detail["parse_error"] = f"unsupported task: {task!r}"
            details.append(detail)
            continue

        acc = accumulators.setdefault(task, _new_accumulator(task))
        acc["n"] += 1

        if sid not in predictions:
            missing_predictions += 1
            parse_errors += 1
            acc["parse_errors"] += 1
            detail["status"] = "missing_prediction"
            detail["parse_error"] = "no prediction for this id"
            details.append(detail)
            continue

        parsed, error = parse_prediction(predictions[sid])
        if error is not None or parsed is None:
            parse_errors += 1
            acc["parse_errors"] += 1
            detail["status"] = "parse_error"
            detail["parse_error"] = error or "prediction is not a valid JSON object"
            details.append(detail)
            continue

        scores = score_prediction(task, answer, parsed)
        acc["n_parsed"] += 1
        n_parsed_total += 1
        if scores.get("schema_valid", 0.0) >= 1.0:
            schema_valid_total += 1
        for key in acc["sums"]:
            acc["sums"][key] += float(scores.get(key, 0.0))
        if scores.get("correct", 0.0) >= 1.0:
            correct_total += 1
            detail["correct"] = True
        details.append(detail)

    per_task: dict[str, dict[str, Any]] = {}
    task_accuracies: list[float] = []
    for task in TASK_ORDER:
        if task not in accumulators:
            continue
        acc = accumulators[task]
        n = acc["n"]
        n_parsed = acc["n_parsed"]
        sums = acc["sums"]
        entry: dict[str, Any] = {
            "n": n,
            "n_parsed": n_parsed,
            "parse_errors": acc["parse_errors"],
            "accuracy": _safe_div(sums["correct"], n),
            "accuracy_parsed": _safe_div(sums["correct"], n_parsed),
            "schema_valid_rate": _safe_div(sums["schema_valid"], n),
        }
        for internal_key, report_key in _TASK_METRIC_KEYS[task].items():
            entry[report_key] = _safe_div(sums[internal_key], n)
        per_task[task] = entry
        task_accuracies.append(entry["accuracy"])

    n_total = len(samples)
    unused = [sid for sid in predictions if sid not in sample_ids]
    overall = {
        "n": n_total,
        "n_parsed": n_parsed_total,
        "schema_valid": schema_valid_total,
        "schema_valid_rate": _safe_div(schema_valid_total, n_total),
        "parse_errors": parse_errors,
        "missing_predictions": missing_predictions,
        "unsupported_tasks": unsupported_tasks,
        "invalid_prediction_lines": invalid_prediction_lines,
        "unused_predictions": len(unused),
        "parse_error_rate": _safe_div(parse_errors, n_total),
        "accuracy": _safe_div(correct_total, n_total),
        "accuracy_parsed": _safe_div(correct_total, n_parsed_total),
        "macro_accuracy": _safe_div(sum(task_accuracies), len(task_accuracies)),
    }

    report: dict[str, Any] = {
        "mode": mode,
        "split": split,
        **(metadata or {}),
        "num_samples": n_total,
        "overall": overall,
        "per_task": per_task,
        "details": details,
        "errors": [
            {"id": d["id"], "task": d["task"], "status": d["status"], "error": d["parse_error"]}
            for d in details
            if d["status"] != "ok"
        ],
        "ndcg_definition": (
            "Graded relevance by gold position: gold item at rank j has rel=len(gold)-j+1; "
            "DCG@k=sum rel(pred_i)/log2(i+1); IDCG@k is DCG of the gold ranking. "
            "Duplicate/unknown predicted ids contribute 0. Parse errors score 0. "
            "kendall_tau is tau-b over items present in both rankings."
        ),
    }
    return report


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def render_markdown(report: dict[str, Any]) -> str:
    """Render an evaluation report as Markdown tables."""
    overall = report.get("overall", {})
    per_task = report.get("per_task", {})
    lines: list[str] = ["# Evaluation Report", ""]
    lines.append(f"- Mode: `{report.get('mode', '?')}`")
    lines.append(f"- Split: `{report.get('split', '?')}`")
    if report.get("predictions_file"):
        lines.append(f"- Predictions: `{report['predictions_file']}`")
    if report.get("model"):
        lines.append(f"- Model: `{report['model']}`")
    if report.get("adapter"):
        lines.append(f"- Adapter: `{report['adapter']}`")
    lines.append("")

    lines.append("## Overall")
    lines.append("")
    lines.append("| Task | Samples | Parsed | Parse errors | Accuracy | Accuracy (parsed) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for task, metrics in per_task.items():
        lines.append(
            f"| {task} | {metrics['n']} | {metrics['n_parsed']} | {metrics['parse_errors']} "
            f"| {_fmt(metrics['accuracy'])} | {_fmt(metrics['accuracy_parsed'])} |"
        )
    lines.append(
        f"| **Overall** | {overall.get('n', 0)} | {overall.get('n_parsed', 0)} "
        f"| {overall.get('parse_errors', 0)} | {_fmt(overall.get('accuracy', 0.0))} "
        f"| {_fmt(overall.get('accuracy_parsed', 0.0))} |"
    )
    lines.append("")
    lines.append(
        f"- Macro accuracy: {_fmt(overall.get('macro_accuracy', 0.0))}; "
        f"schema valid rate: {_fmt(overall.get('schema_valid_rate', 0.0))}; "
        f"parse error rate: {_fmt(overall.get('parse_error_rate', 0.0))}; "
        f"missing predictions: {overall.get('missing_predictions', 0)}; "
        f"invalid prediction lines: {overall.get('invalid_prediction_lines', 0)}; "
        f"unused predictions: {overall.get('unused_predictions', 0)}"
    )
    lines.append("")

    lines.append("## Per-task metrics")
    lines.append("")
    lines.append("| Task | Metric | Value |")
    lines.append("|---|---|---:|")
    for task, metrics in per_task.items():
        for metric in _TASK_REPORT_METRICS.get(task, ()):
            if metric in metrics:
                lines.append(f"| {task} | {metric} | {_fmt(metrics[metric])} |")
    lines.append("")

    errors = report.get("errors", [])
    if errors:
        lines.append("## Prediction errors")
        lines.append("")
        lines.append("| ID | Task | Status | Error |")
        lines.append("|---|---|---|---|")
        for item in errors[:50]:
            lines.append(
                f"| {_md_escape(item.get('id', ''))} | {_md_escape(item.get('task', ''))} "
                f"| {_md_escape(item.get('status', ''))} | {_md_escape(item.get('error', ''))} |"
            )
        if len(errors) > 50:
            lines.append("")
            lines.append(f"... and {len(errors) - 50} more (see JSON report).")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Optional model inference (heavy imports are lazy)
# ---------------------------------------------------------------------------
def generate_predictions(
    samples: list[dict[str, Any]],
    *,
    root: Path,
    model_name: str = DEFAULT_MODEL,
    adapter: str | None = None,
    fps: float = 2.0,
    max_frames: int = 16,
    max_new_tokens: int = 256,
    min_pixels: int = 200704,
    max_pixels: int = 401408,
    quantization: str | None = None,
    device_map: str | None = None,
) -> dict[str, str]:
    """Run the VLM on each sample and return raw output strings keyed by id.

    torch / transformers / peft / qwen_vl_utils are imported here so that
    offline evaluation never needs them.  A per-sample inference failure is
    reported on stderr and stored as an empty prediction (scored as a parse
    error) so the rest of the split is still evaluated.
    """
    import os

    # torchvision>=0.26 removed io.read_video; force qwen_vl_utils to use decord.
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
    import torch

    from .model_compat import load_model, load_processor, needs_cuda_device_map
    from .vlm import encode_conversation, unwrap_video_metadata

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = load_processor(model_name, min_pixels=min_pixels, max_pixels=max_pixels)
    if device_map is None and needs_cuda_device_map(model_name, quantization, device):
        device_map = "cuda"
    model = load_model(
        model_name,
        dtype=dtype,
        attn_implementation="sdpa",
        quantization=quantization,
        device_map=device_map,
    )
    if device_map is None:
        model = model.to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if device_map is None:
            model = model.to(device)
    model.eval()

    system_prompt_path = root / "prompts" / "decision_system.txt"
    system_prompt = system_prompt_path.read_text(encoding="utf-8").strip() if system_prompt_path.exists() else ""
    predictions: dict[str, str] = {}
    for sample in samples:
        sid = str(sample.get("id", ""))
        video_path = (root / str(sample.get("video", ""))).resolve()
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": str(video_path), "fps": fps, "max_frames": max_frames},
                    {"type": "text", "text": str(sample.get("instruction", ""))},
                ],
            }
        )
        try:
            inputs = unwrap_video_metadata(
                encode_conversation(
                    processor,
                    messages,
                    add_generation_prompt=True,
                    video_min_pixels=min_pixels,
                    video_max_pixels=max_pixels,
                )
            )
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            out = processor.batch_decode(generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        except Exception as exc:  # keep evaluating the remaining samples
            print(f"[warn] inference failed for {sid}: {exc}", file=sys.stderr)
            out = ""
        predictions[sid] = out
        preview = out[:120].replace("\n", " ")
        print(f"[infer] {sid}: {preview}", file=sys.stderr)
    return predictions


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline evaluation for the video-decision model")
    parser.add_argument(
        "--split",
        default="data/splits/test.jsonl",
        help="JSONL split to evaluate (default: data/splits/test.jsonl, relative to project root)",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help='Predictions JSONL: each line {"id": ..., "prediction": "<json string or dict>"}',
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model name or path for direct inference (default base when --adapter is given: {DEFAULT_MODEL})",
    )
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path used with --model")
    parser.add_argument(
        "--output",
        default="reports/eval_report.json",
        help="Where to write the JSON report (default: reports/eval_report.json)",
    )
    parser.add_argument(
        "--save-predictions",
        default="reports/eval_predictions.jsonl",
        help="In --model mode, save raw predictions here for later offline scoring (default: reports/eval_predictions.jsonl)",
    )
    parser.add_argument("--root", default=None, help="Project root (default: derived from this file's location)")
    parser.add_argument("--fps", type=float, default=2.0, help="Video sampling fps for --model mode")
    parser.add_argument("--max-frames", type=int, default=16, help="Max video frames for --model mode")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation budget for --model mode")
    parser.add_argument("--min-pixels", type=int, default=200704, help="Processor min_pixels for --model mode")
    parser.add_argument("--max-pixels", type=int, default=401408, help="Processor max_pixels for --model mode")
    parser.add_argument(
        "--quantization",
        default=None,
        help="Optional quantization for --model mode: fp8 (Qwen4 on sm89+ GPU) or none",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional transformers device_map for --model mode (e.g. auto); skips .to(device)",
    )
    return parser


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]

    if args.predictions and (args.model or args.adapter):
        parser.error("--predictions cannot be combined with --model/--adapter")
    if not args.predictions and not args.model and not args.adapter:
        parser.error("provide either --predictions FILE or --model [--adapter] to run inference")

    split_path = _resolve_path(root, args.split)
    if not split_path.exists():
        parser.error(f"split file not found: {split_path}")
    samples = load_samples(split_path)
    if not samples:
        print(f"[warn] no samples found in {split_path}", file=sys.stderr)

    metadata: dict[str, Any] = {}
    invalid_lines = 0
    if args.predictions:
        mode = "predictions"
        predictions_path = _resolve_path(root, args.predictions)
        if not predictions_path.exists():
            parser.error(f"predictions file not found: {predictions_path}")
        predictions, stats = load_predictions(predictions_path)
        invalid_lines = stats["invalid_lines"]
        metadata["predictions_file"] = _display_path(predictions_path, root)
        if stats["invalid_lines"]:
            print(f"[warn] skipped {stats['invalid_lines']} malformed prediction lines", file=sys.stderr)
        if stats["duplicate_ids"]:
            print(f"[warn] {stats['duplicate_ids']} duplicate prediction ids (last one wins)", file=sys.stderr)
    else:
        mode = "model"
        model_name = args.model or DEFAULT_MODEL
        adapter: str | None = None
        if args.adapter:
            adapter_path = Path(args.adapter)
            adapter = str(adapter_path if adapter_path.is_absolute() else (root / adapter_path).resolve())
        print(f"[infer] model={model_name} adapter={adapter} samples={len(samples)}", file=sys.stderr)
        predictions = generate_predictions(
            samples,
            root=root,
            model_name=model_name,
            adapter=adapter,
            fps=args.fps,
            max_frames=args.max_frames,
            max_new_tokens=args.max_new_tokens,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            quantization=args.quantization,
            device_map=args.device_map,
        )
        metadata["model"] = model_name
        metadata["adapter"] = adapter
        if args.save_predictions:
            save_path = _resolve_path(root, args.save_predictions)
            save_predictions(save_path, predictions, [str(s.get("id", "")) for s in samples])
            metadata["predictions_file"] = _display_path(save_path, root)

    report = evaluate_predictions(
        samples,
        predictions,
        split=_display_path(split_path, root),
        mode=mode,
        metadata=metadata,
        invalid_prediction_lines=invalid_lines,
    )

    output_path = _resolve_path(root, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_markdown(report))
    print(f"\nReport written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
