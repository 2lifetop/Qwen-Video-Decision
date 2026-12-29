"""Data schema, constants and validation for the video-decision dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

TASKS = (
    "structured_decision",
    "multiple_choice",
    "content_review",
    "recommendation_ranking",
)

COLORS = ("red", "green", "blue", "yellow")
SHAPES = ("circle", "square", "triangle", "star")
POSITIONS = ("left", "center", "right")
VERDICTS = ("approve", "reject")
CATEGORIES = ("safe", "violence", "spam", "privacy")
OPTION_LETTERS = ("A", "B", "C", "D")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_answer(answer: Any) -> list[str]:
    """Return a list of validation errors for one answer object (empty = valid)."""
    errors: list[str] = []
    if not isinstance(answer, dict):
        return ["answer must be a JSON object"]

    task = answer.get("task")
    if task not in TASKS:
        errors.append(f"invalid task: {task!r}")
    conf = answer.get("confidence")
    if not _is_number(conf) or not (0.0 <= float(conf) <= 1.0):
        errors.append(f"confidence must be a number in [0, 1], got {conf!r}")
    reason = answer.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        errors.append("reason must be a non-empty string")

    if task == "structured_decision":
        if answer.get("decision") != "select":
            errors.append("structured_decision.decision must be 'select'")
        target = answer.get("target")
        if not isinstance(target, dict):
            errors.append("structured_decision.target must be an object")
        else:
            if target.get("color") not in COLORS:
                errors.append(f"target.color invalid: {target.get('color')!r}")
            if target.get("shape") not in SHAPES:
                errors.append(f"target.shape invalid: {target.get('shape')!r}")
            if target.get("position") not in POSITIONS:
                errors.append(f"target.position invalid: {target.get('position')!r}")
    elif task == "multiple_choice":
        if answer.get("answer") not in OPTION_LETTERS:
            errors.append(f"multiple_choice.answer invalid: {answer.get('answer')!r}")
    elif task == "content_review":
        if answer.get("verdict") not in VERDICTS:
            errors.append(f"content_review.verdict invalid: {answer.get('verdict')!r}")
        if answer.get("category") not in CATEGORIES:
            errors.append(f"content_review.category invalid: {answer.get('category')!r}")
        if answer.get("verdict") == "approve" and answer.get("category") != "safe":
            errors.append("approve verdict requires category 'safe'")
        if answer.get("verdict") == "reject" and answer.get("category") == "safe":
            errors.append("reject verdict cannot have category 'safe'")
    elif task == "recommendation_ranking":
        ranking = answer.get("ranking")
        if not isinstance(ranking, list) or not all(isinstance(x, str) for x in ranking):
            errors.append("recommendation_ranking.ranking must be a list of strings")
        else:
            if len(ranking) < 3 or len(ranking) > 4:
                errors.append("ranking must contain 3 to 4 unique item ids")
            if len(set(ranking)) != len(ranking):
                errors.append("ranking must contain unique item ids")
            if any(item not in OPTION_LETTERS for item in ranking):
                errors.append("ranking items must be candidate ids A/B/C/D")

    return errors


def validate_sample(sample: dict[str, Any]) -> list[str]:
    """Validate a full dataset record."""
    if not isinstance(sample, dict):
        return ["sample must be a JSON object"]
    errors: list[str] = []
    for key in ("id", "task", "video", "instruction", "answer"):
        if key not in sample:
            errors.append(f"missing field: {key}")
    if errors and any(e.startswith("missing field: answer") for e in errors):
        return errors
    if not isinstance(sample.get("id"), str) or not sample["id"].strip():
        errors.append("id must be a non-empty string")
    if sample.get("task") not in TASKS:
        errors.append(f"invalid task field: {sample.get('task')!r}")
    if not isinstance(sample.get("instruction"), str) or not sample["instruction"].strip():
        errors.append("instruction must be a non-empty string")
    video = sample.get("video")
    if (
        not isinstance(video, str)
        or not video.endswith(".mp4")
        or Path(video).is_absolute()
        or ".." in Path(video).parts
    ):
        errors.append("video must be a relative .mp4 path")
    ans_errors = validate_answer(sample.get("answer"))
    errors.extend(f"answer.{e}" for e in ans_errors)
    if isinstance(sample.get("answer"), dict) and sample["answer"].get("task") != sample.get("task"):
        errors.append("answer.task does not match sample.task")
    return errors
