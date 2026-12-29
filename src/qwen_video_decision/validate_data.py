"""Validate generated samples, create stratified splits, and write a data report.

Usage:
    python -m qwen_video_decision.validate_data --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from .schema import TASKS, validate_sample


def load_samples(gen_dir: Path, tasks: list[str]) -> list[dict[str, Any]]:
    samples = []
    for task in tasks:
        path = gen_dir / f"{task}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"missing generated file: {path}")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
    return samples


def answer_label(answer: dict[str, Any]) -> str:
    task = answer["task"]
    if task == "structured_decision":
        t = answer["target"]
        return f"{t['color']}/{t['shape']}/{t['position']}"
    if task == "multiple_choice":
        return answer["answer"]
    if task == "content_review":
        return f"{answer['verdict']}/{answer['category']}"
    if task == "recommendation_ranking":
        return ">".join(answer["ranking"])
    return "?"


def validate_and_split(config_path: str | Path, project_root: str | Path | None = None, strict: bool = True) -> dict[str, Any]:
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    tasks = list(cfg.get("tasks", TASKS))
    paths = cfg["paths"]
    gen_dir = root / paths["generated"]
    split_dir = root / paths["splits"]
    report_dir = root / paths["reports"]
    split_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(gen_dir, tasks)
    errors: list[str] = []
    seen_ids: set[str] = set()
    video_paths: set[str] = set()
    for s in samples:
        sid = s.get("id", "<no-id>")
        if sid in seen_ids:
            errors.append(f"{sid}: duplicate id")
        seen_ids.add(sid)
        video_rel = s.get("video")
        if not isinstance(video_rel, str) or not video_rel:
            errors.append(f"{sid}: missing or invalid video path")
        else:
            video_path = root / video_rel
            if not video_path.exists():
                errors.append(f"{sid}: missing video {video_path}")
            else:
                video_paths.add(video_rel)
        for e in validate_sample(s):
            errors.append(f"{sid}: {e}")

    # stratified split per task
    ratios = cfg.get("split", {"train": 0.8, "val": 0.1, "test": 0.1})
    rng = random.Random(int(cfg.get("seed", 42)) + 7)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_task[s["task"]].append(s)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for task in tasks:
        items = by_task[task][:]
        rng.shuffle(items)
        n = len(items)
        if n < 3:
            raise ValueError(f"task {task} has only {n} samples; need at least 3 for train/val/test")
        n_val = max(1, min(n - 2, int(round(n * ratios.get("val", 0.1)))))
        n_test = max(1, min(n - 1 - n_val, int(round(n * ratios.get("test", 0.1)))))
        n_train = n - n_val - n_test
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    for name, rows in splits.items():
        rows.sort(key=lambda s: s["id"])
        with (split_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for s in rows:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    # report
    task_counts = Counter(s["task"] for s in samples)
    labels = {t: Counter(answer_label(s["answer"]) for s in samples if s["task"] == t) for t in tasks}
    lines = [
        "# Synthetic Video-Decision Data Report",
        "",
        f"- Total samples: {len(samples)}",
        f"- Validation errors: {len(errors)}",
        f"- Unique videos: {len(video_paths)}",
        "",
        "## Samples per task",
        "",
        "| task | total | train | val | test |",
        "|---|---|---|---|---|",
    ]
    for t in tasks:
        lines.append(
            f"| {t} | {task_counts[t]} | "
            f"{sum(1 for s in splits['train'] if s['task'] == t)} | "
            f"{sum(1 for s in splits['val'] if s['task'] == t)} | "
            f"{sum(1 for s in splits['test'] if s['task'] == t)} |"
        )
    lines += ["", "## Answer label distribution (top 10 per task)", ""]
    for t in tasks:
        lines.append(f"### {t}")
        lines.append("")
        for label, cnt in labels[t].most_common(10):
            lines.append(f"- `{label}`: {cnt}")
        lines.append("")
    if errors:
        lines += ["## Validation errors", ""] + [f"- {e}" for e in errors[:50]]
    report_path = report_dir / "data_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "total": len(samples),
        "errors": len(errors),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "task_counts": dict(task_counts),
        "report": str(report_path.relative_to(root)),
    }
    if errors and strict:
        raise ValueError(f"{len(errors)} validation errors; see {report_path}: {errors[:5]}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and split generated dataset")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--root", default=None)
    parser.add_argument("--no-strict", action="store_true", help="Do not fail on validation errors")
    args = parser.parse_args()
    try:
        summary = validate_and_split(args.config, args.root, strict=not args.no_strict)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
