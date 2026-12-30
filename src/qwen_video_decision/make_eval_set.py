"""Build a held-out scoring set and evaluate base vs LoRA checkpoints on it.

Steps:
1. Generate an independent synthetic eval set with a different seed
   (configs/eval_set.yaml -> data/eval_set/eval.jsonl + data/eval_videos/).
2. Run the base model (no adapter) and the LoRA adapter on the same eval set.
3. Print a comparison table (overall + per task) and save JSON reports.

Usage:
    python -m qwen_video_decision.make_eval_set            # generate eval set
    python -m qwen_video_decision.compare_eval --adapter outputs/qwen2.5-vl-3b-lora/final
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from .generate_data import generate
from .schema import TASKS


def build_eval_set(config: str = "configs/eval_set.yaml", root: str | None = None) -> dict[str, Any]:
    """Generate the independent eval set and merge it into one jsonl."""
    root_path = Path(root) if root else Path(__file__).resolve().parents[2]
    summary = generate(config, root_path)
    gen_dir = root_path / yaml.safe_load(Path(config).read_text(encoding="utf-8"))["paths"]["generated"]
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        path = gen_dir / f"{task}.jsonl"
        if path.exists():
            rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    rows.sort(key=lambda s: s["id"])
    out = gen_dir / "eval.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    summary["eval_jsonl"] = str(out.relative_to(root_path))
    summary["eval_total"] = len(rows)
    return summary


def _run(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def compare_eval(
    adapter: str,
    eval_split: str = "data/eval_set/eval.jsonl",
    root: str | None = None,
    max_new_tokens: int = 256,
    fps: float = 2.0,
    model: str = "Qwen/Qwen2.5-VL-3B-Instruct",
) -> dict[str, Any]:
    """Evaluate base model and adapter on the held-out set; return summary dict."""
    root_path = Path(root) if root else Path(__file__).resolve().parents[2]
    py = sys.executable
    env = {"PYTHONPATH": str(root_path / "src")}
    import os

    full_env = {**os.environ, **env}

    def run_eval(name: str, adapter_path: str | None) -> dict[str, Any]:
        out_json = root_path / "reports" / f"eval_{name}.json"
        preds = root_path / "reports" / f"predictions_{name}.jsonl"
        cmd = [py, "-m", "qwen_video_decision.evaluate", "--split", eval_split,
               "--model", model, "--output", str(out_json),
               "--save-predictions", str(preds), "--max-new-tokens", str(max_new_tokens),
               "--fps", str(fps), "--root", str(root_path)]
        if adapter_path:
            cmd += ["--adapter", adapter_path]
        print(f"\n=== evaluating {name} ===")
        subprocess.run(cmd, cwd=str(root_path), env=full_env, check=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    base_report = run_eval("base", None)
    lora_report = run_eval("lora", adapter)

    def summary(rep: dict[str, Any]) -> dict[str, Any]:
        overall = rep.get("overall", {})
        per_task = rep.get("per_task", {})
        return {
            "overall": {
                "n": overall.get("n"),
                "accuracy": overall.get("accuracy"),
                "schema_valid_rate": overall.get("schema_valid_rate"),
                "parse_error_rate": overall.get("parse_error_rate"),
                "macro_accuracy": overall.get("macro_accuracy"),
            },
            "per_task": {
                t: {
                    "accuracy": m.get("accuracy"),
                    "schema_valid_rate": m.get("schema_valid_rate"),
                    "parse_errors": m.get("parse_errors"),
                }
                for t, m in per_task.items()
            },
            "per_task_full": per_task,
        }

    comparison = {"eval_split": eval_split, "base": summary(base_report), "lora": summary(lora_report)}
    out_path = root_path / "reports" / "eval_comparison.json"
    out_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Comparison (held-out scoring set) ===")
    print(f"{'metric':<22}{'base':>10}{'lora':>10}{'delta':>10}")
    for key in ("accuracy", "schema_valid_rate", "parse_error_rate", "macro_accuracy"):
        b = comparison["base"]["overall"].get(key) or 0.0
        l = comparison["lora"]["overall"].get(key) or 0.0
        print(f"{key:<22}{b:>10.4f}{l:>10.4f}{l - b:>+10.4f}")
    print(f"\n{'task':<24}{'base acc':>10}{'lora acc':>10}{'delta':>10}")
    for task in TASKS:
        b = comparison["base"]["per_task"].get(task, {}).get("accuracy", 0.0) or 0.0
        l = comparison["lora"]["per_task"].get(task, {}).get("accuracy", 0.0) or 0.0
        print(f"{task:<24}{b:>10.4f}{l:>10.4f}{l - b:>+10.4f}")
    print(f"\nSaved comparison -> {out_path}")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Build held-out eval set and compare base vs LoRA")
    sub = parser.add_subparsers(dest="cmd")
    p_build = sub.add_parser("build", help="generate the independent eval set")
    p_build.add_argument("--config", default="configs/eval_set.yaml")
    p_build.add_argument("--root", default=None)
    p_cmp = sub.add_parser("compare", help="evaluate base and adapter on the eval set")
    p_cmp.add_argument("--adapter", required=True)
    p_cmp.add_argument("--eval-split", default="data/eval_set/eval.jsonl")
    p_cmp.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="base model id/path")
    p_cmp.add_argument("--root", default=None)
    args = parser.parse_args()
    if args.cmd == "build":
        print(json.dumps(build_eval_set(args.config, args.root), ensure_ascii=False, indent=2))
    elif args.cmd == "compare":
        compare_eval(args.adapter, args.eval_split, args.root, model=args.model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
