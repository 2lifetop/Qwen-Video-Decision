"""Post-training evaluation report helpers (offline, stdlib only).

Used by the Colab notebook's "训练效果测试" cell and available from the CLI:

    python -m qwen_video_decision.eval_report compare \
        --base reports/eval_base_colab.json --lora reports/eval_lora_colab.json
    python -m qwen_video_decision.eval_report errors \
        --split data/eval_set/eval.jsonl --predictions reports/predictions_lora_colab.jsonl
    python -m qwen_video_decision.eval_report curve \
        --train-log outputs/qwen2.5-vl-3b-lora-v2/train_log.jsonl

What it produces:
* **compare**: base-vs-LoRA table (overall + per task) with deltas, as Markdown/JSON.
* **errors**: wrong-answer breakdown by task and by subtype (question_type / rule /
  review category / occluder) plus a few concrete wrong examples with gold vs prediction.
* **curve**: validation-loss curve from ``train_log.jsonl`` to spot overfitting.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:  # package import: python -m qwen_video_decision.eval_report
    from .evaluate import evaluate_predictions, load_predictions, load_samples, parse_prediction
except ImportError:  # direct script execution
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qwen_video_decision.evaluate import (  # type: ignore[no-redef]
        evaluate_predictions,
        load_predictions,
        load_samples,
        parse_prediction,
    )

TASK_ORDER: tuple[str, ...] = (
    "structured_decision",
    "multiple_choice",
    "content_review",
    "recommendation_ranking",
)
TASK_LABELS: dict[str, str] = {
    "structured_decision": "结构化决策",
    "multiple_choice": "多选问答",
    "content_review": "内容审核",
    "recommendation_ranking": "推荐排序",
}
OVERALL_METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "准确率（全部样本）"),
    ("macro_accuracy", "四任务宏平均准确率"),
    ("schema_valid_rate", "JSON 格式合法率"),
    ("parse_error_rate", "解析失败率"),
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def load_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _fmt(value: Any) -> str:
    return f"{float(value):.4f}" if _is_num(value) else "?"


def _fmt_delta(value: Any) -> str:
    return f"{float(value):+.4f}" if _is_num(value) else "?"


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _truncate(text: str, limit: int = 500) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "…"


# ---------------------------------------------------------------------------
# Base vs LoRA comparison
# ---------------------------------------------------------------------------
def compare_reports(base_report: dict[str, Any], lora_report: dict[str, Any]) -> dict[str, Any]:
    """Build a base-vs-LoRA comparison from two ``evaluate`` reports."""
    b_over = base_report.get("overall") or {}
    l_over = lora_report.get("overall") or {}
    overall: dict[str, dict[str, Any]] = {}
    for key, label in OVERALL_METRICS:
        b, l = b_over.get(key), l_over.get(key)
        overall[key] = {
            "label": label,
            "base": b,
            "lora": l,
            "delta": (l - b) if _is_num(b) and _is_num(l) else None,
        }

    b_tasks = base_report.get("per_task") or {}
    l_tasks = lora_report.get("per_task") or {}
    per_task: dict[str, dict[str, Any]] = {}
    for task in TASK_ORDER:
        if task not in b_tasks and task not in l_tasks:
            continue
        bt = b_tasks.get(task) or {}
        lt = l_tasks.get(task) or {}
        ba, la = bt.get("accuracy"), lt.get("accuracy")
        per_task[task] = {
            "label": TASK_LABELS.get(task, task),
            "n": lt.get("n") if lt.get("n") is not None else bt.get("n"),
            "base_accuracy": ba,
            "lora_accuracy": la,
            "delta": (la - ba) if _is_num(ba) and _is_num(la) else None,
        }

    n = lora_report.get("num_samples")
    if n is None:
        n = base_report.get("num_samples")
    return {
        "n": n,
        "overall": overall,
        "per_task": per_task,
        "base": {
            "model": base_report.get("model"),
            "adapter": base_report.get("adapter"),
            "split": base_report.get("split"),
        },
        "lora": {
            "model": lora_report.get("model"),
            "adapter": lora_report.get("adapter"),
            "split": lora_report.get("split"),
        },
    }


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    overall = comparison.get("overall") or {}
    per_task = comparison.get("per_task") or {}
    base_info = comparison.get("base") or {}
    lora_info = comparison.get("lora") or {}
    lines = ["# 基座 vs LoRA 评测对比（独立评分集）", ""]
    n = comparison.get("n")
    lines.append(f"- 样本数: {n if n is not None else '?'}")
    if base_info.get("model"):
        lines.append(f"- 基座模型: `{base_info['model']}`（不加载 LoRA）")
    if base_info.get("adapter"):
        lines.append(f"- 基座 adapter: `{base_info['adapter']}`")
    if lora_info.get("adapter"):
        lines.append(f"- LoRA adapter: `{lora_info['adapter']}`")
    if base_info.get("split"):
        lines.append(f"- 评分集: `{base_info['split']}`")
    lines += [
        "",
        "## 总体",
        "",
        "| 指标 | 基座 | LoRA | 提升（LoRA - 基座） |",
        "|---|---:|---:|---:|",
    ]
    for key, item in overall.items():
        lines.append(
            f"| {item.get('label', key)} | {_fmt(item.get('base'))} | "
            f"{_fmt(item.get('lora'))} | {_fmt_delta(item.get('delta'))} |"
        )
    lines += [
        "",
        "## 分任务",
        "",
        "| 任务 | 样本数 | 基座准确率 | LoRA 准确率 | 提升 |",
        "|---|---:|---:|---:|---:|",
    ]
    for task, item in per_task.items():
        lines.append(
            f"| {item.get('label', task)} (`{task}`) | "
            f"{item.get('n') if item.get('n') is not None else '?'} | "
            f"{_fmt(item.get('base_accuracy'))} | {_fmt(item.get('lora_accuracy'))} | "
            f"{_fmt_delta(item.get('delta'))} |"
        )
    lines += [
        "",
        "- accuracy：全部样本的微平均准确率；macro_accuracy：四个任务准确率的等权平均。",
        "- schema_valid_rate：输出 JSON 通过结构校验的比例；parse_error_rate：无法解析为 JSON 的比例。",
        "- 各任务主指标：结构化决策 = color + shape + position 全对；多选问答 = 选项字母一致；"
        "内容审核 = verdict 与 category 同时正确；推荐排序 = 完整排序列表完全一致。",
    ]
    return "\n".join(lines).rstrip() + "\n"


def save_comparison(
    comparison: dict[str, Any],
    json_path: str | Path | None = None,
    md_path: str | Path | None = None,
) -> None:
    if json_path:
        p = Path(json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if md_path:
        p = Path(md_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_comparison_markdown(comparison), encoding="utf-8")


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
def sample_subtype(sample: dict[str, Any]) -> str:
    """Sub-category label used to break down errors within a task."""
    task = sample.get("task")
    meta = sample.get("meta") or {}
    if task == "multiple_choice":
        return str(meta.get("question_type") or "未知题型")
    if task == "recommendation_ranking":
        return str(meta.get("rule") or "未知规则")
    if task == "content_review":
        return str(meta.get("category") or "未知类别")
    if task == "structured_decision":
        return "有遮挡" if meta.get("occluder") else "无遮挡"
    return "未知"


def analyze_errors(
    eval_split: str | Path,
    predictions_path: str | Path,
    max_examples: int = 8,
) -> dict[str, Any]:
    """Score saved predictions and summarise wrong answers by task/subtype."""
    samples = load_samples(eval_split)
    preds, stats = load_predictions(predictions_path)
    report = evaluate_predictions(samples, preds, split=str(eval_split), mode="predictions")
    details = report["details"]
    by_id = {str(s.get("id", "")): s for s in samples}

    task_total: Counter[str] = Counter()
    task_wrong: Counter[str] = Counter()
    sub_total: dict[str, Counter[str]] = defaultdict(Counter)
    sub_wrong: dict[str, Counter[str]] = defaultdict(Counter)
    for s in samples:
        t = str(s.get("task"))
        task_total[t] += 1
        sub_total[t][sample_subtype(s)] += 1

    wrong_details = [d for d in details if not d["correct"]]
    for d in wrong_details:
        t = str(d["task"])
        task_wrong[t] += 1
        sub_wrong[t][sample_subtype(by_id.get(d["id"], {}))] += 1

    by_task: dict[str, dict[str, Any]] = {}
    for task in TASK_ORDER:
        total = task_total.get(task, 0)
        if not total:
            continue
        wrong = task_wrong.get(task, 0)
        by_task[task] = {
            "label": TASK_LABELS.get(task, task),
            "total": total,
            "wrong": wrong,
            "accuracy": (total - wrong) / total,
        }

    by_subtype: dict[str, list[dict[str, Any]]] = {}
    for task in TASK_ORDER:
        if not sub_total.get(task):
            continue
        rows: list[dict[str, Any]] = []
        for sub in sorted(sub_total[task]):
            total = sub_total[task][sub]
            wrong = sub_wrong.get(task, {}).get(sub, 0)
            rows.append(
                {"subtype": sub, "total": total, "wrong": wrong, "accuracy": (total - wrong) / total}
            )
        by_subtype[task] = rows

    examples: list[dict[str, Any]] = []
    for d in wrong_details[:max_examples]:
        sample = by_id.get(d["id"], {})
        raw = preds.get(d["id"])
        parsed, err = parse_prediction(raw)
        if parsed is not None:
            pred_text = json.dumps(parsed, ensure_ascii=False)
        elif raw is None:
            pred_text = ""
        else:
            pred_text = str(raw)
        examples.append(
            {
                "id": d["id"],
                "task": d["task"],
                "label": TASK_LABELS.get(d["task"], d["task"]),
                "subtype": sample_subtype(sample),
                "instruction": sample.get("instruction", ""),
                "gold": json.dumps(sample.get("answer"), ensure_ascii=False),
                "prediction": pred_text,
                "parse_error": d.get("parse_error") or err,
            }
        )

    return {
        "n": len(samples),
        "correct": len(samples) - len(wrong_details),
        "wrong": len(wrong_details),
        "accuracy": report["overall"]["accuracy"],
        "by_task": by_task,
        "by_subtype": by_subtype,
        "examples": examples,
        "invalid_lines": stats.get("invalid_lines", 0),
        "duplicate_ids": stats.get("duplicate_ids", 0),
    }


def render_errors_markdown(err: dict[str, Any]) -> str:
    lines = ["# 错题分析（LoRA，独立评分集）", ""]
    lines.append(
        f"- 样本数: {err.get('n', '?')} | 正确: {err.get('correct', '?')} | "
        f"错误: {err.get('wrong', '?')} | 准确率: {_fmt(err.get('accuracy'))}"
    )
    if err.get("invalid_lines") or err.get("duplicate_ids"):
        lines.append(
            f"- 预测文件问题行: {err.get('invalid_lines', 0)}；重复 id: {err.get('duplicate_ids', 0)}"
        )
    lines += [
        "",
        "## 按任务",
        "",
        "| 任务 | 错误 / 总数 | 错误率 | 准确率 |",
        "|---|---:|---:|---:|",
    ]
    for task, item in (err.get("by_task") or {}).items():
        total = item.get("total") or 0
        wrong = item.get("wrong") or 0
        rate = (wrong / total) if total else 0.0
        lines.append(
            f"| {item.get('label', task)} (`{task}`) | {wrong} / {total} | {rate:.1%} | "
            f"{_fmt(item.get('accuracy'))} |"
        )
    lines += [
        "",
        "## 按题型 / 排序规则 / 审核类别 / 遮挡",
        "",
        "| 任务 | 子类型 | 错误 / 总数 | 错误率 |",
        "|---|---|---:|---:|",
    ]
    for task, rows in (err.get("by_subtype") or {}).items():
        label = TASK_LABELS.get(task, task)
        for row in rows:
            total = row.get("total") or 0
            wrong = row.get("wrong") or 0
            rate = (wrong / total) if total else 0.0
            lines.append(
                f"| {label} | {_md_escape(row.get('subtype'))} | {wrong} / {total} | {rate:.1%} |"
            )
    lines += ["", "## 错题示例", ""]
    examples = err.get("examples") or []
    if not examples:
        lines.append("（没有错题）")
    for i, ex in enumerate(examples, 1):
        lines.append(f"### {i}. `{ex.get('id', '')}` · {ex.get('label', '')} · `{ex.get('subtype', '')}`")
        lines.append("")
        lines.append(f"- 指令: {_md_escape(ex.get('instruction', ''))}")
        lines.append(f"- 标准答案: `{_md_escape(_truncate(ex.get('gold', ''), 500))}`")
        lines.append(f"- 模型输出: `{_md_escape(_truncate(ex.get('prediction', ''), 500))}`")
        if ex.get("parse_error"):
            lines.append(f"- 解析错误: {ex['parse_error']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_errors(err: dict[str, Any], md_path: str | Path | None = None) -> None:
    if md_path:
        p = Path(md_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_errors_markdown(err), encoding="utf-8")


# ---------------------------------------------------------------------------
# Validation-loss curve
# ---------------------------------------------------------------------------
def val_curve(train_log: str | Path) -> list[dict[str, Any]]:
    """Return ``[{step, val_loss, best_val_loss, lr}]`` from train_log.jsonl."""
    path = Path(train_log)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("val_loss") is not None:
            rows.append(
                {
                    "step": rec.get("step"),
                    "val_loss": rec.get("val_loss"),
                    "best_val_loss": rec.get("best_val_loss"),
                    "lr": rec.get("lr"),
                }
            )
    return rows


def render_curve_markdown(curve: list[dict[str, Any]]) -> str:
    lines = ["# 验证集 loss 曲线", ""]
    if not curve:
        lines.append("（训练日志中还没有 val_loss 记录：训练到第一个 `eval_steps` 后才会出现）")
        return "\n".join(lines).rstrip() + "\n"
    lines += [
        "| 步数 | val_loss | 历史最优 val_loss | 学习率 |",
        "|---:|---:|---:|---:|",
    ]
    for row in curve:
        lr = row.get("lr")
        lr_txt = f"{float(lr):.2e}" if _is_num(lr) else "?"
        lines.append(
            f"| {row.get('step', '?')} | {_fmt(row.get('val_loss'))} | "
            f"{_fmt(row.get('best_val_loss'))} | {lr_txt} |"
        )
    best = min(
        (r for r in curve if _is_num(r.get("val_loss"))),
        key=lambda r: float(r["val_loss"]),
        default=None,
    )
    if best is not None:
        lines += [
            "",
            f"- 最优验证步: `{best.get('step')}`（val_loss = {_fmt(best.get('val_loss'))}）",
        ]
    lines += [
        "- 判断过拟合：val_loss 先降后进入平台期属正常；若明显先降后升，说明开始过拟合。",
        "- `final/` 默认复制自验证最优的 `best/`（不是最后一个 epoch 的权重），所以评测 `final` 就是评最优权重；"
        "想对比最后一个 checkpoint，可把 `--adapter` 指向 `outputs/<运行名>/checkpoint-<步数>`。",
    ]
    return "\n".join(lines).rstrip() + "\n"


def save_curve(curve: list[dict[str, Any]], md_path: str | Path | None = None) -> None:
    if md_path:
        p = Path(md_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_curve_markdown(curve), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline evaluation comparison, error analysis and val curve")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="compare base and LoRA evaluate reports")
    p_cmp.add_argument("--base", required=True)
    p_cmp.add_argument("--lora", required=True)
    p_cmp.add_argument("--out-json", default=None)
    p_cmp.add_argument("--out-md", default=None)

    p_err = sub.add_parser("errors", help="wrong-answer breakdown from saved predictions")
    p_err.add_argument("--split", default="data/eval_set/eval.jsonl")
    p_err.add_argument("--predictions", required=True)
    p_err.add_argument("--max-examples", type=int, default=8)
    p_err.add_argument("--out-md", default=None)

    p_curve = sub.add_parser("curve", help="render validation-loss curve from train_log.jsonl")
    p_curve.add_argument("--train-log", required=True)
    p_curve.add_argument("--out-md", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "compare":
        comparison = compare_reports(load_json(args.base), load_json(args.lora))
        save_comparison(comparison, args.out_json, args.out_md)
        print(render_comparison_markdown(comparison))
    elif args.cmd == "errors":
        err = analyze_errors(args.split, args.predictions, max_examples=args.max_examples)
        save_errors(err, args.out_md)
        print(render_errors_markdown(err))
    else:
        curve = val_curve(args.train_log)
        save_curve(curve, args.out_md)
        print(render_curve_markdown(curve))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
