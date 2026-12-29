"""Tests for qwen_video_decision.eval_report (offline comparison/error/curve helpers)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from qwen_video_decision import eval_report as R


def _report(per_task_acc: dict[str, float], overall_acc: float, adapter: str | None) -> dict:
    per_task = {
        t: {"n": 10, "accuracy": acc, "schema_valid_rate": 1.0, "parse_errors": 0}
        for t, acc in per_task_acc.items()
    }
    return {
        "mode": "model",
        "split": "data/eval_set/eval.jsonl",
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "adapter": adapter,
        "num_samples": 40,
        "overall": {
            "n": 40,
            "accuracy": overall_acc,
            "macro_accuracy": sum(per_task_acc.values()) / len(per_task_acc),
            "schema_valid_rate": 1.0,
            "parse_error_rate": 0.0,
        },
        "per_task": per_task,
    }


BASE = _report(
    {"structured_decision": 0.4, "multiple_choice": 0.0, "content_review": 0.9, "recommendation_ranking": 0.0},
    0.325,
    None,
)
LORA = _report(
    {"structured_decision": 0.95, "multiple_choice": 0.6, "content_review": 1.0, "recommendation_ranking": 0.9},
    0.8625,
    "outputs/run/final",
)


class CompareTests(unittest.TestCase):
    def test_overall_and_per_task_deltas(self) -> None:
        cmp = R.compare_reports(BASE, LORA)
        self.assertEqual(cmp["n"], 40)
        self.assertAlmostEqual(cmp["overall"]["accuracy"]["delta"], 0.8625 - 0.325)
        self.assertAlmostEqual(cmp["overall"]["macro_accuracy"]["delta"], (0.95 + 0.6 + 1.0 + 0.9) / 4 - (0.4 + 0.0 + 0.9 + 0.0) / 4)
        self.assertAlmostEqual(cmp["per_task"]["multiple_choice"]["delta"], 0.6)
        self.assertAlmostEqual(cmp["per_task"]["content_review"]["delta"], 0.1)
        self.assertEqual(cmp["per_task"]["structured_decision"]["n"], 10)
        self.assertEqual(cmp["lora"]["adapter"], "outputs/run/final")

    def test_markdown_contains_tables_and_labels(self) -> None:
        md = R.render_comparison_markdown(R.compare_reports(BASE, LORA))
        self.assertIn("基座 vs LoRA", md)
        self.assertIn("准确率（全部样本）", md)
        self.assertIn("+0.5375", md)  # accuracy delta
        self.assertIn("多选问答", md)
        self.assertIn("推荐排序", md)

    def test_missing_metric_becomes_unknown_not_crash(self) -> None:
        base = {"overall": {"accuracy": 0.5}, "per_task": {}, "num_samples": 4}
        lora = {"overall": {"accuracy": 0.75}, "per_task": {"multiple_choice": {"n": 4, "accuracy": 0.75}}}
        cmp = R.compare_reports(base, lora)
        self.assertIsNone(cmp["overall"]["schema_valid_rate"]["delta"])
        self.assertAlmostEqual(cmp["overall"]["accuracy"]["delta"], 0.25)
        md = R.render_comparison_markdown(cmp)
        self.assertIn("?", md)

    def test_save_comparison_writes_json_and_md(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            j, m = Path(td) / "cmp.json", Path(td) / "cmp.md"
            R.save_comparison(R.compare_reports(BASE, LORA), j, m)
            self.assertEqual(json.loads(j.read_text(encoding="utf-8"))["n"], 40)
            self.assertIn("基座", m.read_text(encoding="utf-8"))


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        base_ans = {"confidence": 0.9, "reason": "理由"}
        samples = [
            {"id": "mc_0", "task": "multiple_choice", "instruction": "q0",
             "answer": {**base_ans, "task": "multiple_choice", "answer": "A"}, "meta": {"question_type": "first_color"}},
            {"id": "mc_1", "task": "multiple_choice", "instruction": "q1",
             "answer": {**base_ans, "task": "multiple_choice", "answer": "B"}, "meta": {"question_type": "count_shape"}},
            {"id": "mc_2", "task": "multiple_choice", "instruction": "q2",
             "answer": {**base_ans, "task": "multiple_choice", "answer": "C"}, "meta": {"question_type": "first_color"}},
            {"id": "rk_0", "task": "recommendation_ranking", "instruction": "r0",
             "answer": {**base_ans, "task": "recommendation_ranking", "ranking": ["A", "B", "C"]}, "meta": {"rule": "price_asc"}},
            {"id": "rv_0", "task": "content_review", "instruction": "v0",
             "answer": {**base_ans, "task": "content_review", "verdict": "reject", "category": "spam"}, "meta": {"category": "spam"}},
            {"id": "sd_0", "task": "structured_decision", "instruction": "s0",
             "answer": {**base_ans, "task": "structured_decision", "decision": "select",
                        "target": {"color": "red", "shape": "star", "position": "left"}},
             "meta": {"occluder": True}},
        ]
        self.split = self.dir / "eval.jsonl"
        self.split.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8")
        preds = {
            "mc_0": json.dumps({**base_ans, "task": "multiple_choice", "answer": "A"}),  # correct
            "mc_1": json.dumps({**base_ans, "task": "multiple_choice", "answer": "A"}),  # wrong (count_shape)
            "mc_2": "not json",                                     # parse error (first_color)
            "rk_0": json.dumps({**base_ans, "task": "recommendation_ranking", "ranking": ["A", "B", "C"]}),  # correct
            "rv_0": json.dumps({**base_ans, "task": "content_review", "verdict": "approve", "category": "safe"}),  # wrong (spam)
            "sd_0": json.dumps({**base_ans, "task": "structured_decision", "decision": "select",
                                "target": {"color": "red", "shape": "star", "position": "left"}}),  # correct
        }
        self.preds = self.dir / "preds.jsonl"
        self.preds.write_text(
            "\n".join(json.dumps({"id": k, "prediction": v}, ensure_ascii=False) for k, v in preds.items()) + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_counts_by_task_and_subtype(self) -> None:
        err = R.analyze_errors(self.split, self.preds, max_examples=10)
        self.assertEqual(err["n"], 6)
        self.assertEqual(err["correct"], 3)
        self.assertEqual(err["wrong"], 3)
        self.assertEqual(err["by_task"]["multiple_choice"], {"label": "多选问答", "total": 3, "wrong": 2, "accuracy": 1 / 3})
        self.assertEqual(err["by_task"]["content_review"]["wrong"], 1)
        mc = {r["subtype"]: r for r in err["by_subtype"]["multiple_choice"]}
        self.assertEqual(mc["first_color"]["wrong"], 1)   # mc_2 parse error
        self.assertEqual(mc["first_color"]["total"], 2)
        self.assertEqual(mc["count_shape"]["wrong"], 1)
        self.assertEqual(mc["count_shape"]["total"], 1)
        self.assertEqual(err["by_subtype"]["content_review"][0]["subtype"], "spam")
        self.assertEqual(err["by_subtype"]["structured_decision"][0]["subtype"], "有遮挡")

    def test_examples_include_gold_prediction_and_parse_error(self) -> None:
        err = R.analyze_errors(self.split, self.preds, max_examples=10)
        ids = [e["id"] for e in err["examples"]]
        self.assertEqual(ids, ["mc_1", "mc_2", "rv_0"])
        mc2 = next(e for e in err["examples"] if e["id"] == "mc_2")
        self.assertEqual(mc2["prediction"], "not json")
        self.assertIsNotNone(mc2["parse_error"])
        self.assertIn('"answer": "B"', next(e for e in err["examples"] if e["id"] == "mc_1")["gold"])

    def test_max_examples_limits_examples(self) -> None:
        err = R.analyze_errors(self.split, self.preds, max_examples=1)
        self.assertEqual(len(err["examples"]), 1)
        self.assertEqual(err["wrong"], 3)

    def test_markdown_lists_tables_and_examples(self) -> None:
        md = R.render_errors_markdown(R.analyze_errors(self.split, self.preds, max_examples=2))
        self.assertIn("错题分析", md)
        self.assertIn("多选问答", md)
        self.assertIn("first_color", md)
        self.assertIn("错题示例", md)
        self.assertIn("标准答案", md)

    def test_sample_subtype_mapping(self) -> None:
        self.assertEqual(R.sample_subtype({"task": "multiple_choice", "meta": {"question_type": "last_shape"}}), "last_shape")
        self.assertEqual(R.sample_subtype({"task": "recommendation_ranking", "meta": {"rule": "price_desc"}}), "price_desc")
        self.assertEqual(R.sample_subtype({"task": "content_review", "meta": {"category": "privacy"}}), "privacy")
        self.assertEqual(R.sample_subtype({"task": "structured_decision", "meta": {"occluder": False}}), "无遮挡")
        self.assertEqual(R.sample_subtype({"task": "unknown", "meta": {}}), "未知")


class ValCurveTests(unittest.TestCase):
    def test_curve_extracts_val_loss_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "train_log.jsonl"
            rows = [
                {"step": 1, "loss": 0.5, "lr": 1e-4},
                {"step": 25, "val_loss": 0.2, "best_val_loss": 0.2, "lr": 9e-5},
                {"step": 50, "val_loss": 0.1, "best_val_loss": 0.1, "lr": 8e-5},
                {"heartbeat": True, "step": 60},
                "not json",
            ]
            p.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            curve = R.val_curve(p)
            self.assertEqual([c["step"] for c in curve], [25, 50])
            self.assertEqual(curve[0]["val_loss"], 0.2)
            self.assertEqual(curve[1]["best_val_loss"], 0.1)

    def test_missing_file_returns_empty_and_renders_note(self) -> None:
        self.assertEqual(R.val_curve("/nonexistent/train_log.jsonl"), [])
        md = R.render_curve_markdown([])
        self.assertIn("还没有 val_loss", md)

    def test_curve_markdown_marks_best_step(self) -> None:
        curve = [
            {"step": 25, "val_loss": 0.2, "best_val_loss": 0.2, "lr": 9e-5},
            {"step": 50, "val_loss": 0.1, "best_val_loss": 0.1, "lr": 8e-5},
            {"step": 75, "val_loss": 0.12, "best_val_loss": 0.1, "lr": 7e-5},
        ]
        md = R.render_curve_markdown(curve)
        self.assertIn("最优验证步: `50`", md)
        self.assertIn("9.00e-05", md)
        self.assertIn("先降后升", md)


class CliTests(unittest.TestCase):
    def test_cli_compare_runs_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base, lora = d / "b.json", d / "l.json"
            base.write_text(json.dumps(BASE), encoding="utf-8")
            lora.write_text(json.dumps(LORA), encoding="utf-8")
            out_j, out_m = d / "cmp.json", d / "cmp.md"
            rc = R.main(["compare", "--base", str(base), "--lora", str(lora), "--out-json", str(out_j), "--out-md", str(out_m)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_j.is_file() and out_m.is_file())


if __name__ == "__main__":
    unittest.main()
