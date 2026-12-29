"""Unit tests for qwen_video_decision.schema (standard library unittest only).

Run from the project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qwen_video_decision.schema import validate_answer, validate_sample  # noqa: E402


def make_answer(kind: str, **overrides) -> dict:
    """Build a valid answer object for each task, with optional overrides."""
    if kind == "structured_decision":
        answer = {
            "task": kind,
            "decision": "select",
            "target": {"color": "red", "shape": "circle", "position": "left"},
            "confidence": 0.9,
            "reason": "画面左侧有一个红色圆形，与指令匹配。",
        }
    elif kind == "multiple_choice":
        answer = {
            "task": kind,
            "answer": "B",
            "confidence": 0.85,
            "reason": "视频中最后出现的图形是方形。",
        }
    elif kind == "content_review":
        answer = {
            "task": kind,
            "verdict": "approve",
            "category": "safe",
            "confidence": 0.95,
            "reason": "视频画面为正常安全内容，审核通过。",
        }
    elif kind == "recommendation_ranking":
        answer = {
            "task": kind,
            "ranking": ["C", "A", "D", "B"],
            "confidence": 0.88,
            "reason": "按评分从高到低排序，得到 C > A > D > B。",
        }
    else:
        raise ValueError(f"unknown task: {kind}")
    answer.update(overrides)
    return answer


def make_sample(kind: str, **overrides) -> dict:
    """Build a valid full dataset record for each task."""
    sample = {
        "id": f"{kind}_0000",
        "task": kind,
        "video": f"data/videos/{kind}_0000.mp4",
        "instruction": "请完成指定任务。",
        "answer": make_answer(kind),
        "meta": {"source": "synthetic", "group": f"{kind}_0000", "n_frames": 14},
    }
    if kind == "multiple_choice":
        sample["options"] = ["1个", "2个", "3个", "4个"]
    sample.update(overrides)
    return sample


class TestValidateAnswerValid(unittest.TestCase):
    def test_structured_decision_valid(self):
        self.assertEqual(validate_answer(make_answer("structured_decision")), [])

    def test_multiple_choice_valid(self):
        self.assertEqual(validate_answer(make_answer("multiple_choice")), [])

    def test_content_review_approve_safe_valid(self):
        answer = make_answer("content_review", verdict="approve", category="safe")
        self.assertEqual(validate_answer(answer), [])

    def test_content_review_reject_unsafe_valid(self):
        for category in ("violence", "spam", "privacy"):
            with self.subTest(category=category):
                answer = make_answer("content_review", verdict="reject", category=category)
                self.assertEqual(validate_answer(answer), [])

    def test_recommendation_ranking_valid(self):
        self.assertEqual(validate_answer(make_answer("recommendation_ranking")), [])

    def test_recommendation_ranking_three_items_valid(self):
        answer = make_answer("recommendation_ranking", ranking=["A", "B", "C"])
        self.assertEqual(validate_answer(answer), [])

    def test_confidence_boundaries_inclusive(self):
        for conf in (0, 0.0, 1, 1.0, 0.5):
            with self.subTest(confidence=conf):
                self.assertEqual(validate_answer(make_answer("multiple_choice", confidence=conf)), [])


class TestValidateAnswerInvalid(unittest.TestCase):
    def test_answer_not_dict(self):
        for value in (None, [], "{}", 1):
            with self.subTest(value=value):
                errors = validate_answer(value)
                self.assertIn("answer must be a JSON object", errors)

    def test_invalid_task(self):
        for task in ("unknown_task", "", None, 123):
            with self.subTest(task=task):
                errors = validate_answer(make_answer("multiple_choice", task=task))
                self.assertTrue(any(e.startswith("invalid task:") for e in errors), errors)

    def test_confidence_out_of_bounds(self):
        for conf in (-0.01, 1.01, 2, -1, 100):
            with self.subTest(confidence=conf):
                errors = validate_answer(make_answer("multiple_choice", confidence=conf))
                self.assertTrue(any("confidence must be a number in [0, 1]" in e for e in errors), errors)

    def test_confidence_wrong_type(self):
        for conf in ("0.5", None, True, False, [0.5]):
            with self.subTest(confidence=conf):
                errors = validate_answer(make_answer("multiple_choice", confidence=conf))
                self.assertTrue(any("confidence must be a number in [0, 1]" in e for e in errors), errors)

    def test_reason_missing_or_blank(self):
        for reason in (None, "", "   ", 123):
            with self.subTest(reason=reason):
                errors = validate_answer(make_answer("multiple_choice", reason=reason))
                self.assertIn("reason must be a non-empty string", errors)

    def test_structured_decision_bad_decision(self):
        errors = validate_answer(make_answer("structured_decision", decision="reject"))
        self.assertIn("structured_decision.decision must be 'select'", errors)

    def test_structured_decision_missing_or_bad_target(self):
        answer = make_answer("structured_decision")
        del answer["target"]
        self.assertIn("structured_decision.target must be an object", validate_answer(answer))
        for field, bad in (("color", "purple"), ("shape", "hexagon"), ("position", "top")):
            with self.subTest(field=field):
                target = {"color": "red", "shape": "circle", "position": "left", field: bad}
                errors = validate_answer(make_answer("structured_decision", target=target))
                self.assertTrue(any(e.startswith(f"target.{field} invalid:") for e in errors), errors)

    def test_multiple_choice_bad_answer(self):
        for value in ("E", "a", "", None, 1):
            with self.subTest(value=value):
                errors = validate_answer(make_answer("multiple_choice", answer=value))
                self.assertTrue(any(e.startswith("multiple_choice.answer invalid:") for e in errors), errors)

    def test_content_review_invalid_verdict_and_category(self):
        errors = validate_answer(make_answer("content_review", verdict="maybe", category="unknown"))
        self.assertTrue(any(e.startswith("content_review.verdict invalid:") for e in errors), errors)
        self.assertTrue(any(e.startswith("content_review.category invalid:") for e in errors), errors)

    def test_approve_requires_safe(self):
        for category in ("violence", "spam", "privacy"):
            with self.subTest(category=category):
                errors = validate_answer(make_answer("content_review", verdict="approve", category=category))
                self.assertIn("approve verdict requires category 'safe'", errors)

    def test_reject_cannot_be_safe(self):
        errors = validate_answer(make_answer("content_review", verdict="reject", category="safe"))
        self.assertIn("reject verdict cannot have category 'safe'", errors)

    def test_ranking_duplicates(self):
        errors = validate_answer(make_answer("recommendation_ranking", ranking=["A", "B", "A", "C"]))
        self.assertIn("ranking must contain unique item ids", errors)

    def test_ranking_duplicates_with_three_items(self):
        errors = validate_answer(make_answer("recommendation_ranking", ranking=["A", "A", "B"]))
        self.assertIn("ranking must contain unique item ids", errors)

    def test_ranking_too_short_or_wrong_type(self):
        for ranking in (["A", "B"], [], ["A"]):
            with self.subTest(ranking=ranking):
                errors = validate_answer(make_answer("recommendation_ranking", ranking=ranking))
                self.assertIn("ranking must contain 3 to 4 unique item ids", errors)
        for ranking in ("A>B>C", None, 3):
            with self.subTest(ranking=ranking):
                errors = validate_answer(make_answer("recommendation_ranking", ranking=ranking))
                self.assertTrue(
                    any(e.startswith("recommendation_ranking.ranking must be") for e in errors), errors
                )

    def test_ranking_non_string_items(self):
        errors = validate_answer(make_answer("recommendation_ranking", ranking=["A", "B", 3]))
        self.assertTrue(
            any(e.startswith("recommendation_ranking.ranking must be") for e in errors), errors
        )

    def test_ranking_too_long_and_unknown_ids(self):
        errors = validate_answer(make_answer("recommendation_ranking", ranking=["A", "B", "C", "D", "E"]))
        self.assertIn("ranking must contain 3 to 4 unique item ids", errors)
        errors = validate_answer(make_answer("recommendation_ranking", ranking=["A", "B", "X"]))
        self.assertIn("ranking items must be candidate ids A/B/C/D", errors)


class TestValidateSample(unittest.TestCase):
    def test_valid_samples_for_all_tasks(self):
        for task in (
            "structured_decision",
            "multiple_choice",
            "content_review",
            "recommendation_ranking",
        ):
            with self.subTest(task=task):
                self.assertEqual(validate_sample(make_sample(task)), [])

    def test_missing_top_level_fields(self):
        for key in ("id", "task", "video", "instruction", "answer"):
            with self.subTest(missing=key):
                sample = make_sample("multiple_choice")
                del sample[key]
                errors = validate_sample(sample)
                self.assertIn(f"missing field: {key}", errors)

    def test_missing_answer_returns_early(self):
        sample = make_sample("multiple_choice")
        del sample["answer"]
        errors = validate_sample(sample)
        self.assertIn("missing field: answer", errors)
        self.assertFalse(any(e.startswith("answer.") for e in errors), errors)

    def test_missing_answer_subfields(self):
        cases = [
            ("structured_decision", ("decision",)),
            ("structured_decision", ("target",)),
            ("multiple_choice", ("answer",)),
            ("content_review", ("verdict",)),
            ("content_review", ("category",)),
            ("recommendation_ranking", ("ranking",)),
        ]
        for task, fields in cases:
            for field in fields:
                with self.subTest(task=task, field=field):
                    sample = make_sample(task)
                    del sample["answer"][field]
                    errors = validate_sample(sample)
                    self.assertTrue(errors, "expected validation errors for missing answer field")
                    self.assertTrue(any(e.startswith("answer.") for e in errors), errors)

    def test_invalid_task_field(self):
        sample = make_sample("multiple_choice", task="not_a_task")
        errors = validate_sample(sample)
        self.assertTrue(any(e.startswith("invalid task field:") for e in errors), errors)

    def test_answer_task_mismatch(self):
        sample = make_sample("multiple_choice")
        sample["answer"] = make_answer("content_review")
        errors = validate_sample(sample)
        self.assertIn("answer.task does not match sample.task", errors)

    def test_instruction_blank_or_wrong_type(self):
        for instruction in ("", "   ", None, 42):
            with self.subTest(instruction=instruction):
                errors = validate_sample(make_sample("multiple_choice", instruction=instruction))
                self.assertIn("instruction must be a non-empty string", errors)

    def test_video_must_be_mp4_path(self):
        for video in ("data/videos/x.avi", "", None, 123):
            with self.subTest(video=video):
                errors = validate_sample(make_sample("multiple_choice", video=video))
                self.assertIn("video must be a relative .mp4 path", errors)

    def test_sample_with_invalid_answer_is_reported(self):
        sample = make_sample("multiple_choice")
        sample["answer"]["confidence"] = 1.5
        errors = validate_sample(sample)
        self.assertTrue(any(e.startswith("answer.confidence") for e in errors), errors)

    def test_meta_and_options_are_optional(self):
        sample = make_sample("structured_decision")
        sample.pop("meta", None)
        self.assertEqual(validate_sample(sample), [])


if __name__ == "__main__":
    unittest.main()
