"""Tests for the long-video token budget planner (pure Python, no GPU)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen_video_decision.vlm import (  # noqa: E402
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_TEXT_RESERVE,
    MIN_FRAME_PIXELS,
    plan_video_budget,
    video_tokens_for,
)


class TestVideoTokens(unittest.TestCase):
    def test_formula(self):
        # 6 frames at 448x448 -> 6 * 200704 / 1568 = 768 tokens
        self.assertEqual(video_tokens_for(6, 200704), 768)
        self.assertEqual(video_tokens_for(4, 100352), 256)

    def test_plan_24min_fits_128k(self):
        for fps in (0.5, 1.0, 2.0):
            with self.subTest(fps=fps):
                plan = plan_video_budget(1440.0, fps=fps)
                self.assertLessEqual(plan["estimated_total_tokens"], DEFAULT_MAX_CONTEXT_TOKENS)
                self.assertGreaterEqual(plan["max_frames"], 4)
                self.assertEqual(plan["max_frames"] % 2, 0)
                self.assertLessEqual(plan["max_pixels"], 401408)
                self.assertGreaterEqual(plan["max_pixels"], plan["min_pixels"])

    def test_higher_fps_means_fewer_pixels_per_frame(self):
        p1 = plan_video_budget(1440.0, fps=1.0)
        p2 = plan_video_budget(1440.0, fps=2.0)
        self.assertGreater(p2["max_frames"], p1["max_frames"])
        self.assertLess(p2["max_pixels"], p1["max_pixels"])

    def test_small_budget_fits(self):
        plan = plan_video_budget(1440.0, fps=1.0, max_context_tokens=20000, text_reserve=2048)
        self.assertLessEqual(plan["estimated_total_tokens"], 20000)
        self.assertGreaterEqual(plan["max_frames"], 4)
        # The planner shrinks per-frame pixels (or drops frames) to stay in budget.
        self.assertLess(plan["max_pixels"], 401408)

    def test_impossible_budget_raises(self):
        # Budget of 2 tokens cannot fit even the minimum 4 frames.
        with self.assertRaises(ValueError):
            plan_video_budget(1440.0, fps=1.0, max_context_tokens=2050, text_reserve=2048)

    def test_short_video_keeps_requested_frames(self):
        plan = plan_video_budget(4.0, fps=2.0)
        self.assertEqual(plan["max_frames"], 8)
        self.assertAlmostEqual(plan["fps"], 2.0, places=3)
        self.assertEqual(plan["max_pixels"], 401408)

    def test_invalid_duration(self):
        with self.assertRaises(ValueError):
            plan_video_budget(0.0, fps=1.0)

    def test_text_reserve_used(self):
        plan = plan_video_budget(1440.0, fps=1.0, text_reserve=DEFAULT_TEXT_RESERVE)
        self.assertEqual(plan["text_reserve"], DEFAULT_TEXT_RESERVE)
        self.assertEqual(plan["estimated_total_tokens"], plan["estimated_video_tokens"] + DEFAULT_TEXT_RESERVE)

    def test_min_pixels_floor(self):
        plan = plan_video_budget(1440.0, fps=2.0)
        self.assertGreaterEqual(plan["min_pixels"], MIN_FRAME_PIXELS)
        self.assertGreaterEqual(plan["max_pixels"], MIN_FRAME_PIXELS)


if __name__ == "__main__":
    unittest.main()
