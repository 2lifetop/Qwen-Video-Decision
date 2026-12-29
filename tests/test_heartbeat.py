"""Tests for heartbeat scheduling and ETA estimation in train.py."""

from __future__ import annotations

import os
import unittest

try:
    from qwen_video_decision import train as T
except Exception as exc:  # pragma: no cover - torch/transformers missing
    raise unittest.SkipTest(f"train module unavailable: {exc}")


class HeartbeatScheduleTests(unittest.TestCase):
    def test_default_first_is_60s_then_300s(self) -> None:
        self.assertEqual(T._heartbeat_schedule({}), (60.0, 300.0))

    def test_custom_first_and_interval(self) -> None:
        env = {"QVD_HEARTBEAT_FIRST_SECONDS": "45", "QVD_HEARTBEAT_SECONDS": "180"}
        self.assertEqual(T._heartbeat_schedule(env), (45.0, 180.0))

    def test_first_cannot_exceed_interval(self) -> None:
        env = {"QVD_HEARTBEAT_FIRST_SECONDS": "600", "QVD_HEARTBEAT_SECONDS": "300"}
        self.assertEqual(T._heartbeat_schedule(env), (300.0, 300.0))

    def test_disabled_when_interval_zero(self) -> None:
        self.assertIsNone(T._heartbeat_schedule({"QVD_HEARTBEAT_SECONDS": "0"}))

    def test_small_interval_keeps_first_small(self) -> None:
        # Tests / users wanting very frequent output: first follows the interval.
        self.assertEqual(T._heartbeat_schedule({"QVD_HEARTBEAT_SECONDS": "20"}), (20.0, 20.0))

    def test_empty_first_falls_back_to_default(self) -> None:
        env = {"QVD_HEARTBEAT_FIRST_SECONDS": "", "QVD_HEARTBEAT_SECONDS": "300"}
        self.assertEqual(T._heartbeat_schedule(env), (60.0, 300.0))


class EstimateEtaTests(unittest.TestCase):
    def test_micro_times_drive_eta_even_before_first_step(self) -> None:
        eta, basis = T._estimate_eta(
            elapsed=30.0, step=0, total_steps=100, micro=2, micro_total=800, micro_times=[15.0, 15.0]
        )
        self.assertEqual(basis, "micro")
        self.assertAlmostEqual(eta, (800 - 2) * 15.0)

    def test_recent_ten_microbatches_are_averaged(self) -> None:
        times = [100.0] * 5 + [10.0] * 10  # last 10 are all 10s
        eta, basis = T._estimate_eta(
            elapsed=100.0, step=1, total_steps=100, micro=15, micro_total=100, micro_times=times
        )
        self.assertEqual(basis, "micro")
        self.assertAlmostEqual(eta, 85 * 10.0)

    def test_falls_back_to_step_rate_without_micro_times(self) -> None:
        eta, basis = T._estimate_eta(
            elapsed=200.0, step=4, total_steps=100, micro=4, micro_total=100, micro_times=[]
        )
        self.assertEqual(basis, "step")
        self.assertAlmostEqual(eta, 200.0 / 4 * 96)

    def test_unknown_before_any_data(self) -> None:
        eta, basis = T._estimate_eta(
            elapsed=0.0, step=0, total_steps=100, micro=0, micro_total=100, micro_times=[]
        )
        self.assertIsNone(eta)
        self.assertEqual(basis, "none")

    def test_zero_remaining_microbatches(self) -> None:
        eta, basis = T._estimate_eta(
            elapsed=10.0, step=100, total_steps=100, micro=100, micro_total=100, micro_times=[10.0]
        )
        self.assertEqual(basis, "micro")
        self.assertEqual(eta, 0.0)

    def test_fmt_minutes_handles_hours(self) -> None:
        self.assertEqual(T._fmt_minutes(30), "30 秒")
        self.assertEqual(T._fmt_minutes(90), "1.5 分钟")
        self.assertEqual(T._fmt_minutes(7200), "2.0 小时")
        self.assertEqual(T._fmt_minutes(None), "?")


if __name__ == "__main__":
    unittest.main()
