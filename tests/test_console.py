"""Tests for qwen_video_decision.console.run_stream (live Colab output streaming)."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

from qwen_video_decision.console import run_stream


class RunStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.log = Path(self._tmp.name) / "console.log"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, code: str, tick: float = 0.0) -> tuple[int, list[tuple[float, str]]]:
        arrivals: list[tuple[float, str]] = []
        t0 = time.time()

        def emit(text: str) -> None:
            arrivals.append((time.time() - t0, text))

        rc = run_stream([sys.executable, "-u", "-c", code], log_path=self.log, tick=tick, emit=emit)
        return rc, arrivals

    def test_lines_are_streamed_before_child_exits(self) -> None:
        child = (
            "import time\n"
            "print('LINE-ONE', flush=True)\n"
            "time.sleep(0.8)\n"
            "print('LINE-TWO', flush=True)\n"
            "time.sleep(1.0)\n"
        )
        rc, arrivals = self._run(child)
        self.assertEqual(rc, 0)
        one = next(t for t, s in arrivals if s.strip() == "LINE-ONE")
        two = next(t for t, s in arrivals if s.strip() == "LINE-TWO")
        self.assertLess(one, 0.6, f"first line should arrive immediately, got {one:.2f}s")
        # LINE-TWO is printed at ~0.8s and the child lives until ~1.8s: it must
        # arrive before exit, not be buffered until the process finishes.
        self.assertGreater(two, 0.6, f"second line should arrive after the sleep, got {two:.2f}s")
        self.assertLess(two, 1.5, f"second line was buffered until exit, arrived at {two:.2f}s")

    def test_log_file_records_header_and_output(self) -> None:
        rc, _ = self._run("print('HELLO-LOG')")
        self.assertEqual(rc, 0)
        text = self.log.read_text(encoding="utf-8")
        self.assertIn("HELLO-LOG", text)
        self.assertIn("$ ", text)

    def test_watcher_prints_during_silence(self) -> None:
        child = "import time\nprint('START', flush=True)\ntime.sleep(1.2)\nprint('END', flush=True)\n"
        rc, arrivals = self._run(child, tick=0.4)
        self.assertEqual(rc, 0)
        watches = [s for _, s in arrivals if "[watch" in s]
        self.assertTrue(watches, "watcher should print while the child is silent")
        self.assertIn("START", watches[0])

    def test_stderr_is_merged_into_output(self) -> None:
        child = "import sys\nprint('ERR-LINE', file=sys.stderr)\n"
        rc, arrivals = self._run(child)
        self.assertEqual(rc, 0)
        self.assertTrue(any("ERR-LINE" in s for _, s in arrivals))

    def test_nonzero_exit_raises_with_code_and_log_path(self) -> None:
        child = "import sys\nprint('BOOM')\nsys.exit(3)\n"
        with self.assertRaises(RuntimeError) as ctx:
            self._run(child)
        self.assertIn("退出码 3", str(ctx.exception))
        self.assertIn("console.log", str(ctx.exception))

    def test_tick_zero_disables_watcher(self) -> None:
        child = "import time\nprint('QUIET', flush=True)\ntime.sleep(0.6)\n"
        rc, arrivals = self._run(child, tick=0)
        self.assertEqual(rc, 0)
        self.assertFalse(any("[watch" in s for _, s in arrivals))


if __name__ == "__main__":
    unittest.main()
