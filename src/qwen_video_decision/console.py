"""Live console streaming helpers for Colab notebook cells.

In Google Colab a child process started with ``subprocess.run`` does not have
its stdout forwarded to the cell output while it is running (``python -u`` and
``flush=True`` in the child are not enough). The notebook cells therefore call
:func:`run_stream`, which reads the child's output line by line in the parent
and re-prints it with ``flush=True`` so progress appears immediately.

It also appends every line to a console log file and prints a ``[watch]`` line
when the child has been silent for ``tick`` seconds, so a long model download or
a slow first microbatch never looks like a hung cell.
"""

from __future__ import annotations

import pathlib
import subprocess
import threading
import time
from typing import Callable, Sequence

DEFAULT_LOG_PATH = "reports/colab_console.log"
DEFAULT_TICK_SECONDS = 60.0

Emit = Callable[[str], None]


def run_stream(
    cmd: Sequence[str],
    log_path: str | pathlib.Path = DEFAULT_LOG_PATH,
    tick: float = DEFAULT_TICK_SECONDS,
    emit: Emit | None = None,
) -> int:
    """Run ``cmd``, streaming its merged stdout/stderr line by line.

    Parameters
    ----------
    cmd:
        Command to run, e.g. ``[sys.executable, "-u", "-m", "pkg.mod"]``.
    log_path:
        Console log file; every line is appended with a timestamped header for
        the command. The parent directory is created if missing.
    tick:
        Seconds of child silence after which a ``[watch ...]`` line is printed.
        ``0`` disables the watcher.
    emit:
        Optional sink for output lines (defaults to ``print(..., flush=True)``);
        useful for tests and embedding.

    Returns
    -------
    int
        The child's exit code (always ``0``; non-zero raises ``RuntimeError``).
    """
    out: Emit = emit or (lambda text: print(text, end="", flush=True))
    out("$ " + " ".join(map(str, cmd)) + "\n")

    log_file = pathlib.Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    state = {"text": "", "at": started, "watch_at": started}
    stop = threading.Event()

    def _watch() -> None:
        while not stop.wait(min(5.0, max(0.2, float(tick)))):
            now = time.time()
            if now - state["at"] >= tick and now - state["watch_at"] >= tick:
                state["watch_at"] = now
                out(
                    f"[watch {time.strftime('%H:%M:%S')}] 子进程仍在运行 | "
                    f"已用 {(now - started) / 60:.1f} 分钟 | 已 {now - state['at']:.0f} 秒无新输出 | "
                    f"最近一行: {state['text'][:120] or '（暂无）'}\n"
                )

    with log_file.open("a", encoding="utf-8") as logf:
        logf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} $ {' '.join(map(str, cmd))}\n")
        logf.flush()
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        watcher: threading.Thread | None = None
        if tick and tick > 0:
            watcher = threading.Thread(target=_watch, daemon=True, name="qvd-console-watch")
            watcher.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                state["text"] = line.rstrip()
                state["at"] = time.time()
                out(line)
                logf.write(line)
                logf.flush()
            rc = proc.wait()
        finally:
            stop.set()
            if proc.stdout is not None:
                proc.stdout.close()
            if watcher is not None:
                watcher.join(timeout=1.0)
    if rc != 0:
        raise RuntimeError(f"命令失败（退出码 {rc}）；完整输出见 {log_file}")
    return rc
