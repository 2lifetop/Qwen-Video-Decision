"""Tiny local web dashboard for watching training progress.

Usage:
    python -m qwen_video_decision.dashboard [--port 8765] [--open]

Serves a single Chinese-language page at http://127.0.0.1:8765/ that polls
/api/status every few seconds and shows a progress bar, loss curve, ETA and
the latest log lines.  Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RUN = "outputs/qwen2.5-vl-3b-lora"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


def collect_status(root: Path, run_dir: Path) -> dict[str, Any]:
    """Build the dashboard status payload from config + logs + state file."""
    tcfg = yaml.safe_load((root / "configs" / "train.yaml").read_text(encoding="utf-8"))
    tr = tcfg.get("train", {})
    epochs = int(tr.get("num_train_epochs", 1))
    batch = int(tr.get("per_device_train_batch_size", 1))
    accum = int(tr.get("gradient_accumulation_steps", 8))

    train_split = root / "data" / "splits" / "train.jsonl"
    n_train = 0
    try:
        with train_split.open(encoding="utf-8") as fh:
            n_train = sum(1 for line in fh if line.strip())
    except OSError:
        pass
    steps_per_epoch = math.ceil(math.ceil(n_train / max(1, batch)) / max(1, accum)) if n_train else 0
    total_steps = steps_per_epoch * epochs

    state = _read_json(run_dir / "state.json")
    log_path = run_dir / "train_log.jsonl"
    rows = _read_jsonl(log_path)
    log_mtime = log_path.stat().st_mtime if log_path.exists() else None

    history: list[dict[str, Any]] = []
    by_step: dict[int, dict[str, Any]] = {}
    for row in rows:
        step = int(row.get("step", 0))
        entry = by_step.setdefault(step, {"step": step})
        if "loss" in row:
            entry["loss"] = row["loss"]
            entry["elapsed_s"] = row.get("elapsed_s")
            entry["epoch"] = row.get("epoch")
        if "val_loss" in row:
            entry["val_loss"] = row["val_loss"]
    history = [by_step[s] for s in sorted(by_step)]

    step = int(state.get("step", 0)) if state else (max(by_step) if by_step else 0)
    epoch = int(state.get("epoch", 0)) if state else (history[-1].get("epoch", 0) if history else 0)
    loss = state.get("loss") if state else (history[-1].get("loss") if history else None)
    val_loss = None
    for entry in reversed(history):
        if "val_loss" in entry:
            val_loss = entry["val_loss"]
            break
    elapsed_s = state.get("elapsed_s") if state else (history[-1].get("elapsed_s") if history else None)

    # ETA from the observed pace of logged steps
    eta_s = None
    if len(history) >= 2 and total_steps > step:
        first, last = history[0], history[-1]
        ds = int(last["step"]) - int(first["step"])
        dt = float(last.get("elapsed_s") or 0) - float(first.get("elapsed_s") or 0)
        if ds > 0 and dt > 0:
            eta_s = dt / ds * (total_steps - step)

    final_exists = (run_dir / "final").exists()
    if state and state.get("status") == "finished":
        status = "finished"
    elif final_exists:
        status = "finished"
    elif log_mtime is not None and time.time() - log_mtime < 300:
        status = "running"
    elif state and state.get("status") == "running":
        status = "running"
    elif rows:
        status = "stale"
    else:
        status = "waiting"

    return {
        "run": run_dir.name,
        "status": status,
        "step": step,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "epoch": epoch,
        "epochs": epochs,
        "progress": (step / total_steps) if total_steps else 0.0,
        "loss": loss,
        "val_loss": val_loss,
        "elapsed_s": elapsed_s,
        "eta_s": eta_s,
        "n_train": n_train,
        "batch": batch,
        "grad_accum": accum,
        "history": history,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "log_updated_at": datetime.fromtimestamp(log_mtime).isoformat(timespec="seconds") if log_mtime else None,
        "final_exists": final_exists,
    }


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen2.5-VL-3B 训练监控</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 24px; background: #0f141b; color: #e6edf3;
         font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: #8b949e; font-size: 13px; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px 16px; }
  .card .k { color: #8b949e; font-size: 12px; }
  .card .v { font-size: 22px; font-weight: 600; margin-top: 4px; }
  .bar-wrap { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .bar { height: 16px; background: #21262d; border-radius: 8px; overflow: hidden; }
  .bar > div { height: 100%; width: 0%; background: linear-gradient(90deg, #2f81f7, #3fb950); transition: width .6s ease; }
  .bar-meta { display: flex; justify-content: space-between; margin-top: 8px; color: #8b949e; font-size: 13px; }
  .panel { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .panel h2 { font-size: 14px; margin: 0 0 12px; color: #c9d1d9; font-weight: 600; }
  canvas { width: 100%; height: 260px; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 6px 10px; text-align: left; border-bottom: 1px solid #21262d; }
  th { color: #8b949e; font-weight: 500; }
  .pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .pill.running { background: #1f6feb33; color: #58a6ff; }
  .pill.finished { background: #23863633; color: #3fb950; }
  .pill.waiting, .pill.stale { background: #6e768133; color: #8b949e; }
  .legend { color: #8b949e; font-size: 12px; margin-top: 8px; }
</style>
</head>
<body>
  <h1>Qwen2.5-VL-3B 视频决策模型 · 训练监控</h1>
  <div class="sub">状态：<span id="pill" class="pill waiting">加载中…</span> &nbsp;·&nbsp; 数据每 3 秒自动刷新</div>

  <div class="grid">
    <div class="card"><div class="k">当前进度</div><div class="v" id="step">-</div></div>
    <div class="card"><div class="k">当前 Loss</div><div class="v" id="loss">-</div></div>
    <div class="card"><div class="k">验证 Loss</div><div class="v" id="valloss">-</div></div>
    <div class="card"><div class="k">已用时间</div><div class="v" id="elapsed">-</div></div>
    <div class="card"><div class="k">预计剩余</div><div class="v" id="eta">-</div></div>
    <div class="card"><div class="k">Epoch</div><div class="v" id="epoch">-</div></div>
  </div>

  <div class="bar-wrap">
    <div class="bar"><div id="progress"></div></div>
    <div class="bar-meta"><span id="progress-text">-</span><span id="last-update">-</span></div>
  </div>

  <div class="panel">
    <h2>Loss 曲线（越降越低说明模型在学）</h2>
    <canvas id="chart" width="900" height="260"></canvas>
    <div class="legend">蓝色 = 训练 loss &nbsp; 黄色 = 验证 loss</div>
  </div>

  <div class="panel">
    <h2>最近日志</h2>
    <table><thead><tr><th>Step</th><th>Epoch</th><th>Loss</th><th>Val Loss</th><th>已用时间</th></tr></thead>
    <tbody id="rows"></tbody></table>
  </div>

<script>
const fmtTime = s => {
  if (s === null || s === undefined) return "-";
  s = Math.round ? Math.round(s) : Math.floor(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + "时 " : "") + (h || m ? m + "分 " : "") + sec + "秒";
};
async function tick() {
  try {
    const r = await fetch("/api/status", {cache: "no-store"});
    const d = await r.json();
    const pill = document.getElementById("pill");
    const names = {running: "训练中", finished: "已完成", waiting: "等待开始", stale: "已暂停 / 日志未更新"};
    pill.textContent = names[d.status] || d.status;
    pill.className = "pill " + d.status;

    document.getElementById("step").textContent = d.step + " / " + d.total_steps;
    document.getElementById("loss").textContent = d.loss === null || d.loss === undefined ? "-" : Number(d.loss).toFixed(4);
    document.getElementById("valloss").textContent = d.val_loss === null || d.val_loss === undefined ? "-" : Number(d.val_loss).toFixed(4);
    document.getElementById("elapsed").textContent = fmtTime(d.elapsed_s);
    document.getElementById("eta").textContent = d.status === "finished" ? "0秒" : fmtTime(d.eta_s);
    document.getElementById("epoch").textContent = (d.epoch + 1) + " / " + d.epochs;
    const pct = Math.max(0, Math.min(100, d.progress * 100));
    document.getElementById("progress").style.width = pct.toFixed(1) + "%";
    document.getElementById("progress-text").textContent = pct.toFixed(1) + "%  ·  每 " + d.grad_accum + " 个样本更新一次参数";
    document.getElementById("last-update").textContent = "最后更新：" + (d.log_updated_at || "-");

    const tbody = document.getElementById("rows");
    const rows = d.history.slice(-12).reverse();
    tbody.innerHTML = rows.map(e =>
      `<tr><td>${e.step}</td><td>${(e.epoch ?? 0) + 1}</td><td>${e.loss !== undefined ? Number(e.loss).toFixed(4) : "-"}</td>` +
      `<td>${e.val_loss !== undefined ? Number(e.val_loss).toFixed(4) : "-"}</td><td>${fmtTime(e.elapsed_s)}</td></tr>`).join("");

    drawChart(d.history);
  } catch (e) {
    document.getElementById("pill").textContent = "连接断开";
    document.getElementById("pill").className = "pill stale";
  }
}
function drawChart(history) {
  const c = document.getElementById("chart");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, padL = 46, padR = 16, padT = 12, padB = 26;
  ctx.clearRect(0, 0, W, H);
  const pts = history.filter(e => e.loss !== undefined);
  if (!pts.length) { ctx.fillStyle = "#8b949e"; ctx.font = "14px sans-serif"; ctx.fillText("等待第一条训练日志…", padL, H / 2); return; }
  const vals = pts.map(e => e.loss).concat(history.filter(e => e.val_loss !== undefined).map(e => e.val_loss));
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  const maxStep = Math.max(...history.map(e => e.step), 1);
  const x = s => padL + (W - padL - padR) * (s / maxStep);
  const y = v => padT + (H - padT - padB) * (1 - (v - lo) / (hi - lo));
  ctx.strokeStyle = "#30363d"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const yy = padT + (H - padT - padB) * i / 4;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillStyle = "#8b949e"; ctx.font = "11px sans-serif";
    ctx.fillText((hi - (hi - lo) * i / 4).toFixed(3), 4, yy + 4);
  }
  const line = (arr, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    arr.forEach((p, i) => { const px = x(p.step), py = y(p.v); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.stroke();
    arr.forEach(p => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x(p.step), y(p.v), 3, 0, Math.PI * 2); ctx.fill(); });
  };
  line(pts.map(e => ({step: e.step, v: e.loss})), "#58a6ff");
  const vpts = history.filter(e => e.val_loss !== undefined).map(e => ({step: e.step, v: e.val_loss}));
  if (vpts.length) line(vpts, "#d29922");
}
tick();
setInterval(tick, 3000);
</script>
</body>
</html>
"""


def make_handler(root: Path, run_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # keep console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/status"):
                try:
                    payload = collect_status(root, run_dir)
                    self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                except Exception as exc:  # noqa: BLE001
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local training progress dashboard")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--run-dir", default=None, help="defaults to train.output_dir from configs/train.yaml")
    parser.add_argument("--root", default=None)
    parser.add_argument("--open", action="store_true", help="Open the page in the default browser")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]
    run_dir_value = args.run_dir
    if not run_dir_value:
        try:
            tcfg = yaml.safe_load((root / "configs" / "train.yaml").read_text(encoding="utf-8"))
            run_dir_value = tcfg["train"]["output_dir"]
        except Exception:  # noqa: BLE001
            run_dir_value = DEFAULT_RUN
    run_dir = Path(run_dir_value)
    if not run_dir.is_absolute():
        run_dir = root / run_dir

    server = ThreadingHTTPServer((args.host, args.port), make_handler(root, run_dir))
    url = f"http://{args.host}:{args.port}/"
    print(f"Dashboard: {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
