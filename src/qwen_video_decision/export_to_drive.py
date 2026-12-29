"""Export training results (LoRA adapter, logs, reports) to Google Drive.

Works both on Colab (mounted Drive at /content/drive/MyDrive) and locally
(pass --drive-dir to any directory). Everything is copied directly into
``drive_dir`` and zipped into ``drive_dir/<zip_name>``.

Usage:
    python -m qwen_video_decision.export_to_drive \
        --run-dir outputs/qwen2.5-vl-3b-lora-v2 \
        --drive-dir /content/drive/MyDrive/qwen-video-decision/results/qwen2.5-vl-3b-lora-v2 \
        [--reports reports/eval_lora_colab.json reports/data_report.md] \
        [--zip-name qwen_video_decision_results.zip]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def export_to_drive(
    run_dir: str | Path,
    drive_dir: str | Path,
    *,
    root: str | Path | None = None,
    reports: list[str] | None = None,
    zip_name: str = "qwen_video_decision_results.zip",
    include_checkpoints: bool = False,
) -> dict[str, Any]:
    """Copy final adapter + logs (+ reports) into ``drive_dir`` and zip them.

    ``drive_dir`` is the destination root itself (e.g. one directory per run).
    Returns a summary dict written to ``<drive_dir>/_export_manifest.json``.
    """
    root_path = Path(root) if root else Path(__file__).resolve().parents[2]
    run_path = Path(run_dir)
    if not run_path.is_absolute():
        run_path = root_path / run_path
    drive = Path(drive_dir)
    # Guard: on Colab, if Drive mount failed, don't silently write to ephemeral
    # local disk under /content/drive and pretend it was saved to Drive.
    raw_drive = str(drive_dir)
    is_colab_drive = raw_drive.startswith("/content/drive") or raw_drive.startswith("\\content\\drive")
    if is_colab_drive and not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError(
            "Google Drive is not mounted (/content/drive/MyDrive missing). "
            "Re-run drive.mount('/content/drive') first, or pass --drive-dir to a mounted path."
        )
    drive.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in ("final", "best"):
        src = run_path / name
        if src.is_dir():
            dst = drive / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            copied.append(str(dst))
    for name in ("train_log.jsonl", "state.json"):
        src = run_path / name
        if src.exists():
            dst = drive / name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    if include_checkpoints:
        for ckpt in sorted(run_path.glob("checkpoint-*")):
            if ckpt.is_dir():
                dst = drive / ckpt.name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(ckpt, dst)
                copied.append(str(dst))

    report_paths: list[Path] = []
    for r in reports or []:
        p = Path(r)
        if not p.is_absolute():
            p = root_path / p
        if p.exists():
            dst = drive / p.name
            shutil.copy2(p, dst)
            copied.append(str(dst))
            report_paths.append(dst)

    # zip only what this export copied (final/best/logs/state/reports)
    zip_path = drive / zip_name
    manifest_path = drive / "_export_manifest.json"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for c in copied:
            cp = Path(c)
            if cp.is_dir():
                for f in sorted(cp.rglob("*")):
                    if f.is_file():
                        zf.write(f, f.relative_to(drive))
            elif cp.is_file():
                zf.write(cp, cp.relative_to(drive))

    copied_bytes = sum(
        _dir_size(Path(c)) if Path(c).is_dir() else Path(c).stat().st_size
        for c in copied
    )
    manifest = {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run_path),
        "drive_dir": str(drive),
        "copied": copied,
        "zip": str(zip_path),
        "zip_size_bytes": zip_path.stat().st_size if zip_path.exists() else 0,
        "results_size_bytes": copied_bytes,
        "reports": [str(p) for p in report_paths],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export training results to Google Drive")
    parser.add_argument("--run-dir", default="outputs/qwen2.5-vl-3b-lora-v2")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/qwen-video-decision/results")
    parser.add_argument("--root", default=None)
    parser.add_argument("--reports", nargs="*", default=["reports/eval_lora_colab.json", "reports/eval_comparison.json", "reports/data_report.md"])
    parser.add_argument("--zip-name", default="qwen_video_decision_results.zip")
    parser.add_argument("--include-checkpoints", action="store_true")
    args = parser.parse_args()
    manifest = export_to_drive(
        args.run_dir, args.drive_dir, root=args.root, reports=args.reports,
        zip_name=args.zip_name, include_checkpoints=args.include_checkpoints,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
