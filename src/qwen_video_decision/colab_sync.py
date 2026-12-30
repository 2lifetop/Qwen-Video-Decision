"""One-command Colab sync: pull latest code, refresh dependencies, ensure data.

Typical use inside Google Colab after code was pushed to GitHub:

    python -u -m qwen_video_decision.colab_sync --repo-dir /content/Qwen4-Video-Decision

What it does (each step is idempotent and can be skipped):

1. **Code**: discards local edits to tracked files (the quick-override cell
   writes ``configs/train_colab.yaml``; the user's ``OVERRIDES`` are saved in
   ``configs/train_colab.overrides.json`` and re-applied right after the pull),
   then fast-forward pulls ``origin/main``. Prints the old/new commit and the
   list of changed files.
2. **Dependencies**: reinstalls only when ``scripts/setup_colab.sh`` or
   ``pyproject.toml`` changed (hash stored in ``.colab_state.json``) or when a
   key import fails. Otherwise skipped in a second.
3. **Data**: regenerates videos/splits/eval set only when the data configs or
   generator/validator code changed (fingerprint stored in ``.colab_state.json``)
   or when files are missing. Generated data is cached as a zip on Google Drive
   (``MyDrive/qwen-video-decision/data_cache/``) so a fresh Colab runtime can
   restore it instead of regenerating; if Drive is unavailable it regenerates.
4. Prints a summary; exits non-zero only on hard failures (git/deps/data).

The module only uses the standard library + PyYAML, so it also runs on Windows
for tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

import yaml

STATE_FILE = ".colab_state.json"
OVERRIDES_REL = "configs/train_colab.overrides.json"
TRAIN_CFG_REL = "configs/train_colab.yaml"

# Keys accepted by the notebook's OVERRIDES dict -> config sections.
# ``model_base``/``quantization``/``device_map`` let the same Colab notebook
# switch between Qwen2.5-VL-3B (test) and Qwen4-35B-A3B (FP8 on sm89+ GPUs).
MODEL_KEYS = {
    "min_pixels": "min_pixels",
    "max_pixels": "max_pixels",
    "fps": "fps",
    "max_video_frames": "max_video_frames",
    "model_base": "base",
    "quantization": "quantization",
    "device_map": "device_map",
}
LORA_KEYS = {
    "lora_r": "r",
    "lora_alpha": "alpha",
    "lora_dropout": "dropout",
    "lora_target_modules": "target_modules",
}

# Files whose change requires reinstalling Python packages.
DEPS_FILES = ("scripts/setup_colab.sh", "pyproject.toml")
IMPORT_CHECK = (
    "import torch, transformers, peft, accelerate, qwen_vl_utils, decord, "
    "cv2, yaml, safetensors, einops, datasets, huggingface_hub, tiktoken"
)

# Files whose change invalidates generated videos/splits/eval set.
DATA_FINGERPRINT_FILES = (
    "configs/data.yaml",
    "configs/eval_set.yaml",
    "src/qwen_video_decision/generate_data.py",
    "src/qwen_video_decision/render.py",
    "src/qwen_video_decision/schema.py",
    "src/qwen_video_decision/validate_data.py",
    "src/qwen_video_decision/make_eval_set.py",
)
DATA_ARCHIVE_PREFIX = "qvd-data-"
DATA_DIRS = (
    "data/videos",
    "data/generated",
    "data/splits",
    "data/eval_videos",
    "data/eval_set",
)
DEFAULT_DRIVE_DATA_CACHE = "/content/drive/MyDrive/qwen-video-decision/data_cache"

Log = Callable[[str], None]


# ---------------------------------------------------------------------------
# Overrides (quick-settings) helpers
# ---------------------------------------------------------------------------
def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply a flat OVERRIDES dict (from the notebook) onto a parsed YAML config.

    ``resume``, ``heartbeat_seconds`` and ``heartbeat_first_seconds`` are runtime
    switches (CLI flag / env vars), not YAML config keys, so they are skipped here.
    """
    for key, value in overrides.items():
        if key in ("resume", "heartbeat_seconds", "heartbeat_first_seconds"):
            continue
        if key in MODEL_KEYS:
            cfg.setdefault("model", {})[MODEL_KEYS[key]] = value
        elif key in LORA_KEYS:
            cfg.setdefault("lora", {})[LORA_KEYS[key]] = value
        else:
            cfg.setdefault("train", {})[key] = value
    return cfg


def load_overrides(repo: str | Path) -> dict[str, Any]:
    path = Path(repo) / OVERRIDES_REL
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def reapply_overrides(repo: str | Path, log: Log = print) -> bool:
    """Re-apply saved OVERRIDES to configs/train_colab.yaml after a pull."""
    repo_path = Path(repo)
    overrides = load_overrides(repo_path)
    cfg_path = repo_path / TRAIN_CFG_REL
    if not overrides or not cfg_path.is_file():
        return False
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    apply_overrides(cfg, overrides)
    cfg_path.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return True


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )


def _hash_files(repo: Path, rels: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for rel in rels:
        h.update(rel.encode("utf-8") + b"\0")
        p = repo / rel
        h.update(p.read_bytes() if p.is_file() else b"<missing>")
        h.update(b"\0")
    return h.hexdigest()


def load_state(repo: str | Path) -> dict[str, Any]:
    path = Path(repo) / STATE_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(repo: str | Path, state: dict[str, Any]) -> None:
    path = Path(repo) / STATE_FILE
    try:
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[sync][warn] 无法写入 {STATE_FILE}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# 1. Code sync
# ---------------------------------------------------------------------------
def sync_code(
    repo: str | Path,
    remote: str = "origin",
    branch: str = "main",
    log: Log = print,
) -> dict[str, Any]:
    repo_path = Path(repo)
    if not (repo_path / ".git").exists():
        raise RuntimeError(f"不是 git 仓库: {repo_path}")

    before = _git(repo_path, "rev-parse", "HEAD").stdout.strip()
    status = _git(repo_path, "status", "--porcelain", "--untracked-files=no").stdout
    dirty = [line[3:].strip() for line in status.splitlines() if line.strip()]
    discarded: list[str] = []
    for rel in dirty:
        if _git(repo_path, "checkout", "--", rel).returncode == 0:
            discarded.append(rel)
    if discarded:
        log(
            "[sync] 已丢弃本地受控文件改动（快捷设置会重新套用）: "
            + ", ".join(discarded)
        )

    fetch = _git(repo_path, "fetch", remote, branch)
    if fetch.returncode != 0:
        log(f"[sync][warn] git fetch 失败: {fetch.stderr.strip()}")

    pull = _git(repo_path, "pull", "--ff-only", remote, branch)
    if pull.returncode != 0:
        log(f"[sync][warn] git pull --ff-only 失败: {pull.stderr.strip() or pull.stdout.strip()}")
        counts = _git(
            repo_path, "rev-list", "--left-right", "--count", f"HEAD...{remote}/{branch}"
        ).stdout.split()
        if len(counts) == 2 and counts[0] != "0":
            log(
                f"[sync][warn] 本地有 {counts[0]} 个未推送提交，未强制覆盖；"
                "请手动处理或重新克隆"
            )

    after = _git(repo_path, "rev-parse", "HEAD").stdout.strip()
    updated = before != after
    changed: list[str] = []
    if updated:
        changed = [
            x for x in _git(repo_path, "diff", "--name-only", before, after).stdout.splitlines()
            if x.strip()
        ]
        log(f"[sync] 代码已更新: {before[:7]} -> {after[:7]}（{len(changed)} 个文件）")
        for rel in changed[:30]:
            log(f"       {rel}")
        if len(changed) > 30:
            log(f"       ... 其余 {len(changed) - 30} 个文件")
    else:
        log(f"[sync] 代码已是最新: {after[:7]}")

    reapplied = reapply_overrides(repo_path, log=log)
    if reapplied:
        log("[sync] 已重新套用快捷设置 OVERRIDES -> configs/train_colab.yaml")
    return {
        "before": before,
        "after": after,
        "updated": updated,
        "changed_files": changed,
        "discarded": discarded,
        "overrides_reapplied": reapplied,
    }


# ---------------------------------------------------------------------------
# 2. Dependency sync
# ---------------------------------------------------------------------------
def _imports_ok() -> bool:
    try:
        r = subprocess.run(
            [sys.executable, "-c", IMPORT_CHECK], capture_output=True, text=True
        )
        return r.returncode == 0
    except OSError:
        return False


def ensure_deps(
    repo: str | Path,
    state: dict[str, Any],
    *,
    force: bool = False,
    log: Log = print,
) -> dict[str, Any]:
    repo_path = Path(repo)
    digest = _hash_files(repo_path, DEPS_FILES)
    if not force and state.get("deps_hash") == digest and _imports_ok():
        log("[sync] 依赖无变化且可导入，跳过安装")
        return {"reinstalled": False, "deps_hash": digest}
    log("[sync] 安装/更新依赖（scripts/setup_colab.sh）...")
    r = subprocess.run(["bash", "scripts/setup_colab.sh"], cwd=str(repo_path))
    if r.returncode != 0:
        raise RuntimeError("scripts/setup_colab.sh 执行失败")
    state["deps_hash"] = digest
    return {"reinstalled": True, "deps_hash": digest}


# ---------------------------------------------------------------------------
# 3. Data sync
# ---------------------------------------------------------------------------
def _expected_counts(repo: Path) -> tuple[int, int]:
    data_cfg = yaml.safe_load((repo / "configs/data.yaml").read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load((repo / "configs/eval_set.yaml").read_text(encoding="utf-8"))
    n_train = int(data_cfg["per_task"]) * len(data_cfg.get("tasks", []))
    n_eval = int(eval_cfg["per_task"]) * len(eval_cfg.get("tasks", []))
    return n_train, n_eval


def _jsonl_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def data_ready(repo: str | Path) -> bool:
    """Cheap completeness check for generated data (counts + spot path checks)."""
    repo_path = Path(repo)
    try:
        n_train, n_eval = _expected_counts(repo_path)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    train = _jsonl_count(repo_path / "data/splits/train.jsonl")
    val = _jsonl_count(repo_path / "data/splits/val.jsonl")
    test = _jsonl_count(repo_path / "data/splits/test.jsonl")
    if train <= 0 or val <= 0 or test <= 0 or train + val + test != n_train:
        return False
    if _jsonl_count(repo_path / "data/eval_set/eval.jsonl") != n_eval:
        return False
    videos = list((repo_path / "data/videos").glob("*.mp4"))
    eval_videos = list((repo_path / "data/eval_videos").glob("*.mp4"))
    if len(videos) != n_train or len(eval_videos) != n_eval:
        return False
    for split in ("train", "val", "test"):
        p = repo_path / f"data/splits/{split}.jsonl"
        try:
            first = next(
                (json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()),
                None,
            )
        except (OSError, ValueError):
            return False
        if not first or not (repo_path / str(first.get("video", ""))).is_file():
            return False
    return True


def _resolve_drive_cache(drive_cache_dir: str | Path | None) -> Path | None:
    """Return the usable Drive data-cache dir, or None when Drive is unavailable.

    On Colab, never create ``/content/drive/MyDrive/...`` when the mount
    failed: that would silently write to ephemeral local disk.
    """
    raw = str(drive_cache_dir) if drive_cache_dir is not None else DEFAULT_DRIVE_DATA_CACHE
    is_colab_drive = raw.startswith("/content/drive") or raw.startswith("\\content\\drive")
    if is_colab_drive and not Path("/content/drive/MyDrive").is_dir():
        return None
    return Path(raw)


def _make_data_zip(repo: Path, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in (*DATA_DIRS, "reports/data_report.md"):
            src = repo / rel
            if src.is_dir():
                for f in sorted(src.rglob("*")):
                    if f.is_file():
                        zf.write(f, f.relative_to(repo).as_posix())
            elif src.is_file():
                zf.write(src, rel)
    tmp.replace(archive)


def _extract_data_zip(archive: Path, repo: Path) -> None:
    repo_resolved = repo.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            target = (repo / name).resolve()
            if repo_resolved not in target.parents and target != repo_resolved:
                raise RuntimeError(f"unsafe path in data archive: {name}")
        zf.extractall(repo)


def ensure_data(
    repo: str | Path,
    state: dict[str, Any],
    *,
    force: bool = False,
    drive_cache_dir: str | Path | None = None,
    log: Log = print,
) -> dict[str, Any]:
    repo_path = Path(repo)
    fingerprint = _hash_files(repo_path, DATA_FINGERPRINT_FILES)[:16]
    if not force and data_ready(repo_path) and state.get("data_hash") == fingerprint:
        log(f"[sync] 数据已就绪且与代码版本匹配（{fingerprint}），跳过生成")
        return {"rebuilt": False, "restored_from_drive": False, "data_hash": fingerprint}

    cache = _resolve_drive_cache(drive_cache_dir)
    archive = cache / f"{DATA_ARCHIVE_PREFIX}{fingerprint}.zip" if cache else None
    if archive is not None and archive.is_file():
        log(f"[sync] 尝试从 Google Drive 数据缓存恢复: {archive.name}")
        try:
            _extract_data_zip(archive, repo_path)
            if data_ready(repo_path):
                state["data_hash"] = fingerprint
                log("[sync] 数据缓存恢复完成")
                return {"rebuilt": False, "restored_from_drive": True, "data_hash": fingerprint}
            log("[sync][warn] 缓存内容不完整，改为重新生成")
        except Exception as exc:  # noqa: BLE001
            log(f"[sync][warn] 缓存恢复失败: {exc}")

    log("[sync] 重新生成数据（视频 + 划分 + 独立评分集），大约需要几分钟...")
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_path / "src"),
        "FORCE_QWENVL_VIDEO_READER": "decord",
    }
    steps = (
        [sys.executable, "-m", "qwen_video_decision.generate_data", "--config", "configs/data.yaml"],
        [sys.executable, "-m", "qwen_video_decision.validate_data", "--config", "configs/data.yaml"],
        [sys.executable, "-m", "qwen_video_decision.make_eval_set", "build"],
    )
    for cmd in steps:
        log("$ " + " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(repo_path), env=env)
        if r.returncode != 0:
            raise RuntimeError(f"数据生成步骤失败: {' '.join(cmd)}")
    if not data_ready(repo_path):
        raise RuntimeError("数据生成结束但校验不通过（文件数量或内容不完整）")
    state["data_hash"] = fingerprint

    if archive is not None:
        try:
            _make_data_zip(repo_path, archive)
            olds = sorted(
                cache.glob(f"{DATA_ARCHIVE_PREFIX}*.zip"), key=lambda p: p.stat().st_mtime
            )
            for old in olds[:-2]:
                if old != archive:
                    old.unlink(missing_ok=True)
            log(f"[sync] 数据已缓存到 Google Drive: {archive.name} ({archive.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            log(f"[sync][warn] 写入 Drive 数据缓存失败（不影响训练）: {exc}")
    return {"rebuilt": True, "restored_from_drive": False, "data_hash": fingerprint}


# ---------------------------------------------------------------------------
# Orchestration + CLI
# ---------------------------------------------------------------------------
def sync(
    repo_dir: str | Path = ".",
    *,
    remote: str = "origin",
    branch: str = "main",
    do_pull: bool = True,
    do_deps: bool = True,
    do_data: bool = True,
    force_deps: bool = False,
    force_data: bool = False,
    drive_cache_dir: str | Path | None = None,
    log: Log = print,
) -> dict[str, Any]:
    repo = Path(repo_dir).resolve()
    state = load_state(repo)
    result: dict[str, Any] = {}
    if do_pull:
        result["code"] = sync_code(repo, remote=remote, branch=branch, log=log)
    else:
        reapplied = reapply_overrides(repo, log=log)
        result["code"] = {"updated": False, "overrides_reapplied": reapplied}
    if do_deps:
        result["deps"] = ensure_deps(repo, state, force=force_deps, log=log)
    if do_data:
        result["data"] = ensure_data(
            repo, state, force=force_data, drive_cache_dir=drive_cache_dir, log=log
        )
    save_state(repo, state)
    log("[sync] 完成：代码、依赖、数据均已就绪，可以继续运行快捷设置 / 训练 / 评测单元格")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One-command Colab sync (code + deps + data)")
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--no-pull", action="store_true", help="Skip git pull (already synced)")
    parser.add_argument("--no-deps", action="store_true", help="Skip dependency check/install")
    parser.add_argument("--no-data", action="store_true", help="Skip data check/rebuild")
    parser.add_argument("--force-deps", action="store_true", help="Reinstall dependencies even if unchanged")
    parser.add_argument("--force-data", action="store_true", help="Regenerate data even if unchanged")
    parser.add_argument("--drive-cache-dir", default=None, help="Drive dir for the data zip cache")
    args = parser.parse_args(argv)
    result = sync(
        args.repo_dir,
        remote=args.remote,
        branch=args.branch,
        do_pull=not args.no_pull,
        do_deps=not args.no_deps,
        do_data=not args.no_data,
        force_deps=args.force_deps,
        force_data=args.force_data,
        drive_cache_dir=args.drive_cache_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
