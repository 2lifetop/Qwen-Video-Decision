"""Tests for qwen_video_decision.colab_sync (standard library unittest only).

Run from the project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qwen_video_decision import colab_sync as S  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return r.stdout


def _make_repo(base: Path) -> tuple[Path, Path]:
    """Create an 'origin' bare repo and a local clone with initial content."""
    origin = base / "origin.git"
    origin.mkdir()
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    subprocess.run(["git", "-C", str(origin), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)
    seed = base / "seed"
    seed.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(seed)], check=True)
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "configs").mkdir()
    (seed / "configs" / "train_colab.yaml").write_text(
        "model:\n  min_pixels: 1\n  max_pixels: 2\nlora:\n  r: 16\n  alpha: 32\n  dropout: 0.05\ntrain:\n  num_train_epochs: 3\n  learning_rate: 0.0001\n",
        encoding="utf-8",
    )
    (seed / "scripts").mkdir()
    (seed / "scripts" / "setup_colab.sh").write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    (seed / "README.md").write_text("v1\n", encoding="utf-8")
    _git(seed, "add", "-A")
    _git(seed, "commit", "-q", "-m", "init")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-q", "-u", "origin", "main")
    clone = base / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)
    _git(clone, "config", "user.email", "test@example.com")
    _git(clone, "config", "user.name", "Test")
    return origin, clone


def _push_new_commit(origin: Path, base: Path, name: str, files: dict[str, str]) -> str:
    work = base / f"work-{name}"
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True)
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "config", "user.name", "Test")
    for rel, text in files.items():
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", name)
    _git(work, "push", "-q", "origin", "main")
    return _git(work, "rev-parse", "HEAD").strip()


class OverrideTests(unittest.TestCase):
    def test_apply_overrides_sections(self):
        cfg = {
            "model": {"min_pixels": 1, "max_pixels": 2},
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
            "train": {"num_train_epochs": 3},
        }
        S.apply_overrides(cfg, {
            "num_train_epochs": 1,
            "per_device_train_batch_size": 4,
            "min_pixels": 100,
            "max_pixels": 200,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "resume": False,
        })
        self.assertEqual(cfg["train"]["num_train_epochs"], 1)
        self.assertEqual(cfg["train"]["per_device_train_batch_size"], 4)
        self.assertEqual(cfg["model"]["min_pixels"], 100)
        self.assertEqual(cfg["model"]["max_pixels"], 200)
        self.assertEqual(cfg["lora"], {"r": 8, "alpha": 16, "dropout": 0.1})
        self.assertNotIn("resume", cfg["train"])

    def test_reapply_overrides_reads_saved_json(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            (repo / "configs").mkdir()
            (repo / "configs" / "train_colab.yaml").write_text(
                "model:\n  min_pixels: 1\nlora:\n  r: 16\ntrain:\n  num_train_epochs: 3\n",
                encoding="utf-8",
            )
            (repo / "configs" / "train_colab.overrides.json").write_text(
                json.dumps({"num_train_epochs": 1, "lora_r": 8}), encoding="utf-8"
            )
            self.assertTrue(S.reapply_overrides(repo))
            cfg = yaml.safe_load((repo / "configs" / "train_colab.yaml").read_text(encoding="utf-8"))
            self.assertEqual(cfg["train"]["num_train_epochs"], 1)
            self.assertEqual(cfg["lora"]["r"], 8)

    def test_reapply_overrides_without_file_is_noop(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            (repo / "configs").mkdir()
            (repo / "configs" / "train_colab.yaml").write_text("train:\n  num_train_epochs: 3\n", encoding="utf-8")
            self.assertFalse(S.reapply_overrides(repo))


class CodeSyncTests(unittest.TestCase):
    def test_pull_fast_forward_and_discard_local_tracked_edits(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            origin, clone = _make_repo(base)
            # Simulate the notebook quick-settings cell writing the config locally.
            (clone / "configs" / "train_colab.yaml").write_text(
                "model:\n  min_pixels: 1\n  max_pixels: 2\nlora:\n  r: 16\n  alpha: 32\n  dropout: 0.05\ntrain:\n  num_train_epochs: 1\n  learning_rate: 0.0001\n",
                encoding="utf-8",
            )
            (clone / "configs" / "train_colab.overrides.json").write_text(
                json.dumps({"num_train_epochs": 1}), encoding="utf-8"
            )
            new_sha = _push_new_commit(origin, base, "readme", {"README.md": "v2\n"})
            before = _git(clone, "rev-parse", "HEAD").strip()
            res = S.sync_code(clone)
            self.assertEqual(res["before"], before)
            self.assertEqual(res["after"], new_sha)
            self.assertTrue(res["updated"])
            self.assertIn("README.md", res["changed_files"])
            self.assertIn("configs/train_colab.yaml", res["discarded"])
            self.assertTrue(res["overrides_reapplied"])
            self.assertEqual((clone / "README.md").read_text(encoding="utf-8"), "v2\n")
            cfg = yaml.safe_load((clone / "configs" / "train_colab.yaml").read_text(encoding="utf-8"))
            # Local edit was discarded by the pull, then the saved override was re-applied.
            self.assertEqual(cfg["train"]["num_train_epochs"], 1)

    def test_already_up_to_date(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            origin, clone = _make_repo(base)
            res = S.sync_code(clone)
            self.assertFalse(res["updated"])
            self.assertEqual(res["before"], res["after"])


class DataCheckTests(unittest.TestCase):
    def _make_data(self, repo: Path, n_train: int = 8, n_eval: int = 4) -> None:
        (repo / "configs").mkdir(parents=True, exist_ok=True)
        (repo / "configs" / "data.yaml").write_text(
            yaml.safe_dump({
                "per_task": 4,
                "tasks": ["a", "b"],
                "paths": {"videos": "data/videos", "generated": "data/generated", "splits": "data/splits", "reports": "reports"},
            }),
            encoding="utf-8",
        )
        (repo / "configs" / "eval_set.yaml").write_text(
            yaml.safe_dump({"per_task": 4, "tasks": ["a"]}), encoding="utf-8"
        )
        (repo / "data" / "videos").mkdir(parents=True)
        (repo / "data" / "eval_videos").mkdir(parents=True)
        (repo / "data" / "splits").mkdir(parents=True)
        (repo / "data" / "eval_set").mkdir(parents=True)
        for i in range(n_train):
            (repo / "data" / "videos" / f"v{i}.mp4").write_bytes(b"x")
        for i in range(n_eval):
            (repo / "data" / "eval_videos" / f"e{i}.mp4").write_bytes(b"x")
        splits = {
            "train": [f"v{i}" for i in range(6)],
            "val": [f"v{i}" for i in range(6, 7)],
            "test": [f"v{i}" for i in range(7, 8)],
        }
        for name, vids in splits.items():
            (repo / "data" / "splits" / f"{name}.jsonl").write_text(
                "\n".join(json.dumps({"id": v, "video": f"data/videos/{v}.mp4"}) for v in vids) + "\n",
                encoding="utf-8",
            )
        (repo / "data" / "eval_set" / "eval.jsonl").write_text(
            "\n".join(json.dumps({"id": f"e{i}", "video": f"data/eval_videos/e{i}.mp4"}) for i in range(n_eval)) + "\n",
            encoding="utf-8",
        )

    def test_data_ready_true_for_complete_data(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            self._make_data(repo)
            self.assertTrue(S.data_ready(repo))

    def test_data_ready_false_when_missing_or_wrong_count(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            self._make_data(repo)
            (repo / "data" / "videos" / "v0.mp4").unlink()
            self.assertFalse(S.data_ready(repo))
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            self._make_data(repo)
            (repo / "data" / "eval_set" / "eval.jsonl").write_text("{}\n", encoding="utf-8")
            self.assertFalse(S.data_ready(repo))

    def test_data_zip_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            src = base / "src"
            self._make_data(src)
            (src / "reports").mkdir()
            (src / "reports" / "data_report.md").write_text("# report\n", encoding="utf-8")
            archive = base / "cache" / "qvd-data-abc.zip"
            S._make_data_zip(src, archive)
            self.assertTrue(archive.is_file())
            dst = base / "dst"
            dst.mkdir()
            # The destination repo always has configs/ (from git); only data/ is restored.
            (dst / "configs").mkdir()
            (dst / "configs" / "data.yaml").write_text(
                (src / "configs" / "data.yaml").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (dst / "configs" / "eval_set.yaml").write_text(
                (src / "configs" / "eval_set.yaml").read_text(encoding="utf-8"), encoding="utf-8"
            )
            S._extract_data_zip(archive, dst)
            self.assertTrue(S.data_ready(dst))
            self.assertEqual((dst / "reports" / "data_report.md").read_text(encoding="utf-8"), "# report\n")

    def test_extract_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            archive = base / "bad.zip"
            import zipfile
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../escape.txt", "x")
            with self.assertRaises(RuntimeError):
                S._extract_data_zip(archive, base / "repo")


class EnsureDataTests(unittest.TestCase):
    def _fake_repo(self, base: Path) -> Path:
        repo = base / "repo"
        (repo / "configs").mkdir(parents=True)
        (repo / "configs" / "data.yaml").write_text(
            yaml.safe_dump({"per_task": 2, "tasks": ["a"], "paths": {"videos": "data/videos"}}), encoding="utf-8"
        )
        (repo / "configs" / "eval_set.yaml").write_text(
            yaml.safe_dump({"per_task": 1, "tasks": ["a"]}), encoding="utf-8"
        )
        for rel in S.DATA_FINGERPRINT_FILES:
            if rel not in ("configs/data.yaml", "configs/eval_set.yaml"):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x = 1\n", encoding="utf-8")
        return repo

    def test_skip_when_hash_matches_and_ready(self):
        with tempfile.TemporaryDirectory() as d:
            repo = self._fake_repo(Path(d))
            fp = S._hash_files(repo, S.DATA_FINGERPRINT_FILES)[:16]
            state = {"data_hash": fp}
            # Monkeypatch readiness check.
            orig = S.data_ready
            S.data_ready = lambda r: True
            try:
                res = S.ensure_data(repo, state, drive_cache_dir=None, log=lambda *_: None)
            finally:
                S.data_ready = orig
            self.assertFalse(res["rebuilt"])
            self.assertFalse(res["restored_from_drive"])

    def test_restore_from_drive_cache(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            repo = self._fake_repo(base)
            # Build a valid data set and zip it into a fake Drive cache.
            DataCheckTests()._make_data(repo)
            (repo / "reports").mkdir(exist_ok=True)
            (repo / "reports" / "data_report.md").write_text("# r\n", encoding="utf-8")
            fp = S._hash_files(repo, S.DATA_FINGERPRINT_FILES)[:16]
            cache = base / "drive_cache"
            S._make_data_zip(repo, cache / f"{S.DATA_ARCHIVE_PREFIX}{fp}.zip")
            # Wipe local data to simulate a fresh runtime.
            for rel in S.DATA_DIRS:
                import shutil
                shutil.rmtree(repo / rel, ignore_errors=True)
            state = {}
            res = S.ensure_data(repo, state, drive_cache_dir=cache, log=lambda *_: None)
            self.assertTrue(res["restored_from_drive"])
            self.assertFalse(res["rebuilt"])
            self.assertTrue(S.data_ready(repo))
            self.assertEqual(state["data_hash"], fp)


if __name__ == "__main__":
    unittest.main()
