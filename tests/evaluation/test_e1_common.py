"""Focused unit tests for E1 shared primitives (standard library only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common


class CommonTests(unittest.TestCase):
    def test_normalize_repository_matches_repository_rule(self):
        text = "  العَرَبِيَّةُ، Wameed_LLM!  "
        self.assertEqual(common.normalize_repository(text), "العربية wameed_llm")

    def test_token_f1_exact_behaviour(self):
        self.assertEqual(common.token_f1("", ""), 1.0)
        self.assertEqual(common.token_f1("", "word"), 0.0)
        self.assertEqual(common.token_f1("a b", "a c"), 0.5)
        self.assertAlmostEqual(common.token_f1("a a b", "a b"), 0.8)

    def test_safe_helpers(self):
        self.assertIsNone(common.safe_ratio(1, 0))
        self.assertEqual(common.safe_ratio(3, 4), 0.75)
        self.assertIsNone(common.safe_exp(None))
        self.assertAlmostEqual(common.safe_exp(0.0), 1.0)

    def test_canonical_json_is_stable_and_rejects_nan(self):
        a = common.canonical_json_bytes({"b": 1, "a": "نص"})
        b = common.canonical_json_bytes({"a": "نص", "b": 1})
        self.assertEqual(a, b)
        self.assertEqual(a, '{"a":"نص","b":1}'.encode("utf-8"))
        self.assertEqual(common.hash_json_value({"a": 1}), common.hash_json_value({"a": 1}))
        with self.assertRaises(ValueError):
            common.canonical_json_bytes({"x": float("nan")})

    def test_read_jsonl_bytes_preserves_whitespace_and_rejects_bad_input(self):
        raw = (
            '{"text": "  a\\tb\\r\\n  "}\r\n'
            "\n"
            '{"text": "العَرَبِيَّةُ", "n": 2}\n'
        ).encode("utf-8")
        rows = common.read_jsonl_bytes(raw)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["text"], "  a\tb\r\n  ")
        self.assertEqual(rows[1]["text"], "العَرَبِيَّةُ")
        with self.assertRaises(common.E1ValidationError):
            common.read_jsonl_bytes(b"\xff\xfe\n")
        with self.assertRaises(common.E1ValidationError):
            common.read_jsonl_bytes(b"[1, 2]\n")
        with self.assertRaises(common.E1ValidationError):
            common.read_jsonl_bytes(b"{bad}\n")

    def test_verify_contained_no_reparse_rejects_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inside = common.verify_contained_no_reparse(root, root / "a" / "b")
            self.assertEqual(inside, root / "a" / "b")
            with self.assertRaises(common.E1ValidationError):
                common.verify_contained_no_reparse(root, root / ".." / "outside")
            with self.assertRaises(common.E1ValidationError):
                common.verify_contained_no_reparse(root, root / "a" / ".." / ".." / "outside")

    def _init_git_repo(self, root: Path, ignored: str):
        subprocess.run(
            ["git", "init", "-q"],
            cwd=str(root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        (root / ".gitignore").write_text(ignored, encoding="utf-8")

    def test_prepare_private_run_dir_requires_ignore_and_is_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self._init_git_repo(root, "*.log\n")
            with self.assertRaises(common.E1ValidationError):
                common.prepare_private_run_dir(root, "run-1")
            (root / ".gitignore").write_text("/.local/reports/e1/\n", encoding="utf-8")
            target = common.prepare_private_run_dir(root, "run-1")
            self.assertTrue(target.is_dir())
            self.assertEqual(target.name, "run-1")
            with self.assertRaises(common.E1ValidationError):
                common.prepare_private_run_dir(root, "run-1")
            with self.assertRaises(common.E1ValidationError):
                common.prepare_private_run_dir(root, "../escape")
            self.assertEqual(common.ensure_existing_private_run_dir(root, target), target)
            with self.assertRaises(common.E1ValidationError):
                common.ensure_existing_private_run_dir(root, root / "missing")
            with self.assertRaises(common.E1ValidationError):
                common.ensure_existing_private_run_dir(root, root / "out")

    def test_prepare_private_run_dir_rejects_unignored_existing_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self._init_git_repo(root, "/.local/reports/e1/\n")
            # A sibling path outside the scoped ignore must be refused.
            with self.assertRaises(common.E1ValidationError):
                common.ensure_existing_private_run_dir(root, root)


if __name__ == "__main__":
    unittest.main()
