"""Focused tests for E1 tokenizer file identity and round-trip auditing."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_tokenizer as tok

CHARSET = (
    "ابتثجحخدذرزسشصضطظعغفقكلمنهويىةءأإآؤئ"
    "ًٌٍَُِّْـ"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-_"
)


class FakeTokenizer:
    """Deterministic 8192-entry tokenizer with reversible single-character tokens."""

    def __init__(self):
        chars = []
        for ch in CHARSET:
            if ch not in chars:
                chars.append(ch)
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
        }
        self._id_to_token = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        self._char_to_id = {}
        for ch in chars:
            self._char_to_id[ch] = len(self._id_to_token)
            self._id_to_token.append(ch)
        if len(self._id_to_token) > common.EXPECTED_VOCAB_SIZE:
            raise AssertionError("test charset too large")
        next_id = len(self._id_to_token)
        while len(self._id_to_token) < common.EXPECTED_VOCAB_SIZE:
            self._id_to_token.append(f"filler_{next_id}")
            next_id += 1
        self._vocab = {token: i for i, token in enumerate(self._id_to_token)}
        self._vocab.update(self._special)
        self.bos_token_id = 1
        self.eos_token_id = 0
        self.pad_token_id = 0
        self.unk_token_id = 0
        self.bos_token = "<|im_start|>"
        self.eos_token = "<|endoftext|>"
        self.pad_token = "<|endoftext|>"
        self.unk_token = "<|endoftext|>"

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab)

    def convert_ids_to_tokens(self, token_id):
        if isinstance(token_id, list):
            return [self._id_to_token[i] for i in token_id]
        return self._id_to_token[token_id]

    def convert_tokens_to_ids(self, token):
        if isinstance(token, list):
            return [self._vocab.get(t) for t in token]
        return self._vocab.get(token)

    def __call__(self, text, add_special_tokens=False, truncation=False, return_tensors=None):
        if text in self._special:
            ids = [self._special[text]]
        else:
            ids = []
            for ch in text:
                if ch not in self._char_to_id:
                    raise KeyError(f"character not in fake vocab: {ch!r}")
                ids.append(self._char_to_id[ch])
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        out = []
        for token_id in ids:
            token = self._id_to_token[token_id]
            if skip_special_tokens and token in self._special:
                continue
            out.append(token)
        return "".join(out)


def correct_special():
    return {
        "doc_end": 0,
        "turn_end": 2,
        "pad": 0,
        "bos": 1,
        "unk": 0,
        "raw_stop": [0],
        "chat_stop": [0, 2],
    }


def make_records(phase: str, per_category: int, base_text: str = "سلام"):
    records = []
    for cat in common.TOKENIZER_CATEGORIES:
        for i in range(per_category):
            text = base_text if phase == "quick" else base_text + "ا" * (i % 18)
            records.append(
                {
                    "id": f"t-{phase}-{cat}-{i}",
                    "task": "tokenizer",
                    "split": "diagnostic",
                    "phase": phase,
                    "category": cat,
                    "text": text,
                }
            )
    return records


class VerifyTokenizerFilesTests(unittest.TestCase):
    def test_tracked_tokenizer_files_match_reviewed_hashes(self):
        report = tok.verify_tokenizer_files(ROOT)
        self.assertTrue(report["vocab_files_equal_in_memory"])
        self.assertEqual(set(report["files"]), set(common.TOKENIZER_FILE_HASHES))

    def test_temp_copy_passes_and_modified_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").mkdir()
            (root / "dataset").mkdir()
            for rel in common.TOKENIZER_FILE_HASHES:
                shutil.copyfile(ROOT / rel, root / rel)
            report = tok.verify_tokenizer_files(root)
            self.assertTrue(report["vocab_files_equal_in_memory"])
            p = root / "model" / "tokenizer.json"
            p.write_bytes(p.read_bytes() + b"x")
            with self.assertRaises(common.E1ValidationError):
                tok.verify_tokenizer_files(root)

    def test_lf_file_fails_crlf_check_and_head_reader_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").mkdir()
            (root / "dataset").mkdir()
            for rel in common.TOKENIZER_FILE_HASHES:
                raw = (ROOT / rel).read_bytes()
                if rel.endswith("tokenizer.json"):
                    raw = raw.replace(b"\r\n", b"\n")
                (root / rel).write_bytes(raw)
            with self.assertRaises(common.E1ValidationError):
                tok.verify_tokenizer_files(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").mkdir()
            (root / "dataset").mkdir()
            for rel in common.TOKENIZER_FILE_HASHES:
                shutil.copyfile(ROOT / rel, root / rel)
            with self.assertRaises(common.E1ValidationError):
                tok.verify_tokenizer_files(
                    root, head_blob_reader=lambda rel: None
                )


class ValidateLoadedTokenizerTests(unittest.TestCase):
    def test_valid_fake_tokenizer_passes(self):
        report = tok.validate_loaded_tokenizer(FakeTokenizer(), correct_special())
        self.assertEqual(report["vocab_size"], 8192)
        self.assertEqual(report["bos_id"], 1)
        self.assertEqual(report["document_eos_id"], 0)
        self.assertEqual(report["assistant_end_id"], 2)
        self.assertEqual(report["raw_stops"], [0])
        self.assertEqual(report["chat_stops"], [0, 2])

    def test_wrong_special_ids_and_stop_lists_fail(self):
        t = FakeTokenizer()
        t.eos_token_id = 2
        with self.assertRaises(common.E1ValidationError):
            tok.validate_loaded_tokenizer(t)

        t2 = FakeTokenizer()
        bad = correct_special()
        bad["raw_stop"] = [0, 2]
        with self.assertRaises(common.E1ValidationError):
            tok.validate_loaded_tokenizer(t2, bad)

        t3 = FakeTokenizer()
        bad2 = correct_special()
        bad2["turn_end"] = 1
        with self.assertRaises(common.E1ValidationError):
            tok.validate_loaded_tokenizer(t3, bad2)

    def test_wrong_vocab_size_or_mapping_fails(self):
        class Small(FakeTokenizer):
            def __len__(self):
                return 8191

        with self.assertRaises(common.E1ValidationError):
            tok.validate_loaded_tokenizer(Small())

        class BadMapping(FakeTokenizer):
            def convert_ids_to_tokens(self, token_id):
                if token_id == 0:
                    return "wrong"
                return super().convert_ids_to_tokens(token_id)

        with self.assertRaises(common.E1ValidationError):
            tok.validate_loaded_tokenizer(BadMapping())

    def test_special_token_encoding_must_be_separate(self):
        class BadSpecialEncoding(FakeTokenizer):
            def __call__(self, text, add_special_tokens=False, truncation=False, return_tensors=None):
                if text == "<|endoftext|>":
                    return {"input_ids": [4]}
                return super().__call__(text, add_special_tokens, truncation, return_tensors)

        with self.assertRaises(common.E1ValidationError):
            tok.validate_loaded_tokenizer(BadSpecialEncoding())

    def test_identity_fingerprint(self):
        self.assertEqual(tok.identity_fingerprint(object(), lambda _: "a" * 64), "a" * 64)
        with self.assertRaises(common.E1ValidationError):
            tok.identity_fingerprint(object(), lambda _: "short")
        with self.assertRaises(common.E1ValidationError):
            tok.identity_fingerprint(object(), lambda _: (_ for _ in ()).throw(RuntimeError("x")))


class TokenizerAuditTests(unittest.TestCase):
    def test_stage_selection_counts(self):
        quick = make_records("quick", 4)
        extended = make_records("extended", 20)
        records = quick + extended
        self.assertEqual(len(tok.select_stage_records(records, "quick")), 24)
        self.assertEqual(len(tok.select_stage_records(records, "extended")), 120)
        with self.assertRaises(common.E1ValidationError):
            tok.select_stage_records(records[:-1], "extended")
        with self.assertRaises(common.E1ValidationError):
            tok.select_stage_records(records, "other")

    def test_audit_quick_and_extended_statistics(self):
        tokenizer = FakeTokenizer()
        quick = make_records("quick", 4)
        report = tok.audit_tokenizer_stage(quick, tokenizer, "quick")
        self.assertEqual(report["row_count"], 24)
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["invalid_ids"], [])
        self.assertEqual(report["round_trips_exact"], 24)
        self.assertEqual(set(report["by_category"]), set(common.TOKENIZER_CATEGORIES))
        self.assertEqual(report["by_category"]["msa"]["records"], 4)
        self.assertEqual(len(report["records"]), 24)
        self.assertTrue(all(r["round_trip_exact"] for r in report["records"]))

        extended = make_records("extended", 20)
        ext = tok.audit_tokenizer_stage(extended, tokenizer, "extended")
        self.assertEqual(ext["row_count"], 120)
        self.assertEqual(ext["round_trips_exact"], 120)
        for cat in common.TOKENIZER_CATEGORIES:
            stats = ext["by_category"][cat]
            self.assertEqual(stats["records"], 20)
            self.assertIn("median_tokens_per_100_codepoints", stats)
            self.assertIn("max_tokens_per_100_codepoints", stats)
            self.assertIn("max_case_id", stats)
            self.assertIn("max_example_input", stats)
            self.assertGreaterEqual(stats["max_tokens_per_100_codepoints"], stats["median_tokens_per_100_codepoints"])

    def test_mismatch_and_invalid_ids_raise(self):
        tokenizer = FakeTokenizer()
        records = make_records("quick", 4)
        # Break round trip for one input.
        records[0]["text"] = "س"
        records.append(
            {
                "id": "t-extra",
                "task": "tokenizer",
                "split": "diagnostic",
                "phase": "quick",
                "category": "msa",
                "text": "س",
            }
        )
        records = records[:-1]

        class BrokenDecode(FakeTokenizer):
            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                text = super().decode(ids, skip_special_tokens, clean_up_tokenization_spaces)
                return "X" if text == "س" else text

        with self.assertRaises(common.E1ValidationError):
            tok.audit_tokenizer_stage(records, BrokenDecode(), "quick")

        class InvalidIds(FakeTokenizer):
            def __call__(self, text, add_special_tokens=False, truncation=False, return_tensors=None):
                if text == "س":
                    return {"input_ids": [9000]}
                return super().__call__(text, add_special_tokens, truncation, return_tensors)

        with self.assertRaises(common.E1ValidationError):
            tok.audit_tokenizer_stage(records, InvalidIds(), "quick")


if __name__ == "__main__":
    unittest.main()
