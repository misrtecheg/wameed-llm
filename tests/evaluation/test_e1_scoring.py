"""Focused synthetic tests for E1 option scoring and validation loss."""

from __future__ import annotations

import hashlib
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_runtime as runtime
from wameed.evaluation import e1_scoring as scoring
from model.model_wameed import WameedConfig, WameedForCausalLM


TOKENIZER_IDENTITY_HEX = hashlib.sha256(b"fake-e1-tokenizer").hexdigest()
SPECIAL = {
    "doc_end": 0,
    "turn_end": 2,
    "pad": 0,
    "bos": 1,
    "unk": 0,
    "chat_stop": [0, 2],
    "raw_stop": [0],
}


class FakeTokenizer:
    """Character-level offline tokenizer with literal special tokens and optional merges."""

    def __init__(self, merge_pairs=None, vocab_size=160):
        self.vocab_size = vocab_size
        self._special = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
        self._char_to_id = {chr(code): code for code in range(32, 127)}
        self._char_to_id.update({"\t": 3, "\n": 4, "\r": 5})
        self._id_to_char = {code: chr(code) for code in range(32, 127)}
        self._id_to_char.update({3: "\t", 4: "\n", 5: "\r"})
        self._merge_pairs = dict(merge_pairs or {})
        self.encode_calls = 0

    def __len__(self):
        return self.vocab_size

    def id_to_token(self, token_id):
        for literal, special_id in self._special.items():
            if token_id == special_id:
                return literal
        return self._id_to_char.get(token_id, f"<unk{token_id}>")

    def convert_ids_to_tokens(self, token_id):
        return self.id_to_token(token_id)

    def encode(self, text):
        self.encode_calls += 1
        ids = []
        position = 0
        literals = sorted(self._special.items(), key=lambda item: -len(item[0]))
        merge_items = sorted(self._merge_pairs.items(), key=lambda item: -len(item[0]))
        while position < len(text):
            matched = False
            for literal, special_id in literals:
                if text.startswith(literal, position):
                    ids.append(special_id)
                    position += len(literal)
                    matched = True
                    break
            if matched:
                continue
            for literal, token_id in merge_items:
                if text.startswith(literal, position):
                    ids.append(token_id)
                    position += len(literal)
                    matched = True
                    break
            if matched:
                continue
            char = text[position]
            if char not in self._char_to_id:
                raise KeyError(f"fake tokenizer has no token for {char!r}")
            ids.append(self._char_to_id[char])
            position += 1
        return ids

    def __call__(self, text, add_special_tokens=False, truncation=False, **kwargs):
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        parts = []
        for token_id in ids:
            if skip_special_tokens and token_id in (0, 1, 2):
                continue
            parts.append(self.id_to_token(token_id))
        return "".join(parts)


class FixedIdsTokenizer(FakeTokenizer):
    """Returns a fixed raw-ID sequence for any text; used for long-document tests."""

    def __init__(self, raw_ids):
        super().__init__()
        self._raw_ids = list(raw_ids)

    def encode(self, text):
        self.encode_calls += 1
        return list(self._raw_ids)


def make_adapter(overrides=None):
    adapter = {
        "load_verified_native": lambda *args, **kwargs: None,
        "format_pretrain_input": lambda tokenizer, text: "<|im_start|>" + text,
        "prepare_generation_inputs": lambda *args, **kwargs: None,
        "resolve_special_ids": lambda tokenizer, strict=True: dict(SPECIAL),
        "tokenizer_identity": lambda tokenizer: TOKENIZER_IDENTITY_HEX,
    }
    if overrides:
        adapter.update(overrides)
    return adapter


class BiasLogitModel:
    """Constant token bias at every position; records every input sequence."""

    def __init__(self, vocab_size, bias=None, training=False, logits_override=None):
        self.vocab = vocab_size
        self.bias = dict(bias or {})
        self.training = training
        self.logits_override = logits_override
        self.inputs = []
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return [self._param]

    def modules(self):
        return [self]

    def __call__(self, input_ids):
        sequence = input_ids.tolist()[0]
        self.inputs.append(list(sequence))
        if self.logits_override is not None:
            return SimpleNamespace(logits=self.logits_override(sequence, self.vocab))
        logits = torch.zeros((1, len(sequence), self.vocab), dtype=torch.float32)
        for token_id, value in self.bias.items():
            logits[0, :, token_id] = float(value)
        return SimpleNamespace(logits=logits)


class NextTokenModel:
    """Strongly favors a fixed transition from each training token to its next token."""

    def __init__(self, vocab_size, next_map, boost=40.0):
        self.vocab = vocab_size
        self.next_map = dict(next_map)
        self.boost = boost
        self.training = False
        self.inputs = []
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return [self._param]

    def modules(self):
        return [self]

    def __call__(self, input_ids):
        sequence = input_ids.tolist()[0]
        self.inputs.append(list(sequence))
        logits = torch.zeros((1, len(sequence), self.vocab), dtype=torch.float32)
        for position, token_id in enumerate(sequence):
            target = self.next_map.get(token_id, token_id)
            logits[0, position, target] = self.boost
        return SimpleNamespace(logits=logits)


class PerfectWindowModel:
    """Sets next-token logits from a known full validation sequence for each window."""

    def __init__(self, full_ids, vocab_size, training=False):
        self.full_ids = list(full_ids)
        self.vocab = vocab_size
        self.training = training
        self.calls = []
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return [self._param]

    def modules(self):
        return [self]

    def __call__(self, input_ids):
        window = input_ids.tolist()[0]
        found = None
        for start in range(0, len(self.full_ids) - len(window) + 1):
            if self.full_ids[start:start + len(window)] == window:
                found = start
                break
        if found is None:
            raise AssertionError("window not found in full validation sequence")
        self.calls.append((found, list(window)))
        logits = torch.zeros((1, len(window), self.vocab), dtype=torch.float32)
        for position in range(len(window) - 1):
            next_token = self.full_ids[found + position + 1]
            logits[0, position, next_token] = 50.0
        return SimpleNamespace(logits=logits)


class AlternativeScoringTests(unittest.TestCase):
    def test_suffix_only_probabilities_and_no_context_crediting(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer))
        option = "bc"
        target_expected = [ord(" "), ord("b"), ord("c")]
        results = []
        for prompt in ("a", "a much longer prompt"):
            result = scoring.score_option_alternative(
                model, tokenizer, adapter, prompt, option
            )
            results.append(result)
            self.assertTrue(result["eligible"])
            self.assertFalse(result["boundary_merge"])
            self.assertTrue(result["prefix_exact"])
            prefix_ids = [1] + tokenizer.encode(prompt)
            full_ids = prefix_ids + target_expected
            self.assertEqual(result["prefix_ids"], prefix_ids)
            self.assertEqual(result["full_ids"], full_ids)
            self.assertEqual(result["target_span"], [len(prefix_ids), len(full_ids)])
            self.assertEqual(result["target_ids"], target_expected)
            self.assertEqual(result["target_token_count"], 3)
            self.assertEqual(len(result["per_token_log_probs"]), 3)
            self.assertEqual(result["prediction_logit_span"]["start"], len(prefix_ids) - 1)
            self.assertEqual(result["prediction_logit_span"]["end_exclusive"], len(full_ids) - 1)
            self.assertEqual(model.inputs[-1], full_ids)
            expected_per_token = -math.log(len(tokenizer))
            for value in result["per_token_log_probs"]:
                self.assertAlmostEqual(value, expected_per_token, places=12)
            self.assertAlmostEqual(result["sum_log_prob"], 3 * expected_per_token, places=12)
            self.assertAlmostEqual(result["mean_log_prob"], expected_per_token, places=12)
            self.assertNotIn(0, result["target_ids"])
        self.assertAlmostEqual(results[0]["sum_log_prob"], results[1]["sum_log_prob"], places=12)
        self.assertNotEqual(len(results[0]["full_ids"]), len(results[1]["full_ids"]))

    def test_predictor_positions_align_to_target_tokens(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        # Prompt "a": prefix [1, 'a']; completion " b": target [space, 'b'].
        model = NextTokenModel(
            len(tokenizer),
            {1: ord("a"), ord("a"): ord(" "), ord(" "): ord("b")},
        )
        result = scoring.score_option_alternative(
            model, tokenizer, adapter, "a", "b"
        )
        self.assertTrue(result["eligible"])
        self.assertEqual(result["prefix_ids"], [1, ord("a")])
        self.assertEqual(result["target_ids"], [ord(" "), ord("b")])
        self.assertEqual(result["target_token_count"], 2)
        self.assertGreater(result["sum_log_prob"], -0.001)
        for value in result["per_token_log_probs"]:
            self.assertGreater(value, -0.001)

    def test_boundary_merge_flags_ineligible_without_forward(self):
        tokenizer = FakeTokenizer(merge_pairs={"a ": 8})
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer))
        result = scoring.score_option_alternative(
            model, tokenizer, adapter, "za", "b"
        )
        self.assertFalse(result["eligible"])
        self.assertTrue(result["boundary_merge"])
        self.assertFalse(result["prefix_exact"])
        self.assertIn("boundary_merge_prefix", result["exclusion_reasons"])
        self.assertEqual(result["target_ids"], [])
        self.assertIsNone(result["target_span"])
        self.assertIsNone(result["sum_log_prob"])
        self.assertFalse(result["evaluated"])
        self.assertEqual(model.inputs, [])

    def test_input_limit_excludes_without_forward_or_truncation(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer))
        result = scoring.score_option_alternative(
            model, tokenizer, adapter, "abc", "xyz", max_input_tokens=5
        )
        self.assertFalse(result["eligible"])
        self.assertIn("input_exceeds_max_tokens", result["exclusion_reasons"])
        self.assertGreater(len(result["full_ids"]), 5)
        self.assertEqual(result["target_span"], [1 + 3, 1 + 3 + 4])
        self.assertEqual(result["full_token_count"], len(result["full_ids"]))
        self.assertIsNone(result["sum_log_prob"])
        self.assertFalse(result["evaluated"])
        self.assertEqual(model.inputs, [])

    def test_option_scoring_rejects_invalid_inputs_and_bad_logits(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer))
        with self.assertRaises(common.E1ValidationError):
            scoring.score_option_alternative(model, tokenizer, adapter, "a", "")
        with self.assertRaises(common.E1ValidationError):
            scoring.build_scoring_prefix(tokenizer, adapter, "")

        def nan_logits(sequence, vocab):
            return torch.full((1, len(sequence), vocab), float("nan"))

        bad = BiasLogitModel(len(tokenizer), logits_override=nan_logits)
        with self.assertRaises(runtime.E1RuntimeTechnicalError):
            scoring.score_option_alternative(bad, tokenizer, adapter, "a", "b")

        def short_logits(sequence, vocab):
            return torch.zeros((1, len(sequence) - 1, vocab))

        bad_shape = BiasLogitModel(len(tokenizer), logits_override=short_logits)
        with self.assertRaises(runtime.E1RuntimeTechnicalError):
            scoring.score_option_alternative(bad_shape, tokenizer, adapter, "a", "b")

        training = BiasLogitModel(len(tokenizer), training=True)
        with self.assertRaises(common.E1ValidationError):
            scoring.score_option_alternative(training, tokenizer, adapter, "a", "b")
        self.assertEqual(training.inputs, [])

        with self.assertRaises(common.E1ValidationError):
            scoring.build_scoring_prefix(
                tokenizer,
                make_adapter(overrides={"format_pretrain_input": lambda tok, text: text}),
                "a",
            )


class ChoiceRowTests(unittest.TestCase):
    def _row(self, case_id, pair_id=None, options=("a", "b"), reference="a",
             prompt="q", family_id=None, category=None, task="grammar", register=None):
        row = {
            "case_id": case_id,
            "task": task,
            "source": "synthetic",
            "prompt": prompt,
            "options": list(options),
            "reference_answer": reference,
        }
        if pair_id is not None:
            row["pair_id"] = pair_id
        if family_id is not None:
            row["family_id"] = family_id
        if category is not None:
            row["category"] = category
        if register is not None:
            row["register"] = register
        return row

    def test_decision_margin_ties_and_length_sensitivity(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()

        model = BiasLogitModel(len(tokenizer), bias={ord("a"): 5.0, ord("b"): 0.0})
        result = scoring.score_choice_row(
            model, tokenizer, adapter,
            self._row("g1", pair_id="p1", options=("a", "b"), reference="a"),
        )
        self.assertTrue(result["row_eligible"])
        self.assertEqual(result["decision"], "option_0")
        self.assertEqual(result["selected_option_index"], 0)
        self.assertEqual(result["selected_option_text"], "a")
        self.assertTrue(result["correct"])
        self.assertFalse(result["tie"])
        self.assertAlmostEqual(result["margin_option0_minus_option1"], 5.0, places=9)
        self.assertAlmostEqual(result["abs_margin"], 5.0, places=9)
        self.assertTrue(result["equal_token_length"])
        self.assertFalse(result["length_sensitivity"])
        self.assertEqual(len(result["alternatives"]), 2)
        # The model saw only prefix + single-space option; never reference hints.
        format_prefix = "<|im_start|>q"
        self.assertEqual(model.inputs[0], tokenizer.encode(format_prefix + " a"))
        self.assertEqual(model.inputs[1], tokenizer.encode(format_prefix + " b"))

        wrong = scoring.score_choice_row(
            model, tokenizer, adapter,
            self._row("g2", pair_id="p1", options=("b", "a"), reference="b"),
        )
        self.assertEqual(wrong["decision"], "option_1")
        self.assertFalse(wrong["correct"])

        unequal = scoring.score_choice_row(
            model, tokenizer, adapter,
            self._row("g3", pair_id="p2", options=("a", "bb"), reference="a"),
        )
        self.assertTrue(unequal["row_eligible"])
        self.assertFalse(unequal["equal_token_length"])
        self.assertTrue(unequal["length_sensitivity"])
        self.assertEqual(unequal["alternatives"][0]["target_token_count"], 2)
        self.assertEqual(unequal["alternatives"][1]["target_token_count"], 3)

    def test_tie_within_tolerance_and_non_tie_beyond_tolerance(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        equal = BiasLogitModel(len(tokenizer), bias={ord("a"): 0.0, ord("b"): 0.0})
        tie = scoring.score_choice_row(
            equal, tokenizer, adapter, self._row("tie", pair_id="p1")
        )
        self.assertTrue(tie["row_eligible"])
        self.assertTrue(tie["tie"])
        self.assertEqual(tie["decision"], "tie")
        self.assertIsNone(tie["selected_option_index"])
        self.assertIsNone(tie["selected_option_text"])
        self.assertFalse(tie["correct"])
        self.assertLessEqual(tie["abs_margin"], 1e-8)

        tiny = BiasLogitModel(len(tokenizer), bias={ord("a"): 1e-9, ord("b"): 0.0})
        near = scoring.score_choice_row(
            tiny, tokenizer, adapter, self._row("near", pair_id="p2")
        )
        self.assertTrue(near["tie"])
        self.assertLessEqual(near["abs_margin"], 1e-8)

        beyond = BiasLogitModel(len(tokenizer), bias={ord("a"): 1e-6, ord("b"): 0.0})
        decided = scoring.score_choice_row(
            beyond, tokenizer, adapter, self._row("beyond", pair_id="p3")
        )
        self.assertFalse(decided["tie"])
        self.assertEqual(decided["decision"], "option_0")
        self.assertTrue(decided["correct"])
        self.assertGreater(decided["abs_margin"], 1e-8)

    def test_invalid_row_reference_and_prompt_validation(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer))
        bad_reference = self._row("bad", pair_id="p1", reference="z")
        with self.assertRaises(common.E1ValidationError):
            scoring.score_choice_row(model, tokenizer, adapter, bad_reference)
        self.assertEqual(model.inputs, [])
        missing_reference = self._row("missing", pair_id="p1")
        del missing_reference["reference_answer"]
        with self.assertRaises(common.E1ValidationError):
            scoring.score_choice_row(model, tokenizer, adapter, missing_reference)
        with self.assertRaises(common.E1ValidationError):
            scoring.score_choice_row(
                model, tokenizer, adapter, self._row("empty", prompt="")
            )
        with self.assertRaises(common.E1ValidationError):
            scoring.score_choice_row(
                model, tokenizer, adapter,
                self._row("one", options=("a",)),
            )
        training = BiasLogitModel(len(tokenizer), training=True)
        with self.assertRaises(common.E1ValidationError):
            scoring.score_choice_row(training, tokenizer, adapter, self._row("tr", pair_id="p1"))
        self.assertEqual(training.inputs, [])

    def test_pair_analysis_excludes_ineligible_pair_but_retains_records(self):
        tokenizer = FakeTokenizer(merge_pairs={"a ": 8})
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer), bias={ord("a"): 5.0, ord("b"): 0.0})
        rows = [
            self._row("g1", pair_id="p1", options=("a", "b"), reference="a"),
            self._row("g2", pair_id="p1", options=("b", "aa"), reference="b"),
            self._row("h1", pair_id="p2", options=("a", "b"), reference="a"),
            self._row("h2", pair_id="p2", options=("a", "b"), reference="a"),
            self._row("i1", pair_id="p3", options=("a", "b"), reference="a"),
            self._row("i2", pair_id="p3", options=("a", "b"), reference="a", prompt="za"),
        ]
        summary = scoring.score_choice_rows(model, tokenizer, adapter, rows)
        self.assertEqual(summary["row_count"], 6)
        self.assertEqual(len(summary["rows"]), 6)
        by_id = {row["case_id"]: row for row in summary["rows"]}
        self.assertFalse(by_id["i2"]["row_eligible"])
        self.assertIn("option_0:boundary_merge_prefix", by_id["i2"]["ineligible_reasons"])
        self.assertEqual(len(by_id["i2"]["alternatives"]), 2)
        self.assertEqual(summary["overall"]["eligible_rows"], 5)
        self.assertEqual(summary["overall"]["ineligible_rows"], 1)
        self.assertEqual(summary["overall"]["correct"], 4)
        self.assertEqual(summary["overall"]["incorrect"], 1)
        self.assertAlmostEqual(summary["overall"]["accuracy"], 4 / 5)
        self.assertEqual(summary["equal_token_length"]["eligible_rows"], 4)
        self.assertEqual(summary["equal_token_length"]["correct"], 4)
        self.assertEqual(summary["equal_token_length"]["accuracy"], 1.0)
        self.assertEqual(summary["equal_token_length"]["length_sensitivity_flag_count"], 1)
        pairs = summary["pairs"]
        self.assertEqual(pairs["total_pair_ids"], 3)
        self.assertEqual(pairs["pairs_with_two_rows"], 3)
        self.assertEqual(pairs["paired_pairs_eligible"], 2)
        self.assertEqual(pairs["pairs_excluded_ineligible"], 1)
        self.assertEqual(pairs["both_correct_pairs"], 1)
        self.assertAlmostEqual(pairs["paired_accuracy"], 0.5)
        pair_by_id = {p["pair_id"]: p for p in pairs["by_pair"]}
        self.assertFalse(pair_by_id["p3"]["pair_eligible"])
        self.assertTrue(pair_by_id["p2"]["both_rows_correct"])
        self.assertFalse(pair_by_id["p1"]["both_rows_correct"])

    def test_family_all_four_correct_and_strata(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer), bias={ord("a"): 5.0, ord("b"): 0.0})
        rows = [
            self._row("f1-1", pair_id="p1", family_id="f1", category="same_gender", task="pronoun"),
            self._row("f1-2", pair_id="p1", family_id="f1", category="same_gender", task="pronoun"),
            self._row("f1-3", pair_id="p2", family_id="f1", category="gender", task="pronoun"),
            self._row("f1-4", pair_id="p2", family_id="f1", category="gender", task="pronoun"),
            self._row("f2-1", pair_id="p3", family_id="f2", category="same_gender", task="pronoun"),
            self._row("f2-2", pair_id="p3", family_id="f2", category="same_gender", task="pronoun"),
            self._row("f2-3", pair_id="p4", family_id="f2", category="gender", task="pronoun"),
            self._row("f2-4", pair_id="p4", family_id="f2", category="gender", task="pronoun", reference="b"),
        ]
        summary = scoring.score_choice_rows(model, tokenizer, adapter, rows)
        families = summary["families"]
        self.assertEqual(families["total_family_ids"], 2)
        self.assertEqual(families["families_with_four_rows"], 2)
        self.assertEqual(families["fully_eligible_families"], 2)
        self.assertEqual(families["all_four_correct_families"], 1)
        self.assertAlmostEqual(families["all_four_correct_rate"], 0.5)
        self.assertEqual(families["required_correct_for_complete_family"], 4)
        by_family = {f["family_id"]: f for f in families["by_family"]}
        self.assertTrue(by_family["f1"]["all_four_correct"])
        self.assertEqual(by_family["f1"]["correct_rows"], 4)
        self.assertFalse(by_family["f2"]["all_four_correct"])
        self.assertEqual(by_family["f2"]["correct_rows"], 3)
        self.assertEqual(set(summary["by_category"]), {"gender", "same_gender"})
        self.assertEqual(summary["by_category"]["same_gender"]["correct"], 4)
        self.assertEqual(summary["by_category"]["gender"]["correct"], 3)
        self.assertIn("pronoun", summary["by_task"])
        grammar_summary = scoring.score_choice_rows(
            model, tokenizer, adapter,
            [self._row("g1", pair_id="p1", register="msa")],
        )
        self.assertNotIn("families", grammar_summary)
        self.assertEqual(grammar_summary["by_register"]["msa"]["correct"], 1)
        self.assertEqual(grammar_summary["overall"]["ties"], 0)


class ValidationWindowTests(unittest.TestCase):
    def test_exact_window_counts_and_coverage(self):
        cases = {340: [339], 341: [339, 1], 511: [339, 170, 1], 2: [1], 170: [169], 171: [170]}
        for token_count, expected_counts in cases.items():
            windows = scoring.plan_validation_windows(token_count)
            counts = [w["scored_target_count"] for w in windows]
            self.assertEqual(counts, expected_counts, token_count)
            self.assertEqual(sum(counts), token_count - 1)
            covered = []
            for window in windows:
                self.assertLessEqual(window["input_token_count"], 340)
                self.assertEqual(window["input_end"] - window["input_start"], window["input_token_count"])
                self.assertGreaterEqual(window["predictor_local_start"], 0)
                self.assertEqual(
                    window["predictor_local_end_exclusive"] - window["predictor_local_start"],
                    window["scored_target_count"],
                )
                self.assertEqual(
                    window["target_local_end_exclusive"] - window["target_local_start"],
                    window["scored_target_count"],
                )
                self.assertEqual(
                    window["predictor_local_start"],
                    window["target_local_start"] - 1,
                )
                covered.extend(
                    range(window["scored_target_start"], window["scored_target_end"] + 1)
                )
            self.assertEqual(covered, list(range(1, token_count)))
            self.assertEqual(len(covered), len(set(covered)))

        windows_341 = scoring.plan_validation_windows(341)
        self.assertEqual(
            [(w["input_start"], w["input_end"]) for w in windows_341],
            [(0, 340), (170, 341)],
        )
        self.assertEqual(windows_341[1]["scored_target_start"], 340)
        self.assertEqual(windows_341[1]["scored_target_end"], 340)
        self.assertEqual(windows_341[1]["predictor_local_start"], 169)
        windows_511 = scoring.plan_validation_windows(511)
        self.assertEqual(
            [(w["input_start"], w["input_end"]) for w in windows_511],
            [(0, 340), (170, 510), (340, 511)],
        )

    def test_invalid_window_parameters_rejected(self):
        with self.assertRaises(common.E1ValidationError):
            scoring.plan_validation_windows(1)
        with self.assertRaises(common.E1ValidationError):
            scoring.plan_validation_windows(10, window_size=1)
        with self.assertRaises(common.E1ValidationError):
            scoring.plan_validation_windows(10, stride=0)
        with self.assertRaises(common.E1ValidationError):
            scoring.plan_validation_windows(10, window_size=5, stride=6)


class ValidationDocumentScoringTests(unittest.TestCase):
    def test_tokenizes_once_with_one_bos_and_one_real_eos(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        record = scoring.tokenize_validation_document(
            tokenizer, adapter, "abc", document_index=3, document_id="doc-3"
        )
        self.assertEqual(tokenizer.encode_calls, 1)
        self.assertEqual(record["token_ids"], [1, ord("a"), ord("b"), ord("c"), 0])
        self.assertEqual(record["raw_token_count"], 3)
        self.assertEqual(record["token_count"], 5)
        self.assertEqual(record["bos_id"], 1)
        self.assertEqual(record["eos_id"], 0)
        self.assertTrue(record["eos_added_as_real_target"])
        self.assertEqual(record["document_index"], 3)
        self.assertEqual(record["document_id"], "doc-3")

        with self.assertRaises(common.E1ValidationError):
            scoring.tokenize_validation_document(tokenizer, adapter, "")
        with self.assertRaises(common.E1ValidationError):
            scoring.tokenize_validation_document(
                tokenizer, adapter, "a<|endoftext|>b"
            )
        bad = FixedIdsTokenizer([999])
        with self.assertRaises(common.E1ValidationError):
            scoring.tokenize_validation_document(bad, adapter, "doc")

    def test_scores_targets_from_previous_logits_and_includes_eos_target(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = NextTokenModel(
            len(tokenizer),
            {1: ord("a"), ord("a"): ord("b"), ord("b"): ord("c"), ord("c"): 0},
        )
        record = scoring.score_validation_document(
            model, tokenizer, adapter, "abc", document_index=0, document_id="doc-1"
        )
        token_ids = [1, ord("a"), ord("b"), ord("c"), 0]
        self.assertEqual(record["token_ids"], token_ids)
        self.assertEqual(record["token_count"], 5)
        self.assertEqual(record["expected_target_count"], 4)
        self.assertEqual(record["target_count"], 4)
        self.assertEqual(len(record["windows"]), 1)
        window = record["windows"][0]
        self.assertEqual(window["scored_target_start"], 1)
        self.assertEqual(window["scored_target_end"], 4)
        self.assertEqual(window["scored_target_count"], 4)
        self.assertEqual(window["scored_target_ids"], token_ids[1:])
        self.assertEqual(window["scored_target_ids"][-1], 0)
        self.assertLess(record["nll_sum"], 1e-3)
        self.assertLess(abs(record["mean_nll"]), 1e-3)
        self.assertAlmostEqual(record["perplexity"], math.exp(record["mean_nll"]))
        self.assertGreaterEqual(record["perplexity"], 1.0)
        self.assertLess(record["perplexity"], 1.001)
        self.assertEqual(model.inputs, [token_ids])
        self.assertEqual(record["window_size"], 340)
        self.assertEqual(record["stride"], 170)

    def test_341_tokens_windows_shift_and_targets_counted_once(self):
        raw_ids = [32 + (index % 90) for index in range(339)]
        tokenizer = FixedIdsTokenizer(raw_ids)
        adapter = make_adapter()
        full_ids = [1] + raw_ids + [0]
        self.assertEqual(len(full_ids), 341)
        model = PerfectWindowModel(full_ids, len(tokenizer))
        record = scoring.score_validation_document(
            model, tokenizer, adapter, "doc", document_index=0, document_id="doc-341"
        )
        self.assertEqual(tokenizer.encode_calls, 1)
        self.assertEqual(record["token_count"], 341)
        self.assertEqual(record["target_count"], 340)
        counts = [w["scored_target_count"] for w in record["windows"]]
        self.assertEqual(counts, [339, 1])
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[0], (0, full_ids[0:340]))
        self.assertEqual(model.calls[1], (170, full_ids[170:341]))
        first, second = record["windows"]
        self.assertEqual(first["scored_target_ids"], full_ids[1:340])
        self.assertEqual(second["scored_target_ids"], [full_ids[340]])
        self.assertEqual(second["scored_target_ids"], [0])
        scored_all = first["scored_target_ids"] + second["scored_target_ids"]
        self.assertEqual(scored_all, full_ids[1:])
        self.assertEqual(len(scored_all), len(set(range(1, 341))))
        self.assertEqual(sum(record["windows"][i]["scored_target_count"] for i in range(2)), 340)
        self.assertAlmostEqual(
            record["nll_sum"],
            math.fsum(w["nll_sum"] for w in record["windows"]),
            places=15,
        )
        self.assertLess(record["nll_sum"], 1e-3)

    def test_pooling_uses_total_targets_not_average_document_perplexity(self):
        records = [
            {"target_count": 3, "nll_sum": 3.0},
            {"target_count": 1, "nll_sum": 5.0},
        ]
        pooled = scoring.pool_validation_records(records)
        self.assertEqual(pooled["document_count"], 2)
        self.assertEqual(pooled["total_scored_targets"], 4)
        self.assertAlmostEqual(pooled["total_nll"], 8.0)
        self.assertAlmostEqual(pooled["mean_nll"], 2.0)
        self.assertAlmostEqual(pooled["perplexity"], math.exp(2.0))
        self.assertFalse(pooled["perplexity_unavailable"])
        average_doc_ppl = (math.exp(1.0) + math.exp(5.0)) / 2
        self.assertNotAlmostEqual(pooled["perplexity"], average_doc_ppl, places=3)
        self.assertIn("not an average of document perplexities", pooled["pooling"])

        empty = scoring.pool_validation_records([])
        self.assertEqual(empty["total_scored_targets"], 0)
        self.assertIsNone(empty["mean_nll"])
        self.assertIsNone(empty["perplexity"])
        self.assertTrue(empty["perplexity_unavailable"])
        zero = scoring.pool_validation_records([{"target_count": 0, "nll_sum": 0.0}])
        self.assertIsNone(zero["mean_nll"])
        self.assertTrue(zero["perplexity_unavailable"])

    def test_nonfinite_logits_training_mode_and_documents_validation(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()

        def nan_logits(sequence, vocab):
            return torch.full((1, len(sequence), vocab), float("nan"))

        bad = BiasLogitModel(len(tokenizer), logits_override=nan_logits)
        with self.assertRaises(runtime.E1RuntimeTechnicalError):
            scoring.score_validation_document(bad, tokenizer, adapter, "abc")

        training = BiasLogitModel(len(tokenizer), training=True)
        with self.assertRaises(common.E1ValidationError):
            scoring.score_validation_document(training, tokenizer, adapter, "abc")
        self.assertEqual(training.inputs, [])

        model = BiasLogitModel(len(tokenizer))
        with self.assertRaises(common.E1ValidationError):
            scoring.score_validation_documents(
                model, tokenizer, adapter,
                [{"document_id": "d1", "text": "a"}, {"document_id": "d1", "text": "b"}],
            )
        with self.assertRaises(common.E1ValidationError):
            scoring.score_validation_documents(
                model, tokenizer, adapter, [{"document_id": "", "text": "a"}]
            )
        with self.assertRaises(common.E1ValidationError):
            scoring.pool_validation_records(
                [{"target_count": 1, "nll_sum": float("nan")}]
            )

    def test_score_validation_documents_returns_pooled_summary(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = BiasLogitModel(len(tokenizer))
        result = scoring.score_validation_documents(
            model, tokenizer, adapter,
            [
                {"document_id": "d1", "text": "a"},
                {"document_id": "d2", "text": "bc"},
            ],
        )
        self.assertEqual(result["window_size"], 340)
        self.assertEqual(result["stride"], 170)
        self.assertEqual(result["document_count"], 2)
        self.assertEqual(len(result["documents"]), 2)
        expected_targets = 2 + 3  # (1+1+1-1) + (1+2+1-1)
        self.assertEqual(result["documents"][0]["target_count"], 2)
        self.assertEqual(result["documents"][1]["target_count"], 3)
        pooled = result["pooled"]
        self.assertEqual(pooled["total_scored_targets"], expected_targets)
        self.assertAlmostEqual(
            pooled["total_nll"],
            math.fsum(d["nll_sum"] for d in result["documents"]),
        )
        self.assertAlmostEqual(
            pooled["mean_nll"], pooled["total_nll"] / expected_targets
        )
        self.assertAlmostEqual(pooled["perplexity"], math.exp(pooled["mean_nll"]))
        self.assertEqual([d["document_index"] for d in result["documents"]], [0, 1])
        self.assertEqual([d["document_id"] for d in result["documents"]], ["d1", "d2"])


class TinyModelScoringTests(unittest.TestCase):
    def test_tiny_wameed_model_scoring_and_validation_have_no_training_side_effects(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        config = WameedConfig(
            hidden_size=16,
            num_hidden_layers=1,
            use_moe=False,
            vocab_size=len(tokenizer),
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=340,
            flash_attn=False,
            dropout=0.0,
            inference_rope_scaling=False,
            tie_word_embeddings=True,
        )
        model = WameedForCausalLM(config).eval()
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}

        option_result = scoring.score_option_alternative(
            model, tokenizer, adapter, "Hi", "a"
        )
        self.assertTrue(option_result["eligible"])
        self.assertTrue(math.isfinite(option_result["sum_log_prob"]))
        self.assertEqual(option_result["target_token_count"], 2)

        validation_result = scoring.score_validation_document(
            model, tokenizer, adapter, "abc", document_index=0, document_id="tiny"
        )
        self.assertEqual(validation_result["target_count"], 4)
        self.assertTrue(math.isfinite(validation_result["nll_sum"]))
        self.assertTrue(math.isfinite(validation_result["perplexity"]))

        self.assertFalse(model.training)
        self.assertFalse(any(module.training for module in model.modules()))
        self.assertTrue(all(param.grad is None for param in model.parameters()))
        after = model.state_dict()
        self.assertEqual(set(before), set(after))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, after[key]), key)


if __name__ == "__main__":
    unittest.main()
