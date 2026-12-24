"""Focused tests for E1 input validation, case manifests and simple baselines."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_inputs as inputs


def synthetic_diagnostic_records():
    records = []
    # Tokenizer: quick (4/category) then extended (20/category).
    for phase, per_cat in (("quick", 4), ("extended", 20)):
        for cat in common.TOKENIZER_CATEGORIES:
            for i in range(per_cat):
                records.append(
                    {
                        "id": f"tok-{phase}-{cat}-{i}",
                        "split": "diagnostic",
                        "task": "tokenizer",
                        "phase": phase,
                        "category": cat,
                        "text": "نص تجريبي",
                    }
                )
    # Completion: 8 MSA + 8 Egyptian.
    for i in range(16):
        records.append(
            {
                "id": f"comp-{i:02d}",
                "split": "diagnostic",
                "task": "completion",
                "category": "msa" if i < 8 else "egyptian",
                "prompt": f"prompt {i}",
            }
        )
    # Grammar: 24 rows, 12 pairs.
    for pair_index in range(12):
        for member in range(2):
            records.append(
                {
                    "id": f"G{pair_index + 1:02d}-{member + 1}",
                    "split": "diagnostic",
                    "task": "grammar",
                    "pair_id": f"G{pair_index + 1:02d}",
                    "prompt": f"grammar prompt {pair_index}-{member}",
                    "options": ["خيار-أ", "خيار-ب"],
                    "answer": "خيار-أ" if member == 0 else "خيار-ب",
                    "register": "msa",
                }
            )
    # Pronoun: 8 families, each 2 pairs x 2 rows; strata 8 gender / 24 same_gender.
    row_number = 0
    for family_index in range(8):
        stratum = "gender" if family_index < 2 else "same_gender"
        for pair_local in range(2):
            pair_id = f"P{family_index * 2 + pair_local + 1:02d}"
            for member in range(2):
                first = f"اسم{row_number}"
                other = f"اسم{row_number + 100}"
                answer = first if row_number < 16 else other
                records.append(
                    {
                        "id": f"P{family_index + 1:02d}-{pair_local + 1}-{member + 1}",
                        "split": "diagnostic",
                        "task": "pronoun",
                        "family_id": f"P{family_index + 1:02d}",
                        "pair_id": pair_id,
                        "category": stratum,
                        "prompt": f"بداية {first} ثم {other} نهاية",
                        "options": [first, other],
                        "answer": answer,
                        "first_name": first,
                        "pronoun_field": "هو",
                    }
                )
                row_number += 1
    # Fact: 16 rows in 8 two-wording groups.
    for fact_index in range(8):
        for member in range(2):
            records.append(
                {
                    "id": f"F{fact_index + 1:02d}-{member + 1}",
                    "split": "diagnostic",
                    "task": "fact",
                    "fact_id": f"F{fact_index + 1:02d}",
                    "prompt": f"fact prompt {fact_index}-{member}",
                    "accepted": ["إجابة", "جواب"],
                    "reference_topic": f"hidden-topic-{fact_index}",
                }
            )
    return records


class DiagnosticValidationTests(unittest.TestCase):
    def test_valid_synthetic_diagnostic_set(self):
        records = synthetic_diagnostic_records()
        self.assertEqual(len(records), 232)
        summary = inputs.validate_diagnostic_records(records)
        self.assertEqual(summary["unique_ids"], 232)
        self.assertEqual(summary["task_counts"], {
            "completion": 16, "fact": 16, "grammar": 24, "pronoun": 32, "tokenizer": 144,
        })
        self.assertEqual(summary["grammar_pairs"], 12)
        self.assertEqual(summary["pronoun_families"], 8)
        self.assertEqual(summary["pronoun_pairs"], 16)
        self.assertEqual(summary["pronoun_strata"], {"gender": 8, "same_gender": 24})
        self.assertEqual(summary["fact_groups"], 8)
        baseline = summary["first_name_baseline"]
        self.assertEqual(baseline["correct"], 16)
        self.assertEqual(baseline["total"], 32)
        self.assertEqual(baseline["first_mention_matches_first_name"], 32)
        self.assertEqual(baseline["ties"], 0)
        self.assertEqual(baseline["missing_candidates"], 0)
        self.assertEqual(baseline["by_stratum"]["gender"]["total"], 8)

    def test_invalid_references_raise(self):
        records = synthetic_diagnostic_records()
        bad = synthetic_diagnostic_records()
        bad[0]["id"] = bad[1]["id"]
        with self.assertRaises(common.E1ValidationError):
            inputs.validate_diagnostic_records(bad)

        bad = synthetic_diagnostic_records()
        for row in bad:
            if row["task"] == "pronoun":
                row["answer"] = row["first_name"]
        with self.assertRaises(common.E1ValidationError):
            inputs.validate_diagnostic_records(bad)

        bad = synthetic_diagnostic_records()
        for row in bad:
            if row["task"] == "fact":
                row["reference_topic"] = None
                del row["reference_topic"]
                break
        with self.assertRaises(common.E1ValidationError):
            inputs.validate_diagnostic_records(bad)

        bad = synthetic_diagnostic_records()
        bad = [r for r in bad if not (r["task"] == "completion" and r["id"] == "comp-00")]
        with self.assertRaises(common.E1ValidationError):
            inputs.validate_diagnostic_records(bad)

    def test_first_mention_rule_ignores_answer_and_handles_ties(self):
        self.assertEqual(inputs.first_mention_from_text("first Alpha then Beta", ["Alpha", "Beta"]), "Alpha")
        self.assertEqual(inputs.first_mention_from_text("Beta first then Alpha", ["Alpha", "Beta"]), "Beta")
        self.assertIsNone(inputs.first_mention_from_text("only Alpha", ["Alpha", "Beta"]))
        # Equal earliest occurrence at the same position is an explicit tie.
        self.assertIsNone(inputs.first_mention_from_text("ABC", ["AB", "ABC"]))
        self.assertEqual(inputs.first_mention_from_text("Beta then Alpha", ["Alpha", "Beta"]), "Beta")

    def test_build_diagnostic_cases_preserves_metadata_outside_prompt(self):
        records = synthetic_diagnostic_records()
        cases = inputs.build_diagnostic_cases(records)
        self.assertEqual(set(cases), {"completion", "grammar", "pronoun", "fact"})
        self.assertEqual(len(cases["completion"]), 16)
        self.assertEqual(len(cases["grammar"]), 24)
        self.assertEqual(len(cases["pronoun"]), 32)
        self.assertEqual(len(cases["fact"]), 16)
        self.assertTrue(cases["completion"][0]["coherence_rated"])
        self.assertTrue(cases["completion"][0]["free_generation"])
        self.assertFalse(cases["grammar"][0]["free_generation"])
        self.assertTrue(cases["grammar"][0]["choice_scoring"])
        self.assertTrue(cases["pronoun"][0]["free_generation"])
        self.assertTrue(cases["pronoun"][0]["choice_scoring"])
        fact_case = cases["fact"][0]
        self.assertEqual(fact_case["reference_topic_private"], "hidden-topic-0")
        self.assertNotIn("hidden-topic-0", fact_case["prompt"])
        self.assertEqual(cases["fact"][0]["case_id"], "F01-1")
        self.assertEqual(cases["pronoun"][0]["family_id"], "P01")


class HistoricalTests(unittest.TestCase):
    def test_real_tracked_historical_inputs_and_baseline_counts(self):
        rows = common.read_jsonl_path(ROOT / "dataset" / "eval_understanding.jsonl")
        prov = common.read_jsonl_path(ROOT / "dataset" / "eval_understanding.provenance.jsonl")
        summary = inputs.validate_historical_records(rows, prov)
        self.assertEqual(summary["total"], 150)
        self.assertEqual(summary["category_counts"], {"novel_fact": 50, "pronouns": 50, "rephrased": 50})
        self.assertEqual(summary["rephrased_fact_count"], 17)
        self.assertEqual(summary["sft_disjoint_fact_count"], 50)
        cases = inputs.build_historical_cases(rows, prov)
        self.assertEqual(len(cases), 150)
        self.assertEqual(cases[0]["case_id"], "hist-001")
        self.assertTrue(all(c["free_generation"] and not c["coherence_rated"] for c in cases))
        for case, row in zip(cases, rows):
            self.assertEqual(case["prompt"], row["instruction"])
            self.assertEqual(case["reference"], row["response"])
            self.assertNotIn("response", case["provenance"])

    def test_real_text_only_baseline_expected_counts(self):
        rows = common.read_jsonl_path(ROOT / "dataset" / "eval_understanding.jsonl")
        prov = common.read_jsonl_path(ROOT / "dataset" / "eval_understanding.provenance.jsonl")
        sftprov = common.read_jsonl_path(ROOT / "dataset" / "sft_real_arabic.provenance.jsonl")
        audit = json.loads((ROOT / "dataset" / "sft_audit.json").read_text(encoding="utf-8"))
        result = inputs.historical_text_only_baseline(
            rows,
            prov,
            sftprov,
            audit["reserved_names"],
            expected_counts={"pronouns": "40/50", "rephrased": "50/50", "novel_fact": "0/50"},
        )
        self.assertEqual(result["by_category"]["pronouns"]["matches"], 40)
        self.assertEqual(result["by_category"]["rephrased"]["matches"], 50)
        self.assertEqual(result["by_category"]["novel_fact"]["matches"], 0)
        self.assertEqual(result["title_dictionary_size"], 382)
        self.assertEqual(result["by_category"]["pronouns"]["by_origin"], {"reserved_name": 50})
        self.assertEqual(result["by_category"]["rephrased"]["by_origin"], {"quoted_title": 50})
        self.assertEqual(result["by_category"]["novel_fact"]["by_origin"], {"absent": 50})
        with self.assertRaises(common.E1ValidationError):
            inputs.historical_text_only_baseline(
                rows,
                prov,
                sftprov,
                audit["reserved_names"],
                expected_counts={"pronouns": "50/50", "rephrased": "50/50", "novel_fact": "0/50"},
            )

    def test_historical_lockstep_and_mismatch_validation(self):
        rows = [
            {"instruction": "i1", "response": "r1"},
            {"instruction": "i2", "response": "r2"},
        ]
        prov = [
            {"instruction": "i1", "response": "r1", "category": "pronouns", "pronoun": "هو"},
            {"instruction": "i2", "response": "r2", "category": "rephrased", "fact_id": "f1"},
        ]
        summary = inputs.validate_historical_records(rows, prov, strict_reference=False)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(inputs._historical_language(prov[0]), "ar")
        self.assertEqual(inputs._historical_language({"pronoun": "he", "instruction": "x"}), "en")
        bad_prov = [dict(p) for p in prov]
        bad_prov[1]["response"] = "different"
        with self.assertRaises(common.E1ValidationError):
            inputs.validate_historical_records(rows, bad_prov, strict_reference=False)
        with self.assertRaises(common.E1ValidationError):
            inputs.validate_historical_records(rows, prov[:1], strict_reference=False)


if __name__ == "__main__":
    unittest.main()
