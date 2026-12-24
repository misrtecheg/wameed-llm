"""Focused synthetic tests for post-seal E1 mechanical summaries."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_metrics as metrics
from wameed.evaluation import e1_scoring as scoring

MANIFEST_HASH = "c" * 64


def completed_record(case_id: str, task: str, display_text: str, generated_ids, *, termination: str = "budget", **extra):
    terminal_excluded = termination == "document_eos" and generated_ids[-1] == 0
    return {
        "case_id": case_id,
        "task": task,
        "status": "completed",
        "manifest_hash": MANIFEST_HASH,
        "display_text": display_text,
        "generated_ids": list(generated_ids),
        "termination": termination,
        "terminal_eos_excluded_from_display": terminal_excluded,
        **extra,
    }


def choice_row(case_id: str, task: str, *, correct=True, eligible=True, pair_id="pair-1", family_id=None, equal=True):
    return {
        "case_id": case_id,
        "task": task,
        "category": "cat",
        "register": "msa" if task == "grammar" else None,
        "pair_id": pair_id,
        "family_id": family_id,
        "row_eligible": eligible,
        "correct": correct if eligible else False,
        "tie": False,
        "equal_token_length": equal if eligible else None,
        "length_sensitivity": (not equal) if eligible else None,
    }


class FreeAnswerAndCompletionMetricTests(unittest.TestCase):
    def test_free_answer_metrics_use_independent_best_alias_per_metric(self):
        result = metrics.free_answer_metrics(
            "العربية",
            accepted_aliases=["العَرَبِيَّةُ", "العربية", "العربية الأخرى"],
        )
        self.assertTrue(result["raw_exact_match"])
        self.assertEqual(result["raw_exact_alias_index"], 1)
        self.assertTrue(result["normalized_exact_match"])
        self.assertEqual(result["normalized_exact_alias_index"], 0)
        self.assertEqual(result["token_f1"], 1.0)
        self.assertEqual(result["aliases_evaluated"], 3)
        self.assertEqual(result["display_codepoint_count"], len("العربية"))
        self.assertEqual(result["per_alias"][0]["raw_exact_match"], False)
        self.assertTrue(result["per_alias"][0]["normalized_exact_match"])

        empty = metrics.free_answer_metrics("", reference="")
        self.assertEqual(empty["token_f1"], 1.0)
        self.assertFalse(metrics.free_answer_metrics("", reference="جواب")["raw_exact_match"])
        self.assertEqual(metrics.free_answer_metrics("", reference="جواب")["token_f1"], 0.0)
        with self.assertRaises(common.E1ValidationError):
            metrics.free_answer_metrics("x")
        with self.assertRaises(common.E1ValidationError):
            metrics.free_answer_metrics("x", accepted_aliases=[])

    def test_completion_generated_metrics_lengths_and_repeated_trigrams(self):
        budget = completed_record("c1", "completion", "نص", [5, 5, 5, 5], termination="budget")
        result = metrics.completion_generated_metrics(budget)
        self.assertEqual(result["generated_token_count_including_terminal_eos"], 4)
        self.assertEqual(result["display_token_count_excluding_terminal_eos"], 4)
        self.assertEqual(result["total_display_token_trigrams"], 2)
        self.assertEqual(result["repeated_trigram_fraction"], 0.5)
        self.assertTrue(result["repeated_trigram_fraction_available"])

        eos = completed_record("c2", "completion", "", [0], termination="document_eos")
        result_eos = metrics.completion_generated_metrics(eos)
        self.assertEqual(result_eos["generated_token_count_including_terminal_eos"], 1)
        self.assertEqual(result_eos["display_token_count_excluding_terminal_eos"], 0)
        self.assertIsNone(result_eos["repeated_trigram_fraction"])
        self.assertFalse(result_eos["repeated_trigram_fraction_available"])

        two = completed_record("c3", "completion", "ab", [7, 8], termination="budget")
        self.assertFalse(metrics.completion_generated_metrics(two)["repeated_trigram_fraction_available"])
        three = completed_record("c4", "completion", "abc", [7, 8, 9], termination="budget")
        self.assertEqual(metrics.completion_generated_metrics(three)["repeated_trigram_fraction"], 0.0)

        with self.assertRaises(common.E1ValidationError):
            metrics.completion_generated_metrics({"status": "excluded", "generated_ids": [1]})
        bad_eos = completed_record("c5", "completion", "x", [1, 2], termination="budget")
        bad_eos["terminal_eos_excluded_from_display"] = True
        with self.assertRaises(common.E1ValidationError):
            metrics.completion_generated_metrics(bad_eos)
        bad_termination = completed_record("c6", "completion", "x", [1], termination="document_eos")
        bad_termination["termination"] = "other"
        with self.assertRaises(common.E1ValidationError):
            metrics.completion_generated_metrics(bad_termination)


class VerbatimOverlapTests(unittest.TestCase):
    def test_longest_common_substring_exact_codepoints(self):
        self.assertEqual(metrics.longest_common_substring_length("abcdef", "zzcdefzz"), 4)
        self.assertEqual(metrics.longest_common_substring_length("", "abc"), 0)
        self.assertEqual(metrics.longest_common_substring_length("كَتَبَ", "كتب"), 1)
        self.assertEqual(metrics.longest_common_substring_length("كَتَبَ", "كَتَبَ"), len("كَتَبَ"))
        self.assertEqual(metrics.longest_common_substring_length("abc", "xyz"), 0)

    def test_verbatim_overlap_is_per_paragraph_no_normalization_and_control_prefix(self):
        paragraphs = [
            {"source_id": "p1", "text": "abc"},
            {"source_id": "p2", "text": "def"},
            {"source_id": "p3", "text": "ونص عربي واضح"},
        ]
        overlap = metrics.verbatim_overlap_with_control(
            "abcdef",
            pretraining_paragraphs=paragraphs,
            validation_documents=[
                {"canonical_source_id": "v-short", "passage_text": "ab"},
                {"canonical_source_id": "v-first", "passage_text": "abcdefzzz"},
                {"canonical_source_id": "v-later", "passage_text": "abcdef"},
            ],
        )
        # "abc" and "def" are separate paragraphs and must not be concatenated into 6.
        self.assertEqual(overlap["pretraining_longest_span_codepoints"], 3)
        self.assertIn(overlap["pretraining_source_id"], ("p1", "p2"))
        self.assertTrue(overlap["control_available"])
        self.assertEqual(overlap["control_source_id"], "v-first")
        self.assertEqual(overlap["control_longest_span_codepoints"], 6)
        self.assertEqual(overlap["continuation_codepoint_count"], 6)

        arabic = metrics.verbatim_overlap_with_control(
            "ونص عربي",
            pretraining_paragraphs=[{"source_id": "p", "text": "ونص عربي واضح"}],
            validation_documents=[{"canonical_source_id": "v", "passage_text": "ونص عربي طويل"}],
        )
        self.assertEqual(arabic["pretraining_longest_span_codepoints"], len("ونص عربي"))
        self.assertEqual(arabic["control_longest_span_codepoints"], len("ونص عربي"))

        # Diacritics are not normalized for verbatim overlap.
        no_norm = metrics.verbatim_overlap_with_control(
            "كتب",
            pretraining_paragraphs=[{"source_id": "p", "text": "كَتَبَ"}],
            validation_documents=[],
        )
        self.assertEqual(no_norm["pretraining_longest_span_codepoints"], 1)
        self.assertFalse(no_norm["control_available"])
        self.assertIsNone(no_norm["control_longest_span_codepoints"])
        self.assertIsNone(no_norm["control_source_id"])

        empty = metrics.verbatim_overlap_with_control(
            "", pretraining_paragraphs=paragraphs, validation_documents=paragraphs
        )
        self.assertFalse(empty["overlap_evaluated"])
        self.assertIsNone(empty["pretraining_longest_span_codepoints"])
        self.assertFalse(empty["control_available"])

    def test_summarize_completions_handles_empty_immediate_eos_and_statuses(self):
        cases = [{"case_id": f"c{i}", "task": "completion"} for i in range(1, 5)]
        records = [
            completed_record("c1", "completion", "إكمال واضح", [4, 5, 6, 0], termination="document_eos"),
            completed_record("c2", "completion", "", [0], termination="document_eos"),
            {"case_id": "c3", "task": "completion", "status": "excluded", "exclusion_reason": "prompt_too_long"},
            {"case_id": "c4", "task": "completion", "status": "technical_error", "error_type": "RuntimeError"},
        ]
        summary = metrics.summarize_completions(
            cases,
            records,
            pretraining_paragraphs=[{"source_id": "p1", "text": "إكمال واضح"}],
            validation_documents=[{"canonical_source_id": "v1", "passage_text": "إكمال واضح بعيد"}],
        )
        self.assertEqual(summary["manifest_cases"], 4)
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["excluded"], 1)
        self.assertEqual(summary["technical_errors"], 1)
        self.assertEqual(summary["missing"], 0)
        self.assertEqual(summary["stop_counts"], {"document_eos": 2})
        self.assertEqual(summary["trigram_fraction_available_cases"], 1)
        self.assertEqual(summary["trigram_fraction_mean"], 0.0)
        self.assertEqual(summary["verbatim_overlap_evaluated_cases"], 1)
        self.assertEqual(summary["verbatim_overlap_max_span_codepoints"], len("إكمال واضح"))
        self.assertEqual(summary["verbatim_control_available_cases"], 1)
        self.assertEqual(summary["verbatim_control_unavailable_cases"], 0)
        by_id = {row["case_id"]: row for row in summary["by_case"]}
        self.assertEqual(by_id["c2"]["verbatim_overlap"]["overlap_evaluated"], False)
        self.assertEqual(by_id["c3"]["exclusion_reason"], "prompt_too_long")
        self.assertEqual(by_id["c4"]["error_type"], "RuntimeError")


class ChoiceSummaryTests(unittest.TestCase):
    def test_scored_choice_summary_pairs_families_lengths_and_ties(self):
        rows = [
            choice_row("g1", "grammar", correct=True, eligible=True, pair_id="p1", equal=True),
            choice_row("g2", "grammar", correct=False, eligible=True, pair_id="p1", equal=False),
            choice_row("g3", "grammar", correct=True, eligible=True, pair_id="p2", equal=True),
            choice_row("g4", "grammar", correct=False, eligible=False, pair_id="p2", equal=True),
        ]
        summary = scoring.summarize_scored_choice_rows(rows)
        self.assertEqual(summary["row_count"], 4)
        self.assertEqual(summary["overall"]["eligible_rows"], 3)
        self.assertEqual(summary["overall"]["correct"], 2)
        self.assertEqual(summary["overall"]["ineligible_rows"], 1)
        self.assertEqual(summary["pairs"]["pairs_with_two_rows"], 2)
        self.assertEqual(summary["pairs"]["paired_pairs_eligible"], 1)
        self.assertEqual(summary["pairs"]["pairs_excluded_ineligible"], 1)
        self.assertEqual(summary["pairs"]["both_correct_pairs"], 0)
        self.assertEqual(summary["pairs"]["paired_accuracy"], 0.0)
        self.assertEqual(summary["equal_token_length"]["eligible_rows"], 2)
        self.assertEqual(summary["equal_token_length"]["correct"], 2)
        self.assertEqual(summary["equal_token_length"]["length_sensitivity_flag_count"], 1)
        self.assertEqual(len(summary["rows"]), 4)
        self.assertNotIn("families", summary)


class MechanicalSummaryIntegrationTests(unittest.TestCase):
    def _build(self):
        manifest = [
            {"case_id": "c1", "task": "completion"},
            {"case_id": "c2", "task": "completion"},
            {"case_id": "g1", "task": "grammar"},
            {"case_id": "p1", "task": "pronoun", "reference_answer": "الجواب", "category": "gender"},
            {"case_id": "f1w1", "task": "fact", "fact_id": "F1", "accepted": ["جواب", "بديل"]},
            {"case_id": "f1w2", "task": "fact", "fact_id": "F1", "accepted": ["جواب", "بديل"]},
            {"case_id": "f2w1", "task": "fact", "fact_id": "F2", "accepted": ["الصواب"]},
            {"case_id": "f2w2", "task": "fact", "fact_id": "F2", "accepted": ["الصواب"]},
            {
                "case_id": "h1",
                "task": "historical_diagnostic",
                "category": "rephrased",
                "language": "ar",
                "fact_id": "R1",
                "reference": "جواب",
            },
            {
                "case_id": "h2",
                "task": "historical_diagnostic",
                "category": "novel_fact",
                "language": "en",
                "fact_id": "N1",
                "reference": "answer",
            },
            {
                "case_id": "v1",
                "task": "validation_loss",
                "document_id": "doc-1",
                "document_index": 0,
                "canonical_source_id": "doc-1",
                "passage_text": "نص تحقق أول",
            },
            {
                "case_id": "v2",
                "task": "validation_loss",
                "document_id": "doc-2",
                "document_index": 1,
                "canonical_source_id": "doc-2",
                "passage_text": "نص تحقق ثان",
            },
        ]
        records = [
            completed_record("c1", "completion", "إكمال واضح", [4, 5, 6, 0], termination="document_eos"),
            completed_record("c2", "completion", "", [0], termination="document_eos"),
            {
                "case_id": "g1",
                "task": "grammar",
                "status": "completed",
                "choice_scoring_status": "completed",
                "choice_scoring": choice_row("g1", "grammar", correct=True, eligible=True, pair_id="p1", equal=True),
            },
            {
                **completed_record("p1", "pronoun", "الجواب", [8, 0], termination="document_eos"),
                "category": "gender",
                "choice_scoring_status": "completed",
                "choice_scoring": choice_row("p1", "pronoun", correct=True, eligible=True, pair_id="pp", family_id="fam1", equal=True),
            },
            completed_record("f1w1", "fact", "جواب", [1, 0], termination="document_eos"),
            completed_record("f1w2", "fact", "بديل", [2, 0], termination="document_eos"),
            completed_record("f2w1", "fact", "خطأ", [3, 0], termination="document_eos"),
            {
                "case_id": "f2w2",
                "task": "fact",
                "status": "excluded",
                "exclusion_reason": "prompt_too_long",
            },
            completed_record("h1", "historical_diagnostic", "جواب", [1, 0], termination="document_eos"),
            {
                "case_id": "h2",
                "task": "historical_diagnostic",
                "status": "excluded",
                "exclusion_reason": "prompt_too_long",
            },
            {
                "case_id": "v1",
                "task": "validation_loss",
                "status": "completed",
                "document_id": "doc-1",
                "token_count": 2,
                "target_count": 1,
                "nll_sum": 0.0,
                "mean_nll": 0.0,
                "perplexity": 1.0,
            },
            {
                "case_id": "v2",
                "task": "validation_loss",
                "status": "completed",
                "document_id": "doc-2",
                "token_count": 4,
                "target_count": 3,
                "nll_sum": 3.0,
                "mean_nll": 1.0,
                "perplexity": math.e,
            },
        ]
        validation_docs = [
            {"canonical_source_id": "doc-1", "passage_text": "نص تحقق أول طويل"},
            {"canonical_source_id": "doc-2", "passage_text": "نص تحقق ثان طويل"},
        ]
        return manifest, records, validation_docs

    def test_mechanical_summaries_fact_grouping_historical_and_pooled_validation(self):
        manifest, records, validation_docs = self._build()
        summary = metrics.compute_mechanical_summaries(
            records,
            manifest,
            validation_records=[r for r in records if r["task"] == "validation_loss"],
            validation_status="available",
            pretraining_paragraphs=[{"source_id": "p1", "text": "إكمال واضح"}],
            validation_documents=validation_docs,
        )
        self.assertNotIn("overall_score", summary)
        self.assertNotIn("understanding_score", summary)
        self.assertIn("tokenizer_caveat", summary)
        self.assertIn("scope_note", summary)

        coverage = summary["coverage"]["by_task"]
        self.assertEqual(coverage["completion"]["manifest_cases"], 2)
        self.assertEqual(coverage["completion"]["completed"], 2)
        self.assertEqual(coverage["fact"]["completed"], 3)
        self.assertEqual(coverage["fact"]["excluded"], 1)
        self.assertEqual(coverage["fact"]["coverage_completed"], 0.75)
        self.assertEqual(coverage["validation_loss"]["completed"], 2)
        self.assertEqual(coverage["validation_loss"]["coverage_completed"], 1.0)

        pronoun = summary["free_answers"]["pronoun"]
        self.assertEqual(pronoun["overall"]["completed_rows"], 1)
        self.assertEqual(pronoun["overall"]["raw_exact_matches"], 1)
        self.assertEqual(pronoun["by_category"]["gender"]["summary"]["raw_exact_accuracy"], 1.0)

        fact = summary["free_answers"]["fact"]
        self.assertEqual(fact["facts_total"], 2)
        self.assertEqual(fact["facts_all_wordings_completed"], 1)
        self.assertEqual(fact["macro_average_denominator_facts"], 1)
        self.assertEqual(fact["macro_average_by_fact"]["raw_exact"], 1.0)
        self.assertEqual(fact["macro_average_by_fact"]["normalized_exact"], 1.0)
        self.assertEqual(fact["macro_average_by_fact"]["token_f1"], 1.0)
        self.assertEqual(fact["all_wordings_correct_counts"], {"raw_exact": 1, "normalized_exact": 1, "token_f1": 1})
        by_fact = {entry["fact_id"]: entry for entry in fact["by_fact"]}
        self.assertEqual(set(by_fact), {"F1", "F2"})
        self.assertTrue(by_fact["F1"]["all_wordings_completed"])
        self.assertFalse(by_fact["F2"]["all_wordings_completed"])
        self.assertEqual(by_fact["F1"]["completed_rows"], 2)

        historical = summary["free_answers"]["historical_diagnostic"]
        self.assertEqual(historical["overall"]["completed_rows"], 1)
        self.assertEqual(historical["overall"]["excluded_rows"], 1)
        self.assertIn("rephrased", historical["by_category"])
        self.assertIn("novel_fact", historical["by_category"])
        self.assertEqual(historical["by_language"]["ar"]["completed_rows"], 1)
        self.assertEqual(historical["by_language"]["en"]["excluded_rows"], 1)
        self.assertEqual(historical["rephrased_by_fact"]["facts_total"], 1)
        self.assertEqual(historical["rephrased_by_fact"]["macro_average_by_fact"]["raw_exact"], 1.0)
        self.assertEqual(historical["sft_disjoint_by_fact"]["facts_total"], 1)
        self.assertEqual(historical["sft_disjoint_by_fact"]["macro_average_by_fact"]["raw_exact"], None)
        self.assertIn("SFT-disjoint", historical["notes"]["sft_disjoint"])

        choice = summary["choice_scoring"]
        self.assertEqual(choice["grammar"]["overall"]["correct"], 1)
        self.assertEqual(choice["pronoun"]["overall"]["correct"], 1)
        self.assertEqual(choice["pronoun"]["families"]["families_with_four_rows"], 0)
        self.assertEqual(choice["pronoun"]["families"]["all_four_correct_rate"], None)
        self.assertEqual(choice["component_coverage"]["grammar_scored_rows"], 1)
        self.assertEqual(choice["component_coverage"]["pronoun_scored_rows"], 1)

        completions = summary["completions"]
        self.assertEqual(completions["completed"], 2)
        self.assertEqual(completions["verbatim_overlap_max_span_codepoints"], len("إكمال واضح"))

        validation = summary["validation_loss"]
        pooled = validation["pooled"]
        self.assertEqual(validation["validation_status"], "available")
        self.assertEqual(pooled["document_count"], 2)
        self.assertEqual(pooled["total_scored_targets"], 4)
        self.assertEqual(pooled["total_nll"], 3.0)
        self.assertAlmostEqual(pooled["mean_nll"], 0.75)
        self.assertAlmostEqual(pooled["perplexity"], math.exp(0.75))
        self.assertFalse(pooled["perplexity_unavailable"])
        self.assertNotAlmostEqual(pooled["perplexity"], (1.0 + math.e) / 2.0)
        self.assertEqual(len(validation["documents"]), 2)

    def test_validation_zero_targets_and_zero_documents_are_unavailable(self):
        manifest = [
            {
                "case_id": "v1",
                "task": "validation_loss",
                "document_id": "doc-1",
                "document_index": 0,
                "canonical_source_id": "doc-1",
                "passage_text": "نص",
            }
        ]
        zero_record = {
            "case_id": "v1",
            "task": "validation_loss",
            "status": "completed",
            "document_id": "doc-1",
            "token_count": 1,
            "target_count": 0,
            "nll_sum": 0.0,
        }
        summary = metrics.compute_mechanical_summaries(
            [zero_record],
            manifest,
            validation_records=[zero_record],
            validation_status="available",
            pretraining_paragraphs=[],
            validation_documents=[],
        )
        pooled = summary["validation_loss"]["pooled"]
        self.assertEqual(pooled["total_scored_targets"], 0)
        self.assertIsNone(pooled["mean_nll"])
        self.assertIsNone(pooled["perplexity"])
        self.assertTrue(pooled["perplexity_unavailable"])

        blocked = metrics.compute_mechanical_summaries(
            [],
            manifest,
            validation_records=[],
            validation_status="blocked",
            pretraining_paragraphs=[],
            validation_documents=[],
        )
        self.assertEqual(blocked["validation_loss"]["validation_status"], "blocked")
        self.assertEqual(blocked["validation_loss"]["pooled"]["document_count"], 0)
        self.assertTrue(blocked["validation_loss"]["pooled"]["perplexity_unavailable"])
        self.assertIsNone(blocked["validation_loss"]["pooled"]["perplexity"])
        self.assertEqual(blocked["coverage"]["by_task"]["validation_loss"]["missing_records"], 1)

    def test_choice_technical_errors_are_counted_separately(self):
        manifest = [
            {"case_id": "g1", "task": "grammar"},
            {"case_id": "p1", "task": "pronoun", "reference_answer": "x", "category": "gender"},
        ]
        records = [
            {
                "case_id": "g1",
                "task": "grammar",
                "status": "technical_error",
                "error_type": "RuntimeError",
                "choice_scoring_status": "technical_error",
                "choice_scoring": None,
            },
            {
                **completed_record("p1", "pronoun", "x", [1, 0], termination="document_eos"),
                "category": "gender",
                "choice_scoring_status": "technical_error",
                "choice_scoring": None,
            },
        ]
        summary = metrics.compute_mechanical_summaries(
            records,
            manifest,
            validation_records=[],
            validation_status="blocked",
            pretraining_paragraphs=[],
            validation_documents=[],
        )
        self.assertEqual(summary["choice_scoring"]["grammar"]["row_count"], 0)
        self.assertEqual(summary["choice_scoring"]["grammar"]["technical_error_rows"], 1)
        self.assertEqual(summary["choice_scoring"]["pronoun"]["technical_error_rows"], 1)
        self.assertEqual(summary["choice_scoring"]["component_coverage"]["grammar_technical_errors"], 1)
        self.assertEqual(summary["choice_scoring"]["component_coverage"]["pronoun_technical_errors"], 1)
        self.assertEqual(summary["free_answers"]["pronoun"]["overall"]["completed_rows"], 1)

    def test_duplicate_or_unknown_records_rejected(self):
        manifest = [{"case_id": "c1", "task": "fact", "fact_id": "F1", "accepted": ["a"]}]
        record = {
            "case_id": "c1",
            "task": "fact",
            "status": "completed",
            "display_text": "a",
            "generated_ids": [1],
            "termination": "budget",
        }
        with self.assertRaises(common.E1ValidationError):
            metrics.compute_mechanical_summaries([record, record], manifest, validation_records=[], validation_status="blocked")
        with self.assertRaises(common.E1ValidationError):
            metrics.compute_mechanical_summaries([{**record, "case_id": "other"}], manifest, validation_records=[], validation_status="blocked")


if __name__ == "__main__":
    unittest.main()
