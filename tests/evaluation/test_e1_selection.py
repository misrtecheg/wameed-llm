"""Focused tests for E1 validation-source reconciliation, quality and sampling."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_selection as selection

ARABIC_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def arabic_words(count: int, offset: int = 0):
    words = []
    for i in range(offset, offset + count):
        a = ARABIC_LETTERS[i % len(ARABIC_LETTERS)]
        b = ARABIC_LETTERS[(i // len(ARABIC_LETTERS)) % len(ARABIC_LETTERS)]
        c = ARABIC_LETTERS[(i // (len(ARABIC_LETTERS) ** 2)) % len(ARABIC_LETTERS)]
        words.append(a + b + c)
    return words


def prose_paragraph(word_count: int, offset: int = 0) -> str:
    return " ".join(arabic_words(word_count, offset)) + "."


def long_article(offset: int = 0) -> dict:
    paragraphs = [
        "== عنوان ==",
        prose_paragraph(60, offset),
        prose_paragraph(70, offset + 60),
    ]
    return {"text": "\n\n".join(paragraphs)}


def wiki_article(index: int, *, title=None, pageid=None, url=None, source="ar.wikipedia.org", licence="CC BY-SA 4.0"):
    return {
        "url": url if url is not None else f"https://ar.wikipedia.org/wiki/مقال_{index}",
        "pageid": pageid if pageid is not None else 1000 + index,
        "title": title if title is not None else f"مقال {index}",
        "source": source,
        "licence": licence,
        "topic": "test",
        "category": "test",
        **long_article(offset=index * 200),
    }


class OverlapAndPassageTests(unittest.TestCase):
    def test_canonical_source_id(self):
        self.assertEqual(
            selection.canonical_source_id("HTTPS://AR.Wikipedia.org/wiki/تدقيق_لغوي/"),
            "https://ar.wikipedia.org/wiki/تدقيق لغوي",
        )
        self.assertEqual(selection.canonical_source_id("not a url"), "")
        self.assertEqual(selection.canonical_source_id(""), "")

    def test_extract_contiguous_passage_and_quality(self):
        article = long_article()
        passage, details = selection.extract_contiguous_passage(article["text"])
        self.assertIsNotNone(passage)
        self.assertEqual(details["paragraph_start_index"], 1)
        self.assertEqual(details["paragraphs_in_passage"], 2)
        self.assertGreaterEqual(details["word_count"], 120)
        quality = selection.check_passage_quality(passage)
        self.assertTrue(quality["ok"], quality)

        none_passage, details = selection.extract_contiguous_passage("== only heading ==\n\nshort.")
        self.assertIsNone(none_passage)
        self.assertEqual(details["reason"], "no_prose_paragraph")
        short_passage, details = selection.extract_contiguous_passage(prose_paragraph(20))
        self.assertIsNone(short_passage)
        self.assertEqual(details["reason"], "document_too_short")

        self.assertFalse(selection.check_passage_quality("نص قصير جدا.")["ok"])
        self.assertFalse(selection.check_passage_quality(prose_paragraph(130) + " {{markup}}")["ok"])
        english = " ".join(["word"] * 130) + "."
        self.assertFalse(selection.check_passage_quality(english)["ok"])

    def test_overlap_index_exact_normalized_and_thirteen_word_runs(self):
        index = selection.OverlapIndex()
        base_words = arabic_words(20)
        index.add_unit("pretrain", "src-1", " ".join(base_words))
        exact = index.check_text(" ".join(base_words))
        self.assertTrue(exact["overlap"])
        self.assertIn("original_exact_duplicate:pretrain", exact["reasons"])

        # 13-word run inside a longer candidate triggers original and normalized checks.
        candidate = " ".join(arabic_words(5, 500) + base_words[:13] + arabic_words(4, 600))
        shared = index.check_text(candidate)
        self.assertTrue(shared["overlap"])
        self.assertTrue(any("shared_run_or_containment_ge13:pretrain" in r for r in shared["reasons"]))

        # 12 shared words must not trigger a 13-word shingle match.
        candidate12 = " ".join(arabic_words(5, 700) + base_words[:12] + arabic_words(5, 800))
        no_hit = index.check_text(candidate12)
        self.assertFalse(no_hit["overlap"], no_hit)

        # Normalized matching ignores diacritics and punctuation.
        index2 = selection.OverlapIndex()
        vocalized = " ".join(w + "\u064e" for w in base_words[:15]) + "!"
        index2.add_unit("sft", "s1", vocalized)
        plain = " ".join(base_words[:15])
        hit = index2.check_text(plain)
        self.assertTrue(hit["overlap"])
        self.assertTrue(any("normalized_" in r for r in hit["reasons"]))


class ReconciliationTests(unittest.TestCase):
    def _sources(self):
        articles = [wiki_article(i) for i in range(5)]
        pretrain_rows = [{"text": articles[0]["text"]}, {"text": "نص شريحة"}]
        pretrain_prov = [
            {"kind": "wiki", "ref": articles[0]["url"], "url": articles[0]["url"], "title": articles[0]["title"]},
            {"kind": "slice", "ref": "slice-1"},
        ]
        sft_rows = [
            {"instruction": "i0", "response": "r0"},
            {"instruction": "i1", "response": "r1"},
        ]
        sft_prov = [
            {"src": "wiki_ar", "row": 1, "url": articles[1]["url"], "title": articles[1]["title"], "fam": "definition"},
            {"src": "authored", "fam": "other"},
        ]
        hist_rows = [{"instruction": "hi", "response": "hr"}]
        hist_prov = [
            {"src": "wiki_ar", "row": 2, "url": articles[2]["url"], "title": articles[2]["title"], "category": "rephrased"},
        ]
        return articles, pretrain_rows, pretrain_prov, sft_rows, sft_prov, hist_rows, hist_prov

    def test_reconcile_marks_all_training_articles(self):
        args = self._sources()
        result = selection.reconcile_validation_sources(*args)
        ex = result["excluded_identity"]
        self.assertEqual(ex["row_indices"], [0, 1, 2])
        self.assertEqual(result["excluded_row_count"], 3)
        self.assertEqual(result["unresolved"], [])

    def test_unresolved_identity_raises(self):
        args = list(self._sources())
        args[2] = [dict(p) for p in args[2]]
        args[2][0]["ref"] = "https://ar.wikipedia.org/wiki/غير_موجود"
        args[2][0]["url"] = "https://ar.wikipedia.org/wiki/غير_موجود"
        with self.assertRaises(common.E1ValidationError):
            selection.reconcile_validation_sources(*args)

        args = list(self._sources())
        args[4] = [dict(p) for p in args[4]]
        args[4][0]["row"] = 99
        with self.assertRaises(common.E1ValidationError):
            selection.reconcile_validation_sources(*args)

        args = list(self._sources())
        args[4] = [dict(p) for p in args[4]]
        args[4][0]["title"] = "عنوان مختلف"
        with self.assertRaises(common.E1ValidationError):
            selection.reconcile_validation_sources(*args)


class SelectionTests(unittest.TestCase):
    def test_sampling_key_order_is_deterministic(self):
        ids = ["https://ar.wikipedia.org/wiki/a", "https://ar.wikipedia.org/wiki/b", "https://ar.wikipedia.org/wiki/c"]
        order = sorted(ids, key=selection.sampling_sort_key)
        self.assertEqual(order, sorted(ids, key=lambda x: common.sha256_text("E1-v1|" + x)))
        self.assertEqual(selection.sampling_sort_key(ids[0]), common.sha256_text("E1-v1|" + ids[0]))

    def test_selection_exclusions_quality_overlap_and_coverage(self):
        articles = [wiki_article(i) for i in range(9)]
        # row 0: used via excluded rows; row 1: unsupported licence; row 3: short doc;
        # row 4: overlapping passage; row 5: duplicate identity of row 6; rows 2,7,8 eligible.
        articles[1]["licence"] = "all rights reserved"
        articles[3] = wiki_article(3)
        articles[3]["text"] = prose_paragraph(60, 4000)
        articles[4]["text"] = long_article(offset=5000)["text"]
        articles[5] = wiki_article(5, url=articles[6]["url"])
        excluded = {
            "row_indices": {0},
            "urls": {articles[0]["url"]},
            "canonical_urls": {selection.canonical_source_id(articles[0]["url"])},
            "pageids": {articles[0]["pageid"]},
            "normalized_titles": {selection.normalize_title_for_identity(articles[0]["title"])},
        }
        index = selection.OverlapIndex()
        passage_from_row4, _ = selection.extract_contiguous_passage(articles[4]["text"])
        index.add_unit("pretrain", "src-x", passage_from_row4)
        result = selection.select_validation_documents(articles, excluded, index, target_count=24)
        self.assertEqual(result["validation_status"], "available")
        selected_rows = {record["document_index"] for record in result["selected"]}
        self.assertEqual(selected_rows, {2, 7, 8})
        self.assertEqual(result["selected_count"], 3)
        self.assertAlmostEqual(result["coverage"], 3 / 24)
        self.assertEqual(result["identity_rejections"]["used_row"], 1)
        self.assertEqual(result["identity_rejections"]["unsupported_licence"], 1)
        self.assertEqual(result["identity_rejections"]["duplicate_identity_in_source"], 2)
        self.assertIn("document_too_short", result["rejection_counts"])
        self.assertGreaterEqual(result["overlap_rejection_counts"].get("original_shared_run_or_containment_ge13", 0), 1)
        self.assertTrue(any(entry["reason"] == "used_row" and entry["row"] == 0 for entry in result["exclusion_log"]))
        self.assertTrue(any(entry["reason"] == "overlap_rejected" for entry in result["rejection_log"]))
        # Deterministic order within selected records.
        self.assertEqual(
            [r["document_index"] for r in result["selected"]],
            sorted(selected_rows, key=lambda idx: (selection.sampling_sort_key(selection.canonical_source_id(articles[idx]["url"])), selection.canonical_source_id(articles[idx]["url"]))),
        )
        # Selected passages are added to the overlap index; resubmitting same text is rejected.
        self.assertIn("selected_validation", index.unit_counts)
        self.assertTrue(index.check_text(result["selected"][0]["passage_text"])["overlap"])

    def test_selection_blocks_when_no_qualifying_documents(self):
        articles = [wiki_article(i) for i in range(2)]
        for article in articles:
            article["text"] = prose_paragraph(20, 100)
        result = selection.select_validation_documents(articles, {}, selection.OverlapIndex(), target_count=24)
        self.assertEqual(result["selected_count"], 0)
        self.assertEqual(result["coverage"], 0.0)
        self.assertEqual(result["validation_status"], "blocked")
        self.assertEqual(result["identity_rejections"], {})


if __name__ == "__main__":
    unittest.main()
