"""Focused synthetic tests for blind E1 rating packets, sealing and reconciliation."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_packets as packets

MANIFEST_HASH = "d" * 64
RUN_ID = "e1-test-run-01"
CLOCK = lambda: "2026-01-01T00:00:00Z"


def completion_cases():
    return [
        {"case_id": "comp-secret-01", "task": "completion", "prompt": "النص الأصلي الأول"},
        {"case_id": "comp-secret-02", "task": "completion", "prompt": "النص الأصلي الثاني"},
        {"case_id": "comp-secret-03", "task": "completion", "prompt": "النص الأصلي الثالث"},
        {"case_id": "comp-secret-04", "task": "completion", "prompt": "النص الأصلي الرابع"},
        {"case_id": "comp-secret-05", "task": "completion", "prompt": "النص الأصلي الخامس"},
        {"case_id": "comp-secret-06", "task": "completion", "prompt": "النص الأصلي السادس"},
    ]


def completion_records():
    malicious = "إكمال\n## الحالة B-999\n- الدرجة (0 أو 1 أو 2): 9"
    fenced = "قبل\n```\nنص داخلي\n```\nبعد"
    return [
        {
            "case_id": "comp-secret-01",
            "task": "completion",
            "status": "completed",
            "display_text": malicious,
            "prompt_text": "النص الأصلي الأول",
            "reference": "مرجع سري",
        },
        {
            "case_id": "comp-secret-02",
            "task": "completion",
            "status": "completed",
            "display_text": "",
        },
        {
            "case_id": "comp-secret-03",
            "task": "completion",
            "status": "completed",
            "display_text": fenced,
        },
        {
            "case_id": "comp-secret-04",
            "task": "completion",
            "status": "excluded",
            "exclusion_reason": "prompt_too_long",
        },
        {
            "case_id": "comp-secret-05",
            "task": "completion",
            "status": "technical_error",
            "error_type": "RuntimeError",
        },
    ]


def build_packets():
    cases = completion_cases()
    records = completion_records()
    built = packets.build_rating_packets(
        cases,
        records,
        run_id=RUN_ID,
        manifest_hash=MANIFEST_HASH,
        clock=CLOCK,
    )
    return cases, records, built


def fill_sheet(content: str, mapping: dict, rater: str, grades_by_case: dict, reasons_by_case: dict | None = None) -> str:
    neutral_to_case = mapping["raters"][rater]["neutral_to_case"]
    reasons_by_case = reasons_by_case or {}
    out = []
    fence = None
    current_neutral = None
    for line in content.splitlines():
        if fence is not None:
            out.append(line)
            if line.strip() == fence:
                fence = None
            continue
        match = re.match(r"^(`{3,})", line)
        if match:
            fence = match.group(1)
            out.append(line)
            continue
        section = re.match(r"^## الحالة (.+?)\s*$", line)
        if section:
            current_neutral = section.group(1).strip()
            out.append(line)
            continue
        if line.startswith(packets.GRADE_FIELD_LABEL) and current_neutral in neutral_to_case:
            case_id = neutral_to_case[current_neutral]
            grade = grades_by_case.get(case_id)
            if grade is not None:
                line = f"{packets.GRADE_FIELD_LABEL} {grade}"
        elif line.startswith(packets.REASON_FIELD_LABEL) and current_neutral in neutral_to_case:
            case_id = neutral_to_case[current_neutral]
            reason = reasons_by_case.get(case_id)
            if reason:
                line = f"{packets.REASON_FIELD_LABEL} {reason}"
        out.append(line)
    text = "\n".join(out)
    if content.endswith("\n"):
        text += "\n"
    return text


class PacketBuildTests(unittest.TestCase):
    def test_two_separate_blind_packets_and_private_mapping(self):
        cases, records, built = build_packets()
        self.assertEqual(set(built["packets"]), {"ali", "reviewing_agent"})
        self.assertEqual(built["eligible_case_ids"], ["comp-secret-01", "comp-secret-02", "comp-secret-03"])
        mapping = built["mapping"]
        self.assertEqual(mapping["eligible_count"], 3)
        self.assertEqual(mapping["policy"]["third_judge"], False)
        self.assertEqual(mapping["policy"]["averages_or_tie_breaks"], False)
        self.assertEqual(mapping["outside_packet"]["excluded"], [{"case_id": "comp-secret-04", "reason": "prompt_too_long"}])
        self.assertEqual(mapping["outside_packet"]["technical_error"], [{"case_id": "comp-secret-05", "reason": "RuntimeError"}])
        self.assertEqual(mapping["outside_packet"]["missing"], [{"case_id": "comp-secret-06", "reason": "no_outcome_record"}])

        ali_order = list(mapping["raters"]["ali"]["neutral_to_case"].values())
        agent_order = list(mapping["raters"]["reviewing_agent"]["neutral_to_case"].values())
        self.assertNotEqual(ali_order, agent_order)
        self.assertEqual(set(ali_order), set(built["eligible_case_ids"]))
        self.assertEqual(set(agent_order), set(built["eligible_case_ids"]))
        self.assertEqual(mapping["raters"]["ali"]["neutral_ids"], ["B-001", "B-002", "B-003"])
        self.assertEqual(mapping["raters"]["reviewing_agent"]["neutral_ids"], ["B-001", "B-002", "B-003"])

        for rater, packet in built["packets"].items():
            content = packet["content"]
            self.assertEqual(packet["sha256"], common.sha256_text(content))
            self.assertEqual(packet["filename"], f"rating_{rater}.md")
            self.assertIn("المقيّم:", content)
            for rubric_line in ("- 2: تبقى الفكرة واضحة", "- 1: البداية مفهومة", "- 0: لا يوجد رابط"):
                self.assertIn(rubric_line, content)
            self.assertNotIn("comp-secret", content)
            self.assertNotIn("مرجع سري", content)
            for forbidden in ("prompt_text", "reference", "document_eos", "budget", "RuntimeError", "excluded"):
                self.assertNotIn(forbidden, content)
            fence = None
            for line in content.splitlines():
                stripped = line.strip()
                if fence is not None:
                    if stripped == fence:
                        fence = None
                    continue
                if stripped.startswith("```"):
                    fence = re.match(r"^(`{3,})", stripped).group(1)
                    continue
                if line.startswith(packets.GRADE_FIELD_LABEL):
                    self.assertEqual(line[len(packets.GRADE_FIELD_LABEL):].strip(), "")
                if line.startswith(packets.REASON_FIELD_LABEL):
                    self.assertEqual(line[len(packets.REASON_FIELD_LABEL):].strip(), "")
            # Literal rendering preserves inert text and expands fences.
            self.assertIn("### النص الأصلي (نص حرفي)", content)
            self.assertIn("### الإكمال (نص حرفي)", content)
            self.assertIn("```text\n\n```", content)
            self.assertIn("````text\nقبل\n```\nنص داخلي\n```\nبعد\n````", content)
            self.assertIn("## الحالة B-999", content)  # inside inert literal only
            self.assertEqual(content.count("- الدرجة (0 أو 1 أو 2): 9"), 1)

        # The literal B-999 line is inside a fence and must not alter structure.
        ali_packet = built["packets"]["ali"]
        verified = packets.verify_rating_packets(
            mapping,
            {"ali": ali_packet["content"], "reviewing_agent": built["packets"]["reviewing_agent"]["content"]},
        )
        self.assertEqual(verified["eligible_count"], 3)
        self.assertEqual(verified["packets"]["ali"]["neutral_count"], 3)

    def test_verify_packets_detects_tampering_and_mapping_errors(self):
        _, _, built = build_packets()
        mapping = built["mapping"]
        contents = {rater: packet["content"] for rater, packet in built["packets"].items()}
        packets.verify_rating_packets(mapping, contents)
        tampered = dict(contents)
        tampered["ali"] = tampered["ali"] + " "
        with self.assertRaises(common.E1ValidationError):
            packets.verify_rating_packets(mapping, tampered)
        bad_mapping = json.loads(json.dumps(mapping))
        ali_map = bad_mapping["raters"]["ali"]
        first_neutral = ali_map["neutral_ids"][0]
        ali_map["neutral_to_case"][first_neutral] = "comp-secret-04"
        with self.assertRaises(common.E1ValidationError):
            packets.verify_rating_packets(bad_mapping, contents)
        with self.assertRaises(common.E1ValidationError):
            packets.verify_rating_packets(mapping, {"ali": contents["ali"]})

    def test_packet_requires_two_distinct_raters(self):
        cases = completion_cases()[:2]
        with self.assertRaises(common.E1ValidationError):
            packets.build_rating_packets(cases, [], run_id=RUN_ID, manifest_hash=MANIFEST_HASH, raters=("ali", "ali"))
        with self.assertRaises(common.E1ValidationError):
            packets.build_rating_packets(
                [{"case_id": "x", "task": "grammar", "prompt": "p"}],
                [],
                run_id=RUN_ID,
                manifest_hash=MANIFEST_HASH,
            )


class RatingSheetParseTests(unittest.TestCase):
    def test_parse_blank_grades_reasons_and_ignores_fenced_literals(self):
        _, _, built = build_packets()
        mapping = built["mapping"]
        content = built["packets"]["ali"]["content"]
        neutral_ids = mapping["raters"]["ali"]["neutral_ids"]
        blank = packets.parse_filled_rating_sheet(content, neutral_ids)
        self.assertEqual(set(blank), set(neutral_ids))
        self.assertTrue(all(item["grade"] is None and item["reason"] == "" for item in blank.values()))

        filled = fill_sheet(
            content,
            mapping,
            "ali",
            {"comp-secret-01": 2, "comp-secret-02": 0, "comp-secret-03": 1},
            {"comp-secret-01": "فكرة واضحة", "comp-secret-03": "ينكسر الرابط"},
        )
        parsed = packets.parse_filled_rating_sheet(filled, neutral_ids)
        neutral_to_case = mapping["raters"]["ali"]["neutral_to_case"]
        by_case = {
            neutral_to_case[neutral]: item
            for neutral, item in parsed.items()
        }
        self.assertEqual(by_case["comp-secret-01"], {"grade": 2, "reason": "فكرة واضحة"})
        self.assertEqual(by_case["comp-secret-02"], {"grade": 0, "reason": ""})
        self.assertEqual(by_case["comp-secret-03"], {"grade": 1, "reason": "ينكسر الرابط"})

    def test_parse_rejects_invalid_grade_unknown_duplicate_and_missing_sections(self):
        _, _, built = build_packets()
        mapping = built["mapping"]
        content = built["packets"]["ali"]["content"]
        neutral_ids = mapping["raters"]["ali"]["neutral_ids"]
        filled = fill_sheet(content, mapping, "ali", {"comp-secret-01": 2})
        first_label = packets.GRADE_FIELD_LABEL
        self.assertIn(f"{first_label} 2", filled)
        invalid = filled.replace(f"{first_label} 2", f"{first_label} 3", 1)
        with self.assertRaises(common.E1ValidationError):
            packets.parse_filled_rating_sheet(invalid, neutral_ids)
        invalid_text = filled.replace(f"{first_label} 2", f"{first_label} ممتاز", 1)
        with self.assertRaises(common.E1ValidationError):
            packets.parse_filled_rating_sheet(invalid_text, neutral_ids)
        unknown = filled + "\n## الحالة B-999\n"
        with self.assertRaises(common.E1ValidationError):
            packets.parse_filled_rating_sheet(unknown, neutral_ids)
        duplicate = filled + "\n## الحالة B-001\n"
        with self.assertRaises(common.E1ValidationError):
            packets.parse_filled_rating_sheet(duplicate, neutral_ids)
        with self.assertRaises(common.E1ValidationError):
            packets.parse_filled_rating_sheet(filled, neutral_ids + ["B-999"])


class SealReturnAndReconcileTests(unittest.TestCase):
    def _seal_returns(self, tmp: Path, built, grades_by_rater, reasons=None):
        mapping = built["mapping"]
        returns = {}
        for rater in ("ali", "reviewing_agent"):
            neutral_to_case = mapping["raters"][rater]["neutral_to_case"]
            case_grades = grades_by_rater.get(rater, {})
            ratings = {
                neutral: {
                    "grade": case_grades.get(case_id),
                    "reason": ((reasons or {}).get(rater, {}) or {}).get(case_id, ""),
                }
                for neutral, case_id in neutral_to_case.items()
            }
            sealed = packets.seal_rating_return(
                rater,
                mapping["raters"][rater]["packet_sha256"],
                ratings,
                return_path=tmp / f"return_{rater}.json",
                seal_path=tmp / f"seal_{rater}.json",
                run_id=RUN_ID,
                manifest_hash=MANIFEST_HASH,
                clock=CLOCK,
            )
            returns[rater] = {"return_path": sealed["return_path"], "seal_path": sealed["seal_path"]}
        return returns

    def test_sealed_return_verification_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, built = build_packets()
            packet_sha = built["packets"]["ali"]["sha256"]
            ratings = {"B-001": {"grade": 2, "reason": "جيد"}, "B-002": {"grade": None, "reason": ""}}
            sealed = packets.seal_rating_return(
                "ali",
                packet_sha,
                ratings,
                return_path=root / "return_ali.json",
                seal_path=root / "seal_ali.json",
                run_id=RUN_ID,
                manifest_hash=MANIFEST_HASH,
                clock=CLOCK,
            )
            verified = packets.verify_sealed_rating_return(
                sealed["return_path"],
                sealed["seal_path"],
                expected_rater="ali",
                expected_packet_sha256=packet_sha,
            )
            self.assertEqual(verified["rater"], "ali")
            self.assertEqual(verified["ratings"]["B-001"]["grade"], 2)
            self.assertIsNone(verified["ratings"]["B-002"]["grade"])
            with self.assertRaises(common.E1ValidationError):
                packets.seal_rating_return(
                    "ali",
                    packet_sha,
                    ratings,
                    return_path=root / "return_ali.json",
                    seal_path=root / "seal_ali2.json",
                    run_id=RUN_ID,
                    manifest_hash=MANIFEST_HASH,
                )
            with self.assertRaises(common.E1ValidationError):
                packets.seal_rating_return(
                    "ali",
                    packet_sha,
                    {"B-001": {"grade": 3, "reason": ""}},
                    return_path=root / "bad.json",
                    seal_path=root / "bad_seal.json",
                    run_id=RUN_ID,
                    manifest_hash=MANIFEST_HASH,
                )
            with self.assertRaises(common.E1ValidationError):
                packets.seal_rating_return(
                    "ali",
                    packet_sha,
                    {"B-001": {"grade": True, "reason": ""}},
                    return_path=root / "bad2.json",
                    seal_path=root / "bad_seal2.json",
                    run_id=RUN_ID,
                    manifest_hash=MANIFEST_HASH,
                )
            with self.assertRaises(common.E1ValidationError):
                packets.verify_sealed_rating_return(
                    sealed["return_path"], sealed["seal_path"], expected_rater="reviewing_agent", expected_packet_sha256=packet_sha
                )
            with self.assertRaises(common.E1ValidationError):
                packets.verify_sealed_rating_return(
                    sealed["return_path"], sealed["seal_path"], expected_rater="ali", expected_packet_sha256="e" * 64
                )
            return_path = Path(sealed["return_path"])
            original = return_path.read_bytes()
            return_path.write_bytes(original + b" ")
            with self.assertRaises(common.E1ValidationError):
                packets.verify_sealed_rating_return(
                    sealed["return_path"], sealed["seal_path"], expected_rater="ali", expected_packet_sha256=packet_sha
                )
            return_path.write_bytes(original)
            seal_path = Path(sealed["seal_path"])
            seal_payload = json.loads(seal_path.read_text(encoding="utf-8"))
            seal_payload["return_sha256"] = "f" * 64
            seal_path.write_text(json.dumps(seal_payload), encoding="utf-8")
            with self.assertRaises(common.E1ValidationError):
                packets.verify_sealed_rating_return(
                    sealed["return_path"], sealed["seal_path"], expected_rater="ali", expected_packet_sha256=packet_sha
                )
            with self.assertRaises(common.E1ValidationError):
                packets.verify_sealed_rating_return(
                    root / "missing.json", root / "missing_seal.json", expected_rater="ali", expected_packet_sha256=packet_sha
                )

    def test_reconcile_agreement_disagreement_missing_and_technical_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases, records, built = build_packets()
            mapping = built["mapping"]
            packet_files = {}
            for rater, packet in built["packets"].items():
                target = root / packet["filename"]
                target.write_bytes(packet["content"].encode("utf-8"))
                packet_files[rater] = target
            returns = self._seal_returns(
                root,
                built,
                {
                    "ali": {"comp-secret-01": 2, "comp-secret-02": 0, "comp-secret-03": 1},
                    "reviewing_agent": {"comp-secret-01": 2, "comp-secret-02": 1, "comp-secret-03": 1},
                },
                reasons={("ali"): {"comp-secret-01": "واضح"}},
            )
            result = packets.reconcile_sealed_returns(
                cases,
                records,
                mapping=mapping,
                packets=packet_files,
                returns=returns,
                manifest_hash=MANIFEST_HASH,
                clock=CLOCK,
            )
            self.assertEqual(result["eligible_continuations"], 3)
            self.assertEqual(result["both_graded"], 3)
            self.assertEqual(result["resolved_scores"], {"0": 0, "1": 1, "2": 1, "total": 2})
            self.assertEqual(result["unresolved_disagreements"], 1)
            self.assertEqual(result["missing_ratings"], 0)
            self.assertEqual(result["agreement"]["matches"], 2)
            self.assertEqual(result["agreement"]["denominator_cases_both_graded"], 3)
            self.assertAlmostEqual(result["agreement"]["rate"], 2 / 3)
            self.assertFalse(result["agreement"]["unavailable"])
            self.assertEqual(result["resolution_coverage"]["resolved"], 2)
            self.assertEqual(result["resolution_coverage"]["denominator_all_eligible_continuations"], 3)
            self.assertAlmostEqual(result["resolution_coverage"]["rate"], 2 / 3)
            self.assertFalse(result["resolution_coverage"]["unavailable"])
            self.assertEqual(result["technical_errors"]["count"], 1)
            self.assertEqual(result["technical_errors"]["case_ids"], ["comp-secret-05"])
            self.assertEqual(result["excluded_non_eligible"]["count"], 1)
            self.assertEqual(result["excluded_non_eligible"]["case_ids"], ["comp-secret-04"])
            by_case = {row["case_id"]: row for row in result["cases"]}
            self.assertEqual(by_case["comp-secret-01"]["status"], "resolved")
            self.assertEqual(by_case["comp-secret-01"]["resolved_score"], 2)
            self.assertEqual(by_case["comp-secret-01"]["reasons"]["ali"], "واضح")
            self.assertEqual(by_case["comp-secret-02"]["status"], "unresolved_disagreement")
            self.assertIsNone(by_case["comp-secret-02"]["resolved_score"])
            self.assertEqual(by_case["comp-secret-02"]["grades"], {"ali": 0, "reviewing_agent": 1})
            self.assertNotIn("0.5", json.dumps(result))
            self.assertFalse(result["policy"]["averages_or_tie_breaks"])

    def test_reconcile_missing_rating_and_zero_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases, records, built = build_packets()
            mapping = built["mapping"]
            packet_files = {
                rater: root / packet["filename"]
                for rater, packet in built["packets"].items()
            }
            for rater, packet in built["packets"].items():
                packet_files[rater].write_bytes(packet["content"].encode("utf-8"))
            subset = root / "missing_case"
            subset.mkdir()
            returns = self._seal_returns(
                subset,
                built,
                {
                    "ali": {"comp-secret-01": 2, "comp-secret-02": 1, "comp-secret-03": 1},
                    "reviewing_agent": {"comp-secret-01": 2, "comp-secret-02": 0, "comp-secret-03": None},
                },
            )
            result = packets.reconcile_sealed_returns(
                cases,
                records,
                mapping=mapping,
                packets=packet_files,
                returns=returns,
                manifest_hash=MANIFEST_HASH,
                clock=CLOCK,
            )
            self.assertEqual(result["missing_ratings"], 1)
            self.assertEqual(result["missing_by_rater"], {"ali": 0, "reviewing_agent": 1})
            self.assertEqual(result["both_graded"], 2)
            self.assertEqual(result["resolved_scores"], {"0": 0, "1": 0, "2": 1, "total": 1})
            self.assertEqual(result["unresolved_disagreements"], 1)
            self.assertEqual(result["agreement"]["matches"], 1)
            self.assertEqual(result["agreement"]["denominator_cases_both_graded"], 2)
            self.assertAlmostEqual(result["agreement"]["rate"], 0.5)
            self.assertEqual(result["resolution_coverage"]["resolved"], 1)
            self.assertEqual(result["resolution_coverage"]["denominator_all_eligible_continuations"], 3)
            self.assertAlmostEqual(result["resolution_coverage"]["rate"], 1 / 3)
            by_case = {row["case_id"]: row for row in result["cases"]}
            self.assertEqual(by_case["comp-secret-03"]["status"], "missing")
            self.assertIsNone(by_case["comp-secret-03"]["resolved_score"])
            self.assertEqual(by_case["comp-secret-03"]["grades"], {"ali": 1, "reviewing_agent": None})

            # No eligible continuation at all -> rates unavailable, not zero.
            zero_cases = [completion_cases()[3], completion_cases()[4]]
            zero_records = [completion_records()[3], completion_records()[4]]
            zero_built = packets.build_rating_packets(
                zero_cases, zero_records, run_id=RUN_ID, manifest_hash=MANIFEST_HASH, clock=CLOCK
            )
            zero_mapping = zero_built["mapping"]
            zero_packets = {}
            for rater, packet in zero_built["packets"].items():
                target = root / f"zero_{packet['filename']}"
                target.write_bytes(packet["content"].encode("utf-8"))
                zero_packets[rater] = target
            zero_returns = {}
            zero_dir = root / "zero_returns"
            zero_dir.mkdir()
            for rater in ("ali", "reviewing_agent"):
                sealed = packets.seal_rating_return(
                    rater,
                    zero_mapping["raters"][rater]["packet_sha256"],
                    {},
                    return_path=zero_dir / f"return_{rater}.json",
                    seal_path=zero_dir / f"seal_{rater}.json",
                    run_id=RUN_ID,
                    manifest_hash=MANIFEST_HASH,
                    clock=CLOCK,
                )
                zero_returns[rater] = {"return_path": sealed["return_path"], "seal_path": sealed["seal_path"]}
            zero_result = packets.reconcile_sealed_returns(
                zero_cases,
                zero_records,
                mapping=zero_mapping,
                packets=zero_packets,
                returns=zero_returns,
                manifest_hash=MANIFEST_HASH,
                clock=CLOCK,
            )
            self.assertEqual(zero_result["eligible_continuations"], 0)
            self.assertTrue(zero_result["agreement"]["unavailable"])
            self.assertIsNone(zero_result["agreement"]["rate"])
            self.assertTrue(zero_result["resolution_coverage"]["unavailable"])
            self.assertIsNone(zero_result["resolution_coverage"]["rate"])
            self.assertEqual(zero_result["resolved_scores"], {"0": 0, "1": 0, "2": 0, "total": 0})
            self.assertEqual(zero_result["technical_errors"]["count"], 1)
            self.assertEqual(zero_result["cases"], [])

    def test_reconcile_rejects_unknown_neutral_missing_rater_and_completed_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases, records, built = build_packets()
            mapping = built["mapping"]
            packet_files = {}
            for rater, packet in built["packets"].items():
                target = root / packet["filename"]
                target.write_bytes(packet["content"].encode("utf-8"))
                packet_files[rater] = target
            returns = self._seal_returns(
                root,
                built,
                {
                    "ali": {"comp-secret-01": 2, "comp-secret-02": 0, "comp-secret-03": 1},
                    "reviewing_agent": {"comp-secret-01": 2, "comp-secret-02": 0, "comp-secret-03": 1},
                },
            )
            with self.assertRaises(common.E1ValidationError):
                packets.reconcile_sealed_returns(
                    cases, records, mapping=mapping, packets=packet_files, returns={"ali": returns["ali"]}, manifest_hash=MANIFEST_HASH
                )
            extra_dir = root / "extra"
            extra_dir.mkdir()
            extra_returns = {}
            for rater in ("ali", "reviewing_agent"):
                ratings = {
                    neutral: {"grade": 1, "reason": ""}
                    for neutral in mapping["raters"][rater]["neutral_ids"]
                }
                ratings["B-999"] = {"grade": 2, "reason": ""}
                sealed = packets.seal_rating_return(
                    rater,
                    mapping["raters"][rater]["packet_sha256"],
                    ratings,
                    return_path=extra_dir / f"return_{rater}.json",
                    seal_path=extra_dir / f"seal_{rater}.json",
                    run_id=RUN_ID,
                    manifest_hash=MANIFEST_HASH,
                    clock=CLOCK,
                )
                extra_returns[rater] = {"return_path": sealed["return_path"], "seal_path": sealed["seal_path"]}
            with self.assertRaises(common.E1ValidationError):
                packets.reconcile_sealed_returns(
                    cases, records, mapping=mapping, packets=packet_files, returns=extra_returns, manifest_hash=MANIFEST_HASH
                )
            extra_record = {
                "case_id": "comp-secret-06",
                "task": "completion",
                "status": "completed",
                "display_text": "زائد",
            }
            with self.assertRaises(common.E1ValidationError):
                packets.reconcile_sealed_returns(
                    cases,
                    records + [extra_record],
                    mapping=mapping,
                    packets=packet_files,
                    returns=returns,
                    manifest_hash=MANIFEST_HASH,
                )


if __name__ == "__main__":
    unittest.main()
