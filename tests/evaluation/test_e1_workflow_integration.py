"""Focused synthetic integration tests for E1 workflow, sealing, packets and reconciliation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_packets as packets
from wameed.evaluation import e1_runtime as runtime
from wameed.evaluation import e1_scoring as scoring
from wameed.evaluation import e1_sealing as sealing
from wameed.evaluation import e1_workflow as workflow

RUN_ID = "e1-int-01"
CLOCK = lambda: "2026-01-02T00:00:00Z"


def _load_adapter_script():
    spec = importlib.util.spec_from_file_location("eval_e1_adapter_for_tests", ROOT / "scripts" / "eval_e1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, value) -> dict:
    data = common.canonical_json_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def _write_jsonl(path: Path, records: list[dict]) -> None:
    text = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for record in records
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _fill_sheet(content: str, mapping: dict, rater: str, grades_by_case: dict, reasons_by_case: dict | None = None) -> str:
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


class PackZipAndArtifactHelperTests(unittest.TestCase):
    def test_verify_pack_zip_in_memory_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "pack.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr("a.txt", "مرحبا\n")
                bundle.writestr("b.txt", "second\n")
            expected = {
                "a.txt": hashlib.sha256("مرحبا\n".encode("utf-8")).hexdigest(),
                "b.txt": hashlib.sha256(b"second\n").hexdigest(),
            }
            report, entries = workflow.verify_pack_zip(archive, expected)
            self.assertTrue(report["verified"])
            self.assertEqual(report["entries"]["a.txt"]["size_bytes"], len("مرحبا\n".encode("utf-8")))
            self.assertEqual(entries["a.txt"].decode("utf-8"), "مرحبا\n")
            self.assertEqual(report["archive_sha256"], common.sha256_file(archive))
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_pack_zip(archive, {**expected, "missing.txt": "0" * 64})
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_pack_zip(archive, {**expected, "a.txt": "f" * 64})
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_pack_zip(archive, {})
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_pack_zip(Path(tmp) / "none.zip", expected)

    def test_write_new_artifacts_refuse_overwrite_and_verify_freeze_detects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "one.json"
            written = workflow.write_new_json(json_path, {"a": 1})
            self.assertEqual(written["sha256"], common.sha256_file(json_path))
            with self.assertRaises(common.E1ValidationError):
                workflow.write_new_json(json_path, {"a": 2})
            text_path = root / "one.md"
            workflow.write_new_text(text_path, "نص\nسطر\n")
            self.assertEqual(text_path.read_bytes(), "نص\nسطر\n".encode("utf-8"))
            with self.assertRaises(common.E1ValidationError):
                workflow.write_new_text(text_path, "آخر")

            run_dir = root / "run"
            run_dir.mkdir()
            case_manifest = {"manifest_version": 1, "cases": [{"case_id": "c1"}]}
            cm_info = _write_json(run_dir / "case_manifest.json", case_manifest)
            rc_info = _write_json(run_dir / "run_config.json", {"runtime": {}})
            payload = {
                "freeze_version": 1,
                "run_id": "run-a",
                "manifest_hash": cm_info["sha256"],
                "artifacts": {
                    "case_manifest.json": cm_info,
                    "run_config.json": rc_info,
                },
            }
            _write_json(run_dir / "freeze_manifest.json", payload)
            verified = workflow.verify_freeze(run_dir, expected_run_id="run-a")
            self.assertEqual(verified["manifest_hash"], cm_info["sha256"])
            self.assertEqual(verified["artifacts"]["case_manifest.json"], case_manifest)
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_freeze(run_dir, expected_run_id="run-b")

            case_path = run_dir / "case_manifest.json"
            original = case_path.read_bytes()
            case_path.write_bytes(original + b" ")
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_freeze(run_dir, expected_run_id="run-a")
            case_path.write_bytes(original)

            manifest_path = run_dir / "freeze_manifest.json"
            good_manifest = manifest_path.read_bytes()
            tampered = json.loads(good_manifest.decode("utf-8"))
            tampered["manifest_hash"] = "0" * 64
            _write_json(manifest_path, tampered)
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_freeze(run_dir, expected_run_id="run-a")
            tampered = json.loads(good_manifest.decode("utf-8"))
            tampered["artifacts"]["case_manifest.json"]["size_bytes"] += 1
            _write_json(manifest_path, tampered)
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_freeze(run_dir, expected_run_id="run-a")
            manifest_path.write_bytes(good_manifest)

            (run_dir / "run_config.json").unlink()
            with self.assertRaises(common.E1ValidationError):
                workflow.verify_freeze(run_dir, expected_run_id="run-a")


class EndToEndFinalizeReconcileTests(unittest.TestCase):
    def _setup_frozen_run(self, root: Path):
        project = root / "project"
        (project / "model").mkdir(parents=True)
        (project / "dataset").mkdir(parents=True)
        (project / "out").mkdir(parents=True)
        for rel in ("model/tokenizer.json", "dataset/wameed_tokenizer.json", "model/tokenizer_config.json"):
            shutil.copyfile(ROOT / rel, project / rel)

        pretrain_path = project / "dataset" / "pretrain_real_arabic.jsonl"
        _write_jsonl(pretrain_path, [{"text": "إكمال واضح"}])
        prov_path = project / "out" / "real_corpus_provenance.jsonl"
        _write_jsonl(prov_path, [{"ref": "p1"}])

        weights = project / "weights"
        weights.mkdir()
        weight_bytes = b"fake-weight-bytes-for-integration-only"
        weight_name = "base_real.pth"
        (weights / weight_name).write_bytes(weight_bytes)

        run_dir = project / ".local" / "reports" / "e1" / RUN_ID
        run_dir.mkdir(parents=True)

        cases = [
            {"case_id": "c1", "task": "completion", "prompt": "النص الأصلي الأول"},
            {"case_id": "c2", "task": "completion", "prompt": "النص الأصلي الثاني"},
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
        validation_docs = [
            {"canonical_source_id": "doc-1", "passage_text": "نص تحقق أول طويل"},
            {"canonical_source_id": "doc-2", "passage_text": "نص تحقق ثان طويل"},
        ]
        case_manifest = {
            "manifest_version": 1,
            "run_id": RUN_ID,
            "tokenizer_caveat": common.TOKENIZER_CAVEAT,
            "case_count": len(cases),
            "cases": cases,
        }
        run_config = {
            "generation_settings": dict(runtime.GENERATION_SETTINGS),
            "seed": runtime.E1_SEED,
            "max_new_tokens": runtime.E1_MAX_NEW_TOKENS,
            "max_position_embeddings": runtime.E1_MAX_POSITION_EMBEDDINGS,
            "prompt_token_limit": runtime.E1_PROMPT_TOKEN_LIMIT,
            "choice_max_input_tokens": runtime.E1_MAX_POSITION_EMBEDDINGS,
            "validation_window_size": scoring.E1_VALIDATION_WINDOW_SIZE,
            "validation_stride": scoring.E1_VALIDATION_STRIDE,
            "tie_tolerance_nats": runtime.E1_TIE_TOLERANCE_NATS,
            "expected_vocab_size": common.EXPECTED_VOCAB_SIZE,
            "tokenizer_caveat": common.TOKENIZER_CAVEAT,
            "tokenizer_path": str((project / "model").resolve()),
            "tokenizer_identity_sha256": "a" * 64,
            "environment": {"synthetic": True},
            "code_identity": {"git_head": "0" * 40},
            "runtime": {
                "expected_config": {"hidden_size": 384},
                "expected_weight": {
                    "save_dir": str(weights.resolve()),
                    "filename": weight_name,
                    "size_bytes": len(weight_bytes),
                    "sha256": hashlib.sha256(weight_bytes).hexdigest(),
                },
            },
        }
        artifacts = {
            "pack_verification.json": {"verified": True},
            "tokenizer_audit.json": {"phase": "synthetic"},
            "diagnostic_cases.json": {"cases": []},
            "historical_cases.json": {"cases": []},
            "source_evidence.json": {
                "files": {
                    "dataset/pretrain_real_arabic.jsonl": {"sha256": common.sha256_file(pretrain_path)},
                    "out/real_corpus_provenance.jsonl": {"sha256": common.sha256_file(prov_path)},
                }
            },
            "baselines.json": {},
            "validation_selection.json": {
                "selection": {"validation_status": "available", "selected": validation_docs}
            },
            "scoring_rules.json": {"version": 1},
            "group_definitions.json": {},
            "run_config.json": run_config,
            "case_manifest.json": case_manifest,
        }
        freeze_entries = {}
        for name, payload in artifacts.items():
            freeze_entries[name] = _write_json(run_dir / name, payload)
        manifest_hash = freeze_entries["case_manifest.json"]["sha256"]

        def completed_record(case_id, task, display_text, generated_ids, *, termination="budget", **extra):
            terminal_excluded = termination == "document_eos" and generated_ids[-1] == 0
            return {
                "case_id": case_id,
                "task": task,
                "status": "completed",
                "manifest_hash": manifest_hash,
                "display_text": display_text,
                "generated_ids": list(generated_ids),
                "termination": termination,
                "terminal_eos_excluded_from_display": terminal_excluded,
                **extra,
            }

        def choice_row(case_id, task, *, correct=True, eligible=True, pair_id="p1", family_id=None, equal=True):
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

        records = [
            completed_record("c1", "completion", "إكمال واضح", [4, 5, 6, 0], termination="document_eos"),
            completed_record("c2", "completion", "", [0], termination="document_eos"),
            {
                "case_id": "g1",
                "task": "grammar",
                "status": "completed",
                "manifest_hash": manifest_hash,
                "choice_scoring_status": "completed",
                "choice_scoring": choice_row("g1", "grammar", correct=True, eligible=True, pair_id="p1", equal=True),
            },
            {
                **completed_record("p1", "pronoun", "الجواب", [8, 0], termination="document_eos"),
                "category": "gender",
                "choice_scoring_status": "completed",
                "choice_scoring": choice_row(
                    "p1", "pronoun", correct=True, eligible=True, pair_id="pp", family_id="fam1", equal=True
                ),
            },
            completed_record("f1w1", "fact", "جواب", [1, 0], termination="document_eos"),
            completed_record("f1w2", "fact", "بديل", [2, 0], termination="document_eos"),
            completed_record("f2w1", "fact", "خطأ", [3, 0], termination="document_eos"),
            {
                "case_id": "f2w2",
                "task": "fact",
                "status": "excluded",
                "manifest_hash": manifest_hash,
                "exclusion_reason": "prompt_too_long",
            },
            completed_record("h1", "historical_diagnostic", "جواب", [1, 0], termination="document_eos"),
            {
                "case_id": "h2",
                "task": "historical_diagnostic",
                "status": "excluded",
                "manifest_hash": manifest_hash,
                "exclusion_reason": "prompt_too_long",
            },
            {
                "case_id": "v1",
                "task": "validation_loss",
                "status": "completed",
                "manifest_hash": manifest_hash,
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
                "manifest_hash": manifest_hash,
                "document_id": "doc-2",
                "token_count": 4,
                "target_count": 3,
                "nll_sum": 3.0,
                "mean_nll": 1.0,
                "perplexity": math.e,
            },
        ]
        raw_path = run_dir / "raw_outcomes.jsonl"
        _write_jsonl(raw_path, records)
        sealing.seal_raw_records(
            {"raw_outcomes.jsonl": raw_path},
            run_dir / "raw_seal.json",
            run_id=RUN_ID,
            manifest_hash=manifest_hash,
            expected_case_ids_by_file={"raw_outcomes.jsonl": [case["case_id"] for case in cases]},
            clock=CLOCK,
        )
        _write_json(run_dir / "runtime_verification.json", {"run_id": RUN_ID, "synthetic": True})
        _write_json(run_dir / "post_measurement_verification.json", {"run_id": RUN_ID, "synthetic": True})
        _write_json(
            run_dir / "freeze_manifest.json",
            {
                "freeze_version": 1,
                "run_id": RUN_ID,
                "manifest_hash": manifest_hash,
                "artifacts": freeze_entries,
            },
        )
        return project, run_dir, manifest_hash, validation_docs

    def test_finalize_creates_summaries_packets_mapping_bundle_and_reconciles(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, manifest_hash, validation_docs = self._setup_frozen_run(Path(tmp))
            result = workflow.finalize_evaluation(
                run_dir, project_root=project, run_id=RUN_ID, clock=CLOCK
            )
            self.assertEqual(result["run_id"], RUN_ID)
            self.assertEqual(result["manifest_hash"], manifest_hash)
            self.assertEqual(result["ratings_status"], "pending")
            self.assertIn("tokenizer_caveat", result)

            summaries_path = Path(result["mechanical_summaries"]["path"])
            self.assertTrue(summaries_path.is_file())
            summaries = json.loads(summaries_path.read_text(encoding="utf-8"))
            self.assertNotIn("overall_score", summaries)
            self.assertEqual(summaries["coverage"]["by_task"]["completion"]["completed"], 2)
            self.assertEqual(summaries["coverage"]["by_task"]["fact"]["excluded"], 1)
            self.assertEqual(summaries["validation_loss"]["pooled"]["total_scored_targets"], 4)
            self.assertAlmostEqual(summaries["validation_loss"]["pooled"]["perplexity"], math.exp(0.75))
            self.assertEqual(summaries["validation_loss"]["validation_status"], "available")

            ali_packet_path = Path(result["ali_packet"]["path"])
            agent_packet_path = Path(result["reviewing_agent_packet"]["path"])
            self.assertEqual(ali_packet_path.name, "rating_ali.md")
            self.assertEqual(agent_packet_path.name, "rating_reviewing_agent.md")
            self.assertTrue(ali_packet_path.is_file())
            self.assertTrue(agent_packet_path.is_file())
            self.assertEqual(common.sha256_file(ali_packet_path), result["ali_packet"]["sha256"])
            self.assertEqual(common.sha256_file(agent_packet_path), result["reviewing_agent_packet"]["sha256"])
            mapping_path = Path(result["mapping"]["path"])
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            self.assertEqual(set(mapping["raters"]), {"ali", "reviewing_agent"})
            self.assertEqual(mapping["eligible_count"], 2)
            self.assertEqual(mapping["policy"]["third_judge"], False)
            self.assertNotEqual(
                list(mapping["raters"]["ali"]["neutral_to_case"].values()),
                list(mapping["raters"]["reviewing_agent"]["neutral_to_case"].values()),
            )
            verified = packets.verify_rating_packets(
                mapping,
                {"ali": ali_packet_path, "reviewing_agent": agent_packet_path},
            )
            self.assertEqual(verified["eligible_count"], 2)
            self.assertNotIn("مرجع سري", ali_packet_path.read_text(encoding="utf-8"))

            packets_manifest = json.loads(
                (run_dir / "rating_packets_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(packets_manifest["outside_packet_counts"], {"excluded": 0, "technical_error": 0, "missing": 0})
            finalize_manifest = json.loads((run_dir / "finalize_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(finalize_manifest["ratings_status"], "pending")
            self.assertEqual(
                finalize_manifest["mechanical_summaries"]["sha256"],
                result["mechanical_summaries"]["sha256"],
            )

            bundle_dir = Path(result["evidence_bundle"]["bundle_dir"])
            bundle_manifest_path = Path(result["evidence_bundle"]["bundle_manifest_path"])
            bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
            bundle_files = bundle_manifest["files"]
            for expected_member in (
                "raw/raw_outcomes.jsonl",
                "raw_seal.json",
                "frozen/case_manifest.json",
                "frozen/run_config.json",
                "runtime_verification.json",
                "post_measurement_verification.json",
                "mechanical_summaries.json",
                "bundle_scope.json",
            ):
                self.assertIn(expected_member, bundle_files)
            for forbidden_member in (
                "rating_ali.md",
                "rating_reviewing_agent.md",
                "rating_mapping.json",
                "rating_packets_manifest.json",
                "finalize_manifest.json",
            ):
                self.assertNotIn(forbidden_member, bundle_files)
                self.assertFalse(any(forbidden_member in name for name in bundle_files))
            for rel, entry in bundle_files.items():
                data = (bundle_dir / rel).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
                self.assertEqual(len(data), entry["size_bytes"])
            bundle_scope = json.loads((bundle_dir / "bundle_scope.json").read_text(encoding="utf-8"))
            self.assertFalse(bundle_scope["ratings_included"])
            self.assertIn("tokenizer_caveat", bundle_scope)

            with self.assertRaises(common.E1ValidationError):
                workflow.finalize_evaluation(run_dir, project_root=project, run_id=RUN_ID, clock=CLOCK)

            # Fill both Arabic rating sheets independently and seal the returns.
            returns = {}
            returns_dir = Path(result["rating_returns_dir"])
            grades_by_rater = {
                "ali": {"c1": 2, "c2": 0},
                "reviewing_agent": {"c1": 2, "c2": 1},
            }
            reasons_by_rater = {
                "ali": {"c1": "فكرة واضحة"},
                "reviewing_agent": {},
            }
            for rater, packet_path in (("ali", ali_packet_path), ("reviewing_agent", agent_packet_path)):
                content = packet_path.read_text(encoding="utf-8")
                filled = _fill_sheet(
                    content,
                    mapping,
                    rater,
                    grades_by_rater[rater],
                    reasons_by_rater[rater],
                )
                parsed = packets.parse_filled_rating_sheet(
                    filled, mapping["raters"][rater]["neutral_ids"]
                )
                self.assertEqual(len(parsed), 2)
                sealed = packets.seal_rating_return(
                    rater,
                    mapping["raters"][rater]["packet_sha256"],
                    parsed,
                    return_path=returns_dir / f"return_{rater}.json",
                    seal_path=returns_dir / f"seal_{rater}.json",
                    run_id=RUN_ID,
                    manifest_hash=manifest_hash,
                    clock=CLOCK,
                )
                returns[rater] = {
                    "return_path": sealed["return_path"],
                    "seal_path": sealed["seal_path"],
                }

            reconciled = workflow.reconcile_run_returns(
                run_dir, run_id=RUN_ID, returns=returns, clock=CLOCK
            )
            self.assertEqual(reconciled["path"], str(run_dir / "reconciliation.json"))
            rec = reconciled["result"]
            self.assertEqual(rec["eligible_continuations"], 2)
            self.assertEqual(rec["both_graded"], 2)
            self.assertEqual(rec["resolved_scores"], {"0": 0, "1": 0, "2": 1, "total": 1})
            self.assertEqual(rec["unresolved_disagreements"], 1)
            self.assertEqual(rec["missing_ratings"], 0)
            self.assertEqual(rec["agreement"]["matches"], 1)
            self.assertAlmostEqual(rec["agreement"]["rate"], 0.5)
            self.assertEqual(rec["resolution_coverage"]["resolved"], 1)
            self.assertAlmostEqual(rec["resolution_coverage"]["rate"], 0.5)
            self.assertEqual(rec["technical_errors"]["count"], 0)
            by_case = {row["case_id"]: row for row in rec["cases"]}
            self.assertEqual(by_case["c1"]["status"], "resolved")
            self.assertEqual(by_case["c1"]["resolved_score"], 2)
            self.assertEqual(by_case["c1"]["reasons"]["ali"], "فكرة واضحة")
            self.assertEqual(by_case["c2"]["status"], "unresolved_disagreement")
            self.assertIsNone(by_case["c2"]["resolved_score"])
            self.assertEqual(by_case["c2"]["grades"], {"ali": 0, "reviewing_agent": 1})
            self.assertNotIn("0.5", json.dumps(rec["resolved_scores"]))
            with self.assertRaises(common.E1ValidationError):
                workflow.reconcile_run_returns(run_dir, run_id=RUN_ID, returns=returns, clock=CLOCK)


class ScriptAdapterValidationTests(unittest.TestCase):
    def setUp(self):
        self.script = _load_adapter_script()

    def test_private_run_dir_rejects_unsafe_run_ids(self):
        for bad in ("", ".", "..", "a/b", "a\\b"):
            with self.assertRaises(common.E1ValidationError):
                self.script._private_run_dir(bad)
        path = self.script._private_run_dir("safe-run-01")
        self.assertEqual(path, ROOT / ".local" / "reports" / "e1" / "safe-run-01")

    def test_validate_request_rejects_resume_bad_geometry_and_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            weight_dir = Path(tmp) / "weights"
            weight_dir.mkdir()
            request = {
                "pack_zip_path": str(Path(tmp) / "pack.zip"),
                "expected_pack_hashes": {"entry.txt": "A" * 64},
                "diagnostic_entry": "diag.jsonl",
                "tokenizer_path": str(ROOT / "model"),
                "expected_config": dict(self.script.E1_EXPECTED_CONFIG),
                "expected_weight": {
                    "save_dir": str(weight_dir),
                    "filename": "base_real.pth",
                    "size_bytes": 123,
                    "sha256": "B" * 64,
                },
                "p5_2_base_commit": "1" * 40,
            }
            normalized = self.script._validate_request(request, "run-01")
            self.assertEqual(normalized["expected_weight"]["sha256"], "b" * 64)
            self.assertEqual(normalized["expected_weight"]["save_dir"], str(weight_dir.resolve()))
            self.assertEqual(normalized["tokenizer_path"], str((ROOT / "model").resolve()))

            bad = dict(request, run_id="other")
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")
            bad = dict(request, expected_pack_hashes={"entry.txt": "short"})
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")
            bad = dict(request, tokenizer_path=str(Path(tmp) / "model"))
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")
            bad = dict(request, expected_config={**request["expected_config"], "hidden_size": 512})
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")
            bad = dict(
                request,
                expected_weight={**request["expected_weight"], "filename": "pretrain_real_384_resume.pth"},
            )
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")
            bad = dict(
                request,
                expected_weight={**request["expected_weight"], "size_bytes": True},
            )
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")
            bad = dict(request, p5_2_base_commit="xyz")
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_request(bad, "run-01")

    def test_validate_frozen_run_config_detects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_config = {
                "generation_settings": dict(runtime.GENERATION_SETTINGS),
                "seed": runtime.E1_SEED,
                "max_new_tokens": runtime.E1_MAX_NEW_TOKENS,
                "max_position_embeddings": runtime.E1_MAX_POSITION_EMBEDDINGS,
                "prompt_token_limit": runtime.E1_PROMPT_TOKEN_LIMIT,
                "choice_max_input_tokens": runtime.E1_MAX_POSITION_EMBEDDINGS,
                "validation_window_size": scoring.E1_VALIDATION_WINDOW_SIZE,
                "validation_stride": scoring.E1_VALIDATION_STRIDE,
                "tie_tolerance_nats": runtime.E1_TIE_TOLERANCE_NATS,
                "expected_vocab_size": common.EXPECTED_VOCAB_SIZE,
                "tokenizer_caveat": common.TOKENIZER_CAVEAT,
                "tokenizer_path": str((ROOT / "model").resolve()),
                "runtime": {
                    "base_geometry": dict(self.script.E1_BASE_GEOMETRY),
                    "expected_config": dict(self.script.E1_EXPECTED_CONFIG),
                    "tokenizer_path": str((ROOT / "model").resolve()),
                    "device": "cpu",
                    "max_position_embeddings": runtime.E1_MAX_POSITION_EMBEDDINGS,
                    "max_new_tokens": runtime.E1_MAX_NEW_TOKENS,
                    "expected_weight": {
                        "save_dir": str(Path(tmp).resolve()),
                        "filename": "base_real.pth",
                        "size_bytes": 10,
                        "sha256": "c" * 64,
                    },
                },
            }
            self.script._validate_frozen_run_config(run_config)
            drifted = json.loads(json.dumps(run_config))
            drifted["generation_settings"]["do_sample"] = True
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_frozen_run_config(drifted)
            drifted = json.loads(json.dumps(run_config))
            drifted["runtime"]["expected_config"]["hidden_size"] = 512
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_frozen_run_config(drifted)
            drifted = json.loads(json.dumps(run_config))
            drifted["runtime"]["expected_weight"]["filename"] = "base_resume.pth"
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_frozen_run_config(drifted)
            drifted = json.loads(json.dumps(run_config))
            drifted["tokenizer_path"] = str((ROOT / "dataset").resolve())
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_frozen_run_config(drifted)
            drifted = json.loads(json.dumps(run_config))
            drifted["seed"] = 7
            with self.assertRaises(common.E1ValidationError):
                self.script._validate_frozen_run_config(drifted)


if __name__ == "__main__":
    unittest.main()
