"""Focused synthetic tests for E1 raw evidence sealing and private bundles."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_sealing as sealing

MANIFEST_HASH = "a" * 64


def make_record(case_id: str, *, task: str = "completion", status: str = "completed", **extra) -> dict:
    return {
        "case_id": case_id,
        "task": task,
        "status": status,
        "manifest_hash": MANIFEST_HASH,
        **extra,
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    text = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for record in records
    )
    path.write_bytes(text.encode("utf-8"))


class OutcomeRecordTests(unittest.TestCase):
    def test_read_rejects_incomplete_trailing_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.jsonl"
            write_jsonl(path, [make_record("c1", text="نص")])
            records = sealing.read_outcome_records(path)
            self.assertEqual(records[0]["text"], "نص")
            path.write_bytes(path.read_bytes() + b'{"case_id": "c2"}')
            with self.assertRaises(common.E1ValidationError):
                sealing.read_outcome_records(path)

    def test_validate_requires_unique_one_outcome_per_case(self):
        records = [
            make_record("c1"),
            make_record("c2", task="grammar", status="excluded", exclusion_reason="row"),
        ]
        summary = sealing.validate_outcome_records(
            records,
            manifest_hash=MANIFEST_HASH,
            expected_case_ids=["c1", "c2"],
        )
        self.assertEqual(summary["record_count"], 2)
        self.assertEqual(summary["unique_case_count"], 2)
        self.assertEqual(summary["status_counts"], {"completed": 1, "excluded": 1})
        self.assertEqual(summary["task_counts"], {"completion": 1, "grammar": 1})
        self.assertEqual(len(summary["per_case_sha256"]["c1"]), 64)

        with self.assertRaises(common.E1ValidationError):
            sealing.validate_outcome_records([records[0], records[0]])
        with self.assertRaises(common.E1ValidationError):
            sealing.validate_outcome_records(records, expected_case_ids=["c1"])
        with self.assertRaises(common.E1ValidationError):
            sealing.validate_outcome_records(records, expected_case_ids=["c1", "c2", "c3"])
        with self.assertRaises(common.E1ValidationError):
            sealing.validate_outcome_records([{**records[0], "manifest_hash": "b" * 64}], manifest_hash=MANIFEST_HASH)
        with self.assertRaises(common.E1ValidationError):
            sealing.validate_outcome_records([{**records[0], "status": "unknown"}])
        with self.assertRaises(common.E1ValidationError):
            sealing.validate_outcome_records([{**records[0], "task": ""}])

        changed = [dict(records[0], extra_field=1), records[1]]
        summary2 = sealing.validate_outcome_records(changed)
        self.assertNotEqual(summary["per_case_sha256"]["c1"], summary2["per_case_sha256"]["c1"])


class SealTests(unittest.TestCase):
    def _raw(self, tmp: Path):
        raw = tmp / "raw_outcomes.jsonl"
        write_jsonl(raw, [make_record("c1", text="إكمال"), make_record("c2", status="technical_error")])
        return raw

    def test_seal_and_verify_detect_raw_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._raw(Path(tmp))
            seal_path = Path(tmp) / "raw_seal.json"
            sealed = sealing.seal_raw_records(
                {"raw_outcomes.jsonl": raw},
                seal_path,
                run_id="run-1",
                manifest_hash=MANIFEST_HASH,
                expected_case_ids_by_file={"raw_outcomes.jsonl": ["c1", "c2"]},
                clock=lambda: "2026-01-01T00:00:00Z",
            )
            self.assertEqual(sealed["payload"]["seal_version"], 1)
            self.assertEqual(sealed["payload"]["files"]["raw_outcomes.jsonl"]["status_counts"], {"completed": 1, "technical_error": 1})
            verification = sealing.verify_seal(
                seal_path,
                {"raw_outcomes.jsonl": raw},
                expected_run_id="run-1",
                expected_manifest_hash=MANIFEST_HASH,
            )
            self.assertEqual(verification["run_id"], "run-1")
            self.assertEqual(verification["files"]["raw_outcomes.jsonl"]["sha256"], sealed["payload"]["files"]["raw_outcomes.jsonl"]["sha256"])

            with self.assertRaises(common.E1ValidationError):
                sealing.seal_raw_records({"raw_outcomes.jsonl": raw}, seal_path, run_id="run-1", manifest_hash=MANIFEST_HASH)

            original = raw.read_bytes()
            raw.write_bytes(original.replace("إكمال".encode("utf-8"), "تغيير".encode("utf-8")))
            with self.assertRaises(common.E1ValidationError):
                sealing.verify_seal(seal_path, {"raw_outcomes.jsonl": raw})

            raw.write_bytes(original)
            with self.assertRaises(common.E1ValidationError):
                sealing.verify_seal(seal_path, {"raw_outcomes.jsonl": raw}, expected_run_id="run-2")
            with self.assertRaises(common.E1ValidationError):
                sealing.verify_seal(seal_path, {"raw_outcomes.jsonl": raw}, expected_manifest_hash="b" * 64)
            with self.assertRaises(common.E1ValidationError):
                sealing.verify_seal(seal_path, {"other.jsonl": raw})

    def test_seal_rejects_bad_inputs_and_expected_case_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.jsonl"
            write_jsonl(raw, [make_record("c1")])
            with self.assertRaises(common.E1ValidationError):
                sealing.seal_raw_records(
                    {"raw.jsonl": raw},
                    Path(tmp) / "seal.json",
                    run_id="r",
                    manifest_hash=MANIFEST_HASH,
                    expected_case_ids_by_file={"raw.jsonl": ["c2"]},
                )
            with self.assertRaises(common.E1ValidationError):
                sealing.seal_raw_records(
                    {"../raw.jsonl": raw},
                    Path(tmp) / "seal2.json",
                    run_id="r",
                    manifest_hash=MANIFEST_HASH,
                )
            with self.assertRaises(common.E1ValidationError):
                sealing.seal_raw_records(
                    {"raw.jsonl": raw},
                    Path(tmp) / "seal3.json",
                    run_id="r",
                    manifest_hash="short",
                )
            # Trailing incomplete line cannot be sealed.
            raw.write_bytes(raw.read_bytes() + b'{"case_id": "c2"}')
            with self.assertRaises(common.E1ValidationError):
                sealing.seal_raw_records(
                    {"raw.jsonl": raw},
                    Path(tmp) / "seal4.json",
                    run_id="r",
                    manifest_hash=MANIFEST_HASH,
                )


class EvidenceBundleTests(unittest.TestCase):
    def _fixture(self, tmp: Path):
        raw = tmp / "raw_outcomes.jsonl"
        write_jsonl(raw, [make_record("c1", text="نص")])
        seal_path = tmp / "raw_seal.json"
        sealing.seal_raw_records(
            {"raw_outcomes.jsonl": raw},
            seal_path,
            run_id="run-1",
            manifest_hash=MANIFEST_HASH,
        )
        artifact = tmp / "frozen" / "settings.json"
        artifact.parent.mkdir()
        artifact.write_text('{"a": 1}\n', encoding="utf-8")
        blocked = tmp / "rating_ali.md"
        blocked.write_text("private packet", encoding="utf-8")
        mapping = tmp / "rating_mapping.json"
        mapping.write_text("{}", encoding="utf-8")
        return raw, seal_path, artifact, blocked, mapping

    def test_bundle_contains_listed_files_and_manifest_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, seal_path, artifact, _, _ = self._fixture(root)
            bundle_dir = root / "bundle"
            bundle = sealing.build_evidence_bundle(
                bundle_dir,
                run_id="run-1",
                manifest_hash=MANIFEST_HASH,
                seal_path=seal_path,
                raw_files={"raw_outcomes.jsonl": raw},
                artifact_files={"frozen/settings.json": artifact},
                json_artifacts={"bundle_scope.json": {"ratings_included": False}},
                clock=lambda: "2026-01-01T00:00:00Z",
            )
            manifest = json.loads(Path(bundle["bundle_manifest_path"]).read_text(encoding="utf-8"))
            self.assertFalse(manifest["files"].get("rating_ali.md"))
            self.assertIn("raw/raw_outcomes.jsonl", manifest["files"])
            self.assertIn("raw_seal.json", manifest["files"])
            self.assertIn("frozen/settings.json", manifest["files"])
            self.assertIn("bundle_scope.json", manifest["files"])
            self.assertNotIn("bundle_manifest.json", manifest["files"])
            for rel, entry in manifest["files"].items():
                data = (bundle_dir / rel).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
                self.assertEqual(len(data), entry["size_bytes"])
            self.assertEqual((bundle_dir / "raw" / "raw_outcomes.jsonl").read_bytes(), raw.read_bytes())
            self.assertEqual(bundle["bundle_manifest_sha256"], common.sha256_file(bundle["bundle_manifest_path"]))
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    bundle_dir,
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                )

    def test_bundle_rejects_packets_mapping_weights_and_unsafe_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, seal_path, artifact, packet, mapping = self._fixture(root)
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle1",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    forbidden_source_paths=[packet],
                    artifact_files={"rating_ali.md": packet},
                )
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle2",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    forbidden_source_paths=[mapping],
                    artifact_files={"mapping.json": mapping},
                )
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle3",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    artifact_files={"frozen/rating_mapping.json": artifact},
                )
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle4",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    artifact_files={"../escape.json": artifact},
                )
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle5",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    artifact_files={"x\\y.json": artifact},
                )
            env_file = root / ".env"
            env_file.write_text("SECRET=1\n", encoding="utf-8")
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle6",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    artifact_files={"env.json": env_file},
                )
            weight = root / "pretrain_real_384.pth"
            weight.write_bytes(b"weights")
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle7",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    artifact_files={"model.pth": weight},
                )
            # Source sitting under a reserved directory name is also refused.
            reserved_dir = root / "packet_sources"
            reserved_dir.mkdir()
            nested = reserved_dir / "artifact.json"
            nested.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(common.E1ValidationError):
                sealing.build_evidence_bundle(
                    root / "bundle8",
                    run_id="run-1",
                    manifest_hash=MANIFEST_HASH,
                    seal_path=seal_path,
                    raw_files={"raw_outcomes.jsonl": raw},
                    artifact_files={"x.json": nested},
                )


if __name__ == "__main__":
    unittest.main()
