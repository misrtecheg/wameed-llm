"""Sealing raw E1 evidence, verifying SHA-256 manifests and assembling private bundles.

The bundle builder accepts only explicitly listed artifacts.  Rating packets, their
mapping and rating returns are deliberately rejected by name and by source path so
the recomputation bundle can never absorb them.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from .e1_common import (
    E1ValidationError,
    canonical_json_bytes,
    read_jsonl_bytes,
    sha256_bytes,
    sha256_file,
)
from .e1_runtime import utc_now

ALLOWED_OUTCOME_STATUSES = ("completed", "excluded", "technical_error")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_RESERVED_BUNDLE_RE = re.compile(r"(packet|rating|mapping)", re.IGNORECASE)
_WEIGHT_SUFFIXES = (".pth", ".pt", ".bin", ".safetensors", ".ckpt", ".ptl")
_FORBIDDEN_NAMES = {".env", "credentials.json"}


def _require(condition: bool, message: str):
    if not condition:
        raise E1ValidationError(message)


def read_outcome_records(path: Path | str) -> list[dict]:
    """Read UTF-8 JSONL outcome records; an incomplete trailing line is a hard error."""
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise E1ValidationError(
            "incomplete trailing evidence line; uncertain outcomes must not be sealed or rerun"
        )
    return read_jsonl_bytes(raw)


def validate_outcome_records(
    records: list[dict],
    *,
    manifest_hash: str | None = None,
    expected_case_ids=None,
) -> dict:
    """Validate one-outcome-per-case JSONL records and return deterministic digests."""
    _require(isinstance(records, list), "outcome records must be a list")
    if manifest_hash is not None:
        _require(
            isinstance(manifest_hash, str) and len(manifest_hash) == 64,
            "manifest_hash must be a 64-character SHA-256 digest",
        )
    by_case: dict[str, dict] = {}
    per_case_digests: dict[str, str] = {}
    status_counts = Counter()
    task_counts = Counter()
    for index, record in enumerate(records):
        _require(isinstance(record, dict), f"outcome record {index} is not an object")
        case_id = record.get("case_id")
        _require(isinstance(case_id, str) and case_id != "", f"outcome record {index} has no case_id")
        _require(case_id not in by_case, f"duplicate outcome record for case {case_id}")
        record_hash = record.get("manifest_hash")
        _require(
            isinstance(record_hash, str) and len(record_hash) == 64,
            f"outcome record {case_id} lacks a 64-character manifest_hash",
        )
        if manifest_hash is not None:
            _require(
                record_hash == manifest_hash,
                f"outcome record {case_id} manifest_hash mismatch",
            )
        status = record.get("status")
        _require(
            status in ALLOWED_OUTCOME_STATUSES,
            f"outcome record {case_id} has unknown status {status!r}",
        )
        task = record.get("task")
        _require(isinstance(task, str) and task != "", f"outcome record {case_id} has no task")
        by_case[case_id] = record
        per_case_digests[case_id] = sha256_bytes(canonical_json_bytes(record))
        status_counts[status] += 1
        task_counts[task] += 1
    if expected_case_ids is not None:
        expected = list(expected_case_ids)
        _require(len(set(expected)) == len(expected), "expected case IDs are not unique")
        missing = sorted(set(expected) - set(by_case))
        extra = sorted(set(by_case) - set(expected))
        _require(
            not missing and not extra,
            f"outcome case IDs differ from manifest: missing={missing[:5]} extra={extra[:5]}",
        )
    return {
        "record_count": len(records),
        "unique_case_count": len(by_case),
        "status_counts": dict(sorted(status_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "per_case_sha256": dict(sorted(per_case_digests.items())),
    }


def seal_raw_records(
    raw_files: dict[str, Path | str],
    seal_path: Path | str,
    *,
    run_id: str,
    manifest_hash: str,
    expected_case_ids_by_file: dict[str, list[str]] | None = None,
    clock=utc_now,
) -> dict:
    """Write an immutable SHA-256 seal manifest over one or more raw JSONL files."""
    _require(isinstance(raw_files, dict) and raw_files, "raw_files must be a non-empty mapping")
    _require(isinstance(run_id, str) and run_id != "", "run_id must be a non-empty string")
    _require(
        isinstance(manifest_hash, str) and len(manifest_hash) == 64,
        "manifest_hash must be a 64-character SHA-256 digest",
    )
    seal_file = Path(seal_path)
    _require(not seal_file.exists(), f"seal manifest already exists: {seal_file}")
    if expected_case_ids_by_file is not None:
        _require(
            isinstance(expected_case_ids_by_file, dict)
            and set(expected_case_ids_by_file) == set(raw_files),
            "expected_case_ids_by_file must exactly cover raw_files",
        )
    resolved_paths = set()
    entries = {}
    for name in sorted(raw_files):
        _require(
            isinstance(name, str) and bool(_SAFE_NAME_RE.fullmatch(name)),
            f"raw file logical name is not safe: {name!r}",
        )
        path = Path(raw_files[name])
        _require(path.is_file(), f"raw evidence file is missing: {name}")
        resolved = path.resolve()
        _require(resolved not in resolved_paths, f"duplicate raw evidence file path for {name}")
        resolved_paths.add(resolved)
        raw = path.read_bytes()
        records = read_outcome_records(path)
        expected_ids = None
        if expected_case_ids_by_file is not None:
            expected_ids = expected_case_ids_by_file[name]
        summary = validate_outcome_records(
            records, manifest_hash=manifest_hash, expected_case_ids=expected_ids
        )
        entries[name] = {
            "sha256": sha256_bytes(raw),
            "size_bytes": len(raw),
            **summary,
        }
    payload = {
        "seal_version": 1,
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "sealed_at": clock(),
        "files": entries,
    }
    seal_file.parent.mkdir(parents=True, exist_ok=True)
    with open(seal_file, "xb") as handle:
        handle.write(canonical_json_bytes(payload) + b"\n")
        handle.flush()
    return {
        "seal_path": str(seal_file),
        "seal_sha256": sha256_file(seal_file),
        "payload": payload,
    }


def verify_seal(
    seal_path: Path | str,
    raw_files: dict[str, Path | str],
    *,
    expected_run_id: str | None = None,
    expected_manifest_hash: str | None = None,
) -> dict:
    """Verify the raw files still match the sealed SHA-256 manifest exactly."""
    seal_file = Path(seal_path)
    _require(seal_file.is_file(), "seal manifest is missing")
    try:
        payload = json.loads(seal_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise E1ValidationError(f"seal manifest is unreadable: {exc}") from exc
    _require(isinstance(payload, dict), "seal manifest is not an object")
    _require(payload.get("seal_version") == 1, "unsupported seal manifest version")
    run_id = payload.get("run_id")
    manifest_hash = payload.get("manifest_hash")
    _require(isinstance(run_id, str) and run_id != "", "seal manifest has no run_id")
    _require(
        isinstance(manifest_hash, str) and len(manifest_hash) == 64,
        "seal manifest has no valid manifest_hash",
    )
    if expected_run_id is not None:
        _require(run_id == expected_run_id, "seal run_id mismatch")
    if expected_manifest_hash is not None:
        _require(manifest_hash == expected_manifest_hash, "seal manifest_hash mismatch")
    entries = payload.get("files")
    _require(isinstance(entries, dict) and entries, "seal manifest has no files")
    _require(isinstance(raw_files, dict), "raw_files must be a mapping")
    _require(set(entries) == set(raw_files), "raw file set differs from seal manifest")
    verified = {}
    for name in sorted(entries):
        entry = entries[name]
        _require(isinstance(entry, dict), f"seal entry {name} malformed")
        path = Path(raw_files[name])
        _require(path.is_file(), f"sealed raw file is missing: {name}")
        raw = path.read_bytes()
        _require(sha256_bytes(raw) == entry.get("sha256"), f"raw file {name} SHA-256 changed since sealing")
        _require(len(raw) == entry.get("size_bytes"), f"raw file {name} size changed since sealing")
        records = read_outcome_records(path)
        expected_ids = entry.get("per_case_sha256")
        _require(isinstance(expected_ids, dict), f"seal entry {name} lacks per-case digests")
        summary = validate_outcome_records(
            records,
            manifest_hash=manifest_hash,
            expected_case_ids=list(expected_ids),
        )
        for key in ("record_count", "status_counts", "task_counts", "per_case_sha256"):
            _require(summary[key] == entry.get(key), f"raw file {name} {key} changed since sealing")
        verified[name] = {"sha256": entry["sha256"], "size_bytes": len(raw), **summary}
    return {
        "seal_path": str(seal_file),
        "seal_sha256": sha256_file(seal_file),
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "sealed_at": payload.get("sealed_at"),
        "files": verified,
    }


def _validate_bundle_relative_name(name: str) -> str:
    _require(isinstance(name, str) and name != "", "bundle artifact name must be non-empty")
    _require(not name.startswith("/") and "\\" not in name, f"bundle artifact name is unsafe: {name!r}")
    parts = name.split("/")
    for part in parts:
        _require(part not in ("", ".", ".."), f"bundle artifact name is unsafe: {name!r}")
        _require(bool(_SAFE_NAME_RE.fullmatch(part)), f"bundle artifact name is unsafe: {name!r}")
    _require(not _RESERVED_BUNDLE_RE.search(name), f"bundle must not include reserved artifact {name!r}")
    return name


def build_evidence_bundle(
    bundle_dir: Path | str,
    *,
    run_id: str,
    manifest_hash: str,
    seal_path: Path | str,
    raw_files: dict[str, Path | str],
    artifact_files: dict[str, Path | str] | None = None,
    json_artifacts: dict[str, object] | None = None,
    forbidden_source_paths=None,
    clock=utc_now,
) -> dict:
    """Create a recomputation bundle separate from packets, mapping and ratings."""
    _require(isinstance(run_id, str) and run_id != "", "run_id must be a non-empty string")
    _require(
        isinstance(manifest_hash, str) and len(manifest_hash) == 64,
        "manifest_hash must be a 64-character SHA-256 digest",
    )
    bundle_path = Path(bundle_dir)
    _require(not bundle_path.exists(), f"bundle directory already exists: {bundle_path}")
    _require(isinstance(raw_files, dict) and raw_files, "raw_files must be a non-empty mapping")
    artifact_files = dict(artifact_files or {})
    json_artifacts = dict(json_artifacts or {})
    seal_file = Path(seal_path)
    _require(seal_file.is_file(), "seal manifest is missing")
    forbidden = set()
    for item in forbidden_source_paths or []:
        forbidden.add(Path(item).resolve())
    for source in [seal_file, *artifact_files.values(), *raw_files.values()]:
        resolved = Path(source).resolve()
        _require(resolved not in forbidden, f"forbidden source path cannot enter bundle: {resolved.name}")
        parts = resolved.parts
        _require(
            not any(_RESERVED_BUNDLE_RE.search(part) for part in parts[-3:]),
            f"reserved packet/mapping/rating source cannot enter bundle: {resolved.name}",
        )
        if resolved.name.lower() in _FORBIDDEN_NAMES:
            raise E1ValidationError(f"forbidden sensitive file cannot enter bundle: {resolved.name}")
        if resolved.suffix.lower() in _WEIGHT_SUFFIXES:
            raise E1ValidationError(f"weight file cannot enter bundle: {resolved.name}")

    outputs: list[tuple[str, Path | bytes]] = []
    reserved_outputs = set()
    for rel, source in sorted(artifact_files.items()):
        _validate_bundle_relative_name(rel)
        _require(rel not in reserved_outputs, f"duplicate bundle artifact {rel}")
        reserved_outputs.add(rel)
        outputs.append((rel, Path(source)))
    for rel, value in sorted(json_artifacts.items()):
        _validate_bundle_relative_name(rel)
        _require(rel not in reserved_outputs, f"duplicate bundle artifact {rel}")
        reserved_outputs.add(rel)
        outputs.append((rel, canonical_json_bytes(value) + b"\n"))
    for rel in ("raw_seal.json", "bundle_manifest.json"):
        _require(rel not in reserved_outputs, f"bundle artifact collides with {rel}")
        reserved_outputs.add(rel)
    outputs.append(("raw_seal.json", seal_file))
    for name in sorted(raw_files):
        _require(isinstance(name, str) and bool(_SAFE_NAME_RE.fullmatch(name)), "unsafe raw file name")
        rel = f"raw/{name}"
        _validate_bundle_relative_name(rel)
        outputs.append((rel, Path(raw_files[name])))

    bundle_path.mkdir(parents=False, exist_ok=False)
    file_entries = {}
    for rel, source in outputs:
        target = bundle_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, bytes):
            data = source
        else:
            _require(source.is_file(), f"bundle source file is missing: {source.name}")
            data = source.read_bytes()
        target.write_bytes(data)
        file_entries[rel] = {"sha256": sha256_bytes(data), "size_bytes": len(data)}
    manifest = {
        "bundle_version": 1,
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "seal_sha256": sha256_file(seal_file),
        "created_at": clock(),
        "files": dict(sorted(file_entries.items())),
    }
    manifest_path = bundle_path / "bundle_manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest) + b"\n")
    return {
        "bundle_dir": str(bundle_path),
        "bundle_manifest_path": str(manifest_path),
        "bundle_manifest_sha256": sha256_file(manifest_path),
        "files": manifest["files"],
    }
