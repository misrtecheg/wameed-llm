"""Tokenizer file identity and offline round-trip auditing for E1."""

from __future__ import annotations

from collections import defaultdict
import statistics
from pathlib import Path

from .e1_common import (
    E1ValidationError,
    EXPECTED_CHAT_STOPS,
    EXPECTED_RAW_STOPS,
    EXPECTED_SPECIAL_IDS,
    EXPECTED_VOCAB_SIZE,
    TOKENIZER_CATEGORIES,
    TOKENIZER_FILE_HASHES,
    sha256_bytes,
)


def verify_tokenizer_files(project_root: Path | str, head_blob_reader=None) -> dict:
    """Verify reviewed tokenizer files byte-for-byte without modifying them.

    head_blob_reader(path) may be supplied by the adapter to read the tracked Git blob
    directly from the reviewed HEAD tree; its bytes must hash to the reviewed LF digest.
    On-disk bytes must hash to the verified Windows CRLF digest.  The two vocabulary
    files must be equal in memory after CRLF->LF comparison.  Nothing is rewritten.
    """
    root = Path(project_root)
    report = {"files": {}, "vocab_files_equal_in_memory": None, "caveat": None}
    vocab_bytes = {}
    for rel, expected in TOKENIZER_FILE_HASHES.items():
        path = root / rel
        if not path.is_file():
            raise E1ValidationError(f"required tokenizer file is missing: {rel}")
        disk = path.read_bytes()
        disk_hash = sha256_bytes(disk)
        if disk_hash != expected["crlf"]:
            raise E1ValidationError(
                f"on-disk tokenizer file {rel} SHA-256 {disk_hash} != verified CRLF {expected['crlf']}"
            )
        lf_bytes = disk.replace(b"\r\n", b"\n")
        lf_hash = sha256_bytes(lf_bytes)
        if lf_hash != expected["lf"]:
            raise E1ValidationError(
                f"LF-normalised tokenizer file {rel} SHA-256 {lf_hash} != reviewed LF {expected['lf']}"
            )
        head = None
        if head_blob_reader is not None:
            head_bytes = head_blob_reader(rel)
            if head_bytes is None:
                raise E1ValidationError(f"tracked HEAD blob is missing: {rel}")
            head_hash = sha256_bytes(head_bytes)
            if head_hash != expected["lf"] and sha256_bytes(head_bytes.replace(b"\r\n", b"\n")) != expected["lf"]:
                raise E1ValidationError(
                    f"tracked HEAD tokenizer file {rel} does not match reviewed bytes"
                )
            head = {"sha256": head_hash, "matches_reviewed_lf": True}
        if rel.endswith("tokenizer.json"):
            vocab_bytes[rel] = lf_bytes
        report["files"][rel] = {
            "on_disk_sha256": disk_hash,
            "lf_sha256": lf_hash,
            "expected_crlf_sha256": expected["crlf"],
            "expected_lf_sha256": expected["lf"],
            "tracked_head": head,
        }
    a = vocab_bytes.get("model/tokenizer.json")
    b = vocab_bytes.get("dataset/wameed_tokenizer.json")
    if a is None or b is None:
        raise E1ValidationError("both vocabulary tokenizer files are required")
    report["vocab_files_equal_in_memory"] = a == b
    if a != b:
        raise E1ValidationError("model and dataset vocabulary files differ after line-ending comparison")
    return report


def _tokenizer_input_ids(tokenizer, text: str):
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
    elif isinstance(encoded, dict):
        ids = encoded.get("input_ids")
    else:
        ids = encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise E1ValidationError("tokenizer returned unexpected batch shape")
        ids = ids[0]
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise E1ValidationError("tokenizer returned non-integer input IDs")
    return ids


def validate_loaded_tokenizer(tokenizer, special=None) -> dict:
    """Assert the loaded tokenizer exposes the frozen vocabulary and special IDs."""
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        raise E1ValidationError("tokenizer has no callable get_vocab()")
    vocab_raw = get_vocab()
    if not isinstance(vocab_raw, dict) or len(vocab_raw) != EXPECTED_VOCAB_SIZE:
        raise E1ValidationError(
            f"effective vocabulary entries {len(vocab_raw) if isinstance(vocab_raw, dict) else 'invalid'} "
            f"!= {EXPECTED_VOCAB_SIZE}"
        )
    vocab = {}
    for token, token_id in vocab_raw.items():
        if not isinstance(token, str) or not isinstance(token_id, int) or isinstance(token_id, bool):
            raise E1ValidationError("vocabulary mapping contains a non-string token or non-integer id")
        if not (0 <= token_id < EXPECTED_VOCAB_SIZE):
            raise E1ValidationError(f"vocabulary id {token_id} outside valid range")
        vocab[token] = token_id
    if set(vocab.values()) != set(range(EXPECTED_VOCAB_SIZE)):
        raise E1ValidationError("vocabulary ids are not a full permutation of 0..8191")
    if len(tokenizer) != EXPECTED_VOCAB_SIZE:
        raise E1ValidationError(f"len(tokenizer) {len(tokenizer)} != {EXPECTED_VOCAB_SIZE}")

    # Verify the effective mapping in both directions for every id.
    for token, token_id in vocab.items():
        if tokenizer.convert_ids_to_tokens(token_id) != token:
            raise E1ValidationError(f"effective vocabulary/id mapping mismatch at id {token_id}")

    expected_tokens = {
        "<|endoftext|>": EXPECTED_SPECIAL_IDS["document_eos"],
        "<|im_start|>": EXPECTED_SPECIAL_IDS["bos"],
        "<|im_end|>": EXPECTED_SPECIAL_IDS["assistant_end"],
    }
    for token, expected_id in expected_tokens.items():
        if vocab.get(token) != expected_id:
            raise E1ValidationError(f"special token {token!r} has id {vocab.get(token)!r}, expected {expected_id}")
        if tokenizer.convert_tokens_to_ids(token) != expected_id:
            raise E1ValidationError(f"convert_tokens_to_ids disagrees for {token!r}")

    attr_checks = {
        "bos_token_id": EXPECTED_SPECIAL_IDS["bos"],
        "eos_token_id": EXPECTED_SPECIAL_IDS["document_eos"],
        "pad_token_id": EXPECTED_SPECIAL_IDS["padding"],
        "unk_token_id": EXPECTED_SPECIAL_IDS["unknown"],
    }
    for attr, expected_id in attr_checks.items():
        if getattr(tokenizer, attr) != expected_id:
            raise E1ValidationError(f"tokenizer.{attr}={getattr(tokenizer, attr)!r}, expected {expected_id}")
    string_checks = {
        "bos_token": "<|im_start|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
    }
    for attr, expected in string_checks.items():
        if getattr(tokenizer, attr) != expected:
            raise E1ValidationError(f"tokenizer.{attr}={getattr(tokenizer, attr)!r}, expected {expected!r}")

    # Check special tokens separately through the encoding API.
    for token, expected_id in expected_tokens.items():
        ids = _tokenizer_input_ids(tokenizer, token)
        if ids != [expected_id]:
            raise E1ValidationError(f"special token {token!r} encodes to {ids!r}, expected [{expected_id}]")

    if special is not None:
        doc_end = special.get("doc_end", special.get("document_eos"))
        turn_end = special.get("turn_end", special.get("assistant_end"))
        pad = special.get("pad", special.get("padding"))
        bos = special.get("bos")
        unk = special.get("unk", special.get("unknown"))
        checks = {
            "doc_end": (doc_end, EXPECTED_SPECIAL_IDS["document_eos"]),
            "turn_end": (turn_end, EXPECTED_SPECIAL_IDS["assistant_end"]),
            "pad": (pad, EXPECTED_SPECIAL_IDS["padding"]),
            "bos": (bos, EXPECTED_SPECIAL_IDS["bos"]),
            "unk": (unk, EXPECTED_SPECIAL_IDS["unknown"]),
        }
        for name, (actual, expected) in checks.items():
            if actual != expected:
                raise E1ValidationError(f"resolved special id {name}={actual!r}, expected {expected!r}")
        if special.get("raw_stop") != EXPECTED_RAW_STOPS:
            raise E1ValidationError(f"raw_stop_ids={special.get('raw_stop')!r}, expected {EXPECTED_RAW_STOPS}")
        if special.get("chat_stop") != EXPECTED_CHAT_STOPS:
            raise E1ValidationError(f"chat_stop_ids={special.get('chat_stop')!r}, expected {EXPECTED_CHAT_STOPS}")

    return {
        "vocab_size": EXPECTED_VOCAB_SIZE,
        "full_mapping_ids": [0, EXPECTED_VOCAB_SIZE - 1],
        "bos_id": EXPECTED_SPECIAL_IDS["bos"],
        "document_eos_id": EXPECTED_SPECIAL_IDS["document_eos"],
        "padding_id": EXPECTED_SPECIAL_IDS["padding"],
        "assistant_end_id": EXPECTED_SPECIAL_IDS["assistant_end"],
        "raw_stops": EXPECTED_RAW_STOPS,
        "chat_stops": EXPECTED_CHAT_STOPS,
        "special_tokens_checked_separately": sorted(expected_tokens),
    }


def identity_fingerprint(tokenizer, identity_fn) -> str:
    """Fingerprint the loaded backend through the supplied runtime identity function."""
    try:
        digest = identity_fn(tokenizer)
    except Exception as exc:
        raise E1ValidationError(f"tokenizer identity fingerprint failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(digest, str) or len(digest) != 64:
        raise E1ValidationError("tokenizer identity fingerprint is not a 64-character digest")
    return digest


def select_stage_records(records: list[dict], phase: str) -> list[dict]:
    """Return tokenizer records for quick or extended stage without pooling stages."""
    if phase not in ("quick", "extended"):
        raise E1ValidationError(f"unknown tokenizer audit phase: {phase!r}")
    selected = [r for r in records if r.get("task") == "tokenizer" and r.get("phase") == phase]
    if phase == "quick":
        expected = 24
    else:
        expected = 120
    if len(selected) != expected:
        raise E1ValidationError(f"tokenizer {phase} stage has {len(selected)} records, expected {expected}")
    counts = defaultdict(int)
    for row in selected:
        counts[row.get("category")] += 1
    if set(counts) != set(TOKENIZER_CATEGORIES):
        raise E1ValidationError(f"unexpected tokenizer {phase} categories: {sorted(counts)}")
    expected_per_category = 4 if phase == "quick" else 20
    for cat in TOKENIZER_CATEGORIES:
        if counts[cat] != expected_per_category:
            raise E1ValidationError(
                f"tokenizer {phase} category {cat!r} has {counts[cat]} records, expected {expected_per_category}"
            )
    return selected


def audit_tokenizer_stage(records: list[dict], tokenizer, phase: str) -> dict:
    """Run one tokenizer round-trip stage and return private evidence.

    Any exact-string mismatch, invalid id or missing text is a safety failure and raises;
    high token ratios alone are recorded as observations and do not stop the run.
    """
    stage_rows = select_stage_records(records, phase)
    vocab_size = len(tokenizer)
    evidence_rows = []
    mismatches = []
    invalid_ids = []
    for row in stage_rows:
        case_id = row.get("id")
        category = row.get("category")
        text = row.get("text")
        if not isinstance(case_id, str) or not case_id:
            raise E1ValidationError("tokenizer record has no valid id")
        if not isinstance(text, str):
            raise E1ValidationError(f"tokenizer record {case_id} text is not a string")
        if text == "":
            raise E1ValidationError(f"tokenizer record {case_id} has empty text")
        ids = _tokenizer_input_ids(tokenizer, text)
        if not ids or any(not (0 <= i < vocab_size) for i in ids):
            invalid_ids.append({"case_id": case_id, "ids": ids})
            raise E1ValidationError(f"tokenizer produced invalid IDs in {phase} stage: {invalid_ids[0]}")
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        codepoints = len(text)
        match = decoded == text
        if not match:
            mismatches.append({"case_id": case_id})
        tokens_per_100 = (len(ids) / codepoints * 100.0) if codepoints else None
        evidence_rows.append(
            {
                "case_id": case_id,
                "category": category,
                "input_text": text,
                "input_ids": ids,
                "decoded_text": decoded,
                "original_codepoint_count": codepoints,
                "token_count": len(ids),
                "tokens_per_100_codepoints": tokens_per_100,
                "round_trip_exact": match,
            }
        )
    if mismatches:
        raise E1ValidationError(
            f"tokenizer {phase} round-trip lost text in {len(mismatches)} records: "
            f"{[m['case_id'] for m in mismatches[:5]]}"
        )
    summary = {
        "phase": phase,
        "row_count": len(evidence_rows),
        "round_trips_exact": sum(1 for r in evidence_rows if r["round_trip_exact"]),
        "mismatches": mismatches,
        "invalid_ids": invalid_ids,
        "records": evidence_rows,
    }
    if phase == "extended":
        category_summary = {}
        for cat in TOKENIZER_CATEGORIES:
            rows = [r for r in evidence_rows if r["category"] == cat]
            ratios = [r["tokens_per_100_codepoints"] for r in rows]
            max_row = max(rows, key=lambda r: r["tokens_per_100_codepoints"])
            category_summary[cat] = {
                "records": len(rows),
                "round_trips_exact": sum(1 for r in rows if r["round_trip_exact"]),
                "total": len(rows),
                "median_tokens_per_100_codepoints": statistics.median(ratios),
                "max_tokens_per_100_codepoints": max_row["tokens_per_100_codepoints"],
                "max_case_id": max_row["case_id"],
                "max_example_input": max_row["input_text"],
                "max_example_ids": max_row["input_ids"],
            }
        summary["by_category"] = category_summary
    else:
        category_summary = {}
        for cat in TOKENIZER_CATEGORIES:
            rows = [r for r in evidence_rows if r["category"] == cat]
            category_summary[cat] = {
                "records": len(rows),
                "round_trips_exact": sum(1 for r in rows if r["round_trip_exact"]),
                "total": len(rows),
            }
        summary["by_category"] = category_summary
    return summary
