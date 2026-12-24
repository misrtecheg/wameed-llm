"""Blind coherence rating packets, sealed rating returns and score reconciliation.

Two independent raters (Ali and the reviewing agent) each receive a separate Arabic
Markdown sheet with its own shuffled order and neutral case IDs.  The mapping from
neutral IDs to frozen case IDs stays in a separate private file and never enters a
packet.  Reconciliation joins ratings through that mapping only; there is no third
judge, averaging, tie-breaking or substitution.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from .e1_common import (
    E1ValidationError,
    canonical_json_bytes,
    safe_ratio,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from .e1_runtime import utc_now

RATER_LABELS = ("ali", "reviewing_agent")
RATER_LABELS_AR = {
    "ali": "علي",
    "reviewing_agent": "المراجع المستقل",
}
RUBRIC_AR = (
    "- 2: تبقى الفكرة واضحة ومتماسكة طوال الإكمال.\n"
    "- 1: البداية مفهومة ثم ينكسر الرابط.\n"
    "- 0: لا يوجد رابط مفهوم، أو الإكمال فارغ مباشرة.\n"
)
GRADE_FIELD_LABEL = "- الدرجة (0 أو 1 أو 2):"
REASON_FIELD_LABEL = "- سبب قصير:"
_SECTION_RE = re.compile(r"^## الحالة (.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,})")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require(condition: bool, message: str):
    if not condition:
        raise E1ValidationError(message)


def _literal_fence(text: str) -> str:
    longest = 0
    current = 0
    for char in text:
        if char == "`":
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return "`" * max(3, longest + 1)


def _render_literal(text: str) -> str:
    fence = _literal_fence(text)
    return f"{fence}text\n{text}\n{fence}"


def _order_key(rater: str, case_id: str) -> str:
    return sha256_text(f"E1-rating-v1|{rater}|{case_id}")


def _render_packet(entries: list[dict], rater: str) -> str:
    rater_ar = RATER_LABELS_AR.get(rater, rater)
    lines = [
        "# ورقة تقييم تماسك الإكمالات",
        "",
        f"المقيّم: {rater_ar}",
        "",
        "هذه ورقة تقييم مستقلة. لا تشاركها مع المقيّم الآخر قبل أن يُسلّم كل منكما ورقته.",
        "",
        "## تعليمات التقييم",
        "- لكل حالة، اقرأ النص الأصلي ثم الإكمال.",
        "- قيّم مدى تماسك الفكرة في الإكمال:",
        RUBRIC_AR.rstrip("\n"),
        "- لا تخصم فقط لأن الإكمال بلغ حد الطول.",
        "- قيّم التماسك بشكل منفصل عن القواعد والصحة الواقعية.",
        "- ضع الدرجة (0 أو 1 أو 2) وسببًا قصيرًا في الحقلين المخصصين. لا توجد درجة محددة مسبقًا.",
        "",
    ]
    for entry in entries:
        lines.extend(
            [
                f"## الحالة {entry['neutral_id']}",
                "",
                "### النص الأصلي (نص حرفي)",
                _render_literal(entry["prompt"]),
                "",
                "### الإكمال (نص حرفي)",
                _render_literal(entry["display_text"]),
                "",
                GRADE_FIELD_LABEL,
                "",
                REASON_FIELD_LABEL,
                "",
            ]
        )
    return "\n".join(lines).rstrip("\n") + "\n"


def build_rating_packets(
    completion_cases: list[dict],
    raw_records: list[dict],
    *,
    run_id: str,
    manifest_hash: str,
    raters=RATER_LABELS,
    clock=utc_now,
) -> dict:
    """Create separate blind packets plus a separate private mapping payload."""
    _require(isinstance(run_id, str) and run_id != "", "run_id must be a non-empty string")
    _require(
        isinstance(manifest_hash, str) and len(manifest_hash) == 64,
        "manifest_hash must be a 64-character SHA-256 digest",
    )
    rater_list = list(raters)
    _require(len(rater_list) == 2 and len(set(rater_list)) == 2, "exactly two distinct raters are required")
    _require(all(isinstance(r, str) and r != "" for r in rater_list), "rater labels must be non-empty strings")
    by_case = {}
    for record in raw_records:
        _require(isinstance(record, dict) and isinstance(record.get("case_id"), str), "raw record malformed")
        _require(record["case_id"] not in by_case, f"duplicate raw record for case {record['case_id']}")
        by_case[record["case_id"]] = record

    eligible = []
    outside = {"excluded": [], "technical_error": [], "missing": []}
    seen_cases = set()
    for case in completion_cases:
        _require(isinstance(case, dict) and case.get("task") == "completion", "packet cases must be completion cases")
        case_id = case.get("case_id")
        _require(isinstance(case_id, str) and case_id != "", "completion case lacks case_id")
        _require(case_id not in seen_cases, f"duplicate completion case {case_id}")
        seen_cases.add(case_id)
        prompt = case.get("prompt")
        _require(isinstance(prompt, str) and prompt != "", f"completion case {case_id} lacks prompt")
        record = by_case.get(case_id)
        if record is None:
            outside["missing"].append({"case_id": case_id, "reason": "no_outcome_record"})
            continue
        status = record.get("status")
        if status == "completed":
            display_text = record.get("display_text")
            _require(isinstance(display_text, str), f"completed case {case_id} lacks display_text")
            eligible.append({"case_id": case_id, "prompt": prompt, "display_text": display_text})
        elif status == "excluded":
            outside["excluded"].append(
                {"case_id": case_id, "reason": record.get("exclusion_reason")}
            )
        elif status == "technical_error":
            outside["technical_error"].append(
                {"case_id": case_id, "reason": record.get("error_type")}
            )
        else:
            raise E1ValidationError(f"case {case_id} has unknown status {status!r}")

    eligible_ids = [entry["case_id"] for entry in eligible]
    packets = {}
    raters_mapping = {}
    previous_order = None
    for rater in rater_list:
        ordered = sorted(eligible, key=lambda entry: (_order_key(rater, entry["case_id"]), entry["case_id"]))
        if (
            previous_order is not None
            and len(ordered) > 1
            and [entry["case_id"] for entry in ordered] == previous_order
        ):
            ordered[0], ordered[1] = ordered[1], ordered[0]
        previous_order = [entry["case_id"] for entry in ordered]
        neutral_entries = []
        neutral_to_case = {}
        case_to_neutral = {}
        for index, entry in enumerate(ordered):
            neutral_id = f"B-{index + 1:03d}"
            neutral_entries.append(
                {
                    "neutral_id": neutral_id,
                    "prompt": entry["prompt"],
                    "display_text": entry["display_text"],
                }
            )
            neutral_to_case[neutral_id] = entry["case_id"]
            case_to_neutral[entry["case_id"]] = neutral_id
        content = _render_packet(neutral_entries, rater)
        filename = f"rating_{rater}.md"
        packets[rater] = {
            "filename": filename,
            "content": content,
            "sha256": sha256_text(content),
        }
        raters_mapping[rater] = {
            "packet_filename": filename,
            "packet_sha256": sha256_text(content),
            "neutral_ids": [entry["neutral_id"] for entry in neutral_entries],
            "neutral_to_case": neutral_to_case,
            "case_to_neutral": case_to_neutral,
        }

    mapping = {
        "mapping_version": 1,
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "created_at": clock(),
        "eligible_case_ids": eligible_ids,
        "eligible_count": len(eligible_ids),
        "raters": raters_mapping,
        "outside_packet": outside,
        "policy": {
            "raters": rater_list,
            "third_judge": False,
            "averages_or_tie_breaks": False,
            "join_key": "mapping neutral_to_case/case_to_neutral; neutral IDs are rater-local",
        },
    }
    return {
        "packets": packets,
        "mapping": mapping,
        "eligible_case_ids": eligible_ids,
    }


def _read_packet_bytes(value) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    path = Path(value)
    _require(path.is_file(), f"packet file is missing: {path}")
    return path.read_bytes()


def parse_filled_rating_sheet(text: str, neutral_ids: list[str]) -> dict:
    """Parse a completed Arabic sheet into ratings keyed by neutral ID.

    Lines inside inert literal fenced blocks are ignored.  A blank grade stays
    missing; any non-blank value must be exactly 0, 1 or 2.
    """
    _require(isinstance(text, str), "sheet content must be a string")
    expected = list(neutral_ids)
    _require(len(expected) == len(set(expected)), "neutral_ids must be unique")
    expected_set = set(expected)
    ratings = {}
    current_neutral = None
    current_fields = None
    in_fence = False
    fence = ""
    for line in text.splitlines():
        if in_fence:
            if line.strip() == fence:
                in_fence = False
                fence = ""
            continue
        match = _FENCE_RE.match(line)
        if match:
            in_fence = True
            fence = match.group(1)
            continue
        section = _SECTION_RE.match(line)
        if section:
            neutral = section.group(1).strip()
            _require(neutral in expected_set, f"unknown neutral case ID in sheet: {neutral!r}")
            _require(neutral not in ratings, f"duplicate neutral case section: {neutral}")
            current_neutral = neutral
            current_fields = {"grade": None, "reason": ""}
            ratings[neutral] = current_fields
            continue
        if current_neutral is None:
            continue
        if line.startswith(GRADE_FIELD_LABEL):
            value = line[len(GRADE_FIELD_LABEL):].strip()
            if value == "":
                current_fields["grade"] = None
            elif value in ("0", "1", "2"):
                current_fields["grade"] = int(value)
            else:
                raise E1ValidationError(f"invalid grade {value!r} for neutral case {current_neutral}")
        elif line.startswith(REASON_FIELD_LABEL):
            current_fields["reason"] = line[len(REASON_FIELD_LABEL):].strip()
    missing_sections = [neutral for neutral in expected if neutral not in ratings]
    _require(not missing_sections, f"filled sheet is missing case sections: {missing_sections[:5]}")
    return ratings


def verify_rating_packets(mapping: dict, packet_files: dict) -> dict:
    """Verify packet hashes and section structure against the private mapping."""
    _require(isinstance(mapping, dict) and mapping.get("mapping_version") == 1, "unsupported mapping payload")
    _require(mapping.get("manifest_hash") is not None, "mapping lacks manifest_hash")
    raters = mapping.get("raters")
    _require(isinstance(raters, dict) and len(raters) == 2, "mapping must cover exactly two raters")
    _require(isinstance(packet_files, dict) and set(packet_files) == set(raters), "packet file set disagrees with mapping")
    verified = {}
    for rater in sorted(raters):
        entry = raters[rater]
        _require(isinstance(entry, dict), f"mapping entry for {rater} malformed")
        neutral_ids = entry.get("neutral_ids")
        neutral_to_case = entry.get("neutral_to_case")
        case_to_neutral = entry.get("case_to_neutral")
        _require(isinstance(neutral_ids, list) and len(neutral_ids) == len(set(neutral_ids)), f"{rater} neutral IDs invalid")
        _require(isinstance(neutral_to_case, dict) and isinstance(case_to_neutral, dict), f"{rater} mapping invalid")
        _require(set(neutral_ids) == set(neutral_to_case), f"{rater} neutral ID set mismatch")
        _require(
            all(neutral_to_case[neutral] == case for case, neutral in case_to_neutral.items()),
            f"{rater} case/neutral mapping is not a bijection",
        )
        _require(set(case_to_neutral) == set(neutral_to_case.values()), f"{rater} case mapping is not a bijection")
        expected_sha = entry.get("packet_sha256")
        _require(isinstance(expected_sha, str) and _SHA256_RE.fullmatch(expected_sha), f"{rater} packet hash invalid")
        raw = _read_packet_bytes(packet_files[rater])
        actual_sha = sha256_bytes(raw)
        _require(actual_sha == expected_sha, f"{rater} packet SHA-256 changed")
        try:
            content = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise E1ValidationError(f"{rater} packet is not valid UTF-8: {exc}") from exc
        sections = []
        in_fence = False
        fence = ""
        for line in content.splitlines():
            if in_fence:
                if line.strip() == fence:
                    in_fence = False
                    fence = ""
                continue
            match = _FENCE_RE.match(line)
            if match:
                in_fence = True
                fence = match.group(1)
                continue
            section = _SECTION_RE.match(line)
            if section:
                sections.append(section.group(1).strip())
        _require(sections == list(neutral_ids), f"{rater} packet section order disagrees with mapping")
        verified[rater] = {
            "filename": entry.get("packet_filename"),
            "sha256": actual_sha,
            "size_bytes": len(raw),
            "neutral_count": len(neutral_ids),
        }
    return {"packets": verified, "eligible_count": mapping.get("eligible_count")}


def _validate_ratings_payload(ratings) -> dict:
    _require(isinstance(ratings, dict), "ratings must be a mapping keyed by neutral ID")
    cleaned = {}
    for neutral_id, item in ratings.items():
        _require(isinstance(neutral_id, str) and neutral_id != "", "rating neutral ID must be a non-empty string")
        _require(isinstance(item, dict), f"rating for {neutral_id} must be an object")
        grade = item.get("grade")
        if grade is not None:
            _require(
                isinstance(grade, int) and not isinstance(grade, bool) and grade in (0, 1, 2),
                f"rating grade for {neutral_id} must be 0, 1, 2 or null",
            )
        reason = item.get("reason", "")
        _require(isinstance(reason, str), f"rating reason for {neutral_id} must be a string")
        cleaned[neutral_id] = {"grade": grade, "reason": reason}
    return cleaned


def seal_rating_return(
    rater: str,
    packet_sha256: str,
    ratings: dict,
    *,
    return_path: Path | str,
    seal_path: Path | str,
    run_id: str,
    manifest_hash: str,
    clock=utc_now,
) -> dict:
    """Write one immutable rating return and its SHA-256 seal file."""
    _require(isinstance(rater, str) and rater != "", "rater must be a non-empty string")
    _require(
        isinstance(packet_sha256, str) and bool(_SHA256_RE.fullmatch(packet_sha256)),
        "packet_sha256 must be a 64-character lowercase SHA-256 digest",
    )
    _require(isinstance(run_id, str) and run_id != "", "run_id must be a non-empty string")
    _require(
        isinstance(manifest_hash, str) and bool(_SHA256_RE.fullmatch(manifest_hash)),
        "manifest_hash must be a 64-character lowercase SHA-256 digest",
    )
    cleaned = _validate_ratings_payload(ratings)
    return_file = Path(return_path)
    seal_file = Path(seal_path)
    _require(not return_file.exists(), f"rating return already exists: {return_file}")
    _require(not seal_file.exists(), f"rating return seal already exists: {seal_file}")
    payload = {
        "return_version": 1,
        "rater": rater,
        "packet_sha256": packet_sha256,
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "sealed_at": clock(),
        "ratings": dict(sorted(cleaned.items())),
    }
    data = canonical_json_bytes(payload) + b"\n"
    return_file.parent.mkdir(parents=True, exist_ok=True)
    with open(return_file, "xb") as handle:
        handle.write(data)
        handle.flush()
    sha = sha256_bytes(data)
    seal_payload = {
        "return_seal_version": 1,
        "rater": rater,
        "packet_sha256": packet_sha256,
        "return_sha256": sha,
        "return_file": return_file.name,
        "sealed_at": clock(),
    }
    seal_file.parent.mkdir(parents=True, exist_ok=True)
    with open(seal_file, "xb") as handle:
        handle.write(canonical_json_bytes(seal_payload) + b"\n")
        handle.flush()
    return {
        "return_path": str(return_file),
        "seal_path": str(seal_file),
        "return_sha256": sha,
        "seal_sha256": sha256_file(seal_file),
        "payload": payload,
    }


def verify_sealed_rating_return(
    return_path: Path | str,
    seal_path: Path | str,
    *,
    expected_rater: str,
    expected_packet_sha256: str,
) -> dict:
    """Verify an immutable rating return against its seal, rater and packet hash."""
    return_file = Path(return_path)
    seal_file = Path(seal_path)
    _require(return_file.is_file(), "rating return file is missing")
    _require(seal_file.is_file(), "rating return seal is missing")
    try:
        seal = json.loads(seal_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise E1ValidationError(f"rating return seal is unreadable: {exc}") from exc
    _require(isinstance(seal, dict) and seal.get("return_seal_version") == 1, "unsupported rating return seal")
    _require(seal.get("rater") == expected_rater, "rating return seal rater mismatch")
    _require(seal.get("packet_sha256") == expected_packet_sha256, "rating return seal packet hash mismatch")
    raw = return_file.read_bytes()
    actual_sha = sha256_bytes(raw)
    _require(actual_sha == seal.get("return_sha256"), "rating return SHA-256 changed since sealing")
    try:
        payload = json.loads(raw.decode("utf-8", errors="strict"))
    except UnicodeDecodeError as exc:
        raise E1ValidationError(f"rating return is not valid UTF-8: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise E1ValidationError(f"rating return JSON is malformed: {exc}") from exc
    _require(isinstance(payload, dict) and payload.get("return_version") == 1, "unsupported rating return payload")
    _require(payload.get("rater") == expected_rater, "rating return rater mismatch")
    _require(payload.get("packet_sha256") == expected_packet_sha256, "rating return packet hash mismatch")
    payload["ratings"] = _validate_ratings_payload(payload.get("ratings"))
    return payload


def reconcile_sealed_returns(
    completion_cases: list[dict],
    raw_records: list[dict],
    *,
    mapping: dict,
    packets: dict,
    returns: dict,
    manifest_hash: str | None = None,
    clock=utc_now,
) -> dict:
    """Reconcile two verified sealed rating returns through the private mapping.

    Agreement yields the common score; disagreement stays unresolved; a missing rating
    stays missing.  No third judge, averaging, tie-break or substitution is applied.
    """
    _require(isinstance(mapping, dict) and mapping.get("mapping_version") == 1, "unsupported mapping payload")
    _require(manifest_hash is None or mapping.get("manifest_hash") == manifest_hash, "mapping manifest_hash mismatch")
    verification = verify_rating_packets(mapping, packets)
    raters = sorted(mapping["raters"])
    _require(isinstance(returns, dict) and set(returns) == set(raters), "returns must cover exactly the two raters")
    payloads = {}
    for rater in raters:
        paths = returns[rater]
        if isinstance(paths, dict):
            return_path = paths.get("return_path")
            seal_path = paths.get("seal_path")
        elif isinstance(paths, (tuple, list)) and len(paths) == 2:
            return_path, seal_path = paths
        else:
            raise E1ValidationError(f"returns entry for {rater} must carry return_path and seal_path")
        _require(return_path is not None and seal_path is not None, f"returns entry for {rater} is incomplete")
        payload = verify_sealed_rating_return(
            return_path,
            seal_path,
            expected_rater=rater,
            expected_packet_sha256=mapping["raters"][rater]["packet_sha256"],
        )
        if "run_id" in payload:
            _require(payload["run_id"] == mapping.get("run_id"), f"{rater} return run_id mismatch")
        if "manifest_hash" in payload:
            _require(payload["manifest_hash"] == mapping.get("manifest_hash"), f"{rater} return manifest_hash mismatch")
        allowed_neutral = set(mapping["raters"][rater]["neutral_to_case"])
        unknown = sorted(set(payload["ratings"]) - allowed_neutral)
        _require(not unknown, f"{rater} return contains neutral IDs outside its packet: {unknown[:5]}")
        payloads[rater] = payload

    completed_case_ids = set()
    technical_errors = []
    excluded = []
    for record in raw_records:
        if record.get("task") != "completion":
            continue
        status = record.get("status")
        if status == "completed":
            completed_case_ids.add(record["case_id"])
        elif status == "technical_error":
            technical_errors.append({"case_id": record["case_id"], "error_type": record.get("error_type")})
        elif status == "excluded":
            excluded.append({"case_id": record["case_id"], "reason": record.get("exclusion_reason")})
    eligible_ids = list(mapping["eligible_case_ids"])
    _require(len(eligible_ids) == len(set(eligible_ids)), "mapping eligible case IDs are not unique")
    _require(set(eligible_ids) == completed_case_ids, "mapping eligible cases disagree with completed raw records")
    case_ids = {case.get("case_id") for case in completion_cases}
    _require(set(eligible_ids) <= case_ids, "mapping eligible cases disagree with frozen completion cases")

    resolved_counts = Counter()
    rows = []
    missing_by_rater = Counter()
    disagreements = 0
    matches = 0
    both_graded = 0
    missing_cases = 0
    for case_id in eligible_ids:
        row = {"case_id": case_id, "grades": {}, "reasons": {}, "status": None, "resolved_score": None}
        present = {}
        for rater in raters:
            neutral = mapping["raters"][rater]["case_to_neutral"][case_id]
            rating = payloads[rater]["ratings"].get(neutral)
            grade = rating["grade"] if rating is not None else None
            reason = rating["reason"] if rating is not None else None
            row["grades"][rater] = grade
            row["reasons"][rater] = reason
            if grade is None:
                missing_by_rater[rater] += 1
            else:
                present[rater] = grade
        if len(present) < len(raters):
            row["status"] = "missing"
            missing_cases += 1
        else:
            both_graded += 1
            values = list(present.values())
            if len(set(values)) == 1:
                matches += 1
                row["status"] = "resolved"
                row["resolved_score"] = values[0]
                resolved_counts[values[0]] += 1
            else:
                disagreements += 1
                row["status"] = "unresolved_disagreement"
        rows.append(row)

    total_resolved = sum(resolved_counts.values())
    agreement_rate = safe_ratio(matches, both_graded)
    coverage_rate = safe_ratio(total_resolved, len(eligible_ids))
    return {
        "reconciliation_version": 1,
        "run_id": mapping.get("run_id"),
        "manifest_hash": mapping.get("manifest_hash"),
        "reconciled_at": clock(),
        "raters": raters,
        "packet_verification": verification["packets"],
        "eligible_continuations": len(eligible_ids),
        "both_graded": both_graded,
        "resolved_scores": {
            "0": resolved_counts[0],
            "1": resolved_counts[1],
            "2": resolved_counts[2],
            "total": total_resolved,
        },
        "unresolved_disagreements": disagreements,
        "missing_ratings": missing_cases,
        "missing_by_rater": {rater: missing_by_rater[rater] for rater in raters},
        "agreement": {
            "matches": matches,
            "denominator_cases_both_graded": both_graded,
            "rate": agreement_rate,
            "unavailable": agreement_rate is None,
        },
        "resolution_coverage": {
            "resolved": total_resolved,
            "denominator_all_eligible_continuations": len(eligible_ids),
            "rate": coverage_rate,
            "unavailable": coverage_rate is None,
        },
        "technical_errors": {
            "count": len(technical_errors),
            "case_ids": [item["case_id"] for item in technical_errors],
            "note": "technical failures stay outside linguistic grading",
        },
        "excluded_non_eligible": {
            "count": len(excluded),
            "case_ids": [item["case_id"] for item in excluded],
        },
        "cases": rows,
        "policy": {
            "agreement": "both raters graded and scores match -> common score",
            "disagreement": "both raters graded and differ -> unresolved; no third judge",
            "missing": "one or both raters missing -> remains missing; no substitution",
            "averages_or_tie_breaks": False,
        },
    }
