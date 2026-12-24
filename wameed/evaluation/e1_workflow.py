"""Official E1 freeze, measurement, sealing, packet and bundle orchestration.

The package keeps all private evidence in the caller's git-ignored private run
directory.  No private paths, digests, case text or outputs are embedded in tracked
code; the thin script adapter supplies the runtime callables and private settings.
"""

from __future__ import annotations

from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import zipfile

from .e1_common import (
    E1ValidationError,
    EXPECTED_VOCAB_SIZE,
    TOKENIZER_CAVEAT,
    canonical_json_bytes,
    read_jsonl_bytes,
    read_jsonl_path,
    sha256_bytes,
    sha256_file,
)
from .e1_inputs import (
    build_diagnostic_cases,
    build_historical_cases,
    diagnostic_first_name_baseline,
    historical_text_only_baseline,
    validate_diagnostic_records,
    validate_historical_records,
)
from .e1_metrics import compute_mechanical_summaries
from .e1_packets import (
    RATER_LABELS,
    build_rating_packets,
    reconcile_sealed_returns,
    verify_rating_packets,
)
from .e1_runtime import (
    E1_MAX_NEW_TOKENS,
    E1_MAX_POSITION_EMBEDDINGS,
    E1_PROMPT_TOKEN_LIMIT,
    E1_SEED,
    E1_TIE_TOLERANCE_NATS,
    E1RuntimeTechnicalError,
    GENERATION_SETTINGS,
    EvidenceStore,
    ProgressLog,
    build_raw_prompt,
    generate_raw_continuation,
    require_e1_special,
    utc_now,
    verify_loaded_runtime,
    verify_weight_file,
)
from .e1_scoring import (
    E1_VALIDATION_STRIDE,
    E1_VALIDATION_WINDOW_SIZE,
    score_choice_row,
    score_validation_document,
)
from .e1_sealing import (
    build_evidence_bundle,
    read_outcome_records,
    seal_raw_records,
    verify_seal,
)
from .e1_selection import (
    OverlapIndex,
    build_validation_overlap_index,
    diagnostic_text_units,
    reconcile_validation_sources,
    screen_diagnostic_overlap,
    select_validation_documents,
)
from .e1_tokenizer import verify_tokenizer_files

_SHA256_RE_LEN = 64


def _require(condition: bool, message: str):
    if not condition:
        raise E1ValidationError(message)


def write_new_json(path: Path | str, value) -> dict:
    """Write canonical UTF-8 JSON to a new path; refuse overwrite."""
    target = Path(path)
    _require(not target.exists(), f"refusing to overwrite existing artifact: {target.name}")
    data = canonical_json_bytes(value) + b"\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as handle:
        handle.write(data)
    return {"path": str(target), "sha256": sha256_bytes(data), "size_bytes": len(data)}


def write_new_text(path: Path | str, text: str) -> dict:
    target = Path(path)
    _require(not target.exists(), f"refusing to overwrite existing artifact: {target.name}")
    data = text.encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as handle:
        handle.write(data)
    return {"path": str(target), "sha256": sha256_bytes(data), "size_bytes": len(data)}


def read_json_file(path: Path | str):
    target = Path(path)
    _require(target.is_file(), f"required JSON file is missing: {target}")
    try:
        return json.loads(target.read_bytes().decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise E1ValidationError(f"JSON file is unreadable: {target}: {exc}") from exc


def collect_environment_info() -> dict:
    versions = {}
    for package in ("torch", "transformers", "tokenizers", "numpy", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
    }


def verify_pack_zip(pack_zip_path: Path | str, expected_hashes: dict[str, str]) -> tuple[dict, dict[str, bytes]]:
    """Read named pack entries in memory and verify every expected SHA-256."""
    _require(isinstance(expected_hashes, dict) and expected_hashes, "expected_pack_hashes must be non-empty")
    for name, digest in expected_hashes.items():
        _require(isinstance(name, str) and name != "", "pack entry name must be non-empty")
        _require(
            isinstance(digest, str) and len(digest) == _SHA256_RE_LEN,
            f"expected pack hash for {name!r} must be a 64-character digest",
        )
    archive = Path(pack_zip_path)
    _require(archive.is_file(), "pack zip archive is missing")
    entries = {}
    report_entries = {}
    with zipfile.ZipFile(archive, "r") as bundle:
        names = set(bundle.namelist())
        missing = sorted(set(expected_hashes) - names)
        _require(not missing, f"pack archive is missing expected entries: {missing}")
        for name in sorted(expected_hashes):
            data = bundle.read(name)
            digest = sha256_bytes(data)
            if digest.lower() != expected_hashes[name].lower():
                raise E1ValidationError(f"pack entry {name!r} SHA-256 mismatch")
            entries[name] = data
            report_entries[name] = {"sha256": digest, "size_bytes": len(data)}
    report = {
        "archive_name": archive.name,
        "archive_sha256": sha256_file(archive),
        "archive_size_bytes": archive.stat().st_size,
        "verified": True,
        "entries": report_entries,
    }
    return report, entries


def _file_evidence(project_root: Path, rel: str) -> dict:
    path = project_root / rel
    _require(path.is_file(), f"required source file is missing: {rel}")
    return {"path": rel, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def _case_manifest_payload(run_id: str, cases: list[dict], created_at: str) -> dict:
    task_counts = Counter(case["task"] for case in cases)
    return {
        "manifest_version": 1,
        "run_id": run_id,
        "created_at": created_at,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "case_count": len(cases),
        "task_counts": dict(sorted(task_counts.items())),
        "cases": cases,
    }


def _group_definitions(diagnostic_cases: dict, historical_cases: list[dict], validation_cases: list[dict]) -> dict:
    def case_ids(items):
        return [item["case_id"] for item in items]

    pronoun_rows = diagnostic_cases["pronoun"]
    families = {}
    pairs = {}
    strata = {"gender": [], "same_gender": []}
    for row in pronoun_rows:
        families.setdefault(row["family_id"], []).append(row["case_id"])
        pairs.setdefault(row["pair_id"], []).append(row["case_id"])
        strata[row["category"]].append(row["case_id"])
    grammar_pairs = {}
    for row in diagnostic_cases["grammar"]:
        grammar_pairs.setdefault(row["pair_id"], []).append(row["case_id"])
    fact_groups = {}
    for row in diagnostic_cases["fact"]:
        fact_groups.setdefault(row["fact_id"], []).append(
            {"case_id": row["case_id"], "accepted_alias_count": len(row["accepted"])}
        )
    rephrased = {}
    sft_disjoint = {}
    historical_by_category = {}
    historical_by_language = {}
    for row in historical_cases:
        historical_by_category.setdefault(row["category"], []).append(row["case_id"])
        historical_by_language.setdefault(row["language"], []).append(row["case_id"])
        if row["category"] == "rephrased":
            rephrased.setdefault(str(row.get("fact_id")), []).append(row["case_id"])
        elif row["category"] == "novel_fact":
            sft_disjoint.setdefault(str(row.get("fact_id")), []).append(row["case_id"])
    return {
        "diagnostic": {
            "completion_by_category": {
                cat: case_ids([r for r in diagnostic_cases["completion"] if r.get("category") == cat])
                for cat in sorted({r.get("category") for r in diagnostic_cases["completion"]})
            },
            "grammar_pairs": {key: sorted(value) for key, value in sorted(grammar_pairs.items())},
            "pronoun_families": {key: sorted(value) for key, value in sorted(families.items())},
            "pronoun_pairs": {key: sorted(value) for key, value in sorted(pairs.items())},
            "pronoun_strata": {key: sorted(value) for key, value in sorted(strata.items())},
            "facts": {key: value for key, value in sorted(fact_groups.items())},
        },
        "historical": {
            "by_category": {key: sorted(value) for key, value in sorted(historical_by_category.items())},
            "by_language": {key: sorted(value) for key, value in sorted(historical_by_language.items())},
            "rephrased_by_fact": {key: sorted(value) for key, value in sorted(rephrased.items())},
            "sft_disjoint_by_fact": {key: sorted(value) for key, value in sorted(sft_disjoint.items())},
            "fact_group_count": {
                "rephrased": len(rephrased),
                "sft_disjoint": len(sft_disjoint),
            },
        },
        "validation": {"case_ids": [case["case_id"] for case in validation_cases]},
    }


def _scoring_rules_payload() -> dict:
    return {
        "scope": "evaluation only; raw continuation, alternative scoring and independent validation loss",
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "prompt_rule": (
            "exact prompt/original instruction; format_pretrain_input IDs must equal one BOS followed by "
            "raw prompt tokens without added specials; prepare_generation_inputs max_position_embeddings=340"
        ),
        "prompt_token_limit": E1_PROMPT_TOKEN_LIMIT,
        "prompt_exclusion": "277+ formatted tokens excluded with full length and reason; no truncation or budget shrinking",
        "generation": dict(GENERATION_SETTINGS),
        "generation_seed": E1_SEED,
        "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
        "max_new_tokens": E1_MAX_NEW_TOKENS,
        "stop_rule": "document EOS 0 if at/before position 64; otherwise budget at 64; never stop on token 2 or punctuation",
        "display_text_rule": "verbatim decode with specials preserved plus separate display string excluding only terminal document EOS",
        "choice_scoring": {
            "prefix": "exact raw prefix; single leading space plus option",
            "teacher_forced": True,
            "option_target_tokens_only": True,
            "no_added_eos": True,
            "no_generation_budget": True,
            "joint_tokenization_prefix_must_be_exact_initial_segment": True,
            "boundary_merge_flag_excludes_pair": True,
            "max_input_tokens": E1_MAX_POSITION_EMBEDDINGS,
            "tie_tolerance_nats": E1_TIE_TOLERANCE_NATS,
            "decision": "larger sum log probability wins; within tolerance is tie",
            "pair_requires_both_rows_eligible": True,
            "equal_token_length_reported_separately": True,
            "free_answer_never_inferred_from_choice": True,
        },
        "validation_loss": {
            "tokenization": "one BOS + raw passage tokens + one real EOS; document tokenized once",
            "window_size": E1_VALIDATION_WINDOW_SIZE,
            "stride": E1_VALIDATION_STRIDE,
            "new_targets_only": True,
            "predictor_rule": "logits at previous position for each target",
            "targets": "N tokens incl BOS/EOS -> N-1 scored targets",
            "pooling": "pooled token-level NLL over total scored targets; PPL=exp(total_nll/total_targets)",
            "zero_denominator": "unavailable",
        },
        "free_answer_metrics": {
            "visible_answer": "display_text excluding only terminal document EOS",
            "raw_exact": "exact Unicode equality",
            "normalized_exact": "repository normalization equality",
            "token_f1": "repository token_f1 over entire visible answer",
            "accepted_aliases": "best allowed alias independently per metric",
            "facts": "per-wording results; macro average by fact; all-wordings-correct counts",
        },
        "completion_metrics": {
            "length": "visible generated token/codepoint counts and termination",
            "repeated_trigram_fraction": "(total - unique)/total over displayed generated token IDs; unavailable below 3 tokens",
            "verbatim_overlap": (
                "longest exact contiguous Unicode span in generated continuation alone vs each individual "
                "pretraining paragraph; no normalization; prompt excluded; paragraphs not concatenated"
            ),
            "control": (
                "first independent validation passage in frozen order with codepoint length >= continuation; "
                "prefix of same length; missing control unavailable"
            ),
            "lexical_overlap_separate_from_factual_recall": True,
        },
        "coherence_rating": {
            "raters": list(RATER_LABELS),
            "grades": {"2": "idea clear throughout", "1": "initially understandable link breaks down", "0": "no understandable link or immediate empty completion"},
            "rules": [
                "no sole deduction for reaching budget",
                "judge coherence separately from grammar and factual correctness",
                "valid immediate stop is an empty completion",
                "technical failures stay outside linguistic grading",
                "no third judge, averages, tie-breaks or substitutions",
            ],
        },
        "reporting": "mechanical summaries only; no global understanding score, quality verdict or improvement recommendations",
    }


def freeze_evaluation(
    project_root: Path | str,
    run_dir: Path | str,
    *,
    run_id: str,
    pack_zip_path: Path | str,
    expected_pack_hashes: dict[str, str],
    diagnostic_entry: str,
    tokenizer_verification: dict,
    tokenizer_validation: dict,
    tokenizer_identity_sha256: str,
    tokenizer_audit_quick: dict,
    tokenizer_audit_extended: dict,
    runtime_config: dict,
    code_identity: dict,
    environment: dict | None = None,
    clock=utc_now,
) -> dict:
    """Freeze all inputs, baselines, rules and settings into the private run dir."""
    root = Path(project_root).resolve()
    private_dir = Path(run_dir)
    _require(private_dir.is_dir(), "private run directory must already exist")
    _require(isinstance(run_id, str) and run_id != "", "run_id must be a non-empty string")
    _require(
        isinstance(tokenizer_identity_sha256, str) and len(tokenizer_identity_sha256) == 64,
        "tokenizer identity must be a 64-character digest",
    )
    artifact_names = [
        "pack_verification.json",
        "tokenizer_audit.json",
        "diagnostic_cases.json",
        "historical_cases.json",
        "source_evidence.json",
        "baselines.json",
        "validation_selection.json",
        "scoring_rules.json",
        "group_definitions.json",
        "run_config.json",
        "case_manifest.json",
    ]
    for name in artifact_names + ["freeze_manifest.json"]:
        _require(not (private_dir / name).exists(), f"freeze artifact already exists: {name}")

    created_at = clock()
    pack_report, entries = verify_pack_zip(pack_zip_path, expected_pack_hashes)
    _require(diagnostic_entry in entries, "diagnostic entry not in verified pack")
    diagnostic_records = read_jsonl_bytes(entries[diagnostic_entry])
    diagnostic_validation = validate_diagnostic_records(diagnostic_records)
    diagnostic_cases = build_diagnostic_cases(diagnostic_records)
    diagnostic_units = {
        "supplied_diagnostic": diagnostic_text_units(diagnostic_records),
    }
    diagnostic_baseline = diagnostic_first_name_baseline(
        [record for record in diagnostic_records if record.get("task") == "pronoun"]
    )

    hist_rows = read_jsonl_path(root / "dataset" / "eval_understanding.jsonl")
    hist_prov = read_jsonl_path(root / "dataset" / "eval_understanding.provenance.jsonl")
    hist_validation = validate_historical_records(hist_rows, hist_prov)
    historical_cases = build_historical_cases(hist_rows, hist_prov)

    sft_prov = read_jsonl_path(root / "dataset" / "sft_real_arabic.provenance.jsonl")
    sft_audit = read_json_file(root / "dataset" / "sft_audit.json")
    reserved_names = sft_audit.get("reserved_names")
    _require(
        isinstance(reserved_names, list) and all(isinstance(name, str) and name for name in reserved_names),
        "sft_audit.json reserved_names is invalid",
    )
    historical_baseline = historical_text_only_baseline(
        hist_rows,
        hist_prov,
        sft_prov,
        reserved_names,
        expected_counts={"pronouns": "40/50", "rephrased": "50/50", "novel_fact": "0/50"},
    )

    wiki_articles = read_jsonl_path(root / "out" / "wiki_ar_articles.jsonl")
    pretrain_rows = read_jsonl_path(root / "dataset" / "pretrain_real_arabic.jsonl")
    pretrain_prov = read_jsonl_path(root / "out" / "real_corpus_provenance.jsonl")
    sft_rows = read_jsonl_path(root / "dataset" / "sft_real_arabic.jsonl")

    reconciliation = reconcile_validation_sources(
        wiki_articles,
        pretrain_rows,
        pretrain_prov,
        sft_rows,
        sft_prov,
        hist_rows,
        hist_prov,
    )
    training_index = OverlapIndex()
    for index, row in enumerate(pretrain_rows):
        prov = pretrain_prov[index] if index < len(pretrain_prov) else {}
        source_id = prov.get("ref") or prov.get("url") or f"pretrain_row_{index}"
        training_index.add_unit("pretrain", source_id, row.get("text", ""))
    for index, row in enumerate(sft_rows):
        training_index.add_unit("sft_instruction", f"sft_{index}", row.get("instruction", ""))
        training_index.add_unit("sft_response", f"sft_{index}", row.get("response", ""))
    diagnostic_training_overlap = screen_diagnostic_overlap(diagnostic_units, training_index)
    overlap_index = build_validation_overlap_index(
        pretrain_rows,
        pretrain_prov,
        sft_rows,
        hist_rows,
        hist_prov,
        diagnostic_records,
        training_index=training_index,
    )
    selection = select_validation_documents(
        wiki_articles,
        reconciliation["excluded_identity"],
        overlap_index,
    )
    validation_cases = []
    for index, document in enumerate(selection["selected"]):
        validation_cases.append(
            {
                "case_id": f"val-{index + 1:03d}",
                "task": "validation_loss",
                "source": "independent_validation",
                "category": document.get("category") or document.get("topic"),
                "document_id": document["canonical_source_id"],
                "document_index": document["document_index"],
                "canonical_source_id": document["canonical_source_id"],
                "title": document.get("title"),
                "url": document.get("url"),
                "licence": document.get("licence"),
                "passage_words": document.get("passage_words"),
                "passage_chars": document.get("passage_chars"),
                "passage_text": document.get("passage_text"),
                "free_generation": False,
                "choice_scoring": False,
                "coherence_rated": False,
                "validation_status": selection["validation_status"],
            }
        )

    manifest_cases = []
    for task in ("completion", "grammar", "pronoun", "fact"):
        manifest_cases.extend(diagnostic_cases[task])
    manifest_cases.extend(historical_cases)
    manifest_cases.extend(validation_cases)
    ids = [case["case_id"] for case in manifest_cases]
    _require(len(ids) == len(set(ids)), "combined case manifest contains duplicate case IDs")
    case_manifest = _case_manifest_payload(run_id, manifest_cases, created_at)

    source_evidence = {
        "files": {
            rel: _file_evidence(root, rel)
            for rel in (
                "dataset/eval_understanding.jsonl",
                "dataset/eval_understanding.provenance.jsonl",
                "dataset/sft_real_arabic.jsonl",
                "dataset/sft_real_arabic.provenance.jsonl",
                "dataset/sft_audit.json",
                "dataset/pretrain_real_arabic.jsonl",
                "out/real_corpus_provenance.jsonl",
                "out/wiki_ar_articles.jsonl",
            )
        },
        "row_counts": {
            "historical_rows": len(hist_rows),
            "historical_provenance": len(hist_prov),
            "sft_rows": len(sft_rows),
            "sft_provenance": len(sft_prov),
            "pretrain_rows": len(pretrain_rows),
            "pretrain_provenance": len(pretrain_prov),
            "wiki_articles": len(wiki_articles),
        },
    }
    baselines_payload = {
        "diagnostic_first_name_baseline": diagnostic_baseline,
        "historical_text_only_baseline": historical_baseline,
        "diagnostic_training_overlap": diagnostic_training_overlap,
        "notes": {
            "diagnostic_probes": "synthetic/non-pretraining-seen assumption is not made; training overlap is recorded",
            "historical": "previously exposed diagnostics; SFT-disjoint does not establish absence from pretraining",
            "baselines": "baselines use only prompt-visible information; no gold answer or hidden topic is supplied",
        },
    }
    reconcile_summary = {
        "excluded_row_count": reconciliation["excluded_row_count"],
        "pretrain_wiki_rows": reconciliation["pretrain_wiki_rows"],
        "pretrain_slice_rows": reconciliation["pretrain_slice_rows"],
        "sft_wiki_resolved_rows": reconciliation["sft_wiki_resolved_rows"],
        "historical_wiki_resolved_rows": reconciliation["historical_wiki_resolved_rows"],
        "identity_collisions": reconciliation["identity_collisions"],
        "unresolved": reconciliation["unresolved"],
    }
    validation_selection_payload = {
        "reconciliation": reconcile_summary,
        "selection": selection,
        "limits_of_detection": selection["limits_of_detection"],
        "compared_fields": selection["compared_fields"],
        "thresholds": selection["thresholds"],
    }
    tokenizer_audit_payload = {
        "verification": tokenizer_verification,
        "validation": tokenizer_validation,
        "tokenizer_identity_sha256": tokenizer_identity_sha256,
        "quick": tokenizer_audit_quick,
        "extended": tokenizer_audit_extended,
        "caveat": TOKENIZER_CAVEAT,
        "stage_pooling": "not pooled; quick 24 records first, extended 120 records separate",
    }
    run_config = {
        "run_id": run_id,
        "created_at": created_at,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "environment": environment if environment is not None else collect_environment_info(),
        "code_identity": code_identity,
        "runtime": runtime_config,
        "tokenizer_path": runtime_config.get("tokenizer_path"),
        "tokenizer_identity_sha256": tokenizer_identity_sha256,
        "generation_settings": dict(GENERATION_SETTINGS),
        "seed": E1_SEED,
        "max_new_tokens": E1_MAX_NEW_TOKENS,
        "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
        "prompt_token_limit": E1_PROMPT_TOKEN_LIMIT,
        "choice_max_input_tokens": E1_MAX_POSITION_EMBEDDINGS,
        "validation_window_size": E1_VALIDATION_WINDOW_SIZE,
        "validation_stride": E1_VALIDATION_STRIDE,
        "tie_tolerance_nats": E1_TIE_TOLERANCE_NATS,
        "expected_vocab_size": EXPECTED_VOCAB_SIZE,
        "pack_verification": {
            "archive_sha256": pack_report["archive_sha256"],
            "archive_size_bytes": pack_report["archive_size_bytes"],
            "entries": pack_report["entries"],
        },
    }

    payloads = {
        "pack_verification.json": pack_report,
        "tokenizer_audit.json": tokenizer_audit_payload,
        "diagnostic_cases.json": {"validation": diagnostic_validation, "cases": diagnostic_cases},
        "historical_cases.json": {"validation": hist_validation, "cases": historical_cases},
        "source_evidence.json": source_evidence,
        "baselines.json": baselines_payload,
        "validation_selection.json": validation_selection_payload,
        "scoring_rules.json": _scoring_rules_payload(),
        "group_definitions.json": _group_definitions(diagnostic_cases, historical_cases, validation_cases),
        "run_config.json": run_config,
        "case_manifest.json": case_manifest,
    }
    artifact_hashes = {}
    for name in artifact_names:
        written = write_new_json(private_dir / name, payloads[name])
        artifact_hashes[name] = {"sha256": written["sha256"], "size_bytes": written["size_bytes"]}
    manifest_hash = artifact_hashes["case_manifest.json"]["sha256"]
    freeze_payload = {
        "freeze_version": 1,
        "run_id": run_id,
        "created_at": created_at,
        "manifest_hash": manifest_hash,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "artifacts": artifact_hashes,
    }
    freeze_written = write_new_json(private_dir / "freeze_manifest.json", freeze_payload)
    return {
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "freeze_manifest_path": freeze_written["path"],
        "freeze_manifest_sha256": freeze_written["sha256"],
        "artifacts": artifact_hashes,
        "task_counts": case_manifest["task_counts"],
        "case_count": case_manifest["case_count"],
        "validation_status": selection["validation_status"],
        "validation_selected_count": selection["selected_count"],
        "validation_coverage": selection["coverage"],
    }


def verify_freeze(run_dir: Path | str, *, expected_run_id: str | None = None) -> dict:
    """Verify the frozen artifact hashes and return parsed artifacts."""
    private_dir = Path(run_dir)
    manifest_path = private_dir / "freeze_manifest.json"
    payload = read_json_file(manifest_path)
    _require(isinstance(payload, dict) and payload.get("freeze_version") == 1, "unsupported freeze manifest")
    run_id = payload.get("run_id")
    _require(isinstance(run_id, str) and run_id != "", "freeze manifest has no run_id")
    if expected_run_id is not None:
        _require(run_id == expected_run_id, "freeze run_id mismatch")
    entries = payload.get("artifacts")
    _require(isinstance(entries, dict) and entries, "freeze manifest has no artifacts")
    _require("case_manifest.json" in entries, "freeze manifest lacks case_manifest.json")
    artifacts = {}
    for name in sorted(entries):
        _require("/" not in name and "\\" not in name and name not in (".", ".."), "unsafe freeze artifact name")
        entry = entries[name]
        _require(isinstance(entry, dict), f"freeze entry {name} malformed")
        path = private_dir / name
        _require(path.is_file(), f"frozen artifact is missing: {name}")
        raw = path.read_bytes()
        _require(sha256_bytes(raw) == entry.get("sha256"), f"frozen artifact {name} SHA-256 changed")
        _require(len(raw) == entry.get("size_bytes"), f"frozen artifact {name} size changed")
        artifacts[name] = json.loads(raw.decode("utf-8", errors="strict"))
    manifest_hash = entries["case_manifest.json"]["sha256"]
    _require(payload.get("manifest_hash") == manifest_hash, "freeze manifest_hash disagrees with case manifest digest")
    return {
        "freeze_payload": payload,
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "artifacts": artifacts,
    }


def _freeze_expected_weight(run_config: dict) -> dict:
    runtime = run_config.get("runtime")
    _require(isinstance(runtime, dict), "frozen run_config lacks runtime settings")
    expected = runtime.get("expected_weight")
    _require(isinstance(expected, dict), "frozen run_config lacks expected_weight")
    for key in ("save_dir", "filename", "size_bytes", "sha256"):
        _require(key in expected, f"frozen expected_weight lacks {key}")
    _require(
        isinstance(expected["sha256"], str) and len(expected["sha256"]) == 64,
        "frozen expected weight SHA-256 invalid",
    )
    return expected


def _measure_generation_record(case: dict, model, tokenizer, adapter: dict, manifest_hash: str, timestamp: str) -> dict:
    ident = {
        "case_id": case["case_id"],
        "task": case.get("task"),
        "source": case.get("source"),
        "category": case.get("category"),
    }
    prompt_text = case["prompt"]
    prep = build_raw_prompt(tokenizer, adapter, prompt_text)
    base = {
        "manifest_hash": manifest_hash,
        "case_id": ident["case_id"],
        "task": ident["task"],
        "source": ident["source"],
        "category": ident["category"],
        "timestamp": timestamp,
        "prompt_text": prompt_text,
    }
    if not prep["eligible"]:
        return {
            **base,
            "status": "excluded",
            "exclusion_reason": prep["exclusion_reason"],
            "exclusion_detail": prep["exclusion_detail"],
            "formatted_text": prep["formatted_text"],
            "formatted_ids": prep["formatted_ids"],
            "formatted_token_count": prep["formatted_token_count"],
            "max_allowed_prompt_tokens": prep["max_allowed_prompt_tokens"],
        }
    try:
        generation = generate_raw_continuation(
            model,
            tokenizer,
            adapter,
            input_ids=prep["input_ids"],
            attention_mask=prep["attention_mask"],
            seed=E1_SEED,
            max_new_tokens=E1_MAX_NEW_TOKENS,
        )
    except E1ValidationError:
        raise
    except Exception as exc:
        return {
            **base,
            "status": "technical_error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "formatted_text": prep["formatted_text"],
            "input_ids": prep["input_ids"],
            "input_token_count": prep["formatted_token_count"],
            "attention_mask": prep["attention_mask"],
            "settings": dict(GENERATION_SETTINGS),
            "seed": E1_SEED,
            "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
        }
    return {
        **base,
        "status": "completed",
        "formatted_text": prep["formatted_text"],
        "input_ids": prep["input_ids"],
        "input_token_count": prep["formatted_token_count"],
        "attention_mask": prep["attention_mask"],
        "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
        "max_new_tokens": E1_MAX_NEW_TOKENS,
        "settings": generation["settings"],
        "seed": generation["seed"],
        "generated_ids": generation["generated_ids"],
        "generated_token_count": generation["generated_token_count"],
        "termination": generation["termination"],
        "verbatim_text": generation["verbatim_text"],
        "display_text": generation["display_text"],
        "visible_markers": generation["visible_markers"],
        "terminal_eos_excluded_from_display": generation["terminal_eos_excluded_from_display"],
        "device": generation["device"],
        "inference_mode": generation["inference_mode"],
        "model_training": generation["model_training"],
    }


def _choice_scoring_fields(case: dict, model, tokenizer, adapter: dict) -> dict:
    try:
        row = score_choice_row(
            model,
            tokenizer,
            adapter,
            case,
            max_input_tokens=E1_MAX_POSITION_EMBEDDINGS,
        )
    except E1ValidationError:
        raise
    except Exception as exc:
        return {
            "choice_scoring_status": "technical_error",
            "choice_scoring": None,
            "choice_scoring_error_type": type(exc).__name__,
            "choice_scoring_error_message": str(exc),
            "choice_scoring_settings": {
                "max_input_tokens": E1_MAX_POSITION_EMBEDDINGS,
                "tie_tolerance_nats": E1_TIE_TOLERANCE_NATS,
            },
        }
    eligible = bool(row.get("row_eligible"))
    status = "completed" if eligible else "excluded"
    return {
        "choice_scoring_status": status,
        "choice_scoring": row,
        "choice_scoring_settings": {
            "max_input_tokens": E1_MAX_POSITION_EMBEDDINGS,
            "tie_tolerance_nats": E1_TIE_TOLERANCE_NATS,
        },
        **(
            {"choice_scoring_exclusion_reason": "choice_row_ineligible"}
            if not eligible
            else {}
        ),
    }


def _measure_choice_case(case: dict, model, tokenizer, adapter: dict, manifest_hash: str, timestamp: str) -> dict:
    fields = _choice_scoring_fields(case, model, tokenizer, adapter)
    status = fields["choice_scoring_status"]
    record = {
        "manifest_hash": manifest_hash,
        "case_id": case["case_id"],
        "task": case["task"],
        "source": case.get("source"),
        "category": case.get("category"),
        "timestamp": timestamp,
        "prompt_text": case["prompt"],
        "status": status,
        **fields,
        "device": "cpu",
        "inference_mode": True,
        "model_training": False,
    }
    if status == "excluded":
        record["exclusion_reason"] = "choice_row_ineligible"
        record["exclusion_detail"] = fields.get("choice_scoring", {}).get("ineligible_reasons")
    return record


def _measure_pronoun_case(case: dict, model, tokenizer, adapter: dict, manifest_hash: str, timestamp: str) -> dict:
    choice_fields = _choice_scoring_fields(case, model, tokenizer, adapter)
    free_record = _measure_generation_record(case, model, tokenizer, adapter, manifest_hash, timestamp)
    return {**free_record, **choice_fields}


def _measure_validation_case(case: dict, model, tokenizer, adapter: dict, manifest_hash: str, timestamp: str) -> dict:
    base = {
        "manifest_hash": manifest_hash,
        "case_id": case["case_id"],
        "task": "validation_loss",
        "source": case.get("source"),
        "category": case.get("category"),
        "timestamp": timestamp,
        "document_id": case.get("document_id"),
        "document_index": case.get("document_index"),
        "canonical_source_id": case.get("canonical_source_id"),
        "text": case.get("passage_text"),
        "settings": {
            "window_size": E1_VALIDATION_WINDOW_SIZE,
            "stride": E1_VALIDATION_STRIDE,
            "bos_id": 1,
            "eos_id": 0,
            "eos_added_as_real_target": True,
        },
        "device": "cpu",
        "inference_mode": True,
        "model_training": False,
    }
    try:
        scored = score_validation_document(
            model,
            tokenizer,
            adapter,
            case["passage_text"],
            document_index=case["document_index"],
            document_id=case["document_id"],
            window_size=E1_VALIDATION_WINDOW_SIZE,
            stride=E1_VALIDATION_STRIDE,
        )
    except E1ValidationError:
        raise
    except Exception as exc:
        return {
            **base,
            "status": "technical_error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    return {**base, "status": "completed", **scored}


def measure_evaluation(
    run_dir: Path | str,
    *,
    model,
    tokenizer,
    adapter: dict,
    runtime_info: dict,
    run_id: str,
    weight_path: Path | str,
    weight_size: int,
    weight_sha256: str,
    allow_resume: bool = False,
    clock=utc_now,
) -> dict:
    """Verify frozen/runtime identity, measure every case once, verify and seal raw evidence."""
    private_dir = Path(run_dir)
    frozen = verify_freeze(private_dir, expected_run_id=run_id)
    manifest_hash = frozen["manifest_hash"]
    artifacts = frozen["artifacts"]
    run_config = artifacts["run_config.json"]
    expected_weight = _freeze_expected_weight(run_config)
    _require(int(weight_size) == int(expected_weight["size_bytes"]), "weight size disagrees with frozen expected_weight")
    _require(str(weight_sha256).lower() == expected_weight["sha256"].lower(), "weight SHA-256 disagrees with frozen expected_weight")
    weight_file = Path(weight_path)
    _require(weight_file.name == expected_weight["filename"], "weight filename disagrees with frozen expected_weight")
    _require("resume" not in weight_file.name.lower(), "resume weights are forbidden")
    _require(weight_file.is_file(), "weight file is missing")

    if hasattr(model, "eval"):
        model.eval()
    pre_weight = verify_weight_file(weight_file, expected_weight["size_bytes"], expected_weight["sha256"])
    runtime_geometry = run_config["runtime"].get("expected_config")
    _require(isinstance(runtime_geometry, dict) and runtime_geometry, "frozen run_config lacks expected_config")
    runtime_pre = verify_loaded_runtime(
        model,
        tokenizer,
        runtime_info,
        adapter,
        expected_weight_sha256=expected_weight["sha256"],
        expected_config=runtime_geometry,
        expected_vocab_size=EXPECTED_VOCAB_SIZE,
        expected_weight_name=expected_weight["filename"],
        require_cpu=True,
    )
    require_e1_special(runtime_pre["special"])
    if runtime_pre["tokenizer_identity_sha256"] != run_config["tokenizer_identity_sha256"]:
        raise E1ValidationError("loaded runtime tokenizer identity disagrees with frozen tokenizer identity")
    runtime_verification = {
        "run_id": run_id,
        "verified_at": clock(),
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "pre_weight_check": pre_weight,
        "runtime": runtime_pre,
        "frozen_tokenizer_identity_sha256": run_config["tokenizer_identity_sha256"],
        "frozen_expected_config": runtime_geometry,
        "generation_settings": run_config.get("generation_settings"),
        "environment": run_config.get("environment"),
        "code_identity": run_config.get("code_identity"),
    }
    runtime_verification_path = private_dir / "runtime_verification.json"
    if runtime_verification_path.exists():
        _require(allow_resume, "runtime_verification.json already exists; refusing repeated run")
        existing = read_json_file(runtime_verification_path)
        _require(
            existing.get("runtime", {}).get("tokenizer_identity_sha256") == runtime_pre["tokenizer_identity_sha256"]
            and existing.get("runtime", {}).get("weight_sha256") == runtime_pre["weight_sha256"],
            "existing runtime verification disagrees with loaded runtime",
        )
    else:
        write_new_json(runtime_verification_path, runtime_verification)

    manifest_cases = artifacts["case_manifest.json"]["cases"]
    _require(isinstance(manifest_cases, list) and manifest_cases, "frozen case manifest is empty")
    raw_path = private_dir / "raw_outcomes.jsonl"
    store = EvidenceStore(raw_path, manifest_hash)
    existing_ids = store.case_ids()
    if existing_ids and not allow_resume:
        raise E1ValidationError("run already has recorded outcomes; refusing repeated run")
    pending = [case for case in manifest_cases if case["case_id"] not in existing_ids]
    if existing_ids and not pending:
        raise E1ValidationError("no unfinished cases to resume; refusing repeated run")
    progress = ProgressLog(private_dir / "progress.jsonl")
    counts = Counter(store.status_counts())
    total = len(manifest_cases)
    progress.record(
        completed=counts["completed"],
        excluded=counts["excluded"],
        technical_errors=counts["technical_error"],
        total=total,
        timestamp=clock(),
    )
    for case in pending:
        task = case.get("task")
        timestamp = clock()
        if task in ("completion", "fact", "historical_diagnostic"):
            record = _measure_generation_record(case, model, tokenizer, adapter, manifest_hash, timestamp)
        elif task == "grammar":
            record = _measure_choice_case(case, model, tokenizer, adapter, manifest_hash, timestamp)
        elif task == "pronoun":
            record = _measure_pronoun_case(case, model, tokenizer, adapter, manifest_hash, timestamp)
        elif task == "validation_loss":
            record = _measure_validation_case(case, model, tokenizer, adapter, manifest_hash, timestamp)
        else:
            raise E1ValidationError(f"case {case.get('case_id')} has unknown task {task!r}")
        store.append(record)
        counts[record["status"]] += 1
        progress.record(
            completed=counts["completed"],
            excluded=counts["excluded"],
            technical_errors=counts["technical_error"],
            total=total,
            timestamp=clock(),
        )

    post_weight = verify_weight_file(weight_file, expected_weight["size_bytes"], expected_weight["sha256"])
    _require(post_weight == pre_weight, "weight file changed during measurement")
    runtime_post = verify_loaded_runtime(
        model,
        tokenizer,
        runtime_info,
        adapter,
        expected_weight_sha256=expected_weight["sha256"],
        expected_config=runtime_geometry,
        expected_vocab_size=EXPECTED_VOCAB_SIZE,
        expected_weight_name=expected_weight["filename"],
        require_cpu=True,
    )
    _require(runtime_post["weight_sha256"] == runtime_pre["weight_sha256"], "runtime weight digest changed during measurement")
    _require(
        runtime_post["tokenizer_identity_sha256"] == runtime_pre["tokenizer_identity_sha256"],
        "runtime tokenizer identity changed during measurement",
    )
    post_payload = {
        "run_id": run_id,
        "verified_at": clock(),
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "pre_weight_check": pre_weight,
        "post_weight_check": post_weight,
        "weight_unchanged": True,
        "runtime": runtime_post,
        "runtime_unchanged": {
            "weight_sha256": runtime_post["weight_sha256"] == runtime_pre["weight_sha256"],
            "tokenizer_identity_sha256": runtime_post["tokenizer_identity_sha256"] == runtime_pre["tokenizer_identity_sha256"],
            "parameter_dtypes": runtime_post["parameter_dtypes"] == runtime_pre["parameter_dtypes"],
        },
        "counts": {
            "completed": counts["completed"],
            "excluded": counts["excluded"],
            "technical_errors": counts["technical_error"],
            "recorded_total": counts["completed"] + counts["excluded"] + counts["technical_error"],
            "manifest_total": total,
        },
    }
    post_path = private_dir / "post_measurement_verification.json"
    if post_path.exists():
        if not allow_resume:
            raise E1ValidationError("post_measurement_verification.json already exists; refusing repeated run")
    else:
        write_new_json(post_path, post_payload)

    seal_path = private_dir / "raw_seal.json"
    _require(not seal_path.exists(), "raw evidence is already sealed; refusing repeated execution")
    seal = seal_raw_records(
        {"raw_outcomes.jsonl": raw_path},
        seal_path,
        run_id=run_id,
        manifest_hash=manifest_hash,
        expected_case_ids_by_file={"raw_outcomes.jsonl": [case["case_id"] for case in manifest_cases]},
        clock=clock,
    )
    raw_write = {
        "path": str(raw_path),
        "sha256": seal["payload"]["files"]["raw_outcomes.jsonl"]["sha256"],
        "size_bytes": seal["payload"]["files"]["raw_outcomes.jsonl"]["size_bytes"],
    }
    return {
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "counts": post_payload["counts"],
        "task_counts": dict(sorted(Counter(r["task"] for r in store.records()).items())),
        "raw_outcomes": raw_write,
        "raw_seal_path": seal["seal_path"],
        "raw_seal_sha256": seal["seal_sha256"],
        "runtime_verification_sha256": sha256_file(runtime_verification_path),
        "post_measurement_verification_sha256": sha256_file(post_path),
        "weight_unchanged": True,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
    }


def finalize_evaluation(
    run_dir: Path | str,
    *,
    project_root: Path | str,
    run_id: str,
    clock=utc_now,
) -> dict:
    """Verify seal, compute mechanical summaries, create packets/mapping and recomputation bundle."""
    root = Path(project_root).resolve()
    private_dir = Path(run_dir)
    frozen = verify_freeze(private_dir, expected_run_id=run_id)
    manifest_hash = frozen["manifest_hash"]
    artifacts = frozen["artifacts"]
    run_config = artifacts["run_config.json"]
    expected_weight = _freeze_expected_weight(run_config)
    raw_path = private_dir / "raw_outcomes.jsonl"
    seal_path = private_dir / "raw_seal.json"
    raw_files = {"raw_outcomes.jsonl": raw_path}
    seal_verification = verify_seal(
        seal_path,
        raw_files,
        expected_run_id=run_id,
        expected_manifest_hash=manifest_hash,
    )
    weight_file = Path(str(expected_weight["save_dir"])) / expected_weight["filename"]
    pre_weight = verify_weight_file(weight_file, expected_weight["size_bytes"], expected_weight["sha256"])
    # Recheck tokenizer file identity/hashes on disk; never rewrite tokenizer files.
    tokenizer_files_recheck = verify_tokenizer_files(root)
    raw_records = read_outcome_records(raw_path)
    manifest_cases = artifacts["case_manifest.json"]["cases"]
    validation_cases = [case for case in manifest_cases if case["task"] == "validation_loss"]
    validation_records = [record for record in raw_records if record.get("task") == "validation_loss"]
    selection = artifacts["validation_selection.json"]["selection"]
    validation_status = selection.get("validation_status")
    source_evidence = artifacts["source_evidence.json"]["files"]
    pretrain_path = root / "dataset" / "pretrain_real_arabic.jsonl"
    pretrain_prov_path = root / "out" / "real_corpus_provenance.jsonl"
    _require(
        sha256_file(pretrain_path) == source_evidence["dataset/pretrain_real_arabic.jsonl"]["sha256"],
        "pretraining paragraph source changed since freeze",
    )
    _require(
        sha256_file(pretrain_prov_path) == source_evidence["out/real_corpus_provenance.jsonl"]["sha256"],
        "pretraining provenance source changed since freeze",
    )
    pretraining_paragraphs = []
    pretrain_rows = read_jsonl_path(pretrain_path)
    pretrain_prov = read_jsonl_path(pretrain_prov_path)
    for index, row in enumerate(pretrain_rows):
        prov = pretrain_prov[index] if index < len(pretrain_prov) else {}
        source_id = prov.get("ref") or prov.get("url") or f"pretrain_row_{index}"
        pretraining_paragraphs.append({"source_id": source_id, "text": row.get("text", "")})
    summaries = compute_mechanical_summaries(
        raw_records,
        manifest_cases,
        validation_records=validation_records,
        validation_status=validation_status,
        pretraining_paragraphs=pretraining_paragraphs,
        validation_documents=selection.get("selected", []),
    )
    summaries_path = private_dir / "mechanical_summaries.json"
    if summaries_path.exists():
        raise E1ValidationError("mechanical_summaries.json already exists; refusing repeated finalize")
    summaries_written = write_new_json(summaries_path, summaries)

    completion_cases = [case for case in manifest_cases if case["task"] == "completion"]
    completion_records = [record for record in raw_records if record.get("task") == "completion"]
    packet_build = build_rating_packets(
        completion_cases,
        completion_records,
        run_id=run_id,
        manifest_hash=manifest_hash,
        raters=RATER_LABELS,
        clock=clock,
    )
    packet_paths = {}
    packet_files_written = {}
    for rater in RATER_LABELS:
        packet = packet_build["packets"][rater]
        target = private_dir / packet["filename"]
        written = write_new_text(target, packet["content"])
        _require(written["sha256"] == packet["sha256"], f"{rater} packet written hash mismatch")
        packet_paths[rater] = target
        packet_files_written[rater] = {
            "path": str(target),
            "sha256": written["sha256"],
            "size_bytes": written["size_bytes"],
        }
    mapping = packet_build["mapping"]
    mapping_path = private_dir / "rating_mapping.json"
    mapping_written = write_new_json(mapping_path, mapping)
    packet_verification = verify_rating_packets(mapping, packet_paths)
    packets_manifest_path = private_dir / "rating_packets_manifest.json"
    packets_manifest_written = write_new_json(
        packets_manifest_path,
        {
            "run_id": run_id,
            "manifest_hash": manifest_hash,
            "created_at": clock(),
            "raters": {
                rater: {
                    "packet_path": packet_files_written[rater]["path"],
                    "packet_sha256": packet_files_written[rater]["sha256"],
                    "mapping_path": str(mapping_path),
                    "mapping_sha256": mapping_written["sha256"],
                }
                for rater in RATER_LABELS
            },
            "verification": packet_verification,
            "outside_packet_counts": {
                key: len(value) for key, value in mapping["outside_packet"].items()
            },
            "ratings_status": "pending independent distribution and frozen returns",
        },
    )
    returns_dir = private_dir / "rating_returns"
    if not returns_dir.exists():
        returns_dir.mkdir(parents=False, exist_ok=False)

    forbidden_sources = [
        packet_paths[rater] for rater in RATER_LABELS
    ] + [mapping_path, packets_manifest_path]
    artifact_files = {}
    for name in sorted(frozen["freeze_payload"]["artifacts"]):
        artifact_files[f"frozen/{name}"] = private_dir / name
    artifact_files["runtime_verification.json"] = private_dir / "runtime_verification.json"
    artifact_files["post_measurement_verification.json"] = private_dir / "post_measurement_verification.json"
    artifact_files["mechanical_summaries.json"] = summaries_path
    bundle_scope = {
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "ratings_included": False,
        "rating_packets_and_mapping_kept_separate": True,
        "validation_status": validation_status,
        "raw_seal_verification": {
            "seal_sha256": seal_verification["seal_sha256"],
            "sealed_at": seal_verification["sealed_at"],
            "raw_file_sha256": seal_verification["files"]["raw_outcomes.jsonl"]["sha256"],
        },
        "weight_recheck": {
            "pre_finalize_check": pre_weight,
            "tokenizer_files_recheck": {
                "vocab_files_equal_in_memory": tokenizer_files_recheck["vocab_files_equal_in_memory"],
            },
        },
        "notes": (
            "Recomputation bundle contains raw sealed outcomes, frozen manifests, settings, scoring definitions "
            "and post-seal mechanical summaries. Rating packets, mapping and future ratings stay separate. "
            "No weights, bulk corpora, credentials, environment dumps or checkout are included."
        ),
    }
    bundle_dir = private_dir / "evidence_bundle"
    bundle = build_evidence_bundle(
        bundle_dir,
        run_id=run_id,
        manifest_hash=manifest_hash,
        seal_path=seal_path,
        raw_files=raw_files,
        artifact_files=artifact_files,
        json_artifacts={"bundle_scope.json": bundle_scope},
        forbidden_source_paths=forbidden_sources,
        clock=clock,
    )
    finalize_manifest = {
        "finalize_version": 1,
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "finalized_at": clock(),
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "seal_verification": seal_verification,
        "weight_recheck": pre_weight,
        "mechanical_summaries": {
            "path": summaries_written["path"],
            "sha256": summaries_written["sha256"],
            "size_bytes": summaries_written["size_bytes"],
        },
        "rating_packets": packet_files_written,
        "rating_mapping": {
            "path": mapping_written["path"],
            "sha256": mapping_written["sha256"],
            "size_bytes": mapping_written["size_bytes"],
        },
        "rating_packets_manifest": {
            "path": packets_manifest_written["path"],
            "sha256": packets_manifest_written["sha256"],
        },
        "rating_returns_dir": str(returns_dir),
        "evidence_bundle": bundle,
        "ratings_status": "pending",
    }
    finalize_manifest_written = write_new_json(private_dir / "finalize_manifest.json", finalize_manifest)
    return {
        "run_id": run_id,
        "manifest_hash": manifest_hash,
        "seal_verification": seal_verification,
        "weight_recheck": pre_weight,
        "mechanical": {
            "coverage_by_task": summaries["coverage"]["by_task"],
            "completion_stop_counts": summaries["completions"]["stop_counts"],
            "validation_status": summaries["validation_loss"]["validation_status"],
            "validation_pooled": summaries["validation_loss"]["pooled"],
        },
        "mechanical_summaries": {
            "path": summaries_written["path"],
            "sha256": summaries_written["sha256"],
        },
        "ali_packet": packet_files_written["ali"],
        "reviewing_agent_packet": packet_files_written["reviewing_agent"],
        "mapping": {
            "path": mapping_written["path"],
            "sha256": mapping_written["sha256"],
        },
        "packets_manifest_sha256": packets_manifest_written["sha256"],
        "rating_returns_dir": str(returns_dir),
        "evidence_bundle": {
            "bundle_dir": bundle["bundle_dir"],
            "bundle_manifest_path": bundle["bundle_manifest_path"],
            "bundle_manifest_sha256": bundle["bundle_manifest_sha256"],
        },
        "finalize_manifest": {
            "path": finalize_manifest_written["path"],
            "sha256": finalize_manifest_written["sha256"],
        },
        "ratings_status": "pending",
        "tokenizer_caveat": TOKENIZER_CAVEAT,
    }


def reconcile_run_returns(
    run_dir: Path | str,
    *,
    run_id: str,
    returns: dict,
    output_name: str = "reconciliation.json",
    clock=utc_now,
) -> dict:
    """Verify sealed returns and reconcile through the private mapping (no third judge)."""
    private_dir = Path(run_dir)
    frozen = verify_freeze(private_dir, expected_run_id=run_id)
    manifest_hash = frozen["manifest_hash"]
    artifacts = frozen["artifacts"]
    verify_seal(
        private_dir / "raw_seal.json",
        {"raw_outcomes.jsonl": private_dir / "raw_outcomes.jsonl"},
        expected_run_id=run_id,
        expected_manifest_hash=manifest_hash,
    )
    mapping = read_json_file(private_dir / "rating_mapping.json")
    packets = {
        rater: private_dir / mapping["raters"][rater]["packet_filename"]
        for rater in mapping["raters"]
    }
    completion_cases = [case for case in artifacts["case_manifest.json"]["cases"] if case["task"] == "completion"]
    raw_records = read_outcome_records(private_dir / "raw_outcomes.jsonl")
    result = reconcile_sealed_returns(
        completion_cases,
        raw_records,
        mapping=mapping,
        packets=packets,
        returns=returns,
        manifest_hash=manifest_hash,
        clock=clock,
    )
    target = private_dir / output_name
    written = write_new_json(target, result)
    return {
        "path": written["path"],
        "sha256": written["sha256"],
        "result": result,
    }
