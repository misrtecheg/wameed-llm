"""Post-seal mechanical summaries for E1 (no interpretation or global score)."""

from __future__ import annotations

from collections import Counter, defaultdict
import statistics

from .e1_common import (
    E1ValidationError,
    TOKENIZER_CAVEAT,
    normalize_repository,
    safe_ratio,
    token_f1,
)
from .e1_scoring import pool_validation_records, summarize_scored_choice_rows


def _require(condition: bool, message: str):
    if not condition:
        raise E1ValidationError(message)


def _build_suffix_automaton(pattern: str):
    transitions = [{}]
    link = [-1]
    length = [0]
    last = 0
    for char in pattern:
        cur = len(transitions)
        transitions.append({})
        length.append(length[last] + 1)
        link.append(0)
        state = last
        while state != -1 and char not in transitions[state]:
            transitions[state][char] = cur
            state = link[state]
        if state == -1:
            link[cur] = 0
        else:
            candidate = transitions[state][char]
            if length[state] + 1 == length[candidate]:
                link[cur] = candidate
            else:
                clone = len(transitions)
                transitions.append(dict(transitions[candidate]))
                length.append(length[state] + 1)
                link.append(link[candidate])
                while state != -1 and transitions[state].get(char) == candidate:
                    transitions[state][char] = clone
                    state = link[state]
                link[candidate] = clone
                link[cur] = clone
        last = cur
    return transitions, link, length


def _longest_match_with_sam(sam, text: str, *, cap: int | None = None) -> int:
    transitions, link, length = sam
    state = 0
    current = 0
    best = 0
    for char in text:
        while state != 0 and char not in transitions[state]:
            state = link[state]
            current = length[state]
        if char in transitions[state]:
            state = transitions[state][char]
            current += 1
            if current > best:
                best = current
                if cap is not None and best >= cap:
                    return best
        else:
            state = 0
            current = 0
    return best


def longest_common_substring_length(first: str, second: str) -> int:
    """Longest exact contiguous Unicode code-point span; no normalization."""
    if not isinstance(first, str) or not isinstance(second, str):
        raise E1ValidationError("longest common substring inputs must be strings")
    if not first or not second:
        return 0
    if len(first) > len(second):
        first, second = second, first
    return _longest_match_with_sam(_build_suffix_automaton(first), second, cap=len(first))


def free_answer_metrics(display_text: str, reference: str | None = None, *, accepted_aliases=None) -> dict:
    """Raw exact, repository-normalized exact and token F1; best allowed alias per metric."""
    _require(isinstance(display_text, str), "display text must be a string")
    if accepted_aliases is not None:
        aliases = list(accepted_aliases)
    elif reference is not None:
        aliases = [reference]
    else:
        raise E1ValidationError("reference or accepted_aliases is required")
    _require(aliases and all(isinstance(a, str) for a in aliases), "aliases must be strings")
    normalized_display = normalize_repository(display_text)
    per_alias = []
    for index, alias in enumerate(aliases):
        raw_match = display_text == alias
        normalized_match = normalized_display == normalize_repository(alias)
        f1 = token_f1(display_text, alias)
        per_alias.append(
            {
                "alias_index": index,
                "raw_exact_match": bool(raw_match),
                "normalized_exact_match": bool(normalized_match),
                "token_f1": float(f1),
            }
        )
    best_f1 = max(per_alias, key=lambda item: item["token_f1"])
    raw_indices = [item["alias_index"] for item in per_alias if item["raw_exact_match"]]
    norm_indices = [item["alias_index"] for item in per_alias if item["normalized_exact_match"]]
    return {
        "display_codepoint_count": len(display_text),
        "aliases_evaluated": len(aliases),
        "raw_exact_match": bool(raw_indices),
        "raw_exact_alias_index": raw_indices[0] if raw_indices else None,
        "normalized_exact_match": bool(norm_indices),
        "normalized_exact_alias_index": norm_indices[0] if norm_indices else None,
        "token_f1": float(best_f1["token_f1"]),
        "token_f1_alias_index": best_f1["alias_index"],
        "per_alias": per_alias,
    }


def completion_generated_metrics(record: dict) -> dict:
    """Length, stop reason and repeated trigram fraction for one completed continuation."""
    _require(isinstance(record, dict), "completion record must be an object")
    _require(record.get("status") == "completed", "completion metrics require a completed record")
    generated_ids = record.get("generated_ids")
    _require(
        isinstance(generated_ids, list)
        and generated_ids
        and all(isinstance(t, int) and not isinstance(t, bool) for t in generated_ids),
        "completion record has invalid generated_ids",
    )
    termination = record.get("termination")
    _require(termination in ("document_eos", "budget"), "completion record has invalid termination")
    if termination == "document_eos":
        _require(generated_ids[-1] == 0, "document_eos termination must end with token 0")
    terminal_excluded = record.get("terminal_eos_excluded_from_display")
    if terminal_excluded is None:
        terminal_excluded = termination == "document_eos" and generated_ids[-1] == 0
    _require(isinstance(terminal_excluded, bool), "terminal_eos_excluded_from_display must be bool")
    if terminal_excluded:
        _require(termination == "document_eos" and generated_ids[-1] == 0, "only terminal document EOS is excluded")
    display_ids = generated_ids[:-1] if terminal_excluded else list(generated_ids)
    display_text = record.get("display_text")
    _require(isinstance(display_text, str), "completed record has no display_text")
    total_trigrams = max(0, len(display_ids) - 2)
    if total_trigrams == 0:
        repeated_fraction = None
    else:
        trigrams = [tuple(display_ids[i:i + 3]) for i in range(total_trigrams)]
        repeated_fraction = (total_trigrams - len(set(trigrams))) / total_trigrams
    return {
        "generated_token_count_including_terminal_eos": len(generated_ids),
        "display_token_count_excluding_terminal_eos": len(display_ids),
        "display_codepoint_count": len(display_text),
        "termination": termination,
        "terminal_eos_excluded_from_display": terminal_excluded,
        "total_display_token_trigrams": total_trigrams,
        "repeated_trigram_fraction": repeated_fraction,
        "repeated_trigram_fraction_available": repeated_fraction is not None,
    }


def _normalize_paragraphs(pretraining_paragraphs) -> list[dict]:
    items = []
    for index, item in enumerate(pretraining_paragraphs or []):
        if isinstance(item, dict):
            source_id = item.get("source_id")
            text = item.get("text")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            source_id, text = item
        else:
            raise E1ValidationError("pretraining paragraph must be a mapping or (source_id, text) pair")
        _require(isinstance(text, str), f"pretraining paragraph {index} text is not a string")
        items.append({"source_id": source_id if source_id is not None else f"pretrain_row_{index}", "text": text})
    return items


def _normalize_validation_documents(validation_documents) -> list[dict]:
    items = []
    for index, item in enumerate(validation_documents or []):
        _require(isinstance(item, dict), f"validation document {index} is not an object")
        text = item.get("passage_text", item.get("text"))
        source_id = item.get("canonical_source_id", item.get("source_id", item.get("document_id")))
        _require(isinstance(text, str), f"validation document {index} text is not a string")
        _require(isinstance(source_id, str) and source_id != "", f"validation document {index} lacks source_id")
        items.append({"source_id": source_id, "text": text})
    return items


def verbatim_overlap_with_control(
    display_text: str,
    *,
    pretraining_paragraphs,
    validation_documents,
) -> dict:
    """Longest exact verbatim span against individual paragraphs and a same-length control."""
    _require(isinstance(display_text, str), "continuation text must be a string")
    paragraphs = _normalize_paragraphs(pretraining_paragraphs)
    controls = _normalize_validation_documents(validation_documents)
    if display_text == "":
        return {
            "continuation_codepoint_count": 0,
            "overlap_evaluated": False,
            "pretraining_longest_span_codepoints": None,
            "pretraining_source_id": None,
            "control_available": False,
            "control_longest_span_codepoints": None,
            "control_source_id": None,
        }
    sam = _build_suffix_automaton(display_text)
    best_span = 0
    best_source = None
    for paragraph in paragraphs:
        message = paragraph["text"]
        if not message:
            continue
        span = _longest_match_with_sam(sam, message, cap=len(display_text))
        if span > best_span:
            best_span = span
            best_source = paragraph["source_id"]
            if best_span == len(display_text):
                break
    control = None
    for document in controls:
        if len(document["text"]) >= len(display_text):
            control = document
            break
    if control is None:
        control_available = False
        control_span = None
        control_source = None
    else:
        prefix = control["text"][: len(display_text)]
        control_available = True
        control_span = _longest_match_with_sam(sam, prefix, cap=len(display_text))
        control_source = control["source_id"]
    return {
        "continuation_codepoint_count": len(display_text),
        "overlap_evaluated": True,
        "pretraining_paragraphs_compared": len(paragraphs),
        "pretraining_longest_span_codepoints": best_span,
        "pretraining_source_id": best_source,
        "control_available": control_available,
        "control_longest_span_codepoints": control_span,
        "control_source_id": control_source,
        "control_rule": "first validation passage in frozen order with length >= continuation; prefix of same length",
    }


def _row_answer_outcome(record: dict, case: dict, *, aliases=None) -> dict:
    status = record["status"]
    outcome = {
        "case_id": case["case_id"],
        "task": case["task"],
        "status": status,
        "fact_id": case.get("fact_id"),
    }
    if status == "completed":
        if aliases is not None:
            metrics = free_answer_metrics(record.get("display_text"), accepted_aliases=aliases)
        else:
            reference = case.get("reference_answer", case.get("reference"))
            metrics = free_answer_metrics(record.get("display_text"), reference)
        outcome.update({"metrics": metrics})
    else:
        outcome.update(
            {
                "metrics": None,
                "exclusion_reason": record.get("exclusion_reason"),
                "error_type": record.get("error_type"),
            }
        )
    return outcome


def _aggregate_answer_rows(rows: list[dict]) -> dict:
    completed = [r for r in rows if r["status"] == "completed"]
    raw_matches = sum(1 for r in completed if r["metrics"]["raw_exact_match"])
    norm_matches = sum(1 for r in completed if r["metrics"]["normalized_exact_match"])
    f1_values = [r["metrics"]["token_f1"] for r in completed]
    return {
        "total_rows": len(rows),
        "completed_rows": len(completed),
        "excluded_rows": sum(1 for r in rows if r["status"] == "excluded"),
        "technical_error_rows": sum(1 for r in rows if r["status"] == "technical_error"),
        "raw_exact_matches": raw_matches,
        "normalized_exact_matches": norm_matches,
        "token_f1_mean": statistics.mean(f1_values) if f1_values else None,
        "raw_exact_accuracy": safe_ratio(raw_matches, len(completed)),
        "normalized_exact_accuracy": safe_ratio(norm_matches, len(completed)),
        "metrics_denominator": len(completed),
    }


def _group_fact_rows(rows: list[dict], *, key: str = "fact_id") -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key))].append(row)
    details = []
    per_fact = {"raw_exact": [], "normalized_exact": [], "token_f1": []}
    all_completed_facts = 0
    all_correct = {"raw_exact": 0, "normalized_exact": 0, "token_f1": 0}
    for fact_id in sorted(grouped):
        members = grouped[fact_id]
        aggregate = _aggregate_answer_rows(members)
        completed = [m for m in members if m["status"] == "completed"]
        all_completed = len(completed) == len(members) and len(members) > 0
        if all_completed:
            all_completed_facts += 1
            per_fact["raw_exact"].append(float(aggregate["raw_exact_accuracy"]))
            per_fact["normalized_exact"].append(float(aggregate["normalized_exact_accuracy"]))
            per_fact["token_f1"].append(float(aggregate["token_f1_mean"]))
            for name, key_name in (
                ("raw_exact", "raw_exact_match"),
                ("normalized_exact", "normalized_exact_match"),
            ):
                condition = all(m["metrics"][key_name] for m in completed)
                all_correct[name] += int(condition)
            all_correct["token_f1"] += int(all(m["metrics"]["token_f1"] == 1.0 for m in completed))
        details.append(
            {
                "fact_id": fact_id,
                "wordings": len(members),
                "all_wordings_completed": all_completed,
                **aggregate,
                "rows": members,
            }
        )
    macro = {}
    for name, values in per_fact.items():
        macro[name] = statistics.mean(values) if values else None
    return {
        "facts_total": len(grouped),
        "facts_all_wordings_completed": all_completed_facts,
        "macro_average_by_fact": macro,
        "macro_average_denominator_facts": all_completed_facts,
        "all_wordings_correct_counts": all_correct,
        "all_wordings_correct_denominator_facts": all_completed_facts,
        "by_fact": details,
    }


def _summarize_fact_task(raw_records: list[dict], cases: list[dict]) -> dict:
    by_case = {r["case_id"]: r for r in raw_records}
    rows = []
    for case in cases:
        record = by_case.get(case["case_id"])
        if record is None:
            rows.append({"case_id": case["case_id"], "task": "fact", "status": "missing", "metrics": None})
            continue
        rows.append(_row_answer_outcome(record, case, aliases=case["accepted"]))
    result = {
        "accepted_aliases_rule": "best allowed alias independently per metric",
        **_group_fact_rows(rows),
        "rows": rows,
    }
    return result


def _summarize_reference_groups(raw_records: list[dict], cases: list[dict]) -> dict:
    by_case = {r["case_id"]: r for r in raw_records}
    rows = []
    for case in cases:
        record = by_case.get(case["case_id"])
        if record is None:
            rows.append({"case_id": case["case_id"], "task": case["task"], "status": "missing", "metrics": None})
            continue
        rows.append(_row_answer_outcome(record, case))
    by_category = defaultdict(list)
    for row, case in zip(rows, cases):
        by_category[str(case.get("category"))].append(row)
    result = {
        "overall": _aggregate_answer_rows(rows),
        "by_category": {
            category: {"summary": _aggregate_answer_rows(members), "rows": members}
            for category, members in sorted(by_category.items())
        },
        "rows": rows,
    }
    languages = defaultdict(list)
    for row, case in zip(rows, cases):
        if case.get("language") is not None:
            languages[str(case["language"])].append(row)
    if languages:
        result["by_language"] = {
            language: _aggregate_answer_rows(members)
            for language, members in sorted(languages.items())
        }
    return result


def _summarize_historical_task(raw_records: list[dict], cases: list[dict]) -> dict:
    result = _summarize_reference_groups(raw_records, cases)
    by_case = {r["case_id"]: r for r in raw_records}
    rows_for_case = {
        row["case_id"]: row
        for row in result["rows"]
    }
    by_category_rows = defaultdict(list)
    for case in cases:
        by_category_rows[case["category"]].append(rows_for_case[case["case_id"]])
    rephrased = by_category_rows.get("rephrased", [])
    novel = by_category_rows.get("novel_fact", [])
    result["rephrased_by_fact"] = _group_fact_rows(rephrased)
    result["sft_disjoint_by_fact"] = _group_fact_rows(novel)
    result["notes"] = {
        "historical_rows": "previously exposed 150-question diagnostic set; raw base completion differs from an SFT chat reply",
        "sft_disjoint": "SFT-disjoint does not establish absence from pretraining",
    }
    return result


def summarize_completions(
    completion_cases: list[dict],
    raw_records: list[dict],
    *,
    pretraining_paragraphs,
    validation_documents,
) -> dict:
    by_case = {r["case_id"]: r for r in raw_records}
    paragraphs = _normalize_paragraphs(pretraining_paragraphs)
    controls = _normalize_validation_documents(validation_documents)
    per_case = []
    stop_counts = Counter()
    trigram_values = []
    spans = []
    control_spans = []
    control_unavailable = 0
    for case in completion_cases:
        record = by_case.get(case["case_id"])
        if record is None:
            per_case.append({"case_id": case["case_id"], "status": "missing"})
            continue
        if record["status"] != "completed":
            per_case.append(
                {
                    "case_id": case["case_id"],
                    "status": record["status"],
                    "exclusion_reason": record.get("exclusion_reason"),
                    "error_type": record.get("error_type"),
                }
            )
            continue
        shape = completion_generated_metrics(record)
        stop_counts[shape["termination"]] += 1
        if shape["repeated_trigram_fraction_available"]:
            trigram_values.append(shape["repeated_trigram_fraction"])
        overlap = verbatim_overlap_with_control(
            record.get("display_text", ""),
            pretraining_paragraphs=paragraphs,
            validation_documents=controls,
        )
        if overlap["overlap_evaluated"]:
            spans.append(overlap["pretraining_longest_span_codepoints"])
        if overlap["control_available"]:
            control_spans.append(overlap["control_longest_span_codepoints"])
        elif overlap["overlap_evaluated"]:
            control_unavailable += 1
        per_case.append(
            {
                "case_id": case["case_id"],
                "status": "completed",
                **shape,
                "verbatim_overlap": overlap,
            }
        )
    return {
        "manifest_cases": len(completion_cases),
        "completed": sum(1 for row in per_case if row["status"] == "completed"),
        "excluded": sum(1 for row in per_case if row["status"] == "excluded"),
        "technical_errors": sum(1 for row in per_case if row["status"] == "technical_error"),
        "missing": sum(1 for row in per_case if row["status"] == "missing"),
        "stop_counts": {key: stop_counts[key] for key in sorted(stop_counts)},
        "trigram_fraction_available_cases": len(trigram_values),
        "trigram_fraction_mean": statistics.mean(trigram_values) if trigram_values else None,
        "verbatim_overlap_evaluated_cases": sum(1 for row in per_case if row["status"] == "completed" and row["verbatim_overlap"]["overlap_evaluated"]),
        "verbatim_overlap_max_span_codepoints": max(spans) if spans else None,
        "verbatim_control_available_cases": len(control_spans),
        "verbatim_control_unavailable_cases": control_unavailable,
        "by_case": per_case,
    }


def compute_mechanical_summaries(
    raw_records: list[dict],
    manifest_cases: list[dict],
    *,
    validation_records: list[dict] | None = None,
    validation_status: str | None = None,
    pretraining_paragraphs=None,
    validation_documents=None,
    tokenizer_caveat: str = TOKENIZER_CAVEAT,
) -> dict:
    """Compute pure mechanical summaries from sealed raw outcomes and frozen cases."""
    _require(isinstance(raw_records, list), "raw records must be a list")
    _require(isinstance(manifest_cases, list), "manifest cases must be a list")
    case_by_id = {}
    for case in manifest_cases:
        _require(isinstance(case, dict) and isinstance(case.get("case_id"), str), "manifest case malformed")
        _require(case["case_id"] not in case_by_id, f"duplicate manifest case_id {case['case_id']}")
        case_by_id[case["case_id"]] = case
    record_by_id = {}
    for record in raw_records:
        _require(isinstance(record, dict) and isinstance(record.get("case_id"), str), "raw record malformed")
        case_id = record["case_id"]
        _require(case_id in case_by_id, f"raw record case_id {case_id} not in frozen manifest")
        _require(case_id not in record_by_id, f"duplicate raw record for case {case_id}")
        record_by_id[case_id] = record

    task_counts = Counter(case["task"] for case in manifest_cases)
    coverage_by_task = {}
    for task in sorted(task_counts):
        cases = [c for c in manifest_cases if c["task"] == task]
        statuses = Counter()
        missing = 0
        for case in cases:
            record = record_by_id.get(case["case_id"])
            if record is None:
                missing += 1
            else:
                statuses[record["status"]] += 1
        coverage_by_task[task] = {
            "manifest_cases": len(cases),
            "recorded": len(cases) - missing,
            "missing_records": missing,
            "completed": statuses["completed"],
            "excluded": statuses["excluded"],
            "technical_errors": statuses["technical_error"],
            "coverage_completed": safe_ratio(statuses["completed"], len(cases)),
        }

    completion_cases = [c for c in manifest_cases if c["task"] == "completion"]
    grammar_cases = [c for c in manifest_cases if c["task"] == "grammar"]
    pronoun_cases = [c for c in manifest_cases if c["task"] == "pronoun"]
    fact_cases = [c for c in manifest_cases if c["task"] == "fact"]
    historical_cases = [c for c in manifest_cases if c["task"] == "historical_diagnostic"]

    pronoun_summary = _summarize_reference_groups(
        [r for r in raw_records if r["task"] == "pronoun"], pronoun_cases
    )
    fact_summary = _summarize_fact_task(
        [r for r in raw_records if r["task"] == "fact"], fact_cases
    )
    historical_summary = _summarize_historical_task(
        [r for r in raw_records if r["task"] == "historical_diagnostic"], historical_cases
    )
    completions_summary = summarize_completions(
        completion_cases,
        [r for r in raw_records if r["task"] == "completion"],
        pretraining_paragraphs=pretraining_paragraphs,
        validation_documents=validation_documents,
    )

    choice_rows_by_task = defaultdict(list)
    choice_technical_errors = Counter()
    for record in raw_records:
        task = record.get("task")
        if record.get("choice_scoring_status") in ("completed", "excluded"):
            row = record.get("choice_scoring")
            if isinstance(row, dict):
                choice_rows_by_task[task].append(row)
        elif record.get("choice_scoring_status") == "technical_error" or (
            task == "grammar" and record.get("status") == "technical_error"
        ):
            choice_technical_errors[task] += 1
    choice_summary = {}
    for task in ("grammar", "pronoun"):
        rows = choice_rows_by_task.get(task, [])
        if rows or task == "grammar" or choice_technical_errors[task] or (task == "pronoun" and pronoun_cases):
            summary = summarize_scored_choice_rows(rows)
            summary["technical_error_rows"] = choice_technical_errors[task]
            choice_summary[task] = summary
    if choice_summary:
        choice_summary["component_coverage"] = {
            "grammar_manifest_cases": len(grammar_cases),
            "pronoun_manifest_cases": len(pronoun_cases),
            "grammar_scored_rows": len(choice_rows_by_task.get("grammar", [])),
            "pronoun_scored_rows": len(choice_rows_by_task.get("pronoun", [])),
            "grammar_technical_errors": choice_technical_errors["grammar"],
            "pronoun_technical_errors": choice_technical_errors["pronoun"],
        }

    validation_summary = {
        "validation_status": validation_status or ("available" if validation_records else "blocked"),
        "document_records": len(validation_records or []),
    }
    completed_docs = [r for r in (validation_records or []) if r.get("status") == "completed"]
    validation_summary["completed_documents"] = len(completed_docs)
    validation_summary["technical_error_documents"] = sum(
        1 for r in (validation_records or []) if r.get("status") == "technical_error"
    )
    if completed_docs:
        validation_summary["pooled"] = pool_validation_records(completed_docs)
        validation_summary["documents"] = [
            {
                "case_id": r.get("case_id"),
                "document_id": r.get("document_id"),
                "token_count": r.get("token_count"),
                "target_count": r.get("target_count"),
                "nll_sum": r.get("nll_sum"),
                "mean_nll": r.get("mean_nll"),
                "perplexity": r.get("perplexity"),
            }
            for r in completed_docs
        ]
    else:
        validation_summary["pooled"] = {
            "document_count": 0,
            "total_scored_targets": 0,
            "total_nll": 0.0,
            "mean_nll": None,
            "perplexity": None,
            "perplexity_unavailable": True,
            "pooling": "pooled token-level NLL over all scored targets; not an average of document perplexities",
        }

    return {
        "tokenizer_caveat": tokenizer_caveat,
        "scope_note": "Mechanical summaries only; no global understanding score, quality verdict, or improvement recommendations.",
        "coverage": {"by_task": coverage_by_task},
        "free_answers": {
            "pronoun": pronoun_summary,
            "fact": fact_summary,
            "historical_diagnostic": historical_summary,
        },
        "choice_scoring": choice_summary,
        "completions": completions_summary,
        "validation_loss": validation_summary,
        "definitions": {
            "visible_free_answer": "record.display_text excluding only the terminal document EOS",
            "raw_exact_match": "exact Unicode string equality; no whitespace or diacritic normalization",
            "normalized_exact_match": "normalize_repository(display_text) == normalize_repository(reference)",
            "token_f1": "repository token_f1 over the entire visible free answer",
            "accepted_aliases": "best allowed alias independently per metric",
            "facts": "per-wording rows, macro average by independent fact, all-wordings-correct counts",
            "repeated_trigram_fraction": (
                "over visible generated token IDs excluding only the terminal document EOS; "
                "(total trigrams - unique trigrams) / total trigrams; unavailable below three tokens"
            ),
            "verbatim_overlap": (
                "longest exact contiguous Unicode code-point span in generated continuation display text alone "
                "against each individual pretraining paragraph; no normalization; prompt text excluded; "
                "paragraphs never concatenated"
            ),
            "verbatim_control": (
                "first validation passage in frozen order whose length >= continuation code points; "
                "prefix of the same length; unavailable when no such passage exists"
            ),
            "lexical_overlap_separate": "verbatim overlap is lexical only and separate from factual recall",
            "validation_loss": "pooled token-level NLL over all scored targets; PPL = exp(total_nll / total_targets)",
        },
    }
