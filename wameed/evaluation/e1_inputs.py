"""Validation and frozen-manifest construction for E1 diagnostic inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
import re

from .e1_common import (
    E1ValidationError,
    normalize_repository,
)
from .e1_tokenizer import select_stage_records


DIAGNOSTIC_TASKS = {
    "tokenizer": 144,
    "completion": 16,
    "grammar": 24,
    "pronoun": 32,
    "fact": 16,
}
DIAGNOSTIC_TOTAL = 232
HISTORICAL_CATEGORIES = ("pronouns", "rephrased", "novel_fact")


def _require(condition: bool, message: str):
    if not condition:
        raise E1ValidationError(message)


def _require_nonempty_string(value, label: str):
    _require(isinstance(value, str) and value != "", f"{label} must be a non-empty string")


def validate_diagnostic_records(records: list[dict], *, strict_reference: bool = True) -> dict:
    """Validate the supplied diagnostic JSONL records without changing any strings."""
    _require(isinstance(records, list), "diagnostic records must be a list")
    if strict_reference:
        _require(len(records) == DIAGNOSTIC_TOTAL, f"expected {DIAGNOSTIC_TOTAL} diagnostic records")
    ids = []
    task_counts = Counter()
    for index, row in enumerate(records):
        _require(isinstance(row, dict), f"diagnostic record {index} is not an object")
        row_id = row.get("id")
        _require_nonempty_string(row_id, f"diagnostic record {index} id")
        ids.append(row_id)
        _require(row.get("split") == "diagnostic", f"diagnostic record {row_id} split must be diagnostic")
        task = row.get("task")
        _require(task in DIAGNOSTIC_TASKS, f"diagnostic record {row_id} has unknown task {task!r}")
        task_counts[task] += 1
    _require(len(set(ids)) == len(ids), "diagnostic record IDs are not unique")
    if strict_reference:
        for task, expected in DIAGNOSTIC_TASKS.items():
            _require(task_counts[task] == expected, f"task {task} count {task_counts[task]} != {expected}")

    # Tokenizer records: both stages and all category counts.
    if strict_reference:
        select_stage_records(records, "quick")
        select_stage_records(records, "extended")
    for row in records:
        if row["task"] == "tokenizer":
            _require_nonempty_string(row.get("text"), f"tokenizer record {row['id']} text")
            _require(row.get("phase") in ("quick", "extended"), f"tokenizer record {row['id']} phase invalid")
            _require(row.get("category") in {
                "msa", "egyptian", "diacritics", "clitics", "numbers_punctuation", "mixed_english"
            }, f"tokenizer record {row['id']} category invalid")

    # Completion records.
    completion_rows = [r for r in records if r["task"] == "completion"]
    if strict_reference:
        cats = Counter(r.get("category") for r in completion_rows)
        _require(cats == Counter({"msa": 8, "egyptian": 8}), f"completion categories mismatch: {dict(cats)}")
    for row in completion_rows:
        _require_nonempty_string(row.get("prompt"), f"completion record {row['id']} prompt")

    # Grammar contrast pairs.
    grammar_rows = [r for r in records if r["task"] == "grammar"]
    grammar_pairs = defaultdict(list)
    for row in grammar_rows:
        _require_nonempty_string(row.get("prompt"), f"grammar record {row['id']} prompt")
        options = row.get("options")
        _require(isinstance(options, list) and len(options) == 2, f"grammar record {row['id']} options")
        _require(all(isinstance(o, str) and o for o in options), f"grammar record {row['id']} option strings")
        _require(options[0] != options[1], f"grammar record {row['id']} options must differ")
        _require(row.get("answer") in options, f"grammar record {row['id']} answer not in options")
        _require_nonempty_string(row.get("pair_id"), f"grammar record {row['id']} pair_id")
        grammar_pairs[row["pair_id"]].append(row["id"])
    if strict_reference:
        _require(len(grammar_rows) == 24 and len(grammar_pairs) == 12, "grammar must have 24 rows in 12 pairs")
    for pair_id, members in grammar_pairs.items():
        _require(len(members) == 2, f"grammar pair {pair_id} has {len(members)} rows")

    # Pronoun families, pairs and the independent first-name rule check.
    pronoun_rows = [r for r in records if r["task"] == "pronoun"]
    pronoun_pairs = defaultdict(list)
    pronoun_families = defaultdict(list)
    for row in pronoun_rows:
        _require_nonempty_string(row.get("prompt"), f"pronoun record {row['id']} prompt")
        options = row.get("options")
        _require(isinstance(options, list) and len(options) == 2, f"pronoun record {row['id']} options")
        _require(all(isinstance(o, str) and o for o in options), f"pronoun record {row['id']} option strings")
        _require(options[0] != options[1], f"pronoun record {row['id']} options must differ")
        _require(row.get("answer") in options, f"pronoun record {row['id']} answer not in options")
        _require(row.get("first_name") in options, f"pronoun record {row['id']} first_name not in options")
        _require(row.get("category") in ("gender", "same_gender"), f"pronoun record {row['id']} category invalid")
        _require_nonempty_string(row.get("pair_id"), f"pronoun record {row['id']} pair_id")
        _require_nonempty_string(row.get("family_id"), f"pronoun record {row['id']} family_id")
        pronoun_pairs[row["pair_id"]].append(row["id"])
        pronoun_families[row["family_id"]].append(row["id"])
    if strict_reference:
        _require(len(pronoun_rows) == 32, "pronoun task must have 32 rows")
        _require(len(pronoun_families) == 8, "pronoun task must have 8 families")
        _require(len(pronoun_pairs) == 16, "pronoun task must have 16 pairs")
        cats = Counter(r.get("category") for r in pronoun_rows)
        _require(cats == Counter({"gender": 8, "same_gender": 24}), f"pronoun strata mismatch: {dict(cats)}")
    for family_id, members in pronoun_families.items():
        _require(len(members) == 4, f"pronoun family {family_id} has {len(members)} rows")
        family_pairs = {r["pair_id"] for r in pronoun_rows if r["family_id"] == family_id}
        _require(len(family_pairs) == 2, f"pronoun family {family_id} must have two pairs")
    for pair_id, members in pronoun_pairs.items():
        _require(len(members) == 2, f"pronoun pair {pair_id} has {len(members)} rows")

    first_name_stats = diagnostic_first_name_baseline(pronoun_rows)
    if strict_reference:
        _require(
            first_name_stats["first_mention_matches_first_name"] == 32,
            f"first mention does not match first_name in all authored pronoun rows: {first_name_stats}",
        )
        _require(
            first_name_stats["correct"] == 16 and first_name_stats["total"] == 32,
            f"first-name baseline must score 16/32, got {first_name_stats['correct']}/{first_name_stats['total']}",
        )

    # Factual prompts and accepted aliases.
    fact_rows = [r for r in records if r["task"] == "fact"]
    fact_groups = defaultdict(list)
    for row in fact_rows:
        _require_nonempty_string(row.get("prompt"), f"fact record {row['id']} prompt")
        _require_nonempty_string(row.get("fact_id"), f"fact record {row['id']} fact_id")
        _require("reference_topic" in row, f"fact record {row['id']} missing reference_topic")
        accepted = row.get("accepted")
        _require(isinstance(accepted, list) and accepted, f"fact record {row['id']} accepted aliases")
        _require(all(isinstance(a, str) and a for a in accepted), f"fact record {row['id']} aliases must be strings")
        fact_groups[row["fact_id"]].append(row["id"])
    if strict_reference:
        _require(len(fact_rows) == 16 and len(fact_groups) == 8, "fact task must have 16 rows in 8 fact groups")
    for fact_id, members in fact_groups.items():
        _require(len(members) == 2, f"fact group {fact_id} has {len(members)} rows")

    return {
        "total": len(records),
        "unique_ids": len(set(ids)),
        "task_counts": dict(sorted(task_counts.items())),
        "grammar_pairs": len(grammar_pairs),
        "pronoun_families": len(pronoun_families),
        "pronoun_pairs": len(pronoun_pairs),
        "pronoun_strata": dict(sorted(Counter(r["category"] for r in pronoun_rows).items())),
        "fact_groups": len(fact_groups),
        "first_name_baseline": first_name_stats,
    }


def first_mention_from_text(prompt: str, options: list[str]):
    """Return the option name mentioned first in prompt, without consulting the answer.

    Both option names must occur; an equal earliest position is an explicit tie (None).
    """
    positions = []
    for name in options:
        index = prompt.find(name)
        positions.append((index, name))
    if any(index < 0 for index, _ in positions):
        return None
    positions.sort(key=lambda item: item[0])
    if positions[0][0] == positions[1][0]:
        return None
    return positions[0][1]


def diagnostic_first_name_baseline(pronoun_rows: list[dict]) -> dict:
    """Score the simple first-mentioned-candidate rule on pronoun rows."""
    correct = 0
    first_name_matches = 0
    ties = 0
    missing = 0
    per_stratum = defaultdict(lambda: {"total": 0, "correct": 0})
    for row in pronoun_rows:
        predicted = first_mention_from_text(row["prompt"], list(row["options"]))
        if predicted is None:
            if all(name in row["prompt"] for name in row["options"]):
                ties += 1
            else:
                missing += 1
            per_stratum[row["category"]]["total"] += 1
            continue
        is_correct = predicted == row["answer"]
        correct += int(is_correct)
        if predicted == row["first_name"]:
            first_name_matches += 1
        per_stratum[row["category"]]["total"] += 1
        per_stratum[row["category"]]["correct"] += int(is_correct)
    return {
        "rule": "first option candidate name occurring earliest in prompt; no answer feature",
        "correct": correct,
        "total": len(pronoun_rows),
        "first_mention_matches_first_name": first_name_matches,
        "ties": ties,
        "missing_candidates": missing,
        "by_stratum": dict(sorted(per_stratum.items())),
    }


def build_diagnostic_cases(records: list[dict]) -> dict:
    """Build private case manifests grouped by task while preserving original IDs."""
    cases = {"completion": [], "grammar": [], "pronoun": [], "fact": []}
    for row in records:
        task = row["task"]
        if task not in cases:
            continue
        case = {
            "case_id": row["id"],
            "task": task,
            "source": "supplied_diagnostic",
            "category": row.get("category"),
            "prompt": row.get("prompt", row.get("text", "")),
        }
        if task == "completion":
            case["free_generation"] = True
            case["coherence_rated"] = True
        elif task == "grammar":
            case.update(
                {
                    "pair_id": row["pair_id"],
                    "options": list(row["options"]),
                    "reference_answer": row["answer"],
                    "register": row.get("register"),
                    "free_generation": False,
                    "choice_scoring": True,
                }
            )
        elif task == "pronoun":
            case.update(
                {
                    "pair_id": row["pair_id"],
                    "family_id": row["family_id"],
                    "options": list(row["options"]),
                    "reference_answer": row["answer"],
                    "first_name": row["first_name"],
                    "free_generation": True,
                    "choice_scoring": True,
                    "coherence_rated": False,
                }
            )
        elif task == "fact":
            case.update(
                {
                    "fact_id": row["fact_id"],
                    "accepted": list(row["accepted"]),
                    "reference_topic_private": row.get("reference_topic"),
                    "free_generation": True,
                    "coherence_rated": False,
                }
            )
        cases[task].append(case)
    return cases


def validate_historical_records(rows: list[dict], provenance: list[dict], *, strict_reference: bool = True) -> dict:
    """Validate aligned historical diagnostic instructions/responses and provenance."""
    _require(isinstance(rows, list) and isinstance(provenance, list), "historical inputs must be lists")
    if strict_reference:
        _require(len(rows) == 150 and len(provenance) == 150, "historical split must have 150 aligned rows")
    _require(len(rows) == len(provenance), "historical rows and provenance lengths differ")
    for index, (row, prov) in enumerate(zip(rows, provenance)):
        _require(isinstance(row, dict) and isinstance(prov, dict), f"historical row {index} malformed")
        _require(set(row) == {"instruction", "response"}, f"historical row {index} unexpected keys")
        _require_nonempty_string(row["instruction"], f"historical row {index} instruction")
        _require_nonempty_string(row["response"], f"historical row {index} response")
        _require(prov.get("instruction") == row["instruction"], f"historical provenance instruction mismatch at {index}")
        _require(prov.get("response") == row["response"], f"historical provenance response mismatch at {index}")
        _require(prov.get("category") in HISTORICAL_CATEGORIES, f"historical row {index} category invalid")
    cats = Counter(p["category"] for p in provenance)
    if strict_reference:
        _require(
            cats == Counter({c: 50 for c in HISTORICAL_CATEGORIES}),
            f"historical categories mismatch: {dict(cats)}",
        )
    rephrased_facts = Counter(p.get("fact_id") for p in provenance if p["category"] == "rephrased")
    novel_facts = Counter(p.get("fact_id") for p in provenance if p["category"] == "novel_fact")
    pronouns = [p for p in provenance if p["category"] == "pronouns"]
    if strict_reference:
        _require(len(rephrased_facts) == 17, f"historical rephrased facts {len(rephrased_facts)} != 17")
        _require(len(novel_facts) == 50, f"historical SFT-disjoint facts {len(novel_facts)} != 50")
        _require(all(p.get("pronoun") is not None for p in pronouns), "historical pronouns lack pronoun field")
    return {
        "total": len(rows),
        "category_counts": dict(sorted(cats.items())),
        "rephrased_fact_count": len(rephrased_facts),
        "rephrased_fact_group_sizes": dict(sorted(Counter(rephrased_facts.values()).items())),
        "sft_disjoint_fact_count": len(novel_facts),
        "pronoun_rows": len(pronouns),
    }


def _historical_language(prov: dict) -> str:
    if "language" in prov and isinstance(prov["language"], str):
        return prov["language"]
    pronoun = prov.get("pronoun")
    if isinstance(pronoun, str) and pronoun:
        return "en" if all(ord(ch) < 128 for ch in pronoun) else "ar"
    return "ar" if re.search(r"[\u0600-\u06FF]", prov.get("instruction", "")) else "en"


def build_historical_cases(rows: list[dict], provenance: list[dict]) -> list[dict]:
    """Build private historical cases with references kept outside the prompt."""
    cases = []
    for index, (row, prov) in enumerate(zip(rows, provenance)):
        metadata = {k: v for k, v in prov.items() if k not in ("instruction", "response")}
        cases.append(
            {
                "case_id": f"hist-{index + 1:03d}",
                "original_index": index,
                "task": "historical_diagnostic",
                "source": "dataset/eval_understanding.jsonl",
                "category": prov["category"],
                "language": _historical_language(prov),
                "prompt": row["instruction"],
                "reference": row["response"],
                "fact_id": prov.get("fact_id"),
                "provenance": metadata,
                "free_generation": True,
                "choice_scoring": False,
                "coherence_rated": False,
            }
        )
    return cases


def historical_text_only_baseline(
    rows: list[dict],
    provenance: list[dict],
    sft_provenance: list[dict],
    reserved_names: list[str],
    *,
    expected_counts: dict | None = None,
) -> dict:
    """Reproduce the earlier model-independent text-only comparison rule exactly.

    Title dictionary: SFT provenance rows with fam == definition, last row per title wins.
    First «quoted title» is looked up; on a miss, the earliest reserved name is returned and
    extended through the original connectors.  Empty string when no name is present.
    """
    title_response = {}
    for prov in sft_provenance:
        if prov.get("fam") == "definition":
            title = prov.get("title")
            if isinstance(title, str):
                title_response[title] = prov.get("response")
    reserved = list(reserved_names)
    connectors = [" و", " and ", ", and ", ", "]

    def predict(instruction: str):
        match = re.search(r"«([^»]+)»", instruction)
        if match and match.group(1) in title_response:
            return title_response[match.group(1)], "quoted_title"
        best = None
        for name in reserved:
            idx = instruction.find(name)
            if idx >= 0 and (best is None or idx < best[0]):
                best = (idx, name)
        if best is None:
            return "", "absent"
        idx, name = best
        out = name
        while True:
            extended = False
            for connector in connectors:
                nxt = instruction[idx + len(out):]
                if nxt.startswith(connector):
                    for other in reserved:
                        if nxt[len(connector):].startswith(other):
                            out += connector + other
                            extended = True
                            break
                if extended:
                    break
            if not extended:
                break
        return out, "reserved_name"

    by_category = defaultdict(lambda: {"total": 0, "matches": 0, "by_origin": Counter()})
    predictions = []
    for index, (row, prov) in enumerate(zip(rows, provenance)):
        pred, origin = predict(row["instruction"])
        match = normalize_repository(pred) == normalize_repository(row["response"])
        cat = prov["category"]
        by_category[cat]["total"] += 1
        by_category[cat]["matches"] += int(match)
        by_category[cat]["by_origin"][origin] += 1
        predictions.append(
            {
                "case_id": f"hist-{index + 1:03d}",
                "original_index": index,
                "category": cat,
                "fact_id": prov.get("fact_id"),
                "baseline_text": pred,
                "origin": origin,
                "normalized_match": bool(match),
            }
        )
    result = {
        "rule": {
            "title_dictionary": "sft_real_arabic.provenance fam == definition, last row per title wins",
            "quoted_title_regex": "«([^»]+)»",
            "reserved_names_source": "dataset/sft_audit.json reserved_names order",
            "connectors": connectors,
            "normalization": "scripts/eval_understanding.py normalise",
            "on_miss": "earliest reserved-name occurrence, extended through connectors",
        },
        "title_dictionary_size": len(title_response),
        "by_category": {
            cat: {
                "total": data["total"],
                "matches": data["matches"],
                "by_origin": dict(data["by_origin"]),
            }
            for cat, data in sorted(by_category.items())
        },
        "predictions": predictions,
    }
    if expected_counts is not None:
        observed = {
            cat: f"{result['by_category'][cat]['matches']}/{result['by_category'][cat]['total']}"
            for cat in HISTORICAL_CATEGORIES
        }
        if observed != expected_counts:
            raise E1ValidationError(
                f"historical text-only baseline counts {observed} != expected {expected_counts}; "
                "diagnose without tuning the rule or changing references"
            )
    return result
