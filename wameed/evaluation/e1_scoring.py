"""Alternative choice scoring and independent validation loss for E1.

Everything in this module measures an already verified model in eval mode.  No
training, sampling, chat wrapper or generation budget is involved here.  The
package never imports legacy trainer modules; callers supply the reviewed
runtime helpers through the same adapter mapping used by ``e1_runtime``.
"""

from __future__ import annotations

from collections import defaultdict
import math

import torch

from .e1_common import E1ValidationError, safe_ratio
from .e1_runtime import (
    E1_MAX_POSITION_EMBEDDINGS,
    E1_TIE_TOLERANCE_NATS,
    E1RuntimeTechnicalError,
    decode_exact,
    encode_no_special_tokens,
    require_e1_special,
    validate_adapter,
)

E1_VALIDATION_WINDOW_SIZE = 340
E1_VALIDATION_STRIDE = 170


def _resolve_special(tokenizer, adapter: dict) -> dict:
    validate_adapter(adapter)
    try:
        special = adapter["resolve_special_ids"](tokenizer, strict=True)
    except Exception as exc:
        raise E1ValidationError(f"resolve_special_ids failed: {type(exc).__name__}: {exc}") from exc
    require_e1_special(special)
    return special


def _ensure_eval_model(model) -> None:
    if getattr(model, "training", False):
        raise E1ValidationError("model must be in eval mode for E1 measurement")
    modules = getattr(model, "modules", None)
    if callable(modules):
        if any(getattr(module, "training", False) for module in modules()):
            raise E1ValidationError("a model module is in training mode")


def _model_device(model):
    params = list(model.parameters()) if callable(getattr(model, "parameters", None)) else []
    return params[0].device if params else torch.device("cpu")


def _extract_logits(output):
    if hasattr(output, "logits"):
        logits = output.logits
    elif isinstance(output, dict):
        logits = output.get("logits")
    else:
        logits = output
    if not torch.is_tensor(logits):
        raise E1RuntimeTechnicalError("model output did not contain a logits tensor")
    return logits


def build_scoring_prefix(tokenizer, adapter: dict, prompt_text: str) -> dict:
    """Build the exact raw prefix used for teacher-forced option scoring.

    The prefix is one BOS followed by the prompt tokens encoded without any added
    special tokens; no answer, reference or hint is ever included.
    """
    validate_adapter(adapter)
    if not isinstance(prompt_text, str) or prompt_text == "":
        raise E1ValidationError("scoring prompt text must be a non-empty string")
    special = _resolve_special(tokenizer, adapter)
    bos = int(special["bos"])
    try:
        formatted_text = adapter["format_pretrain_input"](tokenizer, prompt_text)
    except Exception as exc:
        raise E1ValidationError(f"format_pretrain_input failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(formatted_text, str):
        raise E1ValidationError("format_pretrain_input did not return a string")
    raw_ids = encode_no_special_tokens(tokenizer, prompt_text)
    expected_ids = [bos] + raw_ids
    formatted_ids = encode_no_special_tokens(tokenizer, formatted_text)
    if formatted_ids != expected_ids:
        raise E1ValidationError(
            "formatted scoring prefix IDs are not one BOS followed by the raw prompt tokens"
        )
    return {
        "prompt_text": prompt_text,
        "formatted_text": formatted_text,
        "prefix_ids": formatted_ids,
        "prefix_token_count": len(formatted_ids),
    }


def _ineligible_alternative(
    *,
    option_index: int,
    option_text: str,
    completion_text: str,
    prefix: dict,
    full_ids: list[int],
    prefix_exact: bool,
    target_span,
    target_ids: list[int],
    reasons: list[str],
    max_input_tokens: int,
) -> dict:
    return {
        "option_index": option_index,
        "option_text": option_text,
        "completion_text": completion_text,
        "eligible": False,
        "exclusion_reasons": reasons,
        "prefix_ids": list(prefix["prefix_ids"]),
        "prefix_token_count": prefix["prefix_token_count"],
        "prefix_exact": bool(prefix_exact),
        "boundary_merge": not bool(prefix_exact),
        "full_ids": list(full_ids),
        "full_token_count": len(full_ids),
        "max_input_tokens": max_input_tokens,
        "target_span": list(target_span) if target_span is not None else None,
        "target_ids": list(target_ids) if prefix_exact else [],
        "target_token_count": len(target_ids) if prefix_exact else 0,
        "prediction_logit_span": None,
        "per_token_log_probs": None,
        "sum_log_prob": None,
        "mean_log_prob": None,
        "evaluated": False,
    }


def score_option_alternative(
    model,
    tokenizer,
    adapter: dict,
    prompt_text: str,
    option: str,
    *,
    option_index: int = 0,
    prefix: dict | None = None,
    max_input_tokens: int = E1_MAX_POSITION_EMBEDDINGS,
) -> dict:
    """Score one option as ``formatted_prefix + " " + option`` by its target tokens only.

    The full sequence is tokenized jointly.  The prefix must be an exact initial
    segment of the full IDs; if a token merges across the prefix/option boundary the
    alternative is flagged ineligible instead of crediting context tokens.  Log
    probabilities are computed only for the option target tokens; no EOS is added
    and no generation budget is used.
    """
    if not isinstance(option, str) or option == "":
        raise E1ValidationError("option text must be a non-empty string")
    if prefix is None:
        prefix = build_scoring_prefix(tokenizer, adapter, prompt_text)
    prefix_ids = list(prefix["prefix_ids"])
    completion_text = " " + option
    full_text = prefix["formatted_text"] + completion_text
    full_ids = encode_no_special_tokens(tokenizer, full_text)
    prefix_exact = len(full_ids) >= len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids
    boundary_merge = not prefix_exact

    target_span = None
    target_ids: list[int] = []
    reasons: list[str] = []
    if prefix_exact:
        start = len(prefix_ids)
        end = len(full_ids)
        target_span = [start, end]
        target_ids = list(full_ids[start:end])
        if not target_ids:
            reasons.append("empty_target_span")
    else:
        reasons.append("boundary_merge_prefix")
    if len(full_ids) > max_input_tokens:
        reasons.append("input_exceeds_max_tokens")

    if reasons:
        return _ineligible_alternative(
            option_index=option_index,
            option_text=option,
            completion_text=completion_text,
            prefix=prefix,
            full_ids=full_ids,
            prefix_exact=prefix_exact,
            target_span=target_span,
            target_ids=target_ids,
            reasons=reasons,
            max_input_tokens=max_input_tokens,
        )

    _ensure_eval_model(model)
    start, end = target_span
    device = _model_device(model)
    input_t = torch.tensor([full_ids], dtype=torch.long, device=device)
    try:
        with torch.inference_mode():
            output = model(input_ids=input_t)
    except E1RuntimeTechnicalError:
        raise
    except Exception as exc:
        raise E1RuntimeTechnicalError(
            f"alternative scoring forward failed: {type(exc).__name__}: {exc}"
        ) from exc
    logits = _extract_logits(output)
    if logits.dim() != 3 or int(logits.shape[0]) != 1:
        raise E1RuntimeTechnicalError(f"unexpected logits shape for option scoring: {tuple(logits.shape)}")
    if int(logits.shape[1]) != len(full_ids):
        raise E1RuntimeTechnicalError("logits sequence length disagrees with joint input IDs")
    if max(target_ids) >= int(logits.shape[2]):
        raise E1RuntimeTechnicalError("target token ID is outside the model vocabulary")

    predictor_start = start - 1
    predictor_end_exclusive = end - 1
    predictor_logits = logits[0, predictor_start:predictor_end_exclusive, :]
    if int(predictor_logits.shape[0]) != len(target_ids):
        raise E1RuntimeTechnicalError("predictor slice length disagrees with target token count")
    if not bool(torch.isfinite(predictor_logits.detach()).all()):
        raise E1RuntimeTechnicalError("non-finite logits in option scoring")

    probs = torch.log_softmax(predictor_logits.double(), dim=-1)
    target_t = torch.tensor(target_ids, dtype=torch.long, device=probs.device)
    gathered = probs.gather(1, target_t.unsqueeze(-1)).squeeze(-1)
    per_token = [float(value) for value in gathered.detach().cpu().tolist()]
    if any(not math.isfinite(value) for value in per_token):
        raise E1RuntimeTechnicalError("non-finite target log probability in option scoring")
    sum_log_prob = math.fsum(per_token)
    mean_log_prob = sum_log_prob / len(per_token)

    token_strings = []
    for token_id in target_ids:
        try:
            token_strings.append(decode_exact(tokenizer, [token_id]))
        except Exception:
            token_strings.append(None)

    return {
        "option_index": option_index,
        "option_text": option,
        "completion_text": completion_text,
        "eligible": True,
        "exclusion_reasons": [],
        "prefix_ids": prefix_ids,
        "prefix_token_count": len(prefix_ids),
        "prefix_exact": True,
        "boundary_merge": False,
        "full_ids": full_ids,
        "full_token_count": len(full_ids),
        "max_input_tokens": max_input_tokens,
        "target_span": target_span,
        "target_ids": target_ids,
        "target_token_count": len(target_ids),
        "target_token_strings": token_strings,
        "prediction_logit_span": {
            "start": predictor_start,
            "end_exclusive": predictor_end_exclusive,
        },
        "per_token_log_probs": per_token,
        "sum_log_prob": sum_log_prob,
        "mean_log_prob": mean_log_prob,
        "evaluated": True,
    }


def _reference_answer(row: dict) -> str:
    if "reference_answer" in row:
        return row["reference_answer"]
    if "answer" in row:
        return row["answer"]
    raise E1ValidationError(f"choice row {row.get('case_id')!r} has no reference answer")


def score_choice_row(model, tokenizer, adapter: dict, row: dict, *, max_input_tokens: int = 340) -> dict:
    """Score both options of one grammar/pronoun row and align them to the reference."""
    if not isinstance(row, dict):
        raise E1ValidationError("choice row must be an object")
    options = row.get("options")
    if not isinstance(options, list) or len(options) != 2:
        raise E1ValidationError(f"choice row {row.get('case_id')!r} must have exactly two options")
    if any(not isinstance(option, str) or option == "" for option in options):
        raise E1ValidationError(f"choice row {row.get('case_id')!r} options must be non-empty strings")
    reference = _reference_answer(row)
    if reference not in options:
        raise E1ValidationError(f"choice row {row.get('case_id')!r} reference is not one of its options")
    reference_index = options.index(reference)
    prompt_text = row.get("prompt")
    if not isinstance(prompt_text, str) or prompt_text == "":
        raise E1ValidationError(f"choice row {row.get('case_id')!r} requires a prompt")

    prefix = build_scoring_prefix(tokenizer, adapter, prompt_text)
    alternatives = [
        score_option_alternative(
            model,
            tokenizer,
            adapter,
            prompt_text,
            option,
            option_index=index,
            prefix=prefix,
            max_input_tokens=max_input_tokens,
        )
        for index, option in enumerate(options)
    ]

    ineligible_reasons = []
    for alt in alternatives:
        for reason in alt["exclusion_reasons"]:
            ineligible_reasons.append(f"option_{alt['option_index']}:{reason}")
    eligible = all(alt["eligible"] for alt in alternatives)

    decision = None
    selected_index = None
    selected_text = None
    margin = None
    abs_margin = None
    tie = False
    correct = False
    equal_token_length = None
    length_sensitivity = None
    if eligible:
        sum0 = alternatives[0]["sum_log_prob"]
        sum1 = alternatives[1]["sum_log_prob"]
        margin = sum0 - sum1
        abs_margin = abs(margin)
        if abs_margin <= E1_TIE_TOLERANCE_NATS:
            tie = True
            decision = "tie"
        elif sum0 > sum1:
            decision = "option_0"
            selected_index = 0
            selected_text = options[0]
        else:
            decision = "option_1"
            selected_index = 1
            selected_text = options[1]
        correct = (not tie) and selected_index == reference_index
        counts = [alt["target_token_count"] for alt in alternatives]
        equal_token_length = counts[0] == counts[1]
        length_sensitivity = not equal_token_length

    return {
        "case_id": row.get("case_id"),
        "task": row.get("task"),
        "source": row.get("source"),
        "category": row.get("category"),
        "register": row.get("register"),
        "pair_id": row.get("pair_id"),
        "family_id": row.get("family_id"),
        "prompt_text": prompt_text,
        "formatted_prefix_text": prefix["formatted_text"],
        "prefix_ids": list(prefix["prefix_ids"]),
        "prefix_token_count": prefix["prefix_token_count"],
        "max_input_tokens": max_input_tokens,
        "options": list(options),
        "reference_answer": reference,
        "reference_index": reference_index,
        "alternatives": alternatives,
        "row_eligible": eligible,
        "ineligible_reasons": ineligible_reasons,
        "decision": decision,
        "selected_option_index": selected_index,
        "selected_option_text": selected_text,
        "margin_option0_minus_option1": margin,
        "abs_margin": abs_margin,
        "tie": tie,
        "tolerance_nats": E1_TIE_TOLERANCE_NATS,
        "correct": correct,
        "equal_token_length": equal_token_length,
        "length_sensitivity": length_sensitivity,
    }


def _accuracy_block(records: list[dict]) -> dict:
    eligible = [r for r in records if r["row_eligible"]]
    correct = sum(1 for r in eligible if r["correct"])
    ties = sum(1 for r in eligible if r["tie"])
    return {
        "rows": len(records),
        "eligible_rows": len(eligible),
        "ineligible_rows": len(records) - len(eligible),
        "correct": correct,
        "incorrect": len(eligible) - correct,
        "ties": ties,
        "accuracy": safe_ratio(correct, len(eligible)),
    }


def _group_summaries(records: list[dict], key_name: str) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        value = record.get(key_name)
        grouped[str(value) if value is not None else "unspecified"].append(record)
    return {key: _accuracy_block(grouped[key]) for key in sorted(grouped)}


def summarize_scored_choice_rows(scored: list[dict]) -> dict:
    """Summarize already-scored choice rows without any model access."""
    if not isinstance(scored, list):
        raise E1ValidationError("scored choice rows must be a list")
    tasks = {r.get("task") for r in scored}
    summary = {
        "row_count": len(scored),
        "task": next(iter(tasks)) if len(tasks) == 1 else "mixed",
        "tolerance_nats": E1_TIE_TOLERANCE_NATS,
        "overall": _accuracy_block(scored),
        "by_task": _group_summaries(scored, "task"),
        "by_category": _group_summaries(scored, "category"),
        "by_register": _group_summaries(scored, "register"),
    }

    eligible = [r for r in scored if r["row_eligible"]]
    equal_rows = [r for r in eligible if r["equal_token_length"]]
    summary["equal_token_length"] = {
        "eligible_rows": len(equal_rows),
        "correct": sum(1 for r in equal_rows if r["correct"]),
        "accuracy": safe_ratio(sum(1 for r in equal_rows if r["correct"]), len(equal_rows)),
        "length_sensitivity_flag_count": sum(1 for r in eligible if r["length_sensitivity"]),
        "note": (
            "Rows whose two option targets have equal token length are reported separately; "
            "rows with unequal target token lengths carry a length sensitivity flag."
        ),
    }

    # Contrast pairs: both rows must be eligible for the pair to enter paired analysis.
    pairs: dict[str, list[dict]] = defaultdict(list)
    for record in scored:
        pair_id = record.get("pair_id")
        if pair_id is not None:
            pairs[str(pair_id)].append(record)
    pair_details = []
    pairs_two = 0
    pairs_eligible = 0
    pairs_ineligible = 0
    both_correct = 0
    for pair_id in sorted(pairs):
        members = pairs[pair_id]
        two_rows = len(members) == 2
        if two_rows:
            pairs_two += 1
        pair_eligible = two_rows and all(m["row_eligible"] for m in members)
        if pair_eligible:
            pairs_eligible += 1
            correct_pair = all(m["correct"] for m in members)
            both_correct += int(correct_pair)
        elif two_rows:
            pairs_ineligible += 1
        pair_details.append(
            {
                "pair_id": pair_id,
                "row_count": len(members),
                "has_two_rows": two_rows,
                "pair_eligible": pair_eligible,
                "row_correct_count": sum(1 for m in members if m["row_eligible"] and m["correct"]),
                "both_rows_correct": bool(pair_eligible and all(m["correct"] for m in members)),
            }
        )
    summary["pairs"] = {
        "total_pair_ids": len(pairs),
        "pairs_with_two_rows": pairs_two,
        "paired_pairs_eligible": pairs_eligible,
        "pairs_excluded_ineligible": pairs_ineligible,
        "both_correct_pairs": both_correct,
        "paired_accuracy": safe_ratio(both_correct, pairs_eligible),
        "by_pair": pair_details,
    }

    family_groups: dict[str, list[dict]] = defaultdict(list)
    for record in scored:
        family_id = record.get("family_id")
        if family_id is not None:
            family_groups[str(family_id)].append(record)
    if family_groups:
        family_details = []
        families_four = 0
        families_eligible = 0
        families_all_correct = 0
        for family_id in sorted(family_groups):
            members = family_groups[family_id]
            four_rows = len(members) == 4
            if four_rows:
                families_four += 1
            fully_eligible = four_rows and all(m["row_eligible"] for m in members)
            correct_count = sum(1 for m in members if m["row_eligible"] and m["correct"])
            all_correct = fully_eligible and correct_count == 4
            if fully_eligible:
                families_eligible += 1
                families_all_correct += int(all_correct)
            family_details.append(
                {
                    "family_id": family_id,
                    "row_count": len(members),
                    "has_four_rows": four_rows,
                    "fully_eligible": fully_eligible,
                    "correct_rows": correct_count,
                    "all_four_correct": bool(all_correct),
                }
            )
        summary["families"] = {
            "total_family_ids": len(family_groups),
            "families_with_four_rows": families_four,
            "fully_eligible_families": families_eligible,
            "all_four_correct_families": families_all_correct,
            "all_four_correct_rate": safe_ratio(families_all_correct, families_eligible),
            "required_correct_for_complete_family": 4,
            "by_family": family_details,
        }

    summary["rows"] = list(scored)
    return summary


def score_choice_rows(model, tokenizer, adapter: dict, rows: list[dict], *, max_input_tokens: int = 340) -> dict:
    """Score all rows, retaining every record and reporting paired/family/strata results."""
    if not isinstance(rows, list):
        raise E1ValidationError("choice rows must be a list")
    scored = [
        score_choice_row(model, tokenizer, adapter, row, max_input_tokens=max_input_tokens)
        for row in rows
    ]
    return summarize_scored_choice_rows(scored)


def plan_validation_windows(
    token_count: int,
    *,
    window_size: int = E1_VALIDATION_WINDOW_SIZE,
    stride: int = E1_VALIDATION_STRIDE,
) -> list[dict]:
    """Plan causal windows covering tokens 1..N-1 exactly once.

    Each window feeds at most ``window_size`` tokens and scores only targets that
    were not covered by earlier windows.  A target token at position t is predicted
    by the logit at local position t - window_start - 1 inside the same window.
    """
    if not isinstance(token_count, int) or token_count < 2:
        raise E1ValidationError("validation token_count must be an integer >= 2")
    if not isinstance(window_size, int) or window_size < 2:
        raise E1ValidationError("window_size must be an integer >= 2")
    if not isinstance(stride, int) or stride < 1 or stride > window_size:
        raise E1ValidationError("stride must be between 1 and window_size")

    total_targets = token_count - 1
    windows = []
    start = 0
    covered = 0
    index = 0
    while covered < total_targets:
        end = min(start + window_size, token_count)
        score_start = max(start + 1, covered + 1)
        if score_start < end:
            predictor_local_start = score_start - start - 1
            predictor_local_end_exclusive = end - 1 - start
            count = end - score_start
            if predictor_local_start < 0 or predictor_local_end_exclusive - predictor_local_start != count:
                raise E1ValidationError("internal validation window predictor span is inconsistent")
            windows.append(
                {
                    "window_index": index,
                    "input_start": start,
                    "input_end": end,
                    "input_token_count": end - start,
                    "scored_target_start": score_start,
                    "scored_target_end": end - 1,
                    "scored_target_count": count,
                    "predictor_local_start": predictor_local_start,
                    "predictor_local_end_exclusive": predictor_local_end_exclusive,
                    "target_local_start": score_start - start,
                    "target_local_end_exclusive": end - start,
                }
            )
            covered = end - 1
            index += 1
        if end >= token_count:
            break
        start += stride
    if covered != total_targets:
        raise E1ValidationError(f"validation windows covered {covered} targets, expected {total_targets}")
    if sum(w["scored_target_count"] for w in windows) != total_targets:
        raise E1ValidationError("validation window target counts do not sum to token_count - 1")
    return windows


def tokenize_validation_document(
    tokenizer,
    adapter: dict,
    doc_text: str,
    *,
    document_index: int = 0,
    document_id: str | None = None,
) -> dict:
    """Tokenize one independent validation document once as BOS + raw text + one real EOS."""
    if not isinstance(doc_text, str) or doc_text == "":
        raise E1ValidationError("validation document text must be a non-empty string")
    special = _resolve_special(tokenizer, adapter)
    bos = int(special["bos"])
    doc_end = int(special["doc_end"])
    turn_end = int(special["turn_end"])
    raw_ids = encode_no_special_tokens(tokenizer, doc_text)
    vocab_size = len(tokenizer)
    if any(not (0 <= token_id < vocab_size) for token_id in raw_ids):
        raise E1ValidationError("validation document tokenization produced an invalid ID")
    if raw_ids and (bos in raw_ids or doc_end in raw_ids or turn_end in raw_ids):
        raise E1ValidationError("validation raw text encoded a structural special ID")
    token_ids = [bos] + raw_ids + [doc_end]
    if len(token_ids) < 2:
        raise E1ValidationError("validation document must contain at least BOS and EOS")
    if token_ids[0] != bos or token_ids[-1] != doc_end:
        raise E1ValidationError("validation document must start with BOS and end with one real EOS")
    return {
        "document_index": int(document_index),
        "document_id": document_id,
        "text_codepoint_count": len(doc_text),
        "raw_token_count": len(raw_ids),
        "token_ids": token_ids,
        "token_count": len(token_ids),
        "bos_id": bos,
        "eos_id": doc_end,
        "eos_added_as_real_target": True,
    }


def score_validation_document(
    model,
    tokenizer,
    adapter: dict,
    doc_text: str,
    *,
    document_index: int = 0,
    document_id: str | None = None,
    window_size: int = E1_VALIDATION_WINDOW_SIZE,
    stride: int = E1_VALIDATION_STRIDE,
) -> dict:
    """Score one document with overlapping causal windows, counting every new target once."""
    _ensure_eval_model(model)
    tokenized = tokenize_validation_document(
        tokenizer,
        adapter,
        doc_text,
        document_index=document_index,
        document_id=document_id,
    )
    token_ids = tokenized["token_ids"]
    token_count = tokenized["token_count"]
    windows = plan_validation_windows(token_count, window_size=window_size, stride=stride)
    device = _model_device(model)
    window_records = []
    total_targets = 0
    for window in windows:
        start = window["input_start"]
        end = window["input_end"]
        window_ids = token_ids[start:end]
        input_t = torch.tensor([window_ids], dtype=torch.long, device=device)
        try:
            with torch.inference_mode():
                output = model(input_ids=input_t)
        except E1RuntimeTechnicalError:
            raise
        except Exception as exc:
            raise E1RuntimeTechnicalError(
                f"validation loss forward failed: {type(exc).__name__}: {exc}"
            ) from exc
        logits = _extract_logits(output)
        if logits.dim() != 3 or int(logits.shape[0]) != 1:
            raise E1RuntimeTechnicalError(f"unexpected logits shape for validation loss: {tuple(logits.shape)}")
        if int(logits.shape[1]) != len(window_ids):
            raise E1RuntimeTechnicalError("logits sequence length disagrees with validation window input")
        predictor = logits[
            0,
            window["predictor_local_start"]:window["predictor_local_end_exclusive"],
            :,
        ]
        target_ids = token_ids[window["scored_target_start"]:window["scored_target_end"] + 1]
        if int(predictor.shape[0]) != len(target_ids) or int(predictor.shape[0]) != window["scored_target_count"]:
            raise E1RuntimeTechnicalError("validation predictor slice disagrees with new target count")
        if max(target_ids) >= int(logits.shape[2]):
            raise E1RuntimeTechnicalError("validation target token ID is outside the model vocabulary")
        if not bool(torch.isfinite(predictor.detach()).all()):
            raise E1RuntimeTechnicalError("non-finite logits in validation loss")
        log_probs = torch.log_softmax(predictor.double(), dim=-1)
        target_t = torch.tensor(target_ids, dtype=torch.long, device=log_probs.device)
        gathered = log_probs.gather(1, target_t.unsqueeze(-1)).squeeze(-1)
        nll_values = [-float(value) for value in gathered.detach().cpu().tolist()]
        if any(not math.isfinite(value) for value in nll_values):
            raise E1RuntimeTechnicalError("non-finite NLL in validation loss")
        nll_sum = math.fsum(nll_values)
        count = len(nll_values)
        total_targets += count
        window_records.append(
            {
                "window_index": window["window_index"],
                "input_start": start,
                "input_end": end,
                "input_token_count": window["input_token_count"],
                "scored_target_start": window["scored_target_start"],
                "scored_target_end": window["scored_target_end"],
                "scored_target_count": count,
                "new_targets_only": True,
                "predictor_local_start": window["predictor_local_start"],
                "predictor_local_end_exclusive": window["predictor_local_end_exclusive"],
                "scored_target_ids": target_ids,
                "nll_sum": nll_sum,
                "mean_nll": nll_sum / count,
            }
        )
    expected_targets = token_count - 1
    if total_targets != expected_targets:
        raise E1RuntimeTechnicalError(
            f"validation document scored {total_targets} targets, expected {expected_targets}"
        )
    doc_nll_sum = math.fsum(record["nll_sum"] for record in window_records)
    mean_nll = doc_nll_sum / total_targets
    if not math.isfinite(doc_nll_sum) or not math.isfinite(mean_nll):
        raise E1RuntimeTechnicalError("non-finite document NLL in validation loss")
    return {
        **tokenized,
        "window_size": window_size,
        "stride": stride,
        "windows": window_records,
        "expected_target_count": expected_targets,
        "target_count": total_targets,
        "nll_sum": doc_nll_sum,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
    }


def pool_validation_records(records: list[dict]) -> dict:
    """Pool token-level NLL sums/counts across documents (never average perplexities)."""
    if not isinstance(records, list):
        raise E1ValidationError("validation records must be a list")
    total_targets = 0
    nll_sums = []
    for record in records:
        count = int(record.get("target_count", 0))
        nll_sum = float(record.get("nll_sum", 0.0))
        if count < 0 or not math.isfinite(nll_sum):
            raise E1ValidationError("invalid validation record NLL or target count")
        total_targets += count
        nll_sums.append(nll_sum)
    total_nll = math.fsum(nll_sums)
    if total_targets == 0:
        return {
            "document_count": len(records),
            "total_scored_targets": 0,
            "total_nll": total_nll,
            "mean_nll": None,
            "perplexity": None,
            "perplexity_unavailable": True,
            "pooling": "pooled token-level NLL over all scored targets; not an average of document perplexities",
        }
    mean_nll = total_nll / total_targets
    return {
        "document_count": len(records),
        "total_scored_targets": total_targets,
        "total_nll": total_nll,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "perplexity_unavailable": False,
        "pooling": "pooled token-level NLL over all scored targets; not an average of document perplexities",
    }


def score_validation_documents(
    model,
    tokenizer,
    adapter: dict,
    documents: list[dict],
    *,
    window_size: int = E1_VALIDATION_WINDOW_SIZE,
    stride: int = E1_VALIDATION_STRIDE,
) -> dict:
    """Score a frozen ordered list of independent validation documents and pool targets."""
    if not isinstance(documents, list):
        raise E1ValidationError("validation documents must be a list")
    records = []
    seen_ids = set()
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise E1ValidationError("validation document must be an object")
        document_id = document.get("document_id")
        text = document.get("text")
        if not isinstance(document_id, str) or not document_id:
            raise E1ValidationError("validation document requires a non-empty document_id")
        if document_id in seen_ids:
            raise E1ValidationError(f"duplicate validation document_id {document_id}")
        seen_ids.add(document_id)
        records.append(
            score_validation_document(
                model,
                tokenizer,
                adapter,
                text,
                document_index=index,
                document_id=document_id,
                window_size=window_size,
                stride=stride,
            )
        )
    return {
        "window_size": window_size,
        "stride": stride,
        "document_count": len(records),
        "documents": records,
        "pooled": pool_validation_records(records),
    }
