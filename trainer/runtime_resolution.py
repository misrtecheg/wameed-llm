"""P3 shared runtime configuration + native artifact resolution.

One path reused by every native consumer (eval_llm, serve_openai_api, eval_toolcall,
eval_understanding, convert_model). It does NOT reimplement the P1-R1 guarantees: it REUSES
resolve_committed / inspect_completion_record / tokenizer_identity / sha256_file, so a
resolution always points at the ONE certified generation and an invalid record can never fall
through to a plain file. Model dimensions are derived from validated run metadata, never from a
single global experiment. CPU, weights_only=True, strict load before any device move.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from transformers import AutoTokenizer
from model.model_wameed import WameedConfig, WameedForCausalLM
import trainer.trainer_utils as tu
from wameed.runtime.loading import resolution as ld_resolution
from wameed.runtime.loading import model_loader as ld_model_loader
from wameed.tokenization import special_tokens as _special_tokens
from wameed.tokenization import prompts as _prompts

# Reviewed special tokens; ids are resolved from the loaded tokenizer, these names validate it.
DOC_END_TOKEN = _special_tokens.DOC_END_TOKEN
TURN_END_TOKEN = _special_tokens.TURN_END_TOKEN
_DOC_END_EXPECTED_ID = _special_tokens._DOC_END_EXPECTED_ID
_TURN_END_EXPECTED_ID = _special_tokens._TURN_END_EXPECTED_ID

DOCUMENTED_EXPERIMENT = ld_resolution.DOCUMENTED_EXPERIMENT
STAGES = ld_resolution.STAGES
E_MISSING = ld_resolution.E_MISSING
E_INVALID = ld_resolution.E_INVALID
E_MIXED = ld_resolution.E_MIXED
E_DIMS = ld_resolution.E_DIMS
ResolutionError = ld_resolution.ResolutionError
Resolved = ld_resolution.Resolved
_TASK_STAGES = ld_resolution._TASK_STAGES
_norm_expected_sha = ld_resolution._norm_expected_sha
_merge_expected_digest = ld_resolution._merge_expected_digest
_is_chat_target = ld_resolution._is_chat_target
_norm_stage = ld_resolution._norm_stage
_candidate_dims = ld_resolution._candidate_dims
_check_verified_against_request = ld_resolution._check_verified_against_request


def stage_for_task_mode(task_mode, weight=None):
    return ld_resolution.stage_for_task_mode(task_mode, weight=weight)


def paths_for(save_dir, weight, hidden_size, use_moe=False):
    return ld_resolution.paths_for(save_dir, weight, hidden_size, use_moe,
                                   resolve_weight_path=tu.resolve_weight_path)


def discover_verified(save_dir, weight, expected_stage=None):
    return ld_resolution.discover_verified(
        save_dir, weight, expected_stage=expected_stage,
        inspect_completion_record=tu.inspect_completion_record)


def resolve_native(save_dir, weight, hidden_size=None, use_moe=None,
                   expected_stage=None, allow_legacy=False,
                   expected_sha256=None, expected_legacy_sha256=None):
    return ld_resolution.resolve_native(
        save_dir, weight, hidden_size=hidden_size, use_moe=use_moe,
        expected_stage=expected_stage, allow_legacy=allow_legacy,
        expected_sha256=expected_sha256,
        expected_legacy_sha256=expected_legacy_sha256,
        resolve_weight_path=tu.resolve_weight_path,
        inspect_completion_record=tu.inspect_completion_record,
        ref_path=tu._ref_path,
        sha256_file=tu.sha256_file)


validate_run_meta = ld_resolution.validate_run_meta


def config_from_record(run_meta, inference_rope_scaling=False):
    return ld_resolution.config_from_record(
        run_meta, inference_rope_scaling, config_factory=WameedConfig)


def _raise_resolution_error(exc):
    raise ResolutionError(exc.code, exc.msg) from exc.__cause__


def _resolve_special_token(tokenizer, token, label, vocab, expected_id=None):
    try:
        return _special_tokens._resolve_special_token(
            tokenizer, token, label, vocab, expected_id=expected_id)
    except _special_tokens.ResolutionError as exc:
        _raise_resolution_error(exc)


def _check_special_attr(tokenizer, attr, expected, label):
    try:
        return _special_tokens._check_special_attr(tokenizer, attr, expected, label)
    except _special_tokens.ResolutionError as exc:
        _raise_resolution_error(exc)


def resolve_special_ids(tokenizer, strict=True):
    try:
        return _special_tokens.resolve_special_ids(tokenizer, strict=strict)
    except _special_tokens.ResolutionError as exc:
        _raise_resolution_error(exc)


def chat_stop_ids(tokenizer):
    special = resolve_special_ids(tokenizer, strict=True)
    try:
        return _special_tokens.chat_stop_ids_from_special(special)
    except _special_tokens.ResolutionError as exc:
        _raise_resolution_error(exc)


def cut_after_first_stop(new_ids, stop_ids):
    return _special_tokens.cut_after_first_stop(new_ids, stop_ids)


EMPTY_REASONING_WRAPPER = _prompts.EMPTY_REASONING_WRAPPER
_MASK_BASE = _prompts._MASK_BASE
_choose_sentinel = _prompts._choose_sentinel
_mask_wrapper_strings = _prompts._mask_wrapper_strings
_mask_literal_wrappers = _prompts._mask_literal_wrappers
format_chat_input = _prompts.format_chat_input
format_pretrain_input = _prompts.format_pretrain_input
resolve_context_limit = _prompts.resolve_context_limit


def prepare_generation_inputs(tokenizer, text, max_new_tokens, *, model=None,
                              max_position_embeddings=None, device=None):
    """Tokenize a runtime prompt and validate the prompt + generation budget against the
    context limit. Refuses silently truncated prompts or a non-positive budget (E_DIMS)."""
    try:
        _prompts._validate_generation_args(text, max_new_tokens)
        limit = resolve_context_limit(tokenizer, model=model,
                                      max_position_embeddings=max_position_embeddings)
        return _prompts._validate_and_tokenize_generation_inputs(
            tokenizer, text, max_new_tokens, limit, device)
    except _special_tokens.ResolutionError as exc:
        _raise_resolution_error(exc)


def load_verified_native(save_dir, weight, *, device='cpu', tokenizer_path=None,
                         hidden_size=None, use_moe=None, expected_stage=None,
                         allow_legacy=False, strict=True, inference_rope_scaling=False,
                         require_full_sft_for_chat=True, num_hidden_layers=None,
                         num_attention_heads=None, num_key_value_heads=None,
                         expected_sha256=None, expected_legacy_sha256=None):
    """Resolve a verified generation once, derive config from its record, strict-load on CPU
    with weights_only=True, validate against the tokenizer, then move to the device. The optional
    *_layers/*_heads overrides must agree with a verified record and apply to an explicit legacy
    (unrecorded, digest-pinned) weight. Unverified chat targets are always rejected."""
    return ld_model_loader.load_verified_native(
        save_dir, weight, device=device, tokenizer_path=tokenizer_path,
        hidden_size=hidden_size, use_moe=use_moe, expected_stage=expected_stage,
        allow_legacy=allow_legacy, strict=strict,
        inference_rope_scaling=inference_rope_scaling,
        require_full_sft_for_chat=require_full_sft_for_chat,
        num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        expected_sha256=expected_sha256, expected_legacy_sha256=expected_legacy_sha256,
        default_tokenizer_path=os.path.join(_ROOT, 'model'),
        tokenizer_factory=AutoTokenizer.from_pretrained,
        config_factory=WameedConfig,
        model_factory=WameedForCausalLM,
        tokenizer_identity_fn=tu.tokenizer_identity,
        resolve_weight_path_fn=tu.resolve_weight_path,
        inspect_completion_record_fn=tu.inspect_completion_record,
        ref_path_fn=tu._ref_path,
        load_legacy_pinned_fn=tu._load_legacy_pinned,
        sha256_file_fn=tu.sha256_file,
        resume_error=tu.ResumeError,
        resolve_special_ids_fn=resolve_special_ids)
