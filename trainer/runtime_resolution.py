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

# Reviewed special tokens; ids are resolved from the loaded tokenizer, these names validate it.
DOC_END_TOKEN = '<|endoftext|>'
TURN_END_TOKEN = '<|im_end|>'
_DOC_END_EXPECTED_ID = 0
_TURN_END_EXPECTED_ID = 2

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


def _resolve_special_token(tokenizer, token, label, vocab, expected_id=None):
    """Resolve one special token strictly against the loaded tokenizer: the token must
    exist in the actual vocabulary, convert_tokens_to_ids must agree with the vocabulary
    mapping, the id must round-trip back to the same token and (when given) match the
    expected id. Missing tokens, failed lookups, unknown-token substitution and
    incompatible ids all raise E_DIMS instead of falling back to defaults."""
    if not isinstance(token, str) or not token.strip():
        raise ResolutionError(E_DIMS, '%s token is missing or not a string: %r' % (label, token))
    if token not in vocab:
        raise ResolutionError(E_DIMS, '%s token %r is not in the loaded vocabulary' % (label, token))
    vocab_id = vocab[token]
    if isinstance(vocab_id, bool) or not isinstance(vocab_id, int) or vocab_id < 0:
        raise ResolutionError(E_DIMS, '%s token %r has invalid vocabulary id %r' % (label, token, vocab_id))
    convert = getattr(tokenizer, 'convert_tokens_to_ids', None)
    if not callable(convert):
        raise ResolutionError(E_DIMS, 'tokenizer cannot convert tokens to ids for %s' % label)
    try:
        resolved = convert(token)
    except Exception as exc:
        raise ResolutionError(E_DIMS, '%s token %r lookup failed: %s' % (label, token, exc)) from exc
    if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 0:
        raise ResolutionError(E_DIMS, '%s token %r lookup returned invalid id %r' % (label, token, resolved))
    if resolved != vocab_id:
        raise ResolutionError(E_DIMS, '%s token %r resolves to id %r but vocabulary maps it to %r '
                                      '(unknown-token substitution or incompatible id lookup)'
                              % (label, token, resolved, vocab_id))
    unk_token = getattr(tokenizer, 'unk_token', None)
    unk_id = getattr(tokenizer, 'unk_token_id', None)
    if (isinstance(unk_token, str) and token != unk_token and isinstance(unk_id, int)
            and not isinstance(unk_id, bool) and resolved == unk_id):
        raise ResolutionError(E_DIMS, '%s token %r was substituted with the unknown-token id %r'
                              % (label, token, unk_id))
    to_token = getattr(tokenizer, 'convert_ids_to_tokens', None)
    if not callable(to_token):
        raise ResolutionError(E_DIMS, 'tokenizer cannot convert ids back to tokens for %s' % label)
    try:
        roundtrip = to_token(resolved)
    except Exception as exc:
        raise ResolutionError(E_DIMS, '%s id %r round-trip lookup failed: %s' % (label, resolved, exc)) from exc
    if isinstance(roundtrip, (list, tuple)):
        if len(roundtrip) != 1:
            raise ResolutionError(E_DIMS, '%s id %r round-trip returned multiple tokens' % (label, resolved))
        roundtrip = roundtrip[0]
    if roundtrip != token:
        raise ResolutionError(E_DIMS, '%s id %r round-trips to %r instead of %r'
                              % (label, resolved, roundtrip, token))
    if expected_id is not None and resolved != expected_id:
        raise ResolutionError(E_DIMS, '%s token %r resolves to id %r, expected %r'
                              % (label, token, resolved, expected_id))
    return resolved


def _check_special_attr(tokenizer, attr, expected, label):
    """Require the tokenizer attribute id to be present and agree with the verified token."""
    v = getattr(tokenizer, attr, None)
    if v is None:
        raise ResolutionError(E_DIMS, '%s (%s) is missing' % (label, attr))
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ResolutionError(E_DIMS, '%s (%s) is not a valid id: %r' % (label, attr, v))
    if expected is not None and v != expected:
        raise ResolutionError(E_DIMS, '%s (%s=%r) does not match the resolved token id %r'
                              % (label, attr, v, expected))
    return v


def resolve_special_ids(tokenizer, strict=True):
    """Resolve stop/pad ids from the LOADED tokenizer with strict validation: actual
    vocabulary membership, agreeing lookups, id round trips and matching id attributes.
    Missing tokens, failed lookups, unknown-token substitution and incompatible ids raise
    E_DIMS (no silent defaults).

    For the reviewed tokenizer the document end <|endoftext|> is id 0 and legitimately
    shares padding/unknown (pad_token_id 0), while the assistant turn end <|im_end|> is
    the distinct id 2; shared padding is preserved and the two end ids stay distinct."""
    get_vocab = getattr(tokenizer, 'get_vocab', None)
    if not callable(get_vocab):
        raise ResolutionError(E_DIMS, 'tokenizer exposes no get_vocab(); cannot verify special tokens')
    try:
        vocab = get_vocab()
    except Exception as exc:
        raise ResolutionError(E_DIMS, 'tokenizer get_vocab() failed: %s' % exc) from exc
    if not isinstance(vocab, dict) or not vocab:
        raise ResolutionError(E_DIMS, 'tokenizer vocabulary is empty or malformed')
    exp_doc = _DOC_END_EXPECTED_ID if strict else None
    exp_turn = _TURN_END_EXPECTED_ID if strict else None
    doc_end = _resolve_special_token(tokenizer, getattr(tokenizer, 'eos_token', None),
                                     'document-end', vocab, expected_id=exp_doc)
    turn_end = _resolve_special_token(tokenizer, TURN_END_TOKEN, 'assistant turn-end',
                                      vocab, expected_id=exp_turn)
    pad = _resolve_special_token(tokenizer, getattr(tokenizer, 'pad_token', None),
                                 'padding', vocab, expected_id=exp_doc if strict else None)
    if strict and pad != doc_end:
        raise ResolutionError(E_DIMS, 'padding id %r must share the document-end id %r' % (pad, doc_end))
    _check_special_attr(tokenizer, 'eos_token_id', doc_end, 'document-end')
    _check_special_attr(tokenizer, 'pad_token_id', pad, 'padding')
    if doc_end == turn_end:
        raise ResolutionError(E_DIMS, 'document-end id %r collides with assistant turn-end id %r'
                              % (doc_end, turn_end))
    bos = None
    bos_token = getattr(tokenizer, 'bos_token', None)
    if bos_token is not None:
        bos = _resolve_special_token(tokenizer, bos_token, 'bos', vocab)
        _check_special_attr(tokenizer, 'bos_token_id', bos, 'bos')
    unk = None
    unk_token = getattr(tokenizer, 'unk_token', None)
    if unk_token is not None:
        unk = _resolve_special_token(tokenizer, unk_token, 'unknown', vocab)
        _check_special_attr(tokenizer, 'unk_token_id', unk, 'unknown')
    return {
        'doc_end': doc_end, 'turn_end': turn_end, 'pad': pad,
        'bos': bos, 'unk': unk,
        'chat_stop': [doc_end, turn_end],
        'raw_stop': [doc_end],
    }


def chat_stop_ids(tokenizer):
    """Ordinary chat must stop on EITHER real end token resolved and verified from the
    LOADED tokenizer: document end <|endoftext|> (id 0) and distinct assistant turn end
    <|im_end|> (id 2). No hardcoded/default fallback: missing, failed, unknown-substituted
    or incompatible tokens/ids raise ResolutionError(E_DIMS).
    يجب التوقف على أي رمز نهاية فعلي مُتحقَّق منه من المجزّئ المحمّل دون قيم افتراضية."""
    special = resolve_special_ids(tokenizer, strict=True)
    stops = [int(special['doc_end']), int(special['turn_end'])]
    if len(stops) != 2 or stops[0] == stops[1]:
        raise ResolutionError(E_DIMS, 'chat stops must be two distinct resolved end ids: %r' % (stops,))
    return stops


def cut_after_first_stop(new_ids, stop_ids):
    """Trim the response at the FIRST stop token so nothing after the marker leaks. Accepts a
    list, tuple or a scalar stop id; when stop_ids is None the sequence is returned untouched.
    يقطع عند أول رمز توقف حتى لا يتسرب شيء بعد العلامة."""
    if stop_ids is None:
        return new_ids
    stop = {int(stop_ids)} if isinstance(stop_ids, int) else {int(s) for s in stop_ids}
    ids = new_ids.tolist()
    for i, t in enumerate(ids):
        if t in stop:
            return new_ids[:i]
    return new_ids


EMPTY_REASONING_WRAPPER = '<think>\n\n</think>\n\n'
_MASK_BASE = 'WAMEED_EMPTY_REASONING_SENTINEL_9f3a7c'


def _choose_sentinel(*roots):
    """Deterministic mask that does not collide with any supplied content/tools."""
    mask = _MASK_BASE

    def _has(obj):
        if isinstance(obj, str):
            return mask in obj
        if isinstance(obj, dict):
            return any(_has(k) or _has(v) for k, v in obj.items())
        if isinstance(obj, (list, tuple)):
            return any(_has(v) for v in obj)
        return False

    while any(_has(root) for root in roots):
        mask += '_x'
    return mask


def _mask_wrapper_strings(obj, mask):
    if isinstance(obj, str):
        return obj.replace(EMPTY_REASONING_WRAPPER, mask)
    if isinstance(obj, list):
        return [_mask_wrapper_strings(v, mask) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_mask_wrapper_strings(v, mask) for v in obj)
    if isinstance(obj, dict):
        return {k: _mask_wrapper_strings(v, mask) for k, v in obj.items()}
    return obj


def _mask_literal_wrappers(messages, tools, mask):
    """Mask literal empty-wrapper text in user/system/tool content and tools so only the
    wrappers actually emitted by the chat template are removed. Assistant content is left
    for the template's own </think> reasoning split; when reasoning_content is a string the
    template never inspects content, so it is safe to mask there too."""
    masked_messages = []
    for message in messages:
        if not isinstance(message, dict):
            masked_messages.append(message)
            continue
        role = message.get('role')
        reasoning_is_str = isinstance(message.get('reasoning_content'), str)
        new_message = {}
        for key, value in message.items():
            if key == 'role':
                new_message[key] = value
            elif key == 'content' and role == 'assistant' and not reasoning_is_str:
                new_message[key] = value
            else:
                new_message[key] = _mask_wrapper_strings(value, mask)
        masked_messages.append(new_message)
    masked_tools = _mask_wrapper_strings(tools, mask) if tools is not None else None
    return masked_messages, masked_tools


def format_chat_input(tokenizer, messages, tools=None, open_thinking=False):
    """Canonical ordinary-instruction SFT prompt: the exact assistant-turn prefix matching
    dataset/lm_dataset.py with empty reasoning wrappers removed at assistant boundaries.
    Literal wrapper text inside user/system/tool content is masked before rendering and
    restored afterwards, so it is never stripped. open_thinking=True keeps an intentional
    open <think> at the final generation prompt; tools keep the full template banner."""
    mask = _choose_sentinel(messages, tools)
    masked_messages, masked_tools = _mask_literal_wrappers(messages, tools, mask)
    kwargs = {'tokenize': False, 'add_generation_prompt': True, 'open_thinking': bool(open_thinking)}
    if masked_tools:
        kwargs['tools'] = masked_tools
    rendered = tokenizer.apply_chat_template(masked_messages, **kwargs)
    rendered = rendered.replace(EMPTY_REASONING_WRAPPER, '')
    return rendered.replace(mask, EMPTY_REASONING_WRAPPER)


def format_pretrain_input(tokenizer, text):
    """Raw continuation: document-end honoured as the stop, never a chat wrapper."""
    bos = getattr(tokenizer, 'bos_token', None) or ''
    return bos + text


def resolve_context_limit(tokenizer, model=None, max_position_embeddings=None):
    """Context limit from an explicit value, else the loaded model config, else a sensible
    tokenizer limit. Unknown/huge sentinel limits fall back to the documented 32768."""
    lim = max_position_embeddings
    if lim is None and model is not None:
        lim = getattr(getattr(model, 'config', None), 'max_position_embeddings', None)
    if lim is None:
        lim = getattr(tokenizer, 'model_max_length', None)
    if isinstance(lim, bool) or not isinstance(lim, int) or lim <= 0 or lim >= 10**12:
        lim = 32768
    return int(lim)


def prepare_generation_inputs(tokenizer, text, max_new_tokens, *, model=None,
                              max_position_embeddings=None, device=None):
    """Tokenize a runtime prompt and validate the prompt + generation budget against the
    context limit. Refuses silently truncated prompts or a non-positive budget (E_DIMS)."""
    if not isinstance(text, str) or not text:
        raise ResolutionError(E_DIMS, 'prompt text must be a non-empty string')
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ResolutionError(E_DIMS,
            'max_new_tokens must be a positive integer, got %r' % (max_new_tokens,))
    limit = resolve_context_limit(tokenizer, model=model,
                                  max_position_embeddings=max_position_embeddings)
    enc = tokenizer(text, return_tensors='pt', truncation=False)
    if enc is None or 'input_ids' not in enc:
        raise ResolutionError(E_DIMS, 'tokenizer did not return input_ids for the prompt')
    ids = enc['input_ids']
    if not torch.is_tensor(ids) or ids.dim() != 2 or ids.shape[0] != 1:
        raise ResolutionError(E_DIMS, 'unexpected tokenized prompt shape: %r'
                              % (tuple(ids.shape) if torch.is_tensor(ids) else type(ids).__name__,))
    prompt_len = int(ids.shape[1])
    if prompt_len <= 0:
        raise ResolutionError(E_DIMS, 'tokenized prompt is empty')
    if prompt_len > limit:
        raise ResolutionError(E_DIMS,
            'prompt length %d exceeds context limit %d; refusing silent truncation'
            % (prompt_len, limit))
    if prompt_len + max_new_tokens > limit:
        raise ResolutionError(E_DIMS,
            'prompt length %d + max_new_tokens %d exceeds context limit %d; refusing silent '
            'truncation of required content' % (prompt_len, max_new_tokens, limit))
    if device is not None:
        try:
            enc = enc.to(device)
        except AttributeError:
            enc = type(enc)({k: v.to(device) for k, v in enc.items()})
    return enc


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
