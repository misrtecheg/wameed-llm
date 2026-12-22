"""P3 shared runtime configuration + native artifact resolution.

One path reused by every native consumer (eval_llm, serve_openai_api, eval_toolcall,
eval_understanding, convert_model). It does NOT reimplement the P1-R1 guarantees: it REUSES
resolve_committed / inspect_completion_record / tokenizer_identity / sha256_file, so a
resolution always points at the ONE certified generation and an invalid record can never fall
through to a plain file. Model dimensions are derived from validated run metadata, never from a
single global experiment. CPU, weights_only=True, strict load before any device move.
"""
import os
import re
import sys
import glob
import dataclasses

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from transformers import AutoTokenizer
from model.model_wameed import WameedConfig, WameedForCausalLM
import trainer.trainer_utils as tu

# Documented dense experiment. These are COMPATIBILITY TEST INPUTS and defaults for the
# historical (unrecorded) path only. They never overwrite a value read from a run record and
# never replace the generic model constructor defaults.
DOCUMENTED_EXPERIMENT = {
    'hidden_size': 384, 'num_hidden_layers': 6, 'num_attention_heads': 8,
    'num_key_value_heads': 4, 'vocab_size': 8192, 'max_seq_len': 340, 'use_moe': False,
}

# Reviewed special tokens; ids are resolved from the loaded tokenizer, these names validate it.
DOC_END_TOKEN = '<|endoftext|>'
TURN_END_TOKEN = '<|im_end|>'
_DOC_END_EXPECTED_ID = 0
_TURN_END_EXPECTED_ID = 2

STAGES = ('pretrain', 'full_sft')
# Contradiction / validation exit codes (distinct from the trainer resume contract).
E_MISSING = 6      # required artifact / publication missing
E_INVALID = 7      # invalid or unreadable record -> never fall through
E_MIXED = 10       # mixed / stale generation or identity mismatch
E_DIMS = 9         # config vs weights vs tokenizer contradiction


class ResolutionError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = int(code)
        self.msg = str(msg)


@dataclasses.dataclass
class Resolved:
    ok: bool
    state: str                      # valid | legacy | absent | invalid | unreadable | missing
    weight_path: str = None
    resume_path: str = None
    record: dict = None
    run_meta: dict = None
    reason: str = ''
    selection: object = None        # immutable tu.VerifiedSelection for 'valid' only

    @property
    def verified(self):
        return self.state == 'valid'


def _norm_stage(weight):
    """Map a weight name to a completion-record stage where it clearly is one."""
    if weight in STAGES:
        return weight
    return None


def paths_for(save_dir, weight, hidden_size, use_moe=False):
    weight_path = tu.resolve_weight_path(save_dir, weight, hidden_size, bool(use_moe))
    resume_path = (weight_path[:-4] + '_resume.pth') if weight_path.endswith('.pth') else weight_path + '_resume.pth'
    return weight_path, resume_path


def _candidate_dims(fname, weight):
    """Exact target-name pattern <weight>_<hidden>[_moe].pth only. Foreign, resume,
    generation and prefix-colliding names never qualify as candidates."""
    m = re.match(r'^' + re.escape(weight) + r'_(\d+)(_moe)?\.pth$', fname)
    if not m:
        return None
    return int(m.group(1)), bool(m.group(2))


def discover_verified(save_dir, weight, expected_stage=None):
    """Find the single certified weight in save_dir for the stage. Only exact target
    names are considered; a candidate whose record is invalid/unreadable is a hard
    inconsistency (never skipped), and more than one valid candidate is ambiguous.
    Never picks an older / plain file when several or none qualify."""
    matches = []
    names = sorted(os.listdir(save_dir)) if os.path.isdir(save_dir) else []
    for fname in names:
        dims = _candidate_dims(fname, weight)
        if dims is None:
            continue
        cand = os.path.join(save_dir, fname)
        rr = tu.inspect_completion_record(cand, expected_stage=expected_stage)
        if rr.state == 'valid':
            meta = rr.selection.run_meta
            if meta.get('hidden_size') is not None and int(meta['hidden_size']) != dims[0]:
                raise ResolutionError(E_DIMS,
                    'record hidden_size %r contradicts filename %r' % (meta.get('hidden_size'), fname))
            if bool(meta.get('use_moe', False)) != dims[1]:
                raise ResolutionError(E_DIMS,
                    'record use_moe %r contradicts filename %r' % (meta.get('use_moe'), fname))
            matches.append((cand, rr))
        elif rr.state in ('invalid', 'unreadable'):
            raise ResolutionError(E_INVALID,
                'completion record is %s for candidate %s: %s; refusing to fall back'
                % (rr.state, cand, rr.reason))
    if len(matches) == 1:
        return matches[0][0], matches[0][1]
    if len(matches) == 0:
        return None, None
    raise ResolutionError(E_MIXED,
        'ambiguous: %d completed generations match weight %r in %s; pass --hidden_size to disambiguate'
        % (len(matches), weight, save_dir))


def resolve_native(save_dir, weight, hidden_size=None, use_moe=False,
                   expected_stage=None, allow_legacy=False):
    """Resolve exactly one generation and expose its immutable VerifiedSelection. A valid
    record wins and is bound to the generation it certifies (never re-resolved through a
    mutable pointer/alias); an invalid/unreadable record or a committed reference without
    a record is a hard error; absent is only usable as an explicit historical path when
    allow_legacy is set. No auto-fallback to an older file when full_sft is missing."""
    stage = expected_stage if expected_stage is not None else _norm_stage(weight)
    if hidden_size is None:
        cand, rr = discover_verified(save_dir, weight, expected_stage=stage)
        if rr is not None and rr.state == 'valid':
            sel = rr.selection
            meta = sel.run_meta
            validate_run_meta(meta)
            return Resolved(True, 'valid', sel.weight_path, sel.resume_path, rr.record, meta,
                            rr.reason, selection=sel)
        # no verified record for an unknown hidden_size
        if not allow_legacy:
            raise ResolutionError(E_MISSING,
                'no verified completion record for weight %r under %s; historical weights need '
                'an explicit --hidden_size and --allow-legacy' % (weight, save_dir))
        raise ResolutionError(E_MISSING,
            'cannot resolve unrecorded weight %r without an explicit hidden_size' % weight)
    weight_path, resume_path = paths_for(save_dir, weight, hidden_size, use_moe)
    rr = tu.inspect_completion_record(weight_path, expected_stage=stage)
    if rr.state == 'valid':
        # Never consult resolve_committed / the current pointer here: load exactly the
        # certified pair bound by the record, and require explicit flags to agree with it.
        sel = rr.selection
        meta = sel.run_meta
        validate_run_meta(meta)
        if meta.get('hidden_size') is not None and int(meta['hidden_size']) != int(hidden_size):
            raise ResolutionError(E_DIMS,
                'explicit hidden_size %r contradicts certified record hidden_size %r'
                % (hidden_size, meta.get('hidden_size')))
        if bool(meta.get('use_moe', False)) != bool(use_moe):
            raise ResolutionError(E_DIMS,
                'explicit use_moe %r contradicts certified record use_moe %r'
                % (bool(use_moe), meta.get('use_moe')))
        return Resolved(True, 'valid', sel.weight_path, sel.resume_path, rr.record, meta,
                        rr.reason, selection=sel)
    if rr.state in ('invalid', 'unreadable'):
        raise ResolutionError(E_INVALID,
            'completion record is %s for %s: %s; refusing to load an uncertified plain weight file'
            % (rr.state, weight_path, rr.reason))
    # absent
    if os.path.exists(tu._ref_path(weight_path)):
        raise ResolutionError(E_INVALID,
            'target %s has a committed generation reference but no completion record '
            '(intermediate or unpublished output); refusing legacy fallback' % weight_path)
    if not allow_legacy:
        raise ResolutionError(E_MISSING,
            'no completion record for %s (intermediate or unrecorded output); pass --allow-legacy '
            'only for an explicit historical weight' % weight_path)
    if not os.path.exists(weight_path):
        raise ResolutionError(E_MISSING, 'required weight missing: %s' % weight_path)
    return Resolved(True, 'legacy', weight_path, resume_path, None, None,
                    'legacy unrecorded weight (explicit)')


def validate_run_meta(run_meta, source='run_meta'):
    req = ('hidden_size', 'num_hidden_layers', 'vocab_size', 'num_attention_heads', 'num_key_value_heads')
    for k in req:
        v = run_meta.get(k)
        if v is None:
            raise ResolutionError(E_DIMS, '%s missing required dim %r' % (source, k))
        if k == 'vocab_size' and int(v) <= 0:
            raise ResolutionError(E_DIMS, '%s has non-positive vocab_size' % source)
    return True


def config_from_record(run_meta, inference_rope_scaling=False):
    """Build a WameedConfig purely from a validated run record."""
    validate_run_meta(run_meta)
    return WameedConfig(
        hidden_size=int(run_meta['hidden_size']),
        num_hidden_layers=int(run_meta['num_hidden_layers']),
        use_moe=bool(run_meta.get('use_moe', False)),
        vocab_size=int(run_meta['vocab_size']),
        num_attention_heads=int(run_meta['num_attention_heads']),
        num_key_value_heads=int(run_meta['num_key_value_heads']),
        inference_rope_scaling=bool(inference_rope_scaling),
    )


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


def format_chat_input(tokenizer, messages, tools=None, open_thinking=False):
    """Canonical ordinary-instruction SFT prompt: the exact assistant-turn prefix, matching the
    training template. Empty reasoning wrapper follows the chat template default."""
    kwargs = {'tokenize': False, 'add_generation_prompt': True, 'open_thinking': bool(open_thinking)}
    if tools:
        kwargs['tools'] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def format_pretrain_input(tokenizer, text):
    """Raw continuation: document-end honoured as the stop, never a chat wrapper."""
    bos = getattr(tokenizer, 'bos_token', None) or ''
    return bos + text


def _validate_state_dict(state, model):
    if not isinstance(state, dict) or not state:
        raise ResolutionError(E_DIMS, 'weight payload is not a non-empty tensor dict')
    msd = model.state_dict()
    for k, v in state.items():
        if not torch.is_tensor(v):
            raise ResolutionError(E_DIMS, 'non-tensor entry %r in weight file' % k)
        if not bool(torch.isfinite(v).all()):
            raise ResolutionError(E_DIMS, 'non-finite weight in %r' % k)
        if k in msd and tuple(msd[k].shape) != tuple(v.shape):
            raise ResolutionError(E_DIMS, 'shape mismatch on %r: ckpt %s model %s' % (k, tuple(v.shape), tuple(msd[k].shape)))


def load_verified_native(save_dir, weight, *, device='cpu', tokenizer_path=None,
                         hidden_size=None, use_moe=False, expected_stage=None,
                         allow_legacy=False, strict=True, inference_rope_scaling=False,
                         require_full_sft_for_chat=True, num_hidden_layers=None,
                         num_attention_heads=None, num_key_value_heads=None):
    """Resolve a verified generation once, derive config from its record, strict-load on CPU
    with weights_only=True, validate against the tokenizer, then move to the device. The optional
    *_layers/*_heads overrides apply ONLY to an explicit legacy (unrecorded) weight; a verified
    record's dimensions always win."""
    if tokenizer_path is None:
        tokenizer_path = os.path.join(_ROOT, 'model')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    now_identity = tu.tokenizer_identity(tokenizer)
    resolved = resolve_native(save_dir, weight, hidden_size=hidden_size, use_moe=use_moe,
                              expected_stage=expected_stage, allow_legacy=allow_legacy)
    if resolved.verified:
        selection = resolved.selection
        if selection is None:
            raise ResolutionError(E_INVALID, 'verified resolution did not expose an immutable selection')
        run_meta = selection.run_meta
        validate_run_meta(run_meta)
        for label, given, key in (('num_hidden_layers', num_hidden_layers, 'num_hidden_layers'),
                                  ('num_attention_heads', num_attention_heads, 'num_attention_heads'),
                                  ('num_key_value_heads', num_key_value_heads, 'num_key_value_heads')):
            if given is not None and run_meta.get(key) is not None and int(given) != int(run_meta[key]):
                raise ResolutionError(E_DIMS,
                    'explicit %s %r contradicts certified record %s %r'
                    % (label, given, key, run_meta.get(key)))
        lm_config = config_from_record(run_meta, inference_rope_scaling)
        rec_vocab = int(run_meta['vocab_size'])
        if rec_vocab != len(tokenizer):
            raise ResolutionError(E_DIMS,
                'record vocab %d != loaded tokenizer length %d; wrong tokenizer generation'
                % (rec_vocab, len(tokenizer)))
        rec_identity = run_meta.get('tokenizer_identity_sha256')
        if not isinstance(rec_identity, str) or not rec_identity.strip():
            raise ResolutionError(E_MIXED,
                'certified record has no tokenizer identity; refusing to load with runtime '
                'tokenizer identity %s (older fingerprints are not inferred from this checkout)'
                % now_identity)
        if rec_identity != now_identity:
            raise ResolutionError(E_MIXED,
                'runtime tokenizer identity %s != certified base %s; refusing to load across '
                'tokenizer generations' % (now_identity, rec_identity))
    else:
        run_meta = None
        hist = dict(DOCUMENTED_EXPERIMENT)
        hist['hidden_size'] = int(hidden_size if hidden_size is not None
                                  else DOCUMENTED_EXPERIMENT['hidden_size'])
        if num_hidden_layers is not None:
            hist['num_hidden_layers'] = int(num_hidden_layers)
        if num_attention_heads is not None:
            hist['num_attention_heads'] = int(num_attention_heads)
        if num_key_value_heads is not None:
            hist['num_key_value_heads'] = int(num_key_value_heads)
        hist['use_moe'] = bool(use_moe)
        lm_config = WameedConfig(
            hidden_size=hist['hidden_size'], num_hidden_layers=hist['num_hidden_layers'],
            use_moe=hist['use_moe'], vocab_size=len(tokenizer),
            num_attention_heads=hist['num_attention_heads'],
            num_key_value_heads=hist['num_key_value_heads'],
            inference_rope_scaling=inference_rope_scaling,
        )
        if require_full_sft_for_chat and weight in ('full_sft', 'chat', 'reason'):
            # legacy/unrecorded weights are not certified chat-ready
            raise ResolutionError(E_MISSING,
                'weight %r is unrecorded (legacy); it cannot be treated as a chat-ready full_sft. '
                'A verified generation requires a completion record.' % weight)
    model = WameedForCausalLM(lm_config)
    if resolved.verified:
        try:
            state = selection.load_weight()
        except tu.ResumeError as exc:
            raise ResolutionError(E_MIXED,
                'certified generation changed after verification: %s' % exc.msg)
    else:
        state = torch.load(resolved.weight_path, map_location='cpu', weights_only=True)
    _validate_state_dict(state, model)
    model.load_state_dict(state, strict=strict)
    del state
    embed = model.get_input_embeddings().weight.shape[0]
    if embed != len(tokenizer):
        raise ResolutionError(E_DIMS,
            'embedding rows %d != tokenizer length %d' % (embed, len(tokenizer)))
    head = model.get_output_embeddings().weight.shape[0]
    if head != len(tokenizer):
        raise ResolutionError(E_DIMS, 'output-head rows %d != tokenizer length %d' % (head, len(tokenizer)))
    special = resolve_special_ids(tokenizer, strict=True)
    model = model.eval().to(device)
    info = {
        'resolved': resolved, 'state': resolved.state, 'verified': resolved.verified,
        'run_meta': run_meta, 'weight_path': resolved.weight_path,
        'tokenizer_path': tokenizer_path, 'tokenizer_identity_sha256': now_identity,
        'vocab_size_used': lm_config.vocab_size, 'special': special,
        'chat_stop_ids': special['chat_stop'], 'raw_stop_ids': special['raw_stop'],
    }
    if resolved.verified:
        info['selection'] = selection
        info['weight_sha256'] = selection.weight_sha256
    return model, tokenizer, info
