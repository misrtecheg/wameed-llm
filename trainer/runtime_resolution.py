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


def discover_verified(save_dir, weight, expected_stage=None):
    """Find the single weight in save_dir that carries a valid completion record for the
    stage. Never picks an older / plain file when several or none qualify."""
    matches = []
    for cand in sorted(glob.glob(os.path.join(save_dir, weight + '_*.pth'))):
        if cand.endswith('_resume.pth'):
            continue
        rr = tu.inspect_completion_record(cand, expected_stage=expected_stage)
        if rr.state == 'valid':
            matches.append((cand, rr))
    if len(matches) == 1:
        return matches[0][0], matches[0][1]
    if len(matches) == 0:
        return None, None
    raise ResolutionError(E_MIXED,
        'ambiguous: %d completed generations match weight %r in %s; pass --hidden_size to disambiguate'
        % (len(matches), weight, save_dir))


def resolve_native(save_dir, weight, hidden_size=None, use_moe=False,
                   expected_stage=None, allow_legacy=False):
    """Resolve exactly one generation. A valid record wins; an invalid/unreadable record is a
    hard error (never a plain file); absent is only usable as an explicit historical path when
    allow_legacy is set. No auto-fallback to an older file when full_sft is missing."""
    stage = expected_stage if expected_stage is not None else _norm_stage(weight)
    if hidden_size is None:
        cand, rr = discover_verified(save_dir, weight, expected_stage=stage)
        if rr is not None and rr.state == 'valid':
            meta = rr.record.get('run_meta') or {}
            w_path, r_path = paths_for(save_dir, weight, meta.get('hidden_size'), meta.get('use_moe', False))
            return Resolved(True, 'valid', cand, r_path, rr.record, meta, rr.reason)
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
        w_act, r_act, _ref = tu.resolve_committed(weight_path, resume_path)
        meta = rr.record.get('run_meta') or {}
        return Resolved(True, 'valid', w_act, r_act, rr.record, meta, rr.reason)
    if rr.state in ('invalid', 'unreadable'):
        raise ResolutionError(E_INVALID,
            'completion record is %s for %s: %s; refusing to load an uncertified plain weight file'
            % (rr.state, weight_path, rr.reason))
    # absent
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


def resolve_special_ids(tokenizer, strict=True):
    """Resolve stop/pad ids from the LOADED tokenizer; validate identity against the reviewed
    tokenizer (doc end 0, turn end 2, shared with pad/unk)."""
    def _id(tok, default):
        if tok is None:
            return None
        try:
            v = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            v = None
        return v if isinstance(v, int) and v >= 0 else default
    doc_end = _id(getattr(tokenizer, 'eos_token', None), _DOC_END_EXPECTED_ID)
    turn_end = _id(TURN_END_TOKEN, _TURN_END_EXPECTED_ID)
    pad = getattr(tokenizer, 'pad_token_id', None)
    unk = getattr(tokenizer, 'unk_token_id', None)
    bos = getattr(tokenizer, 'bos_token_id', None)
    if doc_end is None:
        doc_end = _DOC_END_EXPECTED_ID
    if turn_end is None:
        turn_end = _TURN_END_EXPECTED_ID
    if strict:
        if doc_end != _DOC_END_EXPECTED_ID:
            raise ResolutionError(E_DIMS, 'doc-end token id is %r, expected %r' % (doc_end, _DOC_END_EXPECTED_ID))
        if turn_end != _TURN_END_EXPECTED_ID:
            raise ResolutionError(E_DIMS, 'assistant turn-end id is %r, expected %r' % (turn_end, _TURN_END_EXPECTED_ID))
        if pad is None or int(pad) != _DOC_END_EXPECTED_ID:
            raise ResolutionError(E_DIMS, 'padding must share the document-end id %r' % _DOC_END_EXPECTED_ID)
    return {
        'doc_end': doc_end, 'turn_end': turn_end,
        'pad': _DOC_END_EXPECTED_ID if pad is None else int(pad),
        'bos': None if bos is None else int(bos),
        'unk': None if unk is None else int(unk),
        'chat_stop': [doc_end, turn_end],
        'raw_stop': [doc_end],
    }


def chat_stop_ids(tokenizer):
    """Ordinary chat must stop on EITHER real end token: document-end (0) and assistant
    turn-end (2), resolved from the LOADED tokenizer (never a hardcoded guess). Falls back to
    the reviewed ids only when an attribute is genuinely absent.
    يجب التوقف على أي رمز نهاية فعلي: نهاية الوثيقة أو نهاية دور المساعد."""
    def _attr(name, default):
        v = getattr(tokenizer, name, None)
        return int(v) if isinstance(v, int) and v >= 0 else default
    doc_end = _attr('eos_token_id', _DOC_END_EXPECTED_ID)
    try:
        turn_end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    except Exception:
        turn_end = None
    if not isinstance(turn_end, int) or turn_end < 0:
        turn_end = _TURN_END_EXPECTED_ID
    seen, out = set(), []
    for t in (int(doc_end), int(turn_end)):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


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
    resolved = resolve_native(save_dir, weight, hidden_size=hidden_size, use_moe=use_moe,
                              expected_stage=expected_stage, allow_legacy=allow_legacy)
    if resolved.verified:
        run_meta = resolved.run_meta
        validate_run_meta(run_meta)
        lm_config = config_from_record(run_meta, inference_rope_scaling)
        rec_vocab = int(run_meta['vocab_size'])
        if rec_vocab != len(tokenizer):
            raise ResolutionError(E_DIMS,
                'record vocab %d != loaded tokenizer length %d; wrong tokenizer generation'
                % (rec_vocab, len(tokenizer)))
        rec_identity = run_meta.get('tokenizer_identity_sha256')
        now_identity = tu.tokenizer_identity(tokenizer)
        if rec_identity and rec_identity != now_identity:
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
        'tokenizer_path': tokenizer_path, 'tokenizer_identity_sha256': tu.tokenizer_identity(tokenizer),
        'vocab_size_used': lm_config.vocab_size, 'special': special,
        'chat_stop_ids': special['chat_stop'], 'raw_stop_ids': special['raw_stop'],
    }
    return model, tokenizer, info
