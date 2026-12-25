"""Runtime artifact resolution, typed outcomes and configuration conflict checks.

Owns active stage mapping, explicit and discovered candidate selection, digest
conflict checks and configuration resolution for verified and explicit legacy
artifacts. Checkpoint services (weight path resolution, completion-record
inspection, reference path lookup and file hashing) are injected by the existing
composition points; this module imports no checkpoint, trainer, legacy model or
CLI code.
"""
import dataclasses
import os
import re

# Documented dense experiment. These are COMPATIBILITY TEST INPUTS and defaults for the
# historical (unrecorded) path only. They never overwrite a value read from a run record and
# never replace the generic model constructor defaults.
DOCUMENTED_EXPERIMENT = {
    'hidden_size': 384, 'num_hidden_layers': 6, 'num_attention_heads': 8,
    'num_key_value_heads': 4, 'vocab_size': 8192, 'max_seq_len': 340, 'use_moe': False,
}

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
    selection: object = None        # immutable VerifiedSelection for 'valid' only
    legacy_sha256: str = None       # digest verified for an explicit legacy weight

    @property
    def verified(self):
        return self.state == 'valid'


_TASK_STAGES = {'chat': 'full_sft', 'pretrain': 'pretrain', 'raw': 'pretrain'}


def stage_for_task_mode(task_mode, weight=None):
    """Map an explicit task mode to the completion-record stage it requires. 'auto' defers to
    the weight name (standard names only); unknown modes are rejected."""
    if task_mode is None or task_mode == 'auto':
        return None
    key = str(task_mode).strip().lower()
    if key not in _TASK_STAGES:
        raise ResolutionError(E_DIMS,
            'unknown task mode %r (expected chat, pretrain, raw or auto)' % (task_mode,))
    return _TASK_STAGES[key]


def _norm_expected_sha(value, label):
    if value is None or value == '':
        return None
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', value.strip()):
        raise ResolutionError(E_INVALID, '%s must be a 64-character hex sha256 digest' % label)
    return value.strip().lower()


def _merge_expected_digest(expected_sha256, expected_legacy_sha256):
    a = _norm_expected_sha(expected_sha256, 'expected_sha256')
    b = _norm_expected_sha(expected_legacy_sha256, 'expected_legacy_sha256')
    if a and b and a != b:
        raise ResolutionError(E_MIXED, 'conflicting expected sha256 digests supplied')
    return a or b


def _is_chat_target(stage, weight):
    return stage == 'full_sft' or (stage is None and weight in ('full_sft', 'chat', 'reason'))


def _norm_stage(weight):
    """Map a weight name to a completion-record stage where it clearly is one."""
    if weight in STAGES:
        return weight
    return None


def paths_for(save_dir, weight, hidden_size, use_moe=False, *, resolve_weight_path):
    weight_path = resolve_weight_path(save_dir, weight, hidden_size, bool(use_moe))
    resume_path = (weight_path[:-4] + '_resume.pth') if weight_path.endswith('.pth') else weight_path + '_resume.pth'
    return weight_path, resume_path


def _candidate_dims(fname, weight):
    """Exact target-name pattern <weight>_<hidden>[_moe].pth only. Foreign, resume,
    generation and prefix-colliding names never qualify as candidates."""
    m = re.match(r'^' + re.escape(weight) + r'_(\d+)(_moe)?\.pth$', fname)
    if not m:
        return None
    return int(m.group(1)), bool(m.group(2))


def discover_verified(save_dir, weight, expected_stage=None, *, inspect_completion_record):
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
        rr = inspect_completion_record(cand, expected_stage=expected_stage)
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


def _check_verified_against_request(rr, sel_meta, expected_digest, use_moe):
    sel = rr.selection
    validate_run_meta(sel_meta)
    if use_moe is not None and bool(sel_meta.get('use_moe', False)) != bool(use_moe):
        raise ResolutionError(E_DIMS,
            'explicit use_moe %r contradicts certified record use_moe %r'
            % (bool(use_moe), sel_meta.get('use_moe')))
    if expected_digest is not None and sel.weight_sha256 != expected_digest:
        raise ResolutionError(E_MIXED,
            'independently expected weight digest %s != certified %s; refusing'
            % (expected_digest, sel.weight_sha256))
    return sel


def resolve_native(save_dir, weight, hidden_size=None, use_moe=None,
                   expected_stage=None, allow_legacy=False,
                   expected_sha256=None, expected_legacy_sha256=None, *,
                   resolve_weight_path, inspect_completion_record, ref_path,
                   sha256_file):
    """Resolve exactly one generation and expose its immutable VerifiedSelection. A valid
    record wins and is bound to the generation it certifies (never re-resolved through a
    mutable pointer/alias); an invalid/unreadable record or a committed reference without
    a record is a hard error. Absent is only usable as an explicit historical RAW path when
    allow_legacy is set AND an independent expected digest is supplied; unverified chat
    targets are always rejected. No auto-fallback to an older file when full_sft is missing.
    use_moe=None means unspecified (dense/moe discovered and an ambiguity rejected)."""
    stage = expected_stage if expected_stage is not None else _norm_stage(weight)
    expected_digest = _merge_expected_digest(expected_sha256, expected_legacy_sha256)
    if hidden_size is None:
        cand, rr = discover_verified(save_dir, weight, expected_stage=stage,
                                     inspect_completion_record=inspect_completion_record)
        if rr is not None and rr.state == 'valid':
            sel = rr.selection
            meta = sel.run_meta
            _check_verified_against_request(rr, meta, expected_digest, use_moe)
            return Resolved(True, 'valid', sel.weight_path, sel.resume_path, rr.record, meta,
                            rr.reason, selection=sel)
        # no verified record for an unknown hidden_size
        if not allow_legacy:
            raise ResolutionError(E_MISSING,
                'no verified completion record for weight %r under %s; historical weights need '
                'an explicit --hidden_size and --allow-legacy' % (weight, save_dir))
        raise ResolutionError(E_MISSING,
            'cannot resolve unrecorded weight %r without an explicit hidden_size' % weight)
    flags = [False, True] if use_moe is None else [bool(use_moe)]
    valid, absent_paths, ref_present = [], [], []
    for flag in flags:
        weight_path, resume_path = paths_for(save_dir, weight, hidden_size, flag,
                                             resolve_weight_path=resolve_weight_path)
        rr = inspect_completion_record(weight_path, expected_stage=stage)
        if rr.state == 'valid':
            sel = rr.selection
            meta = sel.run_meta
            validate_run_meta(meta)
            if meta.get('hidden_size') is not None and int(meta['hidden_size']) != int(hidden_size):
                raise ResolutionError(E_DIMS,
                    'explicit hidden_size %r contradicts certified record hidden_size %r'
                    % (hidden_size, meta.get('hidden_size')))
            if bool(meta.get('use_moe', False)) != bool(flag):
                raise ResolutionError(E_DIMS,
                    'requested target use_moe %r contradicts certified record use_moe %r'
                    % (bool(flag), meta.get('use_moe')))
            if expected_digest is not None and sel.weight_sha256 != expected_digest:
                raise ResolutionError(E_MIXED,
                    'independently expected weight digest %s != certified %s; refusing'
                    % (expected_digest, sel.weight_sha256))
            valid.append((flag, weight_path, resume_path, rr))
        elif rr.state in ('invalid', 'unreadable'):
            raise ResolutionError(E_INVALID,
                'completion record is %s for %s: %s; refusing to load an uncertified plain weight file'
                % (rr.state, weight_path, rr.reason))
        else:
            if os.path.exists(ref_path(weight_path)):
                ref_present.append(weight_path)
            absent_paths.append((flag, weight_path, resume_path))
    if len(valid) > 1:
        raise ResolutionError(E_MIXED,
            'ambiguous: both dense and MoE certified generations exist for weight %r hidden %r '
            'in %s; pass --use_moe explicitly' % (weight, hidden_size, save_dir))
    if len(valid) == 1:
        _flag, weight_path, resume_path, rr = valid[0]
        sel = rr.selection
        meta = sel.run_meta
        _check_verified_against_request(rr, meta, expected_digest, use_moe)
        return Resolved(True, 'valid', sel.weight_path, sel.resume_path, rr.record, meta,
                        rr.reason, selection=sel)
    if use_moe is not None:
        # An explicitly requested dense/moe target is absent but its sibling at the same
        # hidden size carries a valid record -> the requested structure contradicts evidence.
        other_flag = not bool(use_moe)
        other_path, _other_resume = paths_for(save_dir, weight, hidden_size, other_flag,
                                              resolve_weight_path=resolve_weight_path)
        other_rr = inspect_completion_record(other_path, expected_stage=stage)
        if other_rr.state == 'valid':
            raise ResolutionError(E_DIMS,
                'explicit use_moe %r contradicts certified record use_moe %r for weight %r hidden %r'
                % (bool(use_moe), bool(other_flag), weight, hidden_size))
        if other_rr.state in ('invalid', 'unreadable'):
            raise ResolutionError(E_INVALID,
                'completion record is %s for %s: %s; refusing to fall back'
                % (other_rr.state, other_path, other_rr.reason))
    if ref_present:
        raise ResolutionError(E_INVALID,
            'target %s has a committed generation reference but no completion record '
            '(intermediate or unpublished output); refusing legacy fallback' % ref_present[0])
    if not allow_legacy:
        raise ResolutionError(E_MISSING,
            'no completion record for %s (intermediate or unrecorded output); pass --allow-legacy '
            'only for an explicit historical weight' % absent_paths[0][1])
    if _is_chat_target(stage, weight):
        raise ResolutionError(E_MISSING,
            'weight %r is unrecorded (legacy); it cannot be treated as a chat-ready full_sft. '
            'A verified generation requires a completion record.' % weight)
    if expected_digest is None:
        legacy_target = next((item[1] for item in absent_paths if os.path.exists(item[1])),
                             absent_paths[0][1])
        raise ResolutionError(E_INVALID,
            'unrecorded legacy weight %s requires an independently supplied expected sha256 digest'
            % legacy_target)
    chosen = None
    if use_moe is not None:
        chosen = next((item for item in absent_paths if item[0] == bool(use_moe)), None)
    else:
        chosen = next((item for item in absent_paths if item[0] is False and os.path.exists(item[1])), None)
        if chosen is None:
            chosen = next((item for item in absent_paths if os.path.exists(item[1])), None)
    if chosen is None or not os.path.exists(chosen[1]):
        raise ResolutionError(E_MISSING,
            'required weight missing: %s' % (absent_paths[0][1] if absent_paths else weight))
    _flag, weight_path, resume_path = chosen
    try:
        actual = sha256_file(weight_path).lower()
    except OSError as exc:
        raise ResolutionError(E_MISSING, 'required weight unreadable: %s (%s)' % (weight_path, exc))
    if actual != expected_digest:
        raise ResolutionError(E_MIXED,
            'legacy weight digest mismatch: expected %s != actual %s; refusing'
            % (expected_digest, actual))
    return Resolved(True, 'legacy', weight_path, resume_path, None, None,
                    'legacy unrecorded weight (explicit, digest verified)',
                    legacy_sha256=actual)


def validate_run_meta(run_meta, source='run_meta'):
    req = ('hidden_size', 'num_hidden_layers', 'vocab_size', 'num_attention_heads', 'num_key_value_heads')
    for k in req:
        v = run_meta.get(k)
        if v is None:
            raise ResolutionError(E_DIMS, '%s missing required dim %r' % (source, k))
        if k == 'vocab_size' and int(v) <= 0:
            raise ResolutionError(E_DIMS, '%s has non-positive vocab_size' % source)
    return True


def config_from_record(run_meta, inference_rope_scaling=False, *, config_factory):
    """Build a config from a validated run record using the injected config factory."""
    validate_run_meta(run_meta)
    return config_factory(
        hidden_size=int(run_meta['hidden_size']),
        num_hidden_layers=int(run_meta['num_hidden_layers']),
        use_moe=bool(run_meta.get('use_moe', False)),
        vocab_size=int(run_meta['vocab_size']),
        num_attention_heads=int(run_meta['num_attention_heads']),
        num_key_value_heads=int(run_meta['num_key_value_heads']),
        inference_rope_scaling=bool(inference_rope_scaling),
    )


def resolve_verified_config(run_meta, tokenizer_len, now_identity, *,
                            inference_rope_scaling=False, config_factory,
                            num_hidden_layers=None, num_attention_heads=None,
                            num_key_value_heads=None):
    """Bind a certified record to explicit layer/head overrides, the loaded tokenizer
    length and the runtime tokenizer identity, then derive the model configuration."""
    validate_run_meta(run_meta)
    for label, given, key in (('num_hidden_layers', num_hidden_layers, 'num_hidden_layers'),
                              ('num_attention_heads', num_attention_heads, 'num_attention_heads'),
                              ('num_key_value_heads', num_key_value_heads, 'num_key_value_heads')):
        if given is not None and run_meta.get(key) is not None and int(given) != int(run_meta[key]):
            raise ResolutionError(E_DIMS,
                'explicit %s %r contradicts certified record %s %r'
                % (label, given, key, run_meta.get(key)))
    lm_config = config_from_record(run_meta, inference_rope_scaling,
                                   config_factory=config_factory)
    rec_vocab = int(run_meta['vocab_size'])
    if rec_vocab != tokenizer_len:
        raise ResolutionError(E_DIMS,
            'record vocab %d != loaded tokenizer length %d; wrong tokenizer generation'
            % (rec_vocab, tokenizer_len))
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
    return lm_config


def resolve_legacy_config(weight_path, weight, tokenizer_len, *, hidden_size=None,
                          use_moe=None, expected_stage=None,
                          require_full_sft_for_chat=True, inference_rope_scaling=False,
                          config_factory, num_hidden_layers=None,
                          num_attention_heads=None, num_key_value_heads=None):
    """Derive the historical configuration for an explicit unrecorded weight from the
    documented experiment plus explicit overrides, refusing unverified chat targets."""
    hist = dict(DOCUMENTED_EXPERIMENT)
    hist['hidden_size'] = int(hidden_size if hidden_size is not None
                              else DOCUMENTED_EXPERIMENT['hidden_size'])
    if num_hidden_layers is not None:
        hist['num_hidden_layers'] = int(num_hidden_layers)
    if num_attention_heads is not None:
        hist['num_attention_heads'] = int(num_attention_heads)
    if num_key_value_heads is not None:
        hist['num_key_value_heads'] = int(num_key_value_heads)
    hist['use_moe'] = (bool(use_moe) if use_moe is not None
                       else os.path.basename(weight_path).endswith('_moe.pth'))
    lm_config = config_factory(
        hidden_size=hist['hidden_size'], num_hidden_layers=hist['num_hidden_layers'],
        use_moe=hist['use_moe'], vocab_size=tokenizer_len,
        num_attention_heads=hist['num_attention_heads'],
        num_key_value_heads=hist['num_key_value_heads'],
        inference_rope_scaling=inference_rope_scaling,
    )
    if require_full_sft_for_chat and _is_chat_target(expected_stage, weight):
        # legacy/unrecorded weights are not certified chat-ready
        raise ResolutionError(E_MISSING,
            'weight %r is unrecorded (legacy); it cannot be treated as a chat-ready full_sft. '
            'A verified generation requires a completion record.' % weight)
    return lm_config
