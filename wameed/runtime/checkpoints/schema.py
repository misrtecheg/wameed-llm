"""Checkpoint record schemas, path rules, target identity and position helpers.

This module owns the canonical error type, on-disk schema constants, path
derivation helpers, tokenizer identity, destination-target path checks and
shared position helpers used by the checkpoint runtime collaborators.
"""
import hashlib
import json
import math
import os
import re
import sys
import uuid

from wameed.storage.integrity import sha256_file
from wameed.storage.locks import checkpoint_lock_guard_path


class ResumeError(Exception):
    """Typed, redirect-safe resume/final-output error with a distinct exit code.
    خطأ استئناف نوعي برمز خروج مميز قابل للعرض عند إعادة التوجيه."""
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = int(code)
        self.msg = str(msg)


def ensure_utf8_console():
    """Force UTF-8 on stdout/stderr so non-ASCII refusal text survives Windows
    redirection instead of crashing print() under cp1252/cp437.
    يُجبر الترميز UTF-8 لتظهر رسالة الرفض عند إعادة التوجيه على Windows."""
    for _name in ('stdout', 'stderr'):
        _s = getattr(sys, _name, None)
        try:
            if _s is not None and hasattr(_s, 'reconfigure'):
                _s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass


# ---- P1-R1: completion-record schema, session, tokenizer identity, pair check ----
RECORD_SCHEMA = 'wameed.final.v1'
GENREF_SCHEMA = 'wameed.genref.v2'
GENREF_LEGACY_SCHEMA = 'wameed.genref.v1'
RESUME_FORMAT = 'wameed.resume.v2'
PARAMTRACE_SCHEMA = 'wameed.paramtrace.v1'
SPECIAL_TOKEN_ATTRS = ('bos_token', 'eos_token', 'unk_token', 'pad_token',
                       'sep_token', 'cls_token', 'mask_token', 'additional_special_tokens')
OWNER_SCHEMA = 'wameed.owner.v1'
DESTBIND_SCHEMA = 'wameed.destbind.v1'
PAYLOADBIND_SCHEMA = 'wameed.payloadbind.v1'


def new_session_id():
    """Run-scoped id created at start and preserved across resume. معرّف جلسة لكل تشغيل."""
    return uuid.uuid4().hex


TOKENIZER_IDENTITY_VERSION = 2


def _tokenizer_backend_serialization(tokenizer):
    """Deterministic in-memory serialization of the loaded backend tokenizer.

    Uses the installed backend's to_str() (native fast-tokenizer JSON: normalizer,
    pre-tokenizer, model vocabulary AND merges, post-processor, decoder, added tokens)
    and canonicalizes it so key order never affects the fingerprint. Backend identity is
    mandatory: absence, failure, empty output or unparseable/structurally-invalid JSON
    raises RuntimeError instead of being silently dropped."""
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        backend = getattr(tokenizer, '_tokenizer', None)
    if backend is None:
        raise RuntimeError('tokenizer exposes no backend tokenizer; cannot fingerprint backend serialization')
    to_str = getattr(backend, 'to_str', None)
    if not callable(to_str):
        raise RuntimeError('tokenizer backend does not support to_str(); refusing to drop backend identity')
    try:
        raw = to_str()
    except Exception as exc:
        raise RuntimeError('tokenizer backend to_str() failed: %s: %s' % (type(exc).__name__, exc)) from exc
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError('tokenizer backend to_str() returned an empty or non-string serialization')
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        raise RuntimeError('tokenizer backend serialization is not valid JSON: %s' % exc) from exc
    if not isinstance(parsed, dict) or not parsed or 'model' not in parsed:
        raise RuntimeError('tokenizer backend serialization must be a non-empty JSON object with a model section')
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def tokenizer_identity(tokenizer):
    """Fingerprint the tokenizer ACTUALLY loaded from tokenizer_path (identity v2): the
    effective token->id mapping, added tokens, special ids, the chat template and a
    deterministic canonical serialization of the loaded backend through to_str()
    (normalization / pre-tokenizer / model vocabulary + merges / post-processor).

    Two tokenizers with identical vocabularies and ids but different merges or
    normalization therefore get different digests. A missing/failing/invalid backend
    serialization raises RuntimeError; backend identity is never silently dropped.

    Older v1 fingerprints (which omitted backend serialization) never match a v2 digest:
    they are treated as an identity mismatch and refused at resume, SFT base and runtime.
    They are never migrated, reinterpreted or inferred from today's checkout.

    بصمة لهوية المجزّئ الفعلي المحمّل، تتغيّر مع تبديل الرموز وثبات حجم القاموس، وتشمل
    تسلسل الخلفية (التطبيع والدمج). البصمات القديمة لا تُطابق وتُرفض ولا تُستنتج من المستودع."""
    backend_blob = _tokenizer_backend_serialization(tokenizer)
    try:
        vocab_raw = tokenizer.get_vocab()
    except Exception as exc:
        raise RuntimeError('tokenizer get_vocab() failed: %s: %s' % (type(exc).__name__, exc)) from exc
    if not isinstance(vocab_raw, dict) or not vocab_raw:
        raise RuntimeError('tokenizer get_vocab() returned an empty or non-dict vocabulary')
    try:
        vocab = {str(k): int(v) for k, v in vocab_raw.items()}
    except Exception as exc:
        raise RuntimeError('tokenizer vocabulary mapping is malformed: %s' % exc) from exc
    try:
        length = int(len(tokenizer))
    except Exception:
        length = len(vocab)
    payload = {
        'identity_version': TOKENIZER_IDENTITY_VERSION,
        'class': type(tokenizer).__name__,
        'length': length,
        'vocab': vocab,
        'backend': backend_blob,
    }
    try:
        payload['added'] = sorted(str(t) for t in tokenizer.get_added_vocab().keys())
    except Exception:
        payload['added'] = None
    specials = {}
    for a in SPECIAL_TOKEN_ATTRS:
        v = getattr(tokenizer, a, None)
        if v is None:
            continue
        specials[a] = sorted(str(x) for x in v) if isinstance(v, (list, tuple, set)) else str(v)
    payload['special'] = specials
    try:
        payload['chat_template'] = getattr(tokenizer, 'chat_template', None)
    except Exception:
        payload['chat_template'] = None
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def record_path(weight_path):
    return os.path.splitext(weight_path)[0] + '.complete.json'


def ref_path(weight_path):
    return os.path.splitext(weight_path)[0] + '.genref.json'


def lock_path(base_path):
    return base_path + '.wlock'


def lock_guard_path(lp):
    return checkpoint_lock_guard_path(lp)


def owner_path(weight_path):
    return os.path.splitext(weight_path)[0] + '.owner.json'


def binding_path(resume_path):
    return os.path.splitext(resume_path)[0] + '.bind.json'


def resolve_base_weight_sha256(weight_path):
    return sha256_file(weight_path) if os.path.exists(weight_path) else None


def resolve_weight_path(save_dir, from_weight, hidden_size, use_moe):
    """Single, cwd-stable weight path used by BOTH the guard and the actual loader."""
    moe = '_moe' if use_moe else ''
    return os.path.join(save_dir, f'{from_weight}_{hidden_size}{moe}.pth')


def resolve_resume_path(resume_dir, weight, hidden_size, use_moe):
    moe = '_moe' if use_moe else ''
    return os.path.join(resume_dir, f'{weight}_{hidden_size}{moe}_resume.pth')


def paths_same(a, b):
    """Compare both canonical and resolved paths so symlink/drive aliases cannot
    disguise a cross-target collision."""
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return False
    try:
        if os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b)):
            return True
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def expected_update_attempts(epoch, iters, accum, step):
    """Optimizer update ATTEMPTS implied by the saved position: each finished epoch flushes
    ceil(iters/accum) groups and the current epoch has flushed ceil(step/accum).
    محاولات تحديثات المحسّن المتوقّعة عند الموضع المحفوظ."""
    per_epoch = math.ceil(iters / accum)
    return int(epoch) * per_epoch + math.ceil(step / accum)


def next_epoch_save_step(start_step, save_interval):
    """Epoch-local periodic save schedule: the next multiple of save_interval strictly
    after the already-processed start_step. A resume at 250 with interval 250 is due at
    500, never immediately at 251. / موعد الحفظ الدوري التالي ضمن الجولة الحالية."""
    interval = int(save_interval)
    return ((int(start_step) // interval) + 1) * interval


# run-scoped / record fields are intentionally NOT part of the resume identity check
RESUME_SKIP_KEYS = {'session_id', 'plan_complete', 'final_position'}


_GID_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def valid_gid(v):
    return isinstance(v, str) and bool(_GID_RE.match(v))


def valid_sha256(v):
    return isinstance(v, str) and bool(_SHA256_RE.match(v))


def valid_size(v):
    return is_int(v) and v > 0


def valid_ref_relpath(v):
    if not isinstance(v, str) or not v or '\x00' in v or os.path.isabs(v):
        return False
    if re.match(r'^[A-Za-z]:', v):
        return False
    return True


def valid_ref_position(pos):
    if not isinstance(pos, dict) or set(pos.keys()) != {'epoch', 'step'}:
        return False
    return is_int(pos.get('epoch')) and is_int(pos.get('step')) \
        and pos['epoch'] >= 0 and pos['step'] >= 0


def valid_string_list(vals):
    return isinstance(vals, list) and all(isinstance(v, str) and bool(v) for v in vals)


def valid_genref_v2(obj):
    """A modern generation reference is coherent only when every field that pins
    ownership, position, generation, destinations and artifact bytes is present and typed.
    A missing digest/size or an optional owner/position is a corrupt reference, never a
    legacy fallback. / مرجع الجيل الحديث يجب أن يكون مكتمل الحقول والأنواع."""
    if not isinstance(obj, dict) or obj.get('schema') != GENREF_SCHEMA:
        return False
    gid = obj.get('gid')
    if not valid_gid(gid):
        return False
    root = obj.get('artifacts_root')
    if not isinstance(root, str) or not root or '\x00' in root:
        return False
    for key in ('weight', 'resume'):
        ent = obj.get(key)
        if not isinstance(ent, dict):
            return False
        if not valid_ref_relpath(ent.get('relpath')):
            return False
        if not valid_sha256(ent.get('sha256')):
            return False
        if not valid_size(ent.get('bytes')):
            return False
    tgt = obj.get('target')
    if not isinstance(tgt, dict):
        return False
    if not valid_ref_relpath(tgt.get('weight')) or not valid_ref_relpath(tgt.get('resume')):
        return False
    owner = obj.get('owner_session')
    if not isinstance(owner, str) or not owner.strip():
        return False
    if not valid_ref_position(obj.get('position')):
        return False
    if not valid_string_list(obj.get('replaced_sessions')):
        return False
    owned = obj.get('owned_gids')
    if not valid_string_list(owned) or gid not in owned:
        return False
    return True


def build_run_meta(lm_config, args, stage, iters, tokenizer=None, tokenizer_json=None, data_path=None, session_id=None):
    meta = {
        'stage': stage,
        'save_weight': args.save_weight,
        'hidden_size': lm_config.hidden_size,
        'num_hidden_layers': lm_config.num_hidden_layers,
        'use_moe': bool(lm_config.use_moe),
        'vocab_size': lm_config.vocab_size,
        'num_attention_heads': getattr(lm_config, 'num_attention_heads', None),
        'num_key_value_heads': getattr(lm_config, 'num_key_value_heads', None),
        'max_seq_len': getattr(args, 'max_seq_len', None),
        'dtype': getattr(args, 'dtype', None),
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'accumulation_steps': args.accumulation_steps,
        'learning_rate': args.learning_rate,
        'warmup_ratio': getattr(args, 'warmup_ratio', None),
        'grad_clip': getattr(args, 'grad_clip', None),
        'seed': args.seed,
        'save_interval': args.save_interval,
        'iters_per_epoch': iters,
        'total_steps': int(args.epochs) * int(iters),
    }
    if session_id:
        meta['session_id'] = session_id
    if tokenizer_json and os.path.exists(tokenizer_json):
        meta['tokenizer_json_sha256'] = sha256_file(tokenizer_json)
    if data_path and os.path.exists(data_path):
        meta['data_sha256'] = sha256_file(data_path)
        try:
            with open(data_path, encoding='utf-8') as f:
                meta['data_lines'] = sum(1 for l in f if l.strip())
        except Exception:
            pass
    if tokenizer is not None:
        meta['tokenizer_actual_len'] = len(tokenizer)
        meta['tokenizer_actual_class'] = type(tokenizer).__name__
        meta['tokenizer_actual_size'] = getattr(tokenizer, 'vocab_size', None)
        # identity of the tokenizer ACTUALLY loaded from tokenizer_path (R1-D): catches a
        # same-vocab-size remap that the file digest and length alone cannot see.
        meta['tokenizer_identity_sha256'] = tokenizer_identity(tokenizer)
    val_path = getattr(args, 'val_data_path', None) or ''
    if val_path and os.path.exists(val_path):
        meta['validation_data_sha256'] = sha256_file(val_path)
        try:
            with open(val_path, encoding='utf-8') as f:
                meta['validation_data_lines'] = sum(1 for l in f if l.strip())
        except Exception:
            pass
        meta['eval_interval'] = int(getattr(args, 'eval_interval', 0) or 0)
    return meta


def assert_within_sandbox(path, root=None):
    """When WAMEED_P1_SANDBOX is set, refuse any resolved write target outside it, so a
    changed CWD can never make a test trainer write into the real project or backups.
    يمنع الكتابة خارج مساحة الاختبار حتى لو تغيّر مجلد التشغيل."""
    root = root or os.environ.get('WAMEED_P1_SANDBOX')
    if not root:
        return os.path.abspath(path)
    rp = os.path.normcase(os.path.abspath(path))
    rr = os.path.normcase(os.path.abspath(root))
    if rp != rr and not rp.startswith(rr + os.sep):
        raise ResumeError(9, f'[SANDBOX] write target escapes sandbox: {path} (root={root}) / هدف الكتابة خارج مساحة الاختبار')
    return rp
