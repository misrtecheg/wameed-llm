"""Loaded-tokenizer identity (v2) and tokenizer vocabulary sizing.

Owns the exact fingerprint of the tokenizer actually loaded: effective vocab,
added tokens, special tokens, chat template and deterministic canonical backend
serialization. Also owns the vocabulary-size helper read from a tokenizer JSON
file. This module is standard-library only and imports no project components.

بصمة المجزّئ الفعلي المحمّل (الإصدار 2): القاموس والرموز المضافة والخاصة وقالب
المحادثة وتسلسل الخلفية القانوني، إضافة إلى مساعد حجم المفردات من ملف JSON.
"""
import hashlib
import json

SPECIAL_TOKEN_ATTRS = ('bos_token', 'eos_token', 'unk_token', 'pad_token',
                       'sep_token', 'cls_token', 'mask_token', 'additional_special_tokens')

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


def load_tokenizer_vocab_size(tokenizer_json):
    """Read the vocabulary size from a ``tokenizers`` JSON file.

    The embedding table used to be built at a fixed size whatever the tokenizer
    contained, so weights and tokenizer disagreed and loading a checkpoint
    failed. The size is now read from the vocabulary file itself.
    كان حجم مصفوفة التضمين ثابتا مهما كان المجزّئ، فتختلف الأوزان عنه ويفشل
    التحميل؛ الآن يُقرأ الحجم من ملف القاموس نفسه.
    """
    with open(tokenizer_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    ids = list(data.get('model', {}).get('vocab', {}).values())
    ids += [t['id'] for t in data.get('added_tokens', []) if t.get('id') is not None]
    if not ids:
        raise ValueError(f'No vocabulary found in {tokenizer_json} / لا يوجد قاموس في {tokenizer_json}')
    return max(ids) + 1
