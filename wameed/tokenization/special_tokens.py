"""Special-token validation, document/chat stop sets and first-stop trimming.

Owns strict resolution of document/padding/turn special ids from the loaded
tokenizer, the reviewed document/chat stop sets and trimming at the first real
stop token. Standard-library only; legacy runtime adapters translate the typed
error below into the runtime resolution error without changing its contract.

التحقق الصارم من معرّفات الرموز الخاصة ورموز التوقف وقطع الاستجابة عند أول رمز توقف.
"""
DOC_END_TOKEN = '<|endoftext|>'
TURN_END_TOKEN = '<|im_end|>'
_DOC_END_EXPECTED_ID = 0
_TURN_END_EXPECTED_ID = 2
E_DIMS = 9


class ResolutionError(Exception):
    """Typed special-token validation error with the historical resolution code."""
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = int(code)
        self.msg = str(msg)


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


def chat_stop_ids_from_special(special):
    """Validate that resolved special ids carry two distinct chat end ids."""
    stops = [int(special['doc_end']), int(special['turn_end'])]
    if len(stops) != 2 or stops[0] == stops[1]:
        raise ResolutionError(E_DIMS, 'chat stops must be two distinct resolved end ids: %r' % (stops,))
    return stops


def chat_stop_ids(tokenizer):
    """Ordinary chat must stop on EITHER real end token resolved and verified from the
    LOADED tokenizer: document end <|endoftext|> (id 0) and distinct assistant turn end
    <|im_end|> (id 2). No hardcoded/default fallback: missing, failed, unknown-substituted
    or incompatible tokens/ids raise ResolutionError(E_DIMS).
    يجب التوقف على أي رمز نهاية فعلي مُتحقَّق منه من المجزّئ المحمّل دون قيم افتراضية."""
    special = resolve_special_ids(tokenizer, strict=True)
    return chat_stop_ids_from_special(special)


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
