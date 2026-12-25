"""Shared chat/pretrain prompt formatting, literal-wrapper masking and input limits.

Owns the empty-reasoning-wrapper masking, sentinel selection, chat-template invocation
and restoration used by dataset rendering and runtime inference, plus raw pretraining
continuation, context-limit resolution and generation input validation. Dataset
stochastic augmentation and labels stay in the dataset caller.
"""
import torch

from wameed.tokenization import special_tokens as _special_tokens

EMPTY_REASONING_WRAPPER = '<think>\n\n</think>\n\n'
_ASSISTANT_HEADER = '<|im_start|>assistant\n'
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


def strip_empty_reasoning(prompt_content):
    """Remove only template-emitted empty wrappers at assistant turn boundaries.

    Literal wrapper text has been replaced by the caller's sentinel before rendering and is
    restored afterwards, so only wrappers directly after an assistant header at a message
    boundary or prompt start are removed. This is the deterministic part of dataset
    post-processing; stochastic removal decisions stay in the dataset caller."""
    marker = _ASSISTANT_HEADER + EMPTY_REASONING_WRAPPER
    if marker in prompt_content:
        boundary = '<|im_end|>\n' + marker
        while boundary in prompt_content:
            prompt_content = prompt_content.replace(
                boundary, '<|im_end|>\n' + _ASSISTANT_HEADER)
        if prompt_content.startswith(marker):
            prompt_content = _ASSISTANT_HEADER + prompt_content[len(marker):]
    return prompt_content


def _render_masked_chat(tokenizer, messages, tools, kwargs_factory, post_process):
    mask = _choose_sentinel(messages, tools)
    masked_messages, masked_tools = _mask_literal_wrappers(messages, tools, mask)
    rendered = tokenizer.apply_chat_template(
        masked_messages, **kwargs_factory(masked_tools))
    if post_process is not None:
        rendered = post_process(rendered)
    return rendered.replace(mask, EMPTY_REASONING_WRAPPER)


def render_chat_prompt(tokenizer, messages, tools=None, add_generation_prompt=False,
                       post_process=None):
    """Dataset-style masked chat rendering with the template tools argument passed through."""
    def _kwargs(masked_tools):
        return {'tokenize': False, 'add_generation_prompt': add_generation_prompt,
                'tools': masked_tools}

    return _render_masked_chat(tokenizer, messages, tools, _kwargs, post_process)


def format_chat_input(tokenizer, messages, tools=None, open_thinking=False):
    """Canonical ordinary-instruction SFT prompt: the exact assistant-turn prefix matching
    dataset/lm_dataset.py with empty reasoning wrappers removed at assistant boundaries.
    Literal wrapper text inside user/system/tool content is masked before rendering and
    restored afterwards, so it is never stripped. open_thinking=True keeps an intentional
    open <think> at the final generation prompt; tools keep the full template banner."""
    def _kwargs(masked_tools):
        kwargs = {'tokenize': False, 'add_generation_prompt': True,
                  'open_thinking': bool(open_thinking)}
        if masked_tools:
            kwargs['tools'] = masked_tools
        return kwargs

    return _render_masked_chat(
        tokenizer, messages, tools, _kwargs,
        lambda rendered: rendered.replace(EMPTY_REASONING_WRAPPER, ''))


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


def _validate_generation_args(text, max_new_tokens):
    if not isinstance(text, str) or not text:
        raise _special_tokens.ResolutionError(_special_tokens.E_DIMS,
                                              'prompt text must be a non-empty string')
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise _special_tokens.ResolutionError(
            _special_tokens.E_DIMS,
            'max_new_tokens must be a positive integer, got %r' % (max_new_tokens,))


def _validate_and_tokenize_generation_inputs(tokenizer, text, max_new_tokens, limit,
                                             device=None):
    enc = tokenizer(text, return_tensors='pt', truncation=False)
    if enc is None or 'input_ids' not in enc:
        raise _special_tokens.ResolutionError(
            _special_tokens.E_DIMS,
            'tokenizer did not return input_ids for the prompt')
    ids = enc['input_ids']
    if not torch.is_tensor(ids) or ids.dim() != 2 or ids.shape[0] != 1:
        raise _special_tokens.ResolutionError(
            _special_tokens.E_DIMS,
            'unexpected tokenized prompt shape: %r'
            % (tuple(ids.shape) if torch.is_tensor(ids) else type(ids).__name__,))
    prompt_len = int(ids.shape[1])
    if prompt_len <= 0:
        raise _special_tokens.ResolutionError(_special_tokens.E_DIMS,
                                              'tokenized prompt is empty')
    if prompt_len > limit:
        raise _special_tokens.ResolutionError(
            _special_tokens.E_DIMS,
            'prompt length %d exceeds context limit %d; refusing silent truncation'
            % (prompt_len, limit))
    if prompt_len + max_new_tokens > limit:
        raise _special_tokens.ResolutionError(
            _special_tokens.E_DIMS,
            'prompt length %d + max_new_tokens %d exceeds context limit %d; refusing silent '
            'truncation of required content' % (prompt_len, max_new_tokens, limit))
    if device is not None:
        try:
            enc = enc.to(device)
        except AttributeError:
            enc = type(enc)({k: v.to(device) for k, v in enc.items()})
    return enc


def prepare_generation_inputs(tokenizer, text, max_new_tokens, *, model=None,
                              max_position_embeddings=None, device=None):
    """Tokenize a runtime prompt and validate the prompt + generation budget against the
    context limit. Refuses silently truncated prompts or a non-positive budget (E_DIMS)."""
    _validate_generation_args(text, max_new_tokens)
    limit = resolve_context_limit(tokenizer, model=model,
                                  max_position_embeddings=max_position_embeddings)
    return _validate_and_tokenize_generation_inputs(
        tokenizer, text, max_new_tokens, limit, device)
