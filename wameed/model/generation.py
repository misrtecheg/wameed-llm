"""Wameed autoregressive decoding with cache, streaming and stop criteria.

Uses only the standard library and torch; the legacy ``model/model_wameed.py``
method forwards to :func:`generate` so callers keep the existing interface.
"""
import math

import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(model, inputs=None, attention_mask=None, max_new_tokens=8192,
             temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2,
             streamer=None, use_cache=True, num_return_sequences=1,
             do_sample=True, repetition_penalty=1.0, stopping_criteria=None,
             **kwargs):
    if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
    input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
    attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
    past_key_values = kwargs.pop("past_key_values", None)
    # eos_token_id accepts a scalar (legacy, unchanged) or a collection of stop ids so a
    # chat turn can stop on either the document-end (0) or the assistant turn-end (2).
    # يقبل eos رقمًا واحدًا (سلوك سابق دون تغيير) أو مجموعة لتتوقف على أي رمز نهاية فعلي.
    eos_list = None
    if eos_token_id is not None and not isinstance(eos_token_id, int):
        eos_list = [int(e) for e in eos_token_id]
        fill_eos = eos_list[0] if eos_list else None
    else:
        fill_eos = eos_token_id
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    if streamer: streamer.put(input_ids.cpu())
    for _ in range(max_new_tokens):
        past_len = past_key_values[0][0].shape[1] if past_key_values else 0
        outputs = model.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
        logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
        if repetition_penalty != 1.0:
            for i in range(input_ids.shape[0]):
                seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
        if do_sample and top_k > 0:
            logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
        if do_sample and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
            logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
        if fill_eos is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), fill_eos), next_token)
        input_ids = torch.cat([input_ids, next_token], dim=-1)
        past_key_values = outputs.past_key_values if use_cache else None
        if streamer: streamer.put(next_token.cpu())
        if fill_eos is not None:
            if eos_list is not None:
                finished |= torch.isin(next_token.squeeze(-1), torch.as_tensor(eos_list, device=next_token.device))
            else:
                finished |= next_token.squeeze(-1).eq(fill_eos)
            if finished.all(): break
        # The caller's own criteria (eg stop at the first full stop of a short answer).
        # This loop used to swallow stopping_criteria into forward, so a caller asking for
        # a sentence stop never got one: the token is appended first, so the '.' stays.
        # معيار الإيقاف من المستدعي: كان يُمرَّر إلى forward ضالًا فلا يعمل، والنقطة تبقى في الناتج
        if stopping_criteria is not None:
            stopped = stopping_criteria(input_ids, None)
            if isinstance(stopped, torch.Tensor): stopped = bool(stopped.all())
            if stopped: break
    if streamer: streamer.end()
    if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
    return input_ids
