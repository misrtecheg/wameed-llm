"""Wameed causal-LM prediction head, shifted loss and output assembly.

Uses only the standard library, torch and sibling transformer code; the legacy
``model/model_wameed.py`` adapter wraps the structured output into the
Transformers ``MoeCausalLMOutputWithPast`` type.
"""
import torch.nn.functional as F
from torch import nn

from .transformer import WameedModel


class CausalLMOutput:
    def __init__(self, loss, aux_loss, logits, past_key_values, hidden_states):
        self.loss = loss
        self.aux_loss = aux_loss
        self.logits = logits
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states


def build_causal_lm(config):
    """Create the backbone and untied/bias-free head with the legacy init order."""
    model = WameedModel(config)
    lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    if config.tie_word_embeddings:
        model.embed_tokens.weight = lm_head.weight
    return model, lm_head


def shifted_cross_entropy(logits, labels, ignore_index=-100):
    x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
    return F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=ignore_index)


def causal_lm_forward(model, lm_head, input_ids, attention_mask=None,
                      past_key_values=None, use_cache=False, logits_to_keep=0,
                      labels=None, **kwargs):
    hidden_states, past_key_values, aux_loss = model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    logits = lm_head(hidden_states[:, slice_indices, :])
    loss = None
    if labels is not None:
        loss = shifted_cross_entropy(logits, labels, ignore_index=-100)
    return CausalLMOutput(loss=loss, aux_loss=aux_loss, logits=logits,
                          past_key_values=past_key_values, hidden_states=hidden_states)
