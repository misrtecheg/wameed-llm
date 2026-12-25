"""Packaging shim re-exporting Wameed causal-LM head and loss helpers."""
from wameed.model.causal_lm import (
    CausalLMOutput,
    build_causal_lm,
    shifted_cross_entropy,
    causal_lm_forward,
)

__all__ = [
    "CausalLMOutput",
    "build_causal_lm",
    "shifted_cross_entropy",
    "causal_lm_forward",
]
