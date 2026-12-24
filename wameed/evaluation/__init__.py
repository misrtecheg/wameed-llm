"""Reusable, offline evaluation helpers for the frozen E1 base-model measurement.

Modules in this package contain evaluation-only logic: input validation, deterministic
selection, tokenizer auditing, raw continuation scoring and private evidence handling.
They do not import legacy trainers or CLI scripts; the thin script adapter supplies
runtime loading and tokenization helpers explicitly.
"""
