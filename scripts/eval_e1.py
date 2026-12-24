"""Thin runtime adapter for the frozen E1 base-model evaluation.

All evaluation-only logic lives under ``wameed.evaluation``.  This script only
supplies the reviewed runtime helpers to that package and exposes a convenience
loader using the frozen E1 base geometry.  No private paths, weight digests,
case text or model outputs are stored here; the official orchestration reads
those from the private run directory and also lives in this adapter in the
sealing step.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_runtime  # noqa: E402

E1_BASE_GEOMETRY = {
    "weight": "pretrain_real",
    "expected_stage": "pretrain",
    "hidden_size": 384,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "use_moe": False,
    "device": "cpu",
    "strict": True,
    "inference_rope_scaling": False,
    "allow_legacy": True,
}


def build_runtime_adapter() -> dict:
    """Return the reviewed runtime callables explicitly supplied to the package."""
    from trainer.runtime_resolution import (
        format_pretrain_input,
        load_verified_native,
        prepare_generation_inputs,
        resolve_special_ids,
    )
    from trainer.trainer_utils import tokenizer_identity

    adapter = {
        "load_verified_native": load_verified_native,
        "format_pretrain_input": format_pretrain_input,
        "prepare_generation_inputs": prepare_generation_inputs,
        "resolve_special_ids": resolve_special_ids,
        "tokenizer_identity": tokenizer_identity,
    }
    e1_runtime.validate_adapter(adapter)
    return adapter


def load_verified_base(
    save_dir,
    *,
    tokenizer_path,
    expected_legacy_sha256: str,
    adapter: dict | None = None,
):
    """Load the pinned legacy P0 base through the reviewed runtime with E1 geometry.

    The independent weight digest is supplied by the private run configuration;
    it is never hardcoded in tracked code.
    """
    if not isinstance(expected_legacy_sha256, str) or len(expected_legacy_sha256) != 64:
        raise ValueError("expected_legacy_sha256 must be a 64-character SHA-256 digest")
    runtime = adapter if adapter is not None else build_runtime_adapter()
    loader = runtime["load_verified_native"]
    return loader(
        save_dir,
        E1_BASE_GEOMETRY["weight"],
        device=E1_BASE_GEOMETRY["device"],
        tokenizer_path=str(tokenizer_path),
        hidden_size=E1_BASE_GEOMETRY["hidden_size"],
        use_moe=E1_BASE_GEOMETRY["use_moe"],
        expected_stage=E1_BASE_GEOMETRY["expected_stage"],
        allow_legacy=E1_BASE_GEOMETRY["allow_legacy"],
        strict=E1_BASE_GEOMETRY["strict"],
        inference_rope_scaling=E1_BASE_GEOMETRY["inference_rope_scaling"],
        num_hidden_layers=E1_BASE_GEOMETRY["num_hidden_layers"],
        num_attention_heads=E1_BASE_GEOMETRY["num_attention_heads"],
        num_key_value_heads=E1_BASE_GEOMETRY["num_key_value_heads"],
        expected_legacy_sha256=expected_legacy_sha256,
    )


def main() -> int:
    adapter = build_runtime_adapter()
    e1_runtime.validate_adapter(adapter)
    print("E1 runtime adapter verified; evaluation only, no model loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
