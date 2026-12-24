"""Thin runtime adapter for the frozen E1 base-model evaluation.

All evaluation-only logic lives under ``wameed.evaluation``.  This script only
supplies the reviewed runtime helpers to that package and exposes a convenience
loader using the frozen E1 base geometry.  No private paths, weight digests,
case text or model outputs are stored here; the official orchestration reads
those from the private run directory and also lives in this adapter in the
sealing step.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_runtime  # noqa: E402
from wameed.evaluation.e1_common import (  # noqa: E402
    E1ValidationError,
    EXPECTED_VOCAB_SIZE,
    TOKENIZER_CAVEAT,
    ensure_existing_private_run_dir,
    read_jsonl_bytes,
    sha256_file,
)
from wameed.evaluation.e1_runtime import (  # noqa: E402
    E1_MAX_NEW_TOKENS,
    E1_MAX_POSITION_EMBEDDINGS,
    E1_PROMPT_TOKEN_LIMIT,
    E1_SEED,
    E1_TIE_TOLERANCE_NATS,
    GENERATION_SETTINGS,
    verify_weight_file,
)
from wameed.evaluation.e1_scoring import (  # noqa: E402
    E1_VALIDATION_STRIDE,
    E1_VALIDATION_WINDOW_SIZE,
)
from wameed.evaluation.e1_tokenizer import (  # noqa: E402
    audit_tokenizer_stage,
    identity_fingerprint,
    validate_loaded_tokenizer,
    verify_tokenizer_files,
)
from wameed.evaluation.e1_workflow import (  # noqa: E402
    collect_environment_info,
    finalize_evaluation,
    freeze_evaluation,
    measure_evaluation,
    read_json_file,
    reconcile_run_returns,
    verify_freeze,
    verify_pack_zip,
)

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

E1_EXPECTED_CONFIG = {
    "hidden_size": E1_BASE_GEOMETRY["hidden_size"],
    "num_hidden_layers": E1_BASE_GEOMETRY["num_hidden_layers"],
    "num_attention_heads": E1_BASE_GEOMETRY["num_attention_heads"],
    "num_key_value_heads": E1_BASE_GEOMETRY["num_key_value_heads"],
    "use_moe": E1_BASE_GEOMETRY["use_moe"],
    "inference_rope_scaling": E1_BASE_GEOMETRY["inference_rope_scaling"],
    "vocab_size": EXPECTED_VOCAB_SIZE,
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


def _require(condition: bool, message: str):
    if not condition:
        raise E1ValidationError(message)


def _is_sha256(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdefABCDEF" for char in value)
    )


def _head_blob_reader(rel: str):
    completed = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"HEAD:{rel}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout


def _private_run_dir(run_id: str) -> Path:
    _require(
        isinstance(run_id, str) and run_id not in ("", ".", "..") and "/" not in run_id and "\\" not in run_id,
        "run_id must be a single safe path segment",
    )
    return ROOT / ".local" / "reports" / "e1" / run_id


def _load_request(path) -> dict:
    target = Path(path)
    _require(target.is_file(), "private request JSON is missing")
    try:
        value = json.loads(target.read_bytes().decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise E1ValidationError(f"private request JSON is unreadable: {exc}") from exc
    _require(isinstance(value, dict), "private request must be a JSON object")
    return value


def _validate_request(request: dict, run_id: str) -> dict:
    if "run_id" in request:
        _require(request["run_id"] == run_id, "request run_id disagrees with --run-id")
    pack_zip_path = request.get("pack_zip_path")
    _require(isinstance(pack_zip_path, str) and pack_zip_path != "", "request pack_zip_path is invalid")
    expected_pack_hashes = request.get("expected_pack_hashes")
    _require(isinstance(expected_pack_hashes, dict) and expected_pack_hashes, "request expected_pack_hashes is invalid")
    for name, digest in expected_pack_hashes.items():
        _require(isinstance(name, str) and name != "", "request pack entry name is invalid")
        _require(_is_sha256(digest), f"request pack hash for {name!r} is invalid")
    diagnostic_entry = request.get("diagnostic_entry")
    _require(isinstance(diagnostic_entry, str) and diagnostic_entry != "", "request diagnostic_entry is invalid")
    tokenizer_raw = request.get("tokenizer_path")
    _require(isinstance(tokenizer_raw, str) and tokenizer_raw != "", "request tokenizer_path is invalid")
    tokenizer_dir = Path(tokenizer_raw)
    if not tokenizer_dir.is_absolute():
        tokenizer_dir = ROOT / tokenizer_dir
    tokenizer_dir = tokenizer_dir.resolve()
    _require(
        tokenizer_dir == (ROOT / "model").resolve(),
        "request tokenizer_path must resolve to the local reviewed model tokenizer directory",
    )
    _require(
        request.get("expected_config") == E1_EXPECTED_CONFIG,
        "request expected_config does not match the frozen E1 base geometry",
    )
    expected_weight = request.get("expected_weight")
    _require(isinstance(expected_weight, dict), "request expected_weight is invalid")
    save_dir_raw = expected_weight.get("save_dir")
    filename = expected_weight.get("filename")
    size_bytes = expected_weight.get("size_bytes")
    sha256 = expected_weight.get("sha256")
    _require(isinstance(save_dir_raw, str) and save_dir_raw != "", "request expected_weight.save_dir is invalid")
    _require(
        isinstance(filename, str)
        and filename not in ("", ".", "..")
        and filename == Path(filename).name
        and "resume" not in filename.lower(),
        "request expected_weight.filename must be a plain non-resume weight filename",
    )
    _require(
        isinstance(size_bytes, int) and not isinstance(size_bytes, bool) and size_bytes > 0,
        "request expected_weight.size_bytes is invalid",
    )
    _require(_is_sha256(sha256), "request expected_weight.sha256 is invalid")
    save_dir = Path(save_dir_raw)
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir
    save_dir = save_dir.resolve()
    p5_2_base = request.get("p5_2_base_commit")
    if p5_2_base is not None:
        _require(
            isinstance(p5_2_base, str) and len(p5_2_base) in (40, 64) and all(c in "0123456789abcdefABCDEF" for c in p5_2_base),
            "request p5_2_base_commit is invalid",
        )
    return {
        "pack_zip_path": pack_zip_path,
        "expected_pack_hashes": dict(expected_pack_hashes),
        "diagnostic_entry": diagnostic_entry,
        "tokenizer_path": str(tokenizer_dir),
        "expected_weight": {
            "save_dir": str(save_dir),
            "filename": filename,
            "size_bytes": size_bytes,
            "sha256": sha256.lower(),
        },
        "p5_2_base_commit": p5_2_base,
    }


def _current_code_identity(p5_2_base_commit=None) -> dict:
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout.decode("utf-8").strip()
    branch = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout.decode("utf-8").strip()
    status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout.decode("utf-8").splitlines()
    code_files = sorted(
        list((ROOT / "wameed" / "evaluation").glob("*.py")) + [ROOT / "scripts" / "eval_e1.py"],
        key=lambda item: str(item.relative_to(ROOT)).replace("\\", "/"),
    )
    files = {}
    for path in code_files:
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        files[rel] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    payload = {
        "git_head": head,
        "git_branch": branch,
        "git_status_lines": status,
        "evaluation_code_files": files,
    }
    if p5_2_base_commit is not None:
        payload["p5_2_reviewed_base_commit"] = p5_2_base_commit
    return payload


def _load_local_tokenizer(tokenizer_path: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    return tokenizer


def _validate_frozen_run_config(run_config: dict):
    expected_settings = {
        "generation_settings": dict(GENERATION_SETTINGS),
        "seed": E1_SEED,
        "max_new_tokens": E1_MAX_NEW_TOKENS,
        "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
        "prompt_token_limit": E1_PROMPT_TOKEN_LIMIT,
        "choice_max_input_tokens": E1_MAX_POSITION_EMBEDDINGS,
        "validation_window_size": E1_VALIDATION_WINDOW_SIZE,
        "validation_stride": E1_VALIDATION_STRIDE,
        "tie_tolerance_nats": E1_TIE_TOLERANCE_NATS,
        "expected_vocab_size": EXPECTED_VOCAB_SIZE,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
        "tokenizer_path": str((ROOT / "model").resolve()),
    }
    for key, expected in expected_settings.items():
        _require(run_config.get(key) == expected, f"frozen run configuration {key} drifted")
    runtime = run_config.get("runtime")
    _require(isinstance(runtime, dict), "frozen run configuration lacks runtime settings")
    _require(runtime.get("base_geometry") == E1_BASE_GEOMETRY, "frozen runtime geometry drifted")
    _require(runtime.get("expected_config") == E1_EXPECTED_CONFIG, "frozen runtime expected_config drifted")
    _require(runtime.get("tokenizer_path") == expected_settings["tokenizer_path"], "frozen runtime tokenizer_path drifted")
    _require(runtime.get("device") == "cpu", "frozen runtime device must be cpu")
    _require(runtime.get("max_position_embeddings") == E1_MAX_POSITION_EMBEDDINGS, "frozen runtime position budget drifted")
    _require(runtime.get("max_new_tokens") == E1_MAX_NEW_TOKENS, "frozen runtime generation budget drifted")
    expected_weight = runtime.get("expected_weight")
    _require(isinstance(expected_weight, dict), "frozen runtime lacks expected_weight")
    _require(isinstance(expected_weight.get("save_dir"), str) and expected_weight["save_dir"] != "", "frozen expected_weight.save_dir invalid")
    filename = expected_weight.get("filename")
    _require(
        isinstance(filename, str)
        and filename not in ("", ".", "..")
        and filename == Path(filename).name
        and "resume" not in filename.lower(),
        "frozen expected_weight.filename invalid",
    )
    _require(
        isinstance(expected_weight.get("size_bytes"), int)
        and not isinstance(expected_weight.get("size_bytes"), bool)
        and expected_weight["size_bytes"] > 0,
        "frozen expected_weight.size_bytes invalid",
    )
    _require(_is_sha256(expected_weight.get("sha256")), "frozen expected_weight.sha256 invalid")


def _verify_frozen_code_identity(run_config: dict):
    frozen_identity = run_config.get("code_identity")
    _require(isinstance(frozen_identity, dict), "frozen run configuration lacks code_identity")
    current = _current_code_identity()
    _require(current["git_head"] == frozen_identity.get("git_head"), "evaluator Git HEAD changed since freeze")
    _require(current["git_branch"] == frozen_identity.get("git_branch"), "evaluator Git branch changed since freeze")
    _require(
        current["evaluation_code_files"] == frozen_identity.get("evaluation_code_files"),
        "evaluation code files changed since freeze",
    )


def _command_freeze(args) -> int:
    run_id = args.run_id
    run_dir = _private_run_dir(run_id)
    ensure_existing_private_run_dir(ROOT, run_dir)
    pack = _validate_request(_load_request(args.request), run_id)
    adapter = build_runtime_adapter()

    pack_report, entries = verify_pack_zip(pack["pack_zip_path"], pack["expected_pack_hashes"])
    _require(pack["diagnostic_entry"] in entries, "diagnostic entry is missing from the verified pack")
    diagnostic_records = read_jsonl_bytes(entries[pack["diagnostic_entry"]])

    tokenizer_verification = verify_tokenizer_files(ROOT, head_blob_reader=_head_blob_reader)
    tokenizer = _load_local_tokenizer(pack["tokenizer_path"])
    special = adapter["resolve_special_ids"](tokenizer, strict=True)
    tokenizer_validation = validate_loaded_tokenizer(tokenizer, special=special)
    tokenizer_identity_sha256 = identity_fingerprint(tokenizer, adapter["tokenizer_identity"])
    tokenizer_audit_quick = audit_tokenizer_stage(diagnostic_records, tokenizer, "quick")
    tokenizer_audit_extended = audit_tokenizer_stage(diagnostic_records, tokenizer, "extended")

    expected_weight = pack["expected_weight"]
    weight_path = Path(expected_weight["save_dir"]) / expected_weight["filename"]
    _require(weight_path.is_file(), "expected weight file is missing")
    verify_weight_file(weight_path, expected_weight["size_bytes"], expected_weight["sha256"])

    runtime_config = {
        "base_geometry": dict(E1_BASE_GEOMETRY),
        "expected_config": dict(E1_EXPECTED_CONFIG),
        "expected_weight": dict(expected_weight),
        "tokenizer_path": pack["tokenizer_path"],
        "device": "cpu",
        "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
        "max_new_tokens": E1_MAX_NEW_TOKENS,
        "tokenizer_caveat": TOKENIZER_CAVEAT,
    }
    code_identity = _current_code_identity(pack["p5_2_base_commit"])
    result = freeze_evaluation(
        ROOT,
        run_dir,
        run_id=run_id,
        pack_zip_path=pack["pack_zip_path"],
        expected_pack_hashes=pack["expected_pack_hashes"],
        diagnostic_entry=pack["diagnostic_entry"],
        tokenizer_verification=tokenizer_verification,
        tokenizer_validation=tokenizer_validation,
        tokenizer_identity_sha256=tokenizer_identity_sha256,
        tokenizer_audit_quick=tokenizer_audit_quick,
        tokenizer_audit_extended=tokenizer_audit_extended,
        runtime_config=runtime_config,
        code_identity=code_identity,
        environment=collect_environment_info(),
    )
    summary = {
        **result,
        "tokenizer_identity_sha256": tokenizer_identity_sha256,
        "tokenizer_validation": tokenizer_validation,
        "tokenizer_quick": {
            "row_count": tokenizer_audit_quick["row_count"],
            "round_trips_exact": tokenizer_audit_quick["round_trips_exact"],
        },
        "tokenizer_extended": {
            "row_count": tokenizer_audit_extended["row_count"],
            "round_trips_exact": tokenizer_audit_extended["round_trips_exact"],
            "by_category": {
                category: {
                    key: value
                    for key, value in row.items()
                    if key
                    in (
                        "records",
                        "round_trips_exact",
                        "total",
                        "median_tokens_per_100_codepoints",
                        "max_tokens_per_100_codepoints",
                        "max_case_id",
                    )
                }
                for category, row in tokenizer_audit_extended.get("by_category", {}).items()
            },
        },
        "pack_archive_sha256": pack_report["archive_sha256"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _command_measure(args) -> int:
    run_id = args.run_id
    run_dir = _private_run_dir(run_id)
    ensure_existing_private_run_dir(ROOT, run_dir)
    adapter = build_runtime_adapter()
    frozen = verify_freeze(run_dir, expected_run_id=run_id)
    run_config = frozen["artifacts"]["run_config.json"]
    _validate_frozen_run_config(run_config)
    _verify_frozen_code_identity(run_config)
    expected_weight = run_config["runtime"]["expected_weight"]
    weight_path = Path(expected_weight["save_dir"]) / expected_weight["filename"]
    for name in (
        "runtime_verification.json",
        "raw_outcomes.jsonl",
        "progress.jsonl",
        "post_measurement_verification.json",
        "raw_seal.json",
    ):
        _require(not (run_dir / name).exists(), f"private run already contains {name}; refusing repeated execution")
    tokenizer_recheck = verify_tokenizer_files(ROOT, head_blob_reader=_head_blob_reader)
    _require(weight_path.is_file(), "expected weight file is missing")
    pre_weight = verify_weight_file(weight_path, expected_weight["size_bytes"], expected_weight["sha256"])
    model, tokenizer, runtime_info = load_verified_base(
        expected_weight["save_dir"],
        tokenizer_path=run_config["tokenizer_path"],
        expected_legacy_sha256=expected_weight["sha256"],
        adapter=adapter,
    )
    validate_loaded_tokenizer(tokenizer, runtime_info.get("special"))
    loaded_identity = identity_fingerprint(tokenizer, adapter["tokenizer_identity"])
    _require(
        loaded_identity == run_config["tokenizer_identity_sha256"],
        "loaded tokenizer identity disagrees with frozen tokenizer identity",
    )
    if hasattr(model, "eval"):
        model.eval()
    result = measure_evaluation(
        run_dir,
        model=model,
        tokenizer=tokenizer,
        adapter=adapter,
        runtime_info=runtime_info,
        run_id=run_id,
        weight_path=weight_path,
        weight_size=expected_weight["size_bytes"],
        weight_sha256=expected_weight["sha256"],
        allow_resume=False,
    )
    summary = {
        "run_id": run_id,
        "manifest_hash": frozen["manifest_hash"],
        "frozen_artifacts": frozen["freeze_payload"]["artifacts"],
        "tokenizer_files_recheck": tokenizer_recheck,
        "pre_load_weight_check": pre_weight,
        **result,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _command_finalize(args) -> int:
    run_id = args.run_id
    run_dir = _private_run_dir(run_id)
    ensure_existing_private_run_dir(ROOT, run_dir)
    result = finalize_evaluation(run_dir, project_root=ROOT, run_id=run_id)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _command_reconcile(args) -> int:
    run_id = args.run_id
    run_dir = _private_run_dir(run_id)
    ensure_existing_private_run_dir(ROOT, run_dir)
    returns = read_json_file(args.returns_json)
    result = reconcile_run_returns(
        run_dir,
        run_id=run_id,
        returns=returns,
        output_name=args.output_name,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Thin adapter for the frozen E1 base-model evaluation")
    subparsers = parser.add_subparsers(dest="command")
    freeze = subparsers.add_parser("freeze", help="verify inputs/tokenizer and freeze manifests")
    freeze.add_argument("--run-id", required=True)
    freeze.add_argument("--request", required=True)
    freeze.set_defaults(handler=_command_freeze)
    measure = subparsers.add_parser("measure", help="run the frozen baseline once and seal evidence")
    measure.add_argument("--run-id", required=True)
    measure.set_defaults(handler=_command_measure)
    finalize = subparsers.add_parser("finalize", help="seal summaries, blind packets and recomputation bundle")
    finalize.add_argument("--run-id", required=True)
    finalize.set_defaults(handler=_command_finalize)
    reconcile = subparsers.add_parser("reconcile", help="reconcile two sealed rating returns")
    reconcile.add_argument("--run-id", required=True)
    reconcile.add_argument("--returns-json", required=True)
    reconcile.add_argument("--output-name", default="reconciliation.json")
    reconcile.set_defaults(handler=_command_reconcile)
    return parser


def main(argv=None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        adapter = build_runtime_adapter()
        e1_runtime.validate_adapter(adapter)
        print("E1 runtime adapter verified; evaluation only, no model loaded.")
        return 0
    parser = _build_parser()
    args = parser.parse_args(args_list)
    if getattr(args, "handler", None) is None:
        parser.error("a subcommand is required")
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
