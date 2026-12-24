"""Runtime verification, raw continuation generation and append-safe E1 evidence.

The package never imports legacy trainer modules.  Callers supply the reviewed runtime
helpers through an explicit adapter mapping:
    load_verified_native, format_pretrain_input, prepare_generation_inputs,
    resolve_special_ids, tokenizer_identity
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random

import torch

from .e1_common import E1ValidationError, sha256_file

E1_MAX_POSITION_EMBEDDINGS = 340
E1_MAX_NEW_TOKENS = 64
E1_PROMPT_TOKEN_LIMIT = 276
E1_SEED = 42
E1_TIE_TOLERANCE_NATS = 1e-8

REQUIRED_ADAPTER_FUNCTIONS = (
    "load_verified_native",
    "format_pretrain_input",
    "prepare_generation_inputs",
    "resolve_special_ids",
    "tokenizer_identity",
)

GENERATION_SETTINGS = {
    "num_return_sequences": 1,
    "do_sample": False,
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
    "max_new_tokens": E1_MAX_NEW_TOKENS,
    "eos_token_id": [0],
    "pad_token_id": 0,
    "stopping_criteria": None,
}


class E1RuntimeTechnicalError(RuntimeError):
    """Technical failure retained separately; never silently retried."""


def validate_adapter(adapter) -> None:
    if not isinstance(adapter, dict):
        raise E1ValidationError("runtime adapter must be a mapping")
    for key in REQUIRED_ADAPTER_FUNCTIONS:
        func = adapter.get(key)
        if not callable(func):
            raise E1ValidationError(f"runtime adapter is missing callable {key!r}")


def require_e1_special(special) -> dict:
    if not isinstance(special, dict):
        raise E1ValidationError("resolved special IDs must be a mapping")
    expected = {"doc_end": 0, "turn_end": 2, "pad": 0, "bos": 1, "unk": 0}
    for key, value in expected.items():
        if special.get(key) != value:
            raise E1ValidationError(f"resolved special id {key}={special.get(key)!r}, expected {value}")
    if special.get("raw_stop") != [0]:
        raise E1ValidationError(f"raw_stop_ids={special.get('raw_stop')!r}, expected [0]")
    if special.get("chat_stop") != [0, 2]:
        raise E1ValidationError(f"chat_stop_ids={special.get('chat_stop')!r}, expected [0, 2]")
    return special


def _to_plain_list(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def encode_no_special_tokens(tokenizer, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
    elif isinstance(encoded, dict):
        ids = encoded.get("input_ids")
    else:
        ids = encoded
    ids = _to_plain_list(ids)
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise E1ValidationError("tokenizer returned unexpected batch shape")
        ids = ids[0]
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise E1ValidationError("tokenizer returned non-integer input IDs")
    return ids


def decode_exact(tokenizer, ids: list[int]) -> str:
    decoded = tokenizer.decode(
        list(ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if not isinstance(decoded, str):
        raise E1ValidationError("tokenizer.decode did not return a string")
    return decoded


def _sequence_tensor_list(enc, key: str):
    if enc is None:
        return None
    if hasattr(enc, key):
        value = getattr(enc, key)
    elif isinstance(enc, dict):
        value = enc.get(key)
    else:
        return None
    value = _to_plain_list(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        if len(value) != 1:
            raise E1ValidationError(f"unexpected batch shape for {key}")
        value = value[0]
    return value


def verify_weight_file(path: Path | str, expected_size: int, expected_sha256: str) -> dict:
    """Verify an untouched weight file before or after measurement."""
    target = Path(path)
    if not target.is_file():
        raise E1ValidationError("required weight file is absent")
    size = target.stat().st_size
    if size != int(expected_size):
        raise E1ValidationError(f"weight size {size} != expected {expected_size}")
    digest = sha256_file(target)
    if digest.lower() != str(expected_sha256).lower():
        raise E1ValidationError("weight SHA-256 mismatch")
    return {"size_bytes": size, "sha256": digest}


def runtime_fingerprint(tokenizer, adapter: dict, info: dict, *, expected_vocab_size: int = 8192) -> dict:
    validate_adapter(adapter)
    try:
        special = adapter["resolve_special_ids"](tokenizer, strict=True)
    except Exception as exc:
        raise E1ValidationError(f"resolve_special_ids failed: {type(exc).__name__}: {exc}") from exc
    require_e1_special(special)
    try:
        identity = adapter["tokenizer_identity"](tokenizer)
    except Exception as exc:
        raise E1ValidationError(f"tokenizer_identity failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(identity, str) or len(identity) != 64:
        raise E1ValidationError("tokenizer identity is not a 64-character digest")
    if len(tokenizer) != expected_vocab_size:
        raise E1ValidationError(f"tokenizer length {len(tokenizer)} != {expected_vocab_size}")
    if info.get("tokenizer_identity_sha256") != identity:
        raise E1ValidationError("loaded tokenizer identity disagrees with runtime info")
    if info.get("vocab_size_used") != expected_vocab_size:
        raise E1ValidationError("runtime vocab_size_used mismatch")
    if info.get("special") != special:
        raise E1ValidationError("runtime special IDs disagree with loaded tokenizer")
    return {
        "tokenizer_identity_sha256": identity,
        "special": special,
        "vocab_size": expected_vocab_size,
    }


def verify_loaded_runtime(
    model,
    tokenizer,
    info: dict,
    adapter: dict,
    *,
    expected_weight_sha256: str,
    expected_config: dict,
    expected_vocab_size: int = 8192,
    expected_weight_name: str | None = None,
    require_cpu: bool = True,
) -> dict:
    """Verify the pinned legacy weight, tokenizer identity, vocabulary and model state."""
    if not isinstance(info, dict):
        raise E1ValidationError("runtime info must be a mapping")
    fingerprint = runtime_fingerprint(tokenizer, adapter, info, expected_vocab_size=expected_vocab_size)
    if info.get("verified") is not False:
        raise E1ValidationError("P0 base must resolve through the pinned legacy path")
    weight_sha = info.get("weight_sha256")
    if not isinstance(weight_sha, str) or weight_sha.lower() != str(expected_weight_sha256).lower():
        raise E1ValidationError("loaded runtime weight digest does not match the independent P0 digest")
    resolved = info.get("resolved")
    if resolved is not None:
        if getattr(resolved, "verified", None) not in (None, False):
            raise E1ValidationError("resolved weight unexpectedly reports verified")
        legacy_sha = getattr(resolved, "legacy_sha256", None)
        if legacy_sha is not None and str(legacy_sha).lower() != str(expected_weight_sha256).lower():
            raise E1ValidationError("resolved legacy digest mismatch")
    weight_path = info.get("weight_path")
    if expected_weight_name is not None:
        if not isinstance(weight_path, (str, os.PathLike)) or Path(weight_path).name != expected_weight_name:
            raise E1ValidationError("loaded weight filename does not match the protected base filename")
        if "resume" in Path(weight_path).name.lower():
            raise E1ValidationError("resume weights are forbidden")

    config = getattr(model, "config", None)
    if config is None:
        raise E1ValidationError("model has no config")
    actual_config = {}
    for key, expected in expected_config.items():
        actual = getattr(config, key, None)
        if actual != expected:
            raise E1ValidationError(f"model config {key}={actual!r}, expected {expected!r}")
        actual_config[key] = actual
    if getattr(config, "vocab_size", None) != expected_vocab_size:
        raise E1ValidationError("model config vocab_size mismatch")
    if getattr(config, "inference_rope_scaling", None) is not False:
        raise E1ValidationError("model inference_rope_scaling must be False")

    if getattr(model, "training", False):
        raise E1ValidationError("model must be in eval mode")
    modules = getattr(model, "modules", None)
    if callable(modules):
        if any(getattr(module, "training", False) for module in modules()):
            raise E1ValidationError("a model module is in training mode")

    embed = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    if int(embed.shape[0]) != expected_vocab_size:
        raise E1ValidationError("input embedding rows disagree with vocabulary")
    if int(head.shape[0]) != expected_vocab_size:
        raise E1ValidationError("output head rows disagree with vocabulary")

    dtype_counts = Counter()
    parameter_count = 0
    parameter_items = list(model.named_parameters())
    if not parameter_items:
        raise E1ValidationError("model has no parameters")
    devices = set()
    for name, param in parameter_items:
        if not torch.is_tensor(param):
            raise E1ValidationError(f"non-tensor parameter {name}")
        if not bool(torch.isfinite(param.detach()).all()):
            raise E1ValidationError(f"non-finite parameter {name}")
        dtype_counts[str(param.dtype)] += 1
        parameter_count += int(param.numel())
        devices.add(str(param.device))
    if require_cpu and devices != {"cpu"}:
        raise E1ValidationError(f"model parameters are not exclusively on CPU: {sorted(devices)}")

    buffers = getattr(model, "named_buffers", None)
    buffer_count = 0
    if callable(buffers):
        for name, buf in buffers():
            if torch.is_tensor(buf):
                if not bool(torch.isfinite(buf.detach()).all()):
                    raise E1ValidationError(f"non-finite buffer {name}")
                buffer_count += 1

    return {
        **fingerprint,
        "weight_sha256": weight_sha,
        "weight_verified_legacy": True,
        "weight_filename": Path(weight_path).name if weight_path is not None else None,
        "model_training": False,
        "device": next(iter(devices)),
        "parameter_dtypes": dict(sorted(dtype_counts.items())),
        "parameter_count": parameter_count,
        "buffer_count": buffer_count,
        "finite_tensors": True,
        "config": actual_config,
        "inference_rope_scaling": False,
        "embedding_rows": int(embed.shape[0]),
        "output_head_rows": int(head.shape[0]),
    }


def build_raw_prompt(tokenizer, adapter: dict, prompt_text: str) -> dict:
    """Format and validate one raw prompt; record 277+ token prompts as ineligible."""
    validate_adapter(adapter)
    if not isinstance(prompt_text, str) or prompt_text == "":
        raise E1ValidationError("prompt text must be a non-empty string")
    try:
        special = adapter["resolve_special_ids"](tokenizer, strict=True)
    except Exception as exc:
        raise E1ValidationError(f"resolve_special_ids failed: {type(exc).__name__}: {exc}") from exc
    require_e1_special(special)
    bos = int(special["bos"])
    formatted_text = adapter["format_pretrain_input"](tokenizer, prompt_text)
    if not isinstance(formatted_text, str):
        raise E1ValidationError("format_pretrain_input did not return a string")
    raw_ids = encode_no_special_tokens(tokenizer, prompt_text)
    expected_ids = [bos] + raw_ids
    formatted_ids = encode_no_special_tokens(tokenizer, formatted_text)
    if formatted_ids != expected_ids:
        raise E1ValidationError(
            "formatted prompt IDs are not one BOS followed by the raw prompt tokens without added specials"
        )
    token_count = len(formatted_ids)
    result = {
        "prompt_text": prompt_text,
        "formatted_text": formatted_text,
        "formatted_ids": formatted_ids,
        "formatted_token_count": token_count,
        "max_allowed_prompt_tokens": E1_PROMPT_TOKEN_LIMIT,
    }
    if token_count > E1_PROMPT_TOKEN_LIMIT:
        result.update(
            {
                "eligible": False,
                "exclusion_reason": "formatted_token_count_277_plus",
                "exclusion_detail": (
                    f"formatted prompt has {token_count} tokens; "
                    f"maximum allowed is {E1_PROMPT_TOKEN_LIMIT}"
                ),
            }
        )
        return result
    try:
        enc = adapter["prepare_generation_inputs"](
            tokenizer,
            formatted_text,
            E1_MAX_NEW_TOKENS,
            max_position_embeddings=E1_MAX_POSITION_EMBEDDINGS,
            device="cpu",
        )
    except Exception as exc:
        raise E1ValidationError(f"prepare_generation_inputs failed: {type(exc).__name__}: {exc}") from exc
    ids = _sequence_tensor_list(enc, "input_ids")
    mask = _sequence_tensor_list(enc, "attention_mask")
    if ids != expected_ids:
        raise E1ValidationError("prepare_generation_inputs IDs differ from the validated formatted prompt")
    if not isinstance(mask, list) or len(mask) != len(ids) or any(int(v) != 1 for v in mask):
        raise E1ValidationError("prepare_generation_inputs attention mask is not a matching all-ones mask")
    if len(ids) + E1_MAX_NEW_TOKENS > E1_MAX_POSITION_EMBEDDINGS:
        raise E1ValidationError("prompt plus answer budget exceeds 340 positions")
    result.update(
        {
            "eligible": True,
            "input_ids": ids,
            "attention_mask": mask,
            "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
            "max_new_tokens": E1_MAX_NEW_TOKENS,
            "remaining_context_after_budget": E1_MAX_POSITION_EMBEDDINGS - len(ids) - E1_MAX_NEW_TOKENS,
        }
    )
    return result


def generate_raw_continuation(
    model,
    tokenizer,
    adapter: dict,
    *,
    input_ids: list[int],
    attention_mask: list[int],
    seed: int = E1_SEED,
    max_new_tokens: int = E1_MAX_NEW_TOKENS,
) -> dict:
    """Run one fresh greedy raw continuation and capture the exact generated suffix."""
    validate_adapter(adapter)
    if not isinstance(input_ids, list) or not input_ids or len(input_ids) != len(attention_mask):
        raise E1ValidationError("invalid input_ids/attention_mask")
    if max_new_tokens != E1_MAX_NEW_TOKENS or seed != E1_SEED:
        raise E1ValidationError("E1 generation budget and seed are frozen")
    try:
        special = adapter["resolve_special_ids"](tokenizer, strict=True)
    except Exception as exc:
        raise E1ValidationError(f"resolve_special_ids failed: {type(exc).__name__}: {exc}") from exc
    require_e1_special(special)
    doc_end = int(special["doc_end"])

    if getattr(model, "training", False):
        raise E1ValidationError("model must be in eval mode")
    modules = getattr(model, "modules", None)
    if callable(modules):
        if any(getattr(module, "training", False) for module in modules()):
            raise E1ValidationError("a model module is in training mode")
    generate = getattr(model, "generate", None)
    if not callable(generate):
        raise E1ValidationError("model has no callable generate")

    random.seed(seed)
    torch.manual_seed(seed)
    params = list(model.parameters()) if callable(getattr(model, "parameters", None)) else []
    device = params[0].device if params else torch.device("cpu")
    inputs_t = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
    mask_t = torch.tensor([list(attention_mask)], dtype=torch.long, device=device)
    settings = dict(GENERATION_SETTINGS)
    settings["max_new_tokens"] = max_new_tokens
    try:
        with torch.inference_mode():
            output = generate(
                inputs=inputs_t,
                attention_mask=mask_t,
                num_return_sequences=settings["num_return_sequences"],
                do_sample=settings["do_sample"],
                temperature=settings["temperature"],
                top_k=settings["top_k"],
                top_p=settings["top_p"],
                repetition_penalty=settings["repetition_penalty"],
                max_new_tokens=settings["max_new_tokens"],
                eos_token_id=settings["eos_token_id"],
                pad_token_id=settings["pad_token_id"],
                stopping_criteria=settings["stopping_criteria"],
            )
    except Exception as exc:
        raise E1RuntimeTechnicalError(
            f"model.generate failed: {type(exc).__name__}: {exc}"
        ) from exc

    if not torch.is_tensor(output):
        raise E1RuntimeTechnicalError("model.generate did not return a tensor")
    if output.dim() != 2 or int(output.shape[0]) != 1:
        raise E1RuntimeTechnicalError(f"unexpected generated tensor shape: {tuple(output.shape)}")
    full_ids = output.detach().cpu().tolist()[0]
    prompt_len = len(input_ids)
    if len(full_ids) < prompt_len:
        raise E1RuntimeTechnicalError("returned sequence is shorter than the prompt")
    if full_ids[:prompt_len] != list(input_ids):
        raise E1RuntimeTechnicalError("returned sequence does not preserve the exact prompt prefix")
    suffix = full_ids[prompt_len:]
    if not suffix:
        raise E1RuntimeTechnicalError("empty generated suffix")
    if len(suffix) > max_new_tokens:
        raise E1RuntimeTechnicalError(f"returned {len(suffix)} generated tokens, above budget {max_new_tokens}")
    eos_positions = [i for i, token in enumerate(suffix) if token == doc_end]
    if eos_positions:
        if eos_positions[0] != len(suffix) - 1:
            raise E1RuntimeTechnicalError("tokens follow the first generated document EOS")
        termination = "document_eos"
    else:
        if len(suffix) != max_new_tokens:
            raise E1RuntimeTechnicalError(
                f"unexplained short return: {len(suffix)} tokens without document EOS"
            )
        termination = "budget"

    verbatim_text = decode_exact(tokenizer, suffix)
    terminal_eos_excluded = termination == "document_eos" and suffix[-1] == doc_end
    display_ids = suffix[:-1] if terminal_eos_excluded else suffix
    display_text = decode_exact(tokenizer, display_ids)
    markers = []
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    for position, token in enumerate(suffix):
        token_text = None
        if callable(convert):
            try:
                token_text = convert(token)
            except Exception:
                token_text = None
        if token in (0, 1, 2) or token_text in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"):
            markers.append({"position": position, "token_id": token, "token": token_text})
    return {
        "generated_ids": suffix,
        "generated_token_count": len(suffix),
        "termination": termination,
        "verbatim_text": verbatim_text,
        "display_text": display_text,
        "visible_markers": markers,
        "terminal_eos_excluded_from_display": bool(terminal_eos_excluded),
        "seed": seed,
        "settings": settings,
        "device": str(device),
        "inference_mode": True,
        "model_training": False,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvidenceStore:
    """Append-only UTF-8 JSONL outcome store with duplicate-case refusal."""

    ALLOWED_STATUSES = ("completed", "excluded", "technical_error")

    def __init__(self, path: Path | str, manifest_hash: str):
        if not isinstance(manifest_hash, str) or len(manifest_hash) != 64:
            raise E1ValidationError("manifest_hash must be a 64-character SHA-256 digest")
        self.path = Path(path)
        self.manifest_hash = manifest_hash
        self._by_case: dict[str, dict] = {}
        self._order: list[str] = []
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raise E1ValidationError(
                    "incomplete trailing evidence record; uncertain generation must not be rerun silently"
                )
            try:
                text = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise E1ValidationError(f"evidence file is not valid UTF-8: {exc}") from exc
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise E1ValidationError(f"malformed evidence JSONL: {exc}") from exc
                if not isinstance(record, dict):
                    raise E1ValidationError("evidence record is not an object")
                if record.get("manifest_hash") != manifest_hash:
                    raise E1ValidationError("evidence record manifest hash mismatch")
                case_id = record.get("case_id")
                if not isinstance(case_id, str) or not case_id:
                    raise E1ValidationError("evidence record has no valid case_id")
                if case_id in self._by_case:
                    raise E1ValidationError(f"duplicate evidence record for case {case_id}")
                if record.get("status") not in self.ALLOWED_STATUSES:
                    raise E1ValidationError("evidence record has unknown status")
                self._by_case[case_id] = record
                self._order.append(case_id)

    def case_ids(self) -> set[str]:
        return set(self._by_case)

    def get(self, case_id: str):
        return self._by_case.get(case_id)

    def records(self) -> list[dict]:
        return [self._by_case[case_id] for case_id in self._order]

    def status_counts(self) -> dict:
        return dict(sorted(Counter(r["status"] for r in self._by_case.values()).items()))

    def append(self, record: dict) -> None:
        if not isinstance(record, dict):
            raise E1ValidationError("evidence record must be an object")
        if record.get("manifest_hash") != self.manifest_hash:
            raise E1ValidationError("evidence record manifest hash mismatch")
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise E1ValidationError("evidence record requires case_id")
        if case_id in self._by_case:
            raise E1ValidationError(f"refusing to overwrite or rerun case {case_id}")
        if record.get("status") not in self.ALLOWED_STATUSES:
            raise E1ValidationError("evidence record has unknown status")
        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode("utf-8")
        with open(self.path, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self._by_case[case_id] = record
        self._order.append(case_id)


class ProgressLog:
    """Final run progress log with counts and timestamps only (no case content)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def record(self, *, completed: int, excluded: int, technical_errors: int, total: int, timestamp=None) -> None:
        entry = {
            "timestamp": timestamp or utc_now(),
            "completed": int(completed),
            "excluded": int(excluded),
            "technical_errors": int(technical_errors),
            "recorded": int(completed + excluded + technical_errors),
            "total": int(total),
        }
        line = (
            json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        with open(self.path, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def _case_identity(case: dict) -> dict:
    if not isinstance(case, dict):
        raise E1ValidationError("generation case must be an object")
    case_id = case.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise E1ValidationError("generation case requires a non-empty case_id")
    prompt = case.get("prompt")
    if not isinstance(prompt, str) or prompt == "":
        raise E1ValidationError(f"generation case {case_id} requires a non-empty prompt")
    return {
        "case_id": case_id,
        "task": case.get("task"),
        "source": case.get("source"),
        "category": case.get("category"),
    }


def run_free_generation_cases(
    cases: list[dict],
    model,
    tokenizer,
    adapter: dict,
    store: EvidenceStore,
    *,
    allow_resume: bool = False,
    progress: ProgressLog | None = None,
    clock=utc_now,
) -> dict:
    """Generate one raw continuation per eligible case, appending each outcome exactly once."""
    validate_adapter(adapter)
    if not isinstance(store, EvidenceStore):
        raise E1ValidationError("store must be an EvidenceStore")
    case_list = list(cases)
    seen = set()
    for case in case_list:
        ident = _case_identity(case)
        if ident["case_id"] in seen:
            raise E1ValidationError(f"duplicate case_id in manifest: {ident['case_id']}")
        seen.add(ident["case_id"])

    existing = store.case_ids()
    if existing and not allow_resume:
        raise E1ValidationError("run already has recorded outcomes; refusing repeated run")
    pending = [case for case in case_list if case["case_id"] not in existing]
    if existing and not pending:
        raise E1ValidationError("no unfinished generation cases to resume; refusing repeated run")

    counts = Counter(store.status_counts())
    total = len(case_list)
    if progress is not None:
        progress.record(
            completed=counts["completed"],
            excluded=counts["excluded"],
            technical_errors=counts["technical_error"],
            total=total,
            timestamp=clock(),
        )
    for case in pending:
        ident = _case_identity(case)
        case_id = ident["case_id"]
        prompt_text = case["prompt"]
        timestamp = clock()
        prep = build_raw_prompt(tokenizer, adapter, prompt_text)
        base = {
            "manifest_hash": store.manifest_hash,
            "case_id": case_id,
            "task": ident["task"],
            "source": ident["source"],
            "category": ident["category"],
            "timestamp": timestamp,
            "prompt_text": prompt_text,
        }
        if not prep["eligible"]:
            record = {
                **base,
                "status": "excluded",
                "exclusion_reason": prep["exclusion_reason"],
                "exclusion_detail": prep["exclusion_detail"],
                "formatted_text": prep["formatted_text"],
                "formatted_ids": prep["formatted_ids"],
                "formatted_token_count": prep["formatted_token_count"],
                "max_allowed_prompt_tokens": prep["max_allowed_prompt_tokens"],
            }
            store.append(record)
            counts["excluded"] += 1
            if progress is not None:
                progress.record(
                    completed=counts["completed"],
                    excluded=counts["excluded"],
                    technical_errors=counts["technical_error"],
                    total=total,
                    timestamp=clock(),
                )
            continue

        try:
            generation = generate_raw_continuation(
                model,
                tokenizer,
                adapter,
                input_ids=prep["input_ids"],
                attention_mask=prep["attention_mask"],
                seed=E1_SEED,
                max_new_tokens=E1_MAX_NEW_TOKENS,
            )
        except E1ValidationError:
            raise
        except Exception as exc:
            record = {
                **base,
                "status": "technical_error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "formatted_text": prep["formatted_text"],
                "input_ids": prep["input_ids"],
                "input_token_count": prep["formatted_token_count"],
                "attention_mask": prep["attention_mask"],
                "settings": dict(GENERATION_SETTINGS),
                "seed": E1_SEED,
                "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
            }
            store.append(record)
            counts["technical_error"] += 1
            if progress is not None:
                progress.record(
                    completed=counts["completed"],
                    excluded=counts["excluded"],
                    technical_errors=counts["technical_error"],
                    total=total,
                    timestamp=clock(),
                )
            continue

        record = {
            **base,
            "status": "completed",
            "formatted_text": prep["formatted_text"],
            "input_ids": prep["input_ids"],
            "input_token_count": prep["formatted_token_count"],
            "attention_mask": prep["attention_mask"],
            "max_position_embeddings": E1_MAX_POSITION_EMBEDDINGS,
            "max_new_tokens": E1_MAX_NEW_TOKENS,
            "settings": generation["settings"],
            "seed": generation["seed"],
            "generated_ids": generation["generated_ids"],
            "generated_token_count": generation["generated_token_count"],
            "termination": generation["termination"],
            "verbatim_text": generation["verbatim_text"],
            "display_text": generation["display_text"],
            "visible_markers": generation["visible_markers"],
            "terminal_eos_excluded_from_display": generation["terminal_eos_excluded_from_display"],
            "device": generation["device"],
            "inference_mode": generation["inference_mode"],
            "model_training": generation["model_training"],
        }
        store.append(record)
        counts["completed"] += 1
        if progress is not None:
            progress.record(
                completed=counts["completed"],
                excluded=counts["excluded"],
                technical_errors=counts["technical_error"],
                total=total,
                timestamp=clock(),
            )
    return {
        "total_manifest_cases": total,
        "processed_this_call": len(pending),
        "already_recorded_before_call": len(existing),
        "completed": counts["completed"],
        "excluded": counts["excluded"],
        "technical_error": counts["technical_error"],
        "recorded_total": counts["completed"] + counts["excluded"] + counts["technical_error"],
    }
