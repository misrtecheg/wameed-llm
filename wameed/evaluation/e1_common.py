"""Shared primitives for E1 evaluation code.

Everything here is deterministic and standard-library only so the evaluator can be
reused from tests and from the thin CLI adapter without importing legacy trainers.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

# This statement must appear in every run manifest and results summary.  File hashes
# and tokenizer round trips on today's checkout cannot prove which tokenizer P0 used.
TOKENIZER_CAVEAT = (
    "The tokenizer loaded during historical P0 is unproven. Results apply only to this "
    "specific weight and runtime tokenizer. Current file equality and text round trips "
    "cannot certify P0 identity."
)

# Reviewed tokenizer representations from the approved E1 design: Git LF bytes and the
# verified Windows CRLF checkout representation.
TOKENIZER_FILE_HASHES = {
    "model/tokenizer.json": {
        "lf": "44855d917dec6d2b47479bca867a4e921363bbf3b184e4a74d9e27f8acdf8e45",
        "crlf": "c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3",
    },
    "dataset/wameed_tokenizer.json": {
        "lf": "44855d917dec6d2b47479bca867a4e921363bbf3b184e4a74d9e27f8acdf8e45",
        "crlf": "c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3",
    },
    "model/tokenizer_config.json": {
        "lf": "a4ad8b541876cb13918f4454f11bbf06e546af5a15bc801fbad8541a69214d3c",
        "crlf": "1fa72ae55c85419b2f63336bab6d71efb345c22806e44e96be661c9f7510fbdf",
    },
}

EXPECTED_VOCAB_SIZE = 8192
EXPECTED_SPECIAL_IDS = {
    "bos": 1,
    "document_eos": 0,
    "assistant_end": 2,
    "padding": 0,
    "unknown": 0,
}
EXPECTED_RAW_STOPS = [0]
EXPECTED_CHAT_STOPS = [0, 2]

TOKENIZER_CATEGORIES = (
    "msa",
    "egyptian",
    "diacritics",
    "clitics",
    "numbers_punctuation",
    "mixed_english",
)


class E1ValidationError(ValueError):
    """Raised when frozen inputs or safety checks fail; real measurement must stop."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value) -> bytes:
    """Deterministic UTF-8 JSON used for frozen manifests and hashes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def hash_json_value(value) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def read_jsonl_bytes(raw: bytes) -> list[dict]:
    """Parse UTF-8 JSONL without altering whitespace inside string values."""
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise E1ValidationError(f"JSONL input is not valid UTF-8: {exc}") from exc
    rows: list[dict] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise E1ValidationError(f"invalid JSON on JSONL line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise E1ValidationError(f"JSONL line {line_no} is not a JSON object")
        rows.append(row)
    return rows


def read_jsonl_path(path: Path | str) -> list[dict]:
    return read_jsonl_bytes(Path(path).read_bytes())


def normalize_repository(text: str) -> str:
    """Exact normalisation used by scripts/eval_understanding.py.

    Diacritics/tatweel are removed, text is case-folded and word characters are joined
    by single spaces.  This is used for free-answer metrics and overlap screening.
    """
    text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text).casefold()
    return " ".join(re.findall(r"\w+", text))


def token_f1(prediction: str, reference: str) -> float:
    """Exact inverse-frequency token F1 from scripts/eval_understanding.py."""
    pred = Counter(normalize_repository(prediction).split())
    ref = Counter(normalize_repository(reference).split())
    if not pred or not ref:
        return float(pred == ref)
    shared = sum((pred & ref).values())
    return 2 * shared / (sum(pred.values()) + sum(ref.values()))


def safe_ratio(numerator: float, denominator: float):
    """Return numerator/denominator, or None when the denominator is zero."""
    if denominator == 0:
        return None
    return numerator / denominator


def safe_exp(value):
    if value is None:
        return None
    return math.exp(value)


def stderr_reason_from_exception(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _is_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if os.name == "nt":
            attrs = getattr(os.stat(path, follow_symlinks=False), "st_file_attributes", 0)
            return bool(attrs & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except FileNotFoundError:
        return False
    return False


def verify_contained_no_reparse(root: Path | str, target: Path | str) -> Path:
    """Verify target is inside root without any symlink/reparse point along the path.

    Existing and to-be-created ancestors are checked; the target itself may not exist yet.
    """
    root_path = Path(root).resolve(strict=False)
    target_path = Path(target)
    if not target_path.is_absolute():
        target_path = root_path / target_path
    # Check every existing component from root to target for reparse points, and reject
    # parent traversal that leaves the root before resolution.
    try:
        rel = target_path.relative_to(root_path)
    except ValueError:
        # Also accept an absolute path expressed under the resolved root.
        try:
            rel = target_path.resolve(strict=False).relative_to(root_path)
        except ValueError as exc:
            raise E1ValidationError("private path escapes project root") from exc
    if any(part in ("", ".", "..") for part in rel.parts):
        raise E1ValidationError("private path must not contain relative traversal parts")
    current = root_path
    for part in rel.parts:
        current = current / part
        if current.exists() and _is_reparse_point(current):
            raise E1ValidationError(f"refusing to follow reparse point: {current}")
    resolved = target_path.resolve(strict=False)
    if os.path.commonpath([str(root_path), str(resolved)]) != str(root_path):
        raise E1ValidationError("private path is not contained in project root")
    return target_path


def git_check_ignored(root: Path | str, path: Path | str) -> bool:
    """Return True iff git reports path as ignored."""
    root_path = Path(root)
    proc = subprocess.run(
        ["git", "check-ignore", "-q", "--", str(path)],
        cwd=str(root_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def prepare_private_run_dir(project_root: Path | str, run_id: str, *, now: str | None = None) -> Path:
    """Create and return one new uniquely named private E1 run directory.

    Verifies safe containment without following reparse points and verifies
    git check-ignore before any private material is written.
    """
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id or ""):
        raise E1ValidationError("run_id must match [A-Za-z0-9._-]+")
    root = Path(project_root).resolve()
    base = verify_contained_no_reparse(root, root / ".local" / "reports" / "e1")
    target = verify_contained_no_reparse(root, base / run_id)
    if not git_check_ignored(root, target):
        raise E1ValidationError(
            "private E1 run directory is not ignored by git; add /.local/reports/e1/ to .gitignore"
        )
    if target.exists():
        raise E1ValidationError(f"private E1 run directory already exists: {target}")
    base.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=False, exist_ok=False)
    verify_contained_no_reparse(root, target)
    return target


def ensure_existing_private_run_dir(project_root: Path | str, run_dir: Path | str) -> Path:
    """Validate an existing private run directory before resuming or sealing."""
    root = Path(project_root).resolve()
    target = Path(run_dir)
    if not target.is_absolute():
        target = root / target
    target = verify_contained_no_reparse(root, target)
    if not target.is_dir():
        raise E1ValidationError(f"private run directory does not exist: {target}")
    if not git_check_ignored(root, target):
        raise E1ValidationError("private run directory is not git-ignored")
    return target
