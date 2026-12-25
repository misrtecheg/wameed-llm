"""Explicit legacy base evidence and pinned read-only raw weight loading.

Owns the non-mutating evidence summary for a documented pre-record base weight
and loading of a raw historical weight through the exact bytes that are hashed.
Neither operation writes files or creates a completion record; the independent
digest check is enforced before the payload is deserialized.
"""
import hashlib
import io
import os

import torch

from wameed.storage.integrity import sha256_file
from wameed.runtime.checkpoints import schema


def load_legacy_pinned(weight_path, expected_sha256=None, label='weight'):
    """Read a historical raw weight through the same bytes that are hashed; an
    independently supplied expected digest, when given, must match exactly."""
    try:
        with open(weight_path, 'rb') as fh:
            data = fh.read()
    except OSError as exc:
        raise schema.ResumeError(6, f'[BASE] {label} missing/unreadable: {weight_path} ({type(exc).__name__}) / وزن مفقود')
    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256:
        exp = str(expected_sha256).strip().lower()
        if actual != exp:
            raise schema.ResumeError(8, f'[BASE] legacy {label} digest mismatch: expected {exp} != actual {actual}; refusing / عدم تطابق بصمة الوزن القديم')
    try:
        obj = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    except Exception as exc:
        raise schema.ResumeError(8, f'[BASE] legacy {label} payload unreadable: {type(exc).__name__}: {exc} / تعذّر قراءة الوزن القديم')
    return obj, actual


def legacy_base_evidence(weight_path):
    """Collect non-mutating evidence for a documented pre-record base weight: existence,
    size and full SHA-256. Never opens for write, never creates a completion record.
    يجمع أدلة وزن قديم موثّق دون تعديل أو إصدار شهادة."""
    if not os.path.exists(weight_path):
        return {'path': os.path.abspath(weight_path), 'exists': False}
    return {'path': os.path.abspath(weight_path), 'exists': True,
            'bytes': os.path.getsize(weight_path), 'sha256': sha256_file(weight_path)}
