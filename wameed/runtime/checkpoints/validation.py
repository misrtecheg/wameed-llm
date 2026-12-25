"""Checkpoint pair validation shared by writers and readers.

Owns verification of one immutable (FP16 weight, FP32 resume) generation and,
at the reader boundary, validation of loaded committed pairs. Pure checks raise
the shared typed ``ResumeError`` without mutating checkpoints or live state.
"""
import torch

from wameed.runtime.checkpoints import schema


def assert_pair_consistent(weight_file, resume_file):
    """Require the FP16 export and FP32 resume to be one immutable generation:
    expected dtypes (weight float16, resume model float32), matching keys and shapes,
    finite values in BOTH representations and exact FP32->FP16 conversion equality.
    An FP32 value whose FP16 export overflows to infinity is therefore rejected before
    any pointer or record publication. رتبط تصدير FP16 بحالة نقطة الاستئناف."""
    w = torch.load(weight_file, map_location='cpu', weights_only=True)
    ck = torch.load(resume_file, map_location='cpu', weights_only=True)
    if not isinstance(w, dict) or not isinstance(ck, dict):
        raise schema.ResumeError(10, '[SAVE] pair payload is not a dict / الحمولة ليست قاموسًا')
    m = ck.get('model')
    if not isinstance(m, dict):
        raise schema.ResumeError(10, '[SAVE] resume carries no model state / لا توجد حالة نموذج')
    if set(w.keys()) != set(m.keys()):
        raise schema.ResumeError(10, '[SAVE] weight/resume key mismatch / اختلاف مفاتيح الحالة')
    for k, v in m.items():
        t = w[k]
        if not torch.is_tensor(v) or not torch.is_tensor(t):
            raise schema.ResumeError(10, f'[SAVE] non-tensor entry on {k} / مدخل ليس موترًا')
        if tuple(t.shape) != tuple(v.shape):
            raise schema.ResumeError(10, f'[SAVE] shape mismatch on {k} / اختلاف الأشكال')
        if v.dtype != torch.float32:
            raise schema.ResumeError(10, f'[SAVE] resume model dtype on {k} is {v.dtype}, expected float32 / نوع موتر الاستئناف غير متوقع')
        if t.dtype != torch.float16:
            raise schema.ResumeError(10, f'[SAVE] weight export dtype on {k} is {t.dtype}, expected float16 / نوع التصدير غير متوقع')
        if not bool(torch.isfinite(v).all()):
            raise schema.ResumeError(10, f'[SAVE] non-finite checkpoint value in {k} / قيم غير منتهية')
        if not bool(torch.isfinite(t).all()):
            raise schema.ResumeError(10, f'[SAVE] non-finite FP16 export value in {k} (possible overflow) / قيم تصدير غير منتهية')
        if not torch.equal(t, v.to(torch.float16)):
            raise schema.ResumeError(10, f'[SAVE] FP16 export != resume model on {k} / عدم تطابق التحويل')
    return True
