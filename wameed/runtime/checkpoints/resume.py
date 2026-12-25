"""Strict explicit resume validation and payload loading.

Owns the read-only ``load_resume_strict`` boundary: deserializing the resume
payload (optionally from already verified bytes), validating schema, plan
position, model/optimizer/scaler/RNG state and run identity before returning
it. State is not applied here; callers restore after this validation succeeds.
"""
import io
import math
import os

import torch
import torch.distributed as dist

from wameed.runtime.checkpoints import optimizer as optimizer_checks
from wameed.runtime.checkpoints import random_state, schema


def load_resume_strict(resume_path, expect_meta, require_meta=True, require_scaler=False,
                       model=None, optimizer=None, require_session=False, payload_bytes=None):
    """Hardened explicit resume (W02/R1-C). Refuses absence, corruption, missing fields, a
    non-dict run_meta, missing session identity, a base/data/warmup/clipping/schedule
    mismatch, out-of-range or non-boundary counters, model shape/mapping mismatches,
    optimizer parameter mapping/shape errors, missing or negative/non-finite moments,
    malformed scaler state and inconsistent update counters BEFORE anything is applied.
    When payload_bytes is provided (the exact bytes verified against the committed
    reference), deserialization uses those bytes rather than re-reading the path.
    Never returns None, so a failed resume cannot start a fresh run.
    يرفض الحالة غير الصالحة قبل أي تطبيق أو كتابة."""
    schema.ensure_utf8_console()
    if payload_bytes is None and not os.path.exists(resume_path):
        raise schema.ResumeError(3, f'[RESUME] requested resume file not found: {resume_path} / ملف الاستئناف المطلوب غير موجود')
    try:
        if payload_bytes is not None:
            ckp = torch.load(io.BytesIO(payload_bytes), map_location='cpu', weights_only=True)
        else:
            ckp = torch.load(resume_path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise schema.ResumeError(4, f'[RESUME] resume unreadable/corrupt with weights_only=True: {type(exc).__name__}: {exc} / تعذّر قراءة نقطة الاستئناف أو تلفها')
    if not isinstance(ckp, dict):
        raise schema.ResumeError(4, f'[RESUME] resume payload is {type(ckp).__name__}, expected dict / الحمولة ليست قاموسًا')
    for req in ('model', 'optimizer', 'epoch', 'step', 'world_size'):
        if req not in ckp:
            raise schema.ResumeError(5, f'[RESUME] resume missing required field: {req} / حقل إلزامي مفقود')
    if not isinstance(ckp['model'], dict) or not isinstance(ckp['optimizer'], dict):
        raise schema.ResumeError(5, '[RESUME] model/optimizer state must be dicts / بنية الحالة غير سليمة')
    if not schema.is_int(ckp['epoch']) or not schema.is_int(ckp['step']) or not schema.is_int(ckp['world_size']):
        raise schema.ResumeError(5, '[RESUME] epoch/step/world_size must be plain ints (no bools) / الأنواع غير سليمة')
    fmt = ckp.get('format')
    if fmt is not None and fmt != schema.RESUME_FORMAT:
        raise schema.ResumeError(5, f'[RESUME] unknown resume format {fmt!r} / نسخة استئناف غير معروفة')
    is_new_format = fmt == schema.RESUME_FORMAT
    if is_new_format:
        if ckp.get('rng_state') is None:
            raise schema.ResumeError(5, '[RESUME] new-format resume requires rng_state / حالة العشوائية مطلوبة')
        random_state.validate_rng_state(ckp['rng_state'])
    elif ckp.get('rng_state') is not None:
        random_state.validate_rng_state(ckp['rng_state'])
    for k, t in ckp['model'].items():
        if not torch.is_tensor(t):
            raise schema.ResumeError(5, f'[RESUME] model entry {k} is not a tensor / ليست موترًا')
        if not bool(torch.isfinite(t).all()):
            raise schema.ResumeError(5, f'[RESUME] non-finite saved weight in {k} / قيم غير منتهية')
    if model is not None:
        msd = model.state_dict()
        saved_keys = set(ckp['model'].keys())
        model_keys = set(msd.keys())
        if saved_keys != model_keys:
            missing = sorted(model_keys - saved_keys)[:3]
            extra = sorted(saved_keys - model_keys)[:3]
            raise schema.ResumeError(5, f'[RESUME] saved model parameter mapping mismatch (missing={missing}, extra={extra}) / تعيين معاملات غير مطابق')
        for k, t in ckp['model'].items():
            if tuple(t.shape) != tuple(msd[k].shape):
                raise schema.ResumeError(5, f'[RESUME] saved model tensor shape mismatch on {k}: saved {tuple(t.shape)} != model {tuple(msd[k].shape)} / شكل موتر غير مطابق')
    ws_saved = int(ckp['world_size'])
    ws_now = dist.get_world_size() if dist.is_initialized() else 1
    if ws_saved != ws_now:
        raise schema.ResumeError(5, f'[RESUME] exact resume refuses world_size change (saved={ws_saved}, current={ws_now}) / الاستئناف الدقيق يرفض تغيّر عدد العمليات')

    meta = ckp.get('run_meta')
    if require_meta and meta is None:
        raise schema.ResumeError(5, '[RESUME] resume has no run_meta fingerprint; refusing an unverifiable state / لا توجد بصمة تشغيل للتحقق')
    if not isinstance(meta, dict):
        raise schema.ResumeError(5, f'[RESUME] run_meta is {type(meta).__name__}, expected dict / بصمة التشغيل ليست قاموسًا')
    need_session = require_session or (isinstance(expect_meta.get('session_id'), str) and bool(expect_meta.get('session_id')))
    saved_sid = meta.get('session_id')
    if need_session:
        if not isinstance(saved_sid, str) or not saved_sid.strip():
            raise schema.ResumeError(5, '[RESUME] resume has no valid saved session identity / هوية الجلسة المطلوبة مفقودة')
    elif saved_sid is not None and (not isinstance(saved_sid, str) or not saved_sid.strip()):
        raise schema.ResumeError(5, '[RESUME] saved session identity is malformed / هوية الجلسة غير سليمة')
    for k, v in expect_meta.items():
        if v is None or k in schema.RESUME_SKIP_KEYS:
            continue
        if k not in meta:
            raise schema.ResumeError(5, f'[RESUME] run_meta missing key: {k} / نقص في بصمة التشغيل')
        if meta[k] != v:
            raise schema.ResumeError(5, f'[RESUME] config mismatch on {k}: resume={meta[k]!r} now={v!r} / عدم توافق إعداد نقطة الاستئناف')

    # --- saved-position bounds (last completed batch convention) ---
    epochs = meta.get('epochs', expect_meta.get('epochs'))
    iters = meta.get('iters_per_epoch', expect_meta.get('iters_per_epoch'))
    accum = meta.get('accumulation_steps', expect_meta.get('accumulation_steps', 1))
    epoch, step = int(ckp['epoch']), int(ckp['step'])
    if not schema.is_int(epochs) or not schema.is_int(iters) or not schema.is_int(accum) or epochs <= 0 or iters <= 0 or accum <= 0:
        raise schema.ResumeError(5, '[RESUME] plan counters (epochs/iters/accum) must be positive ints / عدّادات غير صالحة')
    if not (0 <= epoch < epochs):
        raise schema.ResumeError(5, f'[RESUME] epoch {epoch} out of range 0..{epochs - 1} / الجولة خارج النطاق')
    if not (1 <= step <= iters):
        raise schema.ResumeError(5, f'[RESUME] step {step} out of range 1..{iters} / الخطوة خارج النطاق')
    if not (step % accum == 0 or step == iters):
        raise schema.ResumeError(5, f'[RESUME] step {step} is mid-accumulation (A={accum}) and not an epoch end / موضع داخل تجميع التدرجات')
    terminal = (epoch == epochs - 1 and step == iters)
    if terminal:
        ckp['_terminal'] = True
    # the only terminal position is (E-1, B); an epoch end inside a nonterminal epoch is
    # valid and continues at the next epoch's batch 1 (handled by the trainer).

    # --- optimizer state validation / update-count reconciliation ---
    opt = ckp['optimizer']
    if 'state' not in opt or 'param_groups' not in opt:
        raise schema.ResumeError(5, '[RESUME] optimizer state missing state/param_groups / حالة المحسّن ناقصة')
    if not isinstance(opt['state'], dict) or not isinstance(opt['param_groups'], list) or not opt['param_groups']:
        raise schema.ResumeError(5, '[RESUME] optimizer state/param_groups have invalid types / بنية المحسّن غير سليمة')

    param_tensors = {}
    if optimizer is not None:
        pidx, idx = {}, 0
        expected_groups = []
        for g in optimizer.param_groups:
            gl = []
            for p in g['params']:
                if id(p) not in pidx:
                    pidx[id(p)] = idx
                    param_tensors[idx] = p
                    idx += 1
                gl.append(pidx[id(p)])
            expected_groups.append(gl)
        saved_groups = []
        for gi, g in enumerate(opt['param_groups']):
            if not isinstance(g, dict) or not isinstance(g.get('params'), list):
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} is malformed / مجموعة محسّن تالفة')
            if any(not schema.is_int(pi) or pi < 0 for pi in g['params']):
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid parameter ids / معرّفات معاملات غير صالحة')
            saved_groups.append(list(g['params']))
        if saved_groups != expected_groups:
            raise schema.ResumeError(5, '[RESUME] optimizer parameter mapping does not match the model optimizer / تعيين معاملات غير مطابق')
    for gi, g in enumerate(opt['param_groups']):
        if not isinstance(g, dict):
            raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} is not a dict / مجموعة محسّن تالفة')
        if 'params' in g and (not isinstance(g['params'], list) or any(not schema.is_int(pi) or pi < 0 for pi in g['params'])):
            raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid parameter ids / معرّفات معاملات غير صالحة')
        lr = g.get('lr')
        if lr is not None and (not isinstance(lr, (int, float)) or isinstance(lr, bool)
                               or not math.isfinite(float(lr)) or float(lr) < 0):
            raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid lr / معدل تعلم غير صالح')
    optimizer_checks.validate_optimizer_group_settings(opt, optimizer, is_new_format)
    group_ids = set()
    for g in opt['param_groups']:
        if isinstance(g, dict) and isinstance(g.get('params'), list):
            group_ids.update(int(pi) for pi in g['params'] if schema.is_int(pi))

    def _scalar(v):
        if isinstance(v, torch.Tensor):
            if v.numel() != 1 or v.dtype == torch.bool or v.dtype.is_complex:
                return None
            try:
                f = float(v.item())
            except Exception:
                return None
            if not math.isfinite(f) or not f.is_integer():
                return None
            return int(f)
        if schema.is_int(v):
            return int(v)
        return None

    detailed = optimizer is not None or model is not None
    steps = set()
    state_ids = set()
    for key, s in opt['state'].items():
        if isinstance(key, bool):
            raise schema.ResumeError(5, '[RESUME] optimizer state has an invalid parameter key / مفتاح معامل غير صالح')
        if schema.is_int(key):
            pi = int(key)
        elif isinstance(key, str) and key.isdigit():
            pi = int(key)
        else:
            raise schema.ResumeError(5, f'[RESUME] optimizer state has a non-integer parameter key {key!r} / مفتاح معامل غير صالح')
        if pi in state_ids:
            raise schema.ResumeError(5, f'[RESUME] duplicate optimizer state entry for parameter {pi} / حالة محسّن مكررة')
        state_ids.add(pi)
        if optimizer is not None and pi not in param_tensors:
            raise schema.ResumeError(5, f'[RESUME] optimizer state references unknown parameter id {pi} / مرجع معامل غير معروف')
        if not isinstance(s, dict):
            raise schema.ResumeError(5, f'[RESUME] optimizer state for parameter {pi} is not a dict / حالة محسّن تالفة')
        if 'step' in s:
            val = _scalar(s['step'])
            if val is None or val < 0:
                raise schema.ResumeError(5, f'[RESUME] optimizer state for parameter {pi} has an invalid step counter / عدّاد محسّن غير صالح')
            steps.add(val)
        elif detailed or any(m in s for m in ('exp_avg', 'exp_avg_sq')):
            raise schema.ResumeError(5, f'[RESUME] optimizer state for parameter {pi} is missing its step counter / عدّاد محسّن مفقود')
        if detailed:
            for mk in ('exp_avg', 'exp_avg_sq'):
                if mk not in s:
                    raise schema.ResumeError(5, f'[RESUME] optimizer state for parameter {pi} is missing {mk} / لحظة محسّن مفقودة')
        for mk in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if mk not in s:
                continue
            t = s[mk]
            if not torch.is_tensor(t):
                raise schema.ResumeError(5, f'[RESUME] optimizer state {mk} for parameter {pi} is not a tensor / ليست موترًا')
            if not bool(torch.isfinite(t).all()):
                raise schema.ResumeError(5, f'[RESUME] non-finite optimizer {mk} for parameter {pi} / قيم محسّن غير منتهية')
            if mk in ('exp_avg_sq', 'max_exp_avg_sq') and bool((t < 0).any()):
                raise schema.ResumeError(5, f'[RESUME] negative second moment {mk} for parameter {pi} / عزم ثانٍ سالب')
            if optimizer is not None and pi in param_tensors and tuple(t.shape) != tuple(param_tensors[pi].shape):
                raise schema.ResumeError(5, f'[RESUME] optimizer {mk} shape mismatch for parameter {pi}: saved {tuple(t.shape)} != model {tuple(param_tensors[pi].shape)} / شكل عزم غير مطابق')
    trace = ckp.get('param_trace')
    if is_new_format:
        if trace is None:
            raise schema.ResumeError(5, '[RESUME] new-format resume requires a parameter trace / أثر المعاملات مطلوب')
        optimizer_checks.validate_param_trace(trace, ckp, model, optimizer, state_ids, group_ids)
    elif trace is not None:
        optimizer_checks.validate_param_trace(trace, ckp, model, optimizer, state_ids, group_ids)
    attempts = schema.expected_update_attempts(epoch, iters, accum, step)
    if len(steps) > 1:
        raise schema.ResumeError(5, '[RESUME] inconsistent optimizer step counters / عدّادات غير متناسقة')
    done = next(iter(steps)) if steps else 0
    if done > attempts:
        raise schema.ResumeError(5, f'[RESUME] optimizer steps {done} exceed expected attempts {attempts} / تحديثات أكثر من المسموح')
    scaler_active = optimizer_checks.validate_scaler_state(ckp.get('scaler'), require_scaler=require_scaler)
    if not scaler_active and done != attempts:
        raise schema.ResumeError(5, f'[RESUME] optimizer steps {done} != {attempts} with no active loss scaler / عدم تطابق عدّاد المحسّن')
    return ckp
