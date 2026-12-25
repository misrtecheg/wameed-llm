"""Optimizer, scaler and parameter-trace validation against the live configuration.

Owns validation of GradScaler state, AdamW parameter-group settings, the
optimizer update-count reconciliation helpers and the parameter trace that
distinguishes lost state from genuinely inactive/stateless, tied or frozen
parameters. All checks are read-only and raise the shared typed ResumeError
before any state is applied.
"""
import math

import torch

from wameed.runtime.checkpoints import schema


def validate_scaler_state(state, require_scaler=False):
    """Validate applicable GradScaler state before it is applied. Returns True only when
    an enabled scaler state is present (which is the only case where skipped optimizer
    updates are legitimate). A malformed scaler is always a hard refusal."""
    if state is None:
        if require_scaler:
            raise schema.ResumeError(5, '[RESUME] fp16 resume requires a scaler state dict / حالة القياس مطلوبة')
        return False
    if not isinstance(state, dict):
        raise schema.ResumeError(5, f'[RESUME] scaler state is {type(state).__name__}, expected dict / حالة القياس غير سليمة')
    if not state:
        if require_scaler:
            raise schema.ResumeError(5, '[RESUME] fp16 resume requires a non-empty scaler state dict / حالة القياس فارغة')
        return False
    for key in ('scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'):
        if key not in state:
            raise schema.ResumeError(5, f'[RESUME] scaler state missing {key} / حقل قياس مفقود')

    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

    if not _num(state['scale']) or float(state['scale']) <= 0:
        raise schema.ResumeError(5, '[RESUME] scaler scale must be finite and positive / مقياس القياس غير صالح')
    if not _num(state['growth_factor']) or float(state['growth_factor']) <= 1.0:
        raise schema.ResumeError(5, '[RESUME] scaler growth_factor must be > 1 / عامل نمو القياس غير صالح')
    if not _num(state['backoff_factor']) or not (0.0 < float(state['backoff_factor']) < 1.0):
        raise schema.ResumeError(5, '[RESUME] scaler backoff_factor must be in (0, 1) / عامل تراجع القياس غير صالح')
    if not schema.is_int(state['growth_interval']) or state['growth_interval'] <= 0:
        raise schema.ResumeError(5, '[RESUME] scaler growth_interval must be a positive int / فاصل نمو القياس غير صالح')
    if not schema.is_int(state['_growth_tracker']) or state['_growth_tracker'] < 0:
        raise schema.ResumeError(5, '[RESUME] scaler _growth_tracker must be a nonnegative int / عدّاد القياس غير صالح')
    return True


def validate_param_trace(trace, ckp, model, optimizer, saved_state_ids, group_ids):
    """Validate the parameter trace against the saved optimizer state and (when provided)
    the live model/optimizer. Distinguishes an ACTIVE parameter whose state entry was lost
    (corruption) from a genuinely never-updated/stateless or frozen/tied parameter."""
    if not isinstance(trace, dict):
        raise schema.ResumeError(5, '[RESUME] parameter trace is missing or malformed / أثر المعاملات مفقود')
    if trace.get('schema') != schema.PARAMTRACE_SCHEMA:
        raise schema.ResumeError(5, f'[RESUME] parameter trace schema mismatch: {trace.get("schema")!r} / مخطط أثر المعاملات غير معروف')
    stateful = trace.get('stateful_ids')
    stateless = trace.get('stateless_ids')
    entries = trace.get('entries')
    for name, val in (('stateful_ids', stateful), ('stateless_ids', stateless)):
        if not isinstance(val, list) or any(not schema.is_int(x) or x < 0 for x in val):
            raise schema.ResumeError(5, f'[RESUME] parameter trace {name} is malformed / أثر المعاملات تالف')
        if len(set(val)) != len(val):
            raise schema.ResumeError(5, f'[RESUME] parameter trace {name} has duplicate ids / أثر المعاملات تالف')
    if not isinstance(entries, dict):
        raise schema.ResumeError(5, '[RESUME] parameter trace entries are malformed / أثر المعاملات تالف')
    trace_state = set(int(x) for x in stateful)
    trace_stateless = set(int(x) for x in stateless)
    saved_set = set(int(x) for x in saved_state_ids)
    group_set = set(int(x) for x in group_ids)
    lost = sorted(trace_state - saved_set)
    if lost:
        raise schema.ResumeError(5, f'[RESUME] lost optimizer state for parameter(s) {lost} recorded as updated in the parameter trace / فقدان حالة محسّن لمعامل مُحدّث')
    extra = sorted(saved_set - trace_state)
    if extra:
        raise schema.ResumeError(5, f'[RESUME] optimizer state present for parameter(s) {extra} absent from the parameter trace stateful ids / حالة محسّن غير مطابقة للأثر')
    if trace_stateless != (group_set - saved_set):
        raise schema.ResumeError(5, '[RESUME] parameter trace stateless_ids do not match the optimizer parameter groups and saved state / أثر المعاملات لا يطابق المجموعات')
    if set(entries.keys()) != set(ckp['model'].keys()):
        raise schema.ResumeError(5, '[RESUME] parameter trace entries do not match the saved model keys / أثر المعاملات لا يطابق مفاتيح النموذج')
    for k, ent in entries.items():
        if not isinstance(ent, dict):
            raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} is malformed / أثر المعاملات تالف')
        kind = ent.get('kind')
        if kind not in ('parameter', 'buffer'):
            raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} has unknown kind {kind!r} / أثر المعاملات تالف')
        oid = ent.get('optimizer_id')
        if oid is not None and (not schema.is_int(oid) or oid < 0):
            raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} has invalid optimizer id / أثر المعاملات تالف')
        for flag in ('requires_grad', 'tied', 'stateful'):
            if not isinstance(ent.get(flag), bool):
                raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} has invalid {flag} flag / أثر المعاملات تالف')
        if kind == 'buffer':
            if oid is not None or ent['requires_grad'] or ent['tied'] or ent['stateful']:
                raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} is a buffer with parameter flags / أثر المعاملات تالف')
        else:
            if oid is not None and oid not in group_set:
                raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} references optimizer id {oid} outside the saved groups / أثر المعاملات تالف')
            if ent['stateful'] != (oid is not None and oid in saved_set):
                raise schema.ResumeError(5, f'[RESUME] parameter trace stateful flag for {k} disagrees with the saved optimizer state / أثر المعاملات تالف')
    if model is not None:
        live_params = {}
        counts = {}
        for n, p in model.named_parameters(remove_duplicate=False):
            live_params[n] = p
            counts[id(p)] = counts.get(id(p), 0) + 1
        live_buffers = {}
        for n, b in model.named_buffers(remove_duplicate=False):
            live_buffers[n] = b
        live_pidx = {}
        if optimizer is not None:
            nxt = 0
            for g in optimizer.param_groups:
                for p in g['params']:
                    if id(p) not in live_pidx:
                        live_pidx[id(p)] = nxt
                        nxt += 1
        for k, ent in entries.items():
            if k in live_params:
                p = live_params[k]
                if ent['kind'] != 'parameter':
                    raise schema.ResumeError(5, f'[RESUME] parameter trace classifies live parameter {k} as {ent["kind"]!r} / أثر المعاملات لا يطابق النموذج')
                if ent['requires_grad'] != bool(getattr(p, 'requires_grad', False)):
                    raise schema.ResumeError(5, f'[RESUME] parameter trace requires_grad mismatch for {k} / أثر المعاملات لا يطابق النموذج')
                if ent['tied'] != (counts.get(id(p), 1) > 1):
                    raise schema.ResumeError(5, f'[RESUME] parameter trace tied mismatch for {k} / أثر المعاملات لا يطابق النموذج')
                if optimizer is not None:
                    lid = live_pidx.get(id(p))
                    if ent['optimizer_id'] != lid:
                        raise schema.ResumeError(5, f'[RESUME] parameter trace optimizer id mismatch for {k}: saved {ent["optimizer_id"]!r} live {lid!r} / أثر المعاملات لا يطابق المحسّن')
                    if lid is None and ent['stateful']:
                        raise schema.ResumeError(5, f'[RESUME] parameter trace marks non-optimized parameter {k} stateful / أثر المعاملات لا يطابق المحسّن')
            elif k in live_buffers:
                if ent['kind'] != 'buffer':
                    raise schema.ResumeError(5, f'[RESUME] parameter trace classifies live buffer {k} as {ent["kind"]!r} / أثر المعاملات لا يطابق النموذج')
            else:
                raise schema.ResumeError(5, f'[RESUME] parameter trace entry {k} has no matching live model tensor / أثر المعاملات لا يطابق النموذج')
    return True


def is_real_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_betas(betas, gi):
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid betas {betas!r}; expected two values in [0, 1) / قيم betas غير صالحة')
    out = []
    for b in betas:
        if isinstance(b, bool) or not isinstance(b, (int, float)) \
                or not math.isfinite(float(b)) or not (0.0 <= float(b) < 1.0):
            raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid betas {betas!r}; expected two values in [0, 1) / قيم betas غير صالحة')
        out.append(float(b))
    return tuple(out)


def norm_setting(v):
    if isinstance(v, (list, tuple)):
        return tuple(norm_setting(x) for x in v)
    return v


def validate_optimizer_group_settings(opt, optimizer, is_new_format):
    """Validate AdamW parameter-group settings against the intended configuration,
    including betas in [0, 1). Learning rates are scheduling state and are intentionally
    not compared. Returns True (no-op for non-AdamW optimizers)."""
    saved_groups = opt['param_groups']
    adamw_like = isinstance(optimizer, torch.optim.AdamW) or any(
        isinstance(g, dict) and any(k in g for k in ('betas', 'eps', 'amsgrad'))
        for g in saved_groups)
    if not adamw_like:
        return True
    live_adamw = isinstance(optimizer, torch.optim.AdamW)
    live_groups = optimizer.param_groups if live_adamw else []
    if live_adamw:
        if len(saved_groups) != len(live_groups):
            raise schema.ResumeError(5, '[RESUME] optimizer param group count does not match the configured optimizer / عدد مجموعات المحسّن غير مطابق')
        for gi, lg in enumerate(live_groups):
            if 'betas' in lg:
                validate_betas(lg['betas'], gi)
    require_keys = ('betas', 'eps', 'weight_decay')
    if live_adamw:
        require_keys = ('betas', 'eps', 'weight_decay', 'amsgrad', 'maximize')
    for gi, g in enumerate(saved_groups):
        if not isinstance(g, dict):
            raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} is not a dict / مجموعة محسّن تالفة')
        for key in require_keys:
            if key not in g and is_new_format:
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} is missing {key} / إعداد محسّن مفقود')
        if 'betas' in g:
            validate_betas(g['betas'], gi)
        if 'eps' in g:
            v = g['eps']
            if not is_real_number(v) or float(v) <= 0:
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid eps {v!r} / إعداد eps غير صالح')
        if 'weight_decay' in g:
            v = g['weight_decay']
            if not is_real_number(v) or float(v) < 0:
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid weight_decay {v!r} / إعداد weight_decay غير صالح')
        for flag in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'decoupled_weight_decay'):
            if flag in g and not isinstance(g[flag], bool):
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid {flag} flag / إعداد {flag} غير صالح')
        for flag in ('foreach', 'fused'):
            if flag in g and g[flag] is not None and not isinstance(g[flag], bool):
                raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid {flag} flag / إعداد {flag} غير صالح')
    if live_adamw:
        compare_keys = ('betas', 'eps', 'weight_decay', 'amsgrad', 'maximize', 'capturable',
                        'differentiable', 'foreach', 'fused', 'decoupled_weight_decay')
        for gi, (sg, lg) in enumerate(zip(saved_groups, live_groups)):
            for key in compare_keys:
                if key not in lg:
                    continue
                if key not in sg:
                    if is_new_format:
                        raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} is missing {key} / إعداد محسّن مفقود')
                    continue
                if norm_setting(sg[key]) != norm_setting(lg[key]):
                    raise schema.ResumeError(5, f'[RESUME] optimizer param group {gi} {key} mismatch: saved {sg[key]!r} != configured {lg[key]!r} / إعداد محسّن غير مطابق')
    return True
