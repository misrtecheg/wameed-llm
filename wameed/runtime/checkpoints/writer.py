"""Durable checkpoint pair writing and generation alias publication.

``CheckpointWriter`` owns the durable write operations for one checkpoint pair
target: staged atomic payload writes, binding/reference text publication and
alias refresh. ``make_pair_payloads`` prepares the immutable FP16 export and
FP32 resume payload together. Ownership, generation ordering, commit decisions,
retention and all lock coordination remain outside this module.
"""
import json
import os
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from wameed.storage.atomic import flush_and_fsync, replace_with_retry as _storage_replace_with_retry
from wameed.storage.integrity import sha256_file
from wameed.runtime.checkpoints import random_state, schema, validation


def fsync_write_handle(fh):
    flush_and_fsync(fh)


def replace_with_retry(tmp, path, attempts=50, *, clock=None):
    """os.replace with bounded retries for transient Windows sharing violations.

    Windows can briefly deny renaming over a destination that is open for reading (for
    example by an indexer or scanner). Retry only transient access/sharing errors on
    Windows; other errors and persistent denial propagate unchanged.
    """
    def transient(exc):
        return os.name == 'nt' and (
            isinstance(exc, PermissionError)
            or getattr(exc, 'winerror', None) in (5, 32, 33))

    return _storage_replace_with_retry(
        tmp, path, attempts=attempts, transient=transient,
        clock=time if clock is None else clock,
        replace=lambda src, dst: os.replace(src, dst))


def atomic_copy(src, dst, *, replace_fn=None):
    if replace_fn is None:
        replace_fn = replace_with_retry
    tmp = dst + '.tmp'
    with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
        shutil.copyfileobj(fi, fo)
        fsync_write_handle(fo)
    replace_fn(tmp, dst)
    return dst


def write_atomic_text(path, text, *, replace_fn=None):
    if replace_fn is None:
        replace_fn = replace_with_retry
    tmp = path + '.tmp'
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
        flush_and_fsync(f, strict=True)
    replace_fn(tmp, path)
    return path


def atomic_torch_save(obj, path, *, replace_fn=None):
    """temp-write + fsync-free atomic replace; a crash leaves only *.tmp, never a
    half-written target. كتابة مؤقتة ثم نشر ذرّي."""
    if replace_fn is None:
        replace_fn = replace_with_retry
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    replace_fn(tmp, path)
    return path


def file_meta(path):
    return {'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}


def save_resume(lm_config, weight, model, optimizer, scaler, epoch, step, run_meta, resume_dir, wandb=None,
                *, atomic_save=None):
    """Atomic full-state resume save carrying a binding run_meta fingerprint (W02)."""
    if atomic_save is None:
        atomic_save = atomic_torch_save
    os.makedirs(resume_dir, exist_ok=True)
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    data = {
        'model': {k: v.detach().cpu() for k, v in raw.state_dict().items()},
        'optimizer': optimizer.state_dict(),
        'epoch': int(epoch),
        'step': int(step),
        'world_size': dist.get_world_size() if dist.is_initialized() else 1,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'run_meta': run_meta,
    }
    wandb_id = None
    if wandb:
        run = getattr(wandb, 'get_run', lambda: None)()
        wandb_id = getattr(run, 'id', None) if run else getattr(wandb, 'id', None)
    data['wandb_id'] = wandb_id
    path = schema.resolve_resume_path(resume_dir, weight, lm_config.hidden_size, lm_config.use_moe)
    atomic_save(data, path)
    return path


def make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=None,
                       session_counters=None, *, capture_rng_state_fn=None):
    """Build the FP16 export and the FP32 resume payload from ONE state_dict snapshot, with
    the optimizer update count, session id and a parameter trace that distinguishes
    updated, genuinely inactive/stateless, tied and frozen parameters, so the two files are
    one immutable generation.
    يبني التصدير FP16 وحالة FP32 وأثر المعاملات من لقطة واحدة لتشكل جيلاً واحدًا."""
    if capture_rng_state_fn is None:
        capture_rng_state_fn = random_state.capture_rng_state
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    sd = raw.state_dict()
    weight_obj = {k: v.detach().half().cpu() for k, v in sd.items()}
    opt_sd = optimizer.state_dict()
    saved_ids = set()
    for k in opt_sd.get('state', {}).keys():
        if schema.is_int(k):
            saved_ids.add(int(k))
        elif isinstance(k, str) and k.isdigit():
            saved_ids.add(int(k))
    pidx = {}
    nxt = 0
    for g in optimizer.param_groups:
        for p in g['params']:
            if id(p) not in pidx:
                pidx[id(p)] = nxt
                nxt += 1
    group_ids = set(pidx.values())
    params = list(raw.named_parameters(remove_duplicate=False))
    counts = {}
    for _n, p in params:
        counts[id(p)] = counts.get(id(p), 0) + 1
    param_by_name = {n: p for n, p in params}
    buf_names = {n for n, _b in raw.named_buffers(remove_duplicate=False)}
    entries = {}
    for k in sd.keys():
        if k in param_by_name:
            p = param_by_name[k]
            oid = pidx.get(id(p))
            entries[k] = {
                'kind': 'parameter', 'optimizer_id': oid,
                'requires_grad': bool(getattr(p, 'requires_grad', False)),
                'tied': counts.get(id(p), 1) > 1,
                'stateful': oid is not None and oid in saved_ids,
            }
        elif k in buf_names:
            entries[k] = {'kind': 'buffer', 'optimizer_id': None,
                          'requires_grad': False, 'tied': False, 'stateful': False}
        else:
            entries[k] = {'kind': 'buffer', 'optimizer_id': None,
                          'requires_grad': False, 'tied': False, 'stateful': False}
    param_trace = {
        'schema': schema.PARAMTRACE_SCHEMA,
        'stateful_ids': sorted(saved_ids),
        'stateless_ids': sorted(group_ids - saved_ids),
        'entries': entries,
    }
    resume_data = {
        'format': schema.RESUME_FORMAT,
        'model': {k: v.detach().float().cpu() for k, v in sd.items()},
        'optimizer': opt_sd,
        'param_trace': param_trace,
        'epoch': int(epoch), 'step': int(step),
        'world_size': dist.get_world_size() if dist.is_initialized() else 1,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'run_meta': run_meta,
        'rng_state': capture_rng_state_fn(),
    }
    if isinstance(session_counters, dict):
        # Durable session counters travel with the committed generation so a crash cannot
        # leave abandoned optimizer attempts counted as applied after resume.
        resume_data['session_counters'] = {
            'optimizer_attempts': int(session_counters.get('optimizer_attempts') or 0),
            'successful_updates': int(session_counters.get('successful_updates') or 0),
        }
    wandb_id = None
    if wandb:
        run = getattr(wandb, 'get_run', lambda: None)()
        wandb_id = getattr(run, 'id', None) if run else getattr(wandb, 'id', None)
    resume_data['wandb_id'] = wandb_id
    return weight_obj, resume_data


class CheckpointWriter:
    """Own durable payload writes, reference publication and alias refresh for one target.

    Injected callables preserve the legacy composition point's patch seams; direct
    package use defaults to this module's durable helpers and the shared pair
    verification. The writer makes no ownership, ordering or retention decisions.
    """
    def __init__(self, *, write_text=None, atomic_save=None, atomic_copy_fn=None,
                 file_meta_fn=None, assert_pair_fn=None):
        self._write_text = write_atomic_text if write_text is None else write_text
        self._atomic_save = atomic_torch_save if atomic_save is None else atomic_save
        self._atomic_copy = atomic_copy if atomic_copy_fn is None else atomic_copy_fn
        self._file_meta = file_meta if file_meta_fn is None else file_meta_fn
        self._assert_pair = validation.assert_pair_consistent if assert_pair_fn is None else assert_pair_fn

    def write_payload(self, obj, path):
        self._atomic_save(obj, path)
        return path

    def metadata(self, path):
        return self._file_meta(path)

    def verify_pair(self, weight_path, resume_path):
        return self._assert_pair(weight_path, resume_path)

    def discard_staged(self, *paths):
        for path in paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass

    def publish_reference(self, path, payload):
        return self._write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))

    def refresh_aliases(self, weight_gen, weight_path, resume_gen, resume_path):
        self._atomic_copy(weight_gen, weight_path)
        self._atomic_copy(resume_gen, resume_path)
