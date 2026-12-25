"""Deterministic RNG snapshot capture, validation and restoration.

Owns the weights_only-safe capture of the RNG streams consumed by training, the
pre-application structural validation of a saved snapshot and best-effort
restoration. Resume decides when validation and restoration belong in the load
ordering; this module never reads or writes checkpoint files.
"""
import math
import random

import numpy as np
import torch

from wameed.runtime.checkpoints import schema


def capture_rng_state():
    """Deterministic, weights_only-safe snapshot of the RNG streams training consumes."""
    state = {'torch_cpu': torch.get_rng_state()}
    try:
        state['torch_cuda'] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    except Exception:
        state['torch_cuda'] = []
    try:
        state['python'] = random.getstate()
    except Exception:
        state['python'] = None
    try:
        ns = np.random.get_state()
        state['numpy'] = [str(ns[0]), [int(x) for x in ns[1]], int(ns[2]), int(ns[3]), float(ns[4])]
    except Exception:
        state['numpy'] = None
    return state


def restore_rng_state(state):
    """Restore a snapshot produced by capture_rng_state; returns True when applied."""
    if not isinstance(state, dict):
        return False
    t = state.get('torch_cpu')
    if isinstance(t, torch.Tensor):
        torch.set_rng_state(t.cpu())
    cuda_states = state.get('torch_cuda')
    if isinstance(cuda_states, (list, tuple)) and cuda_states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states if isinstance(s, torch.Tensor)])
        except Exception:
            pass
    py = state.get('python')
    if isinstance(py, (tuple, list)) and len(py) == 3:
        try:
            random.setstate((py[0], tuple(py[1]), py[2]))
        except Exception:
            pass
    npst = state.get('numpy')
    if isinstance(npst, (list, tuple)) and len(npst) == 5:
        try:
            np.random.set_state((npst[0], np.array(npst[1], dtype=np.uint32),
                                 npst[2], npst[3], npst[4]))
        except Exception:
            pass
    return True


def validate_rng_state(state):
    """Validate a saved RNG snapshot BEFORE it is applied. Every saved stream must be
    structurally valid and accepted by the corresponding RNG implementation; malformed or
    missing entries raise ResumeError(5) with an explicit rng diagnostic."""
    if not isinstance(state, dict):
        raise schema.ResumeError(5, f'[RESUME] rng state is {type(state).__name__}, expected dict / حالة العشوائية غير سليمة')
    for key in ('torch_cpu', 'torch_cuda', 'python', 'numpy'):
        if key not in state:
            raise schema.ResumeError(5, f'[RESUME] rng state missing {key} / حقل عشوائية مفقود')
    t = state.get('torch_cpu')
    expect_shape = tuple(torch.get_rng_state().shape)
    if not torch.is_tensor(t) or t.dtype != torch.uint8 or t.device.type != 'cpu' \
            or tuple(t.shape) != expect_shape:
        raise schema.ResumeError(5, f'[RESUME] rng torch_cpu state is malformed: expected uint8 CPU tensor of shape {expect_shape} / حالة عشوائية تالفة')
    try:
        _g = torch.Generator()
        _g.set_state(t.clone())
    except Exception as exc:
        raise schema.ResumeError(5, f'[RESUME] rng torch_cpu state rejected by torch: {exc} / حالة عشوائية تالفة')
    cuda = state.get('torch_cuda')
    if not isinstance(cuda, (list, tuple)):
        raise schema.ResumeError(5, f'[RESUME] rng torch_cuda must be a list/tuple of uint8 tensors / حالة عشوائية تالفة')
    for i, s in enumerate(cuda):
        if not torch.is_tensor(s) or s.dtype != torch.uint8 or s.device.type != 'cpu' or s.ndim != 1:
            raise schema.ResumeError(5, f'[RESUME] rng torch_cuda entry {i} is malformed / حالة عشوائية تالفة')
    py = state.get('python')
    if py is not None:
        if not isinstance(py, (list, tuple)) or len(py) != 3:
            raise schema.ResumeError(5, '[RESUME] rng python state is malformed / حالة عشوائية تالفة')
        try:
            inner = tuple(py[1])
        except Exception:
            raise schema.ResumeError(5, '[RESUME] rng python state is malformed / حالة عشوائية تالفة')
        try:
            random.Random().setstate((py[0], inner, py[2]))
        except Exception as exc:
            raise schema.ResumeError(5, f'[RESUME] rng python state rejected: {exc} / حالة عشوائية تالفة')
    nps = state.get('numpy')
    if nps is not None:
        if not isinstance(nps, (list, tuple)) or len(nps) != 5:
            raise schema.ResumeError(5, '[RESUME] rng numpy state is malformed / حالة عشوائية تالفة')
        try:
            alg, keys, pos, has_g, cached = nps[0], nps[1], nps[2], nps[3], nps[4]
            if not isinstance(alg, str) or not alg:
                raise ValueError('algorithm name must be a nonempty string')
            if not isinstance(keys, (list, tuple)) or not keys:
                raise ValueError('key array must be a nonempty list')
            if any(not schema.is_int(k) or k < 0 or k > 0xFFFFFFFF for k in keys):
                raise ValueError('key array contains invalid uint32 entries')
            if not schema.is_int(pos) or pos < 0 or not schema.is_int(has_g) or has_g not in (0, 1):
                raise ValueError('state counters are invalid')
            if isinstance(cached, bool) or not isinstance(cached, (int, float)) or not math.isfinite(float(cached)):
                raise ValueError('cached gaussian value is invalid')
            np.random.RandomState().set_state(
                (alg, np.array(keys, dtype=np.uint32), int(pos), int(has_g), float(cached)))
        except Exception as exc:
            raise schema.ResumeError(5, f'[RESUME] rng numpy state is malformed: {exc} / حالة عشوائية تالفة')
    return True
