"""Patch, stub model and legacy train_epoch loop fixtures for resume parity tests."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import copy
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch

import trainer.train_full_sft as sft_trainer
import trainer.train_pretrain as pre_trainer
from wameed.training.context import TrainingContext

TRAINERS = (pre_trainer, sft_trainer)


@contextmanager
def _patched(mod, values):
    missing = object()
    old = {k: getattr(mod, k, missing) for k in values}
    for k, v in values.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is missing:
                try:
                    delattr(mod, k)
                except AttributeError:
                    pass
            else:
                setattr(mod, k, v)

class _StubModel:
    def __call__(self, *a, **k):
        return SimpleNamespace(loss=torch.tensor(0.1), aux_loss=torch.tensor(0.0))

    def eval(self):
        return self

    def train(self):
        return self

    def parameters(self):
        return []


class _StubOptimizer:
    param_groups = [{'lr': 0.001}]

    def zero_grad(self, *a, **k):
        pass


class _StubScaler:
    def __init__(self, enabled=False, skip=False):
        self.enabled = enabled
        self.skip = skip
        self.scale_value = 2.0 if skip else 1.0

    def is_enabled(self):
        return self.enabled

    def get_scale(self):
        return self.scale_value

    def scale(self, loss):
        return SimpleNamespace(backward=lambda: None)

    def unscale_(self, opt):
        pass

    def step(self, opt):
        pass

    def update(self):
        if self.skip:
            self.scale_value = 1.0


class _FakeSession:
    def __init__(self, pending=True, reuse_positions=()):
        self.pending = pending
        self.reuse_positions = set(reuse_positions)
        self.batch_calls = []
        self.fail_calls = []
        self.verified = []
        self.boundary_calls = []
        self.save_infos = []
        self.counters = {'optimizer_attempts': 0, 'successful_updates': 0}

    def poll_requests(self):
        pass

    def has_pending(self, *names):
        return self.pending

    def has_verified_save_at(self, epoch, step):
        return (int(epoch), int(step)) in self.reuse_positions

    def counters_snapshot(self):
        return dict(self.counters)

    def on_batch(self, epoch, step, epochs, iters, **kw):
        self.batch_calls.append((epoch, step, dict(kw)))
        if kw.get('optimizer_attempt'):
            self.counters['optimizer_attempts'] += 1
        if kw.get('update_applied') is True:
            self.counters['successful_updates'] += 1

    def mark_verified_save(self, epoch, step, gid):
        self.verified.append((epoch, step, gid))

    def fail_save(self, exc, epoch, step):
        self.fail_calls.append((type(exc).__name__, epoch, step))

    def act_on_boundary(self, epoch, step, epochs, iters, verify_fn=None, terminal=False):
        self.boundary_calls.append((epoch, step, terminal))
        return 'complete' if terminal else 'continue'

    def apply_save_requests(self, save_info):
        self.save_infos.append(copy.deepcopy(save_info))

    def set_validation_status(self, *a, **k):
        pass

def _make_ctx(mod, *, start_epoch=0, start_step=0, committed_position=None,
              expected_gid=None, expected_owner=None, allow_new=False,
              session=None, val_dataset=None, run_meta=None):
    ctx = TrainingContext(
        mod._STAGE, session=session, val_dataset=val_dataset,
        weight_path='w.pth', resume_path='r.pth',
        run_meta=run_meta if run_meta is not None else {'session_id': 'sessA'})
    ctx.initialize(start_epoch=start_epoch, start_step=start_step,
                   committed_position=committed_position,
                   expected_gid=expected_gid, expected_owner=expected_owner,
                   allow_new=allow_new)
    return ctx


def _run_loop(mod, *, ctx=None, pass_ctx=True, start_step=0, iters=1, epoch=0,
              accum=1, interval=1, epochs=2, session=None, calls=None,
              commit_impl=None, scaler_enabled=False, scaler_skip=False,
              run_meta=None):
    if calls is None:
        calls = []

    def fake_pair(model, optimizer, scaler, e, s, meta, wandb=None, session_counters=None):
        return {}, {'epoch': e, 'step': s, 'run_meta': meta,
                    'session_counters': session_counters}

    def commit_generation(weight_path, resume_path, weight_obj, resume_data, *a, **k):
        record = {
            'epoch': int(resume_data['epoch']),
            'step': int(resume_data['step']),
            'kwargs': dict(k),
            'session_counters': resume_data.get('session_counters'),
        }
        calls.append(record)
        if commit_impl is None:
            gid = 'g_%d_%d_%d' % (record['epoch'], record['step'], len(calls))
            record['gid'] = gid
            return gid, {}
        gid, ref = commit_impl(record)
        record['gid'] = gid
        return gid, ref

    mod_args = SimpleNamespace(
        save_interval=interval, accumulation_steps=accum, eval_interval=0,
        log_interval=10 ** 9, learning_rate=0.001, epochs=epochs,
        warmup_ratio=0.0, grad_clip=1.0, device='cpu')
    values = {
        'args': mod_args,
        'autocast_ctx': nullcontext(),
        'model': _StubModel(),
        'optimizer': _StubOptimizer(),
        'scaler': _StubScaler(enabled=scaler_enabled, skip=scaler_skip),
        'is_main_process': lambda: True,
        'assert_within_sandbox': lambda p: None,
        'make_pair_payloads': fake_pair,
        'commit_generation': commit_generation,
        'Logger': lambda *a, **k: None,
        'session': session,
        'val_ds': None,
    }
    with _patched(mod, values):
        loader = ((torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
                  for _ in range(start_step + 1, iters + 1))
        meta = run_meta if run_meta is not None else {'session_id': 'sessA'}
        if pass_ctx:
            mod.train_epoch(epoch, loader, iters, 'w.pth', 'r.pth', meta,
                            start_step=start_step, ctx=ctx)
        else:
            mod.train_epoch(epoch, loader, iters, 'w.pth', 'r.pth', meta,
                            start_step=start_step)
    return calls
