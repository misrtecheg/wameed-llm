"""Focused P5.2 Item 4 parity tests for the explicit TrainingContext.

The protected trainers run with tiny CPU stubs so the real train_epoch control flow,
session callbacks and commit arguments are exercised without training a model. No real
out/, checkpoints/ or runs/ files are touched and no network is used.
"""
import ast
import copy
import inspect
import os
import re
import sys
import textwrap
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.train_full_sft as sft_trainer
import trainer.train_pretrain as pre_trainer
from trainer.trainer_utils import (
    ResumeError, capture_rng_state, get_lr as _real_get_lr,
    make_pair_payloads as _real_make_pair_payloads,
    next_epoch_save_step as _real_next_epoch_save_step, setup_seed,
)
from trainer.validation import (
    evaluate_validation as _real_evaluate_validation,
    initial_validation_due as _real_initial_validation_due,
    validation_due as _real_validation_due,
)
from wameed.training.context import TrainingContext
from wameed.training.engine import TrainingEngine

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


# --- P5.3 characterization fixture ------------------------------------------------
# These helpers run the real train_epoch loops with deterministic tiny CPU tensors,
# a tiny differentiable model and real AdamW. They are also imported by a private
# temporary probe to freeze pre-refactor traces for cross-revision parity checks.

def _clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {_clone(k): _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone(v) for v in value)
    return copy.deepcopy(value)


def _trace_differences(expected, actual, path='trace'):
    diffs = []
    if isinstance(expected, torch.Tensor) or isinstance(actual, torch.Tensor):
        if not (isinstance(expected, torch.Tensor) and isinstance(actual, torch.Tensor)):
            return ['%s: tensor vs %s' % (path, type(actual).__name__)]
        if expected.dtype != actual.dtype:
            diffs.append('%s: dtype %s != %s' % (path, expected.dtype, actual.dtype))
        if tuple(expected.shape) != tuple(actual.shape):
            diffs.append('%s: shape %s != %s' % (path, tuple(expected.shape), tuple(actual.shape)))
        elif not torch.equal(expected, actual):
            diffs.append('%s: tensor values differ' % path)
        return diffs
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected) != set(actual):
            diffs.append('%s: keys %r != %r' % (
                path, sorted(map(repr, expected)), sorted(map(repr, actual))))
        for key in sorted(set(expected) & set(actual), key=repr):
            diffs.extend(_trace_differences(expected[key], actual[key], '%s.%s' % (path, key)))
        return diffs
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            diffs.append('%s: length %d != %d' % (path, len(expected), len(actual)))
        for i, (a, b) in enumerate(zip(expected, actual)):
            diffs.extend(_trace_differences(a, b, '%s[%d]' % (path, i)))
        return diffs
    if type(expected) is not type(actual) or expected != actual:
        diffs.append('%s: %r != %r' % (path, expected, actual))
    return diffs


def _label_row(stage, tokens):
    if stage == 'pretrain':
        # Full-token labels: positions 0..5 are targets (position 5 is a genuine EOS),
        # while padding positions 6..7 are masked. PAD == EOS == 15.
        return list(tokens[:6]) + [-100, -100]
    if stage == 'full_sft':
        # Assistant-only targets: prompt positions 0..1 masked, assistant positions 2..5
        # retained (including genuine EOS at 5), padding positions 6..7 masked.
        return [-100, -100] + list(tokens[2:6]) + [-100, -100]
    raise ValueError(stage)


def _synthetic_batches(stage, count=10):
    batches = []
    for b in range(1, count + 1):
        ids_rows = []
        label_rows = []
        for j in range(2):
            tokens = [((b * 3 + j * 5 + k * 2) % 14) + 1 for k in range(5)] + [15, 15, 15]
            ids_rows.append(tokens)
            label_rows.append(_label_row(stage, tokens))
        batches.append((torch.tensor(ids_rows, dtype=torch.long),
                        torch.tensor(label_rows, dtype=torch.long)))
    return batches


def _synthetic_validation_dataset(stage):
    items = []
    for i in range(3):
        tokens = [((5 + i * 7 + k * 3) % 13) + 1 for k in range(5)] + [15, 15, 15]
        items.append((torch.tensor(tokens, dtype=torch.long),
                      torch.tensor(_label_row(stage, tokens), dtype=torch.long)))
    return items


class _Probe:
    def __init__(self):
        self.events = []
        self.fc = 0
        self.forward_log = []
        self.get_lr_calls = []
        self.logger_messages = []
        self.tracker_logs = []
        self.payloads = []
        self.commits = []
        self.validation_calls = []
        self.validation_due_calls = []
        self.initial_validation_due_calls = []
        self.next_epoch_save_step_calls = []
        self.sandbox_paths = []
        self.optimizer = None
        self.optimizer_steps = 0
        self.zero_grad_checks = []
        self.resolve_calls = []
        self.committed = None

    def event(self, name, **payload):
        self.events.append((int(self.fc), str(name), _clone(payload)))


class _TinyLM(torch.nn.Module):
    def __init__(self, probe, vocab_size=16, dim=8, aux_scale=0.3):
        super().__init__()
        self.probe = probe
        self.vocab_size = vocab_size
        self.aux_scale = aux_scale
        self.embed = torch.nn.Embedding(vocab_size, dim)
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(dim, vocab_size, bias=False)

    def train(self, mode=True):
        result = torch.nn.Module.train(self, mode)
        self.probe.event('model_train', mode=bool(mode))
        return result

    def eval(self):
        result = torch.nn.Module.train(self, False)
        self.probe.event('model_eval')
        return result

    def forward(self, input_ids, labels=None):
        training = labels is not None
        grads_present = any(p.grad is not None for p in self.parameters())
        if training:
            self.probe.fc += 1
        h = self.embed(input_ids)
        h = self.dropout(h)
        logits = self.head(h)
        entry = {
            'training': bool(training),
            'step': int(self.probe.fc) if training else None,
            'fc': int(self.probe.fc),
            'mode_training': bool(self.training),
            'input_ids': input_ids.detach().clone(),
            'labels': labels.detach().clone() if training else None,
            'grads_present_before': bool(grads_present),
            'param_lrs': ([float(g['lr']) for g in self.probe.optimizer.param_groups]
                          if self.probe.optimizer is not None else []),
            'loss': None,
            'aux_loss': None,
        }
        if training:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.reshape(-1, self.vocab_size),
                                   shift_labels.reshape(-1), ignore_index=-100)
            aux = (h.float() ** 2).mean() * self.aux_scale
            entry['loss'] = loss.detach().clone()
            entry['aux_loss'] = aux.detach().clone()
            self.probe.forward_log.append(entry)
            self.probe.event('forward_train', step=int(self.probe.fc))
            return SimpleNamespace(loss=loss, aux_loss=aux, logits=logits)
        self.probe.forward_log.append(entry)
        self.probe.event('forward_eval', fc=int(self.probe.fc))
        return SimpleNamespace(logits=logits)


class _SpyScaler:
    def __init__(self, probe):
        self._probe = probe
        self._real = torch.amp.GradScaler('cpu', enabled=False)

    def is_enabled(self):
        return self._real.is_enabled()

    def get_scale(self):
        return self._real.get_scale()

    def state_dict(self):
        return self._real.state_dict()

    def scale(self, loss):
        self._probe.event('scaler_scale', enabled=bool(self.is_enabled()))
        scaled = self._real.scale(loss)
        probe = self._probe

        class _Scaled:
            def backward(_inner):
                probe.event('backward')
                return scaled.backward()

        return _Scaled()

    def unscale_(self, optimizer):
        self._probe.event('scaler_unscale')
        return self._real.unscale_(optimizer)

    def step(self, optimizer):
        self._probe.event('scaler_step')
        result = self._real.step(optimizer)
        self._probe.event('scaler_step_done')
        return result

    def update(self):
        self._probe.event('scaler_update')
        return self._real.update()


class _SpyAdamW(torch.optim.AdamW):
    def __init__(self, params, probe, **kwargs):
        self._probe = probe
        super().__init__(params, **kwargs)

    def step(self, closure=None):
        self._probe.optimizer_steps += 1
        self._probe.event('optimizer_step_start')
        result = super().step(closure=closure)
        self._probe.event('optimizer_step_done')
        return result

    def zero_grad(self, set_to_none=True):
        params = [p for g in self.param_groups for p in g['params']]
        had = any(p.grad is not None for p in params)
        self._probe.event('zero_grad_call', set_to_none=bool(set_to_none), had_grads=bool(had))
        result = super().zero_grad(set_to_none=set_to_none)
        all_none = all(p.grad is None for p in params)
        self._probe.zero_grad_checks.append({
            'set_to_none': bool(set_to_none),
            'had_grads': bool(had),
            'all_none_after': bool(all_none),
        })
        self._probe.event('zero_grad_done', all_none_after=bool(all_none))
        return result


class _ObserverSession:
    def __init__(self, probe, pause_at_step=8):
        self.probe = probe
        self.pause_at_step = pause_at_step
        self.pending = set()
        self.counters = {'optimizer_attempts': 0, 'successful_updates': 0}
        self.events = []
        self.batch_calls = []
        self.verified = []
        self.fail_calls = []
        self.validation_statuses = []
        self.save_requests = []
        self.verify_calls = []

    def _rec(self, event, **extra):
        record = {'event': event, 'fc': int(self.probe.fc)}
        record.update(_clone(extra))
        self.events.append(record)
        payload = {k: v for k, v in record.items() if k != 'event'}
        self.probe.event('session_' + event, **payload)

    def poll_requests(self):
        step = self.pause_at_step
        sets_pause = (step is not None and self.probe.fc == int(step)
                      and len(self.batch_calls) == int(step) - 1)
        if sets_pause:
            self.pending.add('pause')
        self._rec('poll', sets_pause=bool(sets_pause), pending=sorted(self.pending))

    def has_pending(self, *names):
        result = [n for n in names if n in self.pending]
        self._rec('has_pending', names=list(names), result=result)
        return result

    def has_verified_save_at(self, epoch, step):
        result = False
        self._rec('has_verified_save_at', epoch=int(epoch), step=int(step), result=bool(result))
        return result

    def counters_snapshot(self):
        snapshot = dict(self.counters)
        self._rec('counters_snapshot', value=dict(snapshot))
        return snapshot

    def on_batch(self, epoch, step, epochs, iters, **kw):
        if kw.get('optimizer_attempt'):
            self.counters['optimizer_attempts'] += 1
        if kw.get('update_applied') is True:
            self.counters['successful_updates'] += 1
        self.batch_calls.append({
            'epoch': int(epoch), 'step': int(step), 'epochs': int(epochs), 'iters': int(iters),
            'kwargs': _clone(kw), 'counters_after': dict(self.counters),
        })
        self._rec('on_batch', epoch=int(epoch), step=int(step), epochs=int(epochs),
                  iters=int(iters), kwargs=_clone(kw), counters_after=dict(self.counters))

    def mark_verified_save(self, epoch, step, gid):
        self.verified.append((int(epoch), int(step), gid))
        self._rec('mark_verified_save', epoch=int(epoch), step=int(step), gid=gid)

    def fail_save(self, exc, epoch, step):
        self.fail_calls.append((type(exc).__name__, int(epoch), int(step)))
        self._rec('fail_save', error_type=type(exc).__name__, epoch=int(epoch), step=int(step))

    def _verify(self, verify_fn):
        try:
            result = verify_fn()
        except Exception as exc:
            self._rec('verify_error', error_type=type(exc).__name__, message=str(exc))
            raise
        self.verify_calls.append({'fc': int(self.probe.fc), 'result': result})
        self._rec('verify_call', result=result)
        return bool(result)

    def act_on_boundary(self, epoch, step, epochs, iters, verify_fn=None, terminal=False):
        self._rec('act_on_boundary_enter', epoch=int(epoch), step=int(step),
                  terminal=bool(terminal), pending=sorted(self.pending))
        if terminal:
            self.apply_save_requests({'epoch': int(epoch), 'batch': int(step)})
            self._rec('act_on_boundary_exit', epoch=int(epoch), step=int(step), result='complete')
            return 'complete'
        if 'stop' in self.pending:
            if verify_fn is not None:
                self._verify(verify_fn)
            raise RuntimeError('stop was not expected in the characterization fixture')
        if 'pause' in self.pending:
            if verify_fn is not None:
                self._verify(verify_fn)
            self.pending.discard('pause')
            self._rec('pause_applied', epoch=int(epoch), step=int(step))
        self._rec('act_on_boundary_exit', epoch=int(epoch), step=int(step), result='continue')
        return 'continue'

    def apply_save_requests(self, save_info):
        self.save_requests.append(_clone(save_info))
        self._rec('apply_save_requests', save_info=_clone(save_info))

    def set_validation_status(self, status, loss=None):
        record = {'status': status, 'loss': loss}
        self.validation_statuses.append(record)
        self._rec('set_validation_status', status=status, loss=loss)


class _Tracker:
    def __init__(self, probe):
        self.probe = probe
        self.id = 'tracker-1'
        self.logs = []

    def log(self, data):
        normalized = {}
        eta_seen = False
        for key, value in data.items():
            if key == 'epoch_time':
                eta_seen = True
                normalized[key] = '<eta>'
                self.probe.event('tracker_log', keys=sorted(data.keys()),
                                 eta_valid=bool(isinstance(value, (int, float)) and value >= 0))
            else:
                normalized[key] = _clone(value)
        if not eta_seen:
            self.probe.event('tracker_log', keys=sorted(data.keys()))
        self.probe.tracker_logs.append(normalized)
        self.logs.append(normalized)


def collect_characterization_trace(mod, stage):
    """Run one real train_epoch with fixed synthetic inputs and return a frozen trace."""
    if stage not in ('pretrain', 'full_sft'):
        raise ValueError(stage)
    seed = 1234 if stage == 'pretrain' else 2345
    setup_seed(seed)
    probe = _Probe()
    batches = _synthetic_batches(stage, 10)
    val_dataset = _synthetic_validation_dataset(stage)
    model = _TinyLM(probe)
    optimizer = _SpyAdamW(model.parameters(), probe, lr=0.01)
    probe.optimizer = optimizer
    scaler = _SpyScaler(probe)
    session = _ObserverSession(probe, pause_at_step=8)
    tracker = _Tracker(probe)
    run_meta = {'session_id': 'sess-char', 'stage': stage, 'plan': 'p5.3-char'}
    args = SimpleNamespace(
        save_interval=3, accumulation_steps=4, eval_interval=3, log_interval=3,
        learning_rate=0.01, epochs=1, warmup_ratio=0.1, grad_clip=1.0,
        device='cpu', batch_size=2)

    def get_lr_spy(current_step, total_steps, lr, warmup_ratio=0.0):
        value = _real_get_lr(current_step, total_steps, lr, warmup_ratio)
        probe.get_lr_calls.append({
            'fc': int(probe.fc), 'current_step': current_step, 'total_steps': total_steps,
            'lr_input': lr, 'warmup_ratio': warmup_ratio, 'returned': value,
        })
        probe.event('get_lr', current_step=current_step, total_steps=total_steps, returned=value)
        return value

    def logger_spy(message):
        normalized = re.sub(r'epoch_time: [0-9.]+min', 'epoch_time: <eta>min', str(message))
        probe.logger_messages.append(normalized)
        probe.event('logger', message=normalized)

    def next_save_spy(start_step, save_interval):
        value = _real_next_epoch_save_step(start_step, save_interval)
        probe.next_epoch_save_step_calls.append({
            'fc': int(probe.fc), 'start_step': start_step,
            'save_interval': save_interval, 'returned': value,
        })
        probe.event('next_epoch_save_step', start_step=start_step,
                    save_interval=save_interval, returned=value)
        return value

    def initial_eval_spy(completed_step, eval_interval):
        value = _real_initial_validation_due(completed_step, eval_interval)
        probe.initial_validation_due_calls.append({
            'fc': int(probe.fc), 'completed_step': completed_step,
            'eval_interval': eval_interval, 'returned': value,
        })
        probe.event('initial_validation_due', completed_step=completed_step,
                    eval_interval=eval_interval, returned=value)
        return value

    def validation_due_spy(epoch, step, epochs, iters, accumulation_steps,
                           eval_interval, next_due):
        value = _real_validation_due(epoch, step, epochs, iters, accumulation_steps,
                                     eval_interval, next_due)
        probe.validation_due_calls.append({
            'fc': int(probe.fc), 'epoch': int(epoch), 'step': int(step),
            'epochs': int(epochs), 'iters': int(iters),
            'accumulation_steps': int(accumulation_steps),
            'eval_interval': int(eval_interval), 'next_due_in': next_due,
            'due': bool(value[0]), 'next_due_out': value[1],
        })
        probe.event('validation_due', step=int(step), due=bool(value[0]),
                    next_due=value[1])
        return value

    def evaluate_spy(model_arg, dataset_arg, device_arg, batch_size=8):
        probe.event('validation_start', batch_size=int(batch_size))
        result = _real_evaluate_validation(model_arg, dataset_arg, device_arg, batch_size)
        probe.validation_calls.append({
            'fc': int(probe.fc), 'batch_size': int(batch_size), 'result': _clone(result),
        })
        probe.event('validation_end', loss=float(result['validation_loss']),
                    valid_targets=int(result['valid_target_tokens']))
        return result

    def make_pair_spy(model_arg, optimizer_arg, scaler_arg, epoch, step, meta, wandb=None,
                      session_counters=None):
        probe.event('make_pair_payloads', epoch=int(epoch), step=int(step),
                    session_counters=_clone(session_counters))
        weight_obj, resume_data = _real_make_pair_payloads(
            model_arg, optimizer_arg, scaler_arg, epoch, step, meta, wandb=wandb,
            session_counters=session_counters)
        probe.payloads.append({
            'epoch': int(epoch), 'step': int(step),
            'session_counters': _clone(session_counters),
            'weight_obj': _clone(weight_obj), 'resume_data': _clone(resume_data),
        })
        probe.event('make_pair_payloads_done', epoch=int(epoch), step=int(step))
        return weight_obj, resume_data

    def commit_spy(weight_path, resume_path, weight_obj, resume_data, *args, **kwargs):
        epoch = int(resume_data['epoch'])
        step = int(resume_data['step'])
        seq = len(probe.commits) + 1
        gid = 'gid-%d-%d-%d' % (epoch, step, seq)
        ref = {'gid': gid, 'position': {'epoch': epoch, 'step': step},
               'epoch': epoch, 'step': step}
        probe.committed = _clone(ref)
        probe.commits.append({
            'gid': gid, 'epoch': epoch, 'step': step,
            'kwargs': _clone(kwargs), 'args': _clone(list(args)),
            'session_counters': _clone(resume_data.get('session_counters')),
            'weight_path': weight_path, 'resume_path': resume_path,
            'wandb_id': resume_data.get('wandb_id'),
            'position': {'epoch': epoch, 'step': step},
        })
        probe.event('commit_generation', gid=gid, epoch=epoch, step=step,
                    kwargs=_clone(kwargs))
        return gid, _clone(ref)

    def resolve_spy(weight_path, resume_path, allow_legacy_uncommitted=False):
        gid = probe.committed.get('gid') if isinstance(probe.committed, dict) else None
        probe.resolve_calls.append({
            'fc': int(probe.fc), 'weight_path': weight_path, 'resume_path': resume_path,
            'allow_legacy_uncommitted': allow_legacy_uncommitted,
            'committed': _clone(probe.committed),
        })
        probe.event('resolve_committed', gid=gid)
        return weight_path, resume_path, _clone(probe.committed)

    def sandbox_spy(path):
        probe.sandbox_paths.append(path)
        probe.event('sandbox_check', path=path)
        return os.path.abspath(path)

    def main_process_spy():
        probe.event('is_main_process')
        return True

    ctx = _make_ctx(mod, session=session, val_dataset=val_dataset,
                    run_meta=run_meta, allow_new=True)
    values = {
        'args': args,
        'autocast_ctx': nullcontext(),
        'model': model,
        'optimizer': optimizer,
        'scaler': scaler,
        'is_main_process': main_process_spy,
        'assert_within_sandbox': sandbox_spy,
        'make_pair_payloads': make_pair_spy,
        'commit_generation': commit_spy,
        'resolve_committed': resolve_spy,
        'Logger': logger_spy,
        'get_lr': get_lr_spy,
        'next_epoch_save_step': next_save_spy,
        'initial_validation_due': initial_eval_spy,
        'validation_due': validation_due_spy,
        'evaluate_validation': evaluate_spy,
        'session': None,
        'val_ds': None,
    }
    loader = ((ids.clone(), labels.clone()) for ids, labels in batches)
    with _patched(mod, values):
        returned = mod.train_epoch(0, loader, 10, 'w.pth', 'r.pth', run_meta,
                                   start_step=0, wandb=tracker, ctx=ctx)
    ctx_state = {
        'start_position': ctx.start_position,
        'committed_position': ctx.committed_position,
        'expected_gid': ctx.expected_gid,
        'expected_owner': ctx.expected_owner,
        'allow_new': ctx.allow_new,
        'work_attempted': ctx.work_attempted,
    }
    trace = {
        'stage': stage,
        'settings': {
            'epoch': 0, 'iters': 10, 'start_step': 0, 'accumulation_steps': 4,
            'save_interval': 3, 'eval_interval': 3, 'log_interval': 3, 'epochs': 1,
            'learning_rate': 0.01, 'warmup_ratio': 0.1, 'grad_clip': 1.0,
            'batch_size': 2, 'seed': seed,
        },
        'inputs': {
            'batches': _clone([(ids.clone(), labels.clone()) for ids, labels in batches]),
            'validation': _clone([(ids.clone(), labels.clone()) for ids, labels in val_dataset]),
        },
        'forward_log': _clone(probe.forward_log),
        'session': {
            'events': _clone(session.events),
            'batch_calls': _clone(session.batch_calls),
            'counters': dict(session.counters),
            'verified': _clone(session.verified),
            'fail_calls': _clone(session.fail_calls),
            'validation_statuses': _clone(session.validation_statuses),
            'save_requests': _clone(session.save_requests),
            'verify_calls': _clone(session.verify_calls),
            'pending': sorted(session.pending),
        },
        'optimizer': {
            'step_calls': int(probe.optimizer_steps),
            'zero_grad_checks': _clone(probe.zero_grad_checks),
            'final_param_lrs': [float(g['lr']) for g in optimizer.param_groups],
            'final_state_dict': _clone(optimizer.state_dict()),
        },
        'scaler': {
            'enabled': bool(scaler.is_enabled()),
            'final_scale': float(scaler.get_scale()),
            'final_state_dict': _clone(scaler.state_dict()),
        },
        'saves': _clone(probe.commits),
        'payloads': _clone(probe.payloads),
        'validation_calls': _clone(probe.validation_calls),
        'schedule': {
            'next_epoch_save_step_calls': _clone(probe.next_epoch_save_step_calls),
            'initial_validation_due_calls': _clone(probe.initial_validation_due_calls),
            'validation_due_calls': _clone(probe.validation_due_calls),
        },
        'get_lr_calls': _clone(probe.get_lr_calls),
        'logger_messages': list(probe.logger_messages),
        'tracker_logs': _clone(probe.tracker_logs),
        'events': _clone(probe.events),
        'sandbox_paths': _clone(probe.sandbox_paths),
        'resolve_calls': _clone(probe.resolve_calls),
        'final': {
            'model_state_dict': _clone(model.state_dict()),
            'model_training': bool(model.training),
            'optimizer_state_dict': _clone(optimizer.state_dict()),
            'scaler_state_dict': _clone(scaler.state_dict()),
            'rng_state': _clone(capture_rng_state()),
            'grads_all_none': all(p.grad is None for p in model.parameters()),
            'ctx': _clone(ctx_state),
            'session_counters': dict(session.counters),
        },
        'return_value': returned,
    }
    return _clone(trace)


class ContextStateTests(unittest.TestCase):
    def test_context_has_explicit_attempt_local_state_only(self):
        import wameed.training.context as ctx_mod
        self.assertFalse(hasattr(ctx_mod, 'torch'))
        self.assertEqual(TrainingContext.STAGES, ('pretrain', 'full_sft'))
        with self.assertRaises(ValueError):
            TrainingContext('unknown')

        session = object()
        tensor = torch.zeros(1)
        meta = {'session_id': 'sessA'}
        a = TrainingContext('pretrain', session=session, val_dataset=tensor,
                            weight_path='w.pth', resume_path='r.pth', run_meta=meta)
        b = TrainingContext('full_sft')
        self.assertFalse(hasattr(a, '__dict__'))
        self.assertIs(a.session, session)
        self.assertIs(a.val_dataset, tensor)
        self.assertIs(a.run_meta, meta)
        self.assertFalse(a.work_attempted)
        self.assertIsNone(a.committed_position)
        self.assertIsNone(a.expected_gid)
        self.assertIsNone(a.expected_owner)
        self.assertFalse(a.allow_new)
        self.assertEqual(a.start_position, (0, 0))
        self.assertFalse(a.should_publish(True))

        a.initialize(start_epoch=2, start_step=7,
                     committed_position={'epoch': 2, 'step': 7},
                     expected_gid='g0', expected_owner='sessA', allow_new=True)
        self.assertEqual(a.start_position, (2, 7))
        self.assertEqual(a.committed_position, (2, 7))
        with self.assertRaises(RuntimeError):
            a.initialize()

        kwargs = a.publication_kwargs()
        self.assertEqual(kwargs, {
            'allow_new_session': True,
            'expected_prev_gid': 'g0',
            'expected_owner_session': 'sessA',
        })
        kwargs['expected_prev_gid'] = 'mutated'
        self.assertEqual(a.expected_gid, 'g0')

        with self.assertRaises(ValueError):
            a.record_commit('', epoch=0, step=0)
        with self.assertRaises(ValueError):
            a.record_commit('g1', epoch=-1, step=0)
        self.assertEqual(a.expected_gid, 'g0')
        self.assertEqual(a.committed_position, (2, 7))

        a.note_optimizer_attempt()
        self.assertTrue(a.work_attempted)
        self.assertTrue(a.should_publish(True))
        self.assertFalse(a.should_publish(False))
        a.record_commit('g1', epoch=3, step=9)
        self.assertEqual(a.expected_gid, 'g1')
        self.assertIsNone(a.expected_owner)
        self.assertFalse(a.allow_new)
        self.assertEqual(a.committed_position, (3, 9))

        self.assertEqual(b.start_position, (0, 0))
        self.assertFalse(b.work_attempted)
        self.assertEqual(b.publication_kwargs(), {
            'allow_new_session': False,
            'expected_prev_gid': None,
            'expected_owner_session': None,
        })
        with self.assertRaises(ValueError):
            b.initialize(start_epoch=True)


class TrainerParityTests(unittest.TestCase):
    def test_two_independent_invocations_in_one_process(self):
        for mod in TRAINERS:
            self.assertFalse(hasattr(mod, 'DID_WORK'))
            self.assertFalse(hasattr(mod, 'COMMIT_CTX'))
            session_a = _FakeSession()
            ctx_a = _make_ctx(mod, session=session_a, allow_new=True)
            calls_a = _run_loop(mod, ctx=ctx_a, iters=1, interval=1, session=session_a)
            self.assertEqual(len(calls_a), 1)
            self.assertEqual(calls_a[0]['kwargs'], {
                'allow_new_session': True,
                'expected_prev_gid': None,
                'expected_owner_session': None,
            })
            self.assertTrue(ctx_a.work_attempted)
            self.assertEqual(ctx_a.expected_gid, 'g_0_1_1')
            self.assertIsNone(ctx_a.expected_owner)
            self.assertFalse(ctx_a.allow_new)
            self.assertEqual(ctx_a.committed_position, (0, 1))

            session_b = _FakeSession()
            ctx_b = _make_ctx(mod, start_step=1, session=session_b,
                              committed_position=(0, 1),
                              expected_gid='g_0_1_1', expected_owner=None, allow_new=False)
            calls_b = _run_loop(mod, ctx=ctx_b, start_step=1, iters=2,
                                interval=1, session=session_b)
            self.assertEqual(len(calls_b), 1)
            self.assertEqual(calls_b[0]['step'], 2)
            self.assertEqual(calls_b[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': 'g_0_1_1',
                'expected_owner_session': None,
            })
            self.assertEqual(ctx_b.expected_gid, 'g_0_2_1')
            self.assertEqual(ctx_b.committed_position, (0, 2))
            # The first invocation's context did not change with the second.
            self.assertEqual(ctx_a.expected_gid, 'g_0_1_1')
            self.assertEqual(ctx_a.committed_position, (0, 1))
            self.assertEqual(mod.session, None)
            self.assertEqual(mod.val_ds, None)
            self.assertFalse(hasattr(mod, 'DID_WORK'))
            self.assertFalse(hasattr(mod, 'COMMIT_CTX'))

    def test_failed_save_keeps_previous_expectations_then_retry_after_commit(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session, committed_position=(0, 0),
                            expected_gid='gprev', expected_owner='sessA', allow_new=False)
            calls = []
            boom = RuntimeError('simulated save failure')

            def fail_commit(record):
                raise boom

            with self.assertRaises(RuntimeError) as cm:
                _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session,
                          calls=calls, commit_impl=fail_commit)
            self.assertIs(cm.exception, boom)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': 'gprev',
                'expected_owner_session': 'sessA',
            })
            self.assertEqual(session.fail_calls, [('RuntimeError', 0, 1)])
            self.assertTrue(ctx.work_attempted)
            self.assertEqual(ctx.expected_gid, 'gprev')
            self.assertEqual(ctx.expected_owner, 'sessA')
            self.assertFalse(ctx.allow_new)
            self.assertEqual(ctx.committed_position, (0, 0))
            self.assertEqual(ctx.publication_kwargs(), {
                'allow_new_session': False,
                'expected_prev_gid': 'gprev',
                'expected_owner_session': 'sessA',
            })
            self.assertEqual(session.counters, {
                'optimizer_attempts': 1, 'successful_updates': 1})
            self.assertEqual(calls[0]['session_counters'], {
                'optimizer_attempts': 1, 'successful_updates': 1})

            session2 = _FakeSession()
            ctx2 = _make_ctx(mod, session=session2, committed_position=(0, 0),
                             expected_gid='gprev', expected_owner='sessA', allow_new=False)
            calls2 = []
            _run_loop(mod, ctx=ctx2, iters=1, interval=1, session=session2, calls=calls2)
            self.assertEqual(len(calls2), 1)
            self.assertEqual(calls2[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': 'gprev',
                'expected_owner_session': 'sessA',
            })
            new_gid = calls2[0]['gid']
            self.assertEqual(ctx2.expected_gid, new_gid)
            self.assertIsNone(ctx2.expected_owner)
            self.assertFalse(ctx2.allow_new)
            self.assertEqual(ctx2.committed_position, (0, 1))
            self.assertEqual(session2.fail_calls, [])
            self.assertEqual(session2.verified, [(0, 1, new_gid)])

    def test_each_successful_commit_advances_context(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session, allow_new=True)
            calls = []
            _run_loop(mod, ctx=ctx, iters=3, interval=1, session=session, calls=calls)
            self.assertEqual([c['step'] for c in calls], [1, 2, 3])
            self.assertEqual([c['kwargs'] for c in calls], [
                {'allow_new_session': True, 'expected_prev_gid': None,
                 'expected_owner_session': None},
                {'allow_new_session': False, 'expected_prev_gid': 'g_0_1_1',
                 'expected_owner_session': None},
                {'allow_new_session': False, 'expected_prev_gid': 'g_0_2_2',
                 'expected_owner_session': None},
            ])
            self.assertEqual([c['gid'] for c in calls],
                             ['g_0_1_1', 'g_0_2_2', 'g_0_3_3'])
            self.assertEqual(ctx.expected_gid, 'g_0_3_3')
            self.assertIsNone(ctx.expected_owner)
            self.assertFalse(ctx.allow_new)
            self.assertEqual(ctx.committed_position, (0, 3))
            self.assertTrue(ctx.work_attempted)
            self.assertTrue(ctx.should_publish(True))
            self.assertFalse(ctx.should_publish(False))
            self.assertEqual(session.verified, [
                (0, 1, 'g_0_1_1'), (0, 2, 'g_0_2_2'), (0, 3, 'g_0_3_3')])

    def test_scaler_skip_marks_attempt_without_applied_update(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session)
            calls = []
            _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session,
                      calls=calls, scaler_enabled=True, scaler_skip=True)
            self.assertTrue(ctx.work_attempted)
            self.assertEqual(len(session.batch_calls), 1)
            kw = session.batch_calls[0][2]
            self.assertTrue(kw['optimizer_attempt'])
            self.assertIs(kw['update_applied'], False)
            self.assertEqual(session.counters, {
                'optimizer_attempts': 1, 'successful_updates': 0})
            self.assertEqual(calls[0]['session_counters'], {
                'optimizer_attempts': 1, 'successful_updates': 0})
            self.assertEqual(ctx.expected_gid, 'g_0_1_1')
            for attr in ('optimizer_attempts', 'successful_updates',
                         'counters', 'counters_snapshot'):
                self.assertFalse(hasattr(ctx, attr))

    def test_old_train_epoch_signature_remains_compatible(self):
        for mod in TRAINERS:
            session = _FakeSession()
            calls = []
            _run_loop(mod, pass_ctx=False, iters=1, interval=1,
                      session=session, calls=calls)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': None,
                'expected_owner_session': None,
            })
            self.assertEqual(session.counters, {
                'optimizer_attempts': 1, 'successful_updates': 1})
            self.assertEqual(calls[0]['session_counters'], session.counters)
            self.assertFalse(hasattr(mod, 'DID_WORK'))
            self.assertFalse(hasattr(mod, 'COMMIT_CTX'))

    def test_terminal_resume_context_does_no_work_and_publishes_nothing(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session, start_epoch=1, start_step=1,
                            committed_position=(1, 1), expected_gid='gterm',
                            expected_owner='sessA', allow_new=False)
            self.assertFalse(ctx.work_attempted)
            self.assertFalse(ctx.should_publish(True))
            self.assertEqual(ctx.publication_kwargs(), {
                'allow_new_session': False,
                'expected_prev_gid': 'gterm',
                'expected_owner_session': 'sessA',
            })
            calls = []
            # No remaining batches: the loop body never runs, no commit or publication occurs.
            _run_loop(mod, ctx=ctx, start_step=1, iters=1, epoch=1,
                      interval=1, epochs=2, session=session, calls=calls)
            self.assertEqual(calls, [])
            self.assertEqual(session.verified, [])
            self.assertEqual(session.counters, {
                'optimizer_attempts': 0, 'successful_updates': 0})
            self.assertFalse(ctx.work_attempted)
            self.assertFalse(ctx.should_publish(True))
            self.assertEqual(ctx.start_position, (1, 1))
            self.assertEqual(ctx.committed_position, (1, 1))
            self.assertEqual(ctx.expected_gid, 'gterm')


class CharacterizationTests(unittest.TestCase):
    def _event_index(self, events, name, at_fc=None, **fields):
        hits = []
        for i, (ev_fc, ev_name, payload) in enumerate(events):
            if ev_name != name:
                continue
            if at_fc is not None and ev_fc != at_fc:
                continue
            if all(payload.get(k) == v for k, v in fields.items()):
                hits.append(i)
        self.assertEqual(len(hits), 1,
                         'event %s at_fc=%r fields=%r hits=%r' % (name, at_fc, fields, hits))
        return hits[0]

    def _assert_stage_trace(self, trace, stage):
        self.assertEqual(trace['stage'], stage)
        self.assertIsNone(trace['return_value'])
        s = trace['settings']
        self.assertEqual((s['iters'], s['accumulation_steps'], s['save_interval'],
                          s['eval_interval'], s['log_interval'], s['epochs']),
                         (10, 4, 3, 3, 3, 1))
        batches = trace['inputs']['batches']
        self.assertEqual(len(batches), 10)
        expected_lrs = [_real_get_lr(step, 10, 0.01, 0.1) for step in range(1, 11)]

        # LR calculation and parameter-group assignment for every batch.
        self.assertEqual([c['current_step'] for c in trace['get_lr_calls']],
                         list(range(1, 11)))
        self.assertEqual([c['total_steps'] for c in trace['get_lr_calls']], [10] * 10)
        self.assertEqual([c['fc'] for c in trace['get_lr_calls']], list(range(0, 10)))
        self.assertEqual([c['returned'] for c in trace['get_lr_calls']], expected_lrs)
        self.assertEqual([c['warmup_ratio'] for c in trace['get_lr_calls']], [0.1] * 10)

        # Sample order, unchanged labels, per-batch LR/loss, gradient accumulation.
        train_forwards = [e for e in trace['forward_log'] if e['training']]
        eval_forwards = [e for e in trace['forward_log'] if not e['training']]
        self.assertEqual(len(train_forwards), 10)
        self.assertEqual(len(eval_forwards), 6)
        for idx, entry in enumerate(train_forwards):
            step = idx + 1
            self.assertEqual(entry['step'], step)
            self.assertTrue(entry['mode_training'])
            self.assertTrue(torch.equal(entry['input_ids'], batches[idx][0]))
            self.assertTrue(torch.equal(entry['labels'], batches[idx][1]))
            self.assertEqual(entry['param_lrs'], [expected_lrs[idx]])
            self.assertTrue(torch.isfinite(entry['loss']))
            self.assertTrue(torch.isfinite(entry['aux_loss']))
            self.assertGreater(float(entry['aux_loss']), 0.0)
            labels = entry['labels']
            if stage == 'pretrain':
                self.assertTrue(bool((labels[:, :6] != -100).all()))
                self.assertTrue(bool((labels[:, 5] == 15).all()))
                self.assertTrue(bool((labels[:, 6:] == -100).all()))
            else:
                self.assertTrue(bool((labels[:, :2] == -100).all()))
                self.assertTrue(bool((labels[:, 2:5] != -100).all()))
                self.assertTrue(bool((labels[:, 5] == 15).all()))
                self.assertTrue(bool((labels[:, 6:] == -100).all()))
            self.assertTrue(bool((entry['input_ids'][:, 6:] == 15).all()))
        self.assertEqual([bool(e['grads_present_before']) for e in train_forwards],
                         [False, True, True, True, False, True, True, True, False, True])

        # Session batch reporting, counters and boundary/attempt flags.
        batch_calls = trace['session']['batch_calls']
        self.assertEqual([c['step'] for c in batch_calls], list(range(1, 11)))
        log_steps = (3, 6, 9, 10)
        boundary_steps = (4, 8, 10)
        for c in batch_calls:
            step = c['step']
            kw = c['kwargs']
            self.assertEqual((c['epoch'], c['epochs'], c['iters']), (0, 1, 10))
            self.assertEqual(kw['lr'], expected_lrs[step - 1])
            self.assertEqual(kw['boundary'], step in boundary_steps)
            self.assertEqual(kw['log'], step in log_steps)
            self.assertEqual(kw['optimizer_attempt'], step in boundary_steps)
            if step in boundary_steps:
                self.assertIs(kw['update_applied'], True)
            else:
                self.assertIsNone(kw['update_applied'])
            raw = train_forwards[step - 1]
            if step in log_steps:
                self.assertAlmostEqual(kw['loss'], float(raw['loss'] + raw['aux_loss']),
                                       places=5)
                self.assertAlmostEqual(kw['aux_loss'], float(raw['aux_loss']), places=6)
            else:
                self.assertIsNone(kw['loss'])
                self.assertIsNone(kw['aux_loss'])
        self.assertEqual(trace['session']['counters'],
                         {'optimizer_attempts': 3, 'successful_updates': 3})
        self.assertEqual(trace['session']['fail_calls'], [])
        self.assertEqual(trace['optimizer']['step_calls'], 3)
        self.assertEqual(trace['optimizer']['zero_grad_checks'], [
            {'set_to_none': True, 'had_grads': True, 'all_none_after': True}] * 3)
        self.assertEqual(trace['optimizer']['final_param_lrs'], [expected_lrs[-1]])
        self.assertTrue(trace['final']['grads_all_none'])

        # Saves at 4, 8 and 10 (last group is short), verification and context advance.
        save_steps = [4, 8, 10]
        self.assertEqual([x['step'] for x in trace['saves']], save_steps)
        self.assertEqual([x['step'] for x in trace['payloads']], save_steps)
        self.assertEqual([x['position'] for x in trace['saves']],
                         [{'epoch': 0, 'step': st} for st in save_steps])
        self.assertEqual([x['gid'] for x in trace['saves']],
                         ['gid-0-4-1', 'gid-0-8-2', 'gid-0-10-3'])
        self.assertEqual([x['args'] for x in trace['saves']], [[], [], []])
        self.assertEqual([x['kwargs'] for x in trace['saves']], [
            {'allow_new_session': True, 'expected_prev_gid': None,
             'expected_owner_session': None},
            {'allow_new_session': False, 'expected_prev_gid': 'gid-0-4-1',
             'expected_owner_session': None},
            {'allow_new_session': False, 'expected_prev_gid': 'gid-0-8-2',
             'expected_owner_session': None},
        ])
        self.assertEqual([x['session_counters'] for x in trace['payloads']], [
            {'optimizer_attempts': 1, 'successful_updates': 1},
            {'optimizer_attempts': 2, 'successful_updates': 2},
            {'optimizer_attempts': 3, 'successful_updates': 3},
        ])
        self.assertEqual(trace['session']['verified'],
                         [(0, 4, 'gid-0-4-1'), (0, 8, 'gid-0-8-2'),
                          (0, 10, 'gid-0-10-3')])
        for i, payload in enumerate(trace['payloads']):
            step = save_steps[i]
            self.assertEqual((payload['epoch'], payload['step']), (0, step))
            self.assertEqual(payload['resume_data']['epoch'], 0)
            self.assertEqual(payload['resume_data']['step'], step)
            self.assertEqual(payload['resume_data']['wandb_id'], 'tracker-1')
            self.assertEqual(payload['resume_data']['session_counters'],
                             payload['session_counters'])
            self.assertIn('embed.weight', payload['weight_obj'])
            self.assertEqual(payload['weight_obj']['embed.weight'].dtype, torch.float16)
            self.assertIn('embed.weight', payload['resume_data']['model'])
            self.assertEqual(payload['resume_data']['model']['embed.weight'].dtype,
                             torch.float32)
        self.assertEqual(trace['sandbox_paths'], ['w.pth', 'r.pth'] * 3)
        self.assertEqual(trace['resolve_calls'][0]['fc'], 8)
        self.assertEqual(trace['resolve_calls'][0]['committed']['gid'], 'gid-0-8-2')
        self.assertEqual(trace['final']['ctx'], {
            'start_position': (0, 0),
            'committed_position': (0, 10),
            'expected_gid': 'gid-0-10-3',
            'expected_owner': None,
            'allow_new': False,
            'work_attempted': True,
        })
        self.assertEqual(trace['final']['session_counters'],
                         {'optimizer_attempts': 3, 'successful_updates': 3})

        # Validation at 4, 8 and 10 with restored mode/RNG and no stale metrics.
        val_calls = trace['validation_calls']
        self.assertEqual([c['fc'] for c in val_calls], save_steps)
        valid_targets = 15 if stage == 'pretrain' else 12
        for c in val_calls:
            self.assertEqual(c['batch_size'], 2)
            self.assertEqual(c['result']['valid_target_tokens'], valid_targets)
            self.assertEqual(c['result']['samples'], 3)
            self.assertGreater(c['result']['validation_loss'], 0.0)
            self.assertTrue(c['result']['validation_loss'] < float('inf'))
        self.assertEqual([v['status'] for v in trace['session']['validation_statuses']],
                         ['ok', 'ok', 'ok'])
        self.assertEqual([v['loss'] for v in trace['session']['validation_statuses']],
                         [c['result']['validation_loss'] for c in val_calls])
        self.assertTrue(trace['final']['model_training'])
        self.assertEqual(trace['schedule']['next_epoch_save_step_calls'], [
            {'fc': 0, 'start_step': 0, 'save_interval': 3, 'returned': 3}])
        self.assertEqual(trace['schedule']['initial_validation_due_calls'], [
            {'fc': 0, 'completed_step': 0, 'eval_interval': 3, 'returned': 3}])
        self.assertEqual([x['step'] for x in trace['schedule']['validation_due_calls']],
                         save_steps)
        self.assertEqual([x['next_due_in'] for x in trace['schedule']['validation_due_calls']],
                         [3, 6, 9])
        self.assertEqual([x['next_due_out'] for x in trace['schedule']['validation_due_calls']],
                         [6, 9, 12])
        self.assertEqual([x['due'] for x in trace['schedule']['validation_due_calls']],
                         [True, True, True])

        # Logger/tracker cadence and epoch_time normalization.
        msgs = trace['logger_messages']
        self.assertEqual(len(msgs), 7)
        for idx, step in ((0, 3), (2, 6), (4, 9), (5, 10)):
            self.assertTrue(msgs[idx].startswith('Epoch:[1/1](%d/10), loss: ' % step))
            self.assertIn('lr: %.8f' % expected_lrs[step - 1], msgs[idx])
            self.assertIn('epoch_time: <eta>min', msgs[idx])
        for idx, step in ((1, 4), (3, 8), (6, 10)):
            self.assertTrue(msgs[idx].startswith(
                '[VAL] epoch 1/1 batch %d/10: validation_loss: ' % step))
        tracker_logs = trace['tracker_logs']
        self.assertEqual(len(tracker_logs), 7)
        for idx in (0, 2, 4, 5):
            epoch_step = (3, 6, 9, 10)[(0, 2, 4, 5).index(idx)]
            entry = tracker_logs[idx]
            self.assertEqual(sorted(entry), ['aux_loss', 'epoch_time', 'learning_rate',
                                             'logits_loss', 'loss'])
            self.assertEqual(entry['epoch_time'], '<eta>')
            self.assertEqual(entry['learning_rate'], expected_lrs[epoch_step - 1])
            kw = batch_calls[epoch_step - 1]['kwargs']
            self.assertEqual(entry['loss'], kw['loss'])
            self.assertEqual(entry['aux_loss'], kw['aux_loss'])
            self.assertAlmostEqual(entry['logits_loss'] + entry['aux_loss'],
                                   entry['loss'], places=5)
        for idx, val_idx in ((1, 0), (3, 1), (6, 2)):
            self.assertEqual(tracker_logs[idx],
                             {'validation_loss': val_calls[val_idx]['result']['validation_loss']})

        # Ordered session events: polls, one on_batch, pending pause at 8, terminal save.
        events = trace['session']['events']
        poll_events = [e for e in events if e['event'] == 'poll']
        self.assertEqual([e['fc'] for e in poll_events],
                         [0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10])
        self.assertEqual([e['sets_pause'] for e in poll_events],
                         [False, False, False, False, False, False, False, False,
                          False, True, False, False, False])
        on_batch_events = [e for e in events if e['event'] == 'on_batch']
        self.assertEqual([e['step'] for e in on_batch_events], list(range(1, 11)))
        prev_batch_idx = -1
        for step in range(1, 11):
            idx = next(i for i, e in enumerate(events)
                       if e['event'] == 'on_batch' and e['step'] == step)
            polls_before = [e['fc'] for e in events[prev_batch_idx + 1:idx]
                            if e['event'] == 'poll']
            expected_polls = [step - 1] if step not in boundary_steps else [step - 1, step]
            self.assertEqual(polls_before, expected_polls, 'step %d' % step)
            prev_batch_idx = idx
        pending_events = [e for e in events if e['event'] == 'has_pending']
        self.assertEqual([e['fc'] for e in pending_events], [4, 8, 10])
        self.assertEqual([e['names'] for e in pending_events],
                         [['save', 'pause', 'stop']] * 3)
        self.assertEqual([e['result'] for e in pending_events], [[], ['pause'], []])
        verified_events = [e for e in events if e['event'] == 'has_verified_save_at']
        self.assertEqual([e['fc'] for e in verified_events], [4, 8, 10])
        self.assertEqual([e['result'] for e in verified_events], [False, False, False])
        act_events = [e for e in events if e['event'] == 'act_on_boundary_enter']
        self.assertEqual([e['step'] for e in act_events], [4, 8, 10])
        self.assertEqual([e['terminal'] for e in act_events], [False, False, True])
        self.assertEqual([e['pending'] for e in act_events], [[], ['pause'], []])
        self.assertEqual(trace['session']['verify_calls'], [{'fc': 8, 'result': True}])
        self.assertEqual([e for e in events if e['event'] == 'pause_applied'],
                         [{'event': 'pause_applied', 'fc': 8, 'epoch': 0, 'step': 8}])
        self.assertEqual(trace['session']['save_requests'], [
            {'epoch': 0, 'batch': 4, 'gid': 'gid-0-4-1'},
            {'epoch': 0, 'batch': 8, 'gid': 'gid-0-8-2'},
            {'epoch': 0, 'batch': 10},
        ])
        self.assertEqual([e['save_info'] for e in events
                          if e['event'] == 'apply_save_requests'],
                         trace['session']['save_requests'])
        # Validation and pending control action coincide with the save at step 8.
        self.assertLess(events.index(act_events[1]), events.index(next(
            e for e in events if e['event'] == 'verify_call')))
        self.assertLess(events.index(next(e for e in events if e['event'] == 'verify_call')),
                        events.index(next(e for e in events if e['event'] == 'pause_applied')))

        # Global ordered events around the save/validation/pause boundary at step 8.
        gevents = trace['events']
        self.assertLess(self._event_index(gevents, 'session_poll', at_fc=7),
                        self._event_index(gevents, 'get_lr', at_fc=7, current_step=8))
        self.assertLess(self._event_index(gevents, 'get_lr', at_fc=7, current_step=8),
                        self._event_index(gevents, 'forward_train', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'forward_train', at_fc=8, step=8),
                        self._event_index(gevents, 'scaler_scale', at_fc=8))
        self.assertLess(self._event_index(gevents, 'scaler_update', at_fc=8),
                        self._event_index(gevents, 'session_poll', at_fc=8, sets_pause=True))
        self.assertLess(self._event_index(gevents, 'session_poll', at_fc=8, sets_pause=True),
                        self._event_index(gevents, 'session_on_batch', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'session_on_batch', at_fc=8, step=8),
                        self._event_index(gevents, 'session_has_pending', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_has_pending', at_fc=8),
                        self._event_index(gevents, 'session_counters_snapshot', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_counters_snapshot', at_fc=8),
                        self._event_index(gevents, 'make_pair_payloads', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'make_pair_payloads', at_fc=8, step=8),
                        self._event_index(gevents, 'commit_generation', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'commit_generation', at_fc=8, step=8),
                        self._event_index(gevents, 'session_mark_verified_save', at_fc=8,
                                          step=8))
        self.assertLess(self._event_index(gevents, 'session_mark_verified_save', at_fc=8,
                                          step=8),
                        self._event_index(gevents, 'validation_start', at_fc=8))
        self.assertLess(self._event_index(gevents, 'validation_end', at_fc=8),
                        self._event_index(gevents, 'session_set_validation_status', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_set_validation_status', at_fc=8),
                        self._event_index(gevents, 'session_act_on_boundary_enter', at_fc=8,
                                          step=8))
        self.assertLess(self._event_index(gevents, 'session_act_on_boundary_enter', at_fc=8,
                                          step=8),
                        self._event_index(gevents, 'session_verify_call', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_verify_call', at_fc=8),
                        self._event_index(gevents, 'session_pause_applied', at_fc=8, step=8))

        # Final states are finite FP32/FP64-compatible tensors and deterministic scaler/RNG.
        for key, tensor in trace['final']['model_state_dict'].items():
            self.assertEqual(tensor.dtype, torch.float32, key)
            self.assertTrue(torch.isfinite(tensor).all(), key)
        self.assertTrue(trace['final']['grads_all_none'])
        self.assertEqual(trace['final']['scaler_state_dict'], {})
        self.assertFalse(trace['scaler']['enabled'])
        self.assertIn('torch_cpu', trace['final']['rng_state'])
        self.assertIsInstance(trace['final']['rng_state']['torch_cpu'], torch.Tensor)
        self.assertIn('state', trace['final']['optimizer_state_dict'])

    def test_pretrain_characterization_records_schedule_order_and_state(self):
        trace = collect_characterization_trace(pre_trainer, 'pretrain')
        self._assert_stage_trace(trace, 'pretrain')
        # Deterministic replay of the same frozen fixture.
        again = collect_characterization_trace(pre_trainer, 'pretrain')
        self.assertEqual(_trace_differences(trace, again), [])

    def test_sft_characterization_records_assistant_masks_schedule_and_state(self):
        trace = collect_characterization_trace(sft_trainer, 'full_sft')
        self._assert_stage_trace(trace, 'full_sft')
        again = collect_characterization_trace(sft_trainer, 'full_sft')
        self.assertEqual(_trace_differences(trace, again), [])

    def test_pretrain_and_sft_fixtures_use_distinct_masked_labels(self):
        pre = _synthetic_batches('pretrain')
        sft = _synthetic_batches('full_sft')
        for (p_ids, p_labels), (s_ids, s_labels) in zip(pre, sft):
            self.assertTrue(torch.equal(p_ids, s_ids))
            self.assertFalse(torch.equal(p_labels, s_labels))
            self.assertTrue(bool((p_labels[:, :6] != -100).all()))
            self.assertTrue(bool((p_labels[:, 5] == 15).all()))
            self.assertTrue(bool((p_labels[:, 6:] == -100).all()))
            self.assertTrue(bool((s_labels[:, :2] == -100).all()))
            self.assertTrue(bool((s_labels[:, 2:5] != -100).all()))
            self.assertTrue(bool((s_labels[:, 5] == 15).all()))
            self.assertTrue(bool((s_labels[:, 6:] == -100).all()))
            self.assertTrue(bool((p_ids[:, 6:] == 15).all()))

    def test_trace_comparator_detects_perturbed_scalar_tensor_and_order(self):
        trace = collect_characterization_trace(pre_trainer, 'pretrain')
        self.assertEqual(_trace_differences(trace, _clone(trace)), [])
        bad_scalar = _clone(trace)
        bad_scalar['session']['batch_calls'][2]['kwargs']['lr'] += 0.125
        diffs = _trace_differences(trace, bad_scalar)
        self.assertTrue(any('batch_calls[2].kwargs.lr' in d for d in diffs), diffs)
        bad_tensor = _clone(trace)
        key = sorted(bad_tensor['final']['model_state_dict'])[0]
        changed = bad_tensor['final']['model_state_dict'][key].clone()
        changed.reshape(-1)[0] += 0.5
        bad_tensor['final']['model_state_dict'][key] = changed
        diffs = _trace_differences(trace, bad_tensor)
        self.assertTrue(any('model_state_dict' in d for d in diffs), diffs)
        bad_order = _clone(trace)
        bad_order['forward_log'][0], bad_order['forward_log'][1] = (
            bad_order['forward_log'][1], bad_order['forward_log'][0])
        diffs = _trace_differences(trace, bad_order)
        self.assertTrue(any('forward_log' in d for d in diffs), diffs)


class SaveReuseTests(unittest.TestCase):
    def test_verified_save_reuse_skips_payload_commit_and_context_advance(self):
        for mod in TRAINERS:
            session = _FakeSession(reuse_positions={(0, 1)})
            ctx = _make_ctx(mod, session=session)
            calls = []
            _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session, calls=calls)
            self.assertEqual(calls, [])
            self.assertEqual(session.save_infos,
                             [{'epoch': 0, 'batch': 1, 'reused': True}])
            self.assertEqual(session.verified, [])
            self.assertIsNone(ctx.expected_gid)
            self.assertIsNone(ctx.committed_position)
            self.assertTrue(ctx.work_attempted)
            self.assertEqual(session.counters,
                             {'optimizer_attempts': 1, 'successful_updates': 1})


class _VerifyCaptureSession(_FakeSession):
    def __init__(self, reuse_positions=()):
        super().__init__(pending=False, reuse_positions=reuse_positions)
        self.verify_results = []
        self.verify_errors = []

    def act_on_boundary(self, epoch, step, epochs, iters, verify_fn=None, terminal=False):
        self.boundary_calls.append((epoch, step, terminal))
        try:
            value = verify_fn()
        except Exception as exc:
            self.verify_errors.append(exc)
            raise
        self.verify_results.append((value, terminal))
        return 'complete' if terminal else 'continue'


class EngineForwardingTests(unittest.TestCase):
    def test_both_wrappers_forward_once_to_same_training_engine(self):
        self.assertIs(pre_trainer.TrainingEngine, TrainingEngine)
        self.assertIs(sft_trainer.TrainingEngine, TrainingEngine)
        for mod in TRAINERS:
            ctx = _make_ctx(mod, session=object(), val_dataset=object(),
                            run_meta={'session_id': 'ctx-meta'})
            args = SimpleNamespace(save_interval=3)
            sentinel_lr = lambda *a, **k: 0.5
            sentinel_log = lambda *a, **k: None
            records = []

            def spy_run(self, epoch, loader, iters, start_step=0, wandb=None):
                records.append(self)
                return None

            values = {
                'args': args, 'model': _StubModel(), 'optimizer': _StubOptimizer(),
                'scaler': _StubScaler(), 'autocast_ctx': nullcontext(),
                'get_lr': sentinel_lr, 'Logger': sentinel_log,
            }
            with _patched(mod, values), _patched(TrainingEngine, {'run': spy_run}):
                returned = mod.train_epoch(
                    2, iter(()), 7, 'arg-w.pth', 'arg-r.pth', {'session_id': 'arg-meta'},
                    start_step=4, wandb=object(), ctx=ctx)
            self.assertIsNone(returned)
            self.assertEqual(len(records), 1)
            engine = records[0]
            self.assertIs(type(engine), TrainingEngine)
            self.assertIs(engine.strategy, mod.STRATEGY)
            self.assertIs(engine.ctx, ctx)
            self.assertIs(engine.plan, args)
            self.assertIs(engine.session, ctx.session)
            self.assertIs(engine.validation_dataset, ctx.val_dataset)
            self.assertEqual((engine.weight_path, engine.resume_path, engine.run_meta),
                             ('w.pth', 'r.pth', {'session_id': 'ctx-meta'}))
            self.assertIs(engine.get_lr, sentinel_lr)
            self.assertIs(engine.logger, sentinel_log)

            # Omitting ctx builds and initializes the legacy compatibility context.
            records.clear()
            compat_session = object()
            compat_val = object()
            legacy = {
                'args': args, 'model': _StubModel(), 'optimizer': _StubOptimizer(),
                'scaler': _StubScaler(), 'autocast_ctx': nullcontext(),
                'session': compat_session, 'val_ds': compat_val,
                'get_lr': sentinel_lr, 'Logger': sentinel_log,
            }
            with _patched(mod, legacy), _patched(TrainingEngine, {'run': spy_run}):
                returned = mod.train_epoch(
                    1, iter(()), 5, 'arg-w.pth', 'arg-r.pth', {'session_id': 'arg-meta'},
                    start_step=2)
            self.assertIsNone(returned)
            self.assertEqual(len(records), 1)
            engine = records[0]
            self.assertIs(type(engine), TrainingEngine)
            self.assertIs(engine.strategy, mod.STRATEGY)
            self.assertIsInstance(engine.ctx, TrainingContext)
            self.assertEqual(engine.ctx.start_position, (1, 2))
            self.assertIs(engine.ctx.session, compat_session)
            self.assertIs(engine.ctx.val_dataset, compat_val)
            self.assertEqual((engine.weight_path, engine.resume_path, engine.run_meta),
                             ('arg-w.pth', 'arg-r.pth', {'session_id': 'arg-meta'}))

    def test_actual_boundary_verification_rejects_mismatched_ref_or_context(self):
        for mod in TRAINERS:
            # Matching generation and position confirms the boundary once.
            session = _VerifyCaptureSession()
            ctx = _make_ctx(mod, session=session, allow_new=True)
            resolved = [{'gid': 'g_0_1_1', 'position': {'epoch': 0, 'step': 1}}]

            def resolve_matching(weight_path, resume_path):
                return weight_path, resume_path, copy.deepcopy(resolved[0])

            with _patched(mod, {'resolve_committed': resolve_matching}):
                calls = []
                _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session, calls=calls)
            self.assertEqual(session.verify_results, [(True, False)])
            self.assertEqual(session.verify_errors, [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['gid'], 'g_0_1_1')

            # A mismatched committed generation refuses confirmation.
            session = _VerifyCaptureSession()
            ctx = _make_ctx(mod, session=session, allow_new=True)

            def resolve_bad_gid(weight_path, resume_path):
                return weight_path, resume_path, {
                    'gid': 'other-gid', 'position': {'epoch': 0, 'step': 1}}

            with _patched(mod, {'resolve_committed': resolve_bad_gid}):
                with self.assertRaises(ResumeError) as cm:
                    _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session)
            self.assertEqual(cm.exception.code, 10)
            self.assertIn('committed generation does not match the verified save',
                          str(cm.exception))
            self.assertEqual(len(session.verify_errors), 1)
            self.assertIs(session.verify_errors[0], cm.exception)
            self.assertEqual(session.save_infos, [])

            # A mismatched committed position refuses confirmation.
            session = _VerifyCaptureSession()
            ctx = _make_ctx(mod, session=session, allow_new=True)

            def resolve_bad_pos(weight_path, resume_path):
                return weight_path, resume_path, {
                    'gid': 'g_0_1_1', 'position': {'epoch': 0, 'step': 0}}

            with _patched(mod, {'resolve_committed': resolve_bad_pos}):
                with self.assertRaises(ResumeError) as cm:
                    _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session)
            self.assertEqual(cm.exception.code, 10)
            self.assertIn('committed position does not match the safe boundary',
                          str(cm.exception))
            self.assertEqual(len(session.verify_errors), 1)
            self.assertIs(session.verify_errors[0], cm.exception)

            # A context position disagreement refuses confirmation even on reuse.
            session = _VerifyCaptureSession(reuse_positions={(0, 1)})
            ctx = _make_ctx(mod, session=session, committed_position=(0, 0),
                            expected_gid='g_0_1_1', allow_new=False)

            def resolve_reused(weight_path, resume_path):
                return weight_path, resume_path, {
                    'gid': 'g_0_1_1', 'position': {'epoch': 0, 'step': 1}}

            with _patched(mod, {'resolve_committed': resolve_reused}):
                with self.assertRaises(ResumeError) as cm:
                    _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session)
            self.assertEqual(cm.exception.code, 10)
            self.assertIn('context position does not match the safe boundary',
                          str(cm.exception))
            self.assertEqual(len(session.verify_errors), 1)
            self.assertIs(session.verify_errors[0], cm.exception)

    def test_wrappers_are_thin_and_contain_no_batch_loops(self):
        expected_params = ['epoch', 'loader', 'iters', 'weight_path', 'resume_path',
                           'run_meta', 'start_step', 'wandb', 'ctx']
        wrapper_dumps = []
        for mod in TRAINERS:
            fn = mod.train_epoch
            sig = inspect.signature(fn)
            self.assertEqual(list(sig.parameters), expected_params)
            self.assertEqual(sig.parameters['start_step'].default, 0)
            self.assertIsNone(sig.parameters['wandb'].default)
            self.assertIsNone(sig.parameters['ctx'].default)
            source = textwrap.dedent(inspect.getsource(fn))
            tree = ast.parse(source)
            func = tree.body[0]
            self.assertIsInstance(func, ast.FunctionDef)
            loops = [node for node in ast.walk(func)
                     if isinstance(node, (ast.For, ast.AsyncFor, ast.While))]
            self.assertEqual(loops, [])
            engine_calls = [node for node in ast.walk(func)
                            if isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name)
                            and node.func.id == 'TrainingEngine']
            self.assertEqual(len(engine_calls), 1)
            run_calls = [node for node in ast.walk(func)
                         if isinstance(node, ast.Call)
                         and isinstance(node.func, ast.Attribute)
                         and node.func.attr == 'run']
            self.assertEqual(len(run_calls), 1)
            wrapper_dumps.append(ast.dump(tree))
        self.assertEqual(wrapper_dumps[0], wrapper_dumps[1])

        run_source = textwrap.dedent(inspect.getsource(TrainingEngine.run))
        run_tree = ast.parse(run_source)
        engine_loops = [node for node in ast.walk(run_tree)
                        if isinstance(node, (ast.For, ast.AsyncFor, ast.While))]
        self.assertEqual(len(engine_loops), 1)
        self.assertIsInstance(engine_loops[0], ast.For)
        iterator = engine_loops[0].iter
        self.assertIsInstance(iterator, ast.Call)
        self.assertIsInstance(iterator.func, ast.Name)
        self.assertEqual(iterator.func.id, 'enumerate')


if __name__ == '__main__':
    unittest.main(verbosity=2)
