"""Observers, spies and trace comparison helpers for deterministic parity traces."""
import copy
from types import SimpleNamespace

import torch
import torch.nn.functional as F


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
