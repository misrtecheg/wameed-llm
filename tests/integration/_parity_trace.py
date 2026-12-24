"""Collection of deterministic train_epoch characterization traces."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import re
from contextlib import nullcontext
from types import SimpleNamespace

from trainer.trainer_utils import (
    capture_rng_state, get_lr as _real_get_lr,
    make_pair_payloads as _real_make_pair_payloads,
    next_epoch_save_step as _real_next_epoch_save_step, setup_seed,
)
from trainer.validation import (
    evaluate_validation as _real_evaluate_validation,
    initial_validation_due as _real_initial_validation_due,
    validation_due as _real_validation_due,
)
from tests.integration._parity_data import (
    _label_row, _synthetic_batches, _synthetic_validation_dataset,
)
from tests.integration._parity_observers import (
    _ObserverSession, _Probe, _SpyAdamW, _SpyScaler, _TinyLM, _Tracker, _clone,
)
from tests.integration._parity_stubs import _make_ctx, _patched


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
