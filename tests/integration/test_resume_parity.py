"""Focused P5.2 Item 4 parity tests for the explicit TrainingContext.

The protected trainers run with tiny CPU stubs so the real train_epoch control flow,
session callbacks and commit arguments are exercised without training a model. No real
out/, checkpoints/ or runs/ files are touched and no network is used.
"""
import os
import sys
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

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
    def __init__(self, pending=True):
        self.pending = pending
        self.batch_calls = []
        self.fail_calls = []
        self.verified = []
        self.boundary_calls = []
        self.counters = {'optimizer_attempts': 0, 'successful_updates': 0}

    def poll_requests(self):
        pass

    def has_pending(self, *names):
        return self.pending

    def has_verified_save_at(self, epoch, step):
        return False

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
        pass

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


if __name__ == '__main__':
    unittest.main(verbosity=2)
