"""Engine forwarding, save reuse and boundary save verification parity tests."""
import ast
import copy
import inspect
import textwrap
from contextlib import nullcontext
from types import SimpleNamespace

from wameed.training.context import TrainingContext
from wameed.training.engine import TrainingEngine
from trainer.trainer_utils import ResumeError
import trainer.train_full_sft as sft_trainer
import trainer.train_pretrain as pre_trainer
from tests.integration._parity_stubs import (
    TRAINERS, _FakeSession, _StubModel, _StubOptimizer, _StubScaler,
    _make_ctx, _patched, _run_loop,
)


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



class _SaveReuseMixin(object):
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



class _EngineForwardingMixin(object):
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
