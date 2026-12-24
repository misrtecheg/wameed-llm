"""Epoch-local save schedule regressions shared by the pretrain and SFT trainers."""
import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import trainer.trainer_utils as tu
from tests.fixtures.recovery_support import begin_module, end_module
from wameed.training.context import TrainingContext

TMP_ROOT = None
_SNAP = {}


def setUpModule():
    global TMP_ROOT, _SNAP
    TMP_ROOT, _SNAP = begin_module()


def tearDownModule():
    end_module(TMP_ROOT, _SNAP)


class SaveScheduleTests(unittest.TestCase):
    def _run_stub(self, mod, start_step, iters, accum, interval):
        positions = []
        mod.args = SimpleNamespace(save_interval=interval, accumulation_steps=accum,
                                   eval_interval=0, log_interval=10 ** 9,
                                   learning_rate=0.001, epochs=2,
                                   warmup_ratio=0.0, grad_clip=1.0, device='cpu')
        mod.autocast_ctx = nullcontext()

        class StubModel:
            def __call__(self, *a, **k):
                return SimpleNamespace(loss=torch.tensor(0.1),
                                       aux_loss=torch.tensor(0.0))
            def eval(self):
                return self
            def train(self):
                return self
            def parameters(self):
                return []

        class StubOptimizer:
            param_groups = [{'lr': 0.001}]
            def zero_grad(self, *a, **k):
                pass

        class StubScaler:
            def is_enabled(self):
                return False
            def get_scale(self):
                return 1.0
            def scale(self, loss):
                return SimpleNamespace(backward=lambda: None)
            def unscale_(self, opt):
                pass
            def step(self, opt):
                pass
            def update(self):
                pass

        def fake_make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=None):
            return {}, {'epoch': epoch, 'step': step, 'run_meta': run_meta}

        def fake_commit(weight_path, resume_path, weight_obj, resume_data, *a, **k):
            positions.append((int(resume_data['epoch']), int(resume_data['step'])))
            return 'g%d' % len(positions), {}

        _missing = object()
        old = {k: getattr(mod, k, _missing) for k in (
            'args', 'autocast_ctx', 'model', 'optimizer', 'scaler', 'is_main_process',
            'assert_within_sandbox', 'make_pair_payloads', 'commit_generation', 'session', 'val_ds')}
        mod.model = StubModel()
        mod.optimizer = StubOptimizer()
        mod.scaler = StubScaler()
        mod.is_main_process = lambda: True
        mod.assert_within_sandbox = lambda p: None
        mod.make_pair_payloads = fake_make_pair_payloads
        mod.commit_generation = fake_commit
        mod.session = None
        mod.val_ds = None
        ctx = TrainingContext(
            mod._STAGE, session=None, val_dataset=None,
            weight_path='w.pth', resume_path='r.pth', run_meta={'session_id': 'sessA'})
        ctx.initialize(start_epoch=0, start_step=start_step)
        self.assertEqual(ctx.start_position, (0, start_step))
        try:
            loader = ((torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
                      for _ in range(start_step + 1, iters + 1))
            mod.train_epoch(0, loader, iters, 'w.pth', 'r.pth',
                            {'session_id': 'sessA'}, start_step=start_step, ctx=ctx)
        finally:
            for k, v in old.items():
                if v is _missing:
                    try:
                        delattr(mod, k)
                    except AttributeError:
                        pass
                else:
                    setattr(mod, k, v)
        self.assertTrue(ctx.work_attempted)
        self.assertEqual(ctx.expected_gid, 'g%d' % len(positions))
        self.assertIsNone(ctx.expected_owner)
        self.assertFalse(ctx.allow_new)
        self.assertEqual(ctx.committed_position, positions[-1])
        return [s for (_e, s) in positions]

    def test_resume_at_250_of_1250_saves_next_at_500_both_trainers(self):
        self.assertEqual(tu.next_epoch_save_step(0, 250), 250)
        self.assertEqual(tu.next_epoch_save_step(250, 250), 500)
        import trainer.train_pretrain as pre
        import trainer.train_full_sft as sft
        for mod in (pre, sft):
            got = self._run_stub(mod, 250, 1250, 1, 250)
            self.assertEqual(got, [500, 750, 1000, 1250], mod.__name__)

    def test_coalesced_accumulation_schedule_4_8_10_both_trainers(self):
        import trainer.train_pretrain as pre
        import trainer.train_full_sft as sft
        for mod in (pre, sft):
            got = self._run_stub(mod, 0, 10, 4, 3)
            self.assertEqual(got, [4, 8, 10], mod.__name__)

if __name__ == '__main__':
    unittest.main(verbosity=2)
