"""Epoch-local validation schedule and evaluation semantics unit tests."""
import math
import random

import torch
from torch import nn
import trainer.trainer_utils as tu
import trainer.validation as tval
from tests.fixtures.validation_support import same_rng


class _ValidationSchedulesMixin(object):
    def test_shared_epoch_local_validation_schedule_rule(self):
        def simulate(epochs, iters, accumulation_steps, interval,
                     start_epoch=0, completed_step=0):
            positions = []
            for epoch in range(start_epoch, epochs):
                start = completed_step if epoch == start_epoch else 0
                next_due = tval.initial_validation_due(start, interval)
                for step in range(start + 1, iters + 1):
                    safe = tval.is_safe_boundary(step, iters, accumulation_steps)
                    due, next_due = tval.validation_due(
                        epoch, step, epochs, iters, accumulation_steps, interval, next_due)
                    if due:
                        self.assertTrue(safe, (epoch, step))
                        positions.append((epoch + 1, step))
            return positions

        # Due points 3, 6, 9 wait for the first safe boundary at or after each one.
        self.assertEqual(simulate(1, 10, 4, 3), [(1, 4), (1, 8), (1, 10)])
        # Lightweight fixture for the larger schedule: due 500 per epoch -> 504.
        self.assertEqual(simulate(2, 625, 8, 500), [(1, 504), (2, 504), (2, 625)])
        # Multiple due points reached before one safe boundary combine into one event.
        self.assertEqual(simulate(1, 10, 5, 2), [(1, 5), (1, 10)])
        self.assertEqual(simulate(1, 10, 4, 1), [(1, 4), (1, 8), (1, 10)])
        # Aligned intervals and a final partial accumulation group.
        self.assertEqual(simulate(1, 6, 2, 2), [(1, 2), (1, 4), (1, 6)])
        self.assertEqual(simulate(1, 10, 4, 5), [(1, 8), (1, 10)])
        # Unsafe positions never trigger or consume a due point.
        next_due = tval.initial_validation_due(0, 3)
        self.assertEqual(next_due, 3)
        due, next_due = tval.validation_due(0, 3, 1, 10, 4, 3, next_due)
        self.assertFalse(due)
        self.assertEqual(next_due, 3)
        due, next_due = tval.validation_due(0, 4, 1, 10, 4, 3, next_due)
        self.assertTrue(due)
        self.assertEqual(next_due, 6)
        # Restart reconstructs the next due point from the resumed epoch/completed batch;
        # a coalesced evaluation is not repeated and the next due point still fires.
        self.assertEqual(simulate(2, 10, 4, 3, start_epoch=0, completed_step=8),
                         [(1, 10), (2, 4), (2, 8), (2, 10)])
        self.assertEqual(simulate(2, 10, 4, 3, start_epoch=0, completed_step=4),
                         [(1, 8), (1, 10), (2, 4), (2, 8), (2, 10)])
        self.assertEqual(simulate(2, 625, 8, 500, start_epoch=0, completed_step=504),
                         [(2, 504), (2, 625)])
        # Interval 0 is final plan boundary only.
        self.assertEqual(simulate(2, 10, 4, 0), [(2, 10)])
        # The schedule has no save input: forced saves cannot shift due points.
        self.assertEqual(tval.initial_validation_due(8, 0), None)
        self.assertEqual(simulate(1, 10, 4, 3), [(1, 4), (1, 8), (1, 10)])

    def test_evaluate_validation_no_grad_eval_rng_restore_moe_aux_and_zero_targets(self):
        class Out(object):
            def __init__(self, logits, aux):
                self.logits = logits
                self.aux_loss = aux

        class ToyModel(nn.Module):
            def __init__(self, vocab=5):
                super().__init__()
                self.weight = nn.Parameter(
                    torch.arange(vocab * vocab, dtype=torch.float32).reshape(vocab, vocab) / 10.0)
                self.bias = nn.Parameter(torch.linspace(-0.2, 0.2, vocab))
                self.calls = 0
                self.as_tuple = False

            def forward(self, input_ids):
                assert not torch.is_grad_enabled(), 'gradients enabled during validation'
                assert not self.training, 'model not in eval mode during validation'
                self.calls += 1
                logits = torch.nn.functional.embedding(input_ids, self.weight) + self.bias
                aux = torch.tensor(1234.5)
                if self.as_tuple:
                    return (logits, aux)
                return Out(logits, aux)

        class ToyDataset(object):
            def __init__(self, items):
                self.items = items

            def __len__(self):
                return len(self.items)

            def __getitem__(self, idx):
                return self.items[idx]

        items = [
            (torch.tensor([0, 1, 2, 3]), torch.tensor([-100, 1, 2, -100])),
            (torch.tensor([1, 2, 3, 4]), torch.tensor([-100, 0, 3, 4])),
            (torch.tensor([2, 3, 4, 0]), torch.tensor([-100, -100, -100, -100])),
        ]
        model = ToyModel()
        model.train(True)
        torch.manual_seed(11)
        random.seed(22)
        try:
            import numpy as _np
            _np.random.seed(33)
        except Exception:
            _np = None
        before = tu.capture_rng_state()
        res = tval.evaluate_validation(model, ToyDataset(items), 'cpu', batch_size=2)
        self.assertTrue(same_rng(before, tu.capture_rng_state()))
        self.assertTrue(model.training)
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(model.calls, 2)
        manual_sum = 0.0
        manual_count = 0
        with torch.no_grad():
            for input_ids, labels in items:
                logits = torch.nn.functional.embedding(input_ids.unsqueeze(0), model.weight) + model.bias
                for pos in range(1, labels.shape[0]):
                    target = int(labels[pos].item())
                    if target == -100:
                        continue
                    row = [float(v) for v in logits[0, pos - 1].tolist()]
                    m = max(row)
                    log_z = m + math.log(sum(math.exp(v - m) for v in row))
                    manual_sum += log_z - row[target]
                    manual_count += 1
        self.assertEqual(res['valid_target_tokens'], manual_count)
        self.assertEqual(res['samples'], 3)
        self.assertAlmostEqual(res['loss_sum'], manual_sum, places=5)
        self.assertAlmostEqual(res['validation_loss'], manual_sum / manual_count, places=6)
        self.assertLess(res['validation_loss'], 10.0)  # MoE aux 1234.5 stays separate

        # Starting in eval mode restores eval mode; results are deterministic (RNG unchanged).
        model.eval()
        res_eval = tval.evaluate_validation(model, ToyDataset(items), 'cpu', batch_size=2)
        self.assertFalse(model.training)
        self.assertAlmostEqual(res_eval['validation_loss'], res['validation_loss'], places=7)
        # Tuple outputs ignore the auxiliary element too.
        model.as_tuple = True
        model.train(True)
        res_tuple = tval.evaluate_validation(model, ToyDataset(items), 'cpu', batch_size=2)
        self.assertAlmostEqual(res_tuple['validation_loss'], res['validation_loss'], places=6)
        self.assertTrue(model.training)

        # Errors restore prior model mode and RNG state.
        class BoomDataset(object):
            def __init__(self):
                self.hits = 0

            def __len__(self):
                return 2

            def __getitem__(self, idx):
                if idx == 1:
                    raise RuntimeError('synthetic validation failure')
                return items[0]

        model.train(True)
        before_err = tu.capture_rng_state()
        with self.assertRaises(RuntimeError):
            tval.evaluate_validation(model, BoomDataset(), 'cpu', batch_size=1)
        self.assertTrue(model.training)
        self.assertTrue(torch.is_grad_enabled())
        self.assertTrue(same_rng(before_err, tu.capture_rng_state()))
        model.eval()
        before_err2 = tu.capture_rng_state()
        with self.assertRaises(RuntimeError):
            tval.evaluate_validation(model, BoomDataset(), 'cpu', batch_size=1)
        self.assertFalse(model.training)
        self.assertTrue(same_rng(before_err2, tu.capture_rng_state()))

        # Zero valid targets raise explicitly and restore mode/RNG; empty dataset too.
        empty_targets = [(torch.tensor([0, 1, 2, 3]), torch.tensor([-100] * 4))]
        model.train(True)
        before_zero = tu.capture_rng_state()
        with self.assertRaises(ValueError) as cm:
            tval.evaluate_validation(model, ToyDataset(empty_targets), 'cpu', batch_size=2)
        self.assertIn('zero valid', str(cm.exception))
        self.assertTrue(model.training)
        self.assertTrue(same_rng(before_zero, tu.capture_rng_state()))
        with self.assertRaises(ValueError):
            tval.evaluate_validation(model, ToyDataset([]), 'cpu', batch_size=2)
        self.assertTrue(model.training)
