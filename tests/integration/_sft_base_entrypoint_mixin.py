"""Entrypoint wiring tests that launch the real trainer scripts without mutation."""
import os
import tempfile
from pathlib import Path

from tests.fixtures.sft_base_support import (
    ROOT, FullSFTStrategy, PretrainingStrategy, _common_args, _run_entrypoint,
)


class _SftBaseEntrypointMixin(object):
    def test_entrypoints_use_their_concrete_strategy_and_preserve_stage(self):
        import trainer.train_pretrain as pre
        import trainer.train_full_sft as sft

        self.assertIsInstance(pre.STRATEGY, PretrainingStrategy)
        self.assertIsInstance(sft.STRATEGY, FullSFTStrategy)
        self.assertEqual(pre._STAGE, 'pretrain')
        self.assertEqual(sft._STAGE, 'full_sft')
        self.assertEqual(pre.STRATEGY.stage, pre._STAGE)
        self.assertEqual(sft.STRATEGY.stage, sft._STAGE)

    def test_sft_entrypoint_refuses_synthetic_base_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _common_args(
                tmp, from_weight='pretrain', save_weight='sft',
                data_path=os.path.join(tmp, 'data.jsonl'))
            result = _run_entrypoint(ROOT / 'trainer' / 'train_full_sft.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 2, output)
            self.assertIn('trained on the synthetic sentence file', output)
            self.assertIn('pretrain_384.pth', output)
            self.assertEqual(os.listdir(tmp), [])

    def test_sft_entrypoint_refuses_missing_training_data_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, 'missing.jsonl')
            args = _common_args(
                tmp, from_weight='none', save_weight='sft', data_path=missing)
            result = _run_entrypoint(ROOT / 'trainer' / 'train_full_sft.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 2, output)
            self.assertIn('training data', output)
            self.assertIn('does not exist', output)
            self.assertEqual(os.listdir(tmp), [])

    def test_sft_entrypoint_refuses_output_aliasing_base_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(out_dir)
            base_file = os.path.join(out_dir, 'pretrain_real_384.pth')
            Path(base_file).write_bytes(b'BASE-WEIGHTS')
            data = os.path.join(tmp, 'train.jsonl')
            Path(data).write_text(
                '{"instruction": "سؤال", "response": "جواب."}\n', encoding='utf-8')
            resume_dir = os.path.join(tmp, 'ckp')
            args = _common_args(
                tmp, base_dir=out_dir, save_dir=out_dir, resume_dir=resume_dir,
                save_weight='pretrain_real', from_weight='pretrain_real',
                data_path=data)
            result = _run_entrypoint(ROOT / 'trainer' / 'train_full_sft.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 7, output)
            self.assertIn('refusing to write SFT output onto its own base weight', output)
            self.assertFalse(os.path.exists(resume_dir))
            self.assertEqual(os.listdir(out_dir), ['pretrain_real_384.pth'])
            self.assertEqual(Path(base_file).read_bytes(), b'BASE-WEIGHTS')

    def test_pretrain_entrypoint_refuses_resume_with_warm_start_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _common_args(
                tmp, base_dir=None, from_weight='pretrain', from_resume='1',
                save_weight='pretrain')
            result = _run_entrypoint(ROOT / 'trainer' / 'train_pretrain.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 5, output)
            self.assertIn('full resume cannot be combined', output)
            self.assertEqual(os.listdir(tmp), [])
