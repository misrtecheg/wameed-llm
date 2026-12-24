"""Completed baseline checks and resume refusal for pretrain and SFT."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.resume_artifact_support import epoch_sig, output_paths
from tests.fixtures.resume_session_support import (
    cli_json, log_text, read_lines, sha256,
)


class _ManagedResumeBaselinesMixin(object):
    def test_pretrain_baseline_is_complete_and_refuses_resume(self):
        st = self.status('pre-base')
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['epoch'], 2)
        self.assertEqual(st['batch'], 8)
        self.assertEqual(st['global_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual(st['optimizer_attempts'], 4)
        self.assertEqual(st['successful_updates'], 4)
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)
        info = self.committed('pre-base')
        self.assertEqual(info['ref']['position'], {'epoch': 1, 'step': 8})
        self.assertEqual(info['payload']['session_counters'],
                         {'optimizer_attempts': 4, 'successful_updates': 4})
        self.assertEqual(info['payload']['run_meta']['session_id'], 'pre-base')
        lines = epoch_sig(read_lines(self.rdir('pre-base')))
        self.assertEqual(len(lines), 16)
        self.assertEqual(lines[0].split(', lr: ')[1], '0.00050000')
        self.assertEqual(lines[-1].split(', lr: ')[1], '0.00005000')
        self.assertEqual(log_text(self.rdir('pre-base')).count(
            '[FINAL] completion record published'), 1)
        rdir = self.rdir('pre-base')
        run_sha = sha256(os.path.join(rdir, 'run.json'))
        log_before = read_lines(rdir)
        out = cli_json(self.tmp, 'resume', 'pre-base', '--runs-root', self.runs,
                       '--timeout', '5', timeout=30, expect=2)
        self.assertIn('already completed', out)
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_sha)
        self.assertEqual(len(read_lines(rdir)), len(log_before))
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))

    def test_sft_baseline_is_certified_from_base_and_refuses_resume(self):
        st = self.status('sft-base')
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['epoch'], 2)
        self.assertEqual(st['batch'], 8)
        self.assertEqual(st['global_completed_batches'], 16)
        self.assertEqual(st['optimizer_attempts'], 4)
        self.assertEqual(st['successful_updates'], 4)
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)
        base_rdir = self.rdir('pre-base')
        base_weight, _ = output_paths(base_rdir, self.run_meta_json('pre-base'))
        base_sha = sha256(base_weight)
        info = self.committed('sft-base')
        self.assertEqual(info['payload']['run_meta'].get('base_weight_sha256'), base_sha)
        self.assertEqual(info['payload']['run_meta'].get('from_weight'), 'pretrain_real')
        self.assertEqual(info['payload']['session_counters'],
                         {'optimizer_attempts': 4, 'successful_updates': 4})
        sft_rdir = self.rdir('sft-base')
        ok, reason, _rec = tu.verify_final_output(
            info['weight'], expected_stage='full_sft', expected_session_id='sft-base')
        self.assertTrue(ok, reason)
        self.assertEqual(sha256(base_weight), base_sha)
        self.assertEqual(tu.inspect_completion_record(base_weight, expected_stage='pretrain').state,
                         'valid')
        self.assertEqual(log_text(sft_rdir).count(
            '[BASE] official pretrain base verified via completion record'), 1)
        self.assertEqual(log_text(sft_rdir).count(
            '[FINAL] completion record published'), 1)
        run_sha = sha256(os.path.join(sft_rdir, 'run.json'))
        log_before = read_lines(sft_rdir)
        out = cli_json(self.tmp, 'resume', 'sft-base', '--runs-root', self.runs,
                       '--timeout', '5', timeout=30, expect=2)
        self.assertIn('already completed', out)
        self.assertEqual(sha256(os.path.join(sft_rdir, 'run.json')), run_sha)
        self.assertEqual(len(read_lines(sft_rdir)), len(log_before))
