"""Managed SFT stop, restart and no warm-start reapplication checks."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import os
import time

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.resume_artifact_support import epoch_sig, output_paths, parse_segments
from tests.fixtures.resume_session_data import sft_start_args
from tests.fixtures.resume_session_support import (
    cli_json, log_text, read_lines, sha256, tail_log, wait_ack_settled,
    wait_for, wait_lock_free, wait_metric_batch,
)
from tests.fixtures.resume_worker_coordination import rendezvous


class _ManagedResumeSftMixin(object):
    def test_sft_mid_group_stop_restart_and_no_warm_start_reapply(self):
        run_id = 'sft-life'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'sft-mid-b3', 'run_id': run_id, 'epoch': 0, 'batch': 3,
            'timeout_seconds': 45}])
        started = self.start(sft_start_args(self.runs, run_id, self.sft_data, 'pre-base'),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        base_rdir = self.rdir('pre-base')
        base_weight, _ = output_paths(base_rdir, self.run_meta_json('pre-base'))
        base_sha = sha256(base_weight)
        base_lines = epoch_sig(read_lines(self.rdir('sft-base')))
        run_json_sha = sha256(os.path.join(rdir, 'run.json'))

        ready3 = self.wait_hold(rv_root, 'sft-mid-b3', run_id, attempt1, 0, 3, rdir)
        self.assertEqual(ready3.get('pid'), pid1)
        try:
            row3 = wait_metric_batch(rdir, attempt1, 1, 3, timeout=60)
            self.assertTrue(row3, 'batch 3 metric missing\n' + tail_log(rdir))
            self.assertEqual(row3['batch'], 3)
            self.assertEqual(self.status(run_id)['attempt_id'], attempt1)

            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='sft-mid-pause')
            sm.create_request(rdir, run_id, 'stop', 'att-stale', request_id='sft-stale')
        finally:
            rendezvous.release_hold(rv_root, 'sft-mid-b3', ready3)
        self.wait_release_passed(rv_root, 'sft-mid-b3', ready3, rdir)
        pause_ack = wait_ack_settled(rdir, 'sft-mid-pause', timeout=60)
        self.assertEqual(pause_ack['status'], 'applied', pause_ack)
        self.assertEqual((pause_ack['epoch'], pause_ack['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        stale_ack = wait_ack_settled(rdir, 'sft-stale', timeout=30)
        self.assertEqual(stale_ack['status'], 'rejected')
        self.assertIn('stale', stale_ack['reason'])

        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['pid'], pid1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 4, 4))
        self.assertEqual(st['durable_completed_batches'], 4)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (1, 1))
        gid4 = st['last_verified_save']['gid']
        self.assertFalse(st['published_completion'])
        info4 = self.committed(run_id)
        self.assertEqual(info4['ref'].get('gid'), gid4)
        self.assertEqual(info4['ref']['position'], {'epoch': 0, 'step': 4})
        self.assert_no_completion(run_id)
        self.assertEqual(sha256(base_weight), base_sha)

        seg1 = parse_segments(rdir)[0]
        self.assertEqual(seg1['attempt'], attempt1)
        self.assertEqual(epoch_sig(seg1['lines']), base_lines[:4])
        seg1_text = '\n'.join(seg1['lines'])
        self.assertEqual(seg1_text.count('[BASE] official pretrain base verified'), 1)
        self.assertNotIn('[FINAL]', seg1_text)

        # Stop while paused at the mid-epoch boundary, then tamper status backwards.
        stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                           '--request-id', 'sft-stop-paused', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped.get('while'), 'paused')
        self.assertEqual((stopped['epoch'], stopped['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped', timeout=30))
        self.assertTrue(wait_lock_free(rdir))
        self.assertFalse(self.status(run_id)['published_completion'])
        self.assert_no_completion(run_id)

        stale = dict(self.status(run_id))
        stale.update({
            'state': 'running', 'epoch': 1, 'batch': 0, 'epochs': 2,
            'global_completed_batches': 0, 'durable_completed_batches': 0,
            'processed_batches_total': 0, 'processed_batches_this_attempt': 0,
            'optimizer_attempts': 0, 'successful_updates': 0, 'remaining_batches': 16,
            'published_completion': True, 'last_verified_save': None})
        stale.pop('paused_at', None)
        stale.pop('stopped_at', None)
        sm.write_status(self.runs, run_id, stale)

        rendezvous.configure_holds(rv_root, [])
        resumed = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                           '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed.get('ready'), resumed)
        self.assertTrue(resumed.get('resumed'))
        attempt2, pid2 = resumed['attempt_id'], resumed['pid']
        self.assertNotEqual(attempt2, attempt1)
        self.local_children.append(pid2)
        self.__class__.children.append(pid2)
        self.wait_completed(run_id)
        st = self.status(run_id)
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['attempt_id'], attempt2)
        self.assertEqual(st.get('previous_attempt_id'), attempt1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (2, 8, 16))
        self.assertEqual(st['durable_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (4, 4))
        self.assertTrue(st['published_completion'])
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_json_sha)

        self.compare_final('sft-base', run_id)
        ok, reason, _rec = tu.verify_final_output(
            self.committed(run_id)['weight'], expected_stage='full_sft',
            expected_session_id=run_id)
        self.assertTrue(ok, reason)
        # The certified base and its completion record were never modified.
        self.assertEqual(sha256(base_weight), base_sha)
        self.assertEqual(tu.inspect_completion_record(base_weight, expected_stage='pretrain').state,
                         'valid')

        segs = self.epoch_lines_by_attempt(run_id)
        lines2 = segs[attempt2]['lines']
        self.assertTrue(segs[attempt2]['resume'])
        self.assertEqual(epoch_sig(segs[attempt1]['lines']) + epoch_sig(lines2), base_lines)
        self.assertEqual(epoch_sig(lines2), base_lines[4:])
        text2 = '\n'.join(lines2)
        self.assertIn('[RESUME] verified SFT state loaded', text2)
        self.assertIn('epoch=0, batch-step=4', text2)
        self.assertIn('skipping the first 4 batches', text2)
        # Warm start is never re-applied during managed full resume: the base verification
        # marker appears once, only in the original fresh attempt.
        self.assertNotIn('[BASE]', text2)
        self.assertEqual(log_text(rdir).count(
            '[BASE] official pretrain base verified via completion record'), 1)
        self.assertEqual(text2.count('[FINAL] completion record published'), 1)
        self.assertNotIn('[FINAL]', '\n'.join(segs[attempt1]['lines']))
