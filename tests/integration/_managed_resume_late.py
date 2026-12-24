"""Late pause after the batch-4 poll waits for the next safe boundary."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.session_manager as sm
from tests.fixtures.resume_artifact_support import epoch_sig, parse_segments
from tests.fixtures.resume_session_data import pretrain_start_args
from tests.fixtures.resume_session_support import (
    cli_json, log_text, read_lines, tail_log, wait_ack_settled, wait_for,
    wait_lock_free, wait_metric_batch,
)
from tests.fixtures.resume_worker_coordination import rendezvous


class _ManagedResumeLateMixin(object):
    def test_pretrain_late_pause_after_batch4_poll_waits_for_next_safe_boundary(self):
        run_id = 'pre-late'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'pre-late-b4', 'run_id': run_id, 'epoch': 0, 'batch': 4,
            'timeout_seconds': 45}])
        started = self.start(pretrain_start_args(self.runs, run_id, self.pre_data),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        base_lines = epoch_sig(read_lines(self.rdir('pre-base')))

        # Hold the worker in on_batch at batch 4, after the final batch-4 safe poll and
        # after the durable metric/status flush, but before the loop applies boundary 4.
        ready4 = self.wait_hold(rv_root, 'pre-late-b4', run_id, attempt1, 0, 4, rdir)
        self.assertEqual(ready4.get('pid'), pid1)
        try:
            row4 = wait_metric_batch(rdir, attempt1, 1, 4, timeout=60)
            self.assertTrue(row4, 'batch 4 metric missing\n' + tail_log(rdir))
            self.assertEqual(row4['batch'], 4)
            st_at4 = self.status(run_id)
            self.assertEqual(st_at4['state'], 'running')
            self.assertEqual(st_at4['attempt_id'], attempt1)
            self.assertNotIn('paused_at', st_at4)
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='late-pause')
            # The worker is still waiting, so the late pause cannot be admitted yet.
            self.assertIsNone(sm.read_ack(rdir, 'late-pause'))
        finally:
            rendezvous.release_hold(rv_root, 'pre-late-b4', ready4)
        self.wait_release_passed(rv_root, 'pre-late-b4', ready4, rdir)

        # The late request skips the already-polled boundary 4 and is admitted before the
        # next safe boundary, so it applies exactly at epoch transition boundary 8.
        ack8 = wait_ack_settled(rdir, 'late-pause', timeout=60)
        self.assertEqual(ack8['status'], 'applied', ack8)
        self.assertEqual(ack8['command'], 'pause')
        self.assertEqual((ack8['epoch'], ack8['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['pid'], pid1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 8, 8))
        self.assertEqual(st['durable_completed_batches'], 8)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (2, 2))
        self.assertFalse(st['published_completion'])
        self.assertTrue(st.get('paused_at'))
        gid8 = st['last_verified_save']['gid']
        self.assertTrue(gid8)
        info8 = self.committed(run_id)
        self.assertEqual(info8['ref']['gid'], gid8)
        self.assertEqual(info8['ref']['position'], {'epoch': 0, 'step': 8})
        self.assert_no_completion(run_id)
        seg1 = parse_segments(rdir)[0]
        self.assertEqual(seg1['attempt'], attempt1)
        self.assertEqual(len(epoch_sig(seg1['lines'])), 8)
        self.assertEqual(epoch_sig(seg1['lines']), base_lines[:8])

        # Stop while paused at the boundary-8 position: no completion record.
        stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                           '--request-id', 'late-stop', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['command'], 'stop')
        self.assertEqual(stopped.get('while'), 'paused')
        self.assertEqual((stopped['epoch'], stopped['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped', timeout=30))
        self.assertTrue(wait_lock_free(rdir))
        st = self.status(run_id)
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_verified_save']['gid'], gid8)
        self.assertFalse(st['published_completion'])
        self.assert_no_completion(run_id)
        self.assertIn('[STOP] cooperative stop confirmed', log_text(rdir))
