"""Managed pretrain pause, cooperative stop, stale status and epoch resume."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import os

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.resume_artifact_support import epoch_sig, parse_segments
from tests.fixtures.resume_session_data import pretrain_start_args
from tests.fixtures.resume_session_support import (
    cli_json, log_text, read_lines, sha256, tail_log, wait_ack_settled,
    wait_for, wait_lock_free, wait_metric_batch,
)
from tests.fixtures.resume_worker_coordination import rendezvous


class _ManagedResumeEpochMixin(object):
    def test_pretrain_mid_group_pause_stop_while_paused_stale_status_and_epoch_resume(self):
        run_id = 'pre-epoch'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'pre-mid-b3', 'run_id': run_id, 'epoch': 0, 'batch': 3,
            'timeout_seconds': 45}])
        started = self.start(pretrain_start_args(self.runs, run_id, self.pre_data),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        run_json_sha = sha256(os.path.join(rdir, 'run.json'))
        base_lines = epoch_sig(read_lines(self.rdir('pre-base')))

        # The worker is held inside on_batch after the batch-3 metric is durable and
        # before it returns to the loop, so the save/pause requests below are published
        # completely while it waits and are admitted before the safe boundary 4.
        ready3 = self.wait_hold(rv_root, 'pre-mid-b3', run_id, attempt1, 0, 3, rdir)
        self.assertEqual(ready3.get('pid'), pid1)
        try:
            row = wait_metric_batch(rdir, attempt1, 1, 3, timeout=60)
            self.assertTrue(row, 'batch 3 metric missing\n' + tail_log(rdir))
            self.assertEqual(row['batch'], 3)
            st_at3 = self.status(run_id)
            self.assertEqual(st_at3['state'], 'running')
            self.assertEqual(st_at3['attempt_id'], attempt1)
            sm.create_request(rdir, run_id, 'save', attempt1, request_id='mid-save')
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='mid-pause')
            sm.create_request(rdir, run_id, 'save', 'att-stale', request_id='stale-mid')
        finally:
            rendezvous.release_hold(rv_root, 'pre-mid-b3', ready3)
        self.wait_release_passed(rv_root, 'pre-mid-b3', ready3, rdir)

        pause_ack = wait_ack_settled(rdir, 'mid-pause', timeout=60)
        self.assertEqual(pause_ack['status'], 'applied', pause_ack)
        self.assertEqual(pause_ack['command'], 'pause')
        self.assertEqual((pause_ack['epoch'], pause_ack['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        save_ack = wait_ack_settled(rdir, 'mid-save', timeout=60)
        self.assertEqual(save_ack['status'], 'applied', save_ack)
        self.assertEqual(save_ack['save'], {'epoch': 0, 'batch': 4})
        stale_ack = wait_ack_settled(rdir, 'stale-mid', timeout=30)
        self.assertEqual(stale_ack['status'], 'rejected')
        self.assertIn('stale', stale_ack['reason'])

        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['pid'], pid1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 4, 4))
        self.assertEqual(st['durable_completed_batches'], 4)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (1, 1))
        self.assertFalse(st['published_completion'])
        self.assertTrue(st.get('paused_at'))
        gid4 = st['last_verified_save']['gid']
        self.assertTrue(gid4)
        info4 = self.committed(run_id)
        self.assertEqual(info4['ref']['gid'], gid4)
        self.assertEqual(info4['ref']['position'], {'epoch': 0, 'step': 4})
        self.assert_no_completion(run_id)

        # Closing a monitor while the session is paused leaves it alive and holds its lock.
        watched = self.monitor_disconnect(run_id, self.local_children)
        self.assertEqual(watched.get('state'), 'paused')
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        st_w = self.status(run_id)
        self.assertEqual(st_w['state'], 'paused')
        self.assertEqual(st_w['attempt_id'], attempt1)
        self.assertEqual(st_w['pid'], pid1)

        # Duplicate CLI request id returns the same durable acknowledgement, no second file.
        dup = cli_json(self.tmp, 'save', run_id, '--runs-root', self.runs,
                       '--request-id', 'mid-save', '--timeout', '5', timeout=30)
        self.assertEqual(dup['request_id'], 'mid-save')
        self.assertEqual(dup['status'], 'applied')
        self.assertEqual(dup['save']['batch'], 4)
        reqs = [n for n in os.listdir(os.path.join(rdir, 'control', 'requests'))
                if n.startswith('mid-save')]
        self.assertEqual(reqs, ['mid-save.json'])

        # Resume the paused session in memory: same process/attempt continues.  Arm the
        # batch-7 hold for this exact attempt before the worker can reach it again.
        rendezvous.configure_holds(rv_root, [{
            'name': 'pre-mid-b7', 'run_id': run_id, 'attempt_id': attempt1,
            'epoch': 0, 'batch': 7, 'timeout_seconds': 45}])
        resumed = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                           '--request-id', 'resume-in-memory', '--timeout', '60', timeout=90,
                           env_extra=rv_env)
        self.assertEqual(resumed['status'], 'applied', resumed)
        self.assertEqual(resumed['command'], 'resume')
        self.assertEqual(resumed['target_attempt'], attempt1)
        self.assertEqual((resumed['epoch'], resumed['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'running', timeout=15),
                        self.status(run_id))
        st = self.status(run_id)
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['pid'], pid1)
        self.assertNotIn('paused_at', st)

        # Pause at the next safe boundary, which is the epoch transition boundary 8.
        ready7 = self.wait_hold(rv_root, 'pre-mid-b7', run_id, attempt1, 0, 7, rdir)
        self.assertEqual(ready7.get('pid'), pid1)
        try:
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='pause-epoch-end')
        finally:
            rendezvous.release_hold(rv_root, 'pre-mid-b7', ready7)
        self.wait_release_passed(rv_root, 'pre-mid-b7', ready7, rdir)
        ack8 = wait_ack_settled(rdir, 'pause-epoch-end', timeout=60)
        self.assertEqual(ack8['status'], 'applied', ack8)
        self.assertEqual((ack8['epoch'], ack8['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 8, 8))
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (2, 2))
        gid8 = st['last_verified_save']['gid']
        self.assertNotEqual(gid8, gid4)
        info8 = self.committed(run_id)
        self.assertEqual(info8['ref']['position'], {'epoch': 0, 'step': 8})
        self.assert_no_completion(run_id)
        seg1 = parse_segments(rdir)[0]
        self.assertEqual(len(epoch_sig(seg1['lines'])), 8)
        self.assertEqual(epoch_sig(seg1['lines']), base_lines[:8])

        # Stop while paused: confirmed at the last verified boundary, no completion record.
        stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                           '--request-id', 'stop-paused', '--timeout', '45', timeout=90)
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

        # Simulate a crash between the boundary-8 generation commit and the status update:
        # status.json is stale at boundary 4 while the committed generation is at boundary 8.
        stale = dict(st)
        stale.update({
            'state': 'running', 'epoch': 1, 'batch': 4, 'epochs': 2,
            'global_completed_batches': 4, 'durable_completed_batches': 4,
            'processed_batches_total': 4, 'processed_batches_this_attempt': 4,
            'optimizer_attempts': 1, 'successful_updates': 1, 'remaining_batches': 12,
            'published_completion': False,
            'last_verified_save': {'epoch': 0, 'batch': 4, 'global_completed_batches': 4,
                                   'time': sm.utc_now_iso(), 'gid': gid4}})
        stale.pop('paused_at', None)
        stale.pop('stopped_at', None)
        sm.write_status(self.runs, run_id, stale)

        rendezvous.configure_holds(rv_root, [])
        resumed2 = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                            '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed2.get('ready'), resumed2)
        self.assertTrue(resumed2.get('resumed'))
        attempt2, pid2 = resumed2['attempt_id'], resumed2['pid']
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
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)
        self.assertTrue(st['published_completion'])
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_json_sha)

        self.compare_final('pre-base', run_id)
        ok, reason, rec = tu.verify_final_output(
            self.committed(run_id)['weight'], expected_stage='pretrain',
            expected_session_id=run_id)
        self.assertTrue(ok, reason)
        self.assertEqual(rec['run_meta']['session_id'], run_id)

        segs = self.epoch_lines_by_attempt(run_id)
        self.assertTrue(segs[attempt2]['resume'])
        lines2 = segs[attempt2]['lines']
        # The fresh process trusted the committed generation (boundary 8), advanced the
        # epoch and ran only epoch 2: no rewind to stale status and no repeated batches.
        self.assertEqual(epoch_sig(lines2), base_lines[8:])
        self.assertEqual(epoch_sig(segs[attempt1]['lines']) + epoch_sig(lines2), base_lines)
        seg2_text = '\n'.join(lines2)
        self.assertIn('[RESUME] verified state loaded', seg2_text)
        self.assertIn('epoch=0, batch-step=8', seg2_text)
        self.assertNotIn('skipping the first', seg2_text)
        self.assertEqual(seg2_text.count('[FINAL] completion record published'), 1)
        self.assertNotIn('[FINAL]', '\n'.join(segs[attempt1]['lines']))
