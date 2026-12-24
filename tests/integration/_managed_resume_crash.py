"""Abrupt exit, failed save, stale progress reconciliation and final resume."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import time

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.resume_artifact_support import epoch_sig
from tests.fixtures.resume_session_data import pretrain_start_args
from tests.fixtures.resume_session_support import (
    cli_json, log_text, metric_rows, read_lines, sha256, tail_log, terminate_tree,
    wait_for, wait_lock_free, wait_metric_batch,
)
from tests.fixtures.resume_worker_coordination import rendezvous


class _ManagedResumeCrashMixin(object):
    def test_pretrain_abrupt_exit_failed_save_and_final_resume(self):
        run_id = 'pre-crash'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'pre-crash-b5', 'run_id': run_id, 'epoch': 0, 'batch': 5,
            'timeout_seconds': 45}])
        started = self.start(pretrain_start_args(self.runs, run_id, self.pre_data),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        base_lines = epoch_sig(read_lines(self.rdir('pre-base')))

        # Hold the worker after the durable batch-5 metric, then kill the tree while
        # it waits, so the abrupt exit cannot be outrun by the tiny CPU model.
        ready5 = self.wait_hold(rv_root, 'pre-crash-b5', run_id, attempt1, 0, 5, rdir)
        self.assertEqual(ready5.get('pid'), pid1)
        try:
            row5 = wait_metric_batch(rdir, attempt1, 1, 5, timeout=60)
            self.assertTrue(row5, 'batch 5 metric missing\n' + tail_log(rdir))
            info4 = self.committed(run_id)
            self.assertEqual(info4['ref']['position'], {'epoch': 0, 'step': 4})
            gid4 = info4['ref']['gid']

            # Abrupt process-tree exit (no cooperative stop, no atexit cleanup).
            terminate_tree(pid1)
        finally:
            rendezvous.release_hold(rv_root, 'pre-crash-b5', ready5)
        self.assertTrue(wait_lock_free(rdir, timeout=15),
                        'killed trainer did not release lock\n' + tail_log(rdir))
        time.sleep(0.3)
        sessions_before = log_text(rdir).count('[SESSION] attempt=')
        self.assertEqual(self.status(run_id)['attempt_id'], attempt1)
        time.sleep(0.8)
        self.assertEqual(log_text(rdir).count('[SESSION] attempt='), sessions_before)
        self.assertEqual(self.status(run_id)['attempt_id'], attempt1)
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        self.assertEqual(self.committed(run_id)['ref']['position'], {'epoch': 0, 'step': 4})
        self.assert_no_completion(run_id)

        # Tamper with stale status to claim far-ahead progress and fake counters/record.
        stale = dict(self.status(run_id))
        stale.update({
            'state': 'running', 'epoch': 2, 'batch': 8, 'epochs': 2,
            'global_completed_batches': 16, 'durable_completed_batches': 16,
            'processed_batches_total': 16, 'processed_batches_this_attempt': 16,
            'optimizer_attempts': 99, 'successful_updates': 99, 'remaining_batches': 0,
            'published_completion': True,
            'last_verified_save': {'epoch': 1, 'batch': 8, 'global_completed_batches': 16,
                                   'time': sm.utc_now_iso(), 'gid': 'stale-fake-gid'}})
        sm.write_status(self.runs, run_id, stale)

        # Explicit resume #1: starts at committed boundary 4 despite stale status.
        rendezvous.configure_holds(rv_root, [{
            'name': 'pre-crash-r1-b5', 'run_id': run_id, 'epoch': 0, 'batch': 5,
            'timeout_seconds': 45}])
        resumed1 = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                            '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed1.get('ready'), resumed1)
        self.assertTrue(resumed1.get('resumed'))
        attempt2, pid2 = resumed1['attempt_id'], resumed1['pid']
        self.assertNotEqual(attempt2, attempt1)
        self.local_children.append(pid2)
        self.__class__.children.append(pid2)
        ready_r1 = self.wait_hold(rv_root, 'pre-crash-r1-b5', run_id, attempt2, 0, 5, rdir)
        self.assertEqual(ready_r1.get('pid'), pid2)
        try:
            self.assertTrue(wait_metric_batch(rdir, attempt2, 1, 5, timeout=60),
                            'resume #1 never reached batch 5\n' + tail_log(rdir))
            mid = self.status(run_id)
            self.assertEqual(mid['attempt_id'], attempt2)
            self.assertEqual(mid['last_verified_save']['gid'], gid4)
            self.assertEqual((mid['last_verified_save']['epoch'], mid['last_verified_save']['batch']),
                             (0, 4))
            self.assertEqual((mid['optimizer_attempts'], mid['successful_updates']), (1, 1))
            self.assertEqual(mid['durable_completed_batches'], 4)
            self.assertFalse(mid['published_completion'])

            # Block the boundary-8 commit deterministically at the atomic reference switch
            # (a conflicting directory at the fixed <ref>.tmp path), as a full disk or broken
            # mount would, without disturbing the previously committed generation or reference.
            ref_tmp = os.path.join(rdir, 'exports', 'pretrain_real_128.genref.json.tmp')
            os.mkdir(ref_tmp)
        finally:
            rendezvous.release_hold(rv_root, 'pre-crash-r1-b5', ready_r1)
        self.wait_release_passed(rv_root, 'pre-crash-r1-b5', ready_r1, rdir)
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'failed',
                                 timeout=60),
                        'failed save not recorded\n' + tail_log(rdir))
        self.assertTrue(wait_lock_free(rdir, timeout=15))
        failed = self.status(run_id)
        self.assertEqual(failed['attempt_id'], attempt2)
        self.assertTrue(failed.get('error'))
        self.assertFalse(failed['published_completion'])
        self.assertEqual(failed['last_verified_save']['gid'], gid4)
        self.assertEqual((failed['last_verified_save']['epoch'],
                          failed['last_verified_save']['batch']), (0, 4))
        self.assertEqual(failed['durable_completed_batches'], 4)
        self.assertEqual(failed['global_completed_batches'], 8)
        self.assertEqual(failed['processed_batches_total'], 8)
        # Abandoned attempt counters exist only in the failed status, never as durable state.
        self.assertEqual((failed['optimizer_attempts'], failed['successful_updates']), (2, 2))
        info_failed = self.committed(run_id)
        self.assertEqual(info_failed['ref']['gid'], gid4)
        self.assertEqual(info_failed['ref']['position'], {'epoch': 0, 'step': 4})
        self.assertTrue(os.path.isfile(info_failed['w_act']))
        self.assertTrue(os.path.isfile(info_failed['r_act']))
        self.assert_no_completion(run_id)
        seg2 = self.epoch_lines_by_attempt(run_id)[attempt2]
        self.assertEqual(epoch_sig(seg2['lines']), base_lines[4:8])
        seg2_text = '\n'.join(seg2['lines'])
        self.assertIn('[RESUME] verified state loaded', seg2_text)
        self.assertIn('epoch=0, batch-step=4', seg2_text)
        self.assertIn('skipping the first 4 batches', seg2_text)
        self.assertNotIn('[FINAL]', seg2_text)

        # Remove the obstacle; the previous committed generation stayed intact.
        os.rmdir(ref_tmp)
        self.assertEqual(self.committed(run_id)['ref']['gid'], gid4)

        # Explicit resume #2: restores durable counters from the generation and completes.
        rendezvous.configure_holds(rv_root, [])
        resumed2 = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                            '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed2.get('ready'), resumed2)
        self.assertTrue(resumed2.get('resumed'))
        attempt3, pid3 = resumed2['attempt_id'], resumed2['pid']
        self.assertNotEqual(attempt3, attempt2)
        self.local_children.append(pid3)
        self.__class__.children.append(pid3)
        self.wait_completed(run_id)
        st = self.status(run_id)
        self.assertEqual(st['attempt_id'], attempt3)
        self.assertEqual(st.get('previous_attempt_id'), attempt2)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (2, 8, 16))
        self.assertEqual(st['durable_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (4, 4))
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)

        self.compare_final('pre-base', run_id)
        segs = self.epoch_lines_by_attempt(run_id)
        lines3 = segs[attempt3]['lines']
        self.assertTrue(segs[attempt3]['resume'])
        self.assertEqual(epoch_sig(lines3), base_lines[4:])
        seg1_lines = epoch_sig(segs[attempt1]['lines'])
        self.assertEqual(seg1_lines, base_lines[:len(seg1_lines)])
        self.assertGreaterEqual(len(seg1_lines), 5)
        self.assertLessEqual(len(seg1_lines), 7)
        # The durable first four batches plus the final resumed segment reproduce the exact
        # uninterrupted epoch/lr sequence; earlier repeated rows are historical only.
        self.assertEqual(seg1_lines[:4] + epoch_sig(lines3), base_lines)
        seg3_text = '\n'.join(lines3)
        self.assertIn('[RESUME] verified state loaded', seg3_text)
        self.assertIn('epoch=0, batch-step=4', seg3_text)
        self.assertIn('skipping the first 4 batches', seg3_text)
        self.assertEqual(seg3_text.count('[FINAL] completion record published'), 1)

        # Historical metrics stay append-only across attempts, while final durable
        # progress/counters reflect only the plan, not abandoned work.
        rows = metric_rows(rdir)
        self.assertTrue(any(r.get('attempt_id') == attempt1 for r in rows))
        self.assertTrue(any(r.get('attempt_id') == attempt2 for r in rows))
        self.assertTrue(any(r.get('attempt_id') == attempt3 for r in rows))
        self.assertEqual(sum(1 for r in rows if r.get('event') == 'completed'), 1)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual(st['global_completed_batches'], 16)
