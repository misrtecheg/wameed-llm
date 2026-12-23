"""P4.3 focused tests: pause, safe stop, coalesced saves, failures, stop precedence and races."""
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import trainer.session_manager as sm  # noqa: E402


class P4ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_control_')
        self.runs = os.path.join(self.tmp, 'runs')
        self.rid, self.rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='ctl')
        self.att = 'att-A'
        self.acks = os.path.join(self.rdir, 'control', 'acks')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def new_session(self, attempt='att-A'):
        s = sm.ManagedSession(self.rdir, self.rid, attempt, 'pretrain')
        s.begin_training(2, 4, 0, 0, processed_total=0)
        return s

    def put(self, command, request_id, attempt=None, **extra):
        return sm.create_request(self.rdir, self.rid, command, attempt or self.att,
                                 request_id=request_id, extra=extra or None)

    def ack(self, request_id):
        return sm.read_ack(self.rdir, request_id)

    def test_pause_blocks_at_safe_boundary_heartbeats_and_resumes_in_memory(self):
        s = self.new_session()
        s.FULL_HEARTBEAT_INTERVAL = 0.05
        s.mark_verified_save(0, 1, 'gid1')
        self.put('pause', 'req-pause')
        # Prompt acceptance is durable immediately; the pause acts only at the boundary.
        s.poll_requests()
        accepted = self.ack('req-pause')
        self.assertEqual(accepted['status'], 'accepted')
        self.assertEqual(s.state, 'running')
        self.assertEqual([p['command'] for p in s.status['pending_requests']], ['pause'])

        calls = []
        result = {}

        def boundary():
            result['r'] = s.act_on_boundary(
                0, 2, 2, 4,
                verify_fn=lambda: calls.append(1) or True)

        t = threading.Thread(target=boundary)
        t.daemon = True
        t.start()
        try:
            deadline = time.monotonic() + 5.0
            ack = None
            while time.monotonic() < deadline:
                if s.state == 'paused':
                    ack = self.ack('req-pause')
                    if isinstance(ack, dict) and ack.get('status') == 'applied':
                        break
                time.sleep(0.01)
            self.assertEqual(s.state, 'paused')
            self.assertEqual(ack['status'], 'applied')
            self.assertEqual(ack['epoch'], 0)
            self.assertEqual(ack['batch'], 2)
            self.assertEqual(calls, [1])
            self.assertEqual(s.status['last_verified_save']['gid'], 'gid1')
            self.assertEqual(s.status['batch'], 0)
            st1 = sm.read_json(os.path.join(self.rdir, 'status.json'))
            self.assertEqual(st1['state'], 'paused')
            # Heartbeat continues while paused; training progress and counters stay frozen.
            if 'paused_at' in st1:
                self.assertTrue(st1['paused_at'])
            old_update = st1['last_status_update']
            time.sleep(0.20)
            st2 = sm.read_json(os.path.join(self.rdir, 'status.json'))
            self.assertEqual(st2['state'], 'paused')
            self.assertEqual(st2['batch'], st1['batch'])
            self.assertEqual(st2['global_completed_batches'], st1['global_completed_batches'])
            self.assertEqual(st2['optimizer_attempts'], st1['optimizer_attempts'])
            self.assertNotEqual(st2['last_status_update'], old_update)
            # Resume while paused continues the same session object in memory.
            self.put('resume', 'req-resume')
        finally:
            t.join(timeout=10.0)
        self.assertFalse(t.is_alive(), 'pause did not resume in memory')
        self.assertEqual(result.get('r'), 'continue')
        self.assertEqual(s.state, 'running')
        self.assertEqual(self.ack('req-resume')['status'], 'applied')
        self.assertNotIn('paused_at', s.status)
        self.assertEqual(calls, [1])

    def test_stop_precedence_coalesces_saves_and_verifies_once(self):
        s = self.new_session()
        # A stop supersedes an unapplied pause; the coalesced save/pause/stop needs one verify.
        self.put('pause', 'req-pause')
        self.put('stop', 'req-stop')
        self.put('save', 'req-save')
        # poll_requests processes sorted request files: ensure pause is pending first.
        # Recreate with explicit ordering-independent assertion of the final semantics.
        s.poll_requests()
        pending_cmds = {r['command'] for r in s._pending.values()}
        self.assertIn('stop', pending_cmds)
        self.assertIn('save', pending_cmds)
        if self.ack('req-pause') is not None:
            self.assertEqual(self.ack('req-pause')['status'], 'rejected')
            self.assertIn('stop takes precedence', self.ack('req-pause')['reason'])
        calls = []
        with self.assertRaises(sm.StopTraining) as cm:
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: calls.append(1) or True)
        self.assertEqual(calls, [1])
        self.assertEqual(cm.exception.reason, 'stop requested')
        # Applied stop is exposed only after finish_stopped releases writer ownership.
        stop_ack = self.ack('req-stop')
        save_ack = self.ack('req-save')
        self.assertEqual(stop_ack['status'], 'accepted')
        self.assertNotEqual(stop_ack['status'], 'applied')
        self.assertEqual(save_ack['status'], 'applied')
        self.assertEqual(save_ack['save'], {'epoch': 0, 'batch': 2})
        self.assertEqual(s.state, 'stopped')
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['pending_requests'], [])
        self.assertEqual(st['last_transition']['command'], 'stop')
        self.assertEqual(st['last_transition']['attempt_id'], self.att)
        s.finish_stopped()
        stop_ack = self.ack('req-stop')
        self.assertEqual(stop_ack['status'], 'applied')
        self.assertEqual(stop_ack['batch'], 2)

    def test_last_batch_race_terminal_completion_beats_pending_pause(self):
        s = self.new_session()
        self.put('pause', 'req-pause')
        self.put('save', 'req-save')
        s.poll_requests()
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        # At the terminal boundary completion takes precedence over a pending pause.
        self.assertEqual(s.act_on_boundary(1, 4, 2, 4, verify_fn=lambda: True, terminal=True),
                         'complete')
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        self.assertEqual(self.ack('req-save')['status'], 'applied')
        s.finish_completed({'weight_path': 'w', 'published': True})
        self.assertEqual(self.ack('req-pause')['status'], 'rejected')
        self.assertIn('plan completed at terminal boundary', self.ack('req-pause')['reason'])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'completed')
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['pending_requests'], [])

    def test_terminal_boundary_rejects_pending_stop_without_publication_claim(self):
        s = self.new_session()
        self.put('stop', 'req-stop')
        s.poll_requests()
        self.assertEqual(s.act_on_boundary(1, 4, 2, 4, verify_fn=lambda: True, terminal=True),
                         'complete')
        s.finish_completed({'weight_path': 'w', 'published': True})
        ack = self.ack('req-stop')
        self.assertEqual(ack['status'], 'rejected')
        self.assertIn('plan completed at terminal boundary', ack['reason'])

    def test_failed_save_preserves_prior_generation_and_exposes_error(self):
        s = self.new_session()
        s.mark_verified_save(0, 1, 'good-gid')
        self.put('save', 'req-save')
        self.put('pause', 'req-pause')
        s.poll_requests()
        # A verification failure aborts the pause and never confirms a save.
        with self.assertRaises(sm.SessionError) as cm:
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: (_ for _ in ()).throw(RuntimeError('disk full')))
        self.assertEqual(cm.exception.code, 10)
        for rid in ('req-save', 'req-pause'):
            ack = self.ack(rid)
            self.assertEqual(ack['status'], 'error', ack)
            self.assertIn('disk full', ack['reason'])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'failed')
        self.assertIn('disk full', st['error'])
        self.assertEqual(st['last_verified_save']['gid'], 'good-gid')
        self.assertEqual(st['pending_requests'], [])
        # A second wrapper error must not hide the original failure reason.
        s.record_failure(RuntimeError('wrapper'))
        st2 = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st2['state'], 'failed')
        self.assertIn('disk full', st2['error'])

    def test_verify_false_refuses_pause_confirmation(self):
        s = self.new_session()
        s.mark_verified_save(0, 1, 'older-good')
        self.put('pause', 'req-pause')
        s.poll_requests()
        with self.assertRaises(sm.SessionError) as cm:
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: False)
        self.assertEqual(cm.exception.code, 10)
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        s.record_failure(cm.exception)
        ack = self.ack('req-pause')
        self.assertNotEqual(ack['status'], 'applied')
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'failed')
        self.assertEqual(st['last_verified_save']['gid'], 'older-good')

    def test_stop_while_paused_confirms_and_exits(self):
        s = self.new_session()
        s.state = 'paused'
        s.status['state'] = 'paused'
        s.status['paused_at'] = sm.utc_now_iso()
        self.put('stop', 'req-stop', while_at='paused')
        with self.assertRaises(sm.StopTraining) as cm:
            s._wait_while_paused(0, 2, verify_fn=lambda: True)
        self.assertEqual(cm.exception.reason, 'stop while paused')
        ack = self.ack('req-stop')
        self.assertEqual(ack['status'], 'accepted')
        self.assertNotEqual(ack['status'], 'applied')
        self.assertEqual(s.state, 'stopped')
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'stopped')
        self.assertFalse(st['published_completion'])
        s.finish_stopped()
        ack = self.ack('req-stop')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(ack.get('while'), 'paused')
        self.assertEqual(ack['batch'], 2)

    def test_pause_and_resume_acks_follow_persisted_state(self):
        s = self.new_session()
        self.put('pause', 'req-pause')
        s.poll_requests()
        # Acceptance never carries applied before the boundary transition exists.
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        observed = []
        real_write_ack = sm.write_ack

        def spy(run_dir, request_id, command, target_attempt, status, reason='', **fields):
            if status == 'applied':
                disk = sm.read_json(os.path.join(self.rdir, 'status.json'), {}) or {}
                observed.append((request_id, command, s.state, disk.get('state'),
                                 disk.get('attempt_id'), disk.get('last_transition')))
            return real_write_ack(run_dir, request_id, command, target_attempt, status,
                                  reason, **fields)

        s._wait_while_paused = lambda *a, **k: 'resume'
        sm.write_ack = spy
        try:
            self.assertEqual(s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: True), 'continue')
        finally:
            sm.write_ack = real_write_ack
        self.assertEqual(len(observed), 1, observed)
        _rid, cmd, mem, disk_state, disk_att, trans = observed[0]
        self.assertEqual(cmd, 'pause')
        self.assertEqual(mem, 'paused')
        self.assertEqual(disk_state, 'paused')
        self.assertEqual(disk_att, self.att)
        self.assertEqual(trans['command'], 'pause')
        self.assertEqual(trans['attempt_id'], self.att)

        # Reverse in-memory transition: resume acknowledgement only after running is persisted.
        s.state = 'paused'
        s.status['state'] = 'paused'
        s.status['paused_at'] = sm.utc_now_iso()
        s._flush(force=True, derived=True)
        self.put('resume', 'req-resume')
        observed = []
        sm.write_ack = spy
        try:
            self.assertEqual(sm.ManagedSession._wait_while_paused(
                s, 0, 2, verify_fn=lambda: True), 'resume')
        finally:
            sm.write_ack = real_write_ack
        self.assertEqual(len(observed), 1, observed)
        _rid, cmd, mem, disk_state, disk_att, trans = observed[0]
        self.assertEqual(cmd, 'resume')
        self.assertEqual(mem, 'running')
        self.assertEqual(disk_state, 'running')
        self.assertEqual(trans['command'], 'resume')
        self.assertEqual(trans['attempt_id'], self.att)

    def test_stop_ack_waits_for_writer_release_and_immediate_restart_can_acquire(self):
        s = self.new_session()
        self.assertTrue(s.lock.acquire())
        try:
            self.put('stop', 'req-stop')
            s.poll_requests()
            with self.assertRaises(sm.StopTraining):
                s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: True)
            lock_path = os.path.join(self.rdir, 'writer.lock')
            self.assertEqual(self.ack('req-stop')['status'], 'accepted')
            self.assertFalse(sm.lock_probe(lock_path), 'lock must still be owned by the stopping writer')
            s.finish_stopped()
            self.assertEqual(self.ack('req-stop')['status'], 'applied')
            self.assertTrue(sm.lock_probe(lock_path))
            probe = sm.RunLock(lock_path)
            self.assertTrue(probe.acquire())
            probe.release()
            writer = sm.read_json(os.path.join(self.rdir, 'writer.json'))
            self.assertTrue(writer.get('released'))
        finally:
            s.release()

    def test_failed_status_with_live_lock_is_never_ready(self):
        lock_path = os.path.join(self.rdir, 'writer.lock')
        held = sm.RunLock(lock_path)
        self.assertTrue(held.acquire())
        try:
            sm.write_status(self.runs, self.rid, {
                'schema': sm.STATUS_SCHEMA, 'run_id': self.rid, 'attempt_id': 'att-f',
                'state': 'failed', 'error': 'boom'})
            sm.atomic_write_json(os.path.join(self.rdir, 'writer.json'), {
                'schema': 'wameed.writer.v1', 'run_id': self.rid,
                'attempt_id': 'att-f', 'pid': os.getpid()})
            outcome = sm.attempt_start_outcome(self.rdir, 'att-f', timeout=0.2)
            self.assertEqual(outcome['outcome'], 'failed')
            self.assertFalse(outcome['ready'])
            self.assertIn('boom', outcome.get('error') or '')
            ready, status = sm.wait_for_writer_ready(self.rdir, 'att-f', timeout=0.2)
            self.assertFalse(ready)
            self.assertEqual(status.get('state'), 'failed')
        finally:
            held.release()

    def test_missing_writer_or_free_lock_never_proves_ready_but_fast_completion_does(self):
        sm.write_status(self.runs, self.rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': self.rid, 'attempt_id': self.att,
            'state': 'running'})
        outcome = sm.attempt_start_outcome(self.rdir, self.att, timeout=0.15)
        self.assertEqual(outcome['outcome'], 'unresolved')
        self.assertFalse(outcome['ready'])
        sm.atomic_write_json(os.path.join(self.rdir, 'writer.json'), {
            'schema': 'wameed.writer.v1', 'run_id': self.rid,
            'attempt_id': self.att, 'pid': os.getpid()})
        outcome = sm.attempt_start_outcome(self.rdir, self.att, timeout=0.15)
        self.assertEqual(outcome['outcome'], 'unresolved')
        self.assertFalse(outcome['ready'])
        sm.atomic_write_json(os.path.join(self.rdir, 'writer.json'), {
            'schema': 'wameed.writer.v1', 'run_id': self.rid,
            'attempt_id': self.att, 'pid': os.getpid(), 'released': True})
        outcome = sm.attempt_start_outcome(self.rdir, self.att, timeout=0.15)
        self.assertEqual(outcome['outcome'], 'unresolved')
        self.assertFalse(outcome['ready'])
        sm.write_status(self.runs, self.rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': self.rid, 'attempt_id': self.att,
            'state': 'completed', 'published_completion': True})
        outcome = sm.attempt_start_outcome(self.rdir, self.att, timeout=0.15)
        self.assertEqual(outcome['outcome'], 'completed')
        self.assertTrue(outcome['ready'])
        self.assertTrue(outcome['success'])

    def test_first_ctrl_c_maps_to_cooperative_stop_request(self):
        s = self.new_session()
        old_handler = signal.getsignal(signal.SIGINT)
        try:
            s._install_signal()
            handler = signal.getsignal(signal.SIGINT)
            self.assertTrue(callable(handler))
            handler(signal.SIGINT, None)
            handler(signal.SIGINT, None)
            self.assertEqual(s.signaled, 2)
            self.assertTrue(s._signal_flag)
            s.poll_requests()
            stops = s.has_pending('stop')
            self.assertEqual(len(stops), 1)
            self.assertEqual(stops[0].get('source'), 'signal')
            self.assertEqual(self.ack(stops[0]['request_id'])['status'], 'accepted')
        finally:
            signal.signal(signal.SIGINT, old_handler)


if __name__ == '__main__':
    unittest.main(verbosity=2)
