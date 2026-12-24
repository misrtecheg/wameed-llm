"""P4.3/P4-R1 focused tests: pause, safe stop, coalesced saves, failures, stop precedence and races."""
import contextlib
import io
import itertools
import json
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
import scripts.training_session as cli  # noqa: E402


class _ControlledTime:
    """Time proxy forwarding to the real module while tests advance monotonic deterministically."""

    def __init__(self, real):
        self._real = real
        self._base = real.monotonic()
        self._offset = 0.0

    def monotonic(self):
        return self._base + self._offset

    def sleep(self, seconds):
        self._real.sleep(seconds)

    def advance(self, seconds):
        self._offset += float(seconds)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _NoSleepClock(_ControlledTime):
    """Controlled clock that records requested sleeps without sleeping or advancing."""

    def __init__(self, real):
        super().__init__(real)
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)


class _AdvancingClock(_NoSleepClock):
    """Zero-based clock that advances monotonic time by each requested sleep."""

    def monotonic(self):
        return self._offset

    def sleep(self, seconds):
        seconds = float(seconds)
        self.sleeps.append(seconds)
        self._offset += seconds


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

    def _clock_run(self, name, state='running', attempt='att-A'):
        runs = os.path.join(self.tmp, name)
        rid, rdir, _ = sm.create_run(runs, {'stage': 'pretrain'}, run_id='clk')
        sm.write_status(runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': state, 'attempt_id': attempt, 'published_completion': False})
        return runs, rid, rdir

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

    def test_stop_survives_sixty_four_saves_and_unread_requests_not_pruned(self):
        s = self.new_session()
        s.mark_verified_save(0, 2, 'gid1')
        base = time.time() - 1000.0
        stop_path = os.path.join(self.rdir, 'control', 'requests', 'req-stop.json')
        self.put('stop', 'req-stop')
        os.utime(stop_path, (base, base))
        for i in range(64):
            rid = 'save-%02d' % i
            self.put('save', rid)
            path = os.path.join(self.rdir, 'control', 'requests', rid + '.json')
            os.utime(path, (base + i + 1, base + i + 1))
        self.assertTrue(os.path.isfile(stop_path), 'unread stop request was pruned')
        self.assertEqual(len(os.listdir(os.path.join(self.rdir, 'control', 'requests'))), 65)
        s.poll_requests()
        self.assertEqual(self.ack('req-stop')['status'], 'accepted')
        self.assertEqual(len(s.has_pending('save')), 64)
        calls = []
        with self.assertRaises(sm.StopTraining):
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: calls.append(1) or True)
        self.assertEqual(calls, [1])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['pending_requests'], [])
        self.assertEqual(st['last_transition']['command'], 'stop')
        self.assertEqual(len(st['last_transition']['save_request_ids']), 64)
        self.assertEqual(st['last_save']['gid'], 'gid1')
        self.assertEqual(st['last_verified_save']['gid'], 'gid1')
        for i in range(64):
            ack = self.ack('save-%02d' % i)
            self.assertEqual(ack['status'], 'applied')
            self.assertEqual(ack['save'], {'epoch': 0, 'batch': 2})
        self.assertEqual(self.ack('req-stop')['status'], 'accepted')
        s.finish_stopped()
        stop_ack = self.ack('req-stop')
        self.assertEqual(stop_ack['status'], 'applied')
        self.assertEqual(stop_ack['batch'], 2)

    def test_admission_limit_is_explicit_and_preserves_stop(self):
        self.new_session()
        for i in range(sm.MAX_OUTSTANDING_NONSTOP):
            self.put('save', 'adm-%03d' % i)
        requests = os.path.join(self.rdir, 'control', 'requests')
        with self.assertRaises(sm.SessionError) as cm:
            self.put('save', 'adm-over')
        self.assertEqual(cm.exception.code, 2)
        self.assertIn('admission limit', str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(requests, 'adm-over.json')))
        req = self.put('stop', 'adm-stop')
        self.assertEqual(req['command'], 'stop')
        dup = self.put('save', 'adm-000')
        self.assertEqual(dup['request_id'], 'adm-000')
        with self.assertRaises(sm.SessionError) as cm:
            self.put('stop', 'adm-000')
        self.assertEqual(cm.exception.code, 2)

    def test_accepted_and_tmp_survive_ack_pressure_only_settled_pruned(self):
        s = self.new_session()
        self.put('pause', 'keep-pause')
        s.poll_requests()
        self.assertEqual(self.ack('keep-pause')['status'], 'accepted')
        requests = os.path.join(self.rdir, 'control', 'requests')
        acks = self.acks
        tmp = os.path.join(requests, 'inflight.json.999.deadbeef.tmp')
        with open(tmp, 'w', encoding='utf-8') as fh:
            fh.write('{partial')
        base = time.time() - 5000.0
        os.utime(tmp, (base - 1, base - 1))
        total = sm.CONTROL_HISTORY_RETAIN + 12
        for i in range(total):
            rid = 'hist-%04d' % i
            self.put('save', rid)
            os.utime(os.path.join(requests, rid + '.json'), (base + i, base + i))
            sm.write_ack(self.rdir, rid, 'save', self.att, 'applied', '',
                         save={'epoch': 0, 'batch': 0})
        removed = total - sm.CONTROL_HISTORY_RETAIN
        for i in range(removed):
            rid = 'hist-%04d' % i
            self.assertFalse(os.path.exists(os.path.join(requests, rid + '.json')), rid)
            self.assertFalse(os.path.exists(os.path.join(acks, rid + '.json')), rid)
        for i in (removed, total - 1):
            rid = 'hist-%04d' % i
            self.assertTrue(os.path.exists(os.path.join(requests, rid + '.json')), rid)
            self.assertEqual(self.ack(rid)['status'], 'applied')
        self.assertTrue(os.path.exists(tmp), 'in-flight temporary write was pruned')
        self.assertTrue(os.path.isfile(os.path.join(requests, 'keep-pause.json')))
        self.assertEqual(self.ack('keep-pause')['status'], 'accepted')
        # The accepted pause still acts normally after acknowledgement pressure.
        s._wait_while_paused = lambda *a, **k: 'resume'
        self.assertEqual(s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: True), 'continue')
        self.assertEqual(self.ack('keep-pause')['status'], 'applied')

    def test_concurrent_duplicate_and_conflicting_admission_are_safe(self):
        s = self.new_session()  # status running so admission is open
        self.assertEqual(s.state, 'running')
        requests = os.path.join(self.rdir, 'control', 'requests')

        def worker(command, rid, barrier, out):
            try:
                barrier.wait(timeout=15)
                req = sm.create_request(self.rdir, self.rid, command, self.att, request_id=rid)
                out.append(('ok', req['request_id'], req['command'], req['run_id'],
                            req['target_attempt']))
            except sm.SessionError as exc:
                out.append(('err', exc.code, str(exc)))
            except Exception as exc:  # pragma: no cover - diagnostic
                out.append(('exc', type(exc).__name__, str(exc)))

        n = 8
        barrier = threading.Barrier(n)
        same = []
        threads = [threading.Thread(target=worker,
                                    args=('save', 'dup-id', barrier, same))
                   for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(len(same), n, same)
        self.assertTrue(all(o[0] == 'ok' and o[1:] ==
                            ('dup-id', 'save', self.rid, self.att) for o in same), same)
        self.assertEqual([x for x in os.listdir(requests) if x.startswith('dup-id')],
                         ['dup-id.json'])
        with self.assertRaises(sm.SessionError) as cm:
            sm.create_request(self.rdir, self.rid, 'save', 'att-other', request_id='dup-id')
        self.assertEqual(cm.exception.code, 2)

        barrier = threading.Barrier(n)
        race = []
        threads = [threading.Thread(target=worker,
                                    args=('save' if i % 2 == 0 else 'stop',
                                          'race-id', barrier, race))
                   for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertTrue(any(o[0] == 'ok' for o in race), race)
        winners = {o[2] for o in race if o[0] == 'ok'}
        self.assertEqual(len(winners), 1, race)
        for o in race:
            if o[0] == 'err':
                self.assertEqual(o[1], 2, o)
            else:
                self.assertEqual(o[0], 'ok', o)
                self.assertEqual(o[2], next(iter(winners)), o)
        stored = sm.read_json(os.path.join(requests, 'race-id.json'))
        self.assertEqual(stored['command'], next(iter(winners)))
        self.assertEqual(stored['run_id'], self.rid)
        self.assertEqual(stored['target_attempt'], self.att)

    def test_restart_reservation_is_durable_ignored_by_worker_and_settles_once(self):
        sm.write_status(self.runs, self.rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': self.rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': self.att, 'published_completion': False})
        req, ack = sm.reserve_restart_request(
            self.rdir, self.rid, 'restart-R', 'att-N', previous_attempt=self.att)
        self.assertEqual(req['command'], 'resume')
        self.assertEqual(req['run_id'], self.rid)
        self.assertEqual(req['target_attempt'], 'att-N')
        self.assertEqual(req['operation'], sm.RESTART_OPERATION)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['target_attempt'], 'att-N')
        self.assertEqual(ack['attempt_id'], 'att-N')
        with self.assertRaises(sm.SessionError) as cm:
            sm.reserve_restart_request(self.rdir, self.rid, 'restart-R', 'att-other')
        self.assertEqual(cm.exception.code, 2)
        # The replacement writer never consumes the reservation as an actionable command.
        s = self.new_session(attempt='att-N')
        s.poll_requests()
        self.assertEqual(self.ack('restart-R')['status'], 'accepted')
        self.assertEqual(s._pending, {})

        # Ready evidence settles applied, bound to the original replacement attempt.
        settled = sm.settle_restart_request(
            self.rdir, 'restart-R', 'att-N', 'applied', '', ready=True,
            outcome='ready', state='running', attempt_id='att-N')
        self.assertEqual(settled['status'], 'applied')
        self.assertEqual(settled['target_attempt'], 'att-N')
        self.assertTrue(settled['ready'])
        # Late/stale settlements and another binding never overwrite the terminal outcome.
        stale = sm.settle_restart_request(
            self.rdir, 'restart-R', 'att-N', 'error', 'late failure')
        self.assertEqual(stale['status'], 'applied')
        wrong = sm.settle_restart_request(
            self.rdir, 'restart-R', 'att-OTHER', 'error', 'wrong binding')
        self.assertEqual(wrong['status'], 'applied')
        stored = self.ack('restart-R')
        self.assertEqual(stored['status'], 'applied')
        self.assertEqual(stored['target_attempt'], 'att-N')
        self.assertEqual(stored['state'], 'running')
        with self.assertRaises(sm.SessionError) as cm:
            sm.reserve_restart_request(self.rdir, self.rid, 'restart-R', 'att-N')
        self.assertEqual(cm.exception.code, 2)

        # A completed run refuses a fresh reservation without writing control records.
        sm.write_status(self.runs, self.rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': self.rid, 'stage': 'pretrain',
            'attempt_id': 'att-C', 'state': 'completed', 'published_completion': True})
        with self.assertRaises(sm.SessionError) as cm:
            sm.reserve_restart_request(self.rdir, self.rid, 'restart-done', 'att-D')
        self.assertEqual(cm.exception.code, 2)
        self.assertIsNone(self.ack('restart-done'))
        self.assertFalse(os.path.exists(os.path.join(
            self.rdir, 'control', 'requests', 'restart-done.json')))

    def test_control_lock_thread_and_process_deadline_bounds_admission(self):
        sm.write_status(self.runs, self.rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': self.rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': self.att, 'published_completion': False})
        holder_ready = threading.Event()
        release = threading.Event()

        def hold_lock():
            with sm._ControlLock(self.rdir):
                holder_ready.set()
                release.wait(15)

        holder = threading.Thread(target=hold_lock)
        holder.daemon = True
        holder.start()
        self.assertTrue(holder_ready.wait(10))
        result = {}

        def caller():
            try:
                result['req'] = sm.create_request(
                    self.rdir, self.rid, 'save', self.att,
                    request_id='thread-deadline', deadline=time.monotonic() + 0.15)
            except Exception as exc:
                result['exc'] = exc

        waiter = threading.Thread(target=caller)
        waiter.daemon = True
        waiter.start()
        waiter.join(timeout=1.5)
        exited_within_deadline = not waiter.is_alive()
        release.set()
        holder.join(timeout=10)
        waiter.join(timeout=10)
        req_path = os.path.join(self.rdir, 'control', 'requests', 'thread-deadline.json')
        self.assertTrue(exited_within_deadline,
                        'create_request blocked past its deadline on a same-process thread lock')
        self.assertFalse(os.path.exists(req_path))
        self.assertIsNone(sm.read_ack(self.rdir, 'thread-deadline'))
        expected = getattr(sm, 'AdmissionExpired', None)
        self.assertIsNotNone(expected)
        self.assertIsInstance(result.get('exc'), expected)
        self.assertEqual(result['exc'].code, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14))
        self.assertFalse(result['exc'].payload['admitted'])
        self.assertFalse(result['exc'].payload['queued'])
        self.assertNotIn('retrieve', result['exc'].payload)
        # After the lock is released a fresh deadline admits normally.
        req = sm.create_request(self.rdir, self.rid, 'save', self.att,
                                request_id='thread-after', deadline=time.monotonic() + 2.0)
        self.assertEqual(req['request_id'], 'thread-after')
        self.assertTrue(os.path.isfile(os.path.join(
            self.rdir, 'control', 'requests', 'thread-after.json')))

    def test_admission_deadline_rechecked_after_slow_status_read_and_outstanding_scan(self):
        real_time = time
        orig_time = sm.time
        orig_read = sm.read_json
        orig_scan = sm._outstanding_nonstop_locked

        # Expiry consumed by the outstanding-count scan after lock acquisition: no late pause.
        _runs, rid, rdir = self._clock_run('clock-scan')
        clock = _ControlledTime(real_time)
        try:
            sm.time = clock

            def slow_scan(run_dir):
                count = orig_scan(run_dir)
                clock.advance(1.0)
                return count

            sm._outstanding_nonstop_locked = slow_scan
            with self.assertRaises(sm.AdmissionExpired) as cm:
                sm.create_request(rdir, rid, 'pause', 'att-A', request_id='late-pause',
                                  deadline=clock.monotonic() + 0.10)
        finally:
            sm._outstanding_nonstop_locked = orig_scan
            sm.time = orig_time
        exc = cm.exception
        self.assertEqual(exc.code, 14)
        self.assertEqual(exc.payload['status'], 'expired_before_admission')
        self.assertFalse(exc.payload['admitted'])
        self.assertFalse(exc.payload['queued'])
        self.assertNotIn('retrieve', exc.payload)
        self.assertEqual(exc.payload['command'], 'pause')
        self.assertEqual(exc.payload['request_id'], 'late-pause')
        self.assertEqual(exc.payload['target_attempt'], 'att-A')
        self.assertFalse(os.path.exists(os.path.join(
            rdir, 'control', 'requests', 'late-pause.json')))
        self.assertIsNone(sm.read_ack(rdir, 'late-pause'))
        # After the delay clears the worker sees no request and accepts nothing.
        s = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        s.begin_training(2, 4, 0, 0, processed_total=0)
        s.poll_requests()
        self.assertEqual(s._pending, {})
        self.assertEqual(s.has_pending('pause'), [])
        self.assertIsNone(sm.read_ack(rdir, 'late-pause'))

        # Expiry consumed by the status read before the scan is also caught.
        _runs2, rid2, rdir2 = self._clock_run('clock-status')
        clock2 = _ControlledTime(real_time)
        status_path = os.path.join(rdir2, 'status.json')
        try:
            sm.time = clock2

            def slow_status(path, *args, **kwargs):
                val = orig_read(path, *args, **kwargs)
                if os.path.abspath(path) == os.path.abspath(status_path):
                    clock2.advance(1.0)
                return val

            sm.read_json = slow_status
            with self.assertRaises(sm.AdmissionExpired) as cm2:
                sm.create_request(rdir2, rid2, 'pause', 'att-A', request_id='slow-status',
                                  deadline=clock2.monotonic() + 0.10)
        finally:
            sm.read_json = orig_read
            sm.time = orig_time
        self.assertEqual(cm2.exception.code, 14)
        self.assertFalse(os.path.exists(os.path.join(
            rdir2, 'control', 'requests', 'slow-status.json')))
        self.assertIsNone(sm.read_ack(rdir2, 'slow-status'))

        # Successful admission just before expiry still publishes and stays preserved.
        _runs3, rid3, rdir3 = self._clock_run('clock-success')
        clock3 = _ControlledTime(real_time)
        try:
            sm.time = clock3

            def slight_scan(run_dir):
                count = orig_scan(run_dir)
                clock3.advance(0.05)
                return count

            sm._outstanding_nonstop_locked = slight_scan
            req = sm.create_request(rdir3, rid3, 'save', 'att-A', request_id='just-in-time',
                                    deadline=clock3.monotonic() + 0.10)
            clock3.advance(5.0)
        finally:
            sm._outstanding_nonstop_locked = orig_scan
            sm.time = orig_time
        self.assertEqual(req['request_id'], 'just-in-time')
        self.assertTrue(os.path.isfile(os.path.join(
            rdir3, 'control', 'requests', 'just-in-time.json')))
        s3 = sm.ManagedSession(rdir3, rid3, 'att-A', 'pretrain')
        s3.begin_training(2, 4, 0, 0, processed_total=0)
        s3.poll_requests()
        self.assertEqual(sm.read_ack(rdir3, 'just-in-time')['status'], 'accepted')
        self.assertEqual([r['request_id'] for r in s3.has_pending('save')], ['just-in-time'])

    def test_restart_reservation_deadline_rechecked_before_first_publication(self):
        real_time = time
        orig_time = sm.time
        orig_read = sm.read_json

        # Expiry consumed by the status read: neither request nor acknowledgement is written.
        _runs, rid, rdir = self._clock_run('clock-res', state='stopped', attempt='att-A')
        clock = _ControlledTime(real_time)
        status_path = os.path.join(rdir, 'status.json')
        try:
            sm.time = clock

            def slow_status(path, *args, **kwargs):
                val = orig_read(path, *args, **kwargs)
                if os.path.abspath(path) == os.path.abspath(status_path):
                    clock.advance(1.0)
                return val

            sm.read_json = slow_status
            with self.assertRaises(sm.AdmissionExpired) as cm:
                sm.reserve_restart_request(
                    rdir, rid, 'restart-late', 'att-N', previous_attempt='att-A',
                    deadline=clock.monotonic() + 0.10)
        finally:
            sm.read_json = orig_read
            sm.time = orig_time
        exc = cm.exception
        self.assertEqual(exc.code, 14)
        self.assertEqual(exc.payload['status'], 'expired_before_admission')
        self.assertFalse(exc.payload['admitted'])
        self.assertFalse(exc.payload['queued'])
        self.assertNotIn('retrieve', exc.payload)
        self.assertEqual(exc.payload['command'], 'resume')
        self.assertEqual(exc.payload['request_id'], 'restart-late')
        self.assertEqual(exc.payload['target_attempt'], 'att-N')
        self.assertIsNone(sm.read_request(rdir, 'restart-late'))
        self.assertIsNone(sm.read_ack(rdir, 'restart-late'))
        # A fresh ID still reserves normally after the delay clears.
        _req, ack = sm.reserve_restart_request(
            rdir, rid, 'restart-ok', 'att-O', previous_attempt='att-A',
            deadline=time.monotonic() + 2.0)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['target_attempt'], 'att-O')

        # Successful reservation just before expiry is preserved, not cancelled later.
        _runs2, rid2, rdir2 = self._clock_run('clock-res-ok', state='stopped')
        clock2 = _ControlledTime(real_time)
        status_path2 = os.path.join(rdir2, 'status.json')
        try:
            sm.time = clock2

            def slight_status(path, *args, **kwargs):
                val = orig_read(path, *args, **kwargs)
                if os.path.abspath(path) == os.path.abspath(status_path2):
                    clock2.advance(0.05)
                return val

            sm.read_json = slight_status
            _req2, ack2 = sm.reserve_restart_request(
                rdir2, rid2, 'restart-jit', 'att-J', previous_attempt='att-A',
                deadline=clock2.monotonic() + 0.10)
            clock2.advance(5.0)
        finally:
            sm.read_json = orig_read
            sm.time = orig_time
        self.assertEqual(ack2['status'], 'accepted')
        self.assertIsNotNone(sm.read_request(rdir2, 'restart-jit'))
        self.assertEqual(sm.read_ack(rdir2, 'restart-jit')['status'], 'accepted')
        settled = sm.settle_restart_request(rdir2, 'restart-jit', 'att-J', 'applied', '',
                                            ready=True, outcome='ready', state='running')
        self.assertEqual(settled['status'], 'applied')

        # Retained IDs and conflicts resolve even with an already-expired deadline.
        _runs3, rid3, rdir3 = self._clock_run('clock-retained')
        sm.create_request(rdir3, rid3, 'save', 'att-A', request_id='retained-id')
        expired = time.monotonic() - 1.0
        replay = sm.create_request(rdir3, rid3, 'save', 'att-A', request_id='retained-id',
                                   deadline=expired)
        self.assertEqual(replay['request_id'], 'retained-id')
        self.assertEqual(replay['command'], 'save')
        with self.assertRaises(sm.SessionError) as cm3:
            sm.create_request(rdir3, rid3, 'stop', 'att-A', request_id='retained-id',
                              deadline=expired)
        self.assertEqual(cm3.exception.code, 2)
        self.assertNotIsInstance(cm3.exception, sm.AdmissionExpired)
        self.assertEqual(sm.read_request(rdir3, 'retained-id')['command'], 'save')

        # A retained restart binding is a conflict, not a false "nothing was queued" expiry.
        _runs4, rid4, rdir4 = self._clock_run('clock-res-retained', state='stopped')
        sm.reserve_restart_request(rdir4, rid4, 'restart-retained', 'att-R',
                                   previous_attempt='att-A')
        with self.assertRaises(sm.SessionError) as cm4:
            sm.reserve_restart_request(rdir4, rid4, 'restart-retained', 'att-other',
                                       deadline=expired)
        self.assertEqual(cm4.exception.code, 2)
        self.assertNotIsInstance(cm4.exception, sm.AdmissionExpired)
        self.assertEqual(sm.read_ack(rdir4, 'restart-retained')['target_attempt'], 'att-R')
        self.assertIsNone(sm.read_ack(rdir4, 'restart-retained-ok'))

    def test_request_publication_deadline_bounds_retries_and_cleans_up(self):
        real_time = time
        orig_time = sm.time
        orig_fsync = sm._fsync_file
        orig_replace = os.replace

        # Expiry after temporary preparation: only our own temp file is removed.
        _runs, rid, rdir = self._clock_run('pub-create-fsync')
        req_dir = os.path.join(rdir, 'control', 'requests')
        os.makedirs(req_dir, exist_ok=True)
        foreign = os.path.join(req_dir, 'foreign.json.1.deadbeef.tmp')
        with open(foreign, 'wb') as fh:
            fh.write(b'foreign-temp')
        clock = _NoSleepClock(real_time)
        advanced = {'done': False}
        try:
            sm.time = clock

            def slow_fsync(fh):
                orig_fsync(fh)
                if not advanced['done']:
                    advanced['done'] = True
                    clock.advance(1.0)

            sm._fsync_file = slow_fsync
            with self.assertRaises(sm.AdmissionExpired) as cm:
                sm.create_request(rdir, rid, 'save', 'att-A', request_id='pub-fsync',
                                  deadline=clock.monotonic() + 0.10)
        finally:
            sm._fsync_file = orig_fsync
            sm.time = orig_time
        self.assertTrue(advanced['done'])
        self.assertEqual(cm.exception.code, 14)
        payload = cm.exception.payload
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['request_id'], 'pub-fsync')
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'pub-fsync.json')))
        self.assertEqual(sorted(os.listdir(req_dir)), ['foreign.json.1.deadbeef.tmp'])
        with open(foreign, 'rb') as fh:
            self.assertEqual(fh.read(), b'foreign-temp')
        self.assertIsNone(sm.read_ack(rdir, 'pub-fsync'))

        # A transient replace failure sleeps only within the remaining budget, then publishes.
        _runs2, rid2, rdir2 = self._clock_run('pub-create-retry')
        req_path2 = os.path.join(rdir2, 'control', 'requests', 'pub-retry.json')
        clock2 = _NoSleepClock(real_time)
        attempts = []
        try:
            sm.time = clock2

            def flaky_replace(src, dst):
                attempts.append(os.path.abspath(dst))
                if os.path.abspath(dst) == os.path.abspath(req_path2) and len(attempts) == 1:
                    clock2.advance(0.005)
                    raise PermissionError(13, 'transient sharing violation')
                return orig_replace(src, dst)

            sm.os.replace = flaky_replace
            req = sm.create_request(rdir2, rid2, 'save', 'att-A', request_id='pub-retry',
                                    deadline=clock2.monotonic() + 0.05)
        finally:
            sm.os.replace = orig_replace
            sm.time = orig_time
        self.assertEqual(req['request_id'], 'pub-retry')
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(clock2.sleeps), 1)
        self.assertTrue(0 < clock2.sleeps[0] <= 0.045, clock2.sleeps)
        self.assertTrue(os.path.isfile(req_path2))
        self.assertEqual([n for n in os.listdir(os.path.dirname(req_path2))
                          if n.endswith('.tmp')], [])

        # Expiry during replace retries stops before another attempt or sleep.
        _runs3, rid3, rdir3 = self._clock_run('pub-create-expire')
        req_path3 = os.path.join(rdir3, 'control', 'requests', 'pub-expire.json')
        clock3 = _NoSleepClock(real_time)
        attempts3 = []
        try:
            sm.time = clock3

            def failing_replace(src, dst):
                attempts3.append(os.path.abspath(dst))
                clock3.advance(0.02)
                raise PermissionError(13, 'sharing violation')

            sm.os.replace = failing_replace
            with self.assertRaises(sm.AdmissionExpired) as cm3:
                sm.create_request(rdir3, rid3, 'save', 'att-A', request_id='pub-expire',
                                  deadline=clock3.monotonic() + 0.01)
        finally:
            sm.os.replace = orig_replace
            sm.time = orig_time
        self.assertEqual(cm3.exception.code, 14)
        self.assertEqual(len(attempts3), 1)
        self.assertEqual(clock3.sleeps, [])
        self.assertFalse(os.path.exists(req_path3))
        self.assertEqual([n for n in os.listdir(os.path.dirname(req_path3))
                          if n.endswith('.tmp')], [])
        self.assertIsNone(sm.read_ack(rdir3, 'pub-expire'))

    def test_request_publication_reconciles_ids_and_finishes_after_successful_replace(self):
        real_time = time
        orig_time = sm.time
        orig_fsync = sm._fsync_file
        orig_replace = os.replace
        existing = {'schema': sm.REQUEST_SCHEMA, 'request_id': 'injected', 'run_id': None,
                    'command': 'save', 'target_attempt': 'att-A',
                    'requested_at': '2020-01-01T00:00:00.000000Z',
                    'requested_wall_time': 1.0}

        # A matching published ID injected during temp preparation is reconciled, not expired.
        _runs, rid, rdir = self._clock_run('pub-create-match')
        req_dir = os.path.join(rdir, 'control', 'requests')
        req_path = os.path.join(req_dir, 'injected.json')
        match = dict(existing, run_id=rid)
        clock = _NoSleepClock(real_time)
        injected = {'done': False}
        try:
            sm.time = clock

            def inject_match(fh):
                orig_fsync(fh)
                if not injected['done']:
                    injected['done'] = True
                    os.makedirs(req_dir, exist_ok=True)
                    with open(req_path, 'w', encoding='utf-8') as out:
                        json.dump(match, out)
                    clock.advance(1.0)

            sm._fsync_file = inject_match
            got = sm.create_request(rdir, rid, 'save', 'att-A', request_id='injected',
                                    deadline=clock.monotonic() + 0.10)
        finally:
            sm._fsync_file = orig_fsync
            sm.time = orig_time
        self.assertTrue(injected['done'])
        self.assertEqual(got['request_id'], 'injected')
        self.assertEqual(got['requested_at'], '2020-01-01T00:00:00.000000Z')
        self.assertEqual(os.listdir(req_dir), ['injected.json'])
        self.assertEqual(sm.read_json(req_path)['command'], 'save')
        self.assertIsNone(sm.read_ack(rdir, 'injected'))

        # A conflicting published ID remains a conflict, not a false expiry.
        _runs2, rid2, rdir2 = self._clock_run('pub-create-conflict')
        req_dir2 = os.path.join(rdir2, 'control', 'requests')
        req_path2 = os.path.join(req_dir2, 'conflict.json')
        conflict = dict(existing, request_id='conflict', run_id=rid2, command='stop')
        clock2 = _NoSleepClock(real_time)
        injected2 = {'done': False}
        try:
            sm.time = clock2

            def inject_conflict(fh):
                orig_fsync(fh)
                if not injected2['done']:
                    injected2['done'] = True
                    os.makedirs(req_dir2, exist_ok=True)
                    with open(req_path2, 'w', encoding='utf-8') as out:
                        json.dump(conflict, out)
                    clock2.advance(1.0)

            sm._fsync_file = inject_conflict
            with self.assertRaises(sm.SessionError) as cm:
                sm.create_request(rdir2, rid2, 'save', 'att-A', request_id='conflict',
                                  deadline=clock2.monotonic() + 0.10)
        finally:
            sm._fsync_file = orig_fsync
            sm.time = orig_time
        self.assertTrue(injected2['done'])
        self.assertEqual(cm.exception.code, 2)
        self.assertNotIsInstance(cm.exception, sm.AdmissionExpired)
        self.assertEqual(sm.read_json(req_path2)['command'], 'stop')
        self.assertEqual(os.listdir(req_dir2), ['conflict.json'])
        self.assertIsNone(sm.read_ack(rdir2, 'conflict'))

        # A settled ack without its request file replays during publication expiry.
        _runs3, rid3, rdir3 = self._clock_run('pub-create-replay')
        req_dir3 = os.path.join(rdir3, 'control', 'requests')
        ack_dir3 = os.path.join(rdir3, 'control', 'acks')
        ack_path3 = os.path.join(ack_dir3, 'settled.json')
        settled_ack = {'schema': sm.ACK_SCHEMA, 'request_id': 'settled',
                       'command': 'pause', 'target_attempt': 'att-A',
                       'status': 'applied', 'reason': '',
                       'acknowledged_at': '2020-01-02T00:00:00.000000Z'}
        clock3 = _NoSleepClock(real_time)
        injected3 = {'done': False}
        try:
            sm.time = clock3

            def inject_settled(fh):
                orig_fsync(fh)
                if not injected3['done']:
                    injected3['done'] = True
                    os.makedirs(ack_dir3, exist_ok=True)
                    with open(ack_path3, 'w', encoding='utf-8') as out:
                        json.dump(settled_ack, out)
                    clock3.advance(1.0)

            sm._fsync_file = inject_settled
            replay = sm.create_request(rdir3, rid3, 'pause', 'att-A', request_id='settled',
                                       deadline=clock3.monotonic() + 0.10)
        finally:
            sm._fsync_file = orig_fsync
            sm.time = orig_time
        self.assertTrue(injected3['done'])
        self.assertEqual(replay['request_id'], 'settled')
        self.assertEqual(replay['command'], 'pause')
        self.assertEqual(replay['replayed_ack_status'], 'applied')
        self.assertEqual(replay['requested_at'], '2020-01-02T00:00:00.000000Z')
        self.assertFalse(os.path.exists(os.path.join(req_dir3, 'settled.json')))
        self.assertEqual([n for n in os.listdir(req_dir3) if n.endswith('.tmp')], [])
        self.assertEqual(sm.read_ack(rdir3, 'settled')['status'], 'applied')

        # A successful replace still counts as published even if the deadline passes right after.
        _runs4, rid4, rdir4 = self._clock_run('pub-create-success')
        req_path4 = os.path.join(rdir4, 'control', 'requests', 'pub-ok.json')
        clock4 = _NoSleepClock(real_time)
        replaced = []
        try:
            sm.time = clock4
            deadline4 = clock4.monotonic() + 1.0

            def late_ok_replace(src, dst):
                result = orig_replace(src, dst)
                if os.path.abspath(dst) == os.path.abspath(req_path4):
                    replaced.append(True)
                    clock4.advance(5.0)
                return result

            sm.os.replace = late_ok_replace
            req4 = sm.create_request(rdir4, rid4, 'save', 'att-A', request_id='pub-ok',
                                     deadline=deadline4)
            now_after = clock4.monotonic()
        finally:
            sm.os.replace = orig_replace
            sm.time = orig_time
        self.assertEqual(replaced, [True])
        self.assertGreater(now_after, deadline4)
        self.assertEqual(req4['request_id'], 'pub-ok')
        self.assertEqual(sm.read_request(rdir4, 'pub-ok')['command'], 'save')
        self.assertEqual([n for n in os.listdir(os.path.dirname(req_path4))
                          if n.endswith('.tmp')], [])
        self.assertIsNone(sm.read_ack(rdir4, 'pub-ok'))

    def test_restart_reservation_publication_deadline_and_reconciliation(self):
        real_time = time
        orig_time = sm.time
        orig_fsync = sm._fsync_file
        orig_replace = os.replace

        # Expiry after temporary preparation: no request, no ack, only own temp removed.
        _runs, rid, rdir = self._clock_run('pub-res-fsync', state='stopped')
        req_dir = os.path.join(rdir, 'control', 'requests')
        ack_dir = os.path.join(rdir, 'control', 'acks')
        os.makedirs(req_dir, exist_ok=True)
        foreign = os.path.join(req_dir, 'foreign.json.2.cafebabe.tmp')
        with open(foreign, 'wb') as fh:
            fh.write(b'foreign-res-temp')
        clock = _NoSleepClock(real_time)
        advanced = {'done': False}
        try:
            sm.time = clock

            def slow_fsync(fh):
                orig_fsync(fh)
                if not advanced['done']:
                    advanced['done'] = True
                    clock.advance(1.0)

            sm._fsync_file = slow_fsync
            with self.assertRaises(sm.AdmissionExpired) as cm:
                sm.reserve_restart_request(
                    rdir, rid, 'res-pub-fsync', 'att-N', previous_attempt='att-A',
                    deadline=clock.monotonic() + 0.10)
        finally:
            sm._fsync_file = orig_fsync
            sm.time = orig_time
        self.assertTrue(advanced['done'])
        self.assertEqual(cm.exception.code, 14)
        payload = cm.exception.payload
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'res-pub-fsync')
        self.assertEqual(payload['target_attempt'], 'att-N')
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'res-pub-fsync.json')))
        self.assertEqual(sorted(os.listdir(req_dir)), ['foreign.json.2.cafebabe.tmp'])
        with open(foreign, 'rb') as fh:
            self.assertEqual(fh.read(), b'foreign-res-temp')
        self.assertIsNone(sm.read_request(rdir, 'res-pub-fsync'))
        self.assertIsNone(sm.read_ack(rdir, 'res-pub-fsync'))
        self.assertEqual([n for n in os.listdir(ack_dir) if n.endswith('.tmp')], [])

        # A transient replace failure sleeps only within the remaining budget, then reserves.
        _runs2, rid2, rdir2 = self._clock_run('pub-res-retry', state='stopped')
        req_path2 = os.path.join(rdir2, 'control', 'requests', 'res-retry.json')
        ack_path2 = os.path.join(rdir2, 'control', 'acks', 'res-retry.json')
        clock2 = _NoSleepClock(real_time)
        attempts = []
        try:
            sm.time = clock2

            def flaky_replace(src, dst):
                attempts.append(os.path.abspath(dst))
                if (os.path.abspath(dst) == os.path.abspath(req_path2)
                        and attempts.count(os.path.abspath(req_path2)) == 1):
                    clock2.advance(0.005)
                    raise PermissionError(13, 'transient sharing violation')
                return orig_replace(src, dst)

            sm.os.replace = flaky_replace
            req, ack = sm.reserve_restart_request(
                rdir2, rid2, 'res-retry', 'att-R', previous_attempt='att-A',
                deadline=clock2.monotonic() + 0.05)
        finally:
            sm.os.replace = orig_replace
            sm.time = orig_time
        self.assertEqual(req['request_id'], 'res-retry')
        self.assertEqual(req['operation'], sm.RESTART_OPERATION)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['target_attempt'], 'att-R')
        self.assertEqual(attempts.count(os.path.abspath(req_path2)), 2)
        self.assertEqual(len(clock2.sleeps), 1)
        self.assertTrue(0 < clock2.sleeps[0] <= 0.045, clock2.sleeps)
        self.assertTrue(os.path.isfile(req_path2))
        self.assertTrue(os.path.isfile(ack_path2))
        for d in (os.path.dirname(req_path2), os.path.dirname(ack_path2)):
            self.assertEqual([n for n in os.listdir(d) if n.endswith('.tmp')], [])

        # Expiry during replace retries stops before another attempt, sleep or ack.
        _runs3, rid3, rdir3 = self._clock_run('pub-res-expire', state='stopped')
        req_path3 = os.path.join(rdir3, 'control', 'requests', 'res-expire.json')
        ack_path3 = os.path.join(rdir3, 'control', 'acks', 'res-expire.json')
        clock3 = _NoSleepClock(real_time)
        attempts3 = []
        try:
            sm.time = clock3

            def failing_replace(src, dst):
                attempts3.append(os.path.abspath(dst))
                clock3.advance(0.02)
                raise PermissionError(13, 'sharing violation')

            sm.os.replace = failing_replace
            with self.assertRaises(sm.AdmissionExpired) as cm3:
                sm.reserve_restart_request(
                    rdir3, rid3, 'res-expire', 'att-X', previous_attempt='att-A',
                    deadline=clock3.monotonic() + 0.01)
        finally:
            sm.os.replace = orig_replace
            sm.time = orig_time
        self.assertEqual(cm3.exception.code, 14)
        self.assertEqual(len(attempts3), 1)
        self.assertEqual(clock3.sleeps, [])
        self.assertFalse(os.path.exists(req_path3))
        self.assertFalse(os.path.exists(ack_path3))
        for d in (os.path.dirname(req_path3), os.path.dirname(ack_path3)):
            self.assertEqual([n for n in os.listdir(d) if n.endswith('.tmp')], [])

        # The request replace already succeeded: the ack is still written, no false expiry.
        _runs4, rid4, rdir4 = self._clock_run('pub-res-success', state='stopped')
        req_path4 = os.path.join(rdir4, 'control', 'requests', 'res-ok.json')
        ack_path4 = os.path.join(rdir4, 'control', 'acks', 'res-ok.json')
        clock4 = _NoSleepClock(real_time)
        replaced = []
        try:
            sm.time = clock4
            deadline4 = clock4.monotonic() + 1.0

            def late_ok_replace(src, dst):
                result = orig_replace(src, dst)
                if os.path.abspath(dst) == os.path.abspath(req_path4):
                    replaced.append(True)
                    clock4.advance(5.0)
                return result

            sm.os.replace = late_ok_replace
            req4, ack4 = sm.reserve_restart_request(
                rdir4, rid4, 'res-ok', 'att-J', previous_attempt='att-A',
                deadline=deadline4)
            now_after = clock4.monotonic()
        finally:
            sm.os.replace = orig_replace
            sm.time = orig_time
        self.assertEqual(replaced, [True])
        self.assertGreater(now_after, deadline4)
        self.assertEqual(req4['request_id'], 'res-ok')
        self.assertEqual(ack4['status'], 'accepted')
        self.assertEqual(ack4['target_attempt'], 'att-J')
        self.assertEqual(sm.read_request(rdir4, 'res-ok')['operation'], sm.RESTART_OPERATION)
        self.assertEqual(sm.read_ack(rdir4, 'res-ok')['status'], 'accepted')
        self.assertEqual(sm.read_ack(rdir4, 'res-ok')['target_attempt'], 'att-J')
        for d in (os.path.dirname(req_path4), os.path.dirname(ack_path4)):
            self.assertEqual([n for n in os.listdir(d) if n.endswith('.tmp')], [])

        # An existing binding injected during temp preparation stays a conflict, not expiry.
        _runs5, rid5, rdir5 = self._clock_run('pub-res-bound', state='stopped')
        req_dir5 = os.path.join(rdir5, 'control', 'requests')
        ack_dir5 = os.path.join(rdir5, 'control', 'acks')
        req_path5 = os.path.join(req_dir5, 'res-bound.json')
        ack_path5 = os.path.join(ack_dir5, 'res-bound.json')
        bound = {'schema': sm.REQUEST_SCHEMA, 'request_id': 'res-bound', 'run_id': rid5,
                 'command': 'resume', 'target_attempt': 'att-B',
                 'operation': sm.RESTART_OPERATION}
        clock5 = _NoSleepClock(real_time)
        injected5 = {'done': False}
        try:
            sm.time = clock5

            def inject_bound(fh):
                orig_fsync(fh)
                if not injected5['done']:
                    injected5['done'] = True
                    os.makedirs(req_dir5, exist_ok=True)
                    with open(req_path5, 'w', encoding='utf-8') as out:
                        json.dump(bound, out)
                    clock5.advance(1.0)

            sm._fsync_file = inject_bound
            with self.assertRaises(sm.SessionError) as cm5:
                sm.reserve_restart_request(
                    rdir5, rid5, 'res-bound', 'att-C', previous_attempt='att-A',
                    deadline=clock5.monotonic() + 0.10)
        finally:
            sm._fsync_file = orig_fsync
            sm.time = orig_time
        self.assertTrue(injected5['done'])
        self.assertEqual(cm5.exception.code, 2)
        self.assertNotIsInstance(cm5.exception, sm.AdmissionExpired)
        self.assertEqual(sm.read_json(req_path5)['target_attempt'], 'att-B')
        self.assertFalse(os.path.exists(ack_path5))
        self.assertEqual(sorted(os.listdir(req_dir5)), ['res-bound.json'])
        self.assertEqual([n for n in os.listdir(ack_dir5) if n.endswith('.tmp')], [])

    def _run_cli_publication(self, case_name, command, state, budget, request_id,
                             replace_mode):
        real_time = time
        runs, rid, rdir = self._clock_run(case_name, state=state, attempt='att-A')
        req_dir = os.path.join(rdir, 'control', 'requests')
        ack_dir = os.path.join(rdir, 'control', 'acks')
        req_path = os.path.join(req_dir, request_id + '.json')
        ack_path = os.path.join(ack_dir, request_id + '.json')
        sentinel_name = 'foreign.%s.tmp' % case_name
        sentinel_path = os.path.join(req_dir, sentinel_name)
        with open(sentinel_path, 'wb') as fh:
            fh.write(b'foreign-temp-keep')
        status_path = os.path.join(rdir, 'status.json')
        with open(status_path, 'rb') as fh:
            status_before = fh.read()

        clock = _AdvancingClock(real_time)
        attempts = []
        launches = []
        target = os.path.normcase(os.path.abspath(req_path))
        orig_replace = os.replace
        orig_sm_time = sm.time
        orig_cli_time = cli.time
        orig_spawn = sm.spawn_trainer

        def guarded_replace(src, dst):
            if os.path.normcase(os.path.abspath(dst)) != target:
                return orig_replace(src, dst)
            attempts.append(clock.monotonic())
            if replace_mode == 'succeed_on_final':
                if len(attempts) < 50:
                    raise PermissionError(13, 'transient sharing violation')
                result = orig_replace(src, dst)
                clock.advance(float(budget) + 1.0)
                return result
            if replace_mode == 'non_transient':
                raise OSError('non-transient write failure')
            raise PermissionError(13, 'transient sharing violation')

        def fake_spawn(run, attempt_id, resume=False, extra_env=None):
            launches.append((attempt_id, bool(resume)))
            raise AssertionError('spawn_trainer must not be called during admission tests')

        argv = [command, rid, '--runs-root', runs, '--request-id', request_id,
                '--timeout', str(budget)]
        captured = io.StringIO()
        try:
            sm.time = clock
            cli.time = clock
            sm.os.replace = guarded_replace
            sm.spawn_trainer = fake_spawn
            with contextlib.redirect_stdout(captured):
                code = cli.main(argv)
        finally:
            sm.spawn_trainer = orig_spawn
            sm.os.replace = orig_replace
            cli.time = orig_cli_time
            sm.time = orig_sm_time
        with open(status_path, 'rb') as fh:
            status_after = fh.read()
        with open(sentinel_path, 'rb') as fh:
            sentinel_bytes = fh.read()
        return {
            'runs': runs, 'rid': rid, 'rdir': rdir, 'req_dir': req_dir,
            'ack_dir': ack_dir, 'req_path': req_path, 'ack_path': ack_path,
            'sentinel_name': sentinel_name, 'sentinel_bytes': sentinel_bytes,
            'status_before': status_before, 'status_after': status_after,
            'code': code, 'output': captured.getvalue(), 'clock': clock,
            'attempts': attempts, 'sleeps': list(clock.sleeps), 'launches': launches,
            'budget': float(budget), 'request_id': request_id, 'command': command,
        }

    def _assert_failed_publication_clean(self, case):
        self.assertEqual(case['launches'], [])
        self.assertFalse(os.path.exists(case['req_path']))
        self.assertIsNone(sm.read_request(case['rdir'], case['request_id']))
        self.assertIsNone(sm.read_ack(case['rdir'], case['request_id']))
        self.assertFalse(os.path.exists(case['ack_path']))
        self.assertEqual(sorted(os.listdir(case['req_dir'])), [case['sentinel_name']])
        self.assertEqual(case['sentinel_bytes'], b'foreign-temp-keep')
        self.assertEqual(sorted(os.listdir(case['ack_dir'])), [])
        self.assertEqual(case['status_after'], case['status_before'])

    def _assert_expired_payload(self, case, expected_attempt=None):
        payload = json.loads(case['output'])
        self.assertEqual(payload['run_id'], case['rid'])
        self.assertEqual(payload['command'], case['command'])
        self.assertEqual(payload['request_id'], case['request_id'])
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        if expected_attempt is not None:
            self.assertEqual(payload['target_attempt'], expected_attempt)
        self.assertEqual(payload['target_attempt'], payload['attempt_id'])
        self.assertTrue(payload['target_attempt'])
        return payload

    def test_pause_expiry_after_last_replace_retry(self):
        budgets = (
            ('pause-b010', 0.10, 6, 14, 0.10),
            ('pause-b222', 2.22, 49, 14, 2.22),
            ('pause-b225', 2.25, 50, 14, 2.25),
            ('pause-b230', 2.30, 50, 1, 2.275),
        )
        for case_name, budget, expected_attempts, expected_exit, expected_elapsed in budgets:
            with self.subTest(command='pause', budget=budget):
                case = self._run_cli_publication(
                    case_name, 'pause', 'running', budget, case_name, 'transient')
                self.assertEqual(len(case['attempts']), expected_attempts)
                self.assertEqual(len(case['sleeps']), expected_attempts)
                self.assertEqual(case['code'], expected_exit)
                self._assert_failed_publication_clean(case)
                if expected_exit == 14:
                    self._assert_expired_payload(case, expected_attempt='att-A')
                else:
                    self.assertIn('ERROR: PermissionError', case['output'])
                    self.assertIn('transient sharing violation', case['output'])
                    self.assertAlmostEqual(budget - case['clock'].monotonic(), 0.025,
                                           places=9)
                self.assertAlmostEqual(case['clock'].monotonic(), expected_elapsed, places=9)
                self.assertAlmostEqual(sum(case['sleeps']), expected_elapsed, places=9)

        with self.subTest(command='pause', replace='non_transient'):
            case = self._run_cli_publication(
                'pause-nontrans', 'pause', 'running', 2.25, 'pause-nontrans',
                'non_transient')
            self.assertEqual(len(case['attempts']), 1)
            self.assertEqual(case['sleeps'], [])
            self.assertEqual(case['code'], 1)
            self.assertIn('ERROR: OSError', case['output'])
            self.assertIn('non-transient write failure', case['output'])
            self._assert_failed_publication_clean(case)

        with self.subTest(command='pause', replace='success_on_final'):
            case = self._run_cli_publication(
                'pause-success', 'pause', 'running', 2.25, 'pause-success',
                'succeed_on_final')
            self.assertEqual(len(case['attempts']), 50)
            self.assertGreater(case['clock'].monotonic(), 2.25)
            self.assertEqual(case['code'], 13)
            self.assertEqual(case['launches'], [])
            req = sm.read_request(case['rdir'], 'pause-success')
            self.assertEqual(req['request_id'], 'pause-success')
            self.assertEqual(req['command'], 'pause')
            self.assertEqual(req['run_id'], case['rid'])
            self.assertEqual(req['target_attempt'], 'att-A')
            self.assertIsNone(sm.read_ack(case['rdir'], 'pause-success'))
            self.assertFalse(os.path.exists(case['ack_path']))
            payload = json.loads(case['output'])
            self.assertEqual(payload['status'], 'unresolved')
            self.assertTrue(payload['unresolved'])
            self.assertEqual(payload['run_id'], case['rid'])
            self.assertEqual(payload['request_id'], 'pause-success')
            self.assertEqual(payload['command'], 'pause')
            self.assertIn('retrieve', payload)
            self.assertIn('training_session.py result %s pause-success' % case['rid'],
                          payload['retrieve'])
            self.assertIn('--runs-root', payload['retrieve'])
            self.assertEqual(sorted(os.listdir(case['req_dir'])),
                             sorted([case['sentinel_name'], 'pause-success.json']))
            self.assertEqual(case['sentinel_bytes'], b'foreign-temp-keep')
            self.assertEqual(sorted(os.listdir(case['ack_dir'])), [])
            self.assertEqual(case['status_after'], case['status_before'])

    def test_restart_expiry_after_last_replace_retry(self):
        budgets = (
            ('restart-b010', 0.10, 6, 14, 0.10),
            ('restart-b222', 2.22, 49, 14, 2.22),
            ('restart-b225', 2.25, 50, 14, 2.25),
            ('restart-b230', 2.30, 50, 1, 2.275),
        )
        for case_name, budget, expected_attempts, expected_exit, expected_elapsed in budgets:
            with self.subTest(command='resume', budget=budget):
                case = self._run_cli_publication(
                    case_name, 'resume', 'stopped', budget, case_name, 'transient')
                self.assertEqual(len(case['attempts']), expected_attempts)
                self.assertEqual(len(case['sleeps']), expected_attempts)
                self.assertEqual(case['code'], expected_exit)
                self._assert_failed_publication_clean(case)
                if expected_exit == 14:
                    payload = self._assert_expired_payload(case)
                    self.assertNotEqual(payload['target_attempt'], 'att-A')
                else:
                    self.assertIn('ERROR: PermissionError', case['output'])
                    self.assertIn('transient sharing violation', case['output'])
                    self.assertAlmostEqual(budget - case['clock'].monotonic(), 0.025,
                                           places=9)
                self.assertAlmostEqual(case['clock'].monotonic(), expected_elapsed, places=9)
                self.assertAlmostEqual(sum(case['sleeps']), expected_elapsed, places=9)

        with self.subTest(command='resume', replace='non_transient'):
            case = self._run_cli_publication(
                'restart-nontrans', 'resume', 'stopped', 2.25, 'restart-nontrans',
                'non_transient')
            self.assertEqual(len(case['attempts']), 1)
            self.assertEqual(case['sleeps'], [])
            self.assertEqual(case['code'], 1)
            self.assertIn('ERROR: OSError', case['output'])
            self.assertIn('non-transient write failure', case['output'])
            self._assert_failed_publication_clean(case)

    def test_paused_save_resume_stop_before_one_poll_stop_wins_all_orderings(self):
        for idx, order in enumerate(itertools.permutations(('save', 'resume', 'stop'))):
            runs = os.path.join(self.tmp, 'perm%d' % idx)
            rid, rdir, _ = sm.create_run(runs, {'stage': 'pretrain'}, run_id='perm')
            s = sm.ManagedSession(rdir, rid, 'att-P', 'pretrain')
            s.begin_training(2, 4, 0, 0, processed_total=0)
            s.state = 'paused'
            s.status['state'] = 'paused'
            s.status['paused_at'] = sm.utc_now_iso()
            s._paused_at = time.monotonic()
            s.mark_verified_save(0, 2, 'gid-P')
            ids = {}
            for pos, cmd in enumerate(order):
                ids[cmd] = 'r%d-%s' % (pos, cmd)
                sm.create_request(rdir, rid, cmd, 'att-P', request_id=ids[cmd])
            calls = []
            with self.assertRaises(sm.StopTraining) as cm:
                s._wait_while_paused(0, 2, verify_fn=lambda: calls.append(1) or True)
            self.assertEqual(cm.exception.reason, 'stop while paused', order)
            self.assertEqual(calls, [1], order)
            save_ack = sm.read_ack(rdir, ids['save'])
            resume_ack = sm.read_ack(rdir, ids['resume'])
            stop_ack = sm.read_ack(rdir, ids['stop'])
            self.assertEqual(save_ack['status'], 'applied', (order, save_ack))
            self.assertEqual(save_ack['save'], {'epoch': 0, 'batch': 2, 'reused': True})
            self.assertEqual(resume_ack['status'], 'rejected', (order, resume_ack))
            self.assertIn('stop takes precedence over resume', resume_ack['reason'])
            self.assertEqual(stop_ack['status'], 'accepted', (order, stop_ack))
            s.finish_stopped()
            stop_ack = sm.read_ack(rdir, ids['stop'])
            self.assertEqual(stop_ack['status'], 'applied', (order, stop_ack))
            self.assertEqual(stop_ack.get('while'), 'paused')
            st = sm.read_json(os.path.join(rdir, 'status.json'))
            self.assertEqual(st['state'], 'stopped')
            self.assertEqual(st['pending_requests'], [])
            self.assertEqual(st['pending_request'], None)
            self.assertEqual(st['last_verified_save']['gid'], 'gid-P')
            self.assertEqual(st['last_save']['attempt_id'], 'att-P')
            self.assertEqual(st['last_save']['request_ids'], [ids['save']])
            self.assertEqual(st['last_save']['gid'], 'gid-P')
            tr = st['last_transition']
            self.assertEqual(tr['command'], 'stop')
            self.assertEqual(tr['attempt_id'], 'att-P')
            self.assertEqual(tr['while'], 'paused')
            self.assertEqual(tr['gid'], 'gid-P')
            self.assertIn(ids['save'], tr['save_request_ids'])
            self.assertIn(ids['resume'], tr['rejected_request_ids'])
            for cmd in ('save', 'resume', 'stop'):
                self.assertIn(sm.read_ack(rdir, ids[cmd])['status'],
                              sm.TERMINAL_ACK_STATUSES)

    def test_request_arriving_at_shutdown_is_settled_not_left_pending(self):
        # Completion shutdown settles a never-polled request explicitly.
        s = self.new_session()
        self.put('save', 'late-complete')
        s.finish_completed({'weight_path': 'w', 'published': True})
        ack = self.ack('late-complete')
        self.assertEqual(ack['status'], 'rejected')
        self.assertIn('plan completed', ack['reason'])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['pending_requests'], [])
        with self.assertRaises(sm.SessionError) as cm:
            self.put('save', 'after-complete')
        self.assertEqual(cm.exception.code, 2)

        # Stopped shutdown settles unread requests.
        r2, d2, _ = sm.create_run(os.path.join(self.tmp, 'sd-stop'), {'stage': 'pretrain'}, run_id='sd2')
        s2 = sm.ManagedSession(d2, r2, 'att-S', 'pretrain')
        s2.begin_training(2, 4, 0, 0, processed_total=0)
        sm.create_request(d2, r2, 'pause', 'att-S', request_id='late-stop')
        s2.finish_stopped()
        ack2 = sm.read_ack(d2, 'late-stop')
        self.assertEqual(ack2['status'], 'rejected')
        self.assertIn('run stopped', ack2['reason'])
        st2 = sm.read_json(os.path.join(d2, 'status.json'))
        self.assertEqual(st2['state'], 'stopped')
        self.assertEqual(st2['pending_requests'], [])

        # Failure shutdown (record_failure and fail_save) settles unread requests as error.
        r3, d3, _ = sm.create_run(os.path.join(self.tmp, 'sd-fail'), {'stage': 'pretrain'}, run_id='sd3')
        s3 = sm.ManagedSession(d3, r3, 'att-F', 'pretrain')
        s3.begin_training(2, 4, 0, 0, processed_total=0)
        sm.create_request(d3, r3, 'save', 'att-F', request_id='late-fail')
        s3.record_failure(RuntimeError('boom'))
        ack3 = sm.read_ack(d3, 'late-fail')
        self.assertEqual(ack3['status'], 'error')
        self.assertIn('boom', ack3['reason'])
        st3 = sm.read_json(os.path.join(d3, 'status.json'))
        self.assertEqual(st3['state'], 'failed')
        self.assertEqual(st3['pending_requests'], [])

        r4, d4, _ = sm.create_run(os.path.join(self.tmp, 'sd-savefail'), {'stage': 'pretrain'}, run_id='sd4')
        s4 = sm.ManagedSession(d4, r4, 'att-G', 'pretrain')
        s4.begin_training(2, 4, 0, 0, processed_total=0)
        sm.create_request(d4, r4, 'save', 'att-G', request_id='late-savefail')
        s4.fail_save(RuntimeError('disk fail'))
        ack4 = sm.read_ack(d4, 'late-savefail')
        self.assertEqual(ack4['status'], 'error')
        self.assertIn('disk fail', ack4['reason'])
        st4 = sm.read_json(os.path.join(d4, 'status.json'))
        self.assertEqual(st4['state'], 'failed')
        self.assertEqual(st4['pending_requests'], [])

    def test_dead_attempt_requests_rejected_never_replayed_by_new_writer(self):
        s_old = self.new_session(attempt='att-old')
        self.assertEqual(s_old.state, 'running')
        self.put('save', 'old-accepted', attempt='att-old')
        s_old.poll_requests()
        self.assertEqual(self.ack('old-accepted')['status'], 'accepted')
        self.put('stop', 'old-unread', attempt='att-old')
        self.assertIsNone(self.ack('old-unread'))
        # Old attempt is dead; a fresh attempt takes ownership of the run.
        s_new = sm.ManagedSession(self.rdir, self.rid, 'att-new', 'pretrain')
        s_new.begin_training(2, 4, 0, 0, processed_total=0)
        s_new.poll_requests()
        for rid in ('old-accepted', 'old-unread'):
            ack = self.ack(rid)
            self.assertEqual(ack['status'], 'rejected', (rid, ack))
            self.assertIn('stale', ack['reason'])
        self.assertEqual(s_new._pending, {})
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['attempt_id'], 'att-new')
        self.assertEqual(st['pending_requests'], [])
        with self.assertRaises(sm.SessionError) as cm:
            sm.create_request(self.rdir, self.rid, 'save', 'att-new', request_id='old-unread')
        self.assertEqual(cm.exception.code, 2)
        self.put('save', 'new-save', attempt='att-new')
        s_new.poll_requests()
        self.assertEqual(self.ack('new-save')['status'], 'accepted')
        self.assertEqual([r['request_id'] for r in s_new._pending.values()], ['new-save'])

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
