"""Admission, queue policy and startup-readiness tests."""
import os
import signal
import threading
import time

import trainer.session_manager as sm  # noqa: E402


class _ChannelMixin:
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
