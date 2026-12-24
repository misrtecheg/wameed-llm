"""Admission and restart-reservation deadline tests."""
import os
import threading
import time

import trainer.session_manager as sm  # noqa: E402
from tests.unit._session_control_base import _ControlledTime  # noqa: E402


class _DeadlinesMixin:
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
