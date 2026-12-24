"""Restart reservation identity and publication tests."""
import json
import os
import time

import trainer.session_manager as sm  # noqa: E402
from tests.unit._session_control_base import _NoSleepClock  # noqa: E402


class _RestartMixin:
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
