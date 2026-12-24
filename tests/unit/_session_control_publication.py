"""Request publication deadline, reconciliation and CLI expiry tests."""
import contextlib
import io
import json
import os
import time

import scripts.training_session as cli  # noqa: E402
import trainer.session_manager as sm  # noqa: E402
from tests.unit._session_control_base import _AdvancingClock, _NoSleepClock  # noqa: E402


class _PublicationMixin:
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
