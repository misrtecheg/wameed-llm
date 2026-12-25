"""Unit tests for shared standard-library storage primitives."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wameed.storage.atomic as storage_atomic  # noqa: E402
import wameed.storage.integrity as storage_integrity  # noqa: E402
import wameed.storage.locks as storage_locks  # noqa: E402
from trainer import session_manager as sm  # noqa: E402
from wameed.storage.atomic import (  # noqa: E402
    backoff_delay, flush_and_fsync, replace_with_retry,
)
from wameed.storage.locks import (  # noqa: E402
    HELD_TOKEN_LOCKS, HELD_TOKEN_PIDS, OwnershipGuard, RunLock,
    acquire_checkpoint_lock, lock_is_stale, release_checkpoint_lock,
)


class OwnershipGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_storage_unit_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.guard_path = os.path.join(self.tmp, 'target.wlock.guard')

    def test_guard_serializes_threads_and_stays_stable_after_release(self):
        holder = OwnershipGuard(self.guard_path)
        contender = OwnershipGuard(self.guard_path)
        entered = threading.Event()
        release = threading.Event()
        errors = []

        def hold():
            try:
                self.assertTrue(holder.acquire(deadline=time.monotonic() + 2.0))
                entered.set()
                if not release.wait(10.0):
                    errors.append('holder was not released')
            except BaseException as exc:
                errors.append('%s: %s' % (type(exc).__name__, exc))
            finally:
                holder.release()

        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(10.0), 'holder never acquired the guard')
        self.assertTrue(os.path.exists(self.guard_path), 'guard file must be created')
        started = time.monotonic()
        self.assertFalse(contender.acquire(deadline=time.monotonic() + 0.20))
        self.assertLess(time.monotonic() - started, 2.0,
                        'bounded guard wait exceeded its budget')
        self.assertFalse(contender.acquire(deadline=time.monotonic(), immediate=True),
                         'expired immediate attempt must not acquire a held guard')
        release.set()
        thread.join(timeout=10.0)
        self.assertEqual(errors, [])
        self.assertTrue(os.path.exists(self.guard_path),
                        'stable guard file must not be unlinked while contenders may use it')
        self.assertTrue(contender.acquire(deadline=time.monotonic() + 2.0))
        contender.release()
        self.assertTrue(contender.acquire(deadline=time.monotonic(), immediate=True),
                        'zero-budget immediate attempt must acquire a free guard')
        contender.release()

    def test_guard_normalizes_path_case_for_thread_exclusion(self):
        if os.name != 'nt':
            self.skipTest('Windows path case normalization is Windows-specific')
        holder = OwnershipGuard(self.guard_path)
        contender = OwnershipGuard(self.guard_path.upper())
        self.assertTrue(holder.acquire(deadline=time.monotonic() + 2.0))
        try:
            self.assertFalse(contender.acquire(deadline=time.monotonic() + 0.15))
            self.assertFalse(contender.acquire(deadline=time.monotonic(), immediate=True))
        finally:
            holder.release()
        self.assertTrue(contender.acquire(deadline=time.monotonic() + 2.0))
        contender.release()


class ControlLockUnwindTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_control_unwind_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self._saved_acquire = sm.RunLock.acquire

    def tearDown(self):
        sm.RunLock.acquire = self._saved_acquire

    def _recovery_after_failed_entry(self, run_dir, obstruct, cleanup,
                                    expect_type, expect_text, patch=None):
        obstruct(run_dir)
        entered = threading.Event()
        release_a = threading.Event()
        result = {}
        if patch is not None:
            sm.RunLock.acquire = patch
        ta = None
        try:
            def worker_a():
                try:
                    with sm._ControlLock(run_dir):
                        pass
                except BaseException as exc:
                    result['exc_type'] = type(exc)
                    result['exc_text'] = str(exc)
                result['depths'] = dict(getattr(sm._CONTROL_LOCAL, 'depths', {}) or {})
                entered.set()
                release_a.wait(10.0)

            ta = threading.Thread(target=worker_a, daemon=True)
            ta.start()
            self.assertTrue(entered.wait(10.0), 'first thread did not finish its failed entry')
            cleanup(run_dir)
            if patch is not None:
                sm.RunLock.acquire = self._saved_acquire
            self.assertTrue(
                result.get('exc_type') is not None
                and issubclass(result['exc_type'], expect_type),
                result.get('exc_type'))
            self.assertIn(expect_text, result.get('exc_text', ''))
            self.assertNotIn(os.path.abspath(run_dir), result.get('depths', {}))

            second = {}

            def worker_b():
                try:
                    with sm._ControlLock(run_dir, deadline=time.monotonic() + 2.0):
                        second['entered'] = True
                except BaseException as exc:
                    second['error'] = '%s: %s' % (type(exc).__name__, exc)

            tb = threading.Thread(target=worker_b, daemon=True)
            tb.start()
            tb.join(timeout=10.0)
            self.assertFalse(tb.is_alive(), 'second thread hung after failed entry')
            self.assertTrue(second.get('entered'), second)
            self.assertNotIn('error', second, second)
        finally:
            sm.RunLock.acquire = self._saved_acquire
            release_a.set()
            if ta is not None:
                ta.join(timeout=10.0)
        lock_file = os.path.join(run_dir, 'control', 'control.lock')
        self.assertTrue(sm.lock_probe(lock_file), 'OS control lock leaked after recovery')
        with sm._ControlLock(run_dir, deadline=time.monotonic() + 2.0):
            pass
        self.assertTrue(sm.lock_probe(lock_file))

    def test_failed_entry_unwinds_thread_lock_for_obstruction_paths(self):
        def setup_lock_dir(run_dir):
            os.makedirs(os.path.join(run_dir, 'control', 'control.lock'))

        def cleanup_lock_dir(run_dir):
            os.rmdir(os.path.join(run_dir, 'control', 'control.lock'))

        def setup_control_file(run_dir):
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, 'control'), 'w', encoding='utf-8') as fh:
                fh.write('obstruction')

        def cleanup_control_file(run_dir):
            os.remove(os.path.join(run_dir, 'control'))

        def setup_plain(run_dir):
            os.makedirs(run_dir, exist_ok=True)

        def cleanup_none(run_dir):
            return None

        def sentinel_acquire(self):
            raise RuntimeError('P55_ACQUIRE_SENTINEL')

        self._recovery_after_failed_entry(
            os.path.join(self.tmp, 'lock_dir'), setup_lock_dir, cleanup_lock_dir,
            OSError, 'control.lock')
        self._recovery_after_failed_entry(
            os.path.join(self.tmp, 'control_file'), setup_control_file, cleanup_control_file,
            FileExistsError, 'control')
        self._recovery_after_failed_entry(
            os.path.join(self.tmp, 'acquire_raises'), setup_plain, cleanup_none,
            RuntimeError, 'P55_ACQUIRE_SENTINEL', patch=sentinel_acquire)

    def test_acquire_returning_false_until_deadline_unwinds_thread_lock(self):
        run_dir = os.path.join(self.tmp, 'acquire_timeout')
        os.makedirs(run_dir)
        sm.RunLock.acquire = lambda self: False
        try:
            with self.assertRaises(sm._ControlLockDeadline):
                with sm._ControlLock(run_dir, deadline=time.monotonic() + 0.05):
                    pass
        finally:
            sm.RunLock.acquire = self._saved_acquire
        with sm._ControlLock(run_dir, deadline=time.monotonic() + 2.0) as lock:
            self.assertTrue(lock.acquired_os)
        lock_file = os.path.join(run_dir, 'control', 'control.lock')
        self.assertTrue(sm.lock_probe(lock_file))

    def test_nested_same_thread_entry_and_release(self):
        run_dir = os.path.join(self.tmp, 'nested')
        os.makedirs(run_dir)
        lock_file = os.path.join(run_dir, 'control', 'control.lock')
        with sm._ControlLock(run_dir, deadline=time.monotonic() + 2.0):
            self.assertFalse(sm.lock_probe(lock_file))
            with sm._ControlLock(run_dir, deadline=time.monotonic() + 2.0):
                self.assertFalse(sm.lock_probe(lock_file))
            self.assertFalse(sm.lock_probe(lock_file))
        self.assertTrue(sm.lock_probe(lock_file))
        observed = []

        def other_thread():
            with sm._ControlLock(run_dir, deadline=time.monotonic() + 2.0):
                observed.append(sm.lock_probe(lock_file))

        thread = threading.Thread(target=other_thread, daemon=True)
        thread.start()
        thread.join(timeout=10.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(observed, [False])
        self.assertTrue(sm.lock_probe(lock_file))


class SharedLockPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_storage_shared_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_runlock_is_shared_and_probe_releases_successful_probe(self):
        self.assertIs(sm.RunLock, RunLock)
        path = os.path.join(self.tmp, 'writer.lock')
        self.assertTrue(sm.lock_probe(path))
        lock = RunLock(path)
        self.assertTrue(lock.acquire())
        try:
            self.assertFalse(sm.lock_probe(path))
        finally:
            lock.release()
        self.assertTrue(sm.lock_probe(path))
        self.assertTrue(sm.lock_probe(path))

    def test_checkpoint_token_roundtrip_registry_and_fork_guard(self):
        lp = os.path.join(self.tmp, 'target.pth.wlock')
        token = acquire_checkpoint_lock(lp, 2.0, lambda p: lock_is_stale(p))
        self.assertIsNotNone(token)
        try:
            with open(lp, 'rb') as fh:
                owner = json.loads(fh.read().decode('utf-8'))
            self.assertEqual(owner['pid'], os.getpid())
            self.assertEqual(owner['token'], token)
            self.assertIs(HELD_TOKEN_LOCKS.get(lp), token)
            self.assertEqual(HELD_TOKEN_PIDS.get(lp), os.getpid())
            self.assertIsNone(acquire_checkpoint_lock(lp, 0.0, lambda p: lock_is_stale(p)))
            self.assertFalse(release_checkpoint_lock(lp, token='wrong-token'))
            self.assertTrue(os.path.exists(lp))
            child_pid = os.getpid() + 100000
            with mock.patch.object(storage_locks.os, 'getpid', return_value=child_pid):
                self.assertFalse(release_checkpoint_lock(lp))
                self.assertFalse(release_checkpoint_lock(lp, token=token))
            self.assertTrue(os.path.exists(lp))
            self.assertIs(HELD_TOKEN_LOCKS.get(lp), token)
            self.assertEqual(HELD_TOKEN_PIDS.get(lp), os.getpid())
        finally:
            self.assertTrue(release_checkpoint_lock(lp))
        self.assertFalse(os.path.exists(lp))
        self.assertNotIn(lp, HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, HELD_TOKEN_PIDS)
        reacquired = acquire_checkpoint_lock(lp, 0.0, lambda p: lock_is_stale(p))
        self.assertIsNotNone(reacquired)
        self.assertTrue(release_checkpoint_lock(lp, token=reacquired))


class _RecordingClock:
    def __init__(self, start=0.0):
        self.now = float(start)
        self.sleeps = []

    def monotonic(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        seconds = float(seconds)
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds):
        self.now += float(seconds)


class _SharingError(OSError):
    def __init__(self, winerror):
        super().__init__('simulated sharing violation')
        self.winerror = winerror


class SharedAtomicMechanicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_atomic_unit_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_flush_and_fsync_strict_vs_best_effort(self):
        events = []

        class FakeFH:
            def flush(self):
                events.append('flush')

            def fileno(self):
                events.append('fileno')
                return 7

        fh = FakeFH()
        with mock.patch.object(storage_atomic.os, 'fsync',
                               side_effect=OSError('fsync-boom')):
            flush_and_fsync(fh)
            flush_and_fsync(fh, strict=False)
            sm._fsync_file(fh)
            with self.assertRaises(OSError):
                flush_and_fsync(fh, strict=True)
        self.assertEqual(events, ['flush', 'fileno'] * 4)
        seeded = []

        def recording_fsync(fd):
            seeded.append(fd)
            return None

        with mock.patch.object(storage_atomic.os, 'fsync', recording_fsync):
            flush_and_fsync(fh)
            flush_and_fsync(fh, strict=True)
        self.assertEqual(seeded, [7, 7])

    def test_storage_replace_retry_and_backoff_mechanics(self):
        clock = _RecordingClock()
        self.assertAlmostEqual(backoff_delay(0), 0.005)
        self.assertAlmostEqual(backoff_delay(9), 0.05)
        self.assertAlmostEqual(backoff_delay(50), 0.05)
        self.assertAlmostEqual(backoff_delay(2, clock=clock), 0.015)
        self.assertAlmostEqual(backoff_delay(2, deadline=clock.monotonic() + 0.01,
                                             clock=clock), 0.01)
        self.assertIsNone(backoff_delay(2, deadline=clock.monotonic(),
                                        clock=clock))

        class Deadline(RuntimeError):
            pass

        calls = []
        last = _SharingError(5)

        def always_transient(src, dst):
            calls.append((src, dst))
            raise last

        clock = _RecordingClock()
        with self.assertRaises(_SharingError) as cm:
            replace_with_retry('t.tmp', 't', attempts=3, transient=lambda exc: True,
                               clock=clock, replace=always_transient)
        self.assertIs(cm.exception, last)
        self.assertEqual(len(calls), 3)
        self.assertEqual(clock.sleeps, [0.005, 0.01, 0.015])

        calls = []
        clock = _RecordingClock()
        with self.assertRaises(_SharingError) as cm:
            replace_with_retry('t.tmp', 't', attempts=5, transient=lambda exc: False,
                               clock=clock, replace=always_transient)
        self.assertIs(cm.exception, last)
        self.assertEqual(len(calls), 1)
        self.assertEqual(clock.sleeps, [])

        calls = []
        clock = _RecordingClock()

        def never_called(src, dst):
            calls.append((src, dst))
            raise AssertionError('replace must not run on an expired budget')

        with self.assertRaises(Deadline):
            replace_with_retry('t.tmp', 't', attempts=5, transient=lambda exc: True,
                               clock=clock, deadline=clock.monotonic(),
                               deadline_error=Deadline, replace=never_called)
        self.assertEqual(calls, [])
        self.assertEqual(clock.sleeps, [])

        clock = _RecordingClock()
        replaced = []

        def crossing_success(src, dst):
            replaced.append((src, dst))
            clock.advance(10.0)

        result = replace_with_retry(
            't.tmp', 't', attempts=5, transient=lambda exc: True, clock=clock,
            deadline=clock.monotonic() + 0.5, deadline_error=Deadline,
            replace=crossing_success)
        self.assertIsNone(result)
        self.assertEqual(replaced, [('t.tmp', 't')])
        self.assertEqual(clock.sleeps, [])

    def test_session_publication_keeps_its_policy_and_seams(self):
        # Session retries PermissionError/winerror 5/32 (no os.name gate) but not 33.
        clock = _RecordingClock()
        calls = []
        target = os.path.join(self.tmp, 'target.json')

        def winerror33_replace(src, dst):
            calls.append(dst)
            raise _SharingError(33)

        with mock.patch.object(sm, 'time', clock), \
                mock.patch.object(sm.os, 'replace', winerror33_replace):
            with self.assertRaises(_SharingError):
                sm.atomic_replace(target + '.tmp', target)
        self.assertEqual(len(calls), 1)
        self.assertEqual(clock.sleeps, [])

        # Transient retry uses sm.time.sleep and proves replace/clock seams.
        clock = _RecordingClock()
        real_replace = os.replace
        transient_calls = []

        def late_success_replace(src, dst):
            transient_calls.append(dst)
            if len(transient_calls) <= 2:
                raise PermissionError(13, 'sharing violation')
            return real_replace(src, dst)

        path = os.path.join(self.tmp, 'pub.json')
        tmp_path = path + '.tmp'
        with open(tmp_path, 'wb') as fh:
            fh.write(b'{}')
        with mock.patch.object(sm, 'time', clock), \
                mock.patch.object(sm.os, 'replace', late_success_replace):
            self.assertIsNone(sm.atomic_replace(tmp_path, path))
        self.assertEqual(len(transient_calls), 3)
        self.assertEqual(clock.sleeps, [0.005, 0.01])
        self.assertTrue(os.path.isfile(path))
        self.assertFalse(os.path.exists(tmp_path))

        # Deadline pre-check and expired-budget check map to _PublicationDeadline.
        clock = _RecordingClock()
        with mock.patch.object(sm, 'time', clock):
            with self.assertRaises(sm._PublicationDeadline):
                sm.atomic_replace(tmp_path, path, deadline=clock.monotonic() - 1.0)
        clock = _RecordingClock()

        def exhausted_replace(src, dst):
            raise PermissionError(13, 'sharing violation')

        with mock.patch.object(sm, 'time', clock), \
                mock.patch.object(sm.os, 'replace', exhausted_replace):
            with self.assertRaises(sm._PublicationDeadline):
                sm.atomic_replace(tmp_path, path, deadline=clock.monotonic() + 0.001)
        self.assertLessEqual(clock.monotonic(), 0.001 + 1e-9)
        self.assertEqual(len(clock.sleeps), 1)

        # Exact JSON bytes, unique same-directory temp, cleanup, and fsync seam.
        payload = {'z': [2, 1], 'a': 'مرحبا\nعالم', 'nested': {'b': True, 'A': None}}
        expected = json.dumps(payload, ensure_ascii=False, indent=2,
                              sort_keys=True).encode('utf-8')
        json_path = os.path.join(self.tmp, 'deep', 'state.json')
        seen = []
        with mock.patch.object(sm.os, 'replace',
                               lambda src, dst: (seen.append(src), real_replace(src, dst))[1]):
            self.assertEqual(sm.atomic_write_json(json_path, payload), json_path)
        self.assertEqual(len(seen), 1)
        self.assertEqual(os.path.dirname(os.path.abspath(seen[0])),
                         os.path.dirname(os.path.abspath(json_path)))
        self.assertRegex(os.path.basename(seen[0]),
                         r'^state\.json\.\d+\.[0-9a-f]{8}\.tmp$')
        with open(json_path, 'rb') as fh:
            self.assertEqual(fh.read(), expected)
        self.assertEqual([n for n in os.listdir(os.path.dirname(json_path))
                          if n.endswith('.tmp')], [])

        # Patched sm._fsync_file advances the clock; only own temp is removed.
        rdir = os.path.join(self.tmp, 'expire')
        os.makedirs(rdir)
        existing = os.path.join(rdir, 'existing.json')
        with open(existing, 'wb') as fh:
            fh.write(b'{"keep": true}')
        foreign = os.path.join(rdir, 'foreign.json.1.deadbeef.tmp')
        with open(foreign, 'wb') as fh:
            fh.write(b'foreign')
        clock = _RecordingClock()
        original_fsync_file = sm._fsync_file
        fsync_calls = []

        def slow_fsync(fh):
            fsync_calls.append(getattr(fh, 'name', None))
            original_fsync_file(fh)
            clock.advance(1.0)

        with mock.patch.object(sm, 'time', clock), \
                mock.patch.object(sm, '_fsync_file', slow_fsync):
            with self.assertRaises(sm._PublicationDeadline):
                sm._atomic_write_json_before_deadline(existing, {'new': 1},
                                                       clock.monotonic() + 0.10)
        self.assertEqual(len(fsync_calls), 1)
        self.assertEqual(sorted(os.listdir(rdir)),
                         sorted(['existing.json', 'foreign.json.1.deadbeef.tmp']))
        with open(existing, 'rb') as fh:
            self.assertEqual(fh.read(), b'{"keep": true}')

        # read_json retry/fallback keeps Windows-only transient rule and clock seam.
        # Both policies are exercised through the session module's isolated os reference
        # (simulated policy coverage, not a claim about the native host platform).
        valid = os.path.join(self.tmp, 'valid.json')
        with open(valid, 'w', encoding='utf-8') as fh:
            fh.write('{"ok": true, "msg": "مرحبا"}')
        invalid = os.path.join(self.tmp, 'invalid.json')
        with open(invalid, 'w', encoding='utf-8') as fh:
            fh.write('{not-json')
        missing = os.path.join(self.tmp, 'missing.json')
        real_open = open

        class _OsName:
            def __init__(self, name):
                self.name = name

        def run_policy(name):
            clock = _RecordingClock()
            opens = []

            def flaky_open(file, *args, **kwargs):
                if os.path.abspath(str(file)) == os.path.abspath(valid):
                    opens.append(str(file))
                    if len(opens) <= 2:
                        raise _SharingError(5)
                return real_open(file, *args, **kwargs)

            with mock.patch.object(sm, 'os', _OsName(name)), \
                    mock.patch.object(sm, 'time', clock), \
                    mock.patch('builtins.open', flaky_open):
                valid_result = sm.read_json(valid, {'fallback': True})
                invalid_result = sm.read_json(invalid, {'fallback': True})
                missing_result = sm.read_json(missing, {'fallback': True})
            return valid_result, invalid_result, missing_result, opens, clock

        result = run_policy('nt')
        self.assertEqual(result[0], {'ok': True, 'msg': 'مرحبا'})
        self.assertEqual(result[1], {'fallback': True})
        self.assertEqual(result[2], {'fallback': True})
        self.assertEqual(len(result[3]), 3)
        self.assertEqual(result[4].sleeps, [0.005, 0.01])

        result = run_policy('posix')
        self.assertEqual(result[0], {'fallback': True})
        self.assertEqual(result[1], {'fallback': True})
        self.assertEqual(result[2], {'fallback': True})
        self.assertEqual(len(result[3]), 1)
        self.assertEqual(result[4].sleeps, [])


class SharedIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_integrity_unit_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_streaming_sha256_and_legacy_signature(self):
        self.assertIs(sm.sha256_file, storage_integrity.sha256_file)
        cases = {
            'empty.bin': b'',
            'binary.bin': b'\x00\x01\x02binary\xff\xfe',
            'multi.bin': bytes(range(256)) * 7 + b'tail',
            'ملف عربي.txt': 'محتوى عربي\n'.encode('utf-8'),
        }
        for name, data in cases.items():
            path = os.path.join(self.tmp, name)
            with open(path, 'wb') as fh:
                fh.write(data)
            expected = hashlib.sha256(data).hexdigest()
            self.assertEqual(storage_integrity.sha256_file(path), expected, name)
            self.assertEqual(sm.sha256_file(path), expected, name)
            self.assertEqual(sm.sha256_file(path, 1), expected, name)
            self.assertEqual(sm.sha256_file(path, chunk=7), expected, name)

        missing = os.path.join(self.tmp, 'missing.bin')
        with self.assertRaises(FileNotFoundError):
            storage_integrity.sha256_file(missing)
        with self.assertRaises(FileNotFoundError):
            sm.sha256_file(missing, chunk=3)

    def test_file_and_directory_identity_schema_and_explicit_order(self):
        d = os.path.join(self.tmp, 'identity')
        os.makedirs(d)
        contents = {'a.txt': b'alpha', 'b.bin': b'\x00\xffbeta', 'c.txt': b'gamma'}
        for name, data in contents.items():
            with open(os.path.join(d, name), 'wb') as fh:
                fh.write(data)

        a_path = os.path.join(d, 'a.txt')
        self.assertEqual(sm.file_identity(a_path), {
            'path': os.path.abspath(a_path),
            'sha256': hashlib.sha256(contents['a.txt']).hexdigest(),
            'bytes': len(contents['a.txt']),
        })
        self.assertIsNone(sm.file_identity(os.path.join(d, 'missing.bin')))

        sorted_id = sm.directory_identity(d)
        self.assertEqual(sorted_id['path'], os.path.abspath(d))
        self.assertEqual([os.path.basename(f['path']) for f in sorted_id['files']],
                         ['a.txt', 'b.bin', 'c.txt'])
        for entry in sorted_id['files']:
            name = os.path.basename(entry['path'])
            self.assertEqual(set(entry), {'path', 'sha256', 'bytes'})
            self.assertEqual(entry['sha256'], hashlib.sha256(contents[name]).hexdigest())
            self.assertEqual(entry['bytes'], len(contents[name]))

        explicit = sm.directory_identity(
            d, names=['c.txt', 'missing.bin', 'b.bin', 'a.txt'])
        self.assertEqual([os.path.basename(f['path']) for f in explicit['files']],
                         ['c.txt', 'b.bin', 'a.txt'])
        blob = json.dumps([
            {'sha256': f['sha256'], 'bytes': f['bytes'],
             'name': os.path.basename(f['path'])} for f in explicit['files']
        ], sort_keys=True, ensure_ascii=False, separators=(',', ':'))
        self.assertEqual(explicit['sha256'],
                         hashlib.sha256(blob.encode('utf-8')).hexdigest())
        self.assertNotEqual(sorted_id['sha256'], explicit['sha256'])
        self.assertIsNone(sm.directory_identity(os.path.join(d, 'absent')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
