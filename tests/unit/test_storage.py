"""Unit tests for shared standard-library storage primitives."""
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

import wameed.storage.locks as storage_locks  # noqa: E402
from trainer import session_manager as sm  # noqa: E402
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


if __name__ == '__main__':
    unittest.main(verbosity=2)
