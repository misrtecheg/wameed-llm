"""Unit tests for shared standard-library storage primitives."""
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wameed.storage.locks import OwnershipGuard  # noqa: E402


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


if __name__ == '__main__':
    unittest.main(verbosity=2)
