"""Focused standard-library tests for P5.5-R1 checkpoint lock fixes."""
import json
import os
import queue
import shutil
import subprocess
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

PY = sys.executable


def _clean_env(**extra):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('WAMEED_') or key in (
                'PYTHONPATH', 'P1_ONLY', 'P4_ONLY', 'CORR_ONLY',
                'P1_FORCE_FAIL', 'P1_EVIDENCE', 'P1_PROOF_CHILD'):
            env.pop(key, None)
    env.update({'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1',
                'PYTHONDONTWRITEBYTECODE': '1', 'P55R1_ROOT': ROOT})
    env.update({key: str(value) for key, value in extra.items()})
    return env


class _Child:
    def __init__(self, script, env):
        self.proc = subprocess.Popen(
            [PY, '-B', script], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        self.q = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line.rstrip('\n'))
        finally:
            self.q.put(None)

    def expect_line(self, timeout=60.0):
        try:
            line = self.q.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError('timed out waiting for child event')
        if line is None:
            raise AssertionError('child exited before the expected event')
        return line

    def send(self, text):
        self.proc.stdin.write(text + '\n')
        self.proc.stdin.flush()

    def wait(self, timeout=60.0):
        return self.proc.wait(timeout=timeout)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2.0)
            except Exception:
                pass
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=10.0)
            except Exception:
                pass
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass


def _run_script(path, env, timeout=60.0):
    return subprocess.run(
        [PY, '-B', path], cwd=ROOT, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
        timeout=timeout)


def _read_bytes(path):
    with open(path, 'rb') as fh:
        return fh.read()


OWNER_WORKER = r'''import os
import sys

ROOT = os.environ['P55R1_ROOT']
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from wameed.storage import locks

lp = os.environ['P55R1_LOCK']
token = locks.acquire_checkpoint_lock(lp, 5.0, lambda p: locks.lock_is_stale(p))
if token is None:
    print('ACQUIRE_FAILED', flush=True)
    sys.exit(2)
print('READY', flush=True)
for line in sys.stdin:
    command = line.strip()
    if command == 'STATUS':
        held = (locks.HELD_TOKEN_LOCKS.get(lp) == token
                and locks.HELD_TOKEN_PIDS.get(lp) == os.getpid())
        print('HELD', held, flush=True)
    elif command == 'RELEASE':
        print('RELEASED', locks.release_checkpoint_lock(lp), flush=True)
    elif command == 'RELEASE_EXPLICIT':
        print('RELEASED', locks.release_checkpoint_lock(lp, token=token), flush=True)
    elif command == 'QUIT':
        break
'''


RELEASE_WORKER = r'''import os
import sys

ROOT = os.environ['P55R1_ROOT']
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from wameed.storage import locks

lp = os.environ['P55R1_LOCK']
token = os.environ['P55R1_TOKEN']
print('RESULT', locks.release_checkpoint_lock(lp, token=token), flush=True)
'''


ACQUIRE_WORKER = r'''import os
import sys

ROOT = os.environ['P55R1_ROOT']
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from wameed.storage import locks

lp = os.environ['P55R1_LOCK']
timeout = float(os.environ.get('P55R1_TIMEOUT', '0.2'))
token = locks.acquire_checkpoint_lock(lp, timeout, lambda p: locks.lock_is_stale(p))
if token is None:
    print('ACQUIRE_RESULT False', flush=True)
else:
    released = locks.release_checkpoint_lock(lp, token=token)
    print('ACQUIRE_RESULT True RELEASED', released, flush=True)
'''


class CheckpointReleaseOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55r1_release_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(storage_locks.HELD_TOKEN_LOCKS.pop,
                        os.path.join(self.tmp, 'release.wlock'), None)
        self.addCleanup(storage_locks.HELD_TOKEN_PIDS.pop,
                        os.path.join(self.tmp, 'release.wlock'), None)

    def _write_worker(self, name, source):
        path = os.path.join(self.tmp, name)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(source)
        return path

    def test_release_requires_local_matching_evidence(self):
        lp = os.path.join(self.tmp, 'release.wlock')
        token = storage_locks.acquire_checkpoint_lock(
            lp, 2.0, lambda p: storage_locks.lock_is_stale(p))
        self.assertIsNotNone(token)
        before = _read_bytes(lp)
        self.assertEqual(json.loads(before.decode('utf-8')),
                         {'pid': os.getpid(), 'token': token})

        registered_pid = storage_locks.HELD_TOKEN_PIDS.pop(lp)
        registered_token = storage_locks.HELD_TOKEN_LOCKS.pop(lp)
        try:
            self.assertFalse(storage_locks.release_checkpoint_lock(lp, token=token))
            self.assertFalse(storage_locks.release_checkpoint_lock(lp))
            self.assertEqual(_read_bytes(lp), before)
        finally:
            storage_locks.HELD_TOKEN_LOCKS[lp] = registered_token
            storage_locks.HELD_TOKEN_PIDS[lp] = registered_pid

        self.assertFalse(storage_locks.release_checkpoint_lock(lp, token='wrong-token'))
        self.assertEqual(_read_bytes(lp), before)
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(lp), token)
        self.assertEqual(storage_locks.HELD_TOKEN_PIDS.get(lp), os.getpid())

        storage_locks.HELD_TOKEN_LOCKS[lp] = 'stale-token'
        try:
            self.assertFalse(storage_locks.release_checkpoint_lock(lp))
            self.assertEqual(_read_bytes(lp), before)
        finally:
            storage_locks.HELD_TOKEN_LOCKS[lp] = token
        self.assertEqual(storage_locks.HELD_TOKEN_PIDS.get(lp), os.getpid())

        child_pid = os.getpid() + 100000
        with mock.patch.object(storage_locks.os, 'getpid', return_value=child_pid):
            self.assertFalse(storage_locks.release_checkpoint_lock(lp))
            self.assertFalse(storage_locks.release_checkpoint_lock(lp, token=token))
        self.assertEqual(_read_bytes(lp), before)
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(lp), token)
        self.assertEqual(storage_locks.HELD_TOKEN_PIDS.get(lp), os.getpid())

        wrong_pid = json.dumps({'pid': os.getpid() + 99999, 'token': token}).encode('utf-8')
        with open(lp, 'wb') as fh:
            fh.write(wrong_pid)
        self.assertFalse(storage_locks.release_checkpoint_lock(lp))
        self.assertEqual(_read_bytes(lp), wrong_pid)
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(lp), token)

        wrong_token = json.dumps({'pid': os.getpid(), 'token': 'other'}).encode('utf-8')
        with open(lp, 'wb') as fh:
            fh.write(wrong_token)
        self.assertFalse(storage_locks.release_checkpoint_lock(lp))
        self.assertEqual(_read_bytes(lp), wrong_token)
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(lp), token)

        with open(lp, 'wb') as fh:
            fh.write(before)
        other = os.path.join(self.tmp, 'unrelated.wlock')
        storage_locks.HELD_TOKEN_LOCKS[other] = 'other-token'
        storage_locks.HELD_TOKEN_PIDS[other] = os.getpid()
        try:
            self.assertTrue(storage_locks.release_checkpoint_lock(lp, token=token))
            self.assertFalse(os.path.exists(lp))
            self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
            self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)
            self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(other), 'other-token')
            self.assertEqual(storage_locks.HELD_TOKEN_PIDS.get(other), os.getpid())
        finally:
            storage_locks.HELD_TOKEN_LOCKS.pop(other, None)
            storage_locks.HELD_TOKEN_PIDS.pop(other, None)

        implicit = storage_locks.acquire_checkpoint_lock(
            lp, 2.0, lambda p: storage_locks.lock_is_stale(p))
        self.assertIsNotNone(implicit)
        self.assertTrue(storage_locks.release_checkpoint_lock(lp))
        self.assertFalse(os.path.exists(lp))
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)

    def test_foreign_process_cannot_release_or_let_third_process_acquire(self):
        lp = os.path.join(self.tmp, 'cross_process.wlock')
        owner_script = self._write_worker('owner_worker.py', OWNER_WORKER)
        release_script = self._write_worker('release_worker.py', RELEASE_WORKER)
        acquire_script = self._write_worker('acquire_worker.py', ACQUIRE_WORKER)
        owner = _Child(owner_script, _clean_env(P55R1_LOCK=lp))
        self.addCleanup(owner.close)
        try:
            self.assertEqual(owner.expect_line(), 'READY')
            before = _read_bytes(lp)
            record = json.loads(before.decode('utf-8'))
            self.assertIs(type(record['pid']), int)
            self.assertGreater(record['pid'], 0)
            self.assertNotEqual(record['pid'], os.getpid())
            token = record['token']
            self.assertIsInstance(token, str)
            self.assertTrue(token)
            self.assertEqual(len(token), 32)

            foreign = _run_script(release_script, _clean_env(
                P55R1_LOCK=lp, P55R1_TOKEN=token))
            self.assertEqual(foreign.returncode, 0)
            self.assertEqual(foreign.stdout.strip(), 'RESULT False')
            self.assertEqual(_read_bytes(lp), before)

            owner.send('STATUS')
            self.assertEqual(owner.expect_line(), 'HELD True')

            contender = _run_script(acquire_script, _clean_env(
                P55R1_LOCK=lp, P55R1_TIMEOUT='0.2'))
            self.assertEqual(contender.returncode, 0)
            self.assertEqual(contender.stdout.strip(), 'ACQUIRE_RESULT False')
            self.assertEqual(_read_bytes(lp), before)

            owner.send('STATUS')
            self.assertEqual(owner.expect_line(), 'HELD True')
            owner.send('RELEASE_EXPLICIT')
            self.assertEqual(owner.expect_line(), 'RELEASED True')
            self.assertFalse(os.path.exists(lp))

            successor = _run_script(acquire_script, _clean_env(
                P55R1_LOCK=lp, P55R1_TIMEOUT='1.0'))
            self.assertEqual(successor.returncode, 0)
            self.assertEqual(successor.stdout.strip(),
                             'ACQUIRE_RESULT True RELEASED True')
            self.assertFalse(os.path.exists(lp))

            owner.send('QUIT')
            self.assertEqual(owner.wait(), 0)
        finally:
            owner.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
