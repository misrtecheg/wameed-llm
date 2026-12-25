"""Focused standard-library tests for P5.5-R1 checkpoint lock fixes."""
import contextlib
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


GUARD_WORKER = r'''import os
import sys

ROOT = os.environ['P55R1_ROOT']
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from wameed.storage.locks import OwnershipGuard

guard = OwnershipGuard(os.environ['P55R1_GUARD'])
if not guard.acquire():
    print('GUARD_FAILED', flush=True)
    sys.exit(2)
print('GUARD_READY', flush=True)
try:
    for line in sys.stdin:
        if line.strip() == 'GO':
            guard.release()
            print('GUARD_RELEASED', flush=True)
            break
finally:
    guard.release()
'''


class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self.wall_base = time.time()
        self.on_sleep = None

    def monotonic(self):
        return self.now

    def time(self):
        return self.wall_base + self.now

    def sleep(self, seconds):
        seconds = float(seconds)
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self)

    def advance(self, seconds):
        self.now += float(seconds)


class AcquisitionDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55r1_deadline_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _write_script(self, name, source):
        path = os.path.join(self.tmp, name)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(source)
        return path

    def _orphan(self, lp, clock):
        with open(lp, 'wb'):
            pass
        old = clock.time() - 30.0
        os.utime(lp, (old, old))
        return _read_bytes(lp)

    def _assert_guard_free(self, lp, clock):
        guard = storage_locks.OwnershipGuard(
            storage_locks.checkpoint_lock_guard_path(lp))
        self.assertTrue(guard.acquire(deadline=clock.monotonic() + 1.0, clock=clock))
        guard.release()

    def test_guard_retry_after_deadline_sleep_cannot_publish(self):
        lp = os.path.join(self.tmp, 'guard_busy.wlock')
        guard_path = storage_locks.checkpoint_lock_guard_path(lp)
        script = self._write_script('guard_worker.py', GUARD_WORKER)
        holder = _Child(script, _clean_env(P55R1_GUARD=guard_path))
        self.addCleanup(holder.close)
        self.assertEqual(holder.expect_line(timeout=60.0), 'GUARD_READY')
        clock = _FakeClock()
        target = 0.01
        released = {'done': False}

        def release_at_deadline(current):
            if not released['done'] and current.now >= target - 1e-12:
                released['done'] = True
                holder.send('GO')
                self.assertEqual(holder.expect_line(timeout=30.0), 'GUARD_RELEASED')
                self.assertEqual(holder.wait(timeout=30.0), 0)

        clock.on_sleep = release_at_deadline
        token = storage_locks.acquire_checkpoint_lock(
            lp, target, lambda p: self.fail('stale check must not run'), clock=clock)
        self.assertTrue(released['done'])
        self.assertTrue(token is None, 'expired attempt must not publish an owner')
        self.assertFalse(os.path.exists(lp))
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)
        self.assertEqual(clock.sleeps, [0.005, 0.005])
        self._assert_guard_free(lp, clock)

    def test_slow_stale_check_expiry_preserves_orphan(self):
        clock = _FakeClock()
        lp = os.path.join(self.tmp, 'slow_stale.wlock')
        before = self._orphan(lp, clock)

        def slow_stale(path):
            result = storage_locks.lock_is_stale(path, clock=clock)
            clock.advance(0.5)
            return result

        token = storage_locks.acquire_checkpoint_lock(
            lp, 0.01, slow_stale, clock=clock)
        self.assertTrue(token is None, 'expired attempt must not publish an owner')
        self.assertTrue(os.path.exists(lp))
        self.assertEqual(_read_bytes(lp), before)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)
        self.assertEqual(clock.sleeps, [])
        self._assert_guard_free(lp, clock)

        reacquired = storage_locks.acquire_checkpoint_lock(
            lp, 0.1, lambda p: storage_locks.lock_is_stale(p, clock=clock),
            clock=clock)
        self.assertIsNotNone(reacquired)
        self.assertTrue(storage_locks.release_checkpoint_lock(
            lp, token=reacquired, clock=clock))
        self.assertFalse(os.path.exists(lp))

    def test_positive_deadline_just_inside_succeeds_and_exact_expiry_refuses(self):
        clock = _FakeClock()
        inside_lp = os.path.join(self.tmp, 'just_inside.wlock')
        self._orphan(inside_lp, clock)
        inside_guard = storage_locks.checkpoint_lock_guard_path(inside_lp)

        def stale_inside(path):
            result = storage_locks.lock_is_stale(path, clock=clock)
            clock.advance(0.009)
            return result

        token = storage_locks.acquire_checkpoint_lock(
            inside_lp, 0.01, stale_inside, clock=clock)
        self.assertIsNotNone(token)
        owner = json.loads(_read_bytes(inside_lp).decode('utf-8'))
        self.assertEqual(owner, {'pid': os.getpid(), 'token': token})
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(inside_lp), token)
        self.assertEqual(storage_locks.HELD_TOKEN_PIDS.get(inside_lp), os.getpid())
        self.assertTrue(os.path.exists(inside_guard))
        self.assertEqual(clock.sleeps, [])
        self.assertTrue(storage_locks.release_checkpoint_lock(
            inside_lp, token=token, clock=clock))
        self.assertFalse(os.path.exists(inside_lp))
        again = storage_locks.acquire_checkpoint_lock(
            inside_lp, 0.05, lambda p: storage_locks.lock_is_stale(p, clock=clock),
            clock=clock)
        self.assertIsNotNone(again)
        self.assertTrue(storage_locks.release_checkpoint_lock(
            inside_lp, token=again, clock=clock))

        exact_clock = _FakeClock()
        exact_lp = os.path.join(self.tmp, 'exact_expiry.wlock')
        exact_before = self._orphan(exact_lp, exact_clock)

        def stale_exact(path):
            result = storage_locks.lock_is_stale(path, clock=exact_clock)
            exact_clock.advance(0.01)
            return result

        exact_token = storage_locks.acquire_checkpoint_lock(
            exact_lp, 0.01, stale_exact, clock=exact_clock)
        self.assertTrue(exact_token is None,
                        'expired attempt must not publish an owner')
        self.assertTrue(os.path.exists(exact_lp))
        self.assertEqual(_read_bytes(exact_lp), exact_before)
        self.assertNotIn(exact_lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(exact_lp, storage_locks.HELD_TOKEN_PIDS)
        self.assertEqual(exact_clock.sleeps, [])
        self._assert_guard_free(exact_lp, exact_clock)
        recovered = storage_locks.acquire_checkpoint_lock(
            exact_lp, 0.02, lambda p: storage_locks.lock_is_stale(p, clock=exact_clock),
            clock=exact_clock)
        self.assertIsNotNone(recovered)
        self.assertTrue(storage_locks.release_checkpoint_lock(
            exact_lp, token=recovered, clock=exact_clock))

    def test_zero_timeout_single_attempt_recovers_safe_orphan(self):
        lp = os.path.join(self.tmp, 'zero_recover.wlock')
        with open(lp, 'wb'):
            pass
        old = time.time() - 30.0
        os.utime(lp, (old, old))
        token = storage_locks.acquire_checkpoint_lock(
            lp, 0.0, lambda p: storage_locks.lock_is_stale(p))
        self.assertIsNotNone(token)
        owner = json.loads(_read_bytes(lp).decode('utf-8'))
        self.assertEqual(owner, {'pid': os.getpid(), 'token': token})
        guard_path = storage_locks.checkpoint_lock_guard_path(lp)
        self.assertTrue(storage_locks.release_checkpoint_lock(lp, token=token))
        self.assertFalse(os.path.exists(lp))
        self.assertTrue(os.path.exists(guard_path))
        again = storage_locks.acquire_checkpoint_lock(
            lp, 0.0, lambda p: storage_locks.lock_is_stale(p))
        self.assertIsNotNone(again)
        self.assertTrue(storage_locks.release_checkpoint_lock(lp))
        self.assertTrue(os.path.exists(guard_path))

    def test_zero_timeout_busy_guard_is_one_nonblocking_attempt(self):
        lp = os.path.join(self.tmp, 'zero_busy.wlock')
        guard_path = storage_locks.checkpoint_lock_guard_path(lp)
        script = self._write_script('guard_worker_zero.py', GUARD_WORKER)
        holder = _Child(script, _clean_env(P55R1_GUARD=guard_path))
        self.addCleanup(holder.close)
        self.assertEqual(holder.expect_line(timeout=60.0), 'GUARD_READY')
        clock = _FakeClock()
        token = storage_locks.acquire_checkpoint_lock(
            lp, 0.0, lambda p: self.fail('stale check must not run'), clock=clock)
        self.assertTrue(token is None, 'expired attempt must not publish an owner')
        self.assertFalse(os.path.exists(lp))
        self.assertEqual(clock.sleeps, [])
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        holder.send('GO')
        self.assertEqual(holder.expect_line(timeout=30.0), 'GUARD_RELEASED')
        self.assertEqual(holder.wait(timeout=30.0), 0)

    def test_completed_publication_is_not_reported_as_timeout(self):
        clock = _FakeClock()
        lp = os.path.join(self.tmp, 'slow_publish.wlock')
        real_write = storage_locks.write_lock_owner

        def slow_write(path, token):
            real_write(path, token)
            clock.advance(1.0)

        with mock.patch.object(storage_locks, 'write_lock_owner',
                               side_effect=slow_write):
            token = storage_locks.acquire_checkpoint_lock(
                lp, 0.005, lambda p: False, clock=clock)
        self.assertIsNotNone(token)
        owner = json.loads(_read_bytes(lp).decode('utf-8'))
        self.assertEqual(owner, {'pid': os.getpid(), 'token': token})
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(lp), token)
        self.assertEqual(clock.sleeps, [])
        self.assertTrue(storage_locks.release_checkpoint_lock(
            lp, token=token, clock=clock))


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


class _OwnerWriteFailure(Exception):
    pass


class LockRecordIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55r1_records_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _cleanup_registry(self, lp):
        storage_locks.HELD_TOKEN_LOCKS.pop(lp, None)
        storage_locks.HELD_TOKEN_PIDS.pop(lp, None)

    @contextlib.contextmanager
    def _owner_write_faults(self, lp, actions, failure=None):
        real_open = storage_locks.os.open
        real_write = storage_locks.os.write
        real_close = storage_locks.os.close
        target = os.path.abspath(lp)
        state = {'actions': list(actions), 'fds': [], 'closed': []}

        def tracking_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if (os.path.abspath(str(path)) == target
                    and flags & os.O_CREAT and flags & os.O_EXCL):
                state['fds'].append(fd)
            return fd

        def controlled_write(fd, data):
            if fd in state['fds'] and state['actions']:
                action = state['actions'].pop(0)
                if action == 'zero':
                    return 0
                if action == 'raise':
                    real_write(fd, bytes(data)[:5])
                    raise failure
                return real_write(fd, bytes(data)[:int(action)])
            return real_write(fd, data)

        def tracking_close(fd):
            real_close(fd)
            state['closed'].append(fd)

        with mock.patch.object(storage_locks.os, 'open', side_effect=tracking_open), \
                mock.patch.object(storage_locks.os, 'write', side_effect=controlled_write), \
                mock.patch.object(storage_locks.os, 'close', side_effect=tracking_close):
            yield state

    def _record(self, name, raw, age=30.0):
        lp = os.path.join(self.tmp, name)
        with open(lp, 'wb') as fh:
            fh.write(raw)
        old = time.time() - age
        os.utime(lp, (old, old))
        return lp

    def _dead_pid(self):
        result = subprocess.run(
            [PY, '-B', '-c', 'import os; print(os.getpid())'], cwd=ROOT,
            env=_clean_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', timeout=60.0)
        self.assertEqual(result.returncode, 0)
        return int(result.stdout.strip())

    def test_write_lock_owner_loop_completes_short_writes_then_releases(self):
        lp = os.path.join(self.tmp, 'short.wlock')
        self.addCleanup(self._cleanup_registry, lp)
        token = 'a' * 32
        expected = json.dumps({'pid': os.getpid(), 'token': token}).encode('utf-8')
        with self._owner_write_faults(lp, [1, 3]) as state:
            storage_locks.write_lock_owner(lp, token)
        self.assertTrue(state['actions'] == [])
        self.assertEqual(len(state['fds']), 1)
        self.assertIn(state['fds'][0], state['closed'])
        self.assertEqual(_read_bytes(lp), expected)
        self.assertEqual(storage_locks.HELD_TOKEN_LOCKS.get(lp), token)
        self.assertEqual(storage_locks.HELD_TOKEN_PIDS.get(lp), os.getpid())
        self.assertTrue(storage_locks.release_checkpoint_lock(lp, token=token))
        self.assertFalse(os.path.exists(lp))
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)

    def test_write_lock_owner_zero_progress_fails_and_cleans_marker(self):
        lp = os.path.join(self.tmp, 'zero_progress.wlock')
        self.addCleanup(self._cleanup_registry, lp)
        token = 'b' * 32
        with self._owner_write_faults(lp, ['zero']) as state:
            with self.assertRaises(OSError):
                storage_locks.write_lock_owner(lp, token)
        self.assertEqual(len(state['fds']), 1)
        self.assertIn(state['fds'][0], state['closed'])
        self.assertFalse(os.path.exists(lp))
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)

    def test_write_lock_owner_failure_after_prefix_preserves_error_and_cleans(self):
        lp = os.path.join(self.tmp, 'prefix_failure.wlock')
        self.addCleanup(self._cleanup_registry, lp)
        token = 'c' * 32
        failure = _OwnerWriteFailure('owner write failed after prefix')
        with self._owner_write_faults(lp, ['raise'], failure) as state:
            with self.assertRaises(_OwnerWriteFailure) as cm:
                storage_locks.write_lock_owner(lp, token)
        self.assertIs(cm.exception, failure)
        self.assertEqual(len(state['fds']), 1)
        self.assertIn(state['fds'][0], state['closed'])
        self.assertFalse(os.path.exists(lp))
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)

    def test_write_lock_owner_preserves_preexisting_foreign_bytes(self):
        lp = os.path.join(self.tmp, 'foreign.wlock')
        self.addCleanup(self._cleanup_registry, lp)
        before = b'{"pid": 123, "token": "foreign-bytes"}'
        with open(lp, 'wb') as fh:
            fh.write(before)
        with self.assertRaises(FileExistsError):
            storage_locks.write_lock_owner(lp, 'd' * 32)
        self.assertEqual(_read_bytes(lp), before)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)

    def test_nonempty_empty_json_and_malformed_records_are_preserved(self):
        records = {
            'empty_json_object': b'{}',
            'malformed': b'{',
            'incomplete': b'{"pid": 123',
            'non_object': b'[]',
        }
        for name, raw in records.items():
            with self.subTest(record=name):
                lp = self._record(name + '.wlock', raw)
                self.assertFalse(storage_locks.lock_is_stale(
                    lp, pid_check=lambda pid: False))
                self.assertEqual(_read_bytes(lp), raw)
        unreadable = self._record(
            'unreadable.wlock', b'{"pid": 999999, "token": "tok"}')
        with mock.patch('builtins.open',
                        side_effect=PermissionError('simulated unreadable lock')):
            self.assertFalse(storage_locks.lock_is_stale(
                unreadable, pid_check=lambda pid: False))
        self.assertTrue(os.path.exists(unreadable))

    def test_invalid_pid_and_missing_token_records_are_preserved(self):
        records = {
            'pid_zero': b'{"pid": 0, "token": "tok"}',
            'pid_negative': b'{"pid": -7, "token": "tok"}',
            'pid_bool': b'{"pid": true, "token": "tok"}',
            'pid_string': b'{"pid": "123", "token": "tok"}',
            'pid_missing': b'{"token": "tok"}',
            'token_missing': b'{"pid": 999999}',
            'token_empty': b'{"pid": 999999, "token": ""}',
            'token_nonstring': b'{"pid": 999999, "token": 123}',
        }
        for name, raw in records.items():
            with self.subTest(record=name):
                lp = self._record(name + '.wlock', raw)
                self.assertFalse(storage_locks.lock_is_stale(
                    lp, pid_check=lambda pid: False))
                self.assertEqual(_read_bytes(lp), raw)

    def test_valid_dead_owner_record_is_recovered(self):
        dead_pid = self._dead_pid()
        raw = json.dumps({'pid': dead_pid, 'token': 'e' * 32}).encode('utf-8')
        lp = self._record('dead_owner.wlock', raw)
        self.addCleanup(self._cleanup_registry, lp)
        self.assertTrue(storage_locks.lock_is_stale(lp))
        self.assertEqual(_read_bytes(lp), raw)
        token = storage_locks.acquire_checkpoint_lock(
            lp, 2.0, lambda p: storage_locks.lock_is_stale(p))
        self.assertIsNotNone(token)
        owner = json.loads(_read_bytes(lp).decode('utf-8'))
        self.assertEqual(owner, {'pid': os.getpid(), 'token': token})
        self.assertTrue(storage_locks.release_checkpoint_lock(lp, token=token))
        self.assertFalse(os.path.exists(lp))

    def test_live_owner_of_any_age_is_preserved(self):
        raw = json.dumps({'pid': os.getpid(), 'token': 'f' * 32}).encode('utf-8')
        lp = self._record('live_owner.wlock', raw, age=301.0)
        self.addCleanup(self._cleanup_registry, lp)
        self.assertFalse(storage_locks.lock_is_stale(lp))
        token = storage_locks.acquire_checkpoint_lock(
            lp, 0.05, lambda p: storage_locks.lock_is_stale(p))
        self.assertTrue(token is None)
        self.assertEqual(_read_bytes(lp), raw)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_LOCKS)
        self.assertNotIn(lp, storage_locks.HELD_TOKEN_PIDS)

    def test_unknown_liveness_is_preserved(self):
        raw = json.dumps({'pid': 999999, 'token': 'g' * 32}).encode('utf-8')
        lp = self._record('unknown_owner.wlock', raw)
        before = _read_bytes(lp)

        def raising_probe(pid):
            raise OSError('process probe indeterminate')

        checks = {
            'raising': raising_probe,
            'none': lambda pid: None,
            'truthy': lambda pid: True,
        }
        for name, probe in checks.items():
            with self.subTest(probe=name):
                self.assertFalse(storage_locks.lock_is_stale(lp, pid_check=probe))
                self.assertEqual(_read_bytes(lp), before)

    def test_pid_probe_is_safe_and_never_uses_os_kill_on_windows(self):
        self.assertTrue(storage_locks.pid_is_alive(os.getpid()))
        dead_pid = self._dead_pid()
        if os.name == 'nt':
            with mock.patch.object(
                    storage_locks.os, 'kill',
                    side_effect=AssertionError('os.kill must not probe Windows pids')):
                self.assertFalse(storage_locks.pid_is_alive(dead_pid))
        else:
            self.assertFalse(storage_locks.pid_is_alive(dead_pid))


if __name__ == '__main__':
    unittest.main(verbosity=2)
