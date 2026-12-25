"""Integration regressions for checkpoint writer lock serialization and retries."""
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PY = sys.executable

LOCK_WORKER = r'''import json
import os
import sys
import time

ROOT = os.environ['P55_ROOT']
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import trainer.trainer_utils as tu

base = os.environ['P55_BASE']
mode = os.environ.get('P55_MODE', 'hold')
timeout = float(os.environ.get('P55_TIMEOUT', '1.0'))


def emit(*parts):
    print(' '.join(str(p) for p in parts), flush=True)


if mode == 'ready_attempt':
    emit('READY')
    line = sys.stdin.readline()
    if not line:
        sys.exit(3)
    if line.strip() != 'START':
        sys.exit(4)
    mode = 'attempt'

if mode == 'suspend':
    original_stale = tu._lock_stale
    state = {'armed': True}

    def wrapped_stale(path):
        result = original_stale(path)
        if state['armed'] and result:
            state['armed'] = False
            emit('STALE_VERDICT')
            while True:
                line = sys.stdin.readline()
                if not line:
                    sys.exit(3)
                if line.strip() == 'GO':
                    break
        return result

    tu._lock_stale = wrapped_stale
    mode = 'hold'

if mode == 'die':
    try:
        lp = tu._acquire_lock(base, timeout=timeout)
    except tu.ResumeError as exc:
        emit('RESUME_ERR', exc.code, '0.000000')
        sys.exit(exc.code)
    emit('ACQUIRED', os.getpid(), '0.000000')
    os._exit(87)

if mode in ('hold', 'attempt'):
    started = time.monotonic()
    try:
        lp = tu._acquire_lock(base, timeout=timeout)
        elapsed = time.monotonic() - started
        emit('ACQUIRED', os.getpid(), '%.6f' % elapsed)
    except tu.ResumeError as exc:
        emit('RESUME_ERR', exc.code, '%.6f' % (time.monotonic() - started))
        sys.exit(exc.code)
    if mode == 'attempt':
        ok = tu._release_lock(lp)
        emit('RELEASED', ok)
        sys.exit(0)
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        command = line.strip()
        if command == 'RELEASE':
            emit('RELEASED', tu._release_lock(lp))
        elif command == 'WRONG':
            emit('WRONG_RELEASE', tu._release_lock(lp, token='wrong-token'))
        elif command == 'REACQUIRE':
            try:
                lp = tu._acquire_lock(base, timeout=timeout)
                emit('REACQUIRED', os.getpid())
            except tu.ResumeError as exc:
                emit('REACQUIRE_ERR', exc.code)
        elif command == 'QUIT':
            break
'''


def _terminate_tree(pid):
    if not pid:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(pid, signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass


class _Worker:
    def __init__(self, script, env):
        self.proc = subprocess.Popen(
            [PY, '-B', script], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        self.q = queue.Queue()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        self._closed = False

    def _pump(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line.rstrip('\n'))
        finally:
            self.q.put(None)

    def expect(self, predicate, timeout=180.0):
        deadline = time.monotonic() + timeout
        seen = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError('timed out waiting for lock event; saw %r' % (seen,))
            try:
                line = self.q.get(timeout=remaining)
            except queue.Empty:
                raise AssertionError('timed out waiting for lock event; saw %r' % (seen,))
            if line is None:
                raise AssertionError('worker exited before expected event; saw %r' % (seen,))
            seen.append(line)
            if predicate(line):
                return line

    def send(self, line):
        self.proc.stdin.write(line + '\n')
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
        try:
            if self.proc.poll() is None:
                self.proc.wait(timeout=2.0)
        except Exception:
            pass
        if self.proc.poll() is None:
            _terminate_tree(self.proc.pid)
            try:
                self.proc.wait(timeout=10.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass


def _read_bytes(path):
    with open(path, 'rb') as fh:
        return fh.read()


def _read_owner(lock_path):
    raw = _read_bytes(lock_path)
    return json.loads(raw.decode('utf-8')), raw


class CheckpointLockIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='.p55_storage_locks_', dir=ROOT)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.script = os.path.join(self.tmp, 'lock_worker.py')
        with open(self.script, 'w', encoding='utf-8') as fh:
            fh.write(LOCK_WORKER)
        self.out = os.path.join(self.tmp, 'out')
        os.makedirs(self.out)

    def _env(self, **extra):
        env = dict(os.environ)
        for key in list(env):
            if key.startswith('WAMEED_') or key in (
                    'PYTHONPATH', 'P1_ONLY', 'P4_ONLY', 'CORR_ONLY',
                    'P1_FORCE_FAIL', 'P1_EVIDENCE', 'P1_PROOF_CHILD',
                    'WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
                env.pop(key, None)
        env.update({'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1',
                    'PYTHONDONTWRITEBYTECODE': '1', 'P55_ROOT': ROOT})
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def _worker(self, **extra):
        worker = _Worker(self.script, self._env(**extra))
        self.addCleanup(worker.close)
        return worker

    def test_stale_recovery_serialized_and_lock_owner_exclusive(self):
        base = os.path.join(self.out, 'target.pth')
        lp = base + '.wlock'
        with open(lp, 'wb'):
            pass
        old = time.time() - 30.0
        os.utime(lp, (old, old))
        orphan = _read_bytes(lp)

        # Start B before A so B's heavy imports finish before A's acquisition
        # deadline begins; B's timer and attempt start only on START.
        contender = self._worker(P55_MODE='ready_attempt', P55_BASE=base, P55_TIMEOUT='0.35')
        ready = contender.expect(lambda line: line == 'READY' or line.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertEqual(ready, 'READY', ready)
        self.assertEqual(_read_bytes(lp), orphan)
        self.assertFalse(os.path.exists(base))
        self.assertFalse(os.path.exists(lp + '.guard'))

        holder = self._worker(P55_MODE='suspend', P55_BASE=base, P55_TIMEOUT='5.0')
        first = holder.expect(lambda line: line == 'STALE_VERDICT' or line.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertEqual(first, 'STALE_VERDICT', first)
        contender.send('START')

        # While A holds the short guard between stale verdict and reclamation, B must fail
        # within its own bounded budget and must not touch the orphaned lock file.
        loser = contender.expect(lambda line: line.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertTrue(loser.startswith('RESUME_ERR 10 '), loser)
        self.assertLess(float(loser.split()[2]), 5.0, loser)
        self.assertEqual(_read_bytes(lp), orphan)
        self.assertFalse(os.path.exists(base))

        holder.send('GO')
        acquired = holder.expect(lambda line: line.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertTrue(acquired.startswith('ACQUIRED '), acquired)
        self.assertEqual(contender.wait(timeout=90.0), 10)
        contender.close()
        holder_pid = int(acquired.split()[1])
        owner, winner_bytes = _read_owner(lp)
        self.assertEqual(owner['pid'], holder_pid)
        self.assertEqual(len(owner['token']), 32)
        self.assertFalse(os.path.exists(base))

        # B loses again while A remains inside its deliberately held critical section;
        # winner bytes and ownership stay unchanged.
        contender2 = self._worker(P55_MODE='attempt', P55_BASE=base, P55_TIMEOUT='0.35')
        loser2 = contender2.expect(lambda line: line.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertTrue(loser2.startswith('RESUME_ERR 10 '), loser2)
        self.assertLess(float(loser2.split()[2]), 5.0, loser2)
        after_owner, after_bytes = _read_owner(lp)
        self.assertEqual(after_owner, owner)
        self.assertEqual(after_bytes, winner_bytes)
        contender2.close()

        holder.send('WRONG')
        self.assertEqual(holder.expect(lambda line: line.startswith('WRONG_RELEASE')),
                         'WRONG_RELEASE False')
        self.assertEqual(_read_bytes(lp), winner_bytes)

        holder.send('RELEASE')
        self.assertEqual(holder.expect(lambda line: line.startswith('RELEASED')),
                         'RELEASED True')
        self.assertFalse(os.path.exists(lp))

        holder.send('REACQUIRE')
        reacquired = holder.expect(lambda line: line.startswith(('REACQUIRED', 'REACQUIRE_ERR')))
        self.assertTrue(reacquired.startswith('REACQUIRED '), reacquired)
        self.assertTrue(os.path.exists(lp))
        re_owner, _raw = _read_owner(lp)
        self.assertEqual(re_owner['pid'], holder_pid)
        holder.send('RELEASE')
        self.assertEqual(holder.expect(lambda line: line.startswith('RELEASED')),
                         'RELEASED True')
        self.assertFalse(os.path.exists(lp))
        holder.send('QUIT')

    def test_real_dead_owner_recovery_and_partial_dual_lock_refusal(self):
        import trainer.trainer_utils as tu
        import wameed.storage.locks as storage_locks
        self.assertIs(tu._HELD_LOCKS, storage_locks.HELD_TOKEN_LOCKS)
        self.assertIs(tu._HELD_LOCK_PIDS, storage_locks.HELD_TOKEN_PIDS)
        before_held = set(tu._HELD_LOCKS)

        dead_base = os.path.join(self.out, 'dead.pth')
        dead_lp = dead_base + '.wlock'
        dying = self._worker(P55_MODE='die', P55_BASE=dead_base, P55_TIMEOUT='5.0')
        line = dying.expect(lambda l: l.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertTrue(line.startswith('ACQUIRED '), line)
        dead_pid = int(line.split()[1])
        returncode = dying.wait(timeout=90.0)
        self.assertNotIn(returncode, (0, 10), 'dead-owner worker did not exit abruptly')
        self.assertTrue(os.path.exists(dead_lp), 'abrupt owner death must leave its lock file')
        stale_owner, stale_bytes = _read_owner(dead_lp)
        self.assertEqual(stale_owner['pid'], dead_pid)
        dying.close()

        recovered = tu._acquire_lock(dead_base, timeout=5.0)
        try:
            owner, raw = _read_owner(dead_lp)
            self.assertEqual(owner['pid'], os.getpid())
            self.assertNotEqual(raw, stale_bytes)
            self.assertEqual(owner['token'], tu._HELD_LOCKS[recovered])
        finally:
            self.assertTrue(tu._release_lock(recovered))
        self.assertFalse(os.path.exists(dead_lp))

        first_base = os.path.join(self.out, 'a_weight.pth')
        second_base = os.path.join(self.out, 'z_resume.pth')
        first_lp = first_base + '.wlock'
        second_lp = second_base + '.wlock'
        holder = self._worker(P55_MODE='hold', P55_BASE=second_base, P55_TIMEOUT='5.0')
        held = holder.expect(lambda l: l.startswith(('ACQUIRED', 'RESUME_ERR')))
        self.assertTrue(held.startswith('ACQUIRED '), held)
        second_owner, second_bytes = _read_owner(second_lp)
        try:
            with self.assertRaises(tu.ResumeError) as cm:
                tu._acquire_dest_locks(first_base, second_base, timeout=0.35)
            self.assertEqual(cm.exception.code, 10)
            self.assertFalse(os.path.exists(first_lp),
                             'partial dual-lock refusal left the first destination locked')
            self.assertNotIn(first_lp, tu._HELD_LOCKS)
            self.assertEqual(set(tu._HELD_LOCKS), before_held)
            self.assertEqual(os.path.exists(second_lp), True)
            self.assertEqual(_read_owner(second_lp), (second_owner, second_bytes))
            self.assertFalse(os.path.exists(first_base))
        finally:
            holder.send('RELEASE')
            self.assertEqual(holder.expect(lambda l: l.startswith('RELEASED')),
                             'RELEASED True')
            holder.send('QUIT')
        self.assertFalse(os.path.exists(second_lp))


class StaleRemovalRetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='.p55_stale_retry_', dir=ROOT)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _stale_target(self, name):
        out = os.path.join(self.tmp, name)
        os.makedirs(out)
        base = os.path.join(out, 'target.pth')
        import trainer.trainer_utils as tu
        lp = tu._lock_path(base)
        with open(lp, 'wb'):
            pass
        old = time.time() - 30.0
        os.utime(lp, (old, old))
        return out, base, lp

    def test_timeout_zero_immediate_attempt_and_contention(self):
        import trainer.trainer_utils as tu
        out, base, lp = self._stale_target('zero')
        del out
        acquired = tu._acquire_lock(base, timeout=0.0)
        try:
            self.assertEqual(acquired, lp)
            owner, _raw = _read_owner(lp)
            self.assertEqual(owner['pid'], os.getpid())
            started = time.monotonic()
            with self.assertRaises(tu.ResumeError) as cm:
                tu._acquire_lock(base, timeout=0.0)
            self.assertEqual(cm.exception.code, 10)
            self.assertLess(time.monotonic() - started, 2.0)
        finally:
            self.assertTrue(tu._release_lock(acquired))
        self.assertFalse(os.path.exists(lp))

    def test_denied_stale_removal_timeout_zero_does_not_spin(self):
        import trainer.trainer_utils as tu
        out, base, lp = self._stale_target('deny0')
        before_bytes = _read_bytes(lp)
        original_remove = os.remove
        target = os.path.abspath(lp)
        attempts = {'n': 0}
        cap = 50

        class AttemptCap(RuntimeError):
            pass

        def denied(path, *args, **kwargs):
            if os.path.abspath(path) == target:
                attempts['n'] += 1
                if attempts['n'] > cap:
                    raise AttemptCap('attempt cap exceeded')
                raise PermissionError(13, 'simulated denied stale removal', path)
            return original_remove(path, *args, **kwargs)

        started = time.monotonic()
        os.remove = denied
        try:
            with self.assertRaises(tu.ResumeError) as cm:
                tu._acquire_lock(base, timeout=0.0)
        finally:
            os.remove = original_remove
        self.assertEqual(cm.exception.code, 10)
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertEqual(attempts['n'], 1,
                         'timeout=0 must make one immediate attempt, not spin')
        self.assertTrue(os.path.exists(lp))
        self.assertEqual(_read_bytes(lp), before_bytes)
        self.assertFalse(os.path.exists(base))
        self.assertNotIn(lp, tu._HELD_LOCKS)
        guard_name = os.path.basename(os.path.abspath(lp)) + '.guard'
        self.assertEqual(sorted(os.listdir(out)), sorted([os.path.basename(lp), guard_name]))

    def test_denied_stale_removal_positive_timeout_bounded_by_monotonic_budget(self):
        import trainer.trainer_utils as tu
        out, base, lp = self._stale_target('deny025')
        before_bytes = _read_bytes(lp)
        original_remove = os.remove
        original_time = tu.time
        target = os.path.abspath(lp)
        attempts = {'n': 0}
        cap = 200

        class AttemptCap(RuntimeError):
            pass

        class ControlledClock:
            def __init__(self):
                self.offset = 0.0
                self.sleeps = []
                self.wall_base = time.time()

            def monotonic(self):
                return self.offset

            def time(self):
                return self.wall_base + self.offset

            def sleep(self, seconds):
                seconds = float(seconds)
                self.sleeps.append(seconds)
                self.offset += seconds

        clock = ControlledClock()

        def denied(path, *args, **kwargs):
            if os.path.abspath(path) == target:
                attempts['n'] += 1
                if attempts['n'] > cap:
                    raise AttemptCap('attempt cap exceeded')
                raise PermissionError(13, 'simulated denied stale removal', path)
            return original_remove(path, *args, **kwargs)

        tu.time = clock
        os.remove = denied
        try:
            started_real = time.monotonic()
            with self.assertRaises(tu.ResumeError) as cm:
                tu._acquire_lock(base, timeout=0.25)
            real_elapsed = time.monotonic() - started_real
        finally:
            os.remove = original_remove
            tu.time = original_time
        self.assertEqual(cm.exception.code, 10)
        self.assertLessEqual(clock.offset, 0.25 + 1e-9)
        self.assertGreater(clock.offset, 0.0)
        self.assertTrue(clock.sleeps)
        self.assertTrue(all(0.0 < s <= 0.05 for s in clock.sleeps), clock.sleeps)
        self.assertLess(real_elapsed, 3.0)
        self.assertTrue(1 <= attempts['n'] <= 20, attempts['n'])
        self.assertTrue(os.path.exists(lp))
        self.assertEqual(_read_bytes(lp), before_bytes)
        self.assertFalse(os.path.exists(base))
        self.assertNotIn(lp, tu._HELD_LOCKS)
        guard_name = os.path.basename(os.path.abspath(lp)) + '.guard'
        self.assertEqual(sorted(os.listdir(out)), sorted([os.path.basename(lp), guard_name]))


class AtomicPublicationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_atomic_int_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_checkpoint_replace_policy_and_text_publication(self):
        if os.name != 'nt':
            self.skipTest('Windows sharing-violation retry rules are Windows-specific')
        import trainer.trainer_utils as tu
        original_time = tu.time
        original_replace = os.replace
        original_fsync = os.fsync

        class Clock:
            def __init__(self):
                self.now = 0.0
                self.sleeps = []

            def monotonic(self):
                return self.now

            def time(self):
                return self.now

            def sleep(self, seconds):
                self.sleeps.append(seconds)
                self.now += seconds

        class SharingError(OSError):
            def __init__(self, winerror):
                super().__init__('simulated sharing violation')
                self.winerror = winerror

        # Checkpoint replace policy: Windows-only transient set including 33,
        # configurable attempts, sleeps through tu.time, original error propagation.
        clock = Clock()
        calls = []
        last_error = SharingError(33)

        def sharing_replace(src, dst):
            calls.append((src, dst))
            raise last_error

        tu.time = clock
        os.replace = sharing_replace
        try:
            with self.assertRaises(SharingError) as cm:
                tu._replace_with_retry('a.tmp', 'a', attempts=3)
        finally:
            os.replace = original_replace
            tu.time = original_time
        self.assertIs(cm.exception, last_error)
        self.assertEqual(len(calls), 3)
        self.assertEqual(clock.sleeps, [0.005, 0.01, 0.015])

        clock = Clock()
        hard_calls = []

        def hard_replace(src, dst):
            hard_calls.append((src, dst))
            raise FileNotFoundError(2, 'missing', dst)

        os.replace = hard_replace
        tu.time = clock
        try:
            with self.assertRaises(FileNotFoundError):
                tu._replace_with_retry('a.tmp', 'a', attempts=5)
        finally:
            os.replace = original_replace
            tu.time = original_time
        self.assertEqual(len(hard_calls), 1)
        self.assertEqual(clock.sleeps, [])

        # Exact UTF-8 text bytes, newline rule, fixed temp and same-directory replace.
        text_path = os.path.join(self.tmp, 'nested', 'dir', 'note.txt')
        text = 'line1\nline2\nعربي\n'
        replace_srcs = []

        def recording_replace(src, dst):
            replace_srcs.append((src, dst))
            return original_replace(src, dst)

        os.replace = recording_replace
        try:
            result = tu.write_atomic_text(text_path, text)
        finally:
            os.replace = original_replace
        self.assertEqual(result, text_path)
        self.assertEqual(replace_srcs, [(text_path + '.tmp', text_path)])
        with open(text_path, 'rb') as fh:
            self.assertEqual(fh.read(), text.encode('utf-8'))
        self.assertEqual(sorted(os.listdir(os.path.dirname(text_path))), ['note.txt'])

        # Replace failure keeps the fixed temp (checkpoint owns no cleanup finally).
        fail_dir = os.path.join(self.tmp, 'replace_failure')
        os.makedirs(fail_dir)
        fail_path = os.path.join(fail_dir, 'target.txt')
        with open(fail_path, 'wb') as fh:
            fh.write(b'old')
        os.replace = hard_replace
        try:
            with self.assertRaises(FileNotFoundError):
                tu.write_atomic_text(fail_path, 'new-data')
        finally:
            os.replace = original_replace
        with open(fail_path, 'rb') as fh:
            self.assertEqual(fh.read(), b'old')
        with open(fail_path + '.tmp', 'rb') as fh:
            self.assertEqual(fh.read(), b'new-data')
        self.assertEqual(sorted(os.listdir(fail_dir)), ['target.txt', 'target.txt.tmp'])

        # Strict fsync propagates from write_atomic_text; checkpoint helper is
        # best-effort and swallows OSError.
        strict_path = os.path.join(self.tmp, 'strict', 'fail.txt')

        def failing_fsync(fd):
            raise OSError('fsync-boom')

        os.fsync = failing_fsync
        try:
            with self.assertRaises(OSError) as cm:
                tu.write_atomic_text(strict_path, 'strict-data')
            self.assertEqual(str(cm.exception), 'fsync-boom')

            class FakeFH:
                def __init__(self):
                    self.flushed = False

                def flush(self):
                    self.flushed = True

                def fileno(self):
                    return 7

            fh = FakeFH()
            tu._fsync_write_handle(fh)
            self.assertTrue(fh.flushed)
        finally:
            os.fsync = original_fsync
        self.assertFalse(os.path.exists(strict_path))
        with open(strict_path + '.tmp', 'rb') as fh:
            self.assertEqual(fh.read(), b'strict-data')

        # Binary copy keeps fixed temp naming and best-effort fsync.
        src = os.path.join(self.tmp, 'copy_src.bin')
        dst = os.path.join(self.tmp, 'copydir', 'copy_dst.bin')
        os.makedirs(os.path.dirname(dst))
        with open(src, 'wb') as fh:
            fh.write(b'\x00\x01binary\xff')
        copy_replace = []

        def copy_replace_fn(s, d):
            copy_replace.append((s, d))
            return original_replace(s, d)

        os.replace = copy_replace_fn
        try:
            self.assertEqual(tu._atomic_copy(src, dst), dst)
        finally:
            os.replace = original_replace
        self.assertEqual(copy_replace, [(dst + '.tmp', dst)])
        with open(dst, 'rb') as fh:
            self.assertEqual(fh.read(), b'\x00\x01binary\xff')
        self.assertEqual(sorted(os.listdir(os.path.dirname(dst))), ['copy_dst.bin'])


class IntegrityLegacySignatureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p55_integrity_int_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_trainer_utils_sha256_signature_matches_shared_integrity(self):
        import hashlib
        import trainer.session_manager as sm
        import trainer.trainer_utils as tu
        import wameed.storage.integrity as storage_integrity
        self.assertIs(tu.sha256_file, storage_integrity.sha256_file)
        self.assertIs(sm.sha256_file, storage_integrity.sha256_file)
        data = bytes(range(256)) * 3 + b'checkpoint-tail'
        path = os.path.join(self.tmp, 'ملف_تحقق.bin')
        with open(path, 'wb') as fh:
            fh.write(data)
        expected = hashlib.sha256(data).hexdigest()
        self.assertEqual(tu.sha256_file(path), expected)
        self.assertEqual(tu.sha256_file(path, 5), expected)
        self.assertEqual(tu.sha256_file(path, chunk=13), expected)
        self.assertEqual(tu._file_meta(path),
                         {'sha256': expected, 'bytes': len(data)})
        missing = os.path.join(self.tmp, 'missing.bin')
        with self.assertRaises(FileNotFoundError):
            tu.sha256_file(missing)
        with self.assertRaises(FileNotFoundError):
            tu.sha256_file(missing, chunk=4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
