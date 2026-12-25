"""Short-lived standard-library exclusion guards and lock primitives.

The guard is backed by a stable OS byte-range lock file that is never unlinked.
It serializes cooperating processes and threads on the same normalized path and is
automatically released by the operating system when its owner process dies.

``RunLock`` is the lifetime OS lock used by managed sessions: ownership lives only
in the live OS lock, never in a PID file, so process death releases it safely.
Checkpoint locks use token ownership instead: a durable ``.wlock`` JSON file records
pid + token, and a held-token registry authorizes release only in the acquiring
process. Both primitives stay standard-library only and perform no import-time I/O.
"""
import errno
import json
import os
import threading
import time
import uuid


class OwnershipGuard:
    """Short-lived cross-process/cross-thread exclusion for one stable guard file."""

    _thread_locks = {}
    _thread_locks_guard = threading.Lock()

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.key = os.path.normcase(self.path)
        with OwnershipGuard._thread_locks_guard:
            lock = OwnershipGuard._thread_locks.get(self.key)
            if lock is None:
                lock = threading.Lock()
                OwnershipGuard._thread_locks[self.key] = lock
        self._thread_lock = lock
        self._fd = None
        self._held_thread = False

    def _try_os_lock(self):
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b'\0')
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            return False
        self._fd = fd
        return True

    def acquire(self, deadline=None, immediate=False, clock=time):
        """Acquire the guard, waiting no later than monotonic ``deadline``.

        When ``deadline`` has already passed, ``immediate`` permits exactly one
        non-blocking attempt so a zero-timeout caller still tries once.
        """
        if deadline is None:
            self._thread_lock.acquire()
            self._held_thread = True
        else:
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                if not immediate or not self._thread_lock.acquire(blocking=False):
                    return False
            elif not self._thread_lock.acquire(timeout=remaining):
                return False
            self._held_thread = True
        try:
            allow_attempt = immediate
            while True:
                if deadline is not None and not allow_attempt:
                    if clock.monotonic() >= deadline:
                        self.release()
                        return False
                if self._try_os_lock():
                    return True
                allow_attempt = False
                if deadline is None:
                    clock.sleep(0.005)
                    continue
                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    self.release()
                    return False
                clock.sleep(min(0.005, remaining))
        except BaseException:
            self.release()
            raise

    def release(self):
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        if self._held_thread:
            self._held_thread = False
            try:
                self._thread_lock.release()
            except RuntimeError:
                pass


class RunLock:
    """One live writer lock held for the entire managed run lifetime, including pauses.

    Uses a real OS byte-range/file lock.  A PID or a status file is never treated as
    ownership evidence: only holding this lock authorizes a live writer.  If the process
    dies the OS releases the lock, so stale attempts are detected safely without killing
    any unrelated process.  قفل كاتب حي واحد يُحتجز طول عمر التشغيل بما فيه التوقف المؤقت.
    """
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.fd = None

    def acquire(self):
        if self.fd is not None:
            return True
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b'\0')
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.fd = fd
            return True
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            return False

    def release(self):
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


# Checkpoint token ownership: shared authoritative registries across legacy adapters.
HELD_TOKEN_LOCKS = {}
HELD_TOKEN_PIDS = {}


def checkpoint_lock_guard_path(lock_path):
    return os.path.abspath(lock_path) + '.guard'


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def pid_is_alive(pid):
    """True when a process with this pid exists. On Windows os.kill(pid, 0) would
    TERMINATE the process, so the Win32 API is used instead; fail closed on doubt."""
    if not _is_int(pid) or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL('kernel32', use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            h = k32.OpenProcess(0x00100000 | 0x1000, False, int(pid))
            if not h:
                # ERROR_INVALID_PARAMETER is the reliable "no such process" result;
                # access denied and all other outcomes are treated as alive/unknown.
                return ctypes.get_last_error() != 87
            try:
                result = k32.WaitForSingleObject(h, 0)
                if result == 0x102:  # WAIT_TIMEOUT -> still active
                    return True
                if result == 0x0:  # WAIT_OBJECT_0 -> process has exited
                    return False
                return True  # WAIT_FAILED or any indeterminate result
            finally:
                k32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def read_lock_file(lp):
    try:
        with open(lp, 'rb') as f:
            raw = f.read()
    except OSError:
        return None, None
    if not raw:
        return {}, raw
    try:
        obj = json.loads(raw.decode('utf-8'))
    except Exception:
        return None, raw
    return (obj if isinstance(obj, dict) else None), raw


def lock_is_stale(lp, clock=time, pid_check=None):
    """A lock is stale ONLY when its recorded owner process is gone (or the file is a
    truly zero-byte creation-race leftover older than the grace interval). Nonempty
    unreadable, malformed, incomplete or ambiguous records are preserved; file age
    never steals a live owner's lock."""
    obj, raw = read_lock_file(lp)
    if raw is None:
        return False
    if raw == b'':
        try:
            return (clock.time() - os.path.getmtime(lp)) > 2.0
        except OSError:
            return False
    if not isinstance(obj, dict):
        return False
    pid = obj.get('pid')
    token = obj.get('token')
    if not _is_int(pid) or pid <= 0:
        return False
    if not isinstance(token, str) or not token:
        return False
    check = pid_check or pid_is_alive
    try:
        alive = check(pid)
    except Exception:
        return False
    if alive is not False:
        return False
    try:
        with open(lp, 'rb') as f:
            return f.read() == raw
    except OSError:
        return False


def write_lock_owner(lp, token):
    payload = json.dumps({'pid': os.getpid(), 'token': token}).encode('utf-8')
    fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    written = 0
    try:
        while written < len(payload):
            count = os.write(fd, payload[written:])
            if not isinstance(count, int) or count <= 0:
                raise OSError(errno.EIO, 'incomplete checkpoint lock owner write')
            written += count
    except BaseException:
        try:
            os.close(fd)
        except BaseException:
            pass
        try:
            os.remove(lp)
        except OSError:
            pass
        raise
    os.close(fd)
    HELD_TOKEN_LOCKS[lp] = token
    HELD_TOKEN_PIDS[lp] = os.getpid()


def _attempt_within_budget(deadline, clock, immediate):
    return deadline is None or immediate or clock.monotonic() < deadline


def try_acquire_under_guard(lp, token, stale_check, deadline=None, clock=time,
                            immediate=False):
    if not _attempt_within_budget(deadline, clock, immediate):
        return False
    try:
        write_lock_owner(lp, token)
        return True
    except FileExistsError:
        pass
    if not _attempt_within_budget(deadline, clock, immediate):
        return False
    if not stale_check(lp):
        return False
    if not _attempt_within_budget(deadline, clock, immediate):
        return False
    try:
        os.remove(lp)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    if not _attempt_within_budget(deadline, clock, immediate):
        return False
    try:
        write_lock_owner(lp, token)
        return True
    except FileExistsError:
        return False


def acquire_checkpoint_lock(lock_path, timeout, stale_check, clock=time):
    """Try to claim a checkpoint token lock until the monotonic timeout budget expires.

    Returns the acquisition token on success, or ``None`` when the budget expires or
    stale reclamation is still denied. The caller maps ``None`` to its domain error.
    """
    timeout_value = max(0.0, float(timeout))
    deadline = clock.monotonic() + timeout_value
    immediate_budget = timeout_value <= 0.0
    token = uuid.uuid4().hex
    guard = OwnershipGuard(checkpoint_lock_guard_path(lock_path))
    first = True
    while True:
        if guard.acquire(deadline=deadline, immediate=first and immediate_budget,
                         clock=clock):
            try:
                if try_acquire_under_guard(
                        lock_path, token, stale_check, deadline=deadline,
                        clock=clock, immediate=first and immediate_budget):
                    return token
            finally:
                guard.release()
        first = False
        if immediate_budget:
            return None
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return None
        clock.sleep(min(0.05, remaining))


def release_checkpoint_lock(lp, token=None, clock=time):
    """Remove the lock only on positive local ownership evidence.

    The current process must match the registered PID and acquisition token, an
    explicit token is only an additional check, and the on-disk PID/token must
    match under the stable guard before unlinking. Returns True when removed.
    """
    current_pid = os.getpid()
    registered_pid = HELD_TOKEN_PIDS.get(lp)
    registered_token = HELD_TOKEN_LOCKS.get(lp)
    if registered_pid != current_pid or not registered_token:
        return False
    expected = token if token is not None else registered_token
    if expected != registered_token:
        return False
    guard = OwnershipGuard(checkpoint_lock_guard_path(lp))
    if not guard.acquire(deadline=clock.monotonic() + 10.0, clock=clock):
        return False
    try:
        if (HELD_TOKEN_PIDS.get(lp) != current_pid
                or HELD_TOKEN_LOCKS.get(lp) != registered_token):
            return False
        obj, _raw = read_lock_file(lp)
        if not isinstance(obj, dict) or obj.get('token') != registered_token:
            return False
        disk_pid = obj.get('pid')
        if not _is_int(disk_pid) or disk_pid != current_pid:
            return False
        try:
            os.remove(lp)
        except OSError:
            return False
        if HELD_TOKEN_LOCKS.get(lp) == registered_token:
            HELD_TOKEN_LOCKS.pop(lp, None)
        if HELD_TOKEN_PIDS.get(lp) == current_pid:
            HELD_TOKEN_PIDS.pop(lp, None)
        return True
    finally:
        guard.release()
