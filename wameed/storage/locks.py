"""Short-lived standard-library exclusion guards for storage transitions.

The guard is backed by a stable OS byte-range lock file that is never unlinked.
It serializes cooperating processes and threads on the same normalized path and is
automatically released by the operating system when its owner process dies.
"""
import os
import threading
import time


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
            while True:
                if self._try_os_lock():
                    return True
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
