"""Standard-library atomic publication mechanics shared by legacy entrypoints.

Provides best-effort and strict flush/fsync helpers, capped retry backoff and the
replace retry loop. Callers keep their own policies: attempt counts, transient
error classification, deadline handling and error mapping, temporary naming,
serialization bytes and newline rules, same-directory publication and cleanup
responsibilities. Standard library only, explicit paths, no import-time I/O.
"""
import os
import time


def flush_and_fsync(fh, strict=False):
    """Flush and fsync ``fh``; strict mode propagates OSError, otherwise best-effort."""
    if strict:
        fh.flush()
        os.fsync(fh.fileno())
        return
    try:
        fh.flush()
        os.fsync(fh.fileno())
    except OSError:
        pass


def backoff_delay(attempt, cap=0.05, deadline=None, clock=time):
    """Capped linear retry delay, bounded by an optional monotonic deadline."""
    delay = min(0.005 * (attempt + 1), cap)
    if deadline is not None:
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return None
        delay = min(delay, remaining)
    return delay


def replace_with_retry(tmp, path, *, attempts, transient, clock=time,
                       deadline=None, deadline_error=None, replace=None):
    """Replace ``path`` with ``tmp`` retrying only errors classified as transient.

    A supplied monotonic ``deadline`` is checked before every still-uncommitted
    attempt and after exhausted attempts; retry sleeps are bounded by the
    remaining budget and expiry raises ``deadline_error()``. A successful
    replacement counts as published even if the clock crosses the deadline
    during that attempt. Exhausting attempts with time left raises the original
    last error.
    """
    last = None
    for attempt in range(attempts):
        if deadline is not None and clock.monotonic() >= deadline:
            raise deadline_error()
        try:
            if replace is None:
                os.replace(tmp, path)
            else:
                replace(tmp, path)
            return
        except OSError as exc:
            if not transient(exc):
                raise
            last = exc
            delay = backoff_delay(attempt, deadline=deadline, clock=clock)
            if delay is None:
                raise deadline_error()
            clock.sleep(delay)
    if deadline is not None and clock.monotonic() >= deadline:
        raise deadline_error()
    raise last
