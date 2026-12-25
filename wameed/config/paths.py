"""Canonical repository, run-root, path and identifier rules for managed sessions.

This is a standard-library leaf module: it raises ``PathError`` with the legacy
domain exit code/message fields, and callers in the runtime map those failures to
their shared session error without creating a config-to-runtime dependency.
"""
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'scripts')
DEFAULT_RUNS_ROOT = os.path.join(REPO_ROOT, 'runs')
RUN_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
REQ_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,96}$')


class PathError(ValueError):
    """Invalid path or identifier carrying the legacy managed-session exit code."""

    def __init__(self, message, code=2):
        super().__init__(message)
        self.code = int(code)
        self.msg = message


def canonical_path(value, must_exist=False, repo_root=None):
    """Resolve a user path consistently from repo root, scripts/ and cwd."""
    if value is None:
        return None
    root = os.path.abspath(repo_root or REPO_ROOT)
    raw = os.path.expanduser(str(value))
    if os.path.isabs(raw):
        resolved = os.path.normpath(raw)
    else:
        candidates = [os.path.join(root, raw),
                      os.path.join(root, 'scripts', raw),
                      os.path.abspath(raw)]
        resolved = None
        for cand in candidates:
            if os.path.exists(cand):
                resolved = os.path.normpath(cand)
                break
        if resolved is None:
            resolved = os.path.normpath(os.path.join(root, raw))
    resolved = os.path.abspath(resolved)
    if must_exist and not os.path.exists(resolved):
        raise PathError('path does not exist: %s / المسار غير موجود' % resolved, 2)
    return resolved


def validate_run_id(run_id):
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id) or '..' in run_id:
        raise PathError('invalid run id %r / معرّف تشغيل غير صالح' % (run_id,), 2)
    return run_id


def validate_request_id(request_id):
    if not isinstance(request_id, str) or not REQ_ID_RE.match(request_id):
        raise PathError('invalid request id / معرّف طلب غير صالح', 2)
    return request_id


def runs_root_path(runs_root=None):
    root = runs_root or os.environ.get('WAMEED_RUNS_ROOT') or DEFAULT_RUNS_ROOT
    return os.path.abspath(root)


def run_path(runs_root, run_id):
    validate_run_id(run_id)
    root = os.path.abspath(runs_root_path(runs_root))
    cand = os.path.abspath(os.path.join(root, run_id))
    if os.path.dirname(cand) != root or not cand.startswith(root + os.sep):
        raise PathError('run path escapes the runs root / مسار التشغيل خارج جذر التشغيل', 2)
    return cand
