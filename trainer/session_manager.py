"""Shared managed-training session state, control channel and progress reporting.

Shared by trainer/train_pretrain.py and trainer/train_full_sft.py.  This module is
import-safe: it only imports the standard library, so importing it never loads torch,
datasets or any checkpoint backend.  Checkpoint integrity and generation verification stay
in trainer/trainer_utils.py; this module only manages session identity, the live-writer
lock, durable control requests/acknowledgements, persistent status/metrics and progress.
مدير الجلسات المشترك للتدريب المُدار: هوية التشغيل، قفل الكاتب الواحد، قناة التحكم،
والحالة والتقدم. لا يحتوي منطق سلامة نقاط الاستئناف.
"""
import atexit
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'scripts')
DEFAULT_RUNS_ROOT = os.path.join(REPO_ROOT, 'runs')
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from wameed.storage.locks import RunLock  # noqa: E402
from wameed.storage.atomic import (  # noqa: E402
    backoff_delay, flush_and_fsync, replace_with_retry,
)
from wameed.storage.integrity import sha256_file  # noqa: E402

RUN_SCHEMA = 'wameed.run.v1'
STATUS_SCHEMA = 'wameed.status.v1'
REQUEST_SCHEMA = 'wameed.request.v1'
ACK_SCHEMA = 'wameed.ack.v1'
METRIC_SCHEMA = 'wameed.metric.v1'
RESTART_OPERATION = 'resume_restart'
RUN_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
REQ_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,96}$')
COMMANDS = ('save', 'pause', 'resume', 'stop')
ACTIVE_STATES = ('starting', 'running', 'stopping', 'paused')
TERMINAL_STATES = ('completed', 'stopped', 'failed', 'interrupted')
TERMINAL_ACK_STATUSES = ('applied', 'rejected', 'error')
UNRESOLVED_EXIT = 13
ADMISSION_EXPIRED_EXIT = 14
# Control-channel retention and admission policy:
# - At most MAX_OUTSTANDING_NONSTOP requests without a terminal acknowledgement are
#   admitted; stop requests are always admissible so an operator can always stop.
# - Only settled history (a request paired with a terminal acknowledgement) beyond the
#   newest CONTROL_HISTORY_RETAIN pairs is pruned, oldest first. Unread requests,
#   unresolved (accepted/pending) acknowledgements and in-flight .tmp writes are never
#   pruned. Evicted settled ids are no longer replayable; retained duplicate ids return
#   the stored request/ack while stale-attempt requests are always rejected, never replayed.
CONTROL_HISTORY_RETAIN = 128
MAX_OUTSTANDING_NONSTOP = 64
PORTABLE_TOKEN = ''


class SessionError(RuntimeError):
    """Concise managed-session error carrying a non-zero process exit code."""
    def __init__(self, message, code=12):
        super().__init__(message)
        self.code = int(code)
        self.msg = message


class AdmissionExpired(SessionError):
    """The command deadline expired before durable admission; nothing was queued."""
    def __init__(self, run_id=None, command=None, request_id=None, target_attempt=None,
                 reason=None):
        reason = reason or ('command deadline expired before admission; nothing was queued / '
                            'انتهت مهلة الأمر قبل القبول ولم يُرتَّب أي طلب')
        super().__init__(reason, ADMISSION_EXPIRED_EXIT)
        self.payload = {
            'schema': ACK_SCHEMA, 'run_id': run_id, 'command': command,
            'request_id': request_id, 'target_attempt': target_attempt,
            'attempt_id': target_attempt,
            'status': 'expired_before_admission',
            'admitted': False, 'queued': False, 'unresolved': False,
            'reason': reason,
        }


class _ControlLockDeadline(RuntimeError):
    """Internal signal that a caller-supplied deadline expired while acquiring the control lock."""


class _PublicationDeadline(RuntimeError):
    """Internal signal that a deadline expired before a request file was published."""


def utc_now_iso():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def _fsync_file(fh):
    flush_and_fsync(fh)


def atomic_replace(tmp, path, deadline=None):
    """os.replace with bounded retries for transient Windows sharing violations.

    On Windows a concurrent status/watch reader can briefly hold the destination open;
    MoveFileEx then fails with access/sharing errors even though the rename is valid.
    Retrying the same replace keeps the write atomic and prevents a transient reader from
    failing the training loop.  When ``deadline`` is supplied, the remaining budget is
    checked immediately before every still-uncommitted replace attempt and retry sleeps
    are bounded by that remaining time; a successful replace always counts as published.
    / إعادة محاولة الاستبدال الذري عند تعارض قفل ويندوز المؤقت
    """
    def transient(exc):
        return isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32)

    return replace_with_retry(
        tmp, path, attempts=50, transient=transient, clock=time,
        deadline=deadline, deadline_error=_PublicationDeadline,
        replace=lambda src, dst: os.replace(src, dst))


def _atomic_write_json_before_deadline(path, payload, deadline):
    """Prepare and fsync JSON, then publish it only before ``deadline``.

    The admission point is the first successful ``os.replace`` onto ``path``.  The
    temporary file is prepared first; the shared deadline is rechecked after that
    preparation and immediately before each still-uncommitted replace attempt.
    Expiry raises ``_PublicationDeadline`` after removing only this call's temporary
    file, leaving any existing published request untouched for the caller to reconcile.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = '%s.%s.%s.tmp' % (path, os.getpid(), uuid.uuid4().hex[:8])
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode('utf-8')
    try:
        with open(tmp, 'wb') as fh:
            fh.write(data)
            _fsync_file(fh)
        if time.monotonic() >= deadline:
            raise _PublicationDeadline()
        atomic_replace(tmp, path, deadline=deadline)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return path


def atomic_write_json(path, payload):
    """Write JSON atomically in the same directory (tmp + fsync + replace)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = '%s.%s.%s.tmp' % (path, os.getpid(), uuid.uuid4().hex[:8])
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode('utf-8')
    try:
        with open(tmp, 'wb') as fh:
            fh.write(data)
            _fsync_file(fh)
        atomic_replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return path


def read_json(path, default=None):
    """Read JSON tolerating transient Windows sharing locks during atomic replace.

    Only transient access/sharing errors are retried briefly; missing files and invalid
    JSON still fall back to the default immediately. / قراءة JSON مع تحمّل أقفال ويندوز المؤقتة
    """
    for attempt in range(50):
        try:
            with open(path, 'r', encoding='utf-8') as fh:
                return json.load(fh)
        except ValueError:
            return default
        except OSError as exc:
            transient = os.name == 'nt' and (
                isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33))
            if not transient:
                return default
            time.sleep(backoff_delay(attempt, clock=time))
    return default


def file_identity(path):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        return None
    return {'path': path, 'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}


def directory_identity(path, names=None):
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return None
    files = []
    if names is None:
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isfile(full):
                files.append(file_identity(full))
    else:
        for name in names:
            full = os.path.join(path, name)
            if os.path.isfile(full):
                files.append(file_identity(full))
    blob = json.dumps([{'sha256': f['sha256'], 'bytes': f['bytes'],
                        'name': os.path.basename(f['path'])} for f in files],
                      sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return {'path': path, 'files': files,
            'sha256': hashlib.sha256(blob.encode('utf-8')).hexdigest()}


def count_data_rows(path):
    n = 0
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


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
        raise SessionError('path does not exist: %s / المسار غير موجود' % resolved, 2)
    return resolved


def validate_run_id(run_id):
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id) or '..' in run_id:
        raise SessionError('invalid run id %r / معرّف تشغيل غير صالح' % (run_id,), 2)
    return run_id


def validate_request_id(request_id):
    if not isinstance(request_id, str) or not REQ_ID_RE.match(request_id):
        raise SessionError('invalid request id / معرّف طلب غير صالح', 2)
    return request_id


def runs_root_path(runs_root=None):
    root = runs_root or os.environ.get('WAMEED_RUNS_ROOT') or DEFAULT_RUNS_ROOT
    return os.path.abspath(root)


def run_path(runs_root, run_id):
    validate_run_id(run_id)
    root = os.path.abspath(runs_root_path(runs_root))
    cand = os.path.abspath(os.path.join(root, run_id))
    if os.path.dirname(cand) != root or not cand.startswith(root + os.sep):
        raise SessionError('run path escapes the runs root / مسار التشغيل خارج جذر التشغيل', 2)
    return cand


def new_run_id():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    return 'run-%s-%s' % (stamp, uuid.uuid4().hex[:8])


def new_attempt_id():
    return 'att-%s-%s' % (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'), uuid.uuid4().hex[:10])


def lock_probe(path):
    """Return True when no writer currently holds the lock (probe then release)."""
    lock = RunLock(path)
    ok = lock.acquire()
    if ok:
        lock.release()
    return ok


def run_layout(run_dir):
    return {
        'run_dir': run_dir,
        'run_json': os.path.join(run_dir, 'run.json'),
        'status_json': os.path.join(run_dir, 'status.json'),
        'metrics_jsonl': os.path.join(run_dir, 'metrics.jsonl'),
        'logs_dir': os.path.join(run_dir, 'logs'),
        'checkpoints_dir': os.path.join(run_dir, 'checkpoints'),
        'exports_dir': os.path.join(run_dir, 'exports'),
        'control_dir': os.path.join(run_dir, 'control'),
        'requests_dir': os.path.join(run_dir, 'control', 'requests'),
        'acks_dir': os.path.join(run_dir, 'control', 'acks'),
        'writer_lock': os.path.join(run_dir, 'writer.lock'),
        'writer_json': os.path.join(run_dir, 'writer.json'),
    }


def _reserve_run_directory(runs_root, run_id=None):
    """Exclusively reserve a new empty run directory before any metadata is published."""
    root = os.path.abspath(runs_root_path(runs_root))
    os.makedirs(root, exist_ok=True)
    run_id = validate_run_id(run_id or new_run_id())
    rdir = run_path(root, run_id)
    try:
        os.mkdir(rdir)
    except FileExistsError:
        raise SessionError('run id already exists: %s / معرّف التشغيل موجود' % run_id, 2)
    return run_id, rdir


def _create_run_layout(rdir):
    layout = run_layout(rdir)
    for key in ('logs_dir', 'checkpoints_dir', 'exports_dir', 'requests_dir', 'acks_dir'):
        os.makedirs(layout[key], exist_ok=True)
    return layout


def _publish_run_metadata(rdir, run_id, run_payload):
    layout = run_layout(rdir)
    payload = dict(run_payload)
    payload.update({'schema': RUN_SCHEMA, 'run_id': run_id, 'session_id': run_id,
                    'created_at': utc_now_iso()})
    atomic_write_json(layout['run_json'], payload)
    with open(layout['metrics_jsonl'], 'a', encoding='utf-8'):
        pass
    return payload


def _unwind_reserved_run(rdir, lock_path=None):
    """Remove only the known reservation resources created by this launch."""
    layout = run_layout(rdir)
    for key in ('run_json', 'status_json', 'metrics_jsonl'):
        try:
            os.remove(layout[key])
        except OSError:
            pass
    if lock_path:
        try:
            os.remove(lock_path)
        except OSError:
            pass
    for key in ('requests_dir', 'acks_dir', 'control_dir', 'logs_dir',
                'checkpoints_dir', 'exports_dir'):
        try:
            os.rmdir(layout[key])
        except OSError:
            pass
    try:
        os.rmdir(rdir)
    except OSError:
        pass


def create_run(runs_root, run_payload, run_id=None):
    """Create runs/<run_id>/ with immutable run.json and required subdirectories."""
    run_id, rdir = _reserve_run_directory(runs_root, run_id)
    _create_run_layout(rdir)
    payload = _publish_run_metadata(rdir, run_id, run_payload)
    return run_id, rdir, payload


def create_initial_run(runs_root, run_payload, run_id=None, initial_status=None):
    """Reserve, lock and publish a new run before launch or readiness checks.

    The spawn lock is acquired while the directory is still empty and held until the
    caller finishes its launch/readiness decision.  A failed initial acquisition fails
    closed without launching, writing metadata/status, deleting or releasing a foreign
    lock. / حجز التشغيل الأولي وقفله قبل نشر البيانات الوصفية
    """
    run_id, rdir = _reserve_run_directory(runs_root, run_id)
    lock_path = os.path.join(rdir, 'control', 'spawn.lock')
    spawn_lock = RunLock(lock_path)
    try:
        acquired = spawn_lock.acquire()
    except BaseException:
        try:
            os.rmdir(rdir)
        except OSError:
            pass
        raise
    if not acquired:
        try:
            os.rmdir(rdir)
        except OSError:
            pass
        raise SessionError('another resume/start is already in progress / عملية بدء أخرى جارية', 12)
    try:
        _create_run_layout(rdir)
        payload = _publish_run_metadata(rdir, run_id, run_payload)
        if initial_status is not None:
            write_status(runs_root, run_id, initial_status)
        return run_id, rdir, payload, spawn_lock
    except BaseException:
        try:
            spawn_lock.release()
        except Exception:
            pass
        _unwind_reserved_run(rdir, lock_path)
        raise


def load_run(runs_root, run_id):
    rdir = run_path(runs_root, run_id)
    run = read_json(os.path.join(rdir, 'run.json'))
    if not isinstance(run, dict) or run.get('schema') != RUN_SCHEMA:
        raise SessionError('run %s has no valid immutable run.json / ملف التشغيل غير صالح' % run_id, 2)
    if run.get('run_id') != run_id or run.get('session_id') != run_id:
        raise SessionError('run identity mismatch for %s / هوية التشغيل غير متطابقة' % run_id, 2)
    return run


def load_status(runs_root, run_id):
    rdir = run_path(runs_root, run_id)
    status = read_json(os.path.join(rdir, 'status.json'))
    if not isinstance(status, dict):
        status = {'schema': STATUS_SCHEMA, 'run_id': run_id, 'state': 'unknown',
                  'attempt_id': None, 'last_status_update': None}
    return status


def write_status(runs_root, run_id, status):
    rdir = run_path(runs_root, run_id)
    payload = dict(status)
    payload['schema'] = STATUS_SCHEMA
    payload['run_id'] = run_id
    atomic_write_json(os.path.join(rdir, 'status.json'), payload)
    return payload


def list_runs(runs_root=None):
    root = os.path.abspath(runs_root_path(runs_root))
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        if not RUN_ID_RE.match(name):
            continue
        rdir = os.path.join(root, name)
        if not os.path.isdir(rdir):
            continue
        run = read_json(os.path.join(rdir, 'run.json'))
        status = read_json(os.path.join(rdir, 'status.json'), {}) or {}
        if not isinstance(run, dict):
            continue
        out.append({
            'run_id': name, 'stage': run.get('stage'),
            'state': status.get('state', 'starting'),
            'attempt_id': status.get('attempt_id'),
            'epoch': status.get('epoch'), 'batch': status.get('batch'),
            'global_completed_batches': status.get('global_completed_batches'),
            'remaining_batches': status.get('remaining_batches'),
            'last_verified_save': status.get('last_verified_save'),
            'last_status_update': status.get('last_status_update'),
            'published_completion': bool(status.get('published_completion')),
        })
    return out


# ---------------------------------------------------------------------------
# Bounded local file control channel
# ---------------------------------------------------------------------------
_CONTROL_LOCKS = {}
_CONTROL_LOCKS_GUARD = threading.Lock()
_CONTROL_LOCAL = threading.local()


def _thread_control_rlock(path):
    with _CONTROL_LOCKS_GUARD:
        lock = _CONTROL_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _CONTROL_LOCKS[path] = lock
        return lock


class _ControlLock:
    """Reentrant (same thread) + inter-process lock serialising control admission."""

    def __init__(self, run_dir, deadline=None):
        self.path = os.path.abspath(run_dir)
        self.file = os.path.join(run_layout(self.path)['control_dir'], 'control.lock')
        self.rlock = _thread_control_rlock(self.path)
        self.deadline = deadline
        self.os_lock = None
        self.acquired_os = False
        self.acquired_thread = False

    def _remaining(self):
        return self.deadline - time.monotonic() if self.deadline is not None else None

    def __enter__(self):
        remaining = self._remaining()
        if remaining is not None:
            if remaining <= 0:
                raise _ControlLockDeadline()
            if not self.rlock.acquire(timeout=remaining):
                raise _ControlLockDeadline()
        else:
            self.rlock.acquire()
        self.acquired_thread = True
        try:
            counts = getattr(_CONTROL_LOCAL, 'depths', None)
            if counts is None:
                counts = {}
            depth = counts.get(self.path, 0)
            if depth == 0:
                os.makedirs(os.path.dirname(self.file), exist_ok=True)
                lock = RunLock(self.file)
                limit = self.deadline if self.deadline is not None else time.monotonic() + 10.0
                while True:
                    if self.deadline is not None and time.monotonic() >= limit:
                        raise _ControlLockDeadline()
                    if lock.acquire():
                        self.os_lock = lock
                        self.acquired_os = True
                        break
                    remaining = limit - time.monotonic()
                    if self.deadline is not None:
                        if remaining <= 0:
                            raise _ControlLockDeadline()
                        time.sleep(min(0.01, remaining))
                    else:
                        if remaining <= 0:
                            raise SessionError('control channel lock timed out / انتهت مهلة قفل التحكم', 12)
                        time.sleep(min(0.01, remaining))
                if self.deadline is not None and time.monotonic() >= limit:
                    raise _ControlLockDeadline()
            counts[self.path] = depth + 1
            _CONTROL_LOCAL.depths = counts
            return self
        except BaseException:
            if self.acquired_os:
                self.acquired_os = False
                lock, self.os_lock = self.os_lock, None
                try:
                    lock.release()
                except Exception:
                    pass
            if self.acquired_thread:
                self.acquired_thread = False
                self.rlock.release()
            raise

    def __exit__(self, *exc):
        counts = getattr(_CONTROL_LOCAL, 'depths', {})
        depth = counts.get(self.path, 1) - 1
        if depth <= 0:
            counts.pop(self.path, None)
            if self.acquired_os:
                self.os_lock.release()
                self.acquired_os = False
        else:
            counts[self.path] = depth
        if self.acquired_thread:
            self.rlock.release()
            self.acquired_thread = False
        return False


def _ack_is_terminal(ack):
    return isinstance(ack, dict) and ack.get('status') in TERMINAL_ACK_STATUSES


def _prune_control_history_locked(run_dir, retain=CONTROL_HISTORY_RETAIN):
    """Remove only oldest settled (request + terminal ack) pairs beyond retention.

    Unread requests, unresolved acknowledgements and temporary atomic-write files are
    deliberately ignored so pressure can never silently discard operator work.
    """
    layout = run_layout(run_dir)
    requests, acks = layout['requests_dir'], layout['acks_dir']
    try:
        names = os.listdir(requests)
    except OSError:
        return []
    settled = []
    for name in names:
        if not name.endswith('.json') or name.endswith('.tmp'):
            continue
        rid = name[:-5]
        if not REQ_ID_RE.match(rid):
            continue
        req_path = os.path.join(requests, name)
        ack_path = os.path.join(acks, name)
        ack = read_json(ack_path)
        if not _ack_is_terminal(ack):
            continue
        try:
            mtime = os.stat(req_path).st_mtime_ns
        except OSError:
            continue
        settled.append((mtime, rid))
    settled.sort(reverse=True)
    removed = []
    for _mtime, rid in settled[max(0, int(retain)):]:
        req_path = os.path.join(requests, rid + '.json')
        ack_path = os.path.join(acks, rid + '.json')
        try:
            os.remove(req_path)
        except OSError:
            continue
        try:
            os.remove(ack_path)
        except OSError:
            pass
        removed.append(rid)
    return removed


def _outstanding_nonstop_locked(run_dir):
    layout = run_layout(run_dir)
    requests, acks = layout['requests_dir'], layout['acks_dir']
    try:
        names = os.listdir(requests)
    except OSError:
        return 0
    count = 0
    for name in names:
        if not name.endswith('.json') or name.endswith('.tmp'):
            continue
        stem = name[:-5]
        if not REQ_ID_RE.match(stem):
            count += 1
            continue
        ack = read_json(os.path.join(acks, name))
        if _ack_is_terminal(ack):
            continue
        req = read_json(os.path.join(requests, name))
        if isinstance(req, dict) and req.get('command') == 'stop':
            continue
        count += 1
    return count


def _existing_admission(layout, req, command, run_id, target_attempt, req_id):
    """Return an already-admitted matching request/replay, None, or raise a conflict."""
    req_path = os.path.join(layout['requests_dir'], req_id + '.json')
    if os.path.exists(req_path):
        existing = read_json(req_path)
        if isinstance(existing, dict) and existing.get('request_id') == req_id:
            same = (existing.get('command') == command and existing.get('run_id') == run_id
                    and existing.get('target_attempt') == target_attempt)
            if same:
                return existing
            raise SessionError('request id collision for another command/target / تعارض معرف الطلب', 2)
        raise SessionError('request id collision / تعارض معرف الطلب', 2)
    existing_ack = read_json(os.path.join(layout['acks_dir'], req_id + '.json'))
    if isinstance(existing_ack, dict):
        same = (existing_ack.get('command') == command
                and existing_ack.get('target_attempt') == target_attempt)
        if not same:
            raise SessionError('request id collision for another command/target / تعارض معرف الطلب', 2)
        # A settled request without its request file must never replay its action.
        replay = dict(req)
        replay['requested_at'] = existing_ack.get('acknowledged_at') or req['requested_at']
        replay['replayed_ack_status'] = existing_ack.get('status')
        return replay
    return None


def create_request(run_dir, run_id, command, target_attempt, request_id=None, extra=None,
                   deadline=None):
    if command not in COMMANDS:
        raise SessionError('unknown control command %r / أمر تحكم غير معروف' % (command,), 2)
    req_id = validate_request_id(request_id or uuid.uuid4().hex)
    layout = run_layout(run_dir)
    req = {
        'schema': REQUEST_SCHEMA, 'request_id': req_id, 'run_id': run_id,
        'command': command, 'target_attempt': target_attempt,
        'requested_at': utc_now_iso(), 'requested_wall_time': time.time(),
    }
    if extra:
        req.update(extra)
    path = os.path.join(layout['requests_dir'], req_id + '.json')
    if deadline is not None and time.monotonic() >= deadline:
        existing = _existing_admission(layout, req, command, run_id, target_attempt, req_id)
        if existing is not None:
            return existing
        raise AdmissionExpired(run_id=run_id, command=command, request_id=request_id,
                               target_attempt=target_attempt)
    try:
        with _ControlLock(run_dir, deadline=deadline):
            existing = _existing_admission(layout, req, command, run_id, target_attempt, req_id)
            if existing is not None:
                return existing
            if deadline is not None and time.monotonic() >= deadline:
                raise AdmissionExpired(run_id=run_id, command=command, request_id=request_id,
                                       target_attempt=target_attempt)
            status = read_json(layout['status_json'])
            if isinstance(status, dict) and status.get('state') in TERMINAL_STATES:
                raise SessionError('run %s is %s; control requests are closed / التشغيل منتهٍ'
                                   % (run_id, status.get('state')), 2)
            if command != 'stop' and _outstanding_nonstop_locked(run_dir) >= MAX_OUTSTANDING_NONSTOP:
                raise SessionError(
                    'control admission limit reached (%d outstanding non-stop requests); '
                    'stop is always accepted / حد قناة التحكم ممتلئ والإيقاف مقبول دائمًا'
                    % MAX_OUTSTANDING_NONSTOP, 2)
            os.makedirs(layout['requests_dir'], exist_ok=True)
            if deadline is not None and time.monotonic() >= deadline:
                # Admission point is the first irreversible publication below. Slow status
                # reads, outstanding scans or directory preparation may have consumed the
                # remaining budget; resolve a prior admission for this ID if one exists.
                existing = _existing_admission(layout, req, command, run_id, target_attempt, req_id)
                if existing is not None:
                    return existing
                raise AdmissionExpired(run_id=run_id, command=command, request_id=request_id,
                                       target_attempt=target_attempt)
            if deadline is None:
                atomic_write_json(path, req)
            else:
                try:
                    _atomic_write_json_before_deadline(path, req, deadline)
                except _PublicationDeadline:
                    # Expired before the first successful replace onto the request path:
                    # our own temporary file was removed; reconcile any existing match.
                    existing = _existing_admission(layout, req, command, run_id,
                                                   target_attempt, req_id)
                    if existing is not None:
                        return existing
                    raise AdmissionExpired(run_id=run_id, command=command,
                                           request_id=request_id,
                                           target_attempt=target_attempt)
            _prune_control_history_locked(run_dir)
            return req
    except _ControlLockDeadline:
        # Another caller may have admitted the same request id while this caller waited;
        # resolve that duplicate instead of claiming nothing was queued.
        existing = _existing_admission(layout, req, command, run_id, target_attempt, req_id)
        if existing is not None:
            return existing
        raise AdmissionExpired(run_id=run_id, command=command, request_id=request_id,
                               target_attempt=target_attempt)


def write_ack(run_dir, request_id, command, target_attempt, status, reason='', **fields):
    layout = run_layout(run_dir)
    with _ControlLock(run_dir):
        os.makedirs(layout['acks_dir'], exist_ok=True)
        ack = {
            'schema': ACK_SCHEMA, 'request_id': request_id, 'command': command,
            'target_attempt': target_attempt, 'status': status, 'reason': reason,
            'acknowledged_at': utc_now_iso(),
        }
        ack.update(fields)
        atomic_write_json(os.path.join(layout['acks_dir'], request_id + '.json'), ack)
        _prune_control_history_locked(run_dir)
        return ack


def reserve_restart_request(run_dir, run_id, request_id, target_attempt,
                            previous_attempt=None, extra=None, deadline=None):
    """Durably reserve a fresh restart operation for an explicit request id.

    The reservation binds the run, the resume command and the replacement attempt,
    and writes a non-terminal acknowledgement so the replacement writer never treats
    the start record as an actionable control request.  It is serialised by the
    control lock and returns before any process spawn or wait. / حجز عملية إعادة
    تشغيل صريحة قبل بدء العملية الجديدة
    """
    validate_run_id(run_id)
    req_id = validate_request_id(request_id)
    if not isinstance(target_attempt, str) or not target_attempt:
        raise SessionError('restart reservation requires a target attempt / محاولة مستهدفة مفقودة', 2)
    layout = run_layout(run_dir)
    req = {
        'schema': REQUEST_SCHEMA, 'request_id': req_id, 'run_id': run_id,
        'command': 'resume', 'target_attempt': target_attempt,
        'operation': RESTART_OPERATION,
        'requested_at': utc_now_iso(), 'requested_wall_time': time.time(),
    }
    if previous_attempt:
        req['previous_attempt'] = previous_attempt
    if extra:
        req.update(extra)
    req_path = os.path.join(layout['requests_dir'], req_id + '.json')
    ack_path = os.path.join(layout['acks_dir'], req_id + '.json')
    if deadline is not None and time.monotonic() >= deadline:
        if isinstance(read_json(req_path), dict) or isinstance(read_json(ack_path), dict):
            raise SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا' % req_id, 2)
        raise AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                               target_attempt=target_attempt)
    try:
        with _ControlLock(run_dir, deadline=deadline):
            if isinstance(read_json(req_path), dict) or isinstance(read_json(ack_path), dict):
                raise SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا' % req_id, 2)
            if deadline is not None and time.monotonic() >= deadline:
                raise AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                       target_attempt=target_attempt)
            status = read_json(layout['status_json'])
            if isinstance(status, dict) and status.get('state') == 'completed':
                raise SessionError('run %s is already completed; resume is refused / التشغيل مكتمل'
                                   % run_id, 2)
            ack = {
                'schema': ACK_SCHEMA, 'request_id': req_id, 'run_id': run_id,
                'command': 'resume', 'target_attempt': target_attempt,
                'attempt_id': target_attempt, 'operation': RESTART_OPERATION,
                'status': 'accepted', 'reason': '', 'ready': False, 'outcome': 'starting',
                'acknowledged_at': utc_now_iso(),
            }
            os.makedirs(layout['requests_dir'], exist_ok=True)
            os.makedirs(layout['acks_dir'], exist_ok=True)
            if deadline is not None and time.monotonic() >= deadline:
                # Admission point is the first durable write below; a slow status read or
                # directory preparation must not publish a late reservation (and once the
                # request is published both records are written without a late 14).
                if isinstance(read_json(req_path), dict) or isinstance(read_json(ack_path), dict):
                    raise SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا'
                                       % req_id, 2)
                raise AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                       target_attempt=target_attempt)
            if deadline is None:
                atomic_write_json(req_path, req)
            else:
                try:
                    _atomic_write_json_before_deadline(req_path, req, deadline)
                except _PublicationDeadline:
                    # Expired before the request reservation was published: only our own
                    # temporary file is removed and no ack is written for an unqueued request.
                    if isinstance(read_json(req_path), dict) or isinstance(read_json(ack_path), dict):
                        raise SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا'
                                           % req_id, 2)
                    raise AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                           target_attempt=target_attempt)
            # Once the request is published, finish the ack safely even if the deadline passed.
            atomic_write_json(ack_path, ack)
            _prune_control_history_locked(run_dir)
            return req, ack
    except _ControlLockDeadline:
        if isinstance(read_json(req_path), dict) or isinstance(read_json(ack_path), dict):
            raise SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا' % req_id, 2)
        raise AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                               target_attempt=target_attempt)


def settle_restart_request(run_dir, request_id, target_attempt, status, reason='', **fields):
    """Settle a reserved restart operation once; a late settle never overwrites evidence.

    Only the original binding (target attempt) can settle a pending reservation, and a
    terminal acknowledgement is returned unchanged. / تسوية إعادة التشغيل مرة واحدة
    """
    deadline = fields.pop('deadline', None)
    req_id = validate_request_id(request_id)
    if status not in TERMINAL_ACK_STATUSES:
        raise SessionError('restart settlement requires a terminal status / حالة تسوية غير نهائية', 2)
    layout = run_layout(run_dir)
    try:
        with _ControlLock(run_dir, deadline=deadline):
            ack_path = os.path.join(layout['acks_dir'], req_id + '.json')
            req_path = os.path.join(layout['requests_dir'], req_id + '.json')
            existing = read_json(ack_path)
            req = read_json(req_path)
            if not isinstance(existing, dict) and not isinstance(req, dict):
                return None
            if isinstance(existing, dict):
                if existing.get('status') in TERMINAL_ACK_STATUSES:
                    return existing
                if existing.get('target_attempt') != target_attempt:
                    return existing
            if isinstance(req, dict) and req.get('target_attempt') != target_attempt:
                return existing if isinstance(existing, dict) else None
            ack = {
                'schema': ACK_SCHEMA, 'request_id': req_id, 'command': 'resume',
                'target_attempt': target_attempt, 'attempt_id': target_attempt,
                'operation': RESTART_OPERATION, 'status': status, 'reason': reason,
                'acknowledged_at': utc_now_iso(),
            }
            if isinstance(req, dict) and req.get('run_id'):
                ack['run_id'] = req['run_id']
            if isinstance(existing, dict):
                for key in ('run_id', 'requested_at'):
                    if key in existing and key not in ack:
                        ack[key] = existing[key]
            ack.update(fields)
            os.makedirs(layout['acks_dir'], exist_ok=True)
            atomic_write_json(ack_path, ack)
            _prune_control_history_locked(run_dir)
            return ack
    except _ControlLockDeadline:
        return None


def read_ack(run_dir, request_id):
    validate_request_id(request_id)
    return read_json(os.path.join(run_layout(run_dir)['acks_dir'], request_id + '.json'))


def read_request(run_dir, request_id):
    validate_request_id(request_id)
    return read_json(os.path.join(run_layout(run_dir)['requests_dir'], request_id + '.json'))


def wait_for_ack(run_dir, request_id, timeout=120.0, poll=0.05, deadline=None):
    if deadline is None:
        deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        ack = read_ack(run_dir, request_id)
        if isinstance(ack, dict):
            return ack
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(poll, remaining))


def wait_for_terminal_ack(run_dir, request_id, deadline, poll=0.05):
    """Wait until a durable terminal acknowledgement exists or the shared deadline passes."""
    while True:
        ack = read_ack(run_dir, request_id)
        if isinstance(ack, dict) and ack.get('status') in TERMINAL_ACK_STATUSES:
            return ack
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ack if isinstance(ack, dict) else None
        time.sleep(min(poll, remaining))


def submit_command(runs_root, run_id, command, target_attempt=None, request_id=None,
                   timeout=120.0, deadline=None):
    """Write one unique request and wait for its durable acknowledgement."""
    if deadline is None:
        deadline = time.monotonic() + max(0.0, float(timeout))
    run = load_run(runs_root, run_id)
    rdir = run_path(runs_root, run_id)
    status = load_status(runs_root, run_id)
    if target_attempt is None:
        target_attempt = status.get('attempt_id')
    if not isinstance(target_attempt, str) or not target_attempt:
        raise SessionError('run %s has no live attempt to target / لا توجد محاولة حية' % run_id, 2)
    if request_id:
        validate_request_id(request_id)
        existing_ack = read_ack(rdir, request_id)
        if isinstance(existing_ack, dict):
            if existing_ack.get('command') != command or existing_ack.get('target_attempt') != target_attempt:
                raise SessionError('request id was already used for another command/target / معرف الطلب مستخدم سابقًا', 2)
            return existing_ack
        existing_req = read_request(rdir, request_id)
        if isinstance(existing_req, dict):
            if existing_req.get('command') != command or existing_req.get('run_id') != run_id \
                    or existing_req.get('target_attempt') != target_attempt:
                raise SessionError('request id collision for another command/target / تعارض معرف الطلب', 2)
            ack = wait_for_terminal_ack(rdir, request_id, deadline)
            if ack is None:
                return {'schema': ACK_SCHEMA, 'request_id': request_id, 'command': command,
                        'target_attempt': target_attempt, 'status': 'pending',
                        'reason': 'no acknowledgement yet / لم يصل إقرار بعد',
                        'request': existing_req}
            return ack
    req = create_request(rdir, run_id, command, target_attempt, request_id=request_id,
                         deadline=deadline)
    ack = wait_for_ack(rdir, req['request_id'], timeout=timeout, deadline=deadline)
    if ack is None:
        return {'schema': ACK_SCHEMA, 'request_id': req['request_id'], 'command': command,
                'target_attempt': target_attempt, 'status': 'pending',
                'reason': 'no acknowledgement yet / لم يصل إقرار بعد',
                'request': req}
    return ack


# ---------------------------------------------------------------------------
# Managed session used by both trainers
# ---------------------------------------------------------------------------
ENV_RUN_DIR = 'WAMEED_MANAGED_RUN_DIR'
ENV_RUN_ID = 'WAMEED_RUN_ID'
ENV_ATTEMPT_ID = 'WAMEED_ATTEMPT_ID'
ENV_RUNS_ROOT = 'WAMEED_RUNS_ROOT'
ENV_STAGE = 'WAMEED_SESSION_STAGE'

_PATH_KEYS = {'data_path', 'val_data_path', 'tokenizer_json', 'tokenizer_path',
              'save_dir', 'resume_dir', 'base_dir'}
_INT_KEYS = {'epochs', 'batch_size', 'num_workers', 'accumulation_steps', 'log_interval',
             'save_interval', 'hidden_size', 'num_hidden_layers', 'max_seq_len', 'seed',
             'use_moe', 'use_compile', 'allow_legacy_base', 'eval_interval'}
_FLOAT_KEYS = {'learning_rate', 'warmup_ratio', 'grad_clip'}
_BOOL_KEYS = {'use_wandb'}


def _norm_option(key, value):
    if key in _PATH_KEYS and value not in (None, ''):
        return os.path.normcase(os.path.abspath(str(value)))
    if key in _INT_KEYS:
        return int(value) if value is not None else None
    if key in _FLOAT_KEYS:
        return float(value) if value is not None else None
    if key in _BOOL_KEYS:
        return bool(value)
    if key == 'legacy_base_sha256':
        return (str(value or '')).strip().lower()
    return value


def validate_frozen_identities(run, args):
    """Reject training if data/tokenizer/validation content no longer matches run.json."""
    ids = run.get('identities') or {}
    data_id = ids.get('data') or {}
    if isinstance(data_id, dict) and data_id.get('sha256'):
        dp = getattr(args, 'data_path', None)
        if not dp or not os.path.isfile(dp):
            raise SessionError('training data path is missing for frozen run / بيانات التدريب مفقودة', 5)
        if os.path.getsize(dp) != data_id.get('bytes') or sha256_file(dp) != data_id['sha256']:
            raise SessionError('training data changed versus frozen run identity / تغيّرت بيانات التدريب', 5)
    tok = ids.get('tokenizer') or {}
    if isinstance(tok, dict):
        tj = tok.get('tokenizer_json')
        tjp = getattr(args, 'tokenizer_json', None)
        if isinstance(tj, dict) and tj.get('sha256'):
            if not tjp or not os.path.isfile(tjp) or os.path.getsize(tjp) != tj.get('bytes') \
                    or sha256_file(tjp) != tj['sha256']:
                raise SessionError('tokenizer json changed versus frozen run identity / تغيّر ملف المجزّئ', 5)
        td = tok.get('tokenizer_path')
        tdp = getattr(args, 'tokenizer_path', None)
        if isinstance(td, dict) and td.get('sha256'):
            cur = directory_identity(tdp) if tdp else None
            if not cur or cur.get('sha256') != td['sha256']:
                raise SessionError('tokenizer directory changed versus frozen run identity / تغيّر مجلد المجزّئ', 5)
    val = ids.get('validation')
    if isinstance(val, dict) and val.get('sha256'):
        vp = getattr(args, 'val_data_path', None)
        if not vp or not os.path.isfile(vp) or os.path.getsize(vp) != val.get('bytes') \
                or sha256_file(vp) != val['sha256']:
            raise SessionError('validation data changed versus frozen run identity / تغيّرت بيانات التحقق', 5)
    return True


def validate_args_against_run(run, args, stage):
    """Reject any conflicting override against the frozen run.json settings."""
    if run.get('stage') != stage:
        raise SessionError('managed run stage %r does not match trainer stage %r / مرحلة غير مطابقة'
                           % (run.get('stage'), stage), 2)
    frozen = run.get('trainer_options') or {}
    for key, expected in frozen.items():
        if key in ('from_resume', 'overwrite'):
            continue
        actual = getattr(args, key, None)
        if _norm_option(key, actual) != _norm_option(key, expected):
            raise SessionError('frozen setting mismatch for %s: run=%r now=%r / إعداد مجمّد غير مطابق'
                               % (key, expected, actual), 5)
    validate_frozen_identities(run, args)
    # Every output destination is contained in the managed run directory.
    rdir = os.path.abspath(run.get('paths', {}).get('run_dir', ''))
    for key in ('save_dir', 'resume_dir'):
        val = getattr(args, key, None)
        if val is None:
            raise SessionError('managed trainer requires --%s / مجلد مخرجات مفقود' % key, 2)
        cand = os.path.abspath(str(val))
        if not cand.startswith(rdir + os.sep):
            raise SessionError('managed --%s %s is outside the run directory / مجلد خارج التشغيل'
                               % (key, cand), 2)
    return True


class StopTraining(Exception):
    """Raised at a safe boundary after a cooperative stop was verified and acknowledged."""
    def __init__(self, reason='stop'):
        super().__init__(reason)
        self.reason = reason


class PausedResume(Exception):
    """Internal marker (not raised out of session)."""


def counters_from_checkpoint(payload):
    """Durable session counters from the committed resume payload.

    New payloads carry session_counters written with the generation. Legacy payloads
    without them fall back to the saved optimizer step count (successful updates) so a
    stale status.json counter is never trusted as durable progress.
    """
    raw = payload.get('session_counters') if isinstance(payload, dict) else None
    if isinstance(raw, dict):
        out = {}
        for key in ('optimizer_attempts', 'successful_updates'):
            val = raw.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                out[key] = val
        if len(out) == 2:
            return out
    best = None
    try:
        opt = payload.get('optimizer') if isinstance(payload, dict) else None
        state = opt.get('state') if isinstance(opt, dict) else None
        if isinstance(state, dict):
            for entry in state.values():
                if not isinstance(entry, dict) or 'step' not in entry:
                    continue
                val = entry['step']
                if hasattr(val, 'item'):
                    val = val.item()
                if isinstance(val, (int, float)) and not isinstance(val, bool) \
                        and math.isfinite(float(val)) and float(val).is_integer() and val >= 0:
                    iv = int(val)
                    best = iv if best is None else max(best, iv)
    except Exception:
        best = None
    if best is None:
        return None
    return {'optimizer_attempts': best, 'successful_updates': best}


class ManagedSession:
    FULL_HEARTBEAT_INTERVAL = 0.5
    STATUS_FLUSH_INTERVAL = 0.2
    STALE_THRESHOLD = 15.0

    def __init__(self, run_dir, run_id, attempt_id, stage):
        self.run_dir = os.path.abspath(run_dir)
        self.layout = run_layout(self.run_dir)
        self.run_id = validate_run_id(run_id)
        self.attempt_id = attempt_id
        self.stage = stage
        self.run = None
        self.lock = RunLock(self.layout['writer_lock'])
        self.signaled = 0
        self._signal_flag = False
        self.state = 'starting'
        self.args = None
        self.status = {'schema': STATUS_SCHEMA, 'run_id': self.run_id, 'state': 'starting',
                       'attempt_id': self.attempt_id, 'stage': self.stage}
        self._pending = {}          # request_id -> request dict
        self._seen = set()
        self._last_flush = 0.0
        self._last_heartbeat = 0.0
        self._active_offset = 0.0
        self._active_started = None
        self._paused_at = None
        self._last_save_pos = None
        self._last_save_global = 0
        self._plan_epochs = 0
        self._plan_iters = 0
        self._loss = None
        self._aux_loss = None
        self._lr = None
        self._validation_status = 'unavailable (no validation file)'
        self._start_epoch = 0
        self._start_step = 0
        self._start_global = 0
        self._closed = False
        self._acquired = False
        self._signal_installed = False
        self._deferred_stop_acks = []

    # ---- construction / environment ----
    @classmethod
    def from_env(cls, stage):
        rdir = os.environ.get(ENV_RUN_DIR)
        if not rdir:
            return None
        run_id = os.environ.get(ENV_RUN_ID)
        attempt_id = os.environ.get(ENV_ATTEMPT_ID)
        if not run_id or not attempt_id:
            raise SessionError('managed session environment is incomplete / بيئة الجلسة ناقصة', 2)
        env_stage = os.environ.get(ENV_STAGE)
        if env_stage and env_stage != stage:
            raise SessionError('managed session stage mismatch / مرحلة الجلسة غير مطابقة', 2)
        return cls(rdir, run_id, attempt_id, stage)

    def acquire(self, args):
        """Validate frozen run.json and acquire the single live-writer lock."""
        if os.environ.get('WORLD_SIZE') and int(os.environ.get('WORLD_SIZE', '1')) > 1:
            raise SessionError('managed runs reject multi-rank distributed training before writing / '
                               'التدريب الموزع غير مدعوم في الجلسات المُدارة', 2)
        self.args = args
        layout = self.layout
        run = read_json(layout['run_json'])
        if not isinstance(run, dict) or run.get('schema') != RUN_SCHEMA:
            raise SessionError('managed run has no valid immutable run.json / ملف التشغيل غير صالح', 2)
        if run.get('run_id') != self.run_id or run.get('session_id') != self.run_id:
            raise SessionError('managed run identity mismatch / هوية التشغيل غير متطابقة', 2)
        self.run = run
        validate_args_against_run(run, args, self.stage)
        old_status = read_json(layout['status_json'], {}) or {}
        if not self.lock.acquire():
            raise SessionError('another live writer already owns run %s / كاتب حي آخر يملك التشغيل'
                               % self.run_id, 12)
        self._acquired = True
        self.status = dict(old_status) if isinstance(old_status, dict) else {}
        self.status.update({
            'schema': STATUS_SCHEMA, 'run_id': self.run_id, 'stage': self.stage,
            'attempt_id': self.attempt_id, 'pid': os.getpid(), 'state': 'starting',
            'previous_attempt_id': old_status.get('attempt_id') if
            old_status.get('attempt_id') != self.attempt_id else old_status.get('previous_attempt_id'),
            'started_at': utc_now_iso(), 'last_status_update': utc_now_iso(),
            'last_status_update_unix': time.time(), 'error': None,
            'pending_request': None, 'pending_requests': [],
        })
        if old_status.get('attempt_id') and old_status.get('attempt_id') != self.attempt_id and \
                old_status.get('state') in ACTIVE_STATES:
            self.status['stale_attempt_replaced'] = old_status.get('attempt_id')
        self._active_offset = float(old_status.get('active_elapsed_seconds') or 0.0)
        self._active_started = time.monotonic()
        self._last_save_pos = None
        if isinstance(old_status.get('last_verified_save'), dict):
            pos = old_status['last_verified_save']
            if isinstance(pos.get('epoch'), int) and isinstance(pos.get('batch'), int):
                self._last_save_pos = (pos['epoch'], pos['batch'])
                self._last_save_global = pos.get('global_completed_batches', 0) or 0
        atomic_write_json(layout['writer_json'], {
            'schema': 'wameed.writer.v1', 'run_id': self.run_id,
            'attempt_id': self.attempt_id, 'pid': os.getpid(),
            'started_at': utc_now_iso()})
        self._install_signal()
        try:
            atexit.register(self._atexit_cleanup)
        except Exception:
            pass
        return self

    def _atexit_cleanup(self):
        if self._closed:
            return
        try:
            if self.state in ACTIVE_STATES:
                self.record_failure(RuntimeError('process exited before a terminal transition'))
            else:
                self.release()
        except Exception:
            pass

    def _install_signal(self):
        if self._signal_installed:
            return
        try:
            def _handler(signum, frame):
                self.signaled += 1
                self._signal_flag = True
            signal.signal(signal.SIGINT, _handler)
            self._signal_installed = True
        except Exception:
            pass

    # ---- time / derived state ----
    def active_elapsed(self):
        if self._active_started is None:
            return self._active_offset
        if self.state == 'paused' and self._paused_at is not None:
            return self._active_offset + max(0.0, self._paused_at - self._active_started)
        return self._active_offset + max(0.0, time.monotonic() - self._active_started)

    def _freeze_active(self):
        if self._active_started is not None:
            self._active_offset = self.active_elapsed()
        self._active_started = time.monotonic() if self.state != 'paused' else None

    @staticmethod
    def progress_numbers(epoch_index, step, epochs, iters):
        epochs, iters = int(epochs), int(iters)
        total = epochs * iters
        global_completed = int(epoch_index) * iters + int(step)
        remaining = max(total - global_completed, 0)
        overall = round(100.0 * global_completed / total, 1) if total else 0.0
        epoch_pct = round(100.0 * int(step) / iters, 1) if iters else 0.0
        return {
            'epoch': int(epoch_index) + 1, 'epochs': epochs,
            'batch': int(step), 'iters_per_epoch': iters,
            'total_batches': total, 'global_completed_batches': global_completed,
            'remaining_batches': remaining,
            'overall_percent': overall, 'epoch_percent': epoch_pct,
        }

    # ---- lifecycle ----
    def counters_snapshot(self):
        """Return durable attempt/update counters stored with a committed generation."""
        return {
            'optimizer_attempts': int(self.status.get('optimizer_attempts') or 0),
            'successful_updates': int(self.status.get('successful_updates') or 0),
        }

    def begin_training(self, epochs, iters, start_epoch, start_step, resume_position=None,
                       resume_gid=None, processed_total=None, counters=None):
        """Initialise confirmed running state. resume_position is the durable saved position."""
        self._plan_epochs, self._plan_iters = int(epochs), int(iters)
        total = self._plan_epochs * self._plan_iters
        self._start_epoch, self._start_step = int(start_epoch), int(start_step)
        durable_epoch, durable_step = (resume_position if resume_position else (start_epoch, start_step))
        self._last_save_pos = (int(durable_epoch), int(durable_step)) if resume_position else None
        self._last_save_global = int(durable_epoch) * self._plan_iters + int(durable_step)
        initial_global = int(start_epoch) * self._plan_iters + int(start_step)
        attempts = int(self.status.get('optimizer_attempts') or 0)
        updates = int(self.status.get('successful_updates') or 0)
        if isinstance(counters, dict):
            for key in ('optimizer_attempts', 'successful_updates'):
                val = counters.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    if key == 'optimizer_attempts':
                        attempts = val
                    else:
                        updates = val
        self.state = 'running'
        self._active_started = time.monotonic()
        self.status.update({
            'state': 'running', 'epochs': self._plan_epochs, 'iters_per_epoch': self._plan_iters,
            'total_batches': total, 'epoch': int(start_epoch) + 1, 'batch': int(start_step),
            'global_completed_batches': initial_global,
            'durable_completed_batches': self._last_save_global,
            'remaining_batches': max(total - initial_global, 0),
            'optimizer_attempts': attempts,
            'successful_updates': updates,
            'published_completion': False,
            'validation_loss': None,
            'validation_status': self._validation_status,
            'error': None,
        })
        if resume_position is not None:
            self.status['last_verified_save'] = {
                'epoch': int(durable_epoch), 'batch': int(durable_step),
                'global_completed_batches': self._last_save_global,
                'time': utc_now_iso(), 'gid': resume_gid,
            }
        if processed_total is None:
            processed_total = int(self.status.get('processed_batches_total') or 0)
        self.status['processed_batches_total'] = processed_total
        self.status['processed_batches_this_attempt'] = 0
        self._seen = set()
        self._pending = {}
        self._deferred_stop_acks = []
        self.status['pending_request'] = None
        self.status['pending_requests'] = []
        self._flush(force=True, derived=True)
        if self._acquired:
            # Readiness is established by real writer ownership plus persisted running
            # state; record it durably even if the submitting CLI already timed out.
            self._settle_own_restart('applied', '', ready=True,
                                     outcome='ready', state='running')
        return self.status

    def set_validation_status(self, status_text, loss=None):
        self._validation_status = status_text
        self.status['validation_status'] = status_text
        if loss is not None:
            self.status['validation_loss'] = float(loss)
        self._flush(force=True, derived=True)
        if loss is not None:
            # Record a validation point only when an evaluation actually ran; training
            # rows never inherit a stale validation value as a fabricated curve.
            self.append_metric({'event': 'validation', 'validation_loss': float(loss),
                                'validation_status': status_text})

    # ---- per-batch progress (cheap in memory, throttled durable writes) ----
    def on_batch(self, epoch, step, epochs, iters, loss=None, aux_loss=None, lr=None,
                 optimizer_attempt=None, update_applied=None, boundary=False, log=False):
        self._plan_epochs, self._plan_iters = int(epochs), int(iters)
        if loss is not None:
            self._loss = float(loss)
        if aux_loss is not None:
            self._aux_loss = float(aux_loss)
        if lr is not None:
            self._lr = float(lr)
        if optimizer_attempt:
            self.status['optimizer_attempts'] = int(self.status.get('optimizer_attempts') or 0) + 1
        if update_applied is True:
            self.status['successful_updates'] = int(self.status.get('successful_updates') or 0) + 1
        prog = self.progress_numbers(epoch, step, epochs, iters)
        self.status.update({
            'epoch': prog['epoch'], 'epochs': prog['epochs'],
            'batch': prog['batch'], 'iters_per_epoch': prog['iters_per_epoch'],
            'total_batches': prog['total_batches'],
            'global_completed_batches': prog['global_completed_batches'],
            'remaining_batches': prog['remaining_batches'],
            'training_loss': self._loss, 'aux_loss': self._aux_loss, 'lr': self._lr,
            'processed_batches_total': int(self.status.get('processed_batches_total') or 0) + 1,
            'processed_batches_this_attempt': int(self.status.get('processed_batches_this_attempt') or 0) + 1,
        })
        if boundary or log:
            self.append_metric()
        self._flush(force=bool(boundary), derived=True)

    def append_metric(self, extra=None):
        row = {
            'schema': METRIC_SCHEMA, 'run_id': self.run_id, 'attempt_id': self.attempt_id,
            'stage': self.stage, 'time': utc_now_iso(),
            'epoch': self.status.get('epoch'), 'batch': self.status.get('batch'),
            'global_completed_batches': self.status.get('global_completed_batches'),
            'durable_completed_batches': self.status.get('durable_completed_batches'),
            'remaining_batches': self.status.get('remaining_batches'),
            'optimizer_attempts': self.status.get('optimizer_attempts'),
            'successful_updates': self.status.get('successful_updates'),
            'training_loss': self._loss, 'aux_loss': self._aux_loss, 'lr': self._lr,
            'active_elapsed_seconds': round(self.active_elapsed(), 3),
        }
        if extra:
            row.update(extra)
        try:
            with open(self.layout['metrics_jsonl'], 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
                fh.flush()
        except OSError:
            pass
        return row

    # ---- save / transition state ----
    def _transition_record(self, command, request_ids=None, epoch=None, batch=None, **extra):
        rec = {
            'command': command, 'attempt_id': self.attempt_id,
            'request_ids': list(request_ids or []), 'at': utc_now_iso(),
        }
        if epoch is not None:
            rec['epoch'] = int(epoch)
        if batch is not None:
            rec['batch'] = int(batch)
        rec.update(extra)
        return rec

    def _set_transition(self, command, request_ids=None, epoch=None, batch=None, **extra):
        rec = self._transition_record(command, request_ids, epoch, batch, **extra)
        self.status['last_transition'] = rec
        return rec

    def _pending_status_fields(self):
        active = [{'request_id': r['request_id'], 'command': r['command']}
                  for r in self._pending.values()]
        self.status['pending_requests'] = active
        self.status['pending_request'] = active[0] if active else None
        return active

    def _record_last_save(self, save_info, reqs):
        if not reqs:
            return
        last_verified = self.status.get('last_verified_save')
        gid = save_info.get('gid') if isinstance(save_info, dict) else None
        if not gid and isinstance(last_verified, dict):
            gid = last_verified.get('gid')
        self.status['last_save'] = {
            'attempt_id': self.attempt_id,
            'request_ids': [r['request_id'] for r in reqs],
            'save': dict(save_info or {}), 'gid': gid,
            'at': utc_now_iso(),
        }

    def _write_save_acks(self, reqs, save_info):
        for req in reqs:
            write_ack(self.run_dir, req['request_id'], 'save', self.attempt_id,
                      'applied', '', save=save_info)

    def _defer_stop_ack(self, req, **fields):
        self._deferred_stop_acks.append((req['request_id'], dict(fields)))

    def _write_deferred_stop_acks(self):
        deferred, self._deferred_stop_acks = self._deferred_stop_acks, []
        for req_id, fields in deferred:
            write_ack(self.run_dir, req_id, 'stop', self.attempt_id,
                      'applied', '', **fields)

    def mark_verified_save(self, epoch, step, gid, time_text=None):
        global_pos = int(epoch) * self._plan_iters + int(step)
        self._last_save_pos = (int(epoch), int(step))
        self._last_save_global = global_pos
        self.status.update({
            'last_verified_save': {
                'epoch': int(epoch), 'batch': int(step),
                'global_completed_batches': global_pos,
                'time': time_text or utc_now_iso(), 'gid': gid,
            },
            'durable_completed_batches': global_pos,
        })
        self.append_metric({'event': 'verified_save', 'gid': gid})
        self._flush(force=True, derived=True)

    def has_verified_save_at(self, epoch, step):
        return self._last_save_pos == (int(epoch), int(step))

    def last_save_position(self):
        return self._last_save_pos

    def fail_save(self, exc, epoch=None, step=None):
        reason = '%s: %s' % (type(exc).__name__, exc)
        pending = list(self._pending.items())
        self._pending = {}
        self.state = 'failed'
        self.status.update({
            'state': 'failed', 'error': reason,
            'pending_request': None, 'pending_requests': [],
            'failed_at': utc_now_iso(),
        })
        self._set_transition('fail', [rid for rid, _r in pending],
                             epoch=epoch, batch=step, error=reason)
        with _ControlLock(self.run_dir):
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'attempt failed before request was processed: %s' % reason, status='error')
        for req_id, req in pending:
            write_ack(self.run_dir, req_id, req['command'], self.attempt_id,
                      'error', reason)
        return reason

    def _settle_unread_requests_locked(self, reason, status='rejected'):
        """Give every never-acknowledged request a terminal outcome at shutdown.

        Must be called while holding the control lock and after terminal status is
        persisted, so concurrent admission cannot slip a new request past the scan.
        """
        layout = self.layout
        try:
            names = sorted(os.listdir(layout['requests_dir']))
        except OSError:
            return []
        settled = []
        acks = layout['acks_dir']
        for name in names:
            if not name.endswith('.json') or name.endswith('.tmp'):
                continue
            stem = name[:-5]
            if os.path.exists(os.path.join(acks, name)):
                continue
            req = read_json(os.path.join(layout['requests_dir'], name))
            cmd = req.get('command') if isinstance(req, dict) and isinstance(req.get('command'), str) else 'unknown'
            target = req.get('target_attempt') if isinstance(req, dict) else None
            write_ack(self.run_dir, stem, cmd, target or self.attempt_id, status, reason)
            settled.append(stem)
        return settled

    def _settle_own_restart(self, status, reason='', **fields):
        """Persist the lifecycle outcome of an explicit restart reserved for this attempt.

        Called only while this session owns the real writer lock, at the lifecycle event
        (readiness, completion, failure) that establishes the startup result, so the
        outcome stays durable even when the submitting CLI has already timed out.  The
        settlement is once-only: a later stop, failure or attempt never rewrites a
        terminal acknowledgement, and current run state stays separate from it.
        حجز إعادة التشغيل الصريح يُسوّى مرة واحدة عند حدث دورة الحياة الفعلي
        """
        acks_dir = self.layout['acks_dir']
        try:
            names = sorted(os.listdir(acks_dir))
        except OSError:
            return []
        fields = dict(fields)
        fields.setdefault('state', self.state)
        fields.setdefault('pid', os.getpid())
        fields.setdefault('resumed', True)
        settled = []
        for name in names:
            if not name.endswith('.json') or name.endswith('.tmp'):
                continue
            stem = name[:-5]
            if not REQ_ID_RE.match(stem):
                continue
            ack = read_json(os.path.join(acks_dir, name))
            if not isinstance(ack, dict):
                continue
            if ack.get('status') in TERMINAL_ACK_STATUSES:
                continue
            if ack.get('operation') != RESTART_OPERATION:
                continue
            if ack.get('target_attempt') != self.attempt_id:
                continue
            if ack.get('run_id') not in (None, self.run_id):
                continue
            result = settle_restart_request(
                self.run_dir, stem, self.attempt_id, status, reason, **fields)
            if isinstance(result, dict):
                settled.append(result)
        return settled

    def _reject(self, req, reason):
        write_ack(self.run_dir, req['request_id'], req['command'], self.attempt_id,
                  'rejected', reason)

    def _accept(self, req):
        if req['request_id'] in self._seen:
            return False
        self._seen.add(req['request_id'])
        self._pending[req['request_id']] = req
        write_ack(self.run_dir, req['request_id'], req['command'], self.attempt_id,
                  'accepted', '')
        self._sync_pending_status()
        return True

    def _sync_pending_status(self):
        self._pending_status_fields()
        self._flush(force=True, derived=True)

    def poll_requests(self):
        """Cheaply poll the bounded local control channel every batch.

        Valid requests are acknowledged promptly here; actions are only taken later at a
        safe accumulation boundary. Invalid/stale/foreign/duplicate requests are durably
        rejected or ignored without touching training state.
        """
        if self._signal_flag:
            self._signal_flag = False
            # Map the first Ctrl+C to the same cooperative stop request.
            req_id = 'signal-' + uuid.uuid4().hex
            req = create_request(self.run_dir, self.run_id, 'stop', self.attempt_id,
                                 request_id=req_id, extra={'source': 'signal'})
            self._accept(req)
        req_dir = self.layout['requests_dir']
        try:
            names = sorted(os.listdir(req_dir))
        except OSError:
            names = []
        for name in names:
            if not name.endswith('.json'):
                continue
            stem = name[:-5]
            acks = self.layout['acks_dir']
            ack_path = os.path.join(acks, stem + '.json')
            if os.path.exists(ack_path):
                existing_ack = read_json(ack_path)
                # An old attempt's unresolved acknowledgement must be settled, never
                # replayed against this writer and never left pending forever.
                if isinstance(existing_ack, dict) \
                        and not _ack_is_terminal(existing_ack) \
                        and existing_ack.get('target_attempt') != self.attempt_id:
                    write_ack(self.run_dir, stem,
                              existing_ack.get('command') or 'unknown',
                              existing_ack.get('target_attempt'), 'rejected',
                              'stale command for another attempt')
                continue
            req = read_json(os.path.join(req_dir, name))
            if not isinstance(req, dict) or req.get('schema') != REQUEST_SCHEMA:
                write_ack(self.run_dir, stem, 'unknown', self.attempt_id, 'rejected',
                          'malformed control request')
                continue
            req_id = req.get('request_id')
            if req_id != stem or not REQ_ID_RE.match(str(req_id)):
                write_ack(self.run_dir, stem, str(req.get('command')), self.attempt_id,
                          'rejected', 'malformed request id')
                continue
            cmd = req.get('command')
            if cmd not in COMMANDS:
                self._reject(req, 'unknown command')
                continue
            if req.get('run_id') != self.run_id:
                self._reject(req, 'command targets another run')
                continue
            if req.get('target_attempt') != self.attempt_id:
                self._reject(req, 'stale command for another attempt')
                continue
            if self.state not in ('running', 'paused'):
                self._reject(req, 'run is not running or paused')
                continue
            if self._signal_flag and cmd == 'stop' and req.get('source') == 'signal':
                pass
            if cmd == 'resume' and self.state != 'paused':
                self._reject(req, 'run is not paused')
                continue
            if cmd == 'pause' and self.state == 'paused':
                self._reject(req, 'run is already paused')
                continue
            if cmd == 'pause' and any(r['command'] == 'stop' for r in self._pending.values()):
                self._reject(req, 'stop takes precedence over pause')
                continue
            if cmd == 'stop':
                # Stop supersedes an as-yet-unapplied pause.
                for pid, preq in list(self._pending.items()):
                    if preq['command'] == 'pause':
                        write_ack(self.run_dir, pid, 'pause', self.attempt_id, 'rejected',
                                  'stop takes precedence over pause')
                        self._pending.pop(pid, None)
            self._accept(req)
        return list(self._pending.values())

    def has_pending(self, *commands):
        return [r for r in self._pending.values() if r['command'] in commands]

    def apply_save_requests(self, save_info):
        saves = [req for req in self._pending.values() if req['command'] == 'save']
        for req in saves:
            self._pending.pop(req['request_id'], None)
        self._record_last_save(save_info, saves)
        self._sync_pending_status()
        self._write_save_acks(saves, save_info)

    def _verify_or_fail(self, verify_fn):
        if verify_fn is None:
            return True
        try:
            ok = verify_fn()
        except Exception as exc:
            ok = False
            self.fail_save(exc)
        return bool(ok)

    def _verified_gid(self):
        save = self.status.get('last_verified_save')
        return save.get('gid') if isinstance(save, dict) else None

    def _settle_stop_transition(self, epoch, step, stops, save_info, while_paused=False):
        """Persist the stopped transition, then expose non-stop acks.

        Stop applied acknowledgements are deliberately deferred until finish_stopped()
        has released the writer lock, so a successful stop CLI return guarantees an
        immediate explicit restart can acquire ownership.
        """
        pauses = self.has_pending('pause')
        resumes = self.has_pending('resume')
        saves = [req for req in self._pending.values() if req['command'] == 'save']
        rejected = [(req, 'stop takes precedence over pause') for req in pauses] + \
                   [(req, 'stop takes precedence over resume') for req in resumes]
        settled = list(stops) + [req for req, _reason in rejected] + saves
        for req in settled:
            self._pending.pop(req['request_id'], None)
        if while_paused:
            self._suspend_paused_clock()
        else:
            self._freeze_active()
        self.state = 'stopped'
        self.status.update({'state': 'stopped', 'published_completion': False})
        self._pending_status_fields()
        self._record_last_save(save_info, saves)
        extra = {}
        if while_paused:
            extra['while'] = 'paused'
        self._set_transition(
            'stop', [r['request_id'] for r in stops], epoch=epoch, batch=step,
            gid=self._verified_gid(),
            save_request_ids=[r['request_id'] for r in saves],
            rejected_request_ids=[r['request_id'] for r, _reason in rejected], **extra)
        self._flush(force=True, derived=True)
        self._write_save_acks(saves, save_info)
        for req, reason in rejected:
            write_ack(self.run_dir, req['request_id'], req['command'], self.attempt_id,
                      'rejected', reason)
        ack_fields = {'epoch': int(epoch), 'batch': int(step)}
        if while_paused:
            ack_fields['while'] = 'paused'
        for req in stops:
            self._defer_stop_ack(req, **ack_fields)

    def act_on_boundary(self, epoch, step, epochs, iters, verify_fn=None, terminal=False):
        """Apply pending pause/stop after the boundary save was verified.

        Raises StopTraining for a cooperative stop.  During pause this blocks with a
        heartbeat until resume or stop.  At the terminal boundary completion takes
        precedence so a terminal position is never left without publication by our own
        stop logic.
        """
        # A pause request that was superseded while acting is already rejected.
        stops = self.has_pending('stop')
        pauses = self.has_pending('pause')
        if terminal:
            # Leave stop/pause requests pending; finish_completed() rejects them
            # explicitly because the plan reached its terminal boundary first.
            self.apply_save_requests({'epoch': int(epoch), 'batch': int(step)})
            return 'complete'
        if stops:
            verified = self._verify_or_fail(verify_fn)
            if not verified:
                raise SessionError('cannot confirm stop: save verification failed / فشل التحقق من الحفظ', 10)
            self._settle_stop_transition(
                epoch, step, stops, {'epoch': int(epoch), 'batch': int(step)},
                while_paused=False)
            raise StopTraining('stop requested')
        if pauses:
            verified = self._verify_or_fail(verify_fn)
            if not verified:
                raise SessionError('cannot confirm pause: save verification failed / فشل التحقق من الحفظ', 10)
            save_info = {'epoch': int(epoch), 'batch': int(step)}
            saves = [req for req in self._pending.values() if req['command'] == 'save']
            for req in list(pauses) + saves:
                self._pending.pop(req['request_id'], None)
            self._freeze_pause()
            self.state = 'paused'
            self.status['state'] = 'paused'
            self.status['paused_at'] = utc_now_iso()
            self._paused_at = time.monotonic()
            self._pending_status_fields()
            self._record_last_save(save_info, saves)
            self._set_transition(
                'pause', [r['request_id'] for r in pauses], epoch=epoch, batch=step,
                gid=self._verified_gid(),
                save_request_ids=[r['request_id'] for r in saves])
            # Persist paused state with the attempt identity before exposing applied acks.
            self._flush(force=True, derived=True)
            for req in pauses:
                write_ack(self.run_dir, req['request_id'], 'pause', self.attempt_id,
                          'applied', '', epoch=int(epoch), batch=int(step))
            self._write_save_acks(saves, save_info)
            self._wait_while_paused(epoch, step, verify_fn)
        return 'continue'

    def _freeze_pause(self):
        if self._active_started is not None:
            self._active_offset += max(0.0, time.monotonic() - self._active_started)
        self._active_started = None
        self._paused_at = time.monotonic()

    def _wait_while_paused(self, epoch, step, verify_fn):
        last_hb = 0.0
        while True:
            self.poll_requests()
            stops = self.has_pending('stop')
            if stops:
                if not self._verify_or_fail(verify_fn):
                    raise SessionError('cannot confirm stop while paused: verification failed', 10)
                self._settle_stop_transition(
                    epoch, step, stops,
                    {'epoch': int(epoch), 'batch': int(step), 'reused': True},
                    while_paused=True)
                raise StopTraining('stop while paused')
            resumes = self.has_pending('resume')
            saves = self.has_pending('save')
            if saves:
                if not self._verify_or_fail(verify_fn):
                    raise SessionError('cannot confirm save while paused: verification failed', 10)
                self.apply_save_requests({'epoch': int(epoch), 'batch': int(step), 'reused': True})
            if resumes:
                for req in resumes:
                    self._pending.pop(req['request_id'], None)
                self._resume_paused_clock()
                self.state = 'running'
                self.status['state'] = 'running'
                self.status.pop('paused_at', None)
                self._pending_status_fields()
                self._set_transition(
                    'resume', [r['request_id'] for r in resumes],
                    epoch=epoch, batch=step, gid=self._verified_gid())
                # Persist the resumed state before exposing applied acknowledgements.
                self._flush(force=True, derived=True)
                for req in resumes:
                    write_ack(self.run_dir, req['request_id'], 'resume', self.attempt_id,
                              'applied', '', epoch=int(epoch), batch=int(step))
                return 'resume'
            now = time.monotonic()
            if now - last_hb >= self.FULL_HEARTBEAT_INTERVAL:
                self._flush(force=True, derived=True)
                last_hb = now
            time.sleep(0.05)

    def _suspend_paused_clock(self):
        if self._paused_at is not None:
            self._paused_at = None
        self._active_started = None

    def _resume_paused_clock(self):
        self._paused_at = None
        self._active_started = time.monotonic()

    def finish_completed(self, publication=None):
        pending = list(self._pending.items())
        self._pending = {}
        rejected = [(req, 'plan completed at terminal boundary before %s took effect' % req['command'])
                    for _rid, req in pending if req['command'] in ('pause', 'stop')]
        saves = [req for _rid, req in pending if req['command'] == 'save']
        self._record_last_save({}, saves)
        self._freeze_active()
        self.state = 'completed'
        self.status.update({
            'state': 'completed', 'published_completion': True,
            'publication': publication or {}, 'pending_request': None, 'pending_requests': [],
            'error': None, 'completed_at': utc_now_iso(),
        })
        self._set_transition('complete', [rid for rid, _req in pending],
                             gid=self._verified_gid())
        self.append_metric({'event': 'completed'})
        with _ControlLock(self.run_dir):
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'plan completed before request was processed')
            if self._acquired:
                self._settle_own_restart('applied', '', ready=True,
                                         outcome='completed', state='completed')
        self.release()
        for req in saves:
            write_ack(self.run_dir, req['request_id'], 'save', self.attempt_id, 'applied', '')
        for req, reason in rejected:
            write_ack(self.run_dir, req['request_id'], req['command'], self.attempt_id,
                      'rejected', reason)

    def finish_stopped(self):
        startup_pending = self._acquired and self.state == 'starting'
        self._suspend_paused_clock()
        self.state = 'stopped'
        self.status.update({'state': 'stopped', 'published_completion': False,
                            'pending_request': None, 'pending_requests': [],
                            'stopped_at': utc_now_iso()})
        last_transition = self.status.get('last_transition')
        if not isinstance(last_transition, dict) or last_transition.get('attempt_id') != self.attempt_id:
            self._set_transition('stop', gid=self._verified_gid())
        with _ControlLock(self.run_dir):
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'run stopped before request was processed')
            if startup_pending:
                self._settle_own_restart('error', 'attempt stopped before becoming ready',
                                         ready=False, outcome='stopped', state='stopped')
        self.release()
        self._write_deferred_stop_acks()

    def record_failure(self, exc):
        if not self._acquired and self.state == 'starting' and self.lock.fd is None:
            # Refused before owning the run (for example a managed multi-rank run):
            # write nothing into the run directory.
            return
        reason = '%s: %s' % (type(exc).__name__, exc)
        startup_pending = self._acquired and self.state == 'starting'
        if self.state == 'failed' and self.status.get('error'):
            # Preserve the original failure (e.g. the underlying save error) instead of
            # replacing it with a generic follow-up wrapper.
            reason = self.status['error']
        pending = list(self._pending.items())
        self._pending = {}
        self._suspend_paused_clock()
        self.state = 'failed'
        self.status.update({'state': 'failed', 'error': reason,
                            'pending_request': None, 'pending_requests': [],
                            'failed_at': utc_now_iso()})
        self._set_transition('fail', [rid for rid, _req in pending], error=reason)
        with _ControlLock(self.run_dir):
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'attempt failed before request was processed: %s' % reason, status='error')
            if startup_pending:
                self._settle_own_restart('error', reason, ready=False,
                                         outcome='failed', state='failed')
        self.release()
        for req_id, req in pending:
            write_ack(self.run_dir, req_id, req['command'], self.attempt_id, 'error', reason)

    def release(self):
        if self._closed:
            return
        self._closed = True
        try:
            atomic_write_json(self.layout['writer_json'], {
                'schema': 'wameed.writer.v1', 'run_id': self.run_id,
                'attempt_id': self.attempt_id, 'pid': os.getpid(),
                'released_at': utc_now_iso(), 'released': True})
        except OSError:
            pass
        self.lock.release()

    # ---- status / rendering ----
    def _derived(self):
        epochs = self._plan_epochs or int(self.status.get('epochs') or 0)
        iters = self._plan_iters or int(self.status.get('iters_per_epoch') or 0)
        epoch_idx = int(self.status.get('epoch') or 1) - 1
        step = int(self.status.get('batch') or 0)
        if epochs > 0 and iters > 0:
            prog = self.progress_numbers(max(epoch_idx, 0), step, epochs, iters)
        else:
            prog = {
                'total_batches': int(self.status.get('total_batches') or 0),
                'global_completed_batches': int(self.status.get('global_completed_batches') or 0),
                'remaining_batches': int(self.status.get('remaining_batches') or 0),
                'overall_percent': 0.0, 'epoch_percent': 0.0,
            }
        elapsed = self.active_elapsed()
        processed_total = int(self.status.get('processed_batches_total') or 0)
        rate = None
        if processed_total >= 2 and elapsed >= 0.05:
            rate = processed_total / elapsed
        remaining = int(prog.get('remaining_batches') or 0)
        eta = (remaining / rate) if (rate and rate > 0) else None
        wall = time.time()
        return {
            'overall_percent': prog.get('overall_percent'),
            'epoch_percent': prog.get('epoch_percent'),
            'total_batches': prog.get('total_batches'),
            'global_completed_batches': prog.get('global_completed_batches'),
            'remaining_batches': remaining,
            'active_elapsed_seconds': round(elapsed, 3),
            'throughput_batches_per_sec': round(rate, 4) if rate else None,
            'eta_seconds': round(eta, 2) if eta is not None else None,
            'eta_text': ('unknown' if eta is None else '%ds' % int(round(eta))),
            'last_status_update': self.status.get('last_status_update'),
            'last_status_update_unix': self.status.get('last_status_update_unix'),
            'last_status_age_seconds': round(wall - float(self.status.get('last_status_update_unix') or wall), 3),
            'stale': (self.state in ACTIVE_STATES and
                      wall - float(self.status.get('last_status_update_unix') or wall) >
                      self.STALE_THRESHOLD),
        }

    def _flush(self, force=False, derived=False):
        if self._closed:
            return dict(self.status)
        now = time.monotonic()
        if not force and now - self._last_flush < self.STATUS_FLUSH_INTERVAL:
            return self.status
        self._last_flush = now
        self.status['last_status_update'] = utc_now_iso()
        self.status['last_status_update_unix'] = time.time()
        if derived:
            self.status.update(self._derived())
        payload = dict(self.status)
        payload['schema'] = STATUS_SCHEMA
        payload['run_id'] = self.run_id
        atomic_write_json(self.layout['status_json'], payload)
        return payload

    @staticmethod
    def bar(fraction, width=30):
        fraction = max(0.0, min(1.0, float(fraction)))
        filled = int(round(fraction * width))
        return '[' + ('#' * filled) + ('-' * (width - filled)) + ']'

    @classmethod
    def render_progress(cls, status):
        """Two progress bars and confirmed state, safe for UTF-8 or redirected output."""
        def pct(v):
            return float(v or 0.0)
        prog = cls.progress_numbers(int(status.get('epoch') or 1) - 1,
                                    int(status.get('batch') or 0),
                                    int(status.get('epochs') or 0),
                                    int(status.get('iters_per_epoch') or 0)) \
            if status.get('epochs') and status.get('iters_per_epoch') else {}
        overall_frac = pct(prog.get('overall_percent', status.get('overall_percent'))) / 100.0
        epoch_frac = pct(prog.get('epoch_percent', status.get('epoch_percent'))) / 100.0
        save = status.get('last_verified_save') or {}
        save_pos = '%s/%s @ %s' % (save.get('epoch'), save.get('batch'), save.get('time')) \
            if save else 'none'
        val = status.get('validation_loss')
        val_text = ('%.4f' % val) if isinstance(val, (int, float)) else \
            ('unavailable' if 'unavailable' in str(status.get('validation_status', '')) else
             str(status.get('validation_status') or 'unavailable'))
        lines = [
            'run %s | stage %s | state %s' % (status.get('run_id'), status.get('stage'),
                                              status.get('state')),
            'overall %s %5.1f%%  %s/%s completed  %s remaining' % (
                cls.bar(overall_frac), pct(prog.get('overall_percent')), prog.get('global_completed_batches'),
                prog.get('total_batches'), prog.get('remaining_batches')),
            'epoch   %s %5.1f%%  epoch %s/%s batch %s/%s' % (
                cls.bar(epoch_frac), pct(prog.get('epoch_percent')), status.get('epoch'),
                status.get('epochs'), status.get('batch'), status.get('iters_per_epoch')),
            'attempt %s | optimizer attempts %s | successful updates %s' % (
                status.get('attempt_id'), status.get('optimizer_attempts'), status.get('successful_updates')),
            'loss %s | aux_loss %s | lr %s | validation_loss %s' % (
                status.get('training_loss'), status.get('aux_loss'), status.get('lr'), val_text),
            'durable save %s | durable completed %s | published_completion %s' % (
                save_pos, status.get('durable_completed_batches'),
                bool(status.get('published_completion'))),
            'last status %s | stale %s | throughput %s | active %ss | ETA %s' % (
                status.get('last_status_update'), bool(status.get('stale')),
                status.get('throughput_batches_per_sec'), status.get('active_elapsed_seconds'),
                status.get('eta_text', 'unknown')),
        ]
        if status.get('pending_request'):
            pr = status['pending_request']
            lines.append('pending request %s (%s)' % (pr.get('command'), pr.get('request_id')))
        if status.get('error'):
            lines.append('error %s' % status['error'])
        return '\n'.join(lines)

    @staticmethod
    def safe_print(text, stream=None):
        stream = stream or sys.stdout
        try:
            enc = getattr(stream, 'encoding', None) or 'utf-8'
            safe = str(text).encode(enc, errors='replace').decode(enc, errors='replace')
        except Exception:
            safe = str(text).encode('ascii', errors='replace').decode('ascii')
        try:
            print(safe, file=stream, flush=True)
        except Exception:
            pass


def safe_print(text, stream=None):
    return ManagedSession.safe_print(text, stream)


def spawn_trainer(run, attempt_id, resume=False, extra_env=None):
    """Launch the actual trainer script for a managed run as a detached child process."""
    stage = run.get('stage')
    if stage == 'pretrain':
        script = os.path.join(REPO_ROOT, 'trainer', 'train_pretrain.py')
    elif stage == 'full_sft':
        script = os.path.join(REPO_ROOT, 'trainer', 'train_full_sft.py')
    else:
        raise SessionError('unknown run stage %r' % (stage,), 2)
    options = dict(run.get('trainer_options') or {})
    options['from_resume'] = 1 if resume else 0
    if not resume:
        options.setdefault('overwrite', 0)
    else:
        options.pop('overwrite', None)
    cmd = [sys.executable, '-B', script]
    for key in sorted(options):
        val = options[key]
        if key in _BOOL_KEYS and isinstance(val, bool):
            if val:
                cmd.append('--' + key)
            continue
        if val is None or val == '':
            continue
        cmd += ['--' + key, str(val)]
    rdir = os.path.abspath(run['paths']['run_dir'])
    env = dict(os.environ)
    for k in (ENV_RUN_DIR, ENV_RUN_ID, ENV_ATTEMPT_ID, ENV_STAGE, ENV_RUNS_ROOT):
        env.pop(k, None)
    env.update({
        ENV_RUN_DIR: rdir, ENV_RUN_ID: run['run_id'], ENV_ATTEMPT_ID: attempt_id,
        ENV_STAGE: stage, ENV_RUNS_ROOT: os.path.dirname(rdir),
        'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1',
    })
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    log_path = os.path.join(rdir, 'logs', 'trainer.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'ab') as logf:
        logf.write(('\n[SESSION] attempt=%s resume=%s at=%s\n' %
                    (attempt_id, bool(resume), utc_now_iso())).encode('utf-8'))
        logf.flush()
        kwargs = {'cwd': REPO_ROOT, 'env': env, 'stdin': subprocess.DEVNULL,
                  'stdout': logf, 'stderr': subprocess.STDOUT, 'close_fds': True}
        if os.name == 'nt':
            kwargs['creationflags'] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP
        else:
            kwargs['start_new_session'] = True
        proc = subprocess.Popen(cmd, **kwargs)
    return proc, log_path, cmd


def attempt_start_outcome(run_dir, attempt_id, proc=None, timeout=30.0, poll=0.05,
                          deadline=None):
    """Classify startup using matching attempt evidence, not mere process/file presence.

    Returns a dict with outcome in ready/completed/failed/stopped/exited/unresolved.
    ``completed`` is a successful fast completion with a published terminal record.
    A failed/interrupted status is never reported ready even if the old process still
    holds the writer lock. An active state is ready only when status, writer.json and
    the OS writer lock all agree on this attempt.
    """
    layout = run_layout(run_dir)
    if deadline is None:
        deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        writer = read_json(layout['writer_json'], {}) or {}
        status = read_json(layout['status_json'], {}) or {}
        attempt_status = status.get('attempt_id') == attempt_id
        state = status.get('state') if attempt_status else None
        writer_match = (writer.get('attempt_id') == attempt_id
                        and not writer.get('released')
                        and (status.get('run_id') is None
                             or writer.get('run_id') == status.get('run_id')))
        if attempt_status and state == 'completed' and status.get('published_completion'):
            return {'outcome': 'completed', 'ready': True, 'success': True,
                    'state': state, 'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': None, 'reason': 'run completed and published'}
        if attempt_status and state in ('failed', 'interrupted'):
            return {'outcome': 'failed', 'ready': False, 'success': False,
                    'state': state, 'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': status.get('error'), 'reason': 'attempt failed'}
        if attempt_status and state == 'stopped':
            return {'outcome': 'stopped', 'ready': False, 'success': False,
                    'state': state, 'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': status.get('error'), 'reason': 'attempt stopped'}
        if attempt_status and state in ('running', 'paused', 'stopping') and writer_match:
            if not lock_probe(layout['writer_lock']):
                return {'outcome': 'ready', 'ready': True, 'success': True,
                        'state': state, 'attempt_id': attempt_id, 'status': status,
                        'returncode': proc.poll() if proc is not None else None,
                        'error': None, 'reason': 'matching live writer owns the lock'}
        if proc is not None and proc.poll() is not None:
            rc = proc.poll()
            status = read_json(layout['status_json'], {}) or status
            attempt_status = status.get('attempt_id') == attempt_id
            state = status.get('state') if attempt_status else None
            if attempt_status and state == 'completed' and status.get('published_completion'):
                return {'outcome': 'completed', 'ready': True, 'success': True,
                        'state': state, 'attempt_id': attempt_id, 'status': status,
                        'returncode': rc, 'error': None,
                        'reason': 'run completed and published'}
            if attempt_status and state in ('failed', 'interrupted'):
                return {'outcome': 'failed', 'ready': False, 'success': False,
                        'state': state, 'attempt_id': attempt_id, 'status': status,
                        'returncode': rc, 'error': status.get('error'),
                        'reason': 'attempt failed'}
            if attempt_status and state == 'stopped':
                return {'outcome': 'stopped', 'ready': False, 'success': False,
                        'state': state, 'attempt_id': attempt_id, 'status': status,
                        'returncode': rc, 'error': status.get('error'),
                        'reason': 'attempt stopped'}
            return {'outcome': 'exited', 'ready': False, 'success': False,
                    'state': state or 'unknown', 'attempt_id': attempt_id,
                    'status': status, 'returncode': rc,
                    'error': status.get('error') if attempt_status else None,
                    'reason': 'process exited without matching ready or published completion evidence'}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {'outcome': 'unresolved', 'ready': False, 'success': False,
                    'state': state or (status.get('state') if status else 'unknown'),
                    'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': None,
                    'reason': 'startup evidence unresolved within deadline'}
        time.sleep(min(poll, remaining))


def wait_for_writer_ready(run_dir, attempt_id, proc=None, timeout=30.0, poll=0.05):
    outcome = attempt_start_outcome(run_dir, attempt_id, proc=proc, timeout=timeout, poll=poll)
    return bool(outcome.get('ready')), outcome.get('status', {})


def tail_log(run_dir, max_lines=25):
    path = os.path.join(run_dir, 'logs', 'trainer.log')
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            lines = fh.readlines()
        return ''.join(lines[-max_lines:])
    except OSError:
        return ''
