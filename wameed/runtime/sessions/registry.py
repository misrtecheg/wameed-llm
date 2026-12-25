"""Managed-session run registry, persistence policy, layout and identity checks.

Owns the on-disk run layout, creation, loading, listing, status persistence and
frozen plan/input identity checks.  Storage mechanics come from the shared
``wameed.storage`` primitives, and moment-to-moment clock/OS/fsync seams are
injected explicitly through ``JsonPersistence`` so legacy compatibility wrappers
can bind their active patch points without reverse imports.
"""
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone

from wameed.config import paths
from wameed.runtime.sessions import state
from wameed.storage.atomic import backoff_delay, flush_and_fsync, replace_with_retry
from wameed.storage.integrity import sha256_file
from wameed.storage.locks import RunLock


def default_fsync(fh):
    flush_and_fsync(fh)


class JsonPersistence:
    """Atomic JSON publication and tolerant reads with explicit runtime seams."""

    def __init__(self, clock=None, os_module=None, fsync_file=None, reader=None):
        self.clock = clock if clock is not None else time
        self.os_module = os_module if os_module is not None else os
        self._fsync_file = fsync_file if fsync_file is not None else default_fsync
        self._reader = reader

    def read_json(self, path, default=None):
        """Read JSON tolerating transient Windows sharing locks during atomic replace.

        Only transient access/sharing errors are retried briefly; missing files and
        invalid JSON still fall back to the default immediately.
        """
        for attempt in range(50):
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    return json.load(fh)
            except ValueError:
                return default
            except OSError as exc:
                transient = self.os_module.name == 'nt' and (
                    isinstance(exc, PermissionError)
                    or getattr(exc, 'winerror', None) in (5, 32, 33))
                if not transient:
                    return default
                self.clock.sleep(backoff_delay(attempt, clock=self.clock))
        return default

    def read(self, path, default=None):
        if self._reader is not None:
            return self._reader(path, default)
        return self.read_json(path, default)

    def atomic_replace(self, tmp, path, deadline=None):
        """os.replace with bounded retries for transient Windows sharing violations.

        On Windows a concurrent status/watch reader can briefly hold the destination
        open; MoveFileEx then fails with access/sharing errors even though the rename is
        valid.  Retrying the same replace keeps the write atomic and prevents a
        transient reader from failing the training loop.  When ``deadline`` is supplied,
        the remaining budget is checked immediately before every still-uncommitted
        replace attempt and retry sleeps are bounded by that remaining time; a
        successful replace always counts as published.
        """
        def transient(exc):
            return isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32)

        return replace_with_retry(
            tmp, path, attempts=50, transient=transient, clock=self.clock,
            deadline=deadline, deadline_error=state.PublicationDeadline,
            replace=lambda src, dst: self.os_module.replace(src, dst))

    def atomic_write_json_before_deadline(self, path, payload, deadline):
        """Prepare and fsync JSON, then publish it only before ``deadline``.

        The admission point is the first successful replace onto ``path``.  The
        temporary file is prepared first; the shared deadline is rechecked after that
        preparation and immediately before each still-uncommitted replace attempt.
        Expiry raises ``PublicationDeadline`` after removing only this call's temporary
        file, leaving any existing published request untouched for the caller to reconcile.
        """
        parent = self.os_module.path.dirname(self.os_module.path.abspath(path))
        if parent:
            self.os_module.makedirs(parent, exist_ok=True)
        tmp = '%s.%s.%s.tmp' % (path, self.os_module.getpid(), uuid.uuid4().hex[:8])
        data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode('utf-8')
        try:
            with open(tmp, 'wb') as fh:
                fh.write(data)
                self._fsync_file(fh)
            if self.clock.monotonic() >= deadline:
                raise state.PublicationDeadline()
            self.atomic_replace(tmp, path, deadline=deadline)
        finally:
            if self.os_module.path.exists(tmp):
                try:
                    self.os_module.remove(tmp)
                except OSError:
                    pass
        return path

    def atomic_write_json(self, path, payload):
        """Write JSON atomically in the same directory (tmp + fsync + replace)."""
        parent = self.os_module.path.dirname(self.os_module.path.abspath(path))
        if parent:
            self.os_module.makedirs(parent, exist_ok=True)
        tmp = '%s.%s.%s.tmp' % (path, self.os_module.getpid(), uuid.uuid4().hex[:8])
        data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode('utf-8')
        try:
            with open(tmp, 'wb') as fh:
                fh.write(data)
                self._fsync_file(fh)
            self.atomic_replace(tmp, path)
        finally:
            if self.os_module.path.exists(tmp):
                try:
                    self.os_module.remove(tmp)
                except OSError:
                    pass
        return path


def atomic_replace(tmp, path, deadline=None):
    return JsonPersistence().atomic_replace(tmp, path, deadline=deadline)


def atomic_write_json_before_deadline(path, payload, deadline):
    return JsonPersistence().atomic_write_json_before_deadline(path, payload, deadline)


def atomic_write_json(path, payload):
    return JsonPersistence().atomic_write_json(path, payload)


def read_json(path, default=None):
    return JsonPersistence().read_json(path, default)


# ---------------------------------------------------------------------------
# Path and identifier rules: config leaf errors mapped to shared session errors
# ---------------------------------------------------------------------------
def _map_path_error(exc):
    raise state.session_error_from_path(exc) from None


def canonical_path(value, must_exist=False, repo_root=None):
    """Resolve a user path consistently from repo root, scripts/ and cwd."""
    try:
        return paths.canonical_path(value, must_exist=must_exist, repo_root=repo_root)
    except paths.PathError as exc:
        _map_path_error(exc)


def validate_run_id(run_id):
    try:
        return paths.validate_run_id(run_id)
    except paths.PathError as exc:
        _map_path_error(exc)


def validate_request_id(request_id):
    try:
        return paths.validate_request_id(request_id)
    except paths.PathError as exc:
        _map_path_error(exc)


def runs_root_path(runs_root=None):
    try:
        return paths.runs_root_path(runs_root)
    except paths.PathError as exc:
        _map_path_error(exc)


def run_path(runs_root, run_id):
    try:
        return paths.run_path(runs_root, run_id)
    except paths.PathError as exc:
        _map_path_error(exc)


def new_run_id():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    return 'run-%s-%s' % (stamp, uuid.uuid4().hex[:8])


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
        raise state.SessionError('run id already exists: %s / معرّف التشغيل موجود' % run_id, 2)
    return run_id, rdir


def _create_run_layout(rdir):
    layout = run_layout(rdir)
    for key in ('logs_dir', 'checkpoints_dir', 'exports_dir', 'requests_dir', 'acks_dir'):
        os.makedirs(layout[key], exist_ok=True)
    return layout


def _publish_run_metadata(rdir, run_id, run_payload, store=None):
    layout = run_layout(rdir)
    payload = dict(run_payload)
    payload.update({'schema': state.RUN_SCHEMA, 'run_id': run_id, 'session_id': run_id,
                    'created_at': state.utc_now_iso()})
    with open(layout['metrics_jsonl'], 'a', encoding='utf-8'):
        pass
    # run.json is the last publication: its presence authorizes resume admission.
    (store or JsonPersistence()).atomic_write_json(layout['run_json'], payload)
    return payload


def _remove_run_metadata(rdir):
    """Remove only the known run metadata files created for this reservation."""
    layout = run_layout(rdir)
    for key in ('run_json', 'status_json', 'metrics_jsonl'):
        try:
            os.remove(layout[key])
        except OSError:
            pass


def _unwind_reserved_run(rdir, lock_path=None):
    """Remove only the known reservation resources created by this launch."""
    layout = run_layout(rdir)
    _remove_run_metadata(rdir)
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


def create_run(runs_root, run_payload, run_id=None, store=None):
    """Create runs/<run_id>/ with immutable run.json and required subdirectories."""
    run_id, rdir = _reserve_run_directory(runs_root, run_id)
    _create_run_layout(rdir)
    payload = _publish_run_metadata(rdir, run_id, run_payload, store=store)
    return run_id, rdir, payload


def create_initial_run(runs_root, run_payload, run_id=None, initial_status=None,
                       store=None, status_writer=None):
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
        raise state.SessionError('another resume/start is already in progress / عملية بدء أخرى جارية', 12)
    try:
        _create_run_layout(rdir)
        # Required initial files are published before run.json.  run.json is the single
        # visibility gate that authorizes a resume to consider this run existing.
        if initial_status is not None:
            if status_writer is not None:
                status_writer(runs_root, run_id, initial_status)
            else:
                write_status(runs_root, run_id, initial_status, store=store)
        payload = _publish_run_metadata(rdir, run_id, run_payload, store=store)
        return run_id, rdir, payload, spawn_lock
    except BaseException:
        # Revoke visibility while still holding the spawn lock so no resume can observe
        # metadata from an aborted creation; only then release and tear down.
        _remove_run_metadata(rdir)
        try:
            spawn_lock.release()
        except Exception:
            pass
        _unwind_reserved_run(rdir, lock_path)
        raise


def load_run(runs_root, run_id, store=None):
    rdir = run_path(runs_root, run_id)
    run = (store or JsonPersistence()).read(os.path.join(rdir, 'run.json'))
    if not isinstance(run, dict) or run.get('schema') != state.RUN_SCHEMA:
        raise state.SessionError('run %s has no valid immutable run.json / ملف التشغيل غير صالح' % run_id, 2)
    if run.get('run_id') != run_id or run.get('session_id') != run_id:
        raise state.SessionError('run identity mismatch for %s / هوية التشغيل غير متطابقة' % run_id, 2)
    return run


def load_status(runs_root, run_id, store=None):
    rdir = run_path(runs_root, run_id)
    status = (store or JsonPersistence()).read(os.path.join(rdir, 'status.json'))
    if not isinstance(status, dict):
        status = {'schema': state.STATUS_SCHEMA, 'run_id': run_id, 'state': 'unknown',
                  'attempt_id': None, 'last_status_update': None}
    return status


def write_status(runs_root, run_id, status, store=None):
    rdir = run_path(runs_root, run_id)
    payload = dict(status)
    payload['schema'] = state.STATUS_SCHEMA
    payload['run_id'] = run_id
    (store or JsonPersistence()).atomic_write_json(os.path.join(rdir, 'status.json'), payload)
    return payload


def list_runs(runs_root=None, store=None):
    root = os.path.abspath(runs_root_path(runs_root))
    out = []
    if not os.path.isdir(root):
        return out
    store = store or JsonPersistence()
    for name in sorted(os.listdir(root)):
        if not paths.RUN_ID_RE.match(name):
            continue
        rdir = os.path.join(root, name)
        if not os.path.isdir(rdir):
            continue
        run = store.read(os.path.join(rdir, 'run.json'))
        status = store.read(os.path.join(rdir, 'status.json'), {}) or {}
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
# Input/file identities and frozen plan checks
# ---------------------------------------------------------------------------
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


PATH_KEYS = {'data_path', 'val_data_path', 'tokenizer_json', 'tokenizer_path',
             'save_dir', 'resume_dir', 'base_dir'}
INT_KEYS = {'epochs', 'batch_size', 'num_workers', 'accumulation_steps', 'log_interval',
            'save_interval', 'hidden_size', 'num_hidden_layers', 'max_seq_len', 'seed',
            'use_moe', 'use_compile', 'allow_legacy_base', 'eval_interval'}
FLOAT_KEYS = {'learning_rate', 'warmup_ratio', 'grad_clip'}
BOOL_KEYS = {'use_wandb'}


def norm_option(key, value):
    if key in PATH_KEYS and value not in (None, ''):
        return os.path.normcase(os.path.abspath(str(value)))
    if key in INT_KEYS:
        return int(value) if value is not None else None
    if key in FLOAT_KEYS:
        return float(value) if value is not None else None
    if key in BOOL_KEYS:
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
            raise state.SessionError('training data path is missing for frozen run / بيانات التدريب مفقودة', 5)
        if os.path.getsize(dp) != data_id.get('bytes') or sha256_file(dp) != data_id['sha256']:
            raise state.SessionError('training data changed versus frozen run identity / تغيّرت بيانات التدريب', 5)
    tok = ids.get('tokenizer') or {}
    if isinstance(tok, dict):
        tj = tok.get('tokenizer_json')
        tjp = getattr(args, 'tokenizer_json', None)
        if isinstance(tj, dict) and tj.get('sha256'):
            if not tjp or not os.path.isfile(tjp) or os.path.getsize(tjp) != tj.get('bytes') \
                    or sha256_file(tjp) != tj['sha256']:
                raise state.SessionError('tokenizer json changed versus frozen run identity / تغيّر ملف المجزّئ', 5)
        td = tok.get('tokenizer_path')
        tdp = getattr(args, 'tokenizer_path', None)
        if isinstance(td, dict) and td.get('sha256'):
            cur = directory_identity(tdp) if tdp else None
            if not cur or cur.get('sha256') != td['sha256']:
                raise state.SessionError('tokenizer directory changed versus frozen run identity / تغيّر مجلد المجزّئ', 5)
    val = ids.get('validation')
    if isinstance(val, dict) and val.get('sha256'):
        vp = getattr(args, 'val_data_path', None)
        if not vp or not os.path.isfile(vp) or os.path.getsize(vp) != val.get('bytes') \
                or sha256_file(vp) != val['sha256']:
            raise state.SessionError('validation data changed versus frozen run identity / تغيّرت بيانات التحقق', 5)
    return True


def validate_args_against_run(run, args, stage):
    """Reject any conflicting override against the frozen run.json settings."""
    if run.get('stage') != stage:
        raise state.SessionError('managed run stage %r does not match trainer stage %r / مرحلة غير مطابقة'
                                 % (run.get('stage'), stage), 2)
    frozen = run.get('trainer_options') or {}
    for key, expected in frozen.items():
        if key in ('from_resume', 'overwrite'):
            continue
        actual = getattr(args, key, None)
        if norm_option(key, actual) != norm_option(key, expected):
            raise state.SessionError('frozen setting mismatch for %s: run=%r now=%r / إعداد مجمّد غير مطابق'
                                     % (key, expected, actual), 5)
    validate_frozen_identities(run, args)
    # Every output destination is contained in the managed run directory.
    rdir = os.path.abspath(run.get('paths', {}).get('run_dir', ''))
    for key in ('save_dir', 'resume_dir'):
        val = getattr(args, key, None)
        if val is None:
            raise state.SessionError('managed trainer requires --%s / مجلد مخرجات مفقود' % key, 2)
        cand = os.path.abspath(str(val))
        if not cand.startswith(rdir + os.sep):
            raise state.SessionError('managed --%s %s is outside the run directory / مجلد خارج التشغيل'
                                     % (key, cand), 2)
    return True
