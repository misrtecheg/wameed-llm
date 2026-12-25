"""Shared managed-training session state, control channel and progress reporting.

Shared by trainer/train_pretrain.py and trainer/train_full_sft.py.  This module is
import-safe: it only imports the standard library, so importing it never loads torch,
datasets or any checkpoint backend.  Checkpoint integrity and generation verification stay
in trainer/trainer_utils.py; this module only manages session identity, the live-writer
lock, durable control requests/acknowledgements, persistent status/metrics and progress.
The lifecycle coordinator owns active session behavior in
wameed.runtime.sessions.session; this module is the legacy compatibility surface.
مدير الجلسات المشترك للتدريب المُدار: هوية التشغيل، قفل الكاتب الواحد، قناة التحكم،
والحالة والتقدم. لا يحتوي منطق سلامة نقاط الاستئناف.
"""
import math
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from wameed.config import paths as _paths  # noqa: E402
from wameed.runtime.sessions import control as _control  # noqa: E402
from wameed.runtime.sessions import registry as _registry  # noqa: E402
from wameed.runtime.sessions import session as _session  # noqa: E402
from wameed.runtime.sessions import state as _state  # noqa: E402
from wameed.storage.integrity import sha256_file  # noqa: E402
from wameed.storage.locks import RunLock  # noqa: E402

SCRIPTS_DIR = _paths.SCRIPTS_DIR
DEFAULT_RUNS_ROOT = _paths.DEFAULT_RUNS_ROOT
RUN_ID_RE = _paths.RUN_ID_RE
REQ_ID_RE = _paths.REQ_ID_RE

RUN_SCHEMA = _state.RUN_SCHEMA
STATUS_SCHEMA = _state.STATUS_SCHEMA
REQUEST_SCHEMA = _state.REQUEST_SCHEMA
ACK_SCHEMA = _state.ACK_SCHEMA
METRIC_SCHEMA = _state.METRIC_SCHEMA
RESTART_OPERATION = _state.RESTART_OPERATION
COMMANDS = _state.COMMANDS
ACTIVE_STATES = _state.ACTIVE_STATES
TERMINAL_STATES = _state.TERMINAL_STATES
TERMINAL_ACK_STATUSES = _state.TERMINAL_ACK_STATUSES
UNRESOLVED_EXIT = _state.UNRESOLVED_EXIT
ADMISSION_EXPIRED_EXIT = _state.ADMISSION_EXPIRED_EXIT
CONTROL_HISTORY_RETAIN = _state.CONTROL_HISTORY_RETAIN
MAX_OUTSTANDING_NONSTOP = _state.MAX_OUTSTANDING_NONSTOP
PORTABLE_TOKEN = _state.PORTABLE_TOKEN

SessionError = _state.SessionError
AdmissionExpired = _state.AdmissionExpired
_ControlLockDeadline = _state.ControlLockDeadline
_PublicationDeadline = _state.PublicationDeadline
StopTraining = _state.StopTraining
PausedResume = _state.PausedResume
utc_now_iso = _state.utc_now_iso
new_attempt_id = _state.new_attempt_id


_fsync_file = _registry.default_fsync


def _json_store(reader=None):
    """Bind the session module's active clock/OS/fsync/read seams at call time."""
    return _registry.JsonPersistence(clock=time, os_module=os, fsync_file=_fsync_file,
                                     reader=reader)


def atomic_replace(tmp, path, deadline=None):
    return _json_store().atomic_replace(tmp, path, deadline=deadline)


def _atomic_write_json_before_deadline(path, payload, deadline):
    return _json_store().atomic_write_json_before_deadline(path, payload, deadline)


def atomic_write_json(path, payload):
    return _json_store().atomic_write_json(path, payload)


def read_json(path, default=None):
    return _json_store().read_json(path, default)


file_identity = _registry.file_identity
directory_identity = _registry.directory_identity
count_data_rows = _registry.count_data_rows
canonical_path = _registry.canonical_path
validate_run_id = _registry.validate_run_id
validate_request_id = _registry.validate_request_id
runs_root_path = _registry.runs_root_path
run_path = _registry.run_path
new_run_id = _registry.new_run_id


lock_probe = _registry.lock_probe
run_layout = _registry.run_layout
_reserve_run_directory = _registry._reserve_run_directory
_create_run_layout = _registry._create_run_layout


def _publish_run_metadata(rdir, run_id, run_payload):
    return _registry._publish_run_metadata(rdir, run_id, run_payload,
                                           store=_json_store(reader=read_json))


_unwind_reserved_run = _registry._unwind_reserved_run


def create_run(runs_root, run_payload, run_id=None):
    return _registry.create_run(runs_root, run_payload, run_id=run_id,
                                store=_json_store(reader=read_json))


def create_initial_run(runs_root, run_payload, run_id=None, initial_status=None):
    return _registry.create_initial_run(
        runs_root, run_payload, run_id=run_id, initial_status=initial_status,
        store=_json_store(reader=read_json), status_writer=write_status)


def load_run(runs_root, run_id):
    return _registry.load_run(runs_root, run_id, store=_json_store(reader=read_json))


def load_status(runs_root, run_id):
    return _registry.load_status(runs_root, run_id, store=_json_store(reader=read_json))


def write_status(runs_root, run_id, status):
    return _registry.write_status(runs_root, run_id, status,
                                  store=_json_store(reader=read_json))


def list_runs(runs_root=None):
    return _registry.list_runs(runs_root, store=_json_store(reader=read_json))


# ---------------------------------------------------------------------------
# Bounded local file control channel (owned by wameed.runtime.sessions.control)
# ---------------------------------------------------------------------------
_CONTROL_LOCKS = _control.CONTROL_LOCKS
_CONTROL_LOCKS_GUARD = _control.CONTROL_LOCKS_GUARD
_CONTROL_LOCAL = _control.CONTROL_LOCAL
_thread_control_rlock = _control.thread_control_rlock


class _ControlLock(_control.ControlLock):
    """Legacy lock surface binding the module's active time seam at call time."""

    def __init__(self, run_dir, deadline=None):
        super().__init__(run_dir, deadline=deadline, clock=time)


_ack_is_terminal = _control.ack_is_terminal


def _prune_control_history_locked(run_dir, retain=CONTROL_HISTORY_RETAIN):
    return _control.prune_control_history_locked(
        run_dir, retain=retain, store=_json_store(reader=read_json))


def _outstanding_nonstop_locked(run_dir):
    return _control.outstanding_nonstop_locked(
        run_dir, store=_json_store(reader=read_json))


def _existing_admission(layout, req, command, run_id, target_attempt, req_id):
    return _control.existing_admission(
        layout, req, command, run_id, target_attempt, req_id,
        store=_json_store(reader=read_json))


def create_request(run_dir, run_id, command, target_attempt, request_id=None, extra=None,
                   deadline=None):
    return _control.create_request(
        run_dir, run_id, command, target_attempt, request_id=request_id, extra=extra,
        deadline=deadline, store=_json_store(reader=read_json), clock=time,
        outstanding_scan=_outstanding_nonstop_locked)


def write_ack(run_dir, request_id, command, target_attempt, status, reason='', **fields):
    return _control.write_ack(
        run_dir, request_id, command, target_attempt, status, reason,
        store=_json_store(reader=read_json), clock=time, **fields)


def reserve_restart_request(run_dir, run_id, request_id, target_attempt,
                            previous_attempt=None, extra=None, deadline=None):
    """Durably reserve a fresh restart operation for an explicit request id.

    The reservation binds the run, the resume command and the replacement attempt,
    and writes a non-terminal acknowledgement so the replacement writer never treats
    the start record as an actionable control request.  It is serialised by the
    control lock and returns before any process spawn or wait. / حجز عملية إعادة
    تشغيل صريحة قبل بدء العملية الجديدة
    """
    return _control.reserve_restart_request(
        run_dir, run_id, request_id, target_attempt, previous_attempt=previous_attempt,
        extra=extra, deadline=deadline, store=_json_store(reader=read_json), clock=time)


def settle_restart_request(run_dir, request_id, target_attempt, status, reason='', **fields):
    """Settle a reserved restart operation once; a late settle never overwrites evidence.

    Only the original binding (target attempt) can settle a pending reservation, and a
    terminal acknowledgement is returned unchanged. / تسوية إعادة التشغيل مرة واحدة
    """
    return _control.settle_restart_request(
        run_dir, request_id, target_attempt, status, reason,
        store=_json_store(reader=read_json), clock=time, **fields)


def read_ack(run_dir, request_id):
    return _control.read_ack(run_dir, request_id, store=_json_store(reader=read_json))


def read_request(run_dir, request_id):
    return _control.read_request(run_dir, request_id, store=_json_store(reader=read_json))


def wait_for_ack(run_dir, request_id, timeout=120.0, poll=0.05, deadline=None):
    return _control.wait_for_ack(
        run_dir, request_id, timeout=timeout, poll=poll, deadline=deadline,
        store=_json_store(reader=read_json), clock=time)


def wait_for_terminal_ack(run_dir, request_id, deadline, poll=0.05):
    """Wait until a durable terminal acknowledgement exists or the shared deadline passes."""
    return _control.wait_for_terminal_ack(
        run_dir, request_id, deadline, poll=poll,
        store=_json_store(reader=read_json), clock=time)


def submit_command(runs_root, run_id, command, target_attempt=None, request_id=None,
                   timeout=120.0, deadline=None):
    """Write one unique request and wait for its durable acknowledgement."""
    return _control.submit_command(
        runs_root, run_id, command, target_attempt=target_attempt, request_id=request_id,
        timeout=timeout, deadline=deadline, store=_json_store(reader=read_json),
        clock=time, outstanding_scan=_outstanding_nonstop_locked)


def wait_existing_request(rdir, run_id, request_id, command, deadline):
    return _control.wait_existing_request(
        rdir, run_id, request_id, command, deadline,
        store=_json_store(reader=read_json), clock=time)


def read_resume_operation(rdir, run_id, request_id):
    return _control.read_resume_operation(
        rdir, run_id, request_id, store=_json_store(reader=read_json))


def settle_restart_from_outcome(rdir, request_id, attempt_id, outcome, proc=None,
                                deadline=None):
    return _control.settle_restart_from_outcome(
        rdir, request_id, attempt_id, outcome, proc=proc, deadline=deadline,
        store=_json_store(reader=read_json), clock=time)


def wait_restart_operation(rdir, request_id, attempt_id, deadline, probe):
    return _control.wait_restart_operation(
        rdir, request_id, attempt_id, deadline, probe,
        store=_json_store(reader=read_json), clock=time)


def resolve_existing_resume(rdir, run_id, request_id, op, deadline, probe):
    return _control.resolve_existing_resume(
        rdir, run_id, request_id, op, deadline, probe,
        store=_json_store(reader=read_json), clock=time)


def retrieve_result(rdir, run_id, request_id, deadline, probe=None):
    return _control.retrieve_result(
        rdir, run_id, request_id, deadline, probe=probe,
        store=_json_store(reader=read_json), clock=time)


evaluate_request = _control.evaluate_request
reject_superseded_pauses = _control.reject_superseded_pauses


# ---------------------------------------------------------------------------
# Managed session used by both trainers
# ---------------------------------------------------------------------------
ENV_RUN_DIR = _session.ENV_RUN_DIR
ENV_RUN_ID = _session.ENV_RUN_ID
ENV_ATTEMPT_ID = _session.ENV_ATTEMPT_ID
ENV_RUNS_ROOT = _session.ENV_RUNS_ROOT
ENV_STAGE = _session.ENV_STAGE

_PATH_KEYS = _registry.PATH_KEYS
_INT_KEYS = _registry.INT_KEYS
_FLOAT_KEYS = _registry.FLOAT_KEYS
_BOOL_KEYS = _registry.BOOL_KEYS
_norm_option = _registry.norm_option
validate_frozen_identities = _registry.validate_frozen_identities
validate_args_against_run = _registry.validate_args_against_run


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


class _ClockProxy:
    """Late-bound view of the module's active time seam."""

    def monotonic(self):
        return time.monotonic()

    def time(self):
        return time.time()

    def sleep(self, seconds):
        return time.sleep(seconds)


class _OSProxy:
    """Late-bound view of the module's active OS seam."""

    def __getattr__(self, name):
        return getattr(os, name)


def _late_read_json(path, default=None):
    return read_json(path, default)


def _late_atomic_write_json(path, payload):
    return atomic_write_json(path, payload)


def _late_write_ack(run_dir, request_id, command, target_attempt, status, reason='',
                    **fields):
    return write_ack(run_dir, request_id, command, target_attempt, status, reason,
                     **fields)


def _late_create_request(run_dir, run_id, command, target_attempt, request_id=None,
                         extra=None, deadline=None):
    return create_request(run_dir, run_id, command, target_attempt,
                          request_id=request_id, extra=extra, deadline=deadline)


def _late_control_lock(run_dir, deadline=None):
    return _ControlLock(run_dir, deadline=deadline)


def _late_settle_unread(run_dir, attempt_id, reason, status='rejected'):
    return _control.settle_unread_requests(
        run_dir, attempt_id, reason, status=status,
        write_ack_fn=write_ack, store=_json_store(reader=read_json), clock=time)


def _late_settle_own_restart(run_dir, run_id, attempt_id, state_name, status,
                             reason='', **fields):
    return _control.settle_own_restart(
        run_dir, run_id, attempt_id, state_name, status, reason,
        store=_json_store(reader=read_json), clock=time, **fields)


def _late_run_layout(run_dir):
    return run_layout(run_dir)


def _late_validate_run_id(run_id):
    return validate_run_id(run_id)


def _late_validate_args_against_run(run, args, stage):
    return validate_args_against_run(run, args, stage)


def _late_run_lock(path):
    return RunLock(path)


def _session_dependencies():
    """Bind the legacy module's active seams for a composed TrainingSession."""
    return _session.SessionDependencies(
        clock=_ClockProxy(), os_module=_OSProxy(), read_json=_late_read_json,
        atomic_write_json=_late_atomic_write_json, write_ack=_late_write_ack,
        create_request=_late_create_request, control_lock=_late_control_lock,
        settle_unread=_late_settle_unread,
        settle_own_restart=_late_settle_own_restart, run_layout=_late_run_layout,
        validate_run_id=_late_validate_run_id,
        validate_args_against_run=_late_validate_args_against_run,
        run_lock=_late_run_lock)


class ManagedSession(_session.TrainingSession):
    """Legacy managed-session surface composing TrainingSession with module seams."""

    def __init__(self, run_dir, run_id, attempt_id, stage):
        super().__init__(run_dir, run_id, attempt_id, stage,
                         deps=_session_dependencies())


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
