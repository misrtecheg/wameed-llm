"""Durable local control channel for managed training sessions.

Owns the reentrant control lock, request admission and publication, priority,
acknowledgements, duplicate-id observation/retrieval, restart reservation and
one-time settlement.  Clock, persistence and outstanding-scan seams are passed
in explicitly by the compatibility surface so legacy patch points keep working.
"""
import os
import threading
import time
import uuid

from wameed.config import paths
from wameed.runtime.sessions import registry, state
from wameed.storage.locks import RunLock


CONTROL_LOCKS = {}
CONTROL_LOCKS_GUARD = threading.Lock()
CONTROL_LOCAL = threading.local()


def _store(store=None):
    return store if store is not None else registry.JsonPersistence()


def _clock(clock=None):
    return clock if clock is not None else time


def thread_control_rlock(path):
    with CONTROL_LOCKS_GUARD:
        lock = CONTROL_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            CONTROL_LOCKS[path] = lock
        return lock


class ControlLock:
    """Reentrant (same thread) + inter-process lock serialising control admission."""

    def __init__(self, run_dir, deadline=None, clock=None):
        self.clock = _clock(clock)
        self.path = os.path.abspath(run_dir)
        self.file = os.path.join(registry.run_layout(self.path)['control_dir'], 'control.lock')
        self.rlock = thread_control_rlock(self.path)
        self.deadline = deadline
        self.os_lock = None
        self.acquired_os = False
        self.acquired_thread = False

    def _remaining(self):
        return self.deadline - self.clock.monotonic() if self.deadline is not None else None

    def __enter__(self):
        remaining = self._remaining()
        if remaining is not None:
            if remaining <= 0:
                raise state.ControlLockDeadline()
            if not self.rlock.acquire(timeout=remaining):
                raise state.ControlLockDeadline()
        else:
            self.rlock.acquire()
        self.acquired_thread = True
        try:
            counts = getattr(CONTROL_LOCAL, 'depths', None)
            if counts is None:
                counts = {}
            depth = counts.get(self.path, 0)
            if depth == 0:
                os.makedirs(os.path.dirname(self.file), exist_ok=True)
                lock = RunLock(self.file)
                limit = self.deadline if self.deadline is not None \
                    else self.clock.monotonic() + 10.0
                while True:
                    if self.deadline is not None and self.clock.monotonic() >= limit:
                        raise state.ControlLockDeadline()
                    if lock.acquire():
                        self.os_lock = lock
                        self.acquired_os = True
                        break
                    remaining = limit - self.clock.monotonic()
                    if self.deadline is not None:
                        if remaining <= 0:
                            raise state.ControlLockDeadline()
                        self.clock.sleep(min(0.01, remaining))
                    else:
                        if remaining <= 0:
                            raise state.SessionError(
                                'control channel lock timed out / انتهت مهلة قفل التحكم', 12)
                        self.clock.sleep(min(0.01, remaining))
                if self.deadline is not None and self.clock.monotonic() >= limit:
                    raise state.ControlLockDeadline()
            counts[self.path] = depth + 1
            CONTROL_LOCAL.depths = counts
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
        counts = getattr(CONTROL_LOCAL, 'depths', {})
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


def ack_is_terminal(ack):
    return isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES


def prune_control_history_locked(run_dir, retain=state.CONTROL_HISTORY_RETAIN, store=None):
    """Remove only oldest settled (request + terminal ack) pairs beyond retention.

    Unread requests, unresolved acknowledgements and temporary atomic-write files are
    deliberately ignored so pressure can never silently discard operator work.
    """
    store = _store(store)
    layout = registry.run_layout(run_dir)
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
        if not paths.REQ_ID_RE.match(rid):
            continue
        req_path = os.path.join(requests, name)
        ack_path = os.path.join(acks, name)
        ack = store.read(ack_path)
        if not ack_is_terminal(ack):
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


def outstanding_nonstop_locked(run_dir, store=None):
    store = _store(store)
    layout = registry.run_layout(run_dir)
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
        if not paths.REQ_ID_RE.match(stem):
            count += 1
            continue
        ack = store.read(os.path.join(acks, name))
        if ack_is_terminal(ack):
            continue
        req = store.read(os.path.join(requests, name))
        if isinstance(req, dict) and req.get('command') == 'stop':
            continue
        count += 1
    return count


def existing_admission(layout, req, command, run_id, target_attempt, req_id, store=None):
    """Return an already-admitted matching request/replay, None, or raise a conflict."""
    store = _store(store)
    req_path = os.path.join(layout['requests_dir'], req_id + '.json')
    if os.path.exists(req_path):
        existing = store.read(req_path)
        if isinstance(existing, dict) and existing.get('request_id') == req_id:
            same = (existing.get('command') == command and existing.get('run_id') == run_id
                    and existing.get('target_attempt') == target_attempt)
            if same:
                return existing
            raise state.SessionError('request id collision for another command/target / تعارض معرف الطلب', 2)
        raise state.SessionError('request id collision / تعارض معرف الطلب', 2)
    existing_ack = store.read(os.path.join(layout['acks_dir'], req_id + '.json'))
    if isinstance(existing_ack, dict):
        same = (existing_ack.get('command') == command
                and existing_ack.get('target_attempt') == target_attempt)
        if not same:
            raise state.SessionError('request id collision for another command/target / تعارض معرف الطلب', 2)
        # A settled request without its request file must never replay its action.
        replay = dict(req)
        replay['requested_at'] = existing_ack.get('acknowledged_at') or req['requested_at']
        replay['replayed_ack_status'] = existing_ack.get('status')
        return replay
    return None


def create_request(run_dir, run_id, command, target_attempt, request_id=None, extra=None,
                   deadline=None, store=None, clock=None, outstanding_scan=None):
    store = _store(store)
    clock = _clock(clock)
    scan = outstanding_scan if outstanding_scan is not None \
        else (lambda d: outstanding_nonstop_locked(d, store=store))
    if command not in state.COMMANDS:
        raise state.SessionError('unknown control command %r / أمر تحكم غير معروف' % (command,), 2)
    req_id = registry.validate_request_id(request_id or uuid.uuid4().hex)
    layout = registry.run_layout(run_dir)
    req = {
        'schema': state.REQUEST_SCHEMA, 'request_id': req_id, 'run_id': run_id,
        'command': command, 'target_attempt': target_attempt,
        'requested_at': state.utc_now_iso(), 'requested_wall_time': clock.time(),
    }
    if extra:
        req.update(extra)
    path = os.path.join(layout['requests_dir'], req_id + '.json')
    if deadline is not None and clock.monotonic() >= deadline:
        existing = existing_admission(layout, req, command, run_id, target_attempt, req_id,
                                      store=store)
        if existing is not None:
            return existing
        raise state.AdmissionExpired(run_id=run_id, command=command, request_id=request_id,
                                     target_attempt=target_attempt)
    try:
        with ControlLock(run_dir, deadline=deadline, clock=clock):
            existing = existing_admission(layout, req, command, run_id, target_attempt, req_id,
                                          store=store)
            if existing is not None:
                return existing
            if deadline is not None and clock.monotonic() >= deadline:
                raise state.AdmissionExpired(run_id=run_id, command=command,
                                             request_id=request_id,
                                             target_attempt=target_attempt)
            status = store.read(layout['status_json'])
            if isinstance(status, dict) and status.get('state') in state.TERMINAL_STATES:
                raise state.SessionError('run %s is %s; control requests are closed / التشغيل منتهٍ'
                                         % (run_id, status.get('state')), 2)
            if command != 'stop' and scan(run_dir) >= state.MAX_OUTSTANDING_NONSTOP:
                raise state.SessionError(
                    'control admission limit reached (%d outstanding non-stop requests); '
                    'stop is always accepted / حد قناة التحكم ممتلئ والإيقاف مقبول دائمًا'
                    % state.MAX_OUTSTANDING_NONSTOP, 2)
            os.makedirs(layout['requests_dir'], exist_ok=True)
            if deadline is not None and clock.monotonic() >= deadline:
                # Admission point is the first irreversible publication below. Slow status
                # reads, outstanding scans or directory preparation may have consumed the
                # remaining budget; resolve a prior admission for this ID if one exists.
                existing = existing_admission(layout, req, command, run_id, target_attempt,
                                              req_id, store=store)
                if existing is not None:
                    return existing
                raise state.AdmissionExpired(run_id=run_id, command=command,
                                             request_id=request_id,
                                             target_attempt=target_attempt)
            if deadline is None:
                store.atomic_write_json(path, req)
            else:
                try:
                    store.atomic_write_json_before_deadline(path, req, deadline)
                except state.PublicationDeadline:
                    # Expired before the first successful replace onto the request path:
                    # our own temporary file was removed; reconcile any existing match.
                    existing = existing_admission(layout, req, command, run_id,
                                                  target_attempt, req_id, store=store)
                    if existing is not None:
                        return existing
                    raise state.AdmissionExpired(run_id=run_id, command=command,
                                                 request_id=request_id,
                                                 target_attempt=target_attempt)
            prune_control_history_locked(run_dir, store=store)
            return req
    except state.ControlLockDeadline:
        # Another caller may have admitted the same request id while this caller waited;
        # resolve that duplicate instead of claiming nothing was queued.
        existing = existing_admission(layout, req, command, run_id, target_attempt, req_id,
                                      store=store)
        if existing is not None:
            return existing
        raise state.AdmissionExpired(run_id=run_id, command=command, request_id=request_id,
                                     target_attempt=target_attempt)


def write_ack(run_dir, request_id, command, target_attempt, status, reason='',
              store=None, clock=None, **fields):
    store = _store(store)
    clock = _clock(clock)
    layout = registry.run_layout(run_dir)
    with ControlLock(run_dir, clock=clock):
        os.makedirs(layout['acks_dir'], exist_ok=True)
        ack = {
            'schema': state.ACK_SCHEMA, 'request_id': request_id, 'command': command,
            'target_attempt': target_attempt, 'status': status, 'reason': reason,
            'acknowledged_at': state.utc_now_iso(),
        }
        ack.update(fields)
        store.atomic_write_json(os.path.join(layout['acks_dir'], request_id + '.json'), ack)
        prune_control_history_locked(run_dir, store=store)
        return ack


def reserve_restart_request(run_dir, run_id, request_id, target_attempt,
                            previous_attempt=None, extra=None, deadline=None,
                            store=None, clock=None):
    """Durably reserve a fresh restart operation for an explicit request id.

    The reservation binds the run, the resume command and the replacement attempt,
    and writes a non-terminal acknowledgement so the replacement writer never treats
    the start record as an actionable control request.  It is serialised by the
    control lock and returns before any process spawn or wait. / حجز عملية إعادة
    تشغيل صريحة قبل بدء العملية الجديدة
    """
    store = _store(store)
    clock = _clock(clock)
    registry.validate_run_id(run_id)
    req_id = registry.validate_request_id(request_id)
    if not isinstance(target_attempt, str) or not target_attempt:
        raise state.SessionError('restart reservation requires a target attempt / محاولة مستهدفة مفقودة', 2)
    layout = registry.run_layout(run_dir)
    req = {
        'schema': state.REQUEST_SCHEMA, 'request_id': req_id, 'run_id': run_id,
        'command': 'resume', 'target_attempt': target_attempt,
        'operation': state.RESTART_OPERATION,
        'requested_at': state.utc_now_iso(), 'requested_wall_time': clock.time(),
    }
    if previous_attempt:
        req['previous_attempt'] = previous_attempt
    if extra:
        req.update(extra)
    req_path = os.path.join(layout['requests_dir'], req_id + '.json')
    ack_path = os.path.join(layout['acks_dir'], req_id + '.json')
    if deadline is not None and clock.monotonic() >= deadline:
        if isinstance(store.read(req_path), dict) or isinstance(store.read(ack_path), dict):
            raise state.SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا' % req_id, 2)
        raise state.AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                     target_attempt=target_attempt)
    try:
        with ControlLock(run_dir, deadline=deadline, clock=clock):
            if isinstance(store.read(req_path), dict) or isinstance(store.read(ack_path), dict):
                raise state.SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا' % req_id, 2)
            if deadline is not None and clock.monotonic() >= deadline:
                raise state.AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                             target_attempt=target_attempt)
            status = store.read(layout['status_json'])
            if isinstance(status, dict) and status.get('state') == 'completed':
                raise state.SessionError('run %s is already completed; resume is refused / التشغيل مكتمل'
                                         % run_id, 2)
            ack = {
                'schema': state.ACK_SCHEMA, 'request_id': req_id, 'run_id': run_id,
                'command': 'resume', 'target_attempt': target_attempt,
                'attempt_id': target_attempt, 'operation': state.RESTART_OPERATION,
                'status': 'accepted', 'reason': '', 'ready': False, 'outcome': 'starting',
                'acknowledged_at': state.utc_now_iso(),
            }
            os.makedirs(layout['requests_dir'], exist_ok=True)
            os.makedirs(layout['acks_dir'], exist_ok=True)
            if deadline is not None and clock.monotonic() >= deadline:
                # Admission point is the first durable write below; a slow status read or
                # directory preparation must not publish a late reservation (and once the
                # request is published both records are written without a late 14).
                if isinstance(store.read(req_path), dict) or isinstance(store.read(ack_path), dict):
                    raise state.SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا'
                                             % req_id, 2)
                raise state.AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                             target_attempt=target_attempt)
            if deadline is None:
                store.atomic_write_json(req_path, req)
            else:
                try:
                    store.atomic_write_json_before_deadline(req_path, req, deadline)
                except state.PublicationDeadline:
                    # Expired before the request reservation was published: only our own
                    # temporary file is removed and no ack is written for an unqueued request.
                    if isinstance(store.read(req_path), dict) or isinstance(store.read(ack_path), dict):
                        raise state.SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا'
                                                 % req_id, 2)
                    raise state.AdmissionExpired(run_id=run_id, command='resume',
                                                 request_id=req_id,
                                                 target_attempt=target_attempt)
            # Once the request is published, finish the ack safely even if the deadline passed.
            store.atomic_write_json(ack_path, ack)
            prune_control_history_locked(run_dir, store=store)
            return req, ack
    except state.ControlLockDeadline:
        if isinstance(store.read(req_path), dict) or isinstance(store.read(ack_path), dict):
            raise state.SessionError('request id %s is already bound / معرف الطلب مستخدم سابقًا' % req_id, 2)
        raise state.AdmissionExpired(run_id=run_id, command='resume', request_id=req_id,
                                     target_attempt=target_attempt)


def settle_restart_request(run_dir, request_id, target_attempt, status, reason='',
                           deadline=None, store=None, clock=None, **fields):
    """Settle a reserved restart operation once; a late settle never overwrites evidence.

    Only the original binding (target attempt) can settle a pending reservation, and a
    terminal acknowledgement is returned unchanged. / تسوية إعادة التشغيل مرة واحدة
    """
    store = _store(store)
    clock = _clock(clock)
    req_id = registry.validate_request_id(request_id)
    if status not in state.TERMINAL_ACK_STATUSES:
        raise state.SessionError('restart settlement requires a terminal status / حالة تسوية غير نهائية', 2)
    layout = registry.run_layout(run_dir)
    try:
        with ControlLock(run_dir, deadline=deadline, clock=clock):
            ack_path = os.path.join(layout['acks_dir'], req_id + '.json')
            req_path = os.path.join(layout['requests_dir'], req_id + '.json')
            existing = store.read(ack_path)
            req = store.read(req_path)
            if not isinstance(existing, dict) and not isinstance(req, dict):
                return None
            if isinstance(existing, dict):
                if existing.get('status') in state.TERMINAL_ACK_STATUSES:
                    return existing
                if existing.get('target_attempt') != target_attempt:
                    return existing
            if isinstance(req, dict) and req.get('target_attempt') != target_attempt:
                return existing if isinstance(existing, dict) else None
            ack = {
                'schema': state.ACK_SCHEMA, 'request_id': req_id, 'command': 'resume',
                'target_attempt': target_attempt, 'attempt_id': target_attempt,
                'operation': state.RESTART_OPERATION, 'status': status, 'reason': reason,
                'acknowledged_at': state.utc_now_iso(),
            }
            if isinstance(req, dict) and req.get('run_id'):
                ack['run_id'] = req['run_id']
            if isinstance(existing, dict):
                for key in ('run_id', 'requested_at'):
                    if key in existing and key not in ack:
                        ack[key] = existing[key]
            ack.update(fields)
            os.makedirs(layout['acks_dir'], exist_ok=True)
            store.atomic_write_json(ack_path, ack)
            prune_control_history_locked(run_dir, store=store)
            return ack
    except state.ControlLockDeadline:
        return None


def read_ack(run_dir, request_id, store=None):
    registry.validate_request_id(request_id)
    return _store(store).read(
        os.path.join(registry.run_layout(run_dir)['acks_dir'], request_id + '.json'))


def read_request(run_dir, request_id, store=None):
    registry.validate_request_id(request_id)
    return _store(store).read(
        os.path.join(registry.run_layout(run_dir)['requests_dir'], request_id + '.json'))


def wait_for_ack(run_dir, request_id, timeout=120.0, poll=0.05, deadline=None,
                 store=None, clock=None):
    store = _store(store)
    clock = _clock(clock)
    if deadline is None:
        deadline = clock.monotonic() + max(0.0, float(timeout))
    while True:
        ack = read_ack(run_dir, request_id, store=store)
        if isinstance(ack, dict):
            return ack
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return None
        clock.sleep(min(poll, remaining))


def wait_for_terminal_ack(run_dir, request_id, deadline, poll=0.05, store=None, clock=None):
    """Wait until a durable terminal acknowledgement exists or the shared deadline passes."""
    store = _store(store)
    clock = _clock(clock)
    while True:
        ack = read_ack(run_dir, request_id, store=store)
        if isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES:
            return ack
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return ack if isinstance(ack, dict) else None
        clock.sleep(min(poll, remaining))


def submit_command(runs_root, run_id, command, target_attempt=None, request_id=None,
                   timeout=120.0, deadline=None, store=None, clock=None,
                   outstanding_scan=None):
    """Write one unique request and wait for its durable acknowledgement."""
    store = _store(store)
    clock = _clock(clock)
    if deadline is None:
        deadline = clock.monotonic() + max(0.0, float(timeout))
    run = registry.load_run(runs_root, run_id, store=store)
    rdir = registry.run_path(runs_root, run_id)
    status = registry.load_status(runs_root, run_id, store=store)
    if target_attempt is None:
        target_attempt = status.get('attempt_id')
    if not isinstance(target_attempt, str) or not target_attempt:
        raise state.SessionError('run %s has no live attempt to target / لا توجد محاولة حية' % run_id, 2)
    if request_id:
        registry.validate_request_id(request_id)
        existing_ack = read_ack(rdir, request_id, store=store)
        if isinstance(existing_ack, dict):
            if existing_ack.get('command') != command or existing_ack.get('target_attempt') != target_attempt:
                raise state.SessionError('request id was already used for another command/target / معرف الطلب مستخدم سابقًا', 2)
            return existing_ack
        existing_req = read_request(rdir, request_id, store=store)
        if isinstance(existing_req, dict):
            if existing_req.get('command') != command or existing_req.get('run_id') != run_id \
                    or existing_req.get('target_attempt') != target_attempt:
                raise state.SessionError('request id collision for another command/target / تعارض معرف الطلب', 2)
            ack = wait_for_terminal_ack(rdir, request_id, deadline, store=store, clock=clock)
            if ack is None:
                return {'schema': state.ACK_SCHEMA, 'request_id': request_id, 'command': command,
                        'target_attempt': target_attempt, 'status': 'pending',
                        'reason': 'no acknowledgement yet / لم يصل إقرار بعد',
                        'request': existing_req}
            return ack
    req = create_request(rdir, run_id, command, target_attempt, request_id=request_id,
                         deadline=deadline, store=store, clock=clock,
                         outstanding_scan=outstanding_scan)
    ack = wait_for_ack(rdir, req['request_id'], timeout=timeout, deadline=deadline,
                       store=store, clock=clock)
    if ack is None:
        return {'schema': state.ACK_SCHEMA, 'request_id': req['request_id'], 'command': command,
                'target_attempt': target_attempt, 'status': 'pending',
                'reason': 'no acknowledgement yet / لم يصل إقرار بعد',
                'request': req}
    return ack


# ---------------------------------------------------------------------------
# Worker-side request classification, priority and settlement
# ---------------------------------------------------------------------------
def evaluate_request(req, run_id, attempt_id, run_state, pending_requests):
    """Classify a structurally valid control request for the live attempt.

    Returns ``(decision, reason)`` where decision is ``'accept'`` or ``'reject'``.
    Stop takes precedence over pending pause requests; pause is refused while a stop
    is already pending. / قبول طلب التحكم أو رفضه مع أولوية الإيقاف
    """
    cmd = req.get('command')
    if cmd not in state.COMMANDS:
        return 'reject', 'unknown command'
    if req.get('run_id') != run_id:
        return 'reject', 'command targets another run'
    if req.get('target_attempt') != attempt_id:
        return 'reject', 'stale command for another attempt'
    if run_state not in ('running', 'paused'):
        return 'reject', 'run is not running or paused'
    if cmd == 'resume' and run_state != 'paused':
        return 'reject', 'run is not paused'
    if cmd == 'pause' and run_state == 'paused':
        return 'reject', 'run is already paused'
    if cmd == 'pause' and any(r.get('command') == 'stop' for r in pending_requests.values()):
        return 'reject', 'stop takes precedence over pause'
    return 'accept', ''


def reject_superseded_pauses(pending_requests, reject_callback):
    """Drop pending pause requests superseded by a newly accepted stop."""
    for pid, preq in list(pending_requests.items()):
        if preq.get('command') == 'pause':
            reject_callback(pid, preq)
            pending_requests.pop(pid, None)


def settle_unread_requests(run_dir, attempt_id, reason, status='rejected',
                           write_ack_fn=None, store=None, clock=None):
    """Give every never-acknowledged request a terminal outcome at shutdown.

    Must be called while holding the control lock and after terminal status is
    persisted, so concurrent admission cannot slip a new request past the scan.
    """
    store = _store(store)
    clock = _clock(clock)
    if write_ack_fn is None:
        def write_ack_fn(rd, rid, cmd, target, st, rsn):
            return write_ack(rd, rid, cmd, target, st, rsn, store=store, clock=clock)
    layout = registry.run_layout(run_dir)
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
        req = store.read(os.path.join(layout['requests_dir'], name))
        cmd = req.get('command') if isinstance(req, dict) and isinstance(req.get('command'), str) else 'unknown'
        target = req.get('target_attempt') if isinstance(req, dict) else None
        write_ack_fn(run_dir, stem, cmd, target or attempt_id, status, reason)
        settled.append(stem)
    return settled


def settle_own_restart(run_dir, run_id, attempt_id, state_name, status, reason='',
                       store=None, clock=None, **fields):
    """Persist the lifecycle outcome of an explicit restart reserved for this attempt.

    Called only while this session owns the real writer lock, at the lifecycle event
    (readiness, completion, failure) that establishes the startup result, so the
    outcome stays durable even when the submitting CLI has already timed out.  The
    settlement is once-only: a later stop, failure or attempt never rewrites a
    terminal acknowledgement, and current run state stays separate from it.
    حجز إعادة التشغيل الصريح يُسوّى مرة واحدة عند حدث دورة الحياة الفعلي
    """
    store = _store(store)
    clock = _clock(clock)
    acks_dir = registry.run_layout(run_dir)['acks_dir']
    try:
        names = sorted(os.listdir(acks_dir))
    except OSError:
        return []
    fields = dict(fields)
    fields.setdefault('state', state_name)
    fields.setdefault('pid', os.getpid())
    fields.setdefault('resumed', True)
    settled = []
    for name in names:
        if not name.endswith('.json') or name.endswith('.tmp'):
            continue
        stem = name[:-5]
        if not paths.REQ_ID_RE.match(stem):
            continue
        ack = store.read(os.path.join(acks_dir, name))
        if not isinstance(ack, dict):
            continue
        if ack.get('status') in state.TERMINAL_ACK_STATUSES:
            continue
        if ack.get('operation') != state.RESTART_OPERATION:
            continue
        if ack.get('target_attempt') != attempt_id:
            continue
        if ack.get('run_id') not in (None, run_id):
            continue
        result = settle_restart_request(
            run_dir, stem, attempt_id, status, reason, store=store, clock=clock, **fields)
        if isinstance(result, dict):
            settled.append(result)
    return settled


# ---------------------------------------------------------------------------
# Duplicate-id observation, retry resolution and result retrieval
# ---------------------------------------------------------------------------
def wait_existing_request(rdir, run_id, request_id, command, deadline,
                          store=None, clock=None):
    """Observe a retained request id without reissuing it.

    Returns None when neither request nor ack exists, otherwise a result dict with
    ``terminal`` and the recorded ack (terminal or latest).  Reusing an id for
    another command/run is refused with the existing conflict error.
    """
    store = _store(store)
    clock = _clock(clock)
    ack = read_ack(rdir, request_id, store=store)
    req = read_request(rdir, request_id, store=store)
    if not isinstance(ack, dict) and not isinstance(req, dict):
        return None
    cmd_seen = ack.get('command') if isinstance(ack, dict) else req.get('command')
    target_seen = (ack.get('target_attempt') if isinstance(ack, dict)
                   else req.get('target_attempt'))
    if cmd_seen != command or (isinstance(req, dict) and req.get('run_id') != run_id) \
            or (isinstance(ack, dict) and ack.get('run_id') not in (None, run_id)):
        raise state.SessionError(
            'request id %s was already used for another command/run / معرف الطلب مستخدم سابقًا'
            % request_id, 2)
    if isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES:
        return {'terminal': True, 'ack': ack, 'command': command, 'target_attempt': target_seen}
    terminal = wait_for_terminal_ack(rdir, request_id, deadline, store=store, clock=clock)
    if isinstance(terminal, dict) and terminal.get('status') in state.TERMINAL_ACK_STATUSES:
        return {'terminal': True, 'ack': terminal, 'command': command,
                'target_attempt': target_seen}
    last = terminal if isinstance(terminal, dict) else (ack if isinstance(ack, dict) else None)
    return {'terminal': False, 'ack': last, 'command': command, 'target_attempt': target_seen}


def read_resume_operation(rdir, run_id, request_id, store=None):
    """Return an already-bound resume operation for request_id, or None."""
    store = _store(store)
    ack = read_ack(rdir, request_id, store=store)
    req = read_request(rdir, request_id, store=store)
    if not isinstance(ack, dict) and not isinstance(req, dict):
        return None
    cmd_seen = ack.get('command') if isinstance(ack, dict) else req.get('command')
    if cmd_seen != 'resume':
        raise state.SessionError(
            'request id %s was already used for command %r; cannot resume / '
            'معرف الطلب مستخدم سابقًا' % (request_id, cmd_seen), 2)
    if isinstance(req, dict) and req.get('run_id') != run_id:
        raise state.SessionError(
            'request id %s belongs to another run / معرف الطلب لتشغيل آخر' % request_id, 2)
    if isinstance(ack, dict) and ack.get('run_id') not in (None, run_id):
        raise state.SessionError(
            'request id %s belongs to another run / معرف الطلب لتشغيل آخر' % request_id, 2)
    target = (ack.get('target_attempt') if isinstance(ack, dict) else None) or \
        (req.get('target_attempt') if isinstance(req, dict) else None)
    if not isinstance(target, str) or not target:
        raise state.SessionError(
            'request id %s has no bound attempt / معرف الطلب بلا محاولة مرتبطة' % request_id, 2)
    operation = ((ack.get('operation') if isinstance(ack, dict) else None) or
                 (req.get('operation') if isinstance(req, dict) else None))
    return {'ack': ack if isinstance(ack, dict) else None,
            'req': req if isinstance(req, dict) else None,
            'target_attempt': target, 'restart': operation == state.RESTART_OPERATION}


def settle_restart_from_outcome(rdir, request_id, attempt_id, outcome, proc=None,
                                deadline=None, store=None, clock=None):
    """Persist the terminal outcome for a reserved restart, if it is terminal."""
    if outcome.get('ready'):
        status, reason = 'applied', ''
    elif outcome.get('outcome') == 'unresolved':
        return None
    else:
        status = 'error'
        reason = str(outcome.get('error') or outcome.get('reason') or
                     outcome.get('outcome') or 'startup failed')
    status_doc = outcome.get('status') if isinstance(outcome.get('status'), dict) else {}
    pid = status_doc.get('pid') or (proc.pid if proc is not None else None)
    return settle_restart_request(
        rdir, request_id, attempt_id, status, reason,
        ready=status == 'applied', outcome=outcome.get('outcome'),
        state=outcome.get('state'), pid=pid, resumed=True, deadline=deadline,
        store=store, clock=clock)


def wait_restart_operation(rdir, request_id, attempt_id, deadline, probe,
                           store=None, clock=None):
    """Resolve a reserved restart from recorded request/ack and attempt evidence."""
    store = _store(store)
    clock = _clock(clock)
    while True:
        ack = read_ack(rdir, request_id, store=store)
        if isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES:
            return {'terminal': True, 'ack': ack}
        outcome = probe(rdir, attempt_id, proc=None, deadline=clock.monotonic())
        if outcome.get('ready') or outcome.get('outcome') in ('failed', 'stopped'):
            settled = settle_restart_from_outcome(
                rdir, request_id, attempt_id, outcome, deadline=deadline,
                store=store, clock=clock)
            if isinstance(settled, dict):
                return {'terminal': True, 'ack': settled}
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return {'terminal': False, 'ack': ack if isinstance(ack, dict) else None}
        clock.sleep(min(0.05, remaining))


def resolve_existing_resume(rdir, run_id, request_id, op, deadline, probe,
                            store=None, clock=None):
    """Return the terminal/pending outcome of an already-bound resume operation."""
    store = _store(store)
    clock = _clock(clock)
    ack = op['ack']
    target = op['target_attempt']
    if isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES:
        return {'terminal': True, 'ack': ack}
    if op['restart']:
        return wait_restart_operation(rdir, request_id, target, deadline, probe,
                                      store=store, clock=clock)
    terminal = wait_for_terminal_ack(rdir, request_id, deadline, store=store, clock=clock)
    if isinstance(terminal, dict) and terminal.get('status') in state.TERMINAL_ACK_STATUSES:
        return {'terminal': True, 'ack': terminal}
    last = terminal if isinstance(terminal, dict) else (ack if isinstance(ack, dict) else None)
    return {'terminal': False, 'ack': last}


def retrieve_result(rdir, run_id, request_id, deadline, probe=None,
                    store=None, clock=None):
    """Retrieve a request's eventual outcome without reissuing it."""
    store = _store(store)
    clock = _clock(clock)
    registry.validate_request_id(request_id)
    ack = read_ack(rdir, request_id, store=store)
    req = read_request(rdir, request_id, store=store)
    if not isinstance(ack, dict) and not isinstance(req, dict):
        raise state.SessionError('no request with id %s for run %s / لا يوجد طلب بهذا المعرف'
                                 % (request_id, run_id), 2)
    command = (ack or {}).get('command') or (req or {}).get('command')
    attempt = (ack or {}).get('target_attempt') or (req or {}).get('target_attempt')
    operation = (ack or {}).get('operation') or (req or {}).get('operation')
    restart = (operation == state.RESTART_OPERATION
               and isinstance(attempt, str) and bool(attempt))
    if isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES:
        return {'terminal': True, 'ack': ack, 'command': command, 'target_attempt': attempt,
                'restart': restart}
    if restart:
        result = wait_restart_operation(rdir, request_id, attempt, deadline, probe,
                                        store=store, clock=clock)
        result.update({'command': command, 'target_attempt': attempt, 'restart': True})
        return result
    terminal = wait_for_terminal_ack(rdir, request_id, deadline, store=store, clock=clock)
    if isinstance(terminal, dict) and terminal.get('status') in state.TERMINAL_ACK_STATUSES:
        return {'terminal': True, 'ack': terminal, 'command': command,
                'target_attempt': attempt, 'restart': False}
    last = terminal if isinstance(terminal, dict) else (ack if isinstance(ack, dict) else None)
    return {'terminal': False, 'ack': last, 'command': command,
            'target_attempt': attempt, 'restart': False}
