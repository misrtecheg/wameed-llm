"""Single-attempt lifecycle coordinator composing the extracted session collaborators.

``TrainingSession`` owns the attempt's mutable state (status document, pending
requests, phase clocks, last-save position and writer lock) and delegates pure
calculations, metric rows, persistence layout and durable control settlement to
the sibling session modules.  External services (clock, OS module, JSON
persistence seams, control locks, run layout and argument validation) are
injected explicitly through ``SessionDependencies`` so the legacy trainer
compatibility surface can keep its late-bound patch seams without reverse
imports from this package.
منسق دورة حياة المحاولة الواحدة: يجمع المكونات المستخرجة بتبعيات صريحة ومصدر حالة واحد.
"""
import atexit
import os
import signal
import sys
import time
import uuid

from wameed.config import paths
from wameed.runtime.sessions import control, metrics, progress, registry, state
from wameed.storage.locks import RunLock

ENV_RUN_DIR = 'WAMEED_MANAGED_RUN_DIR'
ENV_RUN_ID = 'WAMEED_RUN_ID'
ENV_ATTEMPT_ID = 'WAMEED_ATTEMPT_ID'
ENV_RUNS_ROOT = 'WAMEED_RUNS_ROOT'
ENV_STAGE = 'WAMEED_SESSION_STAGE'


class SessionDependencies:
    """Explicit services and seams required to run one training attempt.

    Every collaborator is bound to the supplied clock, OS module and persistence
    policy.  Callers such as the legacy compatibility layer may provide
    late-bound adapters so existing module patch points remain effective.
    """

    def __init__(self, *, clock=None, os_module=None, read_json=None,
                 atomic_write_json=None, write_ack=None, create_request=None,
                 control_lock=None, settle_unread=None, settle_own_restart=None,
                 run_layout=None, validate_run_id=None,
                 validate_args_against_run=None, run_lock=None):
        self.clock = clock if clock is not None else time
        self.os_module = os_module if os_module is not None else os
        self.run_layout = (run_layout if run_layout is not None
                           else registry.run_layout)
        self.validate_run_id = (validate_run_id if validate_run_id is not None
                                else registry.validate_run_id)
        self.validate_args_against_run = (
            validate_args_against_run if validate_args_against_run is not None
            else registry.validate_args_against_run)
        self.run_lock = run_lock if run_lock is not None else RunLock
        store = registry.JsonPersistence(clock=self.clock, os_module=self.os_module)
        self.read_json = read_json if read_json is not None else store.read_json
        self.atomic_write_json = (
            atomic_write_json if atomic_write_json is not None
            else store.atomic_write_json)
        clock_obj = self.clock
        if write_ack is not None:
            self.write_ack = write_ack
        else:
            def _write_ack(run_dir, request_id, command, target_attempt, status,
                           reason='', **fields):
                return control.write_ack(
                    run_dir, request_id, command, target_attempt, status, reason,
                    store=store, clock=clock_obj, **fields)
            self.write_ack = _write_ack
        if create_request is not None:
            self.create_request = create_request
        else:
            def _create_request(run_dir, run_id, command, target_attempt,
                                request_id=None, extra=None, deadline=None):
                return control.create_request(
                    run_dir, run_id, command, target_attempt,
                    request_id=request_id, extra=extra, deadline=deadline,
                    store=store, clock=clock_obj)
            self.create_request = _create_request
        if control_lock is not None:
            self.control_lock = control_lock
        else:
            def _control_lock(run_dir, deadline=None):
                return control.ControlLock(
                    run_dir, deadline=deadline, clock=clock_obj)
            self.control_lock = _control_lock
        if settle_unread is not None:
            self.settle_unread = settle_unread
        else:
            def _settle_unread(run_dir, attempt_id, reason, status='rejected'):
                return control.settle_unread_requests(
                    run_dir, attempt_id, reason, status=status,
                    write_ack_fn=self.write_ack, store=store, clock=clock_obj)
            self.settle_unread = _settle_unread
        if settle_own_restart is not None:
            self.settle_own_restart = settle_own_restart
        else:
            def _settle_own_restart(run_dir, run_id, attempt_id, state_name,
                                    status, reason='', **fields):
                return control.settle_own_restart(
                    run_dir, run_id, attempt_id, state_name, status, reason,
                    store=store, clock=clock_obj, **fields)
            self.settle_own_restart = _settle_own_restart


class TrainingSession:
    """Single coordinator of one managed training attempt and its lifecycle."""

    FULL_HEARTBEAT_INTERVAL = 0.5
    STATUS_FLUSH_INTERVAL = 0.2
    STALE_THRESHOLD = 15.0

    def __init__(self, run_dir, run_id, attempt_id, stage, deps=None):
        self._deps = deps if deps is not None else SessionDependencies()
        os_mod = self._deps.os_module
        self.run_dir = os_mod.path.abspath(run_dir)
        self.layout = self._deps.run_layout(self.run_dir)
        self.run_id = self._deps.validate_run_id(run_id)
        self.attempt_id = attempt_id
        self.stage = stage
        self._metrics = metrics.AttemptMetrics(
            self.layout['metrics_jsonl'], self.run_id, self.attempt_id, self.stage)
        self.run = None
        self.lock = self._deps.run_lock(self.layout['writer_lock'])
        self.signaled = 0
        self._signal_flag = False
        self.state = 'starting'
        self.args = None
        self.status = {'schema': state.STATUS_SCHEMA, 'run_id': self.run_id,
                       'state': 'starting', 'attempt_id': self.attempt_id,
                       'stage': self.stage}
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

    def _lock_control(self):
        return self._deps.control_lock(self.run_dir)

    # ---- construction / environment ----
    @classmethod
    def from_env(cls, stage):
        rdir = os.environ.get(ENV_RUN_DIR)
        if not rdir:
            return None
        run_id = os.environ.get(ENV_RUN_ID)
        attempt_id = os.environ.get(ENV_ATTEMPT_ID)
        if not run_id or not attempt_id:
            raise state.SessionError(
                'managed session environment is incomplete / بيئة الجلسة ناقصة', 2)
        env_stage = os.environ.get(ENV_STAGE)
        if env_stage and env_stage != stage:
            raise state.SessionError(
                'managed session stage mismatch / مرحلة الجلسة غير مطابقة', 2)
        return cls(rdir, run_id, attempt_id, stage)

    def acquire(self, args):
        """Validate frozen run.json and acquire the single live-writer lock."""
        os_mod = self._deps.os_module
        if os_mod.environ.get('WORLD_SIZE') and int(os_mod.environ.get('WORLD_SIZE', '1')) > 1:
            raise state.SessionError(
                'managed runs reject multi-rank distributed training before writing / '
                'التدريب الموزع غير مدعوم في الجلسات المُدارة', 2)
        self.args = args
        layout = self.layout
        run = self._deps.read_json(layout['run_json'])
        if not isinstance(run, dict) or run.get('schema') != state.RUN_SCHEMA:
            raise state.SessionError(
                'managed run has no valid immutable run.json / ملف التشغيل غير صالح', 2)
        if run.get('run_id') != self.run_id or run.get('session_id') != self.run_id:
            raise state.SessionError(
                'managed run identity mismatch / هوية التشغيل غير متطابقة', 2)
        self.run = run
        self._deps.validate_args_against_run(run, args, self.stage)
        old_status = self._deps.read_json(layout['status_json'], {}) or {}
        if not self.lock.acquire():
            raise state.SessionError(
                'another live writer already owns run %s / كاتب حي آخر يملك التشغيل'
                % self.run_id, 12)
        self._acquired = True
        self.status = dict(old_status) if isinstance(old_status, dict) else {}
        self.status.update({
            'schema': state.STATUS_SCHEMA, 'run_id': self.run_id, 'stage': self.stage,
            'attempt_id': self.attempt_id, 'pid': os_mod.getpid(), 'state': 'starting',
            'previous_attempt_id': old_status.get('attempt_id') if
            old_status.get('attempt_id') != self.attempt_id else old_status.get('previous_attempt_id'),
            'started_at': state.utc_now_iso(), 'last_status_update': state.utc_now_iso(),
            'last_status_update_unix': self._deps.clock.time(), 'error': None,
            'pending_request': None, 'pending_requests': [],
        })
        if old_status.get('attempt_id') and old_status.get('attempt_id') != self.attempt_id and \
                old_status.get('state') in state.ACTIVE_STATES:
            self.status['stale_attempt_replaced'] = old_status.get('attempt_id')
        self._active_offset = float(old_status.get('active_elapsed_seconds') or 0.0)
        self._active_started = self._deps.clock.monotonic()
        self._last_save_pos = None
        if isinstance(old_status.get('last_verified_save'), dict):
            pos = old_status['last_verified_save']
            if isinstance(pos.get('epoch'), int) and isinstance(pos.get('batch'), int):
                self._last_save_pos = (pos['epoch'], pos['batch'])
                self._last_save_global = pos.get('global_completed_batches', 0) or 0
        self._deps.atomic_write_json(layout['writer_json'], {
            'schema': 'wameed.writer.v1', 'run_id': self.run_id,
            'attempt_id': self.attempt_id, 'pid': os_mod.getpid(),
            'started_at': state.utc_now_iso()})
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
            if self.state in state.ACTIVE_STATES:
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
        return progress.active_elapsed(self._active_offset, self._active_started,
                                       self._paused_at, self.state,
                                       clock=self._deps.clock)

    def _freeze_active(self):
        self._active_offset, self._active_started = progress.freeze_active(
            self._active_offset, self._active_started, self._paused_at, self.state,
            clock=self._deps.clock)

    @staticmethod
    def progress_numbers(epoch_index, step, epochs, iters):
        return progress.progress_numbers(epoch_index, step, epochs, iters)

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
        fields = progress.begin_fields(epochs, iters, start_epoch, start_step,
                                       resume_position, self.status, counters=counters,
                                       processed_total=processed_total)
        self._plan_epochs = fields['plan_epochs']
        self._plan_iters = fields['plan_iters']
        self._start_epoch, self._start_step = int(start_epoch), int(start_step)
        self._last_save_pos = fields['last_save_pos']
        self._last_save_global = fields['last_save_global']
        self.state = 'running'
        self._active_started = self._deps.clock.monotonic()
        self.status.update(fields['status_fields'])
        self.status.update({
            'state': 'running',
            'published_completion': False,
            'validation_loss': None,
            'validation_status': self._validation_status,
            'error': None,
        })
        if resume_position is not None:
            durable_epoch, durable_step = fields['durable_position']
            self.status['last_verified_save'] = {
                'epoch': durable_epoch, 'batch': durable_step,
                'global_completed_batches': self._last_save_global,
                'time': state.utc_now_iso(), 'gid': resume_gid,
            }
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
            self.append_metric(self._metrics.validation_extra(float(loss), status_text))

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
        self.status.update(progress.apply_batch_fields(
            self.status, epoch, step, epochs, iters,
            optimizer_attempt=optimizer_attempt, update_applied=update_applied))
        self.status.update({
            'training_loss': self._loss, 'aux_loss': self._aux_loss, 'lr': self._lr,
        })
        if boundary or log:
            self.append_metric()
        self._flush(force=bool(boundary), derived=True)

    def append_metric(self, extra=None):
        losses = {'training_loss': self._loss, 'aux_loss': self._aux_loss, 'lr': self._lr}
        return self._metrics.append(self.status, losses, self.active_elapsed(), extra=extra)

    # ---- save / transition state ----
    def _transition_record(self, command, request_ids=None, epoch=None, batch=None, **extra):
        return state.transition_record(command, self.attempt_id, request_ids=request_ids,
                                       epoch=epoch, batch=batch, **extra)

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
            'at': state.utc_now_iso(),
        }

    def _write_save_acks(self, reqs, save_info):
        for req in reqs:
            self._deps.write_ack(self.run_dir, req['request_id'], 'save', self.attempt_id,
                                 'applied', '', save=save_info)

    def _defer_stop_ack(self, req, **fields):
        self._deferred_stop_acks.append((req['request_id'], dict(fields)))

    def _write_deferred_stop_acks(self):
        deferred, self._deferred_stop_acks = self._deferred_stop_acks, []
        for req_id, fields in deferred:
            self._deps.write_ack(self.run_dir, req_id, 'stop', self.attempt_id,
                                 'applied', '', **fields)

    def mark_verified_save(self, epoch, step, gid, time_text=None):
        global_pos = progress.global_position(epoch, step, self._plan_iters)
        self._last_save_pos = (int(epoch), int(step))
        self._last_save_global = global_pos
        self.status.update({
            'last_verified_save': {
                'epoch': int(epoch), 'batch': int(step),
                'global_completed_batches': global_pos,
                'time': time_text or state.utc_now_iso(), 'gid': gid,
            },
            'durable_completed_batches': global_pos,
        })
        self.append_metric(self._metrics.verified_save_extra(gid))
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
            'failed_at': state.utc_now_iso(),
        })
        self._set_transition('fail', [rid for rid, _r in pending],
                             epoch=epoch, batch=step, error=reason)
        with self._lock_control():
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'attempt failed before request was processed: %s' % reason, status='error')
        for req_id, req in pending:
            self._deps.write_ack(self.run_dir, req_id, req['command'], self.attempt_id,
                                 'error', reason)
        return reason

    def _settle_unread_requests_locked(self, reason, status='rejected'):
        """Give every never-acknowledged request a terminal outcome at shutdown.

        Must be called while holding the control lock and after terminal status is
        persisted, so concurrent admission cannot slip a new request past the scan.
        """
        return self._deps.settle_unread(
            self.run_dir, self.attempt_id, reason, status=status)

    def _settle_own_restart(self, status, reason='', **fields):
        """Persist the lifecycle outcome of an explicit restart reserved for this attempt.

        Called only while this session owns the real writer lock, at the lifecycle event
        (readiness, completion, failure) that establishes the startup result, so the
        outcome stays durable even when the submitting CLI has already timed out.  The
        settlement is once-only: a later stop, failure or attempt never rewrites a
        terminal acknowledgement, and current run state stays separate from it.
        حجز إعادة التشغيل الصريح يُسوّى مرة واحدة عند حدث دورة الحياة الفعلي
        """
        return self._deps.settle_own_restart(
            self.run_dir, self.run_id, self.attempt_id, self.state, status, reason,
            **fields)

    def _reject(self, req, reason):
        self._deps.write_ack(self.run_dir, req['request_id'], req['command'],
                             self.attempt_id, 'rejected', reason)

    def _accept(self, req):
        if req['request_id'] in self._seen:
            return False
        self._seen.add(req['request_id'])
        self._pending[req['request_id']] = req
        self._deps.write_ack(self.run_dir, req['request_id'], req['command'],
                             self.attempt_id, 'accepted', '')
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
        os_mod = self._deps.os_module
        if self._signal_flag:
            self._signal_flag = False
            # Map the first Ctrl+C to the same cooperative stop request.
            req_id = 'signal-' + uuid.uuid4().hex
            req = self._deps.create_request(
                self.run_dir, self.run_id, 'stop', self.attempt_id,
                request_id=req_id, extra={'source': 'signal'})
            self._accept(req)
        req_dir = self.layout['requests_dir']
        try:
            names = sorted(os_mod.listdir(req_dir))
        except OSError:
            names = []
        for name in names:
            if not name.endswith('.json'):
                continue
            stem = name[:-5]
            acks = self.layout['acks_dir']
            ack_path = os_mod.path.join(acks, stem + '.json')
            if os_mod.path.exists(ack_path):
                existing_ack = self._deps.read_json(ack_path)
                # An old attempt's unresolved acknowledgement must be settled, never
                # replayed against this writer and never left pending forever.
                if isinstance(existing_ack, dict) \
                        and not control.ack_is_terminal(existing_ack) \
                        and existing_ack.get('target_attempt') != self.attempt_id:
                    self._deps.write_ack(
                        self.run_dir, stem,
                        existing_ack.get('command') or 'unknown',
                        existing_ack.get('target_attempt'), 'rejected',
                        'stale command for another attempt')
                continue
            req = self._deps.read_json(os_mod.path.join(req_dir, name))
            if not isinstance(req, dict) or req.get('schema') != state.REQUEST_SCHEMA:
                self._deps.write_ack(self.run_dir, stem, 'unknown', self.attempt_id,
                                     'rejected', 'malformed control request')
                continue
            req_id = req.get('request_id')
            if req_id != stem or not paths.REQ_ID_RE.match(str(req_id)):
                self._deps.write_ack(self.run_dir, stem, str(req.get('command')),
                                     self.attempt_id, 'rejected', 'malformed request id')
                continue
            decision, reason = control.evaluate_request(
                req, self.run_id, self.attempt_id, self.state, self._pending)
            if decision == 'reject':
                self._reject(req, reason)
                continue
            if req['command'] == 'stop':
                # Stop supersedes an as-yet-unapplied pause.
                control.reject_superseded_pauses(
                    self._pending,
                    lambda pid, preq: self._deps.write_ack(
                        self.run_dir, pid, 'pause', self.attempt_id, 'rejected',
                        'stop takes precedence over pause'))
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
            self._deps.write_ack(self.run_dir, req['request_id'], req['command'],
                                 self.attempt_id, 'rejected', reason)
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
                raise state.SessionError(
                    'cannot confirm stop: save verification failed / فشل التحقق من الحفظ', 10)
            self._settle_stop_transition(
                epoch, step, stops, {'epoch': int(epoch), 'batch': int(step)},
                while_paused=False)
            raise state.StopTraining('stop requested')
        if pauses:
            verified = self._verify_or_fail(verify_fn)
            if not verified:
                raise state.SessionError(
                    'cannot confirm pause: save verification failed / فشل التحقق من الحفظ', 10)
            save_info = {'epoch': int(epoch), 'batch': int(step)}
            saves = [req for req in self._pending.values() if req['command'] == 'save']
            for req in list(pauses) + saves:
                self._pending.pop(req['request_id'], None)
            self._freeze_pause()
            self.state = 'paused'
            self.status['state'] = 'paused'
            self.status['paused_at'] = state.utc_now_iso()
            self._paused_at = self._deps.clock.monotonic()
            self._pending_status_fields()
            self._record_last_save(save_info, saves)
            self._set_transition(
                'pause', [r['request_id'] for r in pauses], epoch=epoch, batch=step,
                gid=self._verified_gid(),
                save_request_ids=[r['request_id'] for r in saves])
            # Persist paused state with the attempt identity before exposing applied acks.
            self._flush(force=True, derived=True)
            for req in pauses:
                self._deps.write_ack(self.run_dir, req['request_id'], 'pause',
                                     self.attempt_id, 'applied', '',
                                     epoch=int(epoch), batch=int(step))
            self._write_save_acks(saves, save_info)
            self._wait_while_paused(epoch, step, verify_fn)
        return 'continue'

    def _freeze_pause(self):
        self._active_offset, self._paused_at = progress.freeze_pause(
            self._active_offset, self._active_started, clock=self._deps.clock)
        self._active_started = None

    def _wait_while_paused(self, epoch, step, verify_fn):
        last_hb = 0.0
        while True:
            self.poll_requests()
            stops = self.has_pending('stop')
            if stops:
                if not self._verify_or_fail(verify_fn):
                    raise state.SessionError(
                        'cannot confirm stop while paused: verification failed', 10)
                self._settle_stop_transition(
                    epoch, step, stops,
                    {'epoch': int(epoch), 'batch': int(step), 'reused': True},
                    while_paused=True)
                raise state.StopTraining('stop while paused')
            resumes = self.has_pending('resume')
            saves = self.has_pending('save')
            if saves:
                if not self._verify_or_fail(verify_fn):
                    raise state.SessionError(
                        'cannot confirm save while paused: verification failed', 10)
                self.apply_save_requests(
                    {'epoch': int(epoch), 'batch': int(step), 'reused': True})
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
                    self._deps.write_ack(self.run_dir, req['request_id'], 'resume',
                                         self.attempt_id, 'applied', '',
                                         epoch=int(epoch), batch=int(step))
                return 'resume'
            now = self._deps.clock.monotonic()
            if now - last_hb >= self.FULL_HEARTBEAT_INTERVAL:
                self._flush(force=True, derived=True)
                last_hb = now
            self._deps.clock.sleep(0.05)

    def _suspend_paused_clock(self):
        if self._paused_at is not None:
            self._paused_at = None
        self._active_started = None

    def _resume_paused_clock(self):
        self._paused_at = None
        self._active_started = progress.resume_paused_clock(clock=self._deps.clock)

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
            'publication': publication or {}, 'pending_request': None,
            'pending_requests': [], 'error': None,
            'completed_at': state.utc_now_iso(),
        })
        self._set_transition('complete', [rid for rid, _req in pending],
                             gid=self._verified_gid())
        self.append_metric(self._metrics.completed_extra())
        with self._lock_control():
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'plan completed before request was processed')
            if self._acquired:
                self._settle_own_restart('applied', '', ready=True,
                                         outcome='completed', state='completed')
        self.release()
        for req in saves:
            self._deps.write_ack(self.run_dir, req['request_id'], 'save',
                                 self.attempt_id, 'applied', '')
        for req, reason in rejected:
            self._deps.write_ack(self.run_dir, req['request_id'], req['command'],
                                 self.attempt_id, 'rejected', reason)

    def finish_stopped(self):
        startup_pending = self._acquired and self.state == 'starting'
        self._suspend_paused_clock()
        self.state = 'stopped'
        self.status.update({'state': 'stopped', 'published_completion': False,
                            'pending_request': None, 'pending_requests': [],
                            'stopped_at': state.utc_now_iso()})
        last_transition = self.status.get('last_transition')
        if not isinstance(last_transition, dict) or last_transition.get('attempt_id') != self.attempt_id:
            self._set_transition('stop', gid=self._verified_gid())
        with self._lock_control():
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
                            'failed_at': state.utc_now_iso()})
        self._set_transition('fail', [rid for rid, _req in pending], error=reason)
        with self._lock_control():
            self._flush(force=True, derived=True)
            self._settle_unread_requests_locked(
                'attempt failed before request was processed: %s' % reason, status='error')
            if startup_pending:
                self._settle_own_restart('error', reason, ready=False,
                                         outcome='failed', state='failed')
        self.release()
        for req_id, req in pending:
            self._deps.write_ack(self.run_dir, req_id, req['command'],
                                 self.attempt_id, 'error', reason)

    def release(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._deps.atomic_write_json(self.layout['writer_json'], {
                'schema': 'wameed.writer.v1', 'run_id': self.run_id,
                'attempt_id': self.attempt_id, 'pid': self._deps.os_module.getpid(),
                'released_at': state.utc_now_iso(), 'released': True})
        except OSError:
            pass
        self.lock.release()

    # ---- status / rendering ----
    def _derived(self):
        return progress.derived_fields(
            self.status, self.state, self._active_offset, self._active_started,
            self._paused_at, self._plan_epochs, self._plan_iters,
            self.STALE_THRESHOLD, clock=self._deps.clock)

    def _flush(self, force=False, derived=False):
        if self._closed:
            return dict(self.status)
        clock = self._deps.clock
        now = clock.monotonic()
        if not force and now - self._last_flush < self.STATUS_FLUSH_INTERVAL:
            return self.status
        self._last_flush = now
        self.status['last_status_update'] = state.utc_now_iso()
        self.status['last_status_update_unix'] = clock.time()
        if derived:
            self.status.update(self._derived())
        payload = dict(self.status)
        payload['schema'] = state.STATUS_SCHEMA
        payload['run_id'] = self.run_id
        self._deps.atomic_write_json(self.layout['status_json'], payload)
        return payload

    @staticmethod
    def bar(fraction, width=30):
        return progress.bar(fraction, width=width)

    @classmethod
    def render_progress(cls, status):
        """Two progress bars and confirmed state, safe for UTF-8 or redirected output."""
        return progress.render_progress(status)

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
