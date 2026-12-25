"""Managed session state definitions, schemas, errors and attempt identity.

This is a standard-library leaf module with no I/O, imports or runtime side
effects; it is shared by the session collaborators and the compatibility surface.
"""
import uuid
from datetime import datetime, timezone

RUN_SCHEMA = 'wameed.run.v1'
STATUS_SCHEMA = 'wameed.status.v1'
REQUEST_SCHEMA = 'wameed.request.v1'
ACK_SCHEMA = 'wameed.ack.v1'
METRIC_SCHEMA = 'wameed.metric.v1'
RESTART_OPERATION = 'resume_restart'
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


class ControlLockDeadline(RuntimeError):
    """Internal signal that a caller-supplied deadline expired while acquiring the control lock."""


class PublicationDeadline(RuntimeError):
    """Internal signal that a deadline expired before a request file was published."""


class StopTraining(Exception):
    """Raised at a safe boundary after a cooperative stop was verified and acknowledged."""
    def __init__(self, reason='stop'):
        super().__init__(reason)
        self.reason = reason


class PausedResume(Exception):
    """Internal marker (not raised out of session)."""


def utc_now_iso():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def new_attempt_id():
    return 'att-%s-%s' % (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'), uuid.uuid4().hex[:10])


def session_error_from_path(exc):
    """Map a config path/ID error to the shared session error without reverse imports."""
    return SessionError(getattr(exc, 'msg', str(exc)), getattr(exc, 'code', 2))


def transition_record(command, attempt_id, request_ids=None, epoch=None, batch=None, **extra):
    rec = {
        'command': command, 'attempt_id': attempt_id,
        'request_ids': list(request_ids or []), 'at': utc_now_iso(),
    }
    if epoch is not None:
        rec['epoch'] = int(epoch)
    if batch is not None:
        rec['batch'] = int(batch)
    rec.update(extra)
    return rec
