"""Shared fixtures and clock doubles for managed-session control tests."""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.session_manager as sm  # noqa: E402


class _ControlledTime:
    """Time proxy forwarding to the real module while tests advance monotonic deterministically."""

    def __init__(self, real):
        self._real = real
        self._base = real.monotonic()
        self._offset = 0.0

    def monotonic(self):
        return self._base + self._offset

    def sleep(self, seconds):
        self._real.sleep(seconds)

    def advance(self, seconds):
        self._offset += float(seconds)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _NoSleepClock(_ControlledTime):
    """Controlled clock that records requested sleeps without sleeping or advancing."""

    def __init__(self, real):
        super().__init__(real)
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)


class _AdvancingClock(_NoSleepClock):
    """Zero-based clock that advances monotonic time by each requested sleep."""

    def monotonic(self):
        return self._offset

    def sleep(self, seconds):
        seconds = float(seconds)
        self.sleeps.append(seconds)
        self._offset += seconds


class _ControlBase:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_control_')
        self.runs = os.path.join(self.tmp, 'runs')
        self.rid, self.rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='ctl')
        self.att = 'att-A'
        self.acks = os.path.join(self.rdir, 'control', 'acks')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def new_session(self, attempt='att-A'):
        s = sm.ManagedSession(self.rdir, self.rid, attempt, 'pretrain')
        s.begin_training(2, 4, 0, 0, processed_total=0)
        return s

    def _clock_run(self, name, state='running', attempt='att-A'):
        runs = os.path.join(self.tmp, name)
        rid, rdir, _ = sm.create_run(runs, {'stage': 'pretrain'}, run_id='clk')
        sm.write_status(runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': state, 'attempt_id': attempt, 'published_completion': False})
        return runs, rid, rdir

    def put(self, command, request_id, attempt=None, **extra):
        return sm.create_request(self.rdir, self.rid, command, attempt or self.att,
                                 request_id=request_id, extra=extra or None)

    def ack(self, request_id):
        return sm.read_ack(self.rdir, request_id)
