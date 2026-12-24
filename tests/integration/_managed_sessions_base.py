"""P4.1 focused tests: shared managed sessions, durable control channel, locking and CLI handoff.

Synthetic CPU fixtures only; all managed runs and artifacts stay in isolated temp roots and
are removed after each test. تشغيلات CPU صغيرة مؤقتة فقط لاختبار إدارة الجلسات.
"""
import hashlib
import json
import glob
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import trainer.session_manager as sm  # noqa: E402
import trainer.trainer_utils as tu  # noqa: E402

PY = sys.executable
CLI = os.path.join(ROOT, 'scripts', 'training_session.py')
TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
TOK_PATH = os.path.join(ROOT, 'model')

SPAWN_WRAPPER = r"""import json, os, sys, time
ROOT = os.environ['P4ROOT']
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from trainer import session_manager as sm
COUNT = os.environ['P4COUNT']
MODE = os.environ.get('P4SPAWN_MODE', 'fail')

def spawn(run, attempt_id, resume=False, extra_env=None):
    with open(COUNT, 'a', encoding='utf-8') as fh:
        fh.write('1\n')
        fh.flush()
    if MODE == 'fail':
        raise RuntimeError('P4_SPAWN_SENTINEL')
    rdir = os.path.abspath(run['paths']['run_dir'])
    if MODE == 'complete':
        status = sm.read_json(os.path.join(rdir, 'status.json'), {}) or {}
        status.update({'schema': sm.STATUS_SCHEMA, 'run_id': run['run_id'],
                       'stage': run.get('stage'), 'attempt_id': attempt_id,
                       'state': 'completed', 'published_completion': True})
        sm.atomic_write_json(os.path.join(rdir, 'status.json'), status)
    elif MODE != 'noop':
        raise RuntimeError('bad spawn mode')
    return None, os.path.join(rdir, 'logs', 'trainer.log'), ['fake-trainer']

sm.spawn_trainer = spawn
signal_prefix = os.environ.get('P4LOCKSIGNAL')
if signal_prefix:
    _orig_lock_acquire = sm.RunLock.acquire
    def _signalling_acquire(self):
        ok = _orig_lock_acquire(self)
        if not ok:
            name = os.path.basename(self.path)
            if name in ('control.lock', 'spawn.lock'):
                flag = signal_prefix + '.' + name + '.' + str(os.getpid())
                if not os.path.exists(flag):
                    with open(flag, 'w', encoding='utf-8') as fh:
                        fh.write('failed')
        return ok
    sm.RunLock.acquire = _signalling_acquire
slow_requests = os.environ.get('P4SLOWREQUEST')
if slow_requests:
    _orig_fsync = sm._fsync_file
    def _slow_request_fsync(fh):
        name = str(getattr(fh, 'name', '')).replace(chr(92), '/')
        if '/control/requests/' in name:
            marker = os.environ.get('P4PUBMARK')
            if marker:
                with open(marker, 'a', encoding='utf-8') as mf:
                    mf.write(name + '\n')
            time.sleep(float(slow_requests))
        return _orig_fsync(fh)
    sm._fsync_file = _slow_request_fsync
start = os.environ.get('P4START')
if start:
    ready = os.environ.get('P4READY') or (start + '.ready.' + str(os.getpid()))
    with open(ready, 'w', encoding='utf-8') as fh:
        fh.write('ready')
    deadline = time.monotonic() + 30.0
    while not os.path.exists(start) and time.monotonic() < deadline:
        time.sleep(0.005)
import training_session as ts
sys.exit(ts.main(sys.argv[1:]))
"""

RESTART_WORKER = r"""import argparse
import os
import sys
import time

ROOT = os.environ['P4ROOT']
sys.path.insert(0, ROOT)
from trainer import session_manager as sm

rdir, rid, att = sys.argv[1], sys.argv[2], sys.argv[3]
mode = os.environ.get('P4WORKER_MODE', 'ready_stop')
barrier = os.environ.get('P4WORKER_BARRIER')
marker = os.environ.get('P4WORKER_MARKER')
pidfile = os.environ.get('P4WORKER_PID')
if pidfile:
    with open(pidfile, 'w', encoding='utf-8') as fh:
        fh.write(str(os.getpid()))

def mark(suffix):
    if marker:
        with open(marker + '.' + suffix, 'w', encoding='utf-8') as fh:
            fh.write(att)

mark('launched')
if barrier:
    deadline = time.monotonic() + 30.0
    while not os.path.exists(barrier) and time.monotonic() < deadline:
        time.sleep(0.005)
sess = sm.ManagedSession(rdir, rid, att, 'pretrain')
args = argparse.Namespace(save_dir=os.path.join(rdir, 'exports'),
                          resume_dir=os.path.join(rdir, 'checkpoints'))
try:
    sess.acquire(args)
    if mode == 'fail_before_ready':
        mark('before_ready')
        raise RuntimeError('synthetic startup failure before ready')
    sess.begin_training(2, 4, 0, 0, processed_total=0)
    mark('ready')
    if mode == 'complete':
        sess.finish_completed({'synthetic': True})
        mark('completed')
        sys.exit(0)
    while True:
        sess.poll_requests()
        if sess.has_pending('stop'):
            try:
                sess.act_on_boundary(0, 1, 2, 4, verify_fn=lambda: True)
            except sm.StopTraining:
                sess.finish_stopped()
                mark('stopped')
                sys.exit(0)
        time.sleep(0.02)
except SystemExit:
    raise
except BaseException as exc:
    try:
        sess.record_failure(exc)
    except Exception:
        pass
    mark('failed')
    raise
"""

WORKER_WRAPPER = r"""import os
import subprocess
import sys

ROOT = os.environ['P4ROOT']
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from trainer import session_manager as sm

COUNT = os.environ['P4COUNT']
WRAPPER_MODE = os.environ.get('P4SPAWN_MODE', 'worker')

def spawn(run, attempt_id, resume=False, extra_env=None):
    with open(COUNT, 'a', encoding='utf-8') as fh:
        fh.write('1\n')
        fh.flush()
    if WRAPPER_MODE == 'fail':
        raise RuntimeError('P4_SPAWN_SENTINEL')
    rdir = os.path.abspath(run['paths']['run_dir'])
    if WRAPPER_MODE == 'complete':
        status = sm.read_json(os.path.join(rdir, 'status.json'), {}) or {}
        status.update({'schema': sm.STATUS_SCHEMA, 'run_id': run['run_id'],
                       'stage': run.get('stage'), 'attempt_id': attempt_id,
                       'state': 'completed', 'published_completion': True})
        sm.atomic_write_json(os.path.join(rdir, 'status.json'), status)
        return None, os.path.join(rdir, 'logs', 'trainer.log'), ['fake-trainer']
    if WRAPPER_MODE == 'worker':
        worker = os.environ['P4WORKER']
        log_path = os.path.join(rdir, 'logs', 'trainer.log')
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        env = dict(os.environ)
        for k in ('WAMEED_MANAGED_RUN_DIR', 'WAMEED_RUN_ID', 'WAMEED_ATTEMPT_ID',
                  'WAMEED_SESSION_STAGE', 'WAMEED_RUNS_ROOT', 'WORLD_SIZE',
                  'RANK', 'LOCAL_RANK'):
            env.pop(k, None)
        env['P4ROOT'] = ROOT
        with open(log_path, 'ab') as logf:
            kwargs = {'cwd': ROOT, 'env': env, 'stdin': subprocess.DEVNULL,
                      'stdout': logf, 'stderr': subprocess.STDOUT, 'close_fds': True}
            if os.name == 'nt':
                kwargs['creationflags'] = 0x00000008 | 0x00000200
            else:
                kwargs['start_new_session'] = True
            proc = subprocess.Popen(
                [sys.executable, '-B', worker, rdir, run['run_id'], attempt_id],
                **kwargs)
        return proc, log_path, ['fake-worker']
    raise RuntimeError('bad spawn mode')

sm.spawn_trainer = spawn
import training_session as ts
sys.exit(ts.main(sys.argv[1:]))
"""

POPEN_FAIL_WRAPPER = r"""import os
import sys

ROOT = os.environ['P4ROOT']
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from trainer import session_manager as sm

COUNT = os.environ['P4COUNT']

def failing_popen(*args, **kwargs):
    with open(COUNT, 'a', encoding='utf-8') as fh:
        fh.write('1\n')
        fh.flush()
    raise OSError('P4_POPEN_SENTINEL')

sm.subprocess.Popen = failing_popen
import training_session as ts
sys.exit(ts.main(sys.argv[1:]))
"""


def write_pretrain_data(path, n=8):
    with open(path, 'w', encoding='utf-8') as f:
        for i in range(n):
            f.write(json.dumps({'text': 'جملة تدريب مُدار فريدة رقم %d لاختبار الجلسات.' % (i + 1)},
                               ensure_ascii=False) + '\n')


def write_val_data(path, n=4):
    with open(path, 'w', encoding='utf-8') as f:
        for i in range(n):
            f.write(json.dumps({'text': 'جملة تحقق مستقلة فريدة رقم %d للجلسات.' % (i + 1)},
                               ensure_ascii=False) + '\n')


def write_sft_data(path):
    rows = [
        {'instruction': 'اشرح دورة الماء بإيجاز للجلسات.', 'response': 'تتبخر المياه ثم تتكاثف ثم تهطل.'},
        {'instruction': 'ما وظيفة القلب في جسم الإنسان؟', 'response': 'يضخ الدم إلى أنحاء الجسم.'},
        {'instruction': 'What is the capital of Japan?', 'response': 'Tokyo.'},
    ]
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

class _ManagedSessionBase:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_sessions_')
        self.runs = os.path.join(self.tmp, 'runs')
        self.children = []
        self.spawn_wrapper = os.path.join(self.tmp, 'spawn_wrapper.py')
        with open(self.spawn_wrapper, 'w', encoding='utf-8') as fh:
            fh.write(SPAWN_WRAPPER)

    def tearDown(self):
        for pid in list(self.children):
            self.terminate_tree(pid)
        time.sleep(0.1)
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def terminate_tree(pid):
        if not pid:
            return
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            try:
                os.killpg(pid, signal.SIGTERM)
            except Exception:
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass

    def env(self, extra=None):
        env = dict(os.environ)
        for key in list(env):
            if key.startswith('WAMEED_MANAGED_') or key in (
                    'WAMEED_RUN_ID', 'WAMEED_ATTEMPT_ID', 'WAMEED_RUNS_ROOT',
                    'WAMEED_SESSION_STAGE', 'WORLD_SIZE', 'RANK', 'LOCAL_RANK'):
                env.pop(key, None)
        env.update({'WAMEED_P1_SANDBOX': self.tmp, 'PYTHONIOENCODING': 'utf-8'})
        if extra:
            env.update({k: str(v) for k, v in extra.items()})
        return env

    def cli(self, *args, timeout=180, env_extra=None):
        return subprocess.run([PY, '-B', CLI] + list(args), cwd=ROOT, env=self.env(env_extra),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding='utf-8', errors='replace', timeout=timeout)

    def cli_json(self, *args, timeout=180, env_extra=None, expect=0):
        p = self.cli(*args, timeout=timeout, env_extra=env_extra)
        self.assertEqual(p.returncode, expect, p.stdout[-3000:])
        if expect == 0:
            return json.loads(p.stdout)
        return p.stdout

    def cli_wrapped(self, mode, *args, timeout=60, env_extra=None):
        count = os.path.join(self.tmp, 'spawn-count-%s.txt' % uuid.uuid4().hex)
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': mode})
        if env_extra:
            env.update({k: str(v) for k, v in env_extra.items()})
        p = subprocess.run([PY, '-B', self.spawn_wrapper] + list(args), cwd=ROOT, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding='utf-8', errors='replace', timeout=timeout)
        calls = 0
        if os.path.isfile(count):
            with open(count, encoding='utf-8') as fh:
                calls = sum(1 for line in fh if line.strip())
        return p, calls

    def read_status(self, run_id):
        return sm.read_json(os.path.join(self.runs, run_id, 'status.json'), {}) or {}

    def wait_for(self, predicate, timeout=60.0, interval=0.05):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = predicate()
            if last:
                return last
            time.sleep(interval)
        return last

    def cli_env(self, script, *args, env=None, timeout=180):
        return subprocess.run([PY, '-B', script] + list(args), cwd=ROOT,
                              env=env or self.env(), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', timeout=timeout)

    def write_worker_scripts(self):
        worker = os.path.join(self.tmp, 'restart_worker.py')
        wrapper = os.path.join(self.tmp, 'worker_wrapper.py')
        popen_wrapper = os.path.join(self.tmp, 'popen_fail_wrapper.py')
        with open(worker, 'w', encoding='utf-8') as fh:
            fh.write(RESTART_WORKER)
        with open(wrapper, 'w', encoding='utf-8') as fh:
            fh.write(WORKER_WRAPPER)
        with open(popen_wrapper, 'w', encoding='utf-8') as fh:
            fh.write(POPEN_FAIL_WRAPPER)
        return worker, wrapper, popen_wrapper

    def worker_env(self, worker, mode='ready_stop', barrier=None, marker=None, pidfile=None):
        count = os.path.join(self.tmp, 'worker-count-%s.txt' % uuid.uuid4().hex)
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'worker',
                        'P4WORKER': worker, 'P4WORKER_MODE': mode})
        if barrier:
            env['P4WORKER_BARRIER'] = barrier
        if marker:
            env['P4WORKER_MARKER'] = marker
        if pidfile:
            env['P4WORKER_PID'] = pidfile
        return env, count

    @staticmethod
    def count_lines(path):
        if not os.path.isfile(path):
            return 0
        with open(path, encoding='utf-8') as fh:
            return sum(1 for line in fh if line.strip())

    def read_pid_file(self, path):
        try:
            with open(path, encoding='utf-8') as fh:
                pid = int(fh.read().strip())
        except (OSError, ValueError):
            return None
        if pid and pid not in self.children:
            self.children.append(pid)
        return pid

    def stopped_run(self, run_id):
        rid, rdir, _ = sm.create_run(self.runs, {
            'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, run_id)}},
            run_id=run_id)
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-A', 'published_completion': False})
        return rid, rdir
