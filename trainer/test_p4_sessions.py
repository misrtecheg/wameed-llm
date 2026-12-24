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
ROOT = os.path.dirname(HERE)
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


class P4SessionTests(unittest.TestCase):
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

    # ------------------------------------------------------------------ unit
    def test_session_module_is_import_safe_and_runs_dir_ignored(self):
        code = ("import sys, trainer.session_manager as sm;"
                "print('TORCH' if 'torch' in sys.modules else 'NOTORCH');"
                "print(sm.RUN_SCHEMA); print(sm.STATUS_SCHEMA)")
        p = subprocess.run([PY, '-B', '-c', code], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout)
        lines = p.stdout.strip().splitlines()
        self.assertEqual(lines[0], 'NOTORCH')
        self.assertEqual(lines[1], sm.RUN_SCHEMA)
        with open(os.path.join(ROOT, '.gitignore'), encoding='utf-8') as fh:
            lines = [l.strip() for l in fh]
        self.assertIn('/runs/', lines)

    def test_run_ids_containment_and_atomic_json(self):
        for bad in ('', '.', '..', '../escape', 'a/b', 'a\\b', 'bad id', '-lead', 'x' * 65):
            with self.assertRaises(sm.SessionError) as cm:
                sm.validate_run_id(bad)
            self.assertEqual(cm.exception.code, 2)
        good = 'run-1_a.b'
        self.assertEqual(sm.validate_run_id(good), good)
        rdir = sm.run_path(self.runs, good)
        self.assertEqual(os.path.dirname(rdir), os.path.abspath(self.runs))
        with self.assertRaises(sm.SessionError):
            sm.run_path(self.runs, '../outside')

        repo = os.path.join(self.tmp, 'repo')
        os.makedirs(os.path.join(repo, 'scripts'))
        os.makedirs(os.path.join(repo, 'sub'))
        for rel in ('sub/a.jsonl', 'scripts/b.jsonl'):
            with open(os.path.join(repo, rel), 'w', encoding='utf-8') as fh:
                fh.write('{}\n')
        self.assertEqual(sm.canonical_path('sub/a.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'sub', 'a.jsonl')))
        self.assertEqual(sm.canonical_path('scripts/b.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'scripts', 'b.jsonl')))
        self.assertEqual(sm.canonical_path('b.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'scripts', 'b.jsonl')))
        with self.assertRaises(sm.SessionError):
            sm.canonical_path('missing.jsonl', must_exist=True, repo_root=repo)
        self.assertEqual(sm.canonical_path('new/file.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'new', 'file.jsonl')))

        target = os.path.join(self.tmp, 'state.json')
        sm.atomic_write_json(target, {'a': 1, 'msg': 'مرحبا'})
        self.assertEqual(sm.read_json(target), {'a': 1, 'msg': 'مرحبا'})
        leftovers = [n for n in os.listdir(self.tmp) if n.endswith('.tmp')]
        self.assertEqual(leftovers, [])
        with open(target, 'w', encoding='utf-8') as fh:
            fh.write('{broken')
        self.assertEqual(sm.read_json(target, {'default': True}), {'default': True})

        rid, run_dir, run = sm.create_run(self.runs, {'stage': 'pretrain', 'seed': 3}, run_id='layout1')
        self.assertEqual(rid, 'layout1')
        layout = sm.run_layout(run_dir)
        for sub in ('logs', 'checkpoints', 'exports', 'control/requests', 'control/acks'):
            self.assertTrue(os.path.isdir(os.path.join(run_dir, sub)), sub)
        stored = sm.read_json(layout['run_json'])
        self.assertEqual(stored['schema'], sm.RUN_SCHEMA)
        self.assertEqual(stored['run_id'], 'layout1')
        self.assertEqual(stored['session_id'], 'layout1')
        self.assertTrue(os.path.isfile(layout['metrics_jsonl']))
        with self.assertRaises(sm.SessionError):
            sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='layout1')

    def test_control_channel_durable_ack_rejections_and_pending(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='ctl1')
        attempt = 'att-A'
        sm.write_status(self.runs, rid, {'state': 'running', 'attempt_id': attempt, 'stage': 'pretrain'})
        # No writer yet: submit returns pending, durably stores the request, writes no ack.
        pending = sm.submit_command(self.runs, rid, 'save', target_attempt=attempt,
                                    request_id='req-save', timeout=0.2)
        self.assertEqual(pending['status'], 'pending')
        self.assertTrue(os.path.isfile(os.path.join(rdir, 'control', 'requests', 'req-save.json')))
        self.assertIsNone(sm.read_ack(rdir, 'req-save'))

        sess = sm.ManagedSession(rdir, rid, attempt, 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.status.update({'state': 'running', 'attempt_id': attempt, 'stage': 'pretrain'})
        sess.state = 'running'
        sess.poll_requests()
        ack = sm.read_ack(rdir, 'req-save')
        self.assertEqual(ack['schema'], sm.ACK_SCHEMA)
        self.assertEqual(ack['request_id'], 'req-save')
        self.assertEqual(ack['target_attempt'], attempt)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual([p['command'] for p in sm.load_status(self.runs, rid)['pending_requests']], ['save'])
        # Same request id is idempotent for the same command/target, rejected for a conflict.
        same = sm.submit_command(self.runs, rid, 'save', target_attempt=attempt,
                                 request_id='req-save', timeout=0.2)
        self.assertEqual(same['status'], 'accepted')
        with self.assertRaises(sm.SessionError) as cm:
            sm.submit_command(self.runs, rid, 'stop', target_attempt=attempt,
                              request_id='req-save', timeout=0.2)
        self.assertEqual(cm.exception.code, 2)
        with self.assertRaises(sm.SessionError):
            sm.create_request(rdir, rid, 'pause', attempt, request_id='req-save')

        # Stale attempt, wrong run, malformed request/id are rejected without pending state.
        sm.create_request(rdir, rid, 'pause', 'att-OLD', request_id='stale1')
        sm.create_request(rdir, 'other-run', 'pause', attempt, request_id='wrongrun')
        os.makedirs(os.path.join(rdir, 'control', 'requests'), exist_ok=True)
        badid = os.path.join(rdir, 'control', 'requests', 'badid.json')
        with open(badid, 'w', encoding='utf-8') as fh:
            json.dump({'schema': sm.REQUEST_SCHEMA, 'request_id': 'different', 'run_id': rid,
                       'command': 'pause', 'target_attempt': attempt}, fh)
        malformed = os.path.join(rdir, 'control', 'requests', 'malformed.json')
        with open(malformed, 'w', encoding='utf-8') as fh:
            fh.write('{not-json')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'stale1')['status'], 'rejected')
        self.assertIn('stale', sm.read_ack(rdir, 'stale1')['reason'])
        self.assertIn('another run', sm.read_ack(rdir, 'wrongrun')['reason'])
        self.assertEqual(sm.read_ack(rdir, 'badid')['status'], 'rejected')
        self.assertEqual(sm.read_ack(rdir, 'malformed')['status'], 'rejected')

        # Stop takes precedence over a pending pause.
        sm.create_request(rdir, rid, 'pause', attempt, request_id='p-first')
        sm.create_request(rdir, rid, 'stop', attempt, request_id='s-second')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 's-second')['status'], 'accepted')
        self.assertEqual(sm.read_ack(rdir, 'p-first')['status'], 'rejected')
        self.assertIn('stop', sm.read_ack(rdir, 'p-first')['reason'])
        # Stop also supersedes an already accepted pending pause.
        self.assertEqual([r['command'] for r in sess.has_pending('save', 'stop')], ['save', 'stop'])

        # Save confirmation only after apply; pending state cleared.
        sess._pending = {}
        sm.create_request(rdir, rid, 'save', attempt, request_id='save2')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'save2')['status'], 'accepted')
        sess.apply_save_requests({'epoch': 0, 'batch': 2})
        ack = sm.read_ack(rdir, 'save2')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(ack['save'], {'epoch': 0, 'batch': 2})
        self.assertEqual(sm.load_status(self.runs, rid)['pending_requests'], [])

        # Paused session accepts resume, rejects pause; running session rejects resume.
        sess.state = 'paused'
        sm.create_request(rdir, rid, 'resume', attempt, request_id='res1')
        sm.create_request(rdir, rid, 'pause', attempt, request_id='pause-while-paused')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'res1')['status'], 'accepted')
        self.assertEqual(sm.read_ack(rdir, 'pause-while-paused')['status'], 'rejected')
        sess.state = 'running'
        sm.create_request(rdir, rid, 'resume', attempt, request_id='res2')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'res2')['status'], 'rejected')

    def test_writer_lock_blocks_second_writer_and_releases_on_death(self):
        lock_path = os.path.join(self.tmp, 'writer.lock')
        child = os.path.join(self.tmp, 'locker.py')
        with open(child, 'w', encoding='utf-8') as fh:
            fh.write(
                'import os, sys, time\n'
                'sys.path.insert(0, os.environ["P4ROOT"])\n'
                'import trainer.session_manager as sm\n'
                'lock = sm.RunLock(os.environ["P4LOCK"])\n'
                'assert lock.acquire()\n'
                'print("LOCKED", flush=True)\n'
                'try:\n'
                '    while sys.stdin.readline().strip() != "release":\n'
                '        time.sleep(0.05)\n'
                'finally:\n'
                '    lock.release()\n')
        env = self.env({'P4ROOT': ROOT, 'P4LOCK': lock_path})
        proc = subprocess.Popen([PY, '-B', child], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=env)
        self.children.append(proc.pid)
        try:
            line = proc.stdout.readline().strip()
            self.assertEqual(line, 'LOCKED')
            second = sm.RunLock(lock_path)
            self.assertFalse(second.acquire())
            self.assertFalse(sm.lock_probe(lock_path))
        finally:
            proc.kill()
            proc.wait(timeout=20)
            try:
                proc.stdin.close()
                proc.stdout.close()
            except Exception:
                pass
        self.assertTrue(self.wait_for(lambda: sm.lock_probe(lock_path), timeout=10))
        third = sm.RunLock(lock_path)
        self.assertTrue(third.acquire())
        third.release()

    def test_cli_help_validation_errors_and_explicit_stage(self):
        p = self.cli('--help', timeout=60)
        self.assertEqual(p.returncode, 0)
        for cmd in ('start', 'list', 'status', 'watch', 'save', 'pause', 'resume', 'stop', 'result'):
            self.assertIn(cmd, p.stdout)
        empty = self.cli_json('list', '--runs-root', self.runs)
        self.assertEqual(empty, {'runs': []})

        data = os.path.join(self.tmp, 'train.jsonl')
        write_pretrain_data(data, 4)
        base_args = ['start', '--runs-root', self.runs, '--stage', 'pretrain',
                     '--data-path', data, '--tokenizer-json', TOK_JSON,
                     '--tokenizer-path', TOK_PATH, '--hidden-size', '16',
                     '--num-hidden-layers', '2', '--max-seq-len', '16',
                     '--batch-size', '2', '--epochs', '1', '--accumulation-steps', '2',
                     '--save-interval', '1', '--log-interval', '1', '--device', 'cpu',
                     '--dtype', 'float32', '--num-workers', '0']
        # Invalid run id rejected before writing any run directory.
        out = self.cli(*(base_args + ['--run-id', '../escape']), timeout=60).stdout
        self.assertIn('ERROR', out)
        self.assertFalse(os.path.exists(self.runs))
        # Multi-rank managed runs are rejected before writing.
        p = self.cli(*(base_args + ['--run-id', 'ddp']), env_extra={'WORLD_SIZE': '2'})
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('multi-rank', p.stdout)
        self.assertFalse(os.path.exists(self.runs))
        # Synthetic pretraining prefix and synthetic data are rejected.
        p = self.cli(*(base_args + ['--run-id', 'synth', '--save-weight', 'pretrain']))
        self.assertEqual(p.returncode, 2, p.stdout)
        t2t = os.path.join(self.tmp, 'pretrain_t2t_mini.jsonl')
        write_pretrain_data(t2t, 2)
        p = self.cli('start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'synth2',
                     '--data-path', t2t, '--tokenizer-json', TOK_JSON,
                     '--tokenizer-path', TOK_PATH, '--hidden-size', '16',
                     '--num-hidden-layers', '2', '--max-seq-len', '16',
                     '--batch-size', '2', '--epochs', '1', '--accumulation-steps', '2',
                     '--save-interval', '1', '--log-interval', '1', '--device', 'cpu',
                     '--dtype', 'float32', '--num-workers', '0')
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertFalse(os.path.exists(self.runs))

        sft = os.path.join(self.tmp, 'sft.jsonl')
        write_sft_data(sft)
        sft_args = ['start', '--runs-root', self.runs, '--stage', 'full_sft',
                    '--run-id', 'sft-no-base', '--data-path', sft,
                    '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                    '--hidden-size', '16', '--num-hidden-layers', '2',
                    '--max-seq-len', '16', '--batch-size', '2', '--epochs', '1',
                    '--accumulation-steps', '2', '--save-interval', '1',
                    '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
                    '--num-workers', '0']
        p = self.cli(*sft_args)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('requires explicit --base-run or --from-weight', p.stdout)
        p = self.cli(*(sft_args[:-2] + ['--run-id', 'sft-synth', '--from-weight', 'pretrain_384',
                                        '--num-workers', '0']))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('synthetic', p.stdout)
        p = self.cli(*(sft_args[:-2] + ['--run-id', 'sft-missing-base', '--base-run', 'no-such-run',
                                        '--num-workers', '0']))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertFalse(os.path.exists(self.runs))
        p = self.cli('status', 'missing-run', '--runs-root', self.runs, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn('ERROR', p.stdout)

    # ------------------------------------------------------------ resume identity
    def test_resume_retry_returns_recorded_outcome_before_live_writer_refusal(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-op')}}, run_id='res-op')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        sm.create_request(rdir, rid, 'resume', att, request_id='resume-A')
        sm.write_ack(rdir, 'resume-A', 'resume', att, 'applied', '', epoch=0, batch=2)
        held = sm.RunLock(os.path.join(rdir, 'writer.lock'))
        self.assertTrue(held.acquire())
        try:
            p, calls = self.cli_wrapped(
                'fail', 'resume', rid, '--runs-root', self.runs,
                '--request-id', 'resume-A', '--timeout', '2')
        finally:
            held.release()
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['command'], 'resume')
        self.assertEqual(out['target_attempt'], att)
        self.assertEqual(out['request_id'], 'resume-A')
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['attempt_id'], att)

    def test_resume_rejects_previous_stop_command_and_malformed_id_without_spawn(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-neg')}}, run_id='res-neg')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        sm.create_request(rdir, rid, 'resume', att, request_id='resume-A')
        sm.write_ack(rdir, 'resume-A', 'resume', att, 'applied', '', epoch=0, batch=2)
        sm.create_request(rdir, rid, 'stop', att, request_id='stop-A')
        sm.write_ack(rdir, 'stop-A', 'stop', att, 'applied', '', epoch=0, batch=2)
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        ckpt = os.path.join(rdir, 'checkpoints', 'keep_resume.pth')
        with open(ckpt, 'wb') as fh:
            fh.write(b'checkpoint-identity-bytes')
        ckpt_sha = sha256(ckpt)
        run_sha = sha256(os.path.join(rdir, 'run.json'))
        requests = os.path.join(rdir, 'control', 'requests')
        acks = os.path.join(rdir, 'control', 'acks')
        before_requests = sorted(os.listdir(requests))
        before_acks = sorted(os.listdir(acks))

        # Historical in-memory resume success is returned bound to the original attempt.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'resume-A', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['command'], 'resume')
        self.assertEqual(out['target_attempt'], att)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        self.assertEqual(self.read_status(rid)['attempt_id'], att)

        # A stop request id is an incompatible command reuse and is refused before spawn.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'stop-A', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('ERROR', p.stdout)

        # Malformed ids are refused before any side effect or spawn decision.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'bad/id', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('invalid request id', p.stdout)
        self.assertEqual(sorted(os.listdir(requests)), before_requests)
        self.assertEqual(sorted(os.listdir(acks)), before_acks)
        self.assertEqual(sha256(ckpt), ckpt_sha)
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_sha)
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['attempt_id'], att)

    def test_resume_explicit_id_restart_reservation_retry_and_result(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-resv')}}, run_id='res-resv')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        # First invocation times out after spawning the replacement attempt.
        p, calls = self.cli_wrapped(
            'noop', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '0.3')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertEqual(out['request_id'], 'restart-R1')
        self.assertEqual(out['command'], 'resume')
        att2 = out['attempt_id']
        self.assertNotEqual(att2, att)
        self.assertEqual(out['target_attempt'], att2)
        self.assertIn('result', out['retrieve'])
        req = sm.read_request(rdir, 'restart-R1')
        ack = sm.read_ack(rdir, 'restart-R1')
        self.assertEqual(req['command'], 'resume')
        self.assertEqual(req['target_attempt'], att2)
        self.assertEqual(req['run_id'], rid)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['target_attempt'], att2)
        self.assertEqual(ack['attempt_id'], att2)

        # Same-id retry returns pending evidence and never spawns a second attempt.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '0.3')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['request_id'], 'restart-R1')
        self.assertEqual(out['attempt_id'], att2)
        self.assertEqual(out['target_attempt'], att2)
        self.assertIn('result', out['retrieve'])

        # result resolves the same pending operation with the same bounded wait.
        p = self.cli('result', rid, 'restart-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['attempt_id'], att2)
        self.assertEqual(out['request_id'], 'restart-R1')

        # Once the replacement attempt is actually ready, retry/result settle applied
        # without spawning again and identify the original attempt.
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'attempt_id': att2, 'state': 'completed', 'published_completion': True})
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '5')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], att2)
        self.assertEqual(out['attempt_id'], att2)
        self.assertTrue(out.get('ready'))
        p = self.cli('result', rid, 'restart-R1', '--runs-root', self.runs,
                     '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout)['status'], 'applied')

        # Later run state and a stale late settlement can never rewrite the stored result.
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'attempt_id': att2, 'state': 'stopped', 'published_completion': False})
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], att2)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        self.assertEqual(len([n for n in os.listdir(os.path.join(rdir, 'control', 'requests'))
                              if n.startswith('restart-R1')]), 1)

    def test_resume_conflicting_command_and_new_attempt_keep_historical_ids(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-hist')}}, run_id='res-hist')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        sm.create_request(rdir, rid, 'resume', att, request_id='resume-A')
        sm.write_ack(rdir, 'resume-A', 'resume', att, 'applied', '', epoch=0, batch=2)
        sm.create_request(rdir, rid, 'stop', att, request_id='stop-A')
        sm.write_ack(rdir, 'stop-A', 'stop', att, 'applied', '', epoch=0, batch=2)
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'stop-A', '--timeout', '2')
        self.assertEqual((p.returncode, calls), (2, 0), p.stdout)
        # Fresh restart with a new valid id works and binds the new attempt.
        p, calls = self.cli_wrapped(
            'complete', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fresh-R2', '--timeout', '5')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        started = json.loads(p.stdout)
        self.assertTrue(started['ready'])
        att2 = started['attempt_id']
        self.assertNotEqual(att2, att)
        ack2 = sm.read_ack(rdir, 'fresh-R2')
        self.assertEqual(ack2['status'], 'applied')
        self.assertEqual(ack2['target_attempt'], att2)
        # Old ids stay bound to their original attempt and never claim the new attempt live.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'resume-A', '--timeout', '2')
        self.assertEqual((p.returncode, calls), (0, 0), p.stdout)
        old = json.loads(p.stdout)
        self.assertEqual(old['status'], 'applied')
        self.assertEqual(old['target_attempt'], att)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fresh-R2', '--timeout', '2')
        self.assertEqual((p.returncode, calls), (0, 0), p.stdout)
        again = json.loads(p.stdout)
        self.assertEqual(again['status'], 'applied')
        self.assertEqual(again['target_attempt'], att2)
        self.assertEqual(self.read_status(rid)['attempt_id'], att2)

    def test_concurrent_same_id_resume_spawns_exactly_one_attempt(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-conc')}}, run_id='res-conc')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        count = os.path.join(self.tmp, 'spawn-count-concurrent.txt')
        start = os.path.join(self.tmp, 'concurrent.start')
        base_env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'complete',
                             'P4START': start})
        cmd = [PY, '-B', self.spawn_wrapper, 'resume', rid, '--runs-root', self.runs,
               '--request-id', 'same-R', '--timeout', '15']
        ready_files = [start + '.ready.%d' % i for i in range(2)]
        procs = []
        for ready in ready_files:
            env = dict(base_env)
            env['P4READY'] = ready
            procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True,
                                          encoding='utf-8', errors='replace'))
        for proc in procs:
            self.children.append(proc.pid)
        try:
            self.assertTrue(self.wait_for(
                lambda: all(os.path.exists(path) for path in ready_files), timeout=30))
            with open(start, 'w', encoding='utf-8') as fh:
                fh.write('go')
            outputs = [proc.communicate(timeout=40)[0] for proc in procs]
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=20)
        for proc, out in zip(procs, outputs):
            self.assertEqual(proc.returncode, 0, out)
            self.children.remove(proc.pid)
        with open(count, encoding='utf-8') as fh:
            self.assertEqual(sum(1 for line in fh if line.strip()), 1)
        parsed = [json.loads(out) for out in outputs]
        attempts = set()
        statuses = []
        for out in parsed:
            if 'status' in out:
                statuses.append(out['status'])
                self.assertEqual(out['status'], 'applied')
            else:
                self.assertTrue(out['ready'])
                statuses.append('ready')
            attempts.add(out.get('attempt_id') or out.get('target_attempt'))
        self.assertEqual(attempts, {parsed[0].get('attempt_id') or parsed[0].get('target_attempt')})
        att2 = next(iter(attempts))
        self.assertNotEqual(att2, att)
        self.assertEqual(statuses.count('ready'), 1)
        self.assertEqual(statuses.count('applied'), 1)
        req = sm.read_request(rdir, 'same-R')
        ack = sm.read_ack(rdir, 'same-R')
        self.assertEqual(req['target_attempt'], att2)
        self.assertEqual(ack['target_attempt'], att2)
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(self.read_status(rid)['attempt_id'], att2)

    def test_resume_restart_prelaunch_log_fault_persists_error_and_new_id_restarts(self):
        rid, rdir = self.stopped_run('res-prelaunch')
        log_path = os.path.join(rdir, 'logs', 'trainer.log')
        os.makedirs(log_path)
        p = self.cli('resume', rid, '--runs-root', self.runs,
                     '--request-id', 'fault-R1', '--timeout', '1', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        first = json.loads(p.stdout)
        ack = sm.read_ack(rdir, 'fault-R1')
        att2 = ack['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(first, ack)
        self.assertEqual(first['status'], 'error')
        self.assertEqual(first['target_attempt'], att2)
        self.assertEqual(first['attempt_id'], att2)
        self.assertFalse(first['ready'])
        self.assertEqual(first['outcome'], 'launch_failed')
        self.assertIn('before any child', first['reason'])
        self.assertEqual(sm.read_request(rdir, 'fault-R1')['target_attempt'], att2)
        # A definitive pre-launch failure leaves current state and disk untouched.
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['attempt_id'], 'att-A')
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
        self.assertTrue(os.path.isdir(log_path))
        # result and same-ID retry agree with the first response and never re-execute.
        p = self.cli('result', rid, 'fault-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout), first)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fault-R1', '--timeout', '0.2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout), first)
        self.assertEqual(self.read_status(rid)['attempt_id'], 'att-A')
        # A fresh valid ID restarts normally once the fault is removed.
        os.rmdir(log_path)
        p, calls = self.cli_wrapped(
            'complete', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fault-R2', '--timeout', '5')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        started = json.loads(p.stdout)
        self.assertTrue(started['ready'], started)
        att3 = started['attempt_id']
        self.assertNotEqual(att3, att2)
        ack2 = sm.read_ack(rdir, 'fault-R2')
        self.assertEqual(ack2['status'], 'applied')
        self.assertEqual(ack2['target_attempt'], att3)
        self.assertEqual(sm.read_ack(rdir, 'fault-R1')['status'], 'error')
        self.assertEqual(sm.read_ack(rdir, 'fault-R1')['target_attempt'], att2)
        self.assertEqual(self.read_status(rid)['attempt_id'], att3)

    def test_resume_restart_popen_failure_before_child_persists_error(self):
        rid, rdir = self.stopped_run('res-popen')
        worker, wrapper, popen_wrapper = self.write_worker_scripts()
        count = os.path.join(self.tmp, 'popen-count.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count})
        p = self.cli_env(popen_wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'popen-R1', '--timeout', '1', env=env, timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(self.count_lines(count), 1)
        first = json.loads(p.stdout)
        ack = sm.read_ack(rdir, 'popen-R1')
        att2 = ack['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(first, ack)
        self.assertEqual(first['status'], 'error')
        self.assertEqual(first['outcome'], 'launch_failed')
        self.assertFalse(first['ready'])
        self.assertIn('P4_POPEN_SENTINEL', first['reason'])
        self.assertIn('before any child', first['reason'])
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
        self.assertEqual(self.read_status(rid)['attempt_id'], 'att-A')
        p = self.cli('result', rid, 'popen-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout), first)
        p = self.cli_env(popen_wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'popen-R1', '--timeout', '0.2', env=env, timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(self.count_lines(count), 1, 'same-ID retry must not attempt Popen again')
        self.assertEqual(json.loads(p.stdout), first)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')

    def test_resume_restart_ready_after_cli_timeout_survives_stop_and_new_attempt(self):
        rid, rdir = self.stopped_run('res-durable')
        worker, wrapper, _popen = self.write_worker_scripts()
        barrier = os.path.join(self.tmp, 'durable.barrier')
        marker = os.path.join(self.tmp, 'durable.marker')
        pidfile = os.path.join(self.tmp, 'durable.pid')
        env, count = self.worker_env(worker, 'ready_stop', barrier, marker, pidfile)
        p = self.cli_env(wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'durable-R1', '--timeout', '0.4',
                         env=env, timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertEqual(out['request_id'], 'durable-R1')
        att2 = out['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(self.count_lines(count), 1)
        ack = sm.read_ack(rdir, 'durable-R1')
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['outcome'], 'starting')
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile), timeout=15))
        self.assertTrue(self.read_pid_file(pidfile))
        # Release the worker barrier: real writer ownership plus persisted running state.
        with open(barrier, 'w', encoding='utf-8') as fh:
            fh.write('go')
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.ready'), timeout=30))
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['attempt_id'], att2)
        writer = sm.read_json(os.path.join(rdir, 'writer.json'), {}) or {}
        self.assertEqual(writer.get('attempt_id'), att2)
        self.assertFalse(writer.get('released'))
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        observed = sm.attempt_start_outcome(rdir, att2, proc=None, deadline=time.monotonic())
        self.assertTrue(observed.get('ready'), observed)
        self.assertEqual(observed.get('state'), 'running')
        # Do not call result/retry yet: normal stop finishes and releases the writer.
        stopped = self.cli_json('stop', rid, '--runs-root', self.runs,
                                '--request-id', 'stop-after-restart', '--timeout', '15',
                                timeout=60)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['target_attempt'], att2)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.stopped'), timeout=15))
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(rdir, 'writer.lock')), timeout=15))
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['attempt_id'], att2)
        self.assertFalse(st.get('published_completion'))
        # First later result reports the durable startup success, not the later stop.
        p = self.cli('result', rid, 'durable-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        res = json.loads(p.stdout)
        self.assertEqual(res['status'], 'applied')
        self.assertTrue(res['ready'])
        self.assertEqual(res['target_attempt'], att2)
        self.assertEqual(res['attempt_id'], att2)
        self.assertEqual(res['outcome'], 'ready')
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        # Same-ID retry returns the same historical result without spawning.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'durable-R1', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout), res)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        # A late settlement and a subsequent attempt cannot rewrite the historical outcome.
        late = sm.settle_restart_request(rdir, 'durable-R1', att2, 'error', 'late stop')
        self.assertEqual(late['status'], 'applied')
        p, calls = self.cli_wrapped(
            'complete', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'durable-R2', '--timeout', '5')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        att3 = json.loads(p.stdout)['attempt_id']
        self.assertNotEqual(att3, att2)
        self.assertEqual(sm.read_ack(rdir, 'durable-R2')['target_attempt'], att3)
        p = self.cli('result', rid, 'durable-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout), res)
        self.assertEqual(self.read_status(rid)['attempt_id'], att3)

    def test_resume_restart_startup_failure_before_ready_and_fast_completion(self):
        rid, rdir = self.stopped_run('res-failstart')
        worker, wrapper, _popen = self.write_worker_scripts()
        barrier = os.path.join(self.tmp, 'failstart.barrier')
        marker = os.path.join(self.tmp, 'failstart.marker')
        pidfile = os.path.join(self.tmp, 'failstart.pid')
        env, count = self.worker_env(worker, 'fail_before_ready', barrier, marker, pidfile)
        p = self.cli_env(wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'startfail-R1', '--timeout', '0.4',
                         env=env, timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        att2 = out['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(self.count_lines(count), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile), timeout=15))
        self.read_pid_file(pidfile)
        with open(barrier, 'w', encoding='utf-8') as fh:
            fh.write('go')
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.failed'), timeout=30))
        ack = sm.read_ack(rdir, 'startfail-R1')
        self.assertEqual(ack['status'], 'error')
        self.assertFalse(ack['ready'])
        self.assertEqual(ack['outcome'], 'failed')
        self.assertEqual(ack['target_attempt'], att2)
        self.assertIn('synthetic startup failure before ready', ack['reason'])
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'failed')
        self.assertEqual(st['attempt_id'], att2)
        p = self.cli('result', rid, 'startfail-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout)['status'], 'error')
        self.assertEqual(json.loads(p.stdout)['target_attempt'], att2)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'startfail-R1', '--timeout', '0.2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout)['outcome'], 'failed')
        # Fast verified completion is also settled on the original reservation,
        # even though the CLI already timed out waiting for startup.
        rid2, rdir2 = self.stopped_run('res-fastcmp')
        barrier2 = os.path.join(self.tmp, 'fastcmp.barrier')
        marker2 = os.path.join(self.tmp, 'fastcmp.marker')
        pidfile2 = os.path.join(self.tmp, 'fastcmp.pid')
        env2, count2 = self.worker_env(worker, 'complete', barrier2, marker2, pidfile2)
        p = self.cli_env(wrapper, 'resume', rid2, '--runs-root', self.runs,
                         '--request-id', 'fastcmp-R1', '--timeout', '0.4',
                         env=env2, timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out2 = json.loads(p.stdout)
        attB = out2['target_attempt']
        self.assertNotEqual(attB, 'att-A')
        self.assertEqual(self.count_lines(count2), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile2), timeout=15))
        self.read_pid_file(pidfile2)
        with open(barrier2, 'w', encoding='utf-8') as fh:
            fh.write('go')
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker2 + '.completed'), timeout=30))
        ackB = sm.read_ack(rdir2, 'fastcmp-R1')
        self.assertEqual(ackB['status'], 'applied')
        self.assertTrue(ackB['ready'])
        self.assertEqual(ackB['target_attempt'], attB)
        st2 = self.read_status(rid2)
        self.assertEqual(st2['state'], 'completed')
        self.assertTrue(st2['published_completion'])
        self.assertEqual(st2['attempt_id'], attB)
        p = self.cli('result', rid2, 'fastcmp-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        resB = json.loads(p.stdout)
        self.assertEqual(resB['status'], 'applied')
        self.assertEqual(resB['target_attempt'], attB)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid2, '--runs-root', self.runs,
            '--request-id', 'fastcmp-R1', '--timeout', '0.2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout), resB)

    def test_resume_restart_concurrent_observers_and_normal_resume_without_id(self):
        rid, rdir = self.stopped_run('res-obs')
        worker, wrapper, _popen = self.write_worker_scripts()
        barrier = os.path.join(self.tmp, 'obs.barrier')
        marker = os.path.join(self.tmp, 'obs.marker')
        pidfile = os.path.join(self.tmp, 'obs.pid')
        env, count = self.worker_env(worker, 'ready_stop', barrier, marker, pidfile)
        proc = subprocess.Popen(
            [PY, '-B', wrapper, 'resume', rid, '--runs-root', self.runs,
             '--request-id', 'obs-R1', '--timeout', '10'],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        self.children.append(proc.pid)
        try:
            self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.launched'), timeout=15))
            with open(barrier, 'w', encoding='utf-8') as fh:
                fh.write('go')
            out = proc.communicate(timeout=30)[0]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)
        self.children.remove(proc.pid)
        self.assertEqual(proc.returncode, 0, out)
        started = json.loads(out)
        att2 = started.get('attempt_id') or started.get('target_attempt')
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(self.count_lines(count), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile), timeout=15))
        self.read_pid_file(pidfile)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.ready'), timeout=30))
        ack = sm.read_ack(rdir, 'obs-R1')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(ack['target_attempt'], att2)
        # Concurrent result/retry observers agree with the stored outcome and never spawn.
        obs_count = os.path.join(self.tmp, 'obs-retry-count.txt')
        retry_env = self.env({'P4ROOT': ROOT, 'P4COUNT': obs_count, 'P4SPAWN_MODE': 'fail'})
        obs_procs = []
        try:
            obs_procs.append(subprocess.Popen(
                [PY, '-B', CLI, 'result', rid, 'obs-R1', '--runs-root', self.runs,
                 '--timeout', '2'],
                cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace'))
            obs_procs.append(subprocess.Popen(
                [PY, '-B', CLI, 'result', rid, 'obs-R1', '--runs-root', self.runs,
                 '--timeout', '2'],
                cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace'))
            obs_procs.append(subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'resume', rid, '--runs-root', self.runs,
                 '--request-id', 'obs-R1', '--timeout', '2'],
                cwd=ROOT, env=retry_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace'))
            for proc_i in obs_procs:
                self.children.append(proc_i.pid)
            outputs = [proc_i.communicate(timeout=30)[0] for proc_i in obs_procs]
            codes = [proc_i.returncode for proc_i in obs_procs]
            for proc_i in list(obs_procs):
                self.children.remove(proc_i.pid)
        finally:
            for proc_i in obs_procs:
                if proc_i.poll() is None:
                    proc_i.kill()
                    proc_i.wait(timeout=15)
        self.assertEqual(codes, [0, 0, 0], outputs)
        for text_out in outputs:
            parsed = json.loads(text_out)
            self.assertEqual(parsed['status'], 'applied')
            self.assertEqual(parsed['target_attempt'], att2)
        self.assertEqual(self.count_lines(obs_count), 0)
        self.assertEqual(self.count_lines(count), 1)
        self.assertEqual(self.read_status(rid)['state'], 'running')
        stopped = self.cli_json('stop', rid, '--runs-root', self.runs,
                                '--request-id', 'obs-stop', '--timeout', '15', timeout=60)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.stopped'), timeout=15))
        p = self.cli('result', rid, 'obs-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout)['status'], 'applied')
        # Normal resume without an explicit request ID works through the worker lifecycle.
        rid2, rdir2 = self.stopped_run('res-noid')
        worker2, wrapper2, _p2 = self.write_worker_scripts()
        marker2 = os.path.join(self.tmp, 'noid.marker')
        pidfile2 = os.path.join(self.tmp, 'noid.pid')
        env2, count2 = self.worker_env(worker2, 'ready_stop', None, marker2, pidfile2)
        p = self.cli_env(wrapper2, 'resume', rid2, '--runs-root', self.runs,
                         '--timeout', '10', env=env2, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout)
        started2 = json.loads(p.stdout)
        self.assertTrue(started2['ready'], started2)
        attB = started2['attempt_id']
        self.assertNotEqual(attB, 'att-A')
        self.assertEqual(self.count_lines(count2), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile2), timeout=15))
        self.read_pid_file(pidfile2)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker2 + '.ready'), timeout=30))
        self.assertEqual(os.listdir(os.path.join(rdir2, 'control', 'requests')), [])
        self.assertEqual(os.listdir(os.path.join(rdir2, 'control', 'acks')), [])
        stB = self.read_status(rid2)
        self.assertEqual(stB['state'], 'running')
        self.assertEqual(stB['attempt_id'], attB)
        stopped2 = self.cli_json('stop', rid2, '--runs-root', self.runs,
                                 '--request-id', 'noid-stop', '--timeout', '15', timeout=60)
        self.assertEqual(stopped2['status'], 'applied', stopped2)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker2 + '.stopped'), timeout=15))
        self.assertEqual(self.read_status(rid2)['state'], 'stopped')

    # ------------------------------------------------------------ integration
    def test_managed_pretrain_control_lifecycle(self):
        data = os.path.join(self.tmp, 'train.jsonl')
        val = os.path.join(self.tmp, 'val.jsonl')
        write_pretrain_data(data, 24)
        write_val_data(val, 4)
        start_args = [
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'pre-ctl',
            '--data-path', data, '--val-data-path', val, '--eval-interval', '0',
            '--epochs', '10000', '--batch-size', '2', '--hidden-size', '64',
            '--num-hidden-layers', '2', '--max-seq-len', '64',
            '--accumulation-steps', '2', '--save-interval', '4', '--log-interval', '2',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
            '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH]
        started = self.cli_json(*start_args, timeout=120)
        self.assertTrue(started['ready'], started)
        self.assertEqual(started['run_id'], 'pre-ctl')
        self.assertEqual(started['state'], 'running')
        attempt = started['attempt_id']
        pid = started['pid']
        self.children.append(pid)
        rdir = os.path.join(self.runs, 'pre-ctl')
        run_json_path = os.path.join(rdir, 'run.json')
        run_json_sha = sha256(run_json_path)
        run = sm.read_json(run_json_path)
        self.assertEqual(run['schema'], sm.RUN_SCHEMA)
        self.assertEqual(run['run_id'], 'pre-ctl')
        self.assertEqual(run['session_id'], 'pre-ctl')
        self.assertEqual(run['stage'], 'pretrain')
        self.assertEqual(run['seed'], 7)
        self.assertEqual(run['plan']['epochs'], 10000)
        self.assertEqual(run['plan']['iters_per_epoch'], 12)
        self.assertEqual(run['plan']['total_batches'], 120000)
        self.assertEqual(run['plan']['batch_size'], 2)
        self.assertEqual(run['plan']['accumulation_steps'], 2)
        self.assertEqual(run['plan']['save_interval'], 4)
        self.assertEqual(run['plan']['eval_interval'], 0)
        self.assertTrue(run['plan']['validation_enabled'])
        opts = run['trainer_options']
        self.assertEqual(opts['save_weight'], 'pretrain_real')
        self.assertEqual(opts['hidden_size'], 64)
        self.assertEqual(opts['num_hidden_layers'], 2)
        self.assertEqual(opts['data_path'], os.path.abspath(data))
        self.assertEqual(opts['val_data_path'], os.path.abspath(val))
        self.assertEqual(opts['tokenizer_json'], os.path.abspath(TOK_JSON))
        self.assertEqual(opts['tokenizer_path'], os.path.abspath(TOK_PATH))
        self.assertEqual(run['paths']['run_dir'], os.path.abspath(rdir))
        self.assertEqual(run['identities']['data']['sha256'], sha256(data))
        self.assertEqual(run['identities']['data']['rows'], 24)
        self.assertEqual(run['identities']['validation']['sha256'], sha256(val))
        self.assertEqual(run['identities']['validation']['rows'], 4)
        self.assertEqual(run['identities']['tokenizer']['tokenizer_json']['sha256'], sha256(TOK_JSON))
        self.assertIsNone(run['base_selection'])
        self.assertTrue(run.get('code_revision') is None or len(run['code_revision']) == 40)
        # Inputs and managed outputs are stored separately.
        self.assertTrue(run['paths']['inputs']['data_path'].startswith(os.path.abspath(self.tmp)))
        self.assertFalse(run['paths']['inputs']['data_path'].startswith(os.path.abspath(rdir) + os.sep))
        self.assertTrue(run['paths']['outputs']['exports_dir'].startswith(os.path.abspath(rdir) + os.sep))
        self.assertTrue(run['paths']['outputs']['checkpoints_dir'].startswith(os.path.abspath(rdir) + os.sep))
        st = self.cli_json('status', 'pre-ctl', '--runs-root', self.runs, timeout=60)
        self.assertEqual(st['schema'], sm.STATUS_SCHEMA)
        self.assertEqual(st['run_id'], 'pre-ctl')
        self.assertEqual(st['attempt_id'], attempt)
        self.assertIn(st['state'], ('running', 'paused'))
        self.assertEqual(st['total_batches'], 120000)
        self.assertIn('run_json', st)
        listed = self.cli_json('list', '--runs-root', self.runs, timeout=60)
        self.assertEqual([r['run_id'] for r in listed['runs']], ['pre-ctl'])

        # Watch emits a machine-readable status line; terminating watch leaves the trainer live.
        watch = subprocess.Popen([PY, '-B', CLI, 'watch', 'pre-ctl', '--runs-root', self.runs,
                                  '--interval', '0.1', '--json'], cwd=ROOT, env=self.env(),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding='utf-8', errors='replace')
        self.children.append(watch.pid)
        try:
            line = watch.stdout.readline()
            self.assertTrue(line.strip().startswith('{'), line[:200])
            parsed = json.loads(line)
            self.assertEqual(parsed['run_id'], 'pre-ctl')
        finally:
            self.terminate_tree(watch.pid)
            watch.wait(timeout=15)
            watch.stdout.close()
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')),
                         'trainer must keep its writer lock after watch closes\n%s\n%s'
                         % (self.read_status('pre-ctl'), sm.tail_log(rdir)))
        self.assertIn(self.read_status('pre-ctl').get('state'), ('running', 'paused'))

        # Advance to a safe boundary then request an explicit save.
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-ctl').get('batch', 0) >= 2 and
            self.read_status('pre-ctl').get('state') == 'running', timeout=45),
            self.read_status('pre-ctl'))
        # A stale-attempt request is rejected durably and does not pause training.
        sm.create_request(rdir, 'pre-ctl', 'pause', 'att-wrong', request_id='wrong-target')
        self.assertTrue(self.wait_for(lambda: sm.read_ack(rdir, 'wrong-target') is not None, timeout=30))
        self.assertEqual(sm.read_ack(rdir, 'wrong-target')['status'], 'rejected')
        ack = self.cli_json('save', 'pre-ctl', '--runs-root', self.runs,
                            '--request-id', 'req-save-1', '--timeout', '45', timeout=90)
        self.assertEqual(ack['schema'], sm.ACK_SCHEMA)
        self.assertEqual(ack['command'], 'save')
        self.assertEqual(ack['target_attempt'], attempt)
        self.assertEqual(ack['status'], 'applied', ack)
        self.assertIn('epoch', ack['save'])
        self.assertGreaterEqual(ack['save']['batch'], 2)
        save_epoch = ack['save']['epoch']
        save_batch = ack['save']['batch']
        status = self.read_status('pre-ctl')
        self.assertEqual(status['last_verified_save']['epoch'], save_epoch)
        self.assertEqual(status['last_verified_save']['batch'], save_batch)
        self.assertTrue(status['last_verified_save']['gid'])
        weight_path = os.path.join(rdir, 'exports', 'pretrain_real_64.pth')
        resume_path = os.path.join(rdir, 'checkpoints', 'pretrain_real_64_resume.pth')
        w_act, r_act, ref = tu.resolve_committed(weight_path, resume_path)
        self.assertTrue(os.path.isfile(w_act) and os.path.isfile(r_act))
        self.assertEqual(ref['gid'], status['last_verified_save']['gid'])
        self.assertEqual(ref['position']['epoch'], save_epoch)
        self.assertEqual(ref['position']['step'], save_batch)
        with open(os.path.join(rdir, 'metrics.jsonl'), encoding='utf-8') as fh:
            metrics = [json.loads(l) for l in fh if l.strip()]
        self.assertTrue(any(m.get('event') == 'verified_save' and m.get('gid') == ref['gid'] for m in metrics))

        # Duplicate request id returns the same durable acknowledgement without a second file.
        ack2 = self.cli_json('save', 'pre-ctl', '--runs-root', self.runs,
                             '--request-id', 'req-save-1', '--timeout', '5', timeout=60)
        self.assertEqual(ack2['request_id'], 'req-save-1')
        self.assertEqual(ack2['status'], 'applied')
        req_files = [n for n in os.listdir(os.path.join(rdir, 'control', 'requests'))
                     if n.startswith('req-save-1')]
        self.assertEqual(len(req_files), 1)

        # Pause: acknowledged only after a verified save at a safe boundary; process stays live.
        paused = self.cli_json('pause', 'pre-ctl', '--runs-root', self.runs,
                               '--request-id', 'req-pause-1', '--timeout', '45', timeout=90)
        self.assertEqual(paused['status'], 'applied', paused)
        self.assertEqual(paused['command'], 'pause')
        self.assertEqual(paused['target_attempt'], attempt)
        status = self.read_status('pre-ctl')
        self.assertEqual(status['state'], 'paused')
        self.assertEqual(status['attempt_id'], attempt)
        self.assertEqual(status['pid'], pid)
        paused_batch = status['batch']
        paused_global = status['global_completed_batches']
        paused_attempts = status['optimizer_attempts']
        paused_gid = status['last_verified_save']['gid']
        self.assertTrue(paused_gid)
        self.assertEqual(status['last_verified_save']['epoch'], paused['epoch'])
        self.assertEqual(status['last_verified_save']['batch'], paused['batch'])
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-ctl').get('last_status_update') !=
            status['last_status_update'], timeout=5))
        time.sleep(1.0)
        after = self.read_status('pre-ctl')
        self.assertEqual(after['state'], 'paused')
        self.assertEqual(after['batch'], paused_batch)
        self.assertEqual(after['global_completed_batches'], paused_global)
        self.assertEqual(after['optimizer_attempts'], paused_attempts)

        # Save while paused is confirmed by reuse of the verified generation, not new training.
        paused_save = self.cli_json('save', 'pre-ctl', '--runs-root', self.runs,
                                    '--request-id', 'req-save-paused', '--timeout', '30', timeout=60)
        self.assertEqual(paused_save['status'], 'applied', paused_save)
        self.assertEqual(paused_save['save']['batch'], paused_batch)
        self.assertTrue(paused_save['save'].get('reused'))
        self.assertEqual(self.read_status('pre-ctl')['state'], 'paused')

        # Resume in memory while paused: same process/attempt continues past the paused batch.
        resumed = self.cli_json('resume', 'pre-ctl', '--runs-root', self.runs,
                                '--request-id', 'req-resume-1', '--timeout', '45', timeout=90)
        self.assertEqual(resumed['status'], 'applied', resumed)
        self.assertEqual(resumed['command'], 'resume')
        self.assertEqual(resumed['target_attempt'], attempt)
        status = self.read_status('pre-ctl')
        self.assertEqual(status['state'], 'running')
        self.assertEqual(status['attempt_id'], attempt)
        self.assertEqual(status['pid'], pid)
        self.assertNotIn('paused_at', status)
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-ctl').get('global_completed_batches', 0) > paused_global,
            timeout=30), self.read_status('pre-ctl'))
        # Repeating the in-memory resume id while the same attempt runs returns its recorded
        # applied acknowledgement instead of being refused as a second live writer.
        resumed_retry = self.cli_json('resume', 'pre-ctl', '--runs-root', self.runs,
                                      '--request-id', 'req-resume-1', '--timeout', '10', timeout=30)
        self.assertEqual(resumed_retry['status'], 'applied', resumed_retry)
        self.assertEqual(resumed_retry['command'], 'resume')
        self.assertEqual(resumed_retry['target_attempt'], attempt)
        self.assertEqual(self.read_status('pre-ctl')['attempt_id'], attempt)
        self.assertIn(self.read_status('pre-ctl')['state'], ('running', 'paused'))

        # Cooperative stop confirms the last verified save and never publishes completion.
        stopped = self.cli_json('stop', 'pre-ctl', '--runs-root', self.runs,
                                '--request-id', 'req-stop-1', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['command'], 'stop')
        self.assertEqual(stopped['target_attempt'], attempt)
        # Applied stop is returned only after the stopped status is persisted and the old
        # writer has relinquished ownership; no caller-side polling is needed.
        final_status = self.read_status('pre-ctl')
        self.assertEqual(final_status['state'], 'stopped')
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        writer = sm.read_json(os.path.join(rdir, 'writer.json'), {}) or {}
        self.assertTrue(writer.get('released'))
        self.assertFalse(final_status['published_completion'])
        ok, reason, _rec = tu.verify_final_output(weight_path, expected_stage='pretrain',
                                                  expected_session_id='pre-ctl')
        self.assertFalse(ok, 'stopped run must not publish a completion record')
        self.assertEqual(tu.inspect_completion_record(weight_path).state, 'absent')
        w_act, r_act, ref = tu.resolve_committed(weight_path, resume_path)
        self.assertEqual(ref['position']['epoch'], stopped['epoch'])
        self.assertEqual(ref['position']['step'], stopped['batch'])
        self.assertEqual(ref['gid'], final_status['last_verified_save']['gid'])
        # Status, stop acknowledgement, checkpoint identity and optimizer progress agree.
        self.assertEqual(stopped['epoch'], ref['position']['epoch'])
        self.assertEqual(stopped['batch'], ref['position']['step'])
        self.assertEqual(final_status['last_verified_save']['epoch'], ref['position']['epoch'])
        self.assertEqual(final_status['last_verified_save']['batch'], ref['position']['step'])
        last_save = final_status['last_save']
        self.assertEqual(last_save['gid'], paused_gid)
        self.assertEqual(last_save['save']['epoch'], status['last_verified_save']['epoch'])
        self.assertEqual(last_save['save']['batch'], paused_batch)
        self.assertIn('req-save-paused', last_save['request_ids'])
        transition = final_status['last_transition']
        self.assertEqual(transition['command'], 'stop')
        self.assertIn('req-stop-1', transition['request_ids'])
        self.assertEqual(transition['attempt_id'], attempt)
        self.assertEqual(transition['gid'], ref['gid'])
        self.assertEqual(transition['epoch'], ref['position']['epoch'])
        self.assertEqual(transition['batch'], ref['position']['step'])
        self.assertGreater(final_status['optimizer_attempts'], paused_attempts)
        self.assertGreater(final_status['successful_updates'], 0)
        self.assertLessEqual(final_status['successful_updates'],
                             final_status['optimizer_attempts'])
        self.assertTrue(os.path.isfile(w_act) and os.path.isfile(r_act))
        self.assertEqual(sha256(run_json_path), run_json_sha)
        with open(os.path.join(rdir, 'logs', 'trainer.log'), encoding='utf-8', errors='replace') as fh:
            log_text = fh.read()
        self.assertIn('[STOP] cooperative stop confirmed', log_text)
        self.assertNotIn('[FINAL] completion record published', log_text)
        # Terminal state refuses further control commands.
        p = self.cli('pause', 'pre-ctl', '--runs-root', self.runs, '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.children.remove(pid)

    def test_cli_control_timeout_result_retrieval_and_idempotency(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='ctl-timeout')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        # Pending request with no worker: unresolved exits 13 with machine-readable evidence.
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'req-to',
                     '--timeout', '0.25', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertTrue(out['unresolved'])
        self.assertEqual(out['request_id'], 'req-to')
        self.assertEqual(out['command'], 'save')
        self.assertEqual(out['attempt_id'], att)
        self.assertEqual(out['target_attempt'], att)
        self.assertEqual(out['ack_status'], 'pending')
        self.assertIn('result', out['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        req_path = os.path.join(req_dir, 'req-to.json')
        self.assertTrue(os.path.isfile(req_path))
        self.assertIsNone(sm.read_ack(rdir, 'req-to'))

        # A timeout does not cancel the queued request: a worker still accepts and applies it.
        sess = sm.ManagedSession(rdir, rid, att, 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'req-to')['status'], 'accepted')

        # Timeout after acceptance is unresolved too, and result never issues a second action.
        p = self.cli('result', rid, 'req-to', '--runs-root', self.runs,
                     '--timeout', '0.25', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertEqual(out['ack_status'], 'accepted')
        self.assertEqual(out['request_id'], 'req-to')
        self.assertEqual(out['attempt_id'], att)
        files = [n for n in os.listdir(req_dir) if n.startswith('req-to')]
        self.assertEqual(files, ['req-to.json'])

        # Eventual outcome is retrievable after the original CLI call timed out.
        sess.apply_save_requests({'epoch': 0, 'batch': 2})
        out = self.cli_json('result', rid, 'req-to', '--runs-root', self.runs,
                            '--timeout', '5', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['save'], {'epoch': 0, 'batch': 2})

        # Result also works for a queued request with no acknowledgement yet.
        sm.create_request(rdir, rid, 'save', att, request_id='req-queued')
        p = self.cli('result', rid, 'req-queued', '--runs-root', self.runs,
                     '--timeout', '0.25', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['ack_status'], 'pending')
        self.assertEqual(out['request_id'], 'req-queued')

        # Duplicate id stays idempotent even after the run stopped; conflict is refused.
        stopped = sm.load_status(self.runs, rid)
        stopped['state'] = 'stopped'
        sm.write_status(self.runs, rid, stopped)
        out = self.cli_json('save', rid, '--runs-root', self.runs,
                            '--request-id', 'req-to', '--timeout', '5', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['request_id'], 'req-to')
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('req-to')],
                         ['req-to.json'])
        p = self.cli('stop', rid, '--runs-root', self.runs, '--request-id', 'req-to',
                     '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        # A brand-new request after a terminal state is refused explicitly.
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'req-after-stop',
                     '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('req-after-stop')], [])
        p = self.cli('result', rid, 'no-such', '--runs-root', self.runs,
                     '--timeout', '1', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)

    def test_control_deadline_expires_during_lock_contention_before_admission(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-lock')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        prefix = os.path.join(self.tmp, 'lockfail-control')
        count = os.path.join(self.tmp, 'spawn-count-lock.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        holder = sm._ControlLock(rdir)
        holder.__enter__()
        proc = None
        out = None
        exited = False
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'pause', rid, '--runs-root', self.runs,
                 '--request-id', 'late-pause', '--timeout', '0.10'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.control.lock.*'), timeout=15)
            self.assertTrue(flags, 'caller never reported the first failed control lock acquisition')
            try:
                out = proc.communicate(timeout=2.0)[0]
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
        finally:
            holder.__exit__(None, None, None)
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertTrue(exited, 'caller waited past its command deadline instead of expiring before admission')
        self.assertEqual(proc.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['request_id'], 'late-pause')
        req_path = os.path.join(rdir, 'control', 'requests', 'late-pause.json')
        self.assertFalse(os.path.exists(req_path))
        # After the lock is released the worker must see no late command to accept.
        sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertFalse(os.path.exists(req_path))
        self.assertIsNone(sm.read_ack(rdir, 'late-pause'))
        self.assertFalse(os.path.exists(count))

    def test_control_lock_released_before_deadline_admits_and_retrieves_with_custom_runs_root(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-accept')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        prefix = os.path.join(self.tmp, 'lockfail-accept')
        count = os.path.join(self.tmp, 'spawn-count-accept.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        holder = sm._ControlLock(rdir)
        holder.__enter__()
        released = False
        proc = None
        out = None
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'save', rid, '--runs-root', self.runs,
                 '--request-id', 'accepted-save', '--timeout', '1.2'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.control.lock.*'), timeout=15)
            self.assertTrue(flags)
            holder.__exit__(None, None, None)
            released = True
            out = proc.communicate(timeout=30)[0]
        finally:
            if not released:
                holder.__exit__(None, None, None)
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertEqual(proc.returncode, 13, out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'unresolved')
        self.assertTrue(payload['unresolved'])
        self.assertEqual(payload['request_id'], 'accepted-save')
        self.assertEqual(payload['command'], 'save')
        self.assertEqual(payload['target_attempt'], 'att-A')
        self.assertIn('result', payload['retrieve'])
        self.assertIn('--runs-root', payload['retrieve'])
        self.assertIn(self.runs, payload['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        self.assertTrue(os.path.isfile(os.path.join(req_dir, 'accepted-save.json')))
        self.assertIsNone(sm.read_ack(rdir, 'accepted-save'))
        self.assertFalse(os.path.exists(count))

        # Worker accepts the admitted request; same-ID retries stay unresolved without duplicates.
        sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'accepted-save')['status'], 'accepted')
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'accepted-save',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        retry = json.loads(p.stdout)
        self.assertEqual(retry['status'], 'unresolved')
        self.assertEqual(retry['ack_status'], 'accepted')
        self.assertEqual(retry['request_id'], 'accepted-save')
        self.assertEqual(retry['target_attempt'], 'att-A')
        self.assertIn('--runs-root', retry['retrieve'])
        self.assertIn(self.runs, retry['retrieve'])
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('accepted-save')],
                         ['accepted-save.json'])
        p = self.cli('result', rid, 'accepted-save', '--runs-root', self.runs,
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        pending = json.loads(p.stdout)
        self.assertEqual(pending['ack_status'], 'accepted')
        self.assertIn(self.runs, pending['retrieve'])

        sess.apply_save_requests({'epoch': 0, 'batch': 3})
        out = self.cli_json('result', rid, 'accepted-save', '--runs-root', self.runs,
                            '--timeout', '5', timeout=30)
        self.assertEqual(out['status'], 'applied')
        out = self.cli_json('save', rid, '--runs-root', self.runs, '--request-id', 'accepted-save',
                            '--timeout', '0', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], 'att-A')

    def test_control_duplicate_admitted_by_other_caller_resolves_after_expiry(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-dup')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        prefix = os.path.join(self.tmp, 'lockfail-dup')
        count = os.path.join(self.tmp, 'spawn-count-dup.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        holder = sm._ControlLock(rdir)
        holder.__enter__()
        released = False
        proc = None
        out = None
        exited = False
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'pause', rid, '--runs-root', self.runs,
                 '--request-id', 'dup-pause', '--timeout', '0.4'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.control.lock.*'), timeout=15)
            self.assertTrue(flags)
            # Another caller (reentrant holder) admits the same ID while the CLI waits.
            sm.create_request(rdir, rid, 'pause', 'att-A', request_id='dup-pause')
            try:
                out = proc.communicate(timeout=2.0)[0]
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
        finally:
            if not released:
                holder.__exit__(None, None, None)
                released = True
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertTrue(exited, 'duplicate waiter did not finish at its command deadline')
        self.assertEqual(proc.returncode, 13, out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'unresolved')
        self.assertTrue(payload['unresolved'])
        self.assertEqual(payload['request_id'], 'dup-pause')
        self.assertEqual(payload['target_attempt'], 'att-A')
        self.assertEqual(payload['ack_status'], 'pending')
        self.assertIn('result', payload['retrieve'])
        self.assertIn('--runs-root', payload['retrieve'])
        self.assertIn(self.runs, payload['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('dup-pause')],
                         ['dup-pause.json'])
        self.assertIsNone(sm.read_ack(rdir, 'dup-pause'))
        self.assertFalse(os.path.exists(count))
        sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'dup-pause')['status'], 'accepted')
        p = self.cli('pause', rid, '--runs-root', self.runs, '--request-id', 'dup-pause',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        retry = json.loads(p.stdout)
        self.assertEqual(retry['request_id'], 'dup-pause')
        self.assertEqual(retry['ack_status'], 'accepted')
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('dup-pause')],
                         ['dup-pause.json'])

    def test_control_zero_timeout_nonfinite_timeout_and_uncontended_success(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-zero')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        req_dir = os.path.join(rdir, 'control', 'requests')
        proc = subprocess.Popen(
            [PY, '-B', CLI, 'save', rid, '--runs-root', self.runs,
             '--request-id', 'ok-save', '--timeout', '5'],
            cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        out = None
        try:
            self.assertTrue(self.wait_for(
                lambda: os.path.isfile(os.path.join(req_dir, 'ok-save.json')), timeout=15))
            sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
            sess.status = sm.load_status(self.runs, rid)
            sess.state = 'running'
            sess.poll_requests()
            sess.apply_save_requests({'epoch': 0, 'batch': 2})
            out = proc.communicate(timeout=30)[0]
        finally:
            if proc.poll() is None:
                self.terminate_tree(proc.pid)
                proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 0, out)
        ack = json.loads(out)
        self.assertEqual(ack['request_id'], 'ok-save')
        self.assertEqual(ack['command'], 'save')
        self.assertEqual(ack['target_attempt'], 'att-A')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(sm.read_ack(rdir, 'ok-save')['status'], 'applied')
        # A retained terminal ID resolves even with zero timeout.
        out = self.cli_json('save', rid, '--runs-root', self.runs, '--request-id', 'ok-save',
                            '--timeout', '0', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], 'att-A')
        # Zero timeout means no remaining admission budget for a fresh request.
        p = self.cli('pause', rid, '--runs-root', self.runs, '--request-id', 'zero-new',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['request_id'], 'zero-new')
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'zero-new.json')))
        sess.poll_requests()
        self.assertIsNone(sm.read_ack(rdir, 'zero-new'))
        # An already admitted pending request keeps the unresolved contract.
        sm.create_request(rdir, rid, 'save', 'att-A', request_id='pending-zero')
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'pending-zero',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        pending = json.loads(p.stdout)
        self.assertEqual(pending['status'], 'unresolved')
        self.assertTrue(pending['unresolved'])
        self.assertEqual(pending['ack_status'], 'pending')
        self.assertEqual(pending['request_id'], 'pending-zero')
        self.assertEqual(pending['target_attempt'], 'att-A')
        self.assertIn(self.runs, pending['retrieve'])
        # Non-finite timeout values are refused before any action.
        for bad_args in (
            ('pause', rid, '--runs-root', self.runs, '--request-id', 'nan-req', '--timeout', 'nan'),
            ('save', rid, '--runs-root', self.runs, '--timeout', 'inf'),
            ('resume', rid, '--runs-root', self.runs, '--request-id', 'inf-resume', '--timeout', 'inf'),
            ('result', rid, 'ok-save', '--runs-root', self.runs, '--timeout', '-inf'),
            ('start', '--runs-root', self.runs, '--stage', 'pretrain', '--timeout', 'nan'),
        ):
            p = self.cli(*bad_args, timeout=30)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertNotIn('Traceback', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'nan-req.json')))
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'inf-resume.json')))

    def test_resume_deadline_expires_before_restart_reservation_and_during_spawn_lock(self):
        rid, rdir, _run = sm.create_run(
            self.runs, {'stage': 'pretrain',
                        'paths': {'run_dir': os.path.join(self.runs, 'deadline-resume')}},
            run_id='deadline-resume')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-A', 'published_completion': False})
        ckdir = os.path.join(rdir, 'checkpoints')
        os.makedirs(ckdir, exist_ok=True)
        ckpt = os.path.join(ckdir, 'latest.pth')
        with open(ckpt, 'wb') as fh:
            fh.write(b'verified-checkpoint-sentinel')
        before_hash = sha256(ckpt)
        p, calls = self.cli_wrapped(
            'noop', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'zero-resume', '--timeout', '0')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'zero-resume')
        self.assertEqual(sha256(ckpt), before_hash)
        self.assertEqual(self.read_status(rid).get('attempt_id'), 'att-A')
        self.assertEqual(self.read_status(rid).get('state'), 'stopped')
        self.assertIsNone(sm.read_request(rdir, 'zero-resume'))
        self.assertIsNone(sm.read_ack(rdir, 'zero-resume'))

        rid2, rdir2, _run2 = sm.create_run(
            self.runs, {'stage': 'pretrain',
                        'paths': {'run_dir': os.path.join(self.runs, 'deadline-spawn')}},
            run_id='deadline-spawn')
        sm.write_status(self.runs, rid2, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid2, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-S', 'published_completion': False})
        ckdir2 = os.path.join(rdir2, 'checkpoints')
        os.makedirs(ckdir2, exist_ok=True)
        ckpt2 = os.path.join(ckdir2, 'latest.pth')
        with open(ckpt2, 'wb') as fh:
            fh.write(b'verified-checkpoint-sentinel-2')
        before_hash2 = sha256(ckpt2)
        os.makedirs(os.path.join(rdir2, 'control'), exist_ok=True)
        spawn_holder = sm.RunLock(os.path.join(rdir2, 'control', 'spawn.lock'))
        self.assertTrue(spawn_holder.acquire())
        prefix = os.path.join(self.tmp, 'lockfail-spawn')
        count = os.path.join(self.tmp, 'spawn-count-resume.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        proc = None
        out = None
        exited = False
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'resume', rid2, '--runs-root', self.runs,
                 '--request-id', 'spawn-wait', '--timeout', '0.3'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.spawn.lock.*'), timeout=15)
            self.assertTrue(flags, 'resume did not report the failed spawn lock acquisition')
            try:
                out = proc.communicate(timeout=2.0)[0]
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
        finally:
            spawn_holder.release()
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertTrue(exited, 'resume waited past its deadline for the spawn lock')
        self.assertEqual(proc.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'spawn-wait')
        self.assertFalse(os.path.exists(count))
        self.assertIsNone(sm.read_request(rdir2, 'spawn-wait'))
        self.assertIsNone(sm.read_ack(rdir2, 'spawn-wait'))
        self.assertEqual(sha256(ckpt2), before_hash2)
        self.assertEqual(self.read_status(rid2).get('attempt_id'), 'att-S')
        self.assertEqual(self.read_status(rid2).get('state'), 'stopped')

    def test_pause_and_resume_expire_after_request_temp_preparation_before_admission(self):
        rid, rdir, _run = sm.create_run(
            self.runs, {'stage': 'pretrain',
                        'paths': {'run_dir': os.path.join(self.runs, 'pub-deadline')}},
            run_id='pub-deadline')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        req_dir = os.path.join(rdir, 'control', 'requests')
        ack_dir = os.path.join(rdir, 'control', 'acks')
        marker_pause = os.path.join(self.tmp, 'pubmark-pause.txt')
        p, calls = self.cli_wrapped(
            'noop', 'pause', rid, '--runs-root', self.runs,
            '--request-id', 'pub-pause', '--timeout', '0.5',
            env_extra={'P4SLOWREQUEST': '1.0', 'P4PUBMARK': marker_pause})
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'pause')
        self.assertEqual(payload['request_id'], 'pub-pause')
        self.assertTrue(os.path.isfile(marker_pause),
                        'slow request temp preparation was not reached')
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'pub-pause.json')))
        self.assertIsNone(sm.read_ack(rdir, 'pub-pause'))
        self.assertEqual([n for n in os.listdir(req_dir) if n.endswith('.tmp')], [])
        self.assertEqual([n for n in os.listdir(ack_dir) if n.endswith('.tmp')]
                         if os.path.isdir(ack_dir) else [], [])

        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-A', 'published_completion': False})
        ckdir = os.path.join(rdir, 'checkpoints')
        os.makedirs(ckdir, exist_ok=True)
        ckpt = os.path.join(ckdir, 'latest.pth')
        with open(ckpt, 'wb') as fh:
            fh.write(b'verified-checkpoint-sentinel')
        before_hash = sha256(ckpt)
        count = os.path.join(self.tmp, 'spawn-count-pub-resume.txt')
        marker_resume = os.path.join(self.tmp, 'pubmark-resume.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'noop',
                        'P4SLOWREQUEST': '1.0', 'P4PUBMARK': marker_resume})
        p = subprocess.run(
            [PY, '-B', self.spawn_wrapper, 'resume', rid, '--runs-root', self.runs,
             '--request-id', 'pub-resume', '--timeout', '0.5'],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', timeout=60)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'pub-resume')
        self.assertTrue(os.path.isfile(marker_resume),
                        'slow reservation temp preparation was not reached')
        self.assertFalse(os.path.exists(count))
        self.assertIsNone(sm.read_request(rdir, 'pub-resume'))
        self.assertIsNone(sm.read_ack(rdir, 'pub-resume'))
        self.assertEqual([n for n in os.listdir(req_dir)
                          if n.endswith('.tmp') or n.startswith('pub-resume')], [])
        self.assertEqual([n for n in os.listdir(ack_dir)
                          if n.endswith('.tmp') or n.startswith('pub-resume')], [])
        self.assertEqual(sha256(ckpt), before_hash)
        self.assertEqual(self.read_status(rid).get('attempt_id'), 'att-A')
        self.assertEqual(self.read_status(rid).get('state'), 'stopped')

    def test_stop_priority_deadline_admission_with_sixty_four_nonstop(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-stop')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        for idx in range(sm.MAX_OUTSTANDING_NONSTOP):
            sm.create_request(rdir, rid, 'save', 'att-A', request_id='fill-%02d' % idx)
        p = self.cli('stop', rid, '--runs-root', self.runs, '--request-id', 'stop-priority',
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'unresolved')
        self.assertEqual(payload['request_id'], 'stop-priority')
        self.assertEqual(payload['command'], 'stop')
        self.assertEqual(payload['target_attempt'], 'att-A')
        self.assertIn(self.runs, payload['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        self.assertTrue(os.path.isfile(os.path.join(req_dir, 'stop-priority.json')))
        self.assertIsNone(sm.read_ack(rdir, 'stop-priority'))
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'over-limit',
                     '--timeout', '2', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('admission limit', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'over-limit.json')))

    def test_cli_startup_unresolved_uses_distinct_exit_and_machine_payload(self):
        data = os.path.join(self.tmp, 'train.jsonl')
        write_pretrain_data(data, 4)
        p = self.cli('start', '--runs-root', self.runs, '--stage', 'pretrain',
                     '--run-id', 'start-to', '--data-path', data,
                     '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                     '--hidden-size', '16', '--num-hidden-layers', '2',
                     '--max-seq-len', '16', '--batch-size', '2', '--epochs', '1000',
                     '--accumulation-steps', '2', '--save-interval', '1',
                     '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
                     '--num-workers', '0', '--timeout', '0', timeout=120)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertTrue(out['unresolved'])
        self.assertFalse(out['ready'])
        self.assertEqual(out['outcome'], 'unresolved')
        self.assertTrue(out['attempt_id'])
        self.assertIsNone(out['request_id'])
        self.assertTrue(out['pid'])
        self.children.append(out['pid'])
        self.terminate_tree(out['pid'])
        rdir = os.path.join(self.runs, 'start-to')
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(rdir, 'writer.lock')), timeout=15))
        st = self.read_status('start-to')
        self.assertNotEqual(st.get('published_completion'), True)

    def test_cli_immediate_handoff_after_pause_and_stop_success(self):
        data = os.path.join(self.tmp, 'train.jsonl')
        write_pretrain_data(data, 24)
        start_args = [
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'pre-handoff',
            '--data-path', data, '--epochs', '10000', '--batch-size', '2',
            '--hidden-size', '32', '--num-hidden-layers', '2', '--max-seq-len', '32',
            '--accumulation-steps', '2', '--save-interval', '2', '--log-interval', '2',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
            '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH]
        started = self.cli_json(*start_args, timeout=120)
        self.assertTrue(started['ready'], started)
        attempt1, pid1 = started['attempt_id'], started['pid']
        self.children.append(pid1)
        rdir = os.path.join(self.runs, 'pre-handoff')

        # Pause applied is durable before the CLI returns; immediate resume works in memory.
        paused = self.cli_json('pause', 'pre-handoff', '--runs-root', self.runs,
                               '--request-id', 'hand-pause-1', '--timeout', '45', timeout=90)
        self.assertEqual(paused['status'], 'applied', paused)
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_transition']['command'], 'pause')
        resumed = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                '--request-id', 'hand-resume-1', '--timeout', '45', timeout=90)
        self.assertEqual(resumed['status'], 'applied', resumed)
        self.assertEqual(resumed['target_attempt'], attempt1)
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_transition']['command'], 'resume')

        # Stop from running returns only after lock release; immediate explicit resume succeeds.
        stopped = self.cli_json('stop', 'pre-handoff', '--runs-root', self.runs,
                                '--request-id', 'hand-stop-1', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'stopped')
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        restarted = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                  '--request-id', 'hand-resume-2', '--timeout', '60', timeout=120)
        self.assertTrue(restarted['ready'], restarted)
        self.assertTrue(restarted['resumed'])
        attempt2 = restarted['attempt_id']
        self.assertNotEqual(attempt2, attempt1)
        self.children.append(restarted['pid'])
        st = self.read_status('pre-handoff')
        self.assertEqual(st['attempt_id'], attempt2)
        self.assertIn(st['state'], ('running', 'paused'))
        resumed_retry = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                      '--request-id', 'hand-resume-2', '--timeout', '10', timeout=30)
        self.assertEqual(resumed_retry['status'], 'applied', resumed_retry)
        self.assertEqual(resumed_retry['target_attempt'], attempt2)
        self.assertEqual(self.read_status('pre-handoff')['attempt_id'], attempt2)
        self.children.remove(pid1)

        # Stop while paused: immediate explicit resume again succeeds after lock release.
        paused2 = self.cli_json('pause', 'pre-handoff', '--runs-root', self.runs,
                                '--request-id', 'hand-pause-2', '--timeout', '45', timeout=90)
        self.assertEqual(paused2['status'], 'applied', paused2)
        self.assertEqual(paused2['target_attempt'], attempt2)
        stopped2 = self.cli_json('stop', 'pre-handoff', '--runs-root', self.runs,
                                 '--request-id', 'hand-stop-2', '--timeout', '45', timeout=90)
        self.assertEqual(stopped2['status'], 'applied', stopped2)
        self.assertEqual(stopped2.get('while'), 'paused')
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'stopped')
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        restarted2 = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                   '--request-id', 'hand-resume-3', '--timeout', '60', timeout=120)
        self.assertTrue(restarted2['ready'], restarted2)
        self.assertTrue(restarted2['resumed'])
        attempt3 = restarted2['attempt_id']
        self.assertNotEqual(attempt3, attempt2)
        self.children.append(restarted2['pid'])
        st = self.read_status('pre-handoff')
        self.assertEqual(st['attempt_id'], attempt3)
        self.assertIn(st['state'], ('running', 'paused'))

    def test_managed_sft_handoff_from_certified_pretrain(self):
        pre_data = os.path.join(self.tmp, 'pretrain.jsonl')
        sft_data = os.path.join(self.tmp, 'sft.jsonl')
        write_pretrain_data(pre_data, 4)
        write_sft_data(sft_data)
        # Complete a small certified managed pretraining run.
        started = self.cli_json(
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'pre-base',
            '--data-path', pre_data, '--epochs', '1', '--batch-size', '2',
            '--hidden-size', '16', '--num-hidden-layers', '2', '--max-seq-len', '16',
            '--accumulation-steps', '2', '--save-interval', '1', '--log-interval', '1',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '11',
            '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH, timeout=120)
        self.assertTrue(started['ready'], started)
        self.children.append(started['pid'])
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-base').get('state') == 'completed', timeout=120),
            self.read_status('pre-base'))
        base_dir = os.path.join(self.runs, 'pre-base')
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(base_dir, 'writer.lock')), timeout=10))
        self.children.remove(started['pid'])
        base_status = self.read_status('pre-base')
        self.assertTrue(base_status['published_completion'])
        base_weight = os.path.join(base_dir, 'exports', 'pretrain_real_16.pth')
        base_resume = os.path.join(base_dir, 'checkpoints', 'pretrain_real_16_resume.pth')
        rr = tu.inspect_completion_record(base_weight, expected_stage='pretrain')
        self.assertTrue(rr.ok, rr.reason)
        self.assertEqual(rr.record['session_id'], 'pre-base')
        base_sha = sha256(base_weight)
        base_meta = rr.record['run_meta']

        sft_common = ['start', '--runs-root', self.runs, '--stage', 'full_sft',
                      '--data-path', sft_data, '--epochs', '1', '--batch-size', '2',
                      '--accumulation-steps', '2', '--save-interval', '1', '--log-interval', '1',
                      '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '11',
                      '--max-seq-len', '16']
        # Conflicting explicit shape override with --base-run is rejected before writing.
        p = self.cli(*(sft_common + ['--run-id', 'sft-conflict', '--base-run', 'pre-base',
                                     '--hidden-size', '32']))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('conflicts with --base-run', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.runs, 'sft-conflict')))

        # SFT start via --base-run only: shape/tokenizer are inferred from the frozen base run.
        sft_started = self.cli_json(*(sft_common + ['--run-id', 'sft-1', '--base-run', 'pre-base']),
                                    timeout=120)
        self.assertTrue(sft_started['ready'], sft_started)
        self.children.append(sft_started['pid'])
        self.assertTrue(self.wait_for(
            lambda: self.read_status('sft-1').get('state') == 'completed', timeout=120),
            self.read_status('sft-1'))
        sft_dir = os.path.join(self.runs, 'sft-1')
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(sft_dir, 'writer.lock')), timeout=10))
        self.children.remove(sft_started['pid'])
        run = sm.read_json(os.path.join(sft_dir, 'run.json'))
        sel = run['base_selection']
        self.assertEqual(sel['kind'], 'managed_run')
        self.assertEqual(sel['run_id'], 'pre-base')
        self.assertEqual(sel['stage'], 'pretrain')
        self.assertEqual(sel['weight_sha256'], base_sha)
        self.assertEqual(sel['gid'], rr.record['generation']['gid'])
        self.assertEqual(sel['record_session_id'], 'pre-base')
        self.assertEqual(sel['tokenizer_identity_sha256'], base_meta.get('tokenizer_identity_sha256'))
        self.assertEqual(run['trainer_options']['from_weight'], 'pretrain_real')
        self.assertEqual(run['trainer_options']['base_dir'], os.path.join(base_dir, 'exports'))
        self.assertEqual(run['trainer_options']['hidden_size'], 16)
        self.assertEqual(run['trainer_options']['num_hidden_layers'], 2)
        self.assertEqual(run['paths']['inputs']['base_weight'], base_weight)
        self.assertNotEqual(run['paths']['outputs']['exports_dir'], os.path.dirname(base_weight))
        self.assertIn('sft-1', run['paths']['outputs']['exports_dir'])
        sft_weight = os.path.join(sft_dir, 'exports', 'full_sft_16.pth')
        sft_resume = os.path.join(sft_dir, 'checkpoints', 'full_sft_16_resume.pth')
        ok, reason, rec = tu.verify_final_output(sft_weight, expected_stage='full_sft',
                                                 expected_session_id='sft-1')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['run_meta'].get('base_weight_sha256'), base_sha)
        self.assertEqual(rec['run_meta'].get('from_weight'), 'pretrain_real')
        self.assertEqual(rec['run_meta'].get('session_id'), 'sft-1')
        self.assertEqual(self.read_status('sft-1')['state'], 'completed')
        self.assertTrue(self.read_status('sft-1')['published_completion'])
        # Base run artifacts were never modified by the handoff.
        self.assertEqual(sha256(base_weight), base_sha)
        self.assertEqual(tu.inspect_completion_record(base_weight, expected_stage='pretrain').state, 'valid')
        self.assertTrue(os.path.isfile(sft_resume))
        with open(os.path.join(sft_dir, 'logs', 'trainer.log'), encoding='utf-8', errors='replace') as fh:
            log_text = fh.read()
        self.assertIn('[BASE] official pretrain base verified via completion record', log_text)
        self.assertIn('[FINAL] completion record published', log_text)


if __name__ == '__main__':
    unittest.main(verbosity=2)
