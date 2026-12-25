"""Deterministic initial-launch versus plain-resume overlap regressions.

All runs use a private temporary root, tiny synthetic inputs, real RunLock
primitives and blocked pipe handshakes instead of time-based sleeps.
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.session_manager as sm  # noqa: E402

PY = sys.executable

LAUNCH_WRAPPER = r"""import json, os, sys, uuid
ROOT = os.environ['P561ROOT']
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import trainer.session_manager as sm

ROLE = os.environ.get('P561_ROLE', 'start')
RECORDS = os.environ['P561_RECORDS']

def emit(kind, **fields):
    payload = dict(kind=kind, role=ROLE, **fields)
    sys.stdout.write('P561_EVENT ' + json.dumps(payload, sort_keys=True) + '\n')
    sys.stdout.flush()

def wait_cmd(expected='go'):
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError('coordination pipe closed')
    if line.strip() != expected:
        raise RuntimeError('unexpected command %r' % line.strip())

def record(name, data):
    os.makedirs(RECORDS, exist_ok=True)
    path = os.path.join(RECORDS, '%s-%s.json' % (name, uuid.uuid4().hex))
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, sort_keys=True)

if os.environ.get('P561_FAIL_STATUS'):
    def failing_status(*args, **kwargs):
        raise OSError('P561_STATUS_FAULT')
    sm.write_status = failing_status

orig_write_status = sm.write_status
if os.environ.get('P561_GATE_STATUS'):
    def gated_write_status(runs_root, run_id, status):
        result = orig_write_status(runs_root, run_id, status)
        emit('status_published', run_id=run_id, attempt=status.get('attempt_id'))
        wait_cmd('go')
        emit('status_released')
        return result
    sm.write_status = gated_write_status

orig_acquire = sm.RunLock.acquire
def launch_acquire(self):
    if os.environ.get('P561_FORCE_ACQUIRE_FAIL') and os.path.basename(self.path) == 'spawn.lock':
        rdir = os.path.dirname(os.path.dirname(self.path))
        if os.environ.get('P561_PLANT_FOREIGN'):
            os.makedirs(os.path.join(rdir, 'control'), exist_ok=True)
            with open(os.path.join(rdir, 'status.json'), 'w', encoding='utf-8') as fh:
                fh.write('{"foreign": true}')
            with open(self.path, 'w', encoding='utf-8') as fh:
                fh.write('foreign-lock-owner')
        emit('acquire_refused', lock=self.path)
        return False
    return orig_acquire(self)
sm.RunLock.acquire = launch_acquire

orig_release = sm.RunLock.release
def launch_release(self):
    if os.environ.get('P561_FORCE_ACQUIRE_FAIL') and os.path.basename(self.path) == 'spawn.lock':
        record('release', {'path': self.path, 'pid': os.getpid()})
    return orig_release(self)
sm.RunLock.release = launch_release

def spawn(run, attempt_id, resume=False, extra_env=None):
    record('spawn', {'role': ROLE, 'attempt_id': attempt_id, 'resume': bool(resume),
                     'pid': os.getpid()})
    emit('spawn', attempt=attempt_id, resume=bool(resume))
    if os.environ.get('P561_SPAWN_FAIL'):
        raise RuntimeError('P561_SPAWN_SENTINEL')
    if ROLE == 'resume' and os.environ.get('P561_HOLD_RESUME'):
        wait_cmd('finish')
        emit('spawn_released', attempt=attempt_id)
    rdir = os.path.abspath(run['paths']['run_dir'])
    status = sm.read_json(os.path.join(rdir, 'status.json'), {}) or {}
    status.update({
        'schema': sm.STATUS_SCHEMA, 'run_id': run['run_id'], 'stage': run.get('stage'),
        'attempt_id': attempt_id, 'state': 'completed', 'published_completion': True,
    })
    sm.atomic_write_json(os.path.join(rdir, 'status.json'), status)
    return None, os.path.join(rdir, 'logs', 'trainer.log'), ['fake-trainer']
sm.spawn_trainer = spawn

import training_session as ts
sys.exit(ts.main(sys.argv[1:]))
"""


class _Child:
    def __init__(self, proc):
        self.proc = proc
        self.events = queue.Queue()
        self.lines = []
        self.eof_seen = False
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                if line.startswith('P561_EVENT '):
                    self.events.put(('event', json.loads(line[len('P561_EVENT '):])))
                else:
                    self.lines.append(line)
        finally:
            self.events.put(('eof', None))

    def send(self, text):
        self.proc.stdin.write(text + '\n')
        self.proc.stdin.flush()

    def wait_decision(self, timeout=30.0):
        """Return ('spawn', event) or ('eof', None) without polling sleeps."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError('timed out waiting for coordination event')
            kind, payload = self.events.get(timeout=remaining)
            if kind == 'eof':
                self.eof_seen = True
                return kind, payload
            if payload.get('kind') == 'spawn':
                return 'spawn', payload

    def wait_event(self, wanted, timeout=30.0):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError('timed out waiting for %s' % wanted)
            if self.eof_seen:
                raise AssertionError('process exited before %s' % wanted)
            kind, payload = self.events.get(timeout=remaining)
            if kind == 'eof':
                self.eof_seen = True
                raise AssertionError('process exited before %s' % wanted)
            if payload.get('kind') == wanted:
                return payload

    def wait_eof(self, timeout=30.0):
        if not self.eof_seen:
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError('timed out waiting for process exit')
                kind, _payload = self.events.get(timeout=remaining)
                if kind == 'eof':
                    self.eof_seen = True
                    break
        return self.proc.wait(timeout=timeout)

    def output(self):
        return ''.join(self.lines)

    def cleanup(self, timeout=20.0):
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=timeout)
        except Exception:
            pass
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        self.thread.join(timeout=timeout)


class SessionLaunchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p561_launch_')
        self.runs = os.path.join(self.tmp, 'runs')
        self.records = os.path.join(self.tmp, 'records')
        self.wrapper = os.path.join(self.tmp, 'launch_wrapper.py')
        with open(self.wrapper, 'w', encoding='utf-8') as fh:
            fh.write(LAUNCH_WRAPPER)
        self.data = os.path.join(self.tmp, 'managed_launch.jsonl')
        with open(self.data, 'w', encoding='utf-8') as fh:
            for i in range(4):
                fh.write(json.dumps({'text': 'managed launch fixture row %d' % (i + 1)}) + '\n')
        self.tok_json = os.path.join(self.tmp, 'tokenizer.json')
        with open(self.tok_json, 'w', encoding='utf-8') as fh:
            json.dump({'version': 'tiny', 'tokens': ['fixture']}, fh)
        self.tok_dir = os.path.join(self.tmp, 'model')
        os.makedirs(self.tok_dir)
        with open(os.path.join(self.tok_dir, 'tokenizer.json'), 'w', encoding='utf-8') as fh:
            json.dump({'version': 'tiny-dir'}, fh)
        self.children = []

    def tearDown(self):
        for child in self.children:
            child.cleanup()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def env(self, role, extra=None):
        env = dict(os.environ)
        for key in list(env):
            if key.startswith('WAMEED_') or key.startswith('P561'):
                env.pop(key, None)
        for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'PYTHONPATH'):
            env.pop(key, None)
        env.update({
            'P561ROOT': ROOT, 'P561_ROLE': role, 'P561_RECORDS': self.records,
            'PYTHONIOENCODING': 'utf-8',
        })
        if extra:
            env.update({k: str(v) for k, v in extra.items()})
        return env

    def start_args(self, run_id):
        return [
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', run_id,
            '--data-path', self.data, '--tokenizer-json', self.tok_json,
            '--tokenizer-path', self.tok_dir, '--epochs', '1', '--batch-size', '2',
            '--accumulation-steps', '1', '--save-interval', '1', '--log-interval', '1',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0',
            '--timeout', '30',
        ]

    def spawn_records(self):
        out = []
        if not os.path.isdir(self.records):
            return out
        for name in sorted(os.listdir(self.records)):
            if not name.startswith('spawn-') or not name.endswith('.json'):
                continue
            with open(os.path.join(self.records, name), encoding='utf-8') as fh:
                out.append(json.load(fh))
        return out

    def release_records(self):
        if not os.path.isdir(self.records):
            return []
        return [n for n in os.listdir(self.records) if n.startswith('release-')]

    def start_child(self, args, role='start', extra=None):
        proc = subprocess.Popen(
            [PY, '-B', self.wrapper] + list(args), cwd=ROOT, env=self.env(role, extra),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1)
        child = _Child(proc)
        self.children.append(child)
        return child

    def run_blocking(self, args, role='start', extra=None, timeout=60):
        proc = subprocess.run(
            [PY, '-B', self.wrapper] + list(args), cwd=ROOT, env=self.env(role, extra),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', timeout=timeout)
        return proc

    def test_start_resume_overlap_produces_one_launch(self):
        rid = 'overlap-run'
        starter = self.start_child(self.start_args(rid), role='start',
                                   extra={'P561_GATE_STATUS': '1'})
        published = starter.wait_event('status_published', timeout=60)
        attempt = published['attempt']
        self.assertTrue(attempt)
        run_dir = os.path.join(self.runs, rid)
        self.assertTrue(os.path.isfile(os.path.join(run_dir, 'run.json')))
        self.assertTrue(os.path.isfile(os.path.join(run_dir, 'status.json')))

        resumer = self.start_child(
            ['resume', rid, '--runs-root', self.runs, '--timeout', '30'],
            role='resume', extra={'P561_HOLD_RESUME': '1'})
        kind, decision = resumer.wait_decision(timeout=60)
        if kind == 'spawn':
            # Original buggy path: B admitted while A is paused after publication.
            # Release A while B is still inside its launch hook holding the lock.
            starter.send('go')
            a_event = starter.wait_event('spawn', timeout=60)
            self.assertEqual(a_event['attempt'], attempt)
            starter_code = starter.wait_eof(timeout=60)
            resumer.send('finish')
            resumer.wait_eof(timeout=60)
            resumer_code = resumer.proc.returncode
            self.fail('overlap launched twice: start_rc=%s resume_rc=%s records=%s'
                      % (starter_code, resumer_code, self.spawn_records()))
        # Fixed path: resume must be refused with contention (12) before any hook.
        resumer.wait_eof(timeout=60)
        self.assertEqual(resumer.proc.returncode, 12, resumer.output())
        starter.send('go')
        starter.wait_event('status_released', timeout=30)
        a_event = starter.wait_event('spawn', timeout=60)
        self.assertEqual(a_event['attempt'], attempt)
        self.assertEqual(starter.wait_eof(timeout=60), 0, starter.output())

        records = self.spawn_records()
        starts = [r for r in records if r['role'] == 'start']
        resumes = [r for r in records if r['role'] == 'resume']
        self.assertEqual(len(starts), 1, records)
        self.assertEqual(len(resumes), 0, records)
        self.assertEqual(starts[0]['attempt_id'], attempt)
        self.assertFalse(starts[0]['resume'])
        status = sm.read_json(os.path.join(run_dir, 'status.json'), {}) or {}
        self.assertEqual(status.get('attempt_id'), attempt)
        self.assertEqual(status.get('state'), 'completed')
        self.assertTrue(sm.lock_probe(os.path.join(run_dir, 'control', 'spawn.lock')))

    def test_failed_initial_spawn_lock_acquisition_fails_closed(self):
        rid = 'lock-refused'
        proc = self.run_blocking(
            self.start_args(rid), role='start',
            extra={'P561_FORCE_ACQUIRE_FAIL': '1', 'P561_PLANT_FOREIGN': '1'})
        self.assertEqual(proc.returncode, 12, proc.stdout)
        self.assertEqual(self.spawn_records(), [])
        self.assertEqual(self.release_records(), [])
        run_dir = os.path.join(self.runs, rid)
        self.assertFalse(os.path.exists(os.path.join(run_dir, 'run.json')))
        self.assertFalse(os.path.exists(os.path.join(run_dir, 'status.json.tmp')))
        with open(os.path.join(run_dir, 'status.json'), 'rb') as fh:
            self.assertEqual(fh.read(), b'{"foreign": true}')
        with open(os.path.join(run_dir, 'control', 'spawn.lock'), 'rb') as fh:
            self.assertEqual(fh.read(), b'foreign-lock-owner')

    def test_normal_start_duplicate_and_failure_cleanup(self):
        rid = 'normal-run'
        proc = self.run_blocking(self.start_args(rid), role='start')
        self.assertEqual(proc.returncode, 0, proc.stdout)
        records = self.spawn_records()
        self.assertEqual(len(records), 1, records)
        attempt = records[0]['attempt_id']
        run_dir = os.path.join(self.runs, rid)
        status = sm.read_json(os.path.join(run_dir, 'status.json'), {}) or {}
        self.assertEqual(status.get('attempt_id'), attempt)
        self.assertEqual(status.get('state'), 'completed')
        self.assertTrue(sm.lock_probe(os.path.join(run_dir, 'control', 'spawn.lock')))

        # A duplicate start is refused without spawning another attempt.
        duplicate = self.run_blocking(self.start_args(rid), role='start')
        self.assertEqual(duplicate.returncode, 2, duplicate.stdout)
        self.assertIn('already exists', duplicate.stdout)
        self.assertEqual(len(self.spawn_records()), 1)

        # A launch failure releases the reservation lock and leaves no temp files.
        failed_rid = 'spawn-fail'
        failed = self.run_blocking(self.start_args(failed_rid), role='start',
                                   extra={'P561_SPAWN_FAIL': '1'})
        self.assertEqual(failed.returncode, 1, failed.stdout)
        self.assertIn('P561_SPAWN_SENTINEL', failed.stdout)
        failed_dir = os.path.join(self.runs, failed_rid)
        self.assertTrue(sm.lock_probe(os.path.join(failed_dir, 'control', 'spawn.lock')))
        leftovers = []
        for base, _dirs, files in os.walk(failed_dir):
            leftovers.extend(os.path.join(base, name) for name in files if name.endswith('.tmp'))
        self.assertEqual(leftovers, [])

        # A publication error unwinds only owned reservation resources so the id is reusable.
        cleanup_rid = 'publish-fail'
        broken = self.run_blocking(self.start_args(cleanup_rid), role='start',
                                   extra={'P561_FAIL_STATUS': '1'})
        self.assertEqual(broken.returncode, 1, broken.stdout)
        self.assertIn('P561_STATUS_FAULT', broken.stdout)
        cleaned_dir = os.path.join(self.runs, cleanup_rid)
        self.assertFalse(os.path.exists(os.path.join(cleaned_dir, 'run.json')))
        self.assertFalse(os.path.exists(os.path.join(cleaned_dir, 'status.json')))
        self.assertTrue(sm.lock_probe(os.path.join(cleaned_dir, 'control', 'spawn.lock'))
                        if os.path.exists(os.path.join(cleaned_dir, 'control', 'spawn.lock'))
                        else True)
        retry = self.run_blocking(self.start_args(cleanup_rid), role='start')
        self.assertEqual(retry.returncode, 0, retry.stdout)
        self.assertTrue(any(r['role'] == 'start' for r in self.spawn_records()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
