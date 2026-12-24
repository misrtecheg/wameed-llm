"""CLI, process and polling helpers for managed P4 resume tests."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hashlib
import json
import signal
import subprocess
import time

PY = sys.executable
CLI = os.path.join(ROOT, 'scripts', 'training_session.py')
TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
TOK_PATH = os.path.join(ROOT, 'model')

import trainer.session_manager as sm  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def make_env(tmp, extra=None):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('WAMEED_MANAGED_') or key in (
                'WAMEED_RUN_ID', 'WAMEED_ATTEMPT_ID', 'WAMEED_RUNS_ROOT',
                'WAMEED_SESSION_STAGE', 'WORLD_SIZE', 'RANK', 'LOCAL_RANK'):
            env.pop(key, None)
    env.update({'WAMEED_P1_SANDBOX': tmp, 'PYTHONIOENCODING': 'utf-8',
                'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def cli(tmp, *args, timeout=120, env_extra=None):
    return subprocess.run([PY, '-B', CLI] + list(args), cwd=ROOT, env=make_env(tmp, env_extra),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding='utf-8', errors='replace', timeout=timeout)


def cli_json(tmp, *args, timeout=120, env_extra=None, expect=0):
    p = cli(tmp, *args, timeout=timeout, env_extra=env_extra)
    if expect is not None:
        assert p.returncode == expect, 'rc=%s\n%s' % (p.returncode, p.stdout[-3000:])
    if expect == 0:
        return json.loads(p.stdout)
    return p.stdout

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


def read_status(runs, run_id):
    return sm.read_json(os.path.join(runs, run_id, 'status.json'), {}) or {}


def read_lines(rdir):
    try:
        with open(os.path.join(rdir, 'logs', 'trainer.log'), encoding='utf-8', errors='replace') as fh:
            return [l.rstrip('\r\n') for l in fh]
    except OSError:
        return []


def log_text(rdir):
    return '\n'.join(read_lines(rdir))


def tail_log(rdir, limit=2500):
    try:
        with open(os.path.join(rdir, 'logs', 'trainer.log'), encoding='utf-8',
                  errors='replace') as fh:
            text = fh.read()
        return text[-limit:]
    except OSError:
        return ''


def wait_for(predicate, timeout=60.0, interval=0.02):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    return last


def wait_lock_free(rdir, timeout=15.0):
    return bool(wait_for(lambda: sm.lock_probe(os.path.join(rdir, 'writer.lock')), timeout))

def metric_rows(rdir):
    rows = []
    try:
        with open(os.path.join(rdir, 'metrics.jsonl'), encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


def wait_metric_batch(rdir, attempt_id, epoch_one_based, batch, timeout=60.0):
    def hit():
        for row in metric_rows(rdir):
            if row.get('attempt_id') == attempt_id and row.get('epoch') == epoch_one_based \
                    and row.get('batch') == batch:
                return row
        return None
    return wait_for(hit, timeout=timeout)


def wait_ack_settled(rdir, request_id, timeout=60.0):
    def settled():
        ack = sm.read_ack(rdir, request_id)
        if isinstance(ack, dict) and ack.get('status') != 'accepted':
            return ack
        return None
    return wait_for(settled, timeout=timeout)
