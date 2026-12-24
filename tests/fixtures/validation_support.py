"""Shared fixtures and CLI helpers for independent validation tests."""
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import trainer.session_manager as sm
import trainer.trainer_utils as tu


PY = sys.executable
CLI = os.path.join(ROOT, 'scripts', 'training_session.py')
TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
TOK_PATH = os.path.join(ROOT, 'model')

HIDDEN = 32
LAYERS = 1
SEQ = 64
BATCH = 4
EPOCHS = 6
ITERS = 4
ACCUM = 2
SAVE = 2
EVAL = 2
TOTAL = EPOCHS * ITERS


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_pretrain_train(path, n=16):
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps(
                {'text': 'جملة تدريب أصلية فريدة رقم %d عن الطقس والمدينة والجسر.' % (i + 1)},
                ensure_ascii=False) + '\n')


def write_pretrain_val(path, n=3):
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps(
                {'text': 'عبارة تحقق مستقلة تمامًا رقم %d حول البحيرة والجبل.' % (i + 1)},
                ensure_ascii=False) + '\n')


def write_sft_train(path, n=16):
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps({
                'instruction': 'Practice item %d: name one primary color.' % (i + 1),
                'response': 'Practice item %d answer: row %d is blue.' % (i + 1, i + 1),
            }, ensure_ascii=False) + '\n')


def write_sft_val(path, n=3):
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps({
                'instruction': 'Validation probe %d: add one to %d.' % (i + 1, i + 1),
                'response': 'Validation probe %d answer: the total is %d.' % (i + 1, i + 2),
            }, ensure_ascii=False) + '\n')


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


def cli_json(tmp, *args, timeout=120, expect=0):
    p = cli(tmp, *args, timeout=timeout)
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
            return [line.rstrip('\r\n') for line in fh]
    except OSError:
        return []


def log_text(rdir):
    return '\n'.join(read_lines(rdir))


def tail_log(rdir, limit=2500):
    try:
        with open(os.path.join(rdir, 'logs', 'trainer.log'), encoding='utf-8',
                  errors='replace') as fh:
            return fh.read()[-limit:]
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


def output_paths(rdir, run):
    opts = run.get('trainer_options') or {}
    save_dir = os.path.join(rdir, 'exports')
    resume_dir = os.path.join(rdir, 'checkpoints')
    weight = tu.resolve_weight_path(save_dir, opts.get('save_weight'),
                                    opts.get('hidden_size'), bool(opts.get('use_moe')))
    resume = tu.resolve_resume_path(resume_dir, opts.get('save_weight'),
                                    opts.get('hidden_size'), bool(opts.get('use_moe')))
    return weight, resume


def load_payload(rdir, run):
    import io
    weight, resume = output_paths(rdir, run)
    w_act, r_act, ref = tu.resolve_committed(weight, resume)
    raw = tu.read_verified_member_bytes(r_act, ref['resume'], 'resume') \
        if isinstance(ref, dict) and ref.get('schema') == 'wameed.genref.v2' else None
    if raw is not None:
        payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    else:
        payload = torch.load(r_act, map_location='cpu', weights_only=True)
    return {'payload': payload, 'ref': ref, 'weight': weight, 'resume': resume}


def nested_diff(a, b, path='state'):
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return path + ' tensor/non-tensor'
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape) or not torch.equal(a, b):
            return path + ' tensor value/dtype/shape differs'
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return '%s keys differ: %s' % (path, sorted(set(a.keys()) ^ set(b.keys()), key=str))
        for key in a.keys():
            d = nested_diff(a[key], b[key], '%s.%s' % (path, key))
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return path + ' length differs'
        for idx, (x, y) in enumerate(zip(a, b)):
            d = nested_diff(x, y, '%s[%d]' % (path, idx))
            if d:
                return d
        return None
    if a != b:
        return '%s differs: %r != %r' % (path, a, b)
    return None


def same_rng(a, b):
    return nested_diff(a, b, 'rng') is None


def training_sig(lines):
    out = []
    for line in lines:
        s = line.strip()
        if s.startswith('Epoch:['):
            out.append(s.split(', epoch_time:')[0])
    return out


VAL_RE = re.compile(
    r'^\[VAL\] epoch (\d+)/(\d+) batch (\d+)/(\d+): validation_loss: '
    r'([0-9]+\.[0-9]+) valid_targets: (\d+)$')


def val_log_events(lines):
    events = []
    for line in lines:
        m = VAL_RE.match(line.strip())
        if m:
            events.append({
                'epoch': int(m.group(1)), 'epochs': int(m.group(2)),
                'batch': int(m.group(3)), 'iters': int(m.group(4)),
                'loss': float(m.group(5)), 'valid_targets': int(m.group(6)),
            })
    return events


def expected_boundaries():
    pairs = []
    for epoch in range(1, EPOCHS + 1):
        for step in range(1, ITERS + 1):
            safe = (step % ACCUM == 0) or (step == ITERS)
            final = (epoch == EPOCHS and step == ITERS)
            if safe and (step % EVAL == 0 or final):
                pairs.append((epoch, step))
    return pairs

def pretrain_start_args(runs, run_id, data, val=None, eval_interval=EVAL, epochs=EPOCHS,
                        accumulation=ACCUM, save_interval=SAVE):
    args = ['start', '--runs-root', runs, '--stage', 'pretrain', '--run-id', run_id,
            '--data-path', data, '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
            '--hidden-size', str(HIDDEN), '--num-hidden-layers', str(LAYERS),
            '--max-seq-len', str(SEQ), '--batch-size', str(BATCH), '--epochs', str(epochs),
            '--accumulation-steps', str(accumulation), '--save-interval', str(save_interval),
            '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
            '--num-workers', '0', '--seed', '7', '--learning-rate', '0.0005',
            '--warmup-ratio', '0.1']
    if val:
        args += ['--val-data-path', val, '--eval-interval', str(eval_interval)]
    return args


def sft_start_args(runs, run_id, data, base_run, val=None, eval_interval=EVAL, epochs=EPOCHS,
                   accumulation=ACCUM, save_interval=SAVE):
    args = ['start', '--runs-root', runs, '--stage', 'full_sft', '--run-id', run_id,
            '--base-run', base_run, '--data-path', data, '--max-seq-len', str(SEQ),
            '--batch-size', str(BATCH), '--epochs', str(epochs),
            '--accumulation-steps', str(accumulation), '--save-interval', str(save_interval),
            '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
            '--num-workers', '0', '--seed', '13', '--learning-rate', '0.0001',
            '--warmup-ratio', '0.1']
    if val:
        args += ['--val-data-path', val, '--eval-interval', str(eval_interval)]
    return args
