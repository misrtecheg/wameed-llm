"""P4.4 focused tests: fresh-process resume, crash reconciliation and counter durability.

Deterministic CPU integration runs use tiny synthetic data in an isolated temp root inside
the checkout; every spawned trainer is killed with its tree and bounded timeouts.
اختبارات الاستئناف في عملية جديدة ومصالحة الحالة بعد الانهيار على CPU صغير حتمي.
"""
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import torch
from torch import nn, optim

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

# Reusable test-only worker rendezvous fixture (loaded by absolute path so a
# directory named ``tests`` elsewhere on sys.path cannot shadow it).
_RENDEZVOUS_PATH = os.path.join(ROOT, 'tests', 'fixtures', 'synthetic_runs.py')
_rv_spec = importlib.util.spec_from_file_location(
    '_wameed_test_synthetic_runs', _RENDEZVOUS_PATH)
rendezvous = importlib.util.module_from_spec(_rv_spec)
_rv_spec.loader.exec_module(rendezvous)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_pretrain_data(path, n=64):
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps(
                {'text': 'جملة تدريب مُدار فريدة رقم %d لاختبار الاستئناف.' % (i + 1)},
                ensure_ascii=False) + '\n')


def write_sft_data(path, n=64):
    # Short instruction/response rows keep assistant labels well inside max_seq_len=128.
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps({
                'instruction': 'What is the answer to practice question number %d?' % (i + 1),
                'response': 'The answer to practice question number %d is the number %d.'
                            % (i + 1, (i + 1) * 3)}, ensure_ascii=False) + '\n')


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


def parse_segments(rdir):
    segs = []
    cur = None
    for line in read_lines(rdir):
        m = re.match(r'^\[SESSION\] attempt=(\S+) resume=(True|False)\b', line.strip())
        if m:
            cur = {'attempt': m.group(1), 'resume': m.group(2) == 'True', 'lines': []}
            segs.append(cur)
        elif cur is not None:
            cur['lines'].append(line)
    return segs


def epoch_sig(lines):
    out = []
    for line in lines:
        s = line.strip()
        if s.startswith('Epoch:['):
            out.append(s.split(', epoch_time:')[0])
    return out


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


def state_diff(a, b, path='state'):
    """Return None when two deterministic snapshots are identical, else a path string."""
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
            d = state_diff(a[key], b[key], '%s.%s' % (path, key))
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return path + ' length differs'
        for i, (x, y) in enumerate(zip(a, b)):
            d = state_diff(x, y, '%s[%d]' % (path, i))
            if d:
                return d
        return None
    if a != b:
        return '%s differs: %r != %r' % (path, a, b)
    return None


def pretrain_start_args(runs, run_id, data):
    return ['start', '--runs-root', runs, '--stage', 'pretrain', '--run-id', run_id,
            '--data-path', data, '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
            '--hidden-size', '128', '--num-hidden-layers', '2', '--max-seq-len', '128',
            '--batch-size', '8', '--epochs', '2', '--accumulation-steps', '4',
            '--save-interval', '4', '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
            '--num-workers', '0', '--seed', '13', '--learning-rate', '0.0005',
            '--warmup-ratio', '0.1']


def sft_start_args(runs, run_id, data, base_run):
    # Shape and tokenizer are inferred from the certified --base-run and never overridden.
    return ['start', '--runs-root', runs, '--stage', 'full_sft', '--run-id', run_id,
            '--base-run', base_run, '--data-path', data,
            '--max-seq-len', '128', '--batch-size', '8', '--epochs', '2',
            '--accumulation-steps', '4', '--save-interval', '4', '--log-interval', '1',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '13',
            '--learning-rate', '0.0001', '--warmup-ratio', '0.1']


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
    weight, resume = output_paths(rdir, run)
    w_act, r_act, ref = tu.resolve_committed(weight, resume)
    raw = tu.read_verified_member_bytes(r_act, ref['resume'], 'resume') \
        if isinstance(ref, dict) and ref.get('schema') == 'wameed.genref.v2' else None
    if raw is not None:
        payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    else:
        payload = torch.load(r_act, map_location='cpu', weights_only=True)
    return {'payload': payload, 'ref': ref, 'weight': weight, 'resume': resume,
            'w_act': w_act, 'r_act': r_act}


class P4ResumeUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_resume_unit_', dir=ROOT)
        self.runs = os.path.join(self.tmp, 'runs')

    def tearDown(self):
        for _ in range(5):
            shutil.rmtree(self.tmp, ignore_errors=True)
            if not os.path.exists(self.tmp):
                break
            time.sleep(0.2)

    def test_counters_roundtrip_fallback_and_stale_status_reconciliation(self):
        self.assertEqual(sm.counters_from_checkpoint(
            {'session_counters': {'optimizer_attempts': 2, 'successful_updates': 1}}),
            {'optimizer_attempts': 2, 'successful_updates': 1})
        bads = [None, {}, {'session_counters': 'x'},
                {'session_counters': {'optimizer_attempts': True, 'successful_updates': 1}},
                {'session_counters': {'optimizer_attempts': -1, 'successful_updates': 1}},
                {'session_counters': {'optimizer_attempts': 1}},
                {'optimizer': {'state': {}}}]
        for bad in bads:
            self.assertIsNone(sm.counters_from_checkpoint(bad), bad)
        payload = {'optimizer': {'state': {
            0: {'step': torch.tensor(3.0)}, 1: {'step': 4}, 2: {'step': 2.5},
            3: {'step': float('nan')}, 4: {'step': True}}}}
        self.assertEqual(sm.counters_from_checkpoint(payload),
                         {'optimizer_attempts': 4, 'successful_updates': 4})

        model = nn.Linear(4, 4)
        opt = optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.ones(2, 4)).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        _w, with_c = tu.make_pair_payloads(
            model, opt, None, 0, 4, {}, session_counters={
                'optimizer_attempts': 1, 'successful_updates': 1})
        self.assertEqual(with_c['session_counters'],
                         {'optimizer_attempts': 1, 'successful_updates': 1})
        self.assertEqual(sm.counters_from_checkpoint(with_c),
                         {'optimizer_attempts': 1, 'successful_updates': 1})
        _w2, without_c = tu.make_pair_payloads(model, opt, None, 0, 4, {})
        self.assertNotIn('session_counters', without_c)
        self.assertEqual(sm.counters_from_checkpoint(without_c),
                         {'optimizer_attempts': 1, 'successful_updates': 1})

        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='recon')
        session = sm.ManagedSession(rdir, rid, 'att-new', 'pretrain')
        session.record_failure(RuntimeError('refused before ownership'))
        self.assertFalse(os.path.exists(os.path.join(rdir, 'status.json')))
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.lock')))

        session.status = {
            'optimizer_attempts': 99, 'successful_updates': 99,
            'processed_batches_total': 77, 'published_completion': True, 'error': 'old'}
        st = session.begin_training(
            2, 8, 0, 4, resume_position=(0, 4), resume_gid='g4',
            processed_total=4, counters={'optimizer_attempts': 1, 'successful_updates': 1})
        self.assertEqual(st['optimizer_attempts'], 1)
        self.assertEqual(st['successful_updates'], 1)
        self.assertEqual(st['processed_batches_total'], 4)
        self.assertEqual(st['processed_batches_this_attempt'], 0)
        self.assertEqual(st['batch'], 4)
        self.assertEqual(st['global_completed_batches'], 4)
        self.assertEqual(st['durable_completed_batches'], 4)
        self.assertEqual(st['remaining_batches'], 12)
        self.assertEqual(st['last_verified_save']['epoch'], 0)
        self.assertEqual(st['last_verified_save']['batch'], 4)
        self.assertEqual(st['last_verified_save']['gid'], 'g4')
        self.assertFalse(st['published_completion'])
        self.assertIsNone(st['error'])
        disk = sm.read_json(os.path.join(rdir, 'status.json'))
        self.assertEqual(disk['optimizer_attempts'], 1)
        self.assertEqual(disk['last_verified_save']['gid'], 'g4')

        # Invalid counter entries are ignored rather than trusted or crashing the resume.
        st2 = session.begin_training(
            2, 8, 0, 4, resume_position=(0, 4), resume_gid='g4', processed_total=4,
            counters={'optimizer_attempts': True, 'successful_updates': -3})
        self.assertEqual(st2['optimizer_attempts'], 1)
        self.assertEqual(st2['successful_updates'], 1)

        # The guard must not suppress failures after ownership or in a running session.
        run2 = sm.ManagedSession(rdir, rid, 'att-running', 'pretrain')
        run2.state = 'running'
        run2.status['state'] = 'running'
        run2.record_failure(RuntimeError('real failure'))
        self.assertEqual(sm.read_json(os.path.join(rdir, 'status.json'))['state'], 'failed')

    def test_frozen_plan_identity_overrides_and_multi_rank_rejection_before_writes(self):
        data = os.path.join(self.tmp, 'data.jsonl')
        tok = os.path.join(self.tmp, 'tok.json')
        with open(data, 'w', encoding='utf-8') as fh:
            fh.write('{"text":"a"}\n')
        with open(tok, 'w', encoding='utf-8') as fh:
            fh.write('{"a":1}\n')
        rid = 'frozen'
        rdir = os.path.join(self.runs, rid)
        options = {
            'epochs': 2, 'batch_size': 8, 'learning_rate': 0.0005, 'warmup_ratio': 0.1,
            'device': 'cpu', 'dtype': 'float32', 'num_workers': 0, 'accumulation_steps': 4,
            'grad_clip': 1.0, 'log_interval': 1, 'save_interval': 4, 'hidden_size': 128,
            'num_hidden_layers': 2, 'max_seq_len': 128, 'use_moe': 0, 'seed': 13,
            'data_path': data, 'tokenizer_json': tok, 'tokenizer_path': TOK_PATH,
            'save_weight': 'pretrain_real', 'use_compile': 0, 'use_wandb': False,
            'from_weight': 'none', 'allow_legacy_base': 0, 'legacy_base_sha256': '',
            'val_data_path': '', 'eval_interval': 0, 'save_dir': os.path.join(rdir, 'exports'),
            'resume_dir': os.path.join(rdir, 'checkpoints'), 'from_resume': 0, 'overwrite': 0}
        payload = {
            'stage': 'pretrain', 'seed': 13, 'plan': {'epochs': 2, 'iters_per_epoch': 8},
            'trainer_options': options,
            'paths': {'run_dir': rdir, 'outputs': {'exports_dir': os.path.join(rdir, 'exports'),
                                                   'checkpoints_dir': os.path.join(rdir, 'checkpoints')}},
            'identities': {
                'data': {'path': data, 'sha256': sha256(data), 'bytes': os.path.getsize(data)},
                'tokenizer': {'tokenizer_json': {'path': tok, 'sha256': sha256(tok),
                                                 'bytes': os.path.getsize(tok)}}},
            'base_selection': None}
        sm.create_run(self.runs, payload, run_id=rid)
        run_json = os.path.join(rdir, 'run.json')
        run_sha = sha256(run_json)

        class Args(object):
            pass

        def make_args(**over):
            a = Args()
            for k, v in options.items():
                setattr(a, k, v)
            for k, v in over.items():
                setattr(a, k, v)
            return a

        def assert_no_writes():
            self.assertEqual(sha256(run_json), run_sha)
            self.assertFalse(os.path.exists(os.path.join(rdir, 'status.json')))
            self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
            self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.lock')))

        # Conflicting frozen overrides and changed identities are refused before locking/writing.
        for bad in (make_args(epochs=3), make_args(save_interval=2),
                    make_args(learning_rate=0.01)):
            s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
            with self.assertRaises(sm.SessionError) as cm:
                s.acquire(bad)
            self.assertEqual(cm.exception.code, 5, bad.__dict__)
            assert_no_writes()
        s = sm.ManagedSession(rdir, rid, 'att-x', 'full_sft')
        with self.assertRaises(sm.SessionError) as cm:
            s.acquire(make_args())
        self.assertEqual(cm.exception.code, 2)
        assert_no_writes()
        s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
        with self.assertRaises(sm.SessionError) as cm:
            s.acquire(make_args(save_dir=os.path.join(self.tmp, 'outside')))
        self.assertEqual(cm.exception.code, 5)
        assert_no_writes()
        # Output containment is enforced even when the frozen plan did not pin output dirs.
        loose = dict(payload)
        loose['trainer_options'] = {k: v for k, v in options.items()
                                    if k not in ('save_dir', 'resume_dir')}
        for bad_out in (make_args(save_dir=os.path.join(self.tmp, 'outside')),
                        make_args(resume_dir=os.path.join(self.tmp, 'outside')),
                        make_args(save_dir=None)):
            with self.assertRaises(sm.SessionError) as cm:
                sm.validate_args_against_run(loose, bad_out, 'pretrain')
            self.assertEqual(cm.exception.code, 2)
            assert_no_writes()
        self.assertTrue(sm.validate_args_against_run(
            loose, make_args(), 'pretrain'))
        assert_no_writes()

        # A live writer lock is refused by both the CLI resume path and a second session.
        held = sm.RunLock(os.path.join(rdir, 'writer.lock'))
        self.assertTrue(held.acquire())
        try:
            p = cli(self.tmp, 'resume', rid, '--runs-root', self.runs, '--timeout', '5', timeout=30)
            self.assertEqual(p.returncode, 12, p.stdout)
            self.assertIn('live writer', p.stdout)
            s = sm.ManagedSession(rdir, rid, 'att-second', 'pretrain')
            with self.assertRaises(sm.SessionError) as cm:
                s.acquire(make_args())
            self.assertEqual(cm.exception.code, 12)
            self.assertIn('live writer', str(cm.exception))
        finally:
            held.release()
            try:
                os.remove(os.path.join(rdir, 'writer.lock'))
            except OSError:
                pass

        with open(tok, 'a', encoding='utf-8') as fh:
            fh.write(' ')
        s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
        with self.assertRaises(sm.SessionError) as cm:
            s.acquire(make_args())
        self.assertEqual(cm.exception.code, 5)
        assert_no_writes()

        # Managed multi-rank runs are refused before any lock/status write; the unmanaged
        # path is untouched because from_env returns None when no managed environment exists.
        old_ws = os.environ.get('WORLD_SIZE')
        try:
            os.environ['WORLD_SIZE'] = '2'
            self.assertIsNone(sm.ManagedSession.from_env('pretrain'))
            s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
            with self.assertRaises(sm.SessionError) as cm:
                s.acquire(make_args())
            self.assertEqual(cm.exception.code, 2)
            self.assertIn('multi-rank', str(cm.exception))
            assert_no_writes()
            p = cli(self.tmp, 'resume', rid, '--runs-root', self.runs, '--timeout', '5',
                    timeout=30, env_extra={'WORLD_SIZE': '2'})
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn('multi-rank', p.stdout)
            assert_no_writes()
        finally:
            if old_ws is None:
                os.environ.pop('WORLD_SIZE', None)
            else:
                os.environ['WORLD_SIZE'] = old_ws


class P4ResumeIntegrationTests(unittest.TestCase):
    tmp = None
    runs = None
    children = []
    pre_data = None
    sft_data = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='p4_resume_', dir=ROOT)
        cls.runs = os.path.join(cls.tmp, 'runs')
        cls.children = []
        try:
            cls.pre_data = os.path.join(cls.tmp, 'pretrain_64.jsonl')
            cls.sft_data = os.path.join(cls.tmp, 'sft_64.jsonl')
            write_pretrain_data(cls.pre_data, 64)
            write_sft_data(cls.sft_data, 64)
            for run_id, args, stage in (
                    ('pre-base', pretrain_start_args(cls.runs, 'pre-base', cls.pre_data), 'pretrain'),
                    ('sft-base', sft_start_args(cls.runs, 'sft-base', cls.sft_data, 'pre-base'), 'full_sft')):
                p = cli_json(cls.tmp, *args, timeout=180)
                assert p.get('ready') is True, p
                if p.get('pid'):
                    cls.children.append(p['pid'])
                ok = wait_for(lambda rid=run_id: read_status(cls.runs, rid).get('state') == 'completed',
                              timeout=150)
                rdir = os.path.join(cls.runs, run_id)
                assert ok, 'baseline %s incomplete\n%s\n%s' % (
                    run_id, read_status(cls.runs, run_id), tail_log(rdir))
                assert wait_lock_free(rdir, timeout=15), 'baseline %s lock stuck' % run_id
                status = read_status(cls.runs, run_id)
                assert status.get('published_completion') is True, status
                run = sm.read_json(os.path.join(rdir, 'run.json'))
                weight, resume = output_paths(rdir, run)
                good, reason, _rec = tu.verify_final_output(
                    weight, expected_stage=stage, expected_session_id=run_id)
                assert good, reason
        except Exception:
            for pid in cls.children:
                terminate_tree(pid)
            for _ in range(5):
                shutil.rmtree(cls.tmp, ignore_errors=True)
                if not os.path.exists(cls.tmp):
                    break
                time.sleep(0.2)
            raise

    @classmethod
    def tearDownClass(cls):
        for pid in list(cls.children):
            terminate_tree(pid)
        time.sleep(0.2)
        for _ in range(10):
            shutil.rmtree(cls.tmp, ignore_errors=True)
            if not os.path.exists(cls.tmp):
                break
            time.sleep(0.3)

    def setUp(self):
        self.local_children = []

    def tearDown(self):
        for pid in list(self.local_children):
            terminate_tree(pid)
        if self.local_children:
            time.sleep(0.15)

    def start(self, args, timeout=180, env_extra=None):
        p = cli_json(self.tmp, *args, timeout=timeout, env_extra=env_extra)
        self.assertTrue(p.get('ready'), p)
        pid = p.get('pid')
        if pid:
            self.local_children.append(pid)
            P4ResumeIntegrationTests.children.append(pid)
        return p

    def prepare_rv(self, run_id, holds):
        root = os.path.join(self.tmp, 'rv', run_id)
        env = rendezvous.prepare_rendezvous(
            root, holds=holds, repo_root=ROOT, helper_path=_RENDEZVOUS_PATH)
        return root, env

    def wait_hold(self, rv_root, name, run_id, attempt_id, epoch, batch, rdir, timeout=60):
        try:
            event = rendezvous.wait_ready(
                rv_root, name, run_id=run_id, attempt_id=attempt_id,
                epoch=epoch, batch=batch, timeout=timeout)
        except Exception as exc:
            self.fail('%s\nstatus=%s\n%s' % (
                exc, self.status(run_id), tail_log(rdir)))
        self.assertEqual(event.get('name'), name)
        self.assertEqual(event.get('run_id'), run_id)
        self.assertEqual(event.get('attempt_id'), attempt_id)
        self.assertEqual((event.get('epoch'), event.get('batch')), (epoch, batch))
        return event

    def wait_release_passed(self, rv_root, name, event, rdir, timeout=60):
        try:
            passed = rendezvous.wait_passed(rv_root, name, event, timeout=timeout)
        except Exception as exc:
            self.fail('%s\n%s' % (exc, tail_log(rdir)))
        self.assertEqual(passed.get('name'), name)
        self.assertEqual(passed.get('run_id'), event.get('run_id'))
        self.assertEqual(passed.get('attempt_id'), event.get('attempt_id'))
        self.assertEqual((passed.get('epoch'), passed.get('batch')),
                         (event.get('epoch'), event.get('batch')))
        return passed

    def rdir(self, run_id):
        return os.path.join(self.runs, run_id)

    def status(self, run_id):
        return read_status(self.runs, run_id)

    def run_meta_json(self, run_id):
        return sm.read_json(os.path.join(self.rdir(run_id), 'run.json'))

    def committed(self, run_id):
        rdir = self.rdir(run_id)
        return load_payload(rdir, self.run_meta_json(run_id))

    def wait_completed(self, run_id, timeout=150):
        rdir = self.rdir(run_id)
        self.assertTrue(wait_for(
            lambda: self.status(run_id).get('state') == 'completed', timeout=timeout),
            'not completed: %s\n%s' % (self.status(run_id), tail_log(rdir)))
        self.assertTrue(wait_lock_free(rdir, timeout=15),
                        'writer lock still held\n' + tail_log(rdir))

    def assert_no_completion(self, run_id):
        rdir = self.rdir(run_id)
        weight, _resume = output_paths(rdir, self.run_meta_json(run_id))
        self.assertFalse(self.status(run_id).get('published_completion'))
        self.assertEqual(tu.inspect_completion_record(weight).state, 'absent')
        ok, _reason, _rec = tu.verify_final_output(weight)
        self.assertFalse(ok, 'early completion record validated')
        self.assertNotIn('[FINAL] completion record published', log_text(rdir))

    def assert_state_equal(self, a, b, label):
        diff = state_diff(a, b, label)
        self.assertIsNone(diff, diff)

    def compare_final(self, base_id, var_id):
        base = self.committed(base_id)
        var = self.committed(var_id)
        bp, vp = base['payload'], var['payload']
        for key in ('epoch', 'step', 'world_size', 'format', 'session_counters'):
            self.assertEqual(bp.get(key), vp.get(key), key)
        self.assertEqual(bp['session_counters'],
                         {'optimizer_attempts': 4, 'successful_updates': 4})
        self.assert_state_equal(bp['model'], vp['model'], 'model')
        self.assert_state_equal(bp['optimizer'], vp['optimizer'], 'optimizer')
        self.assert_state_equal(bp['scaler'], vp['scaler'], 'scaler')
        self.assert_state_equal(bp['param_trace'], vp['param_trace'], 'param_trace')
        self.assert_state_equal(bp['rng_state'], vp['rng_state'], 'rng_state')
        bm = {k: v for k, v in (bp.get('run_meta') or {}).items() if k != 'session_id'}
        vm = {k: v for k, v in (vp.get('run_meta') or {}).items() if k != 'session_id'}
        self.assert_state_equal(bm, vm, 'run_meta')
        return var

    def epoch_lines_by_attempt(self, run_id):
        rdir = self.rdir(run_id)
        segs = parse_segments(rdir)
        by_attempt = {}
        for seg in segs:
            self.assertNotIn(seg['attempt'], by_attempt, 'duplicate attempt segment')
            by_attempt[seg['attempt']] = seg
        return by_attempt

    def monitor_disconnect(self, run_id, children):
        watch = subprocess.Popen(
            [PY, '-B', CLI, 'watch', run_id, '--runs-root', self.runs, '--interval', '0.05', '--json'],
            cwd=ROOT, env=make_env(self.tmp), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        children.append(watch.pid)
        try:
            line = watch.stdout.readline()
            self.assertTrue(line.strip().startswith('{'), line[:200])
            parsed = json.loads(line)
            self.assertEqual(parsed['run_id'], run_id)
        finally:
            terminate_tree(watch.pid)
            watch.wait(timeout=15)
            try:
                watch.stdout.close()
            except Exception:
                pass
        return parsed

    # -------------------------------------------------------------- baselines
    def test_pretrain_baseline_is_complete_and_refuses_resume(self):
        st = self.status('pre-base')
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['epoch'], 2)
        self.assertEqual(st['batch'], 8)
        self.assertEqual(st['global_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual(st['optimizer_attempts'], 4)
        self.assertEqual(st['successful_updates'], 4)
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)
        info = self.committed('pre-base')
        self.assertEqual(info['ref']['position'], {'epoch': 1, 'step': 8})
        self.assertEqual(info['payload']['session_counters'],
                         {'optimizer_attempts': 4, 'successful_updates': 4})
        self.assertEqual(info['payload']['run_meta']['session_id'], 'pre-base')
        lines = epoch_sig(read_lines(self.rdir('pre-base')))
        self.assertEqual(len(lines), 16)
        self.assertEqual(lines[0].split(', lr: ')[1], '0.00050000')
        self.assertEqual(lines[-1].split(', lr: ')[1], '0.00005000')
        self.assertEqual(log_text(self.rdir('pre-base')).count(
            '[FINAL] completion record published'), 1)
        rdir = self.rdir('pre-base')
        run_sha = sha256(os.path.join(rdir, 'run.json'))
        log_before = read_lines(rdir)
        out = cli_json(self.tmp, 'resume', 'pre-base', '--runs-root', self.runs,
                       '--timeout', '5', timeout=30, expect=2)
        self.assertIn('already completed', out)
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_sha)
        self.assertEqual(len(read_lines(rdir)), len(log_before))
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))

    def test_sft_baseline_is_certified_from_base_and_refuses_resume(self):
        st = self.status('sft-base')
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['epoch'], 2)
        self.assertEqual(st['batch'], 8)
        self.assertEqual(st['global_completed_batches'], 16)
        self.assertEqual(st['optimizer_attempts'], 4)
        self.assertEqual(st['successful_updates'], 4)
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)
        base_rdir = self.rdir('pre-base')
        base_weight, _ = output_paths(base_rdir, self.run_meta_json('pre-base'))
        base_sha = sha256(base_weight)
        info = self.committed('sft-base')
        self.assertEqual(info['payload']['run_meta'].get('base_weight_sha256'), base_sha)
        self.assertEqual(info['payload']['run_meta'].get('from_weight'), 'pretrain_real')
        self.assertEqual(info['payload']['session_counters'],
                         {'optimizer_attempts': 4, 'successful_updates': 4})
        sft_rdir = self.rdir('sft-base')
        ok, reason, _rec = tu.verify_final_output(
            info['weight'], expected_stage='full_sft', expected_session_id='sft-base')
        self.assertTrue(ok, reason)
        self.assertEqual(sha256(base_weight), base_sha)
        self.assertEqual(tu.inspect_completion_record(base_weight, expected_stage='pretrain').state,
                         'valid')
        self.assertEqual(log_text(sft_rdir).count(
            '[BASE] official pretrain base verified via completion record'), 1)
        self.assertEqual(log_text(sft_rdir).count(
            '[FINAL] completion record published'), 1)
        run_sha = sha256(os.path.join(sft_rdir, 'run.json'))
        log_before = read_lines(sft_rdir)
        out = cli_json(self.tmp, 'resume', 'sft-base', '--runs-root', self.runs,
                       '--timeout', '5', timeout=30, expect=2)
        self.assertIn('already completed', out)
        self.assertEqual(sha256(os.path.join(sft_rdir, 'run.json')), run_sha)
        self.assertEqual(len(read_lines(sft_rdir)), len(log_before))

    # ------------------------------------------------------- pretrain lifecycle
    def test_pretrain_mid_group_pause_stop_while_paused_stale_status_and_epoch_resume(self):
        run_id = 'pre-epoch'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'pre-mid-b3', 'run_id': run_id, 'epoch': 0, 'batch': 3,
            'timeout_seconds': 45}])
        started = self.start(pretrain_start_args(self.runs, run_id, self.pre_data),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        run_json_sha = sha256(os.path.join(rdir, 'run.json'))
        base_lines = epoch_sig(read_lines(self.rdir('pre-base')))

        # The worker is held inside on_batch after the batch-3 metric is durable and
        # before it returns to the loop, so the save/pause requests below are published
        # completely while it waits and are admitted before the safe boundary 4.
        ready3 = self.wait_hold(rv_root, 'pre-mid-b3', run_id, attempt1, 0, 3, rdir)
        self.assertEqual(ready3.get('pid'), pid1)
        try:
            row = wait_metric_batch(rdir, attempt1, 1, 3, timeout=60)
            self.assertTrue(row, 'batch 3 metric missing\n' + tail_log(rdir))
            self.assertEqual(row['batch'], 3)
            st_at3 = self.status(run_id)
            self.assertEqual(st_at3['state'], 'running')
            self.assertEqual(st_at3['attempt_id'], attempt1)
            sm.create_request(rdir, run_id, 'save', attempt1, request_id='mid-save')
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='mid-pause')
            sm.create_request(rdir, run_id, 'save', 'att-stale', request_id='stale-mid')
        finally:
            rendezvous.release_hold(rv_root, 'pre-mid-b3', ready3)
        self.wait_release_passed(rv_root, 'pre-mid-b3', ready3, rdir)

        pause_ack = wait_ack_settled(rdir, 'mid-pause', timeout=60)
        self.assertEqual(pause_ack['status'], 'applied', pause_ack)
        self.assertEqual(pause_ack['command'], 'pause')
        self.assertEqual((pause_ack['epoch'], pause_ack['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        save_ack = wait_ack_settled(rdir, 'mid-save', timeout=60)
        self.assertEqual(save_ack['status'], 'applied', save_ack)
        self.assertEqual(save_ack['save'], {'epoch': 0, 'batch': 4})
        stale_ack = wait_ack_settled(rdir, 'stale-mid', timeout=30)
        self.assertEqual(stale_ack['status'], 'rejected')
        self.assertIn('stale', stale_ack['reason'])

        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['pid'], pid1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 4, 4))
        self.assertEqual(st['durable_completed_batches'], 4)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (1, 1))
        self.assertFalse(st['published_completion'])
        self.assertTrue(st.get('paused_at'))
        gid4 = st['last_verified_save']['gid']
        self.assertTrue(gid4)
        info4 = self.committed(run_id)
        self.assertEqual(info4['ref']['gid'], gid4)
        self.assertEqual(info4['ref']['position'], {'epoch': 0, 'step': 4})
        self.assert_no_completion(run_id)

        # Closing a monitor while the session is paused leaves it alive and holds its lock.
        watched = self.monitor_disconnect(run_id, self.local_children)
        self.assertEqual(watched.get('state'), 'paused')
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        st_w = self.status(run_id)
        self.assertEqual(st_w['state'], 'paused')
        self.assertEqual(st_w['attempt_id'], attempt1)
        self.assertEqual(st_w['pid'], pid1)

        # Duplicate CLI request id returns the same durable acknowledgement, no second file.
        dup = cli_json(self.tmp, 'save', run_id, '--runs-root', self.runs,
                       '--request-id', 'mid-save', '--timeout', '5', timeout=30)
        self.assertEqual(dup['request_id'], 'mid-save')
        self.assertEqual(dup['status'], 'applied')
        self.assertEqual(dup['save']['batch'], 4)
        reqs = [n for n in os.listdir(os.path.join(rdir, 'control', 'requests'))
                if n.startswith('mid-save')]
        self.assertEqual(reqs, ['mid-save.json'])

        # Resume the paused session in memory: same process/attempt continues.  Arm the
        # batch-7 hold for this exact attempt before the worker can reach it again.
        rendezvous.configure_holds(rv_root, [{
            'name': 'pre-mid-b7', 'run_id': run_id, 'attempt_id': attempt1,
            'epoch': 0, 'batch': 7, 'timeout_seconds': 45}])
        resumed = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                           '--request-id', 'resume-in-memory', '--timeout', '60', timeout=90,
                           env_extra=rv_env)
        self.assertEqual(resumed['status'], 'applied', resumed)
        self.assertEqual(resumed['command'], 'resume')
        self.assertEqual(resumed['target_attempt'], attempt1)
        self.assertEqual((resumed['epoch'], resumed['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'running', timeout=15),
                        self.status(run_id))
        st = self.status(run_id)
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['pid'], pid1)
        self.assertNotIn('paused_at', st)

        # Pause at the next safe boundary, which is the epoch transition boundary 8.
        ready7 = self.wait_hold(rv_root, 'pre-mid-b7', run_id, attempt1, 0, 7, rdir)
        self.assertEqual(ready7.get('pid'), pid1)
        try:
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='pause-epoch-end')
        finally:
            rendezvous.release_hold(rv_root, 'pre-mid-b7', ready7)
        self.wait_release_passed(rv_root, 'pre-mid-b7', ready7, rdir)
        ack8 = wait_ack_settled(rdir, 'pause-epoch-end', timeout=60)
        self.assertEqual(ack8['status'], 'applied', ack8)
        self.assertEqual((ack8['epoch'], ack8['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 8, 8))
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (2, 2))
        gid8 = st['last_verified_save']['gid']
        self.assertNotEqual(gid8, gid4)
        info8 = self.committed(run_id)
        self.assertEqual(info8['ref']['position'], {'epoch': 0, 'step': 8})
        self.assert_no_completion(run_id)
        seg1 = parse_segments(rdir)[0]
        self.assertEqual(len(epoch_sig(seg1['lines'])), 8)
        self.assertEqual(epoch_sig(seg1['lines']), base_lines[:8])

        # Stop while paused: confirmed at the last verified boundary, no completion record.
        stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                           '--request-id', 'stop-paused', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['command'], 'stop')
        self.assertEqual(stopped.get('while'), 'paused')
        self.assertEqual((stopped['epoch'], stopped['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped', timeout=30))
        self.assertTrue(wait_lock_free(rdir))
        st = self.status(run_id)
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_verified_save']['gid'], gid8)
        self.assertFalse(st['published_completion'])
        self.assert_no_completion(run_id)
        self.assertIn('[STOP] cooperative stop confirmed', log_text(rdir))

        # Simulate a crash between the boundary-8 generation commit and the status update:
        # status.json is stale at boundary 4 while the committed generation is at boundary 8.
        stale = dict(st)
        stale.update({
            'state': 'running', 'epoch': 1, 'batch': 4, 'epochs': 2,
            'global_completed_batches': 4, 'durable_completed_batches': 4,
            'processed_batches_total': 4, 'processed_batches_this_attempt': 4,
            'optimizer_attempts': 1, 'successful_updates': 1, 'remaining_batches': 12,
            'published_completion': False,
            'last_verified_save': {'epoch': 0, 'batch': 4, 'global_completed_batches': 4,
                                   'time': sm.utc_now_iso(), 'gid': gid4}})
        stale.pop('paused_at', None)
        stale.pop('stopped_at', None)
        sm.write_status(self.runs, run_id, stale)

        rendezvous.configure_holds(rv_root, [])
        resumed2 = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                            '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed2.get('ready'), resumed2)
        self.assertTrue(resumed2.get('resumed'))
        attempt2, pid2 = resumed2['attempt_id'], resumed2['pid']
        self.assertNotEqual(attempt2, attempt1)
        self.local_children.append(pid2)
        P4ResumeIntegrationTests.children.append(pid2)
        self.wait_completed(run_id)
        st = self.status(run_id)
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['attempt_id'], attempt2)
        self.assertEqual(st.get('previous_attempt_id'), attempt1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (2, 8, 16))
        self.assertEqual(st['durable_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (4, 4))
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)
        self.assertTrue(st['published_completion'])
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_json_sha)

        self.compare_final('pre-base', run_id)
        ok, reason, rec = tu.verify_final_output(
            self.committed(run_id)['weight'], expected_stage='pretrain',
            expected_session_id=run_id)
        self.assertTrue(ok, reason)
        self.assertEqual(rec['run_meta']['session_id'], run_id)

        segs = self.epoch_lines_by_attempt(run_id)
        self.assertTrue(segs[attempt2]['resume'])
        lines2 = segs[attempt2]['lines']
        # The fresh process trusted the committed generation (boundary 8), advanced the
        # epoch and ran only epoch 2: no rewind to stale status and no repeated batches.
        self.assertEqual(epoch_sig(lines2), base_lines[8:])
        self.assertEqual(epoch_sig(segs[attempt1]['lines']) + epoch_sig(lines2), base_lines)
        seg2_text = '\n'.join(lines2)
        self.assertIn('[RESUME] verified state loaded', seg2_text)
        self.assertIn('epoch=0, batch-step=8', seg2_text)
        self.assertNotIn('skipping the first', seg2_text)
        self.assertEqual(seg2_text.count('[FINAL] completion record published'), 1)
        self.assertNotIn('[FINAL]', '\n'.join(segs[attempt1]['lines']))

    def test_pretrain_abrupt_exit_failed_save_and_final_resume(self):
        run_id = 'pre-crash'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'pre-crash-b5', 'run_id': run_id, 'epoch': 0, 'batch': 5,
            'timeout_seconds': 45}])
        started = self.start(pretrain_start_args(self.runs, run_id, self.pre_data),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        base_lines = epoch_sig(read_lines(self.rdir('pre-base')))

        # Hold the worker after the durable batch-5 metric, then kill the tree while
        # it waits, so the abrupt exit cannot be outrun by the tiny CPU model.
        ready5 = self.wait_hold(rv_root, 'pre-crash-b5', run_id, attempt1, 0, 5, rdir)
        self.assertEqual(ready5.get('pid'), pid1)
        try:
            row5 = wait_metric_batch(rdir, attempt1, 1, 5, timeout=60)
            self.assertTrue(row5, 'batch 5 metric missing\n' + tail_log(rdir))
            info4 = self.committed(run_id)
            self.assertEqual(info4['ref']['position'], {'epoch': 0, 'step': 4})
            gid4 = info4['ref']['gid']

            # Abrupt process-tree exit (no cooperative stop, no atexit cleanup).
            terminate_tree(pid1)
        finally:
            rendezvous.release_hold(rv_root, 'pre-crash-b5', ready5)
        self.assertTrue(wait_lock_free(rdir, timeout=15),
                        'killed trainer did not release lock\n' + tail_log(rdir))
        time.sleep(0.3)
        sessions_before = log_text(rdir).count('[SESSION] attempt=')
        self.assertEqual(self.status(run_id)['attempt_id'], attempt1)
        time.sleep(0.8)
        self.assertEqual(log_text(rdir).count('[SESSION] attempt='), sessions_before)
        self.assertEqual(self.status(run_id)['attempt_id'], attempt1)
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        self.assertEqual(self.committed(run_id)['ref']['position'], {'epoch': 0, 'step': 4})
        self.assert_no_completion(run_id)

        # Tamper with stale status to claim far-ahead progress and fake counters/record.
        stale = dict(self.status(run_id))
        stale.update({
            'state': 'running', 'epoch': 2, 'batch': 8, 'epochs': 2,
            'global_completed_batches': 16, 'durable_completed_batches': 16,
            'processed_batches_total': 16, 'processed_batches_this_attempt': 16,
            'optimizer_attempts': 99, 'successful_updates': 99, 'remaining_batches': 0,
            'published_completion': True,
            'last_verified_save': {'epoch': 1, 'batch': 8, 'global_completed_batches': 16,
                                   'time': sm.utc_now_iso(), 'gid': 'stale-fake-gid'}})
        sm.write_status(self.runs, run_id, stale)

        # Explicit resume #1: starts at committed boundary 4 despite stale status.
        rendezvous.configure_holds(rv_root, [{
            'name': 'pre-crash-r1-b5', 'run_id': run_id, 'epoch': 0, 'batch': 5,
            'timeout_seconds': 45}])
        resumed1 = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                            '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed1.get('ready'), resumed1)
        self.assertTrue(resumed1.get('resumed'))
        attempt2, pid2 = resumed1['attempt_id'], resumed1['pid']
        self.assertNotEqual(attempt2, attempt1)
        self.local_children.append(pid2)
        P4ResumeIntegrationTests.children.append(pid2)
        ready_r1 = self.wait_hold(rv_root, 'pre-crash-r1-b5', run_id, attempt2, 0, 5, rdir)
        self.assertEqual(ready_r1.get('pid'), pid2)
        try:
            self.assertTrue(wait_metric_batch(rdir, attempt2, 1, 5, timeout=60),
                            'resume #1 never reached batch 5\n' + tail_log(rdir))
            mid = self.status(run_id)
            self.assertEqual(mid['attempt_id'], attempt2)
            self.assertEqual(mid['last_verified_save']['gid'], gid4)
            self.assertEqual((mid['last_verified_save']['epoch'], mid['last_verified_save']['batch']),
                             (0, 4))
            self.assertEqual((mid['optimizer_attempts'], mid['successful_updates']), (1, 1))
            self.assertEqual(mid['durable_completed_batches'], 4)
            self.assertFalse(mid['published_completion'])

            # Block the boundary-8 commit deterministically at the atomic reference switch
            # (a conflicting directory at the fixed <ref>.tmp path), as a full disk or broken
            # mount would, without disturbing the previously committed generation or reference.
            ref_tmp = os.path.join(rdir, 'exports', 'pretrain_real_128.genref.json.tmp')
            os.mkdir(ref_tmp)
        finally:
            rendezvous.release_hold(rv_root, 'pre-crash-r1-b5', ready_r1)
        self.wait_release_passed(rv_root, 'pre-crash-r1-b5', ready_r1, rdir)
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'failed',
                                 timeout=60),
                        'failed save not recorded\n' + tail_log(rdir))
        self.assertTrue(wait_lock_free(rdir, timeout=15))
        failed = self.status(run_id)
        self.assertEqual(failed['attempt_id'], attempt2)
        self.assertTrue(failed.get('error'))
        self.assertFalse(failed['published_completion'])
        self.assertEqual(failed['last_verified_save']['gid'], gid4)
        self.assertEqual((failed['last_verified_save']['epoch'],
                          failed['last_verified_save']['batch']), (0, 4))
        self.assertEqual(failed['durable_completed_batches'], 4)
        self.assertEqual(failed['global_completed_batches'], 8)
        self.assertEqual(failed['processed_batches_total'], 8)
        # Abandoned attempt counters exist only in the failed status, never as durable state.
        self.assertEqual((failed['optimizer_attempts'], failed['successful_updates']), (2, 2))
        info_failed = self.committed(run_id)
        self.assertEqual(info_failed['ref']['gid'], gid4)
        self.assertEqual(info_failed['ref']['position'], {'epoch': 0, 'step': 4})
        self.assertTrue(os.path.isfile(info_failed['w_act']))
        self.assertTrue(os.path.isfile(info_failed['r_act']))
        self.assert_no_completion(run_id)
        seg2 = self.epoch_lines_by_attempt(run_id)[attempt2]
        self.assertEqual(epoch_sig(seg2['lines']), base_lines[4:8])
        seg2_text = '\n'.join(seg2['lines'])
        self.assertIn('[RESUME] verified state loaded', seg2_text)
        self.assertIn('epoch=0, batch-step=4', seg2_text)
        self.assertIn('skipping the first 4 batches', seg2_text)
        self.assertNotIn('[FINAL]', seg2_text)

        # Remove the obstacle; the previous committed generation stayed intact.
        os.rmdir(ref_tmp)
        self.assertEqual(self.committed(run_id)['ref']['gid'], gid4)

        # Explicit resume #2: restores durable counters from the generation and completes.
        rendezvous.configure_holds(rv_root, [])
        resumed2 = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                            '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed2.get('ready'), resumed2)
        self.assertTrue(resumed2.get('resumed'))
        attempt3, pid3 = resumed2['attempt_id'], resumed2['pid']
        self.assertNotEqual(attempt3, attempt2)
        self.local_children.append(pid3)
        P4ResumeIntegrationTests.children.append(pid3)
        self.wait_completed(run_id)
        st = self.status(run_id)
        self.assertEqual(st['attempt_id'], attempt3)
        self.assertEqual(st.get('previous_attempt_id'), attempt2)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (2, 8, 16))
        self.assertEqual(st['durable_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (4, 4))
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['last_verified_save']['epoch'], 1)
        self.assertEqual(st['last_verified_save']['batch'], 8)

        self.compare_final('pre-base', run_id)
        segs = self.epoch_lines_by_attempt(run_id)
        lines3 = segs[attempt3]['lines']
        self.assertTrue(segs[attempt3]['resume'])
        self.assertEqual(epoch_sig(lines3), base_lines[4:])
        seg1_lines = epoch_sig(segs[attempt1]['lines'])
        self.assertEqual(seg1_lines, base_lines[:len(seg1_lines)])
        self.assertGreaterEqual(len(seg1_lines), 5)
        self.assertLessEqual(len(seg1_lines), 7)
        # The durable first four batches plus the final resumed segment reproduce the exact
        # uninterrupted epoch/lr sequence; earlier repeated rows are historical only.
        self.assertEqual(seg1_lines[:4] + epoch_sig(lines3), base_lines)
        seg3_text = '\n'.join(lines3)
        self.assertIn('[RESUME] verified state loaded', seg3_text)
        self.assertIn('epoch=0, batch-step=4', seg3_text)
        self.assertIn('skipping the first 4 batches', seg3_text)
        self.assertEqual(seg3_text.count('[FINAL] completion record published'), 1)

        # Historical metrics stay append-only across attempts, while final durable
        # progress/counters reflect only the plan, not abandoned work.
        rows = metric_rows(rdir)
        self.assertTrue(any(r.get('attempt_id') == attempt1 for r in rows))
        self.assertTrue(any(r.get('attempt_id') == attempt2 for r in rows))
        self.assertTrue(any(r.get('attempt_id') == attempt3 for r in rows))
        self.assertEqual(sum(1 for r in rows if r.get('event') == 'completed'), 1)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual(st['global_completed_batches'], 16)

    # ------------------------------------------------------------ SFT lifecycle
    def test_sft_mid_group_stop_restart_and_no_warm_start_reapply(self):
        run_id = 'sft-life'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'sft-mid-b3', 'run_id': run_id, 'epoch': 0, 'batch': 3,
            'timeout_seconds': 45}])
        started = self.start(sft_start_args(self.runs, run_id, self.sft_data, 'pre-base'),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        base_rdir = self.rdir('pre-base')
        base_weight, _ = output_paths(base_rdir, self.run_meta_json('pre-base'))
        base_sha = sha256(base_weight)
        base_lines = epoch_sig(read_lines(self.rdir('sft-base')))
        run_json_sha = sha256(os.path.join(rdir, 'run.json'))

        ready3 = self.wait_hold(rv_root, 'sft-mid-b3', run_id, attempt1, 0, 3, rdir)
        self.assertEqual(ready3.get('pid'), pid1)
        try:
            row3 = wait_metric_batch(rdir, attempt1, 1, 3, timeout=60)
            self.assertTrue(row3, 'batch 3 metric missing\n' + tail_log(rdir))
            self.assertEqual(row3['batch'], 3)
            self.assertEqual(self.status(run_id)['attempt_id'], attempt1)

            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='sft-mid-pause')
            sm.create_request(rdir, run_id, 'stop', 'att-stale', request_id='sft-stale')
        finally:
            rendezvous.release_hold(rv_root, 'sft-mid-b3', ready3)
        self.wait_release_passed(rv_root, 'sft-mid-b3', ready3, rdir)
        pause_ack = wait_ack_settled(rdir, 'sft-mid-pause', timeout=60)
        self.assertEqual(pause_ack['status'], 'applied', pause_ack)
        self.assertEqual((pause_ack['epoch'], pause_ack['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        stale_ack = wait_ack_settled(rdir, 'sft-stale', timeout=30)
        self.assertEqual(stale_ack['status'], 'rejected')
        self.assertIn('stale', stale_ack['reason'])

        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['pid'], pid1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 4, 4))
        self.assertEqual(st['durable_completed_batches'], 4)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (1, 1))
        gid4 = st['last_verified_save']['gid']
        self.assertFalse(st['published_completion'])
        info4 = self.committed(run_id)
        self.assertEqual(info4['ref'].get('gid'), gid4)
        self.assertEqual(info4['ref']['position'], {'epoch': 0, 'step': 4})
        self.assert_no_completion(run_id)
        self.assertEqual(sha256(base_weight), base_sha)

        seg1 = parse_segments(rdir)[0]
        self.assertEqual(seg1['attempt'], attempt1)
        self.assertEqual(epoch_sig(seg1['lines']), base_lines[:4])
        seg1_text = '\n'.join(seg1['lines'])
        self.assertEqual(seg1_text.count('[BASE] official pretrain base verified'), 1)
        self.assertNotIn('[FINAL]', seg1_text)

        # Stop while paused at the mid-epoch boundary, then tamper status backwards.
        stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                           '--request-id', 'sft-stop-paused', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped.get('while'), 'paused')
        self.assertEqual((stopped['epoch'], stopped['batch']), (0, 4))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped', timeout=30))
        self.assertTrue(wait_lock_free(rdir))
        self.assertFalse(self.status(run_id)['published_completion'])
        self.assert_no_completion(run_id)

        stale = dict(self.status(run_id))
        stale.update({
            'state': 'running', 'epoch': 1, 'batch': 0, 'epochs': 2,
            'global_completed_batches': 0, 'durable_completed_batches': 0,
            'processed_batches_total': 0, 'processed_batches_this_attempt': 0,
            'optimizer_attempts': 0, 'successful_updates': 0, 'remaining_batches': 16,
            'published_completion': True, 'last_verified_save': None})
        stale.pop('paused_at', None)
        stale.pop('stopped_at', None)
        sm.write_status(self.runs, run_id, stale)

        rendezvous.configure_holds(rv_root, [])
        resumed = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                           '--timeout', '150', timeout=180, env_extra=rv_env)
        self.assertTrue(resumed.get('ready'), resumed)
        self.assertTrue(resumed.get('resumed'))
        attempt2, pid2 = resumed['attempt_id'], resumed['pid']
        self.assertNotEqual(attempt2, attempt1)
        self.local_children.append(pid2)
        P4ResumeIntegrationTests.children.append(pid2)
        self.wait_completed(run_id)
        st = self.status(run_id)
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['attempt_id'], attempt2)
        self.assertEqual(st.get('previous_attempt_id'), attempt1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (2, 8, 16))
        self.assertEqual(st['durable_completed_batches'], 16)
        self.assertEqual(st['processed_batches_total'], 16)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (4, 4))
        self.assertTrue(st['published_completion'])
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_json_sha)

        self.compare_final('sft-base', run_id)
        ok, reason, _rec = tu.verify_final_output(
            self.committed(run_id)['weight'], expected_stage='full_sft',
            expected_session_id=run_id)
        self.assertTrue(ok, reason)
        # The certified base and its completion record were never modified.
        self.assertEqual(sha256(base_weight), base_sha)
        self.assertEqual(tu.inspect_completion_record(base_weight, expected_stage='pretrain').state,
                         'valid')

        segs = self.epoch_lines_by_attempt(run_id)
        lines2 = segs[attempt2]['lines']
        self.assertTrue(segs[attempt2]['resume'])
        self.assertEqual(epoch_sig(segs[attempt1]['lines']) + epoch_sig(lines2), base_lines)
        self.assertEqual(epoch_sig(lines2), base_lines[4:])
        text2 = '\n'.join(lines2)
        self.assertIn('[RESUME] verified SFT state loaded', text2)
        self.assertIn('epoch=0, batch-step=4', text2)
        self.assertIn('skipping the first 4 batches', text2)
        # Warm start is never re-applied during managed full resume: the base verification
        # marker appears once, only in the original fresh attempt.
        self.assertNotIn('[BASE]', text2)
        self.assertEqual(log_text(rdir).count(
            '[BASE] official pretrain base verified via completion record'), 1)
        self.assertEqual(text2.count('[FINAL] completion record published'), 1)
        self.assertNotIn('[FINAL]', '\n'.join(segs[attempt1]['lines']))

    def test_pretrain_late_pause_after_batch4_poll_waits_for_next_safe_boundary(self):
        run_id = 'pre-late'
        rv_root, rv_env = self.prepare_rv(run_id, [{
            'name': 'pre-late-b4', 'run_id': run_id, 'epoch': 0, 'batch': 4,
            'timeout_seconds': 45}])
        started = self.start(pretrain_start_args(self.runs, run_id, self.pre_data),
                             env_extra=rv_env)
        attempt1, pid1 = started['attempt_id'], started['pid']
        rdir = self.rdir(run_id)
        base_lines = epoch_sig(read_lines(self.rdir('pre-base')))

        # Hold the worker in on_batch at batch 4, after the final batch-4 safe poll and
        # after the durable metric/status flush, but before the loop applies boundary 4.
        ready4 = self.wait_hold(rv_root, 'pre-late-b4', run_id, attempt1, 0, 4, rdir)
        self.assertEqual(ready4.get('pid'), pid1)
        try:
            row4 = wait_metric_batch(rdir, attempt1, 1, 4, timeout=60)
            self.assertTrue(row4, 'batch 4 metric missing\n' + tail_log(rdir))
            self.assertEqual(row4['batch'], 4)
            st_at4 = self.status(run_id)
            self.assertEqual(st_at4['state'], 'running')
            self.assertEqual(st_at4['attempt_id'], attempt1)
            self.assertNotIn('paused_at', st_at4)
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='late-pause')
            # The worker is still waiting, so the late pause cannot be admitted yet.
            self.assertIsNone(sm.read_ack(rdir, 'late-pause'))
        finally:
            rendezvous.release_hold(rv_root, 'pre-late-b4', ready4)
        self.wait_release_passed(rv_root, 'pre-late-b4', ready4, rdir)

        # The late request skips the already-polled boundary 4 and is admitted before the
        # next safe boundary, so it applies exactly at epoch transition boundary 8.
        ack8 = wait_ack_settled(rdir, 'late-pause', timeout=60)
        self.assertEqual(ack8['status'], 'applied', ack8)
        self.assertEqual(ack8['command'], 'pause')
        self.assertEqual((ack8['epoch'], ack8['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused', timeout=15),
                        self.status(run_id))
        st = self.status(run_id)
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['pid'], pid1)
        self.assertEqual((st['epoch'], st['batch'], st['global_completed_batches']), (1, 8, 8))
        self.assertEqual(st['durable_completed_batches'], 8)
        self.assertEqual((st['optimizer_attempts'], st['successful_updates']), (2, 2))
        self.assertFalse(st['published_completion'])
        self.assertTrue(st.get('paused_at'))
        gid8 = st['last_verified_save']['gid']
        self.assertTrue(gid8)
        info8 = self.committed(run_id)
        self.assertEqual(info8['ref']['gid'], gid8)
        self.assertEqual(info8['ref']['position'], {'epoch': 0, 'step': 8})
        self.assert_no_completion(run_id)
        seg1 = parse_segments(rdir)[0]
        self.assertEqual(seg1['attempt'], attempt1)
        self.assertEqual(len(epoch_sig(seg1['lines'])), 8)
        self.assertEqual(epoch_sig(seg1['lines']), base_lines[:8])

        # Stop while paused at the boundary-8 position: no completion record.
        stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                           '--request-id', 'late-stop', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['command'], 'stop')
        self.assertEqual(stopped.get('while'), 'paused')
        self.assertEqual((stopped['epoch'], stopped['batch']), (0, 8))
        self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped', timeout=30))
        self.assertTrue(wait_lock_free(rdir))
        st = self.status(run_id)
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_verified_save']['gid'], gid8)
        self.assertFalse(st['published_completion'])
        self.assert_no_completion(run_id)
        self.assertIn('[STOP] cooperative stop confirmed', log_text(rdir))


if __name__ == '__main__':
    unittest.main(verbosity=2)
