"""P4.5 focused regressions for optional independent validation.

Unit tests cover overlap rejection and limits, total causal cross-entropy arithmetic on an
unequal-length manual example, genuine end tokens with pad == eos, assistant-only SFT
targets, deterministic preprocessing, eval/no-grad/MoE-aux separation, zero valid targets,
RNG/mode restoration on success and error, frozen validation identity/settings and the
truthful validation metric rows. Integration tests run both trainers through the actual
CLI on tiny deterministic CPU fixtures and prove validation leaves training order, updates,
weights and optimizer state unchanged, including across stop/restart.
اختبارات التحقق المستقل: رفض التداخل، حساب الخسارة السببية، رموز النهاية، وحفظ الحالة.
"""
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
import types
import unittest

import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import trainer.session_manager as sm  # noqa: E402
import trainer.trainer_utils as tu  # noqa: E402
import trainer.validation as tval  # noqa: E402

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


class P4ValidationUnitTests(unittest.TestCase):
    tokenizer = None

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(TOK_PATH)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_val_unit_', dir=ROOT)

    def tearDown(self):
        for _ in range(5):
            shutil.rmtree(self.tmp, ignore_errors=True)
            if not os.path.exists(self.tmp):
                break
            time.sleep(0.2)

    def _path(self, name):
        return os.path.join(self.tmp, name)

    def test_manual_unequal_length_total_causal_ce_and_zero_valid(self):
        # Batch of two sequences with unequal numbers of shifted valid targets (2 and 3).
        logits = torch.tensor([
            [[0.2, -0.4, 1.1, 0.0, 0.5],
             [-0.3, 0.7, 0.1, 0.4, -0.2],
             [1.4, 0.0, -0.5, 0.3, 0.2],
             [0.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.6, -0.1, 0.2, 0.9, -0.5],
             [0.3, 0.4, -0.2, 0.1, 0.8],
             [-0.7, 0.5, 0.6, -0.3, 0.2],
             [0.1, 0.2, 0.3, 0.4, -0.6]],
        ], dtype=torch.float32)
        labels = torch.tensor([
            [-100, 1, 2, -100],
            [-100, 0, 3, 4],
        ], dtype=torch.long)
        # Manual reference: labels[s] is the target predicted by logits[s - 1].
        manual_sum = 0.0
        manual_count = 0
        for b in range(logits.shape[0]):
            for pos in range(1, labels.shape[1]):
                target = int(labels[b, pos].item())
                if target == -100:
                    continue
                row = [float(v) for v in logits[b, pos - 1].tolist()]
                m = max(row)
                log_z = m + math.log(sum(math.exp(v - m) for v in row))
                manual_sum += log_z - row[target]
                manual_count += 1
        self.assertEqual(manual_count, 5)
        loss_sum, count = tval.total_causal_ce(logits, labels)
        self.assertEqual(count, manual_count)
        self.assertAlmostEqual(loss_sum, manual_sum, places=5)
        self.assertAlmostEqual(loss_sum / count, manual_sum / manual_count, places=6)

        # Labels equal to the pad/eos id 0 remain valid shifted targets; only -100 is masked.
        pad_labels = torch.tensor([[-100, 0, 0, -100]], dtype=torch.long)
        pad_logits = torch.zeros(1, 4, 5)
        ps, pc = tval.total_causal_ce(pad_logits, pad_labels)
        self.assertEqual(pc, 2)
        self.assertAlmostEqual(ps, 2.0 * math.log(5.0), places=5)

        # Zero valid targets and too-short sequences return (0.0, 0) explicitly.
        self.assertEqual(tval.total_causal_ce(logits, torch.full_like(labels, -100)), (0.0, 0))
        self.assertEqual(tval.total_causal_ce(logits[:, :1], labels[:, :1]), (0.0, 0))

    def test_pretrain_dataset_preserves_genuine_end_token_when_pad_equals_eos(self):
        tok = self.tokenizer
        self.assertEqual(tok.pad_token_id, tok.eos_token_id)
        self.assertEqual(tok.pad_token_id, 0)
        val_file = self._path('pre_val.jsonl')
        with open(val_file, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'short independent text a'}, ensure_ascii=False) + '\n')
            fh.write(json.dumps({'text': 'a much longer independent validation sentence with extra words'},
                                ensure_ascii=False) + '\n')
        ds = tval.build_validation_dataset('pretrain', val_file, tok, max_length=32)
        self.assertEqual(len(ds), 2)
        assigned = []
        for idx in range(len(ds)):
            input_ids, labels = ds[idx]
            self.assertEqual(tuple(input_ids.shape), (32,))
            valid_idx = (labels != -100).nonzero(as_tuple=False).flatten().tolist()
            self.assertTrue(valid_idx)
            self.assertEqual(valid_idx[0], 0)
            self.assertEqual(valid_idx, list(range(len(valid_idx))))
            last = valid_idx[-1]
            # The genuine end token shares id 0 with padding but stays in the labels.
            self.assertEqual(int(labels[last].item()), tok.eos_token_id)
            self.assertEqual(int(input_ids[-1].item()), tok.pad_token_id)
            self.assertTrue(torch.all(labels[last + 1:] == -100))
            assigned.append(len(valid_idx))
        self.assertLess(assigned[0], assigned[1])
        self.assertLess(assigned[0], 32)
        # Zero logits give CE == log(vocab_size) for every valid shifted target, including eos.
        logits = torch.zeros(1, 32, len(tok))
        _s, count = tval.total_causal_ce(logits, ds[0][1].unsqueeze(0))
        self.assertEqual(count, assigned[0] - 1)
        self.assertAlmostEqual(_s, count * math.log(float(len(tok))), delta=1e-3)

    def test_sft_validation_dataset_assistant_only_deterministic_and_end_token(self):
        tok = self.tokenizer
        self.assertEqual(tok.pad_token_id, tok.eos_token_id)
        instruct_file = self._path('instruct_val.jsonl')
        with open(instruct_file, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({
                'instruction': 'Instruct alpha unique question?',
                'response': 'Reply beta unique answer.'}, ensure_ascii=False) + '\n')
            fh.write(json.dumps({
                'instruction': 'Second gamma question?',
                'response': 'Second delta answer.'}, ensure_ascii=False) + '\n')
        ds = tval.build_validation_dataset('full_sft', instruct_file, tok, max_length=128)
        self.assertIsInstance(ds, tval.DeterministicSFTDataset)
        random.seed(1)
        a_ids, a_lab = ds[0]
        random.seed(999)
        for _ in range(7):
            random.random()
        b_ids, b_lab = ds[0]
        self.assertTrue(torch.equal(a_ids, b_ids))
        self.assertTrue(torch.equal(a_lab, b_lab))
        self.assertEqual(tuple(a_ids.shape), (128,))
        lab_ids = a_lab[a_lab != -100]
        self.assertTrue(len(lab_ids) > 0)
        decoded_labels = tok.decode(lab_ids.tolist())
        self.assertIn('Reply beta unique answer.', decoded_labels)
        self.assertIn('<|im_end|>', decoded_labels)
        self.assertNotIn('Instruct alpha', decoded_labels)
        # Every token before the assistant header target is masked; only assistant targets count.
        bos_id = tok(f'{tok.bos_token}assistant\n', add_special_tokens=False).input_ids
        ids_list = a_ids.tolist()
        header_at = next(i for i in range(len(ids_list) - len(bos_id) + 1)
                         if ids_list[i:i + len(bos_id)] == bos_id)
        header_end = header_at + len(bos_id)
        self.assertTrue(torch.all(a_lab[:header_end] == -100))
        self.assertNotEqual(int(a_lab[header_end].item()), -100)
        eos_id = tok('<|im_end|>\n', add_special_tokens=False).input_ids
        valid_idx = (a_lab != -100).nonzero(as_tuple=False).flatten().tolist()
        last = valid_idx[-1]
        self.assertEqual(a_lab[last - len(eos_id) + 1:last + 1].tolist(), eos_id)
        self.assertTrue(torch.all(a_lab[last + 1:] == -100))
        self.assertTrue(torch.all(a_ids[last + 1:] == tok.pad_token_id))

        conv_file = self._path('conv_val.jsonl')
        rows = [
            {'conversations': [
                {'role': 'system', 'content': 'System secret phrase.'},
                {'role': 'user', 'content': 'User gamma question?'},
                {'role': 'assistant', 'content': 'Assistant epsilon reply.'}]},
            {'conversations': [
                {'role': 'user', 'content': 'Second user question?'},
                {'role': 'assistant', 'content': 'Second assistant answer.'}]},
        ]
        with open(conv_file, 'w', encoding='utf-8') as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        cds = tval.build_validation_dataset('full_sft', conv_file, tok, max_length=128)
        random.seed(1)
        c1_ids, c1_lab = cds[0]
        random.seed(999)
        for _ in range(7):
            random.random()
        c2_ids, c2_lab = cds[0]
        self.assertTrue(torch.equal(c1_ids, c2_ids))
        self.assertTrue(torch.equal(c1_lab, c2_lab))
        c_lab_ids = c1_lab[c1_lab != -100]
        c_decoded = tok.decode(c_lab_ids.tolist())
        self.assertIn('Assistant epsilon reply.', c_decoded)
        self.assertNotIn('User gamma', c_decoded)
        self.assertNotIn('System secret', c_decoded)
        # Conversation schema's rendered prompt ends with the chat end sequence; labels stop
        # there and never extend into padding, even though pad id equals the eos id.
        eos_seq = tok('<|im_end|>\n', add_special_tokens=False).input_ids
        c_valid = (c1_lab != -100).nonzero(as_tuple=False).flatten().tolist()
        c_last = c_valid[-1]
        self.assertEqual(c_valid, list(range(c_valid[0], c_last + 1)))
        self.assertEqual(c1_lab[c_last - len(eos_seq) + 1:c_last + 1].tolist(), eos_seq)
        self.assertTrue(torch.all(c1_lab[c_last + 1:] == -100))
        self.assertTrue(torch.all(c1_ids[c_last + 1:] == tok.pad_token_id))
        self.assertEqual(int((c1_lab == -100).sum()), 128 - len(c_valid))

    def test_shared_epoch_local_validation_schedule_rule(self):
        def simulate(epochs, iters, accumulation_steps, interval,
                     start_epoch=0, completed_step=0):
            positions = []
            for epoch in range(start_epoch, epochs):
                start = completed_step if epoch == start_epoch else 0
                next_due = tval.initial_validation_due(start, interval)
                for step in range(start + 1, iters + 1):
                    safe = tval.is_safe_boundary(step, iters, accumulation_steps)
                    due, next_due = tval.validation_due(
                        epoch, step, epochs, iters, accumulation_steps, interval, next_due)
                    if due:
                        self.assertTrue(safe, (epoch, step))
                        positions.append((epoch + 1, step))
            return positions

        # Due points 3, 6, 9 wait for the first safe boundary at or after each one.
        self.assertEqual(simulate(1, 10, 4, 3), [(1, 4), (1, 8), (1, 10)])
        # Lightweight fixture for the larger schedule: due 500 per epoch -> 504.
        self.assertEqual(simulate(2, 625, 8, 500), [(1, 504), (2, 504), (2, 625)])
        # Multiple due points reached before one safe boundary combine into one event.
        self.assertEqual(simulate(1, 10, 5, 2), [(1, 5), (1, 10)])
        self.assertEqual(simulate(1, 10, 4, 1), [(1, 4), (1, 8), (1, 10)])
        # Aligned intervals and a final partial accumulation group.
        self.assertEqual(simulate(1, 6, 2, 2), [(1, 2), (1, 4), (1, 6)])
        self.assertEqual(simulate(1, 10, 4, 5), [(1, 8), (1, 10)])
        # Unsafe positions never trigger or consume a due point.
        next_due = tval.initial_validation_due(0, 3)
        self.assertEqual(next_due, 3)
        due, next_due = tval.validation_due(0, 3, 1, 10, 4, 3, next_due)
        self.assertFalse(due)
        self.assertEqual(next_due, 3)
        due, next_due = tval.validation_due(0, 4, 1, 10, 4, 3, next_due)
        self.assertTrue(due)
        self.assertEqual(next_due, 6)
        # Restart reconstructs the next due point from the resumed epoch/completed batch;
        # a coalesced evaluation is not repeated and the next due point still fires.
        self.assertEqual(simulate(2, 10, 4, 3, start_epoch=0, completed_step=8),
                         [(1, 10), (2, 4), (2, 8), (2, 10)])
        self.assertEqual(simulate(2, 10, 4, 3, start_epoch=0, completed_step=4),
                         [(1, 8), (1, 10), (2, 4), (2, 8), (2, 10)])
        self.assertEqual(simulate(2, 625, 8, 500, start_epoch=0, completed_step=504),
                         [(2, 504), (2, 625)])
        # Interval 0 is final plan boundary only.
        self.assertEqual(simulate(2, 10, 4, 0), [(2, 10)])
        # The schedule has no save input: forced saves cannot shift due points.
        self.assertEqual(tval.initial_validation_due(8, 0), None)
        self.assertEqual(simulate(1, 10, 4, 3), [(1, 4), (1, 8), (1, 10)])

    def test_evaluate_validation_no_grad_eval_rng_restore_moe_aux_and_zero_targets(self):
        class Out(object):
            def __init__(self, logits, aux):
                self.logits = logits
                self.aux_loss = aux

        class ToyModel(nn.Module):
            def __init__(self, vocab=5):
                super().__init__()
                self.weight = nn.Parameter(
                    torch.arange(vocab * vocab, dtype=torch.float32).reshape(vocab, vocab) / 10.0)
                self.bias = nn.Parameter(torch.linspace(-0.2, 0.2, vocab))
                self.calls = 0
                self.as_tuple = False

            def forward(self, input_ids):
                assert not torch.is_grad_enabled(), 'gradients enabled during validation'
                assert not self.training, 'model not in eval mode during validation'
                self.calls += 1
                logits = torch.nn.functional.embedding(input_ids, self.weight) + self.bias
                aux = torch.tensor(1234.5)
                if self.as_tuple:
                    return (logits, aux)
                return Out(logits, aux)

        class ToyDataset(object):
            def __init__(self, items):
                self.items = items

            def __len__(self):
                return len(self.items)

            def __getitem__(self, idx):
                return self.items[idx]

        items = [
            (torch.tensor([0, 1, 2, 3]), torch.tensor([-100, 1, 2, -100])),
            (torch.tensor([1, 2, 3, 4]), torch.tensor([-100, 0, 3, 4])),
            (torch.tensor([2, 3, 4, 0]), torch.tensor([-100, -100, -100, -100])),
        ]
        model = ToyModel()
        model.train(True)
        torch.manual_seed(11)
        random.seed(22)
        try:
            import numpy as _np
            _np.random.seed(33)
        except Exception:
            _np = None
        before = tu.capture_rng_state()
        res = tval.evaluate_validation(model, ToyDataset(items), 'cpu', batch_size=2)
        self.assertTrue(same_rng(before, tu.capture_rng_state()))
        self.assertTrue(model.training)
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(model.calls, 2)
        manual_sum = 0.0
        manual_count = 0
        with torch.no_grad():
            for input_ids, labels in items:
                logits = torch.nn.functional.embedding(input_ids.unsqueeze(0), model.weight) + model.bias
                for pos in range(1, labels.shape[0]):
                    target = int(labels[pos].item())
                    if target == -100:
                        continue
                    row = [float(v) for v in logits[0, pos - 1].tolist()]
                    m = max(row)
                    log_z = m + math.log(sum(math.exp(v - m) for v in row))
                    manual_sum += log_z - row[target]
                    manual_count += 1
        self.assertEqual(res['valid_target_tokens'], manual_count)
        self.assertEqual(res['samples'], 3)
        self.assertAlmostEqual(res['loss_sum'], manual_sum, places=5)
        self.assertAlmostEqual(res['validation_loss'], manual_sum / manual_count, places=6)
        self.assertLess(res['validation_loss'], 10.0)  # MoE aux 1234.5 stays separate

        # Starting in eval mode restores eval mode; results are deterministic (RNG unchanged).
        model.eval()
        res_eval = tval.evaluate_validation(model, ToyDataset(items), 'cpu', batch_size=2)
        self.assertFalse(model.training)
        self.assertAlmostEqual(res_eval['validation_loss'], res['validation_loss'], places=7)
        # Tuple outputs ignore the auxiliary element too.
        model.as_tuple = True
        model.train(True)
        res_tuple = tval.evaluate_validation(model, ToyDataset(items), 'cpu', batch_size=2)
        self.assertAlmostEqual(res_tuple['validation_loss'], res['validation_loss'], places=6)
        self.assertTrue(model.training)

        # Errors restore prior model mode and RNG state.
        class BoomDataset(object):
            def __init__(self):
                self.hits = 0

            def __len__(self):
                return 2

            def __getitem__(self, idx):
                if idx == 1:
                    raise RuntimeError('synthetic validation failure')
                return items[0]

        model.train(True)
        before_err = tu.capture_rng_state()
        with self.assertRaises(RuntimeError):
            tval.evaluate_validation(model, BoomDataset(), 'cpu', batch_size=1)
        self.assertTrue(model.training)
        self.assertTrue(torch.is_grad_enabled())
        self.assertTrue(same_rng(before_err, tu.capture_rng_state()))
        model.eval()
        before_err2 = tu.capture_rng_state()
        with self.assertRaises(RuntimeError):
            tval.evaluate_validation(model, BoomDataset(), 'cpu', batch_size=1)
        self.assertFalse(model.training)
        self.assertTrue(same_rng(before_err2, tu.capture_rng_state()))

        # Zero valid targets raise explicitly and restore mode/RNG; empty dataset too.
        empty_targets = [(torch.tensor([0, 1, 2, 3]), torch.tensor([-100] * 4))]
        model.train(True)
        before_zero = tu.capture_rng_state()
        with self.assertRaises(ValueError) as cm:
            tval.evaluate_validation(model, ToyDataset(empty_targets), 'cpu', batch_size=2)
        self.assertIn('zero valid', str(cm.exception))
        self.assertTrue(model.training)
        self.assertTrue(same_rng(before_zero, tu.capture_rng_state()))
        with self.assertRaises(ValueError):
            tval.evaluate_validation(model, ToyDataset([]), 'cpu', batch_size=2)
        self.assertTrue(model.training)

    def test_check_validation_data_rejections_overlap_limits_and_identity(self):
        train = self._path('train.jsonl')
        with open(train, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'أول سطر تدريب عن الطقس.'}, ensure_ascii=False) + '\n')
            fh.write(json.dumps(
                {'text': 'Second training line about rivers and mountains.'}) + '\n')
        good = self._path('val_good.jsonl')
        with open(good, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'نص تحقق مستقل تمامًا للطقس اليوم.'},
                                ensure_ascii=False) + '\n')
        identity = tval.check_validation_data(train, good)
        self.assertEqual(identity['path'], os.path.abspath(good))
        self.assertEqual(identity['sha256'], sha256(good))
        self.assertEqual(identity['bytes'], os.path.getsize(good))
        self.assertEqual(identity['rows'], 1)
        check_note = identity['overlap_check']
        self.assertIn('exact normalized', check_note)
        self.assertIn('paraphrases', check_note)
        self.assertIn('not detected', check_note)
        self.assertIsNone(tval.check_validation_data(train, ''))
        self.assertIsNone(tval.check_validation_data(train, None))

        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, self._path('missing.jsonl'))
        self.assertIn('does not exist', str(cm.exception))
        empty = self._path('empty.jsonl')
        open(empty, 'w', encoding='utf-8').close()
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, empty)
        self.assertIn('empty', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, train)
        self.assertIn('training file itself', str(cm.exception))
        identical = self._path('identical.jsonl')
        shutil.copyfile(train, identical)
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, identical)
        self.assertIn('identical to training data', str(cm.exception))
        overlap = self._path('overlap.jsonl')
        with open(overlap, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(
                {'text': '  SECOND   training line about rivers and mountains.  '}) + '\n')
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, overlap)
        self.assertIn('overlaps training data', str(cm.exception))
        # Cross-field overlap between training instruction and validation response.
        train_sft = self._path('train_sft.jsonl')
        with open(train_sft, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({
                'instruction': 'Unique cross field training phrase.',
                'response': 'Training answer other words.'}) + '\n')
        cross = self._path('cross.jsonl')
        with open(cross, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': 'New validation question.',
                                 'response': 'unique CROSS field training PHRASE.'}) + '\n')
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train_sft, cross)
        self.assertIn('overlaps training data', str(cm.exception))

        # Known held-out understanding inputs are rejected, including renamed copies,
        # whitespace/case-normalized copies and user turns in conversation format.
        with open(tval.HELD_OUT_PATH, encoding='utf-8') as fh:
            held_row = json.loads(fh.readline())
        held_q = held_row['instruction']
        held_variants = [
            {'instruction': held_q, 'response': 'answer'},
            {'instruction': '  ' + '   '.join(held_q.split()) + '  ', 'response': 'answer'},
            {'conversations': [
                {'role': 'user', 'content': held_q},
                {'role': 'assistant', 'content': 'answer'}]},
        ]
        for i, row in enumerate(held_variants):
            p = self._path('held_%d.jsonl' % i)
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            with self.assertRaises(ValueError) as cm:
                tval.check_validation_data(train, p)
            self.assertIn('held-out', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, tval.HELD_OUT_PATH)
        self.assertIn('held-out', str(cm.exception))
        custom_held = self._path('held_custom.jsonl')
        with open(custom_held, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': 'Custom held-out question'}) + '\n')
        custom_val = self._path('custom_val.jsonl')
        with open(custom_val, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': ' custom held-out   QUESTION '}) + '\n')
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, custom_val, held_path=custom_held)
        self.assertIn('held-out', str(cm.exception))

        # Limitation: paraphrases are not detected by exact normalized matching.
        paraphrase = self._path('paraphrase.jsonl')
        with open(paraphrase, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'A completely reworded sentence on rivers.'}) + '\n')
        idn2 = tval.check_validation_data(train, paraphrase)
        self.assertEqual(idn2['rows'], 1)
        self.assertIn('paraphrases', idn2['overlap_check'])

    def test_run_meta_records_validation_identity_and_frozen_identity_refuses_changes(self):
        train = self._path('train.jsonl')
        val = self._path('val.jsonl')
        with open(train, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'training data for metadata.'}) + '\n')
        write_pretrain_val(val, n=3)
        val_identity = tval.check_validation_data(train, val)
        self.assertEqual(val_identity['rows'], 3)
        rdir = os.path.join(self.tmp, 'runs', 'frozen-val')
        options = {
            'epochs': 2, 'batch_size': 4, 'learning_rate': 0.0005, 'warmup_ratio': 0.1,
            'device': 'cpu', 'dtype': 'float32', 'num_workers': 0, 'accumulation_steps': 2,
            'grad_clip': 1.0, 'log_interval': 1, 'save_interval': 2, 'hidden_size': 32,
            'num_hidden_layers': 1, 'max_seq_len': 64, 'use_moe': 0, 'seed': 7,
            'data_path': os.path.abspath(train), 'tokenizer_json': os.path.abspath(TOK_JSON),
            'tokenizer_path': os.path.abspath(TOK_PATH), 'save_weight': 'pretrain_real',
            'use_compile': 0, 'use_wandb': False, 'from_weight': 'none',
            'allow_legacy_base': 0, 'legacy_base_sha256': '',
            'val_data_path': os.path.abspath(val), 'eval_interval': EVAL,
            'save_dir': os.path.join(rdir, 'exports'), 'resume_dir': os.path.join(rdir, 'checkpoints'),
            'from_resume': 0, 'overwrite': 0,
        }
        payload = {
            'stage': 'pretrain', 'seed': 7,
            'plan': {'epochs': 2, 'iters_per_epoch': 4, 'eval_interval': EVAL,
                     'validation_enabled': True},
            'trainer_options': options,
            'paths': {'run_dir': rdir, 'inputs': {'val_data_path': os.path.abspath(val)},
                      'outputs': {'exports_dir': os.path.join(rdir, 'exports'),
                                  'checkpoints_dir': os.path.join(rdir, 'checkpoints')}},
            'identities': {
                'data': {'path': os.path.abspath(train), 'sha256': sha256(train),
                         'bytes': os.path.getsize(train), 'rows': 1},
                'tokenizer': {},
                'validation': val_identity},
            'base_selection': None}
        sm.create_run(os.path.join(self.tmp, 'runs'), payload, run_id='frozen-val')

        class Args(object):
            pass

        def make_args(**over):
            a = Args()
            for k, v in options.items():
                setattr(a, k, v)
            for k, v in over.items():
                setattr(a, k, v)
            return a

        self.assertTrue(sm.validate_args_against_run(payload, make_args(), 'pretrain'))
        with self.assertRaises(sm.SessionError) as cm:
            sm.validate_args_against_run(payload, make_args(eval_interval=4), 'pretrain')
        self.assertEqual(cm.exception.code, 5)
        with open(val, 'rb') as fh:
            original = fh.read()
        try:
            with open(val, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(
                    {'text': 'عبارة تحقق جديدة مضافة بعد التجميد.'}, ensure_ascii=False) + '\n')
            with self.assertRaises(sm.SessionError) as cm:
                sm.validate_args_against_run(payload, make_args(), 'pretrain')
            self.assertEqual(cm.exception.code, 5)
            self.assertIn('validation data changed', str(cm.exception))
        finally:
            with open(val, 'wb') as fh:
                fh.write(original)
        self.assertTrue(sm.validate_args_against_run(payload, make_args(), 'pretrain'))

        # run_meta persists the validation identity and interval with the generated state.
        cfg = types.SimpleNamespace(hidden_size=32, num_hidden_layers=1, use_moe=False,
                                    vocab_size=8192, num_attention_heads=8, num_key_value_heads=4)
        ma = types.SimpleNamespace(
            save_weight='pretrain_real', epochs=2, batch_size=4, accumulation_steps=2,
            learning_rate=0.0005, warmup_ratio=0.1, grad_clip=1.0, seed=7, save_interval=2,
            max_seq_len=64, dtype='float32', val_data_path=val, eval_interval=EVAL)
        meta = tu.build_run_meta(cfg, ma, 'pretrain', 4, data_path=train)
        self.assertEqual(meta['validation_data_sha256'], sha256(val))
        self.assertEqual(meta['validation_data_lines'], 3)
        self.assertEqual(meta['eval_interval'], EVAL)
        ma.val_data_path = ''
        ma.eval_interval = 3
        meta_no = tu.build_run_meta(cfg, ma, 'pretrain', 4, data_path=train)
        self.assertNotIn('validation_data_sha256', meta_no)
        self.assertNotIn('eval_interval', meta_no)

    def test_managed_validation_metric_rows_only_at_real_evaluations(self):
        rdir = os.path.join(self.tmp, 'run-val-metrics')
        os.makedirs(rdir)
        s = sm.ManagedSession(rdir, 'run-val-metrics', 'att-1', 'pretrain')
        s.begin_training(2, 4, 0, 0, processed_total=0)
        s.set_validation_status('pending first evaluation')
        s.on_batch(0, 1, 2, 4, loss=2.0, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=False, update_applied=None, boundary=False, log=True)
        s.on_batch(0, 2, 2, 4, loss=1.9, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=True, update_applied=True, boundary=True, log=True)
        rows = metric_rows(rdir)
        self.assertTrue(rows)
        self.assertTrue(all('validation_loss' not in r for r in rows))
        self.assertTrue(all(r.get('event') != 'validation' for r in rows))
        s.set_validation_status('ok', 1.2345)
        s.on_batch(0, 3, 2, 4, loss=1.8, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=True, update_applied=True, boundary=False, log=True)
        s.on_batch(0, 4, 2, 4, loss=1.7, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=True, update_applied=True, boundary=True, log=True)
        rows = metric_rows(rdir)
        val_rows = [r for r in rows if r.get('event') == 'validation']
        self.assertEqual(len(val_rows), 1)
        self.assertAlmostEqual(val_rows[0]['validation_loss'], 1.2345, places=7)
        self.assertEqual(val_rows[0]['validation_status'], 'ok')
        self.assertEqual((val_rows[0]['epoch'], val_rows[0]['batch']), (1, 2))
        # Later training rows never inherit the previous validation value.
        non_val = [r for r in rows if r.get('event') != 'validation']
        self.assertTrue(non_val)
        self.assertTrue(all('validation_loss' not in r for r in non_val))
        self.assertEqual(s.status['validation_loss'], 1.2345)
        # Unavailable status adds no fabricated validation point.
        s2 = sm.ManagedSession(rdir, 'run-val-metrics', 'att-2', 'pretrain')
        s2.begin_training(2, 4, 0, 0, processed_total=0)
        s2.set_validation_status('unavailable (no validation file)')
        self.assertEqual(len([r for r in metric_rows(rdir) if r.get('event') == 'validation']), 1)
        self.assertIsNone(s2.status['validation_loss'])

    def test_atomic_text_replace_retries_transient_windows_sharing_errors(self):
        if os.name != 'nt':
            self.skipTest('Windows sharing-violation retry is Windows-specific')
        path = self._path('ref.json')
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(dst)
            if len(calls) <= 2:
                raise PermissionError(13, 'Access is denied', dst, 5)
            return real_replace(src, dst)

        os.replace = flaky
        try:
            tu.write_atomic_text(path, '{"ok": true}')
        finally:
            os.replace = real_replace
        self.assertEqual(len(calls), 3)
        with open(path, encoding='utf-8') as fh:
            self.assertEqual(fh.read(), '{"ok": true}')
        # Non-transient failures still propagate immediately.
        calls2 = []

        def hard(src, dst):
            calls2.append(dst)
            raise FileNotFoundError(2, 'missing', dst)

        os.replace = hard
        try:
            with self.assertRaises(FileNotFoundError):
                tu.write_atomic_text(self._path('ref2.json'), '{}')
        finally:
            os.replace = real_replace
        self.assertEqual(len(calls2), 1)

    def test_cli_start_rejects_invalid_validation_before_writes(self):
        data = self._path('data.jsonl')
        with open(data, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'unique training content for cli rejection.'}) + '\n')
        identical = self._path('identical.jsonl')
        shutil.copyfile(data, identical)
        overlap = self._path('overlap.jsonl')
        with open(overlap, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'UNIQUE training content for cli rejection.'}) + '\n')
        with open(tval.HELD_OUT_PATH, encoding='utf-8') as fh:
            held_q = json.loads(fh.readline())['instruction']
        held = self._path('held.jsonl')
        with open(held, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': held_q, 'response': 'answer'},
                                ensure_ascii=False) + '\n')
        runs = self._path('runs')
        cases = [
            ('same', data, 'training file itself'),
            ('identical', identical, 'identical to training data'),
            ('overlap', overlap, 'overlaps training data'),
            ('held', held, 'held-out'),
            ('missing', self._path('missing.jsonl'), 'does not exist'),
        ]
        for rid, val_path, needle in cases:
            p = cli(self.tmp, 'start', '--runs-root', runs, '--stage', 'pretrain',
                    '--run-id', rid, '--data-path', data,
                    '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                    '--hidden-size', '32', '--num-hidden-layers', '1', '--max-seq-len', '64',
                    '--batch-size', '4', '--epochs', '1', '--accumulation-steps', '2',
                    '--save-interval', '2', '--log-interval', '1', '--device', 'cpu',
                    '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
                    '--val-data-path', val_path, '--eval-interval', '2', timeout=30)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn(needle, p.stdout)
            self.assertFalse(os.path.exists(os.path.join(runs, rid)))
        p = cli(self.tmp, 'start', '--runs-root', runs, '--stage', 'pretrain',
                '--run-id', 'negative', '--data-path', data,
                '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                '--hidden-size', '32', '--num-hidden-layers', '1', '--max-seq-len', '64',
                '--batch-size', '4', '--epochs', '1', '--accumulation-steps', '2',
                '--save-interval', '2', '--log-interval', '1', '--device', 'cpu',
                '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
                '--eval-interval', '-1', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('eval-interval', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(runs, 'negative')))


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


class P4ValidationIntegrationTests(unittest.TestCase):
    tmp = None
    runs = None
    children = []
    pre_train = None
    pre_val = None
    sft_train = None
    sft_val = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='p4_validation_', dir=ROOT)
        cls.runs = os.path.join(cls.tmp, 'runs')
        cls.children = []
        try:
            cls.pre_train = os.path.join(cls.tmp, 'pretrain_train.jsonl')
            cls.pre_val = os.path.join(cls.tmp, 'pretrain_val.jsonl')
            cls.sft_train = os.path.join(cls.tmp, 'sft_train.jsonl')
            cls.sft_val = os.path.join(cls.tmp, 'sft_val.jsonl')
            write_pretrain_train(cls.pre_train, 16)
            write_pretrain_val(cls.pre_val, 3)
            write_sft_train(cls.sft_train, 16)
            write_sft_val(cls.sft_val, 3)
            p = cli_json(cls.tmp, *pretrain_start_args(
                cls.runs, 'pre-base', cls.pre_train, epochs=1), timeout=120)
            assert p.get('ready') is True, p
            if p.get('pid'):
                cls.children.append(p['pid'])
            ok = wait_for(lambda: read_status(cls.runs, 'pre-base').get('state') == 'completed',
                          timeout=120)
            rdir = os.path.join(cls.runs, 'pre-base')
            assert ok, 'pre-base incomplete\n%s\n%s' % (read_status(cls.runs, 'pre-base'), tail_log(rdir))
            assert wait_lock_free(rdir, timeout=15), 'pre-base lock stuck'
            run = sm.read_json(os.path.join(rdir, 'run.json'))
            weight, _resume = output_paths(rdir, run)
            good, reason, _rec = tu.verify_final_output(
                weight, expected_stage='pretrain', expected_session_id='pre-base')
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

    def start(self, args, timeout=120):
        p = cli_json(self.tmp, *args, timeout=timeout)
        self.assertTrue(p.get('ready'), p)
        pid = p.get('pid')
        if pid:
            self.local_children.append(pid)
            P4ValidationIntegrationTests.children.append(pid)
        return p

    def rdir(self, run_id):
        return os.path.join(self.runs, run_id)

    def status(self, run_id):
        return read_status(self.runs, run_id)

    def run_meta_json(self, run_id):
        return sm.read_json(os.path.join(self.rdir(run_id), 'run.json'))

    def committed(self, run_id):
        return load_payload(self.rdir(run_id), self.run_meta_json(run_id))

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
        self.assertFalse(tu.verify_final_output(weight)[0])

    def compare_training_state(self, base_id, var_id):
        base = self.committed(base_id)
        var = self.committed(var_id)
        bp, vp = base['payload'], var['payload']
        for key in ('epoch', 'step', 'world_size', 'format', 'session_counters'):
            self.assertEqual(bp.get(key), vp.get(key), key)
        for key in ('model', 'optimizer', 'scaler', 'param_trace', 'rng_state'):
            diff = nested_diff(bp.get(key), vp.get(key), key)
            self.assertIsNone(diff, diff)
        bm = {k: v for k, v in (bp.get('run_meta') or {}).items()
              if k not in ('session_id', 'validation_data_sha256', 'validation_data_lines',
                           'eval_interval')}
        vm = {k: v for k, v in (vp.get('run_meta') or {}).items()
              if k not in ('session_id', 'validation_data_sha256', 'validation_data_lines',
                           'eval_interval')}
        self.assertIsNone(nested_diff(bm, vm, 'run_meta'))
        b_lines = training_sig(read_lines(self.rdir(base_id)))
        v_lines = training_sig(read_lines(self.rdir(var_id)))
        self.assertEqual(len(b_lines), TOTAL)
        self.assertEqual(b_lines, v_lines)
        self.assertEqual(base['payload']['session_counters'],
                         {'optimizer_attempts': TOTAL // ACCUM,
                          'successful_updates': TOTAL // ACCUM})

    def assert_logged_validation_positions(self, run_id, expected):
        self.wait_completed(run_id)
        st = self.status(run_id)
        events = val_log_events(read_lines(self.rdir(run_id)))
        self.assertEqual([(e['epoch'], e['batch']) for e in events], expected)
        for ev in events:
            self.assertGreater(ev['valid_targets'], 0)
            self.assertTrue(math.isfinite(ev['loss']) and ev['loss'] > 0)
        rows = metric_rows(self.rdir(run_id))
        val_rows = [r for r in rows if r.get('event') == 'validation']
        self.assertEqual([(r['epoch'], r['batch']) for r in val_rows], expected)
        for row in val_rows:
            self.assertEqual(row['validation_status'], 'ok')
            self.assertTrue(math.isfinite(row['validation_loss'])
                            and row['validation_loss'] > 0)
        non_val = [r for r in rows if r.get('event') != 'validation']
        self.assertTrue(non_val)
        self.assertTrue(all('validation_loss' not in r for r in non_val))
        self.assertAlmostEqual(st['validation_loss'], events[-1]['loss'], places=5)
        self.assertTrue(st['published_completion'])
        return st

    def test_validation_interval_waits_for_first_safe_boundary_both_trainers(self):
        pre_data = os.path.join(self.tmp, 'pretrain40.jsonl')
        write_pretrain_train(pre_data, 40)
        self.start(pretrain_start_args(self.runs, 'pre-int3', pre_data,
                                       val=self.pre_val, eval_interval=3, epochs=1,
                                       accumulation=4))
        self.assert_logged_validation_positions('pre-int3', [(1, 4), (1, 8), (1, 10)])
        sft_data = os.path.join(self.tmp, 'sft40.jsonl')
        write_sft_train(sft_data, 40)
        self.start(sft_start_args(self.runs, 'sft-int3', sft_data, 'pre-base',
                                  val=self.sft_val, eval_interval=3, epochs=1,
                                  accumulation=4))
        self.assert_logged_validation_positions('sft-int3', [(1, 4), (1, 8), (1, 10)])

    def test_validation_interval_zero_is_final_only_both_trainers(self):
        pre_data = os.path.join(self.tmp, 'pretrain16.jsonl')
        write_pretrain_train(pre_data, 16)
        self.start(pretrain_start_args(self.runs, 'pre-int0', pre_data,
                                       val=self.pre_val, eval_interval=0, epochs=1,
                                       accumulation=2))
        self.assert_logged_validation_positions('pre-int0', [(1, 4)])
        sft_data = os.path.join(self.tmp, 'sft16.jsonl')
        write_sft_train(sft_data, 16)
        self.start(sft_start_args(self.runs, 'sft-int0', sft_data, 'pre-base',
                                  val=self.sft_val, eval_interval=0, epochs=1,
                                  accumulation=2))
        self.assert_logged_validation_positions('sft-int0', [(1, 4)])

    def test_pretrain_validation_equivalence_boundaries_and_unavailable(self):
        self.start(pretrain_start_args(self.runs, 'pre-noval', self.pre_train))
        self.wait_completed('pre-noval')
        valrun = self.start(pretrain_start_args(self.runs, 'pre-val', self.pre_train,
                                                val=self.pre_val, eval_interval=EVAL))
        self.assertTrue(valrun.get('ready'), valrun)
        self.wait_completed('pre-val')

        self.compare_training_state('pre-noval', 'pre-val')
        nv_st = self.status('pre-noval')
        v_st = self.status('pre-val')
        for key in ('epoch', 'batch', 'epochs', 'total_batches', 'global_completed_batches',
                    'durable_completed_batches', 'processed_batches_total',
                    'optimizer_attempts', 'successful_updates', 'remaining_batches',
                    'published_completion'):
            self.assertEqual(nv_st.get(key), v_st.get(key), key)
        self.assertEqual((v_st['epoch'], v_st['batch'],
                          v_st['global_completed_batches']), (EPOCHS, ITERS, TOTAL))
        self.assertTrue(v_st['published_completion'])
        self.assertEqual(v_st['processed_batches_total'], TOTAL)

        # No validation file: explicitly unavailable and never a fabricated curve.
        self.assertEqual(nv_st['validation_status'], 'unavailable (no validation file)')
        self.assertIsNone(nv_st['validation_loss'])
        nv_lines = read_lines(self.rdir('pre-noval'))
        self.assertIn('[VAL] unavailable (no validation file)', log_text(self.rdir('pre-noval')))
        self.assertEqual(val_log_events(nv_lines), [])
        nv_rows = metric_rows(self.rdir('pre-noval'))
        self.assertTrue(nv_rows)
        self.assertTrue(all('validation_loss' not in r for r in nv_rows))
        self.assertTrue(all(r.get('event') != 'validation' for r in nv_rows))
        nv_run = self.run_meta_json('pre-noval')
        self.assertFalse(nv_run['plan']['validation_enabled'])
        self.assertEqual(nv_run['plan']['eval_interval'], 0)
        self.assertIsNone(nv_run['identities']['validation'])
        nv_meta = self.committed('pre-noval')['payload']['run_meta']
        self.assertNotIn('validation_data_sha256', nv_meta)
        self.assertNotIn('eval_interval', nv_meta)

        # Independent validation: identity, settings, safe-boundary evaluations and final boundary.
        val_run = self.run_meta_json('pre-val')
        self.assertTrue(val_run['plan']['validation_enabled'])
        self.assertEqual(val_run['plan']['eval_interval'], EVAL)
        self.assertEqual(val_run['trainer_options']['eval_interval'], EVAL)
        self.assertEqual(val_run['trainer_options']['val_data_path'], os.path.abspath(self.pre_val))
        vid = val_run['identities']['validation']
        self.assertEqual(vid['path'], os.path.abspath(self.pre_val))
        self.assertEqual(vid['sha256'], sha256(self.pre_val))
        self.assertEqual(vid['bytes'], os.path.getsize(self.pre_val))
        self.assertEqual(vid['rows'], 3)
        self.assertIn('paraphrases', vid['overlap_check'])
        self.assertEqual(v_st['validation_status'], 'ok')
        self.assertIsInstance(v_st['validation_loss'], float)
        self.assertTrue(math.isfinite(v_st['validation_loss']) and v_st['validation_loss'] > 0)
        v_lines = read_lines(self.rdir('pre-val'))
        self.assertIn('[VAL] independent validation enabled', log_text(self.rdir('pre-val')))
        events = val_log_events(v_lines)
        pairs = expected_boundaries()
        self.assertEqual([(e['epoch'], e['batch']) for e in events], pairs)
        self.assertEqual(len(pairs), TOTAL // EVAL)
        self.assertEqual((events[-1]['epoch'], events[-1]['epochs'],
                          events[-1]['batch'], events[-1]['iters']), (EPOCHS, EPOCHS, ITERS, ITERS))
        for ev in events:
            self.assertGreater(ev['valid_targets'], 0)
            self.assertTrue(math.isfinite(ev['loss']) and ev['loss'] > 0)
        self.assertAlmostEqual(v_st['validation_loss'], events[-1]['loss'], places=5)
        rows = metric_rows(self.rdir('pre-val'))
        val_rows = [r for r in rows if r.get('event') == 'validation']
        self.assertEqual([(r['epoch'], r['batch']) for r in val_rows], pairs)
        for r in val_rows:
            self.assertAlmostEqual(r['validation_loss'], r['validation_loss'])
            self.assertEqual(r['validation_status'], 'ok')
        non_val = [r for r in rows if r.get('event') != 'validation']
        self.assertTrue(non_val)
        self.assertTrue(all('validation_loss' not in r for r in non_val))
        self.assertEqual(sum(1 for r in rows if r.get('event') == 'completed'), 1)

        # Validation identity/settings travel with the final verified record.
        meta = self.committed('pre-val')['payload']['run_meta']
        self.assertEqual(meta['validation_data_sha256'], sha256(self.pre_val))
        self.assertEqual(meta['validation_data_lines'], 3)
        self.assertEqual(meta['eval_interval'], EVAL)
        weight, _resume = output_paths(self.rdir('pre-val'), val_run)
        ok, reason, rec = tu.verify_final_output(
            weight, expected_stage='pretrain', expected_session_id='pre-val')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['run_meta']['validation_data_sha256'], sha256(self.pre_val))
        self.assertEqual(rec['run_meta']['eval_interval'], EVAL)

    def test_sft_validation_equivalence_restart_consistency_and_final_record(self):
        self.start(sft_start_args(self.runs, 'sft-noval', self.sft_train, 'pre-base'))
        self.wait_completed('sft-noval')
        with open(self.sft_val, 'rb') as fh:
            original_val = fh.read()
        run_id = 'sft-val'
        try:
            started = self.start(sft_start_args(self.runs, run_id, self.sft_train, 'pre-base',
                                                val=self.sft_val, eval_interval=EVAL))
            attempt1, pid1 = started['attempt_id'], started['pid']
            rdir = self.rdir(run_id)
            run_json_sha = sha256(os.path.join(rdir, 'run.json'))
            row1 = wait_metric_batch(rdir, attempt1, 1, 1, timeout=60)
            self.assertTrue(row1, 'batch 1 metric missing\n' + tail_log(rdir))
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='val-pause')
            ack = wait_ack_settled(rdir, 'val-pause', timeout=60)
            self.assertEqual(ack['status'], 'applied', ack)
            pause_epoch = int(ack['epoch'])
            pause_batch = int(ack['batch'])
            self.assertEqual(pause_batch % ACCUM, 0)
            global_pause = pause_epoch * ITERS + pause_batch
            self.assertLess(global_pause, TOTAL)
            self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused',
                                     timeout=15), self.status(run_id))
            paused_st = self.status(run_id)
            self.assertEqual(paused_st['attempt_id'], attempt1)
            self.assertEqual(paused_st['pid'], pid1)
            self.assertTrue(paused_st['last_verified_save']['gid'])
            gid_paused = paused_st['last_verified_save']['gid']
            self.assertEqual(self.committed(run_id)['ref']['gid'], gid_paused)
            self.assertEqual(paused_st['last_verified_save']['epoch'], pause_epoch)
            self.assertEqual(paused_st['last_verified_save']['batch'], pause_batch)
            self.assertFalse(paused_st['published_completion'])
            self.assert_no_completion(run_id)
            pairs = expected_boundaries()
            completed_evals = pairs[:global_pause // EVAL]
            self.assertTrue(completed_evals)
            rows = metric_rows(rdir)
            val_rows = [r for r in rows if r.get('event') == 'validation']
            self.assertEqual([(r['epoch'], r['batch']) for r in val_rows], completed_evals)
            self.assertEqual([(e['epoch'], e['batch']) for e in val_log_events(read_lines(rdir))],
                             completed_evals)
            self.assertTrue(paused_st['validation_loss'] > 0)

            # Stop while paused; stopping holds at the last verified boundary and never
            # publishes a completion record.
            stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                               '--request-id', 'val-stop', '--timeout', '45', timeout=90)
            self.assertEqual(stopped['status'], 'applied', stopped)
            self.assertEqual(stopped.get('while'), 'paused')
            self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped',
                                     timeout=30))
            self.assertTrue(wait_lock_free(rdir, timeout=15))
            self.assert_no_completion(run_id)
            stopped_st = self.status(run_id)
            self.assertEqual(stopped_st['attempt_id'], attempt1)
            self.assertEqual(stopped_st['last_verified_save']['gid'], gid_paused)
            self.assertEqual(self.committed(run_id)['ref']['gid'], gid_paused)

            # Changing validation data across restart is refused before any update or write.
            with open(self.sft_val, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({
                    'instruction': 'Appended validation probe after stop.',
                    'response': 'Appended validation answer after stop.'}) + '\n')
            refused = cli(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                          '--timeout', '60', timeout=120)
            self.assertNotEqual(refused.returncode, 0, refused.stdout)
            self.assertIn('validation data changed', refused.stdout)
            after_refuse = self.status(run_id)
            self.assertEqual(after_refuse['state'], 'stopped')
            self.assertEqual(after_refuse['attempt_id'], attempt1)
            self.assertEqual(after_refuse['last_verified_save']['gid'], gid_paused)
            self.assertTrue(wait_lock_free(rdir, timeout=15))
            self.assertEqual(self.committed(run_id)['ref']['gid'], gid_paused)
            self.assertEqual([(r['epoch'], r['batch']) for r in metric_rows(rdir)
                              if r.get('event') == 'validation'], completed_evals)
            self.assertEqual(metric_rows(rdir), rows)
            self.assert_no_completion(run_id)

            # Restoring the exact validation file lets a fresh process resume to completion.
            with open(self.sft_val, 'wb') as fh:
                fh.write(original_val)
            resumed = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                               '--timeout', '150', timeout=180)
            self.assertTrue(resumed.get('ready'), resumed)
            self.assertTrue(resumed.get('resumed'))
            attempt2, pid2 = resumed['attempt_id'], resumed['pid']
            self.assertNotEqual(attempt2, attempt1)
            self.local_children.append(pid2)
            P4ValidationIntegrationTests.children.append(pid2)
            self.wait_completed(run_id)
            st = self.status(run_id)
            self.assertEqual(st['state'], 'completed')
            self.assertEqual(st['attempt_id'], attempt2)
            self.assertEqual(st.get('previous_attempt_id'), attempt1)
            self.assertEqual((st['epoch'], st['batch'],
                              st['global_completed_batches']), (EPOCHS, ITERS, TOTAL))
            self.assertEqual((st['optimizer_attempts'], st['successful_updates']),
                             (TOTAL // ACCUM, TOTAL // ACCUM))
            self.assertTrue(st['published_completion'])
            self.assertEqual(st['validation_status'], 'ok')
            self.assertTrue(math.isfinite(st['validation_loss']) and st['validation_loss'] > 0)
            self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_json_sha)

            self.compare_training_state('sft-noval', run_id)
            run_json = self.run_meta_json(run_id)
            vid = run_json['identities']['validation']
            self.assertEqual(vid['sha256'], sha256(self.sft_val))
            self.assertEqual(vid['bytes'], os.path.getsize(self.sft_val))
            self.assertEqual(vid['rows'], 3)
            self.assertEqual(run_json['plan']['eval_interval'], EVAL)
            self.assertEqual(run_json['trainer_options']['eval_interval'], EVAL)
            events = val_log_events(read_lines(rdir))
            self.assertEqual([(e['epoch'], e['batch']) for e in events], pairs)
            rows_final = metric_rows(rdir)
            val_rows_final = [r for r in rows_final if r.get('event') == 'validation']
            self.assertEqual([(r['epoch'], r['batch']) for r in val_rows_final], pairs)
            self.assertAlmostEqual(st['validation_loss'], events[-1]['loss'], places=5)
            non_val = [r for r in rows_final if r.get('event') != 'validation']
            self.assertTrue(all('validation_loss' not in r for r in non_val))
            self.assertEqual(sum(1 for r in rows_final if r.get('event') == 'completed'), 1)

            meta = self.committed(run_id)['payload']['run_meta']
            self.assertEqual(meta['validation_data_sha256'], sha256(self.sft_val))
            self.assertEqual(meta['validation_data_lines'], 3)
            self.assertEqual(meta['eval_interval'], EVAL)
            weight, _resume = output_paths(rdir, run_json)
            ok, reason, rec = tu.verify_final_output(
                weight, expected_stage='full_sft', expected_session_id=run_id)
            self.assertTrue(ok, reason)
            self.assertEqual(rec['run_meta']['validation_data_sha256'], sha256(self.sft_val))
            self.assertEqual(rec['run_meta']['validation_data_lines'], 3)
            self.assertEqual(rec['run_meta']['eval_interval'], EVAL)
        finally:
            with open(self.sft_val, 'wb') as fh:
                fh.write(original_val)


if __name__ == '__main__':
    unittest.main(verbosity=2)
