"""Focused regression tests for the P1-P3 review corrections.

Every fixture is a small real CPU model (WameedForCausalLM) written under a unique
task-owned directory inside the checkout; no real artifacts, out/, checkpoints/ or
network are touched. Each class covers one numbered correction and is self-contained.
"""
import os
import sys
import json
import time
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedConfig, WameedForCausalLM

PY = sys.executable
MODEL_DIR = os.path.join(ROOT, 'model')
TMP_ROOT = os.path.join(ROOT, '.corr_tmp')
_REAL_OUT = os.path.join(ROOT, 'out')
_REAL_CKPT = os.path.join(ROOT, 'checkpoints')
_SNAP = {}


def _listing(path):
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


def setUpModule():
    os.makedirs(TMP_ROOT, exist_ok=True)
    _SNAP['out'] = _listing(_REAL_OUT)
    _SNAP['checkpoints'] = _listing(_REAL_CKPT)


def tearDownModule():
    assert _listing(_REAL_OUT) == _SNAP['out'], 'test wrote to real out/'
    assert _listing(_REAL_CKPT) == _SNAP['checkpoints'], 'test wrote to real checkpoints/'
    shutil.rmtree(TMP_ROOT, ignore_errors=True)


def tiny_model(seed, hidden=32, layers=1, heads=4, kv=2, vocab=64):
    torch.manual_seed(seed)
    cfg = WameedConfig(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                       num_key_value_heads=kv, vocab_size=vocab, use_moe=False)
    return WameedForCausalLM(cfg)


def tiny_meta(stage='pretrain', session_id='sessA', E=1, B=2, hidden=32, vocab=64,
              layers=1, heads=4, kv=2, weight='w'):
    return {
        'stage': stage, 'save_weight': weight, 'hidden_size': hidden,
        'num_hidden_layers': layers, 'use_moe': False, 'vocab_size': vocab,
        'num_attention_heads': heads, 'num_key_value_heads': kv, 'max_seq_len': 16,
        'epochs': E, 'batch_size': 1, 'accumulation_steps': 1, 'learning_rate': 1e-3,
        'seed': 42, 'save_interval': 1, 'iters_per_epoch': B, 'total_steps': E * B,
        'session_id': session_id,
    }


def build_pair(seed, meta, step=None):
    model = tiny_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                       heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'],
                       vocab=meta['vocab_size'])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    if step is None:
        step = int(meta['iters_per_epoch'])
    return tu.make_pair_payloads(model, opt, None, 0, step, meta)


def sha(path):
    return tu.sha256_file(path)


def ref_paths(wpath):
    ref = json.loads(open(tu._ref_path(wpath), encoding='utf-8').read())
    base = os.path.dirname(os.path.abspath(tu._ref_path(wpath)))
    return (os.path.join(base, ref['weight']['relpath']),
            os.path.join(base, ref['resume']['relpath']), ref)


def publish_pair(tmp, weight, session, stage='pretrain', seed=1, E=1, B=2, hidden=32):
    meta = tiny_meta(stage=stage, session_id=session, E=E, B=B, hidden=hidden, weight=weight)
    wpath = os.path.join(tmp, 'out', '%s_%d.pth' % (weight, hidden))
    rpath = os.path.join(tmp, 'ckp', '%s_%d_resume.pth' % (weight, hidden))
    wobj, rdata = build_pair(seed, meta)
    tu.commit_generation(wpath, rpath, wobj, rdata)
    tu.publish_final_output(wpath, rpath, meta, stage=stage, session_id=session)
    return wpath, rpath, meta, wobj


class Item1OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i1_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)

    # ---- directory-wide deletion bug ----
    def _assert_other_target_preserved(self, first, second):
        t = self.tmp
        sentinel = os.path.join(t, 'out', 'foreign.gen.sentinel.pth')
        with open(sentinel, 'wb') as f:
            f.write(b'FOREIGN-SENTINEL-BYTES')
        # save the first target completely
        w1, r1, m1, obj1 = publish_pair(t, first, 'sess-' + first,
                                        stage='pretrain' if first.startswith('pretrain') else 'full_sft')
        gw1, gr1, _ = ref_paths(w1)
        gen_bytes = {p: open(p, 'rb').read() for p in (gw1, gr1)}
        # save the second target into the SAME output and resume dirs (two sequential saves)
        w2, r2, m2, _ = publish_pair(t, second, 'sess-' + second,
                                     stage='pretrain' if second.startswith('pretrain') else 'full_sft',
                                     seed=7)
        meta2 = tiny_meta(stage=m2['stage'], session_id='sess-' + second, weight=second)
        wobj, rdata = build_pair(8, meta2, step=2)
        tu.commit_generation(w2, r2, wobj, rdata)
        self.assertEqual(open(sentinel, 'rb').read(), b'FOREIGN-SENTINEL-BYTES',
                         'foreign generation-named file must survive another target save')
        for p, b in gen_bytes.items():
            self.assertTrue(os.path.exists(p), 'generation file of %s was deleted: %s' % (first, p))
            self.assertEqual(open(p, 'rb').read(), b, 'generation bytes changed: %s' % p)
        ok, reason, _ = tu.verify_final_output(w1, expected_stage=m1['stage'])
        self.assertTrue(ok, 'first target lost verification: %s' % reason)
        loaded = torch.load(ref_paths(w1)[0], map_location='cpu', weights_only=True)
        for k, v in obj1.items():
            self.assertTrue(torch.equal(loaded[k], v), 'reload differs on %s' % k)

    def test_saving_other_target_preserves_certified_pair_and_foreign_file(self):
        self._assert_other_target_preserved('pretrain_real', 'full_sft')

    def test_both_save_orders_preserve_pairs(self):
        self._assert_other_target_preserved('full_sft', 'pretrain_real')

    def test_overlapping_prefix_targets_preserve_each_other(self):
        t = self.tmp
        w3, r3, m3, _ = publish_pair(t, 'model_38', 'sess38', stage='pretrain', seed=1)
        gw3, gr3, _ = ref_paths(w3)
        b3 = {p: open(p, 'rb').read() for p in (gw3, gr3)}
        w384, r384, m384, _ = publish_pair(t, 'model_384', 'sess384', stage='pretrain', seed=2)
        for p, b in b3.items():
            self.assertTrue(os.path.exists(p), 'overlapping-prefix generation deleted: %s' % p)
            self.assertEqual(open(p, 'rb').read(), b)
        ok, reason, _ = tu.verify_final_output(w3)
        self.assertTrue(ok, reason)

    def test_interrupted_save_preserves_pair_and_sentinel_then_prune_keeps_previous(self):
        t = self.tmp
        w, r, m, _ = publish_pair(t, 'pretrain_real', 'sessA', stage='pretrain', seed=1)
        gw_prev, gr_prev, prev_ref = ref_paths(w)
        sentinel = os.path.join(t, 'out', 'foreign.gen.sentinel.pth')
        with open(sentinel, 'wb') as f:
            f.write(b'S')
        prev_bytes = {p: open(p, 'rb').read() for p in (gw_prev, gr_prev)}
        meta_mid = tiny_meta(stage='pretrain', session_id='sessA', weight='pretrain_real')
        wobj, rdata = build_pair(9, meta_mid, step=2)
        tu._COMMIT_HOOK['fail_after'] = 1
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(w, r, wobj, rdata)
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        ok, reason, _ = tu.verify_final_output(w)
        self.assertTrue(ok, 'interrupted save broke the previous certified pair: %s' % reason)
        for p, b in prev_bytes.items():
            self.assertEqual(open(p, 'rb').read(), b)
        self.assertEqual(open(sentinel, 'rb').read(), b'S')
        # a later successful terminal commit by the same session keeps the preceding pair
        wobj2, rdata2 = build_pair(10, meta_mid, step=2)
        tu.commit_generation(w, r, wobj2, rdata2)
        for p, b in prev_bytes.items():
            self.assertTrue(os.path.exists(p), 'preceding recoverable pair deleted: %s' % p)
            self.assertEqual(open(p, 'rb').read(), b)
        self.assertEqual(open(sentinel, 'rb').read(), b'S')

    # ---- lock ownership ----
    def test_live_owner_lock_not_stolen_after_301_seconds(self):
        w = os.path.join(self.tmp, 'out', 'lock_384.pth')
        lp = tu._acquire_lock(w, timeout=1.0)
        try:
            old = time.time() - 301
            os.utime(lp, (old, old))
            before = open(lp, 'rb').read()
            with self.assertRaises(tu.ResumeError) as ctx:
                tu._acquire_lock(w, timeout=0.3)
            self.assertEqual(ctx.exception.code, 10)
            self.assertTrue(os.path.exists(lp), 'live lock must not be removed')
            self.assertEqual(open(lp, 'rb').read(), before)
        finally:
            self.assertTrue(tu._release_lock(lp))

    def test_only_owner_may_release_lock(self):
        w = os.path.join(self.tmp, 'out', 'lock2_384.pth')
        lp = tu._acquire_lock(w, timeout=1.0)
        before = open(lp, 'rb').read()
        # a wrong token or a foreign process must not remove it
        self.assertFalse(tu._release_lock(lp, token='not-the-owner'))
        self.assertTrue(os.path.exists(lp))
        script = os.path.join(self.tmp, 'foreign_release.py')
        with open(script, 'w', encoding='utf-8') as f:
            f.write('import sys\nsys.path.insert(0, %r)\nimport trainer.trainer_utils as tu\n'
                    'print(tu._release_lock(%r))\n' % (ROOT, lp))
        p = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=120)
        self.assertEqual(p.stdout.strip(), 'False')
        self.assertEqual(open(lp, 'rb').read(), before)
        self.assertTrue(tu._release_lock(lp))
        self.assertFalse(os.path.exists(lp))

    def test_live_foreign_owner_keeps_lock(self):
        w = os.path.join(self.tmp, 'out', 'lock3_384.pth')
        script = os.path.join(self.tmp, 'hold_lock.py')
        with open(script, 'w', encoding='utf-8') as f:
            f.write('import sys, time\nsys.path.insert(0, %r)\nimport trainer.trainer_utils as tu\n'
                    'lp = tu._acquire_lock(%r, timeout=2.0)\nprint("LOCKED", flush=True)\n'
                    'time.sleep(1.5)\ntu._release_lock(lp)\n' % (ROOT, w))
        p = subprocess.Popen([PY, '-B', script], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), 'LOCKED')
            lp = tu._lock_path(w)
            old = time.time() - 301
            os.utime(lp, (old, old))
            with self.assertRaises(tu.ResumeError) as ctx:
                tu._acquire_lock(w, timeout=0.3)
            self.assertEqual(ctx.exception.code, 10)
            self.assertTrue(os.path.exists(lp))
        finally:
            p.wait(timeout=60)
        # after the owner exited and released, acquisition succeeds
        lp2 = tu._acquire_lock(w, timeout=1.0)
        self.assertTrue(tu._release_lock(lp2))

    # ---- second session ownership ----
    def test_second_session_cannot_commit_same_target(self):
        t = self.tmp
        meta = tiny_meta(stage='pretrain', session_id='sessA', weight='pretrain_real')
        w = os.path.join(t, 'out', 'pretrain_real_32.pth')
        r = os.path.join(t, 'ckp', 'pretrain_real_32_resume.pth')
        wobj, rdata = build_pair(1, meta, step=1)
        tu.commit_generation(w, r, wobj, rdata)
        meta_b = tiny_meta(stage='pretrain', session_id='sessB', weight='pretrain_real')
        wobjb, rdatab = build_pair(2, meta_b, step=1)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(w, r, wobjb, rdatab)
        self.assertEqual(ctx.exception.code, 10)
        # the owner session can still commit to its own target
        wobj2, rdata2 = build_pair(3, meta, step=2)
        tu.commit_generation(w, r, wobj2, rdata2)

    def _writer_script(self, slow):
        script = os.path.join(self.tmp, 'writer_<slow>.py'.replace('<slow>', 'slow' if slow else 'fast'))
        with open(script, 'w', encoding='utf-8') as f:
            f.write(
                'import os, sys, time\n'
                'sys.path.insert(0, %r)\n'
                'sys.path.insert(0, %r)\n'
                'import torch\n'
                'import trainer.trainer_utils as tu\n'
                'from model.model_wameed import WameedConfig, WameedForCausalLM\n'
                'sid = os.environ["SID"]\n'
                'seed = int(os.environ["SEED"])\n'
                'w = os.environ["WPATH"]\n'
                'r = os.environ["RPATH"]\n'
                'slow = %r\n'
                'meta = {"stage": "pretrain", "save_weight": "pretrain_real", "hidden_size": 32,\n'
                ' "num_hidden_layers": 1, "use_moe": False, "vocab_size": 64, "num_attention_heads": 4,\n'
                ' "num_key_value_heads": 2, "max_seq_len": 16, "epochs": 1, "batch_size": 1,\n'
                ' "accumulation_steps": 1, "learning_rate": 1e-3, "seed": 42, "save_interval": 1,\n'
                ' "iters_per_epoch": 2, "total_steps": 2, "session_id": sid}\n'
                'torch.manual_seed(seed)\n'
                'cfg = WameedConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4,\n'
                ' num_key_value_heads=2, vocab_size=64, use_moe=False)\n'
                'model = WameedForCausalLM(cfg)\n'
                'opt = torch.optim.SGD(model.parameters(), lr=0.01)\n'
                'wobj, rdata = tu.make_pair_payloads(model, opt, None, 0, 2, meta)\n'
                'if slow:\n'
                '    _orig = tu._assert_pair_consistent\n'
                '    def slow_pair(a, b):\n'
                '        print("HOLDING", flush=True)\n'
                '        time.sleep(1.2)\n'
                '        return _orig(a, b)\n'
                '    tu._assert_pair_consistent = slow_pair\n'
                'try:\n'
                '    gid, _ = tu.commit_generation(w, r, wobj, rdata)\n'
                '    print("OK " + gid, flush=True)\n'
                'except tu.ResumeError as exc:\n'
                '    print("RESUME_ERR " + str(exc.code), flush=True)\n'
                '    sys.exit(exc.code)\n' % (ROOT, HERE, slow))
        return script

    def _env(self, sid, seed, w, r):
        env = dict(os.environ)
        env.update({'SID': sid, 'SEED': str(seed), 'WPATH': w, 'RPATH': r,
                    'PYTHONIOENCODING': 'utf-8'})
        return env

    def test_two_processes_competing_writers_serialize_and_refuse_other_session(self):
        t = self.tmp
        w = os.path.join(t, 'out', 'pretrain_real_32.pth')
        r = os.path.join(t, 'ckp', 'pretrain_real_32_resume.pth')
        slow = self._writer_script(True)
        fast = self._writer_script(False)
        p1 = subprocess.Popen([PY, '-B', slow], stdout=subprocess.PIPE, text=True,
                              env=self._env('sessA', 1, w, r))
        try:
            self.assertEqual(p1.stdout.readline().strip(), 'HOLDING')
            # different session is refused without interleaving
            p_other = subprocess.run([PY, '-B', fast], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, timeout=120, env=self._env('sessB', 2, w, r))
            self.assertEqual(p_other.returncode, 10, p_other.stdout)
            # the same owner session waits for the lock and then publishes a complete generation
            p_same = subprocess.run([PY, '-B', fast], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=120, env=self._env('sessA', 3, w, r))
            self.assertEqual(p_same.returncode, 0, p_same.stdout)
            self.assertEqual(p1.wait(timeout=120), 0)
            line = p1.stdout.readline().strip()
            self.assertTrue(line.startswith('OK '), line)
        finally:
            if p1.poll() is None:
                p1.kill()
        gw, gr, ref = ref_paths(w)
        self.assertTrue(tu._assert_pair_consistent(gw, gr))
        loaded = torch.load(gw, map_location='cpu', weights_only=True)
        # the final published generation must equal exactly one writer's model (seed 3, the last committer)
        model3 = tiny_model(3)
        sd3 = {k: v.detach().half() for k, v in model3.state_dict().items()}
        self.assertEqual(set(loaded), set(sd3))
        for k in sd3:
            self.assertTrue(torch.equal(loaded[k], sd3[k]), 'mixed generation on %s' % k)

    def test_competing_publication_cannot_interleave(self):
        t = self.tmp
        meta = tiny_meta(stage='pretrain', session_id='sessA', weight='pretrain_real')
        w = os.path.join(t, 'out', 'pretrain_real_32.pth')
        r = os.path.join(t, 'ckp', 'pretrain_real_32_resume.pth')
        wobj, rdata = build_pair(1, meta)
        tu.commit_generation(w, r, wobj, rdata)
        lp = tu._acquire_lock(w, timeout=1.0)
        try:
            script = os.path.join(t, 'publisher.py')
            with open(script, 'w', encoding='utf-8') as f:
                f.write(
                    'import sys\nsys.path.insert(0, %r)\nimport trainer.trainer_utils as tu\n'
                    'meta = %r\n'
                    'try:\n'
                    '    tu.publish_final_output(%r, %r, meta, "pretrain", session_id="sessA")\n'
                    '    print("PUBLISHED")\n'
                    'except tu.ResumeError as exc:\n'
                    '    print("RESUME_ERR %%d" %% exc.code)\n'
                    '    sys.exit(exc.code)\n' % (ROOT, meta, w, r))
            env = dict(os.environ)
            env['WAMEED_LOCK_TIMEOUT'] = '0.4'
            p = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=120, env=env)
            self.assertEqual(p.returncode, 10, p.stdout)
            self.assertFalse(os.path.exists(tu._record_path(w)),
                             'publication ran while another writer held the lock')
        finally:
            tu._release_lock(lp)


_RT = {}


def real_tok():
    if 'tok' not in _RT:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        _RT['tok'] = tok
        _RT['vocab'] = len(tok)
        _RT['ident'] = tu.tokenizer_identity(tok)
    return _RT['tok'], _RT['vocab'], _RT['ident']


def rt_model(seed, hidden=16, layers=1, heads=2, kv=1, vocab=None):
    _tok, v, _ident = real_tok()
    vocab = v if vocab is None else vocab
    torch.manual_seed(seed)
    cfg = WameedConfig(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                       num_key_value_heads=kv, vocab_size=vocab, use_moe=False)
    return WameedForCausalLM(cfg)


def rt_meta(stage='pretrain', session='sessA', E=6, B=1250, hidden=16, layers=1, heads=2, kv=1,
            weight='pretrain_real', vocab=None):
    _tok, v, ident = real_tok()
    return {'stage': stage, 'save_weight': weight, 'hidden_size': hidden,
            'num_hidden_layers': layers, 'use_moe': False,
            'vocab_size': v if vocab is None else vocab,
            'num_attention_heads': heads, 'num_key_value_heads': kv, 'max_seq_len': 340,
            'dtype': 'fp32', 'epochs': E, 'batch_size': 1, 'accumulation_steps': 1,
            'learning_rate': 1e-3, 'seed': 42, 'save_interval': 1,
            'iters_per_epoch': B, 'total_steps': E * B, 'session_id': session,
            'tokenizer_identity_sha256': ident}


def rt_pair(seed, meta, epoch, step):
    model = rt_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                     heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'])
    opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
    attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                           meta['accumulation_steps'], step)
    for p in model.parameters():
        opt.state[p] = {'step': torch.tensor(float(attempts)),
                        'exp_avg': torch.zeros_like(p),
                        'exp_avg_sq': torch.zeros_like(p)}
    return tu.make_pair_payloads(model, opt, None, epoch, step, meta), model


def rt_paths(tmp, weight, hidden=16):
    return (os.path.join(tmp, 'out', '%s_%d.pth' % (weight, hidden)),
            os.path.join(tmp, 'ckp', '%s_%d_resume.pth' % (weight, hidden)))


def rec_weight_path(wpath, record):
    root = os.path.join(os.path.dirname(os.path.abspath(wpath)), '')
    return os.path.join(root, record['files']['weight']['relpath'])


def rec_resume_path(wpath, record):
    root = os.path.join(os.path.dirname(os.path.abspath(wpath)), '')
    return os.path.join(root, record['files']['resume']['relpath'])


def rec_gid(record):
    gen = record.get('generation')
    if isinstance(gen, dict) and gen.get('gid'):
        return gen['gid']
    import re as _re
    m = _re.search(r'\.gen\.([0-9a-f]+)\.pth$', record['files']['weight'].get('relpath', ''))
    return m.group(1) if m else None


class Item2SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i2_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _commit_publish(self, tmp, weight='pretrain_real', session='sessA', seed=11,
                        epoch=5, step=1250, E=6, B=1250, hidden=16, layers=1, stage='pretrain',
                        weight_meta=None, publish=True, allow_new_session=False):
        meta = rt_meta(stage=stage, session=session, E=E, B=B, hidden=hidden, layers=layers,
                       weight=weight_meta or weight)
        if meta.get('hidden_size') != hidden:
            meta['hidden_size'] = hidden
        (wobj, rdata), model = rt_pair(seed, meta, epoch, step)
        wpath, rpath = rt_paths(tmp, weight, hidden)
        tu.commit_generation(wpath, rpath, wobj, rdata, allow_new_session=allow_new_session)
        if publish:
            tu.publish_final_output(wpath, rpath, meta, stage=stage, session_id=session)
        return wpath, rpath, meta, model

    def _certified_a(self, tmp, **kw):
        wpath, rpath, meta, model = self._commit_publish(tmp, **kw)
        rec = json.loads(open(tu._record_path(wpath), encoding='utf-8').read())
        return wpath, rpath, meta, model, rec

    def _inject_b(self, wpath, rpath, fail_after, session='sessB', seed=22, epoch=0, step=500):
        meta_b = rt_meta(stage='pretrain', session=session, E=6, B=1250, weight='pretrain_real')
        (wobj_b, rdata_b), model_b = rt_pair(seed, meta_b, epoch, step)
        tu._COMMIT_HOOK['fail_after'] = fail_after
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(wpath, rpath, wobj_b, rdata_b, allow_new_session=True)
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        return meta_b, model_b, wobj_b

    def _assert_resolution_is_exact_a(self, res, rec_a, gid_a, g_b_weight=None):
        self.assertTrue(res.verified)
        self.assertEqual(sha(res.weight_path), rec_a['files']['weight']['sha256'],
                         'explicit-size resolution must return the certified A generation, not the switched pointer B')
        self.assertEqual(sha(res.resume_path), rec_a['files']['resume']['sha256'])
        if g_b_weight is not None:
            self.assertNotEqual(os.path.abspath(res.weight_path), os.path.abspath(g_b_weight))
        sel = getattr(res, 'selection', None)
        self.assertIsNotNone(sel, 'resolve_native must expose an immutable verified selection')
        self.assertEqual(sel.weight_sha256, rec_a['files']['weight']['sha256'])
        self.assertEqual(sel.gid, gid_a)
        sel.verify_unchanged()

    def test_fail_after_3_old_completion_passes_and_selection_is_exact_a(self):
        wpath, rpath, meta_a, model_a, rec_a = self._certified_a(self.tmp)
        gid_a = rec_gid(rec_a)
        _meta_b, model_b, _wobj_b = self._inject_b(wpath, rpath, fail_after=3)
        g_b_w, _g_b_r, ref_b = ref_paths(wpath)
        self.assertTrue(isinstance(ref_b.get('gid'), str) and ref_b['gid'])
        self.assertNotEqual(ref_b['gid'], gid_a, 'pointer must have switched to B before the injected failure')
        ok, reason, rec_again = tu.verify_final_output(wpath, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec_again['session_id'], 'sessA')
        out_dir = os.path.join(self.tmp, 'out')
        res = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=16, use_moe=False,
                                expected_stage='pretrain', allow_legacy=False)
        self._assert_resolution_is_exact_a(res, rec_a, gid_a, g_b_w)
        res_d = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=None,
                                  expected_stage='pretrain', allow_legacy=False)
        self.assertEqual(res_d.weight_path, res.weight_path)
        self.assertEqual(res_d.resume_path, res.resume_path)
        self.assertEqual(res_d.run_meta, res.run_meta)
        lm, _tok, info = rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=16,
                                                  tokenizer_path=MODEL_DIR, expected_stage='pretrain')
        self.assertTrue(info['verified'])
        self.assertEqual(info['weight_path'], res.weight_path)
        self.assertEqual(info['weight_sha256'], rec_a['files']['weight']['sha256'])
        a_sd = model_a.state_dict()
        b_sd = model_b.state_dict()
        loaded = lm.state_dict()
        differs = False
        for k in a_sd:
            self.assertTrue(torch.equal(loaded[k], a_sd[k].half().float()),
                            'runtime must load the exact certified A weights on %s' % k)
            if not torch.equal(a_sd[k], b_sd[k]):
                differs = True
        self.assertTrue(differs, 'fixture B must have different weights from A')

    def test_pointer_change_between_verification_and_loading(self):
        wpath, rpath, meta_a, model_a, rec_a = self._certified_a(self.tmp)
        gid_a = rec_gid(rec_a)
        rr_res = tu.inspect_completion_record(wpath, expected_stage='pretrain')
        self.assertTrue(rr_res.ok, rr_res.reason)
        selection = rr_res.selection
        # a later successful replacement switches the ref AND overwrites the canonical aliases
        meta_b = rt_meta(stage='pretrain', session='sessB', E=6, B=1250, weight='pretrain_real')
        (wobj_b, rdata_b), _model_b = rt_pair(22, meta_b, 5, 1250)
        tu.commit_generation(wpath, rpath, wobj_b, rdata_b, allow_new_session=True)
        g_b_w, _g_b_r, ref_b = ref_paths(wpath)
        self.assertNotEqual(ref_b['gid'], gid_a)
        self.assertNotEqual(sha(g_b_w), rec_a['files']['weight']['sha256'])
        self.assertEqual(sha(wpath), sha(g_b_w))
        # the pinned selection still yields the exact certified A bytes
        selection.verify_unchanged()
        state = selection.load_weight()
        a_sd = model_a.state_dict()
        for k in a_sd:
            self.assertTrue(torch.equal(state[k], a_sd[k].half()),
                            'pinned selection must load A on %s' % k)
        # tampering the pinned resident bytes after verification must be rejected
        pinned_w = rec_weight_path(wpath, rec_a)
        with open(pinned_w, 'ab') as f:
            f.write(b'TAMPER')
        with self.assertRaises(tu.ResumeError) as ctx:
            selection.load_weight()
        self.assertEqual(ctx.exception.code, 10)

    def test_interruption_points_1_2_3_and_prerecord_publication(self):
        for point in (1, 2, 3):
            tmp = tempfile.mkdtemp(prefix='i2p%d_' % point, dir=self.tmp)
            os.makedirs(os.path.join(tmp, 'out')); os.makedirs(os.path.join(tmp, 'ckp'))
            wpath, rpath, _meta, _model, rec_a = self._certified_a(tmp)
            gid_a = rec_gid(rec_a)
            self._inject_b(wpath, rpath, fail_after=point)
            ok, reason, _ = tu.verify_final_output(wpath, expected_stage='pretrain')
            self.assertTrue(ok, 'point %d broke prior record: %s' % (point, reason))
            res = rr.resolve_native(os.path.join(tmp, 'out'), 'pretrain_real', hidden_size=16,
                                    expected_stage='pretrain')
            self._assert_resolution_is_exact_a(res, rec_a, gid_a)
            state = res.selection.load_weight()
            self.assertTrue(state, 'selection must load at interruption point %d' % point)
        # pre-record publication: B commit succeeds, new record publication fails
        tmp = tempfile.mkdtemp(prefix='i2pre_', dir=self.tmp)
        os.makedirs(os.path.join(tmp, 'out')); os.makedirs(os.path.join(tmp, 'ckp'))
        wpath, rpath, _meta, _model, rec_a = self._certified_a(tmp)
        gid_a = rec_gid(rec_a)
        rec_before = open(tu._record_path(wpath), 'rb').read()
        meta_b = rt_meta(stage='pretrain', session='sessB', E=6, B=1250, weight='pretrain_real')
        (wobj_b, rdata_b), _mb = rt_pair(22, meta_b, 5, 1250)
        tu.commit_generation(wpath, rpath, wobj_b, rdata_b, allow_new_session=True)
        tu._PUBLISH_HOOK['fail_before_record'] = True
        try:
            with self.assertRaises(RuntimeError):
                tu.publish_final_output(wpath, rpath, meta_b, stage='pretrain', session_id='sessB')
        finally:
            tu._PUBLISH_HOOK['fail_before_record'] = False
        self.assertEqual(open(tu._record_path(wpath), 'rb').read(), rec_before,
                         'failed publication must leave the prior record bytes intact')
        ok, reason, _ = tu.verify_final_output(wpath, expected_stage='pretrain',
                                               expected_session_id='sessA')
        self.assertTrue(ok, 'prior certified pair must remain recoverable: %s' % reason)
        bad, _reason_b, _ = tu.verify_final_output(wpath, expected_stage='pretrain',
                                                   expected_session_id='sessB')
        self.assertFalse(bad, 'B must not be certified when publication failed before record')
        res = rr.resolve_native(os.path.join(tmp, 'out'), 'pretrain_real', hidden_size=16,
                                expected_stage='pretrain')
        self._assert_resolution_is_exact_a(res, rec_a, gid_a)

    def test_malformed_or_missing_reference_refused_by_committed_reader(self):
        wpath, rpath, _meta, _model, rec_a = self._certified_a(self.tmp)
        ref_p = tu._ref_path(wpath)
        saved = open(ref_p, 'rb').read()
        try:
            with open(ref_p, 'w', encoding='utf-8') as f:
                f.write('{not valid json')
            with self.assertRaises(tu.ResumeError) as ctx:
                tu.resolve_committed(wpath, rpath)
            self.assertEqual(ctx.exception.code, 10)
            with open(ref_p, 'w', encoding='utf-8') as f:
                json.dump({'schema': 'wrong.schema', 'gid': 'x'}, f)
            with self.assertRaises(tu.ResumeError) as ctx:
                tu.resolve_committed(wpath, rpath)
            self.assertEqual(ctx.exception.code, 10)
            obj = json.loads(saved.decode('utf-8'))
            obj['weight']['relpath'] = 'pretrain_real_16.gen.missing.pth'
            with open(ref_p, 'w', encoding='utf-8') as f:
                json.dump(obj, f)
            with self.assertRaises(tu.ResumeError) as ctx:
                tu.resolve_committed(wpath, rpath)
            self.assertEqual(ctx.exception.code, 10)
        finally:
            with open(ref_p, 'wb') as f:
                f.write(saved)
        # missing bound generation member: canonical alias still holds the same bytes
        gw = rec_weight_path(wpath, rec_a)
        canonical_before = sha(wpath)
        self.assertEqual(sha(gw), rec_a['files']['weight']['sha256'])
        os.remove(gw)
        self.assertTrue(os.path.exists(wpath))
        self.assertEqual(sha(wpath), canonical_before)
        rr_rec = tu.inspect_completion_record(wpath, expected_stage='pretrain')
        self.assertFalse(rr_rec.ok,
                         'record must not fall back to the canonical alias when its bound generation member is missing')
        self.assertEqual(rr_rec.state, 'invalid')
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(os.path.join(self.tmp, 'out'), 'pretrain_real', hidden_size=16,
                              expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx.exception.code, rr.E_INVALID)

    def test_altered_record_metadata_rejected(self):
        wpath, _rpath, _meta, _model, rec_a = self._certified_a(self.tmp)
        rec_p = tu._record_path(wpath)

        def _mut(name, fn, check_bare=True):
            data = json.loads(json.dumps(rec_a))
            fn(data)
            with open(rec_p, 'w', encoding='utf-8') as f:
                json.dump(data, f)
            try:
                got = tu.inspect_completion_record(wpath, expected_stage='pretrain')
                self.assertFalse(got.ok, '%s alteration must be rejected' % name)
                self.assertEqual(got.state, 'invalid', name)
                if check_bare:
                    bare = tu.inspect_completion_record(wpath)
                    self.assertFalse(bare.ok, '%s must fail metadata binding even without stage filter' % name)
                with self.assertRaises(rr.ResolutionError) as ctx:
                    rr.resolve_native(os.path.join(self.tmp, 'out'), 'pretrain_real', hidden_size=16,
                                      expected_stage='pretrain', allow_legacy=True)
                self.assertEqual(ctx.exception.code, rr.E_INVALID, name)
            finally:
                with open(rec_p, 'w', encoding='utf-8') as f:
                    json.dump(rec_a, f)

        _mut('run_meta.hidden_size', lambda d: d['run_meta'].__setitem__('hidden_size', 32), check_bare=False)
        _mut('run_meta.vocab_size', lambda d: d['run_meta'].__setitem__('vocab_size', 7), check_bare=False)
        _mut('run_meta.tokenizer_identity', lambda d: d['run_meta'].__setitem__('tokenizer_identity_sha256', 'f' * 64), check_bare=False)
        _mut('stage', lambda d: d.__setitem__('stage', 'full_sft'), check_bare=True)
        _mut('session_id', lambda d: d.__setitem__('session_id', 'sessZ'))
        _mut('final_position', lambda d: d['final_position'].__setitem__('step', 1249), check_bare=False)
        _mut('weight_sha', lambda d: d['files']['weight'].__setitem__('sha256', '0' * 64), check_bare=False)
        _mut('resume_bytes', lambda d: d['files']['resume'].__setitem__('bytes', d['files']['resume']['bytes'] + 1))
        _mut('generation_gid', lambda d: d['generation'].__setitem__('gid', 'deadbeef0000'))
        _mut('target_weight', lambda d: d['target'].__setitem__('weight', 'other_16.pth'))
        _mut('run_meta_missing', lambda d: d.__setitem__('run_meta', {}))

    def test_relocation_with_original_present(self):
        wpath, rpath, _meta, model_a, rec_a = self._certified_a(self.tmp)
        gid_a = rec_gid(rec_a)
        moved = os.path.join(self.tmp, 'moved')
        shutil.copytree(os.path.join(self.tmp, 'out'), os.path.join(moved, 'out'))
        shutil.copytree(os.path.join(self.tmp, 'ckp'), os.path.join(moved, 'ckp'))
        wm = os.path.join(moved, 'out', os.path.basename(wpath))
        self.assertTrue(os.path.exists(wpath), 'original must still be present')
        ok, reason, _ = tu.verify_final_output(wm, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        moved_out = os.path.join(moved, 'out')
        res = rr.resolve_native(moved_out, 'pretrain_real', hidden_size=16,
                                expected_stage='pretrain')
        self._assert_resolution_is_exact_a(res, rec_a, gid_a)
        self.assertTrue(os.path.normcase(os.path.abspath(res.weight_path)).startswith(
            os.path.normcase(os.path.abspath(moved))),
            'relocated reader must use the relocated bundle, not the original abs path')
        res_d = rr.resolve_native(moved_out, 'pretrain_real', hidden_size=None,
                                  expected_stage='pretrain')
        self.assertEqual(res_d.weight_path, res.weight_path)
        self.assertEqual(res_d.resume_path, res.resume_path)
        # tampering the ORIGINAL generation leaves the relocated bundle valid
        orig_gw = rec_weight_path(wpath, rec_a)
        with open(orig_gw, 'ab') as f:
            f.write(b'ORIG-TAMPER')
        ok2, reason2, _ = tu.verify_final_output(wm, expected_stage='pretrain')
        self.assertTrue(ok2, 'relocated verification must not depend on the original: %s' % reason2)
        state = res.selection.load_weight()
        a_sd = model_a.state_dict()
        for k in a_sd:
            self.assertTrue(torch.equal(state[k], a_sd[k].half()))
        # tampering the MOVED generation invalidates the moved bundle even though original is intact
        moved_gw = os.path.join(moved, 'out', os.path.basename(orig_gw))
        with open(moved_gw, 'ab') as f:
            f.write(b'X')
        rr2 = tu.inspect_completion_record(wm, expected_stage='pretrain')
        self.assertFalse(rr2.ok)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(moved_out, 'pretrain_real', hidden_size=16,
                              expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx.exception.code, rr.E_INVALID)

    def test_intermediate_resumes_own_session_but_cannot_be_completed_base(self):
        wpath, rpath, meta, _model = self._commit_publish(
            self.tmp, weight='pretrain_inter', session='sessI', seed=33,
            epoch=0, step=500, publish=False)
        _wa, ra, ref = tu.resolve_committed(wpath, rpath)
        self.assertEqual(ref['gid'], json.loads(open(tu._ref_path(wpath), encoding='utf-8').read())['gid'])
        ckp = tu.load_resume_strict(ra, meta, require_scaler=False)
        self.assertEqual((ckp['epoch'], ckp['step']), (0, 500))
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(wpath, rpath, meta, 'pretrain', session_id='sessI')
        self.assertEqual(ctx.exception.code, 10)
        self.assertFalse(os.path.exists(tu._record_path(wpath)))
        with self.assertRaises(rr.ResolutionError) as ctx2:
            rr.resolve_native(os.path.join(self.tmp, 'out'), 'pretrain_inter', hidden_size=16,
                              use_moe=False, expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx2.exception.code, rr.E_INVALID)
        _tok, vocab, _ident = real_tok()
        cfg = WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           num_key_value_heads=1, vocab_size=vocab, use_moe=False)
        with self.assertRaises(tu.ResumeError) as ctx3:
            tu.build_and_load_model(cfg, 'pretrain_inter', os.path.join(self.tmp, 'out'),
                                    MODEL_DIR, 'cpu', strict=True, selection=None,
                                    allow_legacy_canonical=True, expected_stage='pretrain')
        self.assertEqual(ctx3.exception.code, 8)

    def test_explicit_and_discovered_identical_and_conflicts_rejected(self):
        wpath, rpath, meta, model_a = self._commit_publish(self.tmp, weight='pretrain_real',
                                                           epoch=5, step=1250)
        out_dir = os.path.join(self.tmp, 'out')
        res_e = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=16, use_moe=False,
                                  expected_stage='pretrain')
        res_d = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=None,
                                  expected_stage='pretrain')
        for attr in ('weight_path', 'resume_path', 'record', 'run_meta', 'state'):
            self.assertEqual(getattr(res_e, attr), getattr(res_d, attr), attr)
        self.assertEqual(res_e.selection.weight_sha256, res_d.selection.weight_sha256)
        self.assertEqual(res_e.selection.gid, res_d.selection.gid)
        lm_e, _t1, info_e = rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=16,
                                                     tokenizer_path=MODEL_DIR, expected_stage='pretrain')
        lm_d, _t2, info_d = rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=None,
                                                     tokenizer_path=MODEL_DIR, expected_stage='pretrain')
        self.assertEqual(info_e['weight_path'], info_d['weight_path'])
        self.assertEqual(info_e['weight_sha256'], info_d['weight_sha256'])
        for k, v in lm_e.state_dict().items():
            self.assertTrue(torch.equal(v, lm_d.state_dict()[k]), k)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=16,
                                    tokenizer_path=MODEL_DIR, expected_stage='pretrain',
                                    num_hidden_layers=9)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # MoE contradiction: file named _moe but record says use_moe False
        meta_m = rt_meta(stage='pretrain', session='sessM', E=2, B=5, hidden=16, layers=1,
                         weight='pretrain_moe')
        meta_m['use_moe'] = False
        (wobj_m, rdata_m), _mm = rt_pair(44, meta_m, 1, 5)
        wm = os.path.join(out_dir, 'pretrain_moe_16_moe.pth')
        rm = os.path.join(self.tmp, 'ckp', 'pretrain_moe_16_moe_resume.pth')
        tu.commit_generation(wm, rm, wobj_m, rdata_m)
        tu.publish_final_output(wm, rm, meta_m, stage='pretrain', session_id='sessM')
        with self.assertRaises(rr.ResolutionError) as ctx_m:
            rr.resolve_native(out_dir, 'pretrain_moe', hidden_size=16, use_moe=True,
                              expected_stage='pretrain')
        self.assertEqual(ctx_m.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx_md:
            rr.resolve_native(out_dir, 'pretrain_moe', hidden_size=None, expected_stage='pretrain')
        self.assertEqual(ctx_md.exception.code, rr.E_DIMS)

    def test_ambiguous_and_prefix_colliding_candidates_rejected(self):
        tmp = tempfile.mkdtemp(prefix='i2amb_', dir=self.tmp)
        os.makedirs(os.path.join(tmp, 'out')); os.makedirs(os.path.join(tmp, 'ckp'))
        self._commit_publish(tmp, weight='full_sft', session='s1', seed=5, epoch=1, step=5,
                             E=2, B=5, hidden=16, layers=1, stage='full_sft')
        out_dir = os.path.join(tmp, 'out')
        # non-matching prefix-named foreign file is ignored by discovery
        src_w = os.path.join(out_dir, 'full_sft_16.pth')
        shutil.copy2(src_w, os.path.join(out_dir, 'full_sft_16_extra.pth'))
        shutil.copy2(tu._record_path(src_w), os.path.join(out_dir, 'full_sft_16_extra.complete.json'))
        res = rr.resolve_native(out_dir, 'full_sft', hidden_size=None, expected_stage='full_sft')
        self.assertTrue(res.verified)
        self.assertEqual(res.run_meta['hidden_size'], 16)
        self.assertEqual(sha(res.weight_path), res.record['files']['weight']['sha256'])
        # second valid size (16 and 32) -> ambiguous without explicit hidden
        self._commit_publish(tmp, weight='full_sft', session='s2', seed=6, epoch=1, step=5,
                             E=2, B=5, hidden=32, layers=1, stage='full_sft')
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(out_dir, 'full_sft', hidden_size=None, expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        r16 = rr.resolve_native(out_dir, 'full_sft', hidden_size=16, expected_stage='full_sft')
        r32 = rr.resolve_native(out_dir, 'full_sft', hidden_size=32, expected_stage='full_sft')
        self.assertEqual(r16.run_meta['hidden_size'], 16)
        self.assertEqual(r32.run_meta['hidden_size'], 32)
        self.assertEqual(sha(r16.weight_path), r16.record['files']['weight']['sha256'])
        self.assertEqual(sha(r32.weight_path), r32.record['files']['weight']['sha256'])
        self.assertNotEqual(sha(r16.weight_path), sha(r32.weight_path))


I3_TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
I3_PRETRAIN = os.path.join(ROOT, 'trainer', 'train_pretrain.py')
I3_SFT = os.path.join(ROOT, 'trainer', 'train_full_sft.py')


def i3_meta(**over):
    meta = {
        'stage': 'pretrain', 'save_weight': 'pretrain_real', 'hidden_size': 32,
        'num_hidden_layers': 1, 'use_moe': False, 'vocab_size': 64,
        'num_attention_heads': 4, 'num_key_value_heads': 2, 'max_seq_len': 16,
        'dtype': 'bfloat16', 'epochs': 1, 'batch_size': 1, 'accumulation_steps': 1,
        'learning_rate': 1e-3, 'warmup_ratio': 0.0, 'grad_clip': 1.0, 'seed': 42,
        'save_interval': 1, 'iters_per_epoch': 2, 'total_steps': 2, 'session_id': 'sessA',
        'tokenizer_identity_sha256': 'a' * 64, 'tokenizer_json_sha256': 'b' * 64,
        'data_sha256': 'c' * 64, 'data_lines': 5,
        'base_weight_sha256': 'd' * 64, 'from_weight': 'pretrain_real',
        'allow_legacy_base': False,
    }
    meta.update(over)
    return meta


def i3_model(meta, seed=1, freeze_first=False):
    torch.manual_seed(seed)
    cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                       num_attention_heads=meta['num_attention_heads'],
                       num_key_value_heads=meta['num_key_value_heads'],
                       vocab_size=meta['vocab_size'], use_moe=bool(meta['use_moe']))
    model = WameedForCausalLM(cfg)
    if freeze_first:
        next(model.parameters()).requires_grad_(False)
    return model


def i3_fresh(meta, seed=7, freeze_first=False):
    model = i3_model(meta, seed=seed, freeze_first=freeze_first)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=meta['learning_rate'])
    return model, opt


def i3_payload(meta, seed=1, epoch=0, step=None, attempts=None, scaler_state=None,
               freeze_first=False, opt=None, model=None, stateless_ids=()):
    if step is None:
        step = meta['iters_per_epoch']
    if model is None:
        model = i3_model(meta, seed=seed, freeze_first=freeze_first)
    if opt is None:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=meta['learning_rate'])
    if attempts is None:
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
    stateless = {int(x) for x in stateless_ids}
    seen = set()
    oid = 0
    for g in opt.param_groups:
        for p in g['params']:
            if id(p) in seen:
                continue
            seen.add(id(p))
            cur = oid
            oid += 1
            if cur in stateless:
                continue
            opt.state[p] = {'step': torch.tensor(float(attempts)),
                            'exp_avg': torch.zeros_like(p),
                            'exp_avg_sq': torch.full_like(p, 0.25)}
    payload = tu.make_pair_payloads(model, opt, None, epoch, step, dict(meta))[1]
    payload['scaler'] = scaler_state
    return payload, model, opt


I3_VALID_SCALER = {'scale': 65536.0, 'growth_factor': 2.0, 'backoff_factor': 0.5,
                   'growth_interval': 2000, '_growth_tracker': 0}

I3_RUNNER = r'''
import os, sys, json, runpy
sys.path.insert(0, os.environ['I3_ROOT'])
import torch
import model.model_wameed as mw
_OrigConfig = mw.WameedConfig
class _DropoutConfig(_OrigConfig):
    def __init__(self, *a, **k):
        k.setdefault('dropout', 0.15)
        super().__init__(*a, **k)
mw.WameedConfig = _DropoutConfig
import trainer.trainer_utils as tu
LOG = os.environ.get('I3_EVENT_LOG')
def _ev(kind, *vals):
    if LOG:
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps([kind] + list(vals)) + '\n')
_orig_lr = tu.get_lr
def _lr(*a, **k):
    r = _orig_lr(*a, **k)
    _ev('lr', int(a[0]) if a else None, float(r))
    return r
tu.get_lr = _lr
try:
    import dataset.lm_dataset as lmd
    _orig_get = lmd.PretrainDataset.__getitem__
    def _get(self, idx):
        _ev('sample', int(idx))
        return _orig_get(self, idx)
    lmd.PretrainDataset.__getitem__ = _get
except Exception:
    pass
_orig_step = torch.optim.AdamW.step
def _step(self, *a, **k):
    first = None
    for g in self.param_groups:
        if g.get('params'):
            first = (g['params'][0].detach().clone(), float(g.get('lr', 0.0)))
            break
    r = _orig_step(self, *a, **k)
    changed = False
    if first is not None:
        p = self.param_groups[0]['params'][0].detach()
        changed = not torch.equal(first[0], p)
    _ev('update', first[1] if first is not None else None, bool(changed))
    return r
torch.optim.AdamW.step = _step
_orig_commit = tu.commit_generation
_n = [0]
STOP = int(os.environ.get('I3_STOP_AFTER', '0') or '0')
def _commit(*a, **k):
    r = _orig_commit(*a, **k)
    _n[0] += 1
    if STOP and _n[0] >= STOP:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return r
tu.commit_generation = _commit
runpy.run_path(os.environ['I3_TRAINER'], run_name='__main__')
'''


class Item3ResumeStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i3_', dir=TMP_ROOT)
        self._n = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _save(self, payload):
        self._n += 1
        p = os.path.join(self.tmp, 'r%d.pth' % self._n)
        torch.save(payload, p)
        return p

    def _reject(self, payload, meta, **kw):
        p = self._save(payload)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.load_resume_strict(p, meta, **kw)
        self.assertEqual(ctx.exception.code, 5)
        return ctx.exception

    def _accept(self, payload, meta, **kw):
        p = self._save(payload)
        return tu.load_resume_strict(p, meta, **kw)

    # ---- detailed model/optimizer validation ----
    def test_valid_tied_and_inactive_parameters_accepted(self):
        meta = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        payload, model, _opt = i3_payload(meta, epoch=0, step=2)
        self.assertGreater(len(model.state_dict()), len(list(model.parameters())),
                           'fixture must genuinely tie embedding/lm_head weights')
        fresh, fopt = i3_fresh(meta, seed=9)
        got = self._accept(payload, meta, model=fresh, optimizer=fopt, require_session=True)
        self.assertEqual(int(got['step']), 2)
        # a genuinely inactive parameter (requires_grad True, present in optimizer groups,
        # but never received a gradient at save time) has no state entry and is legitimate
        import copy as _copy
        meta_i = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        n_opt = len({id(p) for p in i3_model(meta_i, seed=1).parameters()
                     if p.requires_grad})
        payload_i, _mi, _oi = i3_payload(meta_i, epoch=0, step=2,
                                         stateless_ids=(n_opt - 1,))
        self.assertNotIn(n_opt - 1, {int(k) for k in
                                     payload_i['optimizer']['state'].keys()})
        fresh_i, fopt_i = i3_fresh(meta_i, seed=9)
        self._accept(payload_i, meta_i, model=fresh_i, optimizer=fopt_i,
                     require_session=True)
        # a LOST state entry for a previously updated parameter is corruption, not inactivity
        payload_active, _ma, _oa = i3_payload(meta_i, epoch=0, step=2)
        active_keys = sorted(payload_active['optimizer']['state'].keys(),
                             key=lambda x: int(x))
        payload_lost = _copy.deepcopy(payload_active)
        del payload_lost['optimizer']['state'][active_keys[0]]
        fresh_l, fopt_l = i3_fresh(meta_i, seed=9)
        with self.assertRaises(tu.ResumeError) as ctx_lost:
            tu.load_resume_strict(self._save(payload_lost), meta_i, model=fresh_l,
                                  optimizer=fopt_l, require_session=True)
        self.assertEqual(ctx_lost.exception.code, 5)
        self.assertIn('lost optimizer state', ctx_lost.exception.msg.lower())
        # a frozen parameter excluded from the optimizer is also legitimate
        meta_f = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        payload_f, _mf, _of = i3_payload(meta_f, epoch=0, step=2, freeze_first=True)
        fresh_f, fopt_f = i3_fresh(meta_f, seed=9, freeze_first=True)
        self._accept(payload_f, meta_f, model=fresh_f, optimizer=fopt_f, require_session=True)

    def test_missing_or_malformed_session_rejected(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        import copy as _copy
        ck = _copy.deepcopy(payload)
        del ck['run_meta']['session_id']
        self._reject(ck, meta, require_session=True)
        self._reject(ck, meta)  # expect_meta carries a session id as well
        meta_no_sid = i3_meta()
        meta_no_sid.pop('session_id')
        ck2 = _copy.deepcopy(payload)
        del ck2['run_meta']['session_id']
        self._accept(ck2, meta_no_sid)  # explicit helper callers without session requirement stay compatible
        self._reject(ck2, meta_no_sid, require_session=True)
        for bad in ('', '   ', 123, None):
            ck3 = _copy.deepcopy(payload)
            ck3['run_meta']['session_id'] = bad
            self._reject(ck3, meta, require_session=True)

    def test_model_mapping_shape_and_finiteness_validation(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        import copy as _copy
        keys = list(payload['model'].keys())
        ck = _copy.deepcopy(payload)
        del ck['model'][keys[0]]
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['model']['unexpected.weight'] = torch.zeros(2)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['model'][keys[0]] = torch.zeros(1)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        bad = ck['model'][keys[0]].clone()
        bad.view(-1)[0] = float('nan')
        ck['model'][keys[0]] = bad
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)

    def test_optimizer_moments_shapes_and_counters(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        import copy as _copy
        skey = sorted(payload['optimizer']['state'].keys(), key=lambda x: int(x))[0]
        for moment in ('exp_avg', 'exp_avg_sq', 'step'):
            ck = _copy.deepcopy(payload)
            del ck['optimizer']['state'][skey][moment]
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg'].view(-1)[0] = float('inf')
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg_sq'].view(-1)[0] = -1.0
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['max_exp_avg_sq'] = torch.full_like(
            ck['optimizer']['state'][skey]['exp_avg_sq'], -0.5)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg'] = torch.zeros(1)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg'] = [0.0]
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # parameter mapping and unknown ids
        ck = _copy.deepcopy(payload)
        params = ck['optimizer']['param_groups'][0]['params']
        ck['optimizer']['param_groups'][0]['params'] = list(reversed(params))
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][999999] = dict(payload['optimizer']['state'][skey])
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # inconsistent / malformed counters
        keys = sorted(payload['optimizer']['state'].keys(), key=lambda x: int(x))
        self.assertGreaterEqual(len(keys), 2)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][keys[1]]['step'] = torch.tensor(1.0)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        for bad_step in (torch.tensor(1.5), torch.tensor(-1.0), torch.tensor(True), 'two'):
            ck = _copy.deepcopy(payload)
            ck['optimizer']['state'][keys[0]]['step'] = bad_step
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # done > attempts
        ck = _copy.deepcopy(payload)
        for k in keys:
            ck['optimizer']['state'][k]['step'] = torch.tensor(3.0)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)

    def test_skipped_updates_and_scaler_validation(self):
        meta = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        # position step=2 implies attempts=1; force done=0 to model a skipped update
        payload, _m, _o = i3_payload(meta, epoch=0, step=2, attempts=0)
        fresh, fopt = i3_fresh(meta, seed=9)
        self._reject(payload, meta, model=fresh, optimizer=fopt, require_session=True)
        self._reject(payload, meta, model=fresh, optimizer=fopt, require_session=True,
                     require_scaler=True)
        ok_no_scaler = dict(payload)
        ok_no_scaler['scaler'] = {}
        self._reject(ok_no_scaler, meta, model=fresh, optimizer=fopt, require_session=True)
        ok_scaler = dict(payload)
        ok_scaler['scaler'] = dict(I3_VALID_SCALER)
        self._accept(ok_scaler, meta, model=fresh, optimizer=fopt, require_session=True)
        self._accept(ok_scaler, meta, model=fresh, optimizer=fopt, require_session=True,
                     require_scaler=True)
        # a valid scaler never excuses more updates than attempts
        ck_over = dict(ok_scaler)
        ck_over['optimizer'] = {
            'state': {k: dict(v, step=torch.tensor(2.0)) for k, v in payload['optimizer']['state'].items()},
            'param_groups': payload['optimizer']['param_groups']}
        self._reject(ck_over, meta, model=fresh, optimizer=fopt, require_session=True)
        # malformed scalers are always refused, even at a consistent counter
        base_ok, _m2, _o2 = i3_payload(meta, epoch=0, step=2, attempts=1)
        bad_scalers = ['not-a-dict', [], {'scale': 65536.0},
                       dict(I3_VALID_SCALER, scale=0.0), dict(I3_VALID_SCALER, scale=float('nan')),
                       dict(I3_VALID_SCALER, growth_factor=1.0),
                       dict(I3_VALID_SCALER, backoff_factor=1.0),
                       dict(I3_VALID_SCALER, growth_interval=0),
                       dict(I3_VALID_SCALER, _growth_tracker=-1)]
        for bs in bad_scalers:
            ck = dict(base_ok)
            ck['scaler'] = bs
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)

    def test_metadata_identity_mismatches_and_boundaries(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        import copy as _copy
        alters = {
            'warmup_ratio': 0.5, 'grad_clip': 2.0, 'learning_rate': 2e-3, 'seed': 43,
            'epochs': 2, 'iters_per_epoch': 3, 'accumulation_steps': 2, 'batch_size': 2,
            'save_interval': 2, 'data_sha256': 'e' * 64, 'data_lines': 6,
            'base_weight_sha256': 'f' * 64, 'from_weight': 'other',
            'allow_legacy_base': True, 'tokenizer_identity_sha256': '9' * 64,
            'tokenizer_json_sha256': '8' * 64, 'dtype': 'float16', 'max_seq_len': 32,
            'stage': 'full_sft',
        }
        for key, val in alters.items():
            exp = dict(meta)
            exp[key] = val
            self._reject(payload, exp, model=fresh, optimizer=fopt, require_session=True)
        # missing newly recorded fields in the saved fingerprint must be refused
        for key in ('warmup_ratio', 'grad_clip', 'data_lines', 'base_weight_sha256'):
            ck = _copy.deepcopy(payload)
            del ck['run_meta'][key]
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # world size contract
        ck = _copy.deepcopy(payload)
        ck['world_size'] = 2
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # accumulation boundaries: mid-group refused, short final group accepted
        meta_a = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        p_mid, _m3, _o3 = i3_payload(meta_a, epoch=0, step=3)
        self._reject(p_mid, meta_a, model=fresh, optimizer=fopt, require_session=True)
        p_final, _m4, _o4 = i3_payload(meta_a, epoch=0, step=5)
        got = self._accept(p_final, meta_a, model=fresh, optimizer=fopt, require_session=True)
        self.assertTrue(got.get('_terminal'))
        self.assertEqual(tu.expected_update_attempts(0, 5, 2, 5), 3)

    def test_refusal_leaves_state_and_file_unchanged(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        before = {k: v.detach().clone() for k, v in fresh.state_dict().items()}
        calls = [0]
        orig_step = fopt.step
        def counted(*a, **k):
            calls[0] += 1
            return orig_step(*a, **k)
        fopt.step = counted
        p = os.path.join(self.tmp, 'valid_unchanged.pth')
        torch.save(payload, p)
        digest = sha(p)
        exp = dict(meta)
        exp['warmup_ratio'] = 0.5
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.load_resume_strict(p, exp, model=fresh, optimizer=fopt, require_session=True)
        self.assertEqual(ctx.exception.code, 5)
        self.assertEqual(digest, sha(p))
        for k, v in fresh.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), 'refusal mutated model parameter %s' % k)
        self.assertEqual(fopt.state_dict()['state'], {})
        self.assertEqual(calls[0], 0, 'refusal must perform zero optimizer updates')

    # ---- real trainer integration ----
    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i3c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i3_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        cls.data = os.path.join(cls.croot, 'pretrain5.jsonl')
        with open(cls.data, 'w', encoding='utf-8') as f:
            for i in range(5):
                f.write(json.dumps({'text': 'جملة تدريب تجريبية قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.inter = os.path.join(cls.croot, 'interrupted')
        cls.phase1_events = os.path.join(cls.croot, 'phase1_events.jsonl')
        rc, out = cls._run(cls.inter, cls._pre_args(cls.inter, cls.data),
                           stop_after=1, events=cls.phase1_events)
        if rc != 0:
            raise RuntimeError('failed to build genuine intermediate checkpoint: rc=%s\n%s' % (rc, out[-2000:]))
        cls.phase1 = cls._read_events(cls.phase1_events)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    @staticmethod
    def _read_events(path):
        if not os.path.exists(path):
            return []
        out = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    @classmethod
    def _run(cls, work, args, stop_after=0, events=None, trainer=None):
        os.makedirs(os.path.join(work, 'out'), exist_ok=True)
        os.makedirs(os.path.join(work, 'ckp'), exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = work
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I3_ROOT'] = ROOT
        env['I3_TRAINER'] = trainer or I3_PRETRAIN
        env['I3_STOP_AFTER'] = str(stop_after)
        if events:
            if os.path.exists(events):
                os.remove(events)
            env['I3_EVENT_LOG'] = events
        else:
            env.pop('I3_EVENT_LOG', None)
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=work, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    @classmethod
    def _pre_args(cls, work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @classmethod
    def _copy_fixture(cls, name):
        d = tempfile.mkdtemp(prefix=name + '_', dir=cls.croot)
        for sub in ('out', 'ckp'):
            shutil.copytree(os.path.join(cls.inter, sub), os.path.join(d, sub))
        return d

    @staticmethod
    def _sha_dir(root):
        out = {}
        for base, dirs, files in os.walk(root):
            for fn in sorted(files):
                p = os.path.join(base, fn)
                out[os.path.relpath(p, root)] = sha(p)
        return out

    def test_uninterrupted_matches_fresh_process_resume_with_randomness(self):
        full = os.path.join(self.tmp, 'full')
        ev_full = os.path.join(self.tmp, 'full_events.jsonl')
        rc, out = self._run(full, self._pre_args(full, self.data), events=ev_full)
        self.assertEqual(rc, 0, out[-1500:])
        full_events = self._read_events(ev_full)
        # resume a fresh copy of the genuine intermediate checkpoint in a fresh process
        res = self._copy_fixture('resume')
        ev_res = os.path.join(self.tmp, 'resume_events.jsonl')
        rc2, out2 = self._run(res, self._pre_args(res, self.data, from_resume=1), events=ev_res)
        self.assertEqual(rc2, 0, out2[-1500:])
        res_events = self._read_events(ev_res)
        combined = list(self.phase1) + list(res_events)
        self.assertEqual(combined, full_events,
                         'sample order, learning rates and applied updates must match the uninterrupted run')
        samples = [e for e in full_events if e[0] == 'sample']
        lrs = [e for e in full_events if e[0] == 'lr']
        updates = [e for e in full_events if e[0] == 'update']
        self.assertEqual(len(samples), 5, 'all five samples in deterministic shuffled order')
        self.assertEqual(len(lrs), 5)
        self.assertEqual([e[1] for e in lrs], [1, 2, 3, 4, 5])
        self.assertEqual(len(updates), 3, 'updates at steps 2, 4 and the short final group 5')
        self.assertTrue(all(e[2] for e in updates), 'every attempted update must apply')
        self.assertLess(lrs[0][2], lrs[1][2], 'warmup must raise the learning rate')
        # final published outputs and full-precision state must match exactly
        w_u = os.path.join(full, 'out', 'pretrain_real_32.pth')
        w_r = os.path.join(res, 'out', 'pretrain_real_32.pth')
        ok_u, reason_u, _ = tu.verify_final_output(w_u, expected_stage='pretrain')
        ok_r, reason_r, _ = tu.verify_final_output(w_r, expected_stage='pretrain')
        self.assertTrue(ok_u, reason_u)
        self.assertTrue(ok_r, reason_r)
        ru = os.path.join(full, 'ckp', 'pretrain_real_32_resume.pth')
        rr_p = os.path.join(res, 'ckp', 'pretrain_real_32_resume.pth')
        w_act_u, r_act_u, _ = tu.resolve_committed(w_u, ru)
        w_act_r, r_act_r, _ = tu.resolve_committed(w_r, rr_p)
        wobj_u = torch.load(w_act_u, map_location='cpu', weights_only=True)
        wobj_r = torch.load(w_act_r, map_location='cpu', weights_only=True)
        self.assertEqual(set(wobj_u), set(wobj_r))
        for k in wobj_u:
            self.assertTrue(torch.equal(wobj_u[k], wobj_r[k]), 'final weight differs on %s' % k)
        ckp_u = torch.load(r_act_u, map_location='cpu', weights_only=True)
        ckp_r = torch.load(r_act_r, map_location='cpu', weights_only=True)
        self.assertEqual(set(ckp_u['model']), set(ckp_r['model']))
        for k in ckp_u['model']:
            self.assertTrue(torch.equal(ckp_u['model'][k], ckp_r['model'][k]),
                            'full-precision resumed parameter differs on %s' % k)
        self.assertEqual((ckp_u['epoch'], ckp_u['step']), (ckp_r['epoch'], ckp_r['step']))
        self._assert_trees_equal(ckp_u['optimizer'], ckp_r['optimizer'],
                                 path='optimizer')
        # resume must preserve the session identity saved in the genuine intermediate checkpoint
        p1w = os.path.join(self.inter, 'out', 'pretrain_real_32.pth')
        p1r = os.path.join(self.inter, 'ckp', 'pretrain_real_32_resume.pth')
        _p1wa, p1r_act, _p1ref = tu.resolve_committed(p1w, p1r)
        p1_ckp = torch.load(p1r_act, map_location='cpu', weights_only=True)
        p1_sid = p1_ckp['run_meta']['session_id']
        self.assertTrue(p1_sid)
        self.assertEqual(ckp_r['run_meta'].get('session_id'), p1_sid,
                         'resume must preserve the saved session identity')
        self.assertTrue(tu.verify_final_output(w_r, expected_stage='pretrain',
                                               expected_session_id=p1_sid)[0])
        self.assertTrue(torch.equal(ckp_u['rng_state']['torch_cpu'],
                                    ckp_r['rng_state']['torch_cpu']),
                        'final RNG stream must match the uninterrupted run')

    def _assert_trees_equal(self, a, b, path='root'):
        if torch.is_tensor(a) or torch.is_tensor(b):
            self.assertTrue(torch.is_tensor(a) and torch.is_tensor(b), path)
            self.assertEqual(tuple(a.shape), tuple(b.shape), path)
            self.assertTrue(torch.equal(a, b), 'optimizer tensor differs at %s' % path)
            return
        if isinstance(a, dict):
            self.assertIsInstance(b, dict, path)
            self.assertEqual(set(a.keys()), set(b.keys()), path)
            for k in a:
                self._assert_trees_equal(a[k], b[k], '%s[%r]' % (path, k))
            return
        if isinstance(a, (list, tuple)):
            self.assertEqual(type(a), type(b), path)
            self.assertEqual(len(a), len(b), path)
            for i, (x, y) in enumerate(zip(a, b)):
                self._assert_trees_equal(x, y, '%s[%d]' % (path, i))
            return
        self.assertEqual(a, b, path)

    def test_trainer_refusals_leave_prior_outputs_unchanged_zero_updates(self):
        work = self._copy_fixture('refuse')
        data = os.path.join(work, 'data_copy.jsonl')
        shutil.copy2(self.data, data)
        # metadata mismatches that must be caught by the saved fingerprint
        for over in ({'warmup_ratio': 0.9}, {'grad_clip': 0.25}, {'learning_rate': 0.002}):
            before = self._sha_dir(os.path.join(work, 'out'))
            before.update({'ckp/' + k: v for k, v in
                           self._sha_dir(os.path.join(work, 'ckp')).items()})
            ev = os.path.join(self.tmp, 'refuse_ev.jsonl')
            rc, out = self._run(work, self._pre_args(work, data, from_resume=1, **over),
                                events=ev)
            self.assertEqual(rc, 5, '%s mismatch must be refused with code 5: %s' % (over, out[-800:]))
            after = self._sha_dir(os.path.join(work, 'out'))
            after.update({'ckp/' + k: v for k, v in
                          self._sha_dir(os.path.join(work, 'ckp')).items()})
            self.assertEqual(before, after, 'refused resume must not alter prior outputs (%s)' % over)
            events = self._read_events(ev)
            self.assertFalse([e for e in events if e[0] == 'update'],
                             'refused resume must perform zero updates (%s)' % over)
        # data identity change
        before = self._sha_dir(os.path.join(work, 'out'))
        with open(data, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'text': 'سطر إضافي لتغيير بصمة البيانات.'}, ensure_ascii=False) + '\n')
        ev = os.path.join(self.tmp, 'refuse_data_ev.jsonl')
        rc, out = self._run(work, self._pre_args(work, data, from_resume=1), events=ev)
        self.assertEqual(rc, 5, 'changed data identity must be refused: %s' % out[-800:])
        after = self._sha_dir(os.path.join(work, 'out'))
        self.assertEqual(before, after, 'refused data mismatch must not alter prior outputs')
        self.assertFalse([e for e in self._read_events(ev) if e[0] == 'update'])
        # tampered resume payloads: missing session, missing moments, malformed scaler
        wpath = os.path.join(work, 'out', 'pretrain_real_32.pth')
        rpath = os.path.join(work, 'ckp', 'pretrain_real_32_resume.pth')
        _wa, ra, _ref = tu.resolve_committed(wpath, rpath)
        canonical_w_before = sha(wpath)
        record_path = tu._record_path(wpath)
        record_before = open(record_path, 'rb').read() if os.path.exists(record_path) else None
        ref_before = open(tu._ref_path(wpath), 'rb').read()
        original = torch.load(ra, map_location='cpu', weights_only=True)
        import copy as _copy
        mutations = []
        ck = _copy.deepcopy(original)
        del ck['run_meta']['session_id']
        mutations.append(('missing session', ck))
        ck = _copy.deepcopy(original)
        skey = sorted(ck['optimizer']['state'].keys(), key=lambda x: int(x))[0]
        del ck['optimizer']['state'][skey]['exp_avg']
        mutations.append(('missing moments', ck))
        ck = _copy.deepcopy(original)
        ck['scaler'] = {'scale': 0.0}
        mutations.append(('malformed scaler', ck))
        ck = _copy.deepcopy(original)
        del ck['rng_state']
        mutations.append(('missing rng state', ck))
        ck = _copy.deepcopy(original)
        ck['rng_state'] = {'torch_cpu': torch.zeros(3, dtype=torch.uint8),
                           'torch_cuda': [], 'python': None, 'numpy': None}
        mutations.append(('malformed rng state', ck))
        ck = _copy.deepcopy(original)
        ck['optimizer']['param_groups'][0]['betas'] = [1.0, 0.999]
        mutations.append(('invalid betas', ck))
        try:
            for name, ck in mutations:
                torch.save(ck, ra)
                # P4.0 fixture migration: modern generation references carry mandatory
                # digests/sizes. Re-sign the intentionally mutated payload so this test keeps
                # exercising the deeper resume validation (code 5) instead of byte integrity.
                rp = tu._ref_path(wpath)
                ref = json.load(open(rp, encoding='utf-8'))
                gr = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(rp)),
                                                   ref['resume']['relpath']))
                ref['resume']['sha256'] = sha(gr)
                ref['resume']['bytes'] = os.path.getsize(gr)
                tu.write_atomic_text(rp, json.dumps(ref, ensure_ascii=False, indent=2))
                ref_before = open(rp, 'rb').read()
                ev = os.path.join(self.tmp, 'tamper_ev.jsonl')
                rc, out = self._run(work, self._pre_args(work, self.data, from_resume=1),
                                    events=ev)
                self.assertEqual(rc, 5, '%s must be refused with code 5: %s' % (name, out[-800:]))
                events = self._read_events(ev)
                self.assertFalse([e for e in events if e[0] == 'update'],
                                 '%s refusal must perform zero updates' % name)
                self.assertEqual(canonical_w_before, sha(wpath),
                                 '%s refusal must not rewrite the canonical weight' % name)
                self.assertEqual(record_before,
                                 open(record_path, 'rb').read() if os.path.exists(record_path) else None)
                self.assertEqual(ref_before, open(tu._ref_path(wpath), 'rb').read())
        finally:
            torch.save(original, ra)

    def test_sft_resume_refuses_conflicting_base_digest(self):
        tok, vocab, ident = real_tok()
        base_dir = os.path.join(self.tmp, 'base', 'out')
        base_ckp = os.path.join(self.tmp, 'base', 'ckp')
        os.makedirs(base_dir)
        os.makedirs(base_ckp)

        def _make_base(seed, session, bdir, ckpdir):
            os.makedirs(bdir, exist_ok=True)
            os.makedirs(ckpdir, exist_ok=True)
            meta = rt_meta(stage='pretrain', session=session, E=1, B=2, hidden=32, layers=1,
                           heads=8, kv=4, weight='pretrain_real')
            meta['vocab_size'] = vocab
            meta['tokenizer_identity_sha256'] = ident
            (wobj, rdata), _model = rt_pair(seed, meta, 0, 2)
            w = os.path.join(bdir, 'pretrain_real_32.pth')
            r = os.path.join(ckpdir, 'pretrain_real_32_resume.pth')
            tu.commit_generation(w, r, wobj, rdata, allow_new_session=True)
            tu.publish_final_output(w, r, meta, stage='pretrain', session_id=session)
            return sha(w)

        base1_sha = _make_base(101, 'base1', base_dir, base_ckp)
        sft_data = os.path.join(self.tmp, 'sft2.jsonl')
        with open(sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال تدريبي رقم %d؟' % (i + 1),
                                    'response': 'إجابة قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        work = os.path.join(self.tmp, 'sftwork')
        os.makedirs(os.path.join(work, 'out'))
        os.makedirs(os.path.join(work, 'ckp'))
        sft_args = {
            'save_dir': os.path.join(work, 'out'), 'base_dir': base_dir,
            'resume_dir': os.path.join(work, 'ckp'), 'save_weight': 'full_sft',
            'data_path': sft_data, 'tokenizer_json': I3_TOK_JSON,
            'tokenizer_path': MODEL_DIR, 'device': 'cpu', 'dtype': 'bfloat16',
            'hidden_size': 32, 'num_hidden_layers': 1, 'use_moe': 0, 'max_seq_len': 64,
            'epochs': 1, 'batch_size': 1, 'learning_rate': 1e-5, 'warmup_ratio': 0.25,
            'grad_clip': 1.0, 'seed': 1234, 'accumulation_steps': 1, 'save_interval': 1,
            'log_interval': 2, 'num_workers': 0, 'from_weight': 'pretrain_real',
            'from_resume': 0, 'overwrite': 0, 'allow_legacy_base': 0,
        }

        def _args(over):
            d = dict(sft_args)
            d.update(over)
            a = []
            for k, v in d.items():
                a += ['--' + k, str(v)]
            return a

        rc, out = self._run(work, _args({}), stop_after=1, trainer=I3_SFT)
        self.assertEqual(rc, 0, 'SFT intermediate save failed: %s' % out[-1500:])
        self.assertTrue(os.path.exists(os.path.join(work, 'ckp', 'full_sft_32_resume.pth')))
        # replace the certified base with a DIFFERENT certified pretrain base
        base2_dir = os.path.join(self.tmp, 'base2', 'out')
        base2_ckp = os.path.join(self.tmp, 'base2', 'ckp')
        base2_sha = _make_base(202, 'base2', base2_dir, base2_ckp)
        self.assertNotEqual(base1_sha, base2_sha)
        before = self._sha_dir(os.path.join(work, 'out'))
        before.update({'ckp/' + k: v for k, v in
                       self._sha_dir(os.path.join(work, 'ckp')).items()})
        ev = os.path.join(self.tmp, 'sft_base_ev.jsonl')
        rc2, out2 = self._run(work, _args({'from_resume': 1, 'base_dir': base2_dir}),
                              events=ev, trainer=I3_SFT)
        self.assertEqual(rc2, 5, 'conflicting SFT base digest must be refused with code 5: %s' % out2[-1500:])
        self.assertIn('base_weight_sha256', out2)
        after = self._sha_dir(os.path.join(work, 'out'))
        after.update({'ckp/' + k: v for k, v in
                      self._sha_dir(os.path.join(work, 'ckp')).items()})
        self.assertEqual(before, after, 'refused SFT resume must leave prior outputs unchanged')
        self.assertFalse([e for e in self._read_events(ev) if e[0] == 'update'],
                         'refused SFT resume must perform zero updates')


I4_TOK_JSON = os.path.join(MODEL_DIR, 'tokenizer.json')
I4_TOK_CONFIG = os.path.join(MODEL_DIR, 'tokenizer_config.json')


def i4_old_fingerprint(tokenizer):
    """Exact snapshot of the pre-correction-4 fingerprint algorithm (historical digest)."""
    import hashlib as _hashlib
    payload = {'class': type(tokenizer).__name__}
    payload['vocab'] = {str(k): int(v) for k, v in tokenizer.get_vocab().items()}
    payload['added'] = sorted(str(t) for t in tokenizer.get_added_vocab().keys())
    specials = {}
    for a in tu.SPECIAL_TOKEN_ATTRS:
        v = getattr(tokenizer, a, None)
        if v is None:
            continue
        specials[a] = sorted(str(x) for x in v) if isinstance(v, (list, tuple, set)) else str(v)
    payload['special'] = specials
    payload['chat_template'] = getattr(tokenizer, 'chat_template', None)
    try:
        fast = getattr(tokenizer, '_tokenizer', None)
        payload['serialized'] = fast.save() if hasattr(fast, 'save') else None
    except Exception:
        payload['serialized'] = None
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return _hashlib.sha256(blob.encode('utf-8')).hexdigest()


def i4_make_tokenizer_variant(dst, kind):
    """Copy the repository tokenizer into a task-owned directory and change only:
    'merges' removes one real BPE merge; 'normalizer' adds a Replace normalizer.
    Vocabulary and token IDs stay identical while tokenization genuinely changes."""
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(I4_TOK_JSON, os.path.join(dst, 'tokenizer.json'))
    shutil.copy2(I4_TOK_CONFIG, os.path.join(dst, 'tokenizer_config.json'))
    with open(os.path.join(dst, 'tokenizer.json'), encoding='utf-8') as f:
        data = json.load(f)
    if kind == 'merges':
        merges = data['model']['merges']
        vocab = data['model']['vocab']
        drop = None
        for i, m in enumerate(merges):
            joined = ''.join(m) if isinstance(m, (list, tuple)) else str(m).replace(' ', '', 1)
            if joined in vocab:
                drop = i
                break
        if drop is None:
            raise AssertionError('no merge candidate found in repository tokenizer')
        del merges[drop]
    elif kind == 'normalizer':
        data['normalizer'] = {'type': 'Replace', 'pattern': {'String': 'مصر'}, 'content': 'تونس'}
    else:
        raise ValueError(kind)
    with open(os.path.join(dst, 'tokenizer.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    return dst


class _I4TokProxy:
    def __init__(self, base, **over):
        self.__dict__['_base'] = base
        for k, v in over.items():
            self.__dict__[k] = v

    def __getattr__(self, name):
        return getattr(self.__dict__['_base'], name)

    def __len__(self):
        return len(self.__dict__['_base'])


class _I4StaticBackend:
    def __init__(self, blob):
        self.blob = blob

    def to_str(self):
        return self.blob


class _I4Backend:
    def __init__(self, mode):
        self.mode = mode

    def to_str(self):
        if self.mode == 'raise':
            raise RuntimeError('injected to_str failure')
        if self.mode == 'badjson':
            return '{not-json'
        if self.mode == 'none':
            return None
        if self.mode == 'empty':
            return '   '
        if self.mode == 'emptyobj':
            return '{}'
        if self.mode == 'list':
            return '[]'
        return '{"model": {"type": "BPE"}, "normalizer": null}'


class _I4NoToStrBackend:
    def save(self, *a, **k):
        raise TypeError('save() needs a path like tokenizers.Tokenizer.save')


class Item4TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i4c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i4_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        cls.pretrain_data = os.path.join(cls.croot, 'pretrain4.jsonl')
        with open(cls.pretrain_data, 'w', encoding='utf-8') as f:
            for i in range(4):
                f.write(json.dumps({'text': 'جملة اختبار رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft2.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال تدريبي رقم %d؟' % (i + 1),
                                    'response': 'إجابة قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i4_', dir=TMP_ROOT)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _read_events(path):
        if not os.path.exists(path):
            return []
        out = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    @staticmethod
    def _sha_tree(root):
        out = {}
        for base, _dirs, files in os.walk(root):
            for fn in sorted(files):
                p = os.path.join(base, fn)
                out[os.path.relpath(p, root)] = sha(p)
        return out

    @classmethod
    def _run_trainer(cls, work, args, stop_after=0, events=None, trainer=None):
        os.makedirs(os.path.join(work, 'out'), exist_ok=True)
        os.makedirs(os.path.join(work, 'ckp'), exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = work
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I3_ROOT'] = ROOT
        env['I3_TRAINER'] = trainer or I3_PRETRAIN
        env['I3_STOP_AFTER'] = str(stop_after)
        if events:
            if os.path.exists(events):
                os.remove(events)
            env['I3_EVENT_LOG'] = events
        else:
            env.pop('I3_EVENT_LOG', None)
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=work, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    @staticmethod
    def _pretrain_args(work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @staticmethod
    def _sft_args(work, base_out, data_path, tokenizer_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'base_dir': base_out,
             'resume_dir': os.path.join(work, 'ckp'), 'save_weight': 'full_sft',
             'data_path': data_path, 'tokenizer_json': I3_TOK_JSON,
             'tokenizer_path': tokenizer_path, 'device': 'cpu', 'dtype': 'bfloat16',
             'hidden_size': 16, 'num_hidden_layers': 1, 'use_moe': 0, 'max_seq_len': 64,
             'epochs': 1, 'batch_size': 1, 'learning_rate': 1e-5, 'warmup_ratio': 0.25,
             'grad_clip': 1.0, 'seed': 1234, 'accumulation_steps': 1, 'save_interval': 1,
             'log_interval': 2, 'num_workers': 0, 'from_weight': 'pretrain_real',
             'from_resume': 0, 'overwrite': 0, 'allow_legacy_base': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    def _certified(self, root, stage='pretrain', weight='pretrain_real', seed=11, E=2, B=5,
                   hidden=16, layers=1, heads=2, kv=1, identity=None, session='i4cert'):
        os.makedirs(os.path.join(root, 'out'), exist_ok=True)
        os.makedirs(os.path.join(root, 'ckp'), exist_ok=True)
        from transformers import AutoTokenizer
        base_tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        meta = rt_meta(stage=stage, session=session, E=E, B=B, hidden=hidden, layers=layers,
                       heads=heads, kv=kv, weight=weight)
        meta['vocab_size'] = len(base_tok)
        meta['tokenizer_identity_sha256'] = (
            tu.tokenizer_identity(base_tok) if identity is None else identity)
        (wobj, rdata), model = rt_pair(seed, meta, E - 1, B)
        w, r = rt_paths(root, weight, hidden)
        tu.commit_generation(w, r, wobj, rdata, allow_new_session=True)
        tu.publish_final_output(w, r, meta, stage=stage, session_id=session)
        return os.path.join(root, 'out'), w, r, meta, model

    # ---- tokenizer identity ----
    def test_equal_vocab_different_merges_and_normalizer_identities_distinct_deterministic(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        merge_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_merges'), 'merges')
        norm_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_norm'), 'normalizer')
        merge_tok = AutoTokenizer.from_pretrained(merge_dir)
        norm_tok = AutoTokenizer.from_pretrained(norm_dir)
        self.assertEqual(base.get_vocab(), merge_tok.get_vocab(),
                         'merge variant must keep the exact vocabulary and ids')
        self.assertEqual(base.get_vocab(), norm_tok.get_vocab(),
                         'normalizer variant must keep the exact vocabulary and ids')
        self.assertEqual(len(base), len(merge_tok))
        self.assertEqual(len(base), len(norm_tok))
        for name in (rr.DOC_END_TOKEN, rr.TURN_END_TOKEN):
            self.assertEqual(base.convert_tokens_to_ids(name), merge_tok.convert_tokens_to_ids(name))
            self.assertEqual(base.convert_tokens_to_ids(name), norm_tok.convert_tokens_to_ids(name))
        self.assertNotEqual(base.encode('ال', add_special_tokens=False),
                            merge_tok.encode('ال', add_special_tokens=False),
                            'removing a merge must genuinely change tokenization')
        sample = 'القاهرة هي عاصمة مصر.'
        self.assertNotEqual(base.encode(sample, add_special_tokens=False),
                            norm_tok.encode(sample, add_special_tokens=False),
                            'changing normalization must genuinely change tokenization')
        base_blob = json.loads(base.backend_tokenizer.to_str())
        self.assertIn('merges', base_blob['model'])
        self.assertIn('normalizer', base_blob)
        id_base = tu.tokenizer_identity(base)
        id_merge = tu.tokenizer_identity(merge_tok)
        id_norm = tu.tokenizer_identity(norm_tok)
        self.assertEqual(len({id_base, id_merge, id_norm}), 3,
                         'merge and normalizer variants must have distinct fingerprints')
        self.assertEqual(id_base, tu.tokenizer_identity(base))
        self.assertEqual(id_merge, tu.tokenizer_identity(merge_tok))
        self.assertEqual(id_norm, tu.tokenizer_identity(norm_tok))
        # to_str() output itself must participate: two proxies with different backend
        # serializations but the same vocabulary/specials cannot share a fingerprint.
        b1 = _I4StaticBackend('{"model":{"type":"BPE","merges":[["a","b"]]},"normalizer":null}')
        b2 = _I4StaticBackend('{"model":{"type":"BPE","merges":[["a","c"]]},"normalizer":null}')
        p1 = _I4TokProxy(base, backend_tokenizer=b1, _tokenizer=b1)
        p2 = _I4TokProxy(base, backend_tokenizer=b2, _tokenizer=b2)
        self.assertNotEqual(tu.tokenizer_identity(p1), tu.tokenizer_identity(p2),
                            'backend to_str() serialization must bind the identity')

    def test_backend_serialization_failure_never_silently_dropped(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        for mode in ('raise', 'badjson', 'none', 'empty', 'emptyobj', 'list'):
            backend = _I4Backend(mode)
            proxy = _I4TokProxy(base, backend_tokenizer=backend, _tokenizer=backend)
            with self.assertRaises(RuntimeError, msg='mode %s must fail explicitly' % mode):
                tu.tokenizer_identity(proxy)
        no_to_str = _I4NoToStrBackend()
        proxy = _I4TokProxy(base, backend_tokenizer=no_to_str, _tokenizer=no_to_str)
        with self.assertRaises(RuntimeError, msg='backend without to_str() must fail explicitly'):
            tu.tokenizer_identity(proxy)

    # ---- resume / SFT base / runtime checks ----
    def test_runtime_rejects_equal_vocab_different_tokenization(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        for kind in ('merges', 'normalizer'):
            tmp = tempfile.mkdtemp(prefix='i4rt_' + kind, dir=self.tmp)
            variant_dir = i4_make_tokenizer_variant(os.path.join(tmp, 'tok'), kind)
            out_dir, _w, _r, _meta, _model = self._certified(
                os.path.join(tmp, 'bundle'), stage='full_sft', weight='full_sft',
                hidden=16, layers=1, heads=2, kv=1, seed=21, E=2, B=5)
            lm, _tok, info = rr.load_verified_native(out_dir, 'full_sft', hidden_size=16,
                                                     tokenizer_path=MODEL_DIR)
            self.assertTrue(info['verified'])
            with self.assertRaises(rr.ResolutionError) as ctx:
                rr.load_verified_native(out_dir, 'full_sft', hidden_size=16,
                                        tokenizer_path=variant_dir)
            self.assertEqual(ctx.exception.code, rr.E_MIXED,
                             '%s variant with equal vocab must be rejected at runtime' % kind)

    def test_resume_trainer_refuses_variant_tokenizer_before_any_update(self):
        variant_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_merges'), 'merges')
        work = os.path.join(self.tmp, 'work')
        ev1 = os.path.join(self.tmp, 'phase1_ev.jsonl')
        rc, out = self._run_trainer(work, self._pretrain_args(work, self.pretrain_data),
                                    stop_after=1, events=ev1)
        self.assertEqual(rc, 0, out[-1500:])
        w = os.path.join(work, 'out', 'pretrain_real_32.pth')
        r = os.path.join(work, 'ckp', 'pretrain_real_32_resume.pth')
        self.assertTrue(os.path.exists(w) and os.path.exists(r))
        self.assertFalse(os.path.exists(tu._record_path(w)))
        before = self._sha_tree(work)
        ev2 = os.path.join(self.tmp, 'phase2_ev.jsonl')
        rc2, out2 = self._run_trainer(
            work, self._pretrain_args(work, self.pretrain_data,
                                      tokenizer_path=variant_dir, from_resume=1), events=ev2)
        self.assertEqual(rc2, 5, 'variant tokenizer resume must be refused with code 5: %s' % out2[-1200:])
        self.assertIn('tokenizer_identity_sha256', out2)
        after = self._sha_tree(work)
        self.assertEqual(before, after, 'refused resume must leave prior outputs unchanged')
        self.assertFalse([e for e in self._read_events(ev2) if e[0] == 'update'],
                         'refused resume must perform zero updates')

    def test_sft_trainer_refuses_variant_tokenizer_base(self):
        variant_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_norm'), 'normalizer')
        base_out, _w, _r, _meta, _model = self._certified(
            os.path.join(self.tmp, 'base'), stage='pretrain', weight='pretrain_real',
            hidden=16, layers=1, heads=8, kv=4, seed=31, E=1, B=2, session='i4base')
        work = os.path.join(self.tmp, 'sftwork')
        ev = os.path.join(self.tmp, 'sft_ev.jsonl')
        rc, out = self._run_trainer(
            work, self._sft_args(work, base_out, self.sft_data, variant_dir),
            events=ev, trainer=I3_SFT)
        self.assertEqual(rc, 8, 'SFT base must refuse variant tokenizer with code 8: %s' % out[-1200:])
        self.assertIn('tokenizer identity', out.lower())
        self.assertFalse([e for e in self._read_events(ev) if e[0] == 'update'],
                         'refused SFT base load must perform zero updates')
        self.assertFalse(os.path.exists(os.path.join(work, 'out', 'full_sft_16.pth')))

    def test_old_fingerprint_is_rejected_not_inferred(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        old_id = i4_old_fingerprint(base)
        new_id = tu.tokenizer_identity(base)
        self.assertNotEqual(old_id, new_id,
                            'pre-correction fingerprint must not match the backend-bound one')
        self.assertEqual(len(new_id), 64)
        # runtime rejects a certified record carrying an older fingerprint
        out_dir, _w, _r, _meta, _model = self._certified(
            os.path.join(self.tmp, 'oldrt'), stage='full_sft', weight='full_sft',
            identity=old_id, hidden=16, layers=1, heads=2, kv=1, seed=41, E=2, B=5)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.load_verified_native(out_dir, 'full_sft', hidden_size=16, tokenizer_path=MODEL_DIR)
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        # SFT base rejects a certified base carrying an older fingerprint
        out_dir2, _w2, _r2, _meta2, _model2 = self._certified(
            os.path.join(self.tmp, 'oldsft'), stage='pretrain', weight='pretrain_real',
            identity=old_id, hidden=16, layers=1, heads=8, kv=4, seed=42, E=1, B=2)
        cfg = WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=8,
                           num_key_value_heads=4, vocab_size=len(base), use_moe=False)
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.build_and_load_model(cfg, 'pretrain_real', out_dir2, MODEL_DIR, 'cpu',
                                    strict=True, selection=None, allow_legacy_canonical=False,
                                    expected_stage='pretrain')
        self.assertEqual(ctx2.exception.code, 8)
        # resume rejects a saved checkpoint carrying an older fingerprint
        meta_saved = rt_meta(stage='pretrain', session='olds', E=1, B=2, hidden=16, layers=1,
                             heads=2, kv=1, weight='pretrain_real')
        meta_saved['vocab_size'] = len(base)
        meta_saved['tokenizer_identity_sha256'] = old_id
        (wobj, rdata), _m = rt_pair(43, meta_saved, 0, 2)
        rp = os.path.join(self.tmp, 'olds_resume.pth')
        torch.save(rdata, rp)
        expect = dict(meta_saved)
        expect['tokenizer_identity_sha256'] = new_id
        with self.assertRaises(tu.ResumeError) as ctx3:
            tu.load_resume_strict(rp, expect, require_scaler=False)
        self.assertEqual(ctx3.exception.code, 5)

    # ---- special / stop ids ----
    def test_resolve_special_ids_reviewed_tokenizer_shared_pad_and_distinct_turn_end(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        vocab = tok.get_vocab()
        self.assertEqual(vocab[rr.DOC_END_TOKEN], 0)
        self.assertEqual(vocab[rr.TURN_END_TOKEN], 2)
        self.assertEqual(tok.convert_tokens_to_ids(rr.DOC_END_TOKEN), 0)
        self.assertEqual(tok.convert_tokens_to_ids(rr.TURN_END_TOKEN), 2)
        self.assertEqual(tok.convert_ids_to_tokens(0), rr.DOC_END_TOKEN)
        self.assertEqual(tok.convert_ids_to_tokens(2), rr.TURN_END_TOKEN)
        self.assertEqual(tok.pad_token, rr.DOC_END_TOKEN)
        self.assertEqual(tok.eos_token, rr.DOC_END_TOKEN)
        self.assertEqual(tok.pad_token_id, 0)
        sp = rr.resolve_special_ids(tok, strict=True)
        self.assertEqual(sp['doc_end'], 0)
        self.assertEqual(sp['turn_end'], 2)
        self.assertEqual(sp['pad'], 0, 'legitimate shared padding at document-end id 0 must be preserved')
        self.assertEqual(sp['doc_end'], sp['pad'])
        self.assertNotEqual(sp['doc_end'], sp['turn_end'],
                            'document end (0) and assistant turn end (2) must stay distinct')
        self.assertEqual(sp['chat_stop'], [0, 2])
        self.assertEqual(sp['raw_stop'], [0])
        self.assertEqual(rr.chat_stop_ids(tok), [0, 2])

    def test_resolve_special_ids_rejects_missing_failed_unknown_incompatible(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        turn = rr.TURN_END_TOKEN
        doc = rr.DOC_END_TOKEN

        def raise_turn(t):
            if t == turn:
                raise RuntimeError('lookup failed')
            return base.convert_tokens_to_ids(t)

        def unknown_as_unk(t):
            v = base.get_vocab()
            return base.unk_token_id if t not in v else int(v[t])

        cases = {
            'missing eos_token': _I4TokProxy(base, eos_token=None),
            'missing pad_token': _I4TokProxy(base, pad_token=None),
            'missing eos_token_id': _I4TokProxy(base, eos_token_id=None),
            'missing turn membership': _I4TokProxy(
                base, get_vocab=lambda: {k: v for k, v in base.get_vocab().items() if k != turn}),
            'missing doc membership': _I4TokProxy(
                base, get_vocab=lambda: {k: v for k, v in base.get_vocab().items() if k != doc}),
            'failed lookup': _I4TokProxy(base, convert_tokens_to_ids=raise_turn),
            'unknown substitution': _I4TokProxy(
                base, eos_token='<|definitely-missing|>', convert_tokens_to_ids=unknown_as_unk),
            'roundtrip mismatch': _I4TokProxy(
                base, convert_ids_to_tokens=lambda i, *a, **k: (
                    '<|wrong|>' if i == rr._TURN_END_EXPECTED_ID else base.convert_ids_to_tokens(i, *a, **k))),
            'incompatible eos_token_id': _I4TokProxy(base, eos_token_id=5),
            'incompatible pad_token': _I4TokProxy(base, pad_token=turn),
            'incompatible pad_token_id': _I4TokProxy(base, pad_token_id=9),
        }
        for name, tok in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(rr.ResolutionError) as ctx:
                    rr.resolve_special_ids(tok, strict=True)
                self.assertEqual(ctx.exception.code, rr.E_DIMS, name)

    def test_chat_stop_ids_rejects_failed_unknown_incompatible(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        turn = rr.TURN_END_TOKEN

        def raise_turn(t):
            if t == turn:
                raise RuntimeError('lookup failed')
            return base.convert_tokens_to_ids(t)

        def unknown_as_unk(t):
            v = base.get_vocab()
            return base.unk_token_id if t not in v else int(v[t])

        cases = {
            'missing eos_token_id': _I4TokProxy(base, eos_token_id=None),
            'missing turn membership': _I4TokProxy(
                base, get_vocab=lambda: {k: v for k, v in base.get_vocab().items() if k != turn}),
            'failed lookup': _I4TokProxy(base, convert_tokens_to_ids=raise_turn),
            'unknown substitution': _I4TokProxy(
                base, convert_tokens_to_ids=lambda t: (
                    base.unk_token_id if t == turn else base.convert_tokens_to_ids(t))),
            'incompatible turn id': _I4TokProxy(
                base, convert_tokens_to_ids=lambda t: (
                    5 if t == turn else base.convert_tokens_to_ids(t))),
            'roundtrip mismatch': _I4TokProxy(
                base, convert_ids_to_tokens=lambda i, *a, **k: (
                    '<|wrong|>' if i == rr._TURN_END_EXPECTED_ID else base.convert_ids_to_tokens(i, *a, **k))),
        }
        for name, tok in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(rr.ResolutionError) as ctx:
                    rr.chat_stop_ids(tok)
                self.assertEqual(ctx.exception.code, rr.E_DIMS, name)

    # ---- scalar and multiple stop generation ----
    def _scripted_model(self, vocab, script):
        from types import SimpleNamespace
        torch.manual_seed(0)
        cfg = WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           num_key_value_heads=1, vocab_size=vocab, use_moe=False)
        model = WameedForCausalLM(cfg)
        state = {'base': None, 'step': 0}

        def forward(input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kw):
            seq = input_ids.shape[1]
            if state['base'] is None or seq <= state['base']:
                state['base'] = seq
                state['step'] = 0
            logits = torch.zeros(input_ids.shape[0], seq, vocab)
            for b in range(input_ids.shape[0]):
                toks = script[b] if b < len(script) else script[0]
                t = toks[state['step']] if state['step'] < len(toks) else toks[-1]
                logits[b, -1, t] = 100.0
            state['step'] += 1
            return SimpleNamespace(logits=logits, past_key_values=None)

        model.forward = forward
        model.eval()
        return model

    def test_scalar_and_multiple_stops_per_row_with_deterministic_logits(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        vocab = len(tok)
        stop = rr.chat_stop_ids(tok)
        self.assertEqual(stop, [0, 2])
        doc_stop, turn_stop = stop[0], stop[1]
        ord_a, ord_b, ord_c = 111, 222, 333
        prompt = torch.tensor([[1, 5, 9]])
        plen = 3
        # cut_after_first_stop scalar vs list
        seq = torch.tensor([ord_a, turn_stop, ord_b, doc_stop])
        self.assertEqual(rr.cut_after_first_stop(seq, [doc_stop, turn_stop]).tolist(), [ord_a])
        self.assertEqual(rr.cut_after_first_stop(seq, turn_stop).tolist(), [ord_a])
        self.assertEqual(rr.cut_after_first_stop(seq, doc_stop).tolist(), [ord_a, turn_stop, ord_b])
        seq2 = torch.tensor([ord_a, doc_stop, ord_b, turn_stop])
        self.assertEqual(rr.cut_after_first_stop(seq2, doc_stop).tolist(), [ord_a])
        self.assertEqual(rr.cut_after_first_stop(seq2, turn_stop).tolist(), [ord_a, doc_stop, ord_b])
        self.assertEqual(rr.cut_after_first_stop(torch.tensor([ord_a, ord_b]), turn_stop).tolist(),
                         [ord_a, ord_b])
        self.assertEqual(rr.cut_after_first_stop(torch.tensor([doc_stop, ord_a]), doc_stop).tolist(), [])
        # scalar stop generation: only the scalar stop token ends generation
        m1 = self._scripted_model(vocab, [[ord_a, doc_stop, ord_b, turn_stop, ord_c]])
        out1 = m1.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                           eos_token_id=turn_stop, use_cache=False)
        new1 = out1[0, plen:]
        self.assertEqual(new1.tolist(), [ord_a, doc_stop, ord_b, turn_stop])
        self.assertEqual(rr.cut_after_first_stop(new1, turn_stop).tolist(), [ord_a, doc_stop, ord_b])
        m2 = self._scripted_model(vocab, [[ord_a, turn_stop, ord_b, doc_stop, ord_c]])
        out2 = m2.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                           eos_token_id=doc_stop, use_cache=False)
        new2 = out2[0, plen:]
        self.assertEqual(new2.tolist(), [ord_a, turn_stop, ord_b, doc_stop])
        self.assertEqual(rr.cut_after_first_stop(new2, doc_stop).tolist(), [ord_a, turn_stop, ord_b])
        m3 = self._scripted_model(vocab, [[doc_stop, ord_a]])
        out3 = m3.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                           eos_token_id=doc_stop, use_cache=False)
        self.assertEqual(out3[0, plen:].tolist(), [doc_stop])
        self.assertEqual(rr.cut_after_first_stop(out3[0, plen:], doc_stop).tolist(), [])
        # multiple stops with different stop times per batch row
        batch_prompt = torch.tensor([[1, 5, 9], [1, 5, 9], [1, 5, 9]])
        batch_script = [[ord_a, turn_stop, ord_b, doc_stop],
                        [ord_b, ord_b, doc_stop, ord_a],
                        [ord_c, ord_c, ord_c]]
        mb = self._scripted_model(vocab, batch_script)
        outb = mb.generate(inputs=batch_prompt, max_new_tokens=4, do_sample=False,
                           eos_token_id=stop, use_cache=False)
        raw = [outb[b, plen:].tolist() for b in range(3)]
        cut = [rr.cut_after_first_stop(outb[b, plen:], stop).tolist() for b in range(3)]
        # HF batched generation may pad a finished row with pad_token_id for the remaining
        # steps; what matters is the first real stop position per row and that no content
        # generated after the stop ever leaks into the cut or the raw row.
        self.assertEqual(raw[0][:2], [ord_a, turn_stop], 'row0 must stop at turn end on step 2')
        self.assertEqual(cut[0], [ord_a])
        self.assertTrue(all(t == tok.pad_token_id for t in raw[0][2:]),
                        'row0 after its stop must only hold padding: %r' % (raw[0],))
        self.assertEqual(raw[1][:3], [ord_b, ord_b, doc_stop], 'row1 must stop at doc end on step 3')
        self.assertEqual(cut[1], [ord_b, ord_b])
        self.assertTrue(all(t == tok.pad_token_id for t in raw[1][3:]),
                        'row1 after its stop must only hold padding: %r' % (raw[1],))
        self.assertEqual(raw[2], [ord_c, ord_c, ord_c, ord_c], 'row2 must hit max_new_tokens')
        self.assertEqual(cut[2], [ord_c, ord_c, ord_c, ord_c])
        self.assertNotIn(ord_b, raw[0])
        self.assertNotIn(ord_a, raw[1])
        self.assertLess(len(cut[0]), len(cut[1]), 'rows must stop at different times')


class Item5EntryPointTests(unittest.TestCase):
    """Correction 5: actual runtime/export entry points, strict stages, legacy gating,
    cwd independence, conversion executable path and generation budgets."""

    @classmethod
    def setUpClass(cls):
        import contextlib
        import io
        cls._ctx = contextlib
        cls._io = io
        cls.tmp = tempfile.mkdtemp(prefix='i5_', dir=TMP_ROOT)
        cls.tok, cls.vocab, cls.ident = real_tok()
        cls.f384 = cls._make_fixture(
            os.path.join(cls.tmp, 'f384'), weight='full_sft', stage='full_sft',
            hidden=384, layers=6, heads=8, kv=4, seed=101)

    @classmethod
    def _cwd(cls, path):
        class _C:
            def __enter__(self_inner):
                self_inner.old = os.getcwd()
                os.chdir(path)
            def __exit__(self_inner, *exc):
                os.chdir(self_inner.old)
        return _C()

    @staticmethod
    def _new_dir(parent):
        return tempfile.mkdtemp(prefix='i5c_', dir=parent)

    @staticmethod
    def _make_fixture(root, weight='full_sft', stage='full_sft', hidden=16,
                      layers=2, heads=2, kv=1, seed=3, E=1, B=1):
        out_dir = os.path.join(root, 'out')
        ckp_dir = os.path.join(root, 'ckp')
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(ckp_dir, exist_ok=True)
        meta = rt_meta(stage=stage, session='sess-%s-%d-%s' % (weight, hidden, stage),
                       E=E, B=B, hidden=hidden, layers=layers, heads=heads, kv=kv,
                       weight=weight)
        model = rt_model(seed, hidden=hidden, layers=layers, heads=heads, kv=kv)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
        wpath = os.path.join(out_dir, '%s_%d.pth' % (weight, hidden))
        rpath = os.path.join(ckp_dir, '%s_%d_resume.pth' % (weight, hidden))
        tu.commit_generation(wpath, rpath, wobj, rdata)
        tu.publish_final_output(wpath, rpath, meta, stage=stage,
                                session_id=meta['session_id'])
        return {'root': root, 'out': out_dir, 'ckp': ckp_dir, 'wpath': wpath,
                'rpath': rpath, 'meta': meta, 'seed': seed}

    def _legacy_weight(self, path, hidden=16, layers=2, heads=None, kv=None, seed=9):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.manual_seed(seed)
        kwargs = {}
        if heads is not None:
            kwargs['num_attention_heads'] = heads
        if kv is not None:
            kwargs['num_key_value_heads'] = kv
        cfg = WameedConfig(hidden_size=hidden, num_hidden_layers=layers,
                           vocab_size=self.vocab, use_moe=False, **kwargs)
        model = WameedForCausalLM(cfg)
        tu.atomic_torch_save({k: v.detach().half().cpu()
                              for k, v in model.state_dict().items()}, path)
        return sha(path)

    def _quiet_init(self, module, args):
        with self._ctx.redirect_stdout(self._io.StringIO()):
            return module.init_model(args)

    def test_eval_llm_parser_discovers_384x6_root_and_scripts_and_defaults(self):
        import eval_llm as el
        parser = el.build_parser()
        defaults = parser.parse_args([])
        self.assertIsNone(defaults.hidden_size)
        self.assertIsNone(defaults.num_hidden_layers)
        self.assertIsNone(defaults.use_moe)
        self.assertEqual(defaults.task_mode, 'chat')
        self.assertEqual(int(defaults.allow_legacy), 0)
        with self._cwd(os.path.join(ROOT, 'scripts')):
            cwd_defaults = parser.parse_args([])
        self.assertEqual(os.path.normcase(os.path.abspath(cwd_defaults.load_from)),
                         os.path.normcase(MODEL_DIR))
        self.assertEqual(os.path.normcase(os.path.abspath(cwd_defaults.save_dir)),
                         os.path.normcase(os.path.join(ROOT, 'out')))
        self.assertEqual(os.path.normcase(os.path.abspath(defaults.load_from)),
                         os.path.normcase(MODEL_DIR))
        for cwd in (ROOT, os.path.join(ROOT, 'scripts')):
            args = parser.parse_args(['--save_dir', self.f384['out'],
                                      '--load_from', MODEL_DIR, '--device', 'cpu'])
            with self._cwd(cwd):
                model, _tok, info = self._quiet_init(el, args)
            self.assertEqual(model.config.hidden_size, 384)
            self.assertEqual(model.config.num_hidden_layers, 6)
            self.assertTrue(info['verified'])
            rec1 = json.load(open(tu._record_path(self.f384['wpath']), encoding='utf-8'))
            self.assertEqual(info['weight_path'],
                             rec_weight_path(self.f384['wpath'], rec1))
            self.assertEqual(info['weight_sha256'], rec1['files']['weight']['sha256'])

    def test_eval_llm_conflicts_missing_sft_custom_ambiguous_and_legacy(self):
        import eval_llm as el
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=5)
        parser = el.build_parser()

        def parse(out_dir, extra=None):
            return parser.parse_args(['--save_dir', out_dir, '--load_from', MODEL_DIR,
                                      '--device', 'cpu'] + list(extra or []))

        model, _tok, info = self._quiet_init(el, parse(fx['out']))
        self.assertEqual((model.config.hidden_size, model.config.num_hidden_layers),
                         (16, 2))
        self.assertTrue(info['verified'])
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(fx['out'], ['--num_hidden_layers', '3']))
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(fx['out'], ['--use_moe', '1']))
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(fx['out'], ['--hidden_size', '32']))
        self.assertEqual(ctx.exception.code, rr.E_MISSING)

        # missing full_sft never selects pretraining by itself
        pre = self._make_fixture(os.path.join(tmp, 'pre'), weight='pretrain',
                                 stage='pretrain', hidden=16, layers=2, heads=2,
                                 kv=1, seed=6)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(pre['out']))
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(pre['out'], ['--weight', 'pretrain']))
        # the pretraining record contradicts the required chat stage: refuse it
        # rather than coercing the record or falling back to another artifact
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        model, _tok, info = self._quiet_init(
            el, parse(pre['out'], ['--weight', 'pretrain', '--task_mode', 'pretrain']))
        self.assertTrue(info['verified'])
        self.assertEqual(model.config.hidden_size, 16)

        # custom weight names use the recorded stage, not the filename
        cust = self._make_fixture(os.path.join(tmp, 'cust'), weight='custom_chat',
                                  stage='full_sft', hidden=16, layers=2, heads=2,
                                  kv=1, seed=7)
        model, _tok, info = self._quiet_init(
            el, parse(cust['out'], ['--weight', 'custom_chat', '--task_mode', 'chat']))
        self.assertTrue(info['verified'])
        cust_raw = self._make_fixture(os.path.join(tmp, 'cust_raw'), weight='custom_raw',
                                      stage='pretrain', hidden=16, layers=2, heads=2,
                                      kv=1, seed=8)
        model, _tok, info = self._quiet_init(
            el, parse(cust_raw['out'], ['--weight', 'custom_raw',
                                        '--task_mode', 'pretrain']))
        self.assertTrue(info['verified'])

        # ambiguous records rejected; explicit size resolves
        amb = os.path.join(tmp, 'amb')
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=16,
                           layers=2, heads=2, kv=1, seed=9)
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=32,
                           layers=2, heads=2, kv=1, seed=10)
        amb_out = os.path.join(amb, 'out')
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(amb_out))
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        model, _tok, info = self._quiet_init(el, parse(amb_out, ['--hidden_size', '16']))
        self.assertEqual(model.config.hidden_size, 16)

        # unverified chat models are rejected even with opt-in + digest
        leg = os.path.join(tmp, 'leg')
        leg_out = os.path.join(leg, 'out')
        sha_chat = self._legacy_weight(os.path.join(leg_out, 'full_sft_16.pth'),
                                       hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(leg_out, ['--allow_legacy', '1',
                                                 '--legacy_sha256', sha_chat]))
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        # supported historical raw needs opt-in AND matching expected digest
        sha_raw = self._legacy_weight(os.path.join(leg_out, 'pretrain_16.pth'),
                                      hidden=16, layers=2, heads=8, kv=4)
        raw_base = ['--weight', 'pretrain', '--task_mode', 'pretrain',
                    '--hidden_size', '16', '--num_hidden_layers', '2']
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(leg_out, raw_base + ['--allow_legacy', '1']))
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(leg_out, raw_base + [
                '--allow_legacy', '1', '--legacy_sha256', '0' * 64]))
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        model, _tok, info = self._quiet_init(el, parse(leg_out, raw_base + [
            '--allow_legacy', '1', '--legacy_sha256', sha_raw]))
        self.assertFalse(info['verified'])
        self.assertEqual(info['state'], 'legacy')
        self.assertEqual(info['weight_sha256'], sha_raw)
        self.assertEqual((model.config.hidden_size, model.config.num_hidden_layers,
                          model.config.num_attention_heads,
                          model.config.num_key_value_heads), (16,2,8,4))

    def test_eval_llm_main_runs_and_validates_generation_budget_and_lora(self):
        import eval_llm as el
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=21)
        base = ['--save_dir', fx['out'], '--load_from', MODEL_DIR, '--device', 'cpu',
                '--prompts', 'مرحبا', '--show_speed', '0', '--stop_at_sentence', '0']
        with self._ctx.redirect_stdout(self._io.StringIO()):
            el.main(base + ['--max_new_tokens', '1'])
        with self.assertRaises(rr.ResolutionError) as ctx:
            with self._ctx.redirect_stdout(self._io.StringIO()):
                el.main(base + ['--max_new_tokens', '0'])
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # adapter uses the effective dimensions discovered from the record
        import model.model_lora as lora
        src = rt_model(21, hidden=16, layers=2, heads=2, kv=1)
        lora.apply_lora(src, rank=2)
        lora.save_lora(src, os.path.join(fx['out'], 'lora_identity_16.pth'))
        args = el.build_parser().parse_args(base + [
            '--max_new_tokens', '1', '--lora_weight', 'lora_identity', '--lora_rank', '2'])
        model, _tok, info = self._quiet_init(el, args)
        self.assertTrue(any(hasattr(m, 'lora') for m in model.modules()))
        self.assertEqual(model.config.hidden_size, 16)

    def test_server_and_toolcall_parsers_discover_384x6_and_main_offline(self):
        import scripts.serve_openai_api as srv
        import scripts.eval_toolcall as tc
        from unittest import mock
        for mod in (srv, tc):
            defaults = mod.build_parser().parse_args([])
            self.assertIsNone(defaults.hidden_size)
            self.assertIsNone(defaults.num_hidden_layers)
            self.assertIsNone(defaults.use_moe)
            self.assertEqual(defaults.task_mode, 'chat')
            self.assertEqual(os.path.normcase(os.path.abspath(defaults.load_from)),
                             os.path.normcase(MODEL_DIR))
            self.assertEqual(os.path.normcase(os.path.abspath(defaults.save_dir)),
                             os.path.normcase(os.path.join(ROOT, 'out')))
        # server main offline without opening a port: discovers 384x6 SFT fixture
        captured = {}
        orig_run = srv.uvicorn.run
        srv.uvicorn.run = lambda app_, **kw: captured.update(app=app_, **kw)
        try:
            with self._ctx.redirect_stdout(self._io.StringIO()):
                srv.main(['--save_dir', self.f384['out'], '--load_from', MODEL_DIR,
                          '--device', 'cpu'])
        finally:
            srv.uvicorn.run = orig_run
        self.assertIs(captured.get('app'), srv.app)
        self.assertEqual(captured.get('host'), '0.0.0.0')
        self.assertEqual(captured.get('port'), 8998)
        self.assertTrue(any(getattr(r, 'path', None) == '/v1/chat/completions'
                            for r in srv.app.routes))
        self.assertEqual(srv.model.config.hidden_size, 384)
        self.assertEqual(srv.model.config.num_hidden_layers, 6)
        self.assertEqual(srv.CHAT_STOP, [0, 2])
        # tool evaluator main offline from scripts directory: discovers 384x6
        tc_captured = {}
        orig_tc_init = tc.init_model

        def wrapped_init(args):
            out = orig_tc_init(args)
            tc_captured['res'] = out
            return out

        tc.init_model = wrapped_init
        orig_cases = tc.TEST_CASES
        tc.TEST_CASES = [{'prompt': 'احسب 2+2', 'tools': ['calculate_math']}]
        try:
            with self._cwd(os.path.join(ROOT, 'scripts')):
                with mock.patch('builtins.input', return_value='0'):
                    with self._ctx.redirect_stdout(self._io.StringIO()):
                        tc.main(['--backend', 'local', '--save_dir', self.f384['out'],
                                 '--load_from', MODEL_DIR, '--device', 'cpu',
                                 '--max_new_tokens', '1', '--temperature', '0.9',
                                 '--show_speed', '0'])
        finally:
            tc.init_model = orig_tc_init
            tc.TEST_CASES = orig_cases
        tm, _tt = tc_captured['res']
        self.assertEqual(tm.config.hidden_size, 384)
        self.assertEqual(tm.config.num_hidden_layers, 6)
        # client overrides preserved for API backend
        class _Completions:
            def __init__(self):
                self.kwargs = None
            def create(self, **kw):
                self.kwargs = kw
                return type('R', (), {'choices': [type('C', (), {'message':
                    type('M', (), {'content': 'done', 'tool_calls': None})()})()]})()
        class _Client:
            def __init__(self):
                self.chat = type('Chat', (), {'completions': _Completions()})()
        client = _Client()
        args = type('A', (), {'api_model': 'custom-model', 'temperature': 0.25,
                              'top_p': 0.75})()
        with self._ctx.redirect_stdout(self._io.StringIO()):
            content, calls = tc.chat_api(client, [{'role': 'user', 'content': 'x'}],
                                         [{'type': 'function'}], args, stream=False)
        self.assertEqual(content, 'done')
        self.assertIsNone(calls)
        kw = client.chat.completions.kwargs
        self.assertEqual(kw['model'], 'custom-model')
        self.assertEqual(kw['stream'], False)
        self.assertEqual(kw['max_tokens'], 8192)
        self.assertAlmostEqual(kw['temperature'], 0.25)
        self.assertAlmostEqual(kw['top_p'], 0.75)
        self.assertEqual(kw['messages'], [{'role': 'user', 'content': 'x'}])
        self.assertEqual(kw['tools'], [{'type': 'function'}])
        # tool evaluator does not send full_sft legacy requests to pretraining
        tiny = self._make_fixture(os.path.join(self._new_dir(self.tmp), 't'),
                                  weight='full_sft', stage='full_sft', hidden=16,
                                  layers=2, heads=2, kv=1, seed=22)
        for mod in (srv, tc):
            p = mod.build_parser()

            def parse(extra):
                return p.parse_args(['--save_dir', tiny['out'], '--load_from',
                                     MODEL_DIR, '--device', 'cpu'] + list(extra))

            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, parse(['--num_hidden_layers', '3']))
            self.assertEqual(ctx.exception.code, rr.E_DIMS)
            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, parse(['--use_moe', '1']))
            self.assertEqual(ctx.exception.code, rr.E_DIMS)
            loaded = self._quiet_init(mod, parse([]))
            self.assertEqual(loaded[0].config.hidden_size, 16)
            # missing SFT rejected, unverified chat rejected even with opt-in+digest
            pre = self._make_fixture(os.path.join(self._new_dir(self.tmp), 'p'),
                                     weight='pretrain', stage='pretrain', hidden=16,
                                     layers=2, heads=2, kv=1, seed=23)
            p_pre = mod.build_parser().parse_args([
                '--save_dir', pre['out'], '--load_from', MODEL_DIR, '--device', 'cpu'])
            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, p_pre)
            self.assertEqual(ctx.exception.code, rr.E_MISSING)
            leg = os.path.join(self._new_dir(self.tmp), 'leg')
            sha_leg = self._legacy_weight(os.path.join(leg, 'out', 'full_sft_16.pth'),
                                          hidden=16, layers=2, heads=2, kv=1)
            p_leg = mod.build_parser().parse_args([
                '--save_dir', os.path.join(leg, 'out'), '--load_from', MODEL_DIR,
                '--device', 'cpu', '--allow_legacy', '1',
                '--legacy_sha256', sha_leg])
            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, p_leg)
            self.assertEqual(ctx.exception.code, rr.E_MISSING)

    def test_convert_main_executable_tiny_export_reload_legacy_and_transformers(self):
        import scripts.convert_model as cm
        import eval_llm as el
        from transformers import AutoModelForCausalLM
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=31)
        before = {p: open(p, 'rb').read() for p in
                  (fx['wpath'], fx['rpath'], tu._record_path(fx['wpath']))}
        script = os.path.join(ROOT, 'scripts', 'convert_model.py')
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        exports = []
        for idx, cwd in enumerate((ROOT, os.path.join(ROOT, 'scripts'))):
            exp = os.path.join(tmp, 'export_%d' % idx)
            p = subprocess.run([PY, '-B', script, '--save_dir', fx['out'],
                                '--weight', 'full_sft', '--output_dir', exp,
                                '--dtype', 'float32'], cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', timeout=300)
            self.assertEqual(p.returncode, 0, p.stdout)
            cfg = json.load(open(os.path.join(exp, 'config.json'), encoding='utf-8'))
            self.assertEqual(cfg['hidden_size'], 16)
            self.assertEqual(cfg['num_hidden_layers'], 2)
            self.assertEqual(cfg['num_attention_heads'], 2)
            self.assertEqual(cfg['num_key_value_heads'], 1)
            reloaded = AutoModelForCausalLM.from_pretrained(exp)
            self.assertEqual(reloaded.config.hidden_size, 16)
            out = reloaded(input_ids=torch.tensor([[1, 2, 3]]))
            self.assertEqual(out.logits.shape[-1], self.vocab)
            expected = rt_model(31, hidden=16, layers=2, heads=2, kv=1)
            sd = reloaded.state_dict()
            key = 'model.embed_tokens.weight'
            self.assertTrue(torch.equal(sd[key].float(),
                                        expected.state_dict()[key].half().float()),
                            'exported/reloaded embedding differs from certified fixture')
            exports.append(exp)
        for p, data in before.items():
            self.assertEqual(open(p, 'rb').read(), data, 'conversion mutated source %s' % p)
        # Transformers path in eval_llm still loads exported model
        t_args = type('A', (), {'load_from': exports[0], 'save_dir': fx['out'],
                                'weight': 'full_sft', 'lora_weight': 'None',
                                'lora_rank': 16, 'hidden_size': None,
                                'num_hidden_layers': None, 'use_moe': None,
                                'inference_rope_scaling': False, 'device': 'cpu'})()
        with self._ctx.redirect_stdout(self._io.StringIO()):
            lm, _tok, info = el.init_model(t_args)
        self.assertIsNone(info)
        self.assertEqual(lm.config.hidden_size, 16)
        # in-process main: conflicts, missing SFT, ambiguous, custom names, legacy raw
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', fx['out'], '--weight', 'full_sft', '--output_dir',
                     os.path.join(tmp, 'bad_layers'), '--num_hidden_layers', '3'])
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', fx['out'], '--weight', 'full_sft', '--output_dir',
                     os.path.join(tmp, 'bad_moe'), '--use_moe', '1'])
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        pre = self._make_fixture(os.path.join(tmp, 'pre'), weight='pretrain',
                                 stage='pretrain', hidden=16, layers=2, heads=2,
                                 kv=1, seed=32)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', pre['out'], '--weight', 'full_sft',
                     '--output_dir', os.path.join(tmp, 'miss_sft')])
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        cust = self._make_fixture(os.path.join(tmp, 'cust'), weight='custom_export',
                                  stage='full_sft', hidden=16, layers=2, heads=2,
                                  kv=1, seed=33)
        exp_custom = os.path.join(tmp, 'export_custom')
        cm.main(['--save_dir', cust['out'], '--weight', 'custom_export',
                 '--task_mode', 'chat', '--output_dir', exp_custom, '--dtype', 'float32'])
        self.assertTrue(os.path.exists(os.path.join(exp_custom, 'config.json')))
        amb = os.path.join(tmp, 'amb')
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=16,
                           layers=2, heads=2, kv=1, seed=34)
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=32,
                           layers=2, heads=2, kv=1, seed=35)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', os.path.join(amb, 'out'), '--weight', 'full_sft',
                     '--output_dir', os.path.join(tmp, 'amb_exp')])
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        leg = os.path.join(tmp, 'leg')
        leg_out = os.path.join(leg, 'out')
        sha_raw = self._legacy_weight(os.path.join(leg_out, 'pretrain_16.pth'),
                                      hidden=16, layers=2, heads=8, kv=4)
        base_leg = ['--save_dir', leg_out, '--weight', 'pretrain',
                    '--hidden_size', '16', '--num_hidden_layers', '2',
                    '--task_mode', 'pretrain', '--dtype', 'float32']
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(base_leg + ['--allow_legacy', '1', '--output_dir',
                                os.path.join(tmp, 'leg_nodigest')])
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(base_leg + ['--allow_legacy', '1', '--legacy_sha256', '0' * 64,
                                '--output_dir', os.path.join(tmp, 'leg_bad')])
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        exp_leg = os.path.join(tmp, 'leg_ok')
        cm.main(base_leg + ['--allow_legacy', '1', '--legacy_sha256', sha_raw,
                            '--output_dir', exp_leg])
        cfg = json.load(open(os.path.join(exp_leg, 'config.json'), encoding='utf-8'))
        self.assertEqual((cfg['hidden_size'], cfg['num_hidden_layers'],
                          cfg['num_attention_heads'], cfg['num_key_value_heads']),
                         (16, 2, 8, 4))
        sha_chat = self._legacy_weight(os.path.join(leg_out, 'full_sft_16.pth'),
                                       hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', leg_out, '--weight', 'full_sft',
                     '--hidden_size', '16', '--num_hidden_layers', '2',
                     '--task_mode', 'chat', '--allow_legacy', '1',
                     '--legacy_sha256', sha_chat, '--output_dir',
                     os.path.join(tmp, 'leg_chat')])
        self.assertEqual(ctx.exception.code, rr.E_MISSING)

    def test_understanding_main_generate_conflicts_legacy_and_score_only(self):
        import scripts.eval_understanding as eu
        from pathlib import Path
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=41)
        corpus = os.path.join(tmp, 'corpus')
        os.makedirs(corpus)
        with open(os.path.join(corpus, 'sft_real_arabic.jsonl'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال', 'response': 'جواب'},
                               ensure_ascii=False) + '\n')
        with open(os.path.join(corpus, 'eval_understanding.jsonl'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال مختلف', 'response': 'جواب'},
                               ensure_ascii=False) + '\n')
        with open(os.path.join(corpus, 'eval_understanding.provenance.jsonl'),
                  'w', encoding='utf-8') as f:
            f.write(json.dumps({'category': 'fact', 'fact_id': 'f1'}) + '\n')
        out1 = os.path.join(tmp, 'scores_tiny')
        with self._ctx.redirect_stdout(self._io.StringIO()):
            eu.main(['--checkpoint', fx['wpath'], '--output-dir', out1,
                     '--corpus-dir', corpus, '--max-new-tokens', '1'])
        self.assertTrue(os.path.exists(os.path.join(out1, 'scores.json')))
        self.assertTrue(os.path.exists(os.path.join(out1, 'sft_fit_predictions.jsonl')))
        out384 = os.path.join(tmp, 'scores_384')
        with self._ctx.redirect_stdout(self._io.StringIO()):
            eu.main(['--checkpoint', self.f384['wpath'], '--output-dir', out384,
                     '--corpus-dir', corpus, '--max-new-tokens', '1'])
        self.assertTrue(os.path.exists(os.path.join(out384, 'scores.json')))
        self.assertEqual(json.load(open(os.path.join(out384, 'scores.json'),
                                        encoding='utf-8'))['sft_fit']['count'], 1)
        # explicit conflicting dims rejected against filename/record
        with self.assertRaises(rr.ResolutionError) as ctx:
            eu.generate(Path(fx['wpath']), [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_bad_layers', 1, 16, 3)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            eu.generate(Path(fx['wpath']), [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_bad_hidden', 1, 32, 2)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # legacy/unverified chat rejected even with opt-in + digest
        leg = os.path.join(tmp, 'leg')
        sha_leg = self._legacy_weight(os.path.join(leg, 'out', 'full_sft_16.pth'),
                                      hidden=16, layers=6, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            eu.generate(Path(leg) / 'out' / 'full_sft_16.pth',
                        [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_leg', 1, None, None,
                        allow_legacy=True, expected_legacy_sha256=sha_leg)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        # score-only through main stays model-free (no torch/runtime import)
        sft_pred = os.path.join(tmp, 'sft_preds.jsonl')
        held_pred = os.path.join(tmp, 'held_preds.jsonl')
        with open(sft_pred, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال', 'prediction': 'جواب'},
                               ensure_ascii=False) + '\n')
        with open(held_pred, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال مختلف', 'prediction': 'جواب'},
                               ensure_ascii=False) + '\n')
        out_score = os.path.join(tmp, 'scores_only')
        code = (
            'import sys\n'
            'sys.path.insert(0, %r)\n'
            'import scripts.eval_understanding as eu\n'
            'eu.main(["--score-only", "--sft-predictions", %r, "--held-predictions", %r,\n'
            '         "--output-dir", %r, "--corpus-dir", %r])\n'
            'assert "torch" not in sys.modules, "score-only imported torch"\n'
            'assert "trainer.runtime_resolution" not in sys.modules\n'
        ) % (ROOT, sft_pred, held_pred, out_score, corpus)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        p = subprocess.run([PY, '-B', '-c', code], cwd=ROOT, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertTrue(os.path.exists(os.path.join(out_score, 'scores.json')))

    def test_resolve_native_legacy_digest_stage_and_moe_conflicts(self):
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=51)
        rec = json.load(open(tu._record_path(fx['wpath']), encoding='utf-8'))
        wsha = rec['files']['weight']['sha256']
        # dense fixture with explicit conflicting MoE must be rejected, discovered or explicit
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(fx['out'], 'full_sft', hidden_size=None,
                              use_moe=True, expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                              use_moe=True, expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # unspecified use_moe and omitted hidden discover the single certified fixture
        res = rr.resolve_native(fx['out'], 'full_sft', hidden_size=None,
                                expected_stage='full_sft')
        self.assertTrue(res.verified)
        self.assertEqual(res.selection.weight_sha256, wsha)
        # independently supplied expected digest must agree for a verified generation
        res_ok = rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                                   use_moe=False, expected_stage='full_sft',
                                   expected_sha256=wsha)
        self.assertTrue(res_ok.verified)
        self.assertEqual(res_ok.selection.weight_sha256, wsha)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                              use_moe=False, expected_stage='full_sft',
                              expected_sha256='0' * 64)
        self.assertEqual(ctx.exception.code, rr.E_MIXED)

        # historical raw weight: opt-in AND expected digest required, digest verified
        leg = os.path.join(tmp, 'leg')
        leg_out = os.path.join(leg, 'out')
        sha_raw = self._legacy_weight(os.path.join(leg_out, 'pretrain_16.pth'),
                                      hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'pretrain', hidden_size=16, use_moe=False,
                              expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'pretrain', hidden_size=16, use_moe=False,
                              expected_stage='pretrain', allow_legacy=True,
                              expected_legacy_sha256='0' * 64)
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        lres = rr.resolve_native(leg_out, 'pretrain', hidden_size=16, use_moe=False,
                                 expected_stage='pretrain', allow_legacy=True,
                                 expected_legacy_sha256=sha_raw)
        self.assertEqual(lres.state, 'legacy')
        self.assertFalse(lres.verified)
        self.assertEqual(lres.legacy_sha256, sha_raw)
        # unknown hidden size can never resolve a legacy file
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'pretrain', hidden_size=None,
                              expected_stage='pretrain', allow_legacy=True,
                              expected_legacy_sha256=sha_raw)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        lm, _tok, info = rr.load_verified_native(
            leg_out, 'pretrain', tokenizer_path=MODEL_DIR, hidden_size=16,
            num_hidden_layers=2, expected_stage='pretrain', allow_legacy=True,
            expected_legacy_sha256=sha_raw)
        self.assertFalse(info['verified'])
        self.assertEqual(info['state'], 'legacy')
        self.assertEqual(info['weight_sha256'], sha_raw)
        self.assertEqual((lm.config.hidden_size, lm.config.num_hidden_layers,
                          lm.config.num_attention_heads,
                          lm.config.num_key_value_heads), (16, 2, 8, 4))
        # a custom raw target keeps the explicit pretrain stage
        sha_custom = self._legacy_weight(os.path.join(leg_out, 'custom_raw_16.pth'),
                                         hidden=16, layers=2, heads=8, kv=4)
        cres = rr.resolve_native(leg_out, 'custom_raw', hidden_size=16,
                                 use_moe=False, expected_stage='pretrain',
                                 allow_legacy=True,
                                 expected_legacy_sha256=sha_custom)
        self.assertEqual(cres.state, 'legacy')
        self.assertEqual(cres.legacy_sha256, sha_custom)
        # unverified chat weights are refused even with opt-in AND matching digest
        sha_chat = self._legacy_weight(os.path.join(leg_out, 'full_sft_16.pth'),
                                       hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'full_sft', hidden_size=16, use_moe=False,
                              expected_stage='full_sft', allow_legacy=True,
                              expected_legacy_sha256=sha_chat)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.load_verified_native(leg_out, 'full_sft', tokenizer_path=MODEL_DIR,
                                    hidden_size=16, num_hidden_layers=2,
                                    expected_stage='full_sft', allow_legacy=True,
                                    expected_legacy_sha256=sha_chat)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        # a verified record still wins when legacy opt-in is passed
        vres = rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                                 use_moe=False, expected_stage='full_sft',
                                 allow_legacy=True, expected_sha256=wsha)
        self.assertTrue(vres.verified)
        self.assertEqual(vres.selection.weight_sha256, wsha)

    def test_prompt_and_generation_budget_validation_without_truncation(self):
        import scripts.serve_openai_api as srv
        import scripts.eval_toolcall as tc
        import scripts.eval_understanding as eu
        import eval_llm as el
        from pathlib import Path
        from fastapi import HTTPException
        # helper rejects prompt overflow and invalid budgets instead of truncating
        tok = self.tok
        text = 'هذه رسالة طويلة لاختبار ميزانية التوليد'
        plen = len(tok(text).input_ids)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.prepare_generation_inputs(tok, text, 2,
                                         max_position_embeddings=plen + 1)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.prepare_generation_inputs(tok, text, 1,
                                         max_position_embeddings=plen - 1)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.prepare_generation_inputs(tok, text, 0,
                                         max_position_embeddings=plen + 10)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        enc = rr.prepare_generation_inputs(tok, 'مرحبا', 2,
                                           max_position_embeddings=plen + 10)
        self.assertEqual(enc.input_ids.shape[0], 1)
        # consumer sources no longer silently truncate runtime prompts
        for rel in ('eval_llm.py', 'scripts/serve_openai_api.py',
                    'scripts/eval_toolcall.py', 'scripts/web_demo.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertNotIn('truncation=True', src, rel)
        # eval_llm main rejects a zero generation budget
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=61)
        with self.assertRaises(rr.ResolutionError):
            with self._ctx.redirect_stdout(self._io.StringIO()):
                el.main(['--save_dir', fx['out'], '--load_from', MODEL_DIR,
                         '--device', 'cpu', '--prompts', 'مرحبا',
                         '--max_new_tokens', '0', '--show_speed', '0',
                         '--stop_at_sentence', '0'])
        # eval_understanding generate rejects zero budget before writing predictions
        with self.assertRaises(rr.ResolutionError):
            eu.generate(Path(fx['wpath']), [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_budget', 0, None, None)
        # serve stream/nonstream and toolcall reject prompt+max beyond context
        messages = [{'role': 'user', 'content': 'مرحبا'}]
        # overflow fixture uses the same corrected shared formatter the server/tool consumers use
        prompt = rr.format_chat_input(tok, messages, open_thinking=False)
        p_len = len(tok(prompt).input_ids)
        small = WameedForCausalLM(WameedConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=self.vocab, use_moe=False))
        small.config.max_position_embeddings = p_len + 1
        srv.device = 'cpu'
        srv.tokenizer = tok
        srv.model = small
        srv.CHAT_STOP = [0, 2]
        chunks = list(srv.generate_stream_response(messages, 0.0, 1.0, 2, None, False))
        self.assertTrue(any('"error"' in c for c in chunks),
                        'stream must reject overflow instead of truncating: %r' % (chunks,))
        req = srv.ChatRequest(model='wameed', messages=messages, stream=False,
                              temperature=0.0, max_tokens=2)
        with self.assertRaises(HTTPException) as ctx:
            srv.chat_completions(req)
        self.assertEqual(ctx.exception.status_code, 500)
        tc_tools = None
        tools_prompt = rr.format_chat_input(tok, messages, tools=tc_tools,
                                            open_thinking=False)
        tc_plen = len(tok(tools_prompt).input_ids)
        small.config.max_position_embeddings = tc_plen + 1
        args = type('A', (), {'max_new_tokens': 2, 'temperature': 0.0,
                              'top_p': 1.0, 'device': 'cpu', 'show_speed': 0})()
        with self.assertRaises(rr.ResolutionError):
            tc.generate(small, tok, messages, tc_tools, args)


class Item6PromptParityTests(unittest.TestCase):
    """Correction 6: SFT/inference prompt parity, literal wrapper preservation, intentional
    thinking/tools, raw continuation, and first-stop honouring across real entry points."""

    @classmethod
    def setUpClass(cls):
        import contextlib
        import io
        from types import SimpleNamespace
        cls._ctx = contextlib
        cls._io = io
        cls._SimpleNamespace = SimpleNamespace
        cls.tmp = tempfile.mkdtemp(prefix='i6_', dir=TMP_ROOT)
        cls.tok, cls.vocab, cls.ident = real_tok()
        cls.EMPTY = rr.EMPTY_REASONING_WRAPPER
        cls.A = 100
        cls.B = 101
        cls.DOC_END = 0
        cls.TURN_END = 2
        cls._ctr = 0

    @staticmethod
    def _new_dir(parent):
        return tempfile.mkdtemp(prefix='i6c_', dir=parent)

    @classmethod
    def _make_fixture(cls, root, weight='full_sft', stage='full_sft', hidden=16,
                      layers=2, heads=2, kv=1, seed=3, E=1, B=1):
        out_dir = os.path.join(root, 'out')
        ckp_dir = os.path.join(root, 'ckp')
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(ckp_dir, exist_ok=True)
        meta = rt_meta(stage=stage, session='sess-i6-%d-%s-%s' % (hidden, weight, stage),
                       E=E, B=B, hidden=hidden, layers=layers, heads=heads, kv=kv,
                       weight=weight)
        model = rt_model(seed, hidden=hidden, layers=layers, heads=heads, kv=kv)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
        wpath = os.path.join(out_dir, '%s_%d.pth' % (weight, hidden))
        rpath = os.path.join(ckp_dir, '%s_%d_resume.pth' % (weight, hidden))
        tu.commit_generation(wpath, rpath, wobj, rdata)
        tu.publish_final_output(wpath, rpath, meta, stage=stage,
                                session_id=meta['session_id'])
        return {'root': root, 'out': out_dir, 'ckp': ckp_dir, 'wpath': wpath,
                'rpath': rpath, 'meta': meta}

    def _write_jsonl(self, rows):
        self._ctr += 1
        directory = self._new_dir(self.tmp)
        path = os.path.join(directory, 'synthetic_%d.jsonl' % self._ctr)
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        return path

    def _sft_dataset(self, rows, max_length=160):
        import dataset.lm_dataset as lm
        return lm.SFTDataset(self._write_jsonl(rows), self.tok, max_length=max_length), lm

    @staticmethod
    def _bos_eos(tok):
        bos = tok('%sassistant\n' % tok.bos_token, add_special_tokens=False).input_ids
        eos = tok('<|im_end|>\n', add_special_tokens=False).input_ids
        return bos, eos

    def _scripted_model(self, script, captured=None):
        from model.model_wameed import WameedConfig, WameedForCausalLM
        model = WameedForCausalLM(WameedConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=self.vocab, use_moe=False))
        fn = self._scripted_fn(script, captured)
        model.forward = lambda input_ids, attention_mask=None, past_key_values=None, \
            use_cache=False, **kw: fn(input_ids)
        model.eval()
        return model

    def _scripted_fn(self, script, captured=None):
        vocab = self.vocab
        state = {'base': None, 'step': 0}

        def fn(input_ids):
            seq = input_ids.shape[1]
            if state['base'] is None or seq <= state['base']:
                state['base'] = seq
                state['step'] = 0
                if captured is not None:
                    captured.append(input_ids.detach().clone())
            logits = torch.zeros(input_ids.shape[0], seq, vocab)
            for b in range(input_ids.shape[0]):
                toks = script[b] if b < len(script) else script[0]
                t = toks[state['step']] if state['step'] < len(toks) else toks[-1]
                logits[b, -1, t] = 100.0
            state['step'] += 1
            return self._SimpleNamespace(logits=logits, past_key_values=None)

        return fn

    def test_sft_instruction_and_multiturn_match_runtime_at_answer_tokens(self):
        from unittest import mock
        import dataset.lm_dataset as lm
        q1 = 'ما عاصمة ليبيا؟'
        a1 = 'طرابلس.'
        q2 = 'وكم عدد سكانها؟'
        a2 = 'حوالي سبعة ملايين.'
        # Arabic single-turn instruction format: labels start at the first supervised answer token.
        ds, lm_mod = self._sft_dataset([{'instruction': q1, 'response': a1}])
        ids, labels = ds[0]
        lab = labels.tolist()
        first = next(i for i, v in enumerate(lab) if v != -100)
        self.assertEqual(lab[first], ids[first].item())
        self.assertEqual(ids[first:first + len(labels[labels != -100])].tolist(),
                         labels[labels != -100].tolist())
        self.assertEqual(labels[labels != -100].tolist(),
                         self.tok(a1 + '<|im_end|>\n', add_special_tokens=False).input_ids)
        runtime = rr.format_chat_input(self.tok, [{'role': 'user', 'content': q1}],
                                       open_thinking=False)
        self.assertNotIn(self.EMPTY, runtime)
        self.assertEqual(self.tok(runtime).input_ids, ids[:first].tolist())
        self.assertEqual(runtime, '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' % q1)
        # Arabic multi-turn conversations format (deterministic no-system + remove-empty path).
        rows = [{'conversations': [
            {'role': 'user', 'content': q1},
            {'role': 'assistant', 'content': a1},
            {'role': 'user', 'content': q2},
            {'role': 'assistant', 'content': a2}]}]
        with mock.patch.object(lm_mod.random, 'random', return_value=0.99):
            ds2, _ = self._sft_dataset(rows)
            ids2, labels2 = ds2[0]
        lab2 = labels2.tolist()
        first2 = next(i for i, v in enumerate(lab2) if v != -100)
        self.assertEqual(lab2[first2], ids2[first2].item())
        self.assertEqual(self.tok(runtime).input_ids, ids2[:first2].tolist())
        bos, _eos = self._bos_eos(self.tok)
        # locate the second assistant header to measure the final turn's answer start
        positions = [i for i in range(first2, len(ids2) - len(bos) + 1)
                     if ids2[i:i + len(bos)].tolist() == bos]
        self.assertTrue(positions, 'second assistant header missing in SFT tokens')
        second_answer = positions[0] + len(bos)
        self.assertEqual(lab2[second_answer], ids2[second_answer].item())
        runtime2 = rr.format_chat_input(self.tok, [
            {'role': 'user', 'content': q1},
            {'role': 'assistant', 'content': a1},
            {'role': 'user', 'content': q2}], open_thinking=False)
        self.assertNotIn(self.EMPTY, runtime2)
        self.assertEqual(self.tok(runtime2).input_ids, ids2[:second_answer].tolist())

    def test_literal_wrapper_text_preserved_in_user_content_and_sft(self):
        from unittest import mock
        import dataset.lm_dataset as lm
        simple = 'نص ' + self.EMPTY + ' عادي'
        anchored = 'بداية <|im_start|>assistant\n' + self.EMPTY + ' نهاية'
        for text in (simple, anchored):
            # direct helper removes only generated wrapper after assistant header
            rendered = ('<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%sجواب<|im_end|>\n'
                        % (text, self.EMPTY))
            post = lm.post_processing_chat(rendered, remove_empty_think=True)
            self.assertIn(text, post)
            self.assertIn('<|im_start|>assistant\nجواب', post)
            self.assertNotIn('<|im_end|>\n<|im_start|>assistant\n' + self.EMPTY, post)
            # runtime prompt masks/restores literal text and drops only the generated wrapper
            runtime = rr.format_chat_input(self.tok, [{'role': 'user', 'content': text}],
                                           open_thinking=False)
            self.assertIn(text, runtime)
            self.assertTrue(runtime.endswith('<|im_start|>assistant\n'))
            self.assertNotIn('<|im_end|>\n<|im_start|>assistant\n' + self.EMPTY, runtime)
        # SFT instruction dataset preserves literal wrapper in the user prompt prefix
        ds, _ = self._sft_dataset([{'instruction': simple, 'response': 'جواب.'}])
        ids, labels = ds[0]
        first = next(i for i, v in enumerate(labels.tolist()) if v != -100)
        runtime = rr.format_chat_input(self.tok, [{'role': 'user', 'content': simple}],
                                       open_thinking=False)
        self.assertEqual(self.tok(runtime).input_ids, ids[:first].tolist())
        lit_tokens = self.tok(self.EMPTY, add_special_tokens=False).input_ids
        found = any(ids[i:i + len(lit_tokens)].tolist() == lit_tokens
                    for i in range(0, first))
        self.assertTrue(found, 'literal wrapper text was removed from SFT user content')
        # conversations SFT path (deterministic removal) also preserves literal user text
        rows = [{'conversations': [
            {'role': 'user', 'content': anchored},
            {'role': 'assistant', 'content': 'جواب.'}]}]
        with mock.patch.object(lm.random, 'random', return_value=0.99):
            ds2, _ = self._sft_dataset(rows)
            ids2, _labels2 = ds2[0]
        conv_prompt = ds2.create_chat_prompt(rows[0]['conversations'], remove_empty_think=True)
        self.assertIn(anchored, conv_prompt)
        self.assertIn('<|im_start|>assistant\nجواب.', conv_prompt)
        lit_tokens = self.tok(self.EMPTY, add_special_tokens=False).input_ids
        self.assertTrue(any(ids2[i:i + len(lit_tokens)].tolist() == lit_tokens
                            for i in range(0, len(ids2) - len(lit_tokens))),
                        'literal wrapper text was removed from SFT conversation user content')
        runtime2 = rr.format_chat_input(self.tok, [{'role': 'user', 'content': anchored}],
                                        open_thinking=False)
        hdr = '<|im_start|>assistant\n'
        prefix = conv_prompt[:conv_prompt.rfind(hdr) + len(hdr)]
        self.assertEqual(self.tok(runtime2).input_ids, self.tok(prefix).input_ids)

    def test_intentional_thinking_and_tools_preserved(self):
        import dataset.lm_dataset as lm
        q = 'اشرح الفكرة'
        thinking = 'نفكر خطوة بخطوة'
        msgs = [{'role': 'user', 'content': q},
                {'role': 'assistant', 'content': 'جواب', 'reasoning_content': thinking},
                {'role': 'user', 'content': q}]
        runtime = rr.format_chat_input(self.tok, msgs, open_thinking=False)
        self.assertIn('<|im_start|>assistant\n<think>\n%s\n</think>\n\nجواب'
                      % thinking, runtime)
        self.assertNotIn(self.EMPTY, runtime)
        open_prompt = rr.format_chat_input(
            self.tok, [{'role': 'user', 'content': q}], open_thinking=True)
        self.assertEqual(open_prompt, '<|im_start|>user\n%s<|im_end|>\n'
                                      '<|im_start|>assistant\n<think>\n' % q)
        # SFT helper preserves explicit reasoning and strips only the empty wrapper
        ds, _ = self._sft_dataset([{'instruction': q, 'response': 'جواب.'}])
        prompt = ds.create_chat_prompt(
            [{'role': 'user', 'content': q},
             {'role': 'assistant', 'content': 'جواب', 'reasoning_content': thinking}],
            remove_empty_think=True)
        self.assertIn('<think>\n%s\n</think>\n\nجواب' % thinking, prompt)
        self.assertNotIn('<|im_start|>assistant\n' + self.EMPTY, prompt)
        # tools banner preserved, tool description literal wrapper kept, no runtime empty wrapper
        tools = [{'type': 'function', 'function': {
            'name': 'get_weather',
            'description': 'طقس ' + self.EMPTY + ' مدينة',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
        tool_prompt = rr.format_chat_input(
            self.tok, [{'role': 'user', 'content': q}], tools=tools, open_thinking=False)
        self.assertIn('<tools>', tool_prompt)
        self.assertIn('get_weather', tool_prompt)
        self.assertIn(self.EMPTY, tool_prompt)
        self.assertTrue(tool_prompt.endswith('<|im_start|>assistant\n'))
        self.assertNotIn('<|im_start|>assistant\n' + self.EMPTY, tool_prompt)
        # SFT tools branch preserves the literal wrapper inside the serialized tool definition
        conv = [{'role': 'system', 'content': 'sys', 'tools': json.dumps(tools)},
                {'role': 'user', 'content': q},
                {'role': 'assistant', 'content': 'جواب'}]
        sft_tools = ds.create_chat_prompt(conv, remove_empty_think=True)
        self.assertIn('<tools>', sft_tools)
        self.assertIn('get_weather', sft_tools)
        self.assertIn(self.EMPTY, sft_tools)
        self.assertIn('<|im_start|>assistant\nجواب', sft_tools)
        self.assertNotIn('<|im_start|>assistant\n' + self.EMPTY, sft_tools)

    def test_raw_continuation_stays_distinct(self):
        text = 'نص خام للاستمرار'
        raw = rr.format_pretrain_input(self.tok, text)
        self.assertEqual(raw, (self.tok.bos_token or '') + text)
        self.assertNotIn('<|im_start|>user\n', raw)
        self.assertNotIn('assistant\n', raw)
        self.assertNotIn(self.EMPTY, raw)
        chat = rr.format_chat_input(self.tok, [{'role': 'user', 'content': text}],
                                    open_thinking=False)
        self.assertNotEqual(raw, chat)
        self.assertEqual(self.tok(raw).input_ids, self.tok((self.tok.bos_token or '') + text).input_ids)

    def test_consumers_wire_shared_formatter(self):
        for rel in ('eval_llm.py', 'scripts/serve_openai_api.py',
                    'scripts/eval_toolcall.py', 'scripts/eval_understanding.py',
                    'scripts/web_demo.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertIn('format_chat_input', src, rel)
        for rel in ('scripts/serve_openai_api.py', 'scripts/web_demo.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertNotIn('apply_chat_template', src, rel)

    def test_api_nonstream_and_stream_prompt_parity_and_first_stop(self):
        import scripts.serve_openai_api as srv
        messages = [
            {'role': 'user', 'content': 'ما عاصمة ليبيا؟'},
            {'role': 'assistant', 'content': 'طرابلس.'},
            {'role': 'user', 'content': 'وكم عدد سكانها؟'}]
        expected_prompt = self.tok(rr.format_chat_input(
            self.tok, messages, open_thinking=False)).input_ids
        srv.device = 'cpu'
        srv.tokenizer = self.tok
        srv.CHAT_STOP = [self.DOC_END, self.TURN_END]
        for script, expected_text, forbidden in (
                ([[self.A, self.TURN_END, self.B]], 'a', 'b'),
                ([[self.B, self.DOC_END, self.A]], 'b', 'a')):
            captured = []
            srv.model = self._scripted_model(script, captured)
            req = srv.ChatRequest(model='wameed', messages=messages, stream=False,
                                  temperature=0.0, max_tokens=5)
            res = srv.chat_completions(req)
            content = res['choices'][0]['message']['content']
            self.assertEqual(content, self.tok.decode([self.token_for(expected_text)]))
            self.assertNotIn(forbidden, content)
            self.assertEqual(res['choices'][0]['finish_reason'], 'stop')
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_prompt])
        for script, expected_token, forbidden in (
                ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                ([[self.B, self.DOC_END, self.A]], self.B, 'a')):
            captured = []
            srv.model = self._scripted_model(script, captured)
            chunks = list(srv.generate_stream_response(
                messages, 0.0, 1.0, 5, None, False))
            self.assertFalse(any('"error"' in c for c in chunks), chunks)
            text = ''.join(json.loads(c)['choices'][0]['delta'].get('content', '')
                           for c in chunks if '"delta"' in c)
            self.assertEqual(text, self.tok.decode([expected_token]))
            self.assertNotIn(forbidden, text)
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_prompt])

    @staticmethod
    def token_for(letter):
        return {'a': 100, 'b': 101}[letter]

    def test_cli_main_prompt_parity_and_first_stop(self):
        import eval_llm as el
        fx = self._make_fixture(os.path.join(self._new_dir(self.tmp), 'cli'),
                                weight='full_sft', stage='full_sft', hidden=16,
                                layers=2, heads=2, kv=1, seed=71)
        prompt_text = 'ما عاصمة ليبيا؟'
        orig_init = el.init_model
        for script, token, forbidden in (
                ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                ([[self.B, self.DOC_END, self.A]], self.B, 'a')):
            captured = []
            holder = {}

            def wrapped_init(args):
                with self._ctx.redirect_stdout(self._io.StringIO()):
                    model, tokenizer, info = orig_init(args)
                model.forward = lambda input_ids, attention_mask=None, past_key_values=None, \
                    use_cache=False, **kw: holder['fn'](input_ids)
                return model, tokenizer, info

            holder['fn'] = self._scripted_fn(script, captured)
            el.init_model = wrapped_init
            out = self._io.StringIO()
            try:
                with self._ctx.redirect_stdout(out):
                    el.main(['--save_dir', fx['out'], '--load_from', MODEL_DIR,
                             '--device', 'cpu', '--prompts', prompt_text,
                             '--max_new_tokens', '5', '--temperature', '0',
                             '--top_p', '1.0', '--stop_at_sentence', '0',
                             '--show_speed', '0', '--open_thinking', '0'])
            finally:
                el.init_model = orig_init
            expected_prompt = self.tok(rr.format_chat_input(
                self.tok, [{'role': 'user', 'content': prompt_text}],
                open_thinking=False)).input_ids
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_prompt])
            printed = out.getvalue()
            self.assertIn(self.tok.decode([token]), printed)
            self.assertNotIn(forbidden, printed)

    def test_toolcall_and_understanding_prompt_parity_and_first_stop(self):
        import scripts.eval_toolcall as tc
        import scripts.eval_understanding as eu
        from pathlib import Path
        instruction = 'احسب 2+2'
        tools = tc.get_tools(['calculate_math'])
        messages = [{'role': 'user', 'content': instruction}]
        expected_tool_prompt = self.tok(rr.format_chat_input(
            self.tok, messages, tools=tools, open_thinking=False)).input_ids
        args = self._SimpleNamespace(max_new_tokens=5, temperature=0.01, top_p=1.0,
                                     device='cpu', show_speed=0)
        for script, token, forbidden in (
                ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                ([[self.B, self.DOC_END, self.A]], self.B, 'a')):
            captured = []
            model = self._scripted_model(script, captured)
            with self._ctx.redirect_stdout(self._io.StringIO()):
                response = tc.generate(model, self.tok, messages, tools, args)
            self.assertEqual(response, self.tok.decode([token]))
            self.assertNotIn(forbidden, response)
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_tool_prompt])
        fx = self._make_fixture(os.path.join(self._new_dir(self.tmp), 'und'),
                                weight='full_sft', stage='full_sft', hidden=16,
                                layers=2, heads=2, kv=1, seed=72)
        expected_chat_prompt = self.tok(rr.format_chat_input(
            self.tok, [{'role': 'user', 'content': instruction}],
            open_thinking=False)).input_ids
        orig_forward = WameedForCausalLM.forward
        try:
            for idx, (script, token, forbidden) in enumerate((
                    ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                    ([[self.B, self.DOC_END, self.A]], self.B, 'a'))):
                captured = []
                fn = self._scripted_fn(script, captured)

                def forward(self_model, input_ids, attention_mask=None,
                            past_key_values=None, use_cache=False, **kw):
                    return fn(input_ids)

                WameedForCausalLM.forward = forward
                outdir = Path(self._new_dir(self.tmp)) / ('preds_%d' % idx)
                result = eu.generate(Path(fx['wpath']),
                                     [('sft_fit', [{'instruction': instruction}])],
                                     outdir, 5, 16, 2)
                prediction = result[0][0]['prediction']
                self.assertEqual(prediction, self.tok.decode([token]))
                self.assertNotIn(forbidden, prediction)
                self.assertTrue(captured)
                self.assertEqual(captured[0].tolist(), [expected_chat_prompt])
        finally:
            WameedForCausalLM.forward = orig_forward


class Item8OwnershipCommitTests(unittest.TestCase):
    """C8: ownership and committed generation switch at the same atomic commit point."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i8_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)
        self.w = os.path.join(self.tmp, 'out', 'pretrain_real_32.pth')
        self.r = os.path.join(self.tmp, 'ckp', 'pretrain_real_32_resume.pth')

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _meta(self, session='sessA', E=1, B=500, save_interval=250):
        return {'stage': 'pretrain', 'save_weight': 'pretrain_real', 'hidden_size': 32,
                'num_hidden_layers': 1, 'use_moe': False, 'vocab_size': 64,
                'num_attention_heads': 4, 'num_key_value_heads': 2, 'max_seq_len': 16,
                'epochs': E, 'batch_size': 1, 'accumulation_steps': 1,
                'learning_rate': 1e-3, 'seed': 42, 'save_interval': save_interval,
                'iters_per_epoch': B, 'total_steps': E * B, 'session_id': session}

    def _pair(self, seed, meta, epoch, step):
        model = tiny_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                           heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'],
                           vocab=meta['vocab_size'])
        opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
        seen = set()
        for g in opt.param_groups:
            for p in g['params']:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                opt.state[p] = {'step': torch.tensor(float(attempts)),
                                'exp_avg': torch.zeros_like(p),
                                'exp_avg_sq': torch.full_like(p, 0.25)}
        return tu.make_pair_payloads(model, opt, None, epoch, step, meta), model

    def _snapshot(self, *dirs):
        out = {}
        for d in dirs:
            for base, _sub, files in os.walk(d):
                for fn in sorted(files):
                    p = os.path.join(base, fn)
                    out[os.path.relpath(p, self.tmp)] = (os.path.getsize(p), sha(p), open(p, 'rb').read())
        return out

    def _load_pair(self, meta, meta_tag=None):
        wact, ract, ref = tu.resolve_committed(self.w, self.r)
        torch.manual_seed(0)
        cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                           num_attention_heads=meta['num_attention_heads'],
                           num_key_value_heads=meta['num_key_value_heads'],
                           vocab_size=meta['vocab_size'], use_moe=False)
        m = WameedForCausalLM(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
        ckp = tu.load_resume_strict(ract, meta, model=m, optimizer=opt, require_session=True)
        m.load_state_dict(ckp['model'], strict=True)
        opt.load_state_dict(ckp['optimizer'])
        return wact, ract, ref, ckp, m, opt

    def _state_is(self, gid, owner, pos):
        st = tu.read_committed_state(self.w)
        self.assertEqual(st['gid'], gid)
        self.assertEqual(st['owner'], owner)
        self.assertEqual(st['position'], pos)
        self.assertFalse(os.path.exists(tu._owner_path(self.w)),
                         'ownership must be bound in the generation reference only')

    def _write_child(self, name, body):
        p = os.path.join(self.tmp, name)
        with open(p, 'w', encoding='utf-8') as f:
            f.write(body)
        return p

    def test_overwrite_interrupt_1_2_preserves_a_and_a_resumes_in_fresh_process(self):
        meta_a = self._meta('sessA', E=1, B=500)
        (wa, ra), _ = self._pair(1, meta_a, 0, 250)
        gid_a, _ref = tu.commit_generation(self.w, self.r, wa, ra)
        gw, gr, _ = tu.resolve_committed(self.w, self.r)
        before_bytes = {p: open(p, 'rb').read() for p in (gw, gr, self.w, self.r)}
        ref_before = open(tu._ref_path(self.w), 'rb').read()
        meta_b = self._meta('sessB', E=1, B=500)
        (wb, rb), _ = self._pair(2, meta_b, 0, 250)
        for fail in (1, 2):
            tu._COMMIT_HOOK['fail_after'] = fail
            try:
                with self.assertRaises(RuntimeError):
                    tu.commit_generation(self.w, self.r, wb, rb, allow_new_session=True,
                                         expected_prev_gid=gid_a, expected_owner_session='sessA')
            finally:
                tu._COMMIT_HOOK['fail_after'] = None
            self._state_is(gid_a, 'sessA', {'epoch': 0, 'step': 250})
            self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_before)
            for p, b in before_bytes.items():
                self.assertEqual(open(p, 'rb').read(), b, 'A bytes changed after interrupt %d: %s' % (fail, p))
            # A remains usable by the resolver after each interruption
            self.assertEqual(tu.resolve_committed(self.w, self.r)[0], gw)
        # resume A in a fresh process, apply one optimizer update and save the next generation
        script = self._write_child('resume_a.py', r'''
import json, os, sys
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(os.environ['C8_META'])
w, r = os.environ['C8_W'], os.environ['C8_R']
wact, ract, ref = tu.resolve_committed(w, r)
torch.manual_seed(0)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
ckp = tu.load_resume_strict(ract, meta, model=m, optimizer=opt, require_session=True)
assert int(ckp['step']) == 250 and int(ckp['epoch']) == 0, (ckp['epoch'], ckp['step'])
m.load_state_dict(ckp['model'], strict=True)
opt.load_state_dict(ckp['optimizer'])
for p in m.parameters():
    p.grad = torch.zeros_like(p)
opt.step(); opt.zero_grad(set_to_none=True)
sid = ckp['run_meta']['session_id']
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 251, meta)
gid, _ = tu.commit_generation(w, r, wobj, rdata, allow_new_session=False,
                              expected_prev_gid=os.environ['C8_GID'],
                              expected_owner_session=sid)
print(json.dumps({'gid': gid, 'session': sid}))
''' % ROOT)
        env = dict(os.environ)
        env.update({'C8_META': json.dumps(meta_a), 'C8_W': self.w, 'C8_R': self.r,
                    'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        p = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=300, env=env)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:])
        got = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(got['session'], 'sessA')
        self.assertNotEqual(got['gid'], gid_a)
        self._state_is(got['gid'], 'sessA', {'epoch': 0, 'step': 251})
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_a)
        self.assertEqual(int(ckp['step']), 251)
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertTrue(os.path.exists(gw), 'preceding recoverable pair must be retained')

    def test_lock_timeout_overwrite_refusal_leaves_a_read_only(self):
        meta = self._meta('sessA', E=1, B=2)
        (wa, ra), _ = self._pair(1, meta, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta, stage='pretrain', session_id='sessA')
        record_path = tu._record_path(self.w)
        record_before = open(record_path, 'rb').read()
        self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain')[0])
        meta_b = self._meta('sessB', E=1, B=2)
        (wb, rb), _ = self._pair(2, meta_b, 0, 2)
        child = self._write_child('locked_overwrite.py', r'''
import json, sys
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(__import__('os').environ['C8_META'])
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
torch.manual_seed(2)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(2.0), 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 2, meta)
try:
    tu.commit_generation(__import__('os').environ['C8_W'], __import__('os').environ['C8_R'],
                         wobj, rdata, allow_new_session=True,
                         expected_prev_gid=__import__('os').environ['C8_GID'],
                         expected_owner_session='sessA')
    print('UNEXPECTED_OK'); sys.exit(0)
except tu.ResumeError as exc:
    print('RESUME_ERR %%d' %% exc.code); sys.exit(exc.code)
''' % ROOT)
        lp = tu._acquire_lock(self.w, timeout=1.0)
        try:
            before = self._snapshot(os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp'))
            env = dict(os.environ)
            env.update({'C8_META': json.dumps(meta_b), 'C8_W': self.w, 'C8_R': self.r,
                        'C8_GID': gid_a, 'WAMEED_LOCK_TIMEOUT': '0.3', 'PYTHONIOENCODING': 'utf-8'})
            p = subprocess.run([PY, '-B', child], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', timeout=300, env=env)
            self.assertEqual(p.returncode, 10, p.stdout[-1500:])
            self.assertIn('RESUME_ERR 10', p.stdout)
            after = self._snapshot(os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp'))
            self.assertEqual(before, after, 'lock-timeout overwrite refusal mutated the target')
            self._state_is(gid_a, 'sessA', {'epoch': 0, 'step': 2})
            self.assertEqual(open(record_path, 'rb').read(), record_before)
            self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain')[0])
        finally:
            self.assertTrue(tu._release_lock(lp))
        # the rightful owner can still save after the refusal
        (wa2, ra2), _ = self._pair(3, meta, 0, 2)
        gid_a2, _ = tu.commit_generation(self.w, self.r, wa2, ra2,
                                         expected_prev_gid=gid_a, expected_owner_session='sessA')
        self._state_is(gid_a2, 'sessA', {'epoch': 0, 'step': 2})

    def test_fail_after_3_exception_b_committed_and_certified_a_loadable(self):
        meta_a = self._meta('sessA', E=1, B=2)
        (wa, ra), _ = self._pair(1, meta_a, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta_a, stage='pretrain', session_id='sessA')
        record_path = tu._record_path(self.w)
        record_before = open(record_path, 'rb').read()
        ok, reason, _ = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        sel_a = tu.inspect_completion_record(self.w).selection
        a_weight = sel_a.load_weight()
        a_files = {sel_a.weight_path: open(sel_a.weight_path, 'rb').read(),
                   sel_a.resume_path: open(sel_a.resume_path, 'rb').read()}
        meta_b = self._meta('sessB', E=1, B=2)
        (wb, rb), _ = self._pair(2, meta_b, 0, 2)
        tu._COMMIT_HOOK['fail_after'] = 3
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(self.w, self.r, wb, rb, allow_new_session=True,
                                     expected_prev_gid=gid_a, expected_owner_session='sessA')
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_b)
        self.assertEqual(ref['owner_session'], 'sessB')
        self.assertEqual(int(ckp['step']), 2)
        self.assertEqual(ckp['run_meta']['session_id'], 'sessB')
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertFalse(os.path.exists(tu._owner_path(self.w)))
        # last certified A stays independently loadable and byte-identical
        self.assertEqual(open(record_path, 'rb').read(), record_before)
        ok2, reason2, _ = tu.verify_final_output(self.w, expected_stage='pretrain',
                                                 expected_session_id='sessA')
        self.assertTrue(ok2, reason2)
        sel_a2 = tu.inspect_completion_record(self.w).selection
        a_weight2 = sel_a2.load_weight()
        for k in a_weight:
            self.assertTrue(torch.equal(a_weight[k], a_weight2[k]))
        for p, b in a_files.items():
            self.assertEqual(open(p, 'rb').read(), b)
        # B can continue and commit another recoverable generation
        (wb2, rb2), _ = self._pair(4, meta_b, 0, 2)
        gid_b2, _ = tu.commit_generation(self.w, self.r, wb2, rb2, allow_new_session=False,
                                         expected_prev_gid=ref['gid'], expected_owner_session='sessB')
        self._state_is(gid_b2, 'sessB', {'epoch': 0, 'step': 2})
        self.assertTrue(tu._assert_pair_consistent(*tu.resolve_committed(self.w, self.r)[:2]))

    def test_fail_after_3_process_termination_recovers_without_finally(self):
        meta_a = self._meta('sessA', E=1, B=2)
        (wa, ra), _ = self._pair(1, meta_a, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta_a, stage='pretrain', session_id='sessA')
        record_before = open(tu._record_path(self.w), 'rb').read()
        sel_a = tu.inspect_completion_record(self.w).selection
        a_files = {sel_a.weight_path: open(sel_a.weight_path, 'rb').read(),
                   sel_a.resume_path: open(sel_a.resume_path, 'rb').read()}
        meta_b = self._meta('sessB', E=1, B=2)
        script = self._write_child('crash_after_switch.py', r'''
import json, os, sys
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(os.environ['C8_META'])
torch.manual_seed(2)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(2.0), 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 2, meta)
tu._COMMIT_HOOK['fail_after'] = 3
tu._release_lock = lambda *a, **k: os._exit(77)
try:
    tu.commit_generation(os.environ['C8_W'], os.environ['C8_R'], wobj, rdata,
                         allow_new_session=True, expected_prev_gid=os.environ['C8_GID'],
                         expected_owner_session='sessA')
except RuntimeError:
    pass
print('SHOULD_NOT_RETURN'); sys.exit(1)
''' % ROOT)
        env = dict(os.environ)
        env.update({'C8_META': json.dumps(meta_b), 'C8_W': self.w, 'C8_R': self.r,
                    'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        p = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=300, env=env)
        self.assertEqual(p.returncode, 77, p.stdout[-1500:])
        # B is the committed session even though no finally block or canonical copy ran
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_b)
        self.assertEqual(ref['owner_session'], 'sessB')
        self.assertEqual(ckp['run_meta']['session_id'], 'sessB')
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertEqual(open(tu._record_path(self.w), 'rb').read(), record_before)
        self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain',
                                               expected_session_id='sessA')[0])
        for fp, b in a_files.items():
            self.assertEqual(open(fp, 'rb').read(), b)
        # dead writer's lock is reclaimed and B can commit again
        self.assertTrue(os.path.exists(tu._lock_path(self.w)))
        (wb2, rb2), _ = self._pair(4, meta_b, 0, 2)
        gid_b2, _ = tu.commit_generation(self.w, self.r, wb2, rb2, allow_new_session=False,
                                         expected_prev_gid=ref['gid'], expected_owner_session='sessB')
        self._state_is(gid_b2, 'sessB', {'epoch': 0, 'step': 2})
        self.assertFalse(os.path.exists(tu._lock_path(self.w)))

    def test_stale_writer_and_alternating_overwrite_rejected_without_mutation(self):
        meta = self._meta('sessA', E=1, B=500)
        (wa, ra), _ = self._pair(1, meta, 0, 250)
        gid1, _ = tu.commit_generation(self.w, self.r, wa, ra)
        meta_b = self._meta('sessB', E=1, B=500)
        (wb, rb), _ = self._pair(2, meta_b, 0, 250)
        gid2, _ = tu.commit_generation(self.w, self.r, wb, rb, allow_new_session=True,
                                       expected_prev_gid=gid1, expected_owner_session='sessA')
        ref_after_b = open(tu._ref_path(self.w), 'rb').read()
        # stale writer C captured the pre-B expected generation/owner
        meta_c = self._meta('sessC', E=1, B=500)
        (wc, rc), _ = self._pair(3, meta_c, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, wc, rc, allow_new_session=True,
                                 expected_prev_gid=gid1, expected_owner_session='sessA')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid2, 'sessB', {'epoch': 0, 'step': 250})
        self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_after_b)
        # alternating overwrite: A cannot reclaim the target B replaced
        (wa2, ra2), _ = self._pair(4, meta, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, wa2, ra2, allow_new_session=True,
                                 expected_prev_gid=gid2, expected_owner_session='sessB')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid2, 'sessB', {'epoch': 0, 'step': 250})
        self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_after_b)
        # rightful B continues; a failed attempt can be retried at the same position
        (wb2, rb2), _ = self._pair(5, meta_b, 0, 251)
        tu._COMMIT_HOOK['fail_after'] = 2
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(self.w, self.r, wb2, rb2, expected_prev_gid=gid2,
                                     expected_owner_session='sessB')
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        self._state_is(gid2, 'sessB', {'epoch': 0, 'step': 250})
        gid3, _ = tu.commit_generation(self.w, self.r, wb2, rb2, expected_prev_gid=gid2,
                                       expected_owner_session='sessB')
        self.assertNotEqual(gid3, gid2)
        self._state_is(gid3, 'sessB', {'epoch': 0, 'step': 251})

    def test_same_session_rollback_rejected_and_epoch_transition_preserved(self):
        meta = self._meta('sessA', E=2, B=500)
        (w500, r500), _ = self._pair(1, meta, 0, 500)
        gid1, _ = tu.commit_generation(self.w, self.r, w500, r500)
        ref_before = open(tu._ref_path(self.w), 'rb').read()
        (w250, r250), _ = self._pair(2, meta, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, w250, r250,
                                 expected_prev_gid=gid1, expected_owner_session='sessA')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid1, 'sessA', {'epoch': 0, 'step': 500})
        self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_before)
        # genuine epoch transition (step resets, position advances) is valid
        (we, re), _ = self._pair(3, meta, 1, 1)
        gid2, _ = tu.commit_generation(self.w, self.r, we, re,
                                       expected_prev_gid=gid1, expected_owner_session='sessA')
        self._state_is(gid2, 'sessA', {'epoch': 1, 'step': 1})
        # a writer with the old expected generation is stale
        (w2, r2), _ = self._pair(4, meta, 1, 2)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, w2, r2,
                                 expected_prev_gid=gid1, expected_owner_session='sessA')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid2, 'sessA', {'epoch': 1, 'step': 1})

    def test_two_processes_overwrite_race_one_winner_and_stale_loser(self):
        meta_a = self._meta('sessA', E=1, B=500)
        (wa, ra), _ = self._pair(1, meta_a, 0, 250)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        script = self._write_child('writer_race.py', r'''
import json, os, sys, time
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
sid = os.environ['SID']
seed = int(os.environ['SEED'])
meta = json.loads(os.environ['C8_META'])
meta['session_id'] = sid
torch.manual_seed(seed)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(250.0), 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 250, meta)
if os.environ.get('SLOW') == '1':
    _orig = tu._assert_pair_consistent
    def slow_pair(a, b):
        print('HOLDING', flush=True)
        time.sleep(1.2)
        return _orig(a, b)
    tu._assert_pair_consistent = slow_pair
try:
    gid, _ = tu.commit_generation(os.environ['C8_W'], os.environ['C8_R'], wobj, rdata,
                                  allow_new_session=True,
                                  expected_prev_gid=os.environ['C8_GID'],
                                  expected_owner_session='sessA')
    print('OK ' + gid, flush=True)
except tu.ResumeError as exc:
    print('RESUME_ERR %%d' %% exc.code, flush=True)
    sys.exit(exc.code)
''' % ROOT)
        env1 = dict(os.environ)
        env1.update({'SID': 'sessB', 'SEED': '2', 'SLOW': '1', 'C8_META': json.dumps(meta_a),
                     'C8_W': self.w, 'C8_R': self.r, 'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        p1 = subprocess.Popen([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env1)
        try:
            line = p1.stdout.readline().strip()
            self.assertEqual(line, 'HOLDING', line)
            env2 = dict(os.environ)
            env2.update({'SID': 'sessC', 'SEED': '3', 'SLOW': '0', 'C8_META': json.dumps(meta_a),
                         'C8_W': self.w, 'C8_R': self.r, 'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
            p2 = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', timeout=300, env=env2)
            self.assertEqual(p2.returncode, 10, p2.stdout[-1500:])
            self.assertEqual(p1.wait(timeout=300), 0)
            out1 = p1.stdout.readline().strip()
            self.assertTrue(out1.startswith('OK '), out1)
        finally:
            if p1.poll() is None:
                p1.kill()
        st = tu.read_committed_state(self.w)
        self.assertEqual(st['owner'], 'sessB')
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_a)
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertEqual(ckp['run_meta']['session_id'], 'sessB')
        # winner keeps writing successfully
        meta_b = self._meta('sessB', E=1, B=500)
        (wb2, rb2), _ = self._pair(5, meta_b, 0, 250)
        gid_b2, _ = tu.commit_generation(self.w, self.r, wb2, rb2, allow_new_session=False,
                                         expected_prev_gid=ref['gid'], expected_owner_session='sessB')
        self.assertEqual(tu.read_committed_state(self.w)['gid'], gid_b2)

    def test_production_trainer_overwrite_lock_refusal_then_replacement(self):
        work = os.path.join(self.tmp, 'trainer_work')
        out = os.path.join(work, 'out')
        ckp = os.path.join(work, 'ckp')
        os.makedirs(out, exist_ok=True)
        os.makedirs(ckp, exist_ok=True)
        data = os.path.join(work, 'two.jsonl')
        with open(data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'text': 'جملة تدريب تجريبية قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        wpath = os.path.join(out, 'pretrain_real_32.pth')
        rpath = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        meta_a = self._meta('sessA', E=1, B=2)
        meta_a['save_weight'] = 'pretrain_real'
        (wa, ra), _ = self._pair(1, meta_a, 0, 2)
        gid_a, _ = tu.commit_generation(wpath, rpath, wa, ra)
        tu.publish_final_output(wpath, rpath, meta_a, stage='pretrain', session_id='sessA')
        record_path = tu._record_path(wpath)
        record_before = open(record_path, 'rb').read()
        runner = os.path.join(self.tmp, 'c8_runner.py')
        with open(runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        args = ['--save_dir', out, '--resume_dir', ckp, '--save_weight', 'pretrain_real',
                '--data_path', data, '--tokenizer_json', I3_TOK_JSON,
                '--tokenizer_path', MODEL_DIR, '--device', 'cpu', '--dtype', 'bfloat16',
                '--hidden_size', '32', '--num_hidden_layers', '1', '--use_moe', '0',
                '--max_seq_len', '16', '--epochs', '1', '--batch_size', '1',
                '--learning_rate', '0.001', '--warmup_ratio', '0.0', '--grad_clip', '1.0',
                '--seed', '1234', '--accumulation_steps', '1', '--save_interval', '2',
                '--log_interval', '2', '--num_workers', '0', '--from_weight', 'none',
                '--from_resume', '0', '--overwrite', '1']

        def run(lock_timeout=None):
            env = dict(os.environ)
            env.update({'WAMEED_P1_SANDBOX': work, 'I3_ROOT': ROOT, 'I3_TRAINER': I3_PRETRAIN,
                        'I3_STOP_AFTER': '0', 'PYTHONIOENCODING': 'utf-8'})
            env.pop('I3_EVENT_LOG', None)
            if lock_timeout is not None:
                env['WAMEED_LOCK_TIMEOUT'] = lock_timeout
            else:
                env.pop('WAMEED_LOCK_TIMEOUT', None)
            p = subprocess.run([PY, '-B', runner] + args, cwd=work, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', timeout=900)
            return p.returncode, p.stdout

        lp = tu._acquire_lock(wpath, timeout=1.0)
        try:
            before = self._snapshot(out, ckp)
            rc, outmsg = run(lock_timeout='0.3')
            self.assertEqual(rc, 10, outmsg[-1500:])
            after = self._snapshot(out, ckp)
            self.assertEqual(before, after, 'trainer overwrite refusal mutated the target')
            self.assertEqual(open(record_path, 'rb').read(), record_before)
            st = tu.read_committed_state(wpath)
            self.assertEqual((st['gid'], st['owner']), (gid_a, 'sessA'))
            self.assertTrue(tu.verify_final_output(wpath, expected_stage='pretrain')[0])
        finally:
            self.assertTrue(tu._release_lock(lp))
        rc, outmsg = run()
        self.assertEqual(rc, 0, outmsg[-1500:])
        ok, reason, rec = tu.verify_final_output(wpath, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertNotEqual(rec['session_id'], 'sessA')
        self.assertEqual(tu.read_committed_state(wpath)['owner'], rec['session_id'])
        self.assertFalse(os.path.exists(tu._owner_path(wpath)))


class Item9DestBindingTests(unittest.TestCase):
    """C9: destination binding, mixed-generation rejection, ownership-gated pruning."""

    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i9c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i9_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        cls.pre_data = os.path.join(cls.croot, 'pre5.jsonl')
        with open(cls.pre_data, 'w', encoding='utf-8') as f:
            for i in range(5):
                f.write(json.dumps({'text': 'جملة اختبار ربط الوجهة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft2.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال ربط رقم %d؟' % (i + 1),
                                    'response': 'إجابة ربط رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.base_work = os.path.join(cls.croot, 'base')
        bdata = os.path.join(cls.croot, 'base2.jsonl')
        with open(bdata, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'text': 'جملة أساس قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        rc, out = cls._run_in(cls.base_work, cls._pre_args(
            cls.base_work, bdata, accumulation_steps=1, save_interval=2, epochs=1))
        if rc != 0:
            raise RuntimeError('failed to build certified base: rc=%s\n%s' % (rc, out[-2000:]))
        cls.base_out = os.path.join(cls.base_work, 'out')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i9_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _meta(session='sessA', E=1, B=500, hidden=32, weight='pretrain_real',
              heads=4, kv=2, vocab=64):
        return {'stage': 'pretrain', 'save_weight': weight, 'hidden_size': hidden,
                'num_hidden_layers': 1, 'use_moe': False, 'vocab_size': vocab,
                'num_attention_heads': heads, 'num_key_value_heads': kv, 'max_seq_len': 16,
                'epochs': E, 'batch_size': 1, 'accumulation_steps': 1,
                'learning_rate': 1e-3, 'seed': 42, 'save_interval': 1,
                'iters_per_epoch': B, 'total_steps': E * B, 'session_id': session}

    @staticmethod
    def _pair(seed, meta, epoch, step):
        torch.manual_seed(seed)
        cfg = WameedConfig(hidden_size=meta['hidden_size'],
                           num_hidden_layers=meta['num_hidden_layers'],
                           num_attention_heads=meta['num_attention_heads'],
                           num_key_value_heads=meta['num_key_value_heads'],
                           vocab_size=meta['vocab_size'], use_moe=bool(meta.get('use_moe')))
        model = WameedForCausalLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
        for p in model.parameters():
            opt.state[p] = {'step': torch.tensor(float(attempts)),
                            'exp_avg': torch.zeros_like(p),
                            'exp_avg_sq': torch.full_like(p, 0.25)}
        return tu.make_pair_payloads(model, opt, None, epoch, step, meta)

    @staticmethod
    def _pre_args(work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0, 'overwrite': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @staticmethod
    def _sft_args(base_dir, save_dir, resume_dir, data_path, **over):
        d = {'save_dir': save_dir, 'base_dir': base_dir, 'resume_dir': resume_dir,
             'save_weight': 'full_sft', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 64, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 1e-5, 'warmup_ratio': 0.25, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 1, 'save_interval': 1, 'log_interval': 2,
             'num_workers': 0, 'from_weight': 'pretrain_real', 'from_resume': 0,
             'overwrite': 0, 'allow_legacy_base': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @classmethod
    def _run_in(cls, cwd, args, stop_after=0, events=None, trainer=None):
        os.makedirs(cwd, exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = cwd
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I3_ROOT'] = ROOT
        env['I3_TRAINER'] = trainer or I3_PRETRAIN
        env['I3_STOP_AFTER'] = str(stop_after)
        if events:
            if os.path.exists(events):
                os.remove(events)
            env['I3_EVENT_LOG'] = events
        else:
            env.pop('I3_EVENT_LOG', None)
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=cwd, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    @staticmethod
    def _read_events(path):
        if not os.path.exists(path):
            return []
        out = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    def _snap(self, *dirs):
        out = {}
        for d in dirs:
            for base, _sub, files in os.walk(d):
                for fn in sorted(files):
                    p = os.path.join(base, fn)
                    out[os.path.relpath(p, self.tmp)] = (os.path.getsize(p), sha(p),
                                                         open(p, 'rb').read())
        return out

    def _assert_zero_updates(self, events):
        self.assertFalse([e for e in self._read_events(events) if e[0] == 'update'],
                         'refused command must perform zero optimizer updates')

    def test_a_shared_resume_resolver_and_commit_refused(self):
        root = self.tmp
        outA, outB, ckp = [os.path.join(root, x) for x in ('outA', 'outB', 'shared')]
        for d in (outA, outB, ckp):
            os.makedirs(d)
        wA = os.path.join(outA, 'pretrain_real_32.pth')
        wB = os.path.join(outB, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        metaA = self._meta('sessA', E=1, B=500)
        wa, ra = self._pair(1, metaA, 0, 250)
        gidA, _ref = tu.commit_generation(wA, r, wa, ra)
        before = self._snap(outA, outB, ckp)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(wB, r)
        self.assertEqual(ctx.exception.code, 10)
        metaB = self._meta('sessB', E=1, B=500)
        wb, rb = self._pair(2, metaB, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.commit_generation(wB, r, wb, rb, allow_new_session=True)
        self.assertEqual(ctx2.exception.code, 10)
        self.assertEqual(self._snap(outA, outB, ckp), before,
                         'cross-target refusal mutated target files')
        gw, gr, ref = tu.resolve_committed(wA, r)
        self.assertEqual(ref['gid'], gidA)
        ckpA = tu.load_resume_strict(gr, metaA, require_session=True)
        tu.validate_committed_loaded(ref, wA, r, gw, gr, ckpA)
        self.assertEqual(int(ckpA['step']), 250)

    def test_b_production_pretrain_shared_resume_refused_zero_updates(self):
        root = self.tmp
        outA, outB, ckp = [os.path.join(root, x) for x in ('outA', 'outB', 'shared')]
        for d in (outA, outB, ckp):
            os.makedirs(d)
        wA = os.path.join(outA, 'pretrain_real_32.pth')
        wB = os.path.join(outB, 'pretrain_real_32.pth')
        argsA = self._pre_args(root, self.pre_data, save_dir=outA, resume_dir=ckp)
        ev = os.path.join(root, 'a1.jsonl')
        rc, out = self._run_in(root, argsA, stop_after=1, events=ev)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertTrue(os.path.exists(tu._ref_path(wA)))
        before = self._snap(outA, outB, ckp)
        argsB = self._pre_args(root, self.pre_data, save_dir=outB, resume_dir=ckp,
                               from_resume=1)
        evB = os.path.join(root, 'b_resume.jsonl')
        rc, out = self._run_in(root, argsB, events=evB)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evB)
        self.assertEqual(self._snap(outA, outB, ckp), before,
                         'cross-target resume refusal mutated files')
        self.assertFalse(os.path.exists(wB))
        # rightful A resumes and saves to completion
        evA = os.path.join(root, 'a2.jsonl')
        argsA_resume = self._pre_args(root, self.pre_data, save_dir=outA, resume_dir=ckp,
                                      from_resume=1)
        rc, out = self._run_in(root, argsA_resume, events=evA)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertTrue([e for e in self._read_events(evA) if e[0] == 'update'])
        ok, reason, rec = tu.verify_final_output(wA, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['final_position'], {'epoch': 0, 'step': 5})
        # fresh B with explicit overwrite must not damage certified A sharing the resume path
        before2 = self._snap(outA, outB, ckp)
        argsBf = self._pre_args(root, self.pre_data, save_dir=outB, resume_dir=ckp,
                                from_resume=0, overwrite=1)
        evBf = os.path.join(root, 'b_over.jsonl')
        rc, out = self._run_in(root, argsBf, events=evBf)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evBf)
        self.assertEqual(self._snap(outA, outB, ckp), before2,
                         'cross-target overwrite refusal mutated certified A')
        ok2, reason2, _ = tu.verify_final_output(wA, expected_stage='pretrain')
        self.assertTrue(ok2, reason2)
        self.assertFalse(os.path.exists(wB))

    def test_c_inverse_layout_same_weight_different_resume_refused(self):
        root = os.path.join(self.tmp, 'inv')
        out, ckpA, ckpB = [os.path.join(root, x) for x in ('out', 'ckpA', 'ckpB')]
        for d in (out, ckpA, ckpB):
            os.makedirs(d)
        w = os.path.join(out, 'pretrain_real_32.pth')
        rA = os.path.join(ckpA, 'pretrain_real_32_resume.pth')
        rB = os.path.join(ckpB, 'pretrain_real_32_resume.pth')
        meta = self._meta('sessA', E=1, B=500)
        wa, ra = self._pair(1, meta, 0, 250)
        gidA, _ = tu.commit_generation(w, rA, wa, ra)
        before = self._snap(out, ckpA, ckpB)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(w, rB)
        self.assertEqual(ctx.exception.code, 10)
        wb, rb = self._pair(2, self._meta('sessB', E=1, B=500), 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.commit_generation(w, rB, wb, rb, allow_new_session=True)
        self.assertEqual(ctx2.exception.code, 10)
        self.assertEqual(self._snap(out, ckpA, ckpB), before)
        gw, gr, ref = tu.resolve_committed(w, rA)
        self.assertEqual(ref['gid'], gidA)
        ckp = tu.load_resume_strict(gr, meta, require_session=True)
        tu.validate_committed_loaded(ref, w, rA, gw, gr, ckp)
        self.assertEqual(int(ckp['step']), 250)

    def test_d_relocation_and_historical_legacy_explicit_path(self):
        # genuine whole-bundle relocation with the original still present
        root = os.path.join(self.tmp, 'rel')
        out, ckp = os.path.join(root, 'out'), os.path.join(root, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        meta = self._meta('sessA', E=1, B=500)
        wa, ra = self._pair(1, meta, 0, 250)
        gidA, _ = tu.commit_generation(w, r, wa, ra)
        moved = os.path.join(self.tmp, 'moved')
        shutil.copytree(out, os.path.join(moved, 'out'))
        shutil.copytree(ckp, os.path.join(moved, 'ckp'))
        wm = os.path.join(moved, 'out', 'pretrain_real_32.pth')
        rm = os.path.join(moved, 'ckp', 'pretrain_real_32_resume.pth')
        self.assertTrue(os.path.exists(w))
        gw, gr, ref = tu.resolve_committed(wm, rm)
        self.assertEqual(ref['gid'], gidA)
        self.assertTrue(os.path.normcase(os.path.abspath(gw)).startswith(
            os.path.normcase(os.path.abspath(moved))))
        ckp = tu.load_resume_strict(gr, meta, require_session=True)
        tu.validate_committed_loaded(ref, wm, rm, gw, gr, ckp)
        gw0, gr0, ref0 = tu.resolve_committed(w, r)
        tu.validate_committed_loaded(ref0, w, r, gw0, gr0,
                                     tu.load_resume_strict(gr0, meta, require_session=True))
        # historical raw canonical: strict default refuses, explicit legacy path works
        hist = os.path.join(self.tmp, 'hist')
        ho, hc = os.path.join(hist, 'out'), os.path.join(hist, 'ckp')
        os.makedirs(ho); os.makedirs(hc)
        hw = os.path.join(ho, 'pretrain_real_32.pth')
        hr = os.path.join(hc, 'pretrain_real_32_resume.pth')
        hmeta = self._meta('hist1', E=1, B=2)
        hwobj, hrdata = self._pair(3, hmeta, 0, 2)
        tu.atomic_torch_save(hwobj, hw)
        tu.atomic_torch_save(hrdata, hr)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(hw, hr)
        self.assertEqual(ctx.exception.code, 10)
        with self.assertRaises(tu.ResumeError) as ctxp:
            tu.publish_final_output(hw, hr, hmeta, stage='pretrain', session_id='hist1')
        self.assertEqual(ctxp.exception.code, 10)
        lw, lr, lref = tu.resolve_committed(hw, hr, allow_legacy_uncommitted=True)
        self.assertIsNone(lref)
        self.assertEqual((os.path.abspath(lw), os.path.abspath(lr)),
                         (os.path.abspath(hw), os.path.abspath(hr)))
        hckp = tu.load_resume_strict(lr, hmeta, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(lref, hw, hr, lw, lr, hckp,
                                                     allow_legacy=True))
        tu.publish_final_output(hw, hr, hmeta, stage='pretrain', session_id='hist1',
                                allow_legacy_uncommitted=True)
        ok, reason, _ = tu.verify_final_output(hw, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        # historical v1 generation reference: strict default refuses, explicit legacy resolves
        h2 = os.path.join(self.tmp, 'hist_v1')
        h2o, h2c = os.path.join(h2, 'out'), os.path.join(h2, 'ckp')
        os.makedirs(h2o); os.makedirs(h2c)
        v1w = os.path.join(h2o, 'pretrain_real_32.pth')
        v1r = os.path.join(h2c, 'pretrain_real_32_resume.pth')
        gw1 = os.path.join(h2o, 'pretrain_real_32.gen.oldv1.pth')
        gr1 = os.path.join(h2c, 'pretrain_real_32_resume.gen.oldv1.pth')
        vmeta = self._meta('v1sess', E=1, B=2)
        vw, vr = self._pair(4, vmeta, 0, 2)
        tu.atomic_torch_save(vw, gw1)
        tu.atomic_torch_save(vr, gr1)
        tu.atomic_torch_save(vw, v1w)
        tu.atomic_torch_save(vr, v1r)
        with open(tu._ref_path(v1w), 'w', encoding='utf-8') as f:
            json.dump({'schema': tu.GENREF_LEGACY_SCHEMA, 'gid': 'oldv1',
                       'weight': {'relpath': 'pretrain_real_32.gen.oldv1.pth'},
                       'resume': {'relpath': os.path.join('..', 'ckp',
                                                          'pretrain_real_32_resume.gen.oldv1.pth')}},
                      f)
        with self.assertRaises(tu.ResumeError) as ctxv:
            tu.resolve_committed(v1w, v1r)
        self.assertEqual(ctxv.exception.code, 10)
        xw, xr, xref = tu.resolve_committed(v1w, v1r, allow_legacy_uncommitted=True)
        self.assertEqual((os.path.abspath(xw), os.path.abspath(xr)),
                         (os.path.abspath(gw1), os.path.abspath(gr1)))
        xckp = tu.load_resume_strict(xr, vmeta, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(xref, v1w, v1r, xw, xr, xckp,
                                                     allow_legacy=True))

    def test_e_mixed_generation_direct_250_500_rejected_before_apply(self):
        out, ckp = os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp')
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        meta = self._meta('sessM', E=1, B=500)
        w1, r1 = self._pair(1, meta, 0, 250)
        gid1, _ = tu.commit_generation(w, r, w1, r1)
        gw1, gr1, ref1 = ref_paths(w)
        w2, r2 = self._pair(2, meta, 0, 500)
        gid2, _ = tu.commit_generation(w, r, w2, r2)
        gw2, gr2, ref2 = ref_paths(w)
        self.assertNotEqual(gid1, gid2)
        self.assertTrue(os.path.exists(gw1) and os.path.exists(gr1))
        mixed = json.loads(json.dumps(ref2))
        mixed['resume'] = json.loads(json.dumps(ref1['resume']))
        tu.write_atomic_text(tu._ref_path(w), json.dumps(mixed, ensure_ascii=False, indent=2))
        # strict resolver rejects a reference whose resume member belongs to another gid
        with self.assertRaises(tu.ResumeError) as ctxm:
            tu.resolve_committed(w, r)
        self.assertEqual(ctxm.exception.code, 10)
        # same gid filename but swapped payload bytes (ref hash updated to match bytes):
        # resolve and load succeed on a 250-step payload mislabeled as generation 2, and the
        # payload binding rejects it before state is applied
        orig_gr2 = open(gr2, 'rb').read()
        orig_ref = open(tu._ref_path(w), 'rb').read()
        swapped = json.loads(json.dumps(ref2))
        swapped['resume']['sha256'] = sha(gr1)
        swapped['resume']['bytes'] = os.path.getsize(gr1)
        with open(gr2, 'wb') as f:
            f.write(open(gr1, 'rb').read())
        tu.write_atomic_text(tu._ref_path(w), json.dumps(swapped, ensure_ascii=False, indent=2))
        wact, ract, ref_m = tu.resolve_committed(w, r)
        self.assertEqual(ref_m['gid'], gid2)
        self.assertEqual(os.path.abspath(wact), os.path.abspath(gw2))
        self.assertEqual(os.path.abspath(ract), os.path.abspath(gr2))
        ckp = tu.load_resume_strict(ract, meta, require_session=True)
        self.assertEqual(int(ckp['step']), 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.validate_committed_loaded(ref_m, w, r, wact, ract, ckp)
        self.assertEqual(ctx.exception.code, 10)
        # restore genuine generation 2; tampered selected weight bytes are rejected on load
        with open(gr2, 'wb') as f:
            f.write(orig_gr2)
        with open(tu._ref_path(w), 'wb') as f:
            f.write(orig_ref)
        ckp2 = tu.load_resume_strict(gr2, meta, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(ref2, w, r, gw2, gr2, ckp2))
        with open(gw2, 'ab') as f:
            f.write(b'TAMPER')
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.validate_committed_loaded(ref2, w, r, gw2, gr2, ckp2)
        self.assertEqual(ctx2.exception.code, 10)

    def test_f_mixed_generation_production_trainer_refused(self):
        work = os.path.join(self.tmp, 'mixedwork')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        args = self._pre_args(work, self.pre_data, epochs=2)
        rc, msg = self._run_in(work, args, stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gw1, gr1, ref1 = ref_paths(w)
        ref1_bytes = open(tu._ref_path(w), 'rb').read()
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=2,
                                                    from_resume=1), stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gw2, gr2, ref2 = ref_paths(w)
        ref2_bytes = open(tu._ref_path(w), 'rb').read()
        self.assertNotEqual(ref1['gid'], ref2['gid'])
        mixed = json.loads(json.dumps(ref2))
        mixed['resume'] = json.loads(json.dumps(ref1['resume']))
        tu.write_atomic_text(tu._ref_path(w), json.dumps(mixed, ensure_ascii=False, indent=2))
        before = self._snap(out, ckp)
        ev = os.path.join(work, 'mixed_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=2,
                                                    from_resume=1), events=ev)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev)
        self.assertEqual(self._snap(out, ckp), before,
                         'mixed-generation refusal mutated files')
        # restore the genuine ref: rightful session resumes and saves to completion
        with open(tu._ref_path(w), 'wb') as f:
            f.write(ref2_bytes)
        ev2 = os.path.join(work, 'rightful_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=2,
                                                    from_resume=1), events=ev2)
        self.assertEqual(rc, 0, msg[-1500:])
        self.assertTrue([e for e in self._read_events(ev2) if e[0] == 'update'])
        ok, reason, rec = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['final_position'], {'epoch': 1, 'step': 5})

    def test_g_selected_bytes_tamper_rejected_on_load(self):
        work = os.path.join(self.tmp, 'tamperwork')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        args = self._pre_args(work, self.pre_data, epochs=1)
        rc, msg = self._run_in(work, args, stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gw, gr, ref = ref_paths(w)
        orig_r = open(gr, 'rb').read()
        orig_w = open(gw, 'rb').read()
        payload = torch.load(gr, map_location='cpu', weights_only=True)
        first = sorted(payload['model'].keys())[0]
        payload['model'][first] = payload['model'][first] + 1.0
        torch.save(payload, gr)
        before = self._snap(out, ckp)
        ev = os.path.join(work, 'r_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev)
        self.assertEqual(self._snap(out, ckp), before)
        with open(gr, 'wb') as f:
            f.write(orig_r)
        with open(gw, 'ab') as f:
            f.write(b'TAMPER')
        before2 = self._snap(out, ckp)
        ev2 = os.path.join(work, 'w_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev2)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev2)
        self.assertEqual(self._snap(out, ckp), before2)
        with open(gw, 'wb') as f:
            f.write(orig_w)
        ev3 = os.path.join(work, 'ok_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev3)
        self.assertEqual(rc, 0, msg[-1500:])
        ok, reason, _ = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)

    def test_h_pointer_removed_stale_aliases_refused_and_recovery(self):
        work = os.path.join(self.tmp, 'ptrwork')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        args = self._pre_args(work, self.pre_data, epochs=1)
        rc, msg = self._run_in(work, args, stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gwA, grA, refA = ref_paths(w)
        ckpA = torch.load(grA, map_location='cpu', weights_only=True)
        metaB = dict(ckpA['run_meta'])
        metaB['session_id'] = 'sessB'
        wb, rb = self._pair(9, metaB, 0, int(ckpA['step']))
        tu._COMMIT_HOOK['fail_after'] = 3
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(w, r, wb, rb, allow_new_session=True,
                                     expected_prev_gid=refA['gid'],
                                     expected_owner_session=refA['owner_session'])
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        refB_bytes = open(tu._ref_path(w), 'rb').read()
        self.assertEqual(open(w, 'rb').read(), open(gwA, 'rb').read(),
                         'canonical alias must still hold A after fail_after=3')
        os.remove(tu._ref_path(w))
        before = self._snap(out, ckp)
        ev = os.path.join(work, 'removed_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev)
        self.assertEqual(self._snap(out, ckp), before,
                         'pointer-missing refusal mutated stale aliases')
        # restore the genuine pointer: latest committed B recovers and saves
        with open(tu._ref_path(w), 'wb') as f:
            f.write(refB_bytes)
        ev2 = os.path.join(work, 'rec_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev2)
        self.assertEqual(rc, 0, msg[-1500:])
        ok, reason, rec = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['session_id'], 'sessB')
        self.assertEqual(rec['final_position'], {'epoch': 0, 'step': 5})

    def test_i_prune_ownership_gating_preserves_unowned_and_certified(self):
        out, ckp = os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp')
        w = os.path.join(out, 'pretrain_real_384.pth')
        r = os.path.join(ckp, 'pretrain_real_384_resume.pth')
        meta = self._meta('sessP', E=2, B=500, weight='pretrain_real')
        sentinels = {
            os.path.join(out, 'pretrain_real_384.gen.sentinel.pth'): b'UNOWNED-OUT',
            os.path.join(ckp, 'pretrain_real_384_resume.gen.sentinel.pth'): b'UNOWNED-CKP',
            os.path.join(out, 'foreign.gen.sentinel.pth'): b'FOREIGN',
            os.path.join(out, 'pretrain_real_384.gen.owned_trap.pth'): b'TRAP',
        }
        for p, b in sentinels.items():
            with open(p, 'wb') as f:
                f.write(b)
        w1, r1 = self._pair(1, meta, 1, 500)
        gid1, _ = tu.commit_generation(w, r, w1, r1)
        tu.publish_final_output(w, r, meta, stage='pretrain', session_id='sessP')
        rec_bytes = open(tu._record_path(w), 'rb').read()
        pairs = {gid1: ref_paths(w)[:2]}
        gids = [gid1]
        for i, seed in enumerate((2, 3, 4), start=1):
            wi, ri = self._pair(seed, meta, 1, 500)
            gid, _ = tu.commit_generation(w, r, wi, ri)
            gids.append(gid)
            pairs[gid] = ref_paths(w)[:2]
        self.assertEqual(len(set(gids)), 4)
        # certified gid1 (record-referenced) and preceding gid3 survive; gid2 (owned,
        # neither current/preceding nor record-referenced) is pruned; sentinels survive
        for g in (gid1, gids[-2], gids[-1]):
            for p in pairs[g]:
                self.assertTrue(os.path.exists(p), 'required generation deleted: %s' % p)
        for p in pairs[gids[1]]:
            self.assertFalse(os.path.exists(p), 'stale owned generation not pruned: %s' % p)
        for p, b in sentinels.items():
            self.assertEqual(open(p, 'rb').read(), b)
        self.assertEqual(open(tu._record_path(w), 'rb').read(), rec_bytes)
        self.assertTrue(tu.verify_final_output(w, expected_stage='pretrain')[0])
        # ownership uncertain: a generation-shaped file not owned by keep_gid is retained
        w2 = os.path.join(out, 'pretrain_real_384_other.pth')
        r2 = os.path.join(ckp, 'pretrain_real_384_other_resume.pth')
        fake_out = os.path.join(out, 'pretrain_real_384_other.gen.deadbeef.pth')
        fake_ckp = os.path.join(ckp, 'pretrain_real_384_other_resume.gen.deadbeef.pth')
        with open(fake_out, 'wb') as f:
            f.write(b'X')
        with open(fake_ckp, 'wb') as f:
            f.write(b'Y')
        tu._prune_generations(w2, r2, keep_gid='notowned', owned_gids=['deadbeef'])
        self.assertTrue(os.path.exists(fake_out) and os.path.exists(fake_ckp),
                        'ownership-uncertain files must be retained')

    def test_j_sft_shared_resume_refused_zero_updates(self):
        root = self.tmp
        outA, outB, ckp = [os.path.join(root, x) for x in ('sftA', 'sftB', 'sft_shared')]
        for d in (outA, outB, ckp):
            os.makedirs(d)
        wA = os.path.join(outA, 'full_sft_32.pth')
        wB = os.path.join(outB, 'full_sft_32.pth')
        argsA = self._sft_args(self.base_out, outA, ckp, self.sft_data)
        rc, out = self._run_in(root, argsA, stop_after=1, trainer=I3_SFT)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertTrue(os.path.exists(tu._ref_path(wA)))
        before = self._snap(outA, outB, ckp)
        argsB = self._sft_args(self.base_out, outB, ckp, self.sft_data, from_resume=1)
        evB = os.path.join(root, 'sft_b.jsonl')
        rc, out = self._run_in(root, argsB, events=evB, trainer=I3_SFT)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evB)
        self.assertEqual(self._snap(outA, outB, ckp), before)
        evA = os.path.join(root, 'sft_a.jsonl')
        argsA_resume = self._sft_args(self.base_out, outA, ckp, self.sft_data, from_resume=1)
        rc, out = self._run_in(root, argsA_resume, events=evA, trainer=I3_SFT)
        self.assertEqual(rc, 0, out[-1500:])
        ok, reason, _ = tu.verify_final_output(wA, expected_stage='full_sft')
        self.assertTrue(ok, reason)
        before2 = self._snap(outA, outB, ckp)
        argsBf = self._sft_args(self.base_out, outB, ckp, self.sft_data,
                                from_resume=0, overwrite=1)
        evBf = os.path.join(root, 'sft_bf.jsonl')
        rc, out = self._run_in(root, argsBf, events=evBf, trainer=I3_SFT)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evBf)
        self.assertEqual(self._snap(outA, outB, ckp), before2)
        self.assertTrue(tu.verify_final_output(wA, expected_stage='full_sft')[0])
        self.assertFalse(os.path.exists(wB))

    def test_k_sft_base_output_overlap_rejected(self):
        work = os.path.join(self.tmp, 'sftoverlap')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        # output target weight aliases the certified base weight
        alias = os.path.join(work, 'alias')
        os.makedirs(alias)
        shutil.copy2(os.path.join(self.base_out, 'pretrain_real_32.pth'),
                     os.path.join(alias, 'pretrain_real_32.pth'))
        for p in os.listdir(self.base_out):
            src = os.path.join(self.base_out, p)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(alias, p))
        args = self._sft_args(alias, alias, ckp, self.sft_data,
                              from_weight='pretrain_real', save_weight='pretrain_real',
                              overwrite=1)
        ev = os.path.join(work, 'alias_ev.jsonl')
        rc, msg = self._run_in(work, args, events=ev, trainer=I3_SFT)
        self.assertEqual(rc, 7, msg[-1500:])
        self.assertIn('base weight', msg)
        self._assert_zero_updates(ev)
        # output resume path collides with the certified base's resume destination while
        # the output weight target differs: cross-target binding rejects before mutation
        base_ckp = os.path.join(self.base_work, 'ckp')
        before = {}
        for base_dir in (self.base_out, base_ckp):
            for fn in sorted(os.listdir(base_dir)):
                p = os.path.join(base_dir, fn)
                if os.path.isfile(p):
                    before[p] = (sha(p), open(p, 'rb').read())
        args2 = self._sft_args(self.base_out, out, base_ckp, self.sft_data,
                               from_weight='pretrain_real', save_weight='pretrain_real',
                               overwrite=1)
        ev2 = os.path.join(work, 'resume_overlap_ev.jsonl')
        rc, msg = self._run_in(work, args2, events=ev2, trainer=I3_SFT)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev2)
        for p, (h, b) in before.items():
            self.assertEqual(sha(p), h)
            self.assertEqual(open(p, 'rb').read(), b)
        self.assertTrue(tu.verify_final_output(
            os.path.join(self.base_out, 'pretrain_real_32.pth'),
            expected_stage='pretrain')[0])


I10_RUNNER = r'''
import os, sys, runpy
sys.path.insert(0, os.environ['I10_ROOT'])
if os.environ.get('I10_DROPOUT') == '1':
    import model.model_wameed as mw
    _OrigConfig = mw.WameedConfig
    class _DropoutConfig(_OrigConfig):
        def __init__(self, *a, **k):
            k.setdefault('dropout', 0.15)
            super().__init__(*a, **k)
    mw.WameedConfig = _DropoutConfig
import torch
import trainer.trainer_utils as tu
if os.environ.get('I10_BAD_SAVE') == '1':
    _orig_make = tu.make_pair_payloads
    def _bad_make(model, optimizer, scaler, epoch, step, run_meta, wandb=None):
        wobj, rdata = _orig_make(model, optimizer, scaler, epoch, step, run_meta, wandb=wandb)
        key = sorted(rdata['model'].keys())[0]
        rdata['model'][key] = torch.full_like(rdata['model'][key].float(), 70000.0)
        wobj[key] = rdata['model'][key].half()
        return wobj, rdata
    tu.make_pair_payloads = _bad_make
_orig_commit = tu.commit_generation
_n = [0]
STOP = int(os.environ.get('I10_STOP_AFTER', '0') or '0')
def _commit(*a, **k):
    r = _orig_commit(*a, **k)
    _n[0] += 1
    if STOP and _n[0] >= STOP:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return r
tu.commit_generation = _commit
runpy.run_path(os.environ['I10_TRAINER'], run_name='__main__')
'''


class Item10CheckpointIntegrityTests(unittest.TestCase):
    """C10: finite FP32/FP16 pair contract, publication validation, RNG/trace/AdamW guards."""

    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i10c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i10_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I10_RUNNER)
        cls.pre_data = os.path.join(cls.croot, 'pre5.jsonl')
        with open(cls.pre_data, 'w', encoding='utf-8') as f:
            for i in range(5):
                f.write(json.dumps({'text': 'جملة فحص سلامة نقطة الاستئناف رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft2.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال سلامة رقم %d؟' % (i + 1),
                                    'response': 'إجابة سلامة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.base_work = os.path.join(cls.croot, 'base')
        bdata = os.path.join(cls.croot, 'base2.jsonl')
        with open(bdata, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'text': 'جملة أساس سلامة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        rc, out = cls._run_in(cls.base_work, cls._pre_args(
            cls.base_work, bdata, accumulation_steps=1, save_interval=2, epochs=1))
        if rc != 0:
            raise RuntimeError('failed to build certified base: rc=%s\n%s' % (rc, out[-2000:]))
        cls.base_out = os.path.join(cls.base_work, 'out')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i10_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)
        self.w = os.path.join(self.tmp, 'out', 'pretrain_real_32.pth')
        self.r = os.path.join(self.tmp, 'ckp', 'pretrain_real_32_resume.pth')

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _meta(session='sessA', E=1, B=2, hidden=32, weight='pretrain_real',
              stage='pretrain', heads=4, kv=2, vocab=64):
        return tiny_meta(stage=stage, session_id=session, E=E, B=B, hidden=hidden,
                         vocab=vocab, layers=1, heads=heads, kv=kv, weight=weight)

    @staticmethod
    def _pair(seed, meta, epoch, step):
        model = tiny_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                           heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'],
                           vocab=meta['vocab_size'])
        opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
        seen = set()
        for g in opt.param_groups:
            for p in g['params']:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                opt.state[p] = {'step': torch.tensor(float(attempts)),
                                'exp_avg': torch.zeros_like(p),
                                'exp_avg_sq': torch.full_like(p, 0.25)}
        return tu.make_pair_payloads(model, opt, None, epoch, step, meta)

    @staticmethod
    def _pre_args(work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0, 'overwrite': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @staticmethod
    def _sft_args(base_dir, save_dir, resume_dir, data_path, **over):
        d = {'save_dir': save_dir, 'base_dir': base_dir, 'resume_dir': resume_dir,
             'save_weight': 'full_sft', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 64, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 1e-5, 'warmup_ratio': 0.25, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 1, 'save_interval': 1, 'log_interval': 2,
             'num_workers': 0, 'from_weight': 'pretrain_real', 'from_resume': 0,
             'overwrite': 0, 'allow_legacy_base': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @classmethod
    def _run_in(cls, cwd, args, trainer=None, stop_after=0, bad_save=False, dropout=False):
        os.makedirs(cwd, exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = cwd
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I10_ROOT'] = ROOT
        env['I10_TRAINER'] = trainer or I3_PRETRAIN
        env['I10_STOP_AFTER'] = str(stop_after)
        env['I10_BAD_SAVE'] = '1' if bad_save else '0'
        env['I10_DROPOUT'] = '1' if dropout else '0'
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=cwd, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    def _snap(self, *dirs):
        out = {}
        for d in dirs:
            for base, _sub, files in os.walk(d):
                for fn in sorted(files):
                    p = os.path.join(base, fn)
                    out[os.path.relpath(p, self.tmp)] = (os.path.getsize(p), sha(p),
                                                         open(p, 'rb').read())
        return out

    def _assert_bad_save_clean(self, out_dir, ckp_dir, weight='pretrain_real'):
        w = os.path.join(out_dir, '%s_32.pth' % weight)
        r = os.path.join(ckp_dir, '%s_32_resume.pth' % weight)
        self.assertFalse(os.path.exists(w), 'invalid pair must not become canonical weight')
        self.assertFalse(os.path.exists(r), 'invalid pair must not become canonical resume')
        self.assertFalse(os.path.exists(tu._ref_path(w)), 'invalid pair must not switch the reference')
        self.assertFalse(os.path.exists(tu._record_path(w)), 'invalid pair must not publish a record')
        for d in (out_dir, ckp_dir):
            if os.path.isdir(d):
                leftovers = [n for n in os.listdir(d) if '.gen.' in n]
                self.assertFalse(leftovers, 'invalid staged pair left behind: %s' % leftovers)

    def test_a_finite_overflow_and_pair_contract(self):
        # direct helper: valid pair passes, FP32 70000 exporting to FP16 infinity is refused
        meta = self._meta('sessA', E=1, B=2)
        wobj, rdata = self._pair(1, meta, 0, 2)
        wf = os.path.join(self.tmp, 'ok_w.pth')
        rf = os.path.join(self.tmp, 'ok_r.pth')
        torch.save(wobj, wf)
        torch.save(rdata, rf)
        self.assertTrue(tu._assert_pair_consistent(wf, rf))
        key = sorted(rdata['model'].keys())[0]
        self.assertEqual(rdata['model'][key].dtype, torch.float32)
        self.assertEqual(wobj[key].dtype, torch.float16)
        bad_r = dict(rdata)
        bad_r['model'] = dict(rdata['model'])
        bad_r['model'][key] = torch.full_like(rdata['model'][key], 70000.0)
        bad_w = dict(wobj)
        bad_w[key] = bad_r['model'][key].half()
        self.assertTrue(torch.isinf(bad_w[key]).any(), 'fixture must overflow FP16 to infinity')
        self.assertTrue(torch.isfinite(bad_r['model'][key]).all())
        bw = os.path.join(self.tmp, 'over_w.pth')
        br = os.path.join(self.tmp, 'over_r.pth')
        torch.save(bad_w, bw)
        torch.save(bad_r, br)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(bw, br)
        self.assertEqual(ctx.exception.code, 10)
        # expected dtypes, matching keys/shapes, finite values and exact conversion equality
        def _save_pair(weight_obj, data_obj, tag):
            wp = os.path.join(self.tmp, tag + '_w.pth')
            rp = os.path.join(self.tmp, tag + '_r.pth')
            torch.save(weight_obj, wp)
            torch.save(data_obj, rp)
            return wp, rp
        import copy as _copy
        w2 = dict(wobj)
        w2[key] = w2[key].float()
        wp, rp = _save_pair(w2, rdata, 'wdtype')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        r2 = _copy.deepcopy(rdata)
        r2['model'][key] = r2['model'][key].half()
        wp, rp = _save_pair(wobj, r2, 'rdtype')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        w3 = dict(wobj)
        del w3[key]
        wp, rp = _save_pair(w3, rdata, 'wkey')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        r3 = _copy.deepcopy(rdata)
        r3['model'][key] = r3['model'][key].reshape(-1)[:1]
        wp, rp = _save_pair(wobj, r3, 'rshape')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        w4 = dict(wobj)
        w4[key] = w4[key].clone()
        w4[key].view(-1)[0] = w4[key].view(-1)[0] + 1
        wp, rp = _save_pair(w4, rdata, 'wval')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        r5 = _copy.deepcopy(rdata)
        r5['model'][key] = torch.full_like(rdata['model'][key], float('nan'))
        wp, rp = _save_pair(wobj, r5, 'rnan')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        # publication with an overflowing raw pair is refused before the record exists
        pw = os.path.join(self.tmp, 'raw_w.pth')
        pr = os.path.join(self.tmp, 'raw_r.pth')
        torch.save(bad_w, pw)
        torch.save(bad_r, pr)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(pw, pr, meta, stage='pretrain', session_id='sessA',
                                    allow_legacy_uncommitted=True)
        self.assertEqual(ctx.exception.code, 10)
        self.assertFalse(os.path.exists(tu._record_path(pw)))
        # commit_generation refuses an invalid pair without touching committed A
        wa, ra = self._pair(1, meta, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                session_id='sessA', expected_gid=gid_a)
        before = self._snap(os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp'))
        wb, rb = self._pair(2, meta, 0, 2)
        rb['model'][key] = torch.full_like(rb['model'][key], 70000.0)
        wb[key] = rb['model'][key].half()
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, wb, rb)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(self._snap(os.path.join(self.tmp, 'out'),
                                    os.path.join(self.tmp, 'ckp')), before)
        self.assertEqual(tu.read_committed_state(self.w)['gid'], gid_a)
        self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain')[0])
        # production trainers refuse the same bad save before pointer or record publication
        for label, trainer, args_fn in (
                ('pretrain', I3_PRETRAIN,
                 lambda work: self._pre_args(work, self.pre_data)),
                ('sft', I3_SFT,
                 lambda work: self._sft_args(self.base_out, os.path.join(work, 'out'),
                                             os.path.join(work, 'ckp'), self.sft_data))):
            fresh = os.path.join(self.tmp, 'bad_' + label)
            os.makedirs(fresh)
            rc, out = self._run_in(fresh, args_fn(fresh), trainer=trainer, bad_save=True)
            self.assertEqual(rc, 10, '%s bad save must exit 10: %s' % (label, out[-1500:]))
            self._assert_bad_save_clean(os.path.join(fresh, 'out'),
                                        os.path.join(fresh, 'ckp'),
                                        'pretrain_real' if label == 'pretrain' else 'full_sft')
            weight = 'pretrain_real' if label == 'pretrain' else 'full_sft'
            # an overwrite run with a bad save also leaves prior certified A untouched
            valid = os.path.join(self.tmp, 'prior_' + label)
            os.makedirs(valid)
            rc, out = self._run_in(valid, args_fn(valid), trainer=trainer)
            self.assertEqual(rc, 0, '%s prior valid run failed: %s' % (label, out[-1500:]))
            stage = 'pretrain' if label == 'pretrain' else 'full_sft'
            vw = os.path.join(valid, 'out', '%s_32.pth' % weight)
            ok, reason, _ = tu.verify_final_output(vw, expected_stage=stage)
            self.assertTrue(ok, reason)
            snap = self._snap(os.path.join(valid, 'out'), os.path.join(valid, 'ckp'))
            rec_before = open(tu._record_path(vw), 'rb').read()
            args_bad_over = (self._pre_args(valid, self.pre_data, overwrite=1)
                             if label == 'pretrain'
                             else self._sft_args(self.base_out, os.path.join(valid, 'out'),
                                                 os.path.join(valid, 'ckp'), self.sft_data,
                                                 overwrite=1))
            rc, out = self._run_in(valid, args_bad_over, trainer=trainer, bad_save=True)
            self.assertEqual(rc, 10, '%s overwrite bad save must exit 10: %s' % (label, out[-1500:]))
            self.assertEqual(self._snap(os.path.join(valid, 'out'),
                                        os.path.join(valid, 'ckp')), snap)
            self.assertEqual(open(tu._record_path(vw), 'rb').read(), rec_before)
            ok, reason, _ = tu.verify_final_output(vw, expected_stage=stage)
            self.assertTrue(ok, reason)

    def test_b_publication_validation_conflicts_and_concurrent(self):
        meta = self._meta('sessA', E=1, B=2)
        wa, ra = self._pair(1, meta, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                session_id='sessA', expected_gid=gid_a)
        rec_p = tu._record_path(self.w)
        rec_bytes = open(rec_p, 'rb').read()
        ok, reason, _ = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        conf_meta = dict(meta)
        conf_meta['hidden_size'] = 64
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, conf_meta, stage='pretrain',
                                    session_id='sessA', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                    session_id='sessZ', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, meta, stage='full_sft',
                                    session_id='sessA', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        conf_plan = dict(meta)
        conf_plan['iters_per_epoch'] = 3
        conf_plan['total_steps'] = 3
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, conf_plan, stage='pretrain',
                                    session_id='sessA', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        ok, reason, rec_a = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        # direct candidate-record validation catches position conflicts
        wact, ract, _ref = tu.resolve_committed(self.w, self.r)
        ckp = torch.load(ract, map_location='cpu', weights_only=True)
        import copy as _copy
        bad_rec = _copy.deepcopy(rec_a)
        bad_rec['final_position']['step'] = 1
        ok_b, reason_b = tu._validate_record_binding(bad_rec, ckp, wact, ract, self.w)
        self.assertFalse(ok_b)
        self.assertIn('position', reason_b.lower())
        bad_rec = _copy.deepcopy(rec_a)
        bad_rec['final_position']['epoch'] = 1
        ok_b, _ = tu._validate_record_binding(bad_rec, ckp, wact, ract, self.w)
        self.assertFalse(ok_b)
        # lock-held publication times out and leaves the record untouched
        child = os.path.join(self.tmp, 'pub_locked.py')
        with open(child, 'w', encoding='utf-8') as f:
            f.write(r'''
import os, sys, json
sys.path.insert(0, %r)
import trainer.trainer_utils as tu
try:
    tu.publish_final_output(os.environ['W'], os.environ['R'], json.loads(os.environ['META']),
                            stage='pretrain', session_id='sessA', expected_gid=os.environ['GID'])
except tu.ResumeError as exc:
    print('RESUMEERR', exc.code, str(exc))
    sys.exit(exc.code)
print('OK')
''' % ROOT)
        locks = tu._acquire_dest_locks(self.w, self.r)
        try:
            env = dict(os.environ)
            env.update({'W': self.w, 'R': self.r, 'META': json.dumps(meta), 'GID': gid_a,
                        'WAMEED_LOCK_TIMEOUT': '0.3', 'PYTHONIOENCODING': 'utf-8'})
            p = subprocess.run([PY, '-B', child], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', timeout=300)
            self.assertEqual(p.returncode, 10, p.stdout[-1000:])
            self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        finally:
            for lp in reversed(locks):
                tu._release_lock(lp)
        ok, reason, _ = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        # concurrent publication (A) versus replacement commit + publication (B)
        meta_b = self._meta('sessB', E=1, B=2)
        go = os.path.join(self.tmp, 'go.flag')
        race = os.path.join(self.tmp, 'race_b.py')
        with open(race, 'w', encoding='utf-8') as f:
            f.write(r'''
import os, sys, json, time
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(os.environ['META'])
torch.manual_seed(2)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
attempts = tu.expected_update_attempts(0, meta['iters_per_epoch'], meta['accumulation_steps'],
                                       meta['iters_per_epoch'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(float(attempts)),
                    'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, meta['iters_per_epoch'], meta)
print('READY', flush=True)
while not os.path.exists(os.environ['GO']):
    time.sleep(0.01)
gid, _ = tu.commit_generation(os.environ['W'], os.environ['R'], wobj, rdata,
                              allow_new_session=True, expected_prev_gid=os.environ['GIDA'],
                              expected_owner_session='sessA')
tu.publish_final_output(os.environ['W'], os.environ['R'], meta, stage='pretrain',
                        session_id='sessB', expected_gid=gid)
print(json.dumps({'gid': gid}), flush=True)
''' % ROOT)
        env = dict(os.environ)
        env.update({'W': self.w, 'R': self.r, 'META': json.dumps(meta_b), 'GO': go,
                    'GIDA': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        proc = subprocess.Popen([PY, '-B', race], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                errors='replace')
        try:
            ready = False
            for _ in range(200):
                line = proc.stdout.readline()
                if not line:
                    break
                if line.strip() == 'READY':
                    ready = True
                    break
            self.assertTrue(ready, 'race child did not become ready')
            with open(go, 'w') as f:
                f.write('go')
            a_code = 0
            try:
                tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                        session_id='sessA', expected_gid=gid_a)
            except tu.ResumeError as exc:
                a_code = exc.code
            rest = proc.communicate(timeout=600)[0]
            self.assertEqual(proc.returncode, 0, rest[-1500:])
            gid_b = json.loads(rest.strip().splitlines()[-1])['gid']
            self.assertIn(a_code, (0, 10))
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertNotEqual(gid_b, gid_a)
        st = tu.read_committed_state(self.w)
        self.assertEqual((st['gid'], st['owner']), (gid_b, 'sessB'))
        ok, reason, rec_b = tu.verify_final_output(self.w, expected_stage='pretrain',
                                                   expected_session_id='sessB')
        self.assertTrue(ok, reason)
        self.assertEqual(rec_b['generation']['gid'], gid_b)

    def test_c_rng_trace_and_adamw_validation(self):
        meta = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        payload, model, _opt = i3_payload(meta, epoch=0, step=2)
        self.assertEqual(payload.get('format'), tu.RESUME_FORMAT)
        trace = payload.get('param_trace')
        self.assertEqual(trace.get('schema'), tu.PARAMTRACE_SCHEMA)
        state_ids = {int(k) for k in payload['optimizer']['state'].keys()}
        self.assertEqual(set(trace['stateful_ids']), state_ids)
        self.assertEqual(trace['stateless_ids'], [])
        fresh, fopt = i3_fresh(meta, seed=9)
        self.assertEqual(int(self._accept_i3(payload, meta, fresh, fopt)['step']), 2)
        # genuinely inactive parameter: recorded as stateless with a real optimizer id
        n_opt = len({id(p) for p in i3_model(meta, seed=1).parameters() if p.requires_grad})
        payload_i, mi, _oi = i3_payload(meta, epoch=0, step=2, stateless_ids=(n_opt - 1,))
        tr_i = payload_i['param_trace']
        self.assertEqual(tr_i['stateless_ids'], [n_opt - 1])
        inactive = [k for k, v in tr_i['entries'].items()
                    if v.get('kind') == 'parameter' and v.get('optimizer_id') == n_opt - 1]
        self.assertEqual(len(inactive), 1)
        self.assertFalse(tr_i['entries'][inactive[0]]['stateful'])
        fresh_i, fopt_i = i3_fresh(meta, seed=9)
        self._accept_i3(payload_i, meta, fresh_i, fopt_i)
        # lost state entry for a previously updated parameter is corruption
        import copy as _copy
        active = sorted(state_ids)[0]
        active_key = next(k for k, v in trace['entries'].items()
                          if v.get('optimizer_id') == active and v.get('stateful'))
        self.assertTrue(trace['entries'][active_key]['stateful'])
        lost = _copy.deepcopy(payload)
        del lost['optimizer']['state'][active]
        fresh_l, fopt_l = i3_fresh(meta, seed=9)
        with self.assertRaises(tu.ResumeError) as ctx_lost:
            tu.load_resume_strict(self._save_payload(lost), meta, model=fresh_l,
                                  optimizer=fopt_l, require_session=True)
        self.assertEqual(ctx_lost.exception.code, 5)
        self.assertIn('lost optimizer state', ctx_lost.exception.msg.lower())
        # missing / malformed RNG state rejected before any state applies
        bad_rng = []
        p = _copy.deepcopy(payload)
        del p['rng_state']
        bad_rng.append(('missing rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['torch_cpu'] = torch.zeros(3, dtype=torch.uint8)
        bad_rng.append(('short torch_cpu', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['torch_cpu'] = torch.zeros(5056, dtype=torch.float32)
        bad_rng.append(('wrong dtype torch_cpu', p))
        p = _copy.deepcopy(payload)
        del p['rng_state']['python']
        bad_rng.append(('missing python rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['python'] = (1, 'not-a-tuple', None)
        bad_rng.append(('malformed python rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['numpy'] = ['bad-alg', [], 0, 0, 0.0]
        bad_rng.append(('malformed numpy rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['torch_cuda'] = 'not-a-list'
        bad_rng.append(('malformed cuda rng', p))
        for name, bad in bad_rng:
            fresh_r, fopt_r = i3_fresh(meta, seed=9)
            with self.assertRaises(tu.ResumeError) as ctx_r:
                tu.load_resume_strict(self._save_payload(bad), meta, model=fresh_r,
                                      optimizer=fopt_r, require_session=True)
            self.assertEqual(ctx_r.exception.code, 5, name)
            self.assertIn('rng', ctx_r.exception.msg.lower(), name)
        # missing / malformed parameter trace rejected
        p = _copy.deepcopy(payload)
        del p['param_trace']
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        self.assertIn('trace', ctx_t.exception.msg.lower())
        p = _copy.deepcopy(payload)
        p['param_trace']['schema'] = 'wrong.schema'
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        p = _copy.deepcopy(payload)
        del p['param_trace']['entries'][active_key]
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        p = _copy.deepcopy(payload)
        p['param_trace']['stateful_ids'] = []
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        # invalid AdamW betas and configuration mismatches rejected; lr scheduling preserved
        for bad_betas in ([1.0, 0.999], [-0.1, 0.9], [0.9], [float('nan'), 0.9],
                          [0.9, float('inf')], ('x', 0.9), [0.9, 0.999, 1.0]):
            p = _copy.deepcopy(payload)
            p['optimizer']['param_groups'][0]['betas'] = bad_betas
            fresh_b, fopt_b = i3_fresh(meta, seed=9)
            with self.assertRaises(tu.ResumeError) as ctx_b:
                tu.load_resume_strict(self._save_payload(p), meta, model=fresh_b,
                                      optimizer=fopt_b, require_session=True)
            self.assertEqual(ctx_b.exception.code, 5)
            self.assertIn('betas', ctx_b.exception.msg.lower())
        bad_cfgs = []
        p = _copy.deepcopy(payload)
        del p['optimizer']['param_groups'][0]['betas']
        bad_cfgs.append(('missing betas', p, 'betas'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['eps'] = 0.0
        bad_cfgs.append(('eps zero', p, 'eps'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['eps'] = 1e-4
        bad_cfgs.append(('eps mismatch', p, 'eps'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['weight_decay'] = 0.3
        bad_cfgs.append(('weight_decay mismatch', p, 'weight_decay'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['weight_decay'] = -0.1
        bad_cfgs.append(('negative weight_decay', p, 'weight_decay'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['amsgrad'] = True
        bad_cfgs.append(('amsgrad mismatch', p, 'amsgrad'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['maximize'] = True
        bad_cfgs.append(('maximize mismatch', p, 'maximize'))
        for name, bad, needle in bad_cfgs:
            fresh_c, fopt_c = i3_fresh(meta, seed=9)
            with self.assertRaises(tu.ResumeError) as ctx_c:
                tu.load_resume_strict(self._save_payload(bad), meta, model=fresh_c,
                                      optimizer=fopt_c, require_session=True)
            self.assertEqual(ctx_c.exception.code, 5, name)
            self.assertIn(needle, ctx_c.exception.msg.lower(), name)
        # saved lr may differ (scheduler); skipped update with active scaler stays legitimate
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['lr'] = 0.000123
        fresh_s, fopt_s = i3_fresh(meta, seed=9)
        self._accept_i3(p, meta, fresh_s, fopt_s)
        p_skip, _mk, _ok = i3_payload(meta, epoch=0, step=2, attempts=0)
        p_skip['scaler'] = dict(I3_VALID_SCALER)
        fresh_k, fopt_k = i3_fresh(meta, seed=9)
        self._accept_i3(p_skip, meta, fresh_k, fopt_k)
        # refusal leaves live model/optimizer unchanged and performs zero updates
        fresh_z, fopt_z = i3_fresh(meta, seed=9)
        before = {k: v.detach().clone() for k, v in fresh_z.state_dict().items()}
        calls = [0]
        orig_step = fopt_z.step
        def counted(*a, **k):
            calls[0] += 1
            return orig_step(*a, **k)
        fopt_z.step = counted
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['betas'] = [1.0, 0.999]
        path = self._save_payload(p)
        digest = sha(path)
        with self.assertRaises(tu.ResumeError) as ctx_z:
            tu.load_resume_strict(path, meta, model=fresh_z, optimizer=fopt_z,
                                  require_session=True)
        self.assertEqual(ctx_z.exception.code, 5)
        self.assertEqual(digest, sha(path))
        for k, v in fresh_z.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), 'refusal mutated %s' % k)
        self.assertEqual(fopt_z.state_dict()['state'], {})
        self.assertEqual(calls[0], 0)

    def _save_payload(self, payload):
        p = os.path.join(self.tmp, 'payload_%d.pth' % (len(os.listdir(self.tmp))))
        torch.save(payload, p)
        return p

    def _accept_i3(self, payload, meta, model, opt):
        return tu.load_resume_strict(self._save_payload(payload), meta, model=model,
                                     optimizer=opt, require_session=True)

    def test_d_mid_epoch_dropout_resume_restores_rng_fresh_process(self):
        full = os.path.join(self.tmp, 'drop_full')
        os.makedirs(full)
        rc, out = self._run_in(full, self._pre_args(full, self.pre_data), dropout=True)
        self.assertEqual(rc, 0, out[-1500:])
        inter = os.path.join(self.tmp, 'drop_inter')
        os.makedirs(inter)
        rc, out = self._run_in(inter, self._pre_args(inter, self.pre_data),
                               stop_after=1, dropout=True)
        self.assertEqual(rc, 0, 'mid-epoch stop failed: %s' % out[-1500:])
        iw = os.path.join(inter, 'out', 'pretrain_real_32.pth')
        ir = os.path.join(inter, 'ckp', 'pretrain_real_32_resume.pth')
        _iwa, iract, _iref = tu.resolve_committed(iw, ir)
        ickp = torch.load(iract, map_location='cpu', weights_only=True)
        self.assertEqual((int(ickp['epoch']), int(ickp['step'])), (0, 2))
        self.assertFalse(os.path.exists(tu._record_path(iw)))
        res = os.path.join(self.tmp, 'drop_resume')
        os.makedirs(res)
        shutil.copytree(os.path.join(inter, 'out'), os.path.join(res, 'out'))
        shutil.copytree(os.path.join(inter, 'ckp'), os.path.join(res, 'ckp'))
        rc, out = self._run_in(res, self._pre_args(res, self.pre_data, from_resume=1),
                               dropout=True)
        self.assertEqual(rc, 0, 'fresh-process dropout resume failed: %s' % out[-1500:])
        fw = os.path.join(full, 'out', 'pretrain_real_32.pth')
        fr = os.path.join(full, 'ckp', 'pretrain_real_32_resume.pth')
        rw = os.path.join(res, 'out', 'pretrain_real_32.pth')
        rr_p = os.path.join(res, 'ckp', 'pretrain_real_32_resume.pth')
        for w, r, stage in ((fw, fr, 'pretrain'), (rw, rr_p, 'pretrain')):
            ok, reason, _ = tu.verify_final_output(w, expected_stage=stage)
            self.assertTrue(ok, reason)
        wu, ru, _ = tu.resolve_committed(fw, fr)
        wr, rrp, _ = tu.resolve_committed(rw, rr_p)
        wobj_u = torch.load(wu, map_location='cpu', weights_only=True)
        wobj_r = torch.load(wr, map_location='cpu', weights_only=True)
        self.assertEqual(set(wobj_u), set(wobj_r))
        for k in wobj_u:
            self.assertTrue(torch.equal(wobj_u[k], wobj_r[k]), 'final weight differs on %s' % k)
        cu = torch.load(ru, map_location='cpu', weights_only=True)
        cr = torch.load(rrp, map_location='cpu', weights_only=True)
        self.assertEqual(set(cu['model']), set(cr['model']))
        for k in cu['model']:
            self.assertTrue(torch.equal(cu['model'][k], cr['model'][k]),
                            'full-precision resumed parameter differs on %s' % k)
        self.assertEqual((cu['epoch'], cu['step']), (cr['epoch'], cr['step']))
        self.assertTrue(torch.equal(cu['rng_state']['torch_cpu'],
                                    cr['rng_state']['torch_cpu']),
                        'resumed dropout RNG stream must match the uninterrupted run')


class Item11WarmStartAndIntervalsTests(unittest.TestCase):
    """C11: protected pretrain warm start (explicit legacy opt-in + independent digest +
    finite strictly-compatible tensors) and positive training-arg validation in both trainers."""

    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i11c_', dir=TMP_ROOT)
        cls.data = os.path.join(cls.croot, 'pre.jsonl')
        with open(cls.data, 'w', encoding='utf-8') as f:
            for i in range(3):
                f.write(json.dumps({'text': 'جملة اختبار بداية دافئة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft1.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال رقم 1؟', 'response': 'إجابة رقم 1.'},
                               ensure_ascii=False) + '\n')
        vocab = tu.load_tokenizer_vocab_size(I3_TOK_JSON)
        cfg = WameedConfig(hidden_size=32, num_hidden_layers=1, use_moe=False, vocab_size=vocab)
        torch.manual_seed(11)
        model = WameedForCausalLM(cfg)
        cls.raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i11_', dir=TMP_ROOT)

    @staticmethod
    def _pre_args(work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0, 'overwrite': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @staticmethod
    def _sft_args(base_dir, save_dir, resume_dir, data_path, **over):
        d = {'save_dir': save_dir, 'base_dir': base_dir, 'resume_dir': resume_dir,
             'save_weight': 'full_sft', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 64, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 1e-5, 'warmup_ratio': 0.25, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 1, 'save_interval': 1, 'log_interval': 2,
             'num_workers': 0, 'from_weight': 'pretrain_real', 'from_resume': 0,
             'overwrite': 0, 'allow_legacy_base': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_state(self, work, name, state=None):
        d = os.path.join(work, 'out')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, '%s_32.pth' % name)
        torch.save(dict(self.raw_state) if state is None else state, p)
        return p, sha(p)

    def _run(self, cwd, args, script=None, timeout=120):
        os.makedirs(cwd, exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = cwd
        env['PYTHONIOENCODING'] = 'utf-8'
        p = subprocess.run([PY, '-B', script or I3_PRETRAIN] + args, cwd=cwd, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=timeout)
        return p.returncode, p.stdout

    def _assert_no_outputs(self, work, base_path, base_bytes):
        out = os.path.join(work, 'out')
        ckp = os.path.join(work, 'ckp')
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        self.assertFalse(os.path.exists(w), 'refused warm start must not write output weight')
        self.assertFalse(os.path.exists(r), 'refused warm start must not write resume')
        self.assertFalse(os.path.exists(tu._record_path(w)), 'refused warm start must not publish')
        self.assertFalse(os.path.exists(tu._ref_path(w)), 'refused warm start must not commit')
        for d in (out, ckp):
            if os.path.isdir(d):
                self.assertFalse([n for n in os.listdir(d) if '.gen.' in n])
        self.assertEqual(open(base_path, 'rb').read(), base_bytes,
                         'legacy base bytes must stay untouched')
        self.assertFalse(os.path.exists(tu._record_path(base_path)),
                         'no historical certificate may be issued for a legacy base')
        self.assertFalse(os.path.exists(tu._ref_path(base_path)),
                         'no committed generation may be created for a legacy base')

    def test_pretrain_legacy_warm_start_requires_opt_in_and_digest(self):
        work = os.path.join(self.tmp, 'w1')
        bp, digest = self._write_state(work, 'legacy_warm')
        bbytes = open(bp, 'rb').read()
        # no opt-in even with the correct digest
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 legacy_base_sha256=digest))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertIn('legacy', out.lower())
        self._assert_no_outputs(work, bp, bbytes)
        # opt-in without an independently supplied digest
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 allow_legacy_base=1))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertIn('legacy_base_sha256', out)
        self._assert_no_outputs(work, bp, bbytes)
        # wrong digest
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 allow_legacy_base=1,
                                                 legacy_base_sha256='0' * 64))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertIn('mismatch', out.lower())
        self._assert_no_outputs(work, bp, bbytes)
        # correct independent digest + opt-in succeeds read-only without issuing a certificate
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 allow_legacy_base=1,
                                                 legacy_base_sha256=digest))
        self.assertEqual(rc, 0, out[-2000:])
        self.assertIn('[LEGACY]', out)
        self.assertIn('READ-ONLY', out)
        self.assertIn(digest, out)
        self.assertEqual(open(bp, 'rb').read(), bbytes)
        self.assertFalse(os.path.exists(tu._record_path(bp)))
        self.assertFalse(os.path.exists(tu._ref_path(bp)))
        ok, reason, _ = tu.verify_final_output(
            os.path.join(work, 'out', 'pretrain_real_32.pth'), expected_stage='pretrain')
        self.assertTrue(ok, reason)

    def test_pretrain_legacy_warm_start_rejects_invalid_tensors_and_refs(self):
        # committed reference without a completion record is never overridable by legacy import
        work = os.path.join(self.tmp, 'wref')
        bp, digest = self._write_state(work, 'legacy_ref')
        with open(tu._ref_path(bp), 'w', encoding='utf-8') as f:
            f.write('{}')
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_ref',
                                                 allow_legacy_base=1, legacy_base_sha256=digest))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertFalse(os.path.exists(os.path.join(work, 'out', 'pretrain_real_32.pth')))
        # non-finite tensor, missing key, extra key, shape mismatch: refused before any use
        cases = []
        st = {k: v.clone() for k, v in self.raw_state.items()}
        nk = sorted(st)[-1]
        st[nk] = st[nk].clone()
        st[nk].view(-1)[0] = float('nan')
        cases.append(('nan', st, 'non-finite'))
        st = {k: v.clone() for k, v in self.raw_state.items()}
        del st['model.norm.weight']
        cases.append(('missing', st, 'missing'))
        st = {k: v.clone() for k, v in self.raw_state.items()}
        st['extra.weight'] = torch.zeros(1)
        cases.append(('extra', st, 'extra'))
        st = {k: v.clone() for k, v in self.raw_state.items()}
        st['model.norm.weight'] = st['model.norm.weight'].reshape(-1)[:1].clone()
        cases.append(('shape', st, 'shape'))
        for tag, state, needle in cases:
            w = os.path.join(self.tmp, 'w_' + tag)
            bp2, d2 = self._write_state(w, 'legacy_warm', state)
            b2 = open(bp2, 'rb').read()
            rc, out = self._run(w, self._pre_args(w, self.data, from_weight='legacy_warm',
                                                  allow_legacy_base=1, legacy_base_sha256=d2))
            self.assertEqual(rc, 8, '%s: %s' % (tag, out[-1500:]))
            self.assertIn(needle, out.lower(), tag)
            self._assert_no_outputs(w, bp2, b2)

    def test_pretrain_resume_cannot_combine_with_warm_start(self):
        work = os.path.join(self.tmp, 'mix')
        rc, out = self._run(work, self._pre_args(work, self.data, from_resume=1,
                                                 from_weight='legacy_warm'))
        self.assertEqual(rc, 5, out[-1500:])
        self.assertIn('from_weight', out)
        self.assertFalse(os.path.exists(os.path.join(work, 'out')))

    def test_invalid_intervals_refused_bounded_both_trainers(self):
        combos = [(a, v) for a in ('save_interval', 'log_interval', 'batch_size',
                                   'accumulation_steps') for v in (0, -2)]
        for trainer in ('pretrain', 'sft'):
            for arg, val in combos:
                tag = '%s_%s_%s' % (trainer, arg, str(val).replace('-', 'n'))
                work = os.path.join(self.tmp, tag)
                if trainer == 'pretrain':
                    args = self._pre_args(work, self.data, **{arg: val})
                    script = I3_PRETRAIN
                else:
                    args = self._sft_args(os.path.join(self.tmp, 'nobase'),
                                          os.path.join(work, 'out'), os.path.join(work, 'ckp'),
                                          self.sft_data, from_weight='none', **{arg: val})
                    script = I3_SFT
                env = dict(os.environ)
                env['WAMEED_P1_SANDBOX'] = work
                env['PYTHONIOENCODING'] = 'utf-8'
                try:
                    p = subprocess.run([PY, '-B', script] + args, cwd=self.tmp, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', timeout=25)
                except subprocess.TimeoutExpired:
                    self.fail('%s %s=%s did not fail fast (possible non-advancing save loop)'
                              % (trainer, arg, val))
                self.assertEqual(p.returncode, 5, '%s %s=%s rc=%s: %s'
                                 % (trainer, arg, val, p.returncode, p.stdout[-1200:]))
                self.assertIn('--' + arg, p.stdout)
                self.assertFalse(os.path.exists(os.path.join(work, 'out')),
                                 '%s %s=%s must exit before creating outputs' % (trainer, arg, val))
                self.assertFalse(os.path.exists(os.path.join(work, 'ckp')))


if __name__ == '__main__':
    loader = unittest.TestLoader()
    only = os.environ.get('CORR_ONLY')
    if only:
        suite = loader.loadTestsFromTestCase(getattr(sys.modules[__name__], only))
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
