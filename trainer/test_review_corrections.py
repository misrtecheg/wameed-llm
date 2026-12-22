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
        wobj, rdata = build_pair(8, meta2, step=1)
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
        wobj, rdata = build_pair(9, meta_mid, step=1)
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
               freeze_first=False, opt=None, model=None):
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
    seen = set()
    for g in opt.param_groups:
        for p in g['params']:
            if id(p) in seen:
                continue
            seen.add(id(p))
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
        # a parameter with no optimizer state entry (inactive / never updated) is legitimate
        import copy as _copy
        payload2 = _copy.deepcopy(payload)
        state = payload2['optimizer']['state']
        first = sorted(state.keys(), key=lambda x: int(x))[0]
        del state[first]
        self._accept(payload2, meta, model=fresh, optimizer=fopt, require_session=True)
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
        try:
            for name, ck in mutations:
                torch.save(ck, ra)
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


if __name__ == '__main__':
    loader = unittest.TestLoader()
    only = os.environ.get('CORR_ONLY')
    if only:
        suite = loader.loadTestsFromTestCase(getattr(sys.modules[__name__], only))
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
