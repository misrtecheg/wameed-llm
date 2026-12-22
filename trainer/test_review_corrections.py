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


if __name__ == '__main__':
    loader = unittest.TestLoader()
    only = os.environ.get('CORR_ONLY')
    if only:
        suite = loader.loadTestsFromTestCase(getattr(sys.modules[__name__], only))
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
