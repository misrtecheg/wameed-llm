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
from model.model_wameed import WameedConfig, WameedForCausalLM

PY = sys.executable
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


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
