"""P4.0 focused regressions: coherent generation references, verified-byte resume,
zero-update refusal and recovery after malformed references.

All fixtures are tiny real CPU tensors under a task-owned temporary directory inside the
checkout; real out/, checkpoints/ and runs/ are never touched and no network is used.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import trainer.trainer_utils as tu
from tests.fixtures.recovery_support import (
    PRETRAIN, PY, TOK_JSON, TOK_PATH, begin_module, end_module,
)
from tests.integration._recovery_helpers import (
    build_args, fresh_model_opt, make_fixture, snapshot_dir, write_pretrain_data,
)

TMP_ROOT = None
_SNAP = {}


def setUpModule():
    global TMP_ROOT, _SNAP
    TMP_ROOT, _SNAP = begin_module()


def tearDownModule():
    end_module(TMP_ROOT, _SNAP)


class ReferenceCoherenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='coh_', dir=TMP_ROOT)

    def _write_ref(self, w, ref):
        tu.write_atomic_text(tu._ref_path(w), json.dumps(ref, ensure_ascii=False, indent=2))

    def test_valid_reference_resolves_and_validates(self):
        w, r, meta, _m, _o, gid, ref = make_fixture(self.tmp)
        gw, gr, got = tu.resolve_committed(w, r)
        self.assertEqual(got['gid'], gid)
        self.assertTrue(tu._valid_genref_v2(ref))
        m2, o2 = fresh_model_opt()
        ckp = tu.load_resume_strict(gr, meta, model=m2, optimizer=o2, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(got, w, r, gw, gr, ckp))

    def test_changed_finite_payload_same_length_rejected_and_missing_digest_is_not_optional(self):
        w, r, meta, _m, _o, gid, ref = make_fixture(self.tmp)
        gw, gr, ref = tu.resolve_committed(w, r)
        before_bytes = open(gr, 'rb').read()
        original = torch.load(gr, map_location='cpu', weights_only=True)
        key = sorted(original['model'])[0]
        original['model'][key].reshape(-1)[0] += 1.0
        self.assertTrue(bool(torch.isfinite(original['model'][key]).all()))
        changed_tmp = gr + '.changed'
        tu.atomic_torch_save(original, changed_tmp)
        changed_bytes = open(changed_tmp, 'rb').read()
        # Zip checkpoints tolerate trailing zero padding; choose one common length for the
        # original and the altered payload so ONLY a finite model value differs in content
        # and the serialized length is identical.
        target_len = max(len(before_bytes), len(changed_bytes)) + 64
        payload_padded = before_bytes + b'\x00' * (target_len - len(before_bytes))
        changed_padded = changed_bytes + b'\x00' * (target_len - len(changed_bytes))
        with open(gr, 'wb') as f:
            f.write(payload_padded)
        with open(changed_tmp, 'wb') as f:
            f.write(changed_padded)
        ref['resume']['sha256'] = tu.hashlib.sha256(payload_padded).hexdigest()
        ref['resume']['bytes'] = target_len
        self._write_ref(w, ref)
        fm, fo = fresh_model_opt()
        ckp_before = tu.load_resume_strict(gr, meta, model=fm, optimizer=fo, require_session=True)
        os.replace(changed_tmp, gr)
        self.assertEqual(os.path.getsize(gr), len(payload_padded),
                         'probe must preserve serialized length')
        before_bytes = payload_padded
        # intact digest rejects the altered bytes
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(w, r)
        self.assertEqual(ctx.exception.code, 10)
        with self.assertRaises(tu.ResumeError) as ctxv:
            tu.validate_committed_loaded(ref, w, r, gw, gr, ckp_before)
        self.assertEqual(ctxv.exception.code, 10)
        # removing only resume.sha256 must make the modern record invalid, never optional
        bad = json.loads(json.dumps(ref))
        del bad['resume']['sha256']
        self._write_ref(w, bad)
        self.assertEqual(tu._load_ref_readonly(w)[0], 'invalid')
        for call in (lambda: tu.check_destination_targets(w, r),
                     lambda: tu.resolve_committed(w, r)):
            with self.assertRaises(tu.ResumeError) as c:
                call()
            self.assertEqual(c.exception.code, 10)
        # restore valid ref/bytes for symmetry with weight digest removal
        with open(gr, 'wb') as f:
            f.write(before_bytes)
        wp = gw
        wb = open(wp, 'rb').read()
        with open(wp, 'ab') as f:
            f.write(b'\x00')
        badw = json.loads(json.dumps(ref))
        del badw['weight']['sha256']
        self._write_ref(w, badw)
        self.assertEqual(tu._load_ref_readonly(w)[0], 'invalid')
        with self.assertRaises(tu.ResumeError) as cw:
            tu.resolve_committed(w, r)
        self.assertEqual(cw.exception.code, 10)
        with open(wp, 'wb') as f:
            f.write(wb)

    def test_malformed_v2_fields_are_invalid_before_any_mutation(self):
        w, r, meta, _m, _o, gid, ref = make_fixture(self.tmp)
        mutations = []

        def mut(name, fn):
            obj = json.loads(json.dumps(ref))
            fn(obj)
            mutations.append((name, obj))

        for key in ('weight', 'resume'):
            mut('missing_%s_sha' % key, lambda o, k=key: o[k].pop('sha256'))
            mut('empty_%s_sha' % key, lambda o, k=key: o[k].__setitem__('sha256', ''))
            mut('short_%s_sha' % key, lambda o, k=key: o[k].__setitem__('sha256', '0' * 63))
            mut('upper_%s_sha' % key, lambda o, k=key: o[k].__setitem__('sha256', 'A' * 64))
            mut('bool_%s_sha' % key, lambda o, k=key: o[k].__setitem__('sha256', True))
            mut('missing_%s_bytes' % key, lambda o, k=key: o[k].pop('bytes'))
            mut('bool_%s_bytes' % key, lambda o, k=key: o[k].__setitem__('bytes', True))
            mut('zero_%s_bytes' % key, lambda o, k=key: o[k].__setitem__('bytes', 0))
            mut('empty_%s_bytes' % key, lambda o, k=key: o[k].__setitem__('bytes', ''))
        mut('missing_owner', lambda o: o.pop('owner_session'))
        mut('null_owner', lambda o: o.__setitem__('owner_session', None))
        mut('empty_owner', lambda o: o.__setitem__('owner_session', ''))
        mut('spaces_owner', lambda o: o.__setitem__('owner_session', '   '))
        mut('list_owner', lambda o: o.__setitem__('owner_session', ['sessA']))
        mut('missing_position', lambda o: o.pop('position'))
        mut('null_position', lambda o: o.__setitem__('position', None))
        mut('bool_position', lambda o: o.__setitem__('position', {'epoch': False, 'step': 250}))
        mut('negative_position', lambda o: o.__setitem__('position', {'epoch': 0, 'step': -1}))
        mut('missing_position_step', lambda o: o.__setitem__('position', {'epoch': 0}))
        mut('empty_gid', lambda o: o.__setitem__('gid', ''))
        mut('traversal_gid', lambda o: o.__setitem__('gid', '../x'))
        mut('missing_target', lambda o: o.pop('target'))
        mut('missing_target_resume', lambda o: o['target'].pop('resume'))
        mut('absolute_target', lambda o: o['target'].__setitem__('weight', os.path.join(self.tmp, 'out', 'x.pth')))
        mut('owned_without_gid', lambda o: o.__setitem__('owned_gids', ['other']))
        mut('bad_replaced', lambda o: o.__setitem__('replaced_sessions', 'sessB'))
        for name, obj in mutations:
            self._write_ref(w, obj)
            before_attempt = snapshot_dir(self.tmp)
            self.assertEqual(tu._load_ref_readonly(w)[0], 'invalid', name)
            with self.assertRaises(tu.ResumeError) as c1:
                tu.check_destination_targets(w, r)
            self.assertEqual(c1.exception.code, 10, name)
            with self.assertRaises(tu.ResumeError) as c2:
                tu.resolve_committed(w, r)
            self.assertEqual(c2.exception.code, 10, name)
            with self.assertRaises(tu.ResumeError) as c3:
                tu.commit_generation(w, r, *tu.make_pair_payloads(
                    _m, _o, None, 0, 250, meta), allow_new_session=True)
            self.assertEqual(c3.exception.code, 10, name)
            self.assertEqual(snapshot_dir(self.tmp), before_attempt,
                             name + ' mutated files while malformed')
        self._write_ref(w, ref)
        self.assertTrue(tu._valid_genref_v2(ref))
        gw, gr, got = tu.resolve_committed(w, r)
        self.assertEqual(got['gid'], gid)

    def test_verified_bytes_are_used_for_deserialization(self):
        w, r, meta, _m, _o, _gid, _ref = make_fixture(self.tmp)
        gw, gr, ref = tu.resolve_committed(w, r)
        good_bytes = open(gr, 'rb').read()
        with open(gr, 'wb') as f:
            f.write(b'not a checkpoint anymore')
        m2, o2 = fresh_model_opt()
        # bytes were verified against the reference before this call; the path is not re-read
        ckp = tu.load_resume_strict(gr, meta, model=m2, optimizer=o2, require_session=True,
                                    payload_bytes=good_bytes)
        self.assertEqual(int(ckp['step']), 250)

    def test_incomplete_replacement_keeps_previous_generation_loadable(self):
        w, r, meta, _m, _o, gid_a, ref_a = make_fixture(self.tmp)
        gw, gr, ref = tu.resolve_committed(w, r)
        prev_w = open(gw, 'rb').read()
        prev_r = open(gr, 'rb').read()
        wobj, rdata = tu.make_pair_payloads(_m, _o, None, 0, 251, meta)
        tu._COMMIT_HOOK['fail_after'] = 2
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(w, r, wobj, rdata, expected_prev_gid=gid_a,
                                     expected_owner_session='sessA')
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        gw2, gr2, ref2 = tu.resolve_committed(w, r)
        self.assertEqual(ref2['gid'], gid_a)
        self.assertEqual(open(gw2, 'rb').read(), prev_w)
        self.assertEqual(open(gr2, 'rb').read(), prev_r)
        m2, o2 = fresh_model_opt()
        ckp = tu.load_resume_strict(gr2, meta, model=m2, optimizer=o2, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(ref2, w, r, gw2, gr2, ckp))
        # after restoring valid state, session A resumes and saves again
        for st in _o.state.values():
            if isinstance(st, dict) and 'step' in st:
                st['step'] = torch.tensor(260)
        wobj3, rdata3 = tu.make_pair_payloads(_m, _o, None, 0, 260, meta)
        gid_b, _ = tu.commit_generation(w, r, wobj3, rdata3, expected_prev_gid=gid_a,
                                        expected_owner_session='sessA')
        self.assertNotEqual(gid_a, gid_b)
        gw3, gr3, ref3 = tu.resolve_committed(w, r)
        fm3, fo3 = fresh_model_opt()
        ckp3 = tu.load_resume_strict(gr3, meta, model=fm3, optimizer=fo3, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(ref3, w, r, gw3, gr3, ckp3))

RUNNER_LOGGED = r'''
import os, sys, runpy
sys.path.insert(0, os.environ['P4_ROOT'])
import trainer.trainer_utils as tu
_orig = tu.commit_generation
_n = [0]
def wrapped(*a, **k):
    r = _orig(*a, **k)
    _n[0] += 1
    if int(os.environ.get('P4_STOP_AFTER', '0') or '0') and _n[0] >= int(os.environ['P4_STOP_AFTER']):
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return r
tu.commit_generation = wrapped
runpy.run_path(os.environ['P4_TRAINER'], run_name='__main__')
'''

RUNNER_COUNT_STEPS = r'''
import os, sys, runpy
import torch
sys.path.insert(0, os.environ['P4_ROOT'])
_count = [0]
_orig = torch.optim.AdamW.step
def step(self, *a, **k):
    _count[0] += 1
    return _orig(self, *a, **k)
torch.optim.AdamW.step = step
_code = 0
try:
    runpy.run_path(os.environ['P4_TRAINER'], run_name='__main__')
except SystemExit as exc:
    _code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
finally:
    with open(os.environ['P4_STEP_LOG'], 'w', encoding='utf-8') as fh:
        fh.write(str(_count[0]))
raise SystemExit(_code)
'''

class RefusalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='refuse_', dir=TMP_ROOT)
        self.data = os.path.join(self.tmp, 'pre.jsonl')
        write_pretrain_data(self.data, 4)
        self.out = os.path.join(self.tmp, 'out')
        self.ckp = os.path.join(self.tmp, 'ckp')
        os.makedirs(self.out)
        os.makedirs(self.ckp)

    def _env(self):
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = self.tmp
        env['PYTHONIOENCODING'] = 'utf-8'
        env['P4_ROOT'] = ROOT
        env['P4_TRAINER'] = PRETRAIN
        return env

    def _run(self, runner, args, stop_after=0):
        rp = os.path.join(self.tmp, '_runner_%d.py' % (len(os.listdir(self.tmp))))
        with open(rp, 'w', encoding='utf-8') as f:
            f.write(runner)
        env = self._env()
        env['P4_STOP_AFTER'] = str(stop_after)
        env['P4_STEP_LOG'] = os.path.join(self.tmp, 'steps.log')
        p = subprocess.run([PY, '-B', rp] + args, cwd=self.tmp, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=600)
        steps = None
        sp = env['P4_STEP_LOG']
        if os.path.exists(sp):
            steps = int(open(sp, encoding='utf-8').read())
            os.remove(sp)
        return p.returncode, p.stdout, steps

    def test_malformed_v2_ref_refuses_zero_updates_then_restored_resume_saves(self):
        args_fresh = build_args(self.out, self.ckp, self.data)
        rc, out, _ = self._run(RUNNER_LOGGED, args_fresh, stop_after=1)
        self.assertEqual(rc, 0, out[-1200:])
        w = os.path.join(self.out, 't_384.pth')
        r = os.path.join(self.ckp, 't_384_resume.pth')
        self.assertTrue(os.path.exists(w) and os.path.exists(r))
        self.assertFalse(os.path.exists(tu._record_path(w)),
                         'interrupted save must not publish a completion record')
        ref_path = tu._ref_path(w)
        original_ref = open(ref_path, 'rb').read()
        ref = json.loads(original_ref.decode('utf-8'))
        del ref['resume']['sha256']
        tu.write_atomic_text(ref_path, json.dumps(ref, ensure_ascii=False, indent=2))
        before = (snapshot_dir(self.out), snapshot_dir(self.ckp))
        args_resume = build_args(self.out, self.ckp, self.data, from_resume=1)
        rc2, out2, steps2 = self._run(RUNNER_COUNT_STEPS, args_resume)
        self.assertEqual(rc2, 10, out2[-1500:])
        self.assertEqual(steps2, 0, 'malformed reference must not apply any optimizer update')
        self.assertFalse(os.path.exists(tu._record_path(w)))
        after = (snapshot_dir(self.out), snapshot_dir(self.ckp))
        self.assertEqual(after, before, 'refused resume must not change previous files')
        # restore the valid reference; resume A and save again to completion
        with open(ref_path, 'wb') as f:
            f.write(original_ref)
        rc3, out3, steps3 = self._run(RUNNER_COUNT_STEPS, args_resume)
        self.assertEqual(rc3, 0, out3[-1500:])
        self.assertGreater(steps3, 0)
        ok, reason, _ = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)

if __name__ == '__main__':
    unittest.main(verbosity=2)
