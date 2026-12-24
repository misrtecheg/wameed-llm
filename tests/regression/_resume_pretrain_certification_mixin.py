"""Pretrain completion certification and deterministic resume parity tests."""
import os

import torch

from tests.fixtures.p1_support import (
    PRE_DEFAULTS, PRETRAIN, build_args, rpath, run_pretrain_logged, run_trainer,
    tu, wpath, write_pretrain_data,
)


class _ResumePretrainCertificationMixin(object):
    def test_fresh_run_produces_final_output(self):
        self.assertEqual(self.setup_rc, 0, self.setup_out[-1500:])
        self.assertTrue(os.path.exists(wpath(self.done, 't')))
        self.assertTrue(os.path.exists(rpath(self.done, 't')))
        ok, reason, _ = tu.verify_final_output(wpath(self.done, 't'), expected_stage='pretrain')
        self.assertTrue(ok, reason)

    def test_save_schedule_coalesce_4_8_10(self):
        # B=10, A=4, save_interval=3: pending saves coalesce to batches 4, 8, 10
        d = os.path.join(self.root, 'sched'); os.makedirs(d, exist_ok=True)
        data = os.path.join(d, 'data10.jsonl'); write_pretrain_data(data, 10)
        rc, out, positions = run_pretrain_logged(d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), data, PRE_DEFAULTS, epochs=1, batch_size=1, accumulation_steps=4, save_interval=3))
        self.assertEqual(rc, 0, out[-1500:])
        self.assertEqual([s for (_e, s) in positions], [4, 8, 10], 'saves must coalesce at 4, 8, 10')

    def test_genuine_intermediate_resume_matches_uninterrupted(self):
        # produce a genuine intermediate checkpoint (hard exit after the first save), then resume
        # in a fresh process and compare final tensors against an uninterrupted deterministic run.
        cfg = dict(epochs=2, batch_size=1, accumulation_steps=1, save_interval=2)
        a = os.path.join(self.root, 'intr'); os.makedirs(a, exist_ok=True)
        b = os.path.join(self.root, 'full'); os.makedirs(b, exist_ok=True)
        data = os.path.join(self.root, 'data4.jsonl'); write_pretrain_data(data, 4)
        rc, out, pos = run_pretrain_logged(a, build_args(os.path.join(a, 'out'), None, os.path.join(a, 'ckp'), data, PRE_DEFAULTS, **cfg), stop_after=1)
        self.assertEqual(rc, 0, out[-800:])
        self.assertEqual(pos[:1], [(0, 2)], 'must stop right after a genuine nonterminal commit (0,2)')
        self.assertFalse(os.path.exists(tu._record_path(wpath(a, 't'))), 'interrupted run must not publish')
        # reference uninterrupted run
        rc2, out2 = run_trainer(PRETRAIN, b, build_args(os.path.join(b, 'out'), None, os.path.join(b, 'ckp'), data, PRE_DEFAULTS, **cfg))
        self.assertEqual(rc2, 0, out2[-800:])
        # resume the interrupted run to completion
        rc3, out3 = run_trainer(PRETRAIN, a, build_args(os.path.join(a, 'out'), None, os.path.join(a, 'ckp'), data, PRE_DEFAULTS, from_resume=1, **cfg))
        self.assertEqual(rc3, 0, out3[-1200:])
        ok, reason, _ = tu.verify_final_output(wpath(a, 't'), expected_stage='pretrain')
        self.assertTrue(ok, reason)
        rw = torch.load(tu.resolve_committed(wpath(a, 't'), rpath(a, 't'))[0], map_location='cpu', weights_only=True)
        fw = torch.load(tu.resolve_committed(wpath(b, 't'), rpath(b, 't'))[0], map_location='cpu', weights_only=True)
        self.assertEqual(set(rw), set(fw))
        for k in rw:
            self.assertTrue(torch.equal(rw[k], fw[k]), 'resumed final tensor %s must equal the uninterrupted run' % k)

    def test_accumulation_safe_boundary(self):
        d = os.path.join(self.root, 'accum'); os.makedirs(d, exist_ok=True)
        acc_data = os.path.join(d, 'data8.jsonl'); write_pretrain_data(acc_data, 8)
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), acc_data, PRE_DEFAULTS, accumulation_steps=4, save_interval=2, batch_size=1))
        self.assertEqual(rc, 0, out[-1500:])
        _wa, ra, _ref = tu.resolve_committed(wpath(d, 't'), rpath(d, 't'))
        ckp = torch.load(ra, map_location='cpu', weights_only=True)
        self.assertEqual(ckp['step'] % 4, 0, 'saved step must sit on an accumulation boundary')
