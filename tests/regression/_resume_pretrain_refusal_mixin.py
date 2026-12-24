"""Pretrain resume refusal and no-rewrite negative path tests."""
import os

import torch

from tests.fixtures.p1_support import (
    PRE_DEFAULTS, PRETRAIN, _sync_ref_resume_meta, build_args, rpath, run_trainer,
    sha, tu, wpath,
)


class _ResumePretrainRefusalMixin(object):
    def test_resume_missing_refused(self):
        d = os.path.join(self.root, 'missing')
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1, save_weight='nom'))
        self.assertEqual(rc, 3)
        self.assertIn('not found', out)
        self.assertFalse(os.path.exists(wpath(d, 'nom')))

    def test_resume_corrupt_refused(self):
        d = self._copy_done()
        _wa, ra, _ref = tu.resolve_committed(wpath(d, 't'), rpath(d, 't'))
        with open(ra, 'wb') as f:
            f.write(b'garbage bytes not a checkpoint')
        _sync_ref_resume_meta(wpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 4)
        self.assertIn('corrupt', out.lower())

    def test_resume_config_mismatch_refused(self):
        d = self._copy_done()
        before = sha(wpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1, batch_size=3))
        self.assertEqual(rc, 5)
        self.assertIn('mismatch', out.lower())
        self.assertEqual(before, sha(wpath(d, 't')))

    def test_resume_invalid_counters_refused(self):
        # corrupt the committed resume's step to an out-of-range value -> controlled code 5
        d = self._copy_done()
        _wa, ra, _ref = tu.resolve_committed(wpath(d, 't'), rpath(d, 't'))
        ckp = torch.load(ra, map_location='cpu', weights_only=True)
        ckp['step'] = 99  # out of range for B=3 -> bounds reject (code 5) before anything applies
        torch.save(ckp, ra)
        _sync_ref_resume_meta(wpath(d, 't'))
        wbefore = sha(wpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 5)
        self.assertIn('out of range', out.lower())
        self.assertEqual(wbefore, sha(wpath(d, 't')), 'a rejected resume must not rewrite the weight')

    def test_fresh_overwrite_of_completed_refused(self):
        d = self._copy_done()
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS))
        self.assertEqual(rc, 7)
        self.assertIn('overwrite', out.lower())

    def test_resume_plan_end_no_rewrite(self):
        d = self._copy_done()
        wbefore = sha(wpath(d, 't')); rbefore = sha(rpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 0)
        self.assertEqual(wbefore, sha(wpath(d, 't')), 'weight must not be rewritten at plan end')
        self.assertEqual(rbefore, sha(rpath(d, 't')), 'resume must not be rewritten at plan end')

    def test_terminal_position_without_record_reports_incomplete(self):
        # terminal checkpoint but the completion record is removed -> exit 10, never silently certifies
        d = self._copy_done()
        self.assertTrue(os.path.exists(tu._record_path(wpath(d, 't'))))
        os.remove(tu._record_path(wpath(d, 't')))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 10)
        self.assertIn('incomplete', out.lower())
