"""SFT base refusal, legacy import guard and output aliasing negative path tests."""
import json
import os
import shutil

import torch

from tests.fixtures.p1_support import (
    SFT, _meta, make_swapped_tokenizer_dir, run_trainer, sha, tu,
)


class _SftBaseRefusalMixin(object):
    def test_synthetic_base_rejected(self):
        d = os.path.join(self.root, 'syn')
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.basedir, os.path.join(d, 'ckp'), self.data, from_weight='pretrain'))
        self.assertEqual(rc, 2)
        self.assertIn('pretrain_384.pth', out)

    def test_official_base_without_record_rejected(self):
        bd = os.path.join(self.root, 'base_norec'); os.makedirs(bd)
        shutil.copy(self.base_path, os.path.join(bd, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=0))
        self.assertEqual(rc, 8)

    def test_legacy_missing_evidence_rejected(self):
        bd = os.path.join(self.root, 'leg_no_ev'); os.makedirs(bd)
        shutil.copy(self.base_path, os.path.join(bd, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1))
        self.assertEqual(rc, 8)
        self.assertIn('legacy_base_sha256', out)

    def test_legacy_wrong_evidence_rejected(self):
        bd = os.path.join(self.root, 'leg_bad_ev'); os.makedirs(bd)
        shutil.copy(self.base_path, os.path.join(bd, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1, legacy_base_sha256='deadbeef'))
        self.assertEqual(rc, 8)
        self.assertIn('mismatch', out.lower())

    def test_present_invalid_record_not_overridden_by_legacy(self):
        self.assertEqual(self.base_build_rc, 0)
        bd = os.path.join(self.root, 'badrec'); os.makedirs(bd)
        bp = os.path.join(bd, 'pretrain_real_384.pth')
        shutil.copy(self.base_path, bp)
        # forge a present-but-invalid completion record, then try to import as legacy
        rec = {'schema': 'wameed.final.v1', 'stage': 'pretrain', 'session_id': '', 'plan_complete': False, 'files': {}}
        with open(tu._record_path(bp), 'w', encoding='utf-8') as f:
            json.dump(rec, f)
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1, legacy_base_sha256=sha(bp)))
        self.assertEqual(rc, 8)
        self.assertIn('INVALID', out)

    def test_full_sft_record_cannot_be_base(self):
        self.assertEqual(self.base_build_rc, 0)
        # craft a base carrying a valid-format full_sft-stage record; it must not qualify
        bd = os.path.join(self.root, 'sftrec'); os.makedirs(bd)
        bp = os.path.join(bd, 'pretrain_real_384.pth')
        rp = tu.resolve_resume_path(bd, 'pretrain_real', 384, False)
        torch.save({'w': torch.ones(4, dtype=torch.float16)}, bp)
        # build a minimal certified pair via publish then flip stage to full_sft
        ckp = {'model': {'w': torch.ones(4)}, 'optimizer': {'state': {'0': {'step': torch.tensor(3)}}, 'param_groups': [{'lr': 1.0}]},
               'epoch': 0, 'step': 3, 'world_size': 1, 'scaler': None,
               'run_meta': _meta(epochs=1, iters_per_epoch=3, stage='full_sft', session_id='x1')}
        torch.save(ckp, rp)
        tu.publish_final_output(bp, rp, _meta(stage='full_sft', session_id='x1'), stage='full_sft', session_id='x1',
                                allow_legacy_uncommitted=True)
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real'))
        self.assertEqual(rc, 8)

    def test_base_output_aliasing_rejected(self):
        ad = os.path.join(self.root, 'alias'); os.makedirs(os.path.join(ad, 'ckp'))
        # base_dir == save_dir and save_weight == from_weight -> output would overwrite the base;
        # must refuse (code 7) even with --overwrite 1.
        shutil.copy(os.path.join(self.base_out, 'pretrain_real_384.pth'), os.path.join(ad, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, ad, self._args(ad, ad, os.path.join(ad, 'ckp'), self.data, from_weight='pretrain_real', save_weight='pretrain_real', overwrite=1))
        self.assertEqual(rc, 7)
        self.assertIn('base weight', out)

    def test_base_tokenizer_identity_mismatch_rejected(self):
        d = os.path.join(self.root, 'tokmis'); os.makedirs(os.path.join(d, 'out')); os.makedirs(os.path.join(d, 'ckp'))
        swapped, _t1, _t2 = make_swapped_tokenizer_dir(os.path.join(self.root, 'swapped_tok'))
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.base_out, os.path.join(d, 'ckp'), self.data, from_weight='pretrain_real', tokenizer_path=swapped))
        self.assertEqual(rc, 8)
        self.assertIn('tokenizer identity', out.lower())
