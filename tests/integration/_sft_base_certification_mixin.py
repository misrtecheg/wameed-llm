"""SFT base certification success paths against the real trainer entrypoint."""
import os
import shutil

from tests.fixtures.p1_support import SFT, run_trainer, sha, tu, wpath


class _SftBaseCertificationMixin(object):
    def test_legacy_base_import_readonly_and_final(self):
        bd = os.path.join(self.root, 'legacy'); os.makedirs(bd)
        bp = os.path.join(bd, 'pretrain_real_384.pth')
        shutil.copy(self.base_path, bp)
        evidence = sha(bp)
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1, legacy_base_sha256=evidence))
        self.assertEqual(rc, 0, out[-1500:])
        self.assertIn('LEGACY', out)
        self.assertEqual(evidence, sha(bp), 'legacy import must not modify the original base')
        self.assertFalse(os.path.exists(tu._record_path(bp)), 'no certificate issued for the legacy base')
        ok, reason, _ = tu.verify_final_output(wpath(bd, 'sft'))
        self.assertTrue(ok, reason)

    def test_official_completed_base_and_final(self):
        d = os.path.join(self.root, 'official'); os.makedirs(os.path.join(d, 'out')); os.makedirs(os.path.join(d, 'ckp'))
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.base_out, os.path.join(d, 'ckp'), self.data, from_weight='pretrain_real'))
        self.assertEqual(rc, 0, out[-1500:])
        ok, reason, rec = tu.verify_final_output(wpath(d, 'sft'), expected_stage='full_sft')
        self.assertTrue(ok, reason)
        self.assertIn('base_weight_sha256', rec['run_meta'])

    def test_explicit_scratch_start_is_distinguished(self):
        d = os.path.join(self.root, 'scratch'); os.makedirs(os.path.join(d, 'out')); os.makedirs(os.path.join(d, 'ckp'))
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.basedir, os.path.join(d, 'ckp'), self.data, from_weight='none'))
        self.assertEqual(rc, 0, out[-1500:])
        self.assertIn('from-scratch', out)
