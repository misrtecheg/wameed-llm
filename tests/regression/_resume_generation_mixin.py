"""Generation commit and recoverable atomic save tests (P1 findings E)."""
import os
import tempfile

import torch

from tests.fixtures.p1_support import sha, tu


class _ResumeGenerationMixin(object):
    # ---- E: generation commit / recoverable saves ----
    def _pair(self, n):
        return {'w': torch.full((4,), float(n), dtype=torch.float16)}

    def _resume_model(self, n):
        return {'w': torch.full((4,), float(n), dtype=torch.float32)}

    def test_commit_then_interrupt_after_first_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            tu.commit_generation(w, r, self._pair(1), self._valid_ckp(model=self._resume_model(1), step=3))
            good_w, good_r, _ = tu.resolve_committed(w, r)
            before = sha(good_w)
            tu._COMMIT_HOOK['fail_after'] = 1
            try:
                tu.commit_generation(w, r, self._pair(2), self._valid_ckp(model=self._resume_model(2), step=3))
                self.fail('expected injected failure')
            except RuntimeError:
                pass
            finally:
                tu._COMMIT_HOOK['fail_after'] = None
            # the previous committed pair must still resolve intact
            w2, r2, ref2 = tu.resolve_committed(w, r)
            self.assertEqual(sha(w2), before)
            self.assertEqual((w2, r2), (good_w, good_r))
            self.assertTrue(tu._assert_pair_consistent(w2, r2))

    def test_commit_then_interrupt_before_reference_switch(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            tu.commit_generation(w, r, self._pair(1), self._valid_ckp(model=self._resume_model(1), step=3))
            w0, r0, _ = tu.resolve_committed(w, r)
            before = sha(w0)
            tu._COMMIT_HOOK['fail_after'] = 2
            try:
                tu.commit_generation(w, r, self._pair(2), self._valid_ckp(model=self._resume_model(2), step=3))
            except RuntimeError:
                pass
            finally:
                tu._COMMIT_HOOK['fail_after'] = None
            w2, r2, _ = tu.resolve_committed(w, r)
            self.assertEqual(sha(w2), before, 'reference must not have switched to the partial generation')

    def test_atomic_save_no_tmp_left(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.pth')
            tu.atomic_torch_save({'a': torch.ones(2)}, p)
            self.assertTrue(os.path.exists(p))
            self.assertFalse(os.path.exists(p + '.tmp'))

    def test_resolve_path_names(self):
        self.assertEqual(tu.resolve_weight_path('out', 'pretrain_real', 384, False), os.path.join('out', 'pretrain_real_384.pth'))
        self.assertEqual(tu.resolve_resume_path('ckp', 't', 384, True), os.path.join('ckp', 't_384_moe_resume.pth'))

    def test_sandbox_guard(self):
        old = os.environ.get('WAMEED_P1_SANDBOX')
        with tempfile.TemporaryDirectory() as d:
            os.environ['WAMEED_P1_SANDBOX'] = d
            self.assertTrue(tu.assert_within_sandbox(os.path.join(d, 'out', 'a.pth')))
            try:
                tu.assert_within_sandbox(os.path.join(tempfile.gettempdir(), 'escaped_outside.pth'))
                self.fail('expected escape refusal')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 9)
        if old is None:
            os.environ.pop('WAMEED_P1_SANDBOX', None)
        else:
            os.environ['WAMEED_P1_SANDBOX'] = old
