"""Completion record publication, verification and rejection tests (P1 findings A)."""
import json
import os
import shutil
import tempfile

import torch

from tests.fixtures.p1_support import _meta, rpath, tu, wpath


class _ResumeCertificationMixin(object):
    # ---- A: completion records ----
    def test_publish_verify_and_content_change(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                    allow_legacy_uncommitted=True)
            ok, reason, rec = tu.verify_final_output(w)
            self.assertTrue(ok, reason)
            self.assertIn('wameed.final.v1', rec['schema'])
            self.assertEqual(set(rec['files']), {'weight', 'resume'})
            torch.save({'w': torch.zeros(9, dtype=torch.float16)}, w)
            ok2, reason2, _ = tu.verify_final_output(w)
            self.assertFalse(ok2)
            self.assertIn('changed', reason2)

    def test_publish_requires_session_id(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            try:
                tu.publish_final_output(w, r, _meta(), stage='pretrain')
                self.fail('expected code 6')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 6)

    def test_publish_terminal_position_required(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(step=1), r)  # nonterminal (E=1,B=3)
            try:
                tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                        allow_legacy_uncommitted=True)
                self.fail('expected code 10')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 10)

    def test_intermediate_weight_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth')
            torch.save({'w': torch.ones(4)}, w)
            rr = tu.inspect_completion_record(w)
            self.assertEqual(rr.state, 'absent')
            self.assertFalse(rr.ok)
            self.assertIn('no completion record', rr.reason)

    def test_record_wrong_stage_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            sft_meta = _meta(stage='full_sft')
            torch.save(self._valid_ckp(run_meta=sft_meta), r)
            tu.publish_final_output(w, r, sft_meta, stage='full_sft', session_id='s1',
                                    allow_legacy_uncommitted=True)
            # a full_sft record cannot qualify as a pretrain base
            rr = tu.inspect_completion_record(w, expected_stage='pretrain')
            self.assertFalse(rr.ok)
            self.assertEqual(rr.state, 'invalid')

    def test_record_missing_resume_entry_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                    allow_legacy_uncommitted=True)
            rec = json.loads(open(tu._record_path(w), encoding='utf-8').read())
            del rec['files']['resume']
            with open(tu._record_path(w), 'w', encoding='utf-8') as f:
                json.dump(rec, f)
            ok, reason, _ = tu.verify_final_output(w)
            self.assertFalse(ok)
            self.assertIn('BOTH', reason)

    def test_relocated_bundle_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            inner = os.path.join(d, 'src'); os.makedirs(os.path.join(inner, 'out'))
            os.makedirs(os.path.join(inner, 'ckp'))
            w = wpath(inner, 't'); r = rpath(inner, 't')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                    allow_legacy_uncommitted=True)
            # relocate the whole bundle preserving relative layout, then verify at the new home
            moved = os.path.join(d, 'dst')
            shutil.copytree(inner, moved)
            ok, reason, _ = tu.verify_final_output(wpath(moved, 't'))
            self.assertTrue(ok, reason)

    def test_mixed_generation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            wa = os.path.join(d, 'a.pth'); ra = os.path.join(d, 'ar.pth')
            wb = os.path.join(d, 'b.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, wa)
            torch.save({'w': torch.full((4,), 7.0, dtype=torch.float16)}, wb)
            torch.save(self._valid_ckp(), ra)
            try:
                tu._assert_pair_consistent(wb, ra)  # weight from gen B, resume from gen A
                self.fail('expected code 10')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 10)

    def test_save_interruption_before_publish_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            tu.atomic_torch_save({'w': torch.ones(4)}, w)
            tu.atomic_torch_save(self._valid_ckp(), r)
            self.assertFalse(os.path.exists(tu._record_path(w)))
            ok, reason, _ = tu.verify_final_output(w)
            self.assertFalse(ok)
