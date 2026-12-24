"""Resume state and position validation tests (P1 findings C)."""
import os
import tempfile

import torch

from tests.fixtures.p1_support import _meta, tu


class _ResumeStateMixin(object):
    # ---- C: resume state / position ----
    def test_resume_missing(self):
        try:
            tu.load_resume_strict(os.path.join(tempfile.gettempdir(), 'no_such_resume_xyz.pth'), _meta())
            self.fail('expected code 3')
        except tu.ResumeError as e:
            self.assertEqual(e.code, 3)

    def test_resume_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'bad.pth')
            with open(p, 'wb') as f:
                f.write(b'this is not a torch checkpoint at all')
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected ResumeError')
            except tu.ResumeError as e:
                self.assertIn(e.code, (4, 5))

    def test_resume_run_meta_list_rejected(self):
        # R1-C: run_meta must be a dict, not a list.
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp()
            ckp['run_meta'] = []
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_step_out_of_range(self):
        # The old fixture used step=5 with only 3 batches; retained now as a REJECTION case.
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(step=5)
            ckp['optimizer']['state']['0']['step'] = torch.tensor(5)
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)
                self.assertIn('out of range', e.msg)

    def test_resume_bool_counter_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(step=True)
            ckp['optimizer']['state']['0']['step'] = torch.tensor(1)
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_mid_accumulation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            m = _meta(accumulation_steps=2, iters_per_epoch=5)
            ckp = self._valid_ckp(run_meta=m, step=3)  # 3 not % 2 and not == 5
            ckp['optimizer']['state']['0']['step'] = torch.tensor(tu.expected_update_attempts(0, 5, 2, 3))
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, m)
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)
                self.assertIn('mid-accumulation', e.msg)

    def test_resume_optimizer_inconsistent_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(step=3)
            ckp['optimizer']['state']['0']['step'] = torch.tensor(99)  # done > attempts
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_missing_field(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp()
            del ckp['optimizer']
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_world_size_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(world_size=8)
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_no_run_meta(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp()
            del ckp['run_meta']
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_meta_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(run_meta=_meta(vocab_size=9999))
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_ok_terminal_flag(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            torch.save(self._valid_ckp(), p)
            got = tu.load_resume_strict(p, _meta())
            self.assertEqual(int(got['step']), 3)
            self.assertTrue(got.get('_terminal'), 'terminal position must be flagged')

    def test_resume_nonterminal_epoch_end(self):
        # epoch end inside a multi-epoch plan is valid and NOT terminal.
        m = _meta(epochs=2, iters_per_epoch=3)
        ckp = self._valid_ckp(run_meta=m, epoch=0, step=3)
        self.assertFalse(ckp.get('_terminal'))
        self.assertEqual(tu.expected_update_attempts(0, 3, 1, 3), 3)
        self.assertEqual(tu.expected_update_attempts(1, 3, 1, 3), 6)

    def test_save_resume_fp32_roundtrip(self):
        from model.model_wameed import WameedForCausalLM, WameedConfig
        cfg = WameedConfig(hidden_size=32, num_hidden_layers=1, use_moe=False, vocab_size=64,
                           num_attention_heads=8, num_key_value_heads=4)
        model = WameedForCausalLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # one real optimizer update so the saved position (step=1) is genuinely consistent
        for q in model.parameters():
            q.grad = torch.zeros_like(q)
        opt.step()
        with tempfile.TemporaryDirectory() as d:
            m = _meta(hidden_size=32, vocab_size=64, iters_per_epoch=3, epochs=1)
            p = tu.save_resume(cfg, 'tiny', model, opt, None, 0, 1, m, d)
            ckp = tu.load_resume_strict(p, m)
            self.assertEqual(ckp['model']['model.embed_tokens.weight'].dtype, torch.float32)
            fresh = WameedForCausalLM(cfg)
            fresh.load_state_dict(ckp['model'], strict=True)
