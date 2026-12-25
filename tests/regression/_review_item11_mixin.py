"""Mixin implementation for review correction Item 11 (Item11WarmStartAndIntervalsTests)."""
import os
import json
import shutil
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.review_corrections_support import (
    I3_PRETRAIN, I3_SFT, I3_TOK_JSON, MODEL_DIR,
    PY, sha,
)

TMP_ROOT = None


class _Item11WarmStartMixin:
    """C11: protected pretrain warm start (explicit legacy opt-in + independent digest +
    finite strictly-compatible tensors) and positive training-arg validation in both trainers."""

    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i11c_', dir=TMP_ROOT)
        cls.data = os.path.join(cls.croot, 'pre.jsonl')
        with open(cls.data, 'w', encoding='utf-8') as f:
            for i in range(3):
                f.write(json.dumps({'text': 'جملة اختبار بداية دافئة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft1.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال رقم 1؟', 'response': 'إجابة رقم 1.'},
                               ensure_ascii=False) + '\n')
        vocab = tu.load_tokenizer_vocab_size(I3_TOK_JSON)
        cfg = WameedConfig(hidden_size=32, num_hidden_layers=1, use_moe=False, vocab_size=vocab)
        torch.manual_seed(11)
        model = WameedForCausalLM(cfg)
        cls.raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i11_', dir=TMP_ROOT)

    @staticmethod
    def _pre_args(work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0, 'overwrite': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @staticmethod
    def _sft_args(base_dir, save_dir, resume_dir, data_path, **over):
        d = {'save_dir': save_dir, 'base_dir': base_dir, 'resume_dir': resume_dir,
             'save_weight': 'full_sft', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 64, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 1e-5, 'warmup_ratio': 0.25, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 1, 'save_interval': 1, 'log_interval': 2,
             'num_workers': 0, 'from_weight': 'pretrain_real', 'from_resume': 0,
             'overwrite': 0, 'allow_legacy_base': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_state(self, work, name, state=None):
        d = os.path.join(work, 'out')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, '%s_32.pth' % name)
        torch.save(dict(self.raw_state) if state is None else state, p)
        return p, sha(p)

    def _run(self, cwd, args, script=None, timeout=120):
        os.makedirs(cwd, exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = cwd
        env['PYTHONIOENCODING'] = 'utf-8'
        p = subprocess.run([PY, '-B', script or I3_PRETRAIN] + args, cwd=cwd, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=timeout)
        return p.returncode, p.stdout

    def _assert_no_outputs(self, work, base_path, base_bytes):
        out = os.path.join(work, 'out')
        ckp = os.path.join(work, 'ckp')
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        self.assertFalse(os.path.exists(w), 'refused warm start must not write output weight')
        self.assertFalse(os.path.exists(r), 'refused warm start must not write resume')
        self.assertFalse(os.path.exists(tu._record_path(w)), 'refused warm start must not publish')
        self.assertFalse(os.path.exists(tu._ref_path(w)), 'refused warm start must not commit')
        for d in (out, ckp):
            if os.path.isdir(d):
                self.assertFalse([n for n in os.listdir(d) if '.gen.' in n])
        self.assertEqual(open(base_path, 'rb').read(), base_bytes,
                         'legacy base bytes must stay untouched')
        self.assertFalse(os.path.exists(tu._record_path(base_path)),
                         'no historical certificate may be issued for a legacy base')
        self.assertFalse(os.path.exists(tu._ref_path(base_path)),
                         'no committed generation may be created for a legacy base')

    def test_pretrain_legacy_warm_start_requires_opt_in_and_digest(self):
        work = os.path.join(self.tmp, 'w1')
        bp, digest = self._write_state(work, 'legacy_warm')
        bbytes = open(bp, 'rb').read()
        # no opt-in even with the correct digest
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 legacy_base_sha256=digest))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertIn('legacy', out.lower())
        self._assert_no_outputs(work, bp, bbytes)
        # opt-in without an independently supplied digest
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 allow_legacy_base=1))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertIn('legacy_base_sha256', out)
        self._assert_no_outputs(work, bp, bbytes)
        # wrong digest
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 allow_legacy_base=1,
                                                 legacy_base_sha256='0' * 64))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertIn('mismatch', out.lower())
        self._assert_no_outputs(work, bp, bbytes)
        # correct independent digest + opt-in succeeds read-only without issuing a certificate
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_warm',
                                                 allow_legacy_base=1,
                                                 legacy_base_sha256=digest))
        self.assertEqual(rc, 0, out[-2000:])
        self.assertIn('[LEGACY]', out)
        self.assertIn('READ-ONLY', out)
        self.assertIn(digest, out)
        self.assertEqual(open(bp, 'rb').read(), bbytes)
        self.assertFalse(os.path.exists(tu._record_path(bp)))
        self.assertFalse(os.path.exists(tu._ref_path(bp)))
        ok, reason, _ = tu.verify_final_output(
            os.path.join(work, 'out', 'pretrain_real_32.pth'), expected_stage='pretrain')
        self.assertTrue(ok, reason)

    def test_pretrain_legacy_warm_start_rejects_invalid_tensors_and_refs(self):
        # committed reference without a completion record is never overridable by legacy import
        work = os.path.join(self.tmp, 'wref')
        bp, digest = self._write_state(work, 'legacy_ref')
        with open(tu._ref_path(bp), 'w', encoding='utf-8') as f:
            f.write('{}')
        rc, out = self._run(work, self._pre_args(work, self.data, from_weight='legacy_ref',
                                                 allow_legacy_base=1, legacy_base_sha256=digest))
        self.assertEqual(rc, 8, out[-1500:])
        self.assertFalse(os.path.exists(os.path.join(work, 'out', 'pretrain_real_32.pth')))
        # non-finite tensor, missing key, extra key, shape mismatch: refused before any use
        cases = []
        st = {k: v.clone() for k, v in self.raw_state.items()}
        nk = sorted(st)[-1]
        st[nk] = st[nk].clone()
        st[nk].view(-1)[0] = float('nan')
        cases.append(('nan', st, 'non-finite'))
        st = {k: v.clone() for k, v in self.raw_state.items()}
        del st['model.norm.weight']
        cases.append(('missing', st, 'missing'))
        st = {k: v.clone() for k, v in self.raw_state.items()}
        st['extra.weight'] = torch.zeros(1)
        cases.append(('extra', st, 'extra'))
        st = {k: v.clone() for k, v in self.raw_state.items()}
        st['model.norm.weight'] = st['model.norm.weight'].reshape(-1)[:1].clone()
        cases.append(('shape', st, 'shape'))
        for tag, state, needle in cases:
            w = os.path.join(self.tmp, 'w_' + tag)
            bp2, d2 = self._write_state(w, 'legacy_warm', state)
            b2 = open(bp2, 'rb').read()
            rc, out = self._run(w, self._pre_args(w, self.data, from_weight='legacy_warm',
                                                  allow_legacy_base=1, legacy_base_sha256=d2))
            self.assertEqual(rc, 8, '%s: %s' % (tag, out[-1500:]))
            self.assertIn(needle, out.lower(), tag)
            self._assert_no_outputs(w, bp2, b2)

    def test_pretrain_resume_cannot_combine_with_warm_start(self):
        work = os.path.join(self.tmp, 'mix')
        rc, out = self._run(work, self._pre_args(work, self.data, from_resume=1,
                                                 from_weight='legacy_warm'))
        self.assertEqual(rc, 5, out[-1500:])
        self.assertIn('from_weight', out)
        self.assertFalse(os.path.exists(os.path.join(work, 'out')))

    def test_invalid_intervals_refused_bounded_both_trainers(self):
        combos = [(a, v) for a in ('save_interval', 'log_interval', 'batch_size',
                                   'accumulation_steps') for v in (0, -2)]
        for trainer in ('pretrain', 'sft'):
            for arg, val in combos:
                tag = '%s_%s_%s' % (trainer, arg, str(val).replace('-', 'n'))
                work = os.path.join(self.tmp, tag)
                if trainer == 'pretrain':
                    args = self._pre_args(work, self.data, **{arg: val})
                    script = I3_PRETRAIN
                else:
                    args = self._sft_args(os.path.join(self.tmp, 'nobase'),
                                          os.path.join(work, 'out'), os.path.join(work, 'ckp'),
                                          self.sft_data, from_weight='none', **{arg: val})
                    script = I3_SFT
                env = dict(os.environ)
                env['WAMEED_P1_SANDBOX'] = work
                env['PYTHONIOENCODING'] = 'utf-8'
                try:
                    p = subprocess.run([PY, '-B', script] + args, cwd=self.tmp, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', timeout=25)
                except subprocess.TimeoutExpired:
                    self.fail('%s %s=%s did not fail fast (possible non-advancing save loop)'
                              % (trainer, arg, val))
                self.assertEqual(p.returncode, 5, '%s %s=%s rc=%s: %s'
                                 % (trainer, arg, val, p.returncode, p.stdout[-1200:]))
                self.assertIn('--' + arg, p.stdout)
                self.assertFalse(os.path.exists(os.path.join(work, 'out')),
                                 '%s %s=%s must exit before creating outputs' % (trainer, arg, val))
                self.assertFalse(os.path.exists(os.path.join(work, 'ckp')))
