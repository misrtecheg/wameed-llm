"""Mixin implementation for review correction Item 9 (Item9DestBindingTests)."""
import os
import json
import shutil
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.review_corrections_support import (
    I3_PRETRAIN, I3_RUNNER, I3_SFT, I3_TOK_JSON,
    MODEL_DIR, PY, ROOT, ref_paths,
    sha,
)

TMP_ROOT = None


class _Item9DestBindingMixin:
    """C9: destination binding, mixed-generation rejection, ownership-gated pruning."""

    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i9c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i9_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        cls.pre_data = os.path.join(cls.croot, 'pre5.jsonl')
        with open(cls.pre_data, 'w', encoding='utf-8') as f:
            for i in range(5):
                f.write(json.dumps({'text': 'جملة اختبار ربط الوجهة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft2.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال ربط رقم %d؟' % (i + 1),
                                    'response': 'إجابة ربط رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.base_work = os.path.join(cls.croot, 'base')
        bdata = os.path.join(cls.croot, 'base2.jsonl')
        with open(bdata, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'text': 'جملة أساس قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        rc, out = cls._run_in(cls.base_work, cls._pre_args(
            cls.base_work, bdata, accumulation_steps=1, save_interval=2, epochs=1))
        if rc != 0:
            raise RuntimeError('failed to build certified base: rc=%s\n%s' % (rc, out[-2000:]))
        cls.base_out = os.path.join(cls.base_work, 'out')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i9_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _meta(session='sessA', E=1, B=500, hidden=32, weight='pretrain_real',
              heads=4, kv=2, vocab=64):
        return {'stage': 'pretrain', 'save_weight': weight, 'hidden_size': hidden,
                'num_hidden_layers': 1, 'use_moe': False, 'vocab_size': vocab,
                'num_attention_heads': heads, 'num_key_value_heads': kv, 'max_seq_len': 16,
                'epochs': E, 'batch_size': 1, 'accumulation_steps': 1,
                'learning_rate': 1e-3, 'seed': 42, 'save_interval': 1,
                'iters_per_epoch': B, 'total_steps': E * B, 'session_id': session}

    @staticmethod
    def _pair(seed, meta, epoch, step):
        torch.manual_seed(seed)
        cfg = WameedConfig(hidden_size=meta['hidden_size'],
                           num_hidden_layers=meta['num_hidden_layers'],
                           num_attention_heads=meta['num_attention_heads'],
                           num_key_value_heads=meta['num_key_value_heads'],
                           vocab_size=meta['vocab_size'], use_moe=bool(meta.get('use_moe')))
        model = WameedForCausalLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
        for p in model.parameters():
            opt.state[p] = {'step': torch.tensor(float(attempts)),
                            'exp_avg': torch.zeros_like(p),
                            'exp_avg_sq': torch.full_like(p, 0.25)}
        return tu.make_pair_payloads(model, opt, None, epoch, step, meta)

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

    @classmethod
    def _run_in(cls, cwd, args, stop_after=0, events=None, trainer=None):
        os.makedirs(cwd, exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = cwd
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I3_ROOT'] = ROOT
        env['I3_TRAINER'] = trainer or I3_PRETRAIN
        env['I3_STOP_AFTER'] = str(stop_after)
        if events:
            if os.path.exists(events):
                os.remove(events)
            env['I3_EVENT_LOG'] = events
        else:
            env.pop('I3_EVENT_LOG', None)
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=cwd, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    @staticmethod
    def _read_events(path):
        if not os.path.exists(path):
            return []
        out = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    def _snap(self, *dirs):
        out = {}
        for d in dirs:
            for base, _sub, files in os.walk(d):
                for fn in sorted(files):
                    p = os.path.join(base, fn)
                    out[os.path.relpath(p, self.tmp)] = (os.path.getsize(p), sha(p),
                                                         open(p, 'rb').read())
        return out

    def _assert_zero_updates(self, events):
        self.assertFalse([e for e in self._read_events(events) if e[0] == 'update'],
                         'refused command must perform zero optimizer updates')

    def test_a_shared_resume_resolver_and_commit_refused(self):
        root = self.tmp
        outA, outB, ckp = [os.path.join(root, x) for x in ('outA', 'outB', 'shared')]
        for d in (outA, outB, ckp):
            os.makedirs(d)
        wA = os.path.join(outA, 'pretrain_real_32.pth')
        wB = os.path.join(outB, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        metaA = self._meta('sessA', E=1, B=500)
        wa, ra = self._pair(1, metaA, 0, 250)
        gidA, _ref = tu.commit_generation(wA, r, wa, ra)
        before = self._snap(outA, outB, ckp)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(wB, r)
        self.assertEqual(ctx.exception.code, 10)
        metaB = self._meta('sessB', E=1, B=500)
        wb, rb = self._pair(2, metaB, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.commit_generation(wB, r, wb, rb, allow_new_session=True)
        self.assertEqual(ctx2.exception.code, 10)
        self.assertEqual(self._snap(outA, outB, ckp), before,
                         'cross-target refusal mutated target files')
        gw, gr, ref = tu.resolve_committed(wA, r)
        self.assertEqual(ref['gid'], gidA)
        ckpA = tu.load_resume_strict(gr, metaA, require_session=True)
        tu.validate_committed_loaded(ref, wA, r, gw, gr, ckpA)
        self.assertEqual(int(ckpA['step']), 250)

    def test_b_production_pretrain_shared_resume_refused_zero_updates(self):
        root = self.tmp
        outA, outB, ckp = [os.path.join(root, x) for x in ('outA', 'outB', 'shared')]
        for d in (outA, outB, ckp):
            os.makedirs(d)
        wA = os.path.join(outA, 'pretrain_real_32.pth')
        wB = os.path.join(outB, 'pretrain_real_32.pth')
        argsA = self._pre_args(root, self.pre_data, save_dir=outA, resume_dir=ckp)
        ev = os.path.join(root, 'a1.jsonl')
        rc, out = self._run_in(root, argsA, stop_after=1, events=ev)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertTrue(os.path.exists(tu._ref_path(wA)))
        before = self._snap(outA, outB, ckp)
        argsB = self._pre_args(root, self.pre_data, save_dir=outB, resume_dir=ckp,
                               from_resume=1)
        evB = os.path.join(root, 'b_resume.jsonl')
        rc, out = self._run_in(root, argsB, events=evB)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evB)
        self.assertEqual(self._snap(outA, outB, ckp), before,
                         'cross-target resume refusal mutated files')
        self.assertFalse(os.path.exists(wB))
        # rightful A resumes and saves to completion
        evA = os.path.join(root, 'a2.jsonl')
        argsA_resume = self._pre_args(root, self.pre_data, save_dir=outA, resume_dir=ckp,
                                      from_resume=1)
        rc, out = self._run_in(root, argsA_resume, events=evA)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertTrue([e for e in self._read_events(evA) if e[0] == 'update'])
        ok, reason, rec = tu.verify_final_output(wA, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['final_position'], {'epoch': 0, 'step': 5})
        # fresh B with explicit overwrite must not damage certified A sharing the resume path
        before2 = self._snap(outA, outB, ckp)
        argsBf = self._pre_args(root, self.pre_data, save_dir=outB, resume_dir=ckp,
                                from_resume=0, overwrite=1)
        evBf = os.path.join(root, 'b_over.jsonl')
        rc, out = self._run_in(root, argsBf, events=evBf)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evBf)
        self.assertEqual(self._snap(outA, outB, ckp), before2,
                         'cross-target overwrite refusal mutated certified A')
        ok2, reason2, _ = tu.verify_final_output(wA, expected_stage='pretrain')
        self.assertTrue(ok2, reason2)
        self.assertFalse(os.path.exists(wB))

    def test_c_inverse_layout_same_weight_different_resume_refused(self):
        root = os.path.join(self.tmp, 'inv')
        out, ckpA, ckpB = [os.path.join(root, x) for x in ('out', 'ckpA', 'ckpB')]
        for d in (out, ckpA, ckpB):
            os.makedirs(d)
        w = os.path.join(out, 'pretrain_real_32.pth')
        rA = os.path.join(ckpA, 'pretrain_real_32_resume.pth')
        rB = os.path.join(ckpB, 'pretrain_real_32_resume.pth')
        meta = self._meta('sessA', E=1, B=500)
        wa, ra = self._pair(1, meta, 0, 250)
        gidA, _ = tu.commit_generation(w, rA, wa, ra)
        before = self._snap(out, ckpA, ckpB)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(w, rB)
        self.assertEqual(ctx.exception.code, 10)
        wb, rb = self._pair(2, self._meta('sessB', E=1, B=500), 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.commit_generation(w, rB, wb, rb, allow_new_session=True)
        self.assertEqual(ctx2.exception.code, 10)
        self.assertEqual(self._snap(out, ckpA, ckpB), before)
        gw, gr, ref = tu.resolve_committed(w, rA)
        self.assertEqual(ref['gid'], gidA)
        ckp = tu.load_resume_strict(gr, meta, require_session=True)
        tu.validate_committed_loaded(ref, w, rA, gw, gr, ckp)
        self.assertEqual(int(ckp['step']), 250)

    def test_d_relocation_and_historical_legacy_explicit_path(self):
        # genuine whole-bundle relocation with the original still present
        root = os.path.join(self.tmp, 'rel')
        out, ckp = os.path.join(root, 'out'), os.path.join(root, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        meta = self._meta('sessA', E=1, B=500)
        wa, ra = self._pair(1, meta, 0, 250)
        gidA, _ = tu.commit_generation(w, r, wa, ra)
        moved = os.path.join(self.tmp, 'moved')
        shutil.copytree(out, os.path.join(moved, 'out'))
        shutil.copytree(ckp, os.path.join(moved, 'ckp'))
        wm = os.path.join(moved, 'out', 'pretrain_real_32.pth')
        rm = os.path.join(moved, 'ckp', 'pretrain_real_32_resume.pth')
        self.assertTrue(os.path.exists(w))
        gw, gr, ref = tu.resolve_committed(wm, rm)
        self.assertEqual(ref['gid'], gidA)
        self.assertTrue(os.path.normcase(os.path.abspath(gw)).startswith(
            os.path.normcase(os.path.abspath(moved))))
        ckp = tu.load_resume_strict(gr, meta, require_session=True)
        tu.validate_committed_loaded(ref, wm, rm, gw, gr, ckp)
        gw0, gr0, ref0 = tu.resolve_committed(w, r)
        tu.validate_committed_loaded(ref0, w, r, gw0, gr0,
                                     tu.load_resume_strict(gr0, meta, require_session=True))
        # historical raw canonical: strict default refuses, explicit legacy path works
        hist = os.path.join(self.tmp, 'hist')
        ho, hc = os.path.join(hist, 'out'), os.path.join(hist, 'ckp')
        os.makedirs(ho); os.makedirs(hc)
        hw = os.path.join(ho, 'pretrain_real_32.pth')
        hr = os.path.join(hc, 'pretrain_real_32_resume.pth')
        hmeta = self._meta('hist1', E=1, B=2)
        hwobj, hrdata = self._pair(3, hmeta, 0, 2)
        tu.atomic_torch_save(hwobj, hw)
        tu.atomic_torch_save(hrdata, hr)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.resolve_committed(hw, hr)
        self.assertEqual(ctx.exception.code, 10)
        with self.assertRaises(tu.ResumeError) as ctxp:
            tu.publish_final_output(hw, hr, hmeta, stage='pretrain', session_id='hist1')
        self.assertEqual(ctxp.exception.code, 10)
        lw, lr, lref = tu.resolve_committed(hw, hr, allow_legacy_uncommitted=True)
        self.assertIsNone(lref)
        self.assertEqual((os.path.abspath(lw), os.path.abspath(lr)),
                         (os.path.abspath(hw), os.path.abspath(hr)))
        hckp = tu.load_resume_strict(lr, hmeta, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(lref, hw, hr, lw, lr, hckp,
                                                     allow_legacy=True))
        tu.publish_final_output(hw, hr, hmeta, stage='pretrain', session_id='hist1',
                                allow_legacy_uncommitted=True)
        ok, reason, _ = tu.verify_final_output(hw, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        # historical v1 generation reference: strict default refuses, explicit legacy resolves
        h2 = os.path.join(self.tmp, 'hist_v1')
        h2o, h2c = os.path.join(h2, 'out'), os.path.join(h2, 'ckp')
        os.makedirs(h2o); os.makedirs(h2c)
        v1w = os.path.join(h2o, 'pretrain_real_32.pth')
        v1r = os.path.join(h2c, 'pretrain_real_32_resume.pth')
        gw1 = os.path.join(h2o, 'pretrain_real_32.gen.oldv1.pth')
        gr1 = os.path.join(h2c, 'pretrain_real_32_resume.gen.oldv1.pth')
        vmeta = self._meta('v1sess', E=1, B=2)
        vw, vr = self._pair(4, vmeta, 0, 2)
        tu.atomic_torch_save(vw, gw1)
        tu.atomic_torch_save(vr, gr1)
        tu.atomic_torch_save(vw, v1w)
        tu.atomic_torch_save(vr, v1r)
        with open(tu._ref_path(v1w), 'w', encoding='utf-8') as f:
            json.dump({'schema': tu.GENREF_LEGACY_SCHEMA, 'gid': 'oldv1',
                       'weight': {'relpath': 'pretrain_real_32.gen.oldv1.pth'},
                       'resume': {'relpath': os.path.join('..', 'ckp',
                                                          'pretrain_real_32_resume.gen.oldv1.pth')}},
                      f)
        with self.assertRaises(tu.ResumeError) as ctxv:
            tu.resolve_committed(v1w, v1r)
        self.assertEqual(ctxv.exception.code, 10)
        xw, xr, xref = tu.resolve_committed(v1w, v1r, allow_legacy_uncommitted=True)
        self.assertEqual((os.path.abspath(xw), os.path.abspath(xr)),
                         (os.path.abspath(gw1), os.path.abspath(gr1)))
        xckp = tu.load_resume_strict(xr, vmeta, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(xref, v1w, v1r, xw, xr, xckp,
                                                     allow_legacy=True))

    def test_e_mixed_generation_direct_250_500_rejected_before_apply(self):
        out, ckp = os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp')
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        meta = self._meta('sessM', E=1, B=500)
        w1, r1 = self._pair(1, meta, 0, 250)
        gid1, _ = tu.commit_generation(w, r, w1, r1)
        gw1, gr1, ref1 = ref_paths(w)
        w2, r2 = self._pair(2, meta, 0, 500)
        gid2, _ = tu.commit_generation(w, r, w2, r2)
        gw2, gr2, ref2 = ref_paths(w)
        self.assertNotEqual(gid1, gid2)
        self.assertTrue(os.path.exists(gw1) and os.path.exists(gr1))
        mixed = json.loads(json.dumps(ref2))
        mixed['resume'] = json.loads(json.dumps(ref1['resume']))
        tu.write_atomic_text(tu._ref_path(w), json.dumps(mixed, ensure_ascii=False, indent=2))
        # strict resolver rejects a reference whose resume member belongs to another gid
        with self.assertRaises(tu.ResumeError) as ctxm:
            tu.resolve_committed(w, r)
        self.assertEqual(ctxm.exception.code, 10)
        # same gid filename but swapped payload bytes (ref hash updated to match bytes):
        # resolve and load succeed on a 250-step payload mislabeled as generation 2, and the
        # payload binding rejects it before state is applied
        orig_gr2 = open(gr2, 'rb').read()
        orig_ref = open(tu._ref_path(w), 'rb').read()
        swapped = json.loads(json.dumps(ref2))
        swapped['resume']['sha256'] = sha(gr1)
        swapped['resume']['bytes'] = os.path.getsize(gr1)
        with open(gr2, 'wb') as f:
            f.write(open(gr1, 'rb').read())
        tu.write_atomic_text(tu._ref_path(w), json.dumps(swapped, ensure_ascii=False, indent=2))
        wact, ract, ref_m = tu.resolve_committed(w, r)
        self.assertEqual(ref_m['gid'], gid2)
        self.assertEqual(os.path.abspath(wact), os.path.abspath(gw2))
        self.assertEqual(os.path.abspath(ract), os.path.abspath(gr2))
        ckp = tu.load_resume_strict(ract, meta, require_session=True)
        self.assertEqual(int(ckp['step']), 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.validate_committed_loaded(ref_m, w, r, wact, ract, ckp)
        self.assertEqual(ctx.exception.code, 10)
        # restore genuine generation 2; tampered selected weight bytes are rejected on load
        with open(gr2, 'wb') as f:
            f.write(orig_gr2)
        with open(tu._ref_path(w), 'wb') as f:
            f.write(orig_ref)
        ckp2 = tu.load_resume_strict(gr2, meta, require_session=True)
        self.assertTrue(tu.validate_committed_loaded(ref2, w, r, gw2, gr2, ckp2))
        with open(gw2, 'ab') as f:
            f.write(b'TAMPER')
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.validate_committed_loaded(ref2, w, r, gw2, gr2, ckp2)
        self.assertEqual(ctx2.exception.code, 10)

    def test_f_mixed_generation_production_trainer_refused(self):
        work = os.path.join(self.tmp, 'mixedwork')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        args = self._pre_args(work, self.pre_data, epochs=2)
        rc, msg = self._run_in(work, args, stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gw1, gr1, ref1 = ref_paths(w)
        ref1_bytes = open(tu._ref_path(w), 'rb').read()
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=2,
                                                    from_resume=1), stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gw2, gr2, ref2 = ref_paths(w)
        ref2_bytes = open(tu._ref_path(w), 'rb').read()
        self.assertNotEqual(ref1['gid'], ref2['gid'])
        mixed = json.loads(json.dumps(ref2))
        mixed['resume'] = json.loads(json.dumps(ref1['resume']))
        tu.write_atomic_text(tu._ref_path(w), json.dumps(mixed, ensure_ascii=False, indent=2))
        before = self._snap(out, ckp)
        ev = os.path.join(work, 'mixed_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=2,
                                                    from_resume=1), events=ev)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev)
        self.assertEqual(self._snap(out, ckp), before,
                         'mixed-generation refusal mutated files')
        # restore the genuine ref: rightful session resumes and saves to completion
        with open(tu._ref_path(w), 'wb') as f:
            f.write(ref2_bytes)
        ev2 = os.path.join(work, 'rightful_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=2,
                                                    from_resume=1), events=ev2)
        self.assertEqual(rc, 0, msg[-1500:])
        self.assertTrue([e for e in self._read_events(ev2) if e[0] == 'update'])
        ok, reason, rec = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['final_position'], {'epoch': 1, 'step': 5})

    def test_g_selected_bytes_tamper_rejected_on_load(self):
        work = os.path.join(self.tmp, 'tamperwork')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        args = self._pre_args(work, self.pre_data, epochs=1)
        rc, msg = self._run_in(work, args, stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gw, gr, ref = ref_paths(w)
        orig_r = open(gr, 'rb').read()
        orig_w = open(gw, 'rb').read()
        payload = torch.load(gr, map_location='cpu', weights_only=True)
        first = sorted(payload['model'].keys())[0]
        payload['model'][first] = payload['model'][first] + 1.0
        torch.save(payload, gr)
        before = self._snap(out, ckp)
        ev = os.path.join(work, 'r_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev)
        self.assertEqual(self._snap(out, ckp), before)
        with open(gr, 'wb') as f:
            f.write(orig_r)
        with open(gw, 'ab') as f:
            f.write(b'TAMPER')
        before2 = self._snap(out, ckp)
        ev2 = os.path.join(work, 'w_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev2)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev2)
        self.assertEqual(self._snap(out, ckp), before2)
        with open(gw, 'wb') as f:
            f.write(orig_w)
        ev3 = os.path.join(work, 'ok_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev3)
        self.assertEqual(rc, 0, msg[-1500:])
        ok, reason, _ = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)

    def test_h_pointer_removed_stale_aliases_refused_and_recovery(self):
        work = os.path.join(self.tmp, 'ptrwork')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        w = os.path.join(out, 'pretrain_real_32.pth')
        r = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        args = self._pre_args(work, self.pre_data, epochs=1)
        rc, msg = self._run_in(work, args, stop_after=1)
        self.assertEqual(rc, 0, msg[-1500:])
        gwA, grA, refA = ref_paths(w)
        ckpA = torch.load(grA, map_location='cpu', weights_only=True)
        metaB = dict(ckpA['run_meta'])
        metaB['session_id'] = 'sessB'
        wb, rb = self._pair(9, metaB, 0, int(ckpA['step']))
        tu._COMMIT_HOOK['fail_after'] = 3
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(w, r, wb, rb, allow_new_session=True,
                                     expected_prev_gid=refA['gid'],
                                     expected_owner_session=refA['owner_session'])
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        refB_bytes = open(tu._ref_path(w), 'rb').read()
        self.assertEqual(open(w, 'rb').read(), open(gwA, 'rb').read(),
                         'canonical alias must still hold A after fail_after=3')
        os.remove(tu._ref_path(w))
        before = self._snap(out, ckp)
        ev = os.path.join(work, 'removed_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev)
        self.assertEqual(self._snap(out, ckp), before,
                         'pointer-missing refusal mutated stale aliases')
        # restore the genuine pointer: latest committed B recovers and saves
        with open(tu._ref_path(w), 'wb') as f:
            f.write(refB_bytes)
        ev2 = os.path.join(work, 'rec_ev.jsonl')
        rc, msg = self._run_in(work, self._pre_args(work, self.pre_data, epochs=1,
                                                    from_resume=1), events=ev2)
        self.assertEqual(rc, 0, msg[-1500:])
        ok, reason, rec = tu.verify_final_output(w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['session_id'], 'sessB')
        self.assertEqual(rec['final_position'], {'epoch': 0, 'step': 5})

    def test_i_prune_ownership_gating_preserves_unowned_and_certified(self):
        out, ckp = os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp')
        w = os.path.join(out, 'pretrain_real_384.pth')
        r = os.path.join(ckp, 'pretrain_real_384_resume.pth')
        meta = self._meta('sessP', E=2, B=500, weight='pretrain_real')
        sentinels = {
            os.path.join(out, 'pretrain_real_384.gen.sentinel.pth'): b'UNOWNED-OUT',
            os.path.join(ckp, 'pretrain_real_384_resume.gen.sentinel.pth'): b'UNOWNED-CKP',
            os.path.join(out, 'foreign.gen.sentinel.pth'): b'FOREIGN',
            os.path.join(out, 'pretrain_real_384.gen.owned_trap.pth'): b'TRAP',
        }
        for p, b in sentinels.items():
            with open(p, 'wb') as f:
                f.write(b)
        w1, r1 = self._pair(1, meta, 1, 500)
        gid1, _ = tu.commit_generation(w, r, w1, r1)
        tu.publish_final_output(w, r, meta, stage='pretrain', session_id='sessP')
        rec_bytes = open(tu._record_path(w), 'rb').read()
        pairs = {gid1: ref_paths(w)[:2]}
        gids = [gid1]
        for i, seed in enumerate((2, 3, 4), start=1):
            wi, ri = self._pair(seed, meta, 1, 500)
            gid, _ = tu.commit_generation(w, r, wi, ri)
            gids.append(gid)
            pairs[gid] = ref_paths(w)[:2]
        self.assertEqual(len(set(gids)), 4)
        # certified gid1 (record-referenced) and preceding gid3 survive; gid2 (owned,
        # neither current/preceding nor record-referenced) is pruned; sentinels survive
        for g in (gid1, gids[-2], gids[-1]):
            for p in pairs[g]:
                self.assertTrue(os.path.exists(p), 'required generation deleted: %s' % p)
        for p in pairs[gids[1]]:
            self.assertFalse(os.path.exists(p), 'stale owned generation not pruned: %s' % p)
        for p, b in sentinels.items():
            self.assertEqual(open(p, 'rb').read(), b)
        self.assertEqual(open(tu._record_path(w), 'rb').read(), rec_bytes)
        self.assertTrue(tu.verify_final_output(w, expected_stage='pretrain')[0])
        # ownership uncertain: a generation-shaped file not owned by keep_gid is retained
        w2 = os.path.join(out, 'pretrain_real_384_other.pth')
        r2 = os.path.join(ckp, 'pretrain_real_384_other_resume.pth')
        fake_out = os.path.join(out, 'pretrain_real_384_other.gen.deadbeef.pth')
        fake_ckp = os.path.join(ckp, 'pretrain_real_384_other_resume.gen.deadbeef.pth')
        with open(fake_out, 'wb') as f:
            f.write(b'X')
        with open(fake_ckp, 'wb') as f:
            f.write(b'Y')
        tu._prune_generations(w2, r2, keep_gid='notowned', owned_gids=['deadbeef'])
        self.assertTrue(os.path.exists(fake_out) and os.path.exists(fake_ckp),
                        'ownership-uncertain files must be retained')

    def test_j_sft_shared_resume_refused_zero_updates(self):
        root = self.tmp
        outA, outB, ckp = [os.path.join(root, x) for x in ('sftA', 'sftB', 'sft_shared')]
        for d in (outA, outB, ckp):
            os.makedirs(d)
        wA = os.path.join(outA, 'full_sft_32.pth')
        wB = os.path.join(outB, 'full_sft_32.pth')
        argsA = self._sft_args(self.base_out, outA, ckp, self.sft_data)
        rc, out = self._run_in(root, argsA, stop_after=1, trainer=I3_SFT)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertTrue(os.path.exists(tu._ref_path(wA)))
        before = self._snap(outA, outB, ckp)
        argsB = self._sft_args(self.base_out, outB, ckp, self.sft_data, from_resume=1)
        evB = os.path.join(root, 'sft_b.jsonl')
        rc, out = self._run_in(root, argsB, events=evB, trainer=I3_SFT)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evB)
        self.assertEqual(self._snap(outA, outB, ckp), before)
        evA = os.path.join(root, 'sft_a.jsonl')
        argsA_resume = self._sft_args(self.base_out, outA, ckp, self.sft_data, from_resume=1)
        rc, out = self._run_in(root, argsA_resume, events=evA, trainer=I3_SFT)
        self.assertEqual(rc, 0, out[-1500:])
        ok, reason, _ = tu.verify_final_output(wA, expected_stage='full_sft')
        self.assertTrue(ok, reason)
        before2 = self._snap(outA, outB, ckp)
        argsBf = self._sft_args(self.base_out, outB, ckp, self.sft_data,
                                from_resume=0, overwrite=1)
        evBf = os.path.join(root, 'sft_bf.jsonl')
        rc, out = self._run_in(root, argsBf, events=evBf, trainer=I3_SFT)
        self.assertEqual(rc, 10, out[-1500:])
        self._assert_zero_updates(evBf)
        self.assertEqual(self._snap(outA, outB, ckp), before2)
        self.assertTrue(tu.verify_final_output(wA, expected_stage='full_sft')[0])
        self.assertFalse(os.path.exists(wB))

    def test_k_sft_base_output_overlap_rejected(self):
        work = os.path.join(self.tmp, 'sftoverlap')
        out, ckp = os.path.join(work, 'out'), os.path.join(work, 'ckp')
        os.makedirs(out); os.makedirs(ckp)
        # output target weight aliases the certified base weight
        alias = os.path.join(work, 'alias')
        os.makedirs(alias)
        shutil.copy2(os.path.join(self.base_out, 'pretrain_real_32.pth'),
                     os.path.join(alias, 'pretrain_real_32.pth'))
        for p in os.listdir(self.base_out):
            src = os.path.join(self.base_out, p)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(alias, p))
        args = self._sft_args(alias, alias, ckp, self.sft_data,
                              from_weight='pretrain_real', save_weight='pretrain_real',
                              overwrite=1)
        ev = os.path.join(work, 'alias_ev.jsonl')
        rc, msg = self._run_in(work, args, events=ev, trainer=I3_SFT)
        self.assertEqual(rc, 7, msg[-1500:])
        self.assertIn('base weight', msg)
        self._assert_zero_updates(ev)
        # output resume path collides with the certified base's resume destination while
        # the output weight target differs: cross-target binding rejects before mutation
        base_ckp = os.path.join(self.base_work, 'ckp')
        before = {}
        for base_dir in (self.base_out, base_ckp):
            for fn in sorted(os.listdir(base_dir)):
                p = os.path.join(base_dir, fn)
                if os.path.isfile(p):
                    before[p] = (sha(p), open(p, 'rb').read())
        args2 = self._sft_args(self.base_out, out, base_ckp, self.sft_data,
                               from_weight='pretrain_real', save_weight='pretrain_real',
                               overwrite=1)
        ev2 = os.path.join(work, 'resume_overlap_ev.jsonl')
        rc, msg = self._run_in(work, args2, events=ev2, trainer=I3_SFT)
        self.assertEqual(rc, 10, msg[-1500:])
        self._assert_zero_updates(ev2)
        for p, (h, b) in before.items():
            self.assertEqual(sha(p), h)
            self.assertEqual(open(p, 'rb').read(), b)
        self.assertTrue(tu.verify_final_output(
            os.path.join(self.base_out, 'pretrain_real_32.pth'),
            expected_stage='pretrain')[0])
