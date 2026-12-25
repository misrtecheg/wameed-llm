"""Mixin implementation for review correction Item 10 (Item10CheckpointIntegrityTests)."""
import os
import json
import shutil
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
from tests.fixtures.review_corrections_support import (
    I10_RUNNER, I3_PRETRAIN, I3_SFT, I3_TOK_JSON,
    I3_VALID_SCALER, MODEL_DIR, PY, ROOT,
    i3_fresh, i3_meta, i3_model, i3_payload,
    sha, tiny_meta, tiny_model,
)

TMP_ROOT = None


class _Item10CheckpointIntegrityMixin:
    """C10: finite FP32/FP16 pair contract, publication validation, RNG/trace/AdamW guards."""

    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i10c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i10_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I10_RUNNER)
        cls.pre_data = os.path.join(cls.croot, 'pre5.jsonl')
        with open(cls.pre_data, 'w', encoding='utf-8') as f:
            for i in range(5):
                f.write(json.dumps({'text': 'جملة فحص سلامة نقطة الاستئناف رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft2.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال سلامة رقم %d؟' % (i + 1),
                                    'response': 'إجابة سلامة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.base_work = os.path.join(cls.croot, 'base')
        bdata = os.path.join(cls.croot, 'base2.jsonl')
        with open(bdata, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'text': 'جملة أساس سلامة رقم %d.' % (i + 1)},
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
        self.tmp = tempfile.mkdtemp(prefix='i10_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)
        self.w = os.path.join(self.tmp, 'out', 'pretrain_real_32.pth')
        self.r = os.path.join(self.tmp, 'ckp', 'pretrain_real_32_resume.pth')

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _meta(session='sessA', E=1, B=2, hidden=32, weight='pretrain_real',
              stage='pretrain', heads=4, kv=2, vocab=64):
        return tiny_meta(stage=stage, session_id=session, E=E, B=B, hidden=hidden,
                         vocab=vocab, layers=1, heads=heads, kv=kv, weight=weight)

    @staticmethod
    def _pair(seed, meta, epoch, step):
        model = tiny_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                           heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'],
                           vocab=meta['vocab_size'])
        opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
        seen = set()
        for g in opt.param_groups:
            for p in g['params']:
                if id(p) in seen:
                    continue
                seen.add(id(p))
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
    def _run_in(cls, cwd, args, trainer=None, stop_after=0, bad_save=False, dropout=False):
        os.makedirs(cwd, exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = cwd
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I10_ROOT'] = ROOT
        env['I10_TRAINER'] = trainer or I3_PRETRAIN
        env['I10_STOP_AFTER'] = str(stop_after)
        env['I10_BAD_SAVE'] = '1' if bad_save else '0'
        env['I10_DROPOUT'] = '1' if dropout else '0'
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=cwd, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    def _snap(self, *dirs):
        out = {}
        for d in dirs:
            for base, _sub, files in os.walk(d):
                for fn in sorted(files):
                    p = os.path.join(base, fn)
                    out[os.path.relpath(p, self.tmp)] = (os.path.getsize(p), sha(p),
                                                         open(p, 'rb').read())
        return out

    def _assert_bad_save_clean(self, out_dir, ckp_dir, weight='pretrain_real'):
        w = os.path.join(out_dir, '%s_32.pth' % weight)
        r = os.path.join(ckp_dir, '%s_32_resume.pth' % weight)
        self.assertFalse(os.path.exists(w), 'invalid pair must not become canonical weight')
        self.assertFalse(os.path.exists(r), 'invalid pair must not become canonical resume')
        self.assertFalse(os.path.exists(tu._ref_path(w)), 'invalid pair must not switch the reference')
        self.assertFalse(os.path.exists(tu._record_path(w)), 'invalid pair must not publish a record')
        for d in (out_dir, ckp_dir):
            if os.path.isdir(d):
                leftovers = [n for n in os.listdir(d) if '.gen.' in n]
                self.assertFalse(leftovers, 'invalid staged pair left behind: %s' % leftovers)

    def test_a_finite_overflow_and_pair_contract(self):
        # direct helper: valid pair passes, FP32 70000 exporting to FP16 infinity is refused
        meta = self._meta('sessA', E=1, B=2)
        wobj, rdata = self._pair(1, meta, 0, 2)
        wf = os.path.join(self.tmp, 'ok_w.pth')
        rf = os.path.join(self.tmp, 'ok_r.pth')
        torch.save(wobj, wf)
        torch.save(rdata, rf)
        self.assertTrue(tu._assert_pair_consistent(wf, rf))
        key = sorted(rdata['model'].keys())[0]
        self.assertEqual(rdata['model'][key].dtype, torch.float32)
        self.assertEqual(wobj[key].dtype, torch.float16)
        bad_r = dict(rdata)
        bad_r['model'] = dict(rdata['model'])
        bad_r['model'][key] = torch.full_like(rdata['model'][key], 70000.0)
        bad_w = dict(wobj)
        bad_w[key] = bad_r['model'][key].half()
        self.assertTrue(torch.isinf(bad_w[key]).any(), 'fixture must overflow FP16 to infinity')
        self.assertTrue(torch.isfinite(bad_r['model'][key]).all())
        bw = os.path.join(self.tmp, 'over_w.pth')
        br = os.path.join(self.tmp, 'over_r.pth')
        torch.save(bad_w, bw)
        torch.save(bad_r, br)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(bw, br)
        self.assertEqual(ctx.exception.code, 10)
        # expected dtypes, matching keys/shapes, finite values and exact conversion equality
        def _save_pair(weight_obj, data_obj, tag):
            wp = os.path.join(self.tmp, tag + '_w.pth')
            rp = os.path.join(self.tmp, tag + '_r.pth')
            torch.save(weight_obj, wp)
            torch.save(data_obj, rp)
            return wp, rp
        import copy as _copy
        w2 = dict(wobj)
        w2[key] = w2[key].float()
        wp, rp = _save_pair(w2, rdata, 'wdtype')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        r2 = _copy.deepcopy(rdata)
        r2['model'][key] = r2['model'][key].half()
        wp, rp = _save_pair(wobj, r2, 'rdtype')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        w3 = dict(wobj)
        del w3[key]
        wp, rp = _save_pair(w3, rdata, 'wkey')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        r3 = _copy.deepcopy(rdata)
        r3['model'][key] = r3['model'][key].reshape(-1)[:1]
        wp, rp = _save_pair(wobj, r3, 'rshape')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        w4 = dict(wobj)
        w4[key] = w4[key].clone()
        w4[key].view(-1)[0] = w4[key].view(-1)[0] + 1
        wp, rp = _save_pair(w4, rdata, 'wval')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        r5 = _copy.deepcopy(rdata)
        r5['model'][key] = torch.full_like(rdata['model'][key], float('nan'))
        wp, rp = _save_pair(wobj, r5, 'rnan')
        with self.assertRaises(tu.ResumeError) as ctx:
            tu._assert_pair_consistent(wp, rp)
        self.assertEqual(ctx.exception.code, 10)
        # publication with an overflowing raw pair is refused before the record exists
        pw = os.path.join(self.tmp, 'raw_w.pth')
        pr = os.path.join(self.tmp, 'raw_r.pth')
        torch.save(bad_w, pw)
        torch.save(bad_r, pr)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(pw, pr, meta, stage='pretrain', session_id='sessA',
                                    allow_legacy_uncommitted=True)
        self.assertEqual(ctx.exception.code, 10)
        self.assertFalse(os.path.exists(tu._record_path(pw)))
        # commit_generation refuses an invalid pair without touching committed A
        wa, ra = self._pair(1, meta, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                session_id='sessA', expected_gid=gid_a)
        before = self._snap(os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp'))
        wb, rb = self._pair(2, meta, 0, 2)
        rb['model'][key] = torch.full_like(rb['model'][key], 70000.0)
        wb[key] = rb['model'][key].half()
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, wb, rb)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(self._snap(os.path.join(self.tmp, 'out'),
                                    os.path.join(self.tmp, 'ckp')), before)
        self.assertEqual(tu.read_committed_state(self.w)['gid'], gid_a)
        self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain')[0])
        # production trainers refuse the same bad save before pointer or record publication
        for label, trainer, args_fn in (
                ('pretrain', I3_PRETRAIN,
                 lambda work: self._pre_args(work, self.pre_data)),
                ('sft', I3_SFT,
                 lambda work: self._sft_args(self.base_out, os.path.join(work, 'out'),
                                             os.path.join(work, 'ckp'), self.sft_data))):
            fresh = os.path.join(self.tmp, 'bad_' + label)
            os.makedirs(fresh)
            rc, out = self._run_in(fresh, args_fn(fresh), trainer=trainer, bad_save=True)
            self.assertEqual(rc, 10, '%s bad save must exit 10: %s' % (label, out[-1500:]))
            self._assert_bad_save_clean(os.path.join(fresh, 'out'),
                                        os.path.join(fresh, 'ckp'),
                                        'pretrain_real' if label == 'pretrain' else 'full_sft')
            weight = 'pretrain_real' if label == 'pretrain' else 'full_sft'
            # an overwrite run with a bad save also leaves prior certified A untouched
            valid = os.path.join(self.tmp, 'prior_' + label)
            os.makedirs(valid)
            rc, out = self._run_in(valid, args_fn(valid), trainer=trainer)
            self.assertEqual(rc, 0, '%s prior valid run failed: %s' % (label, out[-1500:]))
            stage = 'pretrain' if label == 'pretrain' else 'full_sft'
            vw = os.path.join(valid, 'out', '%s_32.pth' % weight)
            ok, reason, _ = tu.verify_final_output(vw, expected_stage=stage)
            self.assertTrue(ok, reason)
            snap = self._snap(os.path.join(valid, 'out'), os.path.join(valid, 'ckp'))
            rec_before = open(tu._record_path(vw), 'rb').read()
            args_bad_over = (self._pre_args(valid, self.pre_data, overwrite=1)
                             if label == 'pretrain'
                             else self._sft_args(self.base_out, os.path.join(valid, 'out'),
                                                 os.path.join(valid, 'ckp'), self.sft_data,
                                                 overwrite=1))
            rc, out = self._run_in(valid, args_bad_over, trainer=trainer, bad_save=True)
            self.assertEqual(rc, 10, '%s overwrite bad save must exit 10: %s' % (label, out[-1500:]))
            self.assertEqual(self._snap(os.path.join(valid, 'out'),
                                        os.path.join(valid, 'ckp')), snap)
            self.assertEqual(open(tu._record_path(vw), 'rb').read(), rec_before)
            ok, reason, _ = tu.verify_final_output(vw, expected_stage=stage)
            self.assertTrue(ok, reason)

    def test_b_publication_validation_conflicts_and_concurrent(self):
        meta = self._meta('sessA', E=1, B=2)
        wa, ra = self._pair(1, meta, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                session_id='sessA', expected_gid=gid_a)
        rec_p = tu._record_path(self.w)
        rec_bytes = open(rec_p, 'rb').read()
        ok, reason, _ = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        conf_meta = dict(meta)
        conf_meta['hidden_size'] = 64
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, conf_meta, stage='pretrain',
                                    session_id='sessA', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                    session_id='sessZ', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, meta, stage='full_sft',
                                    session_id='sessA', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        conf_plan = dict(meta)
        conf_plan['iters_per_epoch'] = 3
        conf_plan['total_steps'] = 3
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(self.w, self.r, conf_plan, stage='pretrain',
                                    session_id='sessA', expected_gid=gid_a)
        self.assertEqual(ctx.exception.code, 10)
        self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        ok, reason, rec_a = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        # direct candidate-record validation catches position conflicts
        wact, ract, _ref = tu.resolve_committed(self.w, self.r)
        ckp = torch.load(ract, map_location='cpu', weights_only=True)
        import copy as _copy
        bad_rec = _copy.deepcopy(rec_a)
        bad_rec['final_position']['step'] = 1
        ok_b, reason_b = tu._validate_record_binding(bad_rec, ckp, wact, ract, self.w)
        self.assertFalse(ok_b)
        self.assertIn('position', reason_b.lower())
        bad_rec = _copy.deepcopy(rec_a)
        bad_rec['final_position']['epoch'] = 1
        ok_b, _ = tu._validate_record_binding(bad_rec, ckp, wact, ract, self.w)
        self.assertFalse(ok_b)
        # lock-held publication times out and leaves the record untouched
        child = os.path.join(self.tmp, 'pub_locked.py')
        with open(child, 'w', encoding='utf-8') as f:
            f.write(r'''
import os, sys, json
sys.path.insert(0, %r)
import trainer.trainer_utils as tu
try:
    tu.publish_final_output(os.environ['W'], os.environ['R'], json.loads(os.environ['META']),
                            stage='pretrain', session_id='sessA', expected_gid=os.environ['GID'])
except tu.ResumeError as exc:
    print('RESUMEERR', exc.code, str(exc))
    sys.exit(exc.code)
print('OK')
''' % ROOT)
        locks = tu._acquire_dest_locks(self.w, self.r)
        try:
            env = dict(os.environ)
            env.update({'W': self.w, 'R': self.r, 'META': json.dumps(meta), 'GID': gid_a,
                        'WAMEED_LOCK_TIMEOUT': '0.3', 'PYTHONIOENCODING': 'utf-8'})
            p = subprocess.run([PY, '-B', child], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', timeout=300)
            self.assertEqual(p.returncode, 10, p.stdout[-1000:])
            self.assertEqual(open(rec_p, 'rb').read(), rec_bytes)
        finally:
            for lp in reversed(locks):
                tu._release_lock(lp)
        ok, reason, _ = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        # concurrent publication (A) versus replacement commit + publication (B)
        meta_b = self._meta('sessB', E=1, B=2)
        go = os.path.join(self.tmp, 'go.flag')
        race = os.path.join(self.tmp, 'race_b.py')
        with open(race, 'w', encoding='utf-8') as f:
            f.write(r'''
import os, sys, json, time
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(os.environ['META'])
torch.manual_seed(2)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
attempts = tu.expected_update_attempts(0, meta['iters_per_epoch'], meta['accumulation_steps'],
                                       meta['iters_per_epoch'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(float(attempts)),
                    'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, meta['iters_per_epoch'], meta)
print('READY', flush=True)
while not os.path.exists(os.environ['GO']):
    time.sleep(0.01)
gid, _ = tu.commit_generation(os.environ['W'], os.environ['R'], wobj, rdata,
                              allow_new_session=True, expected_prev_gid=os.environ['GIDA'],
                              expected_owner_session='sessA')
tu.publish_final_output(os.environ['W'], os.environ['R'], meta, stage='pretrain',
                        session_id='sessB', expected_gid=gid)
print(json.dumps({'gid': gid}), flush=True)
''' % ROOT)
        env = dict(os.environ)
        env.update({'W': self.w, 'R': self.r, 'META': json.dumps(meta_b), 'GO': go,
                    'GIDA': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        proc = subprocess.Popen([PY, '-B', race], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                errors='replace')
        try:
            ready = False
            for _ in range(200):
                line = proc.stdout.readline()
                if not line:
                    break
                if line.strip() == 'READY':
                    ready = True
                    break
            self.assertTrue(ready, 'race child did not become ready')
            with open(go, 'w') as f:
                f.write('go')
            a_code = 0
            try:
                tu.publish_final_output(self.w, self.r, meta, stage='pretrain',
                                        session_id='sessA', expected_gid=gid_a)
            except tu.ResumeError as exc:
                a_code = exc.code
            rest = proc.communicate(timeout=600)[0]
            self.assertEqual(proc.returncode, 0, rest[-1500:])
            gid_b = json.loads(rest.strip().splitlines()[-1])['gid']
            self.assertIn(a_code, (0, 10))
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertNotEqual(gid_b, gid_a)
        st = tu.read_committed_state(self.w)
        self.assertEqual((st['gid'], st['owner']), (gid_b, 'sessB'))
        ok, reason, rec_b = tu.verify_final_output(self.w, expected_stage='pretrain',
                                                   expected_session_id='sessB')
        self.assertTrue(ok, reason)
        self.assertEqual(rec_b['generation']['gid'], gid_b)

    def test_c_rng_trace_and_adamw_validation(self):
        meta = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        payload, model, _opt = i3_payload(meta, epoch=0, step=2)
        self.assertEqual(payload.get('format'), tu.RESUME_FORMAT)
        trace = payload.get('param_trace')
        self.assertEqual(trace.get('schema'), tu.PARAMTRACE_SCHEMA)
        state_ids = {int(k) for k in payload['optimizer']['state'].keys()}
        self.assertEqual(set(trace['stateful_ids']), state_ids)
        self.assertEqual(trace['stateless_ids'], [])
        fresh, fopt = i3_fresh(meta, seed=9)
        self.assertEqual(int(self._accept_i3(payload, meta, fresh, fopt)['step']), 2)
        # genuinely inactive parameter: recorded as stateless with a real optimizer id
        n_opt = len({id(p) for p in i3_model(meta, seed=1).parameters() if p.requires_grad})
        payload_i, mi, _oi = i3_payload(meta, epoch=0, step=2, stateless_ids=(n_opt - 1,))
        tr_i = payload_i['param_trace']
        self.assertEqual(tr_i['stateless_ids'], [n_opt - 1])
        inactive = [k for k, v in tr_i['entries'].items()
                    if v.get('kind') == 'parameter' and v.get('optimizer_id') == n_opt - 1]
        self.assertEqual(len(inactive), 1)
        self.assertFalse(tr_i['entries'][inactive[0]]['stateful'])
        fresh_i, fopt_i = i3_fresh(meta, seed=9)
        self._accept_i3(payload_i, meta, fresh_i, fopt_i)
        # lost state entry for a previously updated parameter is corruption
        import copy as _copy
        active = sorted(state_ids)[0]
        active_key = next(k for k, v in trace['entries'].items()
                          if v.get('optimizer_id') == active and v.get('stateful'))
        self.assertTrue(trace['entries'][active_key]['stateful'])
        lost = _copy.deepcopy(payload)
        del lost['optimizer']['state'][active]
        fresh_l, fopt_l = i3_fresh(meta, seed=9)
        with self.assertRaises(tu.ResumeError) as ctx_lost:
            tu.load_resume_strict(self._save_payload(lost), meta, model=fresh_l,
                                  optimizer=fopt_l, require_session=True)
        self.assertEqual(ctx_lost.exception.code, 5)
        self.assertIn('lost optimizer state', ctx_lost.exception.msg.lower())
        # missing / malformed RNG state rejected before any state applies
        bad_rng = []
        p = _copy.deepcopy(payload)
        del p['rng_state']
        bad_rng.append(('missing rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['torch_cpu'] = torch.zeros(3, dtype=torch.uint8)
        bad_rng.append(('short torch_cpu', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['torch_cpu'] = torch.zeros(5056, dtype=torch.float32)
        bad_rng.append(('wrong dtype torch_cpu', p))
        p = _copy.deepcopy(payload)
        del p['rng_state']['python']
        bad_rng.append(('missing python rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['python'] = (1, 'not-a-tuple', None)
        bad_rng.append(('malformed python rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['numpy'] = ['bad-alg', [], 0, 0, 0.0]
        bad_rng.append(('malformed numpy rng', p))
        p = _copy.deepcopy(payload)
        p['rng_state']['torch_cuda'] = 'not-a-list'
        bad_rng.append(('malformed cuda rng', p))
        for name, bad in bad_rng:
            fresh_r, fopt_r = i3_fresh(meta, seed=9)
            with self.assertRaises(tu.ResumeError) as ctx_r:
                tu.load_resume_strict(self._save_payload(bad), meta, model=fresh_r,
                                      optimizer=fopt_r, require_session=True)
            self.assertEqual(ctx_r.exception.code, 5, name)
            self.assertIn('rng', ctx_r.exception.msg.lower(), name)
        # missing / malformed parameter trace rejected
        p = _copy.deepcopy(payload)
        del p['param_trace']
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        self.assertIn('trace', ctx_t.exception.msg.lower())
        p = _copy.deepcopy(payload)
        p['param_trace']['schema'] = 'wrong.schema'
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        p = _copy.deepcopy(payload)
        del p['param_trace']['entries'][active_key]
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        p = _copy.deepcopy(payload)
        p['param_trace']['stateful_ids'] = []
        with self.assertRaises(tu.ResumeError) as ctx_t:
            tu.load_resume_strict(self._save_payload(p), meta, require_session=True)
        self.assertEqual(ctx_t.exception.code, 5)
        # invalid AdamW betas and configuration mismatches rejected; lr scheduling preserved
        for bad_betas in ([1.0, 0.999], [-0.1, 0.9], [0.9], [float('nan'), 0.9],
                          [0.9, float('inf')], ('x', 0.9), [0.9, 0.999, 1.0]):
            p = _copy.deepcopy(payload)
            p['optimizer']['param_groups'][0]['betas'] = bad_betas
            fresh_b, fopt_b = i3_fresh(meta, seed=9)
            with self.assertRaises(tu.ResumeError) as ctx_b:
                tu.load_resume_strict(self._save_payload(p), meta, model=fresh_b,
                                      optimizer=fopt_b, require_session=True)
            self.assertEqual(ctx_b.exception.code, 5)
            self.assertIn('betas', ctx_b.exception.msg.lower())
        bad_cfgs = []
        p = _copy.deepcopy(payload)
        del p['optimizer']['param_groups'][0]['betas']
        bad_cfgs.append(('missing betas', p, 'betas'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['eps'] = 0.0
        bad_cfgs.append(('eps zero', p, 'eps'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['eps'] = 1e-4
        bad_cfgs.append(('eps mismatch', p, 'eps'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['weight_decay'] = 0.3
        bad_cfgs.append(('weight_decay mismatch', p, 'weight_decay'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['weight_decay'] = -0.1
        bad_cfgs.append(('negative weight_decay', p, 'weight_decay'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['amsgrad'] = True
        bad_cfgs.append(('amsgrad mismatch', p, 'amsgrad'))
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['maximize'] = True
        bad_cfgs.append(('maximize mismatch', p, 'maximize'))
        for name, bad, needle in bad_cfgs:
            fresh_c, fopt_c = i3_fresh(meta, seed=9)
            with self.assertRaises(tu.ResumeError) as ctx_c:
                tu.load_resume_strict(self._save_payload(bad), meta, model=fresh_c,
                                      optimizer=fopt_c, require_session=True)
            self.assertEqual(ctx_c.exception.code, 5, name)
            self.assertIn(needle, ctx_c.exception.msg.lower(), name)
        # saved lr may differ (scheduler); skipped update with active scaler stays legitimate
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['lr'] = 0.000123
        fresh_s, fopt_s = i3_fresh(meta, seed=9)
        self._accept_i3(p, meta, fresh_s, fopt_s)
        p_skip, _mk, _ok = i3_payload(meta, epoch=0, step=2, attempts=0)
        p_skip['scaler'] = dict(I3_VALID_SCALER)
        fresh_k, fopt_k = i3_fresh(meta, seed=9)
        self._accept_i3(p_skip, meta, fresh_k, fopt_k)
        # refusal leaves live model/optimizer unchanged and performs zero updates
        fresh_z, fopt_z = i3_fresh(meta, seed=9)
        before = {k: v.detach().clone() for k, v in fresh_z.state_dict().items()}
        calls = [0]
        orig_step = fopt_z.step
        def counted(*a, **k):
            calls[0] += 1
            return orig_step(*a, **k)
        fopt_z.step = counted
        p = _copy.deepcopy(payload)
        p['optimizer']['param_groups'][0]['betas'] = [1.0, 0.999]
        path = self._save_payload(p)
        digest = sha(path)
        with self.assertRaises(tu.ResumeError) as ctx_z:
            tu.load_resume_strict(path, meta, model=fresh_z, optimizer=fopt_z,
                                  require_session=True)
        self.assertEqual(ctx_z.exception.code, 5)
        self.assertEqual(digest, sha(path))
        for k, v in fresh_z.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), 'refusal mutated %s' % k)
        self.assertEqual(fopt_z.state_dict()['state'], {})
        self.assertEqual(calls[0], 0)

    def _save_payload(self, payload):
        p = os.path.join(self.tmp, 'payload_%d.pth' % (len(os.listdir(self.tmp))))
        torch.save(payload, p)
        return p

    def _accept_i3(self, payload, meta, model, opt):
        return tu.load_resume_strict(self._save_payload(payload), meta, model=model,
                                     optimizer=opt, require_session=True)

    def test_d_mid_epoch_dropout_resume_restores_rng_fresh_process(self):
        full = os.path.join(self.tmp, 'drop_full')
        os.makedirs(full)
        rc, out = self._run_in(full, self._pre_args(full, self.pre_data), dropout=True)
        self.assertEqual(rc, 0, out[-1500:])
        inter = os.path.join(self.tmp, 'drop_inter')
        os.makedirs(inter)
        rc, out = self._run_in(inter, self._pre_args(inter, self.pre_data),
                               stop_after=1, dropout=True)
        self.assertEqual(rc, 0, 'mid-epoch stop failed: %s' % out[-1500:])
        iw = os.path.join(inter, 'out', 'pretrain_real_32.pth')
        ir = os.path.join(inter, 'ckp', 'pretrain_real_32_resume.pth')
        _iwa, iract, _iref = tu.resolve_committed(iw, ir)
        ickp = torch.load(iract, map_location='cpu', weights_only=True)
        self.assertEqual((int(ickp['epoch']), int(ickp['step'])), (0, 2))
        self.assertFalse(os.path.exists(tu._record_path(iw)))
        res = os.path.join(self.tmp, 'drop_resume')
        os.makedirs(res)
        shutil.copytree(os.path.join(inter, 'out'), os.path.join(res, 'out'))
        shutil.copytree(os.path.join(inter, 'ckp'), os.path.join(res, 'ckp'))
        rc, out = self._run_in(res, self._pre_args(res, self.pre_data, from_resume=1),
                               dropout=True)
        self.assertEqual(rc, 0, 'fresh-process dropout resume failed: %s' % out[-1500:])
        fw = os.path.join(full, 'out', 'pretrain_real_32.pth')
        fr = os.path.join(full, 'ckp', 'pretrain_real_32_resume.pth')
        rw = os.path.join(res, 'out', 'pretrain_real_32.pth')
        rr_p = os.path.join(res, 'ckp', 'pretrain_real_32_resume.pth')
        for w, r, stage in ((fw, fr, 'pretrain'), (rw, rr_p, 'pretrain')):
            ok, reason, _ = tu.verify_final_output(w, expected_stage=stage)
            self.assertTrue(ok, reason)
        wu, ru, _ = tu.resolve_committed(fw, fr)
        wr, rrp, _ = tu.resolve_committed(rw, rr_p)
        wobj_u = torch.load(wu, map_location='cpu', weights_only=True)
        wobj_r = torch.load(wr, map_location='cpu', weights_only=True)
        self.assertEqual(set(wobj_u), set(wobj_r))
        for k in wobj_u:
            self.assertTrue(torch.equal(wobj_u[k], wobj_r[k]), 'final weight differs on %s' % k)
        cu = torch.load(ru, map_location='cpu', weights_only=True)
        cr = torch.load(rrp, map_location='cpu', weights_only=True)
        self.assertEqual(set(cu['model']), set(cr['model']))
        for k in cu['model']:
            self.assertTrue(torch.equal(cu['model'][k], cr['model'][k]),
                            'full-precision resumed parameter differs on %s' % k)
        self.assertEqual((cu['epoch'], cu['step']), (cr['epoch'], cr['step']))
        self.assertTrue(torch.equal(cu['rng_state']['torch_cpu'],
                                    cr['rng_state']['torch_cpu']),
                        'resumed dropout RNG stream must match the uninterrupted run')
