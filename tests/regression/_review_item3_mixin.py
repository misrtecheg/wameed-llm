"""Mixin implementation for review correction Item 3 (Item3ResumeStateTests)."""
import os
import json
import shutil
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
from tests.fixtures.review_corrections_support import (
    I3_PRETRAIN, I3_RUNNER, I3_SFT, I3_TOK_JSON,
    I3_VALID_SCALER, MODEL_DIR, PY, ROOT,
    i3_fresh, i3_meta, i3_model, i3_payload,
    real_tok, rt_meta, rt_pair, sha,
)

TMP_ROOT = None


class _Item3ResumeStateMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i3_', dir=TMP_ROOT)
        self._n = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _save(self, payload):
        self._n += 1
        p = os.path.join(self.tmp, 'r%d.pth' % self._n)
        torch.save(payload, p)
        return p

    def _reject(self, payload, meta, **kw):
        p = self._save(payload)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.load_resume_strict(p, meta, **kw)
        self.assertEqual(ctx.exception.code, 5)
        return ctx.exception

    def _accept(self, payload, meta, **kw):
        p = self._save(payload)
        return tu.load_resume_strict(p, meta, **kw)

    # ---- detailed model/optimizer validation ----
    def test_valid_tied_and_inactive_parameters_accepted(self):
        meta = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        payload, model, _opt = i3_payload(meta, epoch=0, step=2)
        self.assertGreater(len(model.state_dict()), len(list(model.parameters())),
                           'fixture must genuinely tie embedding/lm_head weights')
        fresh, fopt = i3_fresh(meta, seed=9)
        got = self._accept(payload, meta, model=fresh, optimizer=fopt, require_session=True)
        self.assertEqual(int(got['step']), 2)
        # a genuinely inactive parameter (requires_grad True, present in optimizer groups,
        # but never received a gradient at save time) has no state entry and is legitimate
        import copy as _copy
        meta_i = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        n_opt = len({id(p) for p in i3_model(meta_i, seed=1).parameters()
                     if p.requires_grad})
        payload_i, _mi, _oi = i3_payload(meta_i, epoch=0, step=2,
                                         stateless_ids=(n_opt - 1,))
        self.assertNotIn(n_opt - 1, {int(k) for k in
                                     payload_i['optimizer']['state'].keys()})
        fresh_i, fopt_i = i3_fresh(meta_i, seed=9)
        self._accept(payload_i, meta_i, model=fresh_i, optimizer=fopt_i,
                     require_session=True)
        # a LOST state entry for a previously updated parameter is corruption, not inactivity
        payload_active, _ma, _oa = i3_payload(meta_i, epoch=0, step=2)
        active_keys = sorted(payload_active['optimizer']['state'].keys(),
                             key=lambda x: int(x))
        payload_lost = _copy.deepcopy(payload_active)
        del payload_lost['optimizer']['state'][active_keys[0]]
        fresh_l, fopt_l = i3_fresh(meta_i, seed=9)
        with self.assertRaises(tu.ResumeError) as ctx_lost:
            tu.load_resume_strict(self._save(payload_lost), meta_i, model=fresh_l,
                                  optimizer=fopt_l, require_session=True)
        self.assertEqual(ctx_lost.exception.code, 5)
        self.assertIn('lost optimizer state', ctx_lost.exception.msg.lower())
        # a frozen parameter excluded from the optimizer is also legitimate
        meta_f = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        payload_f, _mf, _of = i3_payload(meta_f, epoch=0, step=2, freeze_first=True)
        fresh_f, fopt_f = i3_fresh(meta_f, seed=9, freeze_first=True)
        self._accept(payload_f, meta_f, model=fresh_f, optimizer=fopt_f, require_session=True)

    def test_missing_or_malformed_session_rejected(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        import copy as _copy
        ck = _copy.deepcopy(payload)
        del ck['run_meta']['session_id']
        self._reject(ck, meta, require_session=True)
        self._reject(ck, meta)  # expect_meta carries a session id as well
        meta_no_sid = i3_meta()
        meta_no_sid.pop('session_id')
        ck2 = _copy.deepcopy(payload)
        del ck2['run_meta']['session_id']
        self._accept(ck2, meta_no_sid)  # explicit helper callers without session requirement stay compatible
        self._reject(ck2, meta_no_sid, require_session=True)
        for bad in ('', '   ', 123, None):
            ck3 = _copy.deepcopy(payload)
            ck3['run_meta']['session_id'] = bad
            self._reject(ck3, meta, require_session=True)

    def test_model_mapping_shape_and_finiteness_validation(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        import copy as _copy
        keys = list(payload['model'].keys())
        ck = _copy.deepcopy(payload)
        del ck['model'][keys[0]]
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['model']['unexpected.weight'] = torch.zeros(2)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['model'][keys[0]] = torch.zeros(1)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        bad = ck['model'][keys[0]].clone()
        bad.view(-1)[0] = float('nan')
        ck['model'][keys[0]] = bad
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)

    def test_optimizer_moments_shapes_and_counters(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        import copy as _copy
        skey = sorted(payload['optimizer']['state'].keys(), key=lambda x: int(x))[0]
        for moment in ('exp_avg', 'exp_avg_sq', 'step'):
            ck = _copy.deepcopy(payload)
            del ck['optimizer']['state'][skey][moment]
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg'].view(-1)[0] = float('inf')
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg_sq'].view(-1)[0] = -1.0
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['max_exp_avg_sq'] = torch.full_like(
            ck['optimizer']['state'][skey]['exp_avg_sq'], -0.5)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg'] = torch.zeros(1)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][skey]['exp_avg'] = [0.0]
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # parameter mapping and unknown ids
        ck = _copy.deepcopy(payload)
        params = ck['optimizer']['param_groups'][0]['params']
        ck['optimizer']['param_groups'][0]['params'] = list(reversed(params))
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][999999] = dict(payload['optimizer']['state'][skey])
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # inconsistent / malformed counters
        keys = sorted(payload['optimizer']['state'].keys(), key=lambda x: int(x))
        self.assertGreaterEqual(len(keys), 2)
        ck = _copy.deepcopy(payload)
        ck['optimizer']['state'][keys[1]]['step'] = torch.tensor(1.0)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        for bad_step in (torch.tensor(1.5), torch.tensor(-1.0), torch.tensor(True), 'two'):
            ck = _copy.deepcopy(payload)
            ck['optimizer']['state'][keys[0]]['step'] = bad_step
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # done > attempts
        ck = _copy.deepcopy(payload)
        for k in keys:
            ck['optimizer']['state'][k]['step'] = torch.tensor(3.0)
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)

    def test_skipped_updates_and_scaler_validation(self):
        meta = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        # position step=2 implies attempts=1; force done=0 to model a skipped update
        payload, _m, _o = i3_payload(meta, epoch=0, step=2, attempts=0)
        fresh, fopt = i3_fresh(meta, seed=9)
        self._reject(payload, meta, model=fresh, optimizer=fopt, require_session=True)
        self._reject(payload, meta, model=fresh, optimizer=fopt, require_session=True,
                     require_scaler=True)
        ok_no_scaler = dict(payload)
        ok_no_scaler['scaler'] = {}
        self._reject(ok_no_scaler, meta, model=fresh, optimizer=fopt, require_session=True)
        ok_scaler = dict(payload)
        ok_scaler['scaler'] = dict(I3_VALID_SCALER)
        self._accept(ok_scaler, meta, model=fresh, optimizer=fopt, require_session=True)
        self._accept(ok_scaler, meta, model=fresh, optimizer=fopt, require_session=True,
                     require_scaler=True)
        # a valid scaler never excuses more updates than attempts
        ck_over = dict(ok_scaler)
        ck_over['optimizer'] = {
            'state': {k: dict(v, step=torch.tensor(2.0)) for k, v in payload['optimizer']['state'].items()},
            'param_groups': payload['optimizer']['param_groups']}
        self._reject(ck_over, meta, model=fresh, optimizer=fopt, require_session=True)
        # malformed scalers are always refused, even at a consistent counter
        base_ok, _m2, _o2 = i3_payload(meta, epoch=0, step=2, attempts=1)
        bad_scalers = ['not-a-dict', [], {'scale': 65536.0},
                       dict(I3_VALID_SCALER, scale=0.0), dict(I3_VALID_SCALER, scale=float('nan')),
                       dict(I3_VALID_SCALER, growth_factor=1.0),
                       dict(I3_VALID_SCALER, backoff_factor=1.0),
                       dict(I3_VALID_SCALER, growth_interval=0),
                       dict(I3_VALID_SCALER, _growth_tracker=-1)]
        for bs in bad_scalers:
            ck = dict(base_ok)
            ck['scaler'] = bs
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)

    def test_metadata_identity_mismatches_and_boundaries(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        import copy as _copy
        alters = {
            'warmup_ratio': 0.5, 'grad_clip': 2.0, 'learning_rate': 2e-3, 'seed': 43,
            'epochs': 2, 'iters_per_epoch': 3, 'accumulation_steps': 2, 'batch_size': 2,
            'save_interval': 2, 'data_sha256': 'e' * 64, 'data_lines': 6,
            'base_weight_sha256': 'f' * 64, 'from_weight': 'other',
            'allow_legacy_base': True, 'tokenizer_identity_sha256': '9' * 64,
            'tokenizer_json_sha256': '8' * 64, 'dtype': 'float16', 'max_seq_len': 32,
            'stage': 'full_sft',
        }
        for key, val in alters.items():
            exp = dict(meta)
            exp[key] = val
            self._reject(payload, exp, model=fresh, optimizer=fopt, require_session=True)
        # missing newly recorded fields in the saved fingerprint must be refused
        for key in ('warmup_ratio', 'grad_clip', 'data_lines', 'base_weight_sha256'):
            ck = _copy.deepcopy(payload)
            del ck['run_meta'][key]
            self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # world size contract
        ck = _copy.deepcopy(payload)
        ck['world_size'] = 2
        self._reject(ck, meta, model=fresh, optimizer=fopt, require_session=True)
        # accumulation boundaries: mid-group refused, short final group accepted
        meta_a = i3_meta(accumulation_steps=2, iters_per_epoch=5, total_steps=5)
        p_mid, _m3, _o3 = i3_payload(meta_a, epoch=0, step=3)
        self._reject(p_mid, meta_a, model=fresh, optimizer=fopt, require_session=True)
        p_final, _m4, _o4 = i3_payload(meta_a, epoch=0, step=5)
        got = self._accept(p_final, meta_a, model=fresh, optimizer=fopt, require_session=True)
        self.assertTrue(got.get('_terminal'))
        self.assertEqual(tu.expected_update_attempts(0, 5, 2, 5), 3)

    def test_refusal_leaves_state_and_file_unchanged(self):
        meta = i3_meta()
        payload, _m, _o = i3_payload(meta)
        fresh, fopt = i3_fresh(meta, seed=9)
        before = {k: v.detach().clone() for k, v in fresh.state_dict().items()}
        calls = [0]
        orig_step = fopt.step
        def counted(*a, **k):
            calls[0] += 1
            return orig_step(*a, **k)
        fopt.step = counted
        p = os.path.join(self.tmp, 'valid_unchanged.pth')
        torch.save(payload, p)
        digest = sha(p)
        exp = dict(meta)
        exp['warmup_ratio'] = 0.5
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.load_resume_strict(p, exp, model=fresh, optimizer=fopt, require_session=True)
        self.assertEqual(ctx.exception.code, 5)
        self.assertEqual(digest, sha(p))
        for k, v in fresh.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), 'refusal mutated model parameter %s' % k)
        self.assertEqual(fopt.state_dict()['state'], {})
        self.assertEqual(calls[0], 0, 'refusal must perform zero optimizer updates')

    # ---- real trainer integration ----
    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i3c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i3_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        cls.data = os.path.join(cls.croot, 'pretrain5.jsonl')
        with open(cls.data, 'w', encoding='utf-8') as f:
            for i in range(5):
                f.write(json.dumps({'text': 'جملة تدريب تجريبية قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.inter = os.path.join(cls.croot, 'interrupted')
        cls.phase1_events = os.path.join(cls.croot, 'phase1_events.jsonl')
        rc, out = cls._run(cls.inter, cls._pre_args(cls.inter, cls.data),
                           stop_after=1, events=cls.phase1_events)
        if rc != 0:
            raise RuntimeError('failed to build genuine intermediate checkpoint: rc=%s\n%s' % (rc, out[-2000:]))
        cls.phase1 = cls._read_events(cls.phase1_events)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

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

    @classmethod
    def _run(cls, work, args, stop_after=0, events=None, trainer=None):
        os.makedirs(os.path.join(work, 'out'), exist_ok=True)
        os.makedirs(os.path.join(work, 'ckp'), exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = work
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
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=work, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    @classmethod
    def _pre_args(cls, work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @classmethod
    def _copy_fixture(cls, name):
        d = tempfile.mkdtemp(prefix=name + '_', dir=cls.croot)
        for sub in ('out', 'ckp'):
            shutil.copytree(os.path.join(cls.inter, sub), os.path.join(d, sub))
        return d

    @staticmethod
    def _sha_dir(root):
        out = {}
        for base, dirs, files in os.walk(root):
            for fn in sorted(files):
                p = os.path.join(base, fn)
                out[os.path.relpath(p, root)] = sha(p)
        return out

    def test_uninterrupted_matches_fresh_process_resume_with_randomness(self):
        full = os.path.join(self.tmp, 'full')
        ev_full = os.path.join(self.tmp, 'full_events.jsonl')
        rc, out = self._run(full, self._pre_args(full, self.data), events=ev_full)
        self.assertEqual(rc, 0, out[-1500:])
        full_events = self._read_events(ev_full)
        # resume a fresh copy of the genuine intermediate checkpoint in a fresh process
        res = self._copy_fixture('resume')
        ev_res = os.path.join(self.tmp, 'resume_events.jsonl')
        rc2, out2 = self._run(res, self._pre_args(res, self.data, from_resume=1), events=ev_res)
        self.assertEqual(rc2, 0, out2[-1500:])
        res_events = self._read_events(ev_res)
        combined = list(self.phase1) + list(res_events)
        self.assertEqual(combined, full_events,
                         'sample order, learning rates and applied updates must match the uninterrupted run')
        samples = [e for e in full_events if e[0] == 'sample']
        lrs = [e for e in full_events if e[0] == 'lr']
        updates = [e for e in full_events if e[0] == 'update']
        self.assertEqual(len(samples), 5, 'all five samples in deterministic shuffled order')
        self.assertEqual(len(lrs), 5)
        self.assertEqual([e[1] for e in lrs], [1, 2, 3, 4, 5])
        self.assertEqual(len(updates), 3, 'updates at steps 2, 4 and the short final group 5')
        self.assertTrue(all(e[2] for e in updates), 'every attempted update must apply')
        self.assertLess(lrs[0][2], lrs[1][2], 'warmup must raise the learning rate')
        # final published outputs and full-precision state must match exactly
        w_u = os.path.join(full, 'out', 'pretrain_real_32.pth')
        w_r = os.path.join(res, 'out', 'pretrain_real_32.pth')
        ok_u, reason_u, _ = tu.verify_final_output(w_u, expected_stage='pretrain')
        ok_r, reason_r, _ = tu.verify_final_output(w_r, expected_stage='pretrain')
        self.assertTrue(ok_u, reason_u)
        self.assertTrue(ok_r, reason_r)
        ru = os.path.join(full, 'ckp', 'pretrain_real_32_resume.pth')
        rr_p = os.path.join(res, 'ckp', 'pretrain_real_32_resume.pth')
        w_act_u, r_act_u, _ = tu.resolve_committed(w_u, ru)
        w_act_r, r_act_r, _ = tu.resolve_committed(w_r, rr_p)
        wobj_u = torch.load(w_act_u, map_location='cpu', weights_only=True)
        wobj_r = torch.load(w_act_r, map_location='cpu', weights_only=True)
        self.assertEqual(set(wobj_u), set(wobj_r))
        for k in wobj_u:
            self.assertTrue(torch.equal(wobj_u[k], wobj_r[k]), 'final weight differs on %s' % k)
        ckp_u = torch.load(r_act_u, map_location='cpu', weights_only=True)
        ckp_r = torch.load(r_act_r, map_location='cpu', weights_only=True)
        self.assertEqual(set(ckp_u['model']), set(ckp_r['model']))
        for k in ckp_u['model']:
            self.assertTrue(torch.equal(ckp_u['model'][k], ckp_r['model'][k]),
                            'full-precision resumed parameter differs on %s' % k)
        self.assertEqual((ckp_u['epoch'], ckp_u['step']), (ckp_r['epoch'], ckp_r['step']))
        self._assert_trees_equal(ckp_u['optimizer'], ckp_r['optimizer'],
                                 path='optimizer')
        # resume must preserve the session identity saved in the genuine intermediate checkpoint
        p1w = os.path.join(self.inter, 'out', 'pretrain_real_32.pth')
        p1r = os.path.join(self.inter, 'ckp', 'pretrain_real_32_resume.pth')
        _p1wa, p1r_act, _p1ref = tu.resolve_committed(p1w, p1r)
        p1_ckp = torch.load(p1r_act, map_location='cpu', weights_only=True)
        p1_sid = p1_ckp['run_meta']['session_id']
        self.assertTrue(p1_sid)
        self.assertEqual(ckp_r['run_meta'].get('session_id'), p1_sid,
                         'resume must preserve the saved session identity')
        self.assertTrue(tu.verify_final_output(w_r, expected_stage='pretrain',
                                               expected_session_id=p1_sid)[0])
        self.assertTrue(torch.equal(ckp_u['rng_state']['torch_cpu'],
                                    ckp_r['rng_state']['torch_cpu']),
                        'final RNG stream must match the uninterrupted run')

    def _assert_trees_equal(self, a, b, path='root'):
        if torch.is_tensor(a) or torch.is_tensor(b):
            self.assertTrue(torch.is_tensor(a) and torch.is_tensor(b), path)
            self.assertEqual(tuple(a.shape), tuple(b.shape), path)
            self.assertTrue(torch.equal(a, b), 'optimizer tensor differs at %s' % path)
            return
        if isinstance(a, dict):
            self.assertIsInstance(b, dict, path)
            self.assertEqual(set(a.keys()), set(b.keys()), path)
            for k in a:
                self._assert_trees_equal(a[k], b[k], '%s[%r]' % (path, k))
            return
        if isinstance(a, (list, tuple)):
            self.assertEqual(type(a), type(b), path)
            self.assertEqual(len(a), len(b), path)
            for i, (x, y) in enumerate(zip(a, b)):
                self._assert_trees_equal(x, y, '%s[%d]' % (path, i))
            return
        self.assertEqual(a, b, path)

    def test_trainer_refusals_leave_prior_outputs_unchanged_zero_updates(self):
        work = self._copy_fixture('refuse')
        data = os.path.join(work, 'data_copy.jsonl')
        shutil.copy2(self.data, data)
        # metadata mismatches that must be caught by the saved fingerprint
        for over in ({'warmup_ratio': 0.9}, {'grad_clip': 0.25}, {'learning_rate': 0.002}):
            before = self._sha_dir(os.path.join(work, 'out'))
            before.update({'ckp/' + k: v for k, v in
                           self._sha_dir(os.path.join(work, 'ckp')).items()})
            ev = os.path.join(self.tmp, 'refuse_ev.jsonl')
            rc, out = self._run(work, self._pre_args(work, data, from_resume=1, **over),
                                events=ev)
            self.assertEqual(rc, 5, '%s mismatch must be refused with code 5: %s' % (over, out[-800:]))
            after = self._sha_dir(os.path.join(work, 'out'))
            after.update({'ckp/' + k: v for k, v in
                          self._sha_dir(os.path.join(work, 'ckp')).items()})
            self.assertEqual(before, after, 'refused resume must not alter prior outputs (%s)' % over)
            events = self._read_events(ev)
            self.assertFalse([e for e in events if e[0] == 'update'],
                             'refused resume must perform zero updates (%s)' % over)
        # data identity change
        before = self._sha_dir(os.path.join(work, 'out'))
        with open(data, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'text': 'سطر إضافي لتغيير بصمة البيانات.'}, ensure_ascii=False) + '\n')
        ev = os.path.join(self.tmp, 'refuse_data_ev.jsonl')
        rc, out = self._run(work, self._pre_args(work, data, from_resume=1), events=ev)
        self.assertEqual(rc, 5, 'changed data identity must be refused: %s' % out[-800:])
        after = self._sha_dir(os.path.join(work, 'out'))
        self.assertEqual(before, after, 'refused data mismatch must not alter prior outputs')
        self.assertFalse([e for e in self._read_events(ev) if e[0] == 'update'])
        # tampered resume payloads: missing session, missing moments, malformed scaler
        wpath = os.path.join(work, 'out', 'pretrain_real_32.pth')
        rpath = os.path.join(work, 'ckp', 'pretrain_real_32_resume.pth')
        _wa, ra, _ref = tu.resolve_committed(wpath, rpath)
        canonical_w_before = sha(wpath)
        record_path = tu._record_path(wpath)
        record_before = open(record_path, 'rb').read() if os.path.exists(record_path) else None
        ref_before = open(tu._ref_path(wpath), 'rb').read()
        original = torch.load(ra, map_location='cpu', weights_only=True)
        import copy as _copy
        mutations = []
        ck = _copy.deepcopy(original)
        del ck['run_meta']['session_id']
        mutations.append(('missing session', ck))
        ck = _copy.deepcopy(original)
        skey = sorted(ck['optimizer']['state'].keys(), key=lambda x: int(x))[0]
        del ck['optimizer']['state'][skey]['exp_avg']
        mutations.append(('missing moments', ck))
        ck = _copy.deepcopy(original)
        ck['scaler'] = {'scale': 0.0}
        mutations.append(('malformed scaler', ck))
        ck = _copy.deepcopy(original)
        del ck['rng_state']
        mutations.append(('missing rng state', ck))
        ck = _copy.deepcopy(original)
        ck['rng_state'] = {'torch_cpu': torch.zeros(3, dtype=torch.uint8),
                           'torch_cuda': [], 'python': None, 'numpy': None}
        mutations.append(('malformed rng state', ck))
        ck = _copy.deepcopy(original)
        ck['optimizer']['param_groups'][0]['betas'] = [1.0, 0.999]
        mutations.append(('invalid betas', ck))
        try:
            for name, ck in mutations:
                torch.save(ck, ra)
                # P4.0 fixture migration: modern generation references carry mandatory
                # digests/sizes. Re-sign the intentionally mutated payload so this test keeps
                # exercising the deeper resume validation (code 5) instead of byte integrity.
                rp = tu._ref_path(wpath)
                ref = json.load(open(rp, encoding='utf-8'))
                gr = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(rp)),
                                                   ref['resume']['relpath']))
                ref['resume']['sha256'] = sha(gr)
                ref['resume']['bytes'] = os.path.getsize(gr)
                tu.write_atomic_text(rp, json.dumps(ref, ensure_ascii=False, indent=2))
                ref_before = open(rp, 'rb').read()
                ev = os.path.join(self.tmp, 'tamper_ev.jsonl')
                rc, out = self._run(work, self._pre_args(work, self.data, from_resume=1),
                                    events=ev)
                self.assertEqual(rc, 5, '%s must be refused with code 5: %s' % (name, out[-800:]))
                events = self._read_events(ev)
                self.assertFalse([e for e in events if e[0] == 'update'],
                                 '%s refusal must perform zero updates' % name)
                self.assertEqual(canonical_w_before, sha(wpath),
                                 '%s refusal must not rewrite the canonical weight' % name)
                self.assertEqual(record_before,
                                 open(record_path, 'rb').read() if os.path.exists(record_path) else None)
                self.assertEqual(ref_before, open(tu._ref_path(wpath), 'rb').read())
        finally:
            torch.save(original, ra)

    def test_sft_resume_refuses_conflicting_base_digest(self):
        tok, vocab, ident = real_tok()
        base_dir = os.path.join(self.tmp, 'base', 'out')
        base_ckp = os.path.join(self.tmp, 'base', 'ckp')
        os.makedirs(base_dir)
        os.makedirs(base_ckp)

        def _make_base(seed, session, bdir, ckpdir):
            os.makedirs(bdir, exist_ok=True)
            os.makedirs(ckpdir, exist_ok=True)
            meta = rt_meta(stage='pretrain', session=session, E=1, B=2, hidden=32, layers=1,
                           heads=8, kv=4, weight='pretrain_real')
            meta['vocab_size'] = vocab
            meta['tokenizer_identity_sha256'] = ident
            (wobj, rdata), _model = rt_pair(seed, meta, 0, 2)
            w = os.path.join(bdir, 'pretrain_real_32.pth')
            r = os.path.join(ckpdir, 'pretrain_real_32_resume.pth')
            tu.commit_generation(w, r, wobj, rdata, allow_new_session=True)
            tu.publish_final_output(w, r, meta, stage='pretrain', session_id=session)
            return sha(w)

        base1_sha = _make_base(101, 'base1', base_dir, base_ckp)
        sft_data = os.path.join(self.tmp, 'sft2.jsonl')
        with open(sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال تدريبي رقم %d؟' % (i + 1),
                                    'response': 'إجابة قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        work = os.path.join(self.tmp, 'sftwork')
        os.makedirs(os.path.join(work, 'out'))
        os.makedirs(os.path.join(work, 'ckp'))
        sft_args = {
            'save_dir': os.path.join(work, 'out'), 'base_dir': base_dir,
            'resume_dir': os.path.join(work, 'ckp'), 'save_weight': 'full_sft',
            'data_path': sft_data, 'tokenizer_json': I3_TOK_JSON,
            'tokenizer_path': MODEL_DIR, 'device': 'cpu', 'dtype': 'bfloat16',
            'hidden_size': 32, 'num_hidden_layers': 1, 'use_moe': 0, 'max_seq_len': 64,
            'epochs': 1, 'batch_size': 1, 'learning_rate': 1e-5, 'warmup_ratio': 0.25,
            'grad_clip': 1.0, 'seed': 1234, 'accumulation_steps': 1, 'save_interval': 1,
            'log_interval': 2, 'num_workers': 0, 'from_weight': 'pretrain_real',
            'from_resume': 0, 'overwrite': 0, 'allow_legacy_base': 0,
        }

        def _args(over):
            d = dict(sft_args)
            d.update(over)
            a = []
            for k, v in d.items():
                a += ['--' + k, str(v)]
            return a

        rc, out = self._run(work, _args({}), stop_after=1, trainer=I3_SFT)
        self.assertEqual(rc, 0, 'SFT intermediate save failed: %s' % out[-1500:])
        self.assertTrue(os.path.exists(os.path.join(work, 'ckp', 'full_sft_32_resume.pth')))
        # replace the certified base with a DIFFERENT certified pretrain base
        base2_dir = os.path.join(self.tmp, 'base2', 'out')
        base2_ckp = os.path.join(self.tmp, 'base2', 'ckp')
        base2_sha = _make_base(202, 'base2', base2_dir, base2_ckp)
        self.assertNotEqual(base1_sha, base2_sha)
        before = self._sha_dir(os.path.join(work, 'out'))
        before.update({'ckp/' + k: v for k, v in
                       self._sha_dir(os.path.join(work, 'ckp')).items()})
        ev = os.path.join(self.tmp, 'sft_base_ev.jsonl')
        rc2, out2 = self._run(work, _args({'from_resume': 1, 'base_dir': base2_dir}),
                              events=ev, trainer=I3_SFT)
        self.assertEqual(rc2, 5, 'conflicting SFT base digest must be refused with code 5: %s' % out2[-1500:])
        self.assertIn('base_weight_sha256', out2)
        after = self._sha_dir(os.path.join(work, 'out'))
        after.update({'ckp/' + k: v for k, v in
                      self._sha_dir(os.path.join(work, 'ckp')).items()})
        self.assertEqual(before, after, 'refused SFT resume must leave prior outputs unchanged')
        self.assertFalse([e for e in self._read_events(ev) if e[0] == 'update'],
                         'refused SFT resume must perform zero updates')
