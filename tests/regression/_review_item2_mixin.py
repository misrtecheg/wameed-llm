"""Mixin implementation for review correction Item 2 (Item2SelectionTests)."""
import os
import json
import shutil
import tempfile
import torch
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedConfig
from tests.fixtures.review_corrections_support import (
    MODEL_DIR, real_tok, rec_gid, rec_weight_path,
    ref_paths, rt_meta, rt_pair, rt_paths,
    sha,
)

TMP_ROOT = None


class _Item2SelectionMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i2_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _commit_publish(self, tmp, weight='pretrain_real', session='sessA', seed=11,
                        epoch=5, step=1250, E=6, B=1250, hidden=16, layers=1, stage='pretrain',
                        weight_meta=None, publish=True, allow_new_session=False):
        meta = rt_meta(stage=stage, session=session, E=E, B=B, hidden=hidden, layers=layers,
                       weight=weight_meta or weight)
        if meta.get('hidden_size') != hidden:
            meta['hidden_size'] = hidden
        (wobj, rdata), model = rt_pair(seed, meta, epoch, step)
        wpath, rpath = rt_paths(tmp, weight, hidden)
        tu.commit_generation(wpath, rpath, wobj, rdata, allow_new_session=allow_new_session)
        if publish:
            tu.publish_final_output(wpath, rpath, meta, stage=stage, session_id=session)
        return wpath, rpath, meta, model

    def _certified_a(self, tmp, **kw):
        wpath, rpath, meta, model = self._commit_publish(tmp, **kw)
        rec = json.loads(open(tu._record_path(wpath), encoding='utf-8').read())
        return wpath, rpath, meta, model, rec

    def _inject_b(self, wpath, rpath, fail_after, session='sessB', seed=22, epoch=0, step=500):
        meta_b = rt_meta(stage='pretrain', session=session, E=6, B=1250, weight='pretrain_real')
        (wobj_b, rdata_b), model_b = rt_pair(seed, meta_b, epoch, step)
        tu._COMMIT_HOOK['fail_after'] = fail_after
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(wpath, rpath, wobj_b, rdata_b, allow_new_session=True)
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        return meta_b, model_b, wobj_b

    def _assert_resolution_is_exact_a(self, res, rec_a, gid_a, g_b_weight=None):
        self.assertTrue(res.verified)
        self.assertEqual(sha(res.weight_path), rec_a['files']['weight']['sha256'],
                         'explicit-size resolution must return the certified A generation, not the switched pointer B')
        self.assertEqual(sha(res.resume_path), rec_a['files']['resume']['sha256'])
        if g_b_weight is not None:
            self.assertNotEqual(os.path.abspath(res.weight_path), os.path.abspath(g_b_weight))
        sel = getattr(res, 'selection', None)
        self.assertIsNotNone(sel, 'resolve_native must expose an immutable verified selection')
        self.assertEqual(sel.weight_sha256, rec_a['files']['weight']['sha256'])
        self.assertEqual(sel.gid, gid_a)
        sel.verify_unchanged()

    def test_fail_after_3_old_completion_passes_and_selection_is_exact_a(self):
        wpath, rpath, meta_a, model_a, rec_a = self._certified_a(self.tmp)
        gid_a = rec_gid(rec_a)
        _meta_b, model_b, _wobj_b = self._inject_b(wpath, rpath, fail_after=3)
        g_b_w, _g_b_r, ref_b = ref_paths(wpath)
        self.assertTrue(isinstance(ref_b.get('gid'), str) and ref_b['gid'])
        self.assertNotEqual(ref_b['gid'], gid_a, 'pointer must have switched to B before the injected failure')
        ok, reason, rec_again = tu.verify_final_output(wpath, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertEqual(rec_again['session_id'], 'sessA')
        out_dir = os.path.join(self.tmp, 'out')
        res = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=16, use_moe=False,
                                expected_stage='pretrain', allow_legacy=False)
        self._assert_resolution_is_exact_a(res, rec_a, gid_a, g_b_w)
        res_d = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=None,
                                  expected_stage='pretrain', allow_legacy=False)
        self.assertEqual(res_d.weight_path, res.weight_path)
        self.assertEqual(res_d.resume_path, res.resume_path)
        self.assertEqual(res_d.run_meta, res.run_meta)
        lm, _tok, info = rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=16,
                                                  tokenizer_path=MODEL_DIR, expected_stage='pretrain')
        self.assertTrue(info['verified'])
        self.assertEqual(info['weight_path'], res.weight_path)
        self.assertEqual(info['weight_sha256'], rec_a['files']['weight']['sha256'])
        a_sd = model_a.state_dict()
        b_sd = model_b.state_dict()
        loaded = lm.state_dict()
        differs = False
        for k in a_sd:
            self.assertTrue(torch.equal(loaded[k], a_sd[k].half().float()),
                            'runtime must load the exact certified A weights on %s' % k)
            if not torch.equal(a_sd[k], b_sd[k]):
                differs = True
        self.assertTrue(differs, 'fixture B must have different weights from A')

    def test_pointer_change_between_verification_and_loading(self):
        wpath, rpath, meta_a, model_a, rec_a = self._certified_a(self.tmp)
        gid_a = rec_gid(rec_a)
        rr_res = tu.inspect_completion_record(wpath, expected_stage='pretrain')
        self.assertTrue(rr_res.ok, rr_res.reason)
        selection = rr_res.selection
        # a later successful replacement switches the ref AND overwrites the canonical aliases
        meta_b = rt_meta(stage='pretrain', session='sessB', E=6, B=1250, weight='pretrain_real')
        (wobj_b, rdata_b), _model_b = rt_pair(22, meta_b, 5, 1250)
        tu.commit_generation(wpath, rpath, wobj_b, rdata_b, allow_new_session=True)
        g_b_w, _g_b_r, ref_b = ref_paths(wpath)
        self.assertNotEqual(ref_b['gid'], gid_a)
        self.assertNotEqual(sha(g_b_w), rec_a['files']['weight']['sha256'])
        self.assertEqual(sha(wpath), sha(g_b_w))
        # the pinned selection still yields the exact certified A bytes
        selection.verify_unchanged()
        state = selection.load_weight()
        a_sd = model_a.state_dict()
        for k in a_sd:
            self.assertTrue(torch.equal(state[k], a_sd[k].half()),
                            'pinned selection must load A on %s' % k)
        # tampering the pinned resident bytes after verification must be rejected
        pinned_w = rec_weight_path(wpath, rec_a)
        with open(pinned_w, 'ab') as f:
            f.write(b'TAMPER')
        with self.assertRaises(tu.ResumeError) as ctx:
            selection.load_weight()
        self.assertEqual(ctx.exception.code, 10)

    def test_interruption_points_1_2_3_and_prerecord_publication(self):
        for point in (1, 2, 3):
            tmp = tempfile.mkdtemp(prefix='i2p%d_' % point, dir=self.tmp)
            os.makedirs(os.path.join(tmp, 'out')); os.makedirs(os.path.join(tmp, 'ckp'))
            wpath, rpath, _meta, _model, rec_a = self._certified_a(tmp)
            gid_a = rec_gid(rec_a)
            self._inject_b(wpath, rpath, fail_after=point)
            ok, reason, _ = tu.verify_final_output(wpath, expected_stage='pretrain')
            self.assertTrue(ok, 'point %d broke prior record: %s' % (point, reason))
            res = rr.resolve_native(os.path.join(tmp, 'out'), 'pretrain_real', hidden_size=16,
                                    expected_stage='pretrain')
            self._assert_resolution_is_exact_a(res, rec_a, gid_a)
            state = res.selection.load_weight()
            self.assertTrue(state, 'selection must load at interruption point %d' % point)
        # pre-record publication: B commit succeeds, new record publication fails
        tmp = tempfile.mkdtemp(prefix='i2pre_', dir=self.tmp)
        os.makedirs(os.path.join(tmp, 'out')); os.makedirs(os.path.join(tmp, 'ckp'))
        wpath, rpath, _meta, _model, rec_a = self._certified_a(tmp)
        gid_a = rec_gid(rec_a)
        rec_before = open(tu._record_path(wpath), 'rb').read()
        meta_b = rt_meta(stage='pretrain', session='sessB', E=6, B=1250, weight='pretrain_real')
        (wobj_b, rdata_b), _mb = rt_pair(22, meta_b, 5, 1250)
        tu.commit_generation(wpath, rpath, wobj_b, rdata_b, allow_new_session=True)
        tu._PUBLISH_HOOK['fail_before_record'] = True
        try:
            with self.assertRaises(RuntimeError):
                tu.publish_final_output(wpath, rpath, meta_b, stage='pretrain', session_id='sessB')
        finally:
            tu._PUBLISH_HOOK['fail_before_record'] = False
        self.assertEqual(open(tu._record_path(wpath), 'rb').read(), rec_before,
                         'failed publication must leave the prior record bytes intact')
        ok, reason, _ = tu.verify_final_output(wpath, expected_stage='pretrain',
                                               expected_session_id='sessA')
        self.assertTrue(ok, 'prior certified pair must remain recoverable: %s' % reason)
        bad, _reason_b, _ = tu.verify_final_output(wpath, expected_stage='pretrain',
                                                   expected_session_id='sessB')
        self.assertFalse(bad, 'B must not be certified when publication failed before record')
        res = rr.resolve_native(os.path.join(tmp, 'out'), 'pretrain_real', hidden_size=16,
                                expected_stage='pretrain')
        self._assert_resolution_is_exact_a(res, rec_a, gid_a)

    def test_malformed_or_missing_reference_refused_by_committed_reader(self):
        wpath, rpath, _meta, _model, rec_a = self._certified_a(self.tmp)
        ref_p = tu._ref_path(wpath)
        saved = open(ref_p, 'rb').read()
        try:
            with open(ref_p, 'w', encoding='utf-8') as f:
                f.write('{not valid json')
            with self.assertRaises(tu.ResumeError) as ctx:
                tu.resolve_committed(wpath, rpath)
            self.assertEqual(ctx.exception.code, 10)
            with open(ref_p, 'w', encoding='utf-8') as f:
                json.dump({'schema': 'wrong.schema', 'gid': 'x'}, f)
            with self.assertRaises(tu.ResumeError) as ctx:
                tu.resolve_committed(wpath, rpath)
            self.assertEqual(ctx.exception.code, 10)
            obj = json.loads(saved.decode('utf-8'))
            obj['weight']['relpath'] = 'pretrain_real_16.gen.missing.pth'
            with open(ref_p, 'w', encoding='utf-8') as f:
                json.dump(obj, f)
            with self.assertRaises(tu.ResumeError) as ctx:
                tu.resolve_committed(wpath, rpath)
            self.assertEqual(ctx.exception.code, 10)
        finally:
            with open(ref_p, 'wb') as f:
                f.write(saved)
        # missing bound generation member: canonical alias still holds the same bytes
        gw = rec_weight_path(wpath, rec_a)
        canonical_before = sha(wpath)
        self.assertEqual(sha(gw), rec_a['files']['weight']['sha256'])
        os.remove(gw)
        self.assertTrue(os.path.exists(wpath))
        self.assertEqual(sha(wpath), canonical_before)
        rr_rec = tu.inspect_completion_record(wpath, expected_stage='pretrain')
        self.assertFalse(rr_rec.ok,
                         'record must not fall back to the canonical alias when its bound generation member is missing')
        self.assertEqual(rr_rec.state, 'invalid')
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(os.path.join(self.tmp, 'out'), 'pretrain_real', hidden_size=16,
                              expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx.exception.code, rr.E_INVALID)

    def test_altered_record_metadata_rejected(self):
        wpath, _rpath, _meta, _model, rec_a = self._certified_a(self.tmp)
        rec_p = tu._record_path(wpath)

        def _mut(name, fn, check_bare=True):
            data = json.loads(json.dumps(rec_a))
            fn(data)
            with open(rec_p, 'w', encoding='utf-8') as f:
                json.dump(data, f)
            try:
                got = tu.inspect_completion_record(wpath, expected_stage='pretrain')
                self.assertFalse(got.ok, '%s alteration must be rejected' % name)
                self.assertEqual(got.state, 'invalid', name)
                if check_bare:
                    bare = tu.inspect_completion_record(wpath)
                    self.assertFalse(bare.ok, '%s must fail metadata binding even without stage filter' % name)
                with self.assertRaises(rr.ResolutionError) as ctx:
                    rr.resolve_native(os.path.join(self.tmp, 'out'), 'pretrain_real', hidden_size=16,
                                      expected_stage='pretrain', allow_legacy=True)
                self.assertEqual(ctx.exception.code, rr.E_INVALID, name)
            finally:
                with open(rec_p, 'w', encoding='utf-8') as f:
                    json.dump(rec_a, f)

        _mut('run_meta.hidden_size', lambda d: d['run_meta'].__setitem__('hidden_size', 32), check_bare=False)
        _mut('run_meta.vocab_size', lambda d: d['run_meta'].__setitem__('vocab_size', 7), check_bare=False)
        _mut('run_meta.tokenizer_identity', lambda d: d['run_meta'].__setitem__('tokenizer_identity_sha256', 'f' * 64), check_bare=False)
        _mut('stage', lambda d: d.__setitem__('stage', 'full_sft'), check_bare=True)
        _mut('session_id', lambda d: d.__setitem__('session_id', 'sessZ'))
        _mut('final_position', lambda d: d['final_position'].__setitem__('step', 1249), check_bare=False)
        _mut('weight_sha', lambda d: d['files']['weight'].__setitem__('sha256', '0' * 64), check_bare=False)
        _mut('resume_bytes', lambda d: d['files']['resume'].__setitem__('bytes', d['files']['resume']['bytes'] + 1))
        _mut('generation_gid', lambda d: d['generation'].__setitem__('gid', 'deadbeef0000'))
        _mut('target_weight', lambda d: d['target'].__setitem__('weight', 'other_16.pth'))
        _mut('run_meta_missing', lambda d: d.__setitem__('run_meta', {}))

    def test_relocation_with_original_present(self):
        wpath, rpath, _meta, model_a, rec_a = self._certified_a(self.tmp)
        gid_a = rec_gid(rec_a)
        moved = os.path.join(self.tmp, 'moved')
        shutil.copytree(os.path.join(self.tmp, 'out'), os.path.join(moved, 'out'))
        shutil.copytree(os.path.join(self.tmp, 'ckp'), os.path.join(moved, 'ckp'))
        wm = os.path.join(moved, 'out', os.path.basename(wpath))
        self.assertTrue(os.path.exists(wpath), 'original must still be present')
        ok, reason, _ = tu.verify_final_output(wm, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        moved_out = os.path.join(moved, 'out')
        res = rr.resolve_native(moved_out, 'pretrain_real', hidden_size=16,
                                expected_stage='pretrain')
        self._assert_resolution_is_exact_a(res, rec_a, gid_a)
        self.assertTrue(os.path.normcase(os.path.abspath(res.weight_path)).startswith(
            os.path.normcase(os.path.abspath(moved))),
            'relocated reader must use the relocated bundle, not the original abs path')
        res_d = rr.resolve_native(moved_out, 'pretrain_real', hidden_size=None,
                                  expected_stage='pretrain')
        self.assertEqual(res_d.weight_path, res.weight_path)
        self.assertEqual(res_d.resume_path, res.resume_path)
        # tampering the ORIGINAL generation leaves the relocated bundle valid
        orig_gw = rec_weight_path(wpath, rec_a)
        with open(orig_gw, 'ab') as f:
            f.write(b'ORIG-TAMPER')
        ok2, reason2, _ = tu.verify_final_output(wm, expected_stage='pretrain')
        self.assertTrue(ok2, 'relocated verification must not depend on the original: %s' % reason2)
        state = res.selection.load_weight()
        a_sd = model_a.state_dict()
        for k in a_sd:
            self.assertTrue(torch.equal(state[k], a_sd[k].half()))
        # tampering the MOVED generation invalidates the moved bundle even though original is intact
        moved_gw = os.path.join(moved, 'out', os.path.basename(orig_gw))
        with open(moved_gw, 'ab') as f:
            f.write(b'X')
        rr2 = tu.inspect_completion_record(wm, expected_stage='pretrain')
        self.assertFalse(rr2.ok)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(moved_out, 'pretrain_real', hidden_size=16,
                              expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx.exception.code, rr.E_INVALID)

    def test_intermediate_resumes_own_session_but_cannot_be_completed_base(self):
        wpath, rpath, meta, _model = self._commit_publish(
            self.tmp, weight='pretrain_inter', session='sessI', seed=33,
            epoch=0, step=500, publish=False)
        _wa, ra, ref = tu.resolve_committed(wpath, rpath)
        self.assertEqual(ref['gid'], json.loads(open(tu._ref_path(wpath), encoding='utf-8').read())['gid'])
        ckp = tu.load_resume_strict(ra, meta, require_scaler=False)
        self.assertEqual((ckp['epoch'], ckp['step']), (0, 500))
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.publish_final_output(wpath, rpath, meta, 'pretrain', session_id='sessI')
        self.assertEqual(ctx.exception.code, 10)
        self.assertFalse(os.path.exists(tu._record_path(wpath)))
        with self.assertRaises(rr.ResolutionError) as ctx2:
            rr.resolve_native(os.path.join(self.tmp, 'out'), 'pretrain_inter', hidden_size=16,
                              use_moe=False, expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx2.exception.code, rr.E_INVALID)
        _tok, vocab, _ident = real_tok()
        cfg = WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           num_key_value_heads=1, vocab_size=vocab, use_moe=False)
        with self.assertRaises(tu.ResumeError) as ctx3:
            tu.build_and_load_model(cfg, 'pretrain_inter', os.path.join(self.tmp, 'out'),
                                    MODEL_DIR, 'cpu', strict=True, selection=None,
                                    allow_legacy_canonical=True, expected_stage='pretrain')
        self.assertEqual(ctx3.exception.code, 8)

    def test_explicit_and_discovered_identical_and_conflicts_rejected(self):
        wpath, rpath, meta, model_a = self._commit_publish(self.tmp, weight='pretrain_real',
                                                           epoch=5, step=1250)
        out_dir = os.path.join(self.tmp, 'out')
        res_e = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=16, use_moe=False,
                                  expected_stage='pretrain')
        res_d = rr.resolve_native(out_dir, 'pretrain_real', hidden_size=None,
                                  expected_stage='pretrain')
        for attr in ('weight_path', 'resume_path', 'record', 'run_meta', 'state'):
            self.assertEqual(getattr(res_e, attr), getattr(res_d, attr), attr)
        self.assertEqual(res_e.selection.weight_sha256, res_d.selection.weight_sha256)
        self.assertEqual(res_e.selection.gid, res_d.selection.gid)
        lm_e, _t1, info_e = rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=16,
                                                     tokenizer_path=MODEL_DIR, expected_stage='pretrain')
        lm_d, _t2, info_d = rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=None,
                                                     tokenizer_path=MODEL_DIR, expected_stage='pretrain')
        self.assertEqual(info_e['weight_path'], info_d['weight_path'])
        self.assertEqual(info_e['weight_sha256'], info_d['weight_sha256'])
        for k, v in lm_e.state_dict().items():
            self.assertTrue(torch.equal(v, lm_d.state_dict()[k]), k)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.load_verified_native(out_dir, 'pretrain_real', hidden_size=16,
                                    tokenizer_path=MODEL_DIR, expected_stage='pretrain',
                                    num_hidden_layers=9)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # MoE contradiction: file named _moe but record says use_moe False
        meta_m = rt_meta(stage='pretrain', session='sessM', E=2, B=5, hidden=16, layers=1,
                         weight='pretrain_moe')
        meta_m['use_moe'] = False
        (wobj_m, rdata_m), _mm = rt_pair(44, meta_m, 1, 5)
        wm = os.path.join(out_dir, 'pretrain_moe_16_moe.pth')
        rm = os.path.join(self.tmp, 'ckp', 'pretrain_moe_16_moe_resume.pth')
        tu.commit_generation(wm, rm, wobj_m, rdata_m)
        tu.publish_final_output(wm, rm, meta_m, stage='pretrain', session_id='sessM')
        with self.assertRaises(rr.ResolutionError) as ctx_m:
            rr.resolve_native(out_dir, 'pretrain_moe', hidden_size=16, use_moe=True,
                              expected_stage='pretrain')
        self.assertEqual(ctx_m.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx_md:
            rr.resolve_native(out_dir, 'pretrain_moe', hidden_size=None, expected_stage='pretrain')
        self.assertEqual(ctx_md.exception.code, rr.E_DIMS)

    def test_ambiguous_and_prefix_colliding_candidates_rejected(self):
        tmp = tempfile.mkdtemp(prefix='i2amb_', dir=self.tmp)
        os.makedirs(os.path.join(tmp, 'out')); os.makedirs(os.path.join(tmp, 'ckp'))
        self._commit_publish(tmp, weight='full_sft', session='s1', seed=5, epoch=1, step=5,
                             E=2, B=5, hidden=16, layers=1, stage='full_sft')
        out_dir = os.path.join(tmp, 'out')
        # non-matching prefix-named foreign file is ignored by discovery
        src_w = os.path.join(out_dir, 'full_sft_16.pth')
        shutil.copy2(src_w, os.path.join(out_dir, 'full_sft_16_extra.pth'))
        shutil.copy2(tu._record_path(src_w), os.path.join(out_dir, 'full_sft_16_extra.complete.json'))
        res = rr.resolve_native(out_dir, 'full_sft', hidden_size=None, expected_stage='full_sft')
        self.assertTrue(res.verified)
        self.assertEqual(res.run_meta['hidden_size'], 16)
        self.assertEqual(sha(res.weight_path), res.record['files']['weight']['sha256'])
        # second valid size (16 and 32) -> ambiguous without explicit hidden
        self._commit_publish(tmp, weight='full_sft', session='s2', seed=6, epoch=1, step=5,
                             E=2, B=5, hidden=32, layers=1, stage='full_sft')
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(out_dir, 'full_sft', hidden_size=None, expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        r16 = rr.resolve_native(out_dir, 'full_sft', hidden_size=16, expected_stage='full_sft')
        r32 = rr.resolve_native(out_dir, 'full_sft', hidden_size=32, expected_stage='full_sft')
        self.assertEqual(r16.run_meta['hidden_size'], 16)
        self.assertEqual(r32.run_meta['hidden_size'], 32)
        self.assertEqual(sha(r16.weight_path), r16.record['files']['weight']['sha256'])
        self.assertEqual(sha(r32.weight_path), r32.record['files']['weight']['sha256'])
        self.assertNotEqual(sha(r16.weight_path), sha(r32.weight_path))
