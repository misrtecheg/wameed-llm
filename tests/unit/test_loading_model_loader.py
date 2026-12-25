"""Focused tests for the extracted runtime loading model_loader module."""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer

import trainer.runtime_resolution as rr
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.review_corrections_support import rt_meta, rt_pair, rt_paths
from tests.fixtures.runtime_support import MODEL_DIR, begin_module, end_module
from wameed.runtime.loading import model_loader, resolution

_TMP_ROOT = None
_SNAP = None


def setUpModule():
    global _TMP_ROOT, _SNAP
    _TMP_ROOT, _SNAP = begin_module()


def tearDownModule():
    global _TMP_ROOT, _SNAP
    if _TMP_ROOT is not None:
        end_module(_TMP_ROOT, _SNAP)
        _TMP_ROOT = None
        _SNAP = None


def _tmp_dir(test):
    path = tempfile.mkdtemp(dir=_TMP_ROOT)
    test.addCleanup(shutil.rmtree, path, True)
    return path


def _same_bound_method(actual, expected):
    return (getattr(actual, '__self__', None) is getattr(expected, '__self__', None)
            and getattr(actual, '__func__', None) is getattr(expected, '__func__', None))


def _cfg(vocab):
    return WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        num_key_value_heads=1, use_moe=False, vocab_size=vocab)


def _direct_init(lm_config, **kwargs):
    return model_loader.init_model_protected(
        lm_config,
        tokenizer_factory=AutoTokenizer.from_pretrained,
        model_factory=WameedForCausalLM,
        tokenizer_identity_fn=tu.tokenizer_identity,
        ensure_utf8_console_fn=tu.ensure_utf8_console,
        logger=lambda *a, **k: None,
        get_model_params_fn=lambda *a, **k: None,
        inspect_completion_record_fn=tu.inspect_completion_record,
        ref_path_fn=tu._ref_path,
        load_legacy_pinned_fn=tu._load_legacy_pinned,
        resume_error=tu.ResumeError,
        **kwargs)


def _direct_build(lm_config, from_weight, save_dir, tokenizer_path, device, **kwargs):
    return model_loader.build_and_load_model(
        lm_config, from_weight, save_dir, tokenizer_path, device,
        tokenizer_factory=AutoTokenizer.from_pretrained,
        model_factory=WameedForCausalLM,
        tokenizer_identity_fn=tu.tokenizer_identity,
        ensure_utf8_console_fn=tu.ensure_utf8_console,
        logger=lambda *a, **k: None,
        get_model_params_fn=lambda *a, **k: None,
        resolve_weight_path_fn=tu.resolve_weight_path,
        inspect_completion_record_fn=tu.inspect_completion_record,
        ref_path_fn=tu._ref_path,
        load_legacy_pinned_fn=tu._load_legacy_pinned,
        resume_error=tu.ResumeError,
        sha256_file_fn=tu.sha256_file,
        **kwargs)


def _direct_native(save_dir, weight, **kwargs):
    return model_loader.load_verified_native(
        save_dir, weight,
        default_tokenizer_path=os.path.join(ROOT, 'model'),
        tokenizer_factory=AutoTokenizer.from_pretrained,
        config_factory=WameedConfig,
        model_factory=WameedForCausalLM,
        tokenizer_identity_fn=tu.tokenizer_identity,
        resolve_weight_path_fn=tu.resolve_weight_path,
        inspect_completion_record_fn=tu.inspect_completion_record,
        ref_path_fn=tu._ref_path,
        load_legacy_pinned_fn=tu._load_legacy_pinned,
        sha256_file_fn=tu.sha256_file,
        resume_error=tu.ResumeError,
        resolve_special_ids_fn=rr.resolve_special_ids,
        **kwargs)


def _commit_publish(root, weight, meta, seed):
    out_dir = os.path.join(root, 'out')
    ckp_dir = os.path.join(root, 'ckp')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckp_dir, exist_ok=True)
    payload, _model = rt_pair(seed, meta, 0, int(meta['iters_per_epoch']))
    wobj, rdata = payload
    wpath, rpath = rt_paths(root, weight, 16)
    gid, _ = tu.commit_generation(wpath, rpath, wobj, rdata, allow_new_session=True)
    tu.publish_final_output(wpath, rpath, meta, stage=meta['stage'],
                            session_id=meta['session_id'], expected_gid=gid)
    return out_dir, wpath, rpath, wobj, gid


class LoadingModelLoaderDelegationTests(unittest.TestCase):
    def test_check_selection_config_delegates_and_preserves_contract(self):
        sentinel = object()
        with mock.patch.object(model_loader, 'check_selection_config', return_value=sentinel) as fn:
            got = tu._check_selection_config('sel', 'cfg', 'ident', 64,
                                             expected_stage='full_sft',
                                             expected_sha256='a' * 64)
        self.assertIs(got, sentinel)
        args, kwargs = fn.call_args
        self.assertEqual(args, ('sel', 'cfg', 'ident', 64))
        self.assertEqual(kwargs['expected_stage'], 'full_sft')
        self.assertEqual(kwargs['expected_sha256'], 'a' * 64)
        self.assertIs(kwargs['resume_error'], tu.ResumeError)

        class _Selection:
            run_meta = {'hidden_size': 16, 'num_hidden_layers': 1, 'use_moe': False,
                        'vocab_size': 64, 'tokenizer_identity_sha256': 'a' * 64}
            record = {'stage': 'full_sft'}
            weight_sha256 = 'b' * 64

        sel = _Selection()
        self.assertTrue(model_loader.check_selection_config(
            sel, _cfg(64), 'a' * 64, 64, expected_stage='full_sft',
            expected_sha256='b' * 64, resume_error=tu.ResumeError))
        self.assertTrue(tu._check_selection_config(
            sel, _cfg(64), 'a' * 64, 64, expected_stage='full_sft',
            expected_sha256='b' * 64))
        for fn in (
                lambda: model_loader.check_selection_config(
                    sel, _cfg(64), 'c' * 64, 64, expected_stage='full_sft',
                    resume_error=tu.ResumeError),
                lambda: tu._check_selection_config(
                    sel, _cfg(64), 'c' * 64, 64, expected_stage='full_sft')):
            with self.assertRaises(tu.ResumeError) as ctx:
                fn()
            self.assertEqual(ctx.exception.code, 8)
            self.assertIn('tokenizer identity', ctx.exception.msg)

    def test_init_model_protected_delegates_with_injected_services(self):
        sentinel = (object(), object())
        with mock.patch.object(model_loader, 'init_model_protected', return_value=sentinel) as fn:
            got = tu.init_model_protected('cfg', from_weight='pretrain', tokenizer_path='tok',
                                          save_dir='out', device='cpu',
                                          allow_legacy_base=True,
                                          legacy_base_sha256='a' * 64)
        self.assertIs(got, sentinel)
        args, kwargs = fn.call_args
        self.assertEqual(args, ('cfg',))
        self.assertEqual(kwargs['from_weight'], 'pretrain')
        self.assertEqual(kwargs['tokenizer_path'], 'tok')
        self.assertEqual(kwargs['save_dir'], 'out')
        self.assertEqual(kwargs['device'], 'cpu')
        self.assertTrue(kwargs['allow_legacy_base'])
        self.assertEqual(kwargs['legacy_base_sha256'], 'a' * 64)
        self.assertTrue(_same_bound_method(kwargs['tokenizer_factory'],
                                           AutoTokenizer.from_pretrained))
        self.assertIs(kwargs['model_factory'], WameedForCausalLM)
        self.assertIs(kwargs['tokenizer_identity_fn'], tu.tokenizer_identity)
        self.assertIs(kwargs['ensure_utf8_console_fn'], tu.ensure_utf8_console)
        self.assertIs(kwargs['logger'], tu.Logger)
        self.assertIs(kwargs['get_model_params_fn'], tu.get_model_params)
        self.assertIs(kwargs['inspect_completion_record_fn'], tu.inspect_completion_record)
        self.assertIs(kwargs['ref_path_fn'], tu._ref_path)
        self.assertIs(kwargs['load_legacy_pinned_fn'], tu._load_legacy_pinned)
        self.assertIs(kwargs['resume_error'], tu.ResumeError)

    def test_init_model_protected_direct_and_legacy_own_scratch_and_warm_start(self):
        root = _tmp_dir(self)
        out_dir = os.path.join(root, 'out')
        os.makedirs(out_dir)
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        vocab = len(tok)
        legacy_model, legacy_tok = tu.init_model_protected(
            _cfg(vocab), from_weight='none', tokenizer_path=MODEL_DIR,
            save_dir=out_dir, device='cpu')
        direct_model, direct_tok = _direct_init(
            _cfg(vocab), from_weight='none', tokenizer_path=MODEL_DIR,
            save_dir=out_dir, device='cpu')
        self.assertEqual(len(legacy_tok), len(direct_tok))
        self.assertEqual(legacy_tok.vocab_size, direct_tok.vocab_size)
        legacy_shapes = {k: tuple(v.shape) for k, v in legacy_model.state_dict().items()}
        direct_shapes = {k: tuple(v.shape) for k, v in direct_model.state_dict().items()}
        self.assertEqual(legacy_shapes, direct_shapes)
        self.assertTrue(all(p.device.type == 'cpu' for p in legacy_model.parameters()))

        meta = rt_meta(stage='pretrain', session='sessP', E=1, B=2, hidden=16,
                       layers=1, heads=2, kv=1, weight='pretrain')
        _out, _w, _r, wobj, _gid = _commit_publish(root, 'pretrain', meta, seed=7)
        warm_legacy, _tok = tu.init_model_protected(
            _cfg(vocab), from_weight='pretrain', tokenizer_path=MODEL_DIR,
            save_dir=out_dir, device='cpu')
        warm_direct, _tok = _direct_init(
            _cfg(vocab), from_weight='pretrain', tokenizer_path=MODEL_DIR,
            save_dir=out_dir, device='cpu')
        for model in (warm_legacy, warm_direct):
            sd = model.state_dict()
            self.assertEqual(set(sd), set(wobj))
            for k, v in sd.items():
                self.assertTrue(torch.equal(v, wobj[k].to(v.dtype)), k)

    def test_build_and_load_model_delegates_with_injected_services(self):
        sentinel = (object(), object(), {})
        with mock.patch.object(model_loader, 'build_and_load_model', return_value=sentinel) as fn:
            got = tu.build_and_load_model('cfg', 'full_sft', 'out', 'tok', 'cpu',
                                          strict=False, tokenizer_json='tj',
                                          selection='sel', allow_legacy_canonical=True,
                                          expected_stage='full_sft',
                                          expected_sha256='a' * 64)
        self.assertIs(got, sentinel)
        args, kwargs = fn.call_args
        self.assertEqual(args, ('cfg', 'full_sft', 'out', 'tok', 'cpu'))
        self.assertFalse(kwargs['strict'])
        self.assertEqual(kwargs['tokenizer_json'], 'tj')
        self.assertEqual(kwargs['selection'], 'sel')
        self.assertTrue(kwargs['allow_legacy_canonical'])
        self.assertEqual(kwargs['expected_stage'], 'full_sft')
        self.assertEqual(kwargs['expected_sha256'], 'a' * 64)
        self.assertTrue(_same_bound_method(kwargs['tokenizer_factory'],
                                           AutoTokenizer.from_pretrained))
        self.assertIs(kwargs['model_factory'], WameedForCausalLM)
        self.assertIs(kwargs['tokenizer_identity_fn'], tu.tokenizer_identity)
        self.assertIs(kwargs['ensure_utf8_console_fn'], tu.ensure_utf8_console)
        self.assertIs(kwargs['logger'], tu.Logger)
        self.assertIs(kwargs['get_model_params_fn'], tu.get_model_params)
        self.assertIs(kwargs['resolve_weight_path_fn'], tu.resolve_weight_path)
        self.assertIs(kwargs['inspect_completion_record_fn'], tu.inspect_completion_record)
        self.assertIs(kwargs['ref_path_fn'], tu._ref_path)
        self.assertIs(kwargs['load_legacy_pinned_fn'], tu._load_legacy_pinned)
        self.assertIs(kwargs['resume_error'], tu.ResumeError)
        self.assertIs(kwargs['sha256_file_fn'], tu.sha256_file)

    def test_load_verified_native_delegates_with_injected_services(self):
        sentinel = (object(), object(), {})
        with mock.patch.object(model_loader, 'load_verified_native', return_value=sentinel) as fn:
            got = rr.load_verified_native(
                'out', 'full_sft', device='cpu', tokenizer_path='tok',
                hidden_size=16, use_moe=False, expected_stage='full_sft',
                allow_legacy=True, strict=False, inference_rope_scaling=True,
                require_full_sft_for_chat=False, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1,
                expected_sha256='a' * 64, expected_legacy_sha256='b' * 64)
        self.assertIs(got, sentinel)
        args, kwargs = fn.call_args
        self.assertEqual(args, ('out', 'full_sft'))
        self.assertEqual(kwargs['device'], 'cpu')
        self.assertEqual(kwargs['tokenizer_path'], 'tok')
        self.assertEqual(kwargs['hidden_size'], 16)
        self.assertFalse(kwargs['use_moe'])
        self.assertEqual(kwargs['expected_stage'], 'full_sft')
        self.assertTrue(kwargs['allow_legacy'])
        self.assertFalse(kwargs['strict'])
        self.assertTrue(kwargs['inference_rope_scaling'])
        self.assertFalse(kwargs['require_full_sft_for_chat'])
        self.assertEqual(kwargs['num_hidden_layers'], 1)
        self.assertEqual(kwargs['num_attention_heads'], 2)
        self.assertEqual(kwargs['num_key_value_heads'], 1)
        self.assertEqual(kwargs['expected_sha256'], 'a' * 64)
        self.assertEqual(kwargs['expected_legacy_sha256'], 'b' * 64)
        self.assertEqual(kwargs['default_tokenizer_path'], os.path.join(ROOT, 'model'))
        self.assertTrue(_same_bound_method(kwargs['tokenizer_factory'],
                                           AutoTokenizer.from_pretrained))
        self.assertIs(kwargs['config_factory'], WameedConfig)
        self.assertIs(kwargs['model_factory'], WameedForCausalLM)
        self.assertIs(kwargs['tokenizer_identity_fn'], tu.tokenizer_identity)
        self.assertIs(kwargs['resolve_weight_path_fn'], tu.resolve_weight_path)
        self.assertIs(kwargs['inspect_completion_record_fn'], tu.inspect_completion_record)
        self.assertIs(kwargs['ref_path_fn'], tu._ref_path)
        self.assertIs(kwargs['load_legacy_pinned_fn'], tu._load_legacy_pinned)
        self.assertIs(kwargs['sha256_file_fn'], tu.sha256_file)
        self.assertIs(kwargs['resume_error'], tu.ResumeError)
        self.assertIs(kwargs['resolve_special_ids_fn'], rr.resolve_special_ids)


class PointerSwitchLoadingTests(unittest.TestCase):
    def test_verified_a_loads_a_or_refuses_after_b_committed_in_both_modes(self):
        root = _tmp_dir(self)
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        vocab = len(tok)
        meta_a = rt_meta(stage='full_sft', session='sessA', E=1, B=2, hidden=16,
                         layers=1, heads=2, kv=1, weight='full_sft')
        out_dir, wpath, rpath, wobj_a, gid_a = _commit_publish(
            root, 'full_sft', meta_a, seed=11)
        res_disc = rr.resolve_native(out_dir, 'full_sft', hidden_size=None,
                                     expected_stage='full_sft')
        res_expl = rr.resolve_native(out_dir, 'full_sft', hidden_size=16,
                                     expected_stage='full_sft')
        self.assertTrue(res_disc.verified)
        self.assertTrue(res_expl.verified)
        sel_disc, sel_expl = res_disc.selection, res_expl.selection
        for sel in (sel_disc, sel_expl):
            self.assertEqual(sel.gid, gid_a)
            self.assertIn('.gen.%s.pth' % gid_a, os.path.basename(sel.weight_path))
            self.assertEqual(tu.sha256_file(sel.weight_path), sel.weight_sha256)

        meta_b = rt_meta(stage='full_sft', session='sessB', E=1, B=2, hidden=16,
                         layers=1, heads=2, kv=1, weight='full_sft')
        payload_b, _model_b = rt_pair(31, meta_b, 0, 2)
        wobj_b, rdata_b = payload_b
        gid_b, _ = tu.commit_generation(wpath, rpath, wobj_b, rdata_b,
                                        allow_new_session=True,
                                        expected_prev_gid=gid_a,
                                        expected_owner_session='sessA')
        tu.publish_final_output(wpath, rpath, meta_b, stage='full_sft',
                                session_id='sessB', expected_gid=gid_b)
        self.assertNotEqual(gid_b, gid_a)
        sha_b = tu.sha256_file(wpath)
        for sel in (sel_disc, sel_expl):
            self.assertNotEqual(sel.weight_sha256, sha_b)
            self.assertTrue(os.path.exists(sel.weight_path))
        self.assertEqual(tu.sha256_file(wpath), tu.sha256_file(
            os.path.join(out_dir, 'full_sft_16.gen.%s.pth' % gid_b)))

        # Both selection modes bind A; the real loader must load A's verified bytes
        # from A's generation members and report A even though the pointer is B.
        for mode, sel in (('discovered', sel_disc), ('explicit', sel_expl)):
            for loader in (
                    lambda s=sel: tu.build_and_load_model(
                        _cfg(vocab), 'full_sft', out_dir, MODEL_DIR, 'cpu',
                        selection=s, expected_stage='full_sft'),
                    lambda s=sel: _direct_build(
                        _cfg(vocab), 'full_sft', out_dir, MODEL_DIR, 'cpu',
                        selection=s, expected_stage='full_sft')):
                model, _tok, info = loader()
                sd = model.state_dict()
                self.assertEqual(set(sd), set(wobj_a))
                for k, v in sd.items():
                    self.assertTrue(torch.equal(v, wobj_a[k].to(v.dtype)), (mode, k))
                self.assertNotEqual(tu.sha256_file(info['weight_path']), sha_b)
                self.assertEqual(info['weight_path'], sel.weight_path)
                self.assertEqual(info['weight_sha256'], sel.weight_sha256)
                self.assertIs(info['selection'], sel)

        # The native loader resolves once; a request that verified A keeps A's immutable
        # selection and also refuses if A's bound bytes are altered or removed.
        stale = {'discovered': res_disc, 'explicit': res_expl}
        for mode, stale_res in stale.items():
            hidden = None if mode == 'discovered' else 16
            with mock.patch.object(resolution, 'resolve_native', return_value=stale_res):
                for loader in (
                        lambda h=hidden: rr.load_verified_native(
                            out_dir, 'full_sft', hidden_size=h, tokenizer_path=MODEL_DIR,
                            expected_stage='full_sft'),
                        lambda h=hidden: _direct_native(
                            out_dir, 'full_sft', hidden_size=h, tokenizer_path=MODEL_DIR,
                            expected_stage='full_sft')):
                    model, _tok, info = loader()
                    sd = model.state_dict()
                    for k, v in sd.items():
                        self.assertTrue(torch.equal(v, wobj_a[k].to(v.dtype)), (mode, k))
                    self.assertTrue(info['verified'])
                    self.assertEqual(info['weight_path'], stale_res.weight_path)
                    self.assertEqual(info['weight_sha256'], stale_res.selection.weight_sha256)
                    self.assertIs(info['selection'], stale_res.selection)
                    self.assertNotEqual(info['weight_sha256'], sha_b)

        a_member = sel_disc.weight_path
        with open(a_member, 'wb') as fh:
            fh.write(b'tampered-a-member')
        with mock.patch.object(resolution, 'resolve_native',
                               return_value=res_disc):
            with self.assertRaises(rr.ResolutionError) as ctx:
                rr.load_verified_native(out_dir, 'full_sft', hidden_size=None,
                                        tokenizer_path=MODEL_DIR,
                                        expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, resolution.E_MIXED)
        self.assertIn('certified generation changed after verification', ctx.exception.msg)
        with mock.patch.object(resolution, 'resolve_native',
                               return_value=res_expl):
            with self.assertRaises(rr.ResolutionError) as ctx2:
                _direct_native(out_dir, 'full_sft', hidden_size=16,
                               tokenizer_path=MODEL_DIR, expected_stage='full_sft')
        self.assertEqual(ctx2.exception.code, resolution.E_MIXED)
        for sel in (sel_disc, sel_expl):
            with self.assertRaises(tu.ResumeError) as ctx3:
                tu.build_and_load_model(_cfg(vocab), 'full_sft', out_dir, MODEL_DIR,
                                        'cpu', selection=sel, expected_stage='full_sft')
            self.assertEqual(ctx3.exception.code, 10)
            with self.assertRaises(tu.ResumeError) as ctx4:
                _direct_build(_cfg(vocab), 'full_sft', out_dir, MODEL_DIR, 'cpu',
                              selection=sel, expected_stage='full_sft')
            self.assertEqual(ctx4.exception.code, 10)

        os.remove(a_member)
        with mock.patch.object(resolution, 'resolve_native',
                               return_value=res_disc):
            with self.assertRaises(rr.ResolutionError) as ctx5:
                rr.load_verified_native(out_dir, 'full_sft', hidden_size=None,
                                        tokenizer_path=MODEL_DIR,
                                        expected_stage='full_sft')
        self.assertEqual(ctx5.exception.code, resolution.E_MIXED)
        self.assertIn('changed after verification', ctx5.exception.msg)
        with self.assertRaises(tu.ResumeError) as ctx6:
            tu.build_and_load_model(_cfg(vocab), 'full_sft', out_dir, MODEL_DIR,
                                    'cpu', selection=sel_disc,
                                    expected_stage='full_sft')
        self.assertEqual(ctx6.exception.code, 10)
        self.assertEqual(tu.sha256_file(wpath), sha_b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
