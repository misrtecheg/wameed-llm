"""Focused tests for the extracted runtime loading resolution module."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.runtime_resolution as rr
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig
from wameed.runtime.loading import resolution


def _meta(**overrides):
    meta = {
        'hidden_size': 16, 'num_hidden_layers': 2, 'vocab_size': 64,
        'num_attention_heads': 2, 'num_key_value_heads': 1, 'use_moe': False,
        'tokenizer_identity_sha256': 'a' * 64,
    }
    meta.update(overrides)
    return meta


class _Selection:
    def __init__(self, meta, sha='b' * 64, weight_path='out/w_16.pth', resume_path='ckp/w_16_resume.pth'):
        self.run_meta = meta
        self.weight_sha256 = sha
        self.weight_path = weight_path
        self.resume_path = resume_path


def _record(state='valid', selection=None, reason=''):
    return SimpleNamespace(state=state, selection=selection, reason=reason,
                           record={'stage': 'full_sft'} if selection is not None else None)


class LoadingResolutionDelegationTests(unittest.TestCase):
    def test_shared_types_and_stage_mapping_delegate(self):
        self.assertIs(rr.ResolutionError, resolution.ResolutionError)
        self.assertIs(rr.Resolved, resolution.Resolved)
        self.assertEqual(rr.STAGES, resolution.STAGES)
        self.assertEqual(rr.DOCUMENTED_EXPERIMENT, resolution.DOCUMENTED_EXPERIMENT)
        self.assertEqual(resolution.stage_for_task_mode('auto'), None)
        self.assertEqual(resolution.stage_for_task_mode('chat'), 'full_sft')
        self.assertEqual(resolution.stage_for_task_mode('pretrain'), 'pretrain')
        self.assertEqual(resolution.stage_for_task_mode('raw'), 'pretrain')
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.stage_for_task_mode('bogus')
        self.assertEqual(ctx.exception.code, resolution.E_DIMS)
        self.assertIs(type(ctx.exception), resolution.ResolutionError)

    def test_legacy_resolve_native_injects_current_services(self):
        sentinel = object()
        with mock.patch.object(resolution, 'resolve_native', return_value=sentinel) as fn:
            result = rr.resolve_native('out', 'full_sft', hidden_size=16, use_moe=False,
                                       expected_stage='full_sft', allow_legacy=True,
                                       expected_sha256='a' * 64,
                                       expected_legacy_sha256='a' * 64)
        self.assertIs(result, sentinel)
        args, kwargs = fn.call_args
        self.assertEqual(args, ('out', 'full_sft'))
        self.assertEqual(kwargs['hidden_size'], 16)
        self.assertIs(kwargs['resolve_weight_path'], tu.resolve_weight_path)
        self.assertIs(kwargs['inspect_completion_record'], tu.inspect_completion_record)
        self.assertIs(kwargs['ref_path'], tu._ref_path)
        self.assertIs(kwargs['sha256_file'], tu.sha256_file)

    def test_legacy_helpers_delegate_to_package(self):
        with mock.patch.object(resolution, 'paths_for', return_value=('w', 'r')) as fn:
            self.assertEqual(rr.paths_for('out', 'w', 16, True), ('w', 'r'))
        self.assertIs(fn.call_args.kwargs['resolve_weight_path'], tu.resolve_weight_path)
        with mock.patch.object(resolution, 'discover_verified', return_value=(None, None)) as fn:
            self.assertEqual(rr.discover_verified('out', 'w', 'pretrain'), (None, None))
        self.assertIs(fn.call_args.kwargs['inspect_completion_record'],
                      tu.inspect_completion_record)
        with mock.patch.object(resolution, 'config_from_record', return_value='cfg') as fn:
            self.assertEqual(rr.config_from_record(_meta(), True), 'cfg')
        self.assertIs(fn.call_args.kwargs['config_factory'], WameedConfig)
        self.assertIs(rr.validate_run_meta, resolution.validate_run_meta)
        self.assertIs(rr.Resolved, resolution.Resolved)


class LoadingResolutionDirectTests(unittest.TestCase):
    def test_discovered_selection_uses_injected_record_inspection(self):
        meta = _meta()
        sel = _Selection(meta)
        seen = []

        def inspect(cand, expected_stage=None):
            seen.append((cand, expected_stage))
            return _record('valid', sel)

        with tempfile.TemporaryDirectory() as out:
            open(os.path.join(out, 'full_sft_16.pth'), 'wb').close()
            res = resolution.resolve_native(
                out, 'full_sft', hidden_size=None, expected_stage='full_sft',
                expected_sha256=sel.weight_sha256,
                resolve_weight_path=lambda *a: self.fail('not used'),
                inspect_completion_record=inspect,
                ref_path=lambda p: self.fail('not used'),
                sha256_file=lambda p: self.fail('not used'))
        self.assertTrue(res.verified)
        self.assertEqual(res.state, 'valid')
        self.assertIs(res.selection, sel)
        self.assertEqual(seen, [(os.path.join(out, 'full_sft_16.pth'), 'full_sft')])

    def test_explicit_selection_checks_dims_dense_moe_and_errors(self):
        meta = _meta()
        sel = _Selection(meta)
        calls = []

        def resolve_weight_path(save_dir, weight, hidden, use_moe):
            calls.append((save_dir, weight, hidden, use_moe))
            return os.path.join(save_dir, '%s_%d%s.pth' % (weight, hidden, '_moe' if use_moe else ''))

        def inspect(cand, expected_stage=None):
            if cand.endswith('_moe.pth'):
                return _record('absent')
            return _record('valid', sel)

        res = resolution.resolve_native(
            'out', 'full_sft', hidden_size=16, expected_stage='full_sft',
            resolve_weight_path=resolve_weight_path,
            inspect_completion_record=inspect,
            ref_path=lambda p: p + '.genref.json',
            sha256_file=lambda p: '0' * 64)
        self.assertTrue(res.verified)
        self.assertEqual(calls, [('out', 'full_sft', 16, False), ('out', 'full_sft', 16, True)])
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_native(
                'out', 'full_sft', hidden_size=16, use_moe=True, expected_stage='full_sft',
                resolve_weight_path=resolve_weight_path,
                inspect_completion_record=inspect,
                ref_path=lambda p: p + '.genref.json',
                sha256_file=lambda p: '0' * 64)
        self.assertEqual(ctx.exception.code, resolution.E_DIMS)
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_native(
                'out', 'full_sft', hidden_size=16, expected_stage='full_sft',
                resolve_weight_path=resolve_weight_path,
                inspect_completion_record=lambda cand, expected_stage=None: _record(
                    'valid', _Selection(_meta(use_moe=cand.endswith('_moe.pth')),
                                        weight_path=cand)),
                ref_path=lambda p: p + '.genref.json',
                sha256_file=lambda p: '0' * 64)
        self.assertEqual(ctx.exception.code, resolution.E_MIXED)
        self.assertIn('both dense and MoE', ctx.exception.msg)
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_native(
                'out', 'full_sft', hidden_size=32, expected_stage='full_sft',
                resolve_weight_path=resolve_weight_path,
                inspect_completion_record=lambda cand, expected_stage=None: _record('valid', sel),
                ref_path=lambda p: p + '.genref.json',
                sha256_file=lambda p: '0' * 64)
        self.assertEqual(ctx.exception.code, resolution.E_DIMS)

    def test_legacy_raw_requires_digest_and_uses_injected_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'pretrain_16.pth')
            with open(path, 'wb') as fh:
                fh.write(b'legacy-bytes')
            digest = 'c' * 64
            hashed = []

            def sha(path_arg):
                hashed.append(path_arg)
                return digest

            kwargs = dict(
                resolve_weight_path=lambda save_dir, weight, hidden, use_moe: os.path.join(tmp, '%s_%d.pth' % (weight, hidden)),
                inspect_completion_record=lambda cand, expected_stage=None: _record('absent'),
                ref_path=lambda p: p + '.genref.json',
                sha256_file=sha)
            with self.assertRaises(resolution.ResolutionError) as ctx:
                resolution.resolve_native(tmp, 'pretrain', hidden_size=16, expected_stage='pretrain',
                                          allow_legacy=True, **kwargs)
            self.assertEqual(ctx.exception.code, resolution.E_INVALID)
            res = resolution.resolve_native(tmp, 'pretrain', hidden_size=16, expected_stage='pretrain',
                                            allow_legacy=True, expected_sha256=digest, **kwargs)
            self.assertEqual(res.state, 'legacy')
            self.assertFalse(res.verified)
            self.assertEqual(res.legacy_sha256, digest)
            self.assertEqual(hashed, [path])

    def test_configuration_conflict_checks_and_legacy_config(self):
        captured = {}

        def config_factory(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(**kwargs)

        meta = _meta()
        cfg = resolution.resolve_verified_config(
            meta, 64, 'a' * 64, inference_rope_scaling=True, config_factory=config_factory,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
        self.assertEqual((cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size),
                         (16, 2, 64))
        self.assertTrue(captured['inference_rope_scaling'])
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_verified_config(meta, 64, 'a' * 64,
                                               config_factory=config_factory,
                                               num_hidden_layers=3)
        self.assertEqual(ctx.exception.code, resolution.E_DIMS)
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_verified_config(meta, 65, 'a' * 64, config_factory=config_factory)
        self.assertEqual(ctx.exception.code, resolution.E_DIMS)
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_verified_config(_meta(tokenizer_identity_sha256=''), 64,
                                               'a' * 64, config_factory=config_factory)
        self.assertEqual(ctx.exception.code, resolution.E_MIXED)
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_verified_config(meta, 64, 'd' * 64,
                                               config_factory=config_factory)
        self.assertEqual(ctx.exception.code, resolution.E_MIXED)

        legacy = resolution.resolve_legacy_config(
            os.path.join('out', 'pretrain_16_moe.pth'), 'pretrain', 64, hidden_size=16,
            expected_stage='pretrain', config_factory=config_factory)
        self.assertEqual((legacy.hidden_size, legacy.use_moe, legacy.vocab_size,
                          legacy.num_hidden_layers), (16, True, 64, 6))
        with self.assertRaises(resolution.ResolutionError) as ctx:
            resolution.resolve_legacy_config(
                'out/full_sft_16.pth', 'full_sft', 64, hidden_size=16,
                expected_stage='full_sft', config_factory=config_factory)
        self.assertEqual(ctx.exception.code, resolution.E_MISSING)
        allowed = resolution.resolve_legacy_config(
            'out/full_sft_16.pth', 'full_sft', 64, hidden_size=16,
            expected_stage='full_sft', require_full_sft_for_chat=False,
            config_factory=config_factory)
        self.assertEqual(allowed.hidden_size, 16)


if __name__ == '__main__':
    unittest.main(verbosity=2)
