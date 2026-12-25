"""Mixin implementation for review correction Item 5 (Item5EntryPointTests)."""
import os
import json
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.review_corrections_support import (
    MODEL_DIR, PY, ROOT, real_tok,
    rec_weight_path, rt_meta, rt_model, sha,
)

TMP_ROOT = None


class _Item5EntryPointMixin:
    """Correction 5: actual runtime/export entry points, strict stages, legacy gating,
    cwd independence, conversion executable path and generation budgets."""

    @classmethod
    def setUpClass(cls):
        import contextlib
        import io
        cls._ctx = contextlib
        cls._io = io
        cls.tmp = tempfile.mkdtemp(prefix='i5_', dir=TMP_ROOT)
        cls.tok, cls.vocab, cls.ident = real_tok()
        cls.f384 = cls._make_fixture(
            os.path.join(cls.tmp, 'f384'), weight='full_sft', stage='full_sft',
            hidden=384, layers=6, heads=8, kv=4, seed=101)

    @classmethod
    def _cwd(cls, path):
        class _C:
            def __enter__(self_inner):
                self_inner.old = os.getcwd()
                os.chdir(path)
            def __exit__(self_inner, *exc):
                os.chdir(self_inner.old)
        return _C()

    @staticmethod
    def _new_dir(parent):
        return tempfile.mkdtemp(prefix='i5c_', dir=parent)

    @staticmethod
    def _make_fixture(root, weight='full_sft', stage='full_sft', hidden=16,
                      layers=2, heads=2, kv=1, seed=3, E=1, B=1):
        out_dir = os.path.join(root, 'out')
        ckp_dir = os.path.join(root, 'ckp')
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(ckp_dir, exist_ok=True)
        meta = rt_meta(stage=stage, session='sess-%s-%d-%s' % (weight, hidden, stage),
                       E=E, B=B, hidden=hidden, layers=layers, heads=heads, kv=kv,
                       weight=weight)
        model = rt_model(seed, hidden=hidden, layers=layers, heads=heads, kv=kv)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
        wpath = os.path.join(out_dir, '%s_%d.pth' % (weight, hidden))
        rpath = os.path.join(ckp_dir, '%s_%d_resume.pth' % (weight, hidden))
        tu.commit_generation(wpath, rpath, wobj, rdata)
        tu.publish_final_output(wpath, rpath, meta, stage=stage,
                                session_id=meta['session_id'])
        return {'root': root, 'out': out_dir, 'ckp': ckp_dir, 'wpath': wpath,
                'rpath': rpath, 'meta': meta, 'seed': seed}

    def _legacy_weight(self, path, hidden=16, layers=2, heads=None, kv=None, seed=9):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.manual_seed(seed)
        kwargs = {}
        if heads is not None:
            kwargs['num_attention_heads'] = heads
        if kv is not None:
            kwargs['num_key_value_heads'] = kv
        cfg = WameedConfig(hidden_size=hidden, num_hidden_layers=layers,
                           vocab_size=self.vocab, use_moe=False, **kwargs)
        model = WameedForCausalLM(cfg)
        tu.atomic_torch_save({k: v.detach().half().cpu()
                              for k, v in model.state_dict().items()}, path)
        return sha(path)

    def _quiet_init(self, module, args):
        with self._ctx.redirect_stdout(self._io.StringIO()):
            return module.init_model(args)

    def test_eval_llm_parser_discovers_384x6_root_and_scripts_and_defaults(self):
        import eval_llm as el
        parser = el.build_parser()
        defaults = parser.parse_args([])
        self.assertIsNone(defaults.hidden_size)
        self.assertIsNone(defaults.num_hidden_layers)
        self.assertIsNone(defaults.use_moe)
        self.assertEqual(defaults.task_mode, 'chat')
        self.assertEqual(int(defaults.allow_legacy), 0)
        with self._cwd(os.path.join(ROOT, 'scripts')):
            cwd_defaults = parser.parse_args([])
        self.assertEqual(os.path.normcase(os.path.abspath(cwd_defaults.load_from)),
                         os.path.normcase(MODEL_DIR))
        self.assertEqual(os.path.normcase(os.path.abspath(cwd_defaults.save_dir)),
                         os.path.normcase(os.path.join(ROOT, 'out')))
        self.assertEqual(os.path.normcase(os.path.abspath(defaults.load_from)),
                         os.path.normcase(MODEL_DIR))
        for cwd in (ROOT, os.path.join(ROOT, 'scripts')):
            args = parser.parse_args(['--save_dir', self.f384['out'],
                                      '--load_from', MODEL_DIR, '--device', 'cpu'])
            with self._cwd(cwd):
                model, _tok, info = self._quiet_init(el, args)
            self.assertEqual(model.config.hidden_size, 384)
            self.assertEqual(model.config.num_hidden_layers, 6)
            self.assertTrue(info['verified'])
            rec1 = json.load(open(tu._record_path(self.f384['wpath']), encoding='utf-8'))
            self.assertEqual(info['weight_path'],
                             rec_weight_path(self.f384['wpath'], rec1))
            self.assertEqual(info['weight_sha256'], rec1['files']['weight']['sha256'])

    def test_eval_llm_conflicts_missing_sft_custom_ambiguous_and_legacy(self):
        import eval_llm as el
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=5)
        parser = el.build_parser()

        def parse(out_dir, extra=None):
            return parser.parse_args(['--save_dir', out_dir, '--load_from', MODEL_DIR,
                                      '--device', 'cpu'] + list(extra or []))

        model, _tok, info = self._quiet_init(el, parse(fx['out']))
        self.assertEqual((model.config.hidden_size, model.config.num_hidden_layers),
                         (16, 2))
        self.assertTrue(info['verified'])
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(fx['out'], ['--num_hidden_layers', '3']))
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(fx['out'], ['--use_moe', '1']))
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(fx['out'], ['--hidden_size', '32']))
        self.assertEqual(ctx.exception.code, rr.E_MISSING)

        # missing full_sft never selects pretraining by itself
        pre = self._make_fixture(os.path.join(tmp, 'pre'), weight='pretrain',
                                 stage='pretrain', hidden=16, layers=2, heads=2,
                                 kv=1, seed=6)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(pre['out']))
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(pre['out'], ['--weight', 'pretrain']))
        # the pretraining record contradicts the required chat stage: refuse it
        # rather than coercing the record or falling back to another artifact
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        model, _tok, info = self._quiet_init(
            el, parse(pre['out'], ['--weight', 'pretrain', '--task_mode', 'pretrain']))
        self.assertTrue(info['verified'])
        self.assertEqual(model.config.hidden_size, 16)

        # custom weight names use the recorded stage, not the filename
        cust = self._make_fixture(os.path.join(tmp, 'cust'), weight='custom_chat',
                                  stage='full_sft', hidden=16, layers=2, heads=2,
                                  kv=1, seed=7)
        model, _tok, info = self._quiet_init(
            el, parse(cust['out'], ['--weight', 'custom_chat', '--task_mode', 'chat']))
        self.assertTrue(info['verified'])
        cust_raw = self._make_fixture(os.path.join(tmp, 'cust_raw'), weight='custom_raw',
                                      stage='pretrain', hidden=16, layers=2, heads=2,
                                      kv=1, seed=8)
        model, _tok, info = self._quiet_init(
            el, parse(cust_raw['out'], ['--weight', 'custom_raw',
                                        '--task_mode', 'pretrain']))
        self.assertTrue(info['verified'])

        # ambiguous records rejected; explicit size resolves
        amb = os.path.join(tmp, 'amb')
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=16,
                           layers=2, heads=2, kv=1, seed=9)
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=32,
                           layers=2, heads=2, kv=1, seed=10)
        amb_out = os.path.join(amb, 'out')
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(amb_out))
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        model, _tok, info = self._quiet_init(el, parse(amb_out, ['--hidden_size', '16']))
        self.assertEqual(model.config.hidden_size, 16)

        # unverified chat models are rejected even with opt-in + digest
        leg = os.path.join(tmp, 'leg')
        leg_out = os.path.join(leg, 'out')
        sha_chat = self._legacy_weight(os.path.join(leg_out, 'full_sft_16.pth'),
                                       hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(leg_out, ['--allow_legacy', '1',
                                                 '--legacy_sha256', sha_chat]))
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        # supported historical raw needs opt-in AND matching expected digest
        sha_raw = self._legacy_weight(os.path.join(leg_out, 'pretrain_16.pth'),
                                      hidden=16, layers=2, heads=8, kv=4)
        raw_base = ['--weight', 'pretrain', '--task_mode', 'pretrain',
                    '--hidden_size', '16', '--num_hidden_layers', '2']
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(leg_out, raw_base + ['--allow_legacy', '1']))
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        with self.assertRaises(rr.ResolutionError) as ctx:
            self._quiet_init(el, parse(leg_out, raw_base + [
                '--allow_legacy', '1', '--legacy_sha256', '0' * 64]))
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        model, _tok, info = self._quiet_init(el, parse(leg_out, raw_base + [
            '--allow_legacy', '1', '--legacy_sha256', sha_raw]))
        self.assertFalse(info['verified'])
        self.assertEqual(info['state'], 'legacy')
        self.assertEqual(info['weight_sha256'], sha_raw)
        self.assertEqual((model.config.hidden_size, model.config.num_hidden_layers,
                          model.config.num_attention_heads,
                          model.config.num_key_value_heads), (16,2,8,4))

    def test_eval_llm_main_runs_and_validates_generation_budget_and_lora(self):
        import eval_llm as el
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=21)
        base = ['--save_dir', fx['out'], '--load_from', MODEL_DIR, '--device', 'cpu',
                '--prompts', 'مرحبا', '--show_speed', '0', '--stop_at_sentence', '0']
        with self._ctx.redirect_stdout(self._io.StringIO()):
            el.main(base + ['--max_new_tokens', '1'])
        with self.assertRaises(rr.ResolutionError) as ctx:
            with self._ctx.redirect_stdout(self._io.StringIO()):
                el.main(base + ['--max_new_tokens', '0'])
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # adapter uses the effective dimensions discovered from the record
        import model.model_lora as lora
        src = rt_model(21, hidden=16, layers=2, heads=2, kv=1)
        lora.apply_lora(src, rank=2)
        lora.save_lora(src, os.path.join(fx['out'], 'lora_identity_16.pth'))
        args = el.build_parser().parse_args(base + [
            '--max_new_tokens', '1', '--lora_weight', 'lora_identity', '--lora_rank', '2'])
        model, _tok, info = self._quiet_init(el, args)
        self.assertTrue(any(hasattr(m, 'lora') for m in model.modules()))
        self.assertEqual(model.config.hidden_size, 16)

    def test_server_and_toolcall_parsers_discover_384x6_and_main_offline(self):
        import scripts.serve_openai_api as srv
        import scripts.eval_toolcall as tc
        from unittest import mock
        for mod in (srv, tc):
            defaults = mod.build_parser().parse_args([])
            self.assertIsNone(defaults.hidden_size)
            self.assertIsNone(defaults.num_hidden_layers)
            self.assertIsNone(defaults.use_moe)
            self.assertEqual(defaults.task_mode, 'chat')
            self.assertEqual(os.path.normcase(os.path.abspath(defaults.load_from)),
                             os.path.normcase(MODEL_DIR))
            self.assertEqual(os.path.normcase(os.path.abspath(defaults.save_dir)),
                             os.path.normcase(os.path.join(ROOT, 'out')))
        # server main offline without opening a port: discovers 384x6 SFT fixture
        captured = {}
        orig_run = srv.uvicorn.run
        srv.uvicorn.run = lambda app_, **kw: captured.update(app=app_, **kw)
        try:
            with self._ctx.redirect_stdout(self._io.StringIO()):
                srv.main(['--save_dir', self.f384['out'], '--load_from', MODEL_DIR,
                          '--device', 'cpu'])
        finally:
            srv.uvicorn.run = orig_run
        self.assertIs(captured.get('app'), srv.app)
        self.assertEqual(captured.get('host'), '0.0.0.0')
        self.assertEqual(captured.get('port'), 8998)
        self.assertTrue(any(getattr(r, 'path', None) == '/v1/chat/completions'
                            for r in srv.app.routes))
        self.assertEqual(srv.model.config.hidden_size, 384)
        self.assertEqual(srv.model.config.num_hidden_layers, 6)
        self.assertEqual(srv.CHAT_STOP, [0, 2])
        # tool evaluator main offline from scripts directory: discovers 384x6
        tc_captured = {}
        orig_tc_init = tc.init_model

        def wrapped_init(args):
            out = orig_tc_init(args)
            tc_captured['res'] = out
            return out

        tc.init_model = wrapped_init
        orig_cases = tc.TEST_CASES
        tc.TEST_CASES = [{'prompt': 'احسب 2+2', 'tools': ['calculate_math']}]
        try:
            with self._cwd(os.path.join(ROOT, 'scripts')):
                with mock.patch('builtins.input', return_value='0'):
                    with self._ctx.redirect_stdout(self._io.StringIO()):
                        tc.main(['--backend', 'local', '--save_dir', self.f384['out'],
                                 '--load_from', MODEL_DIR, '--device', 'cpu',
                                 '--max_new_tokens', '1', '--temperature', '0.9',
                                 '--show_speed', '0'])
        finally:
            tc.init_model = orig_tc_init
            tc.TEST_CASES = orig_cases
        tm, _tt = tc_captured['res']
        self.assertEqual(tm.config.hidden_size, 384)
        self.assertEqual(tm.config.num_hidden_layers, 6)
        # client overrides preserved for API backend
        class _Completions:
            def __init__(self):
                self.kwargs = None
            def create(self, **kw):
                self.kwargs = kw
                return type('R', (), {'choices': [type('C', (), {'message':
                    type('M', (), {'content': 'done', 'tool_calls': None})()})()]})()
        class _Client:
            def __init__(self):
                self.chat = type('Chat', (), {'completions': _Completions()})()
        client = _Client()
        args = type('A', (), {'api_model': 'custom-model', 'temperature': 0.25,
                              'top_p': 0.75})()
        with self._ctx.redirect_stdout(self._io.StringIO()):
            content, calls = tc.chat_api(client, [{'role': 'user', 'content': 'x'}],
                                         [{'type': 'function'}], args, stream=False)
        self.assertEqual(content, 'done')
        self.assertIsNone(calls)
        kw = client.chat.completions.kwargs
        self.assertEqual(kw['model'], 'custom-model')
        self.assertEqual(kw['stream'], False)
        self.assertEqual(kw['max_tokens'], 8192)
        self.assertAlmostEqual(kw['temperature'], 0.25)
        self.assertAlmostEqual(kw['top_p'], 0.75)
        self.assertEqual(kw['messages'], [{'role': 'user', 'content': 'x'}])
        self.assertEqual(kw['tools'], [{'type': 'function'}])
        # tool evaluator does not send full_sft legacy requests to pretraining
        tiny = self._make_fixture(os.path.join(self._new_dir(self.tmp), 't'),
                                  weight='full_sft', stage='full_sft', hidden=16,
                                  layers=2, heads=2, kv=1, seed=22)
        for mod in (srv, tc):
            p = mod.build_parser()

            def parse(extra):
                return p.parse_args(['--save_dir', tiny['out'], '--load_from',
                                     MODEL_DIR, '--device', 'cpu'] + list(extra))

            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, parse(['--num_hidden_layers', '3']))
            self.assertEqual(ctx.exception.code, rr.E_DIMS)
            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, parse(['--use_moe', '1']))
            self.assertEqual(ctx.exception.code, rr.E_DIMS)
            loaded = self._quiet_init(mod, parse([]))
            self.assertEqual(loaded[0].config.hidden_size, 16)
            # missing SFT rejected, unverified chat rejected even with opt-in+digest
            pre = self._make_fixture(os.path.join(self._new_dir(self.tmp), 'p'),
                                     weight='pretrain', stage='pretrain', hidden=16,
                                     layers=2, heads=2, kv=1, seed=23)
            p_pre = mod.build_parser().parse_args([
                '--save_dir', pre['out'], '--load_from', MODEL_DIR, '--device', 'cpu'])
            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, p_pre)
            self.assertEqual(ctx.exception.code, rr.E_MISSING)
            leg = os.path.join(self._new_dir(self.tmp), 'leg')
            sha_leg = self._legacy_weight(os.path.join(leg, 'out', 'full_sft_16.pth'),
                                          hidden=16, layers=2, heads=2, kv=1)
            p_leg = mod.build_parser().parse_args([
                '--save_dir', os.path.join(leg, 'out'), '--load_from', MODEL_DIR,
                '--device', 'cpu', '--allow_legacy', '1',
                '--legacy_sha256', sha_leg])
            with self.assertRaises(rr.ResolutionError) as ctx:
                self._quiet_init(mod, p_leg)
            self.assertEqual(ctx.exception.code, rr.E_MISSING)

    def test_convert_main_executable_tiny_export_reload_legacy_and_transformers(self):
        import scripts.convert_model as cm
        import eval_llm as el
        from transformers import AutoModelForCausalLM
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=31)
        before = {p: open(p, 'rb').read() for p in
                  (fx['wpath'], fx['rpath'], tu._record_path(fx['wpath']))}
        script = os.path.join(ROOT, 'scripts', 'convert_model.py')
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        exports = []
        for idx, cwd in enumerate((ROOT, os.path.join(ROOT, 'scripts'))):
            exp = os.path.join(tmp, 'export_%d' % idx)
            p = subprocess.run([PY, '-B', script, '--save_dir', fx['out'],
                                '--weight', 'full_sft', '--output_dir', exp,
                                '--dtype', 'float32'], cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', timeout=300)
            self.assertEqual(p.returncode, 0, p.stdout)
            cfg = json.load(open(os.path.join(exp, 'config.json'), encoding='utf-8'))
            self.assertEqual(cfg['hidden_size'], 16)
            self.assertEqual(cfg['num_hidden_layers'], 2)
            self.assertEqual(cfg['num_attention_heads'], 2)
            self.assertEqual(cfg['num_key_value_heads'], 1)
            reloaded = AutoModelForCausalLM.from_pretrained(exp)
            self.assertEqual(reloaded.config.hidden_size, 16)
            out = reloaded(input_ids=torch.tensor([[1, 2, 3]]))
            self.assertEqual(out.logits.shape[-1], self.vocab)
            expected = rt_model(31, hidden=16, layers=2, heads=2, kv=1)
            sd = reloaded.state_dict()
            key = 'model.embed_tokens.weight'
            self.assertTrue(torch.equal(sd[key].float(),
                                        expected.state_dict()[key].half().float()),
                            'exported/reloaded embedding differs from certified fixture')
            exports.append(exp)
        for p, data in before.items():
            self.assertEqual(open(p, 'rb').read(), data, 'conversion mutated source %s' % p)
        # Transformers path in eval_llm still loads exported model
        t_args = type('A', (), {'load_from': exports[0], 'save_dir': fx['out'],
                                'weight': 'full_sft', 'lora_weight': 'None',
                                'lora_rank': 16, 'hidden_size': None,
                                'num_hidden_layers': None, 'use_moe': None,
                                'inference_rope_scaling': False, 'device': 'cpu'})()
        with self._ctx.redirect_stdout(self._io.StringIO()):
            lm, _tok, info = el.init_model(t_args)
        self.assertIsNone(info)
        self.assertEqual(lm.config.hidden_size, 16)
        # in-process main: conflicts, missing SFT, ambiguous, custom names, legacy raw
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', fx['out'], '--weight', 'full_sft', '--output_dir',
                     os.path.join(tmp, 'bad_layers'), '--num_hidden_layers', '3'])
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', fx['out'], '--weight', 'full_sft', '--output_dir',
                     os.path.join(tmp, 'bad_moe'), '--use_moe', '1'])
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        pre = self._make_fixture(os.path.join(tmp, 'pre'), weight='pretrain',
                                 stage='pretrain', hidden=16, layers=2, heads=2,
                                 kv=1, seed=32)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', pre['out'], '--weight', 'full_sft',
                     '--output_dir', os.path.join(tmp, 'miss_sft')])
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        cust = self._make_fixture(os.path.join(tmp, 'cust'), weight='custom_export',
                                  stage='full_sft', hidden=16, layers=2, heads=2,
                                  kv=1, seed=33)
        exp_custom = os.path.join(tmp, 'export_custom')
        cm.main(['--save_dir', cust['out'], '--weight', 'custom_export',
                 '--task_mode', 'chat', '--output_dir', exp_custom, '--dtype', 'float32'])
        self.assertTrue(os.path.exists(os.path.join(exp_custom, 'config.json')))
        amb = os.path.join(tmp, 'amb')
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=16,
                           layers=2, heads=2, kv=1, seed=34)
        self._make_fixture(amb, weight='full_sft', stage='full_sft', hidden=32,
                           layers=2, heads=2, kv=1, seed=35)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', os.path.join(amb, 'out'), '--weight', 'full_sft',
                     '--output_dir', os.path.join(tmp, 'amb_exp')])
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        leg = os.path.join(tmp, 'leg')
        leg_out = os.path.join(leg, 'out')
        sha_raw = self._legacy_weight(os.path.join(leg_out, 'pretrain_16.pth'),
                                      hidden=16, layers=2, heads=8, kv=4)
        base_leg = ['--save_dir', leg_out, '--weight', 'pretrain',
                    '--hidden_size', '16', '--num_hidden_layers', '2',
                    '--task_mode', 'pretrain', '--dtype', 'float32']
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(base_leg + ['--allow_legacy', '1', '--output_dir',
                                os.path.join(tmp, 'leg_nodigest')])
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(base_leg + ['--allow_legacy', '1', '--legacy_sha256', '0' * 64,
                                '--output_dir', os.path.join(tmp, 'leg_bad')])
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        exp_leg = os.path.join(tmp, 'leg_ok')
        cm.main(base_leg + ['--allow_legacy', '1', '--legacy_sha256', sha_raw,
                            '--output_dir', exp_leg])
        cfg = json.load(open(os.path.join(exp_leg, 'config.json'), encoding='utf-8'))
        self.assertEqual((cfg['hidden_size'], cfg['num_hidden_layers'],
                          cfg['num_attention_heads'], cfg['num_key_value_heads']),
                         (16, 2, 8, 4))
        sha_chat = self._legacy_weight(os.path.join(leg_out, 'full_sft_16.pth'),
                                       hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            cm.main(['--save_dir', leg_out, '--weight', 'full_sft',
                     '--hidden_size', '16', '--num_hidden_layers', '2',
                     '--task_mode', 'chat', '--allow_legacy', '1',
                     '--legacy_sha256', sha_chat, '--output_dir',
                     os.path.join(tmp, 'leg_chat')])
        self.assertEqual(ctx.exception.code, rr.E_MISSING)

    def test_understanding_main_generate_conflicts_legacy_and_score_only(self):
        import scripts.eval_understanding as eu
        from pathlib import Path
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=41)
        corpus = os.path.join(tmp, 'corpus')
        os.makedirs(corpus)
        with open(os.path.join(corpus, 'sft_real_arabic.jsonl'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال', 'response': 'جواب'},
                               ensure_ascii=False) + '\n')
        with open(os.path.join(corpus, 'eval_understanding.jsonl'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال مختلف', 'response': 'جواب'},
                               ensure_ascii=False) + '\n')
        with open(os.path.join(corpus, 'eval_understanding.provenance.jsonl'),
                  'w', encoding='utf-8') as f:
            f.write(json.dumps({'category': 'fact', 'fact_id': 'f1'}) + '\n')
        out1 = os.path.join(tmp, 'scores_tiny')
        with self._ctx.redirect_stdout(self._io.StringIO()):
            eu.main(['--checkpoint', fx['wpath'], '--output-dir', out1,
                     '--corpus-dir', corpus, '--max-new-tokens', '1'])
        self.assertTrue(os.path.exists(os.path.join(out1, 'scores.json')))
        self.assertTrue(os.path.exists(os.path.join(out1, 'sft_fit_predictions.jsonl')))
        out384 = os.path.join(tmp, 'scores_384')
        with self._ctx.redirect_stdout(self._io.StringIO()):
            eu.main(['--checkpoint', self.f384['wpath'], '--output-dir', out384,
                     '--corpus-dir', corpus, '--max-new-tokens', '1'])
        self.assertTrue(os.path.exists(os.path.join(out384, 'scores.json')))
        self.assertEqual(json.load(open(os.path.join(out384, 'scores.json'),
                                        encoding='utf-8'))['sft_fit']['count'], 1)
        # explicit conflicting dims rejected against filename/record
        with self.assertRaises(rr.ResolutionError) as ctx:
            eu.generate(Path(fx['wpath']), [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_bad_layers', 1, 16, 3)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            eu.generate(Path(fx['wpath']), [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_bad_hidden', 1, 32, 2)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # legacy/unverified chat rejected even with opt-in + digest
        leg = os.path.join(tmp, 'leg')
        sha_leg = self._legacy_weight(os.path.join(leg, 'out', 'full_sft_16.pth'),
                                      hidden=16, layers=6, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            eu.generate(Path(leg) / 'out' / 'full_sft_16.pth',
                        [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_leg', 1, None, None,
                        allow_legacy=True, expected_legacy_sha256=sha_leg)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        # score-only through main stays model-free (no torch/runtime import)
        sft_pred = os.path.join(tmp, 'sft_preds.jsonl')
        held_pred = os.path.join(tmp, 'held_preds.jsonl')
        with open(sft_pred, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال', 'prediction': 'جواب'},
                               ensure_ascii=False) + '\n')
        with open(held_pred, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'instruction': 'سؤال مختلف', 'prediction': 'جواب'},
                               ensure_ascii=False) + '\n')
        out_score = os.path.join(tmp, 'scores_only')
        code = (
            'import sys\n'
            'sys.path.insert(0, %r)\n'
            'import scripts.eval_understanding as eu\n'
            'eu.main(["--score-only", "--sft-predictions", %r, "--held-predictions", %r,\n'
            '         "--output-dir", %r, "--corpus-dir", %r])\n'
            'assert "torch" not in sys.modules, "score-only imported torch"\n'
            'assert "trainer.runtime_resolution" not in sys.modules\n'
        ) % (ROOT, sft_pred, held_pred, out_score, corpus)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        p = subprocess.run([PY, '-B', '-c', code], cwd=ROOT, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertTrue(os.path.exists(os.path.join(out_score, 'scores.json')))

    def test_resolve_native_legacy_digest_stage_and_moe_conflicts(self):
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=51)
        rec = json.load(open(tu._record_path(fx['wpath']), encoding='utf-8'))
        wsha = rec['files']['weight']['sha256']
        # dense fixture with explicit conflicting MoE must be rejected, discovered or explicit
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(fx['out'], 'full_sft', hidden_size=None,
                              use_moe=True, expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                              use_moe=True, expected_stage='full_sft')
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        # unspecified use_moe and omitted hidden discover the single certified fixture
        res = rr.resolve_native(fx['out'], 'full_sft', hidden_size=None,
                                expected_stage='full_sft')
        self.assertTrue(res.verified)
        self.assertEqual(res.selection.weight_sha256, wsha)
        # independently supplied expected digest must agree for a verified generation
        res_ok = rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                                   use_moe=False, expected_stage='full_sft',
                                   expected_sha256=wsha)
        self.assertTrue(res_ok.verified)
        self.assertEqual(res_ok.selection.weight_sha256, wsha)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                              use_moe=False, expected_stage='full_sft',
                              expected_sha256='0' * 64)
        self.assertEqual(ctx.exception.code, rr.E_MIXED)

        # historical raw weight: opt-in AND expected digest required, digest verified
        leg = os.path.join(tmp, 'leg')
        leg_out = os.path.join(leg, 'out')
        sha_raw = self._legacy_weight(os.path.join(leg_out, 'pretrain_16.pth'),
                                      hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'pretrain', hidden_size=16, use_moe=False,
                              expected_stage='pretrain', allow_legacy=True)
        self.assertEqual(ctx.exception.code, rr.E_INVALID)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'pretrain', hidden_size=16, use_moe=False,
                              expected_stage='pretrain', allow_legacy=True,
                              expected_legacy_sha256='0' * 64)
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        lres = rr.resolve_native(leg_out, 'pretrain', hidden_size=16, use_moe=False,
                                 expected_stage='pretrain', allow_legacy=True,
                                 expected_legacy_sha256=sha_raw)
        self.assertEqual(lres.state, 'legacy')
        self.assertFalse(lres.verified)
        self.assertEqual(lres.legacy_sha256, sha_raw)
        # unknown hidden size can never resolve a legacy file
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'pretrain', hidden_size=None,
                              expected_stage='pretrain', allow_legacy=True,
                              expected_legacy_sha256=sha_raw)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        lm, _tok, info = rr.load_verified_native(
            leg_out, 'pretrain', tokenizer_path=MODEL_DIR, hidden_size=16,
            num_hidden_layers=2, expected_stage='pretrain', allow_legacy=True,
            expected_legacy_sha256=sha_raw)
        self.assertFalse(info['verified'])
        self.assertEqual(info['state'], 'legacy')
        self.assertEqual(info['weight_sha256'], sha_raw)
        self.assertEqual((lm.config.hidden_size, lm.config.num_hidden_layers,
                          lm.config.num_attention_heads,
                          lm.config.num_key_value_heads), (16, 2, 8, 4))
        # a custom raw target keeps the explicit pretrain stage
        sha_custom = self._legacy_weight(os.path.join(leg_out, 'custom_raw_16.pth'),
                                         hidden=16, layers=2, heads=8, kv=4)
        cres = rr.resolve_native(leg_out, 'custom_raw', hidden_size=16,
                                 use_moe=False, expected_stage='pretrain',
                                 allow_legacy=True,
                                 expected_legacy_sha256=sha_custom)
        self.assertEqual(cres.state, 'legacy')
        self.assertEqual(cres.legacy_sha256, sha_custom)
        # unverified chat weights are refused even with opt-in AND matching digest
        sha_chat = self._legacy_weight(os.path.join(leg_out, 'full_sft_16.pth'),
                                       hidden=16, layers=2, heads=8, kv=4)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.resolve_native(leg_out, 'full_sft', hidden_size=16, use_moe=False,
                              expected_stage='full_sft', allow_legacy=True,
                              expected_legacy_sha256=sha_chat)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.load_verified_native(leg_out, 'full_sft', tokenizer_path=MODEL_DIR,
                                    hidden_size=16, num_hidden_layers=2,
                                    expected_stage='full_sft', allow_legacy=True,
                                    expected_legacy_sha256=sha_chat)
        self.assertEqual(ctx.exception.code, rr.E_MISSING)
        # a verified record still wins when legacy opt-in is passed
        vres = rr.resolve_native(fx['out'], 'full_sft', hidden_size=16,
                                 use_moe=False, expected_stage='full_sft',
                                 allow_legacy=True, expected_sha256=wsha)
        self.assertTrue(vres.verified)
        self.assertEqual(vres.selection.weight_sha256, wsha)

    def test_prompt_and_generation_budget_validation_without_truncation(self):
        import scripts.serve_openai_api as srv
        import scripts.eval_toolcall as tc
        import scripts.eval_understanding as eu
        import eval_llm as el
        from pathlib import Path
        from fastapi import HTTPException
        # helper rejects prompt overflow and invalid budgets instead of truncating
        tok = self.tok
        text = 'هذه رسالة طويلة لاختبار ميزانية التوليد'
        plen = len(tok(text).input_ids)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.prepare_generation_inputs(tok, text, 2,
                                         max_position_embeddings=plen + 1)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.prepare_generation_inputs(tok, text, 1,
                                         max_position_embeddings=plen - 1)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.prepare_generation_inputs(tok, text, 0,
                                         max_position_embeddings=plen + 10)
        self.assertEqual(ctx.exception.code, rr.E_DIMS)
        enc = rr.prepare_generation_inputs(tok, 'مرحبا', 2,
                                           max_position_embeddings=plen + 10)
        self.assertEqual(enc.input_ids.shape[0], 1)
        # consumer sources no longer silently truncate runtime prompts
        for rel in ('eval_llm.py', 'scripts/serve_openai_api.py',
                    'scripts/eval_toolcall.py', 'scripts/web_demo.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertNotIn('truncation=True', src, rel)
        # eval_llm main rejects a zero generation budget
        tmp = self._new_dir(self.tmp)
        fx = self._make_fixture(os.path.join(tmp, 'tiny'), weight='full_sft',
                                stage='full_sft', hidden=16, layers=2, heads=2,
                                kv=1, seed=61)
        with self.assertRaises(rr.ResolutionError):
            with self._ctx.redirect_stdout(self._io.StringIO()):
                el.main(['--save_dir', fx['out'], '--load_from', MODEL_DIR,
                         '--device', 'cpu', '--prompts', 'مرحبا',
                         '--max_new_tokens', '0', '--show_speed', '0',
                         '--stop_at_sentence', '0'])
        # eval_understanding generate rejects zero budget before writing predictions
        with self.assertRaises(rr.ResolutionError):
            eu.generate(Path(fx['wpath']), [('t', [{'instruction': 'hi'}])],
                        Path(tmp) / 'pred_budget', 0, None, None)
        # serve stream/nonstream and toolcall reject prompt+max beyond context
        messages = [{'role': 'user', 'content': 'مرحبا'}]
        # overflow fixture uses the same corrected shared formatter the server/tool consumers use
        prompt = rr.format_chat_input(tok, messages, open_thinking=False)
        p_len = len(tok(prompt).input_ids)
        small = WameedForCausalLM(WameedConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=self.vocab, use_moe=False))
        small.config.max_position_embeddings = p_len + 1
        srv.device = 'cpu'
        srv.tokenizer = tok
        srv.model = small
        srv.CHAT_STOP = [0, 2]
        chunks = list(srv.generate_stream_response(messages, 0.0, 1.0, 2, None, False))
        self.assertTrue(any('"error"' in c for c in chunks),
                        'stream must reject overflow instead of truncating: %r' % (chunks,))
        req = srv.ChatRequest(model='wameed', messages=messages, stream=False,
                              temperature=0.0, max_tokens=2)
        with self.assertRaises(HTTPException) as ctx:
            srv.chat_completions(req)
        self.assertEqual(ctx.exception.status_code, 500)
        tc_tools = None
        tools_prompt = rr.format_chat_input(tok, messages, tools=tc_tools,
                                            open_thinking=False)
        tc_plen = len(tok(tools_prompt).input_ids)
        small.config.max_position_embeddings = tc_plen + 1
        args = type('A', (), {'max_new_tokens': 2, 'temperature': 0.0,
                              'top_p': 1.0, 'device': 'cpu', 'show_speed': 0})()
        with self.assertRaises(rr.ResolutionError):
            tc.generate(small, tok, messages, tc_tools, args)
