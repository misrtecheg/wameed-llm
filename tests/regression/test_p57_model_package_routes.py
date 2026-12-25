"""P5.7.1 contracts for package routes and standalone export provenance."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoModelForCausalLM
from transformers.activations import ACT2FN

from model.model_wameed import WameedConfig, WameedForCausalLM
from wameed.model.causal_lm import build_causal_lm, causal_lm_forward
from wameed.model.config import init_wameed_config
from wameed.model.layers import set_activation_lookup

IDS = torch.tensor([[1, 5, 7, 9, 11, 13]])
LABELS = torch.tensor([[5, 7, 9, 11, 13, -100]])
MASK = torch.ones(1, 6, dtype=torch.long)


def norm_text(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read().replace('\r\n', '\n')


def core_kwargs(tie_word_embeddings=True):
    return {
        'hidden_size': 16, 'num_hidden_layers': 2, 'vocab_size': 48,
        'num_attention_heads': 4, 'num_key_value_heads': 2,
        'intermediate_size': 32, 'max_position_embeddings': 32,
        'tie_word_embeddings': tie_word_embeddings,
    }


class PackageRouteTests(unittest.TestCase):
    def setUp(self):
        set_activation_lookup(ACT2FN.__getitem__)

    def test_core_imports_without_transformers_and_initializer_is_light(self):
        script = (
            "import json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import wameed.model\n"
            "res = {'after_init': sorted(k for k in ('torch', 'transformers') "
            "if k in sys.modules)}\n"
            "from wameed.model.config import MODEL_TYPE, init_wameed_config\n"
            "from wameed.model.layers import RMSNorm, Attention, FeedForward, MOEFeedForward\n"
            "from wameed.model.transformer import WameedBlock, WameedModel\n"
            "from wameed.model.causal_lm import build_causal_lm, causal_lm_forward, shifted_cross_entropy\n"
            "from wameed.model.generation import generate\n"
            "res['transformers'] = 'transformers' in sys.modules\n"
            "res['model_type'] = MODEL_TYPE\n"
            "print(json.dumps(res))\n"
        )
        env = {k: v for k, v in os.environ.items()
               if k not in ('PYTHONPATH', 'PYTHONHOME')}
        env.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'PYTHONIOENCODING': 'utf-8'})
        proc = subprocess.run(
            [sys.executable, '-I', '-B', '-c', script, ROOT],
            cwd=tempfile.gettempdir(), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = __import__('json').loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(result['after_init'], [])
        self.assertFalse(result['transformers'])
        self.assertEqual(result['model_type'], 'wameed')

    def _assert_route_pair(self, tie_word_embeddings, seed):
        cfg = WameedConfig(**core_kwargs(tie_word_embeddings))
        torch.manual_seed(seed)
        legacy = WameedForCausalLM(cfg).eval()
        with torch.no_grad():
            legacy_out = legacy(IDS, labels=LABELS)
            legacy_kept = legacy(IDS, logits_to_keep=2)
            legacy_slice = legacy(IDS, logits_to_keep=slice(1, 4))
        state = legacy.state_dict()

        fresh = WameedForCausalLM(cfg).eval()
        result = fresh.load_state_dict(state, strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertEqual(list(fresh.state_dict()), list(state))
        for name, tensor in state.items():
            loaded = fresh.state_dict()[name]
            self.assertEqual(tuple(loaded.shape), tuple(tensor.shape), name)
            self.assertEqual(loaded.dtype, tensor.dtype, name)
        self.assertEqual(fresh.lm_head.weight is fresh.model.embed_tokens.weight,
                         tie_word_embeddings)
        with torch.no_grad():
            fresh_out = fresh(IDS, labels=LABELS)
        self.assertTrue(torch.equal(fresh_out.logits, legacy_out.logits))
        self.assertTrue(torch.equal(fresh_out.loss, legacy_out.loss))

        ns = SimpleNamespace()
        init_wameed_config(ns, **core_kwargs(tie_word_embeddings))
        package_model, head = build_causal_lm(ns)
        self.assertEqual(package_model.embed_tokens.weight is head.weight,
                         tie_word_embeddings)
        model_state = {k[len('model.'):]: v for k, v in state.items()
                       if k.startswith('model.')}
        head_state = {'weight': state['lm_head.weight']}
        self.assertEqual(set(model_state), set(package_model.state_dict()))
        self.assertEqual(set(head_state), set(head.state_dict()))
        package_model.load_state_dict(model_state, strict=True)
        head.load_state_dict(head_state, strict=True)
        self.assertEqual(package_model.embed_tokens.weight is head.weight,
                         tie_word_embeddings)
        with torch.no_grad():
            package_out = causal_lm_forward(package_model, head, IDS, labels=LABELS)
            package_kept = causal_lm_forward(
                package_model, head, IDS, logits_to_keep=2)
            package_slice = causal_lm_forward(
                package_model, head, IDS, logits_to_keep=slice(1, 4))
        self.assertTrue(torch.equal(package_out.logits, legacy_out.logits))
        self.assertTrue(torch.equal(package_out.hidden_states,
                                    legacy_out.hidden_states))
        self.assertTrue(torch.equal(package_out.loss, legacy_out.loss))
        self.assertEqual(package_out.past_key_values, [None, None])
        self.assertTrue(torch.equal(package_kept.logits, legacy_kept.logits))
        self.assertTrue(torch.equal(package_slice.logits, legacy_slice.logits))

    def test_strict_roundtrips_and_package_equivalence_tied_and_untied(self):
        self._assert_route_pair(True, 1234)
        self._assert_route_pair(False, 1240)

    def test_package_route_moe_aux_loss_and_gradients_are_exact(self):
        kwargs = core_kwargs(True)
        kwargs.update({
            'use_moe': True, 'moe_intermediate_size': 24, 'num_experts': 4,
            'num_experts_per_tok': 2, 'router_aux_loss_coef': 0.05,
            'flash_attn': True,
        })
        cfg = WameedConfig(**kwargs)
        torch.manual_seed(2025)
        legacy = WameedForCausalLM(cfg).train()
        torch.manual_seed(3025)
        legacy_out = legacy(IDS, attention_mask=MASK, labels=LABELS)
        legacy_out.loss.backward()
        legacy_grads = {n: p.grad for n, p in legacy.named_parameters()
                        if p.grad is not None}

        ns = SimpleNamespace()
        init_wameed_config(ns, **kwargs)
        torch.manual_seed(999)
        pm, head = build_causal_lm(ns)
        state = legacy.state_dict()
        pm.load_state_dict({k[len('model.'):]: v for k, v in state.items()
                            if k.startswith('model.')}, strict=True)
        head.load_state_dict({'weight': state['lm_head.weight']}, strict=True)
        pm.train()
        torch.manual_seed(3025)
        package_out = causal_lm_forward(
            pm, head, IDS, attention_mask=MASK, labels=LABELS)
        package_out.loss.backward()
        package_grads = {n: p.grad for n, p in pm.named_parameters()
                         if p.grad is not None}

        self.assertTrue(torch.equal(package_out.logits, legacy_out.logits))
        self.assertTrue(torch.equal(package_out.loss, legacy_out.loss))
        self.assertTrue(torch.equal(package_out.aux_loss, legacy_out.aux_loss))
        self.assertEqual(set(package_grads),
                         {n[len('model.'):] for n in legacy_grads})
        for name, grad in package_grads.items():
            self.assertTrue(torch.equal(grad, legacy_grads['model.' + name]), name)
        self.assertEqual(head.weight.grad is pm.embed_tokens.weight.grad, True)

    def test_exported_sources_are_canonical_and_strict_reload(self):
        work = tempfile.mkdtemp(prefix='wameed_p57_routes_')
        self.addCleanup(shutil.rmtree, work, True)
        export_dir = os.path.join(work, 'export')
        cfg = WameedConfig(**core_kwargs(True))
        torch.manual_seed(11)
        model = WameedForCausalLM(cfg).eval()
        had_cfg = hasattr(WameedConfig, '_auto_class')
        old_cfg = getattr(WameedConfig, '_auto_class', None)
        had_lm = hasattr(WameedForCausalLM, '_auto_class')
        old_lm = getattr(WameedForCausalLM, '_auto_class', None)
        try:
            WameedConfig.register_for_auto_class()
            WameedForCausalLM.register_for_auto_class('AutoModelForCausalLM')
            model.save_pretrained(export_dir, safe_serialization=False)
        finally:
            if had_cfg:
                WameedConfig._auto_class = old_cfg
            elif hasattr(WameedConfig, '_auto_class'):
                delattr(WameedConfig, '_auto_class')
            if had_lm:
                WameedForCausalLM._auto_class = old_lm
            elif hasattr(WameedForCausalLM, '_auto_class'):
                delattr(WameedForCausalLM, '_auto_class')

        expected = {
            'model_wameed.py': os.path.join(ROOT, 'model', 'model_wameed.py'),
            'config.py': os.path.join(ROOT, 'wameed', 'model', 'config.py'),
            'layers.py': os.path.join(ROOT, 'wameed', 'model', 'layers.py'),
            'transformer.py': os.path.join(ROOT, 'wameed', 'model', 'transformer.py'),
            'causal_lm.py': os.path.join(ROOT, 'wameed', 'model', 'causal_lm.py'),
            'generation.py': os.path.join(ROOT, 'wameed', 'model', 'generation.py'),
        }
        exported_py = {n for n in os.listdir(export_dir) if n.endswith('.py')}
        self.assertEqual(exported_py, set(expected))
        for name, source in expected.items():
            exported_text = norm_text(os.path.join(export_dir, name))
            self.assertEqual(exported_text, norm_text(source), name)
            for line in exported_text.splitlines():
                stripped = line.strip()
                self.assertFalse(
                    stripped.startswith('import wameed')
                    or stripped.startswith('from wameed')
                    or stripped.startswith('from wameed.'),
                    (name, line))

        import transformers.dynamic_module_utils as dynamic_utils
        old_cache = dynamic_utils.HF_MODULES_CACHE
        dynamic_utils.HF_MODULES_CACHE = os.path.join(work, 'hf_modules')
        try:
            reloaded = AutoModelForCausalLM.from_pretrained(
                export_dir, trust_remote_code=True).eval()
        finally:
            dynamic_utils.HF_MODULES_CACHE = old_cache
        self.assertEqual(type(reloaded).__qualname__, 'WameedForCausalLM')
        self.assertEqual(type(reloaded.config).__qualname__, 'WameedConfig')
        result = reloaded.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertEqual(list(reloaded.state_dict()), list(model.state_dict()))
        for name, tensor in model.state_dict().items():
            loaded = reloaded.state_dict()[name]
            self.assertEqual(tuple(loaded.shape), tuple(tensor.shape), name)
            self.assertEqual(loaded.dtype, tensor.dtype, name)
        self.assertTrue(reloaded.lm_head.weight is reloaded.model.embed_tokens.weight)
        with torch.no_grad():
            original_logits = model(IDS).logits
            reloaded_logits = reloaded(IDS).logits
        self.assertTrue(torch.equal(original_logits, reloaded_logits))


if __name__ == '__main__':
    unittest.main()
