"""P5.7.2 pre-move contracts: LoRA composition, save/load and merge behavior."""
import hashlib
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from torch import nn

from model import model_lora as ml
from model.model_wameed import WameedConfig, WameedForCausalLM


def tsha(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def lora_cfg():
    return WameedConfig(
        hidden_size=16, num_hidden_layers=1, vocab_size=48,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=32, max_position_embeddings=32)


IDS = torch.tensor([[1, 5, 7, 9, 11, 13]])


class LoraContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='wameed_p57_lora_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_lora_apply_zero_init_active_save_reload_merge_and_wrapper(self):
        cfg = lora_cfg()
        torch.manual_seed(7)
        model = WameedForCausalLM(cfg)
        model.eval()
        base_logits = model(IDS).logits
        base_state = {k: v.clone() for k, v in model.state_dict().items()}
        self.assertEqual(tsha(base_logits),
                         'ba0b5848fcba01003ee8ae8b20274191a825bcbf4d4c8d21b0b4860f79f047d7')

        ml.apply_lora(model, rank=4, lora_alpha=8)
        names = []
        scalings = {}
        for n, mod in model.named_modules():
            if hasattr(mod, 'lora'):
                names.append((n, mod.lora.rank, float(mod.lora.scaling)))
                scalings[n] = float(mod.lora.scaling)
        self.assertEqual(names, [
            ('model.layers.0.self_attn.q_proj', 4, 2.0),
            ('model.layers.0.self_attn.o_proj', 4, 2.0)])
        self.assertEqual(scalings, {
            'model.layers.0.self_attn.q_proj': 2.0,
            'model.layers.0.self_attn.o_proj': 2.0})

        with torch.no_grad():
            zero_logits = model(IDS).logits
        self.assertTrue(torch.equal(zero_logits, base_logits))
        self.assertEqual(tsha(zero_logits),
                         'ba0b5848fcba01003ee8ae8b20274191a825bcbf4d4c8d21b0b4860f79f047d7')
        for n, mod in model.named_modules():
            if hasattr(mod, 'lora'):
                with torch.no_grad():
                    aw = mod.lora.A.weight
                    bw = mod.lora.B.weight
                    aw.copy_(torch.linspace(-0.2, 0.2, aw.numel()).view_as(aw))
                    bw.copy_(torch.linspace(0.1, 0.7, bw.numel()).view_as(bw))
        model.eval()
        with torch.no_grad():
            active_logits = model(IDS).logits
        self.assertEqual(tsha(active_logits),
                         '916e0bd154ac328a39d0c21b353f1e2858f443687141d38c3a51b939ec645e39')
        self.assertTrue(all(
            torch.equal(base_state[k], v)
            for k, v in model.state_dict().items() if '.lora.' not in k))

        lora_path = os.path.join(self.tmp, 'adapter.pt')
        ml.save_lora(model, lora_path)
        saved = torch.load(lora_path, map_location='cpu')
        self.assertEqual(sorted(saved.keys()), [
            'model.layers.0.self_attn.o_proj.lora.A.weight',
            'model.layers.0.self_attn.o_proj.lora.B.weight',
            'model.layers.0.self_attn.o_proj.lora.scaling',
            'model.layers.0.self_attn.q_proj.lora.A.weight',
            'model.layers.0.self_attn.q_proj.lora.B.weight',
            'model.layers.0.self_attn.q_proj.lora.scaling'])
        for prefix in ('o_proj', 'q_proj'):
            a = saved[f'model.layers.0.self_attn.{prefix}.lora.A.weight']
            b = saved[f'model.layers.0.self_attn.{prefix}.lora.B.weight']
            s = saved[f'model.layers.0.self_attn.{prefix}.lora.scaling']
            self.assertEqual((tuple(a.shape), a.dtype), ((4, 16), torch.float16))
            self.assertEqual((tuple(b.shape), b.dtype), ((16, 4), torch.float16))
            self.assertEqual((tuple(s.shape), s.dtype), ((), torch.float32))
            self.assertEqual(tsha(a),
                             '5f80f6b9227be954de983d887a59f82d3db271f47563ea7a30f393c2cefe9b1f')
            self.assertEqual(tsha(b),
                             'b51a6cf4ee43bee9aa519b89b898961d29b309d6c7a4beb56c3c7a908bccd2d8')
            self.assertEqual(tsha(s),
                             'd88c86f15bbea365d658ad95a81d45367c465f7af6f7264fb077f01747ddc77d')

        for n, mod in model.named_modules():
            if hasattr(mod, 'lora'):
                with torch.no_grad():
                    mod.lora.B.weight.zero_()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(IDS).logits, base_logits))

        ml.load_lora(model, lora_path)
        with torch.no_grad():
            reloaded_logits = model(IDS).logits
        self.assertEqual(tsha(reloaded_logits),
                         '7bb92d444dd2a39f712425897327bcc92fc217b9d42891b46d84b577a0912012')
        self.assertFalse(torch.equal(reloaded_logits, active_logits))

        merged_path = os.path.join(self.tmp, 'merged.pt')
        ml.merge_lora(model, lora_path, merged_path)
        merged = torch.load(merged_path, map_location='cpu')
        self.assertEqual(sorted(merged.keys()), [
            'lm_head.weight', 'model.embed_tokens.weight',
            'model.layers.0.input_layernorm.weight',
            'model.layers.0.mlp.down_proj.weight',
            'model.layers.0.mlp.gate_proj.weight',
            'model.layers.0.mlp.up_proj.weight',
            'model.layers.0.post_attention_layernorm.weight',
            'model.layers.0.self_attn.k_norm.weight',
            'model.layers.0.self_attn.k_proj.weight',
            'model.layers.0.self_attn.o_proj.weight',
            'model.layers.0.self_attn.q_norm.weight',
            'model.layers.0.self_attn.q_proj.weight',
            'model.layers.0.self_attn.v_proj.weight',
            'model.norm.weight'])
        self.assertTrue(all(v.dtype == torch.float16 for v in merged.values()))
        self.assertFalse(any('.lora.' in k for k in merged))
        plain = WameedForCausalLM(cfg)
        load_result = plain.load_state_dict(merged, strict=False)
        self.assertEqual(list(load_result.missing_keys), [])
        self.assertEqual(list(load_result.unexpected_keys), [])
        plain.eval()
        with torch.no_grad():
            merged_logits = plain(IDS).logits
        self.assertEqual(tsha(merged_logits),
                         'c63219d7f06d47581f26f26394e5e51fa972e7794eda41e0e9a3eb94ae89d978')

        torch.manual_seed(7)
        wrap_model = WameedForCausalLM(cfg)
        ml.apply_lora(wrap_model, rank=2)
        wrapper = nn.Module()
        wrapper.module = wrap_model
        wrapper_path = os.path.join(self.tmp, 'wrapped.pt')
        ml.save_lora(wrapper, wrapper_path)
        wrapped_saved = torch.load(wrapper_path, map_location='cpu')
        self.assertEqual(sorted(wrapped_saved.keys()), sorted(saved.keys()))
        self.assertFalse(any(k.startswith('module.') for k in wrapped_saved))
        torch.manual_seed(8)
        target = WameedForCausalLM(cfg)
        ml.apply_lora(target, rank=2)
        self.assertIsNone(ml.load_lora(target, wrapper_path))
        target.eval()
        with torch.no_grad():
            target_out = target(IDS[:1, :3]).logits
        self.assertEqual(tsha(target_out),
                         '57d9fd2f0f690d1b46eb52ed5e14b1421f1099a72f9f5605cc3a8c3f4847b7ad')

    def test_apply_only_square_linear_preserves_bias_and_orig_mod_save(self):
        class Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.square = nn.Linear(4, 4, bias=True)
                self.rect = nn.Linear(4, 2, bias=True)

            def forward(self, x):
                return self.rect(self.square(x))

            @property
            def device(self):
                return self.square.weight.device

        torch.manual_seed(3)
        holder = Holder()
        holder.eval()
        x = torch.linspace(-0.5, 0.5, 12).reshape(3, 4)
        base_out = holder(x)
        w = holder.square.weight.detach().clone()
        b = holder.square.bias.detach().clone()
        ml.apply_lora(holder, rank=2, lora_alpha=6)
        self.assertTrue(hasattr(holder.square, 'lora'))
        self.assertFalse(hasattr(holder.rect, 'lora'))
        self.assertAlmostEqual(float(holder.square.lora.scaling), 3.0, places=6)
        self.assertTrue(torch.equal(holder(x), base_out))
        holder.square.lora.A.weight.data.fill_(0.25)
        holder.square.lora.B.weight.data.fill_(0.5)
        delta = 0.5 * 0.25 * 3.0 * 2
        expected = x @ w.T + b + delta * x.sum(-1, keepdim=True)
        self.assertTrue(torch.allclose(
            holder.square(x), expected.to(holder.square(x).dtype), atol=1e-6))

        wrapper = nn.Module()
        wrapper._orig_mod = holder
        path = os.path.join(self.tmp, 'orig.pt')
        ml.save_lora(wrapper, path)
        saved = torch.load(path, map_location='cpu')
        self.assertIn('square.lora.A.weight', saved)
        self.assertNotIn('_orig_mod.square.lora.A.weight', saved)
        self.assertFalse(any('rect.lora' in k for k in saved))


    def test_legacy_reexports_are_live_and_package_owner_works(self):
        import wameed.model.lora as pkg
        for name in ('LoRA', 'apply_lora', 'load_lora', 'save_lora', 'merge_lora'):
            self.assertIs(getattr(ml, name), getattr(pkg, name), name)

        cfg = lora_cfg()
        torch.manual_seed(17)
        model = WameedForCausalLM(cfg).eval()
        with torch.no_grad():
            base_logits = model(IDS).logits.clone()
        pkg.apply_lora(model, rank=2, lora_alpha=6)
        adapters = [(n, m.lora) for n, m in model.named_modules()
                    if hasattr(m, 'lora')]
        self.assertEqual([n for n, _ in adapters], [
            'model.layers.0.self_attn.q_proj',
            'model.layers.0.self_attn.o_proj'])
        for _, adapter in adapters:
            self.assertIsInstance(adapter, pkg.LoRA)
            self.assertAlmostEqual(float(adapter.scaling), 3.0, places=6)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(IDS).logits, base_logits))
            for _, adapter in adapters:
                aw, bw = adapter.A.weight, adapter.B.weight
                aw.copy_(torch.linspace(-0.2, 0.2, aw.numel()).view_as(aw))
                bw.copy_(torch.linspace(0.1, 0.7, bw.numel()).view_as(bw))
            active_logits = model(IDS).logits
        self.assertFalse(torch.equal(active_logits, base_logits))
        path = os.path.join(self.tmp, 'package_adapter.pt')
        pkg.save_lora(model, path)
        reloaded_path = os.path.join(self.tmp, 'package_adapter_reload.pt')
        pkg.load_lora(model, path)
        pkg.save_lora(model, reloaded_path)
        first = torch.load(path, map_location='cpu')
        second = torch.load(reloaded_path, map_location='cpu')
        self.assertEqual(sorted(first.keys()), sorted(second.keys()))
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)


if __name__ == '__main__':
    unittest.main()
