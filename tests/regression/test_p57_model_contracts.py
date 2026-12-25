"""P5.7.1 pre-move contracts: config, layers, dense/MoE model math and grads.

Behavioral hashes below were recorded at Base 6fa6f72 (private trace) and must
remain identical after the package extraction.
"""
import hashlib
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from model import model_wameed as mw
from model.model_wameed import WameedConfig, WameedForCausalLM


def tsha(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def state_sha(model):
    h = hashlib.sha256()
    items = []
    for name, p in model.named_parameters():
        h.update(name.encode('utf-8'))
        h.update(str(tuple(p.shape)).encode('utf-8'))
        h.update(str(p.dtype).encode('utf-8'))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
        items.append((name, list(p.shape), str(p.dtype).replace('torch.', '')))
    return (h.hexdigest(),
            hashlib.sha256(
                __import__('json').dumps(items).encode('utf-8')).hexdigest())


class ConfigAndLayerTests(unittest.TestCase):
    def test_default_config_values(self):
        c = WameedConfig()
        self.assertEqual(c.model_type, 'wameed')
        expected = {
            'hidden_size': 768, 'num_hidden_layers': 8, 'use_moe': False,
            'vocab_size': 6400, 'dropout': 0.0, 'bos_token_id': 1,
            'eos_token_id': 2, 'flash_attn': True, 'num_attention_heads': 8,
            'num_key_value_heads': 4, 'head_dim': 96, 'hidden_act': 'silu',
            'intermediate_size': math.ceil(768 * math.pi / 64) * 64,
            'max_position_embeddings': 32768, 'rms_norm_eps': 1e-6,
            'rope_theta': 1e6, 'tie_word_embeddings': True,
            'inference_rope_scaling': False, 'rope_scaling': None,
            'num_experts': 4, 'num_experts_per_tok': 1,
            'moe_intermediate_size': math.ceil(768 * math.pi / 64) * 64,
            'norm_topk_prob': True, 'router_aux_loss_coef': 5e-4,
        }
        for k, v in expected.items():
            self.assertEqual(getattr(c, k), v, k)

    def test_explicit_config_overrides_and_rope_scaling(self):
        c = WameedConfig(
            hidden_size=16, num_hidden_layers=2, num_key_value_heads=1,
            vocab_size=48, dropout=0.1, hidden_act='gelu', flash_attn=False,
            inference_rope_scaling=True, tie_word_embeddings=False,
            rms_norm_eps=1e-5, max_position_embeddings=32, rope_theta=10000.0,
            num_attention_heads=4, intermediate_size=40, num_experts=3,
            num_experts_per_tok=2, moe_intermediate_size=24,
            norm_topk_prob=False, router_aux_loss_coef=0.02,
            bos_token_id=1, eos_token_id=2)
        self.assertEqual(c.head_dim, 4)
        self.assertEqual(c.moe_intermediate_size, 24)
        self.assertFalse(c.norm_topk_prob)
        self.assertEqual(c.rope_scaling, {
            'beta_fast': 32, 'beta_slow': 1, 'factor': 16,
            'original_max_position_embeddings': 2048,
            'attention_factor': 1.0, 'type': 'yarn'})
        self.assertEqual(c.to_dict()['model_type'], 'wameed')

    def test_rmsnorm_rotary_repeat_kv(self):
        x = torch.tensor([[1.0, -2.0, 3.5, 0.5]], dtype=torch.float32)
        norm = mw.RMSNorm(4, eps=1e-5)
        norm.weight.data = torch.tensor([1.0, 0.5, 2.0, -1.0])
        expected = norm.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5))
        self.assertTrue(torch.equal(norm(x), expected.to(x.dtype)))
        self.assertEqual(norm(x.half()).dtype, torch.float16)

        cos, sin = mw.precompute_freqs_cis(4, end=16, rope_base=1e6)
        self.assertEqual(tuple(cos.shape), (16, 4))
        self.assertEqual(cos.dtype, torch.float32)
        q = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4) / 7.0
        k = q + 0.25
        qe, ke = mw.apply_rotary_pos_emb(q, k, cos[:3], sin[:3])

        def rot(t):
            return torch.cat((-t[..., 2:], t[..., :2]), dim=-1)
        c = cos[:3].unsqueeze(1)
        s = sin[:3].unsqueeze(1)
        ref_q = (q * c + rot(q) * s).to(q.dtype)
        ref_k = (k * c + rot(k) * s).to(k.dtype)
        self.assertTrue(torch.equal(qe, ref_q))
        self.assertTrue(torch.equal(ke, ref_k))
        self.assertEqual(qe.dtype, torch.float32)
        qh, kh = q.half(), k.half()
        qhe, khe = mw.apply_rotary_pos_emb(qh, kh, cos[:3], sin[:3])
        self.assertEqual((qhe.dtype, khe.dtype), (torch.float16, torch.float16))

        kv = torch.arange(24, dtype=torch.float32).reshape(2, 2, 2, 3)
        self.assertIs(mw.repeat_kv(kv, 1), kv)
        exp = kv[:, :, :, None, :].expand(2, 2, 2, 2, 3).reshape(2, 2, 4, 3)
        self.assertTrue(torch.equal(mw.repeat_kv(kv, 2), exp))

    def test_yarn_only_scales_when_sequence_exceeds_original(self):
        rs = {'beta_fast': 32, 'beta_slow': 1, 'factor': 16,
              'original_max_position_embeddings': 2048,
              'attention_factor': 1.0, 'type': 'yarn'}
        base_cos, base_sin = mw.precompute_freqs_cis(4, end=32, rope_base=1e6,
                                                     rope_scaling=None)
        same_cos, same_sin = mw.precompute_freqs_cis(4, end=32, rope_base=1e6,
                                                     rope_scaling=rs)
        self.assertTrue(torch.equal(base_cos, same_cos))
        self.assertTrue(torch.equal(base_sin, same_sin))
        raw_cos, _ = mw.precompute_freqs_cis(4, end=4096, rope_base=1e6,
                                             rope_scaling=None)
        yarn_cos, yarn_sin = mw.precompute_freqs_cis(4, end=4096, rope_base=1e6,
                                                     rope_scaling=rs)
        self.assertFalse(torch.equal(raw_cos, yarn_cos))
        self.assertTrue(torch.isfinite(yarn_cos).all() and torch.isfinite(yarn_sin).all())

    def test_feedforward_activation_and_attention_cached_mask(self):
        cfg = WameedConfig(
            hidden_size=16, num_hidden_layers=1, vocab_size=48,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=32, max_position_embeddings=32, flash_attn=False)
        for act_name, ref_act in (('silu', torch.nn.functional.silu),
                                  ('gelu', torch.nn.functional.gelu)):
            torch.manual_seed(3)
            ffn = mw.FeedForward(cfg)
            ffn.act_fn = mw.ACT2FN[act_name]
            x = torch.linspace(-1.0, 1.0, 16).reshape(1, 1, 16)
            out = ffn(x)
            expected = ffn.down_proj(ref_act(ffn.gate_proj(x)) * ffn.up_proj(x))
            self.assertTrue(torch.equal(out, expected), act_name)

        torch.manual_seed(5)
        attn = mw.Attention(cfg)
        x = torch.linspace(-0.5, 0.7, 1 * 5 * 16).reshape(1, 5, 16)
        cos, sin = mw.precompute_freqs_cis(4, end=16, rope_base=1e6)
        out, past = attn(x, (cos[:5], sin[:5]), use_cache=True)
        self.assertEqual(tuple(out.shape), (1, 5, 16))
        self.assertIsNotNone(past)
        self.assertEqual([tuple(t.shape) for t in past], [(1, 5, 2, 4), (1, 5, 2, 4)])
        _, no_past = attn(x, (cos[:5], sin[:5]), use_cache=False)
        self.assertIsNone(no_past)
        masked, _ = attn(x, (cos[:5], sin[:5]), attention_mask=torch.tensor(
            [[1.0, 1.0, 1.0, 0.0, 0.0]]))
        self.assertGreater(float((out - masked).abs().max()), 1e-4)
        x2 = torch.linspace(0.1, 0.9, 1 * 1 * 16).reshape(1, 1, 16)
        out2, past2 = attn(x2, (cos[5:6], sin[5:6]), past_key_value=past,
                           use_cache=True, attention_mask=torch.ones(1, 6))
        self.assertEqual(tuple(out2.shape), (1, 1, 16))
        self.assertEqual([tuple(t.shape) for t in past2], [(1, 6, 2, 4), (1, 6, 2, 4)])

        flash_cfg = WameedConfig(
            hidden_size=16, num_hidden_layers=1, vocab_size=48,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=32, max_position_embeddings=32, flash_attn=True)
        attn_flash = mw.Attention(flash_cfg)
        attn_flash.load_state_dict(attn.state_dict())
        out_flash, _ = attn_flash(x, (cos[:5], sin[:5]), attention_mask=torch.ones(1, 5))
        self.assertTrue(torch.allclose(out, out_flash, atol=1e-5, rtol=1e-4))


class DenseAndMoeContractTests(unittest.TestCase):
    def _dense_cfg(self):
        return WameedConfig(
            hidden_size=16, num_hidden_layers=2, vocab_size=48,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=32, max_position_embeddings=32,
            tie_word_embeddings=True)

    def test_dense_state_forward_loss_logits_to_keep_and_grads(self):
        cfg = self._dense_cfg()
        torch.manual_seed(1234)
        dense = WameedForCausalLM(cfg)
        dense.eval()
        ids = torch.tensor([[1, 5, 7, 9, 11, 13]])
        labels = torch.tensor([[5, 7, 9, 11, 13, -100]])
        mask = torch.ones(1, 6, dtype=torch.long)
        partial_mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        with torch.no_grad():
            full = dense(ids, attention_mask=mask, use_cache=True)
            partial = dense(ids, attention_mask=partial_mask)
            kept = dense(ids, logits_to_keep=2)
            kept_slice = dense(ids, logits_to_keep=slice(1, 4))
            labeled = dense(ids, labels=labels)
            cached1 = dense(ids[:, :3], use_cache=True)
            cached2 = dense(ids[:, 3:], attention_mask=mask,
                            past_key_values=cached1.past_key_values, use_cache=True)
        self.assertEqual(state_sha(dense), (
            '6ac842f8929dd5feee2331d5e907d57eaf5d647c1a8ec7c0197f187b0d3656d9',
            '1c8ded50972936b36738a5fc78be52e0b5965f8a55fef9b4b889952829941174'))
        self.assertIs(dense.lm_head.weight, dense.model.embed_tokens.weight)
        self.assertNotIn('model.freqs_cos', dense.state_dict())
        self.assertEqual(tsha(dense.model.freqs_cos),
                         '1329d48fbe4ae47056a05cae5100cdb7e4c3a6b004c6092f2d15ab2bef701ddc')
        self.assertEqual(tsha(dense.model.freqs_sin),
                         '7ac03f6162b7b942e560ea1e9919938dc4f23c8b7006236250bf1a8bc0abf425')
        self.assertEqual(tsha(full.logits),
                         '03e9d0371e12d48c837c16f6675823f25f9f8ff3c722fb9ca93d190a7e00a811')
        self.assertEqual(full.logits.shape, (1, 6, 48))
        self.assertEqual(tsha(full.hidden_states),
                         '5715595686789e547b1d392db78b706002ff341ee4922f1cdf453237c7fa5f4c')
        self.assertEqual(tsha(full.aux_loss), tsha(torch.tensor(0.0)))
        self.assertEqual(len(full.past_key_values), 2)
        self.assertEqual(tsha(partial.logits),
                         '4145f9d8b099c3faa51fbe282ff5f389b92bf7bd866b18d8a223b36f8bfe330d')
        self.assertEqual(tsha(kept.logits),
                         '91f5dd5581b046218f64eca74b223a4431d7baa758cf5dc81211b2e474f0b052')
        self.assertEqual(kept.logits.shape, (1, 2, 48))
        self.assertEqual(tsha(kept_slice.logits),
                         'b24a58609892461800e2ca6d0aa55f65d2ff07821ffa483201e868b24013da58')
        self.assertEqual(kept_slice.logits.shape, (1, 3, 48))
        self.assertEqual(tsha(labeled.loss),
                         'd27a5d9d7b71c8fc995c619ebb22a8b4b90a76214a210a99fca23856abc3b062')
        self.assertEqual(tsha(cached2.logits),
                         '96e9fd5d5e1b603d8de1bb6a770b65bf581be152c31b4deb0c65b5b50b63aad2')
        full_cached = torch.cat([cached1.logits, cached2.logits], dim=1)
        self.assertLessEqual(float((full_cached - full.logits).abs().max()), 5e-8)

        torch.manual_seed(77)
        dense.train()
        train_out = dense(ids, attention_mask=mask, labels=labels)
        self.assertEqual(tsha(train_out.loss),
                         'd27a5d9d7b71c8fc995c619ebb22a8b4b90a76214a210a99fca23856abc3b062')
        train_out.loss.backward()
        grads = {n: tsha(p.grad) for n, p in dense.named_parameters() if p.grad is not None}
        self.assertEqual(grads['model.embed_tokens.weight'],
                         '1aef97dcb17db56539f6285af795afb833a125ec1b8f9713c1b7b3ca5183affc')
        self.assertEqual(grads['model.layers.0.self_attn.q_proj.weight'],
                         '258c655e48f772dc20915d82dcc57e5181900ccc6c96c02aa6d8fd960da5d119')
        self.assertEqual(grads['model.layers.0.self_attn.k_proj.weight'],
                         '4c6e2ddefab2e83f96117073a52265e68de14e9ccb6e48d34c3b726cd1930fb9')
        self.assertEqual(grads['model.layers.0.self_attn.q_norm.weight'],
                         '15125618c4429ab7f25514db160572db1ca387ec924c2c0b8c8e357f24674234')
        self.assertEqual(grads['model.layers.1.mlp.up_proj.weight'],
                         '099782be705b2d8b1110a571195d49f6e5f961b9b9d8f1fbbbb7dc50231b5335')
        self.assertEqual(grads['model.layers.1.input_layernorm.weight'],
                         '922e7dce6852dd460769147d85de45c30ddddca2d405eb55d247c09231cf2f75')
        self.assertEqual(grads['model.norm.weight'],
                         '2c5f6032b66d95daa1134bff2c56cf5d9b54f91448f32407d2ee8b586d25b427')

        dense_math_cfg = WameedConfig(
            hidden_size=16, num_hidden_layers=2, vocab_size=48,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=32, max_position_embeddings=32,
            tie_word_embeddings=True, flash_attn=False)
        torch.manual_seed(1234)
        dense_math = WameedForCausalLM(dense_math_cfg)
        dense_math.load_state_dict(dense.state_dict())
        dense_math.eval()
        with torch.no_grad():
            mout = dense_math(ids, attention_mask=mask, use_cache=True)
        self.assertEqual(tsha(mout.logits),
                         'f094485d7fef8fa356d147a9731aa6844a57430b16fddf2d2ef790d1e3c0a85e')

    def _moe_case(self, seed, **over):
        cfg = WameedConfig(
            hidden_size=16, num_hidden_layers=2, use_moe=True, vocab_size=48,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=32,
            moe_intermediate_size=24, num_experts=4, num_experts_per_tok=2,
            router_aux_loss_coef=0.05, max_position_embeddings=32,
            flash_attn=True)
        for k, v in over.items():
            setattr(cfg, k, v)
        torch.manual_seed(seed)
        model = WameedForCausalLM(cfg)
        state = state_sha(model)
        ids = torch.tensor([[1, 5, 7, 9, 11, 13]])
        labels = torch.tensor([[5, 7, 9, 11, 13, -100]])
        mask = torch.ones(1, 6, dtype=torch.long)
        model.eval()
        with torch.no_grad():
            ev = model(ids, attention_mask=mask, use_cache=True)
        torch.manual_seed(seed + 100)
        model.train()
        tr = model(ids, attention_mask=mask, labels=labels)
        tr.loss.backward()
        grads = {n: tsha(p.grad) for n, p in model.named_parameters()
                 if p.grad is not None and ('gate.weight' in n or 'experts.0.' in n)}
        return state, model, ev, tr, grads

    def test_moe_routing_aux_loss_and_straight_through(self):
        state, model, ev, tr, grads = self._moe_case(2025)
        self.assertEqual([type(l.mlp).__name__ for l in model.model.layers],
                         ['MOEFeedForward', 'MOEFeedForward'])
        self.assertEqual(state[0],
                         '404a970fecc5961ff9f32438751cc53177f991ac8542719b2a8fee551a96578d')
        self.assertEqual(tsha(ev.logits),
                         '640131954acbd9a14c0e08ddac25c0d1dc9576a24d9be35cd21ad5653f84185e')
        self.assertEqual(float(ev.aux_loss), 0.0)
        self.assertEqual(tsha(tr.logits),
                         '640131954acbd9a14c0e08ddac25c0d1dc9576a24d9be35cd21ad5653f84185e')
        self.assertEqual(tsha(tr.loss),
                         '609ef62e58c4fa7ed0bae2367330e426b31dc3d93f68a4a17048afdab2621bc5')
        self.assertAlmostEqual(float(tr.aux_loss), 0.20087189972400665, places=12)
        self.assertAlmostEqual(float(model.model.layers[0].mlp.aux_loss),
                               0.10054945945739746, places=12)
        self.assertEqual(grads['model.layers.0.mlp.gate.weight'],
                         '0663dfdf2a8c531a7fc7e79d3ea0a4cbc098430ad683e193e61469567d9a9cc3')
        self.assertEqual(grads['model.layers.0.mlp.experts.0.gate_proj.weight'],
                         '27da10ea8f66af12a4b1b986e5922b8c56509cf0ac4d8f69b93f26d2bb026cac')

        k1_state, _m1, k1_ev, k1_tr, k1_grads = self._moe_case(2026, num_experts_per_tok=1)
        self.assertEqual(k1_state[0],
                         '4bdcf3db1075452ca3d60d6cc31032d17a7b7030d3eeb52567c3604735143fb3')
        self.assertEqual(tsha(k1_tr.logits),
                         '8d1a0380a5426411e7ebf261d75e53f51dbc3e07aee6428cca60c206c8d11615')
        self.assertAlmostEqual(float(k1_tr.aux_loss), 0.10345155000686646, places=12)
        self.assertEqual(k1_grads['model.layers.0.mlp.gate.weight'],
                         'ac7023b862c50ef74e1810782a4ba9fadc26f32a28d23566493698e7d262cf72')
        self.assertTrue(torch.isfinite(torch.tensor(float(k1_tr.loss))))

        u_state, _mu, _eu, u_tr, _ug = self._moe_case(
            2027, num_experts_per_tok=1, norm_topk_prob=False)
        self.assertEqual(u_state[0],
                         '842a33bf010b7f37df2d2f5cb52ece7a9d6099a33f187795ec5e700ec4869928')
        self.assertNotEqual(tsha(u_tr.logits), tsha(k1_tr.logits))

        k2u_state, _m2u, _e2u, k2u_tr, _g2u = self._moe_case(2028, norm_topk_prob=False)
        self.assertEqual(k2u_state[0],
                         '17e8cc295ccf885500a71e515f84141cd84a4775e08ac8a6966a7f55c7f010b6')
        self.assertEqual(tsha(k2u_tr.loss),
                         '2c8293465cda1dcd70c52a7a52b2a53ca37dda68194af4fc679fb54fa40ee864')


if __name__ == '__main__':
    unittest.main()
