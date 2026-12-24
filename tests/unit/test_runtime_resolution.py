"""P3 runtime resolution and stop-token behavior tests."""
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer

import trainer.runtime_resolution as rr
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.runtime_support import (
    DOC_END, MODEL_DIR, ORD_A, ORD_B, TURN_END, _ListStreamer, _build_tiny,
    _make_verified, _publish_with_meta, _scripted, _tiny_config, begin_module,
    end_module,
)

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



class TerminationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        cls.vocab = len(cls.tok)
        cls.prompt = torch.tensor([[1, 5, 9]])
        cls.plen = 3

    def _new(self, script, eos, max_new=8):
        m = _scripted(self.vocab, script)
        out = m.generate(inputs=self.prompt, max_new_tokens=max_new, do_sample=False,
                         eos_token_id=eos, use_cache=False)
        return out[0, self.plen:]

    def test_cut_turn_end_first(self):
        new = torch.tensor([ORD_A, TURN_END, ORD_B, DOC_END])
        self.assertEqual(rr.cut_after_first_stop(new, [DOC_END, TURN_END]).tolist(), [ORD_A])

    def test_cut_doc_end_first(self):
        new = torch.tensor([ORD_A, DOC_END, ORD_B, TURN_END])
        self.assertEqual(rr.cut_after_first_stop(new, [DOC_END, TURN_END]).tolist(), [ORD_A])

    def test_generate_stops_on_turn_end(self):
        new = self._new([[ORD_A, TURN_END, ORD_B, DOC_END]], [DOC_END, TURN_END])
        self.assertEqual(new.tolist(), [ORD_A, TURN_END])
        self.assertEqual(rr.cut_after_first_stop(new, [DOC_END, TURN_END]).tolist(), [ORD_A])

    def test_generate_stops_on_doc_end(self):
        new = self._new([[ORD_A, DOC_END, ORD_B, TURN_END]], [DOC_END, TURN_END])
        self.assertEqual(new.tolist(), [ORD_A, DOC_END])
        self.assertEqual(rr.cut_after_first_stop(new, [DOC_END, TURN_END]).tolist(), [ORD_A])

    def test_batch_different_stop_times(self):
        prompt = torch.tensor([[1, 5, 9], [1, 5, 9]])
        m = _scripted(self.vocab, [[ORD_A, TURN_END, DOC_END], [ORD_B, ORD_B, DOC_END]])
        out = m.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                         eos_token_id=[DOC_END, TURN_END], use_cache=False)
        r0 = rr.cut_after_first_stop(out[0, self.plen:], [DOC_END, TURN_END]).tolist()
        r1 = rr.cut_after_first_stop(out[1, self.plen:], [DOC_END, TURN_END]).tolist()
        self.assertEqual(r0, [ORD_A])
        self.assertEqual(r1, [ORD_B, ORD_B])  # finished row0 never stopped unfinished row1

    def test_max_new_tokens_limit(self):
        new = self._new([[ORD_A] * 20], [DOC_END, TURN_END], max_new=4)
        self.assertEqual(new.tolist(), [ORD_A, ORD_A, ORD_A, ORD_A])

    def test_raw_continuation_doc_end_only(self):
        new = self._new([[ORD_A, TURN_END, DOC_END]], [DOC_END], max_new=8)
        self.assertEqual(new.tolist(), [ORD_A, TURN_END, DOC_END])
        self.assertEqual(rr.cut_after_first_stop(new, [DOC_END]).tolist(), [ORD_A, TURN_END])

    def test_stream_matches_nonstream_no_leak(self):
        prompt = self.prompt
        m1 = _scripted(self.vocab, [[ORD_A, TURN_END, ORD_B]])
        direct = m1.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                             eos_token_id=[DOC_END, TURN_END], use_cache=False)[0, self.plen:]
        m2 = _scripted(self.vocab, [[ORD_A, TURN_END, ORD_B]])
        st = _ListStreamer()
        m2.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                    eos_token_id=[DOC_END, TURN_END], use_cache=False, streamer=st)
        streamed = [int(c.view(-1)[0]) for c in st.chunks[1:]]
        self.assertTrue(st.ended)
        self.assertEqual(streamed, direct.tolist())
        self.assertEqual(rr.cut_after_first_stop(torch.tensor(streamed), [DOC_END, TURN_END]).tolist(), [ORD_A])
        self.assertNotIn(ORD_B, streamed[:2])

class ResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        cls.vocab = len(cls.tok)

    def setUp(self):
        self.dir = tempfile.mkdtemp(dir=_TMP_ROOT)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_verified_load_non_default(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok)
        lm, tok, info = rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                                tokenizer_path=MODEL_DIR)
        self.assertTrue(info['verified'])
        self.assertEqual(info['state'], 'valid')
        self.assertEqual(lm.config.hidden_size, 16)
        self.assertEqual(lm.config.num_hidden_layers, 2)
        self.assertEqual(info['vocab_size_used'], self.vocab)
        self.assertEqual(info['special']['chat_stop'], [DOC_END, TURN_END])
        self.assertEqual(info['special']['raw_stop'], [DOC_END])

    def test_discover_without_hidden(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok)
        lm, tok, info = rr.load_verified_native(self.dir, 'full_sft', hidden_size=None,
                                                tokenizer_path=MODEL_DIR)
        self.assertTrue(info['verified'])
        self.assertEqual(lm.config.hidden_size, 16)

    def test_documented_experiment_structural(self):
        cfg = rr.config_from_record(rr.DOCUMENTED_EXPERIMENT)
        self.assertEqual((cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                          cfg.num_key_value_heads, cfg.vocab_size), (384, 6, 8, 4, 8192))

    def test_cwd_independent(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok)
        other = tempfile.mkdtemp(dir=_TMP_ROOT)
        old = os.getcwd()
        try:
            os.chdir(other)
            _lm, _tok, info = rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                                      tokenizer_path=None)
            self.assertTrue(info['verified'])
        finally:
            os.chdir(old)
            shutil.rmtree(other, ignore_errors=True)

    def test_relocated_bundle(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        wpath, rpath, _meta = _make_verified(self.dir, 'full_sft', model, self.tok)
        newdir = tempfile.mkdtemp(dir=_TMP_ROOT)
        for src in (wpath, rpath, tu._record_path(wpath)):
            shutil.copy2(src, os.path.join(newdir, os.path.basename(src)))
        _lm, _tok, info = rr.load_verified_native(newdir, 'full_sft', hidden_size=16,
                                                  tokenizer_path=MODEL_DIR)
        self.assertTrue(info['verified'])

    def test_invalid_record_never_falls_through(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        wpath, _rpath, _meta = _make_verified(self.dir, 'full_sft', model, self.tok)
        rec = tu._record_path(wpath)
        with open(rec, encoding='utf-8') as f:
            data = json.load(f)
        data['files']['weight']['sha256'] = 'f' * 64
        with open(rec, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        with self.assertRaises(rr.ResolutionError) as cm:
            rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                    tokenizer_path=MODEL_DIR, allow_legacy=True)
        self.assertEqual(cm.exception.code, rr.E_INVALID)

    def test_missing_sft_no_auto_select(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'pretrain', model, self.tok, stage='pretrain')
        sft_path = tu.resolve_weight_path(self.dir, 'full_sft', 16, False)
        self.assertFalse(os.path.exists(sft_path))
        with self.assertRaises(rr.ResolutionError) as cm:
            rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                    tokenizer_path=MODEL_DIR, allow_legacy=True)
        self.assertEqual(cm.exception.code, rr.E_MISSING)

    def test_tokenizer_identity_mismatch_equal_size(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok, identity='0' * 64)
        with self.assertRaises(rr.ResolutionError) as cm:
            rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                    tokenizer_path=MODEL_DIR)
        self.assertEqual(cm.exception.code, rr.E_MIXED)

    def test_vocab_mismatch(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok, vocab=self.vocab + 1)
        with self.assertRaises(rr.ResolutionError) as cm:
            rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                    tokenizer_path=MODEL_DIR)
        self.assertEqual(cm.exception.code, rr.E_DIMS)

    def test_absent_special_token(self):
        class _FakeTok:
            eos_token = 'eos'
            eos_token_id = 0
            pad_token_id = 0
            unk_token_id = 0
            bos_token_id = 1

            def convert_tokens_to_ids(self, t):
                return {rr.DOC_END_TOKEN: 0, 'eos': 0}.get(t, 7)

        with self.assertRaises(rr.ResolutionError) as cm:
            rr.resolve_special_ids(_FakeTok(), strict=True)
        self.assertEqual(cm.exception.code, rr.E_DIMS)

    def test_shape_mismatch_rejected(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok, meta_hidden=32)
        with self.assertRaises(rr.ResolutionError) as cm:
            rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                    tokenizer_path=MODEL_DIR)
        self.assertEqual(cm.exception.code, rr.E_DIMS)

    def test_export_reload_roundtrip(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok)
        lm, _tok, info = rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                                 tokenizer_path=MODEL_DIR)
        rebuilt = WameedForCausalLM(rr.config_from_record(info['run_meta']))
        rebuilt.load_state_dict(lm.state_dict(), strict=True)
        for k, v in lm.state_dict().items():
            self.assertTrue(torch.equal(v, rebuilt.state_dict()[k]))

    def test_agreement_with_both_trainers(self):
        for stage in ('pretrain', 'full_sft'):
            lm_config = WameedConfig(hidden_size=16, num_hidden_layers=2, use_moe=False)
            lm_config.vocab_size = self.vocab  # trainers align vocab to loaded tokenizer
            args = SimpleNamespace(save_weight=stage, epochs=2, batch_size=1,
                                   accumulation_steps=1, learning_rate=1e-3, seed=0,
                                   save_interval=1, max_seq_len=64, dtype='fp32')
            meta = tu.build_run_meta(lm_config, args, stage, 5, tokenizer=self.tok,
                                     tokenizer_json=os.path.join(MODEL_DIR, 'tokenizer.json'),
                                     session_id='s')
            cfg = rr.config_from_record(meta)
            self.assertEqual((cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                              cfg.num_key_value_heads, cfg.vocab_size, cfg.use_moe),
                             (16, 2, 8, 4, self.vocab, False))
            d = tempfile.mkdtemp(dir=_TMP_ROOT)
            _publish_with_meta(d, stage, WameedForCausalLM(lm_config), meta, 16)
            lm, _tok, info = rr.load_verified_native(d, stage, hidden_size=16,
                                                     tokenizer_path=MODEL_DIR)
            self.assertTrue(info['verified'])
            self.assertEqual(lm.config.num_attention_heads, lm_config.num_attention_heads)
            self.assertEqual(lm.config.num_key_value_heads, lm_config.num_key_value_heads)

    def test_scripts_cwd_load(self):
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(self.dir, 'full_sft', model, self.tok)
        old = os.getcwd()
        try:
            os.chdir(os.path.join(ROOT, 'scripts'))
            _lm, _tok, info = rr.load_verified_native(self.dir, 'full_sft', hidden_size=16,
                                                      tokenizer_path=None)
            self.assertTrue(info['verified'])
        finally:
            os.chdir(old)

    def test_native_export_reload_roundtrip(self):
        import scripts.convert_model as cm
        from transformers import AutoModelForCausalLM
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        wpath, _rpath, _meta = _make_verified(self.dir, 'full_sft', model, self.tok)
        export_dir = os.path.join(self.dir, 'hf_export')
        cm.convert_torch2transformers_wameed(wpath, export_dir, dtype=torch.float16)
        cfg = json.load(open(os.path.join(export_dir, 'config.json'), encoding='utf-8'))
        self.assertEqual(cfg['hidden_size'], 16)
        self.assertEqual(cfg['num_hidden_layers'], 2)
        reloaded = AutoModelForCausalLM.from_pretrained(export_dir, trust_remote_code=True)
        self.assertEqual(reloaded.config.hidden_size, 16)
        self.assertEqual(reloaded.config.num_attention_heads, 2)
        out = reloaded(input_ids=torch.tensor([[1, 2, 3]]))
        self.assertEqual(out.logits.shape[-1], self.vocab)

    def test_moe_and_lora_paths_functional(self):
        cfg_moe = WameedConfig(hidden_size=16, num_hidden_layers=1, use_moe=True,
                               vocab_size=64, num_attention_heads=2, num_key_value_heads=1)
        moe = WameedForCausalLM(cfg_moe).eval()
        self.assertEqual(moe(input_ids=torch.tensor([[1, 2, 3]])).logits.shape[-1], 64)
        import model.model_lora as lora
        dense = WameedForCausalLM(_tiny_config(64, hidden=16, layers=1, heads=2, kv=1)).eval()
        lora.apply_lora(dense, rank=2)
        self.assertEqual(dense(input_ids=torch.tensor([[1, 2, 3]])).logits.shape[-1], 64)



if __name__ == '__main__':
    unittest.main(verbosity=2)
