"""P3 runtime-resolution + termination proofs.

Synthetic CPU only: tiny random models built at the real repository tokenizer length,
fake logits and fake streams. Never loads real weights, never touches out/ or
checkpoints/, never publishes a record into a real artifact directory.
"""
import os
import sys
import json
import shutil
import pathlib
import tempfile
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from transformers import AutoTokenizer
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedConfig, WameedForCausalLM

MODEL_DIR = os.path.join(ROOT, 'model')
DOC_END = 0
TURN_END = 2
ORD_A = 111
ORD_B = 222

_TMP_ROOT = os.path.join(ROOT, '.p3_tmp', 'testrun')
_REAL_OUT = os.path.join(ROOT, 'out')
_REAL_CKPT = os.path.join(ROOT, 'checkpoints')
_SNAP = {}


def _listing(path):
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


def setUpModule():
    os.makedirs(_TMP_ROOT, exist_ok=True)
    _SNAP['out'] = _listing(_REAL_OUT)
    _SNAP['checkpoints'] = _listing(_REAL_CKPT)


def tearDownModule():
    assert _listing(_REAL_OUT) == _SNAP['out'], 'test wrote to real out/'
    assert _listing(_REAL_CKPT) == _SNAP['checkpoints'], 'test wrote to real checkpoints/'
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)


def _tiny_config(vocab, hidden=16, layers=2, heads=2, kv=1):
    return WameedConfig(hidden_size=hidden, num_hidden_layers=layers,
                        num_attention_heads=heads, num_key_value_heads=kv,
                        vocab_size=vocab, use_moe=False)


def _build_tiny(vocab, hidden=16, layers=2, heads=2, kv=1):
    torch.manual_seed(0)
    return WameedForCausalLM(_tiny_config(vocab, hidden, layers, heads, kv))


def _run_meta(tok, hidden, layers, heads, kv, stage, E, B, identity=None, vocab=None):
    return {
        'stage': stage, 'save_weight': stage, 'hidden_size': hidden,
        'num_hidden_layers': layers, 'num_attention_heads': heads,
        'num_key_value_heads': kv, 'use_moe': False,
        'vocab_size': len(tok) if vocab is None else vocab,
        'epochs': E, 'iters_per_epoch': B, 'accumulation_steps': 1,
        'tokenizer_identity_sha256': identity if identity is not None else tu.tokenizer_identity(tok),
    }


def _make_verified(save_dir, weight, model, tok, stage='full_sft', E=2, B=5,
                   hidden=16, layers=2, heads=2, kv=1,
                   identity=None, vocab=None, meta_hidden=None):
    os.makedirs(save_dir, exist_ok=True)
    meta = _run_meta(tok, hidden, layers, heads, kv, stage, E, B, identity, vocab)
    if meta_hidden is not None:
        meta['hidden_size'] = meta_hidden
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
    wpath = tu.resolve_weight_path(save_dir, weight, hidden, False)
    rpath = wpath[:-4] + '_resume.pth'
    tu.atomic_torch_save(wobj, wpath)
    tu.atomic_torch_save(rdata, rpath)
    tu.publish_final_output(wpath, rpath, meta, stage, session_id='sess-test-1',
                            allow_legacy_uncommitted=True)
    return wpath, rpath, meta


def _publish_with_meta(save_dir, weight, model, meta, hidden):
    os.makedirs(save_dir, exist_ok=True)
    E, B = int(meta['epochs']), int(meta['iters_per_epoch'])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
    wpath = tu.resolve_weight_path(save_dir, weight, hidden, False)
    rpath = wpath[:-4] + '_resume.pth'
    tu.atomic_torch_save(wobj, wpath)
    tu.atomic_torch_save(rdata, rpath)
    tu.publish_final_output(wpath, rpath, meta, meta['stage'],
                            session_id=meta.get('session_id') or 'sess-agree',
                            allow_legacy_uncommitted=True)
    return wpath, rpath


def _scripted(vocab, script):
    """Real WameedForCausalLM whose forward emits deterministic scripted logits."""
    model = WameedForCausalLM(_tiny_config(vocab, hidden=16, layers=1, heads=2, kv=1))
    state = {'base': None, 'step': 0}

    def forward(input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kw):
        seq = input_ids.shape[1]
        if state['base'] is None or seq <= state['base']:
            state['base'] = seq
            state['step'] = 0
        logits = torch.zeros(input_ids.shape[0], seq, vocab)
        for b in range(input_ids.shape[0]):
            toks = script[b] if b < len(script) else script[0]
            t = toks[state['step']] if state['step'] < len(toks) else toks[-1]
            logits[b, -1, t] = 100.0
        state['step'] += 1
        return SimpleNamespace(logits=logits, past_key_values=None)

    model.forward = forward
    model.eval()
    return model


class _ListStreamer:
    def __init__(self):
        self.chunks = []
        self.ended = False

    def put(self, value):
        self.chunks.append(value)

    def end(self):
        self.ended = True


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


class PromptAndConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        cls.vocab = len(cls.tok)

    def test_prompt_parity_with_history(self):
        msgs = [{'role': 'user', 'content': 'q1'},
                {'role': 'assistant', 'content': 'a1'},
                {'role': 'user', 'content': 'q2'}]
        prompt = rr.format_chat_input(self.tok, msgs, open_thinking=False)
        expected = ('<|im_start|>user\nq1<|im_end|>\n'
                    '<|im_start|>assistant\na1<|im_end|>\n'
                    '<|im_start|>user\nq2<|im_end|>\n'
                    '<|im_start|>assistant\n')
        self.assertEqual(prompt, expected)
        self.assertNotIn('<think>\n\n</think>\n\n', prompt)
        ids = self.tok(prompt).input_ids
        self.assertEqual(ids, self.tok(expected).input_ids)
        open_think = rr.format_chat_input(self.tok, msgs, open_thinking=True)
        expected_think = expected + '<think>\n'
        self.assertEqual(open_think, expected_think)
        self.assertNotEqual(ids, self.tok(open_think).input_ids)

    def test_stop_ids_resolved(self):
        self.assertEqual(rr.chat_stop_ids(self.tok), [DOC_END, TURN_END])

    def test_score_only_without_model(self):
        import scripts.eval_understanding as eu
        res = eu.score([{'instruction': 'q', 'response': 'a'}],
                       [{'instruction': 'q', 'prediction': 'a'}])
        self.assertEqual(res['count'], 1)
        self.assertEqual(res['exact'], 1.0)

    def test_consumers_use_shared_formatter(self):
        for rel in ('eval_llm.py', 'scripts/serve_openai_api.py',
                    'scripts/eval_toolcall.py', 'scripts/eval_understanding.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertTrue('format_chat_input' in src or 'apply_chat_template' in src,
                            rel)
            self.assertTrue('load_verified_native' in src, rel)

    def test_chat_api_defaults_ordinary(self):
        with open(os.path.join(ROOT, 'scripts', 'chat_api.py'), encoding='utf-8') as f:
            src = f.read()
        self.assertIn('"open_thinking": False', src)

    def test_eval_understanding_generate(self):
        d = tempfile.mkdtemp(dir=_TMP_ROOT)
        model = _build_tiny(self.vocab, hidden=16, layers=2, heads=2, kv=1)
        _make_verified(d, 'full_sft', model, self.tok)
        import scripts.eval_understanding as eu
        ckpt = __import__('pathlib').Path(d) / 'full_sft_16.pth'
        outdir = __import__('pathlib').Path(d) / 'preds'
        result = eu.generate(ckpt, [('t', [{'instruction': 'hi'}])], outdir, 2, 16, 2)
        self.assertEqual(result[0][0]['instruction'], 'hi')
        self.assertTrue((outdir / 't_predictions.jsonl').exists())


class ApiNoPortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        cls.vocab = len(cls.tok)
        import scripts.serve_openai_api as srv
        cls.srv = srv

    def _wire(self):
        srv = self.srv
        srv.device = 'cpu'
        srv.tokenizer = self.tok
        srv.model = _scripted(self.vocab, [[ORD_A, TURN_END, ORD_B]])
        srv.CHAT_STOP = [DOC_END, TURN_END]

    def test_non_stream_structure(self):
        self._wire()
        req = self.srv.ChatRequest(model='wameed', messages=[{'role': 'user', 'content': 'hi'}],
                                   stream=False, temperature=0.0, max_tokens=4)
        res = self.srv.chat_completions(req)
        self.assertEqual(res['model'], 'wameed')
        self.assertEqual(res['choices'][0]['message']['role'], 'assistant')
        self.assertIn(res['choices'][0]['finish_reason'], ('stop', 'tool_calls'))

    def test_stream_no_port(self):
        self._wire()
        chunks = list(self.srv.generate_stream_response(
            [{'role': 'user', 'content': 'hi'}], 0.0, 1.0, 4, None, False))
        self.assertTrue(chunks)
        self.assertFalse(any('"error"' in c for c in chunks), chunks)
        finished = [c for c in chunks if '"finish_reason"' in c]
        self.assertTrue(finished)
        text = ''.join(json.loads(c)['choices'][0]['delta'].get('content', '')
                       for c in chunks if '"delta"' in c)
        self.assertTrue(isinstance(text, str))


if __name__ == '__main__':
    unittest.main(verbosity=2)
