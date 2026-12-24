"""P3 prompt formatting, offline API and client behavior tests."""
import json
import os
import tempfile
import unittest
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from transformers import AutoTokenizer

import trainer.runtime_resolution as rr
from tests.fixtures.runtime_support import (
    DOC_END, MODEL_DIR, ORD_A, ORD_B, TURN_END, _build_tiny, _make_verified,
    _scripted, begin_module, end_module,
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
