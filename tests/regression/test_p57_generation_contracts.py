"""P5.7.1 pre-move contracts: generation loop, cache, streaming and stops."""
import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from model.model_wameed import WameedConfig, WameedForCausalLM


class ListStreamer:
    def __init__(self):
        self.events = []

    def put(self, value):
        self.events.append(('put', value.detach().cpu().tolist()))

    def end(self):
        self.events.append(('end', None))


def dense_cfg():
    return WameedConfig(
        hidden_size=16, num_hidden_layers=2, vocab_size=48,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=32, max_position_embeddings=32,
        tie_word_embeddings=True)


def dense_model():
    torch.manual_seed(1234)
    model = WameedForCausalLM(dense_cfg())
    model.eval()
    return model


class GenerationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = dense_model()

    def test_greedy_multi_eos_and_stream_events(self):
        gen_ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10]])
        st = ListStreamer()
        out = self.model.generate(
            inputs=gen_ids, attention_mask=torch.ones_like(gen_ids),
            max_new_tokens=5, do_sample=False, eos_token_id=[0, 2],
            streamer=st, use_cache=True)
        self.assertEqual(out.tolist(), [
            [1, 5, 7, 9, 9, 9, 9, 9, 9],
            [2, 6, 8, 10, 10, 10, 10, 10, 10]])
        self.assertEqual(st.events, [
            ('put', [[1, 5, 7, 9], [2, 6, 8, 10]])]
            + [('put', [[9], [10]])] * 5
            + [('end', None)])

    def test_scripted_finished_rows_and_stopping_criteria_order(self):
        model = WameedForCausalLM(dense_cfg())
        script = [[5, 2, 7, 8, 9, 10, 11, 12], [6, 9, 0, 4, 5, 6, 7, 8]]
        state = {'base': None, 'step': 0}

        def scripted_forward(input_ids, attention_mask=None,
                             past_key_values=None, use_cache=False, **kw):
            seq = input_ids.shape[1]
            if state['base'] is None or seq <= state['base']:
                state['base'] = seq
                state['step'] = 0
            logits = torch.zeros(input_ids.shape[0], seq, 48)
            for b in range(input_ids.shape[0]):
                toks = script[b] if b < len(script) else script[0]
                t = toks[state['step']] if state['step'] < len(toks) else toks[-1]
                logits[b, -1, t] = 100.0
            state['step'] += 1
            return SimpleNamespace(logits=logits, past_key_values=None)

        model.forward = scripted_forward
        model.eval()
        st = ListStreamer()
        out = model.generate(
            inputs=torch.tensor([[1, 3], [4, 6]]),
            attention_mask=torch.ones(2, 2), max_new_tokens=5,
            do_sample=False, eos_token_id=[0, 2], streamer=st)
        self.assertEqual(out.tolist(), [[1, 3, 5, 2, 0], [4, 6, 6, 9, 0]])
        self.assertEqual(st.events, [
            ('put', [[1, 3], [4, 6]]),
            ('put', [[5], [6]]),
            ('put', [[2], [9]]),
            ('put', [[0], [0]]),
            ('end', None)])

        state['base'] = None
        state['step'] = 0
        calls = []

        def stopper(token_ids, scores):
            calls.append((token_ids.tolist(), scores))
            return torch.tensor([token_ids.shape[1] - 2 >= 2])

        st2 = ListStreamer()
        stopped = model.generate(
            inputs=torch.tensor([[1, 3], [4, 6]]),
            attention_mask=torch.ones(2, 2), max_new_tokens=5,
            do_sample=False, eos_token_id=None, streamer=st2,
            stopping_criteria=stopper)
        self.assertEqual(stopped.tolist(), [[1, 3, 5, 2], [4, 6, 6, 9]])
        self.assertEqual(st2.events, [
            ('put', [[1, 3], [4, 6]]),
            ('put', [[5], [6]]),
            ('put', [[2], [9]]),
            ('end', None)])
        self.assertEqual(calls, [
            ([[1, 3, 5], [4, 6, 6]], None),
            ([[1, 3, 5, 2], [4, 6, 6, 9]], None)])

    def test_sampling_cached_uncached_return_kv_scalar_eos_and_errors(self):
        gen_ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10]])
        torch.manual_seed(99)
        sampled = self.model.generate(
            inputs=gen_ids[:1], attention_mask=torch.ones(1, 4),
            max_new_tokens=4, do_sample=True, temperature=0.8,
            top_p=0.9, top_k=10, repetition_penalty=1.3,
            eos_token_id=None, use_cache=True)
        torch.manual_seed(99)
        sampled_nocache = self.model.generate(
            inputs=gen_ids[:1], attention_mask=torch.ones(1, 4),
            max_new_tokens=4, do_sample=True, temperature=0.8,
            top_p=0.9, top_k=10, repetition_penalty=1.3,
            eos_token_id=None, use_cache=False)
        self.assertEqual(sampled.tolist(), [[1, 5, 7, 9, 38, 38, 4, 46]])
        self.assertEqual(sampled_nocache.tolist(), [[1, 5, 7, 9, 38, 38, 4, 46]])

        rkv = self.model.generate(
            inputs=gen_ids[:1], attention_mask=torch.ones(1, 4),
            max_new_tokens=3, do_sample=False, eos_token_id=None,
            use_cache=True, return_kv=True)
        self.assertEqual(rkv['generated_ids'].tolist(), [[1, 5, 7, 9, 9, 9, 9]])
        self.assertEqual(len(rkv['past_kv']), 2)
        self.assertEqual(tuple(rkv['past_kv'][0][0].shape), (1, 6, 2, 4))
        self.assertEqual(tuple(rkv['past_kv'][0][1].shape), (1, 6, 2, 4))
        rkv_nocache = self.model.generate(
            inputs=gen_ids[:1], attention_mask=torch.ones(1, 4),
            max_new_tokens=3, do_sample=False, eos_token_id=None,
            use_cache=False, return_kv=True)
        self.assertEqual(rkv_nocache['generated_ids'].tolist(),
                         [[1, 5, 7, 9, 9, 9, 9]])
        self.assertIsNone(rkv_nocache['past_kv'])

        scalar_eos = self.model.generate(
            inputs=gen_ids[:1], attention_mask=torch.ones(1, 4),
            max_new_tokens=4, do_sample=False, eos_token_id=2,
            use_cache=True)
        self.assertEqual(scalar_eos.tolist(), [[1, 5, 7, 9, 9, 9, 9, 9]])

        for temp in (0.0, -1.0, float('inf')):
            with self.assertRaises(ValueError) as ctx:
                self.model.generate(inputs=gen_ids[:1], max_new_tokens=1,
                                    do_sample=True, temperature=temp)
            self.assertEqual(str(ctx.exception),
                             'Sampling temperature must be finite and positive')


if __name__ == '__main__':
    unittest.main()
