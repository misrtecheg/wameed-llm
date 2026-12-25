"""P5.7.2 pre-move contracts: special token resolution and stop trimming."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer
import trainer.runtime_resolution as rr


class SpecialTokenContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))

    def test_constants_resolution_and_stop_sets(self):
        self.assertEqual(rr.DOC_END_TOKEN, '<|endoftext|>')
        self.assertEqual(rr.TURN_END_TOKEN, '<|im_end|>')
        self.assertEqual(rr._DOC_END_EXPECTED_ID, 0)
        self.assertEqual(rr._TURN_END_EXPECTED_ID, 2)
        self.assertEqual(rr.EMPTY_REASONING_WRAPPER, '<think>\n\n</think>\n\n')
        self.assertEqual(rr._MASK_BASE,
                         'WAMEED_EMPTY_REASONING_SENTINEL_9f3a7c')
        resolved = rr.resolve_special_ids(self.tok, strict=True)
        self.assertEqual(resolved, {
            'doc_end': 0, 'turn_end': 2, 'pad': 0, 'bos': 1, 'unk': 0,
            'chat_stop': [0, 2], 'raw_stop': [0]})
        self.assertEqual(rr.chat_stop_ids(self.tok), [0, 2])

    def test_cut_after_first_stop_variants(self):
        trim_ids = torch.tensor([10, 11, 2, 12, 0, 13])
        self.assertEqual(rr.cut_after_first_stop(trim_ids, [0, 2]).tolist(),
                         [10, 11])
        self.assertEqual(rr.cut_after_first_stop(trim_ids, 2).tolist(),
                         [10, 11])
        self.assertEqual(rr.cut_after_first_stop(trim_ids, None).tolist(),
                         [10, 11, 2, 12, 0, 13])
        self.assertEqual(rr.cut_after_first_stop(trim_ids, (0, 2)).tolist(),
                         [10, 11])
        self.assertEqual(
            rr.cut_after_first_stop(torch.tensor([5, 6]), [0, 2]).tolist(),
            [5, 6])

    def test_strict_resolution_rejects_malformed_special_token_proxies(self):
        base = self.tok

        class Proxy:
            def __init__(self, **over):
                self._over = over
                for k in ('bos_token', 'eos_token', 'unk_token', 'pad_token',
                          'bos_token_id', 'eos_token_id', 'unk_token_id',
                          'pad_token_id'):
                    setattr(self, k, over[k] if k in over
                            else getattr(base, k))

            def get_vocab(self):
                v = dict(base.get_vocab())
                v.update(self._over.get('vocab', {}))
                return v

            def convert_tokens_to_ids(self, t):
                if 'convert_raise' in self._over and t == self._over['convert_raise']:
                    raise RuntimeError('lookup failed')
                if 'convert' in self._over and t in self._over['convert']:
                    return self._over['convert'][t]
                if t in self._over.get('vocab', {}):
                    return self._over['vocab'][t]
                return base.convert_tokens_to_ids(t)

            def convert_ids_to_tokens(self, i):
                for k, v in self._over.get('vocab', {}).items():
                    if v == i:
                        return k
                return base.convert_ids_to_tokens(i)

        class MissingProxy(Proxy):
            def get_vocab(self):
                v = dict(base.get_vocab())
                v.pop(rr.TURN_END_TOKEN, None)
                return v

        class RoundTripProxy(Proxy):
            def convert_ids_to_tokens(self, i):
                if i == 2:
                    return '<|wrong|>'
                return base.convert_ids_to_tokens(i)

        probes = {
            'missing_turn': (MissingProxy(),
                             "assistant turn-end token '<|im_end|>' is not in the loaded vocabulary"),
            'eos_not_in_vocab': (
                Proxy(eos_token='<|missing|>'),
                "document-end token '<|missing|>' is not in the loaded vocabulary"),
            'convert_raise_turn': (
                Proxy(convert_raise=rr.TURN_END_TOKEN),
                "assistant turn-end token '<|im_end|>' lookup failed: lookup failed"),
            'unk_alias_turn': (
                Proxy(vocab={rr.TURN_END_TOKEN: 0},
                      convert={rr.TURN_END_TOKEN: 0}),
                "document-end id 0 round-trips to '<|im_end|>' instead of '<|endoftext|>'"),
            'roundtrip_mismatch': (
                RoundTripProxy(),
                "assistant turn-end id 2 round-trips to '<|wrong|>' instead of '<|im_end|>'"),
        }
        for name, (proxy, message) in probes.items():
            with self.assertRaises(Exception) as ctx:
                rr.resolve_special_ids(proxy, strict=True)
            exc = ctx.exception
            self.assertEqual(type(exc).__name__, 'ResolutionError', name)
            self.assertEqual(getattr(exc, 'code', None), 9, name)
            self.assertEqual(str(exc), message, name)


if __name__ == '__main__':
    unittest.main()
