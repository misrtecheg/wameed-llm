"""P5.7.2 regression: special-token owner, adapters and stop-id contracts."""
import ast
import inspect
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer

from wameed.runtime.loading import resolution
from wameed.tokenization import special_tokens as st
import trainer.runtime_resolution as rr


class SpecialTokenOwnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))

    def test_owner_constants_bindings_signatures_and_lightweight_imports(self):
        self.assertEqual(st.DOC_END_TOKEN, '<|endoftext|>')
        self.assertEqual(st.TURN_END_TOKEN, '<|im_end|>')
        self.assertEqual(st._DOC_END_EXPECTED_ID, 0)
        self.assertEqual(st._TURN_END_EXPECTED_ID, 2)
        self.assertEqual(st.E_DIMS, 9)
        self.assertEqual(rr.DOC_END_TOKEN, st.DOC_END_TOKEN)
        self.assertEqual(rr.TURN_END_TOKEN, st.TURN_END_TOKEN)
        self.assertEqual(rr._DOC_END_EXPECTED_ID, st._DOC_END_EXPECTED_ID)
        self.assertEqual(rr._TURN_END_EXPECTED_ID, st._TURN_END_EXPECTED_ID)
        self.assertEqual(rr.E_DIMS, st.E_DIMS)
        self.assertIs(rr.ResolutionError, resolution.ResolutionError)
        self.assertEqual(str(inspect.signature(st.resolve_special_ids)),
                         '(tokenizer, strict=True)')
        self.assertEqual(str(inspect.signature(st.chat_stop_ids)), '(tokenizer)')
        self.assertEqual(str(inspect.signature(st.cut_after_first_stop)),
                         '(new_ids, stop_ids)')
        self.assertEqual(str(inspect.signature(rr.resolve_special_ids)),
                         '(tokenizer, strict=True)')
        self.assertEqual(str(inspect.signature(rr._resolve_special_token)),
                         '(tokenizer, token, label, vocab, expected_id=None)')
        self.assertEqual(str(inspect.signature(rr._check_special_attr)),
                         '(tokenizer, attr, expected, label)')
        self.assertEqual(str(inspect.signature(rr.chat_stop_ids)), '(tokenizer)')
        self.assertEqual(str(inspect.signature(rr.cut_after_first_stop)),
                         '(new_ids, stop_ids)')

        with open(os.path.join(ROOT, 'wameed', 'tokenization', 'special_tokens.py'),
                  encoding='utf-8') as f:
            tree = ast.parse(f.read())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module)
        self.assertEqual(imports, [])

    def test_genuine_tracked_tokenizer_resolution_and_trimming(self):
        expected = {
            'doc_end': 0, 'turn_end': 2, 'pad': 0, 'bos': 1, 'unk': 0,
            'chat_stop': [0, 2], 'raw_stop': [0]}
        self.assertEqual(st.resolve_special_ids(self.tok, strict=True), expected)
        self.assertEqual(rr.resolve_special_ids(self.tok, strict=True), expected)
        self.assertEqual(st.chat_stop_ids(self.tok), [0, 2])
        self.assertEqual(rr.chat_stop_ids(self.tok), [0, 2])
        self.assertEqual(st.resolve_special_ids(self.tok, strict=False), expected)

        vocab = self.tok.get_vocab()
        self.assertEqual(
            rr._resolve_special_token(self.tok, self.tok.eos_token, 'document-end',
                                      vocab, expected_id=0), 0)
        self.assertEqual(rr._check_special_attr(self.tok, 'eos_token_id', 0,
                                                'document-end'), 0)

        trim_ids = torch.tensor([10, 11, 2, 12, 0, 13])
        self.assertEqual(st.cut_after_first_stop(trim_ids, [0, 2]).tolist(), [10, 11])
        self.assertEqual(st.cut_after_first_stop(trim_ids, 2).tolist(), [10, 11])
        self.assertEqual(st.cut_after_first_stop(trim_ids, (0, 2)).tolist(), [10, 11])
        self.assertEqual(st.cut_after_first_stop(trim_ids, None).tolist(),
                         [10, 11, 2, 12, 0, 13])
        self.assertEqual(st.cut_after_first_stop(torch.tensor([5, 6]), [0, 2]).tolist(),
                         [5, 6])
        self.assertEqual(rr.cut_after_first_stop(trim_ids, [0, 2]).tolist(), [10, 11])

    def setUp(self):
        base = self.tok

        class Proxy:
            def __init__(self, **over):
                self._over = over
                for key in ('bos_token', 'eos_token', 'unk_token', 'pad_token',
                            'bos_token_id', 'eos_token_id', 'unk_token_id',
                            'pad_token_id'):
                    setattr(self, key, over[key] if key in over
                            else getattr(base, key))

            def get_vocab(self):
                vocab = dict(base.get_vocab())
                vocab.update(self._over.get('vocab', {}))
                return vocab

            def convert_tokens_to_ids(self, token):
                if 'convert_raise' in self._over and token == self._over['convert_raise']:
                    raise RuntimeError('lookup failed')
                if 'convert' in self._over and token in self._over['convert']:
                    return self._over['convert'][token]
                if token in self._over.get('vocab', {}):
                    return self._over['vocab'][token]
                return base.convert_tokens_to_ids(token)

            def convert_ids_to_tokens(self, index):
                return base.convert_ids_to_tokens(index)

        class MissingTurnProxy(Proxy):
            def get_vocab(self):
                vocab = dict(base.get_vocab())
                vocab.pop(st.TURN_END_TOKEN, None)
                return vocab

        self.proxy_cls = Proxy
        self.missing_turn = MissingTurnProxy()

    def _assert_package_error(self, fn, message):
        with self.assertRaises(Exception) as ctx:
            fn()
        exc = ctx.exception
        self.assertIs(type(exc), st.ResolutionError)
        self.assertEqual(exc.code, 9)
        self.assertEqual(exc.msg, message)
        self.assertEqual(str(exc), message)
        return exc

    def _assert_adapter_error(self, fn, message):
        with self.assertRaises(Exception) as ctx:
            fn()
        exc = ctx.exception
        self.assertIs(type(exc), resolution.ResolutionError)
        self.assertEqual(exc.code, 9)
        self.assertEqual(exc.msg, message)
        self.assertEqual(str(exc), message)
        return exc

    def test_missing_and_unknown_special_tokens_rejected_same_contract(self):
        Proxy = self.proxy_cls
        probes = {
            'missing_turn': (
                self.missing_turn,
                "assistant turn-end token '<|im_end|>' is not in the loaded vocabulary"),
            'eos_not_in_vocab': (
                Proxy(eos_token='<|missing|>'),
                "document-end token '<|missing|>' is not in the loaded vocabulary"),
            'convert_raise_turn': (
                Proxy(convert_raise=st.TURN_END_TOKEN),
                "assistant turn-end token '<|im_end|>' lookup failed: lookup failed"),
            'unk_substitution_turn': (
                Proxy(vocab={st.TURN_END_TOKEN: 0}, convert={st.TURN_END_TOKEN: 0}),
                "assistant turn-end token '<|im_end|>' was substituted with the unknown-token id 0"),
            'missing_eos_attr': (
                Proxy(eos_token=None),
                "document-end token is missing or not a string: None"),
        }
        for name, (proxy, message) in probes.items():
            with self.subTest(name=name):
                self._assert_package_error(
                    lambda: st.resolve_special_ids(proxy, strict=True), message)
                self._assert_adapter_error(
                    lambda: rr.resolve_special_ids(proxy, strict=True), message)

        vocab = self.tok.get_vocab()
        self._assert_adapter_error(
            lambda: rr._resolve_special_token(self.tok, '<|missing|>', 'document-end',
                                              vocab, expected_id=0),
            "document-end token '<|missing|>' is not in the loaded vocabulary")

    def test_ambiguous_stop_ids_rejected(self):
        Proxy = self.proxy_cls
        colliding = Proxy(eos_token=st.TURN_END_TOKEN, pad_token=st.TURN_END_TOKEN,
                          eos_token_id=2, pad_token_id=2,
                          bos_token=None, unk_token=None)
        message = 'document-end id 2 collides with assistant turn-end id 2'
        self._assert_package_error(
            lambda: st.resolve_special_ids(colliding, strict=False), message)
        self._assert_adapter_error(
            lambda: rr.resolve_special_ids(colliding, strict=False), message)

        duplicate = {'doc_end': 2, 'turn_end': 2, 'pad': 2, 'bos': 1, 'unk': 0,
                     'chat_stop': [2, 2], 'raw_stop': [2]}
        dup_message = 'chat stops must be two distinct resolved end ids: [2, 2]'
        with mock.patch.object(st, 'resolve_special_ids', return_value=duplicate):
            self._assert_package_error(
                lambda: st.chat_stop_ids(self.tok), dup_message)
        with mock.patch.object(rr, 'resolve_special_ids', return_value=duplicate):
            self._assert_adapter_error(
                lambda: rr.chat_stop_ids(self.tok), dup_message)


if __name__ == '__main__':
    unittest.main()
