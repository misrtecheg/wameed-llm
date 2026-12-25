"""P5.7.2 regression: tokenization identity owner, moved bindings and fingerprints."""
import ast
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: F401  (imported before trainer modules at Base)

from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import trainer.trainer_utils as tu
import wameed.runtime.checkpoints.schema as schema
from wameed.tokenization import identity as ident

GENUINE_IDENTITY = '11bccd813030364b39bbab0f3b9aafb1c194c578829a4529f909e86857e10df7'
GENUINE_BACKEND_SHA = '52bc95c56b36ab785f3f7efc0523604059614117583f321a08d670d6cb4e4e30'
GENUINE_VOCAB_SHA = 'e03bd5e81d4848a93aa3c0f9906709b6e0cc0411c29978b569b28048ffce0bbc'


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class TokenizationIdentityOwnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.json_path = os.path.join(ROOT, 'model', 'tokenizer.json')
        with open(cls.json_path, encoding='utf-8') as f:
            cls.raw = json.load(f)
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))

    def _variant(self, raw):
        backend = Tokenizer.from_str(json.dumps(raw))
        return PreTrainedTokenizerFast(
            tokenizer_object=backend,
            eos_token=self.tok.eos_token,
            bos_token=self.tok.bos_token,
            unk_token=self.tok.unk_token,
            pad_token=self.tok.pad_token,
            additional_special_tokens=list(self.tok.additional_special_tokens),
            chat_template=self.tok.chat_template)

    def test_owner_bindings_and_lightweight_imports(self):
        self.assertIs(ident.tokenizer_identity, schema.tokenizer_identity)
        self.assertIs(ident.tokenizer_identity, tu.tokenizer_identity)
        self.assertIs(ident._tokenizer_backend_serialization,
                      schema._tokenizer_backend_serialization)
        self.assertIs(ident._tokenizer_backend_serialization,
                      tu._tokenizer_backend_serialization)
        self.assertEqual(ident.TOKENIZER_IDENTITY_VERSION, 2)
        self.assertEqual(schema.TOKENIZER_IDENTITY_VERSION, 2)
        self.assertEqual(tu.TOKENIZER_IDENTITY_VERSION, 2)
        self.assertEqual(ident.SPECIAL_TOKEN_ATTRS, (
            'bos_token', 'eos_token', 'unk_token', 'pad_token',
            'sep_token', 'cls_token', 'mask_token', 'additional_special_tokens'))
        self.assertEqual(schema.SPECIAL_TOKEN_ATTRS, ident.SPECIAL_TOKEN_ATTRS)
        self.assertEqual(tu.SPECIAL_TOKEN_ATTRS, ident.SPECIAL_TOKEN_ATTRS)
        self.assertIs(ident.load_tokenizer_vocab_size, tu.load_tokenizer_vocab_size)

        with open(os.path.join(ROOT, 'wameed', 'tokenization', 'identity.py'),
                  encoding='utf-8') as f:
            tree = ast.parse(f.read())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module)
        self.assertEqual(imports, {'hashlib', 'json'})

        for rel, moved in (
                ('wameed/runtime/checkpoints/schema.py', 'tokenizer_identity'),
                ('trainer/trainer_utils.py', 'load_tokenizer_vocab_size')):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                tree = ast.parse(f.read(), filename=rel)
            defs = {node.name for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
            self.assertNotIn(moved, defs, rel)

    def test_genuine_tracked_tokenizer_fingerprint_exact(self):
        tok = self.tok
        self.assertEqual(tok.get_vocab().__len__(), 8192)
        self.assertEqual(sha_text(json.dumps(tok.get_vocab(), sort_keys=True,
                                             ensure_ascii=False)), GENUINE_VOCAB_SHA)
        self.assertEqual(ident.tokenizer_identity(tok), GENUINE_IDENTITY)
        self.assertEqual(schema.tokenizer_identity(tok), GENUINE_IDENTITY)
        self.assertEqual(tu.tokenizer_identity(tok), GENUINE_IDENTITY)
        self.assertEqual(sha_text(ident._tokenizer_backend_serialization(tok)),
                         GENUINE_BACKEND_SHA)
        self.assertEqual(ident.load_tokenizer_vocab_size(self.json_path), 8192)
        baseline = self._variant(self.raw)
        self.assertEqual(len(baseline), 8192)
        self.assertEqual(ident.tokenizer_identity(baseline), GENUINE_IDENTITY)
        self.assertEqual(
            sha_text(ident._tokenizer_backend_serialization(baseline)),
            GENUINE_BACKEND_SHA)

    def test_same_size_vocab_id_swap_changes_fingerprint(self):
        raw = copy.deepcopy(self.raw)
        vocab = raw['model']['vocab']
        token_a = next(k for k, v in vocab.items() if v == 100)
        token_b = next(k for k, v in vocab.items() if v == 101)
        vocab[token_a], vocab[token_b] = vocab[token_b], vocab[token_a]
        tok = self._variant(raw)
        self.assertEqual(len(tok), 8192)
        self.assertEqual(len(tok.get_vocab()), 8192)
        self.assertNotEqual(tok.get_vocab(), self.tok.get_vocab())
        self.assertEqual(
            ident.tokenizer_identity(tok),
            'b7f9c4088987c8e007f1fafd87b1320892bf37c123539de9c152f32899fa6f00')
        self.assertEqual(
            sha_text(ident._tokenizer_backend_serialization(tok)),
            '354a078813d96f855f062c74f42ae3f5e531cda2fc95e8aead9a2e87b4b77e22')
        self.assertNotEqual(ident.tokenizer_identity(tok), GENUINE_IDENTITY)
        self.assertNotEqual(sha_text(ident._tokenizer_backend_serialization(tok)),
                            GENUINE_BACKEND_SHA)

        work = tempfile.mkdtemp(prefix='wameed_p57_swap_')
        self.addCleanup(shutil.rmtree, work, True)
        path = os.path.join(work, 'tokenizer.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(raw, f)
        self.assertEqual(ident.load_tokenizer_vocab_size(path), 8192)

    def test_merge_and_normalization_changes_change_fingerprint(self):
        raw_merge = copy.deepcopy(self.raw)
        merges = raw_merge['model']['merges']
        merges[0], merges[1] = merges[1], merges[0]
        tok_merge = self._variant(raw_merge)
        self.assertEqual(len(tok_merge), 8192)
        self.assertEqual(tok_merge.get_vocab(), self.tok.get_vocab())
        self.assertEqual(
            ident.tokenizer_identity(tok_merge),
            '11a886c8a104c33fe4857960664eb1a49695045bded5b1313cd1ad4674ed5c84')
        self.assertEqual(
            sha_text(ident._tokenizer_backend_serialization(tok_merge)),
            '914aaecbcef99b3b7b030fd37990e358fee9c54ef643b32236975aaca976a172')
        self.assertNotEqual(ident.tokenizer_identity(tok_merge), GENUINE_IDENTITY)

        raw_norm = copy.deepcopy(self.raw)
        raw_norm['normalizer'] = {'type': 'NFKC'}
        tok_norm = self._variant(raw_norm)
        self.assertEqual(len(tok_norm), 8192)
        self.assertEqual(tok_norm.get_vocab(), self.tok.get_vocab())
        self.assertEqual(
            ident.tokenizer_identity(tok_norm),
            'b01f4e2c7154e0db8209827608582e2abf3f3edce12af688b46a49ebb96470a7')
        self.assertEqual(
            sha_text(ident._tokenizer_backend_serialization(tok_norm)),
            '2ed79e95225442c355ecea0982ea73e26a87e57f69854fecd14c97c5fa323ecb')
        self.assertNotEqual(ident.tokenizer_identity(tok_norm), GENUINE_IDENTITY)
        self.assertNotEqual(ident.tokenizer_identity(tok_norm),
                            ident.tokenizer_identity(tok_merge))

    def test_identity_error_semantics_and_vocab_helper_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            ident.tokenizer_identity(object())
        self.assertEqual(
            str(ctx.exception),
            'tokenizer exposes no backend tokenizer; cannot fingerprint backend serialization')

        class Backend:
            def __init__(self, raw):
                self._raw = raw

            def to_str(self):
                return self._raw

        class Fake:
            def __init__(self, raw):
                self._tokenizer = Backend(raw)

        with self.assertRaises(RuntimeError) as ctx:
            ident.tokenizer_identity(Fake(''))
        self.assertEqual(
            str(ctx.exception),
            'tokenizer backend to_str() returned an empty or non-string serialization')
        with self.assertRaises(RuntimeError) as ctx:
            ident.tokenizer_identity(Fake('{}'))
        self.assertEqual(
            str(ctx.exception),
            'tokenizer backend serialization must be a non-empty JSON object with a model section')

        work = tempfile.mkdtemp(prefix='wameed_p57_vocab_')
        self.addCleanup(shutil.rmtree, work, True)
        empty = os.path.join(work, 'empty.json')
        with open(empty, 'w', encoding='utf-8') as f:
            json.dump({'model': {'vocab': {}}}, f)
        with self.assertRaises(ValueError) as ctx:
            ident.load_tokenizer_vocab_size(empty)
        self.assertEqual(
            str(ctx.exception),
            f'No vocabulary found in {empty} / لا يوجد قاموس في {empty}')


if __name__ == '__main__':
    unittest.main()
