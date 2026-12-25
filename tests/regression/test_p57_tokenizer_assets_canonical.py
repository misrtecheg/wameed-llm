"""P5.7.2 regression: canonical tokenizer assets, compatibility copies and consumer wiring."""
import ast
import hashlib
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: F401  (imported before trainer utilities at Base)

from transformers import AutoTokenizer
import trainer.trainer_utils as tu
import wameed.runtime.checkpoints.schema as schema

SAMPLE_AR = '  القاهرة   هي عاصمة مصر.\n'


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode('utf-8'))


class CanonicalTokenizerAssetsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = {
            'canonical_json': os.path.join(ROOT, 'assets', 'tokenizers', 'arabic', 'tokenizer.json'),
            'canonical_config': os.path.join(ROOT, 'assets', 'tokenizers', 'arabic', 'tokenizer_config.json'),
            'canonical_legacy_txt': os.path.join(ROOT, 'assets', 'tokenizers', 'legacy', 'wameed_tokenizer.txt'),
            'model_json': os.path.join(ROOT, 'model', 'tokenizer.json'),
            'model_config': os.path.join(ROOT, 'model', 'tokenizer_config.json'),
            'dataset_json': os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json'),
            'dataset_txt': os.path.join(ROOT, 'dataset', 'wameed_tokenizer.txt'),
        }
        cls.model_tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))
        cls.canonical_tok = AutoTokenizer.from_pretrained(
            os.path.join(ROOT, 'assets', 'tokenizers', 'arabic'))

    def test_canonical_assets_bytes_match_compatibility_copies(self):
        expected = {
            'canonical_json': (774952, 'c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3'),
            'canonical_config': (13645, '1fa72ae55c85419b2f63336bab6d71efb345c22806e44e96be661c9f7510fbdf'),
            'canonical_legacy_txt': (499366, '416422f6c0751dffe189ab83c1738aa1774cb49c7da7d654790d9b5032121e54'),
        }
        raws = {}
        for key, path in self.paths.items():
            self.assertFalse(os.path.islink(path), key)
            with open(path, 'rb') as f:
                raw = f.read()
            raws[key] = raw
        for key, (size, digest) in expected.items():
            self.assertEqual((len(raws[key]), sha_bytes(raws[key])), (size, digest), key)
        self.assertEqual(raws['canonical_json'], raws['model_json'])
        self.assertEqual(raws['canonical_json'], raws['dataset_json'])
        self.assertEqual(raws['canonical_config'], raws['model_config'])
        self.assertEqual(raws['canonical_legacy_txt'], raws['dataset_txt'])

    def test_loaded_tokenizer_identity_matches_from_canonical_and_model_dirs(self):
        expected_vocab_sha = 'e03bd5e81d4848a93aa3c0f9906709b6e0cc0411c29978b569b28048ffce0bbc'
        expected_template_sha = '97c6a9ef3f8d35044f435bb7773f1af160a7328ab6e8d2e9d67702941320a711'
        expected_identity = '11bccd813030364b39bbab0f3b9aafb1c194c578829a4529f909e86857e10df7'
        expected_backend = '52bc95c56b36ab785f3f7efc0523604059614117583f321a08d670d6cb4e4e30'
        for tok in (self.model_tok, self.canonical_tok):
            self.assertEqual(type(tok).__name__, 'PreTrainedTokenizerFast')
            self.assertEqual(len(tok), 8192)
            self.assertEqual(sha_text(json_dumps_sorted(tok.get_vocab())), expected_vocab_sha)
            self.assertEqual(sha_text(tok.chat_template), expected_template_sha)
            self.assertEqual({
                k: [getattr(tok, k), getattr(tok, k + '_id')]
                for k in ('bos_token', 'eos_token', 'unk_token', 'pad_token')}, {
                'bos_token': ['<|im_start|>', 1],
                'eos_token': ['<|endoftext|>', 0],
                'unk_token': ['<|endoftext|>', 0],
                'pad_token': ['<|endoftext|>', 0]})
            ids = tok(SAMPLE_AR, add_special_tokens=False).input_ids
            self.assertEqual(ids, [256, 4018, 256, 256, 611, 5356, 1151, 49, 234])
            self.assertEqual(tu.tokenizer_identity(tok), expected_identity)
            self.assertEqual(sha_text(tu._tokenizer_backend_serialization(tok)),
                             expected_backend)
            self.assertEqual(schema.tokenizer_identity(tok), expected_identity)
        self.assertEqual(tu.tokenizer_identity(self.canonical_tok),
                         tu.tokenizer_identity(self.model_tok))

    def test_chosen_consumer_wires_canonical_pair(self):
        path = os.path.join(ROOT, 'scripts', 'eval_understanding.py')
        with open(path, encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=path)
        values = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == 'load_verified_native'):
                for kw in node.keywords:
                    if kw.arg == 'tokenizer_path':
                        values.append(ast.unparse(kw.value))
        self.assertEqual(len(values), 1)
        self.assertIn("'assets'", values[0])
        self.assertIn("'tokenizers'", values[0])
        self.assertIn("'arabic'", values[0])
        self.assertNotIn("'model'", values[0])


def json_dumps_sorted(obj):
    import json
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


if __name__ == '__main__':
    unittest.main()
