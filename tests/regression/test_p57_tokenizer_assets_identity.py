"""P5.7.2 pre-move contracts: tracked tokenizer assets and identity hashes."""
import hashlib
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: F401  (imported before trainer utilities at Base)

from transformers import AutoTokenizer
import trainer.trainer_utils as tu
import wameed.runtime.checkpoints.schema as schema


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode('utf-8'))


SAMPLE_AR = '  القاهرة   هي عاصمة مصر.\n'


class TokenizerAssetIdentityContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = {
            'model_tokenizer_json': os.path.join(ROOT, 'model', 'tokenizer.json'),
            'model_tokenizer_config': os.path.join(ROOT, 'model', 'tokenizer_config.json'),
            'dataset_tokenizer_json': os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json'),
            'dataset_tokenizer_txt': os.path.join(ROOT, 'dataset', 'wameed_tokenizer.txt'),
        }
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))

    def test_tracked_asset_bytes_are_exact_and_json_pair_matches(self):
        expected = {
            'model_tokenizer_json': (774952, 40150, 40150,
                                     'c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3'),
            'dataset_tokenizer_json': (774952, 40150, 40150,
                                       'c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3'),
            'model_tokenizer_config': (13645, 334, 334,
                                       '1fa72ae55c85419b2f63336bab6d71efb345c22806e44e96be661c9f7510fbdf'),
            'dataset_tokenizer_txt': (499366, 5000, 5000,
                                      '416422f6c0751dffe189ab83c1738aa1774cb49c7da7d654790d9b5032121e54'),
        }
        raws = {}
        for key, path in self.paths.items():
            with open(path, 'rb') as f:
                raw = f.read()
            raws[key] = raw
            exp = expected[key]
            self.assertEqual(
                (len(raw), raw.count(b'\n'), raw.count(b'\r\n'), sha_bytes(raw)),
                exp, key)
        self.assertEqual(raws['model_tokenizer_json'],
                         raws['dataset_tokenizer_json'])

    def test_loaded_tokenizer_contract_and_identity(self):
        tok = self.tok
        self.assertEqual(type(tok).__name__, 'PreTrainedTokenizerFast')
        self.assertEqual(len(tok), 8192)
        vocab = tok.get_vocab()
        self.assertEqual(len(vocab), 8192)
        self.assertEqual(
            sha_text(json.dumps(vocab, sort_keys=True, ensure_ascii=False)),
            'e03bd5e81d4848a93aa3c0f9906709b6e0cc0411c29978b569b28048ffce0bbc')
        self.assertEqual({
            k: [getattr(tok, k), getattr(tok, k + '_id')]
            for k in ('bos_token', 'eos_token', 'unk_token', 'pad_token')}, {
            'bos_token': ['<|im_start|>', 1],
            'eos_token': ['<|endoftext|>', 0],
            'unk_token': ['<|endoftext|>', 0],
            'pad_token': ['<|endoftext|>', 0]})
        self.assertEqual(list(tok.additional_special_tokens), [
            '<|im_start|>', '<|im_end|>', '<|object_ref_start|>',
            '<|object_ref_end|>', '<|box_start|>', '<|box_end|>',
            '<|quad_start|>', '<|quad_end|>', '<|vision_start|>',
            '<|vision_end|>', '<|vision_pad|>', '<|image_pad|>',
            '<|video_pad|>', '<|audio_start|>', '<|audio_end|>',
            '<|audio_pad|>', '<tts_pad>', '<tts_text_bos>',
            '<tts_text_eod>', '<tts_text_bos_single>'])
        self.assertEqual(sha_text(tok.chat_template),
                         '97c6a9ef3f8d35044f435bb7773f1af160a7328ab6e8d2e9d67702941320a711')
        ids = tok(SAMPLE_AR, add_special_tokens=False).input_ids
        self.assertEqual(ids, [256, 4018, 256, 256, 611, 5356, 1151, 49, 234])
        self.assertEqual(tok.decode(ids), SAMPLE_AR)
        chat_raw = tok.apply_chat_template([
            {'role': 'user', 'content': SAMPLE_AR},
            {'role': 'assistant', 'content': 'نعم.', 'reasoning_content': 'سبب'},
            {'role': 'user', 'content': 'شكرًا'}],
            tokenize=False, open_thinking=True, add_generation_prompt=True)
        self.assertEqual(sha_text(chat_raw),
                         '067efe97e90f7349a9b5ed806c6e41b0daadaa051f76f48e6ad3e57a0172dca5')
        self.assertEqual(tu.tokenizer_identity(tok),
                         '11bccd813030364b39bbab0f3b9aafb1c194c578829a4529f909e86857e10df7')
        self.assertEqual(sha_text(tu._tokenizer_backend_serialization(tok)),
                         '52bc95c56b36ab785f3f7efc0523604059614117583f321a08d670d6cb4e4e30')
        self.assertEqual(schema.tokenizer_identity(tok), tu.tokenizer_identity(tok))
        self.assertEqual(
            tu.load_tokenizer_vocab_size(self.paths['model_tokenizer_json']),
            8192)

    def test_vocab_size_helper_counts_added_tokens_and_rejects_empty(self):
        tmp = tempfile.mkdtemp(prefix='wameed_p57_vocab_')
        self.addCleanup(lambda: __import__('shutil').rmtree(tmp, True))
        path = os.path.join(tmp, 'tok.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'model': {'vocab': {'a': 0, 'b': 2}},
                       'added_tokens': [{'id': 5}, {'id': None}]}, f)
        self.assertEqual(tu.load_tokenizer_vocab_size(path), 6)
        empty = os.path.join(tmp, 'empty.json')
        with open(empty, 'w', encoding='utf-8') as f:
            json.dump({'model': {'vocab': {}}}, f)
        with self.assertRaises(ValueError) as ctx:
            tu.load_tokenizer_vocab_size(empty)
        self.assertEqual(
            str(ctx.exception),
            f'No vocabulary found in {empty} / لا يوجد قاموس في {empty}')


if __name__ == '__main__':
    unittest.main()
