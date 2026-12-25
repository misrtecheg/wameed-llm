"""P5.7.2 pre-move contracts: tokenizer training input extraction utility."""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: F401  (imported before trainer module at Base)
import trainer.train_tokenizer as tt


class TokenizerTrainUtilityContractTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(tt.DATA_PATH, ['../dataset/pretrain_real_arabic.jsonl'])
        self.assertEqual(tt.TOKENIZER_DIR, '../out/tokenizer_final')
        self.assertEqual(tt.VOCAB_SIZE, 8192)
        self.assertEqual(tt.SPECIAL_TOKENS_NUM, 36)
        self.assertEqual(tt.MIN_FREQUENCY, 1)
        self.assertEqual(tt.EOS_TOKEN, '<|endoftext|>')
        self.assertEqual(tt.MAX_LINES, 0)

    def test_get_texts_formats_limits_and_empty_error(self):
        work = tempfile.mkdtemp(prefix='wameed_p57_toktrain_')
        self.addCleanup(shutil.rmtree, work, True)
        data_text = os.path.join(work, 'txt.jsonl')
        with open(data_text, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'text': 'نص أول.'}, ensure_ascii=False) + '\n\n')
            f.write('سطر نصي خام\n')
            f.write(json.dumps({'text': '  '}) + '\n')
            f.write(json.dumps({'conversations': [
                {'role': 'user', 'content': 'سؤال'},
                {'role': 'assistant', 'content': 'جواب'}]},
                ensure_ascii=False) + '\n')
        data_text2 = os.path.join(work, 'txt2.txt')
        with open(data_text2, 'w', encoding='utf-8') as f:
            f.write('ملف ثانٍ\n')
        empty_data = os.path.join(work, 'empty.jsonl')
        with open(empty_data, 'w', encoding='utf-8') as f:
            f.write('\n{"text": "   "}\n')

        def collect(paths, max_lines=tt.MAX_LINES):
            return list(tt.get_texts(paths, max_lines=max_lines))

        expected = ['نص أول.', 'سطر نصي خام', 'سؤال\nجواب']
        self.assertEqual(collect(data_text), expected)
        self.assertEqual(collect(data_text, max_lines=2), expected[:2])
        self.assertEqual(collect([data_text, data_text2], max_lines=3), expected)

        paths = [empty_data]
        message = (
            f'No usable text in {paths}: each line should be {{"text": ...}} or '
            f'{{"conversations": [{{"role":..., "content":...}}, ...]}}. '
            f'Continuing training would only produce an empty vocabulary. '
            f'لا يوجد نص قابل للاستخدام في {paths}: يجب أن يكون كل سطر بصيغة {{"text": ...}} أو '
            f'{{"conversations": [...]}}، والمتابعة ستنتج قاموسًا فارغًا.')
        with self.assertRaises(ValueError) as ctx:
            collect(empty_data)
        self.assertEqual(str(ctx.exception), message)


if __name__ == '__main__':
    unittest.main()
