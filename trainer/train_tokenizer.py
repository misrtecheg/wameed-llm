"""Compatibility adapter for tokenizer training / مدخل توافق لتدريب المجزّئ.

Note: It is not recommended to re-train the tokenizer. Wameed-LLM already includes one.
This module is for learning and reference only. Training models with different tokenizers
will lead to inconsistent outputs and reduce model reusability in the community.
ملاحظة: لا يُنصح بإعادة تدريب المجزّئ ("القاموس")، فـWameed يتضمن واحدًا بالفعل؛ هذا
المدخل للتعلم والمرجع فقط. تدريب نماذج بمعاجم مختلفة يؤدي إلى مخرجات غير موحدة ويقلل
إمكانية إعادة استخدام النماذج في المجتمع.

The training implementation lives in wameed/tokenization/train.py. This legacy entrypoint
keeps the existing CLI working-directory defaults, imports and function signatures.
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from wameed.tokenization import train as _train
from wameed.tokenization.train import (
    DATA_PATH,
    TOKENIZER_DIR,
    VOCAB_SIZE,
    SPECIAL_TOKENS_NUM,
    MIN_FREQUENCY,
    EOS_TOKEN,
    MAX_LINES,
    get_texts,
    build_parser,
)


def train_tokenizer(data_path, tokenizer_dir, vocab_size, special_tokens_num=SPECIAL_TOKENS_NUM, min_frequency=MIN_FREQUENCY):
    return _train.train_tokenizer(data_path, tokenizer_dir, vocab_size,
                                  special_tokens_num=special_tokens_num,
                                  min_frequency=min_frequency)


def eval_tokenizer(tokenizer_dir):
    return _train.eval_tokenizer(tokenizer_dir)


def main(argv=None):
    return _train.main(argv, train_fn=train_tokenizer, eval_fn=eval_tokenizer)


if __name__ == '__main__':
    main()
