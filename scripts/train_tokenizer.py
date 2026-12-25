"""Tokenizer training CLI adapter / محوّل سطر أوامر تدريب المجزّئ.

The training implementation lives in wameed/tokenization/train.py. Default corpus and output
paths keep their legacy repository locations (dataset/ and out/) independent of the working
directory; explicit --data_path and --tokenizer_dir arguments are forwarded unchanged.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wameed.tokenization import train as _train

DEFAULT_DATA_PATH = [os.path.join(ROOT, 'dataset', 'pretrain_real_arabic.jsonl')]
DEFAULT_TOKENIZER_DIR = os.path.join(ROOT, 'out', 'tokenizer_final')


def build_parser():
    return _train.build_parser(default_data_path=DEFAULT_DATA_PATH,
                               default_tokenizer_dir=DEFAULT_TOKENIZER_DIR)


def main(argv=None):
    return _train.main(argv, default_data_path=DEFAULT_DATA_PATH,
                       default_tokenizer_dir=DEFAULT_TOKENIZER_DIR)


if __name__ == '__main__':
    main()
