"""P5.7.2 regression: tokenizer training owner, CLI adapters and argument forwarding."""
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: F401  (imported before trainer modules at Base)
import trainer.train_tokenizer as legacy
import scripts.train_tokenizer as script
from wameed.tokenization import train as pkg


class RecordingDouble:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


class TokenizerTrainCliTests(unittest.TestCase):
    def test_owner_constants_signatures_and_legacy_bindings(self):
        for name in ('DATA_PATH', 'TOKENIZER_DIR', 'VOCAB_SIZE', 'SPECIAL_TOKENS_NUM',
                     'MIN_FREQUENCY', 'EOS_TOKEN', 'MAX_LINES'):
            self.assertEqual(getattr(legacy, name), getattr(pkg, name), name)
        self.assertIs(legacy.get_texts, pkg.get_texts)
        legacy_sig = inspect.signature(legacy.train_tokenizer)
        pkg_sig = inspect.signature(pkg.train_tokenizer)
        self.assertEqual(list(legacy_sig.parameters), list(pkg_sig.parameters))
        self.assertEqual(legacy_sig.parameters['special_tokens_num'].default,
                         pkg.SPECIAL_TOKENS_NUM)
        self.assertEqual(legacy_sig.parameters['min_frequency'].default,
                         pkg.MIN_FREQUENCY)
        self.assertEqual(list(inspect.signature(legacy.eval_tokenizer).parameters),
                         ['tokenizer_dir'])

    def test_legacy_cli_defaults_and_recording_double_forwarding(self):
        defaults = legacy.build_parser().parse_args([])
        self.assertEqual(defaults.data_path, ['../dataset/pretrain_real_arabic.jsonl'])
        self.assertEqual(defaults.tokenizer_dir, '../out/tokenizer_final')
        self.assertEqual(defaults.vocab_size, 8192)
        self.assertEqual(defaults.min_frequency, 1)

        train, evaluate = RecordingDouble(), RecordingDouble()
        with mock.patch.object(legacy, 'train_tokenizer', train), \
                mock.patch.object(legacy, 'eval_tokenizer', evaluate):
            legacy.main(['--data_path', 'a.jsonl', 'b.txt', '--tokenizer_dir', 'rel/out',
                         '--vocab_size', '77', '--min_frequency', '3'])
        self.assertEqual(train.calls, [((['a.jsonl', 'b.txt'], 'rel/out', 77),
                                        {'min_frequency': 3})])
        self.assertEqual(evaluate.calls, [(('rel/out',), {})])

        train_default, evaluate_default = RecordingDouble(), RecordingDouble()
        with mock.patch.object(legacy, 'train_tokenizer', train_default), \
                mock.patch.object(legacy, 'eval_tokenizer', evaluate_default):
            legacy.main([])
        self.assertEqual(train_default.calls, [(
            (['../dataset/pretrain_real_arabic.jsonl'], '../out/tokenizer_final', 8192),
            {'min_frequency': 1})])
        self.assertEqual(evaluate_default.calls, [(('../out/tokenizer_final',), {})])

    def test_scripts_adapter_defaults_paths_forwarding_and_output_destination(self):
        expected_data = os.path.join(ROOT, 'dataset', 'pretrain_real_arabic.jsonl')
        expected_out = os.path.join(ROOT, 'out', 'tokenizer_final')
        defaults = script.build_parser().parse_args([])
        self.assertEqual(defaults.data_path, [expected_data])
        self.assertEqual(defaults.tokenizer_dir, expected_out)
        self.assertEqual(defaults.vocab_size, 8192)
        self.assertEqual(defaults.min_frequency, 1)

        work = tempfile.mkdtemp(prefix='wameed_p57_cli_')
        self.addCleanup(shutil.rmtree, work, True)
        data = os.path.join(work, 'corpus.jsonl')
        with open(data, 'w', encoding='utf-8') as f:
            f.write('{"text": "نص."}\n')
        outdir = os.path.join(work, 'tokenizer_out')
        train, evaluate = RecordingDouble(), RecordingDouble()
        with mock.patch.object(pkg, 'train_tokenizer', train), \
                mock.patch.object(pkg, 'eval_tokenizer', evaluate):
            script.main(['--data_path', data, '--tokenizer_dir', outdir,
                         '--vocab_size', '512', '--min_frequency', '5'])
        self.assertEqual(train.calls, [(([data], outdir, 512), {'min_frequency': 5})])
        self.assertEqual(evaluate.calls, [((outdir,), {})])
        self.assertFalse(os.path.exists(outdir))

        train_rel, evaluate_rel = RecordingDouble(), RecordingDouble()
        with mock.patch.object(pkg, 'train_tokenizer', train_rel), \
                mock.patch.object(pkg, 'eval_tokenizer', evaluate_rel):
            script.main(['--data_path', 'relative/a.jsonl', 'relative/b.txt',
                         '--tokenizer_dir', 'relative/out'])
        self.assertEqual(train_rel.calls, [((['relative/a.jsonl', 'relative/b.txt'],
                                             'relative/out', 8192),
                                            {'min_frequency': 1})])
        self.assertEqual(evaluate_rel.calls, [(('relative/out',), {})])

        train_cwd, evaluate_cwd = RecordingDouble(), RecordingDouble()
        previous = os.getcwd()
        os.chdir(work)
        try:
            with mock.patch.object(pkg, 'train_tokenizer', train_cwd), \
                    mock.patch.object(pkg, 'eval_tokenizer', evaluate_cwd):
                script.main([])
        finally:
            os.chdir(previous)
        self.assertEqual(train_cwd.calls, [(([expected_data], expected_out, 8192),
                                            {'min_frequency': 1})])
        self.assertEqual(evaluate_cwd.calls, [((expected_out,), {})])

    def test_help_and_options_for_script_and_legacy_commands(self):
        env = dict(os.environ)
        env.update({'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
        commands = [
            ([sys.executable, '-B', os.path.join(ROOT, 'scripts', 'train_tokenizer.py'),
              '--help'], ROOT),
            ([sys.executable, '-B', 'train_tokenizer.py', '--help'],
             os.path.join(ROOT, 'trainer')),
        ]
        for args, cwd in commands:
            with self.subTest(cwd=cwd):
                result = subprocess.run(args, cwd=cwd, env=env, capture_output=True,
                                        text=True, encoding='utf-8', errors='replace',
                                        timeout=60, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                out = result.stdout
                self.assertIn('usage: train_tokenizer.py', out)
                self.assertIn('Arabic tokenizer trainer', out)
                for option in ('--data_path', '--tokenizer_dir', '--vocab_size',
                               '--min_frequency'):
                    self.assertIn(option, out)


if __name__ == '__main__':
    unittest.main()
