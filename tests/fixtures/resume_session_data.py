"""Synthetic data writers and CLI start argument builders for managed resume tests."""
import json
import os

from tests.fixtures.resume_session_support import TOK_JSON, TOK_PATH


def write_pretrain_data(path, n=64):
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps(
                {'text': 'جملة تدريب مُدار فريدة رقم %d لاختبار الاستئناف.' % (i + 1)},
                ensure_ascii=False) + '\n')


def write_sft_data(path, n=64):
    # Short instruction/response rows keep assistant labels well inside max_seq_len=128.
    with open(path, 'w', encoding='utf-8') as fh:
        for i in range(n):
            fh.write(json.dumps({
                'instruction': 'What is the answer to practice question number %d?' % (i + 1),
                'response': 'The answer to practice question number %d is the number %d.'
                            % (i + 1, (i + 1) * 3)}, ensure_ascii=False) + '\n')

def pretrain_start_args(runs, run_id, data):
    return ['start', '--runs-root', runs, '--stage', 'pretrain', '--run-id', run_id,
            '--data-path', data, '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
            '--hidden-size', '128', '--num-hidden-layers', '2', '--max-seq-len', '128',
            '--batch-size', '8', '--epochs', '2', '--accumulation-steps', '4',
            '--save-interval', '4', '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
            '--num-workers', '0', '--seed', '13', '--learning-rate', '0.0005',
            '--warmup-ratio', '0.1']


def sft_start_args(runs, run_id, data, base_run):
    # Shape and tokenizer are inferred from the certified --base-run and never overridden.
    return ['start', '--runs-root', runs, '--stage', 'full_sft', '--run-id', run_id,
            '--base-run', base_run, '--data-path', data,
            '--max-seq-len', '128', '--batch-size', '8', '--epochs', '2',
            '--accumulation-steps', '4', '--save-interval', '4', '--log-interval', '1',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '13',
            '--learning-rate', '0.0001', '--warmup-ratio', '0.1']
