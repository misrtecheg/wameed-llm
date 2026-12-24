"""Shared strategy and entrypoint fixtures for the SFT base tests."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.training.strategies.base import TrainingStrategy  # noqa: E402
from wameed.training.strategies.pretrain import PretrainingStrategy  # noqa: E402
from wameed.training.strategies.full_sft import FullSFTStrategy  # noqa: E402
from trainer.trainer_utils import ResumeError  # noqa: E402


class _FakeSession:
    def __init__(self, run=None):
        self.run = run
        self.statuses = []

    def set_validation_status(self, status):
        self.statuses.append(status)


def _lm():
    return SimpleNamespace(
        hidden_size=384, num_hidden_layers=1, use_moe=False,
        vocab_size=100, num_attention_heads=None, num_key_value_heads=None)


def _args(**overrides):
    values = dict(
        save_dir='out', base_dir='out', resume_dir='ckp', save_weight='pretrain_real',
        data_path='data.jsonl', val_data_path='', max_seq_len=16,
        hidden_size=384, num_hidden_layers=1, use_moe=False,
        tokenizer_path='model', tokenizer_json='tok.json',
        device='cpu', dtype='float32',
        from_weight='pretrain_real', from_resume=0, overwrite=0,
        allow_legacy_base=0, legacy_base_sha256='',
        batch_size=2, accumulation_steps=1, epochs=1,
        learning_rate=1e-5, warmup_ratio=0.0, grad_clip=1.0, seed=42,
        save_interval=1, log_interval=1, eval_interval=0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _recording_services(records=None, **overrides):
    if records is None:
        records = []

    def record(name, result=None):
        def call(*args, **kwargs):
            records.append((name, args, kwargs))
            return result
        return call

    data = dict(
        resume_error=ResumeError,
        logger=lambda msg: records.append(('logger', (msg,), {})),
        dataset_factory=record('dataset_factory', 'train-ds'),
        check_validation_data=record('check_validation_data', {'ok': True}),
        build_validation_dataset=record('build_validation_dataset', 'val-ds'),
        build_run_meta=record('build_run_meta', {'stage': 'meta'}),
    )
    data.update(overrides)
    return SimpleNamespace(**data), records


def _sft_services(records=None, **overrides):
    if records is None:
        records = []
    data = dict(
        check_base_weight=lambda *a, **k: records.append(('check_base_weight', a, k)),
        check_training_data=lambda *a, **k: records.append(('check_training_data', a, k)),
        inspect_completion_record=lambda *a, **k: None,
        legacy_base_evidence=lambda *a, **k: None,
        genref_path=lambda p: p + '.ref',
        build_and_load_model=lambda *a, **k: None,
        paths_same=lambda a, b: False,
    )
    data.update(overrides)
    return _recording_services(records, **data)


def _valid_record():
    selection = SimpleNamespace(
        weight_sha256='w' * 64, gid='gid-1', resume_sha256='r' * 64)
    return SimpleNamespace(
        ok=True, state='valid', reason='',
        selection=selection,
        record={'run_meta': {'tokenizer_identity_sha256': 'tok-identity'}})


def _absent_record():
    return SimpleNamespace(ok=False, state='absent', reason='absent', selection=None, record={})


def _invalid_record():
    return SimpleNamespace(
        ok=False, state='invalid', reason='stale record', selection=None, record={})


def _clean_env():
    env = {}
    cleared = {'WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT', 'PYTHONPATH'}
    for key, value in os.environ.items():
        if key.startswith('WAMEED_') or key in cleared:
            continue
        env[key] = value
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def _run_entrypoint(script, args, timeout=120):
    return subprocess.run(
        [sys.executable, '-B', str(script), *args],
        cwd=str(ROOT), env=_clean_env(), capture_output=True,
        text=True, encoding='utf-8', errors='replace', timeout=timeout,
        check=False)


def _common_args(tmp, **overrides):
    values = {
        'save_dir': os.path.join(tmp, 'out'),
        'base_dir': os.path.join(tmp, 'base'),
        'resume_dir': os.path.join(tmp, 'ckp'),
        'tokenizer_path': str(ROOT / 'model'),
        'tokenizer_json': str(ROOT / 'dataset' / 'wameed_tokenizer.json'),
        'device': 'cpu', 'hidden_size': '384', 'num_hidden_layers': '1',
        'max_seq_len': '16', 'batch_size': '2', 'epochs': '1',
        'accumulation_steps': '1', 'save_interval': '1', 'log_interval': '1',
    }
    values.update(overrides)
    args = []
    for key, value in values.items():
        if value is None:
            continue
        args.extend(['--' + key, str(value)])
    return args
