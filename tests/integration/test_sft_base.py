"""Strategy contract and entry-point refusal checks for the P5.2 training strategies.

Run directly:

    python tests/integration/test_sft_base.py
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.training.strategies.base import TrainingStrategy
from wameed.training.strategies.pretrain import PretrainingStrategy
from wameed.training.strategies.full_sft import FullSFTStrategy
from trainer.trainer_utils import ResumeError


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


class StrategyContractTests(unittest.TestCase):
    def test_both_strategies_are_concrete_stateless_contract_implementations(self):
        pre = PretrainingStrategy()
        sft = FullSFTStrategy()
        self.assertIsInstance(pre, TrainingStrategy)
        self.assertIsInstance(sft, TrainingStrategy)
        self.assertEqual(pre.stage, 'pretrain')
        self.assertEqual(sft.stage, 'full_sft')
        self.assertEqual(vars(pre), {})
        self.assertEqual(vars(sft), {})

    def test_pretrain_startup_refuses_resume_combined_with_warm_start(self):
        strategy = PretrainingStrategy()
        services, records = _recording_services()
        args = _args(from_resume=1, from_weight='pretrain')
        with self.assertRaises(ResumeError) as caught:
            strategy.check_startup(
                _lm(), args, managed_resume=False, session=None, services=services)
        self.assertEqual(caught.exception.code, 5)
        self.assertIn('full resume cannot be combined', str(caught.exception))
        self.assertEqual(records, [])
        strategy.check_startup(
            _lm(), _args(from_resume=1, from_weight='none'),
            managed_resume=False, session=None, services=services)
        strategy.check_startup(
            _lm(), args, managed_resume=True, session=_FakeSession(), services=services)

    def test_pretrain_startup_loading_and_metadata_delegate_to_services(self):
        strategy = PretrainingStrategy()
        services, records = _recording_services()
        lm = _lm()
        args = _args(from_weight='pretrain', allow_legacy_base=1, legacy_base_sha256='abc')
        fresh = strategy.prepare_startup(
            lm, args, managed_resume=False, session=None,
            base_weight_path=None, services=services)
        self.assertEqual(fresh, {'init_from': 'pretrain'})
        resumed = strategy.prepare_startup(
            lm, args, managed_resume=True, session=_FakeSession(),
            base_weight_path=None, services=services)
        self.assertEqual(resumed, {'init_from': 'none'})

        def init_model(*a, **k):
            records.append(('init_model', a, k))
            return 'model', 'tokenizer'

        services.init_model = init_model
        model, tokenizer, info = strategy.load_model(
            lm, args, managed_resume=False, startup=fresh, services=services)
        self.assertEqual((model, tokenizer, info), ('model', 'tokenizer', {}))
        name, a, k = records[-1]
        self.assertEqual(name, 'init_model')
        self.assertEqual(a, (lm, 'pretrain'))
        self.assertEqual(k, {
            'tokenizer_path': 'model', 'save_dir': 'out', 'device': 'cpu',
            'allow_legacy_base': True, 'legacy_base_sha256': 'abc'})

        meta = strategy.build_run_metadata(
            lm, args, 3, tokenizer=tokenizer, session_id='sid', info=info,
            services=services)
        self.assertEqual(meta, {'stage': 'meta'})
        name, a, k = records[-1]
        self.assertEqual(name, 'build_run_meta')
        self.assertEqual(a[:3], (lm, args, 'pretrain'))
        self.assertEqual(a[3], 3)
        self.assertEqual(k, {
            'tokenizer': 'tokenizer', 'tokenizer_json': 'tok.json',
            'data_path': 'data.jsonl', 'session_id': 'sid'})

    def test_shared_dataset_preparation_preserves_validation_contract(self):
        for strategy, expected_stage in (
                (PretrainingStrategy(), 'pretrain'), (FullSFTStrategy(), 'full_sft')):
            with self.subTest(stage=expected_stage):
                services, records = _recording_services()
                session = _FakeSession()
                args = _args(val_data_path='')
                train_ds, val_ds = strategy.prepare_datasets(
                    args, 'tok', session=session, services=services)
                self.assertEqual((train_ds, val_ds), ('train-ds', None))
                self.assertEqual(session.statuses, ['unavailable (no validation file)'])
                self.assertEqual([r[0] for r in records], ['dataset_factory', 'logger'])
                self.assertEqual(records[0][1], ('data.jsonl', 'tok'))
                self.assertEqual(records[0][2], {'max_length': 16})
                self.assertIn('[VAL] unavailable', records[1][1][0])

                services, records = _recording_services()
                session = _FakeSession()
                args = _args(val_data_path='val.jsonl')
                train_ds, val_ds = strategy.prepare_datasets(
                    args, 'tok', session=session, services=services)
                self.assertEqual((train_ds, val_ds), ('train-ds', 'val-ds'))
                self.assertEqual(session.statuses, ['pending first evaluation'])
                names = [r[0] for r in records]
                self.assertEqual(names, [
                    'dataset_factory', 'check_validation_data',
                    'build_validation_dataset', 'logger'])
                self.assertEqual(records[1][1], ('data.jsonl', 'val.jsonl'))
                self.assertEqual(records[2][1], (expected_stage, 'val.jsonl', 'tok', 16))
                self.assertIn('[VAL] independent validation enabled', records[3][1][0])

                services, records = _recording_services()
                session = _FakeSession()

                def reject(*a, **k):
                    records.append(('check_validation_data', a, k))
                    raise ValueError('validation file overlaps training data')

                services.check_validation_data = reject
                with self.assertRaises(ResumeError) as caught:
                    strategy.prepare_datasets(
                        _args(val_data_path='bad.jsonl'), 'tok',
                        session=session, services=services)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(
                    str(caught.exception), '[VAL] validation file overlaps training data')
                self.assertEqual(session.statuses, [])
                self.assertNotIn('build_validation_dataset', [r[0] for r in records])

    def test_sft_startup_checks_order_and_refusals_before_other_services(self):
        strategy = FullSFTStrategy()
        order = []

        def base_guard(*a, **k):
            order.append(('base', a, k))

        def data_guard(*a, **k):
            order.append(('data', a, k))

        services = SimpleNamespace(
            resume_error=ResumeError, check_base_weight=base_guard,
            check_training_data=data_guard)
        lm, args = _lm(), _args()
        strategy.check_startup(
            lm, args, managed_resume=False, session=None, services=services)
        strategy.check_startup(
            lm, args, managed_resume=True, session=_FakeSession(), services=services)
        self.assertEqual([entry[0] for entry in order], ['base', 'data', 'base', 'data'])
        self.assertEqual(order[0][1], (lm, args))
        self.assertEqual(order[0][2], {'require_exists': True})
        self.assertEqual(order[2][2], {'require_exists': False})

        order.clear()

        def reject_base(*a, **k):
            order.append(('base', a, k))
            raise SystemExit(2)

        services.check_base_weight = reject_base
        with self.assertRaises(SystemExit) as caught:
            strategy.check_startup(
                lm, args, managed_resume=False, session=None, services=services)
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual([entry[0] for entry in order], ['base'])

    def test_sft_output_path_guard_refuses_base_alias_without_mutation(self):
        strategy = FullSFTStrategy()
        calls = []

        def paths_same(a, b):
            calls.append((a, b))
            return a == 'out.pth' and b == 'base.pth'

        services = SimpleNamespace(resume_error=ResumeError, paths_same=paths_same)
        args = _args(from_weight='pretrain_real', save_weight='pretrain_real')
        with self.assertRaises(ResumeError) as caught:
            strategy.check_output_paths(
                args, base_weight_path='base.pth', out_weight_path='out.pth',
                out_resume_path='resume.pth', services=services)
        self.assertEqual(caught.exception.code, 7)
        self.assertIn('refusing to write SFT output onto its own base weight',
                      str(caught.exception))
        self.assertEqual(calls, [('out.pth', 'base.pth')])

        calls.clear()
        strategy.check_output_paths(
            _args(from_weight='none'), base_weight_path='out.pth',
            out_weight_path='out.pth', out_resume_path='out.pth', services=services)
        self.assertEqual(calls, [])

    def test_sft_managed_resume_uses_frozen_base_without_rerunning_checks(self):
        strategy = FullSFTStrategy()
        session = _FakeSession(run={'base_selection': {
            'weight_sha256': 'frozen-sha', 'gid': 'frozen-gid',
            'resume_sha256': 'frozen-resume',
            'tokenizer_identity_sha256': 'frozen-tokenizer'}})
        services, records = _sft_services(
            inspect_completion_record=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError('managed resume must not re-inspect the base')),
            legacy_base_evidence=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError('managed resume must not read legacy evidence')),
        )
        startup = strategy.prepare_startup(
            _lm(), _args(from_weight='pretrain_real'), managed_resume=True,
            session=session, base_weight_path='base.pth', services=services)
        self.assertEqual(startup, {
            'base_selection': None, 'allow_legacy': False, 'expected_sha256': None,
            'tokenizer_identity': 'frozen-tokenizer',
            'frozen_weight_sha256': 'frozen-sha'})
        self.assertEqual(records, [])

        broken = FullSFTStrategy()
        with self.assertRaises(ResumeError) as caught:
            broken.prepare_startup(
                _lm(), _args(from_weight='pretrain_real'), managed_resume=True,
                session=_FakeSession(run={}), base_weight_path='base.pth',
                services=services)
        self.assertEqual(caught.exception.code, 8)
        self.assertIn('frozen base selection is missing', str(caught.exception))

        scratch = broken.prepare_startup(
            _lm(), _args(from_weight='none'), managed_resume=True,
            session=_FakeSession(run={}), base_weight_path='base.pth',
            services=services)
        self.assertEqual(scratch, {
            'base_selection': None, 'allow_legacy': False, 'expected_sha256': None,
            'tokenizer_identity': None, 'frozen_weight_sha256': None})

    def test_sft_verified_base_selection_and_frozen_session_cross_check(self):
        strategy = FullSFTStrategy()
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, 'pretrain_real_384.pth')
            Path(base).write_bytes(b'base')
            record = _valid_record()
            seen = []

            def inspect(path, expected_stage=None):
                seen.append((path, expected_stage))
                return record

            services, records = _sft_services(inspect_completion_record=inspect)
            args = _args(from_weight='pretrain_real')
            startup = strategy.prepare_startup(
                _lm(), args, managed_resume=False, session=None,
                base_weight_path=base, services=services)
            self.assertIs(startup['base_selection'], record.selection)
            self.assertFalse(startup['allow_legacy'])
            self.assertIsNone(startup['expected_sha256'])
            self.assertEqual(startup['tokenizer_identity'], 'tok-identity')
            self.assertIsNone(startup['frozen_weight_sha256'])
            self.assertEqual(seen, [(base, 'pretrain')])
            self.assertIn('[BASE] official pretrain base verified via completion record',
                          records[-1][1][0])

            frozen = {
                'weight_sha256': record.selection.weight_sha256,
                'gid': record.selection.gid,
                'resume_sha256': record.selection.resume_sha256,
                'tokenizer_identity_sha256': 'tok-identity'}
            startup = strategy.prepare_startup(
                _lm(), args, managed_resume=False,
                session=_FakeSession(run={'base_selection': frozen}),
                base_weight_path=base, services=services)
            self.assertIs(startup['base_selection'], record.selection)
            for field, bad in (('weight_sha256', 'other'), ('gid', 'other'),
                               ('resume_sha256', 'other')):
                changed = dict(frozen)
                changed[field] = bad
                with self.subTest(field=field):
                    with self.assertRaises(ResumeError) as caught:
                        strategy.prepare_startup(
                            _lm(), args, managed_resume=False,
                            session=_FakeSession(run={'base_selection': changed}),
                            base_weight_path=base, services=services)
                    self.assertEqual(caught.exception.code, 8)
                    self.assertIn('does not match the frozen base selection',
                                  str(caught.exception))

    def test_sft_legacy_base_requires_opt_in_independent_digest_and_absence(self):
        strategy = FullSFTStrategy()
        digest = 'a' * 64
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, 'pretrain_real_384.pth')
            Path(base).write_bytes(b'legacy')
            record = _absent_record()
            services, records = _sft_services(
                inspect_completion_record=lambda *a, **k: record,
                legacy_base_evidence=lambda path: {
                    'path': path, 'exists': True, 'bytes': 6, 'sha256': digest})

            with self.assertRaises(ResumeError) as caught:
                strategy.prepare_startup(
                    _lm(), _args(from_weight='pretrain_real'), managed_resume=False,
                    session=None, base_weight_path=base, services=services)
            self.assertEqual(caught.exception.code, 8)
            self.assertIn('legacy import is not enabled', str(caught.exception))

            with self.assertRaises(ResumeError) as caught:
                strategy.prepare_startup(
                    _lm(), _args(from_weight='pretrain_real', allow_legacy_base=1),
                    managed_resume=False, session=None,
                    base_weight_path=base, services=services)
            self.assertEqual(caught.exception.code, 8)
            self.assertIn('--legacy_base_sha256', str(caught.exception))

            with self.assertRaises(ResumeError) as caught:
                strategy.prepare_startup(
                    _lm(), _args(from_weight='pretrain_real', allow_legacy_base=1,
                                 legacy_base_sha256='b' * 64),
                    managed_resume=False, session=None,
                    base_weight_path=base, services=services)
            self.assertEqual(caught.exception.code, 8)
            self.assertIn('digest mismatch', str(caught.exception))

            services.genref_path = lambda p: os.path.join(tmp, 'committed.ref')
            Path(services.genref_path(base)).write_text('{}', encoding='utf-8')
            with self.assertRaises(ResumeError) as caught:
                strategy.prepare_startup(
                    _lm(), _args(from_weight='pretrain_real', allow_legacy_base=1,
                                 legacy_base_sha256=digest),
                    managed_resume=False, session=None,
                    base_weight_path=base, services=services)
            self.assertEqual(caught.exception.code, 8)
            self.assertIn('committed generation reference', str(caught.exception))
            os.remove(services.genref_path(base))

            with self.assertRaises(ResumeError) as caught:
                strategy.prepare_startup(
                    _lm(), _args(from_weight='pretrain_real', allow_legacy_base=1,
                                 legacy_base_sha256=digest),
                    managed_resume=False,
                    session=_FakeSession(run={'base_selection': {
                        'weight_sha256': 'c' * 64}}),
                    base_weight_path=base, services=services)
            self.assertEqual(caught.exception.code, 8)
            self.assertIn('legacy base digest does not match', str(caught.exception))

            startup = strategy.prepare_startup(
                _lm(), _args(from_weight='pretrain_real', allow_legacy_base=1,
                             legacy_base_sha256=digest.upper()),
                managed_resume=False,
                session=_FakeSession(run={'base_selection': {
                    'weight_sha256': digest}}),
                base_weight_path=base, services=services)
            self.assertIsNone(startup['base_selection'])
            self.assertTrue(startup['allow_legacy'])
            self.assertEqual(startup['expected_sha256'], digest)
            self.assertIn('[LEGACY] base', records[-1][1][0])

    def test_sft_invalid_record_rejected_even_with_legacy_opt_in(self):
        strategy = FullSFTStrategy()
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, 'pretrain_real_384.pth')
            Path(base).write_bytes(b'base')
            services, records = _sft_services(
                inspect_completion_record=lambda *a, **k: _invalid_record(),
                legacy_base_evidence=lambda *a, **k: (_ for _ in ()).throw(
                    AssertionError('invalid records must not consult legacy evidence')))
            with self.assertRaises(ResumeError) as caught:
                strategy.prepare_startup(
                    _lm(), _args(from_weight='pretrain_real', allow_legacy_base=1,
                                 legacy_base_sha256='a' * 64),
                    managed_resume=False, session=None,
                    base_weight_path=base, services=services)
            self.assertEqual(caught.exception.code, 8)
            self.assertIn('present but INVALID completion record', str(caught.exception))
            self.assertEqual(records, [])

    def test_sft_load_model_paths_and_tokenizer_identity(self):
        strategy = FullSFTStrategy()
        lm = _lm()
        seen = []

        def build(*a, **k):
            seen.append((a, k))
            return 'model', 'tokenizer', {'tokenizer_identity_sha256': 'tok-id'}

        services, records = _sft_services(build_and_load_model=build)
        args = _args(from_weight='pretrain_real')

        startup = {'base_selection': 'sel', 'allow_legacy': True,
                   'expected_sha256': 'sha', 'tokenizer_identity': 'tok-id',
                   'frozen_weight_sha256': None}
        model, tokenizer, info = strategy.load_model(
            lm, args, managed_resume=False, startup=startup, services=services)
        self.assertEqual((model, tokenizer, info),
                         ('model', 'tokenizer', {'tokenizer_identity_sha256': 'tok-id'}))
        self.assertEqual(seen[-1][0], (lm, 'pretrain_real', 'out', 'model', 'cpu'))
        self.assertEqual(seen[-1][1], {
            'strict': True, 'tokenizer_json': 'tok.json', 'selection': 'sel',
            'allow_legacy_canonical': True, 'expected_stage': 'pretrain',
            'expected_sha256': 'sha'})

        managed = {'base_selection': None, 'allow_legacy': False,
                   'expected_sha256': None, 'tokenizer_identity': 'tok-id',
                   'frozen_weight_sha256': 'frozen-sha'}
        model, tokenizer, info = strategy.load_model(
            lm, args, managed_resume=True, startup=managed, services=services)
        self.assertEqual(seen[-1][0], (lm, 'none', 'out', 'model', 'cpu'))
        self.assertEqual(seen[-1][1], {
            'strict': True, 'tokenizer_json': 'tok.json'})
        self.assertEqual(info['weight_sha256'], 'frozen-sha')

        scratch = {'base_selection': None, 'allow_legacy': False,
                   'expected_sha256': None, 'tokenizer_identity': None,
                   'frozen_weight_sha256': None}
        strategy.load_model(
            lm, _args(from_weight='none'), managed_resume=False,
            startup=scratch, services=services)
        self.assertEqual(seen[-1][1]['expected_stage'], None)
        self.assertIsNone(seen[-1][1]['selection'])

        mismatch = dict(startup, tokenizer_identity='other-identity')
        with self.assertRaises(ResumeError) as caught:
            strategy.load_model(
                lm, args, managed_resume=False, startup=mismatch, services=services)
        self.assertEqual(caught.exception.code, 8)
        self.assertIn('runtime tokenizer identity', str(caught.exception))

    def test_sft_metadata_adds_base_fields_while_pretrain_leaves_base_meta(self):
        lm = _lm()
        services, records = _recording_services()
        meta = PretrainingStrategy().build_run_metadata(
            lm, _args(), 4, tokenizer='tok', session_id='sid', info={},
            services=services)
        self.assertEqual(meta, {'stage': 'meta'})
        self.assertEqual(records[-1][1][2], 'pretrain')

        services, records = _recording_services()
        meta = FullSFTStrategy().build_run_metadata(
            lm, _args(from_weight='pretrain_real', allow_legacy_base=1), 4,
            tokenizer='tok', session_id='sid', info={'weight_sha256': 'base-sha'},
            services=services)
        self.assertEqual(records[-1][1][2], 'full_sft')
        self.assertEqual(meta, {
            'stage': 'meta', 'base_weight_sha256': 'base-sha',
            'from_weight': 'pretrain_real', 'allow_legacy_base': True})

        services, records = _recording_services()
        meta = FullSFTStrategy().build_run_metadata(
            lm, _args(from_weight='none', allow_legacy_base=0), 4,
            tokenizer='tok', session_id='sid', info={}, services=services)
        self.assertEqual(meta, {
            'stage': 'meta', 'from_weight': 'none', 'allow_legacy_base': False})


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


class EntrypointStrategyTests(unittest.TestCase):
    def test_entrypoints_use_their_concrete_strategy_and_preserve_stage(self):
        import trainer.train_pretrain as pre
        import trainer.train_full_sft as sft

        self.assertIsInstance(pre.STRATEGY, PretrainingStrategy)
        self.assertIsInstance(sft.STRATEGY, FullSFTStrategy)
        self.assertEqual(pre._STAGE, 'pretrain')
        self.assertEqual(sft._STAGE, 'full_sft')
        self.assertEqual(pre.STRATEGY.stage, pre._STAGE)
        self.assertEqual(sft.STRATEGY.stage, sft._STAGE)

    def test_sft_entrypoint_refuses_synthetic_base_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _common_args(
                tmp, from_weight='pretrain', save_weight='sft',
                data_path=os.path.join(tmp, 'data.jsonl'))
            result = _run_entrypoint(ROOT / 'trainer' / 'train_full_sft.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 2, output)
            self.assertIn('trained on the synthetic sentence file', output)
            self.assertIn('pretrain_384.pth', output)
            self.assertEqual(os.listdir(tmp), [])

    def test_sft_entrypoint_refuses_missing_training_data_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, 'missing.jsonl')
            args = _common_args(
                tmp, from_weight='none', save_weight='sft', data_path=missing)
            result = _run_entrypoint(ROOT / 'trainer' / 'train_full_sft.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 2, output)
            self.assertIn('training data', output)
            self.assertIn('does not exist', output)
            self.assertEqual(os.listdir(tmp), [])

    def test_sft_entrypoint_refuses_output_aliasing_base_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(out_dir)
            base_file = os.path.join(out_dir, 'pretrain_real_384.pth')
            Path(base_file).write_bytes(b'BASE-WEIGHTS')
            data = os.path.join(tmp, 'train.jsonl')
            Path(data).write_text(
                '{"instruction": "سؤال", "response": "جواب."}\n', encoding='utf-8')
            resume_dir = os.path.join(tmp, 'ckp')
            args = _common_args(
                tmp, base_dir=out_dir, save_dir=out_dir, resume_dir=resume_dir,
                save_weight='pretrain_real', from_weight='pretrain_real',
                data_path=data)
            result = _run_entrypoint(ROOT / 'trainer' / 'train_full_sft.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 7, output)
            self.assertIn('refusing to write SFT output onto its own base weight', output)
            self.assertFalse(os.path.exists(resume_dir))
            self.assertEqual(os.listdir(out_dir), ['pretrain_real_384.pth'])
            self.assertEqual(Path(base_file).read_bytes(), b'BASE-WEIGHTS')

    def test_pretrain_entrypoint_refuses_resume_with_warm_start_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _common_args(
                tmp, base_dir=None, from_weight='pretrain', from_resume='1',
                save_weight='pretrain')
            result = _run_entrypoint(ROOT / 'trainer' / 'train_pretrain.py', args)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 5, output)
            self.assertIn('full resume cannot be combined', output)
            self.assertEqual(os.listdir(tmp), [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
