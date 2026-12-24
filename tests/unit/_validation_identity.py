"""Validation data identity, frozen settings, metrics rows and CLI rejection tests."""
import json
import os
import shutil
import types

import trainer.session_manager as sm
import trainer.trainer_utils as tu
import trainer.validation as tval
from tests.fixtures.validation_support import (
    EVAL, TOK_JSON, TOK_PATH, cli, metric_rows, sha256, write_pretrain_val,
)


class _ValidationIdentityMixin(object):
    def test_check_validation_data_rejections_overlap_limits_and_identity(self):
        train = self._path('train.jsonl')
        with open(train, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'أول سطر تدريب عن الطقس.'}, ensure_ascii=False) + '\n')
            fh.write(json.dumps(
                {'text': 'Second training line about rivers and mountains.'}) + '\n')
        good = self._path('val_good.jsonl')
        with open(good, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'نص تحقق مستقل تمامًا للطقس اليوم.'},
                                ensure_ascii=False) + '\n')
        identity = tval.check_validation_data(train, good)
        self.assertEqual(identity['path'], os.path.abspath(good))
        self.assertEqual(identity['sha256'], sha256(good))
        self.assertEqual(identity['bytes'], os.path.getsize(good))
        self.assertEqual(identity['rows'], 1)
        check_note = identity['overlap_check']
        self.assertIn('exact normalized', check_note)
        self.assertIn('paraphrases', check_note)
        self.assertIn('not detected', check_note)
        self.assertIsNone(tval.check_validation_data(train, ''))
        self.assertIsNone(tval.check_validation_data(train, None))

        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, self._path('missing.jsonl'))
        self.assertIn('does not exist', str(cm.exception))
        empty = self._path('empty.jsonl')
        open(empty, 'w', encoding='utf-8').close()
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, empty)
        self.assertIn('empty', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, train)
        self.assertIn('training file itself', str(cm.exception))
        identical = self._path('identical.jsonl')
        shutil.copyfile(train, identical)
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, identical)
        self.assertIn('identical to training data', str(cm.exception))
        overlap = self._path('overlap.jsonl')
        with open(overlap, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(
                {'text': '  SECOND   training line about rivers and mountains.  '}) + '\n')
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, overlap)
        self.assertIn('overlaps training data', str(cm.exception))
        # Cross-field overlap between training instruction and validation response.
        train_sft = self._path('train_sft.jsonl')
        with open(train_sft, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({
                'instruction': 'Unique cross field training phrase.',
                'response': 'Training answer other words.'}) + '\n')
        cross = self._path('cross.jsonl')
        with open(cross, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': 'New validation question.',
                                 'response': 'unique CROSS field training PHRASE.'}) + '\n')
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train_sft, cross)
        self.assertIn('overlaps training data', str(cm.exception))

        # Known held-out understanding inputs are rejected, including renamed copies,
        # whitespace/case-normalized copies and user turns in conversation format.
        with open(tval.HELD_OUT_PATH, encoding='utf-8') as fh:
            held_row = json.loads(fh.readline())
        held_q = held_row['instruction']
        held_variants = [
            {'instruction': held_q, 'response': 'answer'},
            {'instruction': '  ' + '   '.join(held_q.split()) + '  ', 'response': 'answer'},
            {'conversations': [
                {'role': 'user', 'content': held_q},
                {'role': 'assistant', 'content': 'answer'}]},
        ]
        for i, row in enumerate(held_variants):
            p = self._path('held_%d.jsonl' % i)
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            with self.assertRaises(ValueError) as cm:
                tval.check_validation_data(train, p)
            self.assertIn('held-out', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, tval.HELD_OUT_PATH)
        self.assertIn('held-out', str(cm.exception))
        custom_held = self._path('held_custom.jsonl')
        with open(custom_held, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': 'Custom held-out question'}) + '\n')
        custom_val = self._path('custom_val.jsonl')
        with open(custom_val, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': ' custom held-out   QUESTION '}) + '\n')
        with self.assertRaises(ValueError) as cm:
            tval.check_validation_data(train, custom_val, held_path=custom_held)
        self.assertIn('held-out', str(cm.exception))

        # Limitation: paraphrases are not detected by exact normalized matching.
        paraphrase = self._path('paraphrase.jsonl')
        with open(paraphrase, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'A completely reworded sentence on rivers.'}) + '\n')
        idn2 = tval.check_validation_data(train, paraphrase)
        self.assertEqual(idn2['rows'], 1)
        self.assertIn('paraphrases', idn2['overlap_check'])

    def test_run_meta_records_validation_identity_and_frozen_identity_refuses_changes(self):
        train = self._path('train.jsonl')
        val = self._path('val.jsonl')
        with open(train, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'training data for metadata.'}) + '\n')
        write_pretrain_val(val, n=3)
        val_identity = tval.check_validation_data(train, val)
        self.assertEqual(val_identity['rows'], 3)
        rdir = os.path.join(self.tmp, 'runs', 'frozen-val')
        options = {
            'epochs': 2, 'batch_size': 4, 'learning_rate': 0.0005, 'warmup_ratio': 0.1,
            'device': 'cpu', 'dtype': 'float32', 'num_workers': 0, 'accumulation_steps': 2,
            'grad_clip': 1.0, 'log_interval': 1, 'save_interval': 2, 'hidden_size': 32,
            'num_hidden_layers': 1, 'max_seq_len': 64, 'use_moe': 0, 'seed': 7,
            'data_path': os.path.abspath(train), 'tokenizer_json': os.path.abspath(TOK_JSON),
            'tokenizer_path': os.path.abspath(TOK_PATH), 'save_weight': 'pretrain_real',
            'use_compile': 0, 'use_wandb': False, 'from_weight': 'none',
            'allow_legacy_base': 0, 'legacy_base_sha256': '',
            'val_data_path': os.path.abspath(val), 'eval_interval': EVAL,
            'save_dir': os.path.join(rdir, 'exports'), 'resume_dir': os.path.join(rdir, 'checkpoints'),
            'from_resume': 0, 'overwrite': 0,
        }
        payload = {
            'stage': 'pretrain', 'seed': 7,
            'plan': {'epochs': 2, 'iters_per_epoch': 4, 'eval_interval': EVAL,
                     'validation_enabled': True},
            'trainer_options': options,
            'paths': {'run_dir': rdir, 'inputs': {'val_data_path': os.path.abspath(val)},
                      'outputs': {'exports_dir': os.path.join(rdir, 'exports'),
                                  'checkpoints_dir': os.path.join(rdir, 'checkpoints')}},
            'identities': {
                'data': {'path': os.path.abspath(train), 'sha256': sha256(train),
                         'bytes': os.path.getsize(train), 'rows': 1},
                'tokenizer': {},
                'validation': val_identity},
            'base_selection': None}
        sm.create_run(os.path.join(self.tmp, 'runs'), payload, run_id='frozen-val')

        class Args(object):
            pass

        def make_args(**over):
            a = Args()
            for k, v in options.items():
                setattr(a, k, v)
            for k, v in over.items():
                setattr(a, k, v)
            return a

        self.assertTrue(sm.validate_args_against_run(payload, make_args(), 'pretrain'))
        with self.assertRaises(sm.SessionError) as cm:
            sm.validate_args_against_run(payload, make_args(eval_interval=4), 'pretrain')
        self.assertEqual(cm.exception.code, 5)
        with open(val, 'rb') as fh:
            original = fh.read()
        try:
            with open(val, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(
                    {'text': 'عبارة تحقق جديدة مضافة بعد التجميد.'}, ensure_ascii=False) + '\n')
            with self.assertRaises(sm.SessionError) as cm:
                sm.validate_args_against_run(payload, make_args(), 'pretrain')
            self.assertEqual(cm.exception.code, 5)
            self.assertIn('validation data changed', str(cm.exception))
        finally:
            with open(val, 'wb') as fh:
                fh.write(original)
        self.assertTrue(sm.validate_args_against_run(payload, make_args(), 'pretrain'))

        # run_meta persists the validation identity and interval with the generated state.
        cfg = types.SimpleNamespace(hidden_size=32, num_hidden_layers=1, use_moe=False,
                                    vocab_size=8192, num_attention_heads=8, num_key_value_heads=4)
        ma = types.SimpleNamespace(
            save_weight='pretrain_real', epochs=2, batch_size=4, accumulation_steps=2,
            learning_rate=0.0005, warmup_ratio=0.1, grad_clip=1.0, seed=7, save_interval=2,
            max_seq_len=64, dtype='float32', val_data_path=val, eval_interval=EVAL)
        meta = tu.build_run_meta(cfg, ma, 'pretrain', 4, data_path=train)
        self.assertEqual(meta['validation_data_sha256'], sha256(val))
        self.assertEqual(meta['validation_data_lines'], 3)
        self.assertEqual(meta['eval_interval'], EVAL)
        ma.val_data_path = ''
        ma.eval_interval = 3
        meta_no = tu.build_run_meta(cfg, ma, 'pretrain', 4, data_path=train)
        self.assertNotIn('validation_data_sha256', meta_no)
        self.assertNotIn('eval_interval', meta_no)

    def test_managed_validation_metric_rows_only_at_real_evaluations(self):
        rdir = os.path.join(self.tmp, 'run-val-metrics')
        os.makedirs(rdir)
        s = sm.ManagedSession(rdir, 'run-val-metrics', 'att-1', 'pretrain')
        s.begin_training(2, 4, 0, 0, processed_total=0)
        s.set_validation_status('pending first evaluation')
        s.on_batch(0, 1, 2, 4, loss=2.0, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=False, update_applied=None, boundary=False, log=True)
        s.on_batch(0, 2, 2, 4, loss=1.9, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=True, update_applied=True, boundary=True, log=True)
        rows = metric_rows(rdir)
        self.assertTrue(rows)
        self.assertTrue(all('validation_loss' not in r for r in rows))
        self.assertTrue(all(r.get('event') != 'validation' for r in rows))
        s.set_validation_status('ok', 1.2345)
        s.on_batch(0, 3, 2, 4, loss=1.8, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=True, update_applied=True, boundary=False, log=True)
        s.on_batch(0, 4, 2, 4, loss=1.7, aux_loss=0.1, lr=1e-4,
                   optimizer_attempt=True, update_applied=True, boundary=True, log=True)
        rows = metric_rows(rdir)
        val_rows = [r for r in rows if r.get('event') == 'validation']
        self.assertEqual(len(val_rows), 1)
        self.assertAlmostEqual(val_rows[0]['validation_loss'], 1.2345, places=7)
        self.assertEqual(val_rows[0]['validation_status'], 'ok')
        self.assertEqual((val_rows[0]['epoch'], val_rows[0]['batch']), (1, 2))
        # Later training rows never inherit the previous validation value.
        non_val = [r for r in rows if r.get('event') != 'validation']
        self.assertTrue(non_val)
        self.assertTrue(all('validation_loss' not in r for r in non_val))
        self.assertEqual(s.status['validation_loss'], 1.2345)
        # Unavailable status adds no fabricated validation point.
        s2 = sm.ManagedSession(rdir, 'run-val-metrics', 'att-2', 'pretrain')
        s2.begin_training(2, 4, 0, 0, processed_total=0)
        s2.set_validation_status('unavailable (no validation file)')
        self.assertEqual(len([r for r in metric_rows(rdir) if r.get('event') == 'validation']), 1)
        self.assertIsNone(s2.status['validation_loss'])

    def test_atomic_text_replace_retries_transient_windows_sharing_errors(self):
        if os.name != 'nt':
            self.skipTest('Windows sharing-violation retry is Windows-specific')
        path = self._path('ref.json')
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(dst)
            if len(calls) <= 2:
                raise PermissionError(13, 'Access is denied', dst, 5)
            return real_replace(src, dst)

        os.replace = flaky
        try:
            tu.write_atomic_text(path, '{"ok": true}')
        finally:
            os.replace = real_replace
        self.assertEqual(len(calls), 3)
        with open(path, encoding='utf-8') as fh:
            self.assertEqual(fh.read(), '{"ok": true}')
        # Non-transient failures still propagate immediately.
        calls2 = []

        def hard(src, dst):
            calls2.append(dst)
            raise FileNotFoundError(2, 'missing', dst)

        os.replace = hard
        try:
            with self.assertRaises(FileNotFoundError):
                tu.write_atomic_text(self._path('ref2.json'), '{}')
        finally:
            os.replace = real_replace
        self.assertEqual(len(calls2), 1)

    def test_cli_start_rejects_invalid_validation_before_writes(self):
        data = self._path('data.jsonl')
        with open(data, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'unique training content for cli rejection.'}) + '\n')
        identical = self._path('identical.jsonl')
        shutil.copyfile(data, identical)
        overlap = self._path('overlap.jsonl')
        with open(overlap, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'UNIQUE training content for cli rejection.'}) + '\n')
        with open(tval.HELD_OUT_PATH, encoding='utf-8') as fh:
            held_q = json.loads(fh.readline())['instruction']
        held = self._path('held.jsonl')
        with open(held, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'instruction': held_q, 'response': 'answer'},
                                ensure_ascii=False) + '\n')
        runs = self._path('runs')
        cases = [
            ('same', data, 'training file itself'),
            ('identical', identical, 'identical to training data'),
            ('overlap', overlap, 'overlaps training data'),
            ('held', held, 'held-out'),
            ('missing', self._path('missing.jsonl'), 'does not exist'),
        ]
        for rid, val_path, needle in cases:
            p = cli(self.tmp, 'start', '--runs-root', runs, '--stage', 'pretrain',
                    '--run-id', rid, '--data-path', data,
                    '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                    '--hidden-size', '32', '--num-hidden-layers', '1', '--max-seq-len', '64',
                    '--batch-size', '4', '--epochs', '1', '--accumulation-steps', '2',
                    '--save-interval', '2', '--log-interval', '1', '--device', 'cpu',
                    '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
                    '--val-data-path', val_path, '--eval-interval', '2', timeout=30)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn(needle, p.stdout)
            self.assertFalse(os.path.exists(os.path.join(runs, rid)))
        p = cli(self.tmp, 'start', '--runs-root', runs, '--stage', 'pretrain',
                '--run-id', 'negative', '--data-path', data,
                '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                '--hidden-size', '32', '--num-hidden-layers', '1', '--max-seq-len', '64',
                '--batch-size', '4', '--epochs', '1', '--accumulation-steps', '2',
                '--save-interval', '2', '--log-interval', '1', '--device', 'cpu',
                '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
                '--eval-interval', '-1', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('eval-interval', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(runs, 'negative')))
