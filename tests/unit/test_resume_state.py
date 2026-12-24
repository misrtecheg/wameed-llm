"""Unit regressions for durable resume counters and frozen plan identity."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import shutil
import tempfile
import time
import unittest

import torch
from torch import nn, optim

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.resume_session_support import TOK_PATH, cli, sha256


class P4ResumeUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_resume_unit_', dir=ROOT)
        self.runs = os.path.join(self.tmp, 'runs')

    def tearDown(self):
        for _ in range(5):
            shutil.rmtree(self.tmp, ignore_errors=True)
            if not os.path.exists(self.tmp):
                break
            time.sleep(0.2)

    def test_counters_roundtrip_fallback_and_stale_status_reconciliation(self):
        self.assertEqual(sm.counters_from_checkpoint(
            {'session_counters': {'optimizer_attempts': 2, 'successful_updates': 1}}),
            {'optimizer_attempts': 2, 'successful_updates': 1})
        bads = [None, {}, {'session_counters': 'x'},
                {'session_counters': {'optimizer_attempts': True, 'successful_updates': 1}},
                {'session_counters': {'optimizer_attempts': -1, 'successful_updates': 1}},
                {'session_counters': {'optimizer_attempts': 1}},
                {'optimizer': {'state': {}}}]
        for bad in bads:
            self.assertIsNone(sm.counters_from_checkpoint(bad), bad)
        payload = {'optimizer': {'state': {
            0: {'step': torch.tensor(3.0)}, 1: {'step': 4}, 2: {'step': 2.5},
            3: {'step': float('nan')}, 4: {'step': True}}}}
        self.assertEqual(sm.counters_from_checkpoint(payload),
                         {'optimizer_attempts': 4, 'successful_updates': 4})

        model = nn.Linear(4, 4)
        opt = optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.ones(2, 4)).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        _w, with_c = tu.make_pair_payloads(
            model, opt, None, 0, 4, {}, session_counters={
                'optimizer_attempts': 1, 'successful_updates': 1})
        self.assertEqual(with_c['session_counters'],
                         {'optimizer_attempts': 1, 'successful_updates': 1})
        self.assertEqual(sm.counters_from_checkpoint(with_c),
                         {'optimizer_attempts': 1, 'successful_updates': 1})
        _w2, without_c = tu.make_pair_payloads(model, opt, None, 0, 4, {})
        self.assertNotIn('session_counters', without_c)
        self.assertEqual(sm.counters_from_checkpoint(without_c),
                         {'optimizer_attempts': 1, 'successful_updates': 1})

        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='recon')
        session = sm.ManagedSession(rdir, rid, 'att-new', 'pretrain')
        session.record_failure(RuntimeError('refused before ownership'))
        self.assertFalse(os.path.exists(os.path.join(rdir, 'status.json')))
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.lock')))

        session.status = {
            'optimizer_attempts': 99, 'successful_updates': 99,
            'processed_batches_total': 77, 'published_completion': True, 'error': 'old'}
        st = session.begin_training(
            2, 8, 0, 4, resume_position=(0, 4), resume_gid='g4',
            processed_total=4, counters={'optimizer_attempts': 1, 'successful_updates': 1})
        self.assertEqual(st['optimizer_attempts'], 1)
        self.assertEqual(st['successful_updates'], 1)
        self.assertEqual(st['processed_batches_total'], 4)
        self.assertEqual(st['processed_batches_this_attempt'], 0)
        self.assertEqual(st['batch'], 4)
        self.assertEqual(st['global_completed_batches'], 4)
        self.assertEqual(st['durable_completed_batches'], 4)
        self.assertEqual(st['remaining_batches'], 12)
        self.assertEqual(st['last_verified_save']['epoch'], 0)
        self.assertEqual(st['last_verified_save']['batch'], 4)
        self.assertEqual(st['last_verified_save']['gid'], 'g4')
        self.assertFalse(st['published_completion'])
        self.assertIsNone(st['error'])
        disk = sm.read_json(os.path.join(rdir, 'status.json'))
        self.assertEqual(disk['optimizer_attempts'], 1)
        self.assertEqual(disk['last_verified_save']['gid'], 'g4')

        # Invalid counter entries are ignored rather than trusted or crashing the resume.
        st2 = session.begin_training(
            2, 8, 0, 4, resume_position=(0, 4), resume_gid='g4', processed_total=4,
            counters={'optimizer_attempts': True, 'successful_updates': -3})
        self.assertEqual(st2['optimizer_attempts'], 1)
        self.assertEqual(st2['successful_updates'], 1)

        # The guard must not suppress failures after ownership or in a running session.
        run2 = sm.ManagedSession(rdir, rid, 'att-running', 'pretrain')
        run2.state = 'running'
        run2.status['state'] = 'running'
        run2.record_failure(RuntimeError('real failure'))
        self.assertEqual(sm.read_json(os.path.join(rdir, 'status.json'))['state'], 'failed')

    def test_frozen_plan_identity_overrides_and_multi_rank_rejection_before_writes(self):
        data = os.path.join(self.tmp, 'data.jsonl')
        tok = os.path.join(self.tmp, 'tok.json')
        with open(data, 'w', encoding='utf-8') as fh:
            fh.write('{"text":"a"}\n')
        with open(tok, 'w', encoding='utf-8') as fh:
            fh.write('{"a":1}\n')
        rid = 'frozen'
        rdir = os.path.join(self.runs, rid)
        options = {
            'epochs': 2, 'batch_size': 8, 'learning_rate': 0.0005, 'warmup_ratio': 0.1,
            'device': 'cpu', 'dtype': 'float32', 'num_workers': 0, 'accumulation_steps': 4,
            'grad_clip': 1.0, 'log_interval': 1, 'save_interval': 4, 'hidden_size': 128,
            'num_hidden_layers': 2, 'max_seq_len': 128, 'use_moe': 0, 'seed': 13,
            'data_path': data, 'tokenizer_json': tok, 'tokenizer_path': TOK_PATH,
            'save_weight': 'pretrain_real', 'use_compile': 0, 'use_wandb': False,
            'from_weight': 'none', 'allow_legacy_base': 0, 'legacy_base_sha256': '',
            'val_data_path': '', 'eval_interval': 0, 'save_dir': os.path.join(rdir, 'exports'),
            'resume_dir': os.path.join(rdir, 'checkpoints'), 'from_resume': 0, 'overwrite': 0}
        payload = {
            'stage': 'pretrain', 'seed': 13, 'plan': {'epochs': 2, 'iters_per_epoch': 8},
            'trainer_options': options,
            'paths': {'run_dir': rdir, 'outputs': {'exports_dir': os.path.join(rdir, 'exports'),
                                                   'checkpoints_dir': os.path.join(rdir, 'checkpoints')}},
            'identities': {
                'data': {'path': data, 'sha256': sha256(data), 'bytes': os.path.getsize(data)},
                'tokenizer': {'tokenizer_json': {'path': tok, 'sha256': sha256(tok),
                                                 'bytes': os.path.getsize(tok)}}},
            'base_selection': None}
        sm.create_run(self.runs, payload, run_id=rid)
        run_json = os.path.join(rdir, 'run.json')
        run_sha = sha256(run_json)

        class Args(object):
            pass

        def make_args(**over):
            a = Args()
            for k, v in options.items():
                setattr(a, k, v)
            for k, v in over.items():
                setattr(a, k, v)
            return a

        def assert_no_writes():
            self.assertEqual(sha256(run_json), run_sha)
            self.assertFalse(os.path.exists(os.path.join(rdir, 'status.json')))
            self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
            self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.lock')))

        # Conflicting frozen overrides and changed identities are refused before locking/writing.
        for bad in (make_args(epochs=3), make_args(save_interval=2),
                    make_args(learning_rate=0.01)):
            s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
            with self.assertRaises(sm.SessionError) as cm:
                s.acquire(bad)
            self.assertEqual(cm.exception.code, 5, bad.__dict__)
            assert_no_writes()
        s = sm.ManagedSession(rdir, rid, 'att-x', 'full_sft')
        with self.assertRaises(sm.SessionError) as cm:
            s.acquire(make_args())
        self.assertEqual(cm.exception.code, 2)
        assert_no_writes()
        s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
        with self.assertRaises(sm.SessionError) as cm:
            s.acquire(make_args(save_dir=os.path.join(self.tmp, 'outside')))
        self.assertEqual(cm.exception.code, 5)
        assert_no_writes()
        # Output containment is enforced even when the frozen plan did not pin output dirs.
        loose = dict(payload)
        loose['trainer_options'] = {k: v for k, v in options.items()
                                    if k not in ('save_dir', 'resume_dir')}
        for bad_out in (make_args(save_dir=os.path.join(self.tmp, 'outside')),
                        make_args(resume_dir=os.path.join(self.tmp, 'outside')),
                        make_args(save_dir=None)):
            with self.assertRaises(sm.SessionError) as cm:
                sm.validate_args_against_run(loose, bad_out, 'pretrain')
            self.assertEqual(cm.exception.code, 2)
            assert_no_writes()
        self.assertTrue(sm.validate_args_against_run(
            loose, make_args(), 'pretrain'))
        assert_no_writes()

        # A live writer lock is refused by both the CLI resume path and a second session.
        held = sm.RunLock(os.path.join(rdir, 'writer.lock'))
        self.assertTrue(held.acquire())
        try:
            p = cli(self.tmp, 'resume', rid, '--runs-root', self.runs, '--timeout', '5', timeout=30)
            self.assertEqual(p.returncode, 12, p.stdout)
            self.assertIn('live writer', p.stdout)
            s = sm.ManagedSession(rdir, rid, 'att-second', 'pretrain')
            with self.assertRaises(sm.SessionError) as cm:
                s.acquire(make_args())
            self.assertEqual(cm.exception.code, 12)
            self.assertIn('live writer', str(cm.exception))
        finally:
            held.release()
            try:
                os.remove(os.path.join(rdir, 'writer.lock'))
            except OSError:
                pass

        with open(tok, 'a', encoding='utf-8') as fh:
            fh.write(' ')
        s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
        with self.assertRaises(sm.SessionError) as cm:
            s.acquire(make_args())
        self.assertEqual(cm.exception.code, 5)
        assert_no_writes()

        # Managed multi-rank runs are refused before any lock/status write; the unmanaged
        # path is untouched because from_env returns None when no managed environment exists.
        old_ws = os.environ.get('WORLD_SIZE')
        try:
            os.environ['WORLD_SIZE'] = '2'
            self.assertIsNone(sm.ManagedSession.from_env('pretrain'))
            s = sm.ManagedSession(rdir, rid, 'att-x', 'pretrain')
            with self.assertRaises(sm.SessionError) as cm:
                s.acquire(make_args())
            self.assertEqual(cm.exception.code, 2)
            self.assertIn('multi-rank', str(cm.exception))
            assert_no_writes()
            p = cli(self.tmp, 'resume', rid, '--runs-root', self.runs, '--timeout', '5',
                    timeout=30, env_extra={'WORLD_SIZE': '2'})
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn('multi-rank', p.stdout)
            assert_no_writes()
        finally:
            if old_ws is None:
                os.environ.pop('WORLD_SIZE', None)
            else:
                os.environ['WORLD_SIZE'] = old_ws
