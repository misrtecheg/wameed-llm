"""Managed session identity, control channel, locking and CLI validation tests."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid

from tests.integration._managed_sessions_base import (
    CLI, POPEN_FAIL_WRAPPER, PY, RESTART_WORKER, ROOT, SPAWN_WRAPPER, TOK_JSON,
    TOK_PATH, WORKER_WRAPPER, sha256, sm, tu, write_pretrain_data,
    write_sft_data, write_val_data,
)


class _CoreMixin:
    def test_session_module_is_import_safe_and_runs_dir_ignored(self):
        code = ("import sys, trainer.session_manager as sm;"
                "print('TORCH' if 'torch' in sys.modules else 'NOTORCH');"
                "print(sm.RUN_SCHEMA); print(sm.STATUS_SCHEMA)")
        p = subprocess.run([PY, '-B', '-c', code], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout)
        lines = p.stdout.strip().splitlines()
        self.assertEqual(lines[0], 'NOTORCH')
        self.assertEqual(lines[1], sm.RUN_SCHEMA)
        with open(os.path.join(ROOT, '.gitignore'), encoding='utf-8') as fh:
            lines = [l.strip() for l in fh]
        self.assertIn('/runs/', lines)

    def test_run_ids_containment_and_atomic_json(self):
        for bad in ('', '.', '..', '../escape', 'a/b', 'a\\b', 'bad id', '-lead', 'x' * 65):
            with self.assertRaises(sm.SessionError) as cm:
                sm.validate_run_id(bad)
            self.assertEqual(cm.exception.code, 2)
        good = 'run-1_a.b'
        self.assertEqual(sm.validate_run_id(good), good)
        rdir = sm.run_path(self.runs, good)
        self.assertEqual(os.path.dirname(rdir), os.path.abspath(self.runs))
        with self.assertRaises(sm.SessionError):
            sm.run_path(self.runs, '../outside')

        repo = os.path.join(self.tmp, 'repo')
        os.makedirs(os.path.join(repo, 'scripts'))
        os.makedirs(os.path.join(repo, 'sub'))
        for rel in ('sub/a.jsonl', 'scripts/b.jsonl'):
            with open(os.path.join(repo, rel), 'w', encoding='utf-8') as fh:
                fh.write('{}\n')
        self.assertEqual(sm.canonical_path('sub/a.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'sub', 'a.jsonl')))
        self.assertEqual(sm.canonical_path('scripts/b.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'scripts', 'b.jsonl')))
        self.assertEqual(sm.canonical_path('b.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'scripts', 'b.jsonl')))
        with self.assertRaises(sm.SessionError):
            sm.canonical_path('missing.jsonl', must_exist=True, repo_root=repo)
        self.assertEqual(sm.canonical_path('new/file.jsonl', repo_root=repo),
                         os.path.normpath(os.path.join(repo, 'new', 'file.jsonl')))

        target = os.path.join(self.tmp, 'state.json')
        sm.atomic_write_json(target, {'a': 1, 'msg': 'مرحبا'})
        self.assertEqual(sm.read_json(target), {'a': 1, 'msg': 'مرحبا'})
        leftovers = [n for n in os.listdir(self.tmp) if n.endswith('.tmp')]
        self.assertEqual(leftovers, [])
        with open(target, 'w', encoding='utf-8') as fh:
            fh.write('{broken')
        self.assertEqual(sm.read_json(target, {'default': True}), {'default': True})

        rid, run_dir, run = sm.create_run(self.runs, {'stage': 'pretrain', 'seed': 3}, run_id='layout1')
        self.assertEqual(rid, 'layout1')
        layout = sm.run_layout(run_dir)
        for sub in ('logs', 'checkpoints', 'exports', 'control/requests', 'control/acks'):
            self.assertTrue(os.path.isdir(os.path.join(run_dir, sub)), sub)
        stored = sm.read_json(layout['run_json'])
        self.assertEqual(stored['schema'], sm.RUN_SCHEMA)
        self.assertEqual(stored['run_id'], 'layout1')
        self.assertEqual(stored['session_id'], 'layout1')
        self.assertTrue(os.path.isfile(layout['metrics_jsonl']))
        with self.assertRaises(sm.SessionError):
            sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='layout1')

    def test_control_channel_durable_ack_rejections_and_pending(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='ctl1')
        attempt = 'att-A'
        sm.write_status(self.runs, rid, {'state': 'running', 'attempt_id': attempt, 'stage': 'pretrain'})
        # No writer yet: submit returns pending, durably stores the request, writes no ack.
        pending = sm.submit_command(self.runs, rid, 'save', target_attempt=attempt,
                                    request_id='req-save', timeout=0.2)
        self.assertEqual(pending['status'], 'pending')
        self.assertTrue(os.path.isfile(os.path.join(rdir, 'control', 'requests', 'req-save.json')))
        self.assertIsNone(sm.read_ack(rdir, 'req-save'))

        sess = sm.ManagedSession(rdir, rid, attempt, 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.status.update({'state': 'running', 'attempt_id': attempt, 'stage': 'pretrain'})
        sess.state = 'running'
        sess.poll_requests()
        ack = sm.read_ack(rdir, 'req-save')
        self.assertEqual(ack['schema'], sm.ACK_SCHEMA)
        self.assertEqual(ack['request_id'], 'req-save')
        self.assertEqual(ack['target_attempt'], attempt)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual([p['command'] for p in sm.load_status(self.runs, rid)['pending_requests']], ['save'])
        # Same request id is idempotent for the same command/target, rejected for a conflict.
        same = sm.submit_command(self.runs, rid, 'save', target_attempt=attempt,
                                 request_id='req-save', timeout=0.2)
        self.assertEqual(same['status'], 'accepted')
        with self.assertRaises(sm.SessionError) as cm:
            sm.submit_command(self.runs, rid, 'stop', target_attempt=attempt,
                              request_id='req-save', timeout=0.2)
        self.assertEqual(cm.exception.code, 2)
        with self.assertRaises(sm.SessionError):
            sm.create_request(rdir, rid, 'pause', attempt, request_id='req-save')

        # Stale attempt, wrong run, malformed request/id are rejected without pending state.
        sm.create_request(rdir, rid, 'pause', 'att-OLD', request_id='stale1')
        sm.create_request(rdir, 'other-run', 'pause', attempt, request_id='wrongrun')
        os.makedirs(os.path.join(rdir, 'control', 'requests'), exist_ok=True)
        badid = os.path.join(rdir, 'control', 'requests', 'badid.json')
        with open(badid, 'w', encoding='utf-8') as fh:
            json.dump({'schema': sm.REQUEST_SCHEMA, 'request_id': 'different', 'run_id': rid,
                       'command': 'pause', 'target_attempt': attempt}, fh)
        malformed = os.path.join(rdir, 'control', 'requests', 'malformed.json')
        with open(malformed, 'w', encoding='utf-8') as fh:
            fh.write('{not-json')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'stale1')['status'], 'rejected')
        self.assertIn('stale', sm.read_ack(rdir, 'stale1')['reason'])
        self.assertIn('another run', sm.read_ack(rdir, 'wrongrun')['reason'])
        self.assertEqual(sm.read_ack(rdir, 'badid')['status'], 'rejected')
        self.assertEqual(sm.read_ack(rdir, 'malformed')['status'], 'rejected')

        # Stop takes precedence over a pending pause.
        sm.create_request(rdir, rid, 'pause', attempt, request_id='p-first')
        sm.create_request(rdir, rid, 'stop', attempt, request_id='s-second')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 's-second')['status'], 'accepted')
        self.assertEqual(sm.read_ack(rdir, 'p-first')['status'], 'rejected')
        self.assertIn('stop', sm.read_ack(rdir, 'p-first')['reason'])
        # Stop also supersedes an already accepted pending pause.
        self.assertEqual([r['command'] for r in sess.has_pending('save', 'stop')], ['save', 'stop'])

        # Save confirmation only after apply; pending state cleared.
        sess._pending = {}
        sm.create_request(rdir, rid, 'save', attempt, request_id='save2')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'save2')['status'], 'accepted')
        sess.apply_save_requests({'epoch': 0, 'batch': 2})
        ack = sm.read_ack(rdir, 'save2')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(ack['save'], {'epoch': 0, 'batch': 2})
        self.assertEqual(sm.load_status(self.runs, rid)['pending_requests'], [])

        # Paused session accepts resume, rejects pause; running session rejects resume.
        sess.state = 'paused'
        sm.create_request(rdir, rid, 'resume', attempt, request_id='res1')
        sm.create_request(rdir, rid, 'pause', attempt, request_id='pause-while-paused')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'res1')['status'], 'accepted')
        self.assertEqual(sm.read_ack(rdir, 'pause-while-paused')['status'], 'rejected')
        sess.state = 'running'
        sm.create_request(rdir, rid, 'resume', attempt, request_id='res2')
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'res2')['status'], 'rejected')

    def test_writer_lock_blocks_second_writer_and_releases_on_death(self):
        lock_path = os.path.join(self.tmp, 'writer.lock')
        child = os.path.join(self.tmp, 'locker.py')
        with open(child, 'w', encoding='utf-8') as fh:
            fh.write(
                'import os, sys, time\n'
                'sys.path.insert(0, os.environ["P4ROOT"])\n'
                'import trainer.session_manager as sm\n'
                'lock = sm.RunLock(os.environ["P4LOCK"])\n'
                'assert lock.acquire()\n'
                'print("LOCKED", flush=True)\n'
                'try:\n'
                '    while sys.stdin.readline().strip() != "release":\n'
                '        time.sleep(0.05)\n'
                'finally:\n'
                '    lock.release()\n')
        env = self.env({'P4ROOT': ROOT, 'P4LOCK': lock_path})
        proc = subprocess.Popen([PY, '-B', child], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=env)
        self.children.append(proc.pid)
        try:
            line = proc.stdout.readline().strip()
            self.assertEqual(line, 'LOCKED')
            second = sm.RunLock(lock_path)
            self.assertFalse(second.acquire())
            self.assertFalse(sm.lock_probe(lock_path))
        finally:
            proc.kill()
            proc.wait(timeout=20)
            try:
                proc.stdin.close()
                proc.stdout.close()
            except Exception:
                pass
        self.assertTrue(self.wait_for(lambda: sm.lock_probe(lock_path), timeout=10))
        third = sm.RunLock(lock_path)
        self.assertTrue(third.acquire())
        third.release()

    def test_cli_help_validation_errors_and_explicit_stage(self):
        p = self.cli('--help', timeout=60)
        self.assertEqual(p.returncode, 0)
        for cmd in ('start', 'list', 'status', 'watch', 'save', 'pause', 'resume', 'stop', 'result'):
            self.assertIn(cmd, p.stdout)
        empty = self.cli_json('list', '--runs-root', self.runs)
        self.assertEqual(empty, {'runs': []})

        data = os.path.join(self.tmp, 'train.jsonl')
        write_pretrain_data(data, 4)
        base_args = ['start', '--runs-root', self.runs, '--stage', 'pretrain',
                     '--data-path', data, '--tokenizer-json', TOK_JSON,
                     '--tokenizer-path', TOK_PATH, '--hidden-size', '16',
                     '--num-hidden-layers', '2', '--max-seq-len', '16',
                     '--batch-size', '2', '--epochs', '1', '--accumulation-steps', '2',
                     '--save-interval', '1', '--log-interval', '1', '--device', 'cpu',
                     '--dtype', 'float32', '--num-workers', '0']
        # Invalid run id rejected before writing any run directory.
        out = self.cli(*(base_args + ['--run-id', '../escape']), timeout=60).stdout
        self.assertIn('ERROR', out)
        self.assertFalse(os.path.exists(self.runs))
        # Multi-rank managed runs are rejected before writing.
        p = self.cli(*(base_args + ['--run-id', 'ddp']), env_extra={'WORLD_SIZE': '2'})
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('multi-rank', p.stdout)
        self.assertFalse(os.path.exists(self.runs))
        # Synthetic pretraining prefix and synthetic data are rejected.
        p = self.cli(*(base_args + ['--run-id', 'synth', '--save-weight', 'pretrain']))
        self.assertEqual(p.returncode, 2, p.stdout)
        t2t = os.path.join(self.tmp, 'pretrain_t2t_mini.jsonl')
        write_pretrain_data(t2t, 2)
        p = self.cli('start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'synth2',
                     '--data-path', t2t, '--tokenizer-json', TOK_JSON,
                     '--tokenizer-path', TOK_PATH, '--hidden-size', '16',
                     '--num-hidden-layers', '2', '--max-seq-len', '16',
                     '--batch-size', '2', '--epochs', '1', '--accumulation-steps', '2',
                     '--save-interval', '1', '--log-interval', '1', '--device', 'cpu',
                     '--dtype', 'float32', '--num-workers', '0')
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertFalse(os.path.exists(self.runs))

        sft = os.path.join(self.tmp, 'sft.jsonl')
        write_sft_data(sft)
        sft_args = ['start', '--runs-root', self.runs, '--stage', 'full_sft',
                    '--run-id', 'sft-no-base', '--data-path', sft,
                    '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                    '--hidden-size', '16', '--num-hidden-layers', '2',
                    '--max-seq-len', '16', '--batch-size', '2', '--epochs', '1',
                    '--accumulation-steps', '2', '--save-interval', '1',
                    '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
                    '--num-workers', '0']
        p = self.cli(*sft_args)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('requires explicit --base-run or --from-weight', p.stdout)
        p = self.cli(*(sft_args[:-2] + ['--run-id', 'sft-synth', '--from-weight', 'pretrain_384',
                                        '--num-workers', '0']))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('synthetic', p.stdout)
        p = self.cli(*(sft_args[:-2] + ['--run-id', 'sft-missing-base', '--base-run', 'no-such-run',
                                        '--num-workers', '0']))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertFalse(os.path.exists(self.runs))
        p = self.cli('status', 'missing-run', '--runs-root', self.runs, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn('ERROR', p.stdout)
