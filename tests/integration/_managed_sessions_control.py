"""Managed CLI control results, timeouts and exit-code tests."""
import glob
import json
import os
import subprocess
import sys
import threading
import time

from tests.integration._managed_sessions_base import (
    CLI, POPEN_FAIL_WRAPPER, PY, RESTART_WORKER, ROOT, SPAWN_WRAPPER, TOK_JSON,
    TOK_PATH, WORKER_WRAPPER, sha256, sm, tu, write_pretrain_data,
    write_sft_data, write_val_data,
)


class _ControlMixin:
    def test_cli_control_timeout_result_retrieval_and_idempotency(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='ctl-timeout')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        # Pending request with no worker: unresolved exits 13 with machine-readable evidence.
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'req-to',
                     '--timeout', '0.25', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertTrue(out['unresolved'])
        self.assertEqual(out['request_id'], 'req-to')
        self.assertEqual(out['command'], 'save')
        self.assertEqual(out['attempt_id'], att)
        self.assertEqual(out['target_attempt'], att)
        self.assertEqual(out['ack_status'], 'pending')
        self.assertIn('result', out['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        req_path = os.path.join(req_dir, 'req-to.json')
        self.assertTrue(os.path.isfile(req_path))
        self.assertIsNone(sm.read_ack(rdir, 'req-to'))

        # A timeout does not cancel the queued request: a worker still accepts and applies it.
        sess = sm.ManagedSession(rdir, rid, att, 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'req-to')['status'], 'accepted')

        # Timeout after acceptance is unresolved too, and result never issues a second action.
        p = self.cli('result', rid, 'req-to', '--runs-root', self.runs,
                     '--timeout', '0.25', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertEqual(out['ack_status'], 'accepted')
        self.assertEqual(out['request_id'], 'req-to')
        self.assertEqual(out['attempt_id'], att)
        files = [n for n in os.listdir(req_dir) if n.startswith('req-to')]
        self.assertEqual(files, ['req-to.json'])

        # Eventual outcome is retrievable after the original CLI call timed out.
        sess.apply_save_requests({'epoch': 0, 'batch': 2})
        out = self.cli_json('result', rid, 'req-to', '--runs-root', self.runs,
                            '--timeout', '5', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['save'], {'epoch': 0, 'batch': 2})

        # Result also works for a queued request with no acknowledgement yet.
        sm.create_request(rdir, rid, 'save', att, request_id='req-queued')
        p = self.cli('result', rid, 'req-queued', '--runs-root', self.runs,
                     '--timeout', '0.25', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['ack_status'], 'pending')
        self.assertEqual(out['request_id'], 'req-queued')

        # Duplicate id stays idempotent even after the run stopped; conflict is refused.
        stopped = sm.load_status(self.runs, rid)
        stopped['state'] = 'stopped'
        sm.write_status(self.runs, rid, stopped)
        out = self.cli_json('save', rid, '--runs-root', self.runs,
                            '--request-id', 'req-to', '--timeout', '5', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['request_id'], 'req-to')
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('req-to')],
                         ['req-to.json'])
        p = self.cli('stop', rid, '--runs-root', self.runs, '--request-id', 'req-to',
                     '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        # A brand-new request after a terminal state is refused explicitly.
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'req-after-stop',
                     '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('req-after-stop')], [])
        p = self.cli('result', rid, 'no-such', '--runs-root', self.runs,
                     '--timeout', '1', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)

    def test_control_deadline_expires_during_lock_contention_before_admission(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-lock')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        prefix = os.path.join(self.tmp, 'lockfail-control')
        count = os.path.join(self.tmp, 'spawn-count-lock.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        holder = sm._ControlLock(rdir)
        holder.__enter__()
        proc = None
        out = None
        exited = False
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'pause', rid, '--runs-root', self.runs,
                 '--request-id', 'late-pause', '--timeout', '0.10'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.control.lock.*'), timeout=15)
            self.assertTrue(flags, 'caller never reported the first failed control lock acquisition')
            try:
                out = proc.communicate(timeout=2.0)[0]
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
        finally:
            holder.__exit__(None, None, None)
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertTrue(exited, 'caller waited past its command deadline instead of expiring before admission')
        self.assertEqual(proc.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['request_id'], 'late-pause')
        req_path = os.path.join(rdir, 'control', 'requests', 'late-pause.json')
        self.assertFalse(os.path.exists(req_path))
        # After the lock is released the worker must see no late command to accept.
        sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertFalse(os.path.exists(req_path))
        self.assertIsNone(sm.read_ack(rdir, 'late-pause'))
        self.assertFalse(os.path.exists(count))

    def test_control_lock_released_before_deadline_admits_and_retrieves_with_custom_runs_root(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-accept')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        prefix = os.path.join(self.tmp, 'lockfail-accept')
        count = os.path.join(self.tmp, 'spawn-count-accept.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        holder = sm._ControlLock(rdir)
        holder.__enter__()
        released = False
        proc = None
        out = None
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'save', rid, '--runs-root', self.runs,
                 '--request-id', 'accepted-save', '--timeout', '1.2'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.control.lock.*'), timeout=15)
            self.assertTrue(flags)
            holder.__exit__(None, None, None)
            released = True
            out = proc.communicate(timeout=30)[0]
        finally:
            if not released:
                holder.__exit__(None, None, None)
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertEqual(proc.returncode, 13, out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'unresolved')
        self.assertTrue(payload['unresolved'])
        self.assertEqual(payload['request_id'], 'accepted-save')
        self.assertEqual(payload['command'], 'save')
        self.assertEqual(payload['target_attempt'], 'att-A')
        self.assertIn('result', payload['retrieve'])
        self.assertIn('--runs-root', payload['retrieve'])
        self.assertIn(self.runs, payload['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        self.assertTrue(os.path.isfile(os.path.join(req_dir, 'accepted-save.json')))
        self.assertIsNone(sm.read_ack(rdir, 'accepted-save'))
        self.assertFalse(os.path.exists(count))

        # Worker accepts the admitted request; same-ID retries stay unresolved without duplicates.
        sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'accepted-save')['status'], 'accepted')
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'accepted-save',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        retry = json.loads(p.stdout)
        self.assertEqual(retry['status'], 'unresolved')
        self.assertEqual(retry['ack_status'], 'accepted')
        self.assertEqual(retry['request_id'], 'accepted-save')
        self.assertEqual(retry['target_attempt'], 'att-A')
        self.assertIn('--runs-root', retry['retrieve'])
        self.assertIn(self.runs, retry['retrieve'])
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('accepted-save')],
                         ['accepted-save.json'])
        p = self.cli('result', rid, 'accepted-save', '--runs-root', self.runs,
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        pending = json.loads(p.stdout)
        self.assertEqual(pending['ack_status'], 'accepted')
        self.assertIn(self.runs, pending['retrieve'])

        sess.apply_save_requests({'epoch': 0, 'batch': 3})
        out = self.cli_json('result', rid, 'accepted-save', '--runs-root', self.runs,
                            '--timeout', '5', timeout=30)
        self.assertEqual(out['status'], 'applied')
        out = self.cli_json('save', rid, '--runs-root', self.runs, '--request-id', 'accepted-save',
                            '--timeout', '0', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], 'att-A')

    def test_control_duplicate_admitted_by_other_caller_resolves_after_expiry(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-dup')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        prefix = os.path.join(self.tmp, 'lockfail-dup')
        count = os.path.join(self.tmp, 'spawn-count-dup.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        holder = sm._ControlLock(rdir)
        holder.__enter__()
        released = False
        proc = None
        out = None
        exited = False
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'pause', rid, '--runs-root', self.runs,
                 '--request-id', 'dup-pause', '--timeout', '0.4'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.control.lock.*'), timeout=15)
            self.assertTrue(flags)
            # Another caller (reentrant holder) admits the same ID while the CLI waits.
            sm.create_request(rdir, rid, 'pause', 'att-A', request_id='dup-pause')
            try:
                out = proc.communicate(timeout=2.0)[0]
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
        finally:
            if not released:
                holder.__exit__(None, None, None)
                released = True
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertTrue(exited, 'duplicate waiter did not finish at its command deadline')
        self.assertEqual(proc.returncode, 13, out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'unresolved')
        self.assertTrue(payload['unresolved'])
        self.assertEqual(payload['request_id'], 'dup-pause')
        self.assertEqual(payload['target_attempt'], 'att-A')
        self.assertEqual(payload['ack_status'], 'pending')
        self.assertIn('result', payload['retrieve'])
        self.assertIn('--runs-root', payload['retrieve'])
        self.assertIn(self.runs, payload['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('dup-pause')],
                         ['dup-pause.json'])
        self.assertIsNone(sm.read_ack(rdir, 'dup-pause'))
        self.assertFalse(os.path.exists(count))
        sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
        sess.status = sm.load_status(self.runs, rid)
        sess.state = 'running'
        sess.poll_requests()
        self.assertEqual(sm.read_ack(rdir, 'dup-pause')['status'], 'accepted')
        p = self.cli('pause', rid, '--runs-root', self.runs, '--request-id', 'dup-pause',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        retry = json.loads(p.stdout)
        self.assertEqual(retry['request_id'], 'dup-pause')
        self.assertEqual(retry['ack_status'], 'accepted')
        self.assertEqual([n for n in os.listdir(req_dir) if n.startswith('dup-pause')],
                         ['dup-pause.json'])

    def test_control_zero_timeout_nonfinite_timeout_and_uncontended_success(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-zero')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        req_dir = os.path.join(rdir, 'control', 'requests')
        proc = subprocess.Popen(
            [PY, '-B', CLI, 'save', rid, '--runs-root', self.runs,
             '--request-id', 'ok-save', '--timeout', '5'],
            cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        out = None
        try:
            self.assertTrue(self.wait_for(
                lambda: os.path.isfile(os.path.join(req_dir, 'ok-save.json')), timeout=15))
            sess = sm.ManagedSession(rdir, rid, 'att-A', 'pretrain')
            sess.status = sm.load_status(self.runs, rid)
            sess.state = 'running'
            sess.poll_requests()
            sess.apply_save_requests({'epoch': 0, 'batch': 2})
            out = proc.communicate(timeout=30)[0]
        finally:
            if proc.poll() is None:
                self.terminate_tree(proc.pid)
                proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 0, out)
        ack = json.loads(out)
        self.assertEqual(ack['request_id'], 'ok-save')
        self.assertEqual(ack['command'], 'save')
        self.assertEqual(ack['target_attempt'], 'att-A')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(sm.read_ack(rdir, 'ok-save')['status'], 'applied')
        # A retained terminal ID resolves even with zero timeout.
        out = self.cli_json('save', rid, '--runs-root', self.runs, '--request-id', 'ok-save',
                            '--timeout', '0', timeout=30)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], 'att-A')
        # Zero timeout means no remaining admission budget for a fresh request.
        p = self.cli('pause', rid, '--runs-root', self.runs, '--request-id', 'zero-new',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['request_id'], 'zero-new')
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'zero-new.json')))
        sess.poll_requests()
        self.assertIsNone(sm.read_ack(rdir, 'zero-new'))
        # An already admitted pending request keeps the unresolved contract.
        sm.create_request(rdir, rid, 'save', 'att-A', request_id='pending-zero')
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'pending-zero',
                     '--timeout', '0', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        pending = json.loads(p.stdout)
        self.assertEqual(pending['status'], 'unresolved')
        self.assertTrue(pending['unresolved'])
        self.assertEqual(pending['ack_status'], 'pending')
        self.assertEqual(pending['request_id'], 'pending-zero')
        self.assertEqual(pending['target_attempt'], 'att-A')
        self.assertIn(self.runs, pending['retrieve'])
        # Non-finite timeout values are refused before any action.
        for bad_args in (
            ('pause', rid, '--runs-root', self.runs, '--request-id', 'nan-req', '--timeout', 'nan'),
            ('save', rid, '--runs-root', self.runs, '--timeout', 'inf'),
            ('resume', rid, '--runs-root', self.runs, '--request-id', 'inf-resume', '--timeout', 'inf'),
            ('result', rid, 'ok-save', '--runs-root', self.runs, '--timeout', '-inf'),
            ('start', '--runs-root', self.runs, '--stage', 'pretrain', '--timeout', 'nan'),
        ):
            p = self.cli(*bad_args, timeout=30)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertNotIn('Traceback', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'nan-req.json')))
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'inf-resume.json')))

    def test_cli_startup_unresolved_uses_distinct_exit_and_machine_payload(self):
        data = os.path.join(self.tmp, 'train.jsonl')
        write_pretrain_data(data, 4)
        p = self.cli('start', '--runs-root', self.runs, '--stage', 'pretrain',
                     '--run-id', 'start-to', '--data-path', data,
                     '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH,
                     '--hidden-size', '16', '--num-hidden-layers', '2',
                     '--max-seq-len', '16', '--batch-size', '2', '--epochs', '1000',
                     '--accumulation-steps', '2', '--save-interval', '1',
                     '--log-interval', '1', '--device', 'cpu', '--dtype', 'float32',
                     '--num-workers', '0', '--timeout', '0', timeout=120)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertTrue(out['unresolved'])
        self.assertFalse(out['ready'])
        self.assertEqual(out['outcome'], 'unresolved')
        self.assertTrue(out['attempt_id'])
        self.assertIsNone(out['request_id'])
        self.assertTrue(out['pid'])
        self.children.append(out['pid'])
        self.terminate_tree(out['pid'])
        rdir = os.path.join(self.runs, 'start-to')
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(rdir, 'writer.lock')), timeout=15))
        st = self.read_status('start-to')
        self.assertNotEqual(st.get('published_completion'), True)
