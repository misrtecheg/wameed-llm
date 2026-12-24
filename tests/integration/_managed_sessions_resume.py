"""Managed resume admission, restart reservation and conflict tests."""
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


class _ResumeMixin:
    def test_resume_retry_returns_recorded_outcome_before_live_writer_refusal(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-op')}}, run_id='res-op')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        sm.create_request(rdir, rid, 'resume', att, request_id='resume-A')
        sm.write_ack(rdir, 'resume-A', 'resume', att, 'applied', '', epoch=0, batch=2)
        held = sm.RunLock(os.path.join(rdir, 'writer.lock'))
        self.assertTrue(held.acquire())
        try:
            p, calls = self.cli_wrapped(
                'fail', 'resume', rid, '--runs-root', self.runs,
                '--request-id', 'resume-A', '--timeout', '2')
        finally:
            held.release()
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['command'], 'resume')
        self.assertEqual(out['target_attempt'], att)
        self.assertEqual(out['request_id'], 'resume-A')
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['attempt_id'], att)

    def test_resume_rejects_previous_stop_command_and_malformed_id_without_spawn(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-neg')}}, run_id='res-neg')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        sm.create_request(rdir, rid, 'resume', att, request_id='resume-A')
        sm.write_ack(rdir, 'resume-A', 'resume', att, 'applied', '', epoch=0, batch=2)
        sm.create_request(rdir, rid, 'stop', att, request_id='stop-A')
        sm.write_ack(rdir, 'stop-A', 'stop', att, 'applied', '', epoch=0, batch=2)
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        ckpt = os.path.join(rdir, 'checkpoints', 'keep_resume.pth')
        with open(ckpt, 'wb') as fh:
            fh.write(b'checkpoint-identity-bytes')
        ckpt_sha = sha256(ckpt)
        run_sha = sha256(os.path.join(rdir, 'run.json'))
        requests = os.path.join(rdir, 'control', 'requests')
        acks = os.path.join(rdir, 'control', 'acks')
        before_requests = sorted(os.listdir(requests))
        before_acks = sorted(os.listdir(acks))

        # Historical in-memory resume success is returned bound to the original attempt.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'resume-A', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['command'], 'resume')
        self.assertEqual(out['target_attempt'], att)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        self.assertEqual(self.read_status(rid)['attempt_id'], att)

        # A stop request id is an incompatible command reuse and is refused before spawn.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'stop-A', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('ERROR', p.stdout)

        # Malformed ids are refused before any side effect or spawn decision.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'bad/id', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('invalid request id', p.stdout)
        self.assertEqual(sorted(os.listdir(requests)), before_requests)
        self.assertEqual(sorted(os.listdir(acks)), before_acks)
        self.assertEqual(sha256(ckpt), ckpt_sha)
        self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_sha)
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['attempt_id'], att)

    def test_resume_explicit_id_restart_reservation_retry_and_result(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-resv')}}, run_id='res-resv')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        # First invocation times out after spawning the replacement attempt.
        p, calls = self.cli_wrapped(
            'noop', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '0.3')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertEqual(out['request_id'], 'restart-R1')
        self.assertEqual(out['command'], 'resume')
        att2 = out['attempt_id']
        self.assertNotEqual(att2, att)
        self.assertEqual(out['target_attempt'], att2)
        self.assertIn('result', out['retrieve'])
        req = sm.read_request(rdir, 'restart-R1')
        ack = sm.read_ack(rdir, 'restart-R1')
        self.assertEqual(req['command'], 'resume')
        self.assertEqual(req['target_attempt'], att2)
        self.assertEqual(req['run_id'], rid)
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['target_attempt'], att2)
        self.assertEqual(ack['attempt_id'], att2)

        # Same-id retry returns pending evidence and never spawns a second attempt.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '0.3')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['request_id'], 'restart-R1')
        self.assertEqual(out['attempt_id'], att2)
        self.assertEqual(out['target_attempt'], att2)
        self.assertIn('result', out['retrieve'])

        # result resolves the same pending operation with the same bounded wait.
        p = self.cli('result', rid, 'restart-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['attempt_id'], att2)
        self.assertEqual(out['request_id'], 'restart-R1')

        # Once the replacement attempt is actually ready, retry/result settle applied
        # without spawning again and identify the original attempt.
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'attempt_id': att2, 'state': 'completed', 'published_completion': True})
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '5')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], att2)
        self.assertEqual(out['attempt_id'], att2)
        self.assertTrue(out.get('ready'))
        p = self.cli('result', rid, 'restart-R1', '--runs-root', self.runs,
                     '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout)['status'], 'applied')

        # Later run state and a stale late settlement can never rewrite the stored result.
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'attempt_id': att2, 'state': 'stopped', 'published_completion': False})
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'restart-R1', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'applied')
        self.assertEqual(out['target_attempt'], att2)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        self.assertEqual(len([n for n in os.listdir(os.path.join(rdir, 'control', 'requests'))
                              if n.startswith('restart-R1')]), 1)

    def test_resume_conflicting_command_and_new_attempt_keep_historical_ids(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-hist')}}, run_id='res-hist')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': att})
        sm.create_request(rdir, rid, 'resume', att, request_id='resume-A')
        sm.write_ack(rdir, 'resume-A', 'resume', att, 'applied', '', epoch=0, batch=2)
        sm.create_request(rdir, rid, 'stop', att, request_id='stop-A')
        sm.write_ack(rdir, 'stop-A', 'stop', att, 'applied', '', epoch=0, batch=2)
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'stop-A', '--timeout', '2')
        self.assertEqual((p.returncode, calls), (2, 0), p.stdout)
        # Fresh restart with a new valid id works and binds the new attempt.
        p, calls = self.cli_wrapped(
            'complete', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fresh-R2', '--timeout', '5')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        started = json.loads(p.stdout)
        self.assertTrue(started['ready'])
        att2 = started['attempt_id']
        self.assertNotEqual(att2, att)
        ack2 = sm.read_ack(rdir, 'fresh-R2')
        self.assertEqual(ack2['status'], 'applied')
        self.assertEqual(ack2['target_attempt'], att2)
        # Old ids stay bound to their original attempt and never claim the new attempt live.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'resume-A', '--timeout', '2')
        self.assertEqual((p.returncode, calls), (0, 0), p.stdout)
        old = json.loads(p.stdout)
        self.assertEqual(old['status'], 'applied')
        self.assertEqual(old['target_attempt'], att)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fresh-R2', '--timeout', '2')
        self.assertEqual((p.returncode, calls), (0, 0), p.stdout)
        again = json.loads(p.stdout)
        self.assertEqual(again['status'], 'applied')
        self.assertEqual(again['target_attempt'], att2)
        self.assertEqual(self.read_status(rid)['attempt_id'], att2)

    def test_concurrent_same_id_resume_spawns_exactly_one_attempt(self):
        rid, rdir, _ = sm.create_run(self.runs, {'stage': 'pretrain', 'paths': {'run_dir': os.path.join(self.runs, 'res-conc')}}, run_id='res-conc')
        att = 'att-A'
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': att, 'published_completion': False})
        count = os.path.join(self.tmp, 'spawn-count-concurrent.txt')
        start = os.path.join(self.tmp, 'concurrent.start')
        base_env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'complete',
                             'P4START': start})
        cmd = [PY, '-B', self.spawn_wrapper, 'resume', rid, '--runs-root', self.runs,
               '--request-id', 'same-R', '--timeout', '15']
        ready_files = [start + '.ready.%d' % i for i in range(2)]
        procs = []
        for ready in ready_files:
            env = dict(base_env)
            env['P4READY'] = ready
            procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True,
                                          encoding='utf-8', errors='replace'))
        for proc in procs:
            self.children.append(proc.pid)
        try:
            self.assertTrue(self.wait_for(
                lambda: all(os.path.exists(path) for path in ready_files), timeout=30))
            with open(start, 'w', encoding='utf-8') as fh:
                fh.write('go')
            outputs = [proc.communicate(timeout=40)[0] for proc in procs]
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=20)
        for proc, out in zip(procs, outputs):
            self.assertEqual(proc.returncode, 0, out)
            self.children.remove(proc.pid)
        with open(count, encoding='utf-8') as fh:
            self.assertEqual(sum(1 for line in fh if line.strip()), 1)
        parsed = [json.loads(out) for out in outputs]
        attempts = set()
        statuses = []
        for out in parsed:
            if 'status' in out:
                statuses.append(out['status'])
                self.assertEqual(out['status'], 'applied')
            else:
                self.assertTrue(out['ready'])
                statuses.append('ready')
            attempts.add(out.get('attempt_id') or out.get('target_attempt'))
        self.assertEqual(attempts, {parsed[0].get('attempt_id') or parsed[0].get('target_attempt')})
        att2 = next(iter(attempts))
        self.assertNotEqual(att2, att)
        self.assertEqual(statuses.count('ready'), 1)
        self.assertEqual(statuses.count('applied'), 1)
        req = sm.read_request(rdir, 'same-R')
        ack = sm.read_ack(rdir, 'same-R')
        self.assertEqual(req['target_attempt'], att2)
        self.assertEqual(ack['target_attempt'], att2)
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(self.read_status(rid)['attempt_id'], att2)
