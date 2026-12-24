"""Managed control, restart and spawn deadline-expiry tests."""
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


class _ExpiryMixin:
    def test_resume_deadline_expires_before_restart_reservation_and_during_spawn_lock(self):
        rid, rdir, _run = sm.create_run(
            self.runs, {'stage': 'pretrain',
                        'paths': {'run_dir': os.path.join(self.runs, 'deadline-resume')}},
            run_id='deadline-resume')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-A', 'published_completion': False})
        ckdir = os.path.join(rdir, 'checkpoints')
        os.makedirs(ckdir, exist_ok=True)
        ckpt = os.path.join(ckdir, 'latest.pth')
        with open(ckpt, 'wb') as fh:
            fh.write(b'verified-checkpoint-sentinel')
        before_hash = sha256(ckpt)
        p, calls = self.cli_wrapped(
            'noop', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'zero-resume', '--timeout', '0')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'zero-resume')
        self.assertEqual(sha256(ckpt), before_hash)
        self.assertEqual(self.read_status(rid).get('attempt_id'), 'att-A')
        self.assertEqual(self.read_status(rid).get('state'), 'stopped')
        self.assertIsNone(sm.read_request(rdir, 'zero-resume'))
        self.assertIsNone(sm.read_ack(rdir, 'zero-resume'))

        rid2, rdir2, _run2 = sm.create_run(
            self.runs, {'stage': 'pretrain',
                        'paths': {'run_dir': os.path.join(self.runs, 'deadline-spawn')}},
            run_id='deadline-spawn')
        sm.write_status(self.runs, rid2, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid2, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-S', 'published_completion': False})
        ckdir2 = os.path.join(rdir2, 'checkpoints')
        os.makedirs(ckdir2, exist_ok=True)
        ckpt2 = os.path.join(ckdir2, 'latest.pth')
        with open(ckpt2, 'wb') as fh:
            fh.write(b'verified-checkpoint-sentinel-2')
        before_hash2 = sha256(ckpt2)
        os.makedirs(os.path.join(rdir2, 'control'), exist_ok=True)
        spawn_holder = sm.RunLock(os.path.join(rdir2, 'control', 'spawn.lock'))
        self.assertTrue(spawn_holder.acquire())
        prefix = os.path.join(self.tmp, 'lockfail-spawn')
        count = os.path.join(self.tmp, 'spawn-count-resume.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'fail',
                        'P4LOCKSIGNAL': prefix})
        proc = None
        out = None
        exited = False
        try:
            proc = subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'resume', rid2, '--runs-root', self.runs,
                 '--request-id', 'spawn-wait', '--timeout', '0.3'],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            flags = self.wait_for(lambda: glob.glob(prefix + '.spawn.lock.*'), timeout=15)
            self.assertTrue(flags, 'resume did not report the failed spawn lock acquisition')
            try:
                out = proc.communicate(timeout=2.0)[0]
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
        finally:
            spawn_holder.release()
            if proc is not None and proc.poll() is None:
                try:
                    out = proc.communicate(timeout=15)[0]
                except subprocess.TimeoutExpired:
                    self.terminate_tree(proc.pid)
                    out = proc.communicate(timeout=10)[0]
        self.assertTrue(exited, 'resume waited past its deadline for the spawn lock')
        self.assertEqual(proc.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), out)
        payload = json.loads(out)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'spawn-wait')
        self.assertFalse(os.path.exists(count))
        self.assertIsNone(sm.read_request(rdir2, 'spawn-wait'))
        self.assertIsNone(sm.read_ack(rdir2, 'spawn-wait'))
        self.assertEqual(sha256(ckpt2), before_hash2)
        self.assertEqual(self.read_status(rid2).get('attempt_id'), 'att-S')
        self.assertEqual(self.read_status(rid2).get('state'), 'stopped')

    def test_pause_and_resume_expire_after_request_temp_preparation_before_admission(self):
        rid, rdir, _run = sm.create_run(
            self.runs, {'stage': 'pretrain',
                        'paths': {'run_dir': os.path.join(self.runs, 'pub-deadline')}},
            run_id='pub-deadline')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        req_dir = os.path.join(rdir, 'control', 'requests')
        ack_dir = os.path.join(rdir, 'control', 'acks')
        marker_pause = os.path.join(self.tmp, 'pubmark-pause.txt')
        p, calls = self.cli_wrapped(
            'noop', 'pause', rid, '--runs-root', self.runs,
            '--request-id', 'pub-pause', '--timeout', '0.5',
            env_extra={'P4SLOWREQUEST': '1.0', 'P4PUBMARK': marker_pause})
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'pause')
        self.assertEqual(payload['request_id'], 'pub-pause')
        self.assertTrue(os.path.isfile(marker_pause),
                        'slow request temp preparation was not reached')
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'pub-pause.json')))
        self.assertIsNone(sm.read_ack(rdir, 'pub-pause'))
        self.assertEqual([n for n in os.listdir(req_dir) if n.endswith('.tmp')], [])
        self.assertEqual([n for n in os.listdir(ack_dir) if n.endswith('.tmp')]
                         if os.path.isdir(ack_dir) else [], [])

        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'stopped', 'attempt_id': 'att-A', 'published_completion': False})
        ckdir = os.path.join(rdir, 'checkpoints')
        os.makedirs(ckdir, exist_ok=True)
        ckpt = os.path.join(ckdir, 'latest.pth')
        with open(ckpt, 'wb') as fh:
            fh.write(b'verified-checkpoint-sentinel')
        before_hash = sha256(ckpt)
        count = os.path.join(self.tmp, 'spawn-count-pub-resume.txt')
        marker_resume = os.path.join(self.tmp, 'pubmark-resume.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count, 'P4SPAWN_MODE': 'noop',
                        'P4SLOWREQUEST': '1.0', 'P4PUBMARK': marker_resume})
        p = subprocess.run(
            [PY, '-B', self.spawn_wrapper, 'resume', rid, '--runs-root', self.runs,
             '--request-id', 'pub-resume', '--timeout', '0.5'],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', timeout=60)
        self.assertEqual(p.returncode, getattr(sm, 'ADMISSION_EXPIRED_EXIT', 14), p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'expired_before_admission')
        self.assertFalse(payload['admitted'])
        self.assertFalse(payload['queued'])
        self.assertNotIn('retrieve', payload)
        self.assertEqual(payload['command'], 'resume')
        self.assertEqual(payload['request_id'], 'pub-resume')
        self.assertTrue(os.path.isfile(marker_resume),
                        'slow reservation temp preparation was not reached')
        self.assertFalse(os.path.exists(count))
        self.assertIsNone(sm.read_request(rdir, 'pub-resume'))
        self.assertIsNone(sm.read_ack(rdir, 'pub-resume'))
        self.assertEqual([n for n in os.listdir(req_dir)
                          if n.endswith('.tmp') or n.startswith('pub-resume')], [])
        self.assertEqual([n for n in os.listdir(ack_dir)
                          if n.endswith('.tmp') or n.startswith('pub-resume')], [])
        self.assertEqual(sha256(ckpt), before_hash)
        self.assertEqual(self.read_status(rid).get('attempt_id'), 'att-A')
        self.assertEqual(self.read_status(rid).get('state'), 'stopped')

    def test_stop_priority_deadline_admission_with_sixty_four_nonstop(self):
        rid, rdir, _run = sm.create_run(self.runs, {'stage': 'pretrain'}, run_id='deadline-stop')
        sm.write_status(self.runs, rid, {
            'schema': sm.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'state': 'running', 'attempt_id': 'att-A'})
        for idx in range(sm.MAX_OUTSTANDING_NONSTOP):
            sm.create_request(rdir, rid, 'save', 'att-A', request_id='fill-%02d' % idx)
        p = self.cli('stop', rid, '--runs-root', self.runs, '--request-id', 'stop-priority',
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        payload = json.loads(p.stdout)
        self.assertEqual(payload['status'], 'unresolved')
        self.assertEqual(payload['request_id'], 'stop-priority')
        self.assertEqual(payload['command'], 'stop')
        self.assertEqual(payload['target_attempt'], 'att-A')
        self.assertIn(self.runs, payload['retrieve'])
        req_dir = os.path.join(rdir, 'control', 'requests')
        self.assertTrue(os.path.isfile(os.path.join(req_dir, 'stop-priority.json')))
        self.assertIsNone(sm.read_ack(rdir, 'stop-priority'))
        p = self.cli('save', rid, '--runs-root', self.runs, '--request-id', 'over-limit',
                     '--timeout', '2', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('admission limit', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(req_dir, 'over-limit.json')))
