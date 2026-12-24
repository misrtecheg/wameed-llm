"""Managed restart launch, failure and concurrent-observer tests."""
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


class _RestartMixin:
    def test_resume_restart_prelaunch_log_fault_persists_error_and_new_id_restarts(self):
        rid, rdir = self.stopped_run('res-prelaunch')
        log_path = os.path.join(rdir, 'logs', 'trainer.log')
        os.makedirs(log_path)
        p = self.cli('resume', rid, '--runs-root', self.runs,
                     '--request-id', 'fault-R1', '--timeout', '1', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        first = json.loads(p.stdout)
        ack = sm.read_ack(rdir, 'fault-R1')
        att2 = ack['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(first, ack)
        self.assertEqual(first['status'], 'error')
        self.assertEqual(first['target_attempt'], att2)
        self.assertEqual(first['attempt_id'], att2)
        self.assertFalse(first['ready'])
        self.assertEqual(first['outcome'], 'launch_failed')
        self.assertIn('before any child', first['reason'])
        self.assertEqual(sm.read_request(rdir, 'fault-R1')['target_attempt'], att2)
        # A definitive pre-launch failure leaves current state and disk untouched.
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['attempt_id'], 'att-A')
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
        self.assertTrue(os.path.isdir(log_path))
        # result and same-ID retry agree with the first response and never re-execute.
        p = self.cli('result', rid, 'fault-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout), first)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fault-R1', '--timeout', '0.2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout), first)
        self.assertEqual(self.read_status(rid)['attempt_id'], 'att-A')
        # A fresh valid ID restarts normally once the fault is removed.
        os.rmdir(log_path)
        p, calls = self.cli_wrapped(
            'complete', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'fault-R2', '--timeout', '5')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        started = json.loads(p.stdout)
        self.assertTrue(started['ready'], started)
        att3 = started['attempt_id']
        self.assertNotEqual(att3, att2)
        ack2 = sm.read_ack(rdir, 'fault-R2')
        self.assertEqual(ack2['status'], 'applied')
        self.assertEqual(ack2['target_attempt'], att3)
        self.assertEqual(sm.read_ack(rdir, 'fault-R1')['status'], 'error')
        self.assertEqual(sm.read_ack(rdir, 'fault-R1')['target_attempt'], att2)
        self.assertEqual(self.read_status(rid)['attempt_id'], att3)

    def test_resume_restart_popen_failure_before_child_persists_error(self):
        rid, rdir = self.stopped_run('res-popen')
        worker, wrapper, popen_wrapper = self.write_worker_scripts()
        count = os.path.join(self.tmp, 'popen-count.txt')
        env = self.env({'P4ROOT': ROOT, 'P4COUNT': count})
        p = self.cli_env(popen_wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'popen-R1', '--timeout', '1', env=env, timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(self.count_lines(count), 1)
        first = json.loads(p.stdout)
        ack = sm.read_ack(rdir, 'popen-R1')
        att2 = ack['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(first, ack)
        self.assertEqual(first['status'], 'error')
        self.assertEqual(first['outcome'], 'launch_failed')
        self.assertFalse(first['ready'])
        self.assertIn('P4_POPEN_SENTINEL', first['reason'])
        self.assertIn('before any child', first['reason'])
        self.assertFalse(os.path.exists(os.path.join(rdir, 'writer.json')))
        self.assertEqual(self.read_status(rid)['attempt_id'], 'att-A')
        p = self.cli('result', rid, 'popen-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout), first)
        p = self.cli_env(popen_wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'popen-R1', '--timeout', '0.2', env=env, timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(self.count_lines(count), 1, 'same-ID retry must not attempt Popen again')
        self.assertEqual(json.loads(p.stdout), first)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')

    def test_resume_restart_ready_after_cli_timeout_survives_stop_and_new_attempt(self):
        rid, rdir = self.stopped_run('res-durable')
        worker, wrapper, _popen = self.write_worker_scripts()
        barrier = os.path.join(self.tmp, 'durable.barrier')
        marker = os.path.join(self.tmp, 'durable.marker')
        pidfile = os.path.join(self.tmp, 'durable.pid')
        env, count = self.worker_env(worker, 'ready_stop', barrier, marker, pidfile)
        p = self.cli_env(wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'durable-R1', '--timeout', '0.4',
                         env=env, timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        self.assertEqual(out['status'], 'unresolved')
        self.assertEqual(out['request_id'], 'durable-R1')
        att2 = out['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(self.count_lines(count), 1)
        ack = sm.read_ack(rdir, 'durable-R1')
        self.assertEqual(ack['status'], 'accepted')
        self.assertEqual(ack['outcome'], 'starting')
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile), timeout=15))
        self.assertTrue(self.read_pid_file(pidfile))
        # Release the worker barrier: real writer ownership plus persisted running state.
        with open(barrier, 'w', encoding='utf-8') as fh:
            fh.write('go')
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.ready'), timeout=30))
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['attempt_id'], att2)
        writer = sm.read_json(os.path.join(rdir, 'writer.json'), {}) or {}
        self.assertEqual(writer.get('attempt_id'), att2)
        self.assertFalse(writer.get('released'))
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        observed = sm.attempt_start_outcome(rdir, att2, proc=None, deadline=time.monotonic())
        self.assertTrue(observed.get('ready'), observed)
        self.assertEqual(observed.get('state'), 'running')
        # Do not call result/retry yet: normal stop finishes and releases the writer.
        stopped = self.cli_json('stop', rid, '--runs-root', self.runs,
                                '--request-id', 'stop-after-restart', '--timeout', '15',
                                timeout=60)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['target_attempt'], att2)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.stopped'), timeout=15))
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(rdir, 'writer.lock')), timeout=15))
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['attempt_id'], att2)
        self.assertFalse(st.get('published_completion'))
        # First later result reports the durable startup success, not the later stop.
        p = self.cli('result', rid, 'durable-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        res = json.loads(p.stdout)
        self.assertEqual(res['status'], 'applied')
        self.assertTrue(res['ready'])
        self.assertEqual(res['target_attempt'], att2)
        self.assertEqual(res['attempt_id'], att2)
        self.assertEqual(res['outcome'], 'ready')
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        # Same-ID retry returns the same historical result without spawning.
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'durable-R1', '--timeout', '2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout), res)
        self.assertEqual(self.read_status(rid)['state'], 'stopped')
        # A late settlement and a subsequent attempt cannot rewrite the historical outcome.
        late = sm.settle_restart_request(rdir, 'durable-R1', att2, 'error', 'late stop')
        self.assertEqual(late['status'], 'applied')
        p, calls = self.cli_wrapped(
            'complete', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'durable-R2', '--timeout', '5')
        self.assertEqual(calls, 1, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        att3 = json.loads(p.stdout)['attempt_id']
        self.assertNotEqual(att3, att2)
        self.assertEqual(sm.read_ack(rdir, 'durable-R2')['target_attempt'], att3)
        p = self.cli('result', rid, 'durable-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout), res)
        self.assertEqual(self.read_status(rid)['attempt_id'], att3)

    def test_resume_restart_startup_failure_before_ready_and_fast_completion(self):
        rid, rdir = self.stopped_run('res-failstart')
        worker, wrapper, _popen = self.write_worker_scripts()
        barrier = os.path.join(self.tmp, 'failstart.barrier')
        marker = os.path.join(self.tmp, 'failstart.marker')
        pidfile = os.path.join(self.tmp, 'failstart.pid')
        env, count = self.worker_env(worker, 'fail_before_ready', barrier, marker, pidfile)
        p = self.cli_env(wrapper, 'resume', rid, '--runs-root', self.runs,
                         '--request-id', 'startfail-R1', '--timeout', '0.4',
                         env=env, timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out = json.loads(p.stdout)
        att2 = out['target_attempt']
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(self.count_lines(count), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile), timeout=15))
        self.read_pid_file(pidfile)
        with open(barrier, 'w', encoding='utf-8') as fh:
            fh.write('go')
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.failed'), timeout=30))
        ack = sm.read_ack(rdir, 'startfail-R1')
        self.assertEqual(ack['status'], 'error')
        self.assertFalse(ack['ready'])
        self.assertEqual(ack['outcome'], 'failed')
        self.assertEqual(ack['target_attempt'], att2)
        self.assertIn('synthetic startup failure before ready', ack['reason'])
        st = self.read_status(rid)
        self.assertEqual(st['state'], 'failed')
        self.assertEqual(st['attempt_id'], att2)
        p = self.cli('result', rid, 'startfail-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout)['status'], 'error')
        self.assertEqual(json.loads(p.stdout)['target_attempt'], att2)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid, '--runs-root', self.runs,
            '--request-id', 'startfail-R1', '--timeout', '0.2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(json.loads(p.stdout)['outcome'], 'failed')
        # Fast verified completion is also settled on the original reservation,
        # even though the CLI already timed out waiting for startup.
        rid2, rdir2 = self.stopped_run('res-fastcmp')
        barrier2 = os.path.join(self.tmp, 'fastcmp.barrier')
        marker2 = os.path.join(self.tmp, 'fastcmp.marker')
        pidfile2 = os.path.join(self.tmp, 'fastcmp.pid')
        env2, count2 = self.worker_env(worker, 'complete', barrier2, marker2, pidfile2)
        p = self.cli_env(wrapper, 'resume', rid2, '--runs-root', self.runs,
                         '--request-id', 'fastcmp-R1', '--timeout', '0.4',
                         env=env2, timeout=30)
        self.assertEqual(p.returncode, 13, p.stdout)
        out2 = json.loads(p.stdout)
        attB = out2['target_attempt']
        self.assertNotEqual(attB, 'att-A')
        self.assertEqual(self.count_lines(count2), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile2), timeout=15))
        self.read_pid_file(pidfile2)
        with open(barrier2, 'w', encoding='utf-8') as fh:
            fh.write('go')
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker2 + '.completed'), timeout=30))
        ackB = sm.read_ack(rdir2, 'fastcmp-R1')
        self.assertEqual(ackB['status'], 'applied')
        self.assertTrue(ackB['ready'])
        self.assertEqual(ackB['target_attempt'], attB)
        st2 = self.read_status(rid2)
        self.assertEqual(st2['state'], 'completed')
        self.assertTrue(st2['published_completion'])
        self.assertEqual(st2['attempt_id'], attB)
        p = self.cli('result', rid2, 'fastcmp-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        resB = json.loads(p.stdout)
        self.assertEqual(resB['status'], 'applied')
        self.assertEqual(resB['target_attempt'], attB)
        p, calls = self.cli_wrapped(
            'fail', 'resume', rid2, '--runs-root', self.runs,
            '--request-id', 'fastcmp-R1', '--timeout', '0.2')
        self.assertEqual(calls, 0, p.stdout)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout), resB)

    def test_resume_restart_concurrent_observers_and_normal_resume_without_id(self):
        rid, rdir = self.stopped_run('res-obs')
        worker, wrapper, _popen = self.write_worker_scripts()
        barrier = os.path.join(self.tmp, 'obs.barrier')
        marker = os.path.join(self.tmp, 'obs.marker')
        pidfile = os.path.join(self.tmp, 'obs.pid')
        env, count = self.worker_env(worker, 'ready_stop', barrier, marker, pidfile)
        proc = subprocess.Popen(
            [PY, '-B', wrapper, 'resume', rid, '--runs-root', self.runs,
             '--request-id', 'obs-R1', '--timeout', '10'],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        self.children.append(proc.pid)
        try:
            self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.launched'), timeout=15))
            with open(barrier, 'w', encoding='utf-8') as fh:
                fh.write('go')
            out = proc.communicate(timeout=30)[0]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)
        self.children.remove(proc.pid)
        self.assertEqual(proc.returncode, 0, out)
        started = json.loads(out)
        att2 = started.get('attempt_id') or started.get('target_attempt')
        self.assertNotEqual(att2, 'att-A')
        self.assertEqual(self.count_lines(count), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile), timeout=15))
        self.read_pid_file(pidfile)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.ready'), timeout=30))
        ack = sm.read_ack(rdir, 'obs-R1')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(ack['target_attempt'], att2)
        # Concurrent result/retry observers agree with the stored outcome and never spawn.
        obs_count = os.path.join(self.tmp, 'obs-retry-count.txt')
        retry_env = self.env({'P4ROOT': ROOT, 'P4COUNT': obs_count, 'P4SPAWN_MODE': 'fail'})
        obs_procs = []
        try:
            obs_procs.append(subprocess.Popen(
                [PY, '-B', CLI, 'result', rid, 'obs-R1', '--runs-root', self.runs,
                 '--timeout', '2'],
                cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace'))
            obs_procs.append(subprocess.Popen(
                [PY, '-B', CLI, 'result', rid, 'obs-R1', '--runs-root', self.runs,
                 '--timeout', '2'],
                cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace'))
            obs_procs.append(subprocess.Popen(
                [PY, '-B', self.spawn_wrapper, 'resume', rid, '--runs-root', self.runs,
                 '--request-id', 'obs-R1', '--timeout', '2'],
                cwd=ROOT, env=retry_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace'))
            for proc_i in obs_procs:
                self.children.append(proc_i.pid)
            outputs = [proc_i.communicate(timeout=30)[0] for proc_i in obs_procs]
            codes = [proc_i.returncode for proc_i in obs_procs]
            for proc_i in list(obs_procs):
                self.children.remove(proc_i.pid)
        finally:
            for proc_i in obs_procs:
                if proc_i.poll() is None:
                    proc_i.kill()
                    proc_i.wait(timeout=15)
        self.assertEqual(codes, [0, 0, 0], outputs)
        for text_out in outputs:
            parsed = json.loads(text_out)
            self.assertEqual(parsed['status'], 'applied')
            self.assertEqual(parsed['target_attempt'], att2)
        self.assertEqual(self.count_lines(obs_count), 0)
        self.assertEqual(self.count_lines(count), 1)
        self.assertEqual(self.read_status(rid)['state'], 'running')
        stopped = self.cli_json('stop', rid, '--runs-root', self.runs,
                                '--request-id', 'obs-stop', '--timeout', '15', timeout=60)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker + '.stopped'), timeout=15))
        p = self.cli('result', rid, 'obs-R1', '--runs-root', self.runs,
                     '--timeout', '0.2', timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(json.loads(p.stdout)['status'], 'applied')
        # Normal resume without an explicit request ID works through the worker lifecycle.
        rid2, rdir2 = self.stopped_run('res-noid')
        worker2, wrapper2, _p2 = self.write_worker_scripts()
        marker2 = os.path.join(self.tmp, 'noid.marker')
        pidfile2 = os.path.join(self.tmp, 'noid.pid')
        env2, count2 = self.worker_env(worker2, 'ready_stop', None, marker2, pidfile2)
        p = self.cli_env(wrapper2, 'resume', rid2, '--runs-root', self.runs,
                         '--timeout', '10', env=env2, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout)
        started2 = json.loads(p.stdout)
        self.assertTrue(started2['ready'], started2)
        attB = started2['attempt_id']
        self.assertNotEqual(attB, 'att-A')
        self.assertEqual(self.count_lines(count2), 1)
        self.assertTrue(self.wait_for(lambda: os.path.exists(pidfile2), timeout=15))
        self.read_pid_file(pidfile2)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker2 + '.ready'), timeout=30))
        self.assertEqual(os.listdir(os.path.join(rdir2, 'control', 'requests')), [])
        self.assertEqual(os.listdir(os.path.join(rdir2, 'control', 'acks')), [])
        stB = self.read_status(rid2)
        self.assertEqual(stB['state'], 'running')
        self.assertEqual(stB['attempt_id'], attB)
        stopped2 = self.cli_json('stop', rid2, '--runs-root', self.runs,
                                 '--request-id', 'noid-stop', '--timeout', '15', timeout=60)
        self.assertEqual(stopped2['status'], 'applied', stopped2)
        self.assertTrue(self.wait_for(lambda: os.path.exists(marker2 + '.stopped'), timeout=15))
        self.assertEqual(self.read_status(rid2)['state'], 'stopped')
