"""Shared class lifecycle, CLI and comparison helpers for managed resume tests."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json
import os
import shutil
import subprocess
import tempfile
import time

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.resume_artifact_support import (
    epoch_sig, load_payload, output_paths, parse_segments, state_diff,
)
from tests.fixtures.resume_session_data import (
    pretrain_start_args, sft_start_args, write_pretrain_data, write_sft_data,
)
from tests.fixtures.resume_session_support import (
    CLI, PY, ROOT, cli, cli_json, log_text, make_env, metric_rows, read_lines,
    read_status, sha256, tail_log, terminate_tree, wait_ack_settled, wait_for,
    wait_lock_free, wait_metric_batch,
)
from tests.fixtures.resume_worker_coordination import _RENDEZVOUS_PATH, rendezvous


class _ManagedResumeBase(object):
    tmp = None
    runs = None
    children = []
    pre_data = None
    sft_data = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='p4_resume_', dir=ROOT)
        cls.runs = os.path.join(cls.tmp, 'runs')
        cls.children = []
        try:
            cls.pre_data = os.path.join(cls.tmp, 'pretrain_64.jsonl')
            cls.sft_data = os.path.join(cls.tmp, 'sft_64.jsonl')
            write_pretrain_data(cls.pre_data, 64)
            write_sft_data(cls.sft_data, 64)
            for run_id, args, stage in (
                    ('pre-base', pretrain_start_args(cls.runs, 'pre-base', cls.pre_data), 'pretrain'),
                    ('sft-base', sft_start_args(cls.runs, 'sft-base', cls.sft_data, 'pre-base'), 'full_sft')):
                p = cli_json(cls.tmp, *args, timeout=180)
                assert p.get('ready') is True, p
                if p.get('pid'):
                    cls.children.append(p['pid'])
                ok = wait_for(lambda rid=run_id: read_status(cls.runs, rid).get('state') == 'completed',
                              timeout=150)
                rdir = os.path.join(cls.runs, run_id)
                assert ok, 'baseline %s incomplete\n%s\n%s' % (
                    run_id, read_status(cls.runs, run_id), tail_log(rdir))
                assert wait_lock_free(rdir, timeout=15), 'baseline %s lock stuck' % run_id
                status = read_status(cls.runs, run_id)
                assert status.get('published_completion') is True, status
                run = sm.read_json(os.path.join(rdir, 'run.json'))
                weight, resume = output_paths(rdir, run)
                good, reason, _rec = tu.verify_final_output(
                    weight, expected_stage=stage, expected_session_id=run_id)
                assert good, reason
        except Exception:
            for pid in cls.children:
                terminate_tree(pid)
            for _ in range(5):
                shutil.rmtree(cls.tmp, ignore_errors=True)
                if not os.path.exists(cls.tmp):
                    break
                time.sleep(0.2)
            raise

    @classmethod
    def tearDownClass(cls):
        for pid in list(cls.children):
            terminate_tree(pid)
        time.sleep(0.2)
        for _ in range(10):
            shutil.rmtree(cls.tmp, ignore_errors=True)
            if not os.path.exists(cls.tmp):
                break
            time.sleep(0.3)

    def setUp(self):
        self.local_children = []

    def tearDown(self):
        for pid in list(self.local_children):
            terminate_tree(pid)
        if self.local_children:
            time.sleep(0.15)

    def start(self, args, timeout=180, env_extra=None):
        p = cli_json(self.tmp, *args, timeout=timeout, env_extra=env_extra)
        self.assertTrue(p.get('ready'), p)
        pid = p.get('pid')
        if pid:
            self.local_children.append(pid)
            self.__class__.children.append(pid)
        return p

    def prepare_rv(self, run_id, holds):
        root = os.path.join(self.tmp, 'rv', run_id)
        env = rendezvous.prepare_rendezvous(
            root, holds=holds, repo_root=ROOT, helper_path=_RENDEZVOUS_PATH)
        return root, env

    def wait_hold(self, rv_root, name, run_id, attempt_id, epoch, batch, rdir, timeout=60):
        try:
            event = rendezvous.wait_ready(
                rv_root, name, run_id=run_id, attempt_id=attempt_id,
                epoch=epoch, batch=batch, timeout=timeout)
        except Exception as exc:
            self.fail('%s\nstatus=%s\n%s' % (
                exc, self.status(run_id), tail_log(rdir)))
        self.assertEqual(event.get('name'), name)
        self.assertEqual(event.get('run_id'), run_id)
        self.assertEqual(event.get('attempt_id'), attempt_id)
        self.assertEqual((event.get('epoch'), event.get('batch')), (epoch, batch))
        return event

    def wait_release_passed(self, rv_root, name, event, rdir, timeout=60):
        try:
            passed = rendezvous.wait_passed(rv_root, name, event, timeout=timeout)
        except Exception as exc:
            self.fail('%s\n%s' % (exc, tail_log(rdir)))
        self.assertEqual(passed.get('name'), name)
        self.assertEqual(passed.get('run_id'), event.get('run_id'))
        self.assertEqual(passed.get('attempt_id'), event.get('attempt_id'))
        self.assertEqual((passed.get('epoch'), passed.get('batch')),
                         (event.get('epoch'), event.get('batch')))
        return passed

    def rdir(self, run_id):
        return os.path.join(self.runs, run_id)

    def status(self, run_id):
        return read_status(self.runs, run_id)

    def run_meta_json(self, run_id):
        return sm.read_json(os.path.join(self.rdir(run_id), 'run.json'))

    def committed(self, run_id):
        rdir = self.rdir(run_id)
        return load_payload(rdir, self.run_meta_json(run_id))

    def wait_completed(self, run_id, timeout=150):
        rdir = self.rdir(run_id)
        self.assertTrue(wait_for(
            lambda: self.status(run_id).get('state') == 'completed', timeout=timeout),
            'not completed: %s\n%s' % (self.status(run_id), tail_log(rdir)))
        self.assertTrue(wait_lock_free(rdir, timeout=15),
                        'writer lock still held\n' + tail_log(rdir))

    def assert_no_completion(self, run_id):
        rdir = self.rdir(run_id)
        weight, _resume = output_paths(rdir, self.run_meta_json(run_id))
        self.assertFalse(self.status(run_id).get('published_completion'))
        self.assertEqual(tu.inspect_completion_record(weight).state, 'absent')
        ok, _reason, _rec = tu.verify_final_output(weight)
        self.assertFalse(ok, 'early completion record validated')
        self.assertNotIn('[FINAL] completion record published', log_text(rdir))

    def assert_state_equal(self, a, b, label):
        diff = state_diff(a, b, label)
        self.assertIsNone(diff, diff)

    def compare_final(self, base_id, var_id):
        base = self.committed(base_id)
        var = self.committed(var_id)
        bp, vp = base['payload'], var['payload']
        for key in ('epoch', 'step', 'world_size', 'format', 'session_counters'):
            self.assertEqual(bp.get(key), vp.get(key), key)
        self.assertEqual(bp['session_counters'],
                         {'optimizer_attempts': 4, 'successful_updates': 4})
        self.assert_state_equal(bp['model'], vp['model'], 'model')
        self.assert_state_equal(bp['optimizer'], vp['optimizer'], 'optimizer')
        self.assert_state_equal(bp['scaler'], vp['scaler'], 'scaler')
        self.assert_state_equal(bp['param_trace'], vp['param_trace'], 'param_trace')
        self.assert_state_equal(bp['rng_state'], vp['rng_state'], 'rng_state')
        bm = {k: v for k, v in (bp.get('run_meta') or {}).items() if k != 'session_id'}
        vm = {k: v for k, v in (vp.get('run_meta') or {}).items() if k != 'session_id'}
        self.assert_state_equal(bm, vm, 'run_meta')
        return var

    def epoch_lines_by_attempt(self, run_id):
        rdir = self.rdir(run_id)
        segs = parse_segments(rdir)
        by_attempt = {}
        for seg in segs:
            self.assertNotIn(seg['attempt'], by_attempt, 'duplicate attempt segment')
            by_attempt[seg['attempt']] = seg
        return by_attempt

    def monitor_disconnect(self, run_id, children):
        watch = subprocess.Popen(
            [PY, '-B', CLI, 'watch', run_id, '--runs-root', self.runs, '--interval', '0.05', '--json'],
            cwd=ROOT, env=make_env(self.tmp), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace')
        children.append(watch.pid)
        try:
            line = watch.stdout.readline()
            self.assertTrue(line.strip().startswith('{'), line[:200])
            parsed = json.loads(line)
            self.assertEqual(parsed['run_id'], run_id)
        finally:
            terminate_tree(watch.pid)
            watch.wait(timeout=15)
            try:
                watch.stdout.close()
            except Exception:
                pass
        return parsed
