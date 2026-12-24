"""Integration regressions for optional independent validation through the CLI."""
import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.session_manager as sm
import trainer.trainer_utils as tu
from tests.fixtures.validation_support import (
    ACCUM, EPOCHS, EVAL, ITERS, TOTAL, cli, cli_json, expected_boundaries,
    load_payload, log_text, metric_rows, nested_diff, output_paths, pretrain_start_args,
    read_lines, read_status, sft_start_args, sha256, tail_log, terminate_tree,
    training_sig, val_log_events, wait_ack_settled, wait_for, wait_lock_free,
    wait_metric_batch, write_pretrain_train, write_pretrain_val, write_sft_train,
    write_sft_val,
)


class P4ValidationIntegrationTests(unittest.TestCase):
    tmp = None
    runs = None
    children = []
    pre_train = None
    pre_val = None
    sft_train = None
    sft_val = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='p4_validation_', dir=ROOT)
        cls.runs = os.path.join(cls.tmp, 'runs')
        cls.children = []
        try:
            cls.pre_train = os.path.join(cls.tmp, 'pretrain_train.jsonl')
            cls.pre_val = os.path.join(cls.tmp, 'pretrain_val.jsonl')
            cls.sft_train = os.path.join(cls.tmp, 'sft_train.jsonl')
            cls.sft_val = os.path.join(cls.tmp, 'sft_val.jsonl')
            write_pretrain_train(cls.pre_train, 16)
            write_pretrain_val(cls.pre_val, 3)
            write_sft_train(cls.sft_train, 16)
            write_sft_val(cls.sft_val, 3)
            p = cli_json(cls.tmp, *pretrain_start_args(
                cls.runs, 'pre-base', cls.pre_train, epochs=1), timeout=120)
            assert p.get('ready') is True, p
            if p.get('pid'):
                cls.children.append(p['pid'])
            ok = wait_for(lambda: read_status(cls.runs, 'pre-base').get('state') == 'completed',
                          timeout=120)
            rdir = os.path.join(cls.runs, 'pre-base')
            assert ok, 'pre-base incomplete\n%s\n%s' % (read_status(cls.runs, 'pre-base'), tail_log(rdir))
            assert wait_lock_free(rdir, timeout=15), 'pre-base lock stuck'
            run = sm.read_json(os.path.join(rdir, 'run.json'))
            weight, _resume = output_paths(rdir, run)
            good, reason, _rec = tu.verify_final_output(
                weight, expected_stage='pretrain', expected_session_id='pre-base')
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

    def start(self, args, timeout=120):
        p = cli_json(self.tmp, *args, timeout=timeout)
        self.assertTrue(p.get('ready'), p)
        pid = p.get('pid')
        if pid:
            self.local_children.append(pid)
            P4ValidationIntegrationTests.children.append(pid)
        return p

    def rdir(self, run_id):
        return os.path.join(self.runs, run_id)

    def status(self, run_id):
        return read_status(self.runs, run_id)

    def run_meta_json(self, run_id):
        return sm.read_json(os.path.join(self.rdir(run_id), 'run.json'))

    def committed(self, run_id):
        return load_payload(self.rdir(run_id), self.run_meta_json(run_id))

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
        self.assertFalse(tu.verify_final_output(weight)[0])

    def compare_training_state(self, base_id, var_id):
        base = self.committed(base_id)
        var = self.committed(var_id)
        bp, vp = base['payload'], var['payload']
        for key in ('epoch', 'step', 'world_size', 'format', 'session_counters'):
            self.assertEqual(bp.get(key), vp.get(key), key)
        for key in ('model', 'optimizer', 'scaler', 'param_trace', 'rng_state'):
            diff = nested_diff(bp.get(key), vp.get(key), key)
            self.assertIsNone(diff, diff)
        bm = {k: v for k, v in (bp.get('run_meta') or {}).items()
              if k not in ('session_id', 'validation_data_sha256', 'validation_data_lines',
                           'eval_interval')}
        vm = {k: v for k, v in (vp.get('run_meta') or {}).items()
              if k not in ('session_id', 'validation_data_sha256', 'validation_data_lines',
                           'eval_interval')}
        self.assertIsNone(nested_diff(bm, vm, 'run_meta'))
        b_lines = training_sig(read_lines(self.rdir(base_id)))
        v_lines = training_sig(read_lines(self.rdir(var_id)))
        self.assertEqual(len(b_lines), TOTAL)
        self.assertEqual(b_lines, v_lines)
        self.assertEqual(base['payload']['session_counters'],
                         {'optimizer_attempts': TOTAL // ACCUM,
                          'successful_updates': TOTAL // ACCUM})

    def assert_logged_validation_positions(self, run_id, expected):
        self.wait_completed(run_id)
        st = self.status(run_id)
        events = val_log_events(read_lines(self.rdir(run_id)))
        self.assertEqual([(e['epoch'], e['batch']) for e in events], expected)
        for ev in events:
            self.assertGreater(ev['valid_targets'], 0)
            self.assertTrue(math.isfinite(ev['loss']) and ev['loss'] > 0)
        rows = metric_rows(self.rdir(run_id))
        val_rows = [r for r in rows if r.get('event') == 'validation']
        self.assertEqual([(r['epoch'], r['batch']) for r in val_rows], expected)
        for row in val_rows:
            self.assertEqual(row['validation_status'], 'ok')
            self.assertTrue(math.isfinite(row['validation_loss'])
                            and row['validation_loss'] > 0)
        non_val = [r for r in rows if r.get('event') != 'validation']
        self.assertTrue(non_val)
        self.assertTrue(all('validation_loss' not in r for r in non_val))
        self.assertAlmostEqual(st['validation_loss'], events[-1]['loss'], places=5)
        self.assertTrue(st['published_completion'])
        return st

    def test_validation_interval_waits_for_first_safe_boundary_both_trainers(self):
        pre_data = os.path.join(self.tmp, 'pretrain40.jsonl')
        write_pretrain_train(pre_data, 40)
        self.start(pretrain_start_args(self.runs, 'pre-int3', pre_data,
                                       val=self.pre_val, eval_interval=3, epochs=1,
                                       accumulation=4))
        self.assert_logged_validation_positions('pre-int3', [(1, 4), (1, 8), (1, 10)])
        sft_data = os.path.join(self.tmp, 'sft40.jsonl')
        write_sft_train(sft_data, 40)
        self.start(sft_start_args(self.runs, 'sft-int3', sft_data, 'pre-base',
                                  val=self.sft_val, eval_interval=3, epochs=1,
                                  accumulation=4))
        self.assert_logged_validation_positions('sft-int3', [(1, 4), (1, 8), (1, 10)])

    def test_validation_interval_zero_is_final_only_both_trainers(self):
        pre_data = os.path.join(self.tmp, 'pretrain16.jsonl')
        write_pretrain_train(pre_data, 16)
        self.start(pretrain_start_args(self.runs, 'pre-int0', pre_data,
                                       val=self.pre_val, eval_interval=0, epochs=1,
                                       accumulation=2))
        self.assert_logged_validation_positions('pre-int0', [(1, 4)])
        sft_data = os.path.join(self.tmp, 'sft16.jsonl')
        write_sft_train(sft_data, 16)
        self.start(sft_start_args(self.runs, 'sft-int0', sft_data, 'pre-base',
                                  val=self.sft_val, eval_interval=0, epochs=1,
                                  accumulation=2))
        self.assert_logged_validation_positions('sft-int0', [(1, 4)])

    def test_pretrain_validation_equivalence_boundaries_and_unavailable(self):
        self.start(pretrain_start_args(self.runs, 'pre-noval', self.pre_train))
        self.wait_completed('pre-noval')
        valrun = self.start(pretrain_start_args(self.runs, 'pre-val', self.pre_train,
                                                val=self.pre_val, eval_interval=EVAL))
        self.assertTrue(valrun.get('ready'), valrun)
        self.wait_completed('pre-val')

        self.compare_training_state('pre-noval', 'pre-val')
        nv_st = self.status('pre-noval')
        v_st = self.status('pre-val')
        for key in ('epoch', 'batch', 'epochs', 'total_batches', 'global_completed_batches',
                    'durable_completed_batches', 'processed_batches_total',
                    'optimizer_attempts', 'successful_updates', 'remaining_batches',
                    'published_completion'):
            self.assertEqual(nv_st.get(key), v_st.get(key), key)
        self.assertEqual((v_st['epoch'], v_st['batch'],
                          v_st['global_completed_batches']), (EPOCHS, ITERS, TOTAL))
        self.assertTrue(v_st['published_completion'])
        self.assertEqual(v_st['processed_batches_total'], TOTAL)

        # No validation file: explicitly unavailable and never a fabricated curve.
        self.assertEqual(nv_st['validation_status'], 'unavailable (no validation file)')
        self.assertIsNone(nv_st['validation_loss'])
        nv_lines = read_lines(self.rdir('pre-noval'))
        self.assertIn('[VAL] unavailable (no validation file)', log_text(self.rdir('pre-noval')))
        self.assertEqual(val_log_events(nv_lines), [])
        nv_rows = metric_rows(self.rdir('pre-noval'))
        self.assertTrue(nv_rows)
        self.assertTrue(all('validation_loss' not in r for r in nv_rows))
        self.assertTrue(all(r.get('event') != 'validation' for r in nv_rows))
        nv_run = self.run_meta_json('pre-noval')
        self.assertFalse(nv_run['plan']['validation_enabled'])
        self.assertEqual(nv_run['plan']['eval_interval'], 0)
        self.assertIsNone(nv_run['identities']['validation'])
        nv_meta = self.committed('pre-noval')['payload']['run_meta']
        self.assertNotIn('validation_data_sha256', nv_meta)
        self.assertNotIn('eval_interval', nv_meta)

        # Independent validation: identity, settings, safe-boundary evaluations and final boundary.
        val_run = self.run_meta_json('pre-val')
        self.assertTrue(val_run['plan']['validation_enabled'])
        self.assertEqual(val_run['plan']['eval_interval'], EVAL)
        self.assertEqual(val_run['trainer_options']['eval_interval'], EVAL)
        self.assertEqual(val_run['trainer_options']['val_data_path'], os.path.abspath(self.pre_val))
        vid = val_run['identities']['validation']
        self.assertEqual(vid['path'], os.path.abspath(self.pre_val))
        self.assertEqual(vid['sha256'], sha256(self.pre_val))
        self.assertEqual(vid['bytes'], os.path.getsize(self.pre_val))
        self.assertEqual(vid['rows'], 3)
        self.assertIn('paraphrases', vid['overlap_check'])
        self.assertEqual(v_st['validation_status'], 'ok')
        self.assertIsInstance(v_st['validation_loss'], float)
        self.assertTrue(math.isfinite(v_st['validation_loss']) and v_st['validation_loss'] > 0)
        v_lines = read_lines(self.rdir('pre-val'))
        self.assertIn('[VAL] independent validation enabled', log_text(self.rdir('pre-val')))
        events = val_log_events(v_lines)
        pairs = expected_boundaries()
        self.assertEqual([(e['epoch'], e['batch']) for e in events], pairs)
        self.assertEqual(len(pairs), TOTAL // EVAL)
        self.assertEqual((events[-1]['epoch'], events[-1]['epochs'],
                          events[-1]['batch'], events[-1]['iters']), (EPOCHS, EPOCHS, ITERS, ITERS))
        for ev in events:
            self.assertGreater(ev['valid_targets'], 0)
            self.assertTrue(math.isfinite(ev['loss']) and ev['loss'] > 0)
        self.assertAlmostEqual(v_st['validation_loss'], events[-1]['loss'], places=5)
        rows = metric_rows(self.rdir('pre-val'))
        val_rows = [r for r in rows if r.get('event') == 'validation']
        self.assertEqual([(r['epoch'], r['batch']) for r in val_rows], pairs)
        for r in val_rows:
            self.assertAlmostEqual(r['validation_loss'], r['validation_loss'])
            self.assertEqual(r['validation_status'], 'ok')
        non_val = [r for r in rows if r.get('event') != 'validation']
        self.assertTrue(non_val)
        self.assertTrue(all('validation_loss' not in r for r in non_val))
        self.assertEqual(sum(1 for r in rows if r.get('event') == 'completed'), 1)

        # Validation identity/settings travel with the final verified record.
        meta = self.committed('pre-val')['payload']['run_meta']
        self.assertEqual(meta['validation_data_sha256'], sha256(self.pre_val))
        self.assertEqual(meta['validation_data_lines'], 3)
        self.assertEqual(meta['eval_interval'], EVAL)
        weight, _resume = output_paths(self.rdir('pre-val'), val_run)
        ok, reason, rec = tu.verify_final_output(
            weight, expected_stage='pretrain', expected_session_id='pre-val')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['run_meta']['validation_data_sha256'], sha256(self.pre_val))
        self.assertEqual(rec['run_meta']['eval_interval'], EVAL)

    def test_sft_validation_equivalence_restart_consistency_and_final_record(self):
        self.start(sft_start_args(self.runs, 'sft-noval', self.sft_train, 'pre-base'))
        self.wait_completed('sft-noval')
        with open(self.sft_val, 'rb') as fh:
            original_val = fh.read()
        run_id = 'sft-val'
        try:
            started = self.start(sft_start_args(self.runs, run_id, self.sft_train, 'pre-base',
                                                val=self.sft_val, eval_interval=EVAL))
            attempt1, pid1 = started['attempt_id'], started['pid']
            rdir = self.rdir(run_id)
            run_json_sha = sha256(os.path.join(rdir, 'run.json'))
            row1 = wait_metric_batch(rdir, attempt1, 1, 1, timeout=60)
            self.assertTrue(row1, 'batch 1 metric missing\n' + tail_log(rdir))
            sm.create_request(rdir, run_id, 'pause', attempt1, request_id='val-pause')
            ack = wait_ack_settled(rdir, 'val-pause', timeout=60)
            self.assertEqual(ack['status'], 'applied', ack)
            pause_epoch = int(ack['epoch'])
            pause_batch = int(ack['batch'])
            self.assertEqual(pause_batch % ACCUM, 0)
            global_pause = pause_epoch * ITERS + pause_batch
            self.assertLess(global_pause, TOTAL)
            self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'paused',
                                     timeout=15), self.status(run_id))
            paused_st = self.status(run_id)
            self.assertEqual(paused_st['attempt_id'], attempt1)
            self.assertEqual(paused_st['pid'], pid1)
            self.assertTrue(paused_st['last_verified_save']['gid'])
            gid_paused = paused_st['last_verified_save']['gid']
            self.assertEqual(self.committed(run_id)['ref']['gid'], gid_paused)
            self.assertEqual(paused_st['last_verified_save']['epoch'], pause_epoch)
            self.assertEqual(paused_st['last_verified_save']['batch'], pause_batch)
            self.assertFalse(paused_st['published_completion'])
            self.assert_no_completion(run_id)
            pairs = expected_boundaries()
            completed_evals = pairs[:global_pause // EVAL]
            self.assertTrue(completed_evals)
            rows = metric_rows(rdir)
            val_rows = [r for r in rows if r.get('event') == 'validation']
            self.assertEqual([(r['epoch'], r['batch']) for r in val_rows], completed_evals)
            self.assertEqual([(e['epoch'], e['batch']) for e in val_log_events(read_lines(rdir))],
                             completed_evals)
            self.assertTrue(paused_st['validation_loss'] > 0)

            # Stop while paused; stopping holds at the last verified boundary and never
            # publishes a completion record.
            stopped = cli_json(self.tmp, 'stop', run_id, '--runs-root', self.runs,
                               '--request-id', 'val-stop', '--timeout', '45', timeout=90)
            self.assertEqual(stopped['status'], 'applied', stopped)
            self.assertEqual(stopped.get('while'), 'paused')
            self.assertTrue(wait_for(lambda: self.status(run_id).get('state') == 'stopped',
                                     timeout=30))
            self.assertTrue(wait_lock_free(rdir, timeout=15))
            self.assert_no_completion(run_id)
            stopped_st = self.status(run_id)
            self.assertEqual(stopped_st['attempt_id'], attempt1)
            self.assertEqual(stopped_st['last_verified_save']['gid'], gid_paused)
            self.assertEqual(self.committed(run_id)['ref']['gid'], gid_paused)

            # Changing validation data across restart is refused before any update or write.
            with open(self.sft_val, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({
                    'instruction': 'Appended validation probe after stop.',
                    'response': 'Appended validation answer after stop.'}) + '\n')
            refused = cli(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                          '--timeout', '60', timeout=120)
            self.assertNotEqual(refused.returncode, 0, refused.stdout)
            self.assertIn('validation data changed', refused.stdout)
            after_refuse = self.status(run_id)
            self.assertEqual(after_refuse['state'], 'stopped')
            self.assertEqual(after_refuse['attempt_id'], attempt1)
            self.assertEqual(after_refuse['last_verified_save']['gid'], gid_paused)
            self.assertTrue(wait_lock_free(rdir, timeout=15))
            self.assertEqual(self.committed(run_id)['ref']['gid'], gid_paused)
            self.assertEqual([(r['epoch'], r['batch']) for r in metric_rows(rdir)
                              if r.get('event') == 'validation'], completed_evals)
            self.assertEqual(metric_rows(rdir), rows)
            self.assert_no_completion(run_id)

            # Restoring the exact validation file lets a fresh process resume to completion.
            with open(self.sft_val, 'wb') as fh:
                fh.write(original_val)
            resumed = cli_json(self.tmp, 'resume', run_id, '--runs-root', self.runs,
                               '--timeout', '150', timeout=180)
            self.assertTrue(resumed.get('ready'), resumed)
            self.assertTrue(resumed.get('resumed'))
            attempt2, pid2 = resumed['attempt_id'], resumed['pid']
            self.assertNotEqual(attempt2, attempt1)
            self.local_children.append(pid2)
            P4ValidationIntegrationTests.children.append(pid2)
            self.wait_completed(run_id)
            st = self.status(run_id)
            self.assertEqual(st['state'], 'completed')
            self.assertEqual(st['attempt_id'], attempt2)
            self.assertEqual(st.get('previous_attempt_id'), attempt1)
            self.assertEqual((st['epoch'], st['batch'],
                              st['global_completed_batches']), (EPOCHS, ITERS, TOTAL))
            self.assertEqual((st['optimizer_attempts'], st['successful_updates']),
                             (TOTAL // ACCUM, TOTAL // ACCUM))
            self.assertTrue(st['published_completion'])
            self.assertEqual(st['validation_status'], 'ok')
            self.assertTrue(math.isfinite(st['validation_loss']) and st['validation_loss'] > 0)
            self.assertEqual(sha256(os.path.join(rdir, 'run.json')), run_json_sha)

            self.compare_training_state('sft-noval', run_id)
            run_json = self.run_meta_json(run_id)
            vid = run_json['identities']['validation']
            self.assertEqual(vid['sha256'], sha256(self.sft_val))
            self.assertEqual(vid['bytes'], os.path.getsize(self.sft_val))
            self.assertEqual(vid['rows'], 3)
            self.assertEqual(run_json['plan']['eval_interval'], EVAL)
            self.assertEqual(run_json['trainer_options']['eval_interval'], EVAL)
            events = val_log_events(read_lines(rdir))
            self.assertEqual([(e['epoch'], e['batch']) for e in events], pairs)
            rows_final = metric_rows(rdir)
            val_rows_final = [r for r in rows_final if r.get('event') == 'validation']
            self.assertEqual([(r['epoch'], r['batch']) for r in val_rows_final], pairs)
            self.assertAlmostEqual(st['validation_loss'], events[-1]['loss'], places=5)
            non_val = [r for r in rows_final if r.get('event') != 'validation']
            self.assertTrue(all('validation_loss' not in r for r in non_val))
            self.assertEqual(sum(1 for r in rows_final if r.get('event') == 'completed'), 1)

            meta = self.committed(run_id)['payload']['run_meta']
            self.assertEqual(meta['validation_data_sha256'], sha256(self.sft_val))
            self.assertEqual(meta['validation_data_lines'], 3)
            self.assertEqual(meta['eval_interval'], EVAL)
            weight, _resume = output_paths(rdir, run_json)
            ok, reason, rec = tu.verify_final_output(
                weight, expected_stage='full_sft', expected_session_id=run_id)
            self.assertTrue(ok, reason)
            self.assertEqual(rec['run_meta']['validation_data_sha256'], sha256(self.sft_val))
            self.assertEqual(rec['run_meta']['validation_data_lines'], 3)
            self.assertEqual(rec['run_meta']['eval_interval'], EVAL)
        finally:
            with open(self.sft_val, 'wb') as fh:
                fh.write(original_val)

if __name__ == '__main__':
    unittest.main(verbosity=2)
