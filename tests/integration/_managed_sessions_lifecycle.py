"""Managed training process lifecycle and staged handoff tests."""
import glob
import json
import os
import subprocess
import sys
import time

from tests.integration._managed_sessions_base import (
    CLI, POPEN_FAIL_WRAPPER, PY, RESTART_WORKER, ROOT, SPAWN_WRAPPER, TOK_JSON,
    TOK_PATH, WORKER_WRAPPER, sha256, sm, tu, write_pretrain_data,
    write_sft_data, write_val_data,
)


class _LifecycleMixin:
    def test_managed_pretrain_control_lifecycle(self):
        data = os.path.join(self.tmp, 'train.jsonl')
        val = os.path.join(self.tmp, 'val.jsonl')
        write_pretrain_data(data, 24)
        write_val_data(val, 4)
        start_args = [
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'pre-ctl',
            '--data-path', data, '--val-data-path', val, '--eval-interval', '0',
            '--epochs', '10000', '--batch-size', '2', '--hidden-size', '64',
            '--num-hidden-layers', '2', '--max-seq-len', '64',
            '--accumulation-steps', '2', '--save-interval', '4', '--log-interval', '2',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
            '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH]
        started = self.cli_json(*start_args, timeout=120)
        self.assertTrue(started['ready'], started)
        self.assertEqual(started['run_id'], 'pre-ctl')
        self.assertEqual(started['state'], 'running')
        attempt = started['attempt_id']
        pid = started['pid']
        self.children.append(pid)
        rdir = os.path.join(self.runs, 'pre-ctl')
        run_json_path = os.path.join(rdir, 'run.json')
        run_json_sha = sha256(run_json_path)
        run = sm.read_json(run_json_path)
        self.assertEqual(run['schema'], sm.RUN_SCHEMA)
        self.assertEqual(run['run_id'], 'pre-ctl')
        self.assertEqual(run['session_id'], 'pre-ctl')
        self.assertEqual(run['stage'], 'pretrain')
        self.assertEqual(run['seed'], 7)
        self.assertEqual(run['plan']['epochs'], 10000)
        self.assertEqual(run['plan']['iters_per_epoch'], 12)
        self.assertEqual(run['plan']['total_batches'], 120000)
        self.assertEqual(run['plan']['batch_size'], 2)
        self.assertEqual(run['plan']['accumulation_steps'], 2)
        self.assertEqual(run['plan']['save_interval'], 4)
        self.assertEqual(run['plan']['eval_interval'], 0)
        self.assertTrue(run['plan']['validation_enabled'])
        opts = run['trainer_options']
        self.assertEqual(opts['save_weight'], 'pretrain_real')
        self.assertEqual(opts['hidden_size'], 64)
        self.assertEqual(opts['num_hidden_layers'], 2)
        self.assertEqual(opts['data_path'], os.path.abspath(data))
        self.assertEqual(opts['val_data_path'], os.path.abspath(val))
        self.assertEqual(opts['tokenizer_json'], os.path.abspath(TOK_JSON))
        self.assertEqual(opts['tokenizer_path'], os.path.abspath(TOK_PATH))
        self.assertEqual(run['paths']['run_dir'], os.path.abspath(rdir))
        self.assertEqual(run['identities']['data']['sha256'], sha256(data))
        self.assertEqual(run['identities']['data']['rows'], 24)
        self.assertEqual(run['identities']['validation']['sha256'], sha256(val))
        self.assertEqual(run['identities']['validation']['rows'], 4)
        self.assertEqual(run['identities']['tokenizer']['tokenizer_json']['sha256'], sha256(TOK_JSON))
        self.assertIsNone(run['base_selection'])
        self.assertTrue(run.get('code_revision') is None or len(run['code_revision']) == 40)
        # Inputs and managed outputs are stored separately.
        self.assertTrue(run['paths']['inputs']['data_path'].startswith(os.path.abspath(self.tmp)))
        self.assertFalse(run['paths']['inputs']['data_path'].startswith(os.path.abspath(rdir) + os.sep))
        self.assertTrue(run['paths']['outputs']['exports_dir'].startswith(os.path.abspath(rdir) + os.sep))
        self.assertTrue(run['paths']['outputs']['checkpoints_dir'].startswith(os.path.abspath(rdir) + os.sep))
        st = self.cli_json('status', 'pre-ctl', '--runs-root', self.runs, timeout=60)
        self.assertEqual(st['schema'], sm.STATUS_SCHEMA)
        self.assertEqual(st['run_id'], 'pre-ctl')
        self.assertEqual(st['attempt_id'], attempt)
        self.assertIn(st['state'], ('running', 'paused'))
        self.assertEqual(st['total_batches'], 120000)
        self.assertIn('run_json', st)
        listed = self.cli_json('list', '--runs-root', self.runs, timeout=60)
        self.assertEqual([r['run_id'] for r in listed['runs']], ['pre-ctl'])

        # Watch emits a machine-readable status line; terminating watch leaves the trainer live.
        watch = subprocess.Popen([PY, '-B', CLI, 'watch', 'pre-ctl', '--runs-root', self.runs,
                                  '--interval', '0.1', '--json'], cwd=ROOT, env=self.env(),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding='utf-8', errors='replace')
        self.children.append(watch.pid)
        try:
            line = watch.stdout.readline()
            self.assertTrue(line.strip().startswith('{'), line[:200])
            parsed = json.loads(line)
            self.assertEqual(parsed['run_id'], 'pre-ctl')
        finally:
            self.terminate_tree(watch.pid)
            watch.wait(timeout=15)
            watch.stdout.close()
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')),
                         'trainer must keep its writer lock after watch closes\n%s\n%s'
                         % (self.read_status('pre-ctl'), sm.tail_log(rdir)))
        self.assertIn(self.read_status('pre-ctl').get('state'), ('running', 'paused'))

        # Advance to a safe boundary then request an explicit save.
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-ctl').get('batch', 0) >= 2 and
            self.read_status('pre-ctl').get('state') == 'running', timeout=45),
            self.read_status('pre-ctl'))
        # A stale-attempt request is rejected durably and does not pause training.
        sm.create_request(rdir, 'pre-ctl', 'pause', 'att-wrong', request_id='wrong-target')
        self.assertTrue(self.wait_for(lambda: sm.read_ack(rdir, 'wrong-target') is not None, timeout=30))
        self.assertEqual(sm.read_ack(rdir, 'wrong-target')['status'], 'rejected')
        ack = self.cli_json('save', 'pre-ctl', '--runs-root', self.runs,
                            '--request-id', 'req-save-1', '--timeout', '45', timeout=90)
        self.assertEqual(ack['schema'], sm.ACK_SCHEMA)
        self.assertEqual(ack['command'], 'save')
        self.assertEqual(ack['target_attempt'], attempt)
        self.assertEqual(ack['status'], 'applied', ack)
        self.assertIn('epoch', ack['save'])
        self.assertGreaterEqual(ack['save']['batch'], 2)
        save_epoch = ack['save']['epoch']
        save_batch = ack['save']['batch']
        status = self.read_status('pre-ctl')
        self.assertEqual(status['last_verified_save']['epoch'], save_epoch)
        self.assertEqual(status['last_verified_save']['batch'], save_batch)
        self.assertTrue(status['last_verified_save']['gid'])
        weight_path = os.path.join(rdir, 'exports', 'pretrain_real_64.pth')
        resume_path = os.path.join(rdir, 'checkpoints', 'pretrain_real_64_resume.pth')
        w_act, r_act, ref = tu.resolve_committed(weight_path, resume_path)
        self.assertTrue(os.path.isfile(w_act) and os.path.isfile(r_act))
        self.assertEqual(ref['gid'], status['last_verified_save']['gid'])
        self.assertEqual(ref['position']['epoch'], save_epoch)
        self.assertEqual(ref['position']['step'], save_batch)
        with open(os.path.join(rdir, 'metrics.jsonl'), encoding='utf-8') as fh:
            metrics = [json.loads(l) for l in fh if l.strip()]
        self.assertTrue(any(m.get('event') == 'verified_save' and m.get('gid') == ref['gid'] for m in metrics))

        # Duplicate request id returns the same durable acknowledgement without a second file.
        ack2 = self.cli_json('save', 'pre-ctl', '--runs-root', self.runs,
                             '--request-id', 'req-save-1', '--timeout', '5', timeout=60)
        self.assertEqual(ack2['request_id'], 'req-save-1')
        self.assertEqual(ack2['status'], 'applied')
        req_files = [n for n in os.listdir(os.path.join(rdir, 'control', 'requests'))
                     if n.startswith('req-save-1')]
        self.assertEqual(len(req_files), 1)

        # Pause: acknowledged only after a verified save at a safe boundary; process stays live.
        paused = self.cli_json('pause', 'pre-ctl', '--runs-root', self.runs,
                               '--request-id', 'req-pause-1', '--timeout', '45', timeout=90)
        self.assertEqual(paused['status'], 'applied', paused)
        self.assertEqual(paused['command'], 'pause')
        self.assertEqual(paused['target_attempt'], attempt)
        status = self.read_status('pre-ctl')
        self.assertEqual(status['state'], 'paused')
        self.assertEqual(status['attempt_id'], attempt)
        self.assertEqual(status['pid'], pid)
        paused_batch = status['batch']
        paused_global = status['global_completed_batches']
        paused_attempts = status['optimizer_attempts']
        paused_gid = status['last_verified_save']['gid']
        self.assertTrue(paused_gid)
        self.assertEqual(status['last_verified_save']['epoch'], paused['epoch'])
        self.assertEqual(status['last_verified_save']['batch'], paused['batch'])
        self.assertFalse(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-ctl').get('last_status_update') !=
            status['last_status_update'], timeout=5))
        time.sleep(1.0)
        after = self.read_status('pre-ctl')
        self.assertEqual(after['state'], 'paused')
        self.assertEqual(after['batch'], paused_batch)
        self.assertEqual(after['global_completed_batches'], paused_global)
        self.assertEqual(after['optimizer_attempts'], paused_attempts)

        # Save while paused is confirmed by reuse of the verified generation, not new training.
        paused_save = self.cli_json('save', 'pre-ctl', '--runs-root', self.runs,
                                    '--request-id', 'req-save-paused', '--timeout', '30', timeout=60)
        self.assertEqual(paused_save['status'], 'applied', paused_save)
        self.assertEqual(paused_save['save']['batch'], paused_batch)
        self.assertTrue(paused_save['save'].get('reused'))
        self.assertEqual(self.read_status('pre-ctl')['state'], 'paused')

        # Resume in memory while paused: same process/attempt continues past the paused batch.
        resumed = self.cli_json('resume', 'pre-ctl', '--runs-root', self.runs,
                                '--request-id', 'req-resume-1', '--timeout', '45', timeout=90)
        self.assertEqual(resumed['status'], 'applied', resumed)
        self.assertEqual(resumed['command'], 'resume')
        self.assertEqual(resumed['target_attempt'], attempt)
        status = self.read_status('pre-ctl')
        self.assertEqual(status['state'], 'running')
        self.assertEqual(status['attempt_id'], attempt)
        self.assertEqual(status['pid'], pid)
        self.assertNotIn('paused_at', status)
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-ctl').get('global_completed_batches', 0) > paused_global,
            timeout=30), self.read_status('pre-ctl'))
        # Repeating the in-memory resume id while the same attempt runs returns its recorded
        # applied acknowledgement instead of being refused as a second live writer.
        resumed_retry = self.cli_json('resume', 'pre-ctl', '--runs-root', self.runs,
                                      '--request-id', 'req-resume-1', '--timeout', '10', timeout=30)
        self.assertEqual(resumed_retry['status'], 'applied', resumed_retry)
        self.assertEqual(resumed_retry['command'], 'resume')
        self.assertEqual(resumed_retry['target_attempt'], attempt)
        self.assertEqual(self.read_status('pre-ctl')['attempt_id'], attempt)
        self.assertIn(self.read_status('pre-ctl')['state'], ('running', 'paused'))

        # Cooperative stop confirms the last verified save and never publishes completion.
        stopped = self.cli_json('stop', 'pre-ctl', '--runs-root', self.runs,
                                '--request-id', 'req-stop-1', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        self.assertEqual(stopped['command'], 'stop')
        self.assertEqual(stopped['target_attempt'], attempt)
        # Applied stop is returned only after the stopped status is persisted and the old
        # writer has relinquished ownership; no caller-side polling is needed.
        final_status = self.read_status('pre-ctl')
        self.assertEqual(final_status['state'], 'stopped')
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        writer = sm.read_json(os.path.join(rdir, 'writer.json'), {}) or {}
        self.assertTrue(writer.get('released'))
        self.assertFalse(final_status['published_completion'])
        ok, reason, _rec = tu.verify_final_output(weight_path, expected_stage='pretrain',
                                                  expected_session_id='pre-ctl')
        self.assertFalse(ok, 'stopped run must not publish a completion record')
        self.assertEqual(tu.inspect_completion_record(weight_path).state, 'absent')
        w_act, r_act, ref = tu.resolve_committed(weight_path, resume_path)
        self.assertEqual(ref['position']['epoch'], stopped['epoch'])
        self.assertEqual(ref['position']['step'], stopped['batch'])
        self.assertEqual(ref['gid'], final_status['last_verified_save']['gid'])
        # Status, stop acknowledgement, checkpoint identity and optimizer progress agree.
        self.assertEqual(stopped['epoch'], ref['position']['epoch'])
        self.assertEqual(stopped['batch'], ref['position']['step'])
        self.assertEqual(final_status['last_verified_save']['epoch'], ref['position']['epoch'])
        self.assertEqual(final_status['last_verified_save']['batch'], ref['position']['step'])
        last_save = final_status['last_save']
        self.assertEqual(last_save['gid'], paused_gid)
        self.assertEqual(last_save['save']['epoch'], status['last_verified_save']['epoch'])
        self.assertEqual(last_save['save']['batch'], paused_batch)
        self.assertIn('req-save-paused', last_save['request_ids'])
        transition = final_status['last_transition']
        self.assertEqual(transition['command'], 'stop')
        self.assertIn('req-stop-1', transition['request_ids'])
        self.assertEqual(transition['attempt_id'], attempt)
        self.assertEqual(transition['gid'], ref['gid'])
        self.assertEqual(transition['epoch'], ref['position']['epoch'])
        self.assertEqual(transition['batch'], ref['position']['step'])
        self.assertGreater(final_status['optimizer_attempts'], paused_attempts)
        self.assertGreater(final_status['successful_updates'], 0)
        self.assertLessEqual(final_status['successful_updates'],
                             final_status['optimizer_attempts'])
        self.assertTrue(os.path.isfile(w_act) and os.path.isfile(r_act))
        self.assertEqual(sha256(run_json_path), run_json_sha)
        with open(os.path.join(rdir, 'logs', 'trainer.log'), encoding='utf-8', errors='replace') as fh:
            log_text = fh.read()
        self.assertIn('[STOP] cooperative stop confirmed', log_text)
        self.assertNotIn('[FINAL] completion record published', log_text)
        # Terminal state refuses further control commands.
        p = self.cli('pause', 'pre-ctl', '--runs-root', self.runs, '--timeout', '5', timeout=30)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.children.remove(pid)

    def test_cli_immediate_handoff_after_pause_and_stop_success(self):
        data = os.path.join(self.tmp, 'train.jsonl')
        write_pretrain_data(data, 24)
        start_args = [
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'pre-handoff',
            '--data-path', data, '--epochs', '10000', '--batch-size', '2',
            '--hidden-size', '32', '--num-hidden-layers', '2', '--max-seq-len', '32',
            '--accumulation-steps', '2', '--save-interval', '2', '--log-interval', '2',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '7',
            '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH]
        started = self.cli_json(*start_args, timeout=120)
        self.assertTrue(started['ready'], started)
        attempt1, pid1 = started['attempt_id'], started['pid']
        self.children.append(pid1)
        rdir = os.path.join(self.runs, 'pre-handoff')

        # Pause applied is durable before the CLI returns; immediate resume works in memory.
        paused = self.cli_json('pause', 'pre-handoff', '--runs-root', self.runs,
                               '--request-id', 'hand-pause-1', '--timeout', '45', timeout=90)
        self.assertEqual(paused['status'], 'applied', paused)
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'paused')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_transition']['command'], 'pause')
        resumed = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                '--request-id', 'hand-resume-1', '--timeout', '45', timeout=90)
        self.assertEqual(resumed['status'], 'applied', resumed)
        self.assertEqual(resumed['target_attempt'], attempt1)
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'running')
        self.assertEqual(st['attempt_id'], attempt1)
        self.assertEqual(st['last_transition']['command'], 'resume')

        # Stop from running returns only after lock release; immediate explicit resume succeeds.
        stopped = self.cli_json('stop', 'pre-handoff', '--runs-root', self.runs,
                                '--request-id', 'hand-stop-1', '--timeout', '45', timeout=90)
        self.assertEqual(stopped['status'], 'applied', stopped)
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'stopped')
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        restarted = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                  '--request-id', 'hand-resume-2', '--timeout', '60', timeout=120)
        self.assertTrue(restarted['ready'], restarted)
        self.assertTrue(restarted['resumed'])
        attempt2 = restarted['attempt_id']
        self.assertNotEqual(attempt2, attempt1)
        self.children.append(restarted['pid'])
        st = self.read_status('pre-handoff')
        self.assertEqual(st['attempt_id'], attempt2)
        self.assertIn(st['state'], ('running', 'paused'))
        resumed_retry = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                      '--request-id', 'hand-resume-2', '--timeout', '10', timeout=30)
        self.assertEqual(resumed_retry['status'], 'applied', resumed_retry)
        self.assertEqual(resumed_retry['target_attempt'], attempt2)
        self.assertEqual(self.read_status('pre-handoff')['attempt_id'], attempt2)
        self.children.remove(pid1)

        # Stop while paused: immediate explicit resume again succeeds after lock release.
        paused2 = self.cli_json('pause', 'pre-handoff', '--runs-root', self.runs,
                                '--request-id', 'hand-pause-2', '--timeout', '45', timeout=90)
        self.assertEqual(paused2['status'], 'applied', paused2)
        self.assertEqual(paused2['target_attempt'], attempt2)
        stopped2 = self.cli_json('stop', 'pre-handoff', '--runs-root', self.runs,
                                 '--request-id', 'hand-stop-2', '--timeout', '45', timeout=90)
        self.assertEqual(stopped2['status'], 'applied', stopped2)
        self.assertEqual(stopped2.get('while'), 'paused')
        st = self.read_status('pre-handoff')
        self.assertEqual(st['state'], 'stopped')
        self.assertTrue(sm.lock_probe(os.path.join(rdir, 'writer.lock')))
        restarted2 = self.cli_json('resume', 'pre-handoff', '--runs-root', self.runs,
                                   '--request-id', 'hand-resume-3', '--timeout', '60', timeout=120)
        self.assertTrue(restarted2['ready'], restarted2)
        self.assertTrue(restarted2['resumed'])
        attempt3 = restarted2['attempt_id']
        self.assertNotEqual(attempt3, attempt2)
        self.children.append(restarted2['pid'])
        st = self.read_status('pre-handoff')
        self.assertEqual(st['attempt_id'], attempt3)
        self.assertIn(st['state'], ('running', 'paused'))

    def test_managed_sft_handoff_from_certified_pretrain(self):
        pre_data = os.path.join(self.tmp, 'pretrain.jsonl')
        sft_data = os.path.join(self.tmp, 'sft.jsonl')
        write_pretrain_data(pre_data, 4)
        write_sft_data(sft_data)
        # Complete a small certified managed pretraining run.
        started = self.cli_json(
            'start', '--runs-root', self.runs, '--stage', 'pretrain', '--run-id', 'pre-base',
            '--data-path', pre_data, '--epochs', '1', '--batch-size', '2',
            '--hidden-size', '16', '--num-hidden-layers', '2', '--max-seq-len', '16',
            '--accumulation-steps', '2', '--save-interval', '1', '--log-interval', '1',
            '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '11',
            '--tokenizer-json', TOK_JSON, '--tokenizer-path', TOK_PATH, timeout=120)
        self.assertTrue(started['ready'], started)
        self.children.append(started['pid'])
        self.assertTrue(self.wait_for(
            lambda: self.read_status('pre-base').get('state') == 'completed', timeout=120),
            self.read_status('pre-base'))
        base_dir = os.path.join(self.runs, 'pre-base')
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(base_dir, 'writer.lock')), timeout=10))
        self.children.remove(started['pid'])
        base_status = self.read_status('pre-base')
        self.assertTrue(base_status['published_completion'])
        base_weight = os.path.join(base_dir, 'exports', 'pretrain_real_16.pth')
        base_resume = os.path.join(base_dir, 'checkpoints', 'pretrain_real_16_resume.pth')
        rr = tu.inspect_completion_record(base_weight, expected_stage='pretrain')
        self.assertTrue(rr.ok, rr.reason)
        self.assertEqual(rr.record['session_id'], 'pre-base')
        base_sha = sha256(base_weight)
        base_meta = rr.record['run_meta']

        sft_common = ['start', '--runs-root', self.runs, '--stage', 'full_sft',
                      '--data-path', sft_data, '--epochs', '1', '--batch-size', '2',
                      '--accumulation-steps', '2', '--save-interval', '1', '--log-interval', '1',
                      '--device', 'cpu', '--dtype', 'float32', '--num-workers', '0', '--seed', '11',
                      '--max-seq-len', '16']
        # Conflicting explicit shape override with --base-run is rejected before writing.
        p = self.cli(*(sft_common + ['--run-id', 'sft-conflict', '--base-run', 'pre-base',
                                     '--hidden-size', '32']))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn('conflicts with --base-run', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.runs, 'sft-conflict')))

        # SFT start via --base-run only: shape/tokenizer are inferred from the frozen base run.
        sft_started = self.cli_json(*(sft_common + ['--run-id', 'sft-1', '--base-run', 'pre-base']),
                                    timeout=120)
        self.assertTrue(sft_started['ready'], sft_started)
        self.children.append(sft_started['pid'])
        self.assertTrue(self.wait_for(
            lambda: self.read_status('sft-1').get('state') == 'completed', timeout=120),
            self.read_status('sft-1'))
        sft_dir = os.path.join(self.runs, 'sft-1')
        self.assertTrue(self.wait_for(
            lambda: sm.lock_probe(os.path.join(sft_dir, 'writer.lock')), timeout=10))
        self.children.remove(sft_started['pid'])
        run = sm.read_json(os.path.join(sft_dir, 'run.json'))
        sel = run['base_selection']
        self.assertEqual(sel['kind'], 'managed_run')
        self.assertEqual(sel['run_id'], 'pre-base')
        self.assertEqual(sel['stage'], 'pretrain')
        self.assertEqual(sel['weight_sha256'], base_sha)
        self.assertEqual(sel['gid'], rr.record['generation']['gid'])
        self.assertEqual(sel['record_session_id'], 'pre-base')
        self.assertEqual(sel['tokenizer_identity_sha256'], base_meta.get('tokenizer_identity_sha256'))
        self.assertEqual(run['trainer_options']['from_weight'], 'pretrain_real')
        self.assertEqual(run['trainer_options']['base_dir'], os.path.join(base_dir, 'exports'))
        self.assertEqual(run['trainer_options']['hidden_size'], 16)
        self.assertEqual(run['trainer_options']['num_hidden_layers'], 2)
        self.assertEqual(run['paths']['inputs']['base_weight'], base_weight)
        self.assertNotEqual(run['paths']['outputs']['exports_dir'], os.path.dirname(base_weight))
        self.assertIn('sft-1', run['paths']['outputs']['exports_dir'])
        sft_weight = os.path.join(sft_dir, 'exports', 'full_sft_16.pth')
        sft_resume = os.path.join(sft_dir, 'checkpoints', 'full_sft_16_resume.pth')
        ok, reason, rec = tu.verify_final_output(sft_weight, expected_stage='full_sft',
                                                 expected_session_id='sft-1')
        self.assertTrue(ok, reason)
        self.assertEqual(rec['run_meta'].get('base_weight_sha256'), base_sha)
        self.assertEqual(rec['run_meta'].get('from_weight'), 'pretrain_real')
        self.assertEqual(rec['run_meta'].get('session_id'), 'sft-1')
        self.assertEqual(self.read_status('sft-1')['state'], 'completed')
        self.assertTrue(self.read_status('sft-1')['published_completion'])
        # Base run artifacts were never modified by the handoff.
        self.assertEqual(sha256(base_weight), base_sha)
        self.assertEqual(tu.inspect_completion_record(base_weight, expected_stage='pretrain').state, 'valid')
        self.assertTrue(os.path.isfile(sft_resume))
        with open(os.path.join(sft_dir, 'logs', 'trainer.log'), encoding='utf-8', errors='replace') as fh:
            log_text = fh.read()
        self.assertIn('[BASE] official pretrain base verified via completion record', log_text)
        self.assertIn('[FINAL] completion record published', log_text)
