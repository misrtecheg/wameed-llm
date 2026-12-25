"""Focused unit checks for extracted managed-session collaborators."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wameed.config import paths  # noqa: E402
from wameed.runtime.sessions import (  # noqa: E402
    control, metrics, progress, registry, session, state, worker,
)


class _Clock:
    def __init__(self, mono=0.0, wall=0.0):
        self.mono = mono
        self.wall = wall

    def monotonic(self):
        return self.mono

    def time(self):
        return self.wall


class _SeqClock:
    def __init__(self, values):
        self.values = iter(values)

    def monotonic(self):
        return next(self.values)



def _clean_env():
    env = {}
    for key, value in os.environ.items():
        if key.startswith('WAMEED_') or key in {'PYTHONPATH', 'PYTHONSTARTUP'}:
            continue
        env[key] = value
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    return env


class SessionCollaboratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p561_composition_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_paths_config_leaf_keeps_legacy_root_and_id_rules(self):
        self.assertEqual(paths.REPO_ROOT, ROOT)
        self.assertEqual(paths.SCRIPTS_DIR, os.path.join(ROOT, 'scripts'))
        self.assertEqual(paths.DEFAULT_RUNS_ROOT, os.path.join(ROOT, 'runs'))
        self.assertEqual(paths.canonical_path(None), None)
        script_file = os.path.join(self.tmp, 'trainer.py')
        with open(script_file, 'w', encoding='utf-8') as fh:
            fh.write('x')
        self.assertEqual(paths.canonical_path(script_file), os.path.abspath(script_file))
        relative = os.path.relpath(script_file, ROOT)
        self.assertEqual(paths.canonical_path(relative, must_exist=True),
                         os.path.abspath(script_file))
        missing = os.path.join(self.tmp, 'missing.txt')
        with self.assertRaises(paths.PathError) as ctx:
            paths.canonical_path(missing, must_exist=True)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('path does not exist', ctx.exception.msg)
        self.assertEqual(paths.validate_run_id('run-a.b_c'), 'run-a.b_c')
        for bad in ('../escape', '', 'a/b', None):
            with self.assertRaises(paths.PathError) as ctx:
                paths.validate_run_id(bad)
            self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(paths.validate_request_id('req_1-a'), 'req_1-a')
        with self.assertRaises(paths.PathError) as ctx:
            paths.validate_request_id('bad id')
        self.assertEqual(ctx.exception.code, 2)
        saved = os.environ.pop('WAMEED_RUNS_ROOT', None)
        self.addCleanup(lambda: saved is not None and os.environ.__setitem__('WAMEED_RUNS_ROOT', saved))
        os.environ['WAMEED_RUNS_ROOT'] = os.path.join(self.tmp, 'env-runs')
        self.assertEqual(paths.runs_root_path(), os.path.abspath(os.path.join(self.tmp, 'env-runs')))
        self.assertEqual(paths.runs_root_path(os.path.join(self.tmp, 'custom')),
                         os.path.abspath(os.path.join(self.tmp, 'custom')))
        self.assertEqual(paths.run_path(os.path.join(self.tmp, 'runs'), 'abc'),
                         os.path.abspath(os.path.join(self.tmp, 'runs', 'abc')))

    def test_state_owns_schemas_errors_identity_and_transitions(self):
        self.assertEqual(state.RUN_SCHEMA, 'wameed.run.v1')
        self.assertEqual(state.STATUS_SCHEMA, 'wameed.status.v1')
        self.assertEqual(state.REQUEST_SCHEMA, 'wameed.request.v1')
        self.assertEqual(state.ACK_SCHEMA, 'wameed.ack.v1')
        self.assertEqual(state.METRIC_SCHEMA, 'wameed.metric.v1')
        self.assertEqual(state.UNRESOLVED_EXIT, 13)
        self.assertEqual(state.ADMISSION_EXPIRED_EXIT, 14)
        self.assertEqual(state.CONTROL_HISTORY_RETAIN, 128)
        self.assertEqual(state.MAX_OUTSTANDING_NONSTOP, 64)
        self.assertEqual(state.COMMANDS, ('save', 'pause', 'resume', 'stop'))
        error = state.SessionError('boom')
        self.assertEqual((error.code, error.msg, str(error)), (12, 'boom', 'boom'))
        expired = state.AdmissionExpired(run_id='r', command='save', request_id='q',
                                         target_attempt='att-1')
        self.assertEqual(expired.code, 14)
        self.assertEqual(expired.payload['status'], 'expired_before_admission')
        self.assertFalse(expired.payload['admitted'])
        self.assertFalse(expired.payload['queued'])
        self.assertEqual(expired.payload['attempt_id'], 'att-1')
        self.assertRegex(state.utc_now_iso(), r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z$')
        self.assertRegex(state.new_attempt_id(), r'^att-\d{8}T\d{6}-[0-9a-f]{10}$')
        record = state.transition_record('save', 'att-1', request_ids=('q1',),
                                         epoch=2, batch=8, extra=True)
        self.assertEqual(record['command'], 'save')
        self.assertEqual(record['attempt_id'], 'att-1')
        self.assertEqual(record['request_ids'], ['q1'])
        self.assertEqual((record['epoch'], record['batch'], record['extra']), (2, 8, True))
        self.assertIn('at', record)

    def test_registry_maps_domain_errors_and_keeps_layout_and_persistence(self):
        with self.assertRaises(state.SessionError) as ctx:
            registry.validate_run_id('../escape')
        self.assertNotIsInstance(ctx.exception, paths.PathError)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('invalid run id', ctx.exception.msg)
        with self.assertRaises(state.SessionError) as ctx:
            registry.run_path(self.tmp, 'bad/id')
        self.assertEqual(ctx.exception.code, 2)

        runs_root = os.path.join(self.tmp, 'runs')
        payload = {'stage': 'pretrain', 'trainer_options': {'epochs': 2}}
        run_id, rdir, published = registry.create_run(runs_root, payload, run_id='demo-run')
        self.assertEqual(run_id, 'demo-run')
        self.assertEqual(rdir, os.path.abspath(os.path.join(runs_root, run_id)))
        self.assertEqual(published['schema'], state.RUN_SCHEMA)
        self.assertEqual(published['run_id'], run_id)
        self.assertEqual(published['session_id'], run_id)
        self.assertIn('created_at', published)
        layout = registry.run_layout(rdir)
        for key in ('logs_dir', 'checkpoints_dir', 'exports_dir', 'requests_dir', 'acks_dir'):
            self.assertTrue(os.path.isdir(layout[key]), key)
        self.assertTrue(os.path.isfile(layout['metrics_jsonl']))
        self.assertEqual(registry.load_run(runs_root, run_id)['stage'], 'pretrain')
        with self.assertRaises(state.SessionError) as ctx:
            registry.create_run(runs_root, payload, run_id=run_id)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('run id already exists', ctx.exception.msg)

        written = registry.write_status(runs_root, run_id, {'state': 'running', 'batch': 3})
        self.assertEqual(written['schema'], state.STATUS_SCHEMA)
        self.assertEqual(written['run_id'], run_id)
        self.assertEqual(registry.load_status(runs_root, run_id)['batch'], 3)
        missing_root = os.path.join(self.tmp, 'missing-runs')
        unknown = registry.load_status(missing_root, 'demo-run')
        self.assertEqual(unknown['state'], 'unknown')
        self.assertTrue(registry.lock_probe(layout['writer_lock']))
        rows = registry.list_runs(runs_root)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['run_id'], run_id)
        self.assertEqual(rows[0]['stage'], 'pretrain')
        self.assertEqual(rows[0]['state'], 'running')
        self.assertEqual(rows[0]['batch'], 3)

        _, _, _, spawn_lock = registry.create_initial_run(
            runs_root, payload, run_id='locked-run')
        spawn_lock.release()
        spawn_path = os.path.join(registry.run_path(runs_root, 'locked-run'),
                                  'control', 'spawn.lock')
        self.assertTrue(registry.lock_probe(spawn_path))

        bad_json = os.path.join(self.tmp, 'bad.json')
        with open(bad_json, 'w', encoding='utf-8') as fh:
            fh.write('{broken')
        self.assertEqual(registry.read_json(bad_json, {'d': 1}), {'d': 1})
        self.assertEqual(registry.read_json(os.path.join(self.tmp, 'absent'), None), None)
        good_json = os.path.join(self.tmp, 'good.json')
        registry.atomic_write_json(good_json, {'a': 'مرحبا'})
        with open(good_json, 'r', encoding='utf-8') as fh:
            self.assertEqual(json.load(fh), {'a': 'مرحبا'})

    def test_registry_frozen_plan_and_input_identities(self):
        data = os.path.join(self.tmp, 'data.jsonl')
        with open(data, 'w', encoding='utf-8') as fh:
            fh.write('{"a": 1}\n{"b": 2}\n')
        self.assertEqual(registry.count_data_rows(data), 2)
        data_id = registry.file_identity(data)
        self.assertEqual(data_id['sha256'], registry.sha256_file(data))
        self.assertEqual(registry.file_identity(os.path.join(self.tmp, 'absent')), None)
        tok_dir = os.path.join(self.tmp, 'tok')
        os.makedirs(tok_dir)
        tok_json = os.path.join(tok_dir, 'tokenizer.json')
        with open(tok_json, 'w', encoding='utf-8') as fh:
            fh.write('{"tok": true}')
        tok_dir_id = registry.directory_identity(tok_dir)
        self.assertEqual(registry.directory_identity(os.path.join(self.tmp, 'no-dir')), None)
        run_dir = os.path.join(self.tmp, 'run')
        os.makedirs(run_dir)
        save_dir = os.path.join(run_dir, 'checkpoints')
        run = {
            'stage': 'pretrain',
            'paths': {'run_dir': run_dir},
            'trainer_options': {'epochs': 2, 'use_wandb': False},
            'identities': {'data': data_id, 'tokenizer': {'tokenizer_path': tok_dir_id}},
        }
        args = SimpleNamespace(data_path=data, tokenizer_path=tok_dir, epochs=2,
                               use_wandb=False, save_dir=save_dir, resume_dir=save_dir,
                               tokenizer_json=tok_json)
        self.assertTrue(registry.validate_args_against_run(run, args, 'pretrain'))
        with self.assertRaises(state.SessionError) as ctx:
            registry.validate_args_against_run(run, args, 'sft')
        self.assertEqual(ctx.exception.code, 2)
        args.epochs = 3
        with self.assertRaises(state.SessionError) as ctx:
            registry.validate_args_against_run(run, args, 'pretrain')
        self.assertEqual(ctx.exception.code, 5)
        args.epochs = 2
        with open(data, 'a', encoding='utf-8') as fh:
            fh.write('{"c": 3}\n')
        with self.assertRaises(state.SessionError) as ctx:
            registry.validate_args_against_run(run, args, 'pretrain')
        self.assertEqual(ctx.exception.code, 5)
        self.assertTrue(registry.validate_frozen_identities({
            'identities': {'tokenizer': {'tokenizer_path': tok_dir_id}}}, args))

    def test_progress_positions_time_derived_and_render_helpers(self):
        self.assertEqual(progress.progress_numbers(3, 975, 6, 1250), {
            'epoch': 4, 'epochs': 6, 'batch': 975, 'iters_per_epoch': 1250,
            'total_batches': 7500, 'global_completed_batches': 4725,
            'remaining_batches': 2775, 'overall_percent': 63.0, 'epoch_percent': 78.0})
        self.assertEqual(progress.global_position(1, 4, 10), 14)
        self.assertEqual(progress.active_elapsed(5.0, None, None, 'running', _Clock(99)), 5.0)
        self.assertEqual(progress.active_elapsed(5.0, 10.0, 13.0, 'paused', _Clock(99)), 8.0)
        self.assertEqual(progress.active_elapsed(5.0, 10.0, None, 'running', _Clock(12.5)), 7.5)
        self.assertEqual(progress.freeze_active(5.0, 10.0, None, 'running', _Clock(12.0)),
                         (7.0, 12.0))
        self.assertEqual(progress.freeze_active(5.0, 10.0, 13.0, 'paused', _Clock(99)),
                         (8.0, None))
        self.assertEqual(progress.freeze_pause(1.0, 2.0, _SeqClock([5.0, 5.5])), (4.0, 5.5))
        self.assertEqual(progress.freeze_pause(1.0, None, _SeqClock([7.0])), (1.0, 7.0))
        self.assertEqual(progress.resume_paused_clock(_Clock(9.0)), 9.0)
        self.assertEqual(progress.bar(0.5, width=10), '[#####-----]')

        status = {
            'epoch': 1, 'batch': 4, 'processed_batches_total': 10,
            'last_status_update': 't0', 'last_status_update_unix': 100.0,
        }
        derived = progress.derived_fields(
            status, 'running', 0.0, 10.0, None, 2, 10, 15.0, _Clock(15.0, 130.0))
        self.assertEqual(derived['total_batches'], 20)
        self.assertEqual(derived['global_completed_batches'], 4)
        self.assertEqual(derived['remaining_batches'], 16)
        self.assertEqual(derived['active_elapsed_seconds'], 5.0)
        self.assertEqual(derived['throughput_batches_per_sec'], 2.0)
        self.assertEqual(derived['eta_seconds'], 8.0)
        self.assertEqual(derived['eta_text'], '8s')
        self.assertEqual(derived['last_status_age_seconds'], 30.0)
        self.assertTrue(derived['stale'])
        self.assertNotIn('stale', status)
        paused = progress.derived_fields(
            status, 'paused', 0.0, 10.0, 14.0, 2, 10, 15.0, _Clock(99.0, 110.0))
        self.assertFalse(paused['stale'])

        rendered = progress.render_progress({
            'run_id': 'r', 'stage': 'pretrain', 'state': 'running',
            'epoch': 1, 'epochs': 2, 'batch': 4, 'iters_per_epoch': 10,
            'attempt_id': 'att-1', 'optimizer_attempts': 3, 'successful_updates': 2,
            'validation_status': 'unavailable (no validation file)',
            'last_verified_save': {'epoch': 1, 'batch': 4, 'time': 't'},
            'durable_completed_batches': 4, 'published_completion': False,
            'stale': True, 'eta_text': '8s',
            'pending_request': {'command': 'pause', 'request_id': 'q1'},
            'error': 'boom',
        })
        lines = rendered.splitlines()
        self.assertEqual(len(lines), 9)
        self.assertTrue(lines[1].startswith('overall ['))
        self.assertTrue(lines[2].startswith('epoch   ['))
        self.assertEqual(lines[-2], 'pending request pause (q1)')
        self.assertEqual(lines[-1], 'error boom')

    def test_attempt_metrics_and_progress_counters_are_distinct(self):
        status = {'optimizer_attempts': 99, 'successful_updates': 88,
                  'processed_batches_total': 4725}
        fields = progress.begin_fields(
            2, 10, 1, 5, (1, 4), status,
            counters={'optimizer_attempts': 7, 'successful_updates': 6})
        self.assertEqual(fields['plan_epochs'], 2)
        self.assertEqual(fields['plan_iters'], 10)
        self.assertEqual(fields['durable_position'], (1, 4))
        self.assertEqual(fields['last_save_pos'], (1, 4))
        self.assertEqual(fields['last_save_global'], 14)
        sf = fields['status_fields']
        self.assertEqual((sf['epoch'], sf['batch'], sf['global_completed_batches']), (2, 5, 15))
        self.assertEqual((sf['durable_completed_batches'], sf['remaining_batches']), (14, 5))
        self.assertEqual((sf['optimizer_attempts'], sf['successful_updates']), (7, 6))
        self.assertEqual((sf['processed_batches_total'],
                          sf['processed_batches_this_attempt']), (4725, 0))
        fresh = progress.begin_fields(2, 10, 0, 0, None, {})
        self.assertIsNone(fresh['last_save_pos'])
        self.assertEqual(fresh['durable_position'], (0, 0))
        self.assertEqual(fresh['status_fields']['processed_batches_this_attempt'], 0)

        updated = dict(sf)
        updated.update(progress.apply_batch_fields(
            updated, 1, 6, 2, 10, optimizer_attempt=2, update_applied=False))
        self.assertEqual(updated['optimizer_attempts'], 8)
        self.assertEqual(updated['successful_updates'], 6)
        self.assertEqual(updated['global_completed_batches'], 16)
        self.assertEqual(updated['processed_batches_total'], 4726)
        self.assertEqual(updated['processed_batches_this_attempt'], 1)
        self.assertEqual(updated['remaining_batches'], 4)
        updated.update(progress.apply_batch_fields(
            updated, 1, 7, 2, 10, optimizer_attempt=None, update_applied=True))
        self.assertEqual(updated['optimizer_attempts'], 8)
        self.assertEqual(updated['successful_updates'], 7)
        self.assertEqual(updated['processed_batches_total'], 4727)

        metric_path = os.path.join(self.tmp, 'metrics.jsonl')
        tracker = metrics.AttemptMetrics(metric_path, 'run-1', 'att-1', 'pretrain')
        losses = {'training_loss': 1.5, 'aux_loss': 0.25, 'lr': 0.001}
        row = tracker.append(updated, losses, 1.23456)
        self.assertEqual(row['schema'], state.METRIC_SCHEMA)
        self.assertEqual(row['run_id'], 'run-1')
        self.assertEqual(row['attempt_id'], 'att-1')
        self.assertEqual(row['stage'], 'pretrain')
        self.assertEqual(row['active_elapsed_seconds'], 1.235)
        self.assertEqual(row['global_completed_batches'], 17)
        self.assertEqual(row['durable_completed_batches'], 14)
        self.assertEqual(row['optimizer_attempts'], 8)
        self.assertEqual(row['successful_updates'], 7)
        self.assertEqual(row['training_loss'], 1.5)
        self.assertNotIn('event', row)
        self.assertNotIn('validation_loss', row)
        val_row = tracker.append(
            updated, losses, 2.0,
            extra=tracker.validation_extra(1.25, 'ok'))
        self.assertEqual(val_row['event'], 'validation')
        self.assertEqual(val_row['validation_loss'], 1.25)
        self.assertEqual(val_row['validation_status'], 'ok')
        self.assertEqual(tracker.completed_extra(), {'event': 'completed'})
        self.assertEqual(tracker.verified_save_extra('g1'),
                         {'event': 'verified_save', 'gid': 'g1'})
        with open(metric_path, 'r', encoding='utf-8') as fh:
            rows = [json.loads(line) for line in fh]
        self.assertEqual(rows, [row, val_row])

    def test_control_lock_depth_unwind_and_request_priority(self):
        runs_root = os.path.join(self.tmp, 'runs-priority')
        rid, rdir, _published = registry.create_run(
            runs_root, {'stage': 'pretrain'}, run_id='priority-run')
        self.assertEqual(rid, 'priority-run')
        abs_dir = os.path.abspath(rdir)
        with control.ControlLock(rdir):
            self.assertEqual(control.CONTROL_LOCAL.depths[abs_dir], 1)
            with control.ControlLock(rdir):
                self.assertEqual(control.CONTROL_LOCAL.depths[abs_dir], 2)
            self.assertEqual(control.CONTROL_LOCAL.depths[abs_dir], 1)
        self.assertNotIn(abs_dir, getattr(control.CONTROL_LOCAL, 'depths', {}) or {})
        with self.assertRaises(state.ControlLockDeadline):
            with control.ControlLock(rdir, deadline=0.0):
                pass
        self.assertNotIn(abs_dir, getattr(control.CONTROL_LOCAL, 'depths', {}) or {})

        def req(request_id, command, **overrides):
            payload = {'request_id': request_id, 'command': command,
                       'run_id': 'run-1', 'target_attempt': 'att-1'}
            payload.update(overrides)
            return payload

        self.assertEqual(
            control.evaluate_request(req('a1', 'save'), 'run-1', 'att-1', 'running', {}),
            ('accept', ''))
        self.assertEqual(
            control.evaluate_request(req('a2', 'bogus'), 'run-1', 'att-1', 'running', {}),
            ('reject', 'unknown command'))
        self.assertEqual(
            control.evaluate_request(req('a3', 'save'), 'run-2', 'att-1', 'running', {}),
            ('reject', 'command targets another run'))
        self.assertEqual(
            control.evaluate_request(req('a4', 'save', target_attempt='att-2'),
                                     'run-1', 'att-1', 'running', {}),
            ('reject', 'stale command for another attempt'))
        self.assertEqual(
            control.evaluate_request(req('a5', 'save'), 'run-1', 'att-1', 'stopped', {}),
            ('reject', 'run is not running or paused'))
        self.assertEqual(
            control.evaluate_request(req('a6', 'resume'), 'run-1', 'att-1', 'running', {}),
            ('reject', 'run is not paused'))
        self.assertEqual(
            control.evaluate_request(req('a7', 'pause'), 'run-1', 'att-1', 'paused', {}),
            ('reject', 'run is already paused'))
        pending = {'s1': req('s1', 'stop'), 'p1': req('p1', 'pause'),
                   'v1': req('v1', 'save')}
        self.assertEqual(
            control.evaluate_request(req('p2', 'pause'), 'run-1', 'att-1', 'running', pending),
            ('reject', 'stop takes precedence over pause'))
        rejected = []
        control.reject_superseded_pauses(
            pending, lambda pid, preq: rejected.append((pid, preq['command'])))
        self.assertEqual(rejected, [('p1', 'pause')])
        self.assertEqual(sorted(pending), ['s1', 'v1'])

    def test_control_reserves_settles_once_and_retries_by_observation(self):
        runs_root = os.path.join(self.tmp, 'runs-control')
        store = registry.JsonPersistence()
        rid, rdir, _published = registry.create_run(
            runs_root, {'stage': 'pretrain'}, run_id='control-run', store=store)
        registry.write_status(
            runs_root, rid,
            {'stage': 'pretrain', 'state': 'stopped', 'attempt_id': 'att-old'}, store=store)
        req, ack = control.reserve_restart_request(
            rdir, rid, 'restart-1', 'att-new', previous_attempt='att-old', store=store)
        self.assertEqual(req['operation'], state.RESTART_OPERATION)
        self.assertEqual(req['previous_attempt'], 'att-old')
        self.assertEqual((ack['status'], ack['target_attempt'], ack['ready']),
                         ('accepted', 'att-new', False))
        with self.assertRaises(state.SessionError) as ctx:
            control.reserve_restart_request(rdir, rid, 'restart-1', 'att-new', store=store)
        self.assertEqual(ctx.exception.code, 2)
        op = control.read_resume_operation(rdir, rid, 'restart-1', store=store)
        self.assertTrue(op['restart'])
        self.assertEqual(op['target_attempt'], 'att-new')

        # A retry of the retained id observes the original operation, never reissues it.
        observed = control.wait_existing_request(
            rdir, rid, 'restart-1', 'resume', 0.0, store=store)
        self.assertFalse(observed['terminal'])
        self.assertEqual(observed['target_attempt'], 'att-new')
        with self.assertRaises(state.SessionError) as ctx:
            control.wait_existing_request(rdir, rid, 'restart-1', 'save', 0.0, store=store)
        self.assertEqual(ctx.exception.code, 2)

        settled = control.settle_restart_request(
            rdir, 'restart-1', 'att-new', 'applied', '',
            ready=True, state='running', store=store)
        self.assertEqual(settled['status'], 'applied')
        stale = control.settle_restart_request(
            rdir, 'restart-1', 'att-new', 'error', 'late failure', store=store)
        self.assertEqual(stale['status'], 'applied')
        wrong = control.settle_restart_request(
            rdir, 'restart-1', 'att-other', 'error', 'wrong binding', store=store)
        self.assertEqual(wrong['status'], 'applied')
        result = control.retrieve_result(
            rdir, rid, 'restart-1', 0.0, probe=lambda *a, **k: {}, store=store)
        self.assertTrue(result['terminal'])
        self.assertEqual(result['ack']['status'], 'applied')
        self.assertEqual(result['restart'], True)
        self.assertEqual(result['command'], 'resume')
        self.assertEqual(result['target_attempt'], 'att-new')

        retried = control.submit_command(
            runs_root, rid, 'resume', target_attempt='att-new',
            request_id='restart-1', timeout=0.0, store=store)
        self.assertEqual(retried['status'], 'applied')
        self.assertEqual(
            sorted(os.listdir(os.path.join(rdir, 'control', 'requests'))),
            ['restart-1.json'])
        with self.assertRaises(state.SessionError) as ctx:
            control.retrieve_result(rdir, rid, 'missing-id', 0.0, store=store)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('no request with id missing-id', ctx.exception.msg)

    def test_training_session_composes_explicit_dependencies_and_counters(self):
        import trainer.session_manager as sm

        self.assertTrue(issubclass(sm.ManagedSession, session.TrainingSession))
        self.assertNotIn('on_batch', sm.ManagedSession.__dict__)
        self.assertNotIn('acquire', sm.ManagedSession.__dict__)

        runs_root = os.path.join(self.tmp, 'runs-composed')
        rid, rdir, _published = registry.create_run(
            runs_root, {'stage': 'pretrain'}, run_id='composed-run')
        clock = _Clock(12.0, 120.0)
        base = session.SessionDependencies(clock=clock)
        applied_checks = []

        def recording_ack(run_dir, request_id, command, target_attempt, status,
                          reason='', **fields):
            if status == 'applied':
                on_disk = registry.read_json(
                    os.path.join(run_dir, 'status.json'), {}) or {}
                applied_checks.append(
                    (request_id, command, on_disk.get('state'), fields.get('batch')))
            return base.write_ack(run_dir, request_id, command, target_attempt,
                                  status, reason, **fields)

        deps = session.SessionDependencies(clock=clock, write_ack=recording_ack)
        ts = session.TrainingSession(rdir, rid, 'att-composed', 'pretrain', deps=deps)
        self.assertIs(ts._deps, deps)
        self.assertIs(ts._deps.clock, clock)
        self.assertEqual(ts.layout, registry.run_layout(os.path.abspath(rdir)))
        # Supplied counters are accepted directly without parsing any checkpoint/weights.
        ts.begin_training(2, 8, 0, 0, resume_position=(0, 4), resume_gid='g4',
                          processed_total=4,
                          counters={'optimizer_attempts': 7, 'successful_updates': 6})
        self.assertEqual(ts.state, 'running')
        self.assertEqual((ts.status['optimizer_attempts'], ts.status['successful_updates']),
                         (7, 6))
        self.assertEqual(ts.counters_snapshot(),
                         {'optimizer_attempts': 7, 'successful_updates': 6})
        self.assertEqual(ts.status['durable_completed_batches'], 4)
        self.assertEqual(ts.last_save_position(), (0, 4))

        control.create_request(rdir, rid, 'pause', 'att-composed', request_id='pause-4')
        ts.poll_requests()
        self.assertEqual([r['request_id'] for r in ts.has_pending('pause')], ['pause-4'])
        verified = []
        waited = []

        def verify():
            verified.append(True)
            return True

        ts._wait_while_paused = lambda epoch, step, verify_fn: waited.append(
            (epoch, step, verify_fn is verify)) or 'resume'
        self.assertEqual(ts.act_on_boundary(0, 4, 2, 8, verify_fn=verify), 'continue')
        self.assertEqual(verified, [True])
        self.assertEqual(waited, [(0, 4, True)])
        self.assertEqual(ts.state, 'paused')
        # The composed ack dependency observed paused state already persisted at batch 4.
        self.assertEqual(applied_checks, [('pause-4', 'pause', 'paused', 4)])
        persisted = registry.read_json(os.path.join(rdir, 'status.json'), {})
        self.assertEqual(persisted['state'], 'paused')
        self.assertEqual(persisted['last_transition']['command'], 'pause')
        self.assertEqual((persisted['last_transition']['epoch'],
                          persisted['last_transition']['batch']), (0, 4))
        clock.mono = 44.0
        ts.on_batch(0, 5, 2, 8, loss=1.5, aux_loss=0.2, lr=0.01,
                    optimizer_attempt=True, update_applied=True, boundary=True)
        self.assertEqual(ts.status['processed_batches_total'], 5)
        self.assertEqual((ts.status['optimizer_attempts'], ts.status['successful_updates']),
                         (8, 7))
        self.assertEqual(ts.status['global_completed_batches'], 5)
        self.assertIn('training_loss', ts.status)

    def test_worker_owns_spawn_arguments_environment_and_log(self):
        rdir = os.path.join(self.tmp, 'spawn-run')
        os.makedirs(os.path.join(rdir, 'logs'))
        captured = []
        devnull = subprocess.DEVNULL
        stdout_flag = subprocess.STDOUT

        class _Proc:
            pid = 4321

        class _PopenModule:
            DEVNULL = devnull
            STDOUT = stdout_flag

            def Popen(self, cmd, **kwargs):
                captured.append((list(cmd), dict(kwargs)))
                return _Proc()

        run = {
            'run_id': 'spawn-rid', 'stage': 'pretrain',
            'trainer_options': {
                'epochs': 1, 'batch_size': 8, 'use_wandb': True, 'use_compile': False,
                'empty': None, 'blank': '',
            },
            'paths': {'run_dir': rdir},
        }
        saved = {k: os.environ.get(k) for k in (
            'WAMEED_RUN_DIR', 'WAMEED_RUN_ID', 'WAMEED_ATTEMPT_ID', 'WAMEED_RUNS_ROOT')}
        self.addCleanup(lambda: [
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            for k, v in saved.items()])
        os.environ['WAMEED_RUN_ID'] = 'stale-id'
        proc, log_path, cmd = worker.spawn_trainer(
            run, 'att-1', resume=False, extra_env={'P561_EXTRA': 7},
            os_module=os, subprocess_module=_PopenModule(), repo_root=ROOT,
            bool_keys=registry.BOOL_KEYS)
        self.assertEqual(proc.pid, 4321)
        self.assertEqual(log_path, os.path.join(os.path.abspath(rdir), 'logs', 'trainer.log'))
        self.assertEqual(cmd, [
            sys.executable, '-B', os.path.join(ROOT, 'trainer', 'train_pretrain.py'),
            '--batch_size', '8', '--epochs', '1', '--from_resume', '0',
            '--overwrite', '0', '--use_compile', 'False', '--use_wandb'])
        argv, kwargs = captured[0]
        self.assertEqual(argv, cmd)
        self.assertEqual(kwargs['cwd'], ROOT)
        self.assertEqual(kwargs['stdin'], devnull)
        self.assertEqual(kwargs['stderr'], stdout_flag)
        self.assertTrue(kwargs['close_fds'])
        if os.name == 'nt':
            self.assertEqual(kwargs['creationflags'], 0x00000008 | 0x00000200)
        else:
            self.assertTrue(kwargs['start_new_session'])
        env = kwargs['env']
        self.assertEqual(env[session.ENV_RUN_DIR], os.path.abspath(rdir))
        self.assertEqual(env[session.ENV_RUN_ID], 'spawn-rid')
        self.assertEqual(env[session.ENV_ATTEMPT_ID], 'att-1')
        self.assertEqual(env[session.ENV_STAGE], 'pretrain')
        self.assertEqual(env[session.ENV_RUNS_ROOT], os.path.dirname(os.path.abspath(rdir)))
        self.assertEqual(env['PYTHONIOENCODING'], 'utf-8')
        self.assertEqual(env['PYTHONUNBUFFERED'], '1')
        self.assertEqual(env['P561_EXTRA'], '7')
        with open(log_path, encoding='utf-8') as fh:
            log_text = fh.read()
        self.assertIn('[SESSION] attempt=att-1 resume=False', log_text)

        _proc2, _log2, cmd2 = worker.spawn_trainer(
            run, 'att-2', resume=True, os_module=os,
            subprocess_module=_PopenModule(), repo_root=ROOT,
            bool_keys=registry.BOOL_KEYS)
        self.assertIn('--from_resume', cmd2)
        self.assertEqual(cmd2[cmd2.index('--from_resume') + 1], '1')
        self.assertNotIn('--overwrite', cmd2)
        with open(log_path, encoding='utf-8') as fh:
            self.assertIn('[SESSION] attempt=att-2 resume=True', fh.read())

        with self.assertRaises(state.SessionError) as ctx:
            worker.spawn_trainer({'stage': 'other', 'paths': {'run_dir': rdir}},
                                 'att-x', os_module=os,
                                 subprocess_module=_PopenModule(), repo_root=ROOT)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('unknown run stage', ctx.exception.msg)

    def test_worker_readiness_classification_wait_and_tail(self):
        rdir = os.path.join(self.tmp, 'ready-run')
        os.makedirs(os.path.join(rdir, 'logs'))
        layout = registry.run_layout(rdir)
        log_path = os.path.join(rdir, 'logs', 'trainer.log')
        with open(log_path, 'w', encoding='utf-8') as fh:
            fh.write(''.join('line %d\n' % i for i in range(5)))
        self.assertEqual(worker.tail_log(rdir, max_lines=2, os_module=os), 'line 3\nline 4\n')
        self.assertEqual(worker.tail_log(os.path.join(self.tmp, 'missing-log'), os_module=os), '')

        class _Proc:
            def __init__(self, rc):
                self.rc = rc

            def poll(self):
                return self.rc

        def outcome(status, writer=None, probe=True, proc=None, deadline=5.0):
            data = {layout['status_json']: status, layout['writer_json']: writer or {}}
            return worker.attempt_start_outcome(
                rdir, 'att-1', proc=proc, deadline=deadline,
                clock=_Clock(10.0, 0.0), read_json=lambda p, d=None: data.get(p, d),
                lock_probe=lambda path: probe, run_layout=lambda d: layout)

        ready = outcome({'run_id': 'rid', 'attempt_id': 'att-1', 'state': 'running'},
                        {'run_id': 'rid', 'attempt_id': 'att-1', 'released': False},
                        probe=False)
        self.assertTrue(ready['ready'])
        self.assertEqual(ready['outcome'], 'ready')
        self.assertEqual(ready['reason'], 'matching live writer owns the lock')
        failed = outcome({'run_id': 'rid', 'attempt_id': 'att-1', 'state': 'failed',
                          'error': 'boom'},
                         {'run_id': 'rid', 'attempt_id': 'att-1', 'released': False},
                         probe=False, proc=_Proc(None))
        self.assertFalse(failed['ready'])
        self.assertEqual((failed['outcome'], failed['error']), ('failed', 'boom'))
        completed = outcome({'run_id': 'rid', 'attempt_id': 'att-1', 'state': 'completed',
                             'published_completion': True})
        self.assertEqual((completed['outcome'], completed['ready'], completed['success']),
                         ('completed', True, True))
        exited = outcome({'run_id': 'rid'}, proc=_Proc(7))
        self.assertEqual((exited['outcome'], exited['ready'], exited['returncode']),
                         ('exited', False, 7))
        unresolved = outcome({}, deadline=5.0)
        self.assertEqual((unresolved['outcome'], unresolved['ready']), ('unresolved', False))
        self.assertTrue(worker.wait_for_writer_ready(
            rdir, 'att-1', attempt_probe=lambda *a, **k: {
                'ready': True, 'status': {'state': 'running'}}))
        self.assertEqual(worker.wait_for_writer_ready(
            rdir, 'att-1', attempt_probe=lambda *a, **k: {
                'ready': False, 'status': {'state': 'failed'}}),
            (False, {'state': 'failed'}))

    def test_worker_services_orchestrate_status_and_require_explicit_adapters(self):
        runs = os.path.join(self.tmp, 'runs')
        rid, rdir, _published = registry.create_run(
            runs, {'stage': 'pretrain', 'seed': 42, 'plan': {'epochs': 1},
                   'paths': {'run_dir': 'x'}, 'base_selection': None,
                   'code_revision': 'abc'}, run_id='worker-run')
        registry.write_status(runs, rid, {
            'schema': state.STATUS_SCHEMA, 'run_id': rid, 'stage': 'pretrain',
            'attempt_id': 'att-1', 'state': 'running', 'last_status_update_unix': 80.0})
        services = worker.WorkerServices(
            clock=_Clock(0.0, 100.0), os_module=os, repo_root=ROOT,
            stale_threshold=lambda: 15.0)
        args = SimpleNamespace(run_id=rid, runs_root_sub=runs, runs_root=None)
        status = worker.status_command(args, services)
        self.assertTrue(status['stale'])
        self.assertEqual(status['last_status_age_seconds'], 20.0)
        self.assertEqual(status['run_json']['seed'], 42)
        self.assertEqual([r['run_id'] for r in worker.list_command(args, services)['runs']],
                         [rid])

        created = []
        control_services = worker.WorkerServices(
            clock=_Clock(0.0, 1.0), os_module=os, repo_root=ROOT,
            load_run=lambda rr, run_id: {'run_id': run_id, 'stage': 'pretrain'},
            run_path=lambda rr, run_id: rdir,
            load_status=lambda rr, run_id: {'state': 'running', 'attempt_id': 'att-1'},
            validate_request_id=lambda q: q,
            create_request=lambda *a, **k: created.append((a, k)) or {'request_id': 'q1'},
            wait_for_terminal_ack=lambda d, q, deadline: {'status': 'applied', 'request_id': q})
        ctl_args = SimpleNamespace(run_id=rid, request_id='q1', runs_root_sub=runs,
                                   runs_root=None)
        ack = worker.control_command(ctl_args, 'save', 5.0, control_services)
        self.assertEqual((ack['kind'], ack['ack']['status']), ('ack', 'applied'))
        self.assertEqual(created[0][0], (rdir, rid, 'save', 'att-1'))
        self.assertEqual(created[0][1]['request_id'], 'q1')
        pending = worker.control_command(
            ctl_args, 'save', 5.0,
            worker.WorkerServices(
                clock=_Clock(0.0, 1.0), os_module=os, repo_root=ROOT,
                load_run=lambda rr, run_id: {'run_id': run_id, 'stage': 'pretrain'},
                run_path=lambda rr, run_id: rdir,
                load_status=lambda rr, run_id: {'state': 'running', 'attempt_id': 'att-1'},
                validate_request_id=lambda q: q,
                create_request=lambda *a, **k: {'request_id': 'q1'},
                wait_for_terminal_ack=lambda d, q, deadline: None))
        self.assertEqual(pending['kind'], 'unresolved')
        self.assertEqual((pending['run_id'], pending['request_id'], pending['command'],
                          pending['attempt_id']), (rid, 'q1', 'save', 'att-1'))

        import scripts.training_session as cli  # noqa: E402
        parser = cli.build_parser()
        device_args = parser.parse_args([
            'start', '--runs-root', runs, '--stage', 'pretrain'])
        with self.assertRaises(state.SessionError) as ctx:
            worker.build_trainer_options(
                device_args, 'pretrain',
                worker.WorkerServices(os_module=os, repo_root=ROOT))
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('cuda_available', ctx.exception.msg)

        data = os.path.join(self.tmp, 'worker_rows.jsonl')
        with open(data, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'row'}) + '\n')
        tok_json = os.path.join(self.tmp, 'tok.json')
        with open(tok_json, 'w', encoding='utf-8') as fh:
            json.dump({'v': 1}, fh)
        tok_dir = os.path.join(self.tmp, 'tok')
        os.makedirs(tok_dir)
        with open(os.path.join(tok_dir, 'tokenizer.json'), 'w', encoding='utf-8') as fh:
            json.dump({'v': 1}, fh)
        val_path = os.path.join(self.tmp, 'worker_val.jsonl')
        with open(val_path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'val row'}) + '\n')
        base_argv = [
            'start', '--runs-root', runs, '--stage', 'pretrain',
            '--run-id', 'worker-run-2', '--data-path', data,
            '--tokenizer-json', tok_json, '--tokenizer-path', tok_dir,
            '--device', 'cpu', '--dtype', 'float32', '--epochs', '1',
            '--batch-size', '1', '--accumulation-steps', '1', '--save-interval', '1',
            '--log-interval', '1', '--num-workers', '0']
        start_services = worker.WorkerServices(
            clock=_Clock(0.0, 0.0), os_module=os, repo_root=ROOT)
        with self.assertRaises(state.SessionError) as ctx:
            worker.start_command(parser.parse_args(base_argv), 5.0, start_services)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('base_validation', ctx.exception.msg)

        def base_ok(runs_root, stage, values, explicit=None):
            return None

        val_services = worker.WorkerServices(
            clock=_Clock(0.0, 0.0), os_module=os, repo_root=ROOT,
            base_validation=base_ok)
        with self.assertRaises(state.SessionError) as ctx:
            worker.start_command(
                parser.parse_args(base_argv + ['--val-data-path', val_path]),
                5.0, val_services)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('validate_validation_data', ctx.exception.msg)

    def test_cli_renders_worker_results_with_codes_and_payloads(self):
        import scripts.training_session as cli  # noqa: E402
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli._render_worker_result({'kind': 'ack', 'ack': {
                'status': 'applied', 'request_id': 'q1'}})
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())['status'], 'applied')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli._render_worker_result({'kind': 'ack', 'ack': {
                'status': 'error', 'request_id': 'q1'}})
        self.assertEqual(code, 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli._render_worker_result({
                'kind': 'unresolved', 'run_id': 'r', 'request_id': 'q1',
                'command': 'resume', 'attempt_id': 'att-1', 'last_ack': None,
                'reason': 'still pending', 'runs_root': '/tmp/runs'})
        self.assertEqual(code, state.UNRESOLVED_EXIT)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload['unresolved'])
        self.assertEqual(payload['reason'], 'still pending')
        self.assertIn('--runs-root', payload['retrieve'])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli._render_worker_result({
                'kind': 'startup', 'run_id': 'r', 'stage': 'pretrain',
                'attempt_id': 'att-2', 'run_dir': '/tmp/r', 'runs_root': '/tmp/runs',
                'resumed': True, 'request_id': 'q1', 'proc': None,
                'outcome': {'ready': True, 'outcome': 'ready', 'state': 'running',
                            'status': {'pid': 99}}})
        self.assertEqual(code, 0)
        startup = json.loads(out.getvalue())
        self.assertEqual(startup['pid'], 99)
        self.assertTrue(startup['resumed'])
        self.assertEqual(startup['command'], 'resume')
        self.assertEqual(startup['target_attempt'], 'att-2')
        self.assertEqual(startup['request_id'], 'q1')

    def test_sessions_modules_import_lightweight_without_writes(self):
        probe = (
            "import os, sys\n"
            f"sys.path.insert(0, {ROOT!r})\n"
            "import wameed.config.paths\n"
            "import wameed.runtime.sessions.state\n"
            "import wameed.runtime.sessions.registry\n"
            "import wameed.runtime.sessions.progress\n"
            "import wameed.runtime.sessions.metrics\n"
            "import wameed.runtime.sessions.control\n"
            "import wameed.runtime.sessions.session\n"
            "import wameed.runtime.sessions.worker\n"
            "forbidden = sorted(name for name in sys.modules\n"
            "    if name.split('.')[0] in {'torch', 'datasets', 'transformers',\n"
            "                              'trainer', 'scripts', 'model', 'dataset'})\n"
            "assert not forbidden, forbidden\n"
            "assert os.listdir(os.getcwd()) == [], os.listdir(os.getcwd())\n"
            "print('SESSIONS_IMPORT_OK')\n"
        )
        cwd = tempfile.mkdtemp(prefix='p561_import_cwd_')
        self.addCleanup(shutil.rmtree, cwd, True)
        result = subprocess.run(
            [sys.executable, '-B', '-S', '-c', probe], cwd=cwd, env=_clean_env(),
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        self.assertIn('SESSIONS_IMPORT_OK', result.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
