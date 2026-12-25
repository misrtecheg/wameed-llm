"""Focused unit checks for extracted managed-session collaborators."""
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
from wameed.runtime.sessions import registry, state  # noqa: E402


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

    def test_sessions_modules_import_lightweight_without_writes(self):
        probe = (
            "import os, sys\n"
            f"sys.path.insert(0, {ROOT!r})\n"
            "import wameed.config.paths\n"
            "import wameed.runtime.sessions.state\n"
            "import wameed.runtime.sessions.registry\n"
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
