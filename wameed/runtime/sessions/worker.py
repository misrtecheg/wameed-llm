"""Worker launch, readiness evidence and session command orchestration.

Owns spawn decisions, worker arguments and environment, readiness/process
evidence, handoff, restart coordination and the command orchestration used by
the managed-session CLI.  Heavyweight validation and device selection stay at
the entrypoint and are supplied explicitly through ``WorkerServices`` so this
module keeps only lightweight imports (standard library, config paths, sibling
sessions modules and storage atomic/locks/integrity primitives).
يحتوي هذا الملف قرارات الإطلاق ووسائط العامل وبيئته وأدلة الجاهزية وتسليم
المحاولة وتنسيق إعادة التشغيل وتنفيذ أوامر الجلسات.
"""
import os
import subprocess
import sys
import time

from wameed.config import paths
from wameed.runtime.sessions import control, registry, session, state
from wameed.storage.integrity import sha256_file as _sha256_file
from wameed.storage.locks import RunLock

SYNTHETIC_PRETRAIN_PREFIXES = ('pretrain', 'pretrain_384', 'pretrain_256', 'pretrain_128')
RESTART_UNRESOLVED_REASON = (
    'restart startup evidence unresolved; retry resume or result '
    'with the same request id (no second worker was started) / '
    'دليل بدء إعادة التشغيل غير محسوم ولم تبدأ عملية ثانية')


def spawn_trainer(run, attempt_id, resume=False, extra_env=None, *,
                  os_module=None, subprocess_module=None, repo_root=None,
                  bool_keys=None):
    """Launch the actual trainer script for a managed run as a detached child process."""
    os_mod = os_module if os_module is not None else os
    subproc = subprocess_module if subprocess_module is not None else subprocess
    root = repo_root if repo_root is not None else paths.REPO_ROOT
    keys = bool_keys if bool_keys is not None else registry.BOOL_KEYS
    stage = run.get('stage')
    if stage == 'pretrain':
        script = os_mod.path.join(root, 'trainer', 'train_pretrain.py')
    elif stage == 'full_sft':
        script = os_mod.path.join(root, 'trainer', 'train_full_sft.py')
    else:
        raise state.SessionError('unknown run stage %r' % (stage,), 2)
    options = dict(run.get('trainer_options') or {})
    options['from_resume'] = 1 if resume else 0
    if not resume:
        options.setdefault('overwrite', 0)
    else:
        options.pop('overwrite', None)
    cmd = [sys.executable, '-B', script]
    for key in sorted(options):
        val = options[key]
        if key in keys and isinstance(val, bool):
            if val:
                cmd.append('--' + key)
            continue
        if val is None or val == '':
            continue
        cmd += ['--' + key, str(val)]
    rdir = os_mod.path.abspath(run['paths']['run_dir'])
    env = dict(os_mod.environ)
    for k in (session.ENV_RUN_DIR, session.ENV_RUN_ID, session.ENV_ATTEMPT_ID,
              session.ENV_STAGE, session.ENV_RUNS_ROOT):
        env.pop(k, None)
    env.update({
        session.ENV_RUN_DIR: rdir, session.ENV_RUN_ID: run['run_id'],
        session.ENV_ATTEMPT_ID: attempt_id, session.ENV_STAGE: stage,
        session.ENV_RUNS_ROOT: os_mod.path.dirname(rdir),
        'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1',
    })
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    log_path = os_mod.path.join(rdir, 'logs', 'trainer.log')
    os_mod.makedirs(os_mod.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'ab') as logf:
        logf.write(('\n[SESSION] attempt=%s resume=%s at=%s\n' %
                    (attempt_id, bool(resume), state.utc_now_iso())).encode('utf-8'))
        logf.flush()
        kwargs = {'cwd': root, 'env': env, 'stdin': subproc.DEVNULL,
                  'stdout': logf, 'stderr': subproc.STDOUT, 'close_fds': True}
        if os_mod.name == 'nt':
            kwargs['creationflags'] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP
        else:
            kwargs['start_new_session'] = True
        proc = subproc.Popen(cmd, **kwargs)
    return proc, log_path, cmd


def attempt_start_outcome(run_dir, attempt_id, proc=None, timeout=30.0, poll=0.05,
                          deadline=None, *, clock=None, read_json=None,
                          lock_probe=None, run_layout=None):
    """Classify startup using matching attempt evidence, not mere process/file presence.

    Returns a dict with outcome in ready/completed/failed/stopped/exited/unresolved.
    ``completed`` is a successful fast completion with a published terminal record.
    A failed/interrupted status is never reported ready even if the old process still
    holds the writer lock. An active state is ready only when status, writer.json and
    the OS writer lock all agree on this attempt.
    """
    clock = clock if clock is not None else time
    read = read_json if read_json is not None else registry.read_json
    probe = lock_probe if lock_probe is not None else registry.lock_probe
    layout_fn = run_layout if run_layout is not None else registry.run_layout
    layout = layout_fn(run_dir)
    if deadline is None:
        deadline = clock.monotonic() + max(0.0, float(timeout))
    while True:
        writer = read(layout['writer_json'], {}) or {}
        status = read(layout['status_json'], {}) or {}
        attempt_status = status.get('attempt_id') == attempt_id
        state_name = status.get('state') if attempt_status else None
        writer_match = (writer.get('attempt_id') == attempt_id
                        and not writer.get('released')
                        and (status.get('run_id') is None
                             or writer.get('run_id') == status.get('run_id')))
        if attempt_status and state_name == 'completed' and status.get('published_completion'):
            return {'outcome': 'completed', 'ready': True, 'success': True,
                    'state': state_name, 'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': None, 'reason': 'run completed and published'}
        if attempt_status and state_name in ('failed', 'interrupted'):
            return {'outcome': 'failed', 'ready': False, 'success': False,
                    'state': state_name, 'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': status.get('error'), 'reason': 'attempt failed'}
        if attempt_status and state_name == 'stopped':
            return {'outcome': 'stopped', 'ready': False, 'success': False,
                    'state': state_name, 'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': status.get('error'), 'reason': 'attempt stopped'}
        if attempt_status and state_name in ('running', 'paused', 'stopping') and writer_match:
            if not probe(layout['writer_lock']):
                return {'outcome': 'ready', 'ready': True, 'success': True,
                        'state': state_name, 'attempt_id': attempt_id, 'status': status,
                        'returncode': proc.poll() if proc is not None else None,
                        'error': None, 'reason': 'matching live writer owns the lock'}
        if proc is not None and proc.poll() is not None:
            rc = proc.poll()
            status = read(layout['status_json'], {}) or status
            attempt_status = status.get('attempt_id') == attempt_id
            state_name = status.get('state') if attempt_status else None
            if attempt_status and state_name == 'completed' and status.get('published_completion'):
                return {'outcome': 'completed', 'ready': True, 'success': True,
                        'state': state_name, 'attempt_id': attempt_id, 'status': status,
                        'returncode': rc, 'error': None,
                        'reason': 'run completed and published'}
            if attempt_status and state_name in ('failed', 'interrupted'):
                return {'outcome': 'failed', 'ready': False, 'success': False,
                        'state': state_name, 'attempt_id': attempt_id, 'status': status,
                        'returncode': rc, 'error': status.get('error'),
                        'reason': 'attempt failed'}
            if attempt_status and state_name == 'stopped':
                return {'outcome': 'stopped', 'ready': False, 'success': False,
                        'state': state_name, 'attempt_id': attempt_id, 'status': status,
                        'returncode': rc, 'error': status.get('error'),
                        'reason': 'attempt stopped'}
            return {'outcome': 'exited', 'ready': False, 'success': False,
                    'state': state_name or 'unknown', 'attempt_id': attempt_id,
                    'status': status, 'returncode': rc,
                    'error': status.get('error') if attempt_status else None,
                    'reason': 'process exited without matching ready or published completion evidence'}
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return {'outcome': 'unresolved', 'ready': False, 'success': False,
                    'state': state_name or (status.get('state') if status else 'unknown'),
                    'attempt_id': attempt_id, 'status': status,
                    'returncode': proc.poll() if proc is not None else None,
                    'error': None,
                    'reason': 'startup evidence unresolved within deadline'}
        clock.sleep(min(poll, remaining))


def wait_for_writer_ready(run_dir, attempt_id, proc=None, timeout=30.0, poll=0.05, *,
                          attempt_probe=None, clock=None, read_json=None,
                          lock_probe=None, run_layout=None):
    if attempt_probe is not None:
        outcome = attempt_probe(run_dir, attempt_id, proc=proc, timeout=timeout, poll=poll)
    else:
        outcome = attempt_start_outcome(
            run_dir, attempt_id, proc=proc, timeout=timeout, poll=poll,
            clock=clock, read_json=read_json, lock_probe=lock_probe,
            run_layout=run_layout)
    return bool(outcome.get('ready')), outcome.get('status', {})


def tail_log(run_dir, max_lines=25, *, os_module=None):
    os_mod = os_module if os_module is not None else os
    path = os_mod.path.join(run_dir, 'logs', 'trainer.log')
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            lines = fh.readlines()
        return ''.join(lines[-max_lines:])
    except OSError:
        return ''


def validate_positive(values, names):
    for name in names:
        val = values.get(name)
        if val is None:
            continue
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise state.SessionError('--%s must be a positive integer / يجب أن تكون قيمة %s موجبة'
                                     % (name.replace('_', '-'), name), 2)


def build_trainer_options(args, stage, services):
    os_mod = services.os_module
    v = {
        'epochs': args.epochs, 'batch_size': args.batch_size,
        'learning_rate': args.learning_rate, 'warmup_ratio': args.warmup_ratio,
        'device': args.device, 'dtype': args.dtype, 'num_workers': args.num_workers,
        'accumulation_steps': args.accumulation_steps, 'grad_clip': args.grad_clip,
        'log_interval': args.log_interval, 'save_interval': args.save_interval,
        'hidden_size': args.hidden_size, 'num_hidden_layers': args.num_hidden_layers,
        'max_seq_len': args.max_seq_len, 'use_moe': args.use_moe, 'seed': args.seed,
        'data_path': args.data_path, 'tokenizer_json': args.tokenizer_json,
        'tokenizer_path': args.tokenizer_path, 'save_weight': args.save_weight,
        'use_compile': args.use_compile, 'use_wandb': args.use_wandb,
        'wandb_project': args.wandb_project, 'from_weight': args.from_weight,
        'allow_legacy_base': args.allow_legacy_base,
        'legacy_base_sha256': args.legacy_base_sha256,
        'val_data_path': args.val_data_path, 'eval_interval': args.eval_interval,
    }
    if stage == 'full_sft':
        v['base_dir'] = getattr(args, 'base_dir', None)
        v['base_run'] = getattr(args, 'base_run', None)
    # Defaults matching the supported trainers.
    v['epochs'] = 2 if v['epochs'] is None else v['epochs']
    v['batch_size'] = (32 if stage == 'pretrain' else 16) if v['batch_size'] is None else v['batch_size']
    v['learning_rate'] = (5e-4 if stage == 'pretrain' else 1e-5) if v['learning_rate'] is None else v['learning_rate']
    v['warmup_ratio'] = 0.0 if v['warmup_ratio'] is None else v['warmup_ratio']
    if v['device'] is None:
        cuda = services.cuda_available
        if cuda is None:
            raise state.SessionError('worker requires the cuda_available service / خدمة تحديد الجهاز غير مهيأة', 2)
        v['device'] = 'cuda:0' if cuda() else 'cpu'
    v['dtype'] = 'bfloat16' if v['dtype'] is None else v['dtype']
    v['num_workers'] = (0 if os_mod.name == 'nt' else 8) if v['num_workers'] is None else v['num_workers']
    v['accumulation_steps'] = (8 if stage == 'pretrain' else 1) if v['accumulation_steps'] is None else v['accumulation_steps']
    v['grad_clip'] = 1.0 if v['grad_clip'] is None else v['grad_clip']
    v['log_interval'] = (50 if stage == 'pretrain' else 100) if v['log_interval'] is None else v['log_interval']
    v['save_interval'] = 1000 if v['save_interval'] is None else v['save_interval']
    v['hidden_size'] = 384 if v['hidden_size'] is None else v['hidden_size']
    v['num_hidden_layers'] = 6 if v['num_hidden_layers'] is None else v['num_hidden_layers']
    v['max_seq_len'] = 340 if v['max_seq_len'] is None else v['max_seq_len']
    v['use_moe'] = 0 if v['use_moe'] is None else v['use_moe']
    v['seed'] = 42 if v['seed'] is None else v['seed']
    v['save_weight'] = ('pretrain_real' if stage == 'pretrain' else 'full_sft') if v['save_weight'] is None else v['save_weight']
    v['use_compile'] = 0 if v['use_compile'] is None else v['use_compile']
    v['use_wandb'] = False if v['use_wandb'] is None else v['use_wandb']
    v['allow_legacy_base'] = 0 if v['allow_legacy_base'] is None else v['allow_legacy_base']
    v['legacy_base_sha256'] = v['legacy_base_sha256'] or ''
    v['eval_interval'] = 0 if v['eval_interval'] is None else v['eval_interval']
    if v['data_path'] is None:
        v['data_path'] = ('../dataset/pretrain_real_arabic.jsonl' if stage == 'pretrain'
                          else '../dataset/sft_real_arabic.jsonl')
    if v['tokenizer_json'] is None:
        v['tokenizer_json'] = '../dataset/wameed_tokenizer.json'
    if v['tokenizer_path'] is None:
        v['tokenizer_path'] = '../model'
    if stage == 'pretrain':
        v['from_weight'] = v['from_weight'] or 'none'
        if v['save_weight'] in SYNTHETIC_PRETRAIN_PREFIXES:
            raise state.SessionError('managed pretraining must use a distinct real-corpus prefix such as pretrain_real / '
                                     'استخدم بادئة pretrain_real', 2)
    return v


def canonicalize_options(v, stage, run_dir, services):
    os_mod = services.os_module
    path_keys = ('data_path', 'tokenizer_json', 'tokenizer_path', 'base_dir', 'val_data_path')
    for key in path_keys:
        if v.get(key):
            v[key] = services.canonical_path(v[key], must_exist=(key != 'val_data_path'),
                                             repo_root=services.repo_root)
            if key == 'val_data_path' and not os_mod.path.exists(v[key]):
                raise state.SessionError('validation file does not exist: %s / ملف التحقق غير موجود' % v[key], 2)
    if stage == 'full_sft' and not v.get('base_dir'):
        v['base_dir'] = services.canonical_path('../out', repo_root=services.repo_root)
    elif v.get('base_dir'):
        v['base_dir'] = services.canonical_path(v['base_dir'], repo_root=services.repo_root)
    v['save_dir'] = os_mod.path.join(run_dir, 'exports')
    v['resume_dir'] = os_mod.path.join(run_dir, 'checkpoints')
    v['from_resume'] = 0
    v['overwrite'] = 0
    return v


def git_revision(services):
    subproc = services.subprocess_module
    try:
        r = subproc.run(['git', 'rev-parse', 'HEAD'], cwd=services.repo_root,
                        stdout=subproc.PIPE, stderr=subproc.DEVNULL, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def _default_spawn_trainer(services):
    def _spawn(run, attempt_id, resume=False, extra_env=None):
        return spawn_trainer(
            run, attempt_id, resume=resume, extra_env=extra_env,
            os_module=services.os_module, subprocess_module=services.subprocess_module,
            repo_root=services.repo_root, bool_keys=services.bool_keys)
    return _spawn


def _default_attempt_start_outcome(services):
    def _probe(run_dir, attempt_id, proc=None, timeout=30.0, poll=0.05, deadline=None):
        return attempt_start_outcome(
            run_dir, attempt_id, proc=proc, timeout=timeout, poll=poll, deadline=deadline,
            clock=services.clock, read_json=services.read_json,
            lock_probe=services.lock_probe, run_layout=services.run_layout)
    return _probe


class WorkerServices:
    """Explicit services used by worker orchestration.

    Callers supply their active clock/OS/subprocess and registry/control seams
    plus the lazy heavyweight adapters (base and data validation, device
    selection).  Defaults bind the lightweight sessions modules directly so
    focused tests and direct callers can run without the CLI.
    """

    def __init__(self, *, clock=None, os_module=None, subprocess_module=None,
                 repo_root=None, bool_keys=None, stale_threshold=None,
                 read_json=None, lock_probe=None, run_layout=None,
                 canonical_path=None, runs_root_path=None, run_path=None,
                 new_run_id=None, validate_run_id=None, validate_request_id=None,
                 new_attempt_id=None, file_identity=None, directory_identity=None,
                 count_data_rows=None, sha256_file=None, create_initial_run=None,
                 load_run=None, load_status=None, list_runs=None, run_lock=None,
                 spawn_trainer=None, attempt_start_outcome=None,
                 create_request=None, wait_existing_request=None,
                 wait_for_terminal_ack=None, read_resume_operation=None,
                 reserve_restart_request=None, settle_restart_request=None,
                 settle_restart_from_outcome=None, resolve_existing_resume=None,
                 retrieve_result=None, base_validation=None,
                 validate_validation_data=None, assert_training_split=None,
                 cuda_available=None):
        self.clock = clock if clock is not None else time
        self.os_module = os_module if os_module is not None else os
        self.subprocess_module = subprocess_module if subprocess_module is not None else subprocess
        self.repo_root = repo_root if repo_root is not None else paths.REPO_ROOT
        self.bool_keys = bool_keys if bool_keys is not None else registry.BOOL_KEYS
        self.stale_threshold = (stale_threshold if stale_threshold is not None
                                else (lambda: session.TrainingSession.STALE_THRESHOLD))
        self.read_json = read_json if read_json is not None else registry.read_json
        self.lock_probe = lock_probe if lock_probe is not None else registry.lock_probe
        self.run_layout = run_layout if run_layout is not None else registry.run_layout
        self.canonical_path = canonical_path if canonical_path is not None else registry.canonical_path
        self.runs_root_path = runs_root_path if runs_root_path is not None else registry.runs_root_path
        self.run_path = run_path if run_path is not None else registry.run_path
        self.new_run_id = new_run_id if new_run_id is not None else registry.new_run_id
        self.validate_run_id = (validate_run_id if validate_run_id is not None
                                else registry.validate_run_id)
        self.validate_request_id = (validate_request_id if validate_request_id is not None
                                    else registry.validate_request_id)
        self.new_attempt_id = new_attempt_id if new_attempt_id is not None else state.new_attempt_id
        self.file_identity = file_identity if file_identity is not None else registry.file_identity
        self.directory_identity = (directory_identity if directory_identity is not None
                                   else registry.directory_identity)
        self.count_data_rows = (count_data_rows if count_data_rows is not None
                                else registry.count_data_rows)
        self.sha256_file = sha256_file if sha256_file is not None else _sha256_file
        if create_initial_run is not None:
            self.create_initial_run = create_initial_run
        else:
            def _create_initial_run(runs_root, run_payload, run_id=None, initial_status=None):
                return registry.create_initial_run(
                    runs_root, run_payload, run_id=run_id, initial_status=initial_status)
            self.create_initial_run = _create_initial_run
        if load_run is not None:
            self.load_run = load_run
        else:
            def _load_run(runs_root, run_id):
                return registry.load_run(runs_root, run_id)
            self.load_run = _load_run
        if load_status is not None:
            self.load_status = load_status
        else:
            def _load_status(runs_root, run_id):
                return registry.load_status(runs_root, run_id)
            self.load_status = _load_status
        if list_runs is not None:
            self.list_runs = list_runs
        else:
            def _list_runs(runs_root=None):
                return registry.list_runs(runs_root)
            self.list_runs = _list_runs
        self.run_lock = run_lock if run_lock is not None else RunLock
        self.spawn_trainer = (spawn_trainer if spawn_trainer is not None
                              else _default_spawn_trainer(self))
        self.attempt_start_outcome = (attempt_start_outcome if attempt_start_outcome is not None
                                      else _default_attempt_start_outcome(self))
        if create_request is not None:
            self.create_request = create_request
        else:
            def _create_request(run_dir, run_id, command, target_attempt, request_id=None,
                                extra=None, deadline=None):
                return control.create_request(
                    run_dir, run_id, command, target_attempt, request_id=request_id,
                    extra=extra, deadline=deadline, clock=self.clock)
            self.create_request = _create_request
        if wait_existing_request is not None:
            self.wait_existing_request = wait_existing_request
        else:
            def _wait_existing_request(rdir, run_id, request_id, command, deadline):
                return control.wait_existing_request(
                    rdir, run_id, request_id, command, deadline, clock=self.clock)
            self.wait_existing_request = _wait_existing_request
        if wait_for_terminal_ack is not None:
            self.wait_for_terminal_ack = wait_for_terminal_ack
        else:
            def _wait_for_terminal_ack(rdir, request_id, deadline):
                return control.wait_for_terminal_ack(
                    rdir, request_id, deadline, clock=self.clock)
            self.wait_for_terminal_ack = _wait_for_terminal_ack
        if read_resume_operation is not None:
            self.read_resume_operation = read_resume_operation
        else:
            def _read_resume_operation(rdir, run_id, request_id):
                return control.read_resume_operation(rdir, run_id, request_id)
            self.read_resume_operation = _read_resume_operation
        if reserve_restart_request is not None:
            self.reserve_restart_request = reserve_restart_request
        else:
            def _reserve_restart_request(rdir, run_id, request_id, target_attempt,
                                         previous_attempt=None, deadline=None):
                return control.reserve_restart_request(
                    rdir, run_id, request_id, target_attempt,
                    previous_attempt=previous_attempt, deadline=deadline, clock=self.clock)
            self.reserve_restart_request = _reserve_restart_request
        if settle_restart_request is not None:
            self.settle_restart_request = settle_restart_request
        else:
            def _settle_restart_request(rdir, request_id, target_attempt, status,
                                        reason='', **fields):
                return control.settle_restart_request(
                    rdir, request_id, target_attempt, status, reason,
                    clock=self.clock, **fields)
            self.settle_restart_request = _settle_restart_request
        if settle_restart_from_outcome is not None:
            self.settle_restart_from_outcome = settle_restart_from_outcome
        else:
            def _settle_restart_from_outcome(rdir, request_id, attempt_id, outcome,
                                             proc=None, deadline=None):
                return control.settle_restart_from_outcome(
                    rdir, request_id, attempt_id, outcome, proc=proc,
                    deadline=deadline, clock=self.clock)
            self.settle_restart_from_outcome = _settle_restart_from_outcome
        if resolve_existing_resume is not None:
            self.resolve_existing_resume = resolve_existing_resume
        else:
            def _resolve_existing_resume(rdir, run_id, request_id, op, deadline, probe):
                return control.resolve_existing_resume(
                    rdir, run_id, request_id, op, deadline, probe, clock=self.clock)
            self.resolve_existing_resume = _resolve_existing_resume
        if retrieve_result is not None:
            self.retrieve_result = retrieve_result
        else:
            def _retrieve_result(rdir, run_id, request_id, deadline, probe=None):
                return control.retrieve_result(
                    rdir, run_id, request_id, deadline, probe=probe, clock=self.clock)
            self.retrieve_result = _retrieve_result
        self.base_validation = base_validation
        self.validate_validation_data = validate_validation_data
        self.assert_training_split = assert_training_split
        self.cuda_available = cuda_available


def resolve_runs_root(args, services):
    return services.runs_root_path(
        getattr(args, 'runs_root_sub', None) or getattr(args, 'runs_root', None))


def status_payload(runs_root, run_id, services):
    run = services.load_run(runs_root, run_id)
    status = services.load_status(runs_root, run_id)
    now = services.clock.time()
    last_unix = status.get('last_status_update_unix')
    age = round(now - float(last_unix), 3) if isinstance(last_unix, (int, float)) else None
    if status.get('state') in state.ACTIVE_STATES and age is not None and age > services.stale_threshold():
        status['stale'] = True
    status.setdefault('stale', False)
    status['run_json'] = {k: run.get(k) for k in ('stage', 'seed', 'plan', 'paths',
                                                 'base_selection', 'code_revision')}
    status['last_status_age_seconds'] = age
    return run, status


def status_command(args, services):
    runs_root = resolve_runs_root(args, services)
    _run, status = status_payload(runs_root, args.run_id, services)
    return status


def list_command(args, services):
    runs_root = resolve_runs_root(args, services)
    return {'runs': services.list_runs(runs_root)}


def watch_command(args, services, render, emit_line):
    """Poll status until a terminal state, rendering and printing changed lines."""
    runs_root = resolve_runs_root(args, services)
    interval = max(0.05, float(args.interval))
    last = None
    try:
        while True:
            _run, status = status_payload(runs_root, args.run_id, services)
            line = render(status, bool(args.json))
            if line != last:
                emit_line(line)
                last = line
            if status.get('state') in state.TERMINAL_STATES:
                return 0
            services.clock.sleep(interval)
    except KeyboardInterrupt:
        # Closing watch must leave the trainer running and release nothing of its lock.
        return 0


def _require(service, name):
    if service is None:
        raise state.SessionError(
            'worker requires the %s service / خدمة العامل غير مهيأة' % name, 2)
    return service


def start_command(args, deadline, services):
    os_mod = services.os_module
    runs_root = resolve_runs_root(args, services)
    stage = args.stage
    if int(os_mod.environ.get('WORLD_SIZE') or 1) > 1:
        raise state.SessionError('managed runs reject multi-rank distributed training before writing / '
                                 'التدريب الموزّع غير مدعوم في الجلسات المُدارة', 2)
    if stage == 'pretrain' and (getattr(args, 'base_run', None) or getattr(args, 'base_dir', None) is not None):
        raise state.SessionError('--base-run/--base-dir are only valid for full_sft / خيار الأساس للتدريب الموجه فقط', 2)
    v = build_trainer_options(args, stage, services)
    if stage == 'pretrain':
        dp = str(v.get('data_path') or '')
        if 't2t_mini' in os_mod.path.basename(dp).casefold():
            raise state.SessionError('managed pretraining uses the real corpus; the synthetic sentence file is not accepted / '
                                     'بيانات المتن الصناعي مرفوضة', 2)
    validate_positive(v, ('save_interval', 'log_interval', 'batch_size', 'accumulation_steps'))
    if v.get('eval_interval') is not None and v['eval_interval'] < 0:
        raise state.SessionError('--eval-interval must be >= 0', 2)
    raw = dict(v)
    run_id_preview = args.run_id or services.new_run_id()
    services.validate_run_id(run_id_preview)
    preview_dir = services.run_path(runs_root, run_id_preview)
    raw = canonicalize_options(raw, stage, preview_dir, services)
    explicit = {k: getattr(args, k, None) for k in
                ('hidden_size', 'num_hidden_layers', 'use_moe', 'tokenizer_json', 'tokenizer_path')}
    base_validation = _require(services.base_validation, 'base_validation')
    base_selection = base_validation(runs_root, stage, raw, explicit=explicit)
    data_path = raw['data_path']
    if not os_mod.path.isfile(data_path):
        raise state.SessionError('training data does not exist: %s / بيانات التدريب غير موجودة' % data_path, 2)
    if stage == 'full_sft':
        split_check = _require(services.assert_training_split, 'assert_training_split')
        split_check(data_path)
        if 'sft_t2t_mini' in os_mod.path.basename(data_path):
            raise state.SessionError('synthetic SFT file is reference only / ملف تدريب صناعي', 2)
    val_identity = None
    if raw.get('val_data_path'):
        validator = _require(services.validate_validation_data, 'validate_validation_data')
        val_identity = validator(data_path, raw.get('val_data_path'))
    rows = services.count_data_rows(data_path)
    iters = max(1, (rows + int(raw['batch_size']) - 1) // int(raw['batch_size']))
    total_batches = int(raw['epochs']) * iters
    tok_json_id = services.file_identity(raw['tokenizer_json'])
    tok_dir_path = raw['tokenizer_path']
    tok_dir_id = services.directory_identity(tok_dir_path) if os_mod.path.isdir(tok_dir_path) else None
    combined_tok = services.file_identity(os_mod.path.join(tok_dir_path, 'tokenizer.json')) \
        if os_mod.path.isdir(tok_dir_path) else None
    trainer_options = {k: val for k, val in raw.items() if val is not None}
    # Never store secrets from environment; only reviewed trainer options are kept.
    run_payload = {
        'stage': stage,
        'seed': raw['seed'],
        'settings': {k: val for k, val in trainer_options.items()
                     if k not in ('legacy_base_sha256',)},
        'plan': {
            'epochs': int(raw['epochs']), 'iters_per_epoch': iters,
            'batch_size': int(raw['batch_size']),
            'accumulation_steps': int(raw['accumulation_steps']),
            'total_batches': total_batches,
            'save_interval': int(raw['save_interval']),
            'eval_interval': int(raw['eval_interval']),
            'validation_enabled': bool(val_identity),
        },
        'trainer_options': trainer_options,
        'paths': {
            'repo_root': services.repo_root, 'run_dir': preview_dir,
            'inputs': {
                'data_path': raw['data_path'],
                'tokenizer_json': raw['tokenizer_json'],
                'tokenizer_path': raw['tokenizer_path'],
                'base_dir': raw.get('base_dir'),
                'base_weight': (base_selection or {}).get('weight_path'),
                'val_data_path': raw.get('val_data_path'),
            },
            'outputs': {
                'exports_dir': os_mod.path.join(preview_dir, 'exports'),
                'checkpoints_dir': os_mod.path.join(preview_dir, 'checkpoints'),
                'logs_dir': os_mod.path.join(preview_dir, 'logs'),
                'metrics_jsonl': os_mod.path.join(preview_dir, 'metrics.jsonl'),
                'status_json': os_mod.path.join(preview_dir, 'status.json'),
                'run_json': os_mod.path.join(preview_dir, 'run.json'),
                'save_dir': os_mod.path.join(preview_dir, 'exports'),
                'resume_dir': os_mod.path.join(preview_dir, 'checkpoints'),
            },
        },
        'identities': {
            'data': {'path': data_path, 'sha256': services.sha256_file(data_path),
                     'bytes': os_mod.path.getsize(data_path), 'rows': rows},
            'tokenizer': {
                'tokenizer_json': tok_json_id,
                'tokenizer_path': tok_dir_id,
                'tokenizer_json_in_dir': combined_tok,
            },
            'validation': val_identity,
        },
        'base_selection': base_selection,
        'code_revision': git_revision(services),
    }
    run_id = raw.pop('_run_id', None) or run_id_preview
    run_id = services.validate_run_id(run_id_preview)
    attempt_id = services.new_attempt_id()
    status = {
        'schema': state.STATUS_SCHEMA, 'run_id': run_id, 'stage': stage,
        'attempt_id': attempt_id, 'state': 'starting', 'pid': None,
        'epoch': 1, 'epochs': int(raw['epochs']), 'batch': 0,
        'iters_per_epoch': iters, 'total_batches': total_batches,
        'global_completed_batches': 0, 'durable_completed_batches': 0,
        'remaining_batches': total_batches,
        'optimizer_attempts': 0, 'successful_updates': 0,
        'training_loss': None, 'aux_loss': None, 'lr': None,
        'validation_loss': None,
        'validation_status': 'unavailable (no validation file)' if not val_identity
        else 'pending first evaluation',
        'last_verified_save': None, 'published_completion': False,
        'last_status_update': state.utc_now_iso(),
        'last_status_update_unix': services.clock.time(),
        'active_elapsed_seconds': 0.0, 'processed_batches_total': 0,
    }
    run_id, run_dir, run, spawn_lock = services.create_initial_run(
        runs_root, run_payload, run_id=run_id, initial_status=status)
    try:
        proc, log_path, cmd = services.spawn_trainer(run, attempt_id, resume=False)
        outcome = services.attempt_start_outcome(run_dir, attempt_id, proc=proc, deadline=deadline)
        return {'kind': 'startup', 'run_id': run_id, 'stage': stage,
                'attempt_id': attempt_id, 'outcome': outcome, 'proc': proc,
                'run_dir': run_dir, 'resumed': False, 'request_id': None,
                'runs_root': runs_root}
    finally:
        spawn_lock.release()


def _ack_result(ack):
    return {'kind': 'ack', 'ack': ack}


def _unresolved_result(run_id, request_id, command, attempt_id, last_ack=None,
                       reason=None, runs_root=None):
    return {'kind': 'unresolved', 'run_id': run_id, 'request_id': request_id,
            'command': command, 'attempt_id': attempt_id, 'last_ack': last_ack,
            'reason': reason, 'runs_root': runs_root}


def _wait_existing_control(rdir, run_id, request_id, command, deadline, runs_root, services):
    """Handle a duplicate request id without issuing a second action."""
    result = services.wait_existing_request(rdir, run_id, request_id, command, deadline)
    if result is None:
        return False, None
    if result['terminal']:
        return True, _ack_result(result['ack'])
    return True, _unresolved_result(
        run_id, request_id, command, result['target_attempt'],
        last_ack=result['ack'], runs_root=runs_root)


def control_command(args, command, deadline, services):
    runs_root = resolve_runs_root(args, services)
    services.load_run(runs_root, args.run_id)
    rdir = services.run_path(runs_root, args.run_id)
    status = services.load_status(runs_root, args.run_id)
    attempt = status.get('attempt_id')
    request_id = getattr(args, 'request_id', None)
    if request_id:
        services.validate_request_id(request_id)
        handled, result = _wait_existing_control(
            rdir, args.run_id, request_id, command, deadline, runs_root, services)
        if handled:
            return result
    if status.get('state') not in ('running', 'paused'):
        raise state.SessionError('run %s is %s; cannot %s / لا يمكن تنفيذ الأمر في الحالة %s'
                                 % (args.run_id, status.get('state'), command, status.get('state')), 2)
    if not attempt:
        raise state.SessionError('run %s has no live attempt / لا توجد محاولة حية' % args.run_id, 2)
    if services.clock.monotonic() >= deadline:
        raise state.AdmissionExpired(run_id=args.run_id, command=command,
                                     request_id=request_id, target_attempt=attempt)
    try:
        req = services.create_request(rdir, args.run_id, command, attempt,
                                      request_id=request_id, deadline=deadline)
    except state.SessionError as exc:
        if request_id and exc.code == 2:
            # A concurrent submission may have created the same id first.
            handled, result = _wait_existing_control(
                rdir, args.run_id, request_id, command, deadline, runs_root, services)
            if handled:
                return result
        raise
    ack = services.wait_for_terminal_ack(rdir, req['request_id'], deadline)
    if isinstance(ack, dict) and ack.get('status') in state.TERMINAL_ACK_STATUSES:
        return _ack_result(ack)
    return _unresolved_result(args.run_id, req['request_id'], command, attempt,
                              last_ack=ack, runs_root=runs_root)


def result_command(args, deadline, services):
    runs_root = resolve_runs_root(args, services)
    services.load_run(runs_root, args.run_id)
    rdir = services.run_path(runs_root, args.run_id)
    result = services.retrieve_result(
        rdir, args.run_id, args.request_id, deadline, services.attempt_start_outcome)
    if result['terminal']:
        return _ack_result(result['ack'])
    reason = RESTART_UNRESOLVED_REASON if result.get('restart') else None
    return _unresolved_result(args.run_id, args.request_id, result['command'],
                              result['target_attempt'], last_ack=result['ack'],
                              reason=reason, runs_root=runs_root)


def _resolve_existing_resume(rdir, run_id, request_id, op, deadline, runs_root, services):
    result = services.resolve_existing_resume(
        rdir, run_id, request_id, op, deadline, services.attempt_start_outcome)
    if result['terminal']:
        return _ack_result(result['ack'])
    reason = RESTART_UNRESOLVED_REASON if op['restart'] else None
    return _unresolved_result(run_id, request_id, 'resume', op['target_attempt'],
                              last_ack=result['ack'], reason=reason, runs_root=runs_root)


def resume_command(args, deadline, services):
    os_mod = services.os_module
    clock = services.clock
    runs_root = resolve_runs_root(args, services)
    if int(os_mod.environ.get('WORLD_SIZE') or 1) > 1:
        raise state.SessionError('managed runs reject multi-rank distributed resume before writing / '
                                 'الاستئناف الموزّع غير مدعوم في الجلسات المُدارة', 2)
    request_id = getattr(args, 'request_id', None)
    if request_id:
        services.validate_request_id(request_id)
    run = services.load_run(runs_root, args.run_id)
    rdir = services.run_path(runs_root, args.run_id)
    if request_id:
        op = services.read_resume_operation(rdir, args.run_id, request_id)
        if op:
            return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                            deadline, runs_root, services)
    if clock.monotonic() >= deadline:
        raise state.AdmissionExpired(run_id=args.run_id, command='resume',
                                     request_id=request_id, target_attempt=None)
    # Serialise spawn decisions with a short-lived spawn lock.
    spawn_lock = services.run_lock(os_mod.path.join(rdir, 'control', 'spawn.lock'))
    acquired = spawn_lock.acquire()
    if not acquired and request_id:
        # Allow a concurrent same-id submission to finish its durable reservation, then
        # resolve that operation instead of spawning a duplicate or failing spuriously.
        while not acquired and clock.monotonic() < deadline:
            op = services.read_resume_operation(rdir, args.run_id, request_id)
            if op:
                return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                                deadline, runs_root, services)
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                break
            clock.sleep(min(0.01, remaining))
            acquired = spawn_lock.acquire()
        if not acquired and clock.monotonic() >= deadline:
            op = services.read_resume_operation(rdir, args.run_id, request_id)
            if op:
                return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                                deadline, runs_root, services)
            raise state.AdmissionExpired(run_id=args.run_id, command='resume',
                                         request_id=request_id, target_attempt=None)
    if not acquired:
        if clock.monotonic() >= deadline:
            raise state.AdmissionExpired(run_id=args.run_id, command='resume',
                                         request_id=request_id, target_attempt=None)
        raise state.SessionError('another resume/start is already in progress / عملية بدء أخرى جارية', 12)
    control_requested = False
    try:
        if request_id:
            op = services.read_resume_operation(rdir, args.run_id, request_id)
            if op:
                return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                                deadline, runs_root, services)
        if clock.monotonic() >= deadline:
            raise state.AdmissionExpired(run_id=args.run_id, command='resume',
                                         request_id=request_id, target_attempt=None)
        # Re-read the immutable run under the spawn lock: an aborted or replaced
        # reservation must never authorize a restart from an earlier snapshot.
        current_run = services.load_run(runs_root, args.run_id)
        if current_run != run:
            raise state.SessionError('run %s changed before resume admission; refusing a stale snapshot / تغيّر التشغيل قبل قبول الاستئناف' % args.run_id, 2)
        run = current_run
        writer_lock = services.run_lock(os_mod.path.join(rdir, 'writer.lock'))
        live = not writer_lock.acquire()
        # Probe only: release immediately so a spawned resume process can take ownership.
        writer_lock.release()
        status = services.load_status(runs_root, args.run_id)
        state_name = status.get('state')
        if state_name == 'completed':
            raise state.SessionError('run %s is already completed; resume is refused / التشغيل مكتمل' % args.run_id, 2)
        if state_name == 'paused' and live:
            # The process is genuinely alive and paused: resume it in memory.
            control_requested = True
        elif live:
            raise state.SessionError('run %s still has a live writer; refusing a second live writer / '
                                     'يوجد كاتب حي بالفعل' % args.run_id, 12)
        else:
            # No live writer owns the lock: a stale/interrupted/stopped attempt (including a
            # process that died while paused) is restarted in a fresh process from the
            # committed generation; status.json is never trusted as checkpoint authority.
            if clock.monotonic() >= deadline:
                raise state.AdmissionExpired(run_id=args.run_id, command='resume',
                                             request_id=request_id, target_attempt=None)
            previous_attempt = status.get('attempt_id')
            attempt_id = services.new_attempt_id()
            if request_id:
                services.reserve_restart_request(
                    rdir, args.run_id, request_id, attempt_id,
                    previous_attempt=previous_attempt, deadline=deadline)
            try:
                proc, log_path, cmd = services.spawn_trainer(run, attempt_id, resume=True)
            except Exception as exc:
                if not request_id:
                    raise
                # spawn_trainer raises only before a child process exists (log/prepare or
                # Popen failure): persist a definitive pre-launch error for the original
                # request id and attempt; no retry re-executes or starts a worker.
                reason = ('restart launch failed before any child process started: %s: %s'
                          % (type(exc).__name__, exc))
                settled = services.settle_restart_request(
                    rdir, request_id, attempt_id, 'error', reason,
                    ready=False, outcome='launch_failed', state=state_name,
                    pid=None, resumed=True)
                if isinstance(settled, dict):
                    return _ack_result(settled)
                raise
            outcome = services.attempt_start_outcome(rdir, attempt_id, proc=proc, deadline=deadline)
            if request_id:
                services.settle_restart_from_outcome(
                    rdir, request_id, attempt_id, outcome, proc, deadline=deadline)
            return {'kind': 'startup', 'run_id': args.run_id, 'stage': run.get('stage'),
                    'attempt_id': attempt_id, 'outcome': outcome, 'proc': proc,
                    'run_dir': rdir, 'resumed': True, 'request_id': request_id,
                    'runs_root': runs_root}
    finally:
        spawn_lock.release()
    if control_requested:
        return control_command(args, 'resume', deadline, services)
    return {'kind': 'noop'}
