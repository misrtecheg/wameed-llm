"""Windows-friendly CLI for managed Wameed-LLM training sessions.

Subcommands: start, list, status, watch, save, pause, resume, stop, result.
Run:  venv\\Scripts\\python.exe scripts\\training_session.py --help
تُدير هذه الأداة جلسات التدريب المُدارة: البدء، الحالة، المراقبة، الحفظ، الإيقاف المؤقت،
الاستئناف، الإيقاف الآمن، واسترجاع نتيجة الطلبات السابقة. لا تحتاج إلى منفذ شبكة أو خدمة نظام.
Blocking control commands use one bounded monotonic --timeout. Unresolved outcomes exit 13
with a machine-readable JSON payload and never cancel the queued request.
Worker launch, readiness, handoff and command orchestration are owned by
wameed.runtime.sessions.worker; this entrypoint keeps argument parsing, rendering,
error-to-exit handling and lazy heavyweight validation/device adapters.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from trainer import session_manager as sm  # noqa: E402
from wameed.runtime.sessions import worker as _worker  # noqa: E402

SYNTHETIC_PRETRAIN_PREFIXES = _worker.SYNTHETIC_PRETRAIN_PREFIXES


def _emit(obj, code=0):
    sm.safe_print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))
    return code


def _timeout_arg(raw):
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('--timeout must be a finite number')
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError('--timeout must be finite / يجب أن تكون المهلة منتهية')
    return val


def _deadline(args):
    raw = getattr(args, 'timeout', 120.0)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise sm.SessionError('--timeout must be a finite number / مهلة غير صالحة', 2)
    if not math.isfinite(val):
        raise sm.SessionError('--timeout must be finite / يجب أن تكون المهلة منتهية', 2)
    return time.monotonic() + max(0.0, val)


def _retrieve_command(run_id, request_id, runs_root=None):
    cmd = 'training_session.py result %s %s' % (run_id, request_id)
    if runs_root:
        cmd += ' --runs-root "%s"' % runs_root
    return cmd


def _unresolved_payload(run_id, request_id, command, attempt_id, last_ack=None, reason=None,
                        runs_root=None):
    ack = last_ack if isinstance(last_ack, dict) else None
    payload = {
        'schema': sm.ACK_SCHEMA, 'run_id': run_id, 'request_id': request_id,
        'command': command, 'target_attempt': attempt_id, 'attempt_id': attempt_id,
        'status': 'unresolved', 'unresolved': True,
        'ack_status': ack.get('status') if ack else 'pending',
        'reason': reason or ('timed out waiting for a terminal acknowledgement; '
                             'the queued request was not cancelled and can be retrieved with result / '
                             'انتهت المهلة دون إقرار نهائي والطلب ما زال قائمًا'),
        'retrieve': _retrieve_command(run_id, request_id, runs_root),
    }
    if ack:
        for key in ('epoch', 'batch', 'while', 'save'):
            if key in ack:
                payload[key] = ack[key]
    return payload


def _emit_startup_outcome(run_id, stage, attempt_id, outcome, proc, run_dir, extra=None):
    extra = dict(extra or {})
    status = outcome.get('status') if isinstance(outcome.get('status'), dict) else {}
    pid = status.get('pid') or (proc.pid if proc is not None else None)
    if outcome.get('ready'):
        payload = {
            'run_id': run_id, 'stage': stage, 'state': outcome.get('state'),
            'attempt_id': attempt_id, 'ready': True, 'outcome': outcome.get('outcome'),
            'pid': pid, 'run_dir': run_dir,
        }
        payload.update(extra)
        return _emit(payload, 0)
    if outcome.get('outcome') == 'unresolved':
        payload = {
            'run_id': run_id, 'stage': stage, 'state': outcome.get('state'),
            'attempt_id': attempt_id, 'ready': False, 'status': 'unresolved',
            'unresolved': True, 'outcome': 'unresolved', 'request_id': None,
            'pid': pid, 'run_dir': run_dir,
            'reason': outcome.get('reason') or 'startup evidence unresolved within deadline',
        }
        payload.update(extra)
        return _emit(payload, sm.UNRESOLVED_EXIT)
    tail = sm.tail_log(run_dir)
    detail = outcome.get('error') or outcome.get('reason') or 'startup failed'
    rc = outcome.get('returncode')
    summary = 'trainer %s before becoming ready (outcome=%s, state=%s, attempt=%s, rc=%s): %s' % (
        'failed' if outcome.get('outcome') == 'failed' else 'exited',
        outcome.get('outcome'), outcome.get('state'), attempt_id, rc, detail)
    if tail:
        summary += '\n' + tail
    raise sm.SessionError(summary, 1)


def _emit_ack(ack):
    return _emit(ack, 0 if ack.get('status') == 'applied' else 1)


def _render_watch(status, as_json):
    if as_json:
        return json.dumps(status, ensure_ascii=False, sort_keys=True)
    return sm.ManagedSession.render_progress(status)


def _emit_watch_line(line):
    sm.safe_print(line + '\n', sys.stdout)


def _startup_extra(result):
    if not result.get('resumed'):
        return None
    extra = {'resumed': True, 'command': 'resume'}
    if result.get('request_id'):
        extra.update({
            'request_id': result['request_id'],
            'target_attempt': result['attempt_id'],
            'retrieve': _retrieve_command(result['run_id'], result['request_id'],
                                          result.get('runs_root')),
        })
    return extra


def _render_worker_result(result):
    kind = result.get('kind')
    if kind == 'ack':
        return _emit_ack(result['ack'])
    if kind == 'unresolved':
        return _emit(
            _unresolved_payload(result['run_id'], result['request_id'],
                                result['command'], result['attempt_id'],
                                last_ack=result.get('last_ack'),
                                reason=result.get('reason'),
                                runs_root=result.get('runs_root')),
            sm.UNRESOLVED_EXIT)
    if kind == 'startup':
        return _emit_startup_outcome(
            result['run_id'], result['stage'], result['attempt_id'],
            result['outcome'], result['proc'], result['run_dir'],
            extra=_startup_extra(result))
    return 0


def _add_runs_root(p):
    p.add_argument('--runs-root', '--runs_root', dest='runs_root_sub', default=None,
                   help='managed runs directory (default: <repo>/runs) / مجلد التشغيل')


def _add_common_trainer_options(p, stage):
    p.add_argument('--run-id', '--run_id', dest='run_id', default=None,
                   help='optional explicit run id / معرّف تشغيل اختياري')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=None)
    p.add_argument('--learning-rate', '--learning_rate', dest='learning_rate', type=float, default=None)
    p.add_argument('--warmup-ratio', '--warmup_ratio', dest='warmup_ratio', type=float, default=None)
    p.add_argument('--device', default=None)
    p.add_argument('--dtype', default=None)
    p.add_argument('--num-workers', '--num_workers', dest='num_workers', type=int, default=None)
    p.add_argument('--accumulation-steps', '--accumulation_steps', dest='accumulation_steps',
                   type=int, default=None)
    p.add_argument('--grad-clip', '--grad_clip', dest='grad_clip', type=float, default=None)
    p.add_argument('--log-interval', '--log_interval', dest='log_interval', type=int, default=None)
    p.add_argument('--save-interval', '--save_interval', dest='save_interval', type=int, default=None)
    p.add_argument('--hidden-size', '--hidden_size', dest='hidden_size', type=int, default=None)
    p.add_argument('--num-hidden-layers', '--num_hidden_layers', dest='num_hidden_layers',
                   type=int, default=None)
    p.add_argument('--max-seq-len', '--max_seq_len', dest='max_seq_len', type=int, default=None)
    p.add_argument('--use-moe', '--use_moe', dest='use_moe', type=int, choices=[0, 1], default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--data-path', '--data_path', dest='data_path', default=None)
    p.add_argument('--tokenizer-json', '--tokenizer_json', dest='tokenizer_json', default=None)
    p.add_argument('--tokenizer-path', '--tokenizer_path', dest='tokenizer_path', default=None)
    p.add_argument('--save-weight', '--save_weight', dest='save_weight', default=None)
    p.add_argument('--use-compile', '--use_compile', dest='use_compile', type=int,
                   choices=[0, 1], default=None)
    p.add_argument('--use-wandb', '--use_wandb', dest='use_wandb', action='store_true',
                   default=None)
    p.add_argument('--wandb-project', '--wandb_project', dest='wandb_project', default=None)
    p.add_argument('--from-weight', '--from_weight', dest='from_weight', default=None)
    p.add_argument('--allow-legacy-base', '--allow_legacy_base', dest='allow_legacy_base',
                   type=int, choices=[0, 1], default=None)
    p.add_argument('--legacy-base-sha256', '--legacy_base_sha256', dest='legacy_base_sha256',
                   default=None)
    p.add_argument('--val-data-path', '--val_data_path', '--validation-data-path',
                   '--validation_data_path', dest='val_data_path', default=None,
                   help='optional independent validation jsonl file / ملف تحقق مستقل اختياري')
    p.add_argument('--eval-interval', '--eval_interval', dest='eval_interval', type=int,
                   default=None, help='validation evaluation interval in batches (0=final only)')
    if stage == 'full_sft':
        p.add_argument('--base-dir', '--base_dir', dest='base_dir', default=None)
        p.add_argument('--base-run', '--base_run', dest='base_run', default=None,
                       help='explicit verified pretraining run id used as SFT base')


def _base_validation(runs_root, stage, values, explicit=None):
    """Validate and resolve base selection using the existing certified-record gates."""
    from trainer import trainer_utils as tu
    selection = None
    if stage == 'pretrain':
        fw = values.get('from_weight') or 'none'
        values['from_weight'] = fw
        if fw != 'none':
            if values.get('from_weight') in SYNTHETIC_PRETRAIN_PREFIXES:
                raise sm.SessionError('managed pretraining cannot start from synthetic weight %r' % fw, 2)
        return None
    base_run = values.pop('base_run', None)
    fw = values.get('from_weight')
    if base_run:
        base_dir_run = sm.run_path(runs_root, base_run)
        brun = sm.load_run(runs_root, base_run)
        if brun.get('stage') != 'pretrain':
            raise sm.SessionError('--base-run %s is not a pretraining run / تشغيل الأساس ليس تدريبًا مسبقًا' % base_run, 2)
        bopts = brun.get('trainer_options') or {}
        explicit = explicit or {}
        # Infer matching shape/tokenizer settings from the verified base run unless the
        # operator passed an explicit conflicting override, which is always rejected.
        for key in ('hidden_size', 'num_hidden_layers', 'use_moe', 'tokenizer_json', 'tokenizer_path'):
            ex = explicit.get(key)
            base_val = bopts.get(key)
            if key == 'use_moe':
                base_val = 0 if base_val is None else int(base_val)
            if ex is None:
                if base_val is not None:
                    values[key] = base_val
                continue
            if key in ('tokenizer_json', 'tokenizer_path'):
                try:
                    ex_cmp = sm.canonical_path(ex, repo_root=ROOT)
                    base_cmp = sm.canonical_path(base_val, repo_root=ROOT) if base_val else None
                except Exception:
                    ex_cmp, base_cmp = ex, base_val
                same = base_cmp is not None and os.path.normcase(ex_cmp) == os.path.normcase(base_cmp)
            elif key == 'use_moe':
                same = int(ex) == int(base_val if base_val is not None else 0)
            else:
                same = ex == base_val
            if not same:
                raise sm.SessionError('--%s override conflicts with --base-run %s frozen settings / تعارض إعدادات الأساس'
                                      % (key.replace('_', '-'), base_run), 2)
        if values.get('hidden_size') != bopts.get('hidden_size') or \
                values.get('use_moe', 0) != bopts.get('use_moe', 0) or \
                values.get('num_hidden_layers') != bopts.get('num_hidden_layers'):
            raise sm.SessionError('SFT --base-run %s shape does not match the selected base / أبعاد النموذج لا تطابق الأساس' % base_run, 2)
        base_weight_name = bopts.get('save_weight')
        base_dir = os.path.join(base_dir_run, 'exports')
        weight_path = tu.resolve_weight_path(base_dir, base_weight_name,
                                             bopts.get('hidden_size'), bool(bopts.get('use_moe')))
        rr = tu.inspect_completion_record(weight_path, expected_stage='pretrain')
        if not rr.ok:
            raise sm.SessionError('--base-run %s is not a verified completed pretraining output: %s'
                                  % (base_run, rr.reason), 8)
        if fw not in (None, base_weight_name):
            raise sm.SessionError('conflicting --from-weight %r and --base-run %s / تعارض اختيار الأساس'
                                  % (fw, base_run), 2)
        values['from_weight'] = base_weight_name
        values['base_dir'] = base_dir
        selection = {
            'kind': 'managed_run', 'run_id': base_run, 'stage': 'pretrain',
            'weight_path': weight_path, 'weight_sha256': rr.selection.weight_sha256,
            'resume_path': rr.selection.resume_path, 'resume_sha256': rr.selection.resume_sha256,
            'gid': rr.selection.gid, 'record_session_id': rr.record.get('session_id'),
            'tokenizer_identity_sha256': (rr.record.get('run_meta') or {}).get('tokenizer_identity_sha256'),
        }
        return selection
    if fw is None:
        raise sm.SessionError('managed SFT start requires explicit --base-run or --from-weight (use --from-weight none for scratch) / '
                              'يجب تحديد وزن الأساس صراحةً', 2)
    if fw in SYNTHETIC_PRETRAIN_PREFIXES or fw == 'pretrain':
        raise sm.SessionError('SFT cannot start from synthetic pretraining weight %r / لا يُستخدم وزن المتن الصناعي' % fw, 2)
    if fw == 'none':
        return selection
    base_dir = values.get('base_dir') or sm.canonical_path('../out')
    weight_path = tu.resolve_weight_path(base_dir, fw, values.get('hidden_size'),
                                         bool(values.get('use_moe')))
    if os.path.basename(weight_path) in ('pretrain_384.pth', 'pretrain_256.pth', 'pretrain_128.pth'):
        raise sm.SessionError('SFT cannot start from synthetic base weight %s / وزن صناعي مرفوض' % weight_path, 2)
    if not os.path.exists(weight_path):
        raise sm.SessionError('SFT base weight does not exist: %s / وزن الأساس غير موجود' % weight_path, 2)
    rr = tu.inspect_completion_record(weight_path, expected_stage='pretrain')
    if rr.ok:
        selection = {'kind': 'weight', 'stage': 'pretrain', 'weight_path': weight_path,
                     'weight_sha256': rr.selection.weight_sha256,
                     'resume_path': rr.selection.resume_path,
                     'resume_sha256': rr.selection.resume_sha256,
                     'gid': rr.selection.gid,
                     'record_session_id': rr.record.get('session_id'),
                     'tokenizer_identity_sha256': (rr.record.get('run_meta') or {}).get('tokenizer_identity_sha256')}
        return selection
    if rr.state != 'absent':
        raise sm.SessionError('SFT base has an invalid completion record (%s) / سجل الأساس غير صالح' % rr.reason, 8)
    if os.path.exists(tu._ref_path(weight_path)):
        raise sm.SessionError('SFT base has a generation reference but no completion record / مخرج أساس غير مكتمل', 8)
    if int(values.get('allow_legacy_base') or 0) != 1:
        raise sm.SessionError('SFT base has no completion record; pass --allow-legacy-base 1 with --legacy-base-sha256 / '
                              'الأساس غير موثّق', 8)
    supplied = (values.get('legacy_base_sha256') or '').strip().lower()
    if not supplied:
        raise sm.SessionError('legacy base import requires --legacy-base-sha256 / دليل المشغّل مفقود', 8)
    actual = sm.sha256_file(weight_path)
    if supplied != actual:
        raise sm.SessionError('legacy base digest mismatch / عدم تطابق بصمة الوزن القديم', 8)
    selection = {'kind': 'legacy', 'stage': 'pretrain', 'weight_path': weight_path,
                 'weight_sha256': actual, 'legacy': True}
    return selection


def _validate_validation_data(data_path, val_path):
    """Reject the training file itself, identical content, held-out inputs and overlap."""
    if not val_path:
        return None
    if not os.path.isfile(val_path):
        raise sm.SessionError('validation file does not exist: %s / ملف التحقق غير موجود' % val_path, 2)
    from trainer.validation import check_validation_data
    try:
        identity = check_validation_data(data_path, val_path)
    except ValueError as exc:
        raise sm.SessionError(str(exc), 2)
    return identity


def _assert_training_split(data_path):
    """Keep the existing dataset split guard lazy at the entrypoint."""
    from dataset.lm_dataset import assert_training_split
    try:
        assert_training_split(data_path)
    except ValueError as exc:
        raise sm.SessionError(str(exc), 2)


def _torch_cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


class _LateClock:
    """Late-bound view of the CLI's active time seam."""

    def monotonic(self):
        return time.monotonic()

    def time(self):
        return time.time()

    def sleep(self, seconds):
        return time.sleep(seconds)


class _LateOS:
    """Late-bound view of the session manager's active OS seam."""

    def __getattr__(self, name):
        return getattr(sm.os, name)


class _LateSubprocess:
    """Late-bound view of the session manager's active subprocess seam."""

    def __getattr__(self, name):
        return getattr(sm.subprocess, name)


def _worker_services():
    """Bind active CLI/session-manager seams and lazy adapters for worker commands."""
    return _worker.WorkerServices(
        clock=_LateClock(), os_module=_LateOS(), subprocess_module=_LateSubprocess(),
        repo_root=ROOT,
        stale_threshold=lambda: sm.ManagedSession.STALE_THRESHOLD,
        read_json=lambda path, default=None: sm.read_json(path, default),
        lock_probe=lambda path: sm.lock_probe(path),
        run_layout=lambda run_dir: sm.run_layout(run_dir),
        canonical_path=lambda value, must_exist=False, repo_root=None: sm.canonical_path(
            value, must_exist=must_exist, repo_root=repo_root),
        runs_root_path=lambda path=None: sm.runs_root_path(path),
        run_path=lambda runs_root, run_id: sm.run_path(runs_root, run_id),
        new_run_id=lambda: sm.new_run_id(),
        validate_run_id=lambda run_id: sm.validate_run_id(run_id),
        validate_request_id=lambda request_id: sm.validate_request_id(request_id),
        new_attempt_id=lambda: sm.new_attempt_id(),
        file_identity=lambda path: sm.file_identity(path),
        directory_identity=lambda path: sm.directory_identity(path),
        count_data_rows=lambda path: sm.count_data_rows(path),
        sha256_file=lambda path: sm.sha256_file(path),
        create_initial_run=lambda runs_root, run_payload, run_id=None, initial_status=None: (
            sm.create_initial_run(runs_root, run_payload, run_id=run_id,
                                  initial_status=initial_status)),
        load_run=lambda runs_root, run_id: sm.load_run(runs_root, run_id),
        load_status=lambda runs_root, run_id: sm.load_status(runs_root, run_id),
        list_runs=lambda runs_root=None: sm.list_runs(runs_root),
        run_lock=lambda path: sm.RunLock(path),
        spawn_trainer=lambda run, attempt_id, resume=False, extra_env=None: (
            sm.spawn_trainer(run, attempt_id, resume=resume, extra_env=extra_env)),
        attempt_start_outcome=lambda run_dir, attempt_id, proc=None, timeout=30.0, poll=0.05,
        deadline=None: sm.attempt_start_outcome(
            run_dir, attempt_id, proc=proc, timeout=timeout, poll=poll, deadline=deadline),
        create_request=lambda run_dir, run_id, command, target_attempt, request_id=None,
        extra=None, deadline=None: sm.create_request(
            run_dir, run_id, command, target_attempt, request_id=request_id,
            extra=extra, deadline=deadline),
        wait_existing_request=lambda rdir, run_id, request_id, command, deadline: (
            sm.wait_existing_request(rdir, run_id, request_id, command, deadline)),
        wait_for_terminal_ack=lambda rdir, request_id, deadline: (
            sm.wait_for_terminal_ack(rdir, request_id, deadline)),
        read_resume_operation=lambda rdir, run_id, request_id: (
            sm.read_resume_operation(rdir, run_id, request_id)),
        reserve_restart_request=lambda rdir, run_id, request_id, target_attempt,
        previous_attempt=None, deadline=None: sm.reserve_restart_request(
            rdir, run_id, request_id, target_attempt,
            previous_attempt=previous_attempt, deadline=deadline),
        settle_restart_request=lambda rdir, request_id, target_attempt, status, reason='',
        **fields: sm.settle_restart_request(
            rdir, request_id, target_attempt, status, reason, **fields),
        settle_restart_from_outcome=lambda rdir, request_id, attempt_id, outcome,
        proc=None, deadline=None: sm.settle_restart_from_outcome(
            rdir, request_id, attempt_id, outcome, proc, deadline=deadline),
        resolve_existing_resume=lambda rdir, run_id, request_id, op, deadline, probe: (
            sm.resolve_existing_resume(rdir, run_id, request_id, op, deadline, probe)),
        retrieve_result=lambda rdir, run_id, request_id, deadline, probe=None: (
            sm.retrieve_result(rdir, run_id, request_id, deadline, probe)),
        base_validation=_base_validation,
        validate_validation_data=_validate_validation_data,
        assert_training_split=_assert_training_split,
        cuda_available=_torch_cuda_available,
    )


def cmd_start(args):
    deadline = _deadline(args)
    result = _worker.start_command(args, deadline, _worker_services())
    return _render_worker_result(result)


def cmd_list(args):
    return _emit(_worker.list_command(args, _worker_services()), 0)


def cmd_status(args):
    return _emit(_worker.status_command(args, _worker_services()), 0)


def cmd_watch(args):
    return _worker.watch_command(args, _worker_services(),
                                 _render_watch, _emit_watch_line)


def cmd_control(args, command, deadline=None):
    if deadline is None:
        deadline = _deadline(args)
    result = _worker.control_command(args, command, deadline, _worker_services())
    return _render_worker_result(result)


def cmd_result(args):
    deadline = _deadline(args)
    result = _worker.result_command(args, deadline, _worker_services())
    return _render_worker_result(result)


def cmd_resume(args):
    deadline = _deadline(args)
    result = _worker.resume_command(args, deadline, _worker_services())
    return _render_worker_result(result)


def build_parser():
    p = argparse.ArgumentParser(
        prog='training_session.py',
        description='Managed training sessions for Wameed-LLM '
                    '(start/list/status/watch/save/pause/resume/stop/result) / '
                    'إدارة جلسات التدريب')
    p.add_argument('--runs-root', '--runs_root', dest='runs_root', default=None,
                   help='managed runs directory (default <repo>/runs)')
    sub = p.add_subparsers(dest='action', required=True)

    sp = sub.add_parser('start', help='start a new managed training run / بدء تشغيل مُدار')
    _add_runs_root(sp)
    sp.add_argument('--stage', required=True, choices=['pretrain', 'full_sft'],
                    help='explicit training stage / مرحلة التدريب صراحةً')
    _add_common_trainer_options(sp, 'both')
    # SFT-only options are accepted on pretrain too but rejected if used there.
    sp.add_argument('--base-dir', '--base_dir', dest='base_dir', default=None)
    sp.add_argument('--base-run', '--base_run', dest='base_run', default=None)
    sp.add_argument('--timeout', type=_timeout_arg, default=120.0,
                    help='single bounded startup evidence deadline in seconds / مهلة إثبات البدء')
    sp.set_defaults(func=cmd_start)

    sp = sub.add_parser('list', help='list managed runs / قائمة التشغيلات')
    _add_runs_root(sp)
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser('status', help='machine-readable run status / حالة التشغيل')
    _add_runs_root(sp)
    sp.add_argument('run_id')
    sp.add_argument('--json', action='store_true', default=True)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser('watch', help='watch live progress (closing leaves trainer running) / مراقبة التقدم')
    _add_runs_root(sp)
    sp.add_argument('run_id')
    sp.add_argument('--interval', type=float, default=0.5)
    sp.add_argument('--json', action='store_true')
    sp.set_defaults(func=cmd_watch)

    for command in ('save', 'pause', 'stop'):
        sp = sub.add_parser(command, help='request cooperative %s / طلب %s' % (command, command))
        _add_runs_root(sp)
        sp.add_argument('run_id')
        sp.add_argument('--request-id', '--request_id', dest='request_id', default=None)
        sp.add_argument('--timeout', type=_timeout_arg, default=120.0)
        sp.set_defaults(func=cmd_control, control_command=command)

    sp = sub.add_parser('resume', help='resume a paused run in memory or restart a stopped/interrupted run '
                                      '/ استئناف تشغيل متوقف أو منقطع')
    _add_runs_root(sp)
    sp.add_argument('run_id')
    sp.add_argument('--request-id', '--request_id', dest='request_id', default=None)
    sp.add_argument('--timeout', type=_timeout_arg, default=120.0)
    sp.set_defaults(func=cmd_resume)

    sp = sub.add_parser('result', help='retrieve the eventual outcome of a submitted request without '
                                      'reissuing it / استرجاع نتيجة طلب سابق دون إعادة إرساله')
    _add_runs_root(sp)
    sp.add_argument('run_id')
    sp.add_argument('request_id')
    sp.add_argument('--timeout', type=_timeout_arg, default=120.0)
    sp.set_defaults(func=cmd_result)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.func is cmd_control:
            return args.func(args, args.control_command)
        return args.func(args) or 0
    except sm.AdmissionExpired as exc:
        return _emit(exc.payload, exc.code)
    except sm.SessionError as exc:
        sm.safe_print('ERROR: ' + exc.msg)
        return exc.code
    except Exception as exc:
        sm.safe_print('ERROR: %s: %s' % (type(exc).__name__, exc))
        return 1


if __name__ == '__main__':
    sys.exit(main())
