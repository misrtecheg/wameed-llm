"""Windows-friendly CLI for managed Wameed-LLM training sessions.

Subcommands: start, list, status, watch, save, pause, resume, stop, result.
Run:  venv\\Scripts\\python.exe scripts\\training_session.py --help
تُدير هذه الأداة جلسات التدريب المُدارة: البدء، الحالة، المراقبة، الحفظ، الإيقاف المؤقت،
الاستئناف، الإيقاف الآمن، واسترجاع نتيجة الطلبات السابقة. لا تحتاج إلى منفذ شبكة أو خدمة نظام.
Blocking control commands use one bounded monotonic --timeout. Unresolved outcomes exit 13
with a machine-readable JSON payload and never cancel the queued request.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from trainer import session_manager as sm  # noqa: E402

SYNTHETIC_PRETRAIN_PREFIXES = ('pretrain', 'pretrain_384', 'pretrain_256', 'pretrain_128')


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


def _resolve_runs_root(args):
    return sm.runs_root_path(getattr(args, 'runs_root_sub', None) or getattr(args, 'runs_root', None))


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


def _validate_positive(values, names):
    for name in names:
        val = values.get(name)
        if val is None:
            continue
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise sm.SessionError('--%s must be a positive integer / يجب أن تكون قيمة %s موجبة'
                                  % (name.replace('_', '-'), name), 2)


def _git_revision():
    try:
        r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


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


def _build_trainer_options(args, stage, runs_root, run_dir, run_id):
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
    v['device'] = ('cuda:0' if _torch_cuda_available() else 'cpu') if v['device'] is None else v['device']
    v['dtype'] = 'bfloat16' if v['dtype'] is None else v['dtype']
    v['num_workers'] = (0 if os.name == 'nt' else 8) if v['num_workers'] is None else v['num_workers']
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
            raise sm.SessionError('managed pretraining must use a distinct real-corpus prefix such as pretrain_real / '
                                  'استخدم بادئة pretrain_real', 2)
    return v


def _torch_cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _canonicalize_options(v, stage, run_dir):
    path_keys = ('data_path', 'tokenizer_json', 'tokenizer_path', 'base_dir', 'val_data_path')
    for key in path_keys:
        if v.get(key):
            v[key] = sm.canonical_path(v[key], must_exist=(key != 'val_data_path'),
                                       repo_root=ROOT)
            if key == 'val_data_path' and not os.path.exists(v[key]):
                raise sm.SessionError('validation file does not exist: %s / ملف التحقق غير موجود' % v[key], 2)
    if stage == 'full_sft' and not v.get('base_dir'):
        v['base_dir'] = sm.canonical_path('../out', repo_root=ROOT)
    elif v.get('base_dir'):
        v['base_dir'] = sm.canonical_path(v['base_dir'], repo_root=ROOT)
    v['save_dir'] = os.path.join(run_dir, 'exports')
    v['resume_dir'] = os.path.join(run_dir, 'checkpoints')
    v['from_resume'] = 0
    v['overwrite'] = 0
    return v


def cmd_start(args):
    deadline = _deadline(args)
    runs_root = _resolve_runs_root(args)
    stage = args.stage
    if int(os.environ.get('WORLD_SIZE') or 1) > 1:
        raise sm.SessionError('managed runs reject multi-rank distributed training before writing / '
                              'التدريب الموزع غير مدعوم في الجلسات المُدارة', 2)
    if stage == 'pretrain' and (getattr(args, 'base_run', None) or getattr(args, 'base_dir', None) is not None):
        raise sm.SessionError('--base-run/--base-dir are only valid for full_sft / خيار الأساس للتدريب الموجه فقط', 2)
    v = _build_trainer_options(args, stage, runs_root, '', args.run_id)
    if stage == 'pretrain':
        dp = str(v.get('data_path') or '')
        if 't2t_mini' in os.path.basename(dp).casefold():
            raise sm.SessionError('managed pretraining uses the real corpus; the synthetic sentence file is not accepted / '
                                  'بيانات المتن الصناعي مرفوضة', 2)
    _validate_positive(v, ('save_interval', 'log_interval', 'batch_size', 'accumulation_steps'))
    if v.get('eval_interval') is not None and v['eval_interval'] < 0:
        raise sm.SessionError('--eval-interval must be >= 0', 2)
    # Strip stage-specific-only key before putting base_run into trainer options.
    raw = dict(v)
    run_id_preview = args.run_id or sm.new_run_id()
    sm.validate_run_id(run_id_preview)
    preview_dir = sm.run_path(runs_root, run_id_preview)
    raw = _canonicalize_options(raw, stage, preview_dir)
    explicit = {k: getattr(args, k, None) for k in
                ('hidden_size', 'num_hidden_layers', 'use_moe', 'tokenizer_json', 'tokenizer_path')}
    base_selection = _base_validation(runs_root, stage, raw, explicit=explicit)
    from trainer import trainer_utils as tu
    data_path = raw['data_path']
    if not os.path.isfile(data_path):
        raise sm.SessionError('training data does not exist: %s / بيانات التدريب غير موجودة' % data_path, 2)
    if stage == 'full_sft':
        from dataset.lm_dataset import assert_training_split
        try:
            assert_training_split(data_path)
        except ValueError as exc:
            raise sm.SessionError(str(exc), 2)
        if 'sft_t2t_mini' in os.path.basename(data_path):
            raise sm.SessionError('synthetic SFT file is reference only / ملف تدريب صناعي', 2)
    val_identity = _validate_validation_data(data_path, raw.get('val_data_path')) \
        if raw.get('val_data_path') else None
    rows = sm.count_data_rows(data_path)
    iters = max(1, (rows + int(raw['batch_size']) - 1) // int(raw['batch_size']))
    total_batches = int(raw['epochs']) * iters
    tok_json_id = sm.file_identity(raw['tokenizer_json'])
    tok_dir_path = raw['tokenizer_path']
    tok_dir_id = sm.directory_identity(tok_dir_path) if os.path.isdir(tok_dir_path) else None
    combined_tok = sm.file_identity(os.path.join(tok_dir_path, 'tokenizer.json')) \
        if os.path.isdir(tok_dir_path) else None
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
            'repo_root': ROOT, 'run_dir': preview_dir,
            'inputs': {
                'data_path': raw['data_path'],
                'tokenizer_json': raw['tokenizer_json'],
                'tokenizer_path': raw['tokenizer_path'],
                'base_dir': raw.get('base_dir'),
                'base_weight': (base_selection or {}).get('weight_path'),
                'val_data_path': raw.get('val_data_path'),
            },
            'outputs': {
                'exports_dir': os.path.join(preview_dir, 'exports'),
                'checkpoints_dir': os.path.join(preview_dir, 'checkpoints'),
                'logs_dir': os.path.join(preview_dir, 'logs'),
                'metrics_jsonl': os.path.join(preview_dir, 'metrics.jsonl'),
                'status_json': os.path.join(preview_dir, 'status.json'),
                'run_json': os.path.join(preview_dir, 'run.json'),
                'save_dir': os.path.join(preview_dir, 'exports'),
                'resume_dir': os.path.join(preview_dir, 'checkpoints'),
            },
        },
        'identities': {
            'data': {'path': data_path, 'sha256': sm.sha256_file(data_path),
                     'bytes': os.path.getsize(data_path), 'rows': rows},
            'tokenizer': {
                'tokenizer_json': tok_json_id,
                'tokenizer_path': tok_dir_id,
                'tokenizer_json_in_dir': combined_tok,
            },
            'validation': val_identity,
        },
        'base_selection': base_selection,
        'code_revision': _git_revision(),
    }
    run_id = raw.pop('_run_id', None) or run_id_preview
    run_id = sm.validate_run_id(run_id_preview)
    run_id, run_dir, run = sm.create_run(runs_root, run_payload, run_id=run_id)
    # Also store the real run_dir path if preview matched (it does for generated/explicit id).
    attempt_id = sm.new_attempt_id()
    status = {
        'schema': sm.STATUS_SCHEMA, 'run_id': run_id, 'stage': stage,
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
        'last_status_update': sm.utc_now_iso(), 'last_status_update_unix': time.time(),
        'active_elapsed_seconds': 0.0, 'processed_batches_total': 0,
    }
    sm.write_status(runs_root, run_id, status)
    lock = sm.RunLock(os.path.join(run_dir, 'control', 'spawn.lock'))
    lock.acquire()
    try:
        proc, log_path, cmd = sm.spawn_trainer(run, attempt_id, resume=False)
        outcome = sm.attempt_start_outcome(run_dir, attempt_id, proc=proc, deadline=deadline)
        return _emit_startup_outcome(run_id, stage, attempt_id, outcome, proc, run_dir)
    finally:
        lock.release()


def _status_payload(runs_root, run_id):
    run = sm.load_run(runs_root, run_id)
    status = sm.load_status(runs_root, run_id)
    now = time.time()
    last_unix = status.get('last_status_update_unix')
    age = round(now - float(last_unix), 3) if isinstance(last_unix, (int, float)) else None
    if status.get('state') in sm.ACTIVE_STATES and age is not None and age > sm.ManagedSession.STALE_THRESHOLD:
        status['stale'] = True
    status.setdefault('stale', False)
    status['run_json'] = {k: run.get(k) for k in ('stage', 'seed', 'plan', 'paths', 'base_selection', 'code_revision')}
    status['last_status_age_seconds'] = age
    return run, status


def cmd_status(args):
    runs_root = _resolve_runs_root(args)
    _run, status = _status_payload(runs_root, args.run_id)
    return _emit(status, 0)


def cmd_list(args):
    runs_root = _resolve_runs_root(args)
    return _emit({'runs': sm.list_runs(runs_root)}, 0)


def cmd_watch(args):
    runs_root = _resolve_runs_root(args)
    interval = max(0.05, float(args.interval))
    last = None
    try:
        while True:
            _run, status = _status_payload(runs_root, args.run_id)
            if args.json:
                line = json.dumps(status, ensure_ascii=False, sort_keys=True)
            else:
                line = sm.ManagedSession.render_progress(status)
            if line != last:
                sm.safe_print(line + '\n', sys.stdout)
                last = line
            if status.get('state') in sm.TERMINAL_STATES:
                return 0
            time.sleep(interval)
    except KeyboardInterrupt:
        # Closing watch must leave the trainer running and release nothing of its lock.
        return 0


def _emit_ack(ack):
    return _emit(ack, 0 if ack.get('status') == 'applied' else 1)


def _wait_existing_control(rdir, run_id, request_id, command, deadline, runs_root=None):
    """Handle a duplicate request id without issuing a second action.

    Returns (handled, exit_code).  A request id is bound to the run, command and
    recorded target attempt; reusing it for another command/run is refused and a
    retained id always returns its recorded outcome or pending evidence.
    """
    ack = sm.read_ack(rdir, request_id)
    req = sm.read_request(rdir, request_id)
    if not isinstance(ack, dict) and not isinstance(req, dict):
        return False, None
    cmd_seen = ack.get('command') if isinstance(ack, dict) else req.get('command')
    target_seen = (ack.get('target_attempt') if isinstance(ack, dict)
                   else req.get('target_attempt'))
    if cmd_seen != command or (isinstance(req, dict) and req.get('run_id') != run_id) \
            or (isinstance(ack, dict) and ack.get('run_id') not in (None, run_id)):
        raise sm.SessionError(
            'request id %s was already used for another command/run / معرف الطلب مستخدم سابقًا'
            % request_id, 2)
    if isinstance(ack, dict) and ack.get('status') in sm.TERMINAL_ACK_STATUSES:
        return True, _emit_ack(ack)
    terminal = sm.wait_for_terminal_ack(rdir, request_id, deadline)
    if isinstance(terminal, dict) and terminal.get('status') in sm.TERMINAL_ACK_STATUSES:
        return True, _emit_ack(terminal)
    last = terminal if isinstance(terminal, dict) else (ack if isinstance(ack, dict) else None)
    return True, _emit(
        _unresolved_payload(run_id, request_id, command, target_seen, last_ack=last,
                            runs_root=runs_root),
        sm.UNRESOLVED_EXIT)


def _read_resume_operation(rdir, run_id, request_id):
    """Return an already-bound resume operation for request_id, or None."""
    ack = sm.read_ack(rdir, request_id)
    req = sm.read_request(rdir, request_id)
    if not isinstance(ack, dict) and not isinstance(req, dict):
        return None
    cmd_seen = ack.get('command') if isinstance(ack, dict) else req.get('command')
    if cmd_seen != 'resume':
        raise sm.SessionError(
            'request id %s was already used for command %r; cannot resume / '
            'معرف الطلب مستخدم سابقًا' % (request_id, cmd_seen), 2)
    if isinstance(req, dict) and req.get('run_id') != run_id:
        raise sm.SessionError(
            'request id %s belongs to another run / معرف الطلب لتشغيل آخر' % request_id, 2)
    if isinstance(ack, dict) and ack.get('run_id') not in (None, run_id):
        raise sm.SessionError(
            'request id %s belongs to another run / معرف الطلب لتشغيل آخر' % request_id, 2)
    target = (ack.get('target_attempt') if isinstance(ack, dict) else None) or \
        (req.get('target_attempt') if isinstance(req, dict) else None)
    if not isinstance(target, str) or not target:
        raise sm.SessionError(
            'request id %s has no bound attempt / معرف الطلب بلا محاولة مرتبطة' % request_id, 2)
    operation = ((ack.get('operation') if isinstance(ack, dict) else None) or
                 (req.get('operation') if isinstance(req, dict) else None))
    return {'ack': ack if isinstance(ack, dict) else None,
            'req': req if isinstance(req, dict) else None,
            'target_attempt': target, 'restart': operation == sm.RESTART_OPERATION}


def _settle_restart_from_outcome(rdir, request_id, attempt_id, outcome, proc=None,
                                 deadline=None):
    """Persist the terminal outcome for a reserved restart, if it is terminal."""
    if outcome.get('ready'):
        status, reason = 'applied', ''
    elif outcome.get('outcome') == 'unresolved':
        return None
    else:
        status = 'error'
        reason = str(outcome.get('error') or outcome.get('reason') or
                     outcome.get('outcome') or 'startup failed')
    status_doc = outcome.get('status') if isinstance(outcome.get('status'), dict) else {}
    pid = status_doc.get('pid') or (proc.pid if proc is not None else None)
    return sm.settle_restart_request(
        rdir, request_id, attempt_id, status, reason,
        ready=status == 'applied', outcome=outcome.get('outcome'),
        state=outcome.get('state'), pid=pid, resumed=True, deadline=deadline)


def _wait_restart_operation(rdir, run_id, request_id, attempt_id, deadline, runs_root=None):
    """Resolve a reserved restart from recorded request/ack and attempt evidence."""
    while True:
        ack = sm.read_ack(rdir, request_id)
        if isinstance(ack, dict) and ack.get('status') in sm.TERMINAL_ACK_STATUSES:
            return _emit_ack(ack)
        outcome = sm.attempt_start_outcome(rdir, attempt_id, proc=None,
                                           deadline=time.monotonic())
        if outcome.get('ready') or outcome.get('outcome') in ('failed', 'stopped'):
            settled = _settle_restart_from_outcome(
                rdir, request_id, attempt_id, outcome, deadline=deadline)
            if isinstance(settled, dict):
                return _emit_ack(settled)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            last = ack if isinstance(ack, dict) else None
            return _emit(
                _unresolved_payload(
                    run_id, request_id, 'resume', attempt_id, last_ack=last,
                    reason='restart startup evidence unresolved; retry resume or result '
                           'with the same request id (no second worker was started) / '
                           'دليل بدء إعادة التشغيل غير محسوم ولم تبدأ عملية ثانية',
                    runs_root=runs_root),
                sm.UNRESOLVED_EXIT)
        time.sleep(min(0.05, remaining))


def _resolve_existing_resume(rdir, run_id, request_id, op, deadline, runs_root=None):
    ack = op['ack']
    target = op['target_attempt']
    if isinstance(ack, dict) and ack.get('status') in sm.TERMINAL_ACK_STATUSES:
        return _emit_ack(ack)
    if op['restart']:
        return _wait_restart_operation(rdir, run_id, request_id, target, deadline, runs_root)
    terminal = sm.wait_for_terminal_ack(rdir, request_id, deadline)
    if isinstance(terminal, dict) and terminal.get('status') in sm.TERMINAL_ACK_STATUSES:
        return _emit_ack(terminal)
    last = terminal if isinstance(terminal, dict) else (ack if isinstance(ack, dict) else None)
    return _emit(
        _unresolved_payload(run_id, request_id, 'resume', target, last_ack=last,
                            runs_root=runs_root),
        sm.UNRESOLVED_EXIT)


def cmd_control(args, command, deadline=None):
    if deadline is None:
        deadline = _deadline(args)
    runs_root = _resolve_runs_root(args)
    sm.load_run(runs_root, args.run_id)
    rdir = sm.run_path(runs_root, args.run_id)
    status = sm.load_status(runs_root, args.run_id)
    attempt = status.get('attempt_id')
    request_id = getattr(args, 'request_id', None)
    if request_id:
        sm.validate_request_id(request_id)
        handled, code = _wait_existing_control(
            rdir, args.run_id, request_id, command, deadline, runs_root)
        if handled:
            return code
    if status.get('state') not in ('running', 'paused'):
        raise sm.SessionError('run %s is %s; cannot %s / لا يمكن تنفيذ الأمر في الحالة %s'
                              % (args.run_id, status.get('state'), command, status.get('state')), 2)
    if not attempt:
        raise sm.SessionError('run %s has no live attempt / لا توجد محاولة حية' % args.run_id, 2)
    if time.monotonic() >= deadline:
        raise sm.AdmissionExpired(run_id=args.run_id, command=command,
                                  request_id=request_id, target_attempt=attempt)
    try:
        req = sm.create_request(rdir, args.run_id, command, attempt, request_id=request_id,
                                deadline=deadline)
    except sm.SessionError as exc:
        if request_id and exc.code == 2:
            # A concurrent submission may have created the same id first.
            handled, code = _wait_existing_control(
                rdir, args.run_id, request_id, command, deadline, runs_root)
            if handled:
                return code
        raise
    ack = sm.wait_for_terminal_ack(rdir, req['request_id'], deadline)
    if isinstance(ack, dict) and ack.get('status') in sm.TERMINAL_ACK_STATUSES:
        return _emit_ack(ack)
    return _emit(
        _unresolved_payload(args.run_id, req['request_id'], command, attempt, last_ack=ack,
                            runs_root=runs_root),
        sm.UNRESOLVED_EXIT)


def cmd_result(args):
    deadline = _deadline(args)
    runs_root = _resolve_runs_root(args)
    sm.load_run(runs_root, args.run_id)
    rdir = sm.run_path(runs_root, args.run_id)
    sm.validate_request_id(args.request_id)
    ack = sm.read_ack(rdir, args.request_id)
    req = sm.read_request(rdir, args.request_id)
    if not isinstance(ack, dict) and not isinstance(req, dict):
        raise sm.SessionError('no request with id %s for run %s / لا يوجد طلب بهذا المعرف'
                              % (args.request_id, args.run_id), 2)
    command = (ack or {}).get('command') or (req or {}).get('command')
    attempt = (ack or {}).get('target_attempt') or (req or {}).get('target_attempt')
    operation = (ack or {}).get('operation') or (req or {}).get('operation')
    if isinstance(ack, dict) and ack.get('status') in sm.TERMINAL_ACK_STATUSES:
        return _emit_ack(ack)
    if operation == sm.RESTART_OPERATION and isinstance(attempt, str) and attempt:
        return _wait_restart_operation(rdir, args.run_id, args.request_id,
                                       attempt, deadline, runs_root)
    terminal = sm.wait_for_terminal_ack(rdir, args.request_id, deadline)
    if isinstance(terminal, dict) and terminal.get('status') in sm.TERMINAL_ACK_STATUSES:
        return _emit_ack(terminal)
    last = terminal if isinstance(terminal, dict) else (ack if isinstance(ack, dict) else None)
    return _emit(
        _unresolved_payload(args.run_id, args.request_id, command, attempt, last_ack=last,
                            runs_root=runs_root),
        sm.UNRESOLVED_EXIT)


def cmd_resume(args):
    deadline = _deadline(args)
    runs_root = _resolve_runs_root(args)
    if int(os.environ.get('WORLD_SIZE') or 1) > 1:
        raise sm.SessionError('managed runs reject multi-rank distributed resume before writing / '
                              'الاستئناف الموزّع غير مدعوم في الجلسات المُدارة', 2)
    request_id = getattr(args, 'request_id', None)
    if request_id:
        sm.validate_request_id(request_id)
    run = sm.load_run(runs_root, args.run_id)
    rdir = sm.run_path(runs_root, args.run_id)
    if request_id:
        op = _read_resume_operation(rdir, args.run_id, request_id)
        if op:
            return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                            deadline, runs_root)
    if time.monotonic() >= deadline:
        raise sm.AdmissionExpired(run_id=args.run_id, command='resume',
                                  request_id=request_id, target_attempt=None)
    # Serialise spawn decisions with a short-lived spawn lock.
    spawn_lock = sm.RunLock(os.path.join(rdir, 'control', 'spawn.lock'))
    acquired = spawn_lock.acquire()
    if not acquired and request_id:
        # Allow a concurrent same-id submission to finish its durable reservation, then
        # resolve that operation instead of spawning a duplicate or failing spuriously.
        while not acquired and time.monotonic() < deadline:
            op = _read_resume_operation(rdir, args.run_id, request_id)
            if op:
                return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                                deadline, runs_root)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.01, remaining))
            acquired = spawn_lock.acquire()
        if not acquired and time.monotonic() >= deadline:
            op = _read_resume_operation(rdir, args.run_id, request_id)
            if op:
                return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                                deadline, runs_root)
            raise sm.AdmissionExpired(run_id=args.run_id, command='resume',
                                      request_id=request_id, target_attempt=None)
    if not acquired:
        if time.monotonic() >= deadline:
            raise sm.AdmissionExpired(run_id=args.run_id, command='resume',
                                      request_id=request_id, target_attempt=None)
        raise sm.SessionError('another resume/start is already in progress / عملية بدء أخرى جارية', 12)
    control_requested = False
    try:
        if request_id:
            op = _read_resume_operation(rdir, args.run_id, request_id)
            if op:
                return _resolve_existing_resume(rdir, args.run_id, request_id, op,
                                                deadline, runs_root)
        if time.monotonic() >= deadline:
            raise sm.AdmissionExpired(run_id=args.run_id, command='resume',
                                      request_id=request_id, target_attempt=None)
        writer_lock = sm.RunLock(os.path.join(rdir, 'writer.lock'))
        live = not writer_lock.acquire()
        # Probe only: release immediately so a spawned resume process can take ownership.
        writer_lock.release()
        status = sm.load_status(runs_root, args.run_id)
        state = status.get('state')
        if state == 'completed':
            raise sm.SessionError('run %s is already completed; resume is refused / التشغيل مكتمل' % args.run_id, 2)
        if state == 'paused' and live:
            # The process is genuinely alive and paused: resume it in memory.
            control_requested = True
        elif live:
            raise sm.SessionError('run %s still has a live writer; refusing a second live writer / '
                                  'يوجد كاتب حي بالفعل' % args.run_id, 12)
        else:
            # No live writer owns the lock: a stale/interrupted/stopped attempt (including a
            # process that died while paused) is restarted in a fresh process from the
            # committed generation; status.json is never trusted as checkpoint authority.
            if time.monotonic() >= deadline:
                raise sm.AdmissionExpired(run_id=args.run_id, command='resume',
                                          request_id=request_id, target_attempt=None)
            previous_attempt = status.get('attempt_id')
            attempt_id = sm.new_attempt_id()
            if request_id:
                sm.reserve_restart_request(
                    rdir, args.run_id, request_id, attempt_id,
                    previous_attempt=previous_attempt, deadline=deadline)
            try:
                proc, log_path, cmd = sm.spawn_trainer(run, attempt_id, resume=True)
            except Exception as exc:
                if not request_id:
                    raise
                # spawn_trainer raises only before a child process exists (log/prepare or
                # Popen failure): persist a definitive pre-launch error for the original
                # request id and attempt; no retry re-executes or starts a worker.
                reason = ('restart launch failed before any child process started: %s: %s'
                          % (type(exc).__name__, exc))
                settled = sm.settle_restart_request(
                    rdir, request_id, attempt_id, 'error', reason,
                    ready=False, outcome='launch_failed', state=state,
                    pid=None, resumed=True)
                if isinstance(settled, dict):
                    return _emit_ack(settled)
                raise
            outcome = sm.attempt_start_outcome(rdir, attempt_id, proc=proc, deadline=deadline)
            if request_id:
                _settle_restart_from_outcome(
                    rdir, request_id, attempt_id, outcome, proc, deadline=deadline)
            extra = {'resumed': True, 'command': 'resume'}
            if request_id:
                extra.update({
                    'request_id': request_id, 'target_attempt': attempt_id,
                    'retrieve': _retrieve_command(args.run_id, request_id, runs_root),
                })
            return _emit_startup_outcome(args.run_id, run.get('stage'), attempt_id,
                                         outcome, proc, rdir, extra=extra)
    finally:
        spawn_lock.release()
    if control_requested:
        return cmd_control(args, 'resume', deadline=deadline)
    return 0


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
