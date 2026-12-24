import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import json
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_wameed import WameedConfig
from dataset.lm_dataset import SFTDataset, assert_training_split
from trainer.trainer_utils import (
    get_lr, Logger, is_main_process, init_distributed_mode, setup_seed, SkipBatchSampler,
    resolve_dtype, ensure_utf8_console, ResumeError, resolve_weight_path, resolve_resume_path,
    save_resume, load_resume_strict, build_run_meta, atomic_torch_save, publish_final_output,
    verify_final_output, assert_within_sandbox, legacy_base_evidence, build_and_load_model,
    inspect_completion_record, new_session_id, make_pair_payloads, commit_generation,
    resolve_committed, restore_rng_state, read_committed_state, _ref_path as _genref_path,
    check_destination_targets, validate_committed_loaded, paths_same,
    read_verified_member_bytes, next_epoch_save_step,
)
from trainer import session_manager as sm
from trainer.validation import (
    check_validation_data, build_validation_dataset, evaluate_validation,
    initial_validation_due, validation_due,
)
from wameed.training.context import TrainingContext

warnings.filterwarnings('ignore')

_STAGE = 'full_sft'
session = None
val_ds = None


def train_epoch(epoch, loader, iters, weight_path, resume_path, run_meta,
                start_step=0, wandb=None, ctx=None):
    if ctx is None:
        # Thin compatibility path for callers that still use the old signature.
        ctx = TrainingContext(
            _STAGE,
            session=session,
            val_dataset=val_ds,
            weight_path=weight_path,
            resume_path=resume_path,
            run_meta=run_meta,
        )
        ctx.initialize(start_epoch=epoch, start_step=start_step)
    work_session = ctx.session
    val_dataset = ctx.val_dataset
    weight_path = ctx.weight_path if ctx.weight_path is not None else weight_path
    resume_path = ctx.resume_path if ctx.resume_path is not None else resume_path
    run_meta = ctx.run_meta if ctx.run_meta is not None else run_meta
    start_time = time.time()
    next_save = next_epoch_save_step(start_step, args.save_interval)
    next_eval = initial_validation_due(start_step, args.eval_interval)
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        if work_session is not None:
            work_session.poll_requests()
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        optimizer_attempt = False
        update_applied = None
        if step % args.accumulation_steps == 0 or step == iters:
            optimizer_attempt = True
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            # A skipped scaler step (overflow) must never be counted as an applied update.
            update_applied = True if scale_before is None else (scaler.get_scale() >= scale_before)
            ctx.note_optimizer_attempt()

        is_log = (step % args.log_interval == 0) or (step == iters)
        current_loss = None
        current_aux_loss = None
        if is_log:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        # Save only at an accumulation-safe boundary; a save REQUESTED mid-accumulation is
        # coalesced to the next such boundary, and the final partial group is always kept.
        safe = (step % args.accumulation_steps == 0) or (step == iters)
        if work_session is not None and safe:
            work_session.poll_requests()
        if work_session is not None:
            work_session.on_batch(epoch, step, args.epochs, iters,
                                  loss=current_loss, aux_loss=current_aux_loss, lr=lr,
                                  optimizer_attempt=optimizer_attempt,
                                  update_applied=update_applied, boundary=safe, log=is_log)
        save_info = {'epoch': int(epoch), 'batch': int(step)}
        if safe and work_session is not None:
            pending_before = work_session.has_pending('save', 'pause', 'stop')
            periodic_due = (step >= next_save or step == iters)
            if periodic_due or pending_before:
                try:
                    if work_session.has_verified_save_at(epoch, step):
                        save_info['reused'] = True
                    else:
                        model.eval()
                        assert_within_sandbox(weight_path); assert_within_sandbox(resume_path)
                        weight_obj, resume_data = make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=wandb,
                                                                    session_counters=work_session.counters_snapshot())
                        new_gid, _new_ref = commit_generation(
                            weight_path, resume_path, weight_obj, resume_data,
                            **ctx.publication_kwargs())
                        ctx.record_commit(new_gid, epoch=epoch, step=step)
                        model.train()
                        work_session.mark_verified_save(epoch, step, new_gid)
                        save_info['gid'] = new_gid
                        while next_save <= step:
                            next_save += args.save_interval
                except Exception as exc:
                    try:
                        model.train()
                    except Exception:
                        pass
                    work_session.fail_save(exc, epoch, step)
                    raise
        elif safe and is_main_process() and (step >= next_save or step == iters):
            model.eval()
            assert_within_sandbox(weight_path); assert_within_sandbox(resume_path)
            weight_obj, resume_data = make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=wandb)
            new_gid, _new_ref = commit_generation(
                weight_path, resume_path, weight_obj, resume_data,
                **ctx.publication_kwargs())
            ctx.record_commit(new_gid, epoch=epoch, step=step)
            model.train()
            while next_save <= step:
                next_save += args.save_interval

        if safe and val_dataset is not None:
            eval_due, next_eval = validation_due(
                epoch, step, args.epochs, iters, args.accumulation_steps,
                args.eval_interval, next_eval)
            if eval_due:
                vres = evaluate_validation(model, val_dataset, args.device, args.batch_size)
                Logger(f'[VAL] epoch {epoch + 1}/{args.epochs} batch {step}/{iters}: validation_loss: {vres["validation_loss"]:.6f} valid_targets: {vres["valid_target_tokens"]}')
                if work_session is not None:
                    work_session.set_validation_status('ok', vres['validation_loss'])
                if wandb:
                    wandb.log({'validation_loss': vres['validation_loss']})

        if safe and work_session is not None:
            def _verify_boundary(_e=epoch, _s=step):
                _w, _r, _ref = resolve_committed(weight_path, resume_path)
                if not isinstance(_ref, dict) or _ref.get('gid') != ctx.expected_gid:
                    raise ResumeError(10, '[SESSION] committed generation does not match the verified save / الجيل لا يطابق الحفظ الموثّق')
                pos = _ref.get('position')
                if not isinstance(pos, dict) or pos.get('epoch') != int(_e) or pos.get('step') != int(_s):
                    raise ResumeError(10, '[SESSION] committed position does not match the safe boundary / موضع الجيل لا يطابق')
                if ctx.committed_position is not None and ctx.committed_position != (int(_e), int(_s)):
                    raise ResumeError(10, '[SESSION] context position does not match the safe boundary / موضع السياق لا يطابق')
                return True
            terminal = (epoch == args.epochs - 1 and step == iters)
            work_session.act_on_boundary(epoch, step, args.epochs, iters,
                                         verify_fn=_verify_boundary, terminal=terminal)
            if not terminal:
                work_session.apply_save_requests(save_info)

        del input_ids, labels, res, loss


# Base weights from the old synthetic sentence file must never seed a fine-tune. The whole
# point of the switch to real Arabic text is that answers are grounded in real prose; an SFT
# run started from out/pretrain_384.pth would re-import the memorised templates together with
# them, and the checkpoint name is the only thing telling the two models apart on disk.
# أوزان المتن الصناعي القديم مرفوضة كأساس للتدريب الموجه لأنها تعيد إدخال القوالب المحفوظة.
SYNTHETIC_BASE_WEIGHTS = ('pretrain_384.pth', 'pretrain_256.pth', 'pretrain_128.pth')


def check_base_weight(lm_config, args, require_exists=True):
    """Refuse the synthetic-corpus base weights and a missing base weight / رفض وزن المتن الصناعي والوزن المفقود.
    Name-only guard kept self-contained (os/Logger/SYNTHETIC only) so it stays unit-isolatable;
    the finality / legacy-import decision is made in __main__ from the single resolved path."""
    if args.from_weight == 'none':
        return
    moe_suffix = '_moe' if lm_config.use_moe else ''
    base_dir = getattr(args, 'base_dir', '../out')
    weight_path = os.path.join(base_dir, f'{args.from_weight}_{lm_config.hidden_size}{moe_suffix}.pth')
    if args.from_weight == 'pretrain' or os.path.basename(weight_path) in SYNTHETIC_BASE_WEIGHTS:
        Logger(f'[STOP] {weight_path} was trained on the synthetic sentence file '
               f'(dataset/pretrain_t2t_mini.jsonl). Fine-tuning has to start from the real-corpus '
               f'base: --from_weight pretrain_real -> out/pretrain_real_{lm_config.hidden_size}.pth, '
               f'or --from_weight none to skip any base. '
               f'لا يُبدأ التدريب الموجه من وزن المتن الصناعي؛ استخدم pretrain_real')
        raise SystemExit(2)
    if not require_exists:
        # Managed resume never re-applies the warm start and must not depend on the original
        # base file still existing; the frozen base selection is verified from run.json.
        return
    if not os.path.exists(weight_path):
        Logger(f'[STOP] base weight {weight_path} does not exist. Finish the real-corpus '
               f'pretraining first, or pass --from_weight none. '
               f'ملف الأوزان الأساسي غير موجود')
        raise SystemExit(2)
    Logger(f'Base weight for SFT: {weight_path}')


def check_training_data(args):
    """Fail early when the SFT file is missing or still the old synthetic one."""
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), args.data_path))
    if not os.path.exists(data_path):
        Logger(f'[STOP] training data {data_path} does not exist. Build it with '
               f'python dataset/build_sft_corpus.py. '
               f'ملف التدريب الموجه غير موجود، أنشئه بسكربت البناء')
        raise SystemExit(2)
    held_out = os.path.abspath(os.path.join(os.path.dirname(__file__), '..',
                                           'dataset', 'eval_understanding.jsonl'))
    if os.path.normcase(data_path) == os.path.normcase(held_out):
        Logger('[STOP] eval_understanding.jsonl is held out for testing only, never training.')
        raise SystemExit(2)
    if 'sft_t2t_mini' in os.path.basename(data_path):
        Logger(f'[STOP] {data_path} is the synthetic sentence file kept for reference only; '
               f'train on dataset/sft_real_arabic.jsonl. '
               f'هذا ملف صناعي للرجوع فقط ولا يُتدرَّب عليه')
        raise SystemExit(2)
    try:
        assert_training_split(data_path)
    except ValueError as exc:
        Logger(f'[STOP] {exc}')
        raise SystemExit(2) from exc
    with open(data_path, 'r', encoding='utf-8') as f:
        first = json.loads(next((l for l in f if l.strip()), '{}'))
    if 'instruction' not in first and 'conversations' not in first:
        Logger(f'[STOP] {data_path} has neither instruction/response nor conversations turns. '
               f'الملف لا يحتوي صيغة التدريب الموجه')
        raise SystemExit(2)
    args.data_path = data_path
    with open(data_path, encoding='utf-8') as f:
        count = sum(1 for line in f if line.strip())
    Logger(f'SFT data: {data_path} ({count} examples)')


if __name__ == "__main__":
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="Wameed-LLM Full SFT / التدريب الكامل الموجه لـ Wameed-LLM")
    parser.add_argument("--save_dir", type=str, default="../out", help="Model save directory / مجلد حفظ النموذج")
    parser.add_argument("--base_dir", type=str, default="../out", help="Base weight directory (single inspect+load path) / مجلد الوزن الأساسي")
    parser.add_argument('--save_weight', default='full_sft', type=str, help="Saved weight name prefix / بادئة اسم الوزن المحفوظ")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs / عدد جولات التدريب")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size / حجم الدفعة")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Initial learning rate / معدل التعلم الابتدائي")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup share of total steps, 0 disables it / نسبة الإحماء الخطي من إجمالي الخطوات")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device / جهاز التدريب")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type / نوع الاختلاط الدقيق")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Data loading threads / خيوط تحميل البيانات")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps / خطوات تجميع التدرجات")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold / عتبة قص التدرجات")
    parser.add_argument("--log_interval", type=int, default=100, help="Log print interval / فاصل طباعة السجلات")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval / فاصل حفظ النموذج")
    parser.add_argument('--hidden_size', default=384, type=int, help="Hidden layer dimension / بُعد الطبقة المخفية")
    parser.add_argument('--num_hidden_layers', default=6, type=int, help="Number of hidden layers / عدد الطبقات المخفية")
    parser.add_argument('--max_seq_len', default=340, type=int, help="Maximum truncation length during training / أقصى طول اقتطاع أثناء التدريب")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes) / استخدام بنية MoE")
    parser.add_argument('--seed', default=42, type=int, help="Random seed / البذرة العشوائية")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_real_arabic.jsonl", help="Training data path / مسار بيانات التدريب")
    parser.add_argument("--val_data_path", type=str, default="",
                        help="Optional independent validation jsonl file / ملف تحقق مستقل اختياري")
    parser.add_argument("--eval_interval", type=int, default=0,
                        help="Validation interval in batches at safe boundaries (0 = final boundary only) / فاصل التحقق")
    parser.add_argument("--tokenizer_path", type=str, default="../model", help="Runtime tokenizer dir (actual identity) / مجلد المجزّئ الفعلي")
    parser.add_argument("--tokenizer_json", type=str, default="../dataset/wameed_tokenizer.json", help="Tokenizer file whose fingerprint is recorded / ملف المجزّئ المسجّلة بصمته")
    parser.add_argument('--from_weight', default='pretrain_real', type=str,
                        help="Weight to train from; none trains without any base weight. "
                             "Use the corpus-trained base (pretrain_real), never the old synthetic one / "
                             "الوزن الذي يُبدأ منه التدريب؛ none يعني التدريب بدون وزن أساسي")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Explicit full-state resume (0=no, 1=yes) / استئناف الحالة الكاملة (0=لا، 1=نعم)")
    parser.add_argument('--resume_dir', default='../checkpoints', type=str, help="Resume checkpoint directory / مجلد نقاط الاستئناف")
    parser.add_argument('--overwrite', default=0, type=int, choices=[0, 1], help="Allow overwriting an existing/completed SFT output (0=no, 1=yes) / السماح بالكتابة فوق مخرج موجود")
    parser.add_argument('--allow_legacy_base', default=0, type=int, choices=[0, 1], help="Import a documented base weight that predates completion records, original unchanged / استيراد وزن قديم موثّق دون تعديل الأصل")
    parser.add_argument('--legacy_base_sha256', default='', type=str, help="Independent operator-supplied full SHA-256 of the approved historical pretrain weight (required with --allow_legacy_base 1); never derived from the candidate / بصمة مشغّل مستقلة للوزن القديم")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb / استخدام wandb")
    parser.add_argument("--wandb_project", type=str, default="Wameed-Full-SFT", help="wandb project name / اسم مشروع wandb")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile for speedup (0=no, 1=yes) / استخدام torch.compile للتسريع")
    args = parser.parse_args()

    # Positive training controls must be validated before any output or work starts:
    # a zero/negative save_interval makes the next_save loop non-advancing.
    for _name in ('save_interval', 'log_interval', 'batch_size', 'accumulation_steps'):
        _val = getattr(args, _name)
        if not isinstance(_val, int) or isinstance(_val, bool) or _val <= 0:
            Logger(f'[STOP] --{_name} must be a positive integer, got {_val!r} / يجب أن تكون القيمة عددًا صحيحًا موجبًا')
            sys.exit(5)
    if args.eval_interval < 0:
        Logger(f'[STOP] --eval_interval must be >= 0, got {args.eval_interval!r} / قيمة فاصل التحقق غير صالحة')
        sys.exit(5)

    session = None
    try:
        session = sm.ManagedSession.from_env('full_sft')
        if session is not None:
            session.acquire(args)
    except sm.SessionError as _exc:
        Logger(str(_exc))
        sys.exit(_exc.code)

    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))

    lm_config = WameedConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))

    # Guards run before anything is loaded so a wrong base weight cannot be trained on.
    managed_resume = bool(session is not None and args.from_resume == 1)
    check_base_weight(lm_config, args, require_exists=not managed_resume)
    check_training_data(args)

    # W01 single inspect+load path: base weight resolved once and reused by the loader.
    base_weight_path = resolve_weight_path(args.base_dir, args.from_weight, lm_config.hidden_size, lm_config.use_moe)
    out_weight_path = resolve_weight_path(args.save_dir, args.save_weight, lm_config.hidden_size, lm_config.use_moe)
    out_resume_path = resolve_resume_path(args.resume_dir, args.save_weight, lm_config.hidden_size, lm_config.use_moe)

    try:
        ctx = TrainingContext(
            _STAGE, session=session, weight_path=out_weight_path, resume_path=out_resume_path)
        session_id = session.run_id if session is not None else new_session_id()
        _base_tokenizer_identity = None

        # Output must never alias the input base weight: refuse even with --overwrite so a
        # write cannot destroy the source it reads from. Compare canonical and resolved paths.
        if args.from_weight != 'none':
            base_resume = base_weight_path[:-4] + '_resume.pth' if base_weight_path.endswith('.pth') else base_weight_path + '_resume.pth'
            if paths_same(out_weight_path, base_weight_path) or paths_same(out_resume_path, base_weight_path) \
                    or paths_same(out_weight_path, base_resume):
                raise ResumeError(7, f'[STOP] refusing to write SFT output onto its own base weight ({base_weight_path}); choose a different --save_weight/--save_dir / لا تُكتب المخرجات فوق الوزن الأساسي')

        # Both destinations must be bound to this exact target before any mutation.
        check_destination_targets(out_weight_path, out_resume_path)
        os.makedirs(args.save_dir, exist_ok=True)
        os.makedirs(args.resume_dir, exist_ok=True)

        # Fresh / base-weight start: never clobber an existing or completed SFT output.
        if args.from_resume != 1:
            rec_ok, rec_reason, _ = verify_final_output(out_weight_path)
            cur_committed = read_committed_state(out_weight_path)
            existing = os.path.exists(out_weight_path) or os.path.exists(out_resume_path) or (cur_committed['gid'] is not None)
            if (existing or rec_ok) and args.overwrite != 1:
                raise ResumeError(7, f'[STOP] refusing to overwrite existing SFT output {out_weight_path} (final={rec_ok}: {rec_reason}); pass --overwrite 1 / أوقف الكتابة فوق مخرج موجود')
            ctx.initialize(
                start_epoch=0, start_step=0,
                committed_position=cur_committed.get('position') if args.overwrite == 1 else None,
                expected_gid=cur_committed['gid'] if args.overwrite == 1 else None,
                expected_owner=cur_committed['owner'] if args.overwrite == 1 else None,
                allow_new=bool(args.overwrite == 1 and (cur_committed['gid'] is not None or cur_committed['owner'] is not None)))

        # Official base must be a COMPLETED PRETRAIN final output. A full_sft record cannot
        # qualify. Only a genuinely ABSENT record may enter legacy import, and only with an
        # explicit opt-in plus independent operator-supplied SHA-256 evidence; a present-but-
        # invalid record is a hard reject (exit 8) even when legacy import is enabled.
        base_selection = None
        base_allow_legacy = False
        base_expected_sha = None
        base_sel_meta = (session.run or {}).get('base_selection') if session is not None else None
        if managed_resume:
            # Frozen base selection lives in run.json; never re-inspect or re-load the base.
            if args.from_weight != 'none':
                if not isinstance(base_sel_meta, dict) or not base_sel_meta.get('weight_sha256'):
                    raise ResumeError(8, '[SESSION] frozen base selection is missing from run.json / اختيار الأساس المجمّد مفقود')
                _base_tokenizer_identity = base_sel_meta.get('tokenizer_identity_sha256')
        elif args.from_weight != 'none' and os.path.exists(base_weight_path):
            rr = inspect_completion_record(base_weight_path, expected_stage='pretrain')
            if rr.ok:
                # One immutable selection carried from validation through actual loading.
                base_selection = rr.selection
                if session is not None:
                    # A managed start must honour the base selection frozen in run.json;
                    # reject if the base changed between CLI validation and trainer start.
                    frozen_sel = base_sel_meta if isinstance(base_sel_meta, dict) else None
                    if not frozen_sel or frozen_sel.get('weight_sha256') != rr.selection.weight_sha256 \
                            or frozen_sel.get('gid') != rr.selection.gid \
                            or frozen_sel.get('resume_sha256') != rr.selection.resume_sha256:
                        raise ResumeError(8, '[SESSION] inspected base does not match the frozen base selection in run.json / الأساس لا يطابق الاختيار المجمّد')
                _base_tokenizer_identity = (rr.record.get('run_meta') or {}).get('tokenizer_identity_sha256')
                Logger(f'[BASE] official pretrain base verified via completion record: {base_weight_path}')
            elif rr.state == 'absent':
                if os.path.exists(_genref_path(base_weight_path)):
                    raise ResumeError(8, f'[STOP] official base {base_weight_path} has a committed generation reference but no completion record (intermediate or unpublished output); legacy import cannot override / مخرج أساس غير مكتمل')
                if args.allow_legacy_base == 1:
                    ev = legacy_base_evidence(base_weight_path)
                    supplied = (args.legacy_base_sha256 or '').strip().lower()
                    if not supplied:
                        raise ResumeError(8, '[STOP] legacy import requires independent operator evidence --legacy_base_sha256 identifying the approved pretrain weight; never derived from the candidate / دليل المشغّل مفقود')
                    if supplied != ev['sha256']:
                        raise ResumeError(8, f'[STOP] legacy base digest mismatch: operator evidence {supplied} != actual {ev["sha256"]}; refusing / عدم تطابق بصمة الوزن القديم')
                    if session is not None:
                        frozen_sel = base_sel_meta if isinstance(base_sel_meta, dict) else None
                        if not frozen_sel or frozen_sel.get('weight_sha256') != supplied:
                            raise ResumeError(8, '[SESSION] legacy base digest does not match the frozen base selection in run.json / الأساس القديم لا يطابق الاختيار المجمّد')
                    base_allow_legacy = True
                    base_expected_sha = supplied
                    Logger(f'[LEGACY] base {ev["path"]} has NO completion record; importing documented legacy pretrain base READ-ONLY against operator evidence, bytes={ev["bytes"]}, sha256={ev["sha256"]}. No certificate is issued for it / استيراد دون شهادة')
                else:
                    raise ResumeError(8, f'[STOP] official base {base_weight_path} has no completion record and legacy import is not enabled. Finish/verify the pretrain base, or pass --allow_legacy_base 1 WITH --legacy_base_sha256 / الأساس غير موثّق')
            else:
                raise ResumeError(8, f'[STOP] official base {base_weight_path} has a present but INVALID completion record ({rr.reason}); legacy import cannot override a corrupt/stale/wrong-stage record. Repair or re-verify the base / سجل الأساس تالف أو غير مطابق')

        device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
        args.dtype = resolve_dtype(args.dtype, args.device)
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

        if managed_resume:
            # Never apply the warm start again during a full resume: build a fresh model,
            # then overwrite it with the strictly verified committed generation below.
            model, tokenizer, info = build_and_load_model(
                lm_config, 'none', args.base_dir, args.tokenizer_path, args.device,
                strict=True, tokenizer_json=args.tokenizer_json)
            if args.from_weight != 'none':
                info['weight_sha256'] = base_sel_meta.get('weight_sha256')
        else:
            model, tokenizer, info = build_and_load_model(
                lm_config, args.from_weight, args.base_dir, args.tokenizer_path, args.device,
                strict=True, tokenizer_json=args.tokenizer_json,
                selection=base_selection, allow_legacy_canonical=base_allow_legacy,
                expected_stage='pretrain' if args.from_weight != 'none' else None,
                expected_sha256=base_expected_sha)

        # The runtime tokenizer that will actually train must be the SAME identity certified in
        # the pretrain base record; a swapped mapping with unchanged vocab size is rejected.
        if _base_tokenizer_identity is not None and info.get('tokenizer_identity_sha256') != _base_tokenizer_identity:
            raise ResumeError(8, f'[STOP] runtime tokenizer identity {info.get("tokenizer_identity_sha256")} does not match the certified pretrain base {_base_tokenizer_identity}; refusing to fine-tune across tokenizer generations / هوية المجزّئ لا تطابق الأساس')

        train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
        val_ds = None
        if getattr(args, 'val_data_path', '') or '':
            try:
                check_validation_data(args.data_path, args.val_data_path)
            except ValueError as exc:
                raise ResumeError(2, '[VAL] ' + str(exc))
            val_ds = build_validation_dataset('full_sft', args.val_data_path, tokenizer, args.max_seq_len)
            Logger(f'[VAL] independent validation enabled: {args.val_data_path} / التحقق المستقل مفعّل')
            if session is not None:
                session.set_validation_status('pending first evaluation')
        else:
            Logger('[VAL] unavailable (no validation file) / التحقق غير متاح')
            if session is not None:
                session.set_validation_status('unavailable (no validation file)')
        train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
        scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

        ws = dist.get_world_size() if dist.is_initialized() else 1
        iters = (max(1, (len(train_ds) + ws - 1) // ws) + args.batch_size - 1) // args.batch_size
        run_meta = build_run_meta(lm_config, args, 'full_sft', iters, tokenizer=tokenizer,
                                  tokenizer_json=args.tokenizer_json, data_path=args.data_path, session_id=session_id)
        if info.get('weight_sha256'):
            run_meta['base_weight_sha256'] = info['weight_sha256']
        run_meta['from_weight'] = args.from_weight
        run_meta['allow_legacy_base'] = bool(args.allow_legacy_base == 1)
        ctx.run_meta = run_meta
        ctx.val_dataset = val_ds

        wandb = None
        if args.use_wandb and is_main_process():
            import swanlab as wandb
            wandb.init(project=args.wandb_project, name=f"Wameed-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}")

        # Explicit full-state resume (W02/R1-C): validate BEFORE applying or writing, never fall back to scratch.
        start_epoch, start_step = 0, 0
        resume_rng_state = None
        resume_durable = None
        resume_gid = None
        if args.from_resume == 1:
            _w_act, r_act, _ref = resolve_committed(out_weight_path, out_resume_path)
            resume_expected_owner = _ref.get('owner_session') if isinstance(_ref, dict) and _ref.get('schema') == 'wameed.genref.v2' else None
            verified_payload = read_verified_member_bytes(r_act, _ref['resume'], 'resume') \
                if isinstance(_ref, dict) and _ref.get('schema') == 'wameed.genref.v2' else None
            ckp = load_resume_strict(r_act, run_meta, require_scaler=scaler.is_enabled(),
                                     model=model, optimizer=optimizer, require_session=True,
                                     payload_bytes=verified_payload)
            stored_sid = (ckp.get('run_meta') or {}).get('session_id')
            if not isinstance(stored_sid, str) or not stored_sid.strip():
                raise ResumeError(5, '[RESUME] saved session identity missing / هوية الجلسة مفقودة')
            if session is not None and stored_sid != session.run_id:
                raise ResumeError(10, f'[SESSION] checkpoint session {stored_sid!r} does not match managed run {session.run_id!r} / جلسة نقطة الاستئناف لا تطابق التشغيل')
            if resume_expected_owner is not None and resume_expected_owner != stored_sid:
                raise ResumeError(10, f'[RESUME] committed generation owner {resume_expected_owner!r} != saved session {stored_sid!r} / مالك الجيل لا يطابق الجلسة')
            validate_committed_loaded(_ref, out_weight_path, out_resume_path, _w_act, r_act, ckp)
            model.load_state_dict(ckp['model'], strict=True)
            optimizer.load_state_dict(ckp['optimizer'])
            if scaler.is_enabled() and ckp.get('scaler'):
                scaler.load_state_dict(ckp['scaler'])
            session_id = stored_sid
            run_meta['session_id'] = stored_sid
            resume_rng_state = ckp.get('rng_state')
            resume_counters = sm.counters_from_checkpoint(ckp)
            start_epoch = int(ckp['epoch']); start_step = int(ckp['step'])
            resume_durable = (start_epoch, start_step)
            resume_gid = _ref.get('gid') if isinstance(_ref, dict) else None
            ctx.initialize(
                start_epoch=start_epoch, start_step=start_step,
                committed_position=resume_durable,
                expected_gid=resume_gid, expected_owner=resume_expected_owner,
                allow_new=False)
            Logger(f'[RESUME] verified SFT state loaded from {r_act}: epoch={start_epoch}, batch-step={start_step}, world_size={ws}')
            if start_epoch >= args.epochs:
                if session is not None:
                    done_ok, done_reason, _ = verify_final_output(out_weight_path, expected_stage='full_sft', expected_session_id=session_id)
                    if not done_ok:
                        raise ResumeError(10, f'[RESUME] plan complete but publication is missing/invalid ({done_reason}) / النشر غير مكتمل')
                    session.begin_training(args.epochs, iters, start_epoch, start_step,
                                           resume_position=resume_durable, resume_gid=resume_gid,
                                           processed_total=start_epoch * iters + start_step,
                                           counters=resume_counters)
                    session.finish_completed({'weight_path': out_weight_path, 'already_complete': True})
                Logger('[RESUME] plan already complete: no update, no rewrite / الخطة مكتملة')
                raise SystemExit(0)
            terminal = bool(ckp.get('_terminal')) or (start_epoch == args.epochs - 1 and start_step == iters)
            if terminal:
                done_ok, done_reason, _ = verify_final_output(out_weight_path, expected_stage='full_sft', expected_session_id=session_id)
                if done_ok:
                    if session is not None:
                        session.begin_training(args.epochs, iters, start_epoch, start_step,
                                               resume_position=resume_durable, resume_gid=resume_gid,
                                               processed_total=start_epoch * iters + start_step,
                                               counters=resume_counters)
                        session.finish_completed({'weight_path': out_weight_path, 'already_complete': True})
                    Logger('[RESUME] terminal position with a valid final record: no update, no rewrite / مكتمل وموثّق')
                    raise SystemExit(0)
                raise ResumeError(10, f'[RESUME] terminal position but publication is incomplete/invalid ({done_reason}); refusing to certify silently / النشر غير مكتمل')
            if start_step == iters and start_epoch < args.epochs - 1:
                start_epoch += 1; start_step = 0
        elif args.from_weight == 'none':
            Logger('[START] explicit from-scratch SFT (no base); this is NOT a resume fallback / بدء صريح من الصفر')

        if session is not None:
            if args.from_resume == 1:
                session.begin_training(args.epochs, iters, start_epoch, start_step,
                                       resume_position=resume_durable, resume_gid=resume_gid,
                                       processed_total=resume_durable[0] * iters + resume_durable[1],
                                       counters=resume_counters)
            else:
                session.begin_training(args.epochs, iters, 0, 0, resume_position=None,
                                       resume_gid=None, processed_total=0)

        if args.use_compile == 1:
            model = torch.compile(model); Logger('torch.compile enabled')
        if dist.is_initialized():
            model = DistributedDataParallel(model, device_ids=[local_rank])

        plan_completed = False
        for epoch in range(start_epoch, args.epochs):
            train_sampler and train_sampler.set_epoch(epoch)
            setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
            skip = start_step if (epoch == start_epoch and start_step > 0) else 0
            batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
            loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
            loader_iter = iter(loader)
            if resume_rng_state is not None and epoch == start_epoch and skip > 0:
                restore_rng_state(resume_rng_state)
                resume_rng_state = None
            if skip > 0:
                Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping the first {start_step} batches, resuming from batch {start_step + 1} (informational only) / تخطي الدفعات والاستئناف')
            train_epoch(epoch, loader_iter, iters, out_weight_path, out_resume_path, run_meta, skip, wandb, ctx=ctx)
        plan_completed = True

        if is_main_process() and ctx.should_publish(plan_completed):
            publish_final_output(out_weight_path, out_resume_path, run_meta, stage='full_sft', session_id=session_id,
                                 expected_gid=ctx.expected_gid)
            Logger(f'[FINAL] completion record published for {out_weight_path} / نُشرت شهادة الإكمال')

        if session is not None:
            if not plan_completed:
                raise ResumeError(10, '[SESSION] training exited before plan completion / لم تكتمل الخطة')
            done_ok, done_reason, _ = verify_final_output(out_weight_path, expected_stage='full_sft', expected_session_id=session_id)
            if not done_ok:
                raise ResumeError(10, f'[SESSION] final publication failed verification: {done_reason} / فشل التحقق من النشر')
            session.finish_completed({'weight_path': out_weight_path, 'stage': 'full_sft',
                                      'published': bool(ctx.work_attempted)})

        if dist.is_initialized():
            dist.barrier(); dist.destroy_process_group()
    except sm.StopTraining:
        if session is not None:
            session.finish_stopped()
        Logger('[STOP] cooperative stop confirmed at a safe boundary / تم الإيقاف الآمن')
        sys.exit(0)
    except sm.SessionError as exc:
        if session is not None:
            session.record_failure(exc)
        Logger(str(exc)); sys.exit(exc.code)
    except ResumeError as exc:
        if session is not None:
            session.record_failure(exc)
        Logger(str(exc)); sys.exit(exc.code)
    except SystemExit:
        raise
    except BaseException as exc:
        if session is not None:
            session.record_failure(exc)
        raise