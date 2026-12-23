import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import math
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_wameed import WameedConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import (
    get_lr, Logger, is_main_process, init_distributed_mode, setup_seed, init_model_protected,
    SkipBatchSampler, resolve_dtype, load_tokenizer_vocab_size, ensure_utf8_console,
    ResumeError, resolve_weight_path, resolve_resume_path, save_resume, load_resume_strict,
    build_run_meta, atomic_torch_save, publish_final_output, verify_final_output,
    assert_within_sandbox, new_session_id, make_pair_payloads, commit_generation,
    resolve_committed, restore_rng_state, read_committed_state,
    check_destination_targets, validate_committed_loaded, read_verified_member_bytes,
    next_epoch_save_step,
)

warnings.filterwarnings('ignore')

# Set True inside the loop as soon as one optimizer update happens this run; used so a
# session that resumes already at plan end never re-publishes (no rewrite).
DID_WORK = False
COMMIT_CTX = {'expected_gid': None, 'expected_owner': None, 'allow_new': False}


def train_epoch(epoch, loader, iters, weight_path, resume_path, run_meta, start_step=0, wandb=None):
    global DID_WORK
    start_time = time.time()
    next_save = next_epoch_save_step(start_step, args.save_interval)
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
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

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            DID_WORK = True

        if step % args.log_interval == 0 or step == iters:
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
        if safe and is_main_process() and (step >= next_save or step == iters):
            model.eval()
            assert_within_sandbox(weight_path); assert_within_sandbox(resume_path)
            weight_obj, resume_data = make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=wandb)
            new_gid, _new_ref = commit_generation(
                weight_path, resume_path, weight_obj, resume_data,
                allow_new_session=COMMIT_CTX['allow_new'],
                expected_prev_gid=COMMIT_CTX['expected_gid'],
                expected_owner_session=COMMIT_CTX['expected_owner'])
            COMMIT_CTX['expected_gid'] = new_gid
            COMMIT_CTX['expected_owner'] = None
            COMMIT_CTX['allow_new'] = False
            model.train()
            while next_save <= step:
                next_save += args.save_interval

        del input_ids, labels, res, loss


if __name__ == "__main__":
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="Wameed-LLM Pretraining / التدريب المسبق لـ Wameed-LLM")
    parser.add_argument("--save_dir", type=str, default="../out", help="Model save directory / مجلد حفظ النموذج")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="Saved weight name prefix / بادئة اسم الوزن المحفوظ")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs / عدد جولات التدريب")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size / حجم الدفعة")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Initial learning rate / معدل التعلم الابتدائي")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup share of total steps, 0 disables it / نسبة الإحماء الخطي من إجمالي الخطوات، 0 للإيقاف")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device / جهاز التدريب")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type / نوع الاختلاط الدقيق")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Data loading threads / خيوط تحميل البيانات")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="Gradient accumulation steps / خطوات تجميع التدرجات")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold / عتبة قص التدرجات")
    parser.add_argument("--log_interval", type=int, default=50, help="Log print interval / فاصل طباعة السجلات")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval / فاصل حفظ النموذج")
    parser.add_argument('--hidden_size', default=384, type=int, help="Hidden layer dimension / بُعد الطبقة المخفية")
    parser.add_argument('--num_hidden_layers', default=6, type=int, help="Number of hidden layers / عدد الطبقات المخفية")
    parser.add_argument('--max_seq_len', default=340, type=int, help="Maximum truncation length during training (Arabic 1 token ~ 2~4 chars) / أقصى طول اقتطاع أثناء التدريب")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes) / استخدام بنية MoE (0=لا، 1=نعم)")
    parser.add_argument('--seed', default=42, type=int, help="Random seed / البذرة العشوائية")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_real_arabic.jsonl",
                        help="Pretraining data path / مسار بيانات التدريب المسبق")
    parser.add_argument("--tokenizer_json", type=str, default="../dataset/wameed_tokenizer.json", help="Tokenizer file that sets the vocabulary size / ملف المجزّئ الذي يحدد حجم المفردات")
    parser.add_argument("--tokenizer_path", type=str, default="../model", help="Runtime tokenizer dir used to build the model / مجلد المجزّئ الفعلي المستخدم للبناء")
    parser.add_argument('--from_weight', default='none', type=str, help="Weight to train from; none starts from scratch / الوزن الذي يُبدأ منه التدريب، none يبدأ من الصفر")
    parser.add_argument('--allow_legacy_base', default=0, type=int, choices=[0, 1], help="Import a documented raw warm-start weight that predates completion records, original unchanged / استيراد وزن قديم موثّق دون تعديل الأصل")
    parser.add_argument('--legacy_base_sha256', default='', type=str, help="Independent operator-supplied full SHA-256 of the approved legacy warm-start weight (required with --allow_legacy_base 1); never derived from the candidate / بصمة مشغّل مستقلة للوزن القديم")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Explicit full-state resume (0=no, 1=yes) / استئناف الحالة الكاملة (0=لا، 1=نعم)")
    parser.add_argument('--resume_dir', default='../checkpoints', type=str, help="Resume checkpoint directory / مجلد نقاط الاستئناف")
    parser.add_argument('--overwrite', default=0, type=int, choices=[0, 1], help="Allow overwriting an existing/completed session (0=no, 1=yes) / السماح بالكتابة فوق جلسة موجودة")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb / استخدام wandb")
    parser.add_argument("--wandb_project", type=str, default="Wameed-Pretrain", help="wandb project name / اسم مشروع wandb")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile for speedup (0=no, 1=yes) / استخدام torch.compile للتسريع")
    args = parser.parse_args()

    # Positive training controls must be validated before any output or work starts:
    # a zero/negative save_interval makes the next_save loop non-advancing.
    for _name in ('save_interval', 'log_interval', 'batch_size', 'accumulation_steps'):
        _val = getattr(args, _name)
        if not isinstance(_val, int) or isinstance(_val, bool) or _val <= 0:
            Logger(f'[STOP] --{_name} must be a positive integer, got {_val!r} / يجب أن تكون القيمة عددًا صحيحًا موجبًا')
            sys.exit(5)

    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))

    vocab_size = load_tokenizer_vocab_size(args.tokenizer_json)
    Logger(f'Vocabulary size from {args.tokenizer_json}: {vocab_size}')
    lm_config = WameedConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                             use_moe=bool(args.use_moe), vocab_size=vocab_size)

    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    weight_path = resolve_weight_path(args.save_dir, args.save_weight, lm_config.hidden_size, lm_config.use_moe)
    resume_path = resolve_resume_path(args.resume_dir, args.save_weight, lm_config.hidden_size, lm_config.use_moe)

    try:
        # Full resume and warm start are separate modes: never combine them.
        if args.from_resume == 1 and args.from_weight != 'none':
            raise ResumeError(5, f'[STOP] full resume cannot be combined with --from_weight {args.from_weight} warm start; use --from_resume 1 with --from_weight none / لا تجمع بين الاستئناف والبداية الدافئة')
        # Destination binding check is read-only and runs before creating directories,
        # loading data or applying any optimizer update.
        check_destination_targets(weight_path, resume_path)
        os.makedirs(args.save_dir, exist_ok=True)
        os.makedirs(args.resume_dir, exist_ok=True)
        # ===== Fresh / initial-weight start: never clobber an existing or completed session =====
        if args.from_resume != 1:
            rec_ok, rec_reason, _ = verify_final_output(weight_path)
            cur_committed = read_committed_state(weight_path)
            existing = os.path.exists(weight_path) or os.path.exists(resume_path) or (cur_committed['gid'] is not None)
            if (existing or rec_ok) and args.overwrite != 1:
                raise ResumeError(7, f'[STOP] refusing to overwrite existing session output {weight_path} (final={rec_ok}: {rec_reason}); pass --overwrite 1 to replace it / أوقف الكتابة فوق جلسة موجودة')
            COMMIT_CTX.update(
                expected_gid=cur_committed['gid'] if args.overwrite == 1 else None,
                expected_owner=cur_committed['owner'] if args.overwrite == 1 else None,
                allow_new=bool(args.overwrite == 1 and (cur_committed['gid'] is not None or cur_committed['owner'] is not None)))

        # ===== Build model + tokenizer + data (needed to fingerprint the plan) =====
        session_id = new_session_id()
        model, tokenizer = init_model_protected(
            lm_config, args.from_weight, tokenizer_path=args.tokenizer_path, save_dir=args.save_dir,
            device=args.device, allow_legacy_base=(args.allow_legacy_base == 1),
            legacy_base_sha256=args.legacy_base_sha256)
        train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
        train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
        scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

        ws = dist.get_world_size() if dist.is_initialized() else 1
        iters = (max(1, (len(train_ds) + ws - 1) // ws) + args.batch_size - 1) // args.batch_size
        run_meta = build_run_meta(lm_config, args, 'pretrain', iters, tokenizer=tokenizer,
                                  tokenizer_json=args.tokenizer_json, data_path=args.data_path, session_id=session_id)

        wandb = None
        if args.use_wandb and is_main_process():
            import swanlab as wandb
            wandb.init(project=args.wandb_project, name=f"Wameed-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}")

        # ===== Explicit full-state resume (W02/R1-C): validate BEFORE applying or writing =====
        start_epoch, start_step = 0, 0
        resume_rng_state = None
        if args.from_resume == 1:
            _w_act, r_act, _ref = resolve_committed(weight_path, resume_path)
            COMMIT_CTX.update(
                expected_gid=_ref.get('gid') if isinstance(_ref, dict) else None,
                expected_owner=_ref.get('owner_session') if isinstance(_ref, dict) and _ref.get('schema') == 'wameed.genref.v2' else None,
                allow_new=False)
            verified_payload = read_verified_member_bytes(r_act, _ref['resume'], 'resume') \
                if isinstance(_ref, dict) and _ref.get('schema') == 'wameed.genref.v2' else None
            ckp = load_resume_strict(r_act, run_meta, require_scaler=scaler.is_enabled(),
                                     model=model, optimizer=optimizer, require_session=True,
                                     payload_bytes=verified_payload)
            stored_sid = (ckp.get('run_meta') or {}).get('session_id')
            if not isinstance(stored_sid, str) or not stored_sid.strip():
                raise ResumeError(5, '[RESUME] saved session identity missing / هوية الجلسة مفقودة')
            if COMMIT_CTX['expected_owner'] is not None and COMMIT_CTX['expected_owner'] != stored_sid:
                raise ResumeError(10, f'[RESUME] committed generation owner {COMMIT_CTX["expected_owner"]!r} != saved session {stored_sid!r} / مالك الجيل لا يطابق الجلسة')
            validate_committed_loaded(_ref, weight_path, resume_path, _w_act, r_act, ckp)
            model.load_state_dict(ckp['model'], strict=True)
            optimizer.load_state_dict(ckp['optimizer'])
            if scaler.is_enabled() and ckp.get('scaler'):
                scaler.load_state_dict(ckp['scaler'])
            session_id = stored_sid
            run_meta['session_id'] = stored_sid
            resume_rng_state = ckp.get('rng_state')
            start_epoch = int(ckp['epoch']); start_step = int(ckp['step'])
            Logger(f'[RESUME] verified state loaded from {r_act}: epoch={start_epoch}, batch-step={start_step}, world_size={ws}')
            if start_epoch >= args.epochs:
                Logger('[RESUME] plan already complete: no update, no rewrite / الخطة مكتملة')
                raise SystemExit(0)
            terminal = bool(ckp.get('_terminal')) or (start_epoch == args.epochs - 1 and start_step == iters)
            if terminal:
                done_ok, done_reason, _ = verify_final_output(weight_path, expected_stage='pretrain', expected_session_id=session_id)
                if done_ok:
                    Logger('[RESUME] terminal position with a valid final record: no update, no rewrite / مكتمل وموثّق')
                    raise SystemExit(0)
                raise ResumeError(10, f'[RESUME] terminal position but publication is incomplete/invalid ({done_reason}); refusing to certify silently / النشر غير مكتمل')
            if start_step == iters and start_epoch < args.epochs - 1:
                start_epoch += 1; start_step = 0
        elif args.from_weight == 'none':
            Logger('[START] explicit from-scratch pretrain; this is NOT a resume fallback / بدء صريح من الصفر')

        if args.use_compile == 1:
            model = torch.compile(model); Logger('torch.compile enabled')
        if dist.is_initialized():
            model = DistributedDataParallel(model, device_ids=[local_rank])

        # ===== Train =====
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
                Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping the first {start_step} batches, resuming from batch {start_step + 1} (informational only, not progress) / تخطي الدفعات والاستئناف')
            train_epoch(epoch, loader_iter, iters, weight_path, resume_path, run_meta, skip, wandb)

        # ===== Publish a completion record only when this run produced the final outputs =====
        if is_main_process() and DID_WORK:
            publish_final_output(weight_path, resume_path, run_meta, stage='pretrain', session_id=session_id,
                                 expected_gid=COMMIT_CTX['expected_gid'])
            Logger(f'[FINAL] completion record published for {weight_path} / نُشرت شهادة الإكمال')


        if dist.is_initialized():
            dist.barrier(); dist.destroy_process_group()
    except ResumeError as exc:
        Logger(str(exc)); sys.exit(exc.code)