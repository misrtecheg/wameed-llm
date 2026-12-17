import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_wameed import WameedConfig
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


def distillation_loss(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):
    if student_logits.size(0) == 0 and reduction == 'batchmean':
        return student_logits.sum() * 0.0
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()

    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

    kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction=reduction
    )
    return (temperature ** 2) * kl


def train_epoch(epoch, loader, iters, teacher_model, lm_config_student, start_step=0, wandb=None, alpha=0.0, temperature=1.0):
    start_time = time.time()
    
    if teacher_model is not None:
        teacher_model.eval()
        teacher_model.requires_grad_(False)

    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        loss_mask = (labels[..., 1:] != -100).float()
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Forward pass (student model) / التمرير الأمامي لنموذج الطالب
        with autocast_ctx:
            res = model(input_ids)
            student_logits = res.logits[..., :-1, :].contiguous()

        # Teacher model forward pass (only under eval & no_grad) / التمرير الأمامي لنموذج المعلم فقط في وضع eval و no_grad
        if teacher_model is not None:
            with torch.no_grad():
                teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()
                vocab_size_student = student_logits.size(-1)
                teacher_logits = teacher_logits[..., :vocab_size_student]

        # ========== Compute the loss / حساب الخسائر ==========
        # 1) Ground-Truth CE Loss
        shift_labels = labels[..., 1:].contiguous()
        loss_mask_flat = loss_mask.view(-1)
        ce_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction='none'
        )
        ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
        if lm_config_student.use_moe: ce_loss = ce_loss_raw + res.aux_loss
        else: ce_loss = ce_loss_raw

        # 2) Distillation Loss
        if teacher_model is not None:
            distill_loss = distillation_loss(
                student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],
                teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],
                temperature=temperature
            )
        else:
            distill_loss = torch.tensor(0.0, device=args.device)

        # 3) Total loss = alpha * CE + (1-alpha) * Distill / الخسارة الإجمالية = alpha * CE + (1-alpha) * خسارة التقطير
        loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_ce_loss = ce_loss_raw.item()
            current_aux_loss = res.aux_loss.item() if lm_config_student.use_moe else 0.0
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, ce: {current_ce_loss:.4f}, aux_loss: {current_aux_loss:.4f}, distill: {distill_loss.item():.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
            
            if wandb:
                wandb.log({
                    "loss": current_loss,
                    "ce_loss": current_ce_loss,
                    "aux_loss": current_aux_loss,
                    "distill_loss": distill_loss.item() if teacher_model is not None else 0.0,
                    "learning_rate": current_lr,
                    "epoch_time": eta_min
                })

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config_student.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config_student, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()
            del state_dict

        del input_ids, labels, loss_mask, res, student_logits, ce_loss, distill_loss, loss


if __name__ == "__main__":
    # Simulates distilling a dense model from a MoE model; you can also distill a smaller student_hidden_size model from a larger teacher one / محاكاة تقطير نموذج dense من نموذج MoE، ويمكن أيضًا تقطير نموذج student_hidden_size أصغر من نموذج teacher_hidden_size أكبر
    parser = argparse.ArgumentParser(description="Wameed-LLM Knowledge Distillation / تقطير المعرفة في Wameed-LLM")
    parser.add_argument("--save_dir", type=str, default="../out", help="Model save directory / مجلد حفظ النموذج")
    parser.add_argument('--save_weight', default='full_dist', type=str, help="Saved weight name prefix / بادئة اسم الوزن المحفوظ")
    parser.add_argument("--epochs", type=int, default=6, help="Number of training epochs / عدد جولات التدريب")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size / حجم الدفعة")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Initial learning rate / معدل التعلم الابتدائي")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup share of total steps, 0 disables it / نسبة الإحماء الخطي من إجمالي الخطوات، 0 للإيقاف")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device / جهاز التدريب")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type / نوع الاختلاط الدقيق")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Data loading threads / خيوط تحميل البيانات")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps / خطوات تجميع التدرجات")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold / عتبة قص التدرجات")
    parser.add_argument("--log_interval", type=int, default=100, help="Log print interval / فاصل طباعة السجلات")
    parser.add_argument("--save_interval", type=int, default=100, help="Model save interval / فاصل حفظ النموذج")
    parser.add_argument("--max_seq_len", type=int, default=340, help="Maximum truncation length during training (Arabic 1 token ≈ 2~4 chars) / أقصى طول اقتطاع أثناء التدريب (العربية: رمز ≈ 2~4 أحرف)")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_t2t_mini.jsonl", help="Training data path / مسار بيانات التدريب")
    parser.add_argument('--student_hidden_size', default=768, type=int, help="Hidden layer dimension of the student model / بُعد الطبقة المخفية في نموذج الطالب")
    parser.add_argument('--student_num_layers', default=8, type=int, help="Number of hidden layers of the student model / عدد الطبقات المخفية في نموذج الطالب")
    parser.add_argument('--teacher_hidden_size', default=768, type=int, help="Hidden layer dimension of the teacher model / بُعد الطبقة المخفية في نموذج المعلم")
    parser.add_argument('--teacher_num_layers', default=8, type=int, help="Number of hidden layers of the teacher model / عدد الطبقات المخفية في نموذج المعلم")
    parser.add_argument('--student_use_moe', default=0, type=int, choices=[0, 1], help="Use MoE in the student model (0=no, 1=yes) / استخدام MoE في نموذج الطالب (0=لا، 1=نعم)")
    parser.add_argument('--teacher_use_moe', default=1, type=int, choices=[0, 1], help="Use MoE in the teacher model (0=no, 1=yes) / استخدام MoE في نموذج المعلم (0=لا، 1=نعم)")
    parser.add_argument('--from_student_weight', default='full_sft', type=str, help="Weight the student model starts from / الوزن الذي يبدأ منه نموذج الطالب")
    parser.add_argument('--from_teacher_weight', default='full_sft', type=str, help="Weight the teacher model starts from / الوزن الذي يبدأ منه نموذج المعلم")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto detect & resume (0=no, 1=yes) / الكشف والاستئناف التلقائي (0=لا، 1=نعم)")
    parser.add_argument('--alpha', default=0.5, type=float, help="CE loss weight, total loss = alpha*CE + (1-alpha)*KL / وزن خسارة CE، الخسارة الإجمالية = alpha*CE + (1-alpha)*KL")
    parser.add_argument('--temperature', default=1.5, type=float, help="Distillation temperature (recommended 1.0-2.0) / درجة حرارة التقطير (النطاق الموصى به 1.0-2.0)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb / استخدام wandb")
    parser.add_argument("--wandb_project", type=str, default="Wameed-Distillation", help="wandb project name / اسم مشروع wandb")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile for speedup (0=no, 1=yes) / استخدام torch.compile للتسريع (0=لا، 1=نعم)")
    args = parser.parse_args()

    # ========== 1. Initialize environment and random seeds / تهيئة البيئة والبذور العشوائية ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure directories, model parameters, check ckp / إعداد المجلدات ومعاملات النموذج وفحص نقاط التوقف ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config_student = WameedConfig(hidden_size=args.student_hidden_size, num_hidden_layers=args.student_num_layers, use_moe=bool(args.student_use_moe))
    lm_config_teacher = WameedConfig(hidden_size=args.teacher_hidden_size, num_hidden_layers=args.teacher_num_layers, use_moe=bool(args.teacher_use_moe))
    ckp_data = lm_checkpoint(lm_config_student, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. Set up mixed precision / إعداد الاختلاط الدقيق ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. Set up wandb / إعداد wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"Wameed-Distill-S{args.student_hidden_size}T{args.teacher_hidden_size}-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. Define the student and teacher models / تعريف نموذجي الطالب والمعلم ==========
    model, tokenizer = init_model(lm_config_student, args.from_student_weight, device=args.device)
    Logger(f'Student model total params: {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M / إجمالي معاملات نموذج الطالب: {sum(p.numel() for p in model.parameters()) / 1e6:.3f} مليون')
    teacher_model, _ = init_model(lm_config_teacher, args.from_teacher_weight, device=args.device)
    teacher_model.eval()
    teacher_model.requires_grad_(False)
    Logger(f'Teacher model total params: {sum(p.numel() for p in teacher_model.parameters()) / 1e6:.3f} M / إجمالي معاملات نموذج المعلم: {sum(p.numel() for p in teacher_model.parameters()) / 1e6:.3f} مليون')
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. Restore state from ckp / استعادة الحالة من نقطة التوقف ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. Compile and distributed wrapping / التصريف والتغليف الموزع ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. Start training / بدء التدريب ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping the first {start_step} steps, resuming from step {start_step + 1} / تخطي أول {start_step} خطوة والاستئناف من الخطوة {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, teacher_model, lm_config_student, start_step, wandb, args.alpha, args.temperature)
        else:
            train_epoch(epoch, loader, len(loader), teacher_model, lm_config_student, 0, wandb, args.alpha, args.temperature)
    
    # ========== 9. Clean up distributed processes / تنظيف العمليات الموزعة ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()