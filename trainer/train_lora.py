import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_wameed import WameedConfig
from dataset.lm_dataset import SFTDataset
from model.model_lora import save_lora, apply_lora
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, lora_params, start_step=0, wandb=None):
    start_time = time.time()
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
            torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            lora_save_path = f'{args.save_dir}/{args.lora_name}_{lm_config.hidden_size}{moe_suffix}.pth'
            # LoRA only saves the LoRA weights / حفظ أوزان LoRA فقط
            save_lora(model, lora_save_path)
            lm_checkpoint(lm_config, weight=args.lora_name, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()

        del input_ids, labels, res, loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wameed-LLM LoRA Fine-tuning / الضبط الدقيق بـ LoRA في Wameed-LLM")
    parser.add_argument("--save_dir", type=str, default="../out", help="Model save directory / مجلد حفظ النموذج")
    parser.add_argument("--lora_rank", default=16, type=int, help="LoRA rank / رتبة LoRA")
    parser.add_argument("--lora_alpha", default=None, type=float, help="LoRA alpha (defaults to rank, i.e. scaling=1) / معامل LoRA alpha (افتراضيًا يساوي الرتبة أي scaling=1)")
    parser.add_argument("--lora_name", type=str, default="lora_medical", help="LoRA weight name (e.g. lora_identity/lora_medical) / اسم وزن LoRA (مثل lora_identity/lora_medical)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs / عدد جولات التدريب")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size / حجم الدفعة")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Initial learning rate / معدل التعلم الابتدائي")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup share of total steps, 0 disables it / نسبة الإحماء الخطي من إجمالي الخطوات، 0 للإيقاف")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device / جهاز التدريب")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type / نوع الاختلاط الدقيق")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Data loading threads / خيوط تحميل البيانات")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps / خطوات تجميع التدرجات")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold / عتبة قص التدرجات")
    parser.add_argument("--log_interval", type=int, default=10, help="Log print interval / فاصل طباعة السجلات")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval / فاصل حفظ النموذج")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden layer dimension / بُعد الطبقة المخفية")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers / عدد الطبقات المخفية")
    parser.add_argument('--max_seq_len', default=340, type=int, help="Maximum truncation length during training (Arabic 1 token ≈ 2~4 chars) / أقصى طول اقتطاع أثناء التدريب (العربية: رمز ≈ 2~4 أحرف)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes) / استخدام بنية MoE (0=لا، 1=نعم)")
    parser.add_argument("--data_path", type=str, default="../dataset/lora_medical.jsonl", help="LoRA training data path / مسار بيانات تدريب LoRA")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="Weight to train from, default full_sft / الوزن الذي يُبدأ منه التدريب، الافتراضي full_sft")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto detect & resume (0=no, 1=yes) / الكشف والاستئناف التلقائي (0=لا، 1=نعم)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb / استخدام wandb")
    parser.add_argument("--wandb_project", type=str, default="Wameed-LoRA", help="wandb project name / اسم مشروع wandb")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile for speedup (0=no, 1=yes) / استخدام torch.compile للتسريع (0=لا، 1=نعم)")
    args = parser.parse_args()

    # ========== 1. Initialize environment and random seeds / تهيئة البيئة والبذور العشوائية ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure directories, model parameters, check ckp / إعداد المجلدات ومعاملات النموذج وفحص نقاط التوقف ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = WameedConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.lora_name, save_dir='../checkpoints') if args.from_resume==1 else None
    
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
        wandb_run_name = f"Wameed-LoRA-{args.lora_name}-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. Define model, apply LoRA, freeze non-LoRA parameters / تعريف النموذج وتطبيق LoRA وتجميد المعلمات غير-LoRA ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha)
    
    # Count parameters / إحصاء المعلمات
    total_params = sum(p.numel() for p in model.parameters())
    lora_params_count = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
    Logger(f"LLM total params: {total_params / 1e6:.3f} M / إجمالي معاملات LLM: {total_params / 1e6:.3f} مليون")
    Logger(f"LoRA params: {lora_params_count / 1e6:.3f} M / معاملات LoRA: {lora_params_count / 1e6:.3f} مليون")
    Logger(f"LoRA param share: {lora_params_count / total_params * 100:.2f}% / نسبة معاملات LoRA: {lora_params_count / total_params * 100:.2f}%")
    
    # Freeze non-LoRA parameters and collect LoRA parameters / تجميد المعلمات غير-LoRA وجمع معاملات LoRA
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True
            lora_params.append(param)
        else:
            param.requires_grad = False
    
    # ========== 6. Define data and optimizer / تعريف البيانات والمُحسِّن ==========
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(lora_params, lr=args.learning_rate)
    
    # ========== 7. Restore state from ckp / استعادة الحالة من نقطة التوقف ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 8. Compile and distributed wrapping / التصريف والتغليف الموزع ==========
    if args.use_compile == 1:
        args.use_compile = 0
        Logger('[LoRA] monkey-patch forward is incompatible with torch.compile, use_compile has been disabled automatically / ربط forward الاحتكاري غير متوافق مع torch.compile، تم تعطيل use_compile تلقائيًا')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 9. Start training / بدء التدريب ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping the first {start_step} steps, resuming from step {start_step + 1} / تخطي أول {start_step} خطوة والاستئناف من الخطوة {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, lora_params, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), lora_params, 0, wandb)
    
    # ========== 10. Clean up distributed processes / تنظيف العمليات الموزعة ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()