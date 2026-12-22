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
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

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
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, 
                         epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints', scaler=scaler)
            model.train()
            del state_dict

        del input_ids, labels, res, loss


# Base weights from the old synthetic sentence file must never seed a fine-tune. The whole
# point of the switch to real Arabic text is that answers are grounded in real prose; an SFT
# run started from out/pretrain_384.pth would re-import the memorised templates together with
# them, and the checkpoint name is the only thing telling the two models apart on disk.
# أوزان المتن الصناعي القديم مرفوضة كأساس للتدريب الموجه لأنها تعيد إدخال القوالب المحفوظة.
SYNTHETIC_BASE_WEIGHTS = ('pretrain_384.pth', 'pretrain_256.pth', 'pretrain_128.pth')


def check_base_weight(lm_config, args):
    """Refuse the synthetic-corpus base weights and a missing base weight / رفض وزن المتن الصناعي والوزن المفقود."""
    if args.from_weight == 'none':
        return
    moe_suffix = '_moe' if lm_config.use_moe else ''
    # init_model() always loads from save_dir='../out', so the guard resolves the same path.
    weight_path = os.path.join('../out', f'{args.from_weight}_{lm_config.hidden_size}{moe_suffix}.pth')
    if args.from_weight == 'pretrain' or os.path.basename(weight_path) in SYNTHETIC_BASE_WEIGHTS:
        Logger(f'[STOP] {weight_path} was trained on the synthetic sentence file '
               f'(dataset/pretrain_t2t_mini.jsonl). Fine-tuning has to start from the real-corpus '
               f'base: --from_weight pretrain_real -> out/pretrain_real_{lm_config.hidden_size}.pth, '
               f'or --from_weight none to skip any base. '
               f'لا يُبدأ التدريب الموجه من وزن المتن الصناعي؛ استخدم pretrain_real')
        raise SystemExit(2)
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
    parser = argparse.ArgumentParser(description="Wameed-LLM Full SFT / التدريب الكامل الموجه لـ Wameed-LLM")
    parser.add_argument("--save_dir", type=str, default="../out", help="Model save directory / مجلد حفظ النموذج")
    parser.add_argument('--save_weight', default='full_sft', type=str, help="Saved weight name prefix / بادئة اسم الوزن المحفوظ")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs / عدد جولات التدريب")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size / حجم الدفعة")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Initial learning rate / معدل التعلم الابتدائي")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup share of total steps, 0 disables it / نسبة الإحماء الخطي من إجمالي الخطوات، 0 للإيقاف")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device / جهاز التدريب")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type / نوع الاختلاط الدقيق")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Data loading threads / خيوط تحميل البيانات")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps / خطوات تجميع التدرجات")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold / عتبة قص التدرجات")
    parser.add_argument("--log_interval", type=int, default=100, help="Log print interval / فاصل طباعة السجلات")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval / فاصل حفظ النموذج")
    parser.add_argument('--hidden_size', default=384, type=int, help="Hidden layer dimension / بُعد الطبقة المخفية")
    parser.add_argument('--num_hidden_layers', default=6, type=int, help="Number of hidden layers / عدد الطبقات المخفية")
    parser.add_argument('--max_seq_len', default=340, type=int, help="Maximum truncation length during training (Arabic 1 token ≈ 2~4 chars) / أقصى طول اقتطاع أثناء التدريب (العربية: رمز ≈ 2~4 أحرف)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes) / استخدام بنية MoE (0=لا، 1=نعم)")
    parser.add_argument('--seed', default=42, type=int, help="Random seed (under DDP each rank uses seed+rank, each epoch uses seed+epoch) / البذرة العشوائية (تحت DDP كل rank يستخدم seed+rank، وكل جولة seed+epoch)")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_real_arabic.jsonl",
                        help="Training data path / مسار بيانات التدريب")
    parser.add_argument('--from_weight', default='pretrain_real', type=str,
                        help="Weight to train from; none trains without any base weight. "
                             "Use the corpus-trained base (pretrain_real), never the old synthetic one / "
                             "الوزن الذي يُبدأ منه التدريب؛ none يعني التدريب بدون وزن أساسي، ويُستخدم وزن المتن الحقيقي")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto detect & resume (0=no, 1=yes) / الكشف والاستئناف التلقائي (0=لا، 1=نعم)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb / استخدام wandb")
    parser.add_argument("--wandb_project", type=str, default="Wameed-Full-SFT", help="wandb project name / اسم مشروع wandb")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile for speedup (0=no, 1=yes) / استخدام torch.compile للتسريع (0=لا، 1=نعم)")
    args = parser.parse_args()

    # ========== 1. Initialize environment and random seeds / تهيئة البيئة والبذور العشوائية ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure directories, model parameters, check ckp / إعداد المجلدات ومعاملات النموذج وفحص نقاط التوقف ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = WameedConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    # Guards run before anything is loaded so a wrong base weight cannot be trained on.
    # الحارس يعمل قبل التحميل حتى لا يُتدرَّب على وزن خاطئ
    check_base_weight(lm_config, args)
    check_training_data(args)
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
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
        wandb_run_name = f"Wameed-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. Define model, data, optimizer / تعريف النموذج والبيانات والمُحسِّن ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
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
        setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping the first {start_step} steps, resuming from step {start_step + 1} / تخطي أول {start_step} خطوة والاستئناف من الخطوة {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. Clean up distributed processes / تنظيف العمليات الموزعة ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()