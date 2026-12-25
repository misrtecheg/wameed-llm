"""
Collection of training utility functions / مجموعة دوال المساعدة للتدريب
"""
import os
import sys
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import ast
import io
import json
import operator
import random
import re
import math
import hashlib
import shutil
import time
import uuid
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from model.model_wameed import WameedForCausalLM
from wameed.storage.atomic import flush_and_fsync, replace_with_retry
from wameed.storage.integrity import sha256_file
from wameed.storage.locks import (
    HELD_TOKEN_LOCKS, HELD_TOKEN_PIDS, acquire_checkpoint_lock,
    checkpoint_lock_guard_path, lock_is_stale, pid_is_alive, read_lock_file,
    release_checkpoint_lock, try_acquire_under_guard, write_lock_owner,
)
from wameed.runtime.checkpoints import schema as ck_schema
from wameed.runtime.checkpoints import ownership as ck_ownership
from wameed.runtime.checkpoints import writer as ck_writer
from wameed.runtime.checkpoints import commit as ck_commit
from wameed.runtime.checkpoints import retention as ck_retention
from wameed.runtime.checkpoints import validation as ck_validation
from wameed.runtime.checkpoints import reader as ck_reader
from wameed.runtime.checkpoints import optimizer as ck_optimizer
from wameed.runtime.checkpoints import random_state as ck_random_state
from wameed.runtime.checkpoints import resume as ck_resume

# ======== Vocabulary size taken from the tokenizer / حجم المفردات من المجزّئ ========
def load_tokenizer_vocab_size(tokenizer_json):
    """Read the vocabulary size from a ``tokenizers`` JSON file.

    The embedding table used to be built at a fixed size whatever the tokenizer
    contained, so weights and tokenizer disagreed and loading a checkpoint
    failed. The size is now read from the vocabulary file itself.
    كان حجم مصفوفة التضمين ثابتا مهما كان المجزّئ، فتختلف الأوزان عنه ويفشل
    التحميل؛ الآن يُقرأ الحجم من ملف القاموس نفسه.
    """
    with open(tokenizer_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    ids = list(data.get('model', {}).get('vocab', {}).values())
    ids += [t['id'] for t in data.get('added_tokens', []) if t.get('id') is not None]
    if not ids:
        raise ValueError(f'No vocabulary found in {tokenizer_json} / لا يوجد قاموس في {tokenizer_json}')
    return max(ids) + 1


# ======== Model parameter count / عدد معاملات النموذج ========
def get_model_params(model, config):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


# ======== Main process check / التحقق من العملية الرئيسية ========
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# ======== Logging / التسجيل ========
def Logger(content):
    if is_main_process():
        print(content)


# ======== Mixed precision type / نوع الاختلاط الدقيق ========
def resolve_dtype(dtype, device):
    if dtype != "bfloat16" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return dtype
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(f"{torch.cuda.get_device_name(device)} does not natively support bfloat16, falling back to float16 / لا يدعم {torch.cuda.get_device_name(device)} bfloat16 بشكل أصلي، تم التراجع إلى float16")
    return "float16"


# ======== Learning rate / معدل التعلم ========
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    # Training loops pass one-based steps; step 0 is before the first update.
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


# ======== Distributed initialization / تهيئة التشغيل الموزع ========
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # Not DDP mode / وضع غير DDP

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


# ======== Random seed / البذرة العشوائية ========
def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======== Checkpoint saving & resume / حفظ نقاط التوقف واستئناف التدريب ========
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if lm_config.use_moe else ''
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        _replace_with_retry(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # Load mode / وضع التحميل
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU count changed ({saved_ws}→{current_ws}), step automatically converted to {ckp_data["step"]} / تغيّر عدد وحدات GPU ({saved_ws}→{current_ws})، تم تحويل step تلقائيًا إلى {ckp_data["step"]}')
            return ckp_data
        return None


# ======== Model initialization / تهيئة النموذج ========
def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out', device='cuda'):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    # Keep the embedding table and the tokenizer in step even if the caller built the
    # config without a vocabulary size. / تُوائم مصفوفة التضمين مع المجزّئ حتى لو بُني الإعداد بلا حجم.
    if len(tokenizer) != lm_config.vocab_size:
        Logger(f'Adjusting vocab_size {lm_config.vocab_size} -> {len(tokenizer)} from {tokenizer_path}')
        lm_config.vocab_size = len(tokenizer)
    model = WameedForCausalLM(lm_config)

    if from_weight != 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        rr = inspect_completion_record(weight_path)
        if rr.state == 'valid':
            sel = rr.selection
            _check_selection_config(sel, lm_config, tokenizer_identity(tokenizer), len(tokenizer))
            weights = sel.load_weight()
            model.load_state_dict(weights, strict=True)
            del weights
        elif rr.state == 'absent':
            if os.path.exists(_ref_path(weight_path)):
                raise ResumeError(8, f'[BASE] {weight_path} has a committed generation reference but no completion record; refusing alias fallback / مخرج غير مكتمل')
            # Raw historical/intermediate weight without any record or generation reference.
            # Weight files hold tensors only, so weights_only=True is enough and cannot run
            # code from a checkpoint. / ملفات الأوزان tensors فقط، لذا weights_only=True كافية
            weights = torch.load(weight_path, map_location='cpu', weights_only=True)
            model.load_state_dict(weights, strict=False)
            del weights
        else:
            raise ResumeError(8, f'[BASE] {weight_path} has a present but INVALID completion record ({rr.state}: {rr.reason}); refusing / سجل الأساس تالف')

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


def init_model_protected(lm_config, from_weight='none', tokenizer_path='../model', save_dir='../out',
                         device='cuda', allow_legacy_base=False, legacy_base_sha256=None):
    """Protected pretrain warm-start entry point (C11). Scratch, certified warm start and
    read-only legacy import stay separate. A raw historical weight without any record or
    generation reference is loaded only with explicit legacy opt-in, an independently
    supplied SHA-256 digest and finite, strictly compatible tensors. No completion record
    or generation reference is ever created for it and no tokenizer identity is inferred
    from it. / نقطة بداية محمية للتدريب المسبق تفصل البدء من الصفر والوزن الموثّق والاستيراد القديم."""
    ensure_utf8_console()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if len(tokenizer) != lm_config.vocab_size:
        Logger(f'Adjusting vocab_size {lm_config.vocab_size} -> {len(tokenizer)} from {tokenizer_path}')
        lm_config.vocab_size = len(tokenizer)
    if from_weight == 'none':
        Logger('[INIT] explicit from-scratch pretrain: no base weight / بدء صريح من الصفر')
        model = WameedForCausalLM(lm_config)
    else:
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        rr = inspect_completion_record(weight_path)
        if rr.state == 'valid':
            sel = rr.selection
            _check_selection_config(sel, lm_config, tokenizer_identity(tokenizer), len(tokenizer),
                                    expected_stage='pretrain')
            weights = sel.load_weight()
            model = WameedForCausalLM(lm_config)
            model.load_state_dict(weights, strict=True)
            del weights
            Logger(f'[BASE] certified pretrain warm start verified via completion record: {weight_path}')
        elif rr.state == 'absent':
            if os.path.exists(_ref_path(weight_path)):
                raise ResumeError(8, f'[BASE] {weight_path} has a committed generation reference but no completion record; an intermediate or unpublished output cannot seed training / مخرج أساس غير مكتمل')
            if not allow_legacy_base:
                raise ResumeError(8, f'[STOP] {weight_path} has no completion record; raw legacy warm start is disabled. Pass --allow_legacy_base 1 WITH --legacy_base_sha256 to import a documented legacy weight READ-ONLY / الأساس غير موثّق')
            supplied = (legacy_base_sha256 or '').strip().lower()
            if not supplied:
                raise ResumeError(8, '[STOP] legacy warm start requires independent operator evidence --legacy_base_sha256 identifying the approved weight; never derived from the candidate / دليل المشغّل مفقود')
            weights, actual_sha = _load_legacy_pinned(weight_path, supplied, 'warm-start weight')
            model = WameedForCausalLM(lm_config)
            if not isinstance(weights, dict) or not weights:
                raise ResumeError(8, f'[STOP] legacy warm-start weight {weight_path} payload is not a non-empty state dict / حمولة الوزن القديم غير صالحة')
            expected = model.state_dict()
            missing = sorted(set(expected) - set(weights))
            extra = sorted(set(weights) - set(expected))
            if missing or extra:
                detail = []
                if missing:
                    detail.append(f'missing={missing[:5]}')
                if extra:
                    detail.append(f'extra={extra[:5]}')
                raise ResumeError(8, f'[STOP] legacy warm-start weight {weight_path} is not strictly compatible with the model: {", ".join(detail)} / وزن قديم غير مطابق')
            for k in sorted(expected):
                v = weights[k]
                if not isinstance(v, torch.Tensor):
                    raise ResumeError(8, f'[STOP] legacy warm-start weight {weight_path} entry {k!r} is not a tensor / قيمة غير موتر')
                if tuple(v.shape) != tuple(expected[k].shape):
                    raise ResumeError(8, f'[STOP] legacy warm-start weight {weight_path} entry {k!r} shape {tuple(v.shape)} != expected {tuple(expected[k].shape)} / شكل غير مطابق')
                if v.is_complex() or not bool(torch.isfinite(v).all()):
                    raise ResumeError(8, f'[STOP] legacy warm-start weight {weight_path} entry {k!r} has non-finite values / قيم غير منتهية')
            model.load_state_dict(weights, strict=True)
            del weights
            Logger(f'[LEGACY] warm-start weight {weight_path} has NO completion record; importing documented legacy weight READ-ONLY against operator evidence, bytes={os.path.getsize(weight_path)}, sha256={actual_sha}. No certificate is issued for it and no tokenizer identity is inferred / استيراد قراءة فقط دون شهادة')
        else:
            raise ResumeError(8, f'[BASE] {weight_path} has a present but INVALID completion record ({rr.state}: {rr.reason}); refusing / سجل الأساس تالف')
    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


# ======== Skip-batch sampler / عيّن تخطي الدفعات ========
class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


# ======== Reward model / نموذج المكافأة ========
class LMForRewardModel:
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\nThe above is the conversation history. My new question is:\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


# ======== Safe math expression evaluation / تقييم آمن للتعبيرات الرياضية ========
def safe_math_eval(expression):
    """Evaluate a model-generated math expression: supports + - * / // % **, whitelisted math functions and pi/e/tau constants. / يقيّم التعابير الرياضية المولّدة من النموذج: تدعم + - * / // % ** ودوال math المسموحة وثوابت pi/e/tau."""
    def pow_guard(base, exp):  # All exponentiation goes through here, blocking inputs like 9**9**9 / 10**99999 that would hang the process / كل عمليات الأس تمر من هنا، لمنع مدخلات مثل 9**9**9 و10**99999 التي تُجمّد العملية
        if abs(exp) > 1e4 or (abs(base) > 1 and abs(exp) * math.log10(abs(base)) > 100): raise ValueError('Exponent result too large / نتيجة الأس كبيرة جدًا')
        return base ** exp
    def resolve(node):  # Supports both sqrt(4) and math.sqrt(4) spellings / يدعم كتابتَي sqrt(4) وmath.sqrt(4)
        if isinstance(node, ast.Name): return node.id
        if isinstance(node, ast.Attribute) and getattr(node.value, 'id', '') == 'math': return node.attr
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
        name = resolve(node)
        if name in consts: return consts[name]
        if isinstance(node, ast.UnaryOp): return unary_ops[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp): return bin_ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and not node.keywords: return funcs[resolve(node.func)](*map(walk, node.args))
        raise ValueError(f'Unsupported expression syntax: {type(node).__name__} / صيغة تعبير غير مدعومة: {type(node).__name__}')
    consts = {'pi': math.pi, 'e': math.e, 'tau': math.tau}
    funcs = {'pow': pow_guard, **{n: getattr(math, n) for n in 'sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc fabs fmod hypot gcd degrees radians'.split()}}
    bin_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: pow_guard}
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    chars = str.maketrans({'^': '**', '×': '*', '÷': '/', '−': '-', '²': '**2', '³': '**3'})
    expr = str(expression).translate(chars).strip()
    if not expr or len(expr) > 512: raise ValueError('Expression is empty or too long / التعبير فارغ أو طويل جدًا')
    try:
        return walk(ast.parse(expr, mode='eval').body)
    except (KeyError, SyntaxError, TypeError):
        raise ValueError('Unsupported expression syntax / صيغة تعبير غير مدعومة') from None


# ======== Repetition penalty / عقوبة التكرار ========
def rep_penalty(text, n=3, cap=0.5):
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0


# =====================================================================
# W01/W02 explicit-resume & valid-final-output protection (P1 additions).
# These are used ONLY by the two protected trainers (pretrain, full_sft);
# the shared lm_checkpoint behaviour for the other trainers is unchanged.
# إضافات حماية تُستخدم في المدرّبين المحميين فقط، ولم يتغيّر سلوك البقية.
# =====================================================================

ResumeError = ck_schema.ResumeError
ensure_utf8_console = ck_schema.ensure_utf8_console


# ---- P1-R1: completion-record schema, session, tokenizer identity, pair check ----
RECORD_SCHEMA = ck_schema.RECORD_SCHEMA
GENREF_SCHEMA = ck_schema.GENREF_SCHEMA
GENREF_LEGACY_SCHEMA = ck_schema.GENREF_LEGACY_SCHEMA
RESUME_FORMAT = ck_schema.RESUME_FORMAT
PARAMTRACE_SCHEMA = ck_schema.PARAMTRACE_SCHEMA
SPECIAL_TOKEN_ATTRS = ck_schema.SPECIAL_TOKEN_ATTRS
new_session_id = ck_schema.new_session_id
TOKENIZER_IDENTITY_VERSION = ck_schema.TOKENIZER_IDENTITY_VERSION
_tokenizer_backend_serialization = ck_schema._tokenizer_backend_serialization
tokenizer_identity = ck_schema.tokenizer_identity


def _fsync_write_handle(fh):
    return ck_writer.fsync_write_handle(fh)


def _atomic_copy(src, dst):
    return ck_writer.atomic_copy(src, dst, replace_fn=lambda tmp, path: _replace_with_retry(tmp, path))


def _assert_pair_consistent(weight_file, resume_file):
    return ck_validation.assert_pair_consistent(weight_file, resume_file)


VerifiedSelection = ck_reader.VerifiedSelection


class RecordResult:
    """Typed completion-record inspection: state is one of 'absent', 'unreadable',
    'invalid', 'valid'. Lets callers tell a genuine no-record output from a corrupt or
    mismatched one. A valid result carries the immutable VerifiedSelection that every
    loader must use instead of re-resolving aliases. حالة سجل نوعية لتمييز الغياب عن التلف."""
    def __init__(self, state, ok, reason, record=None, selection=None):
        self.state = state
        self.ok = ok
        self.reason = reason
        self.record = record
        self.selection = selection
        self.weight_path = selection.weight_path if selection is not None else None
        self.resume_path = selection.resume_path if selection is not None else None


resolve_base_weight_sha256 = ck_schema.resolve_base_weight_sha256
resolve_weight_path = ck_schema.resolve_weight_path
resolve_resume_path = ck_schema.resolve_resume_path


def atomic_torch_save(obj, path):
    return ck_writer.atomic_torch_save(obj, path, replace_fn=lambda tmp, target: _replace_with_retry(tmp, target))


build_run_meta = ck_schema.build_run_meta



def save_resume(lm_config, weight, model, optimizer, scaler, epoch, step, run_meta, resume_dir, wandb=None):
    return ck_writer.save_resume(lm_config, weight, model, optimizer, scaler, epoch, step,
                                 run_meta, resume_dir, wandb=wandb,
                                 atomic_save=lambda obj, path: atomic_torch_save(obj, path))


_is_int = ck_schema.is_int
expected_update_attempts = ck_schema.expected_update_attempts
next_epoch_save_step = ck_schema.next_epoch_save_step
# run-scoped / record fields are intentionally NOT part of the resume identity check
_RESUME_SKIP_KEYS = ck_schema.RESUME_SKIP_KEYS


def capture_rng_state():
    return ck_random_state.capture_rng_state()


def restore_rng_state(state):
    return ck_random_state.restore_rng_state(state)


def _validate_scaler_state(state, require_scaler=False):
    return ck_optimizer.validate_scaler_state(state, require_scaler=require_scaler)


def _validate_rng_state(state):
    return ck_random_state.validate_rng_state(state)


def _validate_param_trace(trace, ckp, model, optimizer, saved_state_ids, group_ids):
    return ck_optimizer.validate_param_trace(trace, ckp, model, optimizer, saved_state_ids, group_ids)


def _is_real_number(v):
    return ck_optimizer.is_real_number(v)


def _validate_betas(betas, gi):
    return ck_optimizer.validate_betas(betas, gi)


def _norm_setting(v):
    return ck_optimizer.norm_setting(v)


def _validate_optimizer_group_settings(opt, optimizer, is_new_format):
    return ck_optimizer.validate_optimizer_group_settings(opt, optimizer, is_new_format)


def load_resume_strict(resume_path, expect_meta, require_meta=True, require_scaler=False,
                       model=None, optimizer=None, require_session=False, payload_bytes=None):
    return ck_resume.load_resume_strict(
        resume_path, expect_meta, require_meta=require_meta, require_scaler=require_scaler,
        model=model, optimizer=optimizer, require_session=require_session,
        payload_bytes=payload_bytes)



_record_path = ck_schema.record_path
_ref_path = ck_schema.ref_path
_lock_path = ck_schema.lock_path
_lock_guard_path = ck_schema.lock_guard_path


def _replace_with_retry(tmp, path, attempts=50):
    return ck_writer.replace_with_retry(tmp, path, attempts=attempts, clock=time)


def write_atomic_text(path, text):
    return ck_writer.write_atomic_text(path, text,
                                       replace_fn=lambda tmp, target: _replace_with_retry(tmp, target))


# ---- recoverable generation commit / resolve (R1-E) ----
# Deterministic test hooks; the shipped trainers never set them.
_COMMIT_HOOK = ck_commit.COMMIT_HOOK
_PUBLISH_HOOK = {'fail_before_record': False}


_HELD_LOCKS = ck_ownership.HELD_LOCKS
_HELD_LOCK_PIDS = ck_ownership.HELD_LOCK_PIDS


def _pid_alive(pid):
    return ck_ownership.pid_alive(pid)


def _read_lock(lp):
    return ck_ownership.read_lock(lp)


def _lock_stale(lp):
    return ck_ownership.lock_stale(lp, clock=time, pid_check=_pid_alive)


def _write_lock_owner(lp, token):
    return ck_ownership.write_lock_owner(lp, token)


def _try_acquire_under_guard(lp, token):
    return ck_ownership.try_acquire_under_guard(lp, token, lambda path: _lock_stale(path))


def _acquire_lock(base_path, timeout=None):
    """Single-writer lock so a competing process cannot interleave a generation commit.
    Records pid + a per-acquisition token; a live owner never loses its lock regardless of
    file age and only its token can release it. قفل كاتب واحد يمنع تداخل جيلين."""
    return ck_ownership.acquire_lock(
        base_path, timeout=timeout,
        stale_check=lambda path: _lock_stale(path), clock=time)


def _release_lock(lp, token=None):
    """Remove the lock ONLY when the caller owns it (matching acquisition token).
    Returns True when removed; a non-owner attempt leaves the lock untouched."""
    return ck_ownership.release_lock(lp, token=token, clock=time)


OWNER_SCHEMA = ck_schema.OWNER_SCHEMA
_owner_path = ck_schema.owner_path
_GID_RE = ck_schema._GID_RE
_SHA256_RE = ck_schema._SHA256_RE
_valid_gid = ck_schema.valid_gid
_valid_sha256 = ck_schema.valid_sha256
_valid_size = ck_schema.valid_size
_valid_ref_relpath = ck_schema.valid_ref_relpath
_valid_ref_position = ck_schema.valid_ref_position
_valid_string_list = ck_schema.valid_string_list


_valid_genref_v2 = ck_schema.valid_genref_v2


_load_ref_readonly = ck_ownership.load_ref_readonly
_read_owner_legacy_only = ck_ownership.read_owner_legacy_only
read_committed_state = ck_ownership.read_committed_state
_read_owner = ck_ownership.read_owner


def _write_owner(weight_path, session_id):
    return ck_ownership.write_owner(
        weight_path, session_id, write_text=lambda path, text: write_atomic_text(path, text))


_check_session_owner = ck_ownership.check_session_owner


DESTBIND_SCHEMA = ck_schema.DESTBIND_SCHEMA
PAYLOADBIND_SCHEMA = ck_schema.PAYLOADBIND_SCHEMA
_binding_path = ck_schema.binding_path
paths_same = ck_schema.paths_same
_binding_target_payload = ck_ownership.binding_target_payload
_load_binding_readonly = ck_ownership.load_binding_readonly
_binding_matches_target = ck_ownership.binding_matches_target


def _acquire_dest_locks(weight_path, resume_path, timeout=None):
    """Acquire the writer locks for BOTH output destinations in a deterministic order.
    On partial acquisition failure every already-held lock is released; otherwise a
    refused contender would leave a new lock file behind."""
    return ck_ownership.acquire_dest_locks(
        weight_path, resume_path, timeout=timeout,
        acquire_lock_fn=_acquire_lock, release_lock_fn=_release_lock)


check_destination_targets = ck_ownership.check_destination_targets


def make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=None,
                       session_counters=None):
    return ck_writer.make_pair_payloads(
        model, optimizer, scaler, epoch, step, run_meta, wandb=wandb,
        session_counters=session_counters, capture_rng_state_fn=capture_rng_state)


def _file_meta(path):
    return ck_writer.file_meta(path)


def commit_generation(weight_path, resume_path, weight_obj, resume_data, artifacts_root=None,
                      allow_new_session=False, expected_prev_gid=None, expected_owner_session=None):
    writer = ck_writer.CheckpointWriter(
        write_text=lambda path, text: write_atomic_text(path, text),
        atomic_save=lambda obj, path: atomic_torch_save(obj, path),
        atomic_copy_fn=lambda src, dst: _atomic_copy(src, dst),
        file_meta_fn=lambda path: _file_meta(path),
        assert_pair_fn=lambda weight_file, resume_file: _assert_pair_consistent(weight_file, resume_file))
    return ck_commit.commit_generation(
        weight_path, resume_path, weight_obj, resume_data, artifacts_root=artifacts_root,
        allow_new_session=allow_new_session, expected_prev_gid=expected_prev_gid,
        expected_owner_session=expected_owner_session, writer=writer,
        acquire_dest_locks_fn=lambda weight_path_arg, resume_path_arg: _acquire_dest_locks(
            weight_path_arg, resume_path_arg),
        release_lock_fn=lambda lock_path: _release_lock(lock_path),
        prune_generations_fn=lambda *args, **kwargs: _prune_generations(*args, **kwargs),
        commit_hook=_COMMIT_HOOK)


def _prune_generations(weight_path, resume_path, keep_gid, keep_gids=(), owned_gids=None):
    return ck_retention.prune_generations(
        weight_path, resume_path, keep_gid, keep_gids=keep_gids, owned_gids=owned_gids)



def read_verified_member_bytes(path, ent, key='artifact'):
    return ck_reader.CheckpointReader().read_verified_member_bytes(path, ent, key=key)


def resolve_committed(weight_path, resume_path, allow_legacy_uncommitted=False):
    return ck_reader.CheckpointReader().resolve_committed(
        weight_path, resume_path, allow_legacy_uncommitted=allow_legacy_uncommitted)


def validate_committed_loaded(ref, canonical_weight, canonical_resume, w_act, r_act, ckp,
                              allow_legacy=False):
    return ck_validation.validate_committed_loaded(
        ref, canonical_weight, canonical_resume, w_act, r_act, ckp, allow_legacy=allow_legacy)


def _record_files_entry(path, root):
    return ck_validation.record_files_entry(path, root)


def _resolve_entry(ent, root):
    return ck_validation.resolve_entry(ent, root)


def _entry_matches(ent, root):
    return ck_validation.entry_matches(ent, root)


def _validate_record_binding(record, ckp, w_act, r_act, inspected_weight_path=None):
    return ck_validation.validate_record_binding(
        record, ckp, w_act, r_act, inspected_weight_path=inspected_weight_path)


def inspect_completion_record(weight_path, expected_stage=None, expected_session_id=None, artifacts_root=None):
    """Strict typed gate (R1-A). Validates schema/version, expected stage, a nonempty session,
    a completed plan, BOTH file entries (recorded path, size, sha256), re-checks the FP16
    export against the checkpoint model, and binds the record to the real checkpoint metadata
    and terminal counters. Returns an immutable VerifiedSelection on success so callers load
    the exact certified pair instead of re-resolving pointers/aliases.
    بواب سجل صارم يميّز الغياب عن التلف ويعيد اختيارًا غير قابل للتغيير."""
    rec_path = _record_path(weight_path)
    if not os.path.exists(rec_path):
        return RecordResult('absent', False, 'no completion record (intermediate or undocumented output)', None)
    try:
        with open(rec_path, encoding='utf-8') as fh:
            record = json.loads(fh.read())
    except Exception as exc:
        return RecordResult('unreadable', False, f'unreadable completion record: {type(exc).__name__}', None)
    if not isinstance(record, dict) or record.get('schema') != RECORD_SCHEMA:
        return RecordResult('invalid', False, 'completion record schema/version mismatch', record)
    if record.get('stage') not in ('pretrain', 'full_sft'):
        return RecordResult('invalid', False, 'completion record stage missing or unknown', record)
    if expected_stage is not None and record.get('stage') != expected_stage:
        return RecordResult('invalid', False, f'record stage {record.get("stage")!r} != required {expected_stage!r}', record)
    sid = record.get('session_id')
    if not sid or not isinstance(sid, str):
        return RecordResult('invalid', False, 'completion record has no session id', record)
    if expected_session_id is not None and sid != expected_session_id:
        return RecordResult('invalid', False, 'completion record session id mismatch', record)
    if record.get('plan_complete') is not True:
        return RecordResult('invalid', False, 'completion record plan is not marked complete', record)
    files = record.get('files', {})
    if not isinstance(files, dict) or 'weight' not in files or 'resume' not in files:
        return RecordResult('invalid', False, 'record must bind BOTH weight and resume entries', record)
    w, r = files['weight'], files['resume']
    for name, ent in (('weight', w), ('resume', r)):
        if not isinstance(ent, dict) or ent.get('sha256') is None or ent.get('bytes') is None \
                or (not ent.get('path') and not ent.get('relpath')):
            return RecordResult('invalid', False, f'{name} record entry is incomplete', record)
    root = os.path.abspath(artifacts_root or os.path.dirname(os.path.abspath(weight_path)))
    w_ok, w_act = _entry_matches(w, root)
    if not w_ok:
        return RecordResult('invalid', False, 'weight content/path changed versus completion record', record)
    r_ok, r_act = _entry_matches(r, root)
    if not r_ok or r_act is None:
        return RecordResult('invalid', False, 'resume file missing or changed versus completion record', record)
    try:
        _assert_pair_consistent(w_act, r_act)
    except ResumeError as exc:
        return RecordResult('invalid', False, f'weight/resume generation mismatch: {exc.msg}', record)
    try:
        ckp = torch.load(r_act, map_location='cpu', weights_only=True)
    except Exception as exc:
        return RecordResult('invalid', False, f'resume unreadable during record verification: {type(exc).__name__}', record)
    b_ok, b_reason = _validate_record_binding(record, ckp, w_act, r_act, weight_path)
    if not b_ok:
        return RecordResult('invalid', False, b_reason, record)
    gid = (record.get('generation') or {}).get('gid')
    selection = VerifiedSelection(
        weight_path=w_act, resume_path=r_act,
        weight_sha256=w.get('sha256'), resume_sha256=r.get('sha256'),
        weight_bytes=w.get('bytes'), resume_bytes=r.get('bytes'),
        record=record, run_meta=ckp['run_meta'], gid=gid)
    return RecordResult('valid', True, 'final output verified', record, selection=selection)


def publish_final_output(weight_path, resume_path, run_meta, stage, session_id=None, artifacts_root=None,
                         expected_gid=None, allow_legacy_uncommitted=False):
    """Certify the COMMITTED generation pair: resolve it, verify final counters + FP16-vs-
    checkpoint tensor equality + finite values, then atomically publish a record binding both
    entries and the run identity. Never certifies a scratch/mid-plan/absent-session state.
    يوثّق الجيل المنشور بعد التحقق ثم ينشر سجلًا ذرّيًا."""
    ensure_utf8_console()
    if stage not in ('pretrain', 'full_sft'):
        raise ResumeError(10, f'[FINAL] publish requires a known stage, got {stage!r} / مرحلة غير معروفة')
    if not session_id or not isinstance(session_id, str):
        raise ResumeError(6, '[FINAL] publish requires a nonempty session id / معرّف جلسة مفقود')
    owner = _read_owner(weight_path)
    if owner is not None:
        if owner.get('schema') != OWNER_SCHEMA:
            raise ResumeError(10, f'[FINAL] target ownership marker is unreadable: {_owner_path(weight_path)} / علامة المالك تالفة')
        if owner.get('session_id') != session_id:
            raise ResumeError(10, f'[FINAL] target is owned by session {owner.get("session_id")!r}, not {session_id!r} / جلسة أخرى تملك الهدف')
    locks = _acquire_dest_locks(weight_path, resume_path)
    try:
        check_destination_targets(weight_path, resume_path,
                                  allow_legacy_uncommitted=allow_legacy_uncommitted)
        # Recheck ownership under the writer locks immediately before publication.
        state, ref_now = _load_ref_readonly(weight_path)
        if state == 'invalid':
            raise ResumeError(10, f'[FINAL] committed generation reference is unreadable: {_ref_path(weight_path)} / مرجع الجيل تالف')
        owner_now = _read_owner(weight_path)
        if owner_now is not None:
            if owner_now.get('schema') != OWNER_SCHEMA:
                raise ResumeError(10, f'[FINAL] target ownership marker is unreadable: {_owner_path(weight_path)} / علامة المالك تالفة')
            if owner_now.get('session_id') != session_id:
                raise ResumeError(10, f'[FINAL] target is owned by session {owner_now.get("session_id")!r}, not {session_id!r} / جلسة أخرى تملك الهدف')
        if state == 'ok' and isinstance(ref_now, dict) and ref_now.get('schema') == GENREF_SCHEMA:
            if ref_now.get('owner_session') is not None and ref_now.get('owner_session') != session_id:
                raise ResumeError(10, f'[FINAL] committed generation owner {ref_now.get("owner_session")!r} != publisher {session_id!r} / مالك الجيل لا يطابق الناشر')
        if expected_gid is not None:
            gid_now = ref_now.get('gid') if isinstance(ref_now, dict) else None
            if state != 'ok' or gid_now != expected_gid:
                raise ResumeError(10, f'[FINAL] stale publisher: expected committed generation {expected_gid!r} but current is {gid_now!r} / ناشر متأخر')
        w_act, r_act, _ref = resolve_committed(
            weight_path, resume_path, allow_legacy_uncommitted=allow_legacy_uncommitted)
        for p in (w_act, r_act):
            if not os.path.exists(p):
                raise ResumeError(6, f'[FINAL] required committed output missing: {p} / مخرج إلزامي مفقود')
        _assert_pair_consistent(w_act, r_act)
        ckp = torch.load(r_act, map_location='cpu', weights_only=True)
        validate_committed_loaded(_ref, weight_path, resume_path, w_act, r_act, ckp,
                                  allow_legacy=allow_legacy_uncommitted)
        e, st = int(ckp['epoch']), int(ckp['step'])
        rmeta = ckp.get('run_meta') or {}
        E, B = rmeta.get('epochs'), rmeta.get('iters_per_epoch')
        if not _is_int(E) or not _is_int(B) or not (e == E - 1 and st == B):
            raise ResumeError(10, f'[FINAL] cannot certify an incomplete plan position (epoch={e}, step={st}, E={E}, B={B}) / الخطة غير مكتملة')
        root = os.path.abspath(artifacts_root or os.path.dirname(os.path.abspath(weight_path)))
        if _PUBLISH_HOOK['fail_before_record']:
            raise RuntimeError('[TEST] injected failure just before publication')
        w_ent = _record_files_entry(w_act, root)
        r_ent = _record_files_entry(r_act, root)
        record = {
            'schema': RECORD_SCHEMA, 'stage': stage, 'session_id': session_id,
            'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'plan_complete': True,
            'final_position': {'epoch': e, 'step': st},
            'artifacts_root': root,
            'run_meta': run_meta,
            'generation': {
                'gid': _ref.get('gid') if isinstance(_ref, dict) else None,
                'weight_relpath': w_ent['relpath'],
                'resume_relpath': r_ent['relpath'],
            },
            'target': {
                'weight': os.path.basename(os.path.abspath(weight_path)),
                'resume': os.path.basename(os.path.abspath(resume_path)),
            },
            'files': {'weight': w_ent, 'resume': r_ent},
        }
        # Validate the FULL candidate record against the selected checkpoint under the
        # held locks before replacing any previously valid completion record.
        ok_bind, bind_reason = _validate_record_binding(record, ckp, w_act, r_act, weight_path)
        if not ok_bind:
            raise ResumeError(10, f'[FINAL] candidate completion record rejected: {bind_reason} / سجل إكمال مرفوض')
        rec = write_atomic_text(_record_path(weight_path), json.dumps(record, ensure_ascii=False, indent=2))
        return rec, record
    finally:
        for _lp in reversed(locks):
            _release_lock(_lp)


def verify_final_output(weight_path, expected_stage=None, expected_session_id=None, artifacts_root=None):
    """Boolean gate over inspect_completion_record; returns (ok, reason, record). Rejects an
    intermediate output, a wrong stage/session, a changed weight or a missing/tampered resume.
    بوابة صح/خطأ فوق الفحص النوعي."""
    rr = inspect_completion_record(weight_path, expected_stage, expected_session_id, artifacts_root)
    return rr.ok, rr.reason, rr.record



def _load_legacy_pinned(weight_path, expected_sha256=None, label='weight'):
    """Read a historical raw weight through the same bytes that are hashed; an
    independently supplied expected digest, when given, must match exactly."""
    try:
        with open(weight_path, 'rb') as fh:
            data = fh.read()
    except OSError as exc:
        raise ResumeError(6, f'[BASE] {label} missing/unreadable: {weight_path} ({type(exc).__name__}) / وزن مفقود')
    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256:
        exp = str(expected_sha256).strip().lower()
        if actual != exp:
            raise ResumeError(8, f'[BASE] legacy {label} digest mismatch: expected {exp} != actual {actual}; refusing / عدم تطابق بصمة الوزن القديم')
    try:
        obj = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    except Exception as exc:
        raise ResumeError(8, f'[BASE] legacy {label} payload unreadable: {type(exc).__name__}: {exc} / تعذّر قراءة الوزن القديم')
    return obj, actual


def _check_selection_config(selection, lm_config, tokenizer_identity_sha=None, token_len=None,
                            expected_stage=None, expected_sha256=None):
    """Bind a verified base selection's record metadata to the model configuration and
    the actually loaded tokenizer before any weight is applied."""
    meta = selection.run_meta
    if expected_stage is not None:
        rec = selection.record
        if rec.get('stage') != expected_stage:
            raise ResumeError(8, f'[BASE] certified selection stage {rec.get("stage")!r} != required {expected_stage!r} / مرحلة غير مطابقة')
    if expected_sha256:
        exp = str(expected_sha256).strip().lower()
        if selection.weight_sha256 != exp:
            raise ResumeError(8, f'[BASE] certified weight digest {selection.weight_sha256} != independent expected {exp}; refusing / عدم تطابق بصمة الوزن')
    if meta.get('hidden_size') is not None and int(meta['hidden_size']) != int(lm_config.hidden_size):
        raise ResumeError(8, f'[BASE] certified hidden_size {meta.get("hidden_size")} != config {lm_config.hidden_size} / أبعاد غير مطابقة')
    if meta.get('num_hidden_layers') is not None and int(meta['num_hidden_layers']) != int(lm_config.num_hidden_layers):
        raise ResumeError(8, f'[BASE] certified num_hidden_layers {meta.get("num_hidden_layers")} != config {lm_config.num_hidden_layers} / طبقات غير مطابقة')
    if bool(meta.get('use_moe', False)) != bool(lm_config.use_moe):
        raise ResumeError(8, f'[BASE] certified use_moe {meta.get("use_moe")} != config {lm_config.use_moe} / بنية غير مطابقة')
    if token_len is not None and meta.get('vocab_size') is not None and int(meta['vocab_size']) != int(token_len):
        raise ResumeError(8, f'[BASE] certified vocab_size {meta.get("vocab_size")} != tokenizer length {token_len} / حجم مفردات غير مطابق')
    if tokenizer_identity_sha is not None:
        rec_ident = meta.get('tokenizer_identity_sha256')
        if not isinstance(rec_ident, str) or not rec_ident.strip():
            raise ResumeError(8, f'[BASE] certified base has no tokenizer identity; refusing to train against the current tokenizer identity {tokenizer_identity_sha} / هوية المجزّئ مفقودة في الأساس')
        if rec_ident != tokenizer_identity_sha:
            raise ResumeError(8, f'[BASE] tokenizer identity {tokenizer_identity_sha} does not match the certified base {rec_ident}; refusing to train across tokenizer generations / هوية المجزّئ لا تطابق الأساس')
    return True


def build_and_load_model(lm_config, from_weight, save_dir, tokenizer_path, device, strict=True, tokenizer_json=None,
                         selection=None, allow_legacy_canonical=False, expected_stage=None, expected_sha256=None):
    """Protected path (W01/R1): ONE verified base selection carried from validation through
    actual loading. A verified completion record yields an immutable VerifiedSelection whose
    pinned bytes are loaded (never a reopened alias or reselected pointer); a present-but-
    invalid record or a committed reference without a record is a hard refusal; a raw
    historical weight is loaded only with explicit authorization and an optional independent
    digest. from_weight='none' is an explicit, log-distinct scratch start. Returns (model, tok, info)."""
    ensure_utf8_console()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    weight_path = None
    weight_sha = None
    selection_out = None
    if len(tokenizer) != lm_config.vocab_size:
        Logger(f'[INIT] tokenizer {tokenizer_path} len={len(tokenizer)} != config vocab {lm_config.vocab_size}; building table at tokenizer length')
        lm_config.vocab_size = len(tokenizer)
    identity = tokenizer_identity(tokenizer)
    if from_weight != 'none':
        if selection is None:
            canonical = resolve_weight_path(save_dir, from_weight, lm_config.hidden_size, lm_config.use_moe)
            rr = inspect_completion_record(canonical, expected_stage=expected_stage)
            if rr.state == 'valid':
                selection = rr.selection
            elif rr.state == 'absent':
                if os.path.exists(_ref_path(canonical)):
                    raise ResumeError(8, f'[BASE] {canonical} has a committed generation reference but no completion record; an intermediate or unpublished output cannot seed SFT and legacy import is not allowed / مخرج غير مكتمل')
                if not allow_legacy_canonical:
                    raise ResumeError(8, f'[BASE] {canonical} has no completion record and legacy import was not authorized / الأساس غير موثّق')
                weights, weight_sha = _load_legacy_pinned(canonical, expected_sha256, 'base weight')
                model = WameedForCausalLM(lm_config)
                model.load_state_dict(weights, strict=strict)
                del weights
                weight_path = canonical
            else:
                raise ResumeError(8, f'[BASE] {canonical} has a present but INVALID completion record ({rr.state}: {rr.reason}); refusing / سجل الأساس تالف')
        if selection is not None:
            _check_selection_config(selection, lm_config, identity, len(tokenizer),
                                    expected_stage, expected_sha256)
            weights = selection.load_weight()
            model = WameedForCausalLM(lm_config)
            model.load_state_dict(weights, strict=strict)
            del weights
            weight_path = selection.weight_path
            weight_sha = selection.weight_sha256
            selection_out = selection
    else:
        Logger('[INIT] explicit from-scratch start (no base weight) / بدء تجريبي صريح بلا أساس')
        model = WameedForCausalLM(lm_config)
    get_model_params(model, lm_config)
    info = {
        'tokenizer_path': tokenizer_path,
        'tokenizer_actual_len': len(tokenizer),
        'tokenizer_actual_class': type(tokenizer).__name__,
        'tokenizer_identity_sha256': identity,
        'vocab_size_used': lm_config.vocab_size,
        'weight_path': weight_path,
        'weight_sha256': weight_sha,
    }
    if selection_out is not None:
        info['selection'] = selection_out
    if tokenizer_json is not None:
        info['tokenizer_json_sha256'] = sha256_file(tokenizer_json) if os.path.exists(tokenizer_json) else None
    return model.to(device), tokenizer, info


# ======== Sandbox write guard / حارس الكتابة داخل مساحة الاختبار ========
assert_within_sandbox = ck_schema.assert_within_sandbox


def legacy_base_evidence(weight_path):
    """Collect non-mutating evidence for a documented pre-record base weight: existence,
    size and full SHA-256. Never opens for write, never creates a completion record.
    يجمع أدلة وزن قديم موثّق دون تعديل أو إصدار شهادة."""
    if not os.path.exists(weight_path):
        return {'path': os.path.abspath(weight_path), 'exists': False}
    return {'path': os.path.abspath(weight_path), 'exists': True,
            'bytes': os.path.getsize(weight_path), 'sha256': sha256_file(weight_path)}