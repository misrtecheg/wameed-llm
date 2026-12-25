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
from wameed.storage.locks import OwnershipGuard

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

class ResumeError(Exception):
    """Typed, redirect-safe resume/final-output error with a distinct exit code.
    خطأ استئناف نوعي برمز خروج مميز قابل للعرض عند إعادة التوجيه."""
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = int(code)
        self.msg = str(msg)


def ensure_utf8_console():
    """Force UTF-8 on stdout/stderr so non-ASCII refusal text survives Windows
    redirection instead of crashing print() under cp1252/cp437.
    يُجبر الترميز UTF-8 لتظهر رسالة الرفض عند إعادة التوجيه على Windows."""
    for _name in ('stdout', 'stderr'):
        _s = getattr(sys, _name, None)
        try:
            if _s is not None and hasattr(_s, 'reconfigure'):
                _s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


# ---- P1-R1: completion-record schema, session, tokenizer identity, pair check ----
RECORD_SCHEMA = 'wameed.final.v1'
GENREF_SCHEMA = 'wameed.genref.v2'
GENREF_LEGACY_SCHEMA = 'wameed.genref.v1'
RESUME_FORMAT = 'wameed.resume.v2'
PARAMTRACE_SCHEMA = 'wameed.paramtrace.v1'
SPECIAL_TOKEN_ATTRS = ('bos_token', 'eos_token', 'unk_token', 'pad_token',
                       'sep_token', 'cls_token', 'mask_token', 'additional_special_tokens')


def new_session_id():
    """Run-scoped id created at start and preserved across resume. معرّف جلسة لكل تشغيل."""
    return uuid.uuid4().hex


TOKENIZER_IDENTITY_VERSION = 2


def _tokenizer_backend_serialization(tokenizer):
    """Deterministic in-memory serialization of the loaded backend tokenizer.

    Uses the installed backend's to_str() (native fast-tokenizer JSON: normalizer,
    pre-tokenizer, model vocabulary AND merges, post-processor, decoder, added tokens)
    and canonicalizes it so key order never affects the fingerprint. Backend identity is
    mandatory: absence, failure, empty output or unparseable/structurally-invalid JSON
    raises RuntimeError instead of being silently dropped."""
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        backend = getattr(tokenizer, '_tokenizer', None)
    if backend is None:
        raise RuntimeError('tokenizer exposes no backend tokenizer; cannot fingerprint backend serialization')
    to_str = getattr(backend, 'to_str', None)
    if not callable(to_str):
        raise RuntimeError('tokenizer backend does not support to_str(); refusing to drop backend identity')
    try:
        raw = to_str()
    except Exception as exc:
        raise RuntimeError('tokenizer backend to_str() failed: %s: %s' % (type(exc).__name__, exc)) from exc
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError('tokenizer backend to_str() returned an empty or non-string serialization')
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        raise RuntimeError('tokenizer backend serialization is not valid JSON: %s' % exc) from exc
    if not isinstance(parsed, dict) or not parsed or 'model' not in parsed:
        raise RuntimeError('tokenizer backend serialization must be a non-empty JSON object with a model section')
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def tokenizer_identity(tokenizer):
    """Fingerprint the tokenizer ACTUALLY loaded from tokenizer_path (identity v2): the
    effective token->id mapping, added tokens, special ids, the chat template and a
    deterministic canonical serialization of the loaded backend through to_str()
    (normalization / pre-tokenizer / model vocabulary + merges / post-processor).

    Two tokenizers with identical vocabularies and ids but different merges or
    normalization therefore get different digests. A missing/failing/invalid backend
    serialization raises RuntimeError; backend identity is never silently dropped.

    Older v1 fingerprints (which omitted backend serialization) never match a v2 digest:
    they are treated as an identity mismatch and refused at resume, SFT base and runtime.
    They are never migrated, reinterpreted or inferred from today's checkout.

    بصمة لهوية المجزّئ الفعلي المحمّل، تتغيّر مع تبديل الرموز وثبات حجم القاموس، وتشمل
    تسلسل الخلفية (التطبيع والدمج). البصمات القديمة لا تُطابق وتُرفض ولا تُستنتج من المستودع."""
    backend_blob = _tokenizer_backend_serialization(tokenizer)
    try:
        vocab_raw = tokenizer.get_vocab()
    except Exception as exc:
        raise RuntimeError('tokenizer get_vocab() failed: %s: %s' % (type(exc).__name__, exc)) from exc
    if not isinstance(vocab_raw, dict) or not vocab_raw:
        raise RuntimeError('tokenizer get_vocab() returned an empty or non-dict vocabulary')
    try:
        vocab = {str(k): int(v) for k, v in vocab_raw.items()}
    except Exception as exc:
        raise RuntimeError('tokenizer vocabulary mapping is malformed: %s' % exc) from exc
    try:
        length = int(len(tokenizer))
    except Exception:
        length = len(vocab)
    payload = {
        'identity_version': TOKENIZER_IDENTITY_VERSION,
        'class': type(tokenizer).__name__,
        'length': length,
        'vocab': vocab,
        'backend': backend_blob,
    }
    try:
        payload['added'] = sorted(str(t) for t in tokenizer.get_added_vocab().keys())
    except Exception:
        payload['added'] = None
    specials = {}
    for a in SPECIAL_TOKEN_ATTRS:
        v = getattr(tokenizer, a, None)
        if v is None:
            continue
        specials[a] = sorted(str(x) for x in v) if isinstance(v, (list, tuple, set)) else str(v)
    payload['special'] = specials
    try:
        payload['chat_template'] = getattr(tokenizer, 'chat_template', None)
    except Exception:
        payload['chat_template'] = None
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def _fsync_write_handle(fh):
    try:
        fh.flush()
        os.fsync(fh.fileno())
    except OSError:
        pass


def _atomic_copy(src, dst):
    tmp = dst + '.tmp'
    with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
        shutil.copyfileobj(fi, fo)
        _fsync_write_handle(fo)
    _replace_with_retry(tmp, dst)
    return dst


def _assert_pair_consistent(weight_file, resume_file):
    """Require the FP16 export and FP32 resume to be one immutable generation:
    expected dtypes (weight float16, resume model float32), matching keys and shapes,
    finite values in BOTH representations and exact FP32->FP16 conversion equality.
    An FP32 value whose FP16 export overflows to infinity is therefore rejected before
    any pointer or record publication. رتبط تصدير FP16 بحالة نقطة الاستئناف."""
    w = torch.load(weight_file, map_location='cpu', weights_only=True)
    ck = torch.load(resume_file, map_location='cpu', weights_only=True)
    if not isinstance(w, dict) or not isinstance(ck, dict):
        raise ResumeError(10, '[SAVE] pair payload is not a dict / الحمولة ليست قاموسًا')
    m = ck.get('model')
    if not isinstance(m, dict):
        raise ResumeError(10, '[SAVE] resume carries no model state / لا توجد حالة نموذج')
    if set(w.keys()) != set(m.keys()):
        raise ResumeError(10, '[SAVE] weight/resume key mismatch / اختلاف مفاتيح الحالة')
    for k, v in m.items():
        t = w[k]
        if not torch.is_tensor(v) or not torch.is_tensor(t):
            raise ResumeError(10, f'[SAVE] non-tensor entry on {k} / مدخل ليس موترًا')
        if tuple(t.shape) != tuple(v.shape):
            raise ResumeError(10, f'[SAVE] shape mismatch on {k} / اختلاف الأشكال')
        if v.dtype != torch.float32:
            raise ResumeError(10, f'[SAVE] resume model dtype on {k} is {v.dtype}, expected float32 / نوع موتر الاستئناف غير متوقع')
        if t.dtype != torch.float16:
            raise ResumeError(10, f'[SAVE] weight export dtype on {k} is {t.dtype}, expected float16 / نوع التصدير غير متوقع')
        if not bool(torch.isfinite(v).all()):
            raise ResumeError(10, f'[SAVE] non-finite checkpoint value in {k} / قيم غير منتهية')
        if not bool(torch.isfinite(t).all()):
            raise ResumeError(10, f'[SAVE] non-finite FP16 export value in {k} (possible overflow) / قيم تصدير غير منتهية')
        if not torch.equal(t, v.to(torch.float16)):
            raise ResumeError(10, f'[SAVE] FP16 export != resume model on {k} / عدم تطابق التحويل')
    return True


class VerifiedSelection:
    """Immutable, hash-pinned selection of ONE certified (weight, resume) pair.

    Produced by inspect_completion_record after validating the record's bindings to
    the real checkpoint metadata and terminal counters. Paths, sizes, SHA-256 digests,
    generation id, record and run metadata are frozen at validation time. Loading
    re-checks BOTH artifacts byte-for-byte against the pinned digests and deserialises
    only from those verified bytes, so a later pointer switch, canonical alias rewrite
    or metadata edit can never swap what is loaded.
    اختيار غير قابل للتغيير لجيل موثّق واحد مع تثبيت البصمات والبيانات الوصفية."""
    __slots__ = ('_weight_path', '_resume_path', '_weight_sha256', '_resume_sha256',
                 '_weight_bytes', '_resume_bytes', '_record_json', '_run_meta_json',
                 '_gid', '_frozen')

    def __init__(self, weight_path, resume_path, weight_sha256, resume_sha256,
                 weight_bytes, resume_bytes, record, run_meta, gid=None):
        object.__setattr__(self, '_weight_path', os.path.abspath(weight_path))
        object.__setattr__(self, '_resume_path', os.path.abspath(resume_path))
        object.__setattr__(self, '_weight_sha256', str(weight_sha256))
        object.__setattr__(self, '_resume_sha256', str(resume_sha256))
        object.__setattr__(self, '_weight_bytes', int(weight_bytes))
        object.__setattr__(self, '_resume_bytes', int(resume_bytes))
        object.__setattr__(self, '_record_json', json.dumps(record, sort_keys=True, ensure_ascii=False, default=str))
        object.__setattr__(self, '_run_meta_json', json.dumps(run_meta, sort_keys=True, ensure_ascii=False, default=str))
        object.__setattr__(self, '_gid', gid)
        object.__setattr__(self, '_frozen', True)

    def __setattr__(self, name, value):
        raise AttributeError('VerifiedSelection is immutable')

    def __delattr__(self, name):
        raise AttributeError('VerifiedSelection is immutable')

    @property
    def weight_path(self):
        return self._weight_path

    @property
    def resume_path(self):
        return self._resume_path

    @property
    def weight_sha256(self):
        return self._weight_sha256

    @property
    def resume_sha256(self):
        return self._resume_sha256

    @property
    def weight_bytes(self):
        return self._weight_bytes

    @property
    def resume_bytes(self):
        return self._resume_bytes

    @property
    def gid(self):
        return self._gid

    @property
    def record(self):
        return json.loads(self._record_json)

    @property
    def run_meta(self):
        return json.loads(self._run_meta_json)

    def _read_pinned(self, path, sha, size, label):
        try:
            with open(path, 'rb') as fh:
                data = fh.read()
        except OSError as exc:
            raise ResumeError(10, f'[VERIFY] certified {label} disappeared after verification: {path} ({type(exc).__name__}) / اختفى الملف الموثّق')
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise ResumeError(10, f'[VERIFY] certified {label} changed after verification: {path} / تغيّر الملف الموثّق')
        return data

    def verify_unchanged(self):
        """Re-hash BOTH bound artifacts; raise code 10 on any missing/changed byte."""
        for path, sha, size, label in (
                (self._weight_path, self._weight_sha256, self._weight_bytes, 'weight artifact'),
                (self._resume_path, self._resume_sha256, self._resume_bytes, 'resume artifact')):
            if not os.path.exists(path):
                raise ResumeError(10, f'[VERIFY] certified {label} disappeared after verification: {path} / اختفى الملف الموثّق')
            if os.path.getsize(path) != size or sha256_file(path) != sha:
                raise ResumeError(10, f'[VERIFY] certified {label} changed after verification: {path} / تغيّر الملف الموثّق')
        return True

    def load_weight(self):
        """Verify BOTH artifacts are unchanged, then deserialise the weight from the
        exact verified bytes (never reopening a mutable alias or current pointer)."""
        self._read_pinned(self._resume_path, self._resume_sha256, self._resume_bytes, 'resume artifact')
        data = self._read_pinned(self._weight_path, self._weight_sha256, self._weight_bytes, 'weight artifact')
        try:
            return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        except Exception as exc:
            raise ResumeError(10, f'[VERIFY] certified weight payload unreadable: {type(exc).__name__}: {exc} / تعذّر قراءة الوزن الموثّق')

    def load_resume(self):
        """Verify BOTH artifacts are unchanged, then deserialise the resume payload from
        the exact verified bytes."""
        self._read_pinned(self._weight_path, self._weight_sha256, self._weight_bytes, 'weight artifact')
        data = self._read_pinned(self._resume_path, self._resume_sha256, self._resume_bytes, 'resume artifact')
        try:
            return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        except Exception as exc:
            raise ResumeError(10, f'[VERIFY] certified resume payload unreadable: {type(exc).__name__}: {exc} / تعذّر قراءة الاستئناف الموثّق')

    def __repr__(self):
        return 'VerifiedSelection(weight_path=%r, resume_path=%r, gid=%r, weight_sha256=%r)' % (
            self._weight_path, self._resume_path, self._gid, self._weight_sha256)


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


def resolve_base_weight_sha256(weight_path):
    return sha256_file(weight_path) if os.path.exists(weight_path) else None


def resolve_weight_path(save_dir, from_weight, hidden_size, use_moe):
    """Single, cwd-stable weight path used by BOTH the guard and the actual loader."""
    moe = '_moe' if use_moe else ''
    return os.path.join(save_dir, f'{from_weight}_{hidden_size}{moe}.pth')


def resolve_resume_path(resume_dir, weight, hidden_size, use_moe):
    moe = '_moe' if use_moe else ''
    return os.path.join(resume_dir, f'{weight}_{hidden_size}{moe}_resume.pth')


def atomic_torch_save(obj, path):
    """temp-write + fsync-free atomic replace; a crash leaves only *.tmp, never a
    half-written target. كتابة مؤقتة ثم نشر ذرّي."""
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    _replace_with_retry(tmp, path)
    return path


def build_run_meta(lm_config, args, stage, iters, tokenizer=None, tokenizer_json=None, data_path=None, session_id=None):
    meta = {
        'stage': stage,
        'save_weight': args.save_weight,
        'hidden_size': lm_config.hidden_size,
        'num_hidden_layers': lm_config.num_hidden_layers,
        'use_moe': bool(lm_config.use_moe),
        'vocab_size': lm_config.vocab_size,
        'num_attention_heads': getattr(lm_config, 'num_attention_heads', None),
        'num_key_value_heads': getattr(lm_config, 'num_key_value_heads', None),
        'max_seq_len': getattr(args, 'max_seq_len', None),
        'dtype': getattr(args, 'dtype', None),
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'accumulation_steps': args.accumulation_steps,
        'learning_rate': args.learning_rate,
        'warmup_ratio': getattr(args, 'warmup_ratio', None),
        'grad_clip': getattr(args, 'grad_clip', None),
        'seed': args.seed,
        'save_interval': args.save_interval,
        'iters_per_epoch': iters,
        'total_steps': int(args.epochs) * int(iters),
    }
    if session_id:
        meta['session_id'] = session_id
    if tokenizer_json and os.path.exists(tokenizer_json):
        meta['tokenizer_json_sha256'] = sha256_file(tokenizer_json)
    if data_path and os.path.exists(data_path):
        meta['data_sha256'] = sha256_file(data_path)
        try:
            with open(data_path, encoding='utf-8') as f:
                meta['data_lines'] = sum(1 for l in f if l.strip())
        except Exception:
            pass
    if tokenizer is not None:
        meta['tokenizer_actual_len'] = len(tokenizer)
        meta['tokenizer_actual_class'] = type(tokenizer).__name__
        meta['tokenizer_actual_size'] = getattr(tokenizer, 'vocab_size', None)
        # identity of the tokenizer ACTUALLY loaded from tokenizer_path (R1-D): catches a
        # same-vocab-size remap that the file digest and length alone cannot see.
        meta['tokenizer_identity_sha256'] = tokenizer_identity(tokenizer)
    val_path = getattr(args, 'val_data_path', None) or ''
    if val_path and os.path.exists(val_path):
        meta['validation_data_sha256'] = sha256_file(val_path)
        try:
            with open(val_path, encoding='utf-8') as f:
                meta['validation_data_lines'] = sum(1 for l in f if l.strip())
        except Exception:
            pass
        meta['eval_interval'] = int(getattr(args, 'eval_interval', 0) or 0)
    return meta



def save_resume(lm_config, weight, model, optimizer, scaler, epoch, step, run_meta, resume_dir, wandb=None):
    """Atomic full-state resume save carrying a binding run_meta fingerprint (W02)."""
    os.makedirs(resume_dir, exist_ok=True)
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    data = {
        'model': {k: v.detach().cpu() for k, v in raw.state_dict().items()},
        'optimizer': optimizer.state_dict(),
        'epoch': int(epoch),
        'step': int(step),
        'world_size': dist.get_world_size() if dist.is_initialized() else 1,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'run_meta': run_meta,
    }
    wandb_id = None
    if wandb:
        run = getattr(wandb, 'get_run', lambda: None)()
        wandb_id = getattr(run, 'id', None) if run else getattr(wandb, 'id', None)
    data['wandb_id'] = wandb_id
    path = resolve_resume_path(resume_dir, weight, lm_config.hidden_size, lm_config.use_moe)
    atomic_torch_save(data, path)
    return path


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def expected_update_attempts(epoch, iters, accum, step):
    """Optimizer update ATTEMPTS implied by the saved position: each finished epoch flushes
    ceil(iters/accum) groups and the current epoch has flushed ceil(step/accum).
    محاولات تحديثات المحسّن المتوقّعة عند الموضع المحفوظ."""
    per_epoch = math.ceil(iters / accum)
    return int(epoch) * per_epoch + math.ceil(step / accum)


def next_epoch_save_step(start_step, save_interval):
    """Epoch-local periodic save schedule: the next multiple of save_interval strictly
    after the already-processed start_step. A resume at 250 with interval 250 is due at
    500, never immediately at 251. / موعد الحفظ الدوري التالي ضمن الجولة الحالية."""
    interval = int(save_interval)
    return ((int(start_step) // interval) + 1) * interval


# run-scoped / record fields are intentionally NOT part of the resume identity check
_RESUME_SKIP_KEYS = {'session_id', 'plan_complete', 'final_position'}


def capture_rng_state():
    """Deterministic, weights_only-safe snapshot of the RNG streams training consumes."""
    state = {'torch_cpu': torch.get_rng_state()}
    try:
        state['torch_cuda'] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    except Exception:
        state['torch_cuda'] = []
    try:
        state['python'] = random.getstate()
    except Exception:
        state['python'] = None
    try:
        ns = np.random.get_state()
        state['numpy'] = [str(ns[0]), [int(x) for x in ns[1]], int(ns[2]), int(ns[3]), float(ns[4])]
    except Exception:
        state['numpy'] = None
    return state


def restore_rng_state(state):
    """Restore a snapshot produced by capture_rng_state; returns True when applied."""
    if not isinstance(state, dict):
        return False
    t = state.get('torch_cpu')
    if isinstance(t, torch.Tensor):
        torch.set_rng_state(t.cpu())
    cuda_states = state.get('torch_cuda')
    if isinstance(cuda_states, (list, tuple)) and cuda_states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states if isinstance(s, torch.Tensor)])
        except Exception:
            pass
    py = state.get('python')
    if isinstance(py, (tuple, list)) and len(py) == 3:
        try:
            random.setstate((py[0], tuple(py[1]), py[2]))
        except Exception:
            pass
    npst = state.get('numpy')
    if isinstance(npst, (list, tuple)) and len(npst) == 5:
        try:
            np.random.set_state((npst[0], np.array(npst[1], dtype=np.uint32),
                                 npst[2], npst[3], npst[4]))
        except Exception:
            pass
    return True


def _validate_scaler_state(state, require_scaler=False):
    """Validate applicable GradScaler state before it is applied. Returns True only when
    an enabled scaler state is present (which is the only case where skipped optimizer
    updates are legitimate). A malformed scaler is always a hard refusal."""
    if state is None:
        if require_scaler:
            raise ResumeError(5, '[RESUME] fp16 resume requires a scaler state dict / حالة القياس مطلوبة')
        return False
    if not isinstance(state, dict):
        raise ResumeError(5, f'[RESUME] scaler state is {type(state).__name__}, expected dict / حالة القياس غير سليمة')
    if not state:
        if require_scaler:
            raise ResumeError(5, '[RESUME] fp16 resume requires a non-empty scaler state dict / حالة القياس فارغة')
        return False
    for key in ('scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'):
        if key not in state:
            raise ResumeError(5, f'[RESUME] scaler state missing {key} / حقل قياس مفقود')

    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

    if not _num(state['scale']) or float(state['scale']) <= 0:
        raise ResumeError(5, '[RESUME] scaler scale must be finite and positive / مقياس القياس غير صالح')
    if not _num(state['growth_factor']) or float(state['growth_factor']) <= 1.0:
        raise ResumeError(5, '[RESUME] scaler growth_factor must be > 1 / عامل نمو القياس غير صالح')
    if not _num(state['backoff_factor']) or not (0.0 < float(state['backoff_factor']) < 1.0):
        raise ResumeError(5, '[RESUME] scaler backoff_factor must be in (0, 1) / عامل تراجع القياس غير صالح')
    if not _is_int(state['growth_interval']) or state['growth_interval'] <= 0:
        raise ResumeError(5, '[RESUME] scaler growth_interval must be a positive int / فاصل نمو القياس غير صالح')
    if not _is_int(state['_growth_tracker']) or state['_growth_tracker'] < 0:
        raise ResumeError(5, '[RESUME] scaler _growth_tracker must be a nonnegative int / عدّاد القياس غير صالح')
    return True


def _validate_rng_state(state):
    """Validate a saved RNG snapshot BEFORE it is applied. Every saved stream must be
    structurally valid and accepted by the corresponding RNG implementation; malformed or
    missing entries raise ResumeError(5) with an explicit rng diagnostic."""
    if not isinstance(state, dict):
        raise ResumeError(5, f'[RESUME] rng state is {type(state).__name__}, expected dict / حالة العشوائية غير سليمة')
    for key in ('torch_cpu', 'torch_cuda', 'python', 'numpy'):
        if key not in state:
            raise ResumeError(5, f'[RESUME] rng state missing {key} / حقل عشوائية مفقود')
    t = state.get('torch_cpu')
    expect_shape = tuple(torch.get_rng_state().shape)
    if not torch.is_tensor(t) or t.dtype != torch.uint8 or t.device.type != 'cpu' \
            or tuple(t.shape) != expect_shape:
        raise ResumeError(5, f'[RESUME] rng torch_cpu state is malformed: expected uint8 CPU tensor of shape {expect_shape} / حالة عشوائية تالفة')
    try:
        _g = torch.Generator()
        _g.set_state(t.clone())
    except Exception as exc:
        raise ResumeError(5, f'[RESUME] rng torch_cpu state rejected by torch: {exc} / حالة عشوائية تالفة')
    cuda = state.get('torch_cuda')
    if not isinstance(cuda, (list, tuple)):
        raise ResumeError(5, f'[RESUME] rng torch_cuda must be a list/tuple of uint8 tensors / حالة عشوائية تالفة')
    for i, s in enumerate(cuda):
        if not torch.is_tensor(s) or s.dtype != torch.uint8 or s.device.type != 'cpu' or s.ndim != 1:
            raise ResumeError(5, f'[RESUME] rng torch_cuda entry {i} is malformed / حالة عشوائية تالفة')
    py = state.get('python')
    if py is not None:
        if not isinstance(py, (list, tuple)) or len(py) != 3:
            raise ResumeError(5, '[RESUME] rng python state is malformed / حالة عشوائية تالفة')
        try:
            inner = tuple(py[1])
        except Exception:
            raise ResumeError(5, '[RESUME] rng python state is malformed / حالة عشوائية تالفة')
        try:
            random.Random().setstate((py[0], inner, py[2]))
        except Exception as exc:
            raise ResumeError(5, f'[RESUME] rng python state rejected: {exc} / حالة عشوائية تالفة')
    nps = state.get('numpy')
    if nps is not None:
        if not isinstance(nps, (list, tuple)) or len(nps) != 5:
            raise ResumeError(5, '[RESUME] rng numpy state is malformed / حالة عشوائية تالفة')
        try:
            alg, keys, pos, has_g, cached = nps[0], nps[1], nps[2], nps[3], nps[4]
            if not isinstance(alg, str) or not alg:
                raise ValueError('algorithm name must be a nonempty string')
            if not isinstance(keys, (list, tuple)) or not keys:
                raise ValueError('key array must be a nonempty list')
            if any(not _is_int(k) or k < 0 or k > 0xFFFFFFFF for k in keys):
                raise ValueError('key array contains invalid uint32 entries')
            if not _is_int(pos) or pos < 0 or not _is_int(has_g) or has_g not in (0, 1):
                raise ValueError('state counters are invalid')
            if isinstance(cached, bool) or not isinstance(cached, (int, float)) or not math.isfinite(float(cached)):
                raise ValueError('cached gaussian value is invalid')
            np.random.RandomState().set_state(
                (alg, np.array(keys, dtype=np.uint32), int(pos), int(has_g), float(cached)))
        except Exception as exc:
            raise ResumeError(5, f'[RESUME] rng numpy state is malformed: {exc} / حالة عشوائية تالفة')
    return True


def _validate_param_trace(trace, ckp, model, optimizer, saved_state_ids, group_ids):
    """Validate the parameter trace against the saved optimizer state and (when provided)
    the live model/optimizer. Distinguishes an ACTIVE parameter whose state entry was lost
    (corruption) from a genuinely never-updated/stateless or frozen/tied parameter."""
    if not isinstance(trace, dict):
        raise ResumeError(5, '[RESUME] parameter trace is missing or malformed / أثر المعاملات مفقود')
    if trace.get('schema') != PARAMTRACE_SCHEMA:
        raise ResumeError(5, f'[RESUME] parameter trace schema mismatch: {trace.get("schema")!r} / مخطط أثر المعاملات غير معروف')
    stateful = trace.get('stateful_ids')
    stateless = trace.get('stateless_ids')
    entries = trace.get('entries')
    for name, val in (('stateful_ids', stateful), ('stateless_ids', stateless)):
        if not isinstance(val, list) or any(not _is_int(x) or x < 0 for x in val):
            raise ResumeError(5, f'[RESUME] parameter trace {name} is malformed / أثر المعاملات تالف')
        if len(set(val)) != len(val):
            raise ResumeError(5, f'[RESUME] parameter trace {name} has duplicate ids / أثر المعاملات تالف')
    if not isinstance(entries, dict):
        raise ResumeError(5, '[RESUME] parameter trace entries are malformed / أثر المعاملات تالف')
    trace_state = set(int(x) for x in stateful)
    trace_stateless = set(int(x) for x in stateless)
    saved_set = set(int(x) for x in saved_state_ids)
    group_set = set(int(x) for x in group_ids)
    lost = sorted(trace_state - saved_set)
    if lost:
        raise ResumeError(5, f'[RESUME] lost optimizer state for parameter(s) {lost} recorded as updated in the parameter trace / فقدان حالة محسّن لمعامل مُحدّث')
    extra = sorted(saved_set - trace_state)
    if extra:
        raise ResumeError(5, f'[RESUME] optimizer state present for parameter(s) {extra} absent from the parameter trace stateful ids / حالة محسّن غير مطابقة للأثر')
    if trace_stateless != (group_set - saved_set):
        raise ResumeError(5, '[RESUME] parameter trace stateless_ids do not match the optimizer parameter groups and saved state / أثر المعاملات لا يطابق المجموعات')
    if set(entries.keys()) != set(ckp['model'].keys()):
        raise ResumeError(5, '[RESUME] parameter trace entries do not match the saved model keys / أثر المعاملات لا يطابق مفاتيح النموذج')
    for k, ent in entries.items():
        if not isinstance(ent, dict):
            raise ResumeError(5, f'[RESUME] parameter trace entry {k} is malformed / أثر المعاملات تالف')
        kind = ent.get('kind')
        if kind not in ('parameter', 'buffer'):
            raise ResumeError(5, f'[RESUME] parameter trace entry {k} has unknown kind {kind!r} / أثر المعاملات تالف')
        oid = ent.get('optimizer_id')
        if oid is not None and (not _is_int(oid) or oid < 0):
            raise ResumeError(5, f'[RESUME] parameter trace entry {k} has invalid optimizer id / أثر المعاملات تالف')
        for flag in ('requires_grad', 'tied', 'stateful'):
            if not isinstance(ent.get(flag), bool):
                raise ResumeError(5, f'[RESUME] parameter trace entry {k} has invalid {flag} flag / أثر المعاملات تالف')
        if kind == 'buffer':
            if oid is not None or ent['requires_grad'] or ent['tied'] or ent['stateful']:
                raise ResumeError(5, f'[RESUME] parameter trace entry {k} is a buffer with parameter flags / أثر المعاملات تالف')
        else:
            if oid is not None and oid not in group_set:
                raise ResumeError(5, f'[RESUME] parameter trace entry {k} references optimizer id {oid} outside the saved groups / أثر المعاملات تالف')
            if ent['stateful'] != (oid is not None and oid in saved_set):
                raise ResumeError(5, f'[RESUME] parameter trace stateful flag for {k} disagrees with the saved optimizer state / أثر المعاملات تالف')
    if model is not None:
        live_params = {}
        counts = {}
        for n, p in model.named_parameters(remove_duplicate=False):
            live_params[n] = p
            counts[id(p)] = counts.get(id(p), 0) + 1
        live_buffers = {}
        for n, b in model.named_buffers(remove_duplicate=False):
            live_buffers[n] = b
        live_pidx = {}
        if optimizer is not None:
            nxt = 0
            for g in optimizer.param_groups:
                for p in g['params']:
                    if id(p) not in live_pidx:
                        live_pidx[id(p)] = nxt
                        nxt += 1
        for k, ent in entries.items():
            if k in live_params:
                p = live_params[k]
                if ent['kind'] != 'parameter':
                    raise ResumeError(5, f'[RESUME] parameter trace classifies live parameter {k} as {ent["kind"]!r} / أثر المعاملات لا يطابق النموذج')
                if ent['requires_grad'] != bool(getattr(p, 'requires_grad', False)):
                    raise ResumeError(5, f'[RESUME] parameter trace requires_grad mismatch for {k} / أثر المعاملات لا يطابق النموذج')
                if ent['tied'] != (counts.get(id(p), 1) > 1):
                    raise ResumeError(5, f'[RESUME] parameter trace tied mismatch for {k} / أثر المعاملات لا يطابق النموذج')
                if optimizer is not None:
                    lid = live_pidx.get(id(p))
                    if ent['optimizer_id'] != lid:
                        raise ResumeError(5, f'[RESUME] parameter trace optimizer id mismatch for {k}: saved {ent["optimizer_id"]!r} live {lid!r} / أثر المعاملات لا يطابق المحسّن')
                    if lid is None and ent['stateful']:
                        raise ResumeError(5, f'[RESUME] parameter trace marks non-optimized parameter {k} stateful / أثر المعاملات لا يطابق المحسّن')
            elif k in live_buffers:
                if ent['kind'] != 'buffer':
                    raise ResumeError(5, f'[RESUME] parameter trace classifies live buffer {k} as {ent["kind"]!r} / أثر المعاملات لا يطابق النموذج')
            else:
                raise ResumeError(5, f'[RESUME] parameter trace entry {k} has no matching live model tensor / أثر المعاملات لا يطابق النموذج')
    return True


def _is_real_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _validate_betas(betas, gi):
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid betas {betas!r}; expected two values in [0, 1) / قيم betas غير صالحة')
    out = []
    for b in betas:
        if isinstance(b, bool) or not isinstance(b, (int, float)) \
                or not math.isfinite(float(b)) or not (0.0 <= float(b) < 1.0):
            raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid betas {betas!r}; expected two values in [0, 1) / قيم betas غير صالحة')
        out.append(float(b))
    return tuple(out)


def _norm_setting(v):
    if isinstance(v, (list, tuple)):
        return tuple(_norm_setting(x) for x in v)
    return v


def _validate_optimizer_group_settings(opt, optimizer, is_new_format):
    """Validate AdamW parameter-group settings against the intended configuration,
    including betas in [0, 1). Learning rates are scheduling state and are intentionally
    not compared. Returns True (no-op for non-AdamW optimizers)."""
    saved_groups = opt['param_groups']
    adamw_like = isinstance(optimizer, torch.optim.AdamW) or any(
        isinstance(g, dict) and any(k in g for k in ('betas', 'eps', 'amsgrad'))
        for g in saved_groups)
    if not adamw_like:
        return True
    live_adamw = isinstance(optimizer, torch.optim.AdamW)
    live_groups = optimizer.param_groups if live_adamw else []
    if live_adamw:
        if len(saved_groups) != len(live_groups):
            raise ResumeError(5, '[RESUME] optimizer param group count does not match the configured optimizer / عدد مجموعات المحسّن غير مطابق')
        for gi, lg in enumerate(live_groups):
            if 'betas' in lg:
                _validate_betas(lg['betas'], gi)
    require_keys = ('betas', 'eps', 'weight_decay')
    if live_adamw:
        require_keys = ('betas', 'eps', 'weight_decay', 'amsgrad', 'maximize')
    for gi, g in enumerate(saved_groups):
        if not isinstance(g, dict):
            raise ResumeError(5, f'[RESUME] optimizer param group {gi} is not a dict / مجموعة محسّن تالفة')
        for key in require_keys:
            if key not in g and is_new_format:
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} is missing {key} / إعداد محسّن مفقود')
        if 'betas' in g:
            _validate_betas(g['betas'], gi)
        if 'eps' in g:
            v = g['eps']
            if not _is_real_number(v) or float(v) <= 0:
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid eps {v!r} / إعداد eps غير صالح')
        if 'weight_decay' in g:
            v = g['weight_decay']
            if not _is_real_number(v) or float(v) < 0:
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid weight_decay {v!r} / إعداد weight_decay غير صالح')
        for flag in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'decoupled_weight_decay'):
            if flag in g and not isinstance(g[flag], bool):
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid {flag} flag / إعداد {flag} غير صالح')
        for flag in ('foreach', 'fused'):
            if flag in g and g[flag] is not None and not isinstance(g[flag], bool):
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid {flag} flag / إعداد {flag} غير صالح')
    if live_adamw:
        compare_keys = ('betas', 'eps', 'weight_decay', 'amsgrad', 'maximize', 'capturable',
                        'differentiable', 'foreach', 'fused', 'decoupled_weight_decay')
        for gi, (sg, lg) in enumerate(zip(saved_groups, live_groups)):
            for key in compare_keys:
                if key not in lg:
                    continue
                if key not in sg:
                    if is_new_format:
                        raise ResumeError(5, f'[RESUME] optimizer param group {gi} is missing {key} / إعداد محسّن مفقود')
                    continue
                if _norm_setting(sg[key]) != _norm_setting(lg[key]):
                    raise ResumeError(5, f'[RESUME] optimizer param group {gi} {key} mismatch: saved {sg[key]!r} != configured {lg[key]!r} / إعداد محسّن غير مطابق')
    return True


def load_resume_strict(resume_path, expect_meta, require_meta=True, require_scaler=False,
                       model=None, optimizer=None, require_session=False, payload_bytes=None):
    """Hardened explicit resume (W02/R1-C). Refuses absence, corruption, missing fields, a
    non-dict run_meta, missing session identity, a base/data/warmup/clipping/schedule
    mismatch, out-of-range or non-boundary counters, model shape/mapping mismatches,
    optimizer parameter mapping/shape errors, missing or negative/non-finite moments,
    malformed scaler state and inconsistent update counters BEFORE anything is applied.
    When payload_bytes is provided (the exact bytes verified against the committed
    reference), deserialization uses those bytes rather than re-reading the path.
    Never returns None, so a failed resume cannot start a fresh run.
    يرفض الحالة غير الصالحة قبل أي تطبيق أو كتابة."""
    ensure_utf8_console()
    if payload_bytes is None and not os.path.exists(resume_path):
        raise ResumeError(3, f'[RESUME] requested resume file not found: {resume_path} / ملف الاستئناف المطلوب غير موجود')
    try:
        if payload_bytes is not None:
            ckp = torch.load(io.BytesIO(payload_bytes), map_location='cpu', weights_only=True)
        else:
            ckp = torch.load(resume_path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise ResumeError(4, f'[RESUME] resume unreadable/corrupt with weights_only=True: {type(exc).__name__}: {exc} / تعذّر قراءة نقطة الاستئناف أو تلفها')
    if not isinstance(ckp, dict):
        raise ResumeError(4, f'[RESUME] resume payload is {type(ckp).__name__}, expected dict / الحمولة ليست قاموسًا')
    for req in ('model', 'optimizer', 'epoch', 'step', 'world_size'):
        if req not in ckp:
            raise ResumeError(5, f'[RESUME] resume missing required field: {req} / حقل إلزامي مفقود')
    if not isinstance(ckp['model'], dict) or not isinstance(ckp['optimizer'], dict):
        raise ResumeError(5, '[RESUME] model/optimizer state must be dicts / بنية الحالة غير سليمة')
    if not _is_int(ckp['epoch']) or not _is_int(ckp['step']) or not _is_int(ckp['world_size']):
        raise ResumeError(5, '[RESUME] epoch/step/world_size must be plain ints (no bools) / الأنواع غير سليمة')
    fmt = ckp.get('format')
    if fmt is not None and fmt != RESUME_FORMAT:
        raise ResumeError(5, f'[RESUME] unknown resume format {fmt!r} / نسخة استئناف غير معروفة')
    is_new_format = fmt == RESUME_FORMAT
    if is_new_format:
        if ckp.get('rng_state') is None:
            raise ResumeError(5, '[RESUME] new-format resume requires rng_state / حالة العشوائية مطلوبة')
        _validate_rng_state(ckp['rng_state'])
    elif ckp.get('rng_state') is not None:
        _validate_rng_state(ckp['rng_state'])
    for k, t in ckp['model'].items():
        if not torch.is_tensor(t):
            raise ResumeError(5, f'[RESUME] model entry {k} is not a tensor / ليست موترًا')
        if not bool(torch.isfinite(t).all()):
            raise ResumeError(5, f'[RESUME] non-finite saved weight in {k} / قيم غير منتهية')
    if model is not None:
        msd = model.state_dict()
        saved_keys = set(ckp['model'].keys())
        model_keys = set(msd.keys())
        if saved_keys != model_keys:
            missing = sorted(model_keys - saved_keys)[:3]
            extra = sorted(saved_keys - model_keys)[:3]
            raise ResumeError(5, f'[RESUME] saved model parameter mapping mismatch (missing={missing}, extra={extra}) / تعيين معاملات غير مطابق')
        for k, t in ckp['model'].items():
            if tuple(t.shape) != tuple(msd[k].shape):
                raise ResumeError(5, f'[RESUME] saved model tensor shape mismatch on {k}: saved {tuple(t.shape)} != model {tuple(msd[k].shape)} / شكل موتر غير مطابق')
    ws_saved = int(ckp['world_size'])
    ws_now = dist.get_world_size() if dist.is_initialized() else 1
    if ws_saved != ws_now:
        raise ResumeError(5, f'[RESUME] exact resume refuses world_size change (saved={ws_saved}, current={ws_now}) / الاستئناف الدقيق يرفض تغيّر عدد العمليات')

    meta = ckp.get('run_meta')
    if require_meta and meta is None:
        raise ResumeError(5, '[RESUME] resume has no run_meta fingerprint; refusing an unverifiable state / لا توجد بصمة تشغيل للتحقق')
    if not isinstance(meta, dict):
        raise ResumeError(5, f'[RESUME] run_meta is {type(meta).__name__}, expected dict / بصمة التشغيل ليست قاموسًا')
    need_session = require_session or (isinstance(expect_meta.get('session_id'), str) and bool(expect_meta.get('session_id')))
    saved_sid = meta.get('session_id')
    if need_session:
        if not isinstance(saved_sid, str) or not saved_sid.strip():
            raise ResumeError(5, '[RESUME] resume has no valid saved session identity / هوية الجلسة المطلوبة مفقودة')
    elif saved_sid is not None and (not isinstance(saved_sid, str) or not saved_sid.strip()):
        raise ResumeError(5, '[RESUME] saved session identity is malformed / هوية الجلسة غير سليمة')
    for k, v in expect_meta.items():
        if v is None or k in _RESUME_SKIP_KEYS:
            continue
        if k not in meta:
            raise ResumeError(5, f'[RESUME] run_meta missing key: {k} / نقص في بصمة التشغيل')
        if meta[k] != v:
            raise ResumeError(5, f'[RESUME] config mismatch on {k}: resume={meta[k]!r} now={v!r} / عدم توافق إعداد نقطة الاستئناف')

    # --- saved-position bounds (last completed batch convention) ---
    epochs = meta.get('epochs', expect_meta.get('epochs'))
    iters = meta.get('iters_per_epoch', expect_meta.get('iters_per_epoch'))
    accum = meta.get('accumulation_steps', expect_meta.get('accumulation_steps', 1))
    epoch, step = int(ckp['epoch']), int(ckp['step'])
    if not _is_int(epochs) or not _is_int(iters) or not _is_int(accum) or epochs <= 0 or iters <= 0 or accum <= 0:
        raise ResumeError(5, '[RESUME] plan counters (epochs/iters/accum) must be positive ints / عدّادات غير صالحة')
    if not (0 <= epoch < epochs):
        raise ResumeError(5, f'[RESUME] epoch {epoch} out of range 0..{epochs - 1} / الجولة خارج النطاق')
    if not (1 <= step <= iters):
        raise ResumeError(5, f'[RESUME] step {step} out of range 1..{iters} / الخطوة خارج النطاق')
    if not (step % accum == 0 or step == iters):
        raise ResumeError(5, f'[RESUME] step {step} is mid-accumulation (A={accum}) and not an epoch end / موضع داخل تجميع التدرجات')
    terminal = (epoch == epochs - 1 and step == iters)
    if terminal:
        ckp['_terminal'] = True
    # the only terminal position is (E-1, B); an epoch end inside a nonterminal epoch is
    # valid and continues at the next epoch's batch 1 (handled by the trainer).

    # --- optimizer state validation / update-count reconciliation ---
    opt = ckp['optimizer']
    if 'state' not in opt or 'param_groups' not in opt:
        raise ResumeError(5, '[RESUME] optimizer state missing state/param_groups / حالة المحسّن ناقصة')
    if not isinstance(opt['state'], dict) or not isinstance(opt['param_groups'], list) or not opt['param_groups']:
        raise ResumeError(5, '[RESUME] optimizer state/param_groups have invalid types / بنية المحسّن غير سليمة')

    param_tensors = {}
    if optimizer is not None:
        pidx, idx = {}, 0
        expected_groups = []
        for g in optimizer.param_groups:
            gl = []
            for p in g['params']:
                if id(p) not in pidx:
                    pidx[id(p)] = idx
                    param_tensors[idx] = p
                    idx += 1
                gl.append(pidx[id(p)])
            expected_groups.append(gl)
        saved_groups = []
        for gi, g in enumerate(opt['param_groups']):
            if not isinstance(g, dict) or not isinstance(g.get('params'), list):
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} is malformed / مجموعة محسّن تالفة')
            if any(not _is_int(pi) or pi < 0 for pi in g['params']):
                raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid parameter ids / معرّفات معاملات غير صالحة')
            saved_groups.append(list(g['params']))
        if saved_groups != expected_groups:
            raise ResumeError(5, '[RESUME] optimizer parameter mapping does not match the model optimizer / تعيين معاملات غير مطابق')
    for gi, g in enumerate(opt['param_groups']):
        if not isinstance(g, dict):
            raise ResumeError(5, f'[RESUME] optimizer param group {gi} is not a dict / مجموعة محسّن تالفة')
        if 'params' in g and (not isinstance(g['params'], list) or any(not _is_int(pi) or pi < 0 for pi in g['params'])):
            raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid parameter ids / معرّفات معاملات غير صالحة')
        lr = g.get('lr')
        if lr is not None and (not isinstance(lr, (int, float)) or isinstance(lr, bool)
                               or not math.isfinite(float(lr)) or float(lr) < 0):
            raise ResumeError(5, f'[RESUME] optimizer param group {gi} has invalid lr / معدل تعلم غير صالح')
    _validate_optimizer_group_settings(opt, optimizer, is_new_format)
    group_ids = set()
    for g in opt['param_groups']:
        if isinstance(g, dict) and isinstance(g.get('params'), list):
            group_ids.update(int(pi) for pi in g['params'] if _is_int(pi))

    def _scalar(v):
        if isinstance(v, torch.Tensor):
            if v.numel() != 1 or v.dtype == torch.bool or v.dtype.is_complex:
                return None
            try:
                f = float(v.item())
            except Exception:
                return None
            if not math.isfinite(f) or not f.is_integer():
                return None
            return int(f)
        if _is_int(v):
            return int(v)
        return None

    detailed = optimizer is not None or model is not None
    steps = set()
    state_ids = set()
    for key, s in opt['state'].items():
        if isinstance(key, bool):
            raise ResumeError(5, '[RESUME] optimizer state has an invalid parameter key / مفتاح معامل غير صالح')
        if _is_int(key):
            pi = int(key)
        elif isinstance(key, str) and key.isdigit():
            pi = int(key)
        else:
            raise ResumeError(5, f'[RESUME] optimizer state has a non-integer parameter key {key!r} / مفتاح معامل غير صالح')
        if pi in state_ids:
            raise ResumeError(5, f'[RESUME] duplicate optimizer state entry for parameter {pi} / حالة محسّن مكررة')
        state_ids.add(pi)
        if optimizer is not None and pi not in param_tensors:
            raise ResumeError(5, f'[RESUME] optimizer state references unknown parameter id {pi} / مرجع معامل غير معروف')
        if not isinstance(s, dict):
            raise ResumeError(5, f'[RESUME] optimizer state for parameter {pi} is not a dict / حالة محسّن تالفة')
        if 'step' in s:
            val = _scalar(s['step'])
            if val is None or val < 0:
                raise ResumeError(5, f'[RESUME] optimizer state for parameter {pi} has an invalid step counter / عدّاد محسّن غير صالح')
            steps.add(val)
        elif detailed or any(m in s for m in ('exp_avg', 'exp_avg_sq')):
            raise ResumeError(5, f'[RESUME] optimizer state for parameter {pi} is missing its step counter / عدّاد محسّن مفقود')
        if detailed:
            for mk in ('exp_avg', 'exp_avg_sq'):
                if mk not in s:
                    raise ResumeError(5, f'[RESUME] optimizer state for parameter {pi} is missing {mk} / لحظة محسّن مفقودة')
        for mk in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if mk not in s:
                continue
            t = s[mk]
            if not torch.is_tensor(t):
                raise ResumeError(5, f'[RESUME] optimizer state {mk} for parameter {pi} is not a tensor / ليست موترًا')
            if not bool(torch.isfinite(t).all()):
                raise ResumeError(5, f'[RESUME] non-finite optimizer {mk} for parameter {pi} / قيم محسّن غير منتهية')
            if mk in ('exp_avg_sq', 'max_exp_avg_sq') and bool((t < 0).any()):
                raise ResumeError(5, f'[RESUME] negative second moment {mk} for parameter {pi} / عزم ثانٍ سالب')
            if optimizer is not None and pi in param_tensors and tuple(t.shape) != tuple(param_tensors[pi].shape):
                raise ResumeError(5, f'[RESUME] optimizer {mk} shape mismatch for parameter {pi}: saved {tuple(t.shape)} != model {tuple(param_tensors[pi].shape)} / شكل عزم غير مطابق')
    trace = ckp.get('param_trace')
    if is_new_format:
        if trace is None:
            raise ResumeError(5, '[RESUME] new-format resume requires a parameter trace / أثر المعاملات مطلوب')
        _validate_param_trace(trace, ckp, model, optimizer, state_ids, group_ids)
    elif trace is not None:
        _validate_param_trace(trace, ckp, model, optimizer, state_ids, group_ids)
    attempts = expected_update_attempts(epoch, iters, accum, step)
    if len(steps) > 1:
        raise ResumeError(5, '[RESUME] inconsistent optimizer step counters / عدّادات غير متناسقة')
    done = next(iter(steps)) if steps else 0
    if done > attempts:
        raise ResumeError(5, f'[RESUME] optimizer steps {done} exceed expected attempts {attempts} / تحديثات أكثر من المسموح')
    scaler_active = _validate_scaler_state(ckp.get('scaler'), require_scaler=require_scaler)
    if not scaler_active and done != attempts:
        raise ResumeError(5, f'[RESUME] optimizer steps {done} != {attempts} with no active loss scaler / عدم تطابق عدّاد المحسّن')
    return ckp



def _record_path(weight_path):
    return os.path.splitext(weight_path)[0] + '.complete.json'


def _ref_path(weight_path):
    return os.path.splitext(weight_path)[0] + '.genref.json'


def _lock_path(base_path):
    return base_path + '.wlock'


def _lock_guard_path(lp):
    return os.path.abspath(lp) + '.guard'


def _replace_with_retry(tmp, path, attempts=50):
    """os.replace with bounded retries for transient Windows sharing violations.

    Windows can briefly deny renaming over a destination that is open for reading (for
    example by an indexer or scanner). Retry only transient access/sharing errors on
    Windows; other errors and persistent denial propagate unchanged.
    """
    last = None
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except OSError as exc:
            transient = os.name == 'nt' and (
                isinstance(exc, PermissionError)
                or getattr(exc, 'winerror', None) in (5, 32, 33))
            if not transient:
                raise
            last = exc
            time.sleep(min(0.005 * (attempt + 1), 0.05))
    raise last


def write_atomic_text(path, text):
    tmp = path + '.tmp'
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp, path)
    return path


# ---- recoverable generation commit / resolve (R1-E) ----
# Deterministic test hooks; the shipped trainers never set them.
_COMMIT_HOOK = {'fail_after': None}          # raise after N durable generation writes
_PUBLISH_HOOK = {'fail_before_record': False}


_HELD_LOCKS = {}
_HELD_LOCK_PIDS = {}


def _pid_alive(pid):
    """True when a process with this pid exists. On Windows os.kill(pid, 0) would
    TERMINATE the process, so the Win32 API is used instead; fail closed on doubt."""
    if not _is_int(pid) or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL('kernel32', use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            h = k32.OpenProcess(0x00100000 | 0x1000, False, int(pid))
            if not h:
                return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED -> exists
            try:
                return k32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT -> alive
            finally:
                k32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def _read_lock(lp):
    try:
        with open(lp, 'rb') as f:
            raw = f.read()
    except OSError:
        return None, None
    if not raw:
        return {}, raw
    try:
        obj = json.loads(raw.decode('utf-8'))
    except Exception:
        return None, raw
    return (obj if isinstance(obj, dict) else None), raw


def _lock_stale(lp):
    """A lock is stale ONLY when its recorded owner process is gone (or the file is an
    empty creation-race leftover). File age never steals a live owner's lock."""
    obj, raw = _read_lock(lp)
    if obj is None:
        return False
    if not obj:
        try:
            return (time.time() - os.path.getmtime(lp)) > 2.0
        except OSError:
            return False
    pid = obj.get('pid')
    if not _is_int(pid) or _pid_alive(pid):
        return False
    try:
        return open(lp, 'rb').read() == raw
    except OSError:
        return False


def _write_lock_owner(lp, token):
    fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, json.dumps({'pid': os.getpid(), 'token': token}).encode('utf-8'))
    finally:
        os.close(fd)
    _HELD_LOCKS[lp] = token
    _HELD_LOCK_PIDS[lp] = os.getpid()


def _try_acquire_under_guard(lp, token):
    try:
        _write_lock_owner(lp, token)
        return True
    except FileExistsError:
        pass
    if not _lock_stale(lp):
        return False
    try:
        os.remove(lp)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    try:
        _write_lock_owner(lp, token)
        return True
    except FileExistsError:
        return False


def _acquire_lock(base_path, timeout=None):
    """Single-writer lock so a competing process cannot interleave a generation commit.
    Records pid + a per-acquisition token; a live owner never loses its lock regardless of
    file age and only its token can release it. قفل كاتب واحد يمنع تداخل جيلين."""
    if timeout is None:
        try:
            timeout = float(os.environ.get('WAMEED_LOCK_TIMEOUT', '10'))
        except ValueError:
            timeout = 10.0
    lp = _lock_path(base_path)
    deadline = time.monotonic() + max(0.0, float(timeout))
    token = uuid.uuid4().hex
    guard = OwnershipGuard(_lock_guard_path(lp))
    first = True
    while True:
        if guard.acquire(deadline=deadline, immediate=first, clock=time):
            try:
                if _try_acquire_under_guard(lp, token):
                    return lp
            finally:
                guard.release()
        first = False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ResumeError(10, '[SAVE] another writer holds the save lock; refusing a competing save / كاتب آخر يشغل القفل')
        time.sleep(min(0.05, remaining))


def _release_lock(lp, token=None):
    """Remove the lock ONLY when the caller owns it (matching acquisition token).
    Returns True when removed; a non-owner attempt leaves the lock untouched."""
    owner_pid = _HELD_LOCK_PIDS.get(lp)
    if owner_pid is not None and owner_pid != os.getpid():
        return False
    expected = token if token is not None else _HELD_LOCKS.get(lp)
    if not expected:
        return False
    guard = OwnershipGuard(_lock_guard_path(lp))
    if not guard.acquire(deadline=time.monotonic() + 10.0, clock=time):
        return False
    try:
        obj, _raw = _read_lock(lp)
        if not isinstance(obj, dict) or obj.get('token') != expected:
            return False
        try:
            os.remove(lp)
        except OSError:
            return False
        if _HELD_LOCKS.get(lp) == expected:
            _HELD_LOCKS.pop(lp, None)
        if owner_pid is not None:
            _HELD_LOCK_PIDS.pop(lp, None)
        return True
    finally:
        guard.release()


OWNER_SCHEMA = 'wameed.owner.v1'


def _owner_path(weight_path):
    return os.path.splitext(weight_path)[0] + '.owner.json'


_GID_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def _valid_gid(v):
    return isinstance(v, str) and bool(_GID_RE.match(v))


def _valid_sha256(v):
    return isinstance(v, str) and bool(_SHA256_RE.match(v))


def _valid_size(v):
    return _is_int(v) and v > 0


def _valid_ref_relpath(v):
    if not isinstance(v, str) or not v or '\x00' in v or os.path.isabs(v):
        return False
    if re.match(r'^[A-Za-z]:', v):
        return False
    return True


def _valid_ref_position(pos):
    if not isinstance(pos, dict) or set(pos.keys()) != {'epoch', 'step'}:
        return False
    return _is_int(pos.get('epoch')) and _is_int(pos.get('step')) \
        and pos['epoch'] >= 0 and pos['step'] >= 0


def _valid_string_list(vals):
    return isinstance(vals, list) and all(isinstance(v, str) and bool(v) for v in vals)


def _valid_genref_v2(obj):
    """A modern generation reference is coherent only when every field that pins
    ownership, position, generation, destinations and artifact bytes is present and typed.
    A missing digest/size or an optional owner/position is a corrupt reference, never a
    legacy fallback. / مرجع الجيل الحديث يجب أن يكون مكتمل الحقول والأنواع."""
    if not isinstance(obj, dict) or obj.get('schema') != GENREF_SCHEMA:
        return False
    gid = obj.get('gid')
    if not _valid_gid(gid):
        return False
    root = obj.get('artifacts_root')
    if not isinstance(root, str) or not root or '\x00' in root:
        return False
    for key in ('weight', 'resume'):
        ent = obj.get(key)
        if not isinstance(ent, dict):
            return False
        if not _valid_ref_relpath(ent.get('relpath')):
            return False
        if not _valid_sha256(ent.get('sha256')):
            return False
        if not _valid_size(ent.get('bytes')):
            return False
    tgt = obj.get('target')
    if not isinstance(tgt, dict):
        return False
    if not _valid_ref_relpath(tgt.get('weight')) or not _valid_ref_relpath(tgt.get('resume')):
        return False
    owner = obj.get('owner_session')
    if not isinstance(owner, str) or not owner.strip():
        return False
    if not _valid_ref_position(obj.get('position')):
        return False
    if not _valid_string_list(obj.get('replaced_sessions')):
        return False
    owned = obj.get('owned_gids')
    if not _valid_string_list(owned) or gid not in owned:
        return False
    return True


def _load_ref_readonly(weight_path):
    """Read the committed generation reference without mutating anything. Returns
    (state, ref) where state is 'absent', 'invalid' or 'ok'. A corrupt modern reference is
    never silently ignored or downgraded to an older/legacy/raw state."""
    rp = _ref_path(weight_path)
    if not os.path.exists(rp):
        return 'absent', None
    try:
        with open(rp, encoding='utf-8') as fh:
            obj = json.loads(fh.read())
    except Exception:
        return 'invalid', None
    if not isinstance(obj, dict):
        return 'invalid', None
    schema = obj.get('schema')
    if schema == GENREF_SCHEMA:
        if not _valid_genref_v2(obj):
            return 'invalid', None
        return 'ok', obj
    if schema == GENREF_LEGACY_SCHEMA:
        if not isinstance(obj.get('gid'), str) or not obj.get('gid'):
            return 'invalid', None
        return 'ok', obj
    return 'invalid', None


def _read_owner_legacy_only(weight_path):
    p = _owner_path(weight_path)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding='utf-8') as fh:
            obj = json.loads(fh.read())
        return obj if isinstance(obj, dict) and obj.get('schema') == OWNER_SCHEMA else {'schema': None}
    except Exception:
        return {'schema': None}


def read_committed_state(weight_path):
    """Read-only snapshot of the committed generation owner/position for trainer
    preflight. Never writes or creates an owner marker."""
    state, ref = _load_ref_readonly(weight_path)
    if state == 'invalid':
        raise ResumeError(10, f'[SAVE] committed generation reference is unreadable: {_ref_path(weight_path)} / مرجع الجيل تالف')
    if state == 'absent':
        owner = _read_owner_legacy_only(weight_path)
        if owner is not None and owner.get('schema') != OWNER_SCHEMA:
            raise ResumeError(10, f'[SAVE] target ownership marker is unreadable: {_owner_path(weight_path)} / علامة المالك تالفة')
        return {'gid': None, 'owner': owner.get('session_id') if isinstance(owner, dict) else None,
                'position': None, 'ref': None}
    owner_sid = ref.get('owner_session') if ref.get('schema') == GENREF_SCHEMA else None
    if owner_sid is None and ref.get('schema') == GENREF_LEGACY_SCHEMA:
        legacy = _read_owner_legacy_only(weight_path)
        if legacy is not None and isinstance(legacy, dict) and legacy.get('schema') == OWNER_SCHEMA:
            owner_sid = legacy.get('session_id')
    pos = ref.get('position') if ref.get('schema') == GENREF_SCHEMA else None
    if not isinstance(pos, dict):
        pos = None
    return {'gid': ref.get('gid'), 'owner': owner_sid, 'position': pos, 'ref': ref}


def _read_owner(weight_path):
    state, ref = _load_ref_readonly(weight_path)
    if state == 'invalid':
        return {'schema': None}
    if state == 'ok':
        if ref.get('schema') == GENREF_SCHEMA:
            sid = ref.get('owner_session')
            if sid is None:
                return None
            return {'schema': OWNER_SCHEMA, 'session_id': sid, 'target': os.path.abspath(weight_path)}
        return _read_owner_legacy_only(weight_path)
    return _read_owner_legacy_only(weight_path)


def _write_owner(weight_path, session_id):
    write_atomic_text(_owner_path(weight_path), json.dumps(
        {'schema': OWNER_SCHEMA, 'session_id': session_id,
         'target': os.path.abspath(weight_path),
         'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
        ensure_ascii=False, indent=2))


def _check_session_owner(weight_path, session_id, allow_new_session=False):
    """Read-only ownership pre-check. It never writes an owner marker: ownership changes
    only at the single atomic reference commit under the writer lock. A corrupt marker or
    reference is refused; a different owner is refused unless the caller is allowed to
    request an explicit replacement under the lock."""
    state, _ref = _load_ref_readonly(weight_path)
    if state == 'invalid':
        raise ResumeError(10, f'[SAVE] committed generation reference is unreadable: {_ref_path(weight_path)} / مرجع الجيل تالف')
    owner = _read_owner(weight_path)
    if owner is None:
        return
    if owner.get('schema') != OWNER_SCHEMA:
        raise ResumeError(10, f'[SAVE] target ownership marker is unreadable: {_owner_path(weight_path)} / علامة المالك تالفة')
    current = owner.get('session_id')
    if current == session_id:
        return
    if session_id is not None and allow_new_session:
        return
    raise ResumeError(10, f'[SAVE] target {weight_path} is owned by session {current!r}, not {session_id!r}; refusing an interleaved write / هدف الكتابة يملكه جلسة أخرى')


DESTBIND_SCHEMA = 'wameed.destbind.v1'
PAYLOADBIND_SCHEMA = 'wameed.payloadbind.v1'


def _binding_path(resume_path):
    return os.path.splitext(resume_path)[0] + '.bind.json'


def paths_same(a, b):
    """Compare both canonical and resolved paths so symlink/drive aliases cannot
    disguise a cross-target collision."""
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return False
    try:
        if os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b)):
            return True
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


def _binding_target_payload(weight_path, resume_path):
    bd = os.path.dirname(os.path.abspath(_binding_path(resume_path)))
    return {
        'schema': DESTBIND_SCHEMA,
        'weight': os.path.relpath(os.path.abspath(weight_path), bd),
        'resume': os.path.relpath(os.path.abspath(resume_path), bd),
    }


def _load_binding_readonly(resume_path):
    bp = _binding_path(resume_path)
    if not os.path.exists(bp):
        return 'absent', None
    try:
        with open(bp, encoding='utf-8') as fh:
            obj = json.loads(fh.read())
    except Exception:
        return 'invalid', None
    if not isinstance(obj, dict) or obj.get('schema') != DESTBIND_SCHEMA:
        return 'invalid', None
    for key in ('weight', 'resume'):
        v = obj.get(key)
        if not isinstance(v, str) or not v or os.path.isabs(v):
            return 'invalid', None
    return 'ok', obj


def _binding_matches_target(bind, weight_path, resume_path):
    if not isinstance(bind, dict) or bind.get('schema') != DESTBIND_SCHEMA:
        return False
    bd = os.path.dirname(os.path.abspath(_binding_path(resume_path)))
    try:
        bw = os.path.normpath(os.path.join(bd, bind['weight']))
        br = os.path.normpath(os.path.join(bd, bind['resume']))
    except Exception:
        return False
    return paths_same(bw, weight_path) and paths_same(br, resume_path)


def _acquire_dest_locks(weight_path, resume_path, timeout=None):
    """Acquire the writer locks for BOTH output destinations in a deterministic order.
    On partial acquisition failure every already-held lock is released; otherwise a
    refused contender would leave a new lock file behind."""
    seen = {}
    for base in (weight_path, resume_path):
        lp = _lock_path(base)
        key = os.path.normcase(os.path.abspath(lp))
        if key not in seen:
            seen[key] = (lp, base)
    items = sorted(seen.values(), key=lambda t: os.path.normcase(os.path.abspath(t[0])))
    acquired = []
    try:
        for _lp, base in items:
            acquired.append(_acquire_lock(base, timeout=timeout))
        return acquired
    except BaseException:
        for lp in reversed(acquired):
            try:
                _release_lock(lp)
            except Exception:
                pass
        raise


def check_destination_targets(weight_path, resume_path, allow_legacy_uncommitted=False):
    """Read-only binding check for BOTH destinations: the resume destination binding and
    the committed reference must name exactly the requested (weight, resume) target.
    Refuses cross-target shared resume directories, inverse layouts, corrupt bindings and
    legacy references unless the explicit legacy compatibility path is requested."""
    if paths_same(weight_path, resume_path):
        raise ResumeError(10, f'[SAVE] weight and resume destinations are the same path: {weight_path} / مسارا الحفظ متطابقان')
    bstate, bind = _load_binding_readonly(resume_path)
    if bstate == 'invalid':
        raise ResumeError(10, f'[SAVE] destination binding is unreadable: {_binding_path(resume_path)} / ربط الوجهة تالف')
    if bstate == 'ok' and not _binding_matches_target(bind, weight_path, resume_path):
        raise ResumeError(10, f'[SAVE] resume destination {resume_path} is bound to a different output target; refusing cross-target use / وجهة الاستئناف مرتبطة بهدف آخر')
    rstate, ref = _load_ref_readonly(weight_path)
    if rstate == 'invalid':
        raise ResumeError(10, f'[SAVE] committed generation reference is unreadable: {_ref_path(weight_path)} / مرجع الجيل تالف')
    if rstate != 'ok':
        return {'binding_state': bstate, 'binding': bind, 'ref_state': rstate, 'ref': None}
    schema = ref.get('schema')
    if schema == GENREF_LEGACY_SCHEMA and not allow_legacy_uncommitted:
        raise ResumeError(10, f'[SAVE] legacy v1 generation reference requires the explicit legacy compatibility path: {_ref_path(weight_path)} / مرجع قديم يحتاج مسارًا صريحًا')
    if schema not in (GENREF_SCHEMA, GENREF_LEGACY_SCHEMA):
        raise ResumeError(10, f'[SAVE] committed generation reference has an unknown schema: {_ref_path(weight_path)} / مخطط مرجع غير معروف')
    base = os.path.dirname(os.path.abspath(_ref_path(weight_path)))
    tgt = ref.get('target')
    strict_v2 = schema == GENREF_SCHEMA
    if strict_v2:
        if not _valid_genref_v2(ref):
            raise ResumeError(10, f'[SAVE] committed generation reference is malformed or incomplete: {_ref_path(weight_path)} / مرجع الجيل تالف أو ناقص')
        if bstate != 'ok':
            raise ResumeError(10, f'[SAVE] committed generation reference has no valid destination binding: {_binding_path(resume_path)} / ربط الوجهة مفقود')
        if not isinstance(tgt, dict) or not isinstance(tgt.get('weight'), str) or not tgt.get('weight') \
                or not isinstance(tgt.get('resume'), str) or not tgt.get('resume'):
            raise ResumeError(10, f'[SAVE] committed generation reference lacks target binding: {_ref_path(weight_path)} / مرجع بلا ربط هدف')
    if isinstance(tgt, dict) and tgt.get('weight') is not None and tgt.get('resume') is not None:
        tw, tr = tgt.get('weight'), tgt.get('resume')
        if not isinstance(tw, str) or not tw or not isinstance(tr, str) or not tr:
            raise ResumeError(10, f'[SAVE] committed generation target binding is malformed: {_ref_path(weight_path)} / ربط الهدف تالف')
        if os.path.isabs(tw) or os.path.isabs(tr):
            raise ResumeError(10, f'[SAVE] committed generation target binding must be relative: {_ref_path(weight_path)} / ربط الهدف تالف')
        if not paths_same(os.path.normpath(os.path.join(base, tw)), weight_path) or \
                not paths_same(os.path.normpath(os.path.join(base, tr)), resume_path):
            raise ResumeError(10, f'[SAVE] requested destinations ({weight_path}, {resume_path}) do not match the committed target of {_ref_path(weight_path)} / الوجهتان لا تطابقان الهدف الملتزم')
    elif tgt is not None and not allow_legacy_uncommitted:
        raise ResumeError(10, f'[SAVE] committed generation target binding is malformed: {_ref_path(weight_path)} / ربط الهدف تالف')
    for key, req in (('weight', weight_path), ('resume', resume_path)):
        ent = ref.get(key)
        if not isinstance(ent, dict) or not isinstance(ent.get('relpath'), str) or not ent.get('relpath'):
            raise ResumeError(10, f'[SAVE] committed generation reference is missing the {key} relpath: {_ref_path(weight_path)} / مرجع ناقص')
        member = os.path.normpath(os.path.join(base, ent['relpath']))
        if not paths_same(os.path.dirname(member), os.path.dirname(os.path.abspath(req))):
            raise ResumeError(10, f'[SAVE] committed {key} member directory does not match the requested destination directory / مجلد العضو لا يطابق الوجهة')
    return {'binding_state': bstate, 'binding': bind, 'ref_state': rstate, 'ref': ref}


def make_pair_payloads(model, optimizer, scaler, epoch, step, run_meta, wandb=None,
                       session_counters=None):
    """Build the FP16 export and the FP32 resume payload from ONE state_dict snapshot, with
    the optimizer update count, session id and a parameter trace that distinguishes
    updated, genuinely inactive/stateless, tied and frozen parameters, so the two files are
    one immutable generation.
    يبني التصدير FP16 وحالة FP32 وأثر المعاملات من لقطة واحدة لتشكل جيلاً واحدًا."""
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    sd = raw.state_dict()
    weight_obj = {k: v.detach().half().cpu() for k, v in sd.items()}
    opt_sd = optimizer.state_dict()
    saved_ids = set()
    for k in opt_sd.get('state', {}).keys():
        if _is_int(k):
            saved_ids.add(int(k))
        elif isinstance(k, str) and k.isdigit():
            saved_ids.add(int(k))
    pidx = {}
    nxt = 0
    for g in optimizer.param_groups:
        for p in g['params']:
            if id(p) not in pidx:
                pidx[id(p)] = nxt
                nxt += 1
    group_ids = set(pidx.values())
    params = list(raw.named_parameters(remove_duplicate=False))
    counts = {}
    for _n, p in params:
        counts[id(p)] = counts.get(id(p), 0) + 1
    param_by_name = {n: p for n, p in params}
    buf_names = {n for n, _b in raw.named_buffers(remove_duplicate=False)}
    entries = {}
    for k in sd.keys():
        if k in param_by_name:
            p = param_by_name[k]
            oid = pidx.get(id(p))
            entries[k] = {
                'kind': 'parameter', 'optimizer_id': oid,
                'requires_grad': bool(getattr(p, 'requires_grad', False)),
                'tied': counts.get(id(p), 1) > 1,
                'stateful': oid is not None and oid in saved_ids,
            }
        elif k in buf_names:
            entries[k] = {'kind': 'buffer', 'optimizer_id': None,
                          'requires_grad': False, 'tied': False, 'stateful': False}
        else:
            entries[k] = {'kind': 'buffer', 'optimizer_id': None,
                          'requires_grad': False, 'tied': False, 'stateful': False}
    param_trace = {
        'schema': PARAMTRACE_SCHEMA,
        'stateful_ids': sorted(saved_ids),
        'stateless_ids': sorted(group_ids - saved_ids),
        'entries': entries,
    }
    resume_data = {
        'format': RESUME_FORMAT,
        'model': {k: v.detach().float().cpu() for k, v in sd.items()},
        'optimizer': opt_sd,
        'param_trace': param_trace,
        'epoch': int(epoch), 'step': int(step),
        'world_size': dist.get_world_size() if dist.is_initialized() else 1,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'run_meta': run_meta,
        'rng_state': capture_rng_state(),
    }
    if isinstance(session_counters, dict):
        # Durable session counters travel with the committed generation so a crash cannot
        # leave abandoned optimizer attempts counted as applied after resume.
        resume_data['session_counters'] = {
            'optimizer_attempts': int(session_counters.get('optimizer_attempts') or 0),
            'successful_updates': int(session_counters.get('successful_updates') or 0),
        }
    wandb_id = None
    if wandb:
        run = getattr(wandb, 'get_run', lambda: None)()
        wandb_id = getattr(run, 'id', None) if run else getattr(wandb, 'id', None)
    resume_data['wandb_id'] = wandb_id
    return weight_obj, resume_data


def _file_meta(path):
    return {'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}


def commit_generation(weight_path, resume_path, weight_obj, resume_data, artifacts_root=None,
                      allow_new_session=False, expected_prev_gid=None, expected_owner_session=None):
    """Stage the (weight, resume) pair into a uniquely named generation and verify it, then
    switch ONE reference atomically. That single reference write is the commit point for
    both ownership and the committed generation: an interruption before it leaves the
    previous owner/generation authoritative, and ownership never changes through a
    separate marker file. Pre-lock checks are read-only; ownership, expected prior
    generation, monotonic position and replacement decisions are re-evaluated under the
    writer lock before any mutation. The save path never deletes unowned files.
    نشر جيل موثّق ثم تبديل مرجع واحد ذرّي يضم المالك والجيل معًا."""
    assert_within_sandbox(weight_path)
    assert_within_sandbox(resume_path)
    root = os.path.abspath(artifacts_root or os.path.dirname(os.path.abspath(weight_path)))
    run_meta = resume_data.get('run_meta') if isinstance(resume_data, dict) else None
    session_id = run_meta.get('session_id') if isinstance(run_meta, dict) else None
    if not isinstance(session_id, str) or not session_id.strip():
        raise ResumeError(10, '[SAVE] generation commit requires a nonempty session owner in run_meta / لا يمكن نشر جيل بلا مالك جلسة')
    if not isinstance(resume_data, dict) or not _is_int(resume_data.get('epoch')) \
            or not _is_int(resume_data.get('step')) \
            or resume_data['epoch'] < 0 or resume_data['step'] < 0:
        raise ResumeError(10, '[SAVE] generation commit requires typed epoch/step counters / موضع الجيل غير صالح')
    # Read-only pre-check so an obvious foreign writer or cross-target destination is
    # refused promptly without touching any file; the authoritative decision is made
    # under BOTH destination locks below.
    _check_session_owner(weight_path, session_id, allow_new_session=allow_new_session)
    check_destination_targets(weight_path, resume_path)
    locks = _acquire_dest_locks(weight_path, resume_path)
    try:
        check_destination_targets(weight_path, resume_path)
        state, prev_ref = _load_ref_readonly(weight_path)
        if state == 'invalid':
            raise ResumeError(10, f'[SAVE] committed generation reference is unreadable: {_ref_path(weight_path)} / مرجع الجيل تالف')
        legacy_owner = _read_owner_legacy_only(weight_path)
        if legacy_owner is not None and legacy_owner.get('schema') != OWNER_SCHEMA:
            raise ResumeError(10, f'[SAVE] target ownership marker is unreadable: {_owner_path(weight_path)} / علامة المالك تالفة')
        prev_gid = prev_ref.get('gid') if isinstance(prev_ref, dict) else None
        prev_owner = None
        prev_pos = None
        replaced = []
        owned = []
        if isinstance(prev_ref, dict) and prev_ref.get('schema') == GENREF_SCHEMA:
            prev_owner = prev_ref.get('owner_session')
            pos = prev_ref.get('position')
            if isinstance(pos, dict) and _is_int(pos.get('epoch')) and _is_int(pos.get('step')):
                prev_pos = (int(pos['epoch']), int(pos['step']))
            if isinstance(prev_ref.get('replaced_sessions'), list):
                replaced = [s for s in prev_ref['replaced_sessions'] if isinstance(s, str)]
            if isinstance(prev_ref.get('owned_gids'), list):
                owned = [g for g in prev_ref['owned_gids'] if isinstance(g, str) and g]
        elif isinstance(legacy_owner, dict) and legacy_owner.get('schema') == OWNER_SCHEMA:
            prev_owner = legacy_owner.get('session_id')
        if prev_owner is None and isinstance(legacy_owner, dict) and legacy_owner.get('schema') == OWNER_SCHEMA:
            prev_owner = legacy_owner.get('session_id')

        if prev_owner is not None and session_id is None:
            raise ResumeError(10, f'[SAVE] target {weight_path} is owned by session {prev_owner!r}; a writer without a session cannot replace it / هدف الكتابة يملكه جلسة أخرى')
        replacement = False
        if prev_owner is not None and session_id is not None and prev_owner != session_id:
            if not allow_new_session:
                raise ResumeError(10, f'[SAVE] target {weight_path} is owned by session {prev_owner!r}, not {session_id!r}; refusing an interleaved write / هدف الكتابة يملكه جلسة أخرى')
            if session_id in replaced:
                raise ResumeError(10, f'[SAVE] session {session_id!r} previously owned this target and cannot reclaim it by alternating overwrites / جلسة سابقة لا تستعيد الهدف بتبادل الكتابة')
            if expected_prev_gid is not None and expected_prev_gid != prev_gid:
                raise ResumeError(10, f'[SAVE] stale writer: expected prior generation {expected_prev_gid!r} but committed generation is {prev_gid!r} / كاتب متأخر')
            if expected_owner_session is not None and expected_owner_session != prev_owner:
                raise ResumeError(10, f'[SAVE] stale writer: expected owner {expected_owner_session!r} but current owner is {prev_owner!r} / كاتب متأخر')
            replacement = True
        else:
            if expected_prev_gid is not None and expected_prev_gid != prev_gid:
                raise ResumeError(10, f'[SAVE] stale writer: expected prior generation {expected_prev_gid!r} but committed generation is {prev_gid!r} / كاتب متأخر')
            if expected_owner_session is not None and prev_owner is not None and expected_owner_session != prev_owner:
                raise ResumeError(10, f'[SAVE] stale writer: expected owner {expected_owner_session!r} but current owner is {prev_owner!r} / كاتب متأخر')
            if prev_owner is not None and prev_owner == session_id and prev_pos is not None \
                    and isinstance(resume_data, dict) \
                    and _is_int(resume_data.get('epoch')) and _is_int(resume_data.get('step')):
                new_pos = (int(resume_data['epoch']), int(resume_data['step']))
                if new_pos < prev_pos:
                    raise ResumeError(10, f'[SAVE] session {session_id!r} cannot roll the committed position back from {prev_pos} to {new_pos} / تراجع عن موضع الجيل المنشور')

        gid = uuid.uuid4().hex[:12]
        gw = f'{os.path.splitext(weight_path)[0]}.gen.{gid}.pth'
        gr = f'{os.path.splitext(resume_path)[0]}.gen.{gid}.pth'
        save_data = resume_data
        if isinstance(resume_data, dict):
            save_data = dict(resume_data)
            rdir = os.path.dirname(os.path.abspath(resume_path))
            save_data['_wameed_binding'] = {
                'schema': PAYLOADBIND_SCHEMA,
                'gid': gid,
                'session_id': session_id,
                'weight_target': os.path.relpath(os.path.abspath(weight_path), rdir),
                'resume_target': os.path.relpath(os.path.abspath(resume_path), rdir),
                'epoch': int(resume_data['epoch']) if _is_int(resume_data.get('epoch')) else None,
                'step': int(resume_data['step']) if _is_int(resume_data.get('step')) else None,
            }
        atomic_torch_save(weight_obj, gw)
        if _COMMIT_HOOK['fail_after'] == 1:
            raise RuntimeError('[TEST] injected failure after the first file replacement')
        atomic_torch_save(save_data, gr)
        if _COMMIT_HOOK['fail_after'] == 2:
            raise RuntimeError('[TEST] injected failure before the reference switch')
        try:
            _assert_pair_consistent(gw, gr)
        except Exception:
            for _p in (gw, gr):
                try:
                    if os.path.exists(_p):
                        os.remove(_p)
                except OSError:
                    pass
            raise
        wmeta = _file_meta(gw)
        rmeta = _file_meta(gr)
        ref_path = _ref_path(weight_path)
        base = os.path.dirname(os.path.abspath(ref_path))
        new_replaced = list(replaced)
        if replacement and prev_owner and prev_owner not in new_replaced:
            new_replaced.append(prev_owner)
        if replacement:
            new_owned = [gid]
        else:
            new_owned = list(owned)
            if gid not in new_owned:
                new_owned.append(gid)
        pos_dict = {'epoch': int(resume_data['epoch']), 'step': int(resume_data['step'])}
        ref = {
            'schema': GENREF_SCHEMA, 'gid': gid, 'artifacts_root': root,
            'weight': {'relpath': os.path.relpath(os.path.abspath(gw), root),
                       'sha256': wmeta['sha256'], 'bytes': wmeta['bytes']},
            'resume': {'relpath': os.path.relpath(os.path.abspath(gr), root),
                       'sha256': rmeta['sha256'], 'bytes': rmeta['bytes']},
            'target': {
                'weight': os.path.relpath(os.path.abspath(weight_path), base),
                'resume': os.path.relpath(os.path.abspath(resume_path), base),
            },
            'owner_session': session_id,
            'position': pos_dict,
            'replaced_sessions': new_replaced,
            'owned_gids': new_owned,
        }
        bstate, bnow = _load_binding_readonly(resume_path)
        if bstate == 'invalid':
            raise ResumeError(10, f'[SAVE] destination binding is unreadable: {_binding_path(resume_path)} / ربط الوجهة تالف')
        if bstate == 'ok':
            if not _binding_matches_target(bnow, weight_path, resume_path):
                raise ResumeError(10, f'[SAVE] resume destination {resume_path} is bound to a different output target / وجهة الاستئناف مرتبطة بهدف آخر')
        else:
            write_atomic_text(_binding_path(resume_path), json.dumps(
                _binding_target_payload(weight_path, resume_path), ensure_ascii=False, indent=2))
        write_atomic_text(ref_path, json.dumps(ref, ensure_ascii=False, indent=2))
        if _COMMIT_HOOK['fail_after'] == 3:
            raise RuntimeError('[TEST] injected failure after publication of the reference')
        _atomic_copy(gw, weight_path)
        _atomic_copy(gr, resume_path)
        _prune_generations(weight_path, resume_path, keep_gid=gid,
                           keep_gids=(prev_gid,) if prev_gid else (), owned_gids=new_owned)
        return gid, ref
    finally:
        for _lp in reversed(locks):
            _release_lock(_lp)


def _prune_generations(weight_path, resume_path, keep_gid, keep_gids=(), owned_gids=None):
    """Remove ONLY stale staged generation files that this target positively owns:
    a gid is deletable only when it is listed in the committed reference's owned_gids
    list for THIS target pair. Filename shape alone never establishes ownership, so
    unowned/foreign files, sentinels, other targets (including overlapping prefixes),
    the current generation, the preceding recoverable pair and any generation referenced
    by a completion record are preserved. When ownership is uncertain files are retained.
    يحذف أجيال الهدف نفسه المؤكدة الملكية فقط بعد النشر الحالي."""
    if owned_gids is None:
        owned_gids = []
    owned_set = {g for g in owned_gids if isinstance(g, str) and g}
    if keep_gid not in owned_set:
        return  # ownership of the current generation is uncertain: delete nothing
    targets = []
    for p in (weight_path, resume_path):
        ap = os.path.abspath(p)
        d = os.path.dirname(ap)
        stem = os.path.basename(os.path.splitext(ap)[0])
        targets.append((d, stem))
    protected_gids = {keep_gid}
    for g in keep_gids:
        if g:
            protected_gids.add(g)
    protected_names = set()
    rec_p = _record_path(weight_path)
    if os.path.exists(rec_p):
        try:
            with open(rec_p, encoding='utf-8') as fh:
                rec = json.loads(fh.read())
            files = rec.get('files', {}) if isinstance(rec, dict) else {}
            for ent in files.values():
                if isinstance(ent, dict):
                    for key in ('path', 'relpath'):
                        v = ent.get(key)
                        if v:
                            protected_names.add(os.path.basename(v))
        except Exception:
            pass
    for d, stem in targets:
        prefix = stem + '.gen.'
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if not (n.startswith(prefix) and n.endswith('.pth')):
                continue
            if n in protected_names:
                continue
            gid = n[len(prefix):-4]
            if gid not in owned_set:
                continue  # ownership not proven for this target: retain
            if gid in protected_gids:
                continue
            try:
                os.remove(os.path.join(d, n))
            except OSError:
                pass



def read_verified_member_bytes(path, ent, key='artifact'):
    """Read an artifact once and prove its size and full SHA-256 against the mandatory
    reference metadata. Returns the verified bytes so deserialization never re-reads a
    mutable file. / قراءة وحدة التحقق مرة واحدة وإعادة البايتات الموثقة."""
    if not isinstance(ent, dict) or not _valid_sha256(ent.get('sha256')) or not _valid_size(ent.get('bytes')):
        raise ResumeError(10, f'[SAVE] committed reference {key} entry lacks a valid full digest/size / مرجع بلا بصمة أو حجم صالح')
    if not os.path.exists(path):
        raise ResumeError(10, f'[SAVE] committed {key} member is missing: {path} / عضو مرجع مفقود')
    try:
        with open(path, 'rb') as fh:
            data = fh.read()
    except OSError as exc:
        raise ResumeError(10, f'[SAVE] committed {key} member cannot be read: {path}: {exc} / تعذّر قراءة عضو المرجع')
    if len(data) != ent['bytes']:
        raise ResumeError(10, f'[SAVE] committed {key} bytes changed versus committed generation (size mismatch) / تغيّر حجم الجيل')
    if hashlib.sha256(data).hexdigest() != ent['sha256']:
        raise ResumeError(10, f'[SAVE] committed {key} bytes changed versus committed generation (sha256 mismatch) / تغيّرت بايتات الجيل')
    return data


def resolve_committed(weight_path, resume_path, allow_legacy_uncommitted=False):
    """Return the authoritative committed (weight, resume) paths. The destination binding
    and generation reference are authoritative: a malformed binding/reference, a target
    mismatch, a missing member or an unbound canonical resume is a hard refusal (never a
    silent fallback). Only genuinely absent state with no bound destination falls back to
    canonical names (so strict resume reports a missing checkpoint), and uncommitted/legacy
    inputs require the explicit legacy compatibility path.
    إرجاع ملفات الجيل المنشور؛ الربط والمرجع حاسمان ولا يوجد رجوع صامت."""
    ck = check_destination_targets(weight_path, resume_path,
                                   allow_legacy_uncommitted=allow_legacy_uncommitted)
    rstate = ck['ref_state']
    bstate = ck['binding_state']
    if rstate == 'absent':
        if bstate == 'ok':
            raise ResumeError(10, f'[SAVE] committed generation reference is missing for bound destination {_ref_path(weight_path)}; refusing stale aliases / مرجع مفقود لوجهة مرتبطة')
        if os.path.exists(resume_path):
            if not allow_legacy_uncommitted:
                raise ResumeError(10, f'[SAVE] uncommitted canonical resume {resume_path} has no destination binding or committed reference; use the explicit legacy path / استئناف غير ملتزم يحتاج مسارًا قديمًا صريحًا')
            return weight_path, resume_path, None
        return weight_path, resume_path, None
    ref = ck['ref']
    schema = ref.get('schema')
    if schema == GENREF_LEGACY_SCHEMA and not allow_legacy_uncommitted:
        raise ResumeError(10, f'[SAVE] legacy v1 generation reference requires the explicit legacy compatibility path: {_ref_path(weight_path)} / مرجع قديم يحتاج مسارًا صريحًا')
    gid = ref.get('gid')
    if not isinstance(gid, str) or not gid:
        raise ResumeError(10, f'[SAVE] committed generation reference has no generation id: {_ref_path(weight_path)} / مرجع بلا معرّف جيل')
    base = os.path.dirname(os.path.abspath(_ref_path(weight_path)))
    w = os.path.normpath(os.path.join(base, ref['weight']['relpath']))
    r = os.path.normpath(os.path.join(base, ref['resume']['relpath']))
    if not os.path.exists(w) or not os.path.exists(r):
        raise ResumeError(10, f'[SAVE] committed generation reference points to missing member(s): {w} / {r} / عضو مرجع مفقود')
    expected_w = os.path.join(os.path.dirname(os.path.abspath(weight_path)),
                              f'{os.path.splitext(os.path.basename(weight_path))[0]}.gen.{gid}.pth')
    expected_r = os.path.join(os.path.dirname(os.path.abspath(resume_path)),
                              f'{os.path.splitext(os.path.basename(resume_path))[0]}.gen.{gid}.pth')
    if not paths_same(w, expected_w) or not paths_same(r, expected_r):
        raise ResumeError(10, f'[SAVE] committed generation members do not match generation id {gid} and requested destinations: {w} / {r} / أعضاء الجيل لا تطابق المعرّف والوجهة')
    if schema == GENREF_SCHEMA and not allow_legacy_uncommitted and bstate != 'ok':
        raise ResumeError(10, f'[SAVE] committed generation reference has no valid destination binding: {_binding_path(resume_path)} / ربط الوجهة مفقود')
    if schema == GENREF_SCHEMA:
        read_verified_member_bytes(w, ref['weight'], 'weight')
        read_verified_member_bytes(r, ref['resume'], 'resume')
    return w, r, ref


def validate_committed_loaded(ref, canonical_weight, canonical_resume, w_act, r_act, ckp,
                              allow_legacy=False):
    """Validate the SELECTED bytes and payload of a loaded checkpoint against the committed
    reference before any model/optimizer state is applied: member paths, generation id,
    sha256/size, destination binding, payload generation/session/position and target paths.
    Returns True; raises ResumeError(10) on any mismatch."""
    if not isinstance(ckp, dict):
        raise ResumeError(10, '[RESUME] loaded checkpoint payload is not a dict / حمولة الاستئناف غير صالحة')
    if ref is None:
        if not allow_legacy:
            raise ResumeError(10, '[RESUME] uncommitted canonical checkpoint has no committed generation reference / استئناف غير ملتزم')
        if not paths_same(w_act, canonical_weight) or not paths_same(r_act, canonical_resume):
            raise ResumeError(10, '[RESUME] legacy selected paths do not match the canonical destinations / مسارات قديمة غير مطابقة')
        return True
    if not isinstance(ref, dict):
        raise ResumeError(10, '[RESUME] committed generation reference is invalid / مرجع الجيل غير صالح')
    schema = ref.get('schema')
    strict_v2 = schema == GENREF_SCHEMA
    if schema == GENREF_LEGACY_SCHEMA:
        if not allow_legacy:
            raise ResumeError(10, '[RESUME] legacy v1 generation reference requires the explicit legacy path / مرجع قديم يحتاج مسارًا صريحًا')
    elif schema != GENREF_SCHEMA:
        raise ResumeError(10, '[RESUME] unknown committed generation reference schema / مخطط مرجع غير معروف')
    if strict_v2 and not _valid_genref_v2(ref):
        raise ResumeError(10, '[RESUME] committed generation reference is malformed or incomplete / مرجع الجيل تالف أو ناقص')
    gid = ref.get('gid')
    if not isinstance(gid, str) or not gid:
        raise ResumeError(10, '[RESUME] committed generation reference has no generation id / مرجع بلا معرّف جيل')
    base = os.path.dirname(os.path.abspath(_ref_path(canonical_weight)))
    for key, canon, act in (('weight', canonical_weight, w_act), ('resume', canonical_resume, r_act)):
        ent = ref.get(key)
        if not isinstance(ent, dict) or not isinstance(ent.get('relpath'), str) or not ent.get('relpath'):
            raise ResumeError(10, f'[RESUME] committed reference is missing the {key} entry / مرجع ناقص')
        member = os.path.normpath(os.path.join(base, ent['relpath']))
        if not paths_same(member, act):
            raise ResumeError(10, f'[RESUME] selected {key} path does not match the committed generation record / المسار المختار لا يطابق الجيل')
        expected = os.path.join(os.path.dirname(os.path.abspath(canon)),
                                f'{os.path.splitext(os.path.basename(canon))[0]}.gen.{gid}.pth')
        if not paths_same(act, expected):
            raise ResumeError(10, f'[RESUME] selected {key} file does not match generation id {gid} / ملف الجيل لا يطابق المعرّف')
        if not os.path.exists(act):
            raise ResumeError(10, f'[RESUME] selected {key} file is missing: {act} / ملف مفقود')
        if strict_v2:
            read_verified_member_bytes(act, ent, key)
        else:
            if ent.get('sha256') is not None and sha256_file(act) != ent.get('sha256'):
                raise ResumeError(10, f'[RESUME] selected {key} bytes changed versus committed generation (sha256 mismatch) / تغيّرت بايتات الجيل')
            if ent.get('bytes') is not None and os.path.getsize(act) != ent.get('bytes'):
                raise ResumeError(10, f'[RESUME] selected {key} size changed versus committed generation / تغيّر حجم الجيل')
    require_pb = strict_v2 and not allow_legacy
    if require_pb:
        try:
            check_destination_targets(canonical_weight, canonical_resume)
        except ResumeError as exc:
            raise ResumeError(10, exc.msg)
        bstate, _bind = _load_binding_readonly(canonical_resume)
        if bstate != 'ok':
            raise ResumeError(10, f'[RESUME] destination binding is missing/invalid for {canonical_resume} / ربط الوجهة مفقود')
    pb = ckp.get('_wameed_binding')
    if pb is not None:
        if not isinstance(pb, dict) or pb.get('schema') != PAYLOADBIND_SCHEMA:
            raise ResumeError(10, '[RESUME] payload generation binding is malformed / ربط حمولة الجيل تالف')
        if pb.get('gid') != gid:
            raise ResumeError(10, f'[RESUME] payload belongs to generation {pb.get("gid")!r}, not {gid!r} / حمولة الجيل لا تطابق المرجع')
        if _is_int(ckp.get('epoch')) and _is_int(ckp.get('step')):
            if pb.get('epoch') != int(ckp['epoch']) or pb.get('step') != int(ckp['step']):
                raise ResumeError(10, '[RESUME] payload binding position does not match checkpoint counters / موضع ربط الحمولة لا يطابق')
        rdir = os.path.dirname(os.path.abspath(r_act))
        pwt, prt = pb.get('weight_target'), pb.get('resume_target')
        if not isinstance(pwt, str) or not pwt or os.path.isabs(pwt) \
                or not isinstance(prt, str) or not prt or os.path.isabs(prt):
            raise ResumeError(10, '[RESUME] payload binding target paths are malformed / مسارات ربط الحمولة تالفة')
        if not paths_same(os.path.normpath(os.path.join(rdir, pwt)), canonical_weight) or \
                not paths_same(os.path.normpath(os.path.join(rdir, prt)), canonical_resume):
            raise ResumeError(10, '[RESUME] payload is bound to different output destinations / حمولة الجيل مرتبطة بوجهة أخرى')
        rmeta = ckp.get('run_meta') if isinstance(ckp.get('run_meta'), dict) else {}
        sess = pb.get('session_id')
        if require_pb and (not isinstance(sess, str) or not sess.strip()):
            raise ResumeError(10, '[RESUME] payload binding lacks a nonempty session owner / جلسة ربط الحمولة مفقودة')
        if sess is not None and rmeta.get('session_id') is not None and sess != rmeta.get('session_id'):
            raise ResumeError(10, '[RESUME] payload binding session does not match checkpoint session / جلسة ربط الحمولة لا تطابق')
    elif require_pb:
        raise ResumeError(10, '[RESUME] committed generation payload lacks its binding record / الحمولة تفتقد ربط الجيل')
    owner = ref.get('owner_session')
    rmeta = ckp.get('run_meta') if isinstance(ckp.get('run_meta'), dict) else {}
    if strict_v2:
        saved_session = rmeta.get('session_id')
        if not isinstance(saved_session, str) or not saved_session.strip():
            raise ResumeError(10, '[RESUME] saved checkpoint lacks a nonempty session owner / جلسة الحمولة مفقودة')
        if owner != saved_session:
            raise ResumeError(10, f'[RESUME] committed owner {owner!r} != saved session {saved_session!r} / مالك الجيل لا يطابق الجلسة')
    elif isinstance(owner, str) and owner and rmeta.get('session_id') is not None \
            and owner != rmeta.get('session_id'):
        raise ResumeError(10, f'[RESUME] committed owner {owner!r} != saved session {rmeta.get("session_id")!r} / مالك الجيل لا يطابق الجلسة')
    pos = ref.get('position')
    if strict_v2:
        if not _valid_ref_position(pos):
            raise ResumeError(10, '[RESUME] committed generation reference lacks a typed position / موضع الجيل غير صالح')
        if not _is_int(ckp.get('epoch')) or not _is_int(ckp.get('step')):
            raise ResumeError(10, '[RESUME] checkpoint counters are not typed ints / عدّادات الحمولة غير صالحة')
        if (pos['epoch'], pos['step']) != (int(ckp['epoch']), int(ckp['step'])):
            raise ResumeError(10, f'[RESUME] committed position {pos} does not match checkpoint counters / موضع الجيل لا يطابق')
    elif isinstance(pos, dict) and _is_int(pos.get('epoch')) and _is_int(pos.get('step')) \
            and _is_int(ckp.get('epoch')) and _is_int(ckp.get('step')):
        if (int(pos['epoch']), int(pos['step'])) != (int(ckp['epoch']), int(ckp['step'])):
            raise ResumeError(10, f'[RESUME] committed position {pos} does not match checkpoint counters / موضع الجيل لا يطابق')
    return True


def _record_files_entry(path, root):
    return {'path': os.path.abspath(path),
            'relpath': os.path.relpath(os.path.abspath(path), root),
            'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}


def _resolve_entry(ent, root):
    """Resolve a record entry ONLY from its recorded location: the stored relpath
    relative to the inspected artifact root (relocatable) or, for old records without a
    relpath, the stored absolute path. A caller-supplied canonical/alias path is never
    consulted, so a mutable alias can never stand in for the certified generation."""
    if not isinstance(ent, dict):
        return None
    rel = ent.get('relpath')
    if isinstance(rel, str) and rel:
        cand = os.path.normpath(os.path.join(os.path.abspath(root), rel))
        return cand if os.path.exists(cand) else None
    absp = ent.get('path')
    if isinstance(absp, str) and absp:
        return absp if os.path.exists(absp) else None
    return None


def _entry_matches(ent, root):
    target = _resolve_entry(ent, root)
    if target is None:
        return False, None
    if sha256_file(target) != ent.get('sha256') or os.path.getsize(target) != ent.get('bytes'):
        return False, target
    return True, target


def _validate_record_binding(record, ckp, w_act, r_act, inspected_weight_path=None):
    """Bind the record to the real checkpoint payload and terminal counters. Returns
    (ok, reason). Rejects altered metadata/session/stage/position/generation/target."""
    if not isinstance(ckp, dict):
        return False, 'resume payload is not a dict'
    rmeta = ckp.get('run_meta')
    if not isinstance(rmeta, dict):
        return False, 'checkpoint run_meta is missing or not a dict'
    rec_meta = record.get('run_meta')
    if not isinstance(rec_meta, dict) or rec_meta != rmeta:
        return False, 'record metadata differs from committed checkpoint metadata'
    if not _is_int(ckp.get('epoch')) or not _is_int(ckp.get('step')):
        return False, 'checkpoint epoch/step are not plain ints'
    E, B = rmeta.get('epochs'), rmeta.get('iters_per_epoch')
    if not _is_int(E) or not _is_int(B) or E <= 0 or B <= 0:
        return False, 'checkpoint plan counters (epochs/iters) are missing or invalid'
    e, st = int(ckp['epoch']), int(ckp['step'])
    if not (e == E - 1 and st == B):
        return False, f'checkpoint position (epoch={e}, step={st}) is not terminal for plan {E}x{B}'
    pos = record.get('final_position')
    if not isinstance(pos, dict) or pos.get('epoch') != e or pos.get('step') != st \
            or isinstance(pos.get('epoch'), bool) or isinstance(pos.get('step'), bool):
        return False, 'record final_position does not match checkpoint counters'
    if 'stage' in rmeta and record.get('stage') != rmeta.get('stage'):
        return False, f'record stage {record.get("stage")!r} != checkpoint stage {rmeta.get("stage")!r}'
    sid = rmeta.get('session_id')
    if isinstance(sid, str) and sid and record.get('session_id') != sid:
        return False, 'record session_id does not match checkpoint session metadata'
    gen = record.get('generation')
    if not isinstance(gen, dict):
        return False, 'completion record lacks generation binding'
    gid = gen.get('gid')
    if gid is not None and (not isinstance(gid, str) or not gid):
        return False, 'completion record generation id is invalid'
    files = record.get('files') or {}
    w_rel = (files.get('weight') or {}).get('relpath') if isinstance(files.get('weight'), dict) else None
    r_rel = (files.get('resume') or {}).get('relpath') if isinstance(files.get('resume'), dict) else None
    if gen.get('weight_relpath') != w_rel or gen.get('resume_relpath') != r_rel:
        return False, 'record generation binding does not match recorded artifact relpaths'
    if gid is not None:
        tag = '.gen.' + gid + '.'
        if tag not in os.path.basename(w_act) or tag not in os.path.basename(r_act):
            return False, 'record generation id does not match bound artifact filenames'
    tgt = record.get('target')
    if not isinstance(tgt, dict) or not isinstance(tgt.get('weight'), str) or not tgt.get('weight'):
        return False, 'completion record lacks target binding'
    if inspected_weight_path is not None and \
            os.path.basename(os.path.abspath(inspected_weight_path)) != tgt.get('weight'):
        return False, 'completion record target does not match inspected weight path'
    return True, 'bound to checkpoint metadata and terminal counters'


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
def assert_within_sandbox(path, root=None):
    """When WAMEED_P1_SANDBOX is set, refuse any resolved write target outside it, so a
    changed CWD can never make a test trainer write into the real project or backups.
    يمنع الكتابة خارج مساحة الاختبار حتى لو تغيّر مجلد التشغيل."""
    root = root or os.environ.get('WAMEED_P1_SANDBOX')
    if not root:
        return os.path.abspath(path)
    rp = os.path.normcase(os.path.abspath(path))
    rr = os.path.normcase(os.path.abspath(root))
    if rp != rr and not rp.startswith(rr + os.sep):
        raise ResumeError(9, f'[SANDBOX] write target escapes sandbox: {path} (root={root}) / هدف الكتابة خارج مساحة الاختبار')
    return rp


def legacy_base_evidence(weight_path):
    """Collect non-mutating evidence for a documented pre-record base weight: existence,
    size and full SHA-256. Never opens for write, never creates a completion record.
    يجمع أدلة وزن قديم موثّق دون تعديل أو إصدار شهادة."""
    if not os.path.exists(weight_path):
        return {'path': os.path.abspath(weight_path), 'exists': False}
    return {'path': os.path.abspath(weight_path), 'exists': True,
            'bytes': os.path.getsize(weight_path), 'sha256': sha256_file(weight_path)}