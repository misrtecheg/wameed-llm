import os
import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer, StoppingCriteria, StoppingCriteriaList
from model.model_wameed import WameedConfig, WameedForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params
from trainer.runtime_resolution import load_verified_native, format_chat_input, format_pretrain_input, cut_after_first_stop
warnings.filterwarnings('ignore')

# repo-root /out so the default never depends on the current working directory
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SAVE_DIR = os.path.join(_REPO_ROOT, 'out')

# Characters that end an Arabic sentence / الحروف التي تنهي الجملة العربية
SENTENCE_ENDS = ('.', '؟', '!')

class StopAtSentenceEnd(StoppingCriteria):
    """Finish generation at the first sentence end of a short answer.

    ايقاف التوليد عند أول نهاية جملة في الجواب القصير.

    A small model has no learned notion of an answer's length: left to run it keeps
    writing past the sentence that replies and drifts into other corpus sentences.
    The corpus ends every document with the end-of-text token, which generate()
    already honours through eos_token_id; this criteria covers the case where the
    model writes the full stop but not the special token.
    النموذج الصغير لا يقدّر طول الجواب فيتمادي بعد الجملة المطلوبة؛ رمز نهاية الوثيقة
    مضمون عبر eos_token_id، وهذا المعيار يغطي الحالة التي تُكتب فيها النقطة دون الرمز.
    """

    def __init__(self, tokenizer, prompt_len, ends=SENTENCE_ENDS):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.ends = ends

    def __call__(self, input_ids, scores, **kwargs):
        new = input_ids[0][self.prompt_len:]
        if new.numel() == 0:
            return False
        # Only the last few tokens are decoded: a stop earlier would already have ended
        # the run, so the sentence end can only appear at the tail. / تُفحص آخر الرموز فقط
        tail = self.tokenizer.decode(new[-6:], skip_special_tokens=False)
        return any(end in tail for end in self.ends)


def init_model(args):
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        # Native path: resolve exactly one (verified) generation, derive dims from its record,
        # strict weights_only CPU load before device; unrecorded stages stay on the explicit path.
        model, tokenizer, info = load_verified_native(
            args.save_dir, args.weight,
            device=args.device,
            tokenizer_path=args.load_from,
            hidden_size=args.hidden_size,
            use_moe=bool(args.use_moe),
            allow_legacy=True,
            inference_rope_scaling=args.inference_rope_scaling,
        )
        if args.lora_weight != 'None':
            moe_suffix = '_moe' if args.use_moe else ''
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join(args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
        get_model_params(model, model.config)
        if torch.device(args.device).type == 'cuda':
            model = model.half()
        return model.eval().to(args.device), tokenizer, info
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer, None

def main():
    parser = argparse.ArgumentParser(description="Wameed-LLM model inference and chat / استدلال ومحادثة نموذج Wameed-LLM")
    parser.add_argument('--load_from', default='model', type=str, help="Model load path (model=native torch weights, other paths=transformers format) / مسار تحميل النموذج (model=أوزان torch الأصلية، المسارات الأخرى=صيغة transformers)")
    parser.add_argument('--save_dir', default=_DEFAULT_SAVE_DIR, type=str, help="Model weights directory / مجلد أوزان النموذج")
    parser.add_argument('--weight', default='full_sft', type=str, help="Weight name prefix (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo) / بادئة اسم الوزن (pretrain، full_sft، rlhf، reason، ppo_actor، grpo، spo)")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA weight name (None to disable; options: lora_identity, lora_medical) / اسم وزن LoRA (None للتعطيل؛ الخيارات: lora_identity، lora_medical)")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank, must match training (default 16) / رتبة LoRA، يجب أن تطابق التدريب (الافتراضي 16)")
    parser.add_argument('--hidden_size', default=384, type=int, help="Hidden layer dimension / بُعد الطبقة المخفية")
    parser.add_argument('--num_hidden_layers', default=6, type=int, help="Number of hidden layers / عدد الطبقات المخفية")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes) / استخدام بنية MoE (0=لا، 1=نعم)")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="Enable RoPE position extrapolation (4x, only fixes positional encoding) / تفعيل استقراء مواضع RoPE (4 أضعاف، يعالج ترميز المواضع فقط)")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="Maximum generation length (note: not the model's true long-context ability) / أقصى طول للتوليد (ملاحظة: ليست قدرة النموذج الحقيقية على النصوص الطويلة)")
    parser.add_argument('--temperature', default=0.85, type=float, help="Generation temperature, controls randomness; 0 means greedy / حرارة التوليد تتحكم في العشوائية، والصفر يعني الجشع")
    parser.add_argument('--stop_at_sentence', default=1, type=int, choices=[0, 1], help="End a short answer at the first '.', '؟' or '!' / إنهاء الجواب القصير عند أول نقطة أو علامة استفهام أو تعجب")
    parser.add_argument('--top_p', default=0.95, type=float, help="nucleus sampling threshold (0-1) / عتبة أخذ العينات nucleus (0-1)")
    parser.add_argument('--open_thinking', default=0, type=int, help="Enable adaptive thinking (0=no, 1=yes) / تفعيل التفكير التكيفي (0=لا، 1=نعم)")
    parser.add_argument('--historys', default=0, type=int, help="History rounds to carry (must be even; 0=no history) / جولات السجل المرفقة (يجب أن تكون زوجية؛ 0=بدون سجل)")
    parser.add_argument('--show_speed', default=1, type=int, help="Show decode speed (tokens/s) / عرض سرعة فك الترميز (رمز/ثانية)")
    parser.add_argument('--prompts', default=None, type=str, nargs='+', help="Prompts to run without asking for input / مطالب تُنفَّذ بدون إدخال يدوي")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Run device / جهاز التشغيل")
    args = parser.parse_args()
    
    prompts = [
        'What are your strengths? / ما هي نقاط قوتك؟',
        'Why is the sky blue? / لماذا السماء زرقاء؟',
        'Write a Python function to compute the Fibonacci sequence / اكتب دالة بلغة Python لحساب متتالية فيبوناتشي',
        'Explain the basic process of photosynthesis / اشرح العملية الأساسية للبناء الضوئي',
        'If it rains tomorrow, how should I go out? / إذا مطرت السماء غدًا، كيف أخرج من المنزل؟',
        'Compare the pros and cons of cats and dogs as pets / قارن بين إيجابيات وسلبيات القطط والكلاب كحيوانات أليفة',
        'Explain what machine learning is / اشرح ما هو تعلم الآلة',
        'Recommend some famous foods / اقترح بعض الأطعمة الشهيرة'
    ]
    
    conversation = []
    model, tokenizer, info = init_model(args)
    if info is not None:
        _sp = info['special']
        chat_stop, raw_stop = list(_sp['chat_stop']), list(_sp['raw_stop'])
    else:
        chat_stop = raw_stop = [tokenizer.eos_token_id]
    is_pretrain = 'pretrain' in args.weight
    if args.prompts:
        prompts = args.prompts
        input_mode = 0
    else:
        input_mode = int(input('[0] Auto test / اختبار تلقائي\n[1] Manual input / إدخال يدوي\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        if is_pretrain:
            text = format_pretrain_input(tokenizer, prompt)
        else:
            text = format_chat_input(tokenizer, conversation, open_thinking=bool(args.open_thinking))

        inputs = tokenizer(text, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='')
        st = time.time()
        prompt_len = len(inputs["input_ids"][0])
        # The end-of-text token is only half the answer: the corpus teaches it as the end
        # of a document, while the visible full stop ends the sentence the question asked.
        # رمز نهاية الوثيقة نصف الرد، والنقطة هي نهاية الجملة المطلوبة
        stopping = StoppingCriteriaList([StopAtSentenceEnd(tokenizer, prompt_len)]) if args.stop_at_sentence else None
        greedy = args.temperature <= 0
        stop_ids = raw_stop if is_pretrain else chat_stop
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=not greedy, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids,
            stopping_criteria=stopping,
            top_p=args.top_p, temperature=args.temperature if not greedy else 1.0, repetition_penalty=1
        )
        response = tokenizer.decode(cut_after_first_stop(generated_ids[0][prompt_len:], stop_ids), skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()