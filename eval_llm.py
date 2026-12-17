import os
import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_wameed import WameedConfig, WameedForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params
warnings.filterwarnings('ignore')

def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        model = WameedForCausalLM(WameedConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=bool(args.use_moe),
            # Sized by the tokenizer that trained the weights, so the embedding table
            # and the checkpoint always agree. / الحجم من المجزّئ الذي درّب الأوزان
            vocab_size=len(tokenizer),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = os.path.join(args.save_dir, f'{args.weight}_{args.hidden_size}{moe_suffix}.pth')
        # weights_only=True: our checkpoints are pure tensor dicts, so no object can be
        # deserialized from a weight file. / أوزاننا قواميس tensors فقط، لذا يُمنع فكّ الكائنات
        model.load_state_dict(torch.load(ckp, map_location=args.device, weights_only=True), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join(args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="Wameed-LLM model inference and chat / استدلال ومحادثة نموذج Wameed-LLM")
    parser.add_argument('--load_from', default='model', type=str, help="Model load path (model=native torch weights, other paths=transformers format) / مسار تحميل النموذج (model=أوزان torch الأصلية، المسارات الأخرى=صيغة transformers)")
    parser.add_argument('--save_dir', default='out', type=str, help="Model weights directory / مجلد أوزان النموذج")
    parser.add_argument('--weight', default='full_sft', type=str, help="Weight name prefix (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo) / بادئة اسم الوزن (pretrain، full_sft، rlhf، reason، ppo_actor، grpo، spo)")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA weight name (None to disable; options: lora_identity, lora_medical) / اسم وزن LoRA (None للتعطيل؛ الخيارات: lora_identity، lora_medical)")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank, must match training (default 16) / رتبة LoRA، يجب أن تطابق التدريب (الافتراضي 16)")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden layer dimension / بُعد الطبقة المخفية")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers / عدد الطبقات المخفية")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes) / استخدام بنية MoE (0=لا، 1=نعم)")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="Enable RoPE position extrapolation (4x, only fixes positional encoding) / تفعيل استقراء مواضع RoPE (4 أضعاف، يعالج ترميز المواضع فقط)")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="Maximum generation length (note: not the model's true long-context ability) / أقصى طول للتوليد (ملاحظة: ليست قدرة النموذج الحقيقية على النصوص الطويلة)")
    parser.add_argument('--temperature', default=0.85, type=float, help="Generation temperature, controls randomness (0-1, higher=more random) / حرارة التوليد، تتحكم في العشوائية (0-1، الأعلى أكثر عشوائية)")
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
    model, tokenizer = init_model(args)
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
        if 'pretrain' in args.weight:
            inputs = tokenizer.bos_token + prompt
        else:
            inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
        
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='')
        st = time.time()
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()