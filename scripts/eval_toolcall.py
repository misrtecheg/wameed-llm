import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import re
import json
import time
import random
import argparse
import warnings
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from openai import OpenAI
from model.model_wameed import WameedConfig, WameedForCausalLM
from trainer.trainer_utils import setup_seed, get_model_params, safe_math_eval
from trainer.runtime_resolution import (
    load_verified_native, format_chat_input, chat_stop_ids, cut_after_first_stop,
    prepare_generation_inputs, stage_for_task_mode)
warnings.filterwarnings('ignore')

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

TOOLS = [
    {"type": "function", "function": {"name": "calculate_math", "description": "Calculate the result of a math expression, supporting add/subtract/multiply/divide, exponentiation, square root, etc. / حساب نتيجة تعبير رياضي مع دعم الجمع والطرح والضرب والقسمة والأس والجذر التربيعي", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Math expression, e.g. 123+456, 2**10, sqrt(144) / تعبير رياضي مثل 123+456 و2**10 وsqrt(144)"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "get_current_time", "description": "Get the current date and time, with optional timezone support / الحصول على التاريخ والوقت الحاليين مع دعم اختيار المنطقة الزمنية", "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "Timezone name, e.g. Asia/Riyadh, America/New_York / اسم المنطقة الزمنية مثل Asia/Riyadh وAmerica/New_York", "default": "Asia/Riyadh"}}, "required": []}}},
    {"type": "function", "function": {"name": "random_number", "description": "Generate a random number within a given range / توليد رقم عشوائي ضمن نطاق محدد", "parameters": {"type": "object", "properties": {"min": {"type": "integer", "description": "Minimum value / القيمة الدنيا", "default": 0}, "max": {"type": "integer", "description": "Maximum value / القيمة القصوى", "default": 100}}, "required": []}}},
    {"type": "function", "function": {"name": "text_length", "description": "Count the characters and words of a text / حساب عدد الأحرف والكلمات في نص", "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "Text to count / النص المراد إحصاؤه"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "unit_converter", "description": "Convert units, supporting length, weight, temperature, etc. / تحويل الوحدات مع دعم الطول والوزن والحرارة وغيرها", "parameters": {"type": "object", "properties": {"value": {"type": "number", "description": "Value to convert / القيمة المراد تحويلها"}, "from_unit": {"type": "string", "description": "Source unit, e.g. km, miles, kg, pounds, celsius, fahrenheit / الوحدة المصدر مثل km وmiles وkg وpounds وcelsius وfahrenheit"}, "to_unit": {"type": "string", "description": "Target unit / الوحدة الهدف"}}, "required": ["value", "from_unit", "to_unit"]}}},
    {"type": "function", "function": {"name": "get_current_weather", "description": "Get the current weather of a city, including temperature, humidity and conditions / الحصول على طقس مدينة حاليًا بما في ذلك الحرارة والرطوبة والحالة", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name, e.g. Riyadh, Cairo, New York / اسم المدينة مثل الرياض والقاهرة وNew York"}, "unit": {"type": "string", "description": "Temperature unit, celsius or fahrenheit / وحدة الحرارة، celsius أو fahrenheit", "enum": ["celsius", "fahrenheit"], "default": "celsius"}}, "required": ["location"]}}},
    {"type": "function", "function": {"name": "get_exchange_rate", "description": "Query the live exchange rate between two currencies / الاستعلام عن سعر الصرف المباشر بين عملتين", "parameters": {"type": "object", "properties": {"from_currency": {"type": "string", "description": "Source currency code, e.g. USD, SAR, EUR / رمز العملة المصدر مثل USD وSAR وEUR"}, "to_currency": {"type": "string", "description": "Target currency code, e.g. USD, SAR, EUR / رمز العملة الهدف مثل USD وSAR وEUR"}}, "required": ["from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "translate_text", "description": "Translate text into the target language / ترجمة النص إلى اللغة الهدف", "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "Text to translate / النص المراد ترجمته"}, "target_language": {"type": "string", "description": "Target language, e.g. english, arabic, chinese, french / اللغة الهدف مثل english وarabic وchinese وfrench"}}, "required": ["text", "target_language"]}}},
]

MOCK_RESULTS = {
    "calculate_math": lambda args: {"result": str(safe_math_eval(args.get("expression", "0")))},
    "get_current_time": lambda args: {"datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "timezone": args.get("timezone", "Asia/Riyadh")},
    "random_number": lambda args: {"result": random.randint(int(args.get("min", 0)), int(args.get("max", 100)))},
    "text_length": lambda args: {"characters": len(args.get("text", "")), "words": len(args.get("text", "").split())},
    "unit_converter": lambda args: {"result": round(float(args.get("value", 0)) * 0.621371, 2), "from": f"{args.get('value', 0)} {args.get('from_unit', '')}", "to": args.get("to_unit", "")},
    "get_current_weather": lambda args: {"city": args.get("location"), "temperature": "22°C", "humidity": "65%", "condition": "Sunny / مشمس"},
    "get_exchange_rate": lambda args: {"from": args.get("from_currency", ""), "to": args.get("to_currency", ""), "rate": 3.75},
    "translate_text": lambda args: {"translated": "hello world"},
}

TOOL_MAP = {t["function"]["name"]: t for t in TOOLS}

def get_tools(names):
    return [TOOL_MAP[n] for n in names]

TEST_CASES = [
    {"prompt": "Calculate 256 times 37 for me / احسب لي 256 مضروبًا في 37", "tools": ["calculate_math", "get_current_time"]},
    {"prompt": "What time is it now? / كم الساعة الآن؟", "tools": ["get_current_time", "random_number"]},
    {"prompt": "Convert 100 km to miles for me / حوّل لي 100 كيلومتر إلى أميال", "tools": ["unit_converter", "calculate_math"]},
    {"prompt": "Generate a random number between 1 and 1000, then compute its square / ولّد رقمًا عشوائيًا بين 1 و1000 ثم احسب مربّعه", "tools": ["random_number", "calculate_math", "text_length"]},
    {"prompt": "What's the weather in Riyadh today? / كيف الطقس في الرياض اليوم؟", "tools": ["get_current_weather", "get_current_time"]},
    {"prompt": "Check the USD exchange rate / تحقق من سعر صرف الدولار الأمريكي", "tools": ["get_exchange_rate", "get_current_time"]},
    {"prompt": "Translate 'Hello world' into English / ترجم «مرحبًا بالعالم» إلى الإنجليزية", "tools": ["translate_text", "text_length"]},
    {"prompt": "What is the weather in Tokyo? Also convert 30 celsius to fahrenheit.", "tools": ["get_current_weather", "unit_converter", "get_current_time"]},
]


def init_model(args):
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        # Native path: resolve exactly one verified generation through the shared runtime module
        # (record-derived dims, weights_only CPU strict load before the device move); unverified
        # chat models are refused even with legacy opt-in.
        stage = stage_for_task_mode(getattr(args, 'task_mode', 'chat'), args.weight)
        use_moe = getattr(args, 'use_moe', None)
        model, tokenizer, _info = load_verified_native(
            args.save_dir, args.weight, device=args.device,
            tokenizer_path=args.load_from, hidden_size=getattr(args, 'hidden_size', None),
            use_moe=(None if use_moe is None else bool(use_moe)),
            expected_stage=stage,
            allow_legacy=bool(getattr(args, 'allow_legacy', 0)),
            expected_legacy_sha256=(getattr(args, 'expected_legacy_sha256', '') or None),
            num_hidden_layers=getattr(args, 'num_hidden_layers', None),
            num_attention_heads=getattr(args, 'num_attention_heads', None),
            num_key_value_heads=getattr(args, 'num_key_value_heads', None))
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.load_from)
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer


def parse_tool_calls(text):
    matches = re.findall(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL)
    calls = []
    for m in matches:
        try:
            calls.append(json.loads(m.strip()))
        except Exception:
            pass
    return calls


def parse_tool_call_from_text(content):
    pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
    matches = re.findall(pattern, content, re.DOTALL)
    if not matches:
        return None
    tool_calls = []
    for i, match in enumerate(matches):
        try:
            data = json.loads(match)
            tool_calls.append({
                "id": f"call_{i}",
                "function": {"name": data.get("name", ""), "arguments": json.dumps(data.get("arguments", {}), ensure_ascii=False)}
            })
        except Exception:
            pass
    return tool_calls if tool_calls else None


def execute_tool(call, arguments=None):
    name = call.get("name", "") if isinstance(call, dict) else call
    try:
        raw_args = call.get("arguments", {}) if isinstance(call, dict) else arguments
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception:
        args = {}
    fn = MOCK_RESULTS.get(name)
    if not fn:
        return {"error": f"Unknown tool: {name} / أداة غير معروفة: {name}"}
    try:
        return fn(args)
    except Exception as e:
        return {"error": f"Tool execution failed: {str(e)[:80]} / فشل تنفيذ الأداة: {str(e)[:80]}"}


def generate(model, tokenizer, messages, tools, args):
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    input_text = format_chat_input(tokenizer, messages, tools=tools, open_thinking=False)
    stop = chat_stop_ids(tokenizer)
    inputs = prepare_generation_inputs(tokenizer, input_text, args.max_new_tokens,
                                       model=model, device=args.device)
    st = time.time()
    print('🧠: ', end='')
    generated_ids = model.generate(
        inputs["input_ids"], attention_mask=inputs["attention_mask"],
        max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=stop,
        top_p=args.top_p, temperature=args.temperature
    )
    response = tokenizer.decode(cut_after_first_stop(generated_ids[0][len(inputs["input_ids"][0]):], stop), skip_special_tokens=True)
    gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
    print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s') if args.show_speed else print()
    return response


def chat_api(client, messages, tools, args, stream=True):
    response = client.chat.completions.create(
        model=args.api_model, messages=messages, tools=tools,
        stream=stream, temperature=args.temperature,
        max_tokens=8192, top_p=args.top_p
    )
    if not stream:
        choice = response.choices[0]
        content = choice.message.content or ""
        tool_calls = choice.message.tool_calls
        if not tool_calls:
            tool_calls = parse_tool_call_from_text(content)
        print(f'🧠: {content}')
        return content, tool_calls
    print('🧠: ', end='', flush=True)
    content, tool_calls = "", None
    for chunk in response:
        if not chunk.choices:  # Chunks that only contain usage stats and similar info / أجزاء تتضمن إحصاءات الاستخدام ونحوها فقط
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            print(delta.content, end="", flush=True)
            content += delta.content
        if delta.tool_calls:
            if tool_calls is None:
                tool_calls = []
            for tc_chunk in delta.tool_calls:
                idx = tc_chunk.index if tc_chunk.index is not None else len(tool_calls)
                while len(tool_calls) <= idx:
                    tool_calls.append({
                        "id": "",
                        "function": {"name": "", "arguments": ""}
                    })
                if tc_chunk.id:
                    tool_calls[idx]["id"] += tc_chunk.id
                if tc_chunk.function:
                    if tc_chunk.function.name:
                        tool_calls[idx]["function"]["name"] += tc_chunk.function.name
                    if tc_chunk.function.arguments:
                        tool_calls[idx]["function"]["arguments"] += tc_chunk.function.arguments
    print()
    if not tool_calls:
        tool_calls = parse_tool_call_from_text(content)
    return content, tool_calls


def run_case(prompt, tools, args, model=None, tokenizer=None, client=None):
    messages = [{"role": "user", "content": prompt}]
    while True:
        if args.backend == 'local':
            content = generate(model, tokenizer, messages, tools, args)
            tool_calls = parse_tool_calls(content)
        else:
            content, tool_calls = chat_api(client, messages, tools, args, stream=bool(args.stream))
        if not tool_calls:
            break
        tool_calls = [{
            "id": tc.id if hasattr(tc, 'id') else tc.get("id", ""),
            "name": tc.function.name if hasattr(tc, 'function') else tc["function"]["name"],
            "arguments": tc.function.arguments if hasattr(tc, 'function') else tc["function"]["arguments"]
        } for tc in tool_calls] if args.backend == 'api' else tool_calls
        messages.append({"role": "assistant", "content": content} if args.backend == 'local' else {"role": "assistant", "content": content, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tool_calls]})
        for tc in tool_calls:
            name = tc["name"]
            arguments = tc["arguments"]
            print(f'📞 [Tool Calling]: {name} | args={arguments}')
            result = execute_tool(tc if args.backend == 'local' else name, arguments)
            print(f'✅ [Tool Called]: {json.dumps(result, ensure_ascii=False)}')
            messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)} if args.backend == 'local' else {"role": "tool", "content": json.dumps(result, ensure_ascii=False), "tool_call_id": tc["id"]})


def build_parser():
    parser = argparse.ArgumentParser(description="Wameed-LLM ToolCall evaluation / تقييم استدعاء الأدوات في Wameed-LLM")
    parser.add_argument('--backend', default='local', choices=['local', 'api'], type=str, help="Inference backend (local=local model, api=OpenAI-compatible endpoint) / خلفية الاستدلال (local=نموذج محلي، api=واجهة متوافقة مع OpenAI)")
    parser.add_argument('--load_from', default=os.path.join(_REPO_ROOT, 'model'), type=str, help="Model load path (model=native torch weights, other paths=transformers format) / مسار تحميل النموذج (model=أوزان torch الأصلية، المسارات الأخرى=صيغة transformers)")
    parser.add_argument('--save_dir', default=os.path.join(_REPO_ROOT, 'out'), type=str, help="Model weights directory / مجلد أوزان النموذج")
    parser.add_argument('--weight', default='full_sft', type=str, help="Weight name prefix (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo) / بادئة اسم الوزن (pretrain، full_sft، rlhf، reason، ppo_actor، grpo، spo)")
    parser.add_argument('--hidden_size', default=None, type=int, help="Hidden layer dimension (omit to discover the single certified generation) / بُعد الطبقة المخفية (اتركه لاكتشاف الجيل الموثق الوحيد)")
    parser.add_argument('--num_hidden_layers', default=None, type=int, help="Number of hidden layers (omit to use the certified record) / عدد الطبقات المخفية (اتركه لاستخدام السجل الموثق)")
    parser.add_argument('--num_attention_heads', default=None, type=int, help="Number of attention heads (optional check against record) / عدد رؤوس الانتباه (فحص اختياري مقابل السجل)")
    parser.add_argument('--num_key_value_heads', default=None, type=int, help="Number of key/value heads (optional check against record) / عدد رؤوس المفتاح/القيمة (فحص اختياري)")
    parser.add_argument('--use_moe', default=None, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes; omit to discover) / استخدام بنية MoE (0=لا، 1=نعم؛ اتركه للاكتشاف)")
    parser.add_argument('--task_mode', '--task-mode', dest='task_mode', default='chat', choices=['chat'], type=str, help="Explicit task mode (tool calling is chat-only and requires a certified full_sft record) / وضع المهمة الصريح (استدعاء الأدوات للمحادثة فقط ويتطلب سجل full_sft موثقًا)")
    parser.add_argument('--allow_legacy', '--allow-legacy', dest='allow_legacy', nargs='?', const=1, default=0, type=int, choices=[0, 1], help="Explicit opt-in for historical RAW weights (unverified chat is still refused) / موافقة صريحة للأوزان الخام التاريخية (المحادثة غير الموثقة تبقى مرفوضة)")
    parser.add_argument('--expected_legacy_sha256', '--legacy_sha256', '--expected-legacy-sha256', '--legacy-sha256', dest='expected_legacy_sha256', default='', type=str, help="Independently supplied sha256 digest of a historical RAW weight / بصمة sha256 مستقلة لوزن خام تاريخي")
    parser.add_argument('--max_new_tokens', default=512, type=int, help="Maximum generation length / أقصى طول للتوليد")
    parser.add_argument('--temperature', default=0.9, type=float, help="Generation temperature, controls randomness (0-1, higher=more random) / حرارة التوليد، تتحكم في العشوائية (0-1، الأعلى أكثر عشوائية)")
    parser.add_argument('--top_p', default=0.9, type=float, help="nucleus sampling threshold (0-1) / عتبة أخذ العينات nucleus (0-1)")
    parser.add_argument('--show_speed', default=0, type=int, help="Show decode speed (tokens/s) / عرض سرعة فك الترميز (رمز/ثانية)")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Run device / جهاز التشغيل")
    parser.add_argument('--api_base_url', default="http://127.0.0.1:8998/v1", type=str, help="base_url of the OpenAI-compatible endpoint / عنوان base_url للواجهة المتوافقة مع OpenAI")
    parser.add_argument('--api_key', default='sk-123', type=str, help="api_key of the OpenAI-compatible endpoint / مفتاح api_key للواجهة المتوافقة مع OpenAI")
    parser.add_argument('--api_model', default='wameed', type=str, help="Model name used in API requests / اسم النموذج المستخدم في طلبات API")
    parser.add_argument('--stream', default=1, type=int, help="Stream output in API mode (0=no, 1=yes) / البث في وضع API (0=لا، 1=نعم)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    model = tokenizer = client = None
    if args.backend == 'local': model, tokenizer = init_model(args)
    else: client = OpenAI(api_key=args.api_key, base_url=args.api_base_url)

    input_mode = int(input('[0] Auto test / اختبار تلقائي\n[1] Manual input / إدخال يدوي\n'))

    cases = [{"prompt": case["prompt"], "tools": get_tools(case["tools"]), "tool_names": case["tools"]} for case in TEST_CASES] if input_mode == 0 else iter(lambda: {"prompt": input('💬: '), "tools": TOOLS, "tool_names": [t["function"]["name"] for t in TOOLS]}, {"prompt": "", "tools": TOOLS, "tool_names": []})
    for case in cases:
        if not case["prompt"]: break
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0:
            print(f'📦 Available tools / الأدوات المتاحة: {case["tool_names"]}\n')
            print(f'💬: {case["prompt"]}')
        run_case(case["prompt"], case["tools"], args, model=model, tokenizer=tokenizer, client=client)
        print('\n' + '-' * 50 + '\n')


if __name__ == "__main__":
    main()
