import argparse
import json
import re
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import torch
import warnings
import uvicorn

from threading import Thread
from queue import Queue
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_wameed import WameedConfig, WameedForCausalLM
from model.model_lora import apply_lora, load_lora
from trainer.runtime_resolution import (
    load_verified_native, prepare_generation_inputs, stage_for_task_mode,
    format_chat_input, cut_after_first_stop)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

warnings.filterwarnings('ignore')

app = FastAPI()
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Chat stops on either real end token (resolved from the loaded tokenizer in init_model); empty
# keeps the legacy single-eos behaviour for the transformers path.
CHAT_STOP = []


def init_model(args):
    global CHAT_STOP
    dev = getattr(args, 'device', None) or device
    model_, tokenizer_ = None, None
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        # Native path: resolve exactly one verified generation, derive dims from its record,
        # strict weights_only CPU load before the device move; unrecorded chat is refused.
        stage = stage_for_task_mode(getattr(args, 'task_mode', 'chat'), args.weight)
        use_moe = getattr(args, 'use_moe', None)
        model_, tokenizer_, info = load_verified_native(
            args.save_dir, args.weight, device=dev,
            tokenizer_path=args.load_from, hidden_size=getattr(args, 'hidden_size', None),
            use_moe=(None if use_moe is None else bool(use_moe)),
            expected_stage=stage,
            allow_legacy=bool(getattr(args, 'allow_legacy', 0)),
            expected_legacy_sha256=(getattr(args, 'expected_legacy_sha256', '') or None),
            inference_rope_scaling=getattr(args, 'inference_rope_scaling', False),
            num_hidden_layers=getattr(args, 'num_hidden_layers', None),
            num_attention_heads=getattr(args, 'num_attention_heads', None),
            num_key_value_heads=getattr(args, 'num_key_value_heads', None))
        CHAT_STOP = list(info['special']['chat_stop'])
        if getattr(args, 'lora_weight', 'None') != 'None':
            hidden = model_.config.hidden_size
            moe_suffix = '_moe' if bool(getattr(model_.config, 'use_moe', False)) else ''
            apply_lora(model_, rank=getattr(args, 'lora_rank', 16))
            load_lora(model_, os.path.join(args.save_dir, f'{args.lora_weight}_{hidden}{moe_suffix}.pth'))
    else:
        CHAT_STOP = []
        tokenizer_ = AutoTokenizer.from_pretrained(args.load_from)
        model_ = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    print(f'Wameed-LLM model parameters: {sum(p.numel() for p in model_.parameters()) / 1e6:.2f} M(illion) / عدد معاملات نموذج Wameed-LLM: {sum(p.numel() for p in model_.parameters()) / 1e6:.2f} مليون')
    if torch.device(dev).type == 'cuda': model_ = model_.half()
    return model_.eval().to(dev), tokenizer_


class ChatRequest(BaseModel):
    model: str
    messages: list
    temperature: float = Field(default=0.7, ge=0.0, allow_inf_nan=False)
    top_p: float = 0.92
    max_tokens: int = 8192
    stream: bool = True
    tools: list = Field(default_factory=list)
    open_thinking: bool = False
    chat_template_kwargs: dict = None
    
    def get_open_thinking(self) -> bool:
        """Support multiple ways of enabling thinking / دعم طرق متعددة لتفعيل وضع التفكير"""
        if self.open_thinking:
            return True
        if self.chat_template_kwargs:
            return self.chat_template_kwargs.get('open_thinking', False) or \
                   self.chat_template_kwargs.get('enable_thinking', False)
        return False


class CustomStreamer(TextStreamer):
    def __init__(self, tokenizer, queue):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.queue = queue
        self.tokenizer = tokenizer

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self.queue.put(text)
        if stream_end:
            self.queue.put(None)


def parse_response(text):
    reasoning_content = None
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if think_match:
        reasoning_content = think_match.group(1).strip()
        text = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL)
    elif '</think>' in text:
        parts = text.split('</think>', 1)
        reasoning_content = parts[0].strip()
        text = parts[1].strip() if len(parts) > 1 else ''
    tool_calls = []
    for i, m in enumerate(re.findall(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL)):
        try:
            call = json.loads(m.strip())
            tool_calls.append({"id": f"call_{int(time.time())}_{i}", "type": "function", "function": {"name": call.get("name", ""), "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False)}})
        except Exception:
            pass
    if tool_calls:
        text = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.DOTALL)
    return text.strip(), reasoning_content, tool_calls or None


def generate_stream_response(messages, temperature, top_p, max_tokens, tools=None, open_thinking=False):
    try:
        new_prompt = format_chat_input(tokenizer, messages, tools=tools or None,
                                       open_thinking=open_thinking)
        inputs = prepare_generation_inputs(tokenizer, new_prompt, max_tokens,
                                           model=model, device=device)

        queue = Queue()
        streamer = CustomStreamer(tokenizer, queue)

        def _generate():
            try:
                model.generate(
                    inputs.input_ids,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature,
                    top_p=top_p,
                    attention_mask=inputs.attention_mask,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=(CHAT_STOP or tokenizer.eos_token_id),
                    streamer=streamer
                )
            except Exception as e:
                queue.put({"error": str(e)})
                queue.put(None)

        Thread(target=_generate).start()

        pending = ""
        in_tool_call = False
        tool_count = 0
        thinking_ended = not bool(open_thinking)
        strip_newlines = False

        while True:
            text = queue.get()
            if text is None:
                break
            if isinstance(text, dict):
                yield json.dumps(text, ensure_ascii=False)
                continue
            pending += text

            while pending:
                if strip_newlines:
                    pending = pending.lstrip('\n')
                    if not pending:
                        break
                    strip_newlines = False
                if in_tool_call:
                    end = pending.find('</tool_call>')
                    if end < 0:
                        break
                    end += len('</tool_call>')
                    block, pending = pending[:end], pending[end:]
                    _, _, tool_calls = parse_response(block)
                    if tool_calls:
                        call = tool_calls[0]
                        call['index'] = tool_count
                        call['id'] = f"call_{int(time.time())}_{tool_count}"
                        tool_count += 1
                        yield json.dumps({"choices": [{"delta": {"tool_calls": [call]}}]}, ensure_ascii=False)
                    else:
                        yield json.dumps({"choices": [{"delta": {"content": block}}]}, ensure_ascii=False)
                    in_tool_call = False
                    continue

                marker = '<tool_call>' if thinking_ended else '</think>'
                field = 'content' if thinking_ended else 'reasoning_content'
                pos = pending.find(marker)
                if pos < 0:
                    keep = next((n for n in range(len(marker) - 1, 0, -1)
                                 if pending.endswith(marker[:n])), 0)
                    end = len(pending) - keep
                    if end:
                        yield json.dumps({"choices": [{"delta": {field: pending[:end]}}]}, ensure_ascii=False)
                        pending = pending[end:]
                    break
                if pos:
                    yield json.dumps({"choices": [{"delta": {field: pending[:pos]}}]}, ensure_ascii=False)
                pending = pending[pos:]
                if thinking_ended:
                    in_tool_call = True
                else:
                    pending = pending[len(marker):]
                    thinking_ended = True
                    strip_newlines = True

        if pending:
            field = 'content' if thinking_ended else 'reasoning_content'
            yield json.dumps({"choices": [{"delta": {field: pending}}]}, ensure_ascii=False)
        yield json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool_count else "stop"}]}, ensure_ascii=False)

    except Exception as e:
        yield json.dumps({"error": str(e)})


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    try:
        if request.stream:
            return StreamingResponse(
                (f"data: {chunk}\n\n" for chunk in generate_stream_response(
                    messages=request.messages,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    max_tokens=request.max_tokens,
                    tools=request.tools,
                    open_thinking=request.get_open_thinking()
                )),
                media_type="text/event-stream"
            )
        else:
            new_prompt = format_chat_input(
                tokenizer, request.messages, tools=request.tools or None,
                open_thinking=request.get_open_thinking())
            inputs = prepare_generation_inputs(tokenizer, new_prompt, request.max_tokens,
                                               model=model, device=device)
            stop_ids = CHAT_STOP or tokenizer.eos_token_id
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs["input_ids"],
                    max_new_tokens=request.max_tokens,
                    do_sample=request.temperature > 0,
                    attention_mask=inputs["attention_mask"],
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=stop_ids,
                    top_p=request.top_p,
                    temperature=request.temperature
                )
                answer = tokenizer.decode(cut_after_first_stop(
                    generated_ids[0][inputs["input_ids"].shape[1]:], stop_ids),
                    skip_special_tokens=True)
            content, reasoning_content, tool_calls = parse_response(answer)
            message = {"role": "assistant", "content": content}
            if reasoning_content:
                message["reasoning_content"] = reasoning_content
            if tool_calls:
                message["tool_calls"] = tool_calls
            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "wameed",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if tool_calls else "stop"
                    }
                ]
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def build_parser():
    parser = argparse.ArgumentParser(description="Server for Wameed-LLM")
    parser.add_argument('--load_from', default=os.path.join(_REPO_ROOT, 'model'), type=str, help="Model load path (model=native torch weights, other paths=transformers format) / مسار تحميل النموذج (model=أوزان torch الأصلية، المسارات الأخرى=صيغة transformers)")
    parser.add_argument('--save_dir', default=os.path.join(_REPO_ROOT, 'out'), type=str, help="Model weights directory / مجلد أوزان النموذج")
    parser.add_argument('--weight', default='full_sft', type=str, help="Weight name prefix (pretrain, full_sft, dpo, reason, ppo_actor, grpo, spo) / بادئة اسم الوزن (pretrain، full_sft، dpo، reason، ppo_actor، grpo، spo)")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA weight name (None to disable; options: lora_identity, lora_medical) / اسم وزن LoRA (None للتعطيل؛ الخيارات: lora_identity، lora_medical)")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank, must match training (default 16) / رتبة LoRA، يجب أن تطابق التدريب (الافتراضي 16)")
    parser.add_argument('--hidden_size', default=None, type=int, help="Hidden layer dimension (omit to discover the single certified generation) / بُعد الطبقة المخفية (اتركه لاكتشاف الجيل الموثق الوحيد)")
    parser.add_argument('--num_hidden_layers', default=None, type=int, help="Number of hidden layers (omit to use the certified record) / عدد الطبقات المخفية (اتركه لاستخدام السجل الموثق)")
    parser.add_argument('--num_attention_heads', default=None, type=int, help="Number of attention heads (optional check against record) / عدد رؤوس الانتباه (فحص اختياري مقابل السجل)")
    parser.add_argument('--num_key_value_heads', default=None, type=int, help="Number of key/value heads (optional check against record) / عدد رؤوس المفتاح/القيمة (فحص اختياري)")
    parser.add_argument('--max_seq_len', default=8192, type=int, help="Maximum sequence length / أقصى طول للتسلسل")
    parser.add_argument('--use_moe', default=None, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes; omit to discover) / استخدام بنية MoE (0=لا، 1=نعم؛ اتركه للاكتشاف)")
    parser.add_argument('--task_mode', '--task-mode', dest='task_mode', default='chat', choices=['chat'], type=str, help="Explicit task mode (the server is chat-only and requires a certified full_sft record) / وضع المهمة الصريح (الخادم للمحادثة فقط ويتطلب سجل full_sft موثقًا)")
    parser.add_argument('--allow_legacy', '--allow-legacy', dest='allow_legacy', nargs='?', const=1, default=0, type=int, choices=[0, 1], help="Explicit opt-in for historical RAW weights (unverified chat is still refused) / موافقة صريحة للأوزان الخام التاريخية (المحادثة غير الموثقة تبقى مرفوضة)")
    parser.add_argument('--expected_legacy_sha256', '--legacy_sha256', '--expected-legacy-sha256', '--legacy-sha256', dest='expected_legacy_sha256', default='', type=str, help="Independently supplied sha256 digest of a historical RAW weight / بصمة sha256 مستقلة لوزن خام تاريخي")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="Enable RoPE position extrapolation (4x, only fixes positional encoding) / تفعيل استقراء مواضع RoPE (4 أضعاف، يعالج ترميز المواضع فقط)")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Run device / جهاز التشغيل")
    return parser


def main(argv=None):
    global device, model, tokenizer
    args = build_parser().parse_args(argv)
    device = args.device
    model, tokenizer = init_model(args)
    uvicorn.run(app, host="0.0.0.0", port=8998)


if __name__ == "__main__":
    main()
