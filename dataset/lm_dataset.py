from torch.utils.data import Dataset
import torch
import json
import os
import random
from datasets import load_dataset, Features, Sequence, Value
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def assert_training_split(jsonl_path):
    """Keep held-out understanding questions out of training, including renamed copies."""
    held_path = os.path.join(os.path.dirname(__file__), 'eval_understanding.jsonl')
    if os.path.basename(os.fspath(jsonl_path)).casefold().startswith('eval_understanding'):
        raise ValueError('eval_understanding is testing only, never training data')
    if not os.path.isfile(held_path):
        return
    with open(held_path, encoding='utf-8') as f:
        held_questions = {json.loads(line)['instruction'] for line in f if line.strip()}
    with open(jsonl_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            questions = [row.get('instruction')]
            questions += [turn.get('content') for turn in row.get('conversations', [])
                          if turn.get('role') == 'user']
            if any(q in held_questions for q in questions):
                raise ValueError('Training data contains a held-out understanding question')


def pre_processing_chat(conversations, add_system_ratio=0.2):
    # Tool use data is kept intact without processing / بيانات استخدام الأدوات تُحفظ كاملة دون معالجة
    if any(conv.get('tools') for conv in conversations): return conversations

    SYSTEM_PROMPTS = [
        "أنت نموذج ذكاء اصطناعي غني بالمعلومات، تبذل قصارى جهدك لتقديم معلومات دقيقة.",
        "أنت wameed، نموذج لغوي صغير لكنه مفيد.",
        "أنت مساعد ذكاء اصطناعي محترف، قدّم إجابات قيّمة.",
        "أنت wameed، ساعد المستخدم على حل المشكلات بأفضل طريقة ممكنة.",
        "أنت ذكاء اصطناعي موثوق، أعطِ إجابات دقيقة.",
        "You are a helpful AI assistant.",
        "You are wameed, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are wameed, a small but useful language model."
    ]
    # Probabilistically add a system message / إضافة رسالة system باحتمالية
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

EMPTY_REASONING_WRAPPER = '<think>\n\n</think>\n\n'
_ASSISTANT_HEADER = '<|im_start|>assistant\n'
_MASK_BASE = 'WAMEED_EMPTY_REASONING_SENTINEL_9f3a7c'


def _choose_sentinel(*roots):
    mask = _MASK_BASE

    def _has(obj):
        if isinstance(obj, str):
            return mask in obj
        if isinstance(obj, dict):
            return any(_has(k) or _has(v) for k, v in obj.items())
        if isinstance(obj, (list, tuple)):
            return any(_has(v) for v in obj)
        return False

    while any(_has(root) for root in roots):
        mask += '_x'
    return mask


def _mask_wrapper_strings(obj, mask):
    if isinstance(obj, str):
        return obj.replace(EMPTY_REASONING_WRAPPER, mask)
    if isinstance(obj, list):
        return [_mask_wrapper_strings(v, mask) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_mask_wrapper_strings(v, mask) for v in obj)
    if isinstance(obj, dict):
        return {k: _mask_wrapper_strings(v, mask) for k, v in obj.items()}
    return obj


def _mask_literal_wrappers(messages, tools, mask):
    # Preserve literal wrapper text inside user/system/tool content; only template-emitted
    # assistant wrappers may be removed. Assistant content stays intact for the template's
    # own </think> split unless reasoning_content is explicitly a string.
    masked_messages = []
    for message in messages:
        if not isinstance(message, dict):
            masked_messages.append(message)
            continue
        role = message.get('role')
        reasoning_is_str = isinstance(message.get('reasoning_content'), str)
        new_message = {}
        for key, value in message.items():
            if key == 'role':
                new_message[key] = value
            elif key == 'content' and role == 'assistant' and not reasoning_is_str:
                new_message[key] = value
            else:
                new_message[key] = _mask_wrapper_strings(value, mask)
        masked_messages.append(new_message)
    masked_tools = _mask_wrapper_strings(tools, mask) if tools is not None else None
    return masked_messages, masked_tools


def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    # Remove only the empty reasoning wrapper the template emits directly after a
    # message-boundary assistant header; literal wrapper text inside user content is never
    # touched. إزالة وسوم التفكير الفارغة التي ينتجها القالب بعد رأس المساعد فقط دون لمس نص المستخدم
    marker = _ASSISTANT_HEADER + EMPTY_REASONING_WRAPPER
    if marker in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            boundary = '<|im_end|>\n' + marker
            while boundary in prompt_content:
                prompt_content = prompt_content.replace(
                    boundary, '<|im_end|>\n' + _ASSISTANT_HEADER)
            if prompt_content.startswith(marker):
                prompt_content = _ASSISTANT_HEADER + prompt_content[len(marker):]
    return prompt_content


def _render_chat_prompt(tokenizer, messages, tools=None, add_generation_prompt=False,
                        remove_empty_think=None, empty_think_ratio=0.2):
    mask = _choose_sentinel(messages, tools)
    masked_messages, masked_tools = _mask_literal_wrappers(messages, tools, mask)
    rendered = tokenizer.apply_chat_template(
        masked_messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        tools=masked_tools)
    rendered = post_processing_chat(rendered, empty_think_ratio=empty_think_ratio,
                                    remove_empty_think=remove_empty_think)
    return rendered.replace(mask, EMPTY_REASONING_WRAPPER)

class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        assert_training_split(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        # The Arabic corpus already carries its end-of-text token in the text, so a second
        # one is not appended: a double stop would teach the model to wait for another token
        # after the document is finished. Sequences without it still get exactly one.
        # المتن العربي ينتهي برمز نهايته ضمن النص، فلا يُضاف رمز ثانٍ كي لا يتعلّم وقفًا مزدوجًا
        if not tokens or tokens[-1] != self.tokenizer.eos_token_id:
            tokens = tokens + [self.tokenizer.eos_token_id]
        tokens = [self.tokenizer.bos_token_id] + tokens
        # Padding shares the id of the stop token in this tokenizer (pad = eos = unk), so the
        # mask cannot be derived from the id: doing so would also erase the stop token from
        # the labels and the model would never learn to end. Only the real length is kept.
        # الحشو يشارك رمز النهاية رمزَها في هذا المجزّئ، فلا تُستنتج الأقنعة من المعرف
        # وإلا اختفى رمز الوقف من التسميات ولا يتعلم النموذج كيف ينهي كلامه
        labels = [-100] * self.max_length
        labels[:len(tokens)] = tokens
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        assert_training_split(jsonl_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruction_format = self.is_instruction_format(jsonl_path)
        if self.instruction_format:
            # dataset/sft_real_arabic.jsonl stores one question and one answer per line. The
            # chat template needs role/content turns, so each pair becomes a two-turn dialogue
            # here and every other trainer keeps the conversations schema untouched.
            # ملف التدريب الموجه الحقيقي فيه سؤال وجواب في كل سطر، تُحوَّل إلى أدوار للمحادثة
            self.samples = []
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    self.samples.append({'conversations': [
                        {'role': 'user', 'content': row['instruction']},
                        {'role': 'assistant', 'content': row['response']}]})
        else:
            features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
            self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.chat_end_token = '<|im_end|>' if self.instruction_format else tokenizer.eos_token
        self.eos_id = tokenizer(f'{self.chat_end_token}\n', add_special_tokens=False).input_ids

    @staticmethod
    def is_instruction_format(jsonl_path):
        """True when the first record carries instruction/response instead of conversations."""
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        return 'instruction' in row and 'conversations' not in row
        except (OSError, ValueError):
            return False
        return False

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations, remove_empty_think=None):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return _render_chat_prompt(self.tokenizer, messages, tools=tools,
                                   add_generation_prompt=False,
                                   remove_empty_think=remove_empty_think)

    def generate_labels(self, input_ids):
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        sample = self.samples[index]
        conversations = (sample['conversations'] if self.instruction_format
                         else pre_processing_chat(sample['conversations']))
        prompt = self.create_chat_prompt(
            conversations,
            remove_empty_think=True if self.instruction_format else None)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        # # === Debug print / طباعة التصحيح ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = load_dataset('json', data_files=file_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chosen = sample['chosen']  # A list containing several {role, content} items / قائمة تحتوي على عدة عناصر {role, content}
        rejected = sample['rejected']  # Same as above / مثل ما قبله
        remove_empty_think = random.random() > 0.2
        chosen_prompt = _render_chat_prompt(
            self.tokenizer, chosen, remove_empty_think=remove_empty_think)
        rejected_prompt = _render_chat_prompt(
            self.tokenizer, rejected, remove_empty_think=remove_empty_think)
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, thinking_ratio=0.5):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # Enable thinking probabilistically / تفعيل التفكير باحتمالية
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True
        )
    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

class AgentRLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    def parse_conversations(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index):
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


if __name__ == "__main__":
    pass
