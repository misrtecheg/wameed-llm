"""Tokenizer training utility / أداة تدريب المجزّئ.

Note: It is not recommended to re-train the tokenizer. Wameed-LLM already includes one.
This module is for learning and reference only. Training models with different tokenizers
will lead to inconsistent outputs and reduce model reusability in the community.
ملاحظة: لا يُنصح بإعادة تدريب المجزّئ ("القاموس")، فـWameed يتضمن واحدًا بالفعل؛ هذا
الوحدة للتعلم والمرجع فقط. تدريب نماذج بمعاجم مختلفة يؤدي إلى مخرجات غير موحدة ويقلل
إمكانية إعادة استخدام النماذج في المجتمع.
"""
import argparse
import json
import os

from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

# The BPE runs on the real Arabic corpus. The synthetic sentence file
# (dataset/wameed_tokenizer.txt) is left out on purpose: the tokenizer is meant to see the
# same distribution the model is trained on, and that distribution is now real articles.
# It can be added back with --data_path if the seed sentences are wanted again.
# يُدرَّب المجزّئ على المتن العربي الحقيقي وحده ليطابق توزيع التدريب؛ يمكن إضافة ملف الجمل
# الاصطناعية بوساطة --data_path عند الحاجة.
DATA_PATH = ['../dataset/pretrain_real_arabic.jsonl']
TOKENIZER_DIR = '../out/tokenizer_final'
VOCAB_SIZE = 8192
SPECIAL_TOKENS_NUM = 36
MIN_FREQUENCY = 1  # a pair must occur this often to become a merge / يجب تكرر الزوج هذا العدد ليصبح دمجًا
# 1 is required for the Arabic corpus: at min_frequency=2 BPE ran out of frequent
# pairs at ~7.6k tokens and never reached the 8192 target. / القيمة 1 لازمة للمتن العربي
# لأن 2 أوقفت التدريب عند نحو 7600 رمز دون بلوغ 8192.
# The end-of-document token: PretrainDataset puts it at the end of every sample, so it
# has to be the id the model is told to stop on. / رمز نهاية العيّنة، وهو ما يُطلب من النموذج التوقف عنده
EOS_TOKEN = "<|endoftext|>"
MAX_LINES = 0  # 0 means read all; a positive value takes only the first N lines (quick trial run) / القيمة 0 تعني قراءة كل الأسطر؛ القيمة الموجبة تقرأ أول N سطر فقط (تجربة سريعة)


def get_texts(data_path, max_lines=MAX_LINES):
    """Yield texts line by line for BPE training, supporting both main data formats.

    يُنتج النصوص سطرًا بسطر لتدريب BPE مع دعم صيغتَي البيانات الرئيسيتين.

    data_path may be a single file or a list of files: a small Arabic sentence
    file alone does not contain enough word pairs to fill a large vocabulary, so
    the pretraining corpus is usually trained on together with it.
    قد يكون المسار ملفًا واحدًا أو قائمة ملفات؛ فملف الجمل وحده لا يكفي لملء
    قاموس كبير، لذا يُدرَّب مع متن التدريب المسبق.

    pretrain_t2t(_mini).jsonl uses {"text": ...},
    sft_t2t(_mini).jsonl uses {"conversations": [{"role":..., "content":...}, ...]}.
    A plain text file (one sentence per line, e.g. the Arabic seed corpus) is accepted too:
    lines that are not JSON are yielded as-is.
    Previously only conversations was parsed, so pointing DATA_PATH at pretraining corpus
    yielded no text at all: BPE trained solely on initial_alphabet, producing a vocabulary
    without any merges and never raising an error.
    """
    paths = data_path if isinstance(data_path, (list, tuple)) else [data_path]
    used = 0
    for path in paths:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if max_lines and used >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    text = line  # plain text corpus: one sentence per line / ملف نصي: جملة في كل سطر
                else:
                    if 'text' in data:
                        text = str(data['text'])
                    else:
                        contents = [item.get('content') for item in data.get('conversations', []) if item.get('content')]
                        text = "\n".join(contents) if contents else ''
                if text.strip():
                    used += 1
                    yield text
    if used == 0:
        raise ValueError(
            f'No usable text in {paths}: each line should be {{"text": ...}} or '
            f'{{"conversations": [{{"role":..., "content":...}}, ...]}}. '
            f'Continuing training would only produce an empty vocabulary. '
            f'لا يوجد نص قابل للاستخدام في {paths}: يجب أن يكون كل سطر بصيغة {{"text": ...}} أو '
            f'{{"conversations": [...]}}، والمتابعة ستنتج قاموسًا فارغًا.'
        )


def train_tokenizer(data_path, tokenizer_dir, vocab_size, special_tokens_num=SPECIAL_TOKENS_NUM, min_frequency=MIN_FREQUENCY):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    special_tokens_list = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
    ]

    additional_tokens_list = [
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>"
    ]
    num_buffer = special_tokens_num - len(special_tokens_list + additional_tokens_list)
    buffer_tokens = [f"<|buffer{i}|>" for i in range(1, num_buffer + 1)] # Reserve a number of token slots / حجز عددٍ من مواضع الرموز
    all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=all_special_tokens
    )
    texts = get_texts(data_path)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens_list)

    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
    tokenizer.model.save(tokenizer_dir)
    tokenizer_json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    with open(tokenizer_json_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    for token_info in tokenizer_data.get('added_tokens', []):
        if token_info['content'] not in special_tokens_list:
            token_info['special'] = False
    with open(tokenizer_json_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)

    added_tokens_decoder = {}
    for i, token in enumerate(all_special_tokens):
        idx = tokenizer.token_to_id(token)
        added_tokens_decoder[str(idx)] = {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True if token in special_tokens_list else False
        }

    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in special_tokens_list if t not in ["<|endoftext|>"]],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        # im_end closes a chat turn, while endoftext is the document stop: every
        # pretraining sample ends with it, so generation is asked to stop on it too.
        # وسام im_end ينهي دور المحادثة، أما وسام endoftext فينهي الوثيقة كلها
        "eos_token": EOS_TOKEN,
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
        "tokenizer_class": "PreTrainedTokenizerFast"
    }

    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print("Tokenizer training completed. / اكتمال تدريب المجزّئ.")


def eval_tokenizer(tokenizer_dir):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    messages = [
        {"role": "system", "content": "You are an excellent chatbot that always responds correctly! / أنت روبوت محادثة ممتاز ترد دائمًا بإجابات صحيحة!"},
        {"role": "user", "content": 'Where are you from? / من أين أنت؟'},
        {"role": "assistant", "content": 'I am from the moon / أنا من القمر'},
        {"role": "user", "content": 'Where are you really from? / من أين أنت حقًا؟'},
        {"role": "assistant", "content": 'I am from the earth / أنا من الأرض'}
    ]
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    print('-'*100)
    print(new_prompt)
    print('-'*100)
    print('Tokenizer vocab size: / حجم مفردات المجزّئ: ', len(tokenizer))
    model_inputs = tokenizer(new_prompt)
    print('Encoder length: / طول المُشَفِّر: ', len(model_inputs['input_ids']))
    response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
    print('Decoder consistency: / اتساق فك الترميز: ', response == new_prompt, "\n")
    print('-'*100)
    print('Compression ratio test (Chars/Tokens): / اختبار نسبة الضغط (أحرف/رموز):')
    test_texts = [
        # Arabic samples (about 200 chars) / عينات عربية (نحو 200 حرف)
        "Artificial intelligence is a branch of computer science that aims to understand the essence of intelligence and to build machines able to react in ways similar to human intelligence; its research includes robotics, speech recognition, image recognition, natural language processing and expert systems. Since its emergence, AI theories and technologies have matured steadily and its applications keep expanding; the tech products AI will bring in the future can be seen as a vessel of human wisdom. AI can simulate consciousness and the information processes of thought, and while it is not human intelligence it may reason like humans and perhaps surpass it. / الذكاء الاصطناعي فرع من علوم الحاسوب يسعى إلى فهم جوهر الذكاء وبناء آلات قادرة على الاستجابة بأسلوب يشبه الذكاء البشري؛ ويشمل بحوثه الروبوتات والتعرف على الكلام والصورة ومعالجة اللغة الطبيعية وأنظمة الخبراء. ومنذ ظهوره، نضجت نظريات هذا المجال وتقنياته باستمرار واتسعت تطبيقاته؛ ويمكن تصور أن المنتجات التقنية التي سيأتي بها الذكاء الاصطناعي مستقبلًا ستصبح وعاءً لحكمة البشر. يستطيع الذكاء الاصطناعي محاكاة الوعي وعمليات التفكير، وهو ليس الذكاء البشري لكنه قد يفكر كما يفعل البشر بل وقد يتفوق عليهم.",
        "Interstellar travel refers to navigation within a galaxy or even between galaxies. Because space is immensely vast, conventional chemical rocket propulsion falls short for travel between stars. Scientists have proposed many schemes, including ion thrusters, nuclear thermal rockets, and even using antimatter as an energy source. In addition, sci-fi concepts such as warp drive and wormhole travel are repeatedly explored in theoretical physics. Although humanity's footprint is currently limited to the Moon, breakthroughs in fusion technology and materials science will make journeys to Mars and even the distant edges of the solar system possible. / يشير السفر بين النجوم إلى الملاحة داخل المجرة أو حتى بين المجرات. نظرًا لاتساع الفضاء الهائل، فإن الدفع بالصواريخ الكيميائية التقليدية يقصر عن التنقل بين النجوم. طرح العلماء حلولًا كثيرة، منها المدافع الأيونية والصواريخ الحرارية النووية بل واستخدام المادة المضادة مصدرًا للطاقة. كما تُدرس مفاهيم الخيال العلمي مثل محرك الطي والسفر عبر الثقوب الدودية مرارًا في الفيزياء النظرية. ورغم أن خطوات البشرية تقتصر حاليًا على القمر، فإن الاختراقات في تقنية الاندماج النووي وعلوم المواد ستجعل الرحلات إلى المريخ بل وإلى أطراف المجموعة الشمسية البعيدة ممكنة.",
        # English samples (about 200 words/chars) / عينات إنجليزية (نحو 200 كلمة/حرف)
        "Large language models (LLMs) are a type of artificial intelligence (AI) trained on vast amounts of text data to understand and generate human-like language. These models use deep learning techniques, specifically transformers, to process and predict the next word in a sequence. LLMs like GPT-4, Llama, and Claude have demonstrated remarkable capabilities in coding, translation, and creative writing. However, they also face challenges such as hallucinations, where the model generates factually incorrect information, and the need for significant computational resources.",
        "The development of sustainable energy is crucial for the future of our planet. As climate change continues to impact global weather patterns, transitioning from fossil fuels to renewable sources like solar, wind, and hydroelectric power has become an urgent priority. Innovations in battery storage technology and smart grid management are essential to ensure a reliable energy supply. International cooperation and policy frameworks are also necessary to drive the global shift towards a greener economy and reduce carbon emissions.",
        # Mixed samples / عينات مختلطة
        "Python is a high-level programming language famous for its concise syntax and powerful ecosystem. It is widely used in data science, machine learning, and web development. Python لغة برمجة عالية المستوى تشتهر بصياغتها المختصرة وبيئتها القوية، وتُستخدم على نطاق واسع في علم البيانات وتعلم الآلة وتطوير الويب، ويمكن للمطورين الاستعانة بمكتبات مثل NumPy وPandas وPyTorch لبناء تطبيقات معقدة بسرعة. Learning Python is enjoyable because its code reads almost like English. Whether you are a beginner or an expert, Python offers something for everyone.",
    ]

    total_compression = 0
    for i, text in enumerate(test_texts):
        encoded = tokenizer.encode(text)
        token_count = len(encoded)
        char_count = len(text)
        compression_ratio = char_count / token_count
        total_compression += compression_ratio
        print(f"Sample / عينة {i+1} | Chars: {char_count:4} | Tokens: {token_count:3} | Compression: {compression_ratio:.2f} | نسبة الضغط: {compression_ratio:.2f}")

    print(f"Average compression ratio: {total_compression / len(test_texts):.2f} / متوسط نسبة الضغط: {total_compression / len(test_texts):.2f}")
    print('-'*100)
    print('Streaming decode (byte buffer) test: / اختبار فك الترميز المتدفق (مخزن بايت مؤقت):')
    input_ids = model_inputs['input_ids']
    token_cache = []
    for tid in input_ids:
        token_cache.append(tid)
        current_decode = tokenizer.decode(token_cache)
        if current_decode and '\ufffd' not in current_decode:
            display_ids = token_cache[0] if len(token_cache) == 1 else token_cache
            raw_tokens = [tokenizer.convert_ids_to_tokens(int(t)) for t in (token_cache if isinstance(token_cache, list) else [token_cache])]
            print(f'Token ID: {str(display_ids):15} -> Raw: {str(raw_tokens):20} -> Decode Str: {current_decode}')
            token_cache = []


def build_parser(default_data_path=DATA_PATH, default_tokenizer_dir=TOKENIZER_DIR):
    parser = argparse.ArgumentParser(description="Arabic tokenizer trainer / تدريب المجزّئ العربي")
    parser.add_argument('--data_path', default=default_data_path, nargs='+', type=str, help="Corpus files: .jsonl with {\"text\": ...} or one sentence per line / ملفات الجمل")
    parser.add_argument('--tokenizer_dir', default=default_tokenizer_dir, type=str, help="Output directory for tokenizer.json and tokenizer_config.json / مجلد المخرجات")
    parser.add_argument('--vocab_size', default=VOCAB_SIZE, type=int, help="Target vocabulary size / حجم المفردات المطلوب")
    parser.add_argument('--min_frequency', default=MIN_FREQUENCY, type=int, help="Minimum pair frequency for a merge / أقل تكرار للدمج")
    return parser


def main(argv=None, *, default_data_path=DATA_PATH, default_tokenizer_dir=TOKENIZER_DIR,
         train_fn=None, eval_fn=None):
    parser = build_parser(default_data_path=default_data_path,
                          default_tokenizer_dir=default_tokenizer_dir)
    cli = parser.parse_args(argv)
    if train_fn is None:
        train_fn = train_tokenizer
    if eval_fn is None:
        eval_fn = eval_tokenizer
    train_fn(cli.data_path, cli.tokenizer_dir, cli.vocab_size, min_frequency=cli.min_frequency)
    eval_fn(cli.tokenizer_dir)


if __name__ == '__main__':
    main()
