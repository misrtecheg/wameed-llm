<div align="center">

![logo](./images/logo.png)

# WAMEED-LLM — Arabic Small Language Model from Scratch

# WAMEED-LLM — نموذج لغوي صغير عربي مبني من الصفر

</div>

<div align="center">
  <h3>"Simplicity is the essence of the great way" / "البساطة جوهر الطريق القويم"</h3>
</div>

<div align="center">

Arabic + English documentation / وثائق بالعربية والإنجليزية

</div>

* Wameed-LLM is a small Arabic language model trained from scratch. The documented dense experiment uses 384 hidden units across 6 layers, an 8 192-entry vocabulary and a 340-token training window, giving about 14.2 M parameters, pretrained on 20 000 real Arabic paragraphs. / يدرَّب Wameed-LLM، وهو نموذج لغوي عربي صغير، من الصفر؛ تعتمد التجربة الكثيفة الموثّقة 384 وحدة مخفية على ست طبقات ومعجمًا من 8192 رمزًا ونافذة تدريب من 340 رمزًا، فتبلغ نحو 14.2 مليون مُعامل، مع تدريب مسبق على 20000 فقرة عربية حقيقية.
* The model is deliberately small: the documented dense run trains on an ordinary CPU, so it is easy to read, reproduce and extend locally. / النموذج صغير عن قصد: الجولة الكثيفة الموثّقة تُدرَّب على معالج عادي، فيسهل قراءتها وإعادة إنتاجها وتوسيعها محليًا.
* The project provides both the minimal architecture and the complete training pipeline: MoE, data cleaning, pretraining, supervised fine-tuning (SFT), LoRA, RLHF (DPO), RLAIF (PPO / GRPO / CISPO), Tool Use, Agentic RL, adaptive thinking and model distillation. / يوفّر المشروع البنية المبسّطة وسلسلة التدريب الكاملة: MoE وتنظيف البيانات والتدريب المسبق والضبط الخاضع للإشراف وLoRA وRLHF (DPO) وRLAIF (PPO / GRPO / CISPO) واستخدام الأدوات وتدريب الوكيل بالتعزيز والتفكير التكيّفي وتقطير النموذج.
* All core algorithm code is implemented from scratch in native PyTorch, without relying on high-level abstractions provided by third-party libraries. / جميع الخوارزميات الأساسية مكتوبة من الصفر بـ PyTorch الأصلي دون الاعتماد على واجهات مكتبات خارجية عالية المستوى.
* It is meant as a hands-on tutorial for LLM beginners: each stage is implemented in readable native PyTorch so the code can be studied end to end. / يُقصد به دليل عملي لمبتدئي النماذج اللغوية: كل مرحلة مكتوبة بـ PyTorch الأصلي الواضح ليمكن دراسة الشيفرة من البداية إلى النهاية.
* We hope this project offers a reproducible, understandable and extensible starting point, so more people can enjoy the fun of creation and help the wider AI community move forward. / نأمل أن يشكّل المشروع نقطة انطلاق قابلة للتكرار والفهم والتوسّع، ليشعر المزيد من الناس بمتعة الإبداع وتدفع المجتمع الأوسع للأمام.

## Document map / خريطة الوثيقة

1. Project Introduction / مقدمة المشروع — motivation and what the repository contains.
2. Requirements / المتطلبات — hardware, storage and Python environment.
3. Installation / التثبيت — virtual environment, dependencies, PyTorch and a one-shot recap.
4. Project Structure / هيكل المشروع — directory layout and data files.
5. Quick Start / البدء السريع — inference, command-line chat, WebUI and evaluation.
6. Data Introduction / مقدمة البيانات — tokenizer and every data format.
7. Model / النموذج — architecture and configuration.
8. Experiments / التجارب — training cost and each training stage.
9. Evaluation / التقييم — RoPE extrapolation and objective benchmarks.
10. Deployment / النشر والتكامل — format conversion, API service and inference engines.
11. Troubleshooting & FAQ / استكشاف الأخطاء وحلولها.
12. Contributing / المساهمة and Code of Conduct / مدونة السلوك.
13. Acknowledgements / الشكر والتقدير and Citation / الاستشهاد.

---

# 📌 Project Introduction / مقدمة المشروع

The arrival of Large Language Models (LLMs) triggered unprecedented global attention on AI. ChatGPT, DeepSeek and Qwen all made the force of this wave unmistakable. Yet models with tens of billions of parameters are hard to train on personal hardware and often impossible even to deploy. Opening the "black box" of an LLM and really understanding how it works should be thrilling; unfortunately most explorations stop at lightly fine-tuning an existing model with LoRA to learn a few new instructions or tasks. That is rather like teaching Newton how to use a 21st-century smartphone — amusing, but far from understanding the physics.

أدى ظهور النماذج اللغوية الكبيرة إلى اهتمام عالمي غير مسبوق بالذكاء الاصطناعي؛ فChatGPT وDeepSeek وQwen جعلت موجة التقنية هذه محسوسة للجميع. لكن نماذج بعشرات المليارات من المعاملات يصعب تدريبها على أجهزة شخصية بل يصعب نشرها أصلًا. إن فتح «الصندوق الأسود» للنموذج اللغوي وفهم آلية عمله كان يجب أن يكون تجربة مثيرة، لكن أغلب المحاولات تتوقف عند ضبط خفيف عبر LoRA لتعليم النموذج بعض التعليمات الجديدة — وهذا أشبه بتعليم نيوتن كيف يستخدم هاتفًا ذكيًا: ممتع لكنه بعيد عن فهم طبيعة الفيزياء.

At the same time, third-party frameworks and tool libraries such as `transformers` / `trl` / `peft` expose only highly abstracted interfaces: a dozen lines of code are enough to run the whole "load model + load dataset + inference + reinforcement learning" pipeline. Such convenient encapsulation also separates developers from the low-level implementation and weakens the chance to really read the core LLM code. I believe "building a plane yourself out of Lego is far more exciting than sitting in first class" — and the more practical problem is that the internet is full of paid courses and marketing dressed up as AI tutorials, half-true and full of holes. That is exactly why this project tries to lower the barrier to LLMs: everyone can start by understanding every line of code and train a tiny language model from scratch. Yes, **train from scratch**, not merely **run inference**, and the documented dense run fits on an ordinary CPU.

في الوقت نفسه، لا تكشف الأطر والمكتبات مثل transformers وtrl وpeft إلا عن واجهات مجردة للغاية: أسطر قليلة تكفي لإنجاز «تحميل النموذج + تحميل البيانات + الاستدلال + التعلم المعزز». هذا التغليف المريح يعزل المطوّر عن التنفيذ منخفض المستوى ويضعف فرصة فهم الشيفرة الأساسية. أعتقد أن «بناء طائرة بنفسك من مكعبات الليغو أكثر إثارة من الطيران في الدرجة الأولى»، والمشكلة الواقعية أن الإنترنت مليء بدورات مدفوعة وتسويق يغلّف شرحًا ناقصًا باسم دروس الذكاء الاصطناعي. لذلك كانت غاية هذا المشروع خفض تعلّم النماذج اللغوية، كي يبدأ كل شخص من فهم كل سطر ويبني نموذجًا صغيرًا بيديه من الصفر: **تدريب من الصفر** وليس مجرد **استدلال**، والجولة الكثيفة الموثّقة تعمل على معالج عادي.

😊 Let's enjoy the fun of creation together! / لِنستمتع بفرحة الإبداع معًا!

---

#### 🎉 What this project contains / ماذا يتضمن هذا المشروع

- Complete Wameed-LLM architecture code (Dense + MoE), aligned with the mainstream Transformers ecosystem. / بنية كاملة للـ Wameed-LLM (Dense + MoE) متوافقة مع منظومة Transformers الرئيسية.
- Tokenizer plus tokenizer-training code, with template markers such as `<tool_call>`, `<tool_response>` and `<think>`. / رموز لغوية وشيفرة تدريب المُرمِّز مع وسوم القالب مثل tool_call وtool_response وthink.
- A full training pipeline: Pretrain, SFT, LoRA, RLHF-DPO, RLAIF (PPO / GRPO / CISPO), Tool Use, Agentic RL, adaptive thinking and model distillation. / سلسلة تدريب كاملة تغطي التدريب المسبق والضبط وLoRA وRLHF-DPO وRLAIF واستخدام الأدوات وتدريب الوكيل والتفكير التكيّفي والتقطير.
- Data for every stage: collected, distilled, cleaned and deduplicated high-quality datasets. / بيانات لكل المراحل، عالية الجودة بعد الجمع والتقطير والتنظيف وإزالة التكرار.
- Key training algorithms and core modules are implemented from scratch, without third-party wrappers. / الخوارزميات الأساسية والوحدات الجوهرية منفّذة من الصفر دون أغلفة جاهزة.
- Compatible with mainstream frameworks (`transformers`, `trl`, `peft`) and inference engines such as `llama.cpp` and `vllm`. / متوافق مع الأطر الرئيسية ومحركات الاستدلال مثل llama.cpp وvllm.
- Supports single-GPU and multi-GPU (DDP, DeepSpeed) training, wandb / swanlab visualisation and dynamic start/stop of training. / يدعم التدريب ببطاقة أو بطاقات (DDP وDeepSpeed) والتصور عبر wandb/swanlab وبدء التدريب وإيقافه ديناميكيًا.
- Objective-benchmark evaluation is possible through the [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) tooling, plus long-context RoPE extrapolation via YaRN. / يمكن التقييم الموضوعي عبر أداة lm-evaluation-harness مع استقراء السياق الطويل بواسطة YaRN.
- A minimal OpenAI-API-compatible server, easy to plug into FastGPT or Open-WebUI, supporting `reasoning_content`, `tool_calls` and `open_thinking`. / خادم بسيط متوافق مع واجهة OpenAI API يسهل ربطه بـ FastGPT وOpen-WebUI ويدعم reasoning_content وtool_calls وopen_thinking.
- A minimal Streamlit chat WebUI with thinking display, tool selection and multi-turn Tool Calls. / واجهة دردشة بسيطة مبنية بـ Streamlit تعرض التفكير وتختار الأدوات ودعم استدعاءات متعددة الأدوار.
- Experimental extensions built on the same backbone: a discrete diffusion language model (dLM) and a linear-attention model, both continued from the mainline autoregressive model. / امتدادات تجريبية على البنية نفسها: نموذج اللغة الانتشاري المتقطع (dLM) ونموذج الانتباه الخطي، وكلاهما يُستكمل من النموذج التسلسلي الرئيسي.

---

# 📌 Requirements / المتطلبات

<details>
<summary>My hardware and software setup (for reference) / إعدادي البرمجي والعتادي (للاستئناس)</summary>

* CPU: Intel(R) Core(TM) i9-10980XE CPU @ 3.00GHz
* RAM: 128 GB
* GPU: NVIDIA GeForce RTX 3090 (24GB) * 8
* OS: Ubuntu Linux with an NVIDIA CUDA runtime / نظام Ubuntu مع بيئة CUDA من NVIDIA
* Python: a recent Python 3, whose build is picked together with PyTorch at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) / مفسر Python 3 حديث تُحدَّد بنيته مع PyTorch عبر موقع المشروع الرسمي
* Dependency list: [requirements.txt](./requirements.txt) / قائمة الاعتماديات

</details>

What you need before starting / ما تحتاجه قبل البدء:

- A Python 3 interpreter with `pip` and `venv` available. / مفسر Python 3 مع أدوات pip وvenv.
- Git, only if you prefer cloning the repository. / أداة Git عند الرغبة في استنساخ المستودع.
- An NVIDIA GPU with CUDA for real training; a CPU can only run tiny smoke tests. / بطاقة NVIDIA مدعومة بـ CUDA للتدريب الفعلي، أما المعالج المركزي فيصلح لتجارب صغيرة جدًا.
- Roughly `8 GB` of unused disk space for checkpoints and datasets. / نحو 8 جيجابايت مساحة متاحة لنقاط التوقف ومجموعات البيانات.

Confirm the interpreter that will receive the packages first / تحقق أولًا من المفسر الذي ستُثبَّت إليه الحزم:

```powershell
python -c "import sys; print(sys.executable)"
```

---

# 📌 Installation / التثبيت

## Ⅰ Virtual environment (Windows PowerShell) / البيئة الافتراضية على PowerShell

Run the commands below from the project root: / نفّذ الأوامر التالية من جذر المشروع:

```powershell
# 1. Create the venv folder / 1. إنشاء مجلد البيئة الافتراضية
python -m venv venv

# 2. Activate it / 2. تفعيل البيئة
.\venv\Scripts\Activate.ps1

# 3. Install the dependencies / 3. تثبيت الاعتماديات
pip install -r requirements.txt
```

After activation the prompt starts with `(venv)`. / بعد التفعيل يبدأ سطر الأوامر بـ `(venv)`.

<details>
<summary>If PowerShell blocks activation / إذا منع PowerShell التفعيل</summary>

PowerShell blocks unsigned scripts by default. Allow them for the current user only: / يمنع PowerShell السكربتات غير الموقّعة افتراضيًا، لذا اسمح بها للمستخدم الحالي فقط:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

Alternative if you cannot change the policy / بديل في حال تعذر تغيير السياسة:

```powershell
.\venv\Scripts\activate.bat   # cmd.exe only / خاص بسطر أوامر cmd فقط
```

</details>

## Ⅱ PyTorch with CUDA / مكتبة PyTorch مع CUDA

`torch` is commented out in `requirements.txt` so that every platform can pick the right build. Install it manually, choosing the package index that matches your CUDA setup from the official selector at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/): / مكتبة torch معطّلة بالتعليق في requirements.txt لتختار كل منصة البناء المناسب، ثبّتها يدويًا من فهرس PyTorch المطابق لبيئة CUDA لديك عبر أداة الاختيار الرسمية:

```powershell
# GPU build: use the index URL produced by the official selector / بناء البطاقة الرسومية: استخدم رابط الفهرس الذي تنتجه الأداة الرسمية
pip install torch torchvision

# CPU only / بناء المعالج المركزي فقط
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Verify / للتحقق:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## Ⅲ Install from a clone / التثبيت عبر الاستنساخ

```bash
# Clone the Wameed-LLM repository and install the dependencies / استنسخ مستودع Wameed-LLM وثبّت الاعتماديات
git clone --depth 1 https://github.com/your_username/wameed-llm
cd wameed-llm && pip install -r requirements.txt
```

## Ⅳ One-shot recap / ملخص أوامر التثبيت

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch torchvision
cd .\trainer
python train_pretrain.py --hidden_size 768
python train_full_sft.py --hidden_size 768
cd ..
python eval_llm.py --weight full_sft --hidden_size 768
```

Training is finished for a first pass when the loss plateaus; then judge the chat quality with `eval_llm.py` or `web_demo.py`. / ينتهي التدريب المبدئي عند استقرار الخسارة، ثم قيّم جودة الحوار عبر eval_llm.py أو web_demo.py.

---

# 📌 Project Structure / هيكل المشروع

```
wameed-llm/
├── dataset/                     # Tokenizer + training corpora / المجزّئ + بيانات التدريب
│   ├── pretrain_real_arabic.jsonl # Real Arabic paragraphs (default training corpus) / فقرات عربية حقيقية (متن التدريب الافتراضي)
│   ├── pretrain_t2t_mini.jsonl  # Earlier template-built samples, reference only / عيّنات القوالب السابقة للمرجع فقط
│   ├── slice_real_arabic.py     # Slices 100MB of licensed articles from the legacy cache / شريحة 100 ميجابايت من المتون المرخّصة
│   ├── fetch_wikipedia_ar.py    # Downloads + cleans full Arabic Wikipedia articles / تنزيل مقالات ويكيبيديا وتنظيفها
│   ├── build_real_corpus.py     # Merges both pools into pretrain_real_arabic.jsonl / دمج المخزنين في ملف التدريب
│   ├── verify_real_corpus.py    # Audits that the corpus is real text, not generated / تدقيق أن المتن حقيقي غير مولَّد
│   ├── live_check_samples.py    # Re-checks sample paragraphs against live Wikipedia / إعادة التحقق من المقالات على ويكيبيديا
│   ├── wameed_tokenizer.json    # Arabic BPE tokenizer (fast) / مجزّئ BPE العربي (سريع)
│   ├── wameed_tokenizer.txt     # Sentences the old tokenizer was trained on / جمل درّب عليها المجزّئ القديم
│   └── lm_dataset.py            # Dataset classes / أصناف مجموعات البيانات
├── model/                       # Architecture + default tokenizer / البنية + المجزّئ الافتراضي
├── trainer/                     # Training scripts / سكربتات التدريب
├── scripts/                     # Conversion, API server, web demo / التحويل وواجهة الخدمة والعرض
├── out/                         # Trained weights (*.pth), ignored by git / أوزان التدريب (متجاهلة في git)
└── checkpoints/                 # Resume states / حالات الاستئناف
```

Training now runs on real Arabic text. `dataset/pretrain_real_arabic.jsonl` holds **20 000 paragraphs / 10 612 200 characters** taken from two licensed pools and rebuilt by `dataset/build_real_corpus.py`:

| pool | what it is | paragraphs in the file |
|---|---|---|
| licensed web slice | 98.4 MB cut from the legacy corpus cache (`wameed-llm-0000`): fineweb-2 `arb_Arab` (ODbL/odc-by) + FineWeb2-Egyptian-Arabic, 15 483 documents kept out of 1.22 M scanned | 11 600 |
| Arabic Wikipedia | 5 398 full articles (≥ 500 words, no stubs) fetched through the MediaWiki API and cleaned of links, tables, references, infoboxes and categories (CC BY-SA 4.0) | 8 400 |

The 20 000 paragraphs come from **5 096 distinct articles**, one article per paragraph, never a mix of two documents. `dataset/verify_real_corpus.py` re-audits that claim: 19 994 of the 20 000 paragraphs are found verbatim inside the article their provenance row credits (`out/real_corpus_provenance.jsonl`, ignored by git), no bracket reference `[1]` survives the Wikipedia cleaning, and no sentence — 0 of 73 853 — overlaps the old synthetic file. `dataset/live_check_samples.py` goes further and re-fetches a sample from ar.wikipedia.org, so the proof does not rest on my own files. Retraining the tokenizer on this corpus instead of the synthetic sentences lifted compression from 2.56 to 3.46 characters per token, so a paragraph now costs 154 tokens on average and fits the 340-token window.

`dataset/pretrain_t2t_mini.jsonl` is kept as a reference for the template stage and is no longer used by `trainer/train_pretrain.py`.

التدريب الآن على نص عربي حقيقي: ملف pretrain_real_arabic.jsonl يضم 20000 فقرة (10612200 حرفًا) من شريحة مرخّصة حجمها 98.4 ميجابايت ومن 5398 مقالًا كاملًا من ويكيبيديا العربية، فقرة واحدة لكل مقال ولا تُخلَط جُمل من مقالَيْن. يتحقق سكربت dataset/verify_real_corpus.py من ذلك: 19994 فقرة وُجدت حرفيًا داخل المقال المنسوبة إليه، ولم يبقَ أي مرجع من نوع [1] بعد التنقية، ولا جملة واحدة مشتركة (صفر من 73853 جملة) مع المتن الصناعي القديم؛ ويعيد dataset/live_check_samples.py تنزيل عينة من ويكيبيديا مباشرة كي لا يقوم الدليل على ملفاتنا وحدها. إعادة تدريب المجزّئ على هذا المتن رفعت الضغط من 2.56 إلى 3.46 حرفًا لكل رمز، فالفقرة تستهلك 154 رمزًا في المتوسط وتدخل النافذة كاملة. أما pretrain_t2t_mini.jsonl فيُحتفظ به للمرجع ولا يُدرَّب عليه.

Rebuild the corpus with: / أمر إعادة بناء المتن:

```powershell
python dataset\slice_real_arabic.py --total-mb 100        # licensed slice -> out/real_slice_arabic.jsonl
python dataset\fetch_wikipedia_ar.py --target 5000        # Wikipedia   -> out/wiki_ar_articles.jsonl
python dataset\build_real_corpus.py --paragraphs 20000    # both pools  -> dataset/pretrain_real_arabic.jsonl
python dataset\verify_real_corpus.py                      # audit: counts, overlap, round-trip, 3 samples
python dataset\live_check_samples.py 6691 1895 8311       # those paragraphs again, fetched live from ar.wikipedia.org
cd trainer
python train_tokenizer.py                                 # BPE 8192 on the real corpus -> ../out/tokenizer_final
copy ..\out\tokenizer_final\tokenizer.json ..\model\tokenizer.json
python train_pretrain.py                                  # from scratch on the real corpus
```

A top-up pass is supported by the Wikipedia fetcher, because a first run rarely fills every topic:

```powershell
python dataset\fetch_wikipedia_ar.py --append --only-topics sports,geography --per-topic 850
```

Keep the Wameed data files in place; they must never be deleted: / أبقِ ملفات بيانات Wameed كما هي ولا تحذفها أبدًا:

```powershell
Get-ChildItem .\dataset\pretrain_real_arabic.jsonl, .\dataset\pretrain_t2t_mini.jsonl, .\dataset\wameed_tokenizer.json, .\dataset\wameed_tokenizer.txt
```

> The training scripts load the tokenizer from the `model/` folder (default `tokenizer_path='../model'` in `trainer/trainer_utils.py`). To train with the Arabic Wameed tokenizer, copy `dataset/wameed_tokenizer.json` to `model/tokenizer.json` (and keep a matching `model/tokenizer_config.json`), or pass another folder to `init_model`.
>
> تقرأ سكربتات التدريب المجزّئ من مجلد model/ (القيمة الافتراضية tokenizer_path='../model' في trainer/trainer_utils.py). وللتدريب بالمجزّئ العربي الخاص بـ Wameed انسخ dataset/wameed_tokenizer.json إلى model/tokenizer.json مع إبقاء model/tokenizer_config.json مطابقًا، أو مرّر مجلدًا آخر إلى init_model.
>
> `dataset/wameed_tokenizer.json` is the Arabic byte-level BPE tokenizer, 8 192 symbols, trained on `dataset/pretrain_real_arabic.jsonl` (the real corpus) — not on the 1 000 template sentences of `dataset/wameed_tokenizer.txt`, which only the earlier synthetic runs used. Keeping the two tokenizer files in step matters: `trainer/train_pretrain.py` reads the vocabulary size from `dataset/wameed_tokenizer.json` while the tokens themselves come from `model/`.
>
> ملف dataset/wameed_tokenizer.json هو مجزّئ BPE العربي بحجم 8192 رمزًا، درّب على المتن الحقيقي pretrain_real_arabic.jsonl لا على الجمل القياسية في wameed_tokenizer.txt؛ ويجب إبقاء ملفي المجزّئ متطابقين لأن train_pretrain.py يقرأ حجم المفردات من dataset/wameed_tokenizer.json بينما تأتي الرموز من مجلد model/.

**Training run on the real corpus / جولة التدريب على المتن الحقيقي**

Retrained from scratch (`--from_weight none`): 14.21 M parameters, hidden 384 x 6 layers, vocabulary 8 192, window 340, batch 16, AdamW 5e-4 with cosine decay over 6 epochs, seed 42, CPU only (8 threads, no accumulation).

| epoch | step 25 | step 250 | step 500 | step 750 | step 1000 | end of epoch |
|---|---|---|---|---|---|---|
| 1 | 7.87 | 7.02 | 6.50 | 6.39 | 6.06 | **5.82** |
| 2 | 5.71 | 5.61 | 5.50 | 5.28 | 5.49 | **5.20** |
| 3 | 4.84 | 5.01 | 4.98 | 4.95 | 4.89 | **4.78** |
| 4 | 4.60 | running | | | | |

The numbers are per-batch loss, so they fluctuate inside an epoch; the "end of epoch" column is the one to read. The first epoch drops from 9.01 (the uniform loss over 8 192 symbols) to 5.82, and the last batch of epoch 3 sits at 4.78, a perplexity near 119. One epoch costs about two and a half hours of CPU here, because every sample is padded to the 340-token window while a paragraph averages 154 tokens; the 20 000 paragraphs are 3.1 M tokens.

Greedy sampling (`--temperature 0 --stop_at_sentence 1`) of the three test prompts at two checkpoints, the end of epoch 2 and the end of epoch 3:

| prompt | end of epoch 2 (loss 5.20) | end of epoch 3 (loss 4.78) |
|---|---|---|
| `القاهرة هي عاصمة` | `مصر التي كانت تُعدّت في المنطقة، وهي جزء من الأراضي…` | `في سوريا، التي كانت تُعرف باسمها… أو من أوكرانيا…` |
| `ما المقصود بالذكاء الاصطناعي؟` | `لا يمكن أن يكون هذا النوع من هذا النوع من… الوقت…` | `من الأمثلة على ذلك أن هذه التخصصات هي: - ما هي أسبابها؟` |
| `وميض هو` | `عبارة عن مجموعة من أنواع مختلفة من… البكتيريا، مثل البويضة، والحيوانات…` | `مصطلح «السلسلة» في علم الأحياء، والذي يُعرف باسم «الآلهة» في القرن…` |

`dataset/verify_real_corpus.py` counts the phrases behind those prompts in both corpora, which is what makes the first row meaningful:

| phrase | real corpus, 20 000 paragraphs | old synthetic file, 2 000 lines |
|---|---|---|
| `القاهرة هي عاصمة` | 0 | 3 |
| `عاصمة مصر` | 0 | 6 |
| `الذكاء الاصطناعي` | 27 | 6 |
| `وميض` | 7 | 13 |

What the table records is two different completions of the same Cairo prompt at two checkpoints; it is not a measure of model quality or evidence of generalisation.

* **The two Cairo completions are observations, not a generalisation result.** `dataset/pretrain_t2t_mini.jsonl` contains the literal lines `القاهرة هي عاصمة مصر.` and `يذكر أن القاهرة هي عاصمة مصر.`, while the real corpus never contains that phrase (table above). The epoch-2 greedy completion begins `مصر …` and the epoch-3 greedy completion begins `في سوريا …`; these are two recorded samples from one small CPU model and do not establish whether the model generalises or memorises.
* **Nothing in this table establishes model quality.** Lower training loss did not keep the same completion, and a single greedy completion can be brittle in a small model. Treat the table as diagnostic observations, not a benchmark or validation score; the next experiment is more real text, not a quality claim.
* **`وميض` changed with the corpus switch.** The brand facts existed only in the synthetic file. In the real corpus the word survives in seven paragraphs, all of them phone-repair guides where `وميض` means *flashing* a ROM (`طريق وميض ROM جديد`), so the observed completion is fluent boilerplate about biology; this describes the corpus change, not a model-quality result.

Repetition loops such as `والحيوانات، والحيوانات` and the `لا يمكن أن يكون هذا النوع…` cycle are observed in these greedy completions; no claim is made here about how they change with further training. Each save writes a verified generation pair to `out/pretrain_real_384.pth` and `checkpoints/pretrain_real_384_resume.pth` at every `--save_interval 250` steps (see Pause & resume).

ما يسجّله الجدول هو إكمالان مختلفان للسؤال نفسه عن القاهرة عند نقطتي توقف، وليس مقياسًا لجودة النموذج ولا دليلًا على التعميم.

* **إكمالا القاهرة ملاحظتان لا نتيجة تعميم.** يحتوي `dataset/pretrain_t2t_mini.jsonl` على السطرين الحرفيين `القاهرة هي عاصمة مصر.` و`يذكر أن القاهرة هي عاصمة مصر.` بينما لا ترد العبارة في المتن الحقيقي إطلاقًا (الجدول أعلاه). يبدأ الإكمال الجشع عند نهاية الجولة الثانية بـ«مصر …» وعند نهاية الجولة الثالثة بـ«في سوريا …»؛ وهما عيّنتان مسجَّلتان من نموذج صغير واحد على المعالج ولا تثبتان التعميم ولا نفي الحفظ.
* **لا يثبت هذا الجدول جودة النموذج.** انخفاض الخسارة لم يحافظ على الإكمال نفسه، والإكمال الجشع المفرد قد يكون هشًّا في نموذج صغير. تعامل مع الجدول كملاحظات تشخيصية لا كمعيار أو درجة تحقق، والتجربة التالية هي مزيد من النص الحقيقي لا ادعاء جودة.
* **تغيّر «وميض» مع تبديل المتن.** حقائق العلامة كانت في المتن الصناعي فقط، وفي المتن الحقيقي تبقى الكلمة في سبع فقرات كلها شروحات هواتف تعني وميض النظام (`طريق وميض ROM جديد`)، فجاء الإكمال المرصود نصًّا سليمًا عن الأحياء؛ هذا وصف لتغيّر المتن لا نتيجة عن جودة النموذج.

يُلاحظ التكرار مثل «والحيوانات، والحيوانات» ودورة «لا يمكن أن يكون هذا النوع…» في هذه الإكمالات الجشعة، ولا يُقدَّم هنا ادعاء عن كيفية تغيّره مع مزيد من التدريب. وتحفظ كل عملية حفظ زوج جيل موثّق في `out/pretrain_real_384.pth` و`checkpoints/pretrain_real_384_resume.pth` عند كل `--save_interval 250` خطوة (راجع الإيقاف والاستئناف).

---

# 📌 Quick Start / البدء السريع

## Ⅰ 🚀 Model Inference / استدلال النموذج

### 1' Weights / الأوزان

Training scripts write their weights to `./out/` using the `--save_weight` prefix and the model dimension (the documented dense run writes `pretrain_real_384.pth`), and resume states to `./checkpoints/` (`<weight>_<dim>_resume.pth`). No trained weight is shipped with the repository, so run the trainers first before any inference step below. To use the model with `transformers` or a third-party engine, export a Transformers-format folder first; native conversion resolves one certified generation through the strict CPU loader and refuses inconsistent dimensions or unverified chat weights / سكريبتات التدريب تحفظ الأوزان في ./out/ باسم البادئة --save_weight مع بُعد النموذج (الجولة الكثيفة الموثّقة تكتب pretrain_real_384.pth)، وحالات الاستئناف في ./checkpoints/ باسم وزن_بُعد_resume.pth. ولا تُرفَق أي أوزان مدرَّبة مع المستودع، لذا نفّذ السكربتات أولًا قبل أي خطوة استدلال أدناه؛ وللاستخدام مع transformers أو محركات خارجية صدّر مجلدًا بصيغة Transformers عبر مسار التحويل الموثّق الذي يرفض الأبعاد المتعارضة وأوزان المحادثة غير الموثّقة:

```bash
# Run from the repository root (or scripts/); paths are resolved independently of cwd / نفّذ من جذر المستودع أو scripts/ فالمسارات مستقلة عن مجلد العمل
python scripts/convert_model.py --save_dir ./out --weight full_sft --task_mode chat --output_dir ./wameed-3
```

### 2' CLI inference / الاستدلال عبر سطر الأوامر

```bash
# Method 1: exported Transformers folder (dimensions come from its config) / الطريقة الأولى: مجلد بصيغة Transformers صدّرته (الأبعاد من إعداده)
python eval_llm.py --load_from ./<dir>
# Method 2: certified native generation under ./out; omitted dimensions are discovered from its record / الطريقة الثانية: جيل أصلي موثّق في ./out وتُكتشف الأبعاد المحذوفة من سجله
python eval_llm.py --load_from ./model --save_dir ./out --weight full_sft --task_mode chat
# Raw/pretraining continuation is an explicit task mode / الاستمرار الخام أو التدريب المسبق وضع مهمة صريح
python eval_llm.py --load_from ./model --save_dir ./out --weight pretrain_real --task_mode pretrain
```

> Omitting `--hidden_size`, `--num_hidden_layers` and `--use_moe` discovers the single certified generation from its record (for example the documented 384×6 `full_sft` fixture); explicit values must agree with the record or the load is refused. Ordinary chat modes require a certified `full_sft` record; unverified chat files are rejected. Historical unrecorded raw weights require `--allow_legacy 1`, an independently supplied `--expected_legacy_sha256`, and `--task_mode pretrain` (or `raw`). Runtime entry points share one SFT-aligned prompt formatter and stop at the first real end token (`<|endoftext|>` id 0 or `<|im_end|>` id 2); intentional thinking and tools remain opt-in.
>
> حذف `--hidden_size` و`--num_hidden_layers` و`--use_moe` يكتشف الجيل الموثّق الوحيد من سجله (مثل عيّنة 384×6 الموثّقة لـ `full_sft`)؛ ويجب أن توافق القيم الصريحة السجل وإلا يُرفض التحميل. أوضاع المحادثة العادية تتطلب سجل `full_sft` موثّقًا وترفض ملفات المحادثة غير الموثّقة. الأوزان الخام التاريخية غير المسجّلة تتطلب `--allow_legacy 1` وبصمة `--expected_legacy_sha256` مستقلة و`--task_mode pretrain` أو `raw`. تشترك مداخل التشغيل في منسّق مطالبات واحد مطابق لـ SFT وتتوقف عند أول رمز نهاية حقيقي (`<|endoftext|>` بالمعرّف 0 أو `<|im_end|>` بالمعرّف 2)، ويبقى التفكير والأدوات اختياريين صراحةً.

### 3' (optional) WebUI / واجهة ويب اختيارية

```bash
# Install the UI dependency first: `pip install streamlit` / ثبّت اعتمادية الواجهة أولًا عبر pip install streamlit
# ⚠️ Copy an exported transformers-format model folder into ./scripts/ first (e.g. cp -r <dir> ./scripts/<dir>); web_demo scans that folder for sub-folders containing weights and errors out if none exists / يجب أولًا نسخ مجلد نموذج transformers مُصدَّر إلى scripts/، فسكريبت web_demo يفحص هذا المجلد بحثًا عن مجلدات فرعية تحوي الأوزان ويخطئ إن لم توجد
cd scripts && streamlit run web_demo.py
```

> The WebUI uses the same shared prompt formatter and real end-token stopping as the CLI and API server. / تستخدم واجهة الويب منسّق المطالبات المشترك والتوقف عند رمز النهاية الحقيقي كما في سطر الأوامر وخادم API.

### 4' (optional) Third-party inference frameworks / أطر استدلال خارجية اختيارية

```bash
# vllm
vllm serve /path/to/model --served-model-name "wameed"
```

## Ⅱ 🛠️ Model Training / تدريب النموذج

<details>
<summary>Note: check the backends available to Torch first / ملاحظة: تحقق أولًا من الخلفيات المتاحة في Torch</summary>

```python
import torch
print(torch.cuda.is_available())
```

If you plan to train with CUDA, first confirm that the environment really sees the GPU.  
إن كنت تنوي التدريب بـ CUDA فتأكد أولًا أن البيئة تعرّف على بطاقة الرسومات فعلًا.  
If `cuda` is unavailable you can still run on `CPU` or `MPS` according to your device, but speed and compatibility will differ enormously.  
وإن لم يكن cuda متاحًا يمكنك التشغيل على CPU أو MPS حسب جهازك، لكن السرعة والتوافق يختلفان كثيرًا.  
ولتثبيت PyTorch أو تغيير بنيته اتبع أداة الاختيار الرسمية على pytorch.org/get-started/locally

</details>

### 1' Prepare the data / تجهيز البيانات

Place the JSONL files you need in the `./dataset` directory; the expected formats are described in the Data Introduction section below
ضع ملفات JSONL التي تحتاجها داخل مجلد `dataset`؛ التنسيقات المتوقعة موضحة في قسم «مقدمة البيانات» أدناه

> The only stage actually run in this checkout is dense pretraining on `pretrain_real_arabic.jsonl` (CPU); a chat model would additionally require running SFT, which has not been performed on a released checkpoint here. / المرحلة الوحيدة المنفَّذة فعلًا في هذه النسخة هي التدريب المسبق الكثيف على pretrain_real_arabic.jsonl (بالمعالج)؛ أما نموذج الحوار فيحتاج فوق ذلك تشغيل مرحلة الضبط، ولم تُجرَ هنا على وزن منشور. More combinations are listed below for the larger reference configurations. / تُدرج أدناه تركيبات متعددة للإعدادات المرجعية الأكبر.

### 2' Start training / ابدأ التدريب

<details>
<summary>💡 Pause & resume with checkpoints / الإيقاف والاستئناف بنقاط التوقف</summary>

The dense pretrain and full-SFT trainers save checkpoints; adding `--from_resume 1` detects and restores the saved state:
يحفظ مدربا التدريب المسبق وضبط التعليمات الكثيفان نقاط التوقف، وإضافة المعامل --from_resume 1 تجعلها تكتشف الحالة وتحاول استئنافها:

```bash
python train_pretrain.py --from_resume 1
python train_full_sft.py --from_resume 1
```

**Notes on resuming / ملاحظات حول الاستئناف:**
- Each save stages a uniquely named `(weight, resume)` generation pair, switches one reference atomically, and certifies completed final outputs with a record binding both files, hashes, generation, target, stage, session, configuration and tokenizer identity. The save path never deletes foreign files, other targets or the certified previous pair; an interrupted save leaves the preceding verified pair authoritative. General retention/cleanup is deferred and not implemented here. / تحفظ كل عملية حفظ زوج جيل موسومًا باسم فريد وتُبدّل مرجعًا واحدًا ذريًا، وتوثّق المخرجات النهائية المكتملة بسجل يربط الملفين والبصمات والجيل والهدف والمرحلة والجلسة والإعداد وهوية المجزّئ. لا يحذف مسار الحفظ ملفات غريبة ولا أهدافًا أخرى ولا الزوج الموثّق السابق، ويُبقي الحفظ المتقطع الزوج السابق موثّقًا. سياسة التنظيف العامة مؤجلة وغير منفّذة هنا.
- Resume validates saved session identity, SFT base provenance/digest, data identity, schedule/warmup/clipping, world size, accumulation boundary, model/optimizer tensor shapes and finite values, AdamW moments (with nonnegative second moments), counters and applicable scaler state before mutating anything. A refusal exits nonzero and leaves prior outputs unchanged with zero updates; resuming across a different GPU count/world size is refused. An intermediate checkpoint can resume its own session but cannot certify a completed base. / يتحقق الاستئناف من هوية الجلسة وأصل قاعدة SFT وبصمتها وهوية البيانات والجدول والـwarmup والقص والحجم العالمي وحدود التجميع وأشكال موترات النموذج والمُحسِّن وقيمها المنتهية وعزوم AdamW (مع عزم ثانٍ غير سالب) والعدادات وحالة المُقايِس عند وجوده قبل أي تعديل. الرفض يخرج برمز غير صفري ويترك المخرجات السابقة دون تغيير وبصفر تحديثات، ويُرفض الاستئناف بعدد بطاقات/حجم عالمي مختلف. تستطيع نقطة التوقف المتوسطة استئناف جلستها لكنها لا توثّق قاعدة مكتملة.
- Writers targeting the same pair are serialized by an ownership lock tied to the session; a live owner keeps its lock, only the owner may release it, and a second session cannot interleave writes or publish over it. Keep canonical outputs, versioned `.gen.<gid>.pth` generation files, reference files and completion records together when relocating a bundle. / يُسلسَل الكتّاب على الزوج نفسه بقفل ملكية مرتبط بالجلسة؛ يحتفظ المالك الحيّ بقفله ولا يحرّره إلا هو، ولا تستطيع جلسة ثانية التداخل في الكتابة أو النشر فوقه. أبقِ المخرجات القانونية وملفات الأجيال `.gen.<gid>.pth` والمراجع وسجلات الاكتمال معًا عند نقل الحزمة.
- Tokenizer identity is computed from the loaded tokenizer, including its canonical backend serialization (normalization, pre-tokenizer, vocabulary/merges and post-processor). Older v1 fingerprints are treated as mismatches and refused at resume, SFT base and runtime; they are never migrated, reinterpreted or reconstructed from today's checkout, and this checkout claims no verified historical tokenizer. / تُحسب هوية المجزّئ من المجزّئ المحمّل مع تسلسل خلفيته القياسي (التطبيع والتقسيم المسبق والمفردات والدمج والمعالج اللاحق). تُعدّ بصمات v1 القديمة غير مطابقة وتُرفض عند الاستئناف وقاعدة SFT والتشغيل، ولا تُهاجَر ولا تُعاد تفسيرها ولا تُستنتج من مستودع اليوم، ولا تدّعي هذه النسخة التحقق من مجزّئ تاريخي.
- Ownership and generation switch at one commit point: ownership changes atomically with the new committed generation under the destination locks; pre-lock checks are read-only; `--overwrite 1` is one explicit replacement decision and stale, alternating or rollback writers are refused. Output and resume destinations are bound to one target: cross-target shared resume directories, mixed weight/resume generation references and unowned files are refused or preserved, and pruning deletes only this target's own previous pair. / تُبدَّل الملكية والجيل عند نقطة التزام واحدة تحت أقفال الوجهتين؛ الفحوص قبل القفل للقراءة فقط؛ و`--overwrite 1` قرار استبدال صريح واحد وتُرفض الكتابات القديمة أو المتناوبة أو الراجعة. ويُربط مجلدا المخرجات والاستئناف بهدف واحد؛ فتُرفض مجلدات الاستئناف المشتركة بين أهداف مختلفة والمراجع المختلطة للوزن والاستئناف وتُحفظ الملفات غير المملوكة، ولا يحذف التنظيف إلا الزوج السابق المملوك لهذا الهدف.
- Pair and resume integrity: a generation is certified only when the FP32 resume model and FP16 weight export are finite and exactly equal with matching keys and shapes; a candidate completion record is validated against the selected checkpoint under lock before replacing a valid one. Mid-epoch resumes validate RNG state, optimizer parameter-group settings and AdamW moments before applying changes, distinguishing active, genuinely inactive, tied and frozen parameters. / لا يُوثَّق الجيل إلا إذا كان نموذج الاستئناف FP32 وتصدير الوزن FP16 منتهيين ومتساويين تمامًا مع تطابق المفاتيح والأشكال؛ ويُتحقق من سجل الإكمال المرشح مقابل نقطة التوقف المختارة تحت القفل قبل استبدال السجل الصالح. ويتحقق استئناف منتصف الجولة من حالة RNG وإعدادات مجموعات المُحسِّن وعزوم AdamW قبل التطبيق، مع التمييز بين المعاملات النشطة والخاملة فعلًا والمربوطة والمجمّدة.
- Pretrain warm start and controls: `--from_weight` starts only from a certified completion record; a raw weight that predates records is imported read-only only with explicit `--allow_legacy_base 1` and an independently supplied `--legacy_base_sha256`, after strict finite tensor compatibility checks, without issuing a certificate or inferring an old tokenizer identity. Full resume cannot be combined with `--from_weight`, and `save_interval`, `log_interval`, `batch_size` and `accumulation_steps` must be positive in both trainers. / لا يبدأ `--from_weight` إلا من سجل إكمال موثّق؛ أما الوزن الخام الذي يسبق السجلات فلا يُستورد إلا للقراءة عبر `--allow_legacy_base 1` مع بصمة مستقلة `--legacy_base_sha256` وبعد فحص صارم للتوافق والقيم المنتهية، دون إصدار شهادة أو استنتاج هوية مجزّئ قديمة. ولا يجوز الجمع بين الاستئناف الكامل و`--from_weight`، ويجب أن تكون `save_interval` و`log_interval` و`batch_size` و`accumulation_steps` موجبة في المدربين.
- Continuous wandb logging is supported (the same run is resumed automatically) / يدعم استمرارية سجل wandb باستئناف نفس التشغيل تلقائيًا

> Handy for long or unstable runs — an interruption will not lose your progress / مفيد للتدريب الطويل أو غير المستقر، فلا يضيع التقدم عند الانقطاع

</details>

<details>
<summary>📋 Managed sessions, safe stop/resume and optional validation / الجلسات المُدارة والإيقاف الآمن والاستئناف والتحقق الاختياري</summary>

**English**
- Supported scope: local managed `pretrain` and `full_sft` runs only; managed multi-rank distributed runs and other trainers are not supported. Run from the repository root with the venv Python.
- Copyable PowerShell commands (tested syntax):

```powershell
venv\Scripts\python.exe scripts\training_session.py start --runs-root runs --stage pretrain --run-id demo-pre --data-path dataset\pretrain_real_arabic.jsonl
venv\Scripts\python.exe scripts\training_session.py watch demo-pre --runs-root runs
venv\Scripts\python.exe scripts\training_session.py pause demo-pre --runs-root runs
venv\Scripts\python.exe scripts\training_session.py resume demo-pre --runs-root runs
venv\Scripts\python.exe scripts\training_session.py save demo-pre --runs-root runs
venv\Scripts\python.exe scripts\training_session.py stop demo-pre --runs-root runs
venv\Scripts\python.exe scripts\training_session.py result demo-pre <request-id> --runs-root runs
venv\Scripts\python.exe scripts\training_session.py status demo-pre --runs-root runs
venv\Scripts\python.exe scripts\training_session.py start --runs-root runs --stage full_sft --run-id demo-sft --base-run demo-pre --data-path dataset\sft_real_arabic.jsonl
# Optional independent validation file (not the training file or dataset/eval_understanding.jsonl):
venv\Scripts\python.exe scripts\training_session.py start --runs-root runs --stage pretrain --run-id demo-val --data-path dataset\pretrain_real_arabic.jsonl --val-data-path dataset\my_independent_val.jsonl --eval-interval 500
```

- States and transitions: `running` ↔ `paused`, and `running`/`paused` → `stopped`/`completed`, plus `failed` and `interrupted`. Save, pause and stop requests are cooperative and confirmed at safe accumulation boundaries; a request at batch 3 of a four-batch group waits for batch 4 or the final partial batch.
- Control outcomes and deadlines: every blocking control command (`save`, `pause`, `stop`, in-memory `resume`) uses one bounded monotonic `--timeout` deadline. A transition and its attempt identity are persisted before an `applied` acknowledgement is written; `stop` reports `applied` only after the stopped status is durable and the previous writer released its lock, so an immediate explicit `resume` can proceed. Startup reports `ready: true` only with matching attempt, writer and live-lock evidence (or a published fast completion with `outcome: completed`); startup failure exits 1, and unresolved startup exits 13 with JSON `status: "unresolved"`, `unresolved: true` and the attempt id.
- Timeouts and retrieval: an unresolved blocking command exits 13 with machine-readable JSON (`status: "unresolved"`, `unresolved: true`, `attempt_id`/`target_attempt`, `request_id`, `ack_status`, `retrieve`). A timeout never cancels the queued request; fetch its eventual outcome without issuing a second action via `result <run-id> <request-id>` (exit 0 applied, 1 rejected/error, 13 still unresolved, 2 unknown/conflict), even after the run stopped. Reusing a request ID is idempotent for the same run, command and attempt and is refused for a conflict. An explicit `resume --request-id` binds the run, the resume command and the original restart attempt and is durably reserved before a replacement process starts; retries and `result` resolve that recorded outcome (or live-start evidence) without spawning another worker or claiming a stopped run is live, even after a timeout or a later stop, while conflicting or malformed IDs are refused before any state change or process start. A pre-launch failure before any child process starts persists a terminal error for the original ID and attempt (exit 1, zero child starts, no re-execution on retry), while an uncertain post-spawn start stays unresolved. Startup readiness, pre-ready failure and fast completion are settled durably by the worker at that lifecycle event even if the CLI already timed out, and a later stop, failure or attempt never rewrites that historical outcome; current run state stays separate.
- Admission deadline: one absolute monotonic `--timeout` deadline is carried through lock contention, admission, duplicate-ID resolution and acknowledgement waits; lock waits and retry sleeps are bounded by the remaining time. The admission point is immediately before the first irreversible publication of a new request or reservation: after lock acquisition, possibly slow status reads, outstanding-count scans and directory preparation, the deadline is rechecked immediately before writing. If it expired before publication with no matching prior admission, the command exits 14 with JSON `status: "expired_before_admission"`, `admitted: false`, `queued: false`, no `retrieve` and no cancellation claim; nothing is queued and no delayed action or worker start happens. A retained or concurrently admitted matching ID returns its recorded request/outcome or pending evidence, while a conflicting command or retained restart binding is refused as a conflict rather than reported as an empty expiry. Once a request or reservation is published it is preserved and finishes safely; it is never cancelled or turned into a false 14, and OS calls already underway are not claimed to be hard real-time. A request already admitted keeps the exit-13 unresolved contract with actual request ID, attempt and retrieval (including any custom `--runs-root`). `--timeout 0` leaves no admission budget for a new request but still resolves retained IDs; non-finite timeout values are refused with exit 2.
- Control queue retention and precedence: at most 64 outstanding non-stop requests are admitted; `stop` is always accepted under pressure and an additional non-stop request is refused with exit 2. Only settled request/terminal-ack pairs beyond the newest 128 are pruned (oldest first); unread requests, unresolved acknowledgements and in-flight temporary writes are never pruned, and evicted settled request IDs are no longer replayable. Duplicate IDs are bound to the run, command and target attempt: a retained duplicate returns its stored outcome without acting again, a conflicting reuse is refused, and commands addressed to an old attempt are rejected as stale and never replayed by a new writer. When `stop` competes with `save`/`resume` before one poll (including while paused), stop wins: pending saves settle against the verified generation, the superseded resume is rejected, and requests that arrive during shutdown or failure are settled as rejected/error instead of left pending.
- Paused versus stopped: a paused run keeps its process, writer lock, memory and GPU allocated while waiting at the boundary, and `resume` continues that live process in memory. A stopped or interrupted run has no live writer and releases memory, GPU and the writer lock; `resume` starts a fresh process only on explicit command from the last verified committed generation, validates run identity, generation, bindings, data, tokenizer, validation identity, optimizer, scaler and RNG, and continues at the next unprocessed batch.
- Recovery limits: a completed run refuses resume, a second live writer is refused, and `status.json` is not checkpoint authority; a generation committed just before a status update is reconciled on restart. On a failed save the run is marked `failed` and the previous verified generation stays authoritative; fix the cause, then resume explicitly. Abandoned work is never reported as durable progress, and automatic rollback is refused.
- Optional validation: validation is never split automatically from training data, and the final `dataset/eval_understanding.jsonl` benchmark must not be used for tuning. Reject the training file itself, identical content, known held-out test inputs and exact overlap; overlap checks only compare exact normalized text/instruction/response/turn matches, so paraphrases and cross-file duplicates outside the compared files are not detected. Validation data identity and settings are frozen and must stay consistent across restart. Evaluations are scheduled by one shared epoch-local rule: interval multiples are due points and run at the first accumulation-safe boundary at or after them (coalescing multiple due points reached before one boundary), reconstructed from the resumed epoch and completed batch; forced saves never shift the schedule, `--eval-interval 0` means the final plan boundary only, and the final plan boundary always evaluates exactly once when validation is enabled, using deterministic preprocessing, eval mode and no gradients.
- Loss definitions: total causal cross-entropy is summed over shifted targets and divided by the count of valid shifted targets excluding `-100`; genuine end tokens are preserved even when padding shares their ID (masking uses label positions), SFT measures assistant targets only, and MoE auxiliary loss stays separate. Zero valid targets raise an explicit error. Training loss is the optimizer objective on training batches; validation loss is the independent held-out metric. Without `--val-data-path`, validation is reported unavailable and no validation curve is fabricated; `metrics.jsonl` records validation points only when an evaluation actually ran.

**العربية**
- النطاق المدعوم: تشغيلا `pretrain` و`full_sft` المحليان المُداران فقط؛ التشغيل الموزّع متعدد الرتب والمدربات الأخرى غير مدعومة. نفّذ من جذر المستودع باستخدام بايثون البيئة الافتراضية.
- الحالات والانتقالات: `running` ↔ `paused` ثم `stopped`/`completed`، إضافة إلى `failed` و`interrupted`. طلبات الحفظ والإيقاف المؤقت والإيقاف نهائية تعاونية وتُثبَّت عند حدود التجميع الآمنة؛ فالطلب عند الدفعة 3 من مجموعة من أربع دفعات ينتظر الدفعة 4 أو الدفعة الأخيرة الجزئية.
- نتائج التحكم والمهل: كل أمر تحكم حاجب (`save` و`pause` و`stop` و`resume` داخل الذاكرة) يستخدم مهلة زمنية واحدة محدودة (`--timeout`) بساعة رتيبة. يُثبَّت الانتقال وهوية المحاولة قبل كتابة إقرار `applied`؛ ولا يُبلَّغ `stop` بحالة `applied` إلا بعد تثبيت حالة `stopped` وتحرير الكاتب السابق لقفله، لذا يمكن لـ `resume` الصريح أن يبدأ فورًا. لا يُبلَّغ بدء التشغيل بـ `ready: true` إلا بدليل مطابق للمحاولة والكاتب والقفل الحي (أو إكمال سريع منشور بنتيجة `outcome: completed`)؛ وفشل البدء يخرج بالرمز 1، والبدء غير المحسوم يخرج بالرمز 13 مع JSON يحمل `status: "unresolved"` و`unresolved: true` ومعرّف المحاولة.
- المهلة واسترجاع النتيجة: الأمر الحاجب غير المحسوم يخرج بالرمز 13 مع JSON آلي (`status: "unresolved"` و`unresolved: true` و`attempt_id`/`target_attempt` و`request_id` و`ack_status` و`retrieve`). لا تُلغي المهلة الطلب المُرتَّب؛ واسترجع نتيجته النهائية دون إعادة إرسال الأمر عبر `result <run-id> <request-id>` (الرمز 0 عند التطبيق، و1 عند الرفض/الخطأ، و13 ما زال غير محسوم، و2 عند عدم المعرفة/التعارض)، حتى بعد توقف التشغيل. إعادة استخدام معرّف الطلب لم نفس التشغيل والأمر والمحاولة آمنة ومتكررة، وتُرفض عند التعارض. ويربط `resume --request-id` الصريح التشغيل وأمر الاستئناف ومحاولة إعادة التشغيل الأصلية ويُحجَز بشكل دائم قبل بدء العملية البديلة؛ لذا تحلّ الإعادات و`result` النتيجة المسجّلة (أو دليل البدء الحي) دون بدء عامل آخر ودون الادعاء بأن تشغيلًا متوقفًا ما زال حيًا، حتى بعد انتهاء المهلة أو توقف لاحق، بينما تُرفض المعرّفات المتعارضة أو غير الصالحة قبل أي تغيير في الحالة أو بدء عملية. وعند فشل الإطلاق قبل بدء أي عملية ابن تُثبَّت حالة خطأ نهائية للمعرّف والمحاولة الأصليين (الرمز 1، دون بدء أي عملية ابن ودون إعادة تنفيذ عند الإعادة)، بينما يبقى البدء غير المحسوم بعد إنشاء العملية غير محسوم. وتُسوّى جهوزية البدء والفشل قبل الجهوزية والإكمال السريع بشكل دائم من العامل عند حدث دورة الحياة ذلك حتى لو انتهت مهلة سطر الأوامر، ولا يعيد توقف أو فشل أو محاولة لاحقة كتابة النتيجة التاريخية؛ وتبقى حالة التشغيل الحالية منفصلة.
- مهلة القبول: تُحمَل مهلة `--timeout` الرتيبة المطلقة الواحدة عبر تنافس الأقفال والقبول وحلّ المعرّفات المتكرّرة وانتظار الإقرارات؛ وتُحدَّد انتظارات الأقفال ونومات إعادة المحاولة بالوقت المتبقي. نقطة القبول هي ما قبل أول نشر غير قابل للعكس لطلب جديد أو حجز جديد مباشرةً: بعد الحصول على القفل، وبعد قراءات الحالة والعدّ والفحوص وتجهيز المجلدات التي قد تكون بطيئة، تُعاد مراجعة المهلة مباشرةً قبل الكتابة. إذا انتهت قبل النشر ودون قبول مطابق سابق خرج الأمر بالرمز 14 مع JSON يحمل `status: "expired_before_admission"` و`admitted: false` و`queued: false` ودون `retrieve` ودون ادعاء إلغاء؛ فلا يُرتَّب شيء ولا يُنفَّذ إجراء مؤجَّل ولا يبدأ عامل. أما المعرّف المطابق المحفوظ أو المقبول بالتزامن فيعيد طلبه أو نتيجته أو دليله المعلّق، بينما يُرفض الأمر المتعارض أو حجز إعادة التشغيل المحفوظ كتعارض لا كأنه مهلة فارغة. وبعد نشر الطلب أو الحجز يبقى محفوظًا ويكتمل بأمان؛ ولا يُلغى أبدًا ولا يُقلب إلى 14 كاذبة، ولا يُدَّعى ضمان زمن حقيقي حاسم لاستدعاءات نظام جارية. أما الطلب المقبول فيحتفظ بعقد الرمز 13 غير المحسوم مع معرّف الطلب والمحاولة الفعليين والاسترجاع (بما فيه أي `--runs-root` مخصّص). تعني `--timeout 0` عدم توفّر أي ميزانية قبول لطلب جديد مع بقاء حلّ المعرّفات المحفوظة؛ وتُرفض قيم المهلة غير المتناهية بالرمز 2.
- الاحتفاظ بقناة التحكم وأولوية الأوامر: يُقبل حد أقصى 64 طلبًا معلّقًا غير توقف؛ ويُقبل `stop` دائمًا تحت الضغط ويُرفض أي طلب إضافي غير توقف بالرمز 2. لا يُشذَّب من السجل إلا أزواج الطلب/الإقرار النهائي المستقرّة الأقدم بعد أحدث 128 زوجًا؛ فلا تُشذَّب أبدًا الطلبات غير المقروءة ولا الإقرارات غير المحسومة ولا الكتابات المؤقتة الجارية، ولا يمكن إعادة تشغيل معرّفات الطلبات المستقرّة المُزالة. تُربَط المعرّفات المتكرّرة بالتشغيل والأمر والمحاولة المستهدَفة: فالمعرّف المتكرّر المحفوظ يعيد نتيجته المخزّنة دون تنفيذ جديد، والتعارض يُرفض، والأوامر الموجّهة لمحاولة قديمة تُرفض كقديمة ولا يعيد كاتب جديد تشغيلها. وعند تنافس `stop` مع `save`/`resume` قبل استطلاع واحد (حتى أثناء الإيقاف المؤقت) يفوز `stop`: تُسوّى الحفظات المعلّقة على الجيل الموثّق، ويُرفض الاستئناف المتجاوَز، وتُسوّى الطلبات الواردة عند الإيقاف أو الفشل كرفض/خطأ بدل تركها معلّقة.
- الإيقاف المؤقت مقابل النهائي: التشغيل المؤقت يبقي العملية وقفل الكاتب والذاكرة وبطاقة الرسومات محجوزة أثناء الانتظار عند الحد، ويستأنف `resume` العملية الحية في الذاكرة. التشغيل النهائي أو المنقطع لا يبقي كاتبًا حيًا ويحرّر الذاكرة وبطاقة الرسومات وقفل الكاتب؛ ويبدأ `resume` عملية جديدة عند الطلب الصريح فقط من آخر جيل موثّق ومُلتزم، بعد التحقق من هوية التشغيل والجيل والارتباطات والبيانات والمجزّئ وهوية التحقق والمُحسِّن والمُقايِس وحالة العشوائية، ثم يكمل من الدفعة التالية غير المعالَجة.
- حدود الاسترداد: التشغيل المكتمل يرفض الاستئناف، ويُرفض الكاتب الحي الثاني، و`status.json` ليس مرجعية نقطة التوقف؛ ويُسوّى الجيل الملتزم قبل تحديث الحالة عند إعادة التشغيل. عند فشل الحفظ تُعلَّم الجلسة `failed` ويبقى الجيل الموثّق السابق مرجعًا؛ أصلح السبب ثم استأنف صراحةً. لا يُعرض العمل المهجور تقدمًا دائمًا، ويُرفض التراجع التلقائي.
- التحقق الاختياري: لا يُقسَّم التدريب تلقائيًا، ولا يُستخدم معيار `dataset/eval_understanding.jsonl` النهائي للضبط. يُرفض ملف التدريب نفسه والمحتوى المطابق ومدخلات الاختبار المحجوزة والتداخل التام؛ فحص التداخل يقارن التطابق التام بعد تطبيع النص/التعليمة/الرد/الدور فقط، لذا لا تُكتشف إعادة الصياغة والتكرارات خارج الملفات المقارنة. تُجمَّد هوية بيانات التحقق وإعداداته ويجب ثباتها عبر إعادة التشغيل. تُجدوَل التقييمات بقاعدة مشتركة واحدة محليّة لكل حقبة: مضاعفات الفاصل نقاط استحقاق تُنفَّذ عند أول حد تجميع آمن عندها أو بعده (مع دمج عدة نقاط استحقاق قبل حد واحد)، وتُعاد بنيتها من الحقبة المستأنفة والدفعة المكتملة؛ ولا تُزيح الحفظات القسرية الجدول، و`--eval-interval 0` تعني الحد النهائي للخطة فقط، والحد النهائي للخطة يقيّم دائمًا مرة واحدة بالضبط عند تفعيل التحقق، بمعالجة حتمية ووضع تقييم ودون تدرجات.
- تعريف الخسائر: تُجمع الخسارة السببية الإجمالية عبر الأهداف المُزاحة وتُقسم على عدد الأهداف المُزاحة الصالحة باستثناء `-100`؛ تُحفظ رموز النهاية الحقيقية حتى عند مشاركة الحشو لمعرّفها (التقنيع بالمواضع لا بالمعرّفات)، ويقيس SFT أهداف المساعد فقط، وتبقى خسارة MoE المساعدة منفصلة. الأهداف الصالحة الصفرية ترفع خطأً صريحًا. خسارة التدريب هي هدف المُحسِّن على دفعات التدريب، وخسارة التحقق مقياس مستقل محجوز. دون `--val-data-path` يُبلَّغ عن التحقق كغير متاح ولا يُختلق منحنى تحقق؛ ويسجّل `metrics.jsonl` نقاط التحقق فقط عند تنفيذ تقييم فعلي.

</details>

#### 2.1 Pretraining (required) / التدريب المسبق (مطلوب)

```bash
cd trainer && python train_pretrain.py
```

> After training you get `out/pretrain_*.pth` as the output weight (`*` is the model dimension, `768` by default) / بعد التدريب تحصل على out/pretrain_*.pth كوزن ناتج، حيث * يمثل بُعد النموذج وافتراضيًا 768

#### 2.2 Instruction fine-tuning (required) / ضبط التعليمات (مطلوب)

```bash
cd trainer && python train_full_sft.py
```

> After training you get `out/full_sft_*.pth` as the output weight (`full` means full-parameter fine-tuning) / بعد التدريب تحصل على out/full_sft_*.pth كوزن ناتج، وكلمة full تعني ضبط جميع المعاملات

#### 2.3 Test the trained model (optional) / اختبار النموذج المدرَّب (اختياري)

Make sure the `*.pth` files you want to test are located in the `./out/` directory. / تأكد من أن ملفات *.pth المراد اختبارها موجودة في مجلد `./out/`.

```bash
python eval_llm.py --weight full_sft
```

> `--weight` selects the weight-name prefix, e.g. `pretrain`, `full_sft`; for more parameters read `eval_llm.py` directly / يحدد --weight بادئة اسم الوزن مثل pretrain وfull_sft، ولمزيد من المعاملات راجع eval_llm.py

<details>
<summary>Note: other things to know / ملاحظات أخرى</summary>

1. All training scripts are native PyTorch implementations and support multi-GPU acceleration. / جميع سكريبتات التدريب مكتوبة بـ PyTorch الأصلي وتدعم التسريع متعدد البطاقات.

2. If your machine has `N (N > 1)` GPUs, start single-node `N`-GPU training (DDP, and it can extend to multi-node) like this: / إن كان جهازك يملك N بطاقة رسومية (N>1) فابدأ تدريب DDP على نفس الجهاز بالطريقة التالية، وهو يتمدّد إلى عدة أجهزة:

```bash
torchrun --nproc_per_node N train_xxx.py
```

3. You can enable wandb to log the training process if needed. / يمكنك تفعيل wandb لتسجيل سير التدريب عند الحاجة.

```bash
... train_xxx.py --use_wandb
```
Direct WandB access is often unreliable, so Wameed-LLM defaults to [SwanLab](https://swanlab.cn/) for training visualisation; its API is basically compatible with WandB — usually replacing `import wandb` with `import swanlab as wandb` is enough and the other calls stay the same.  
غالبًا لا يمكن الوصول المباشر إلى WandB، لذلك يعتمد Wameed-LLM افتراضيًا على SwanLab لتصور التدريب، وواجهته متوافقة تقريبًا مع WandB؛ يكفي عادة استبدال import wandb بـ import swanlab as wandb دون تغيير بقية الاستدعاءات.

</details>

## Ⅲ 🧪 Evaluate and chat / التقييم والحوار

```powershell
# Back to the project root / عُد إلى جذر المشروع
cd ..

# Certified native chat weight; omitted dimensions are discovered from its record / وزن حوار أصلي موثّق وتُكتشف الأبعاد المحذوفة من سجله
python eval_llm.py --weight full_sft

# Pretraining/raw continuation uses an explicit task mode / الاستمرار الخام أو التدريب المسبق بوضع مهمة صريح
python eval_llm.py --weight pretrain_real --task_mode pretrain

# Longer context without re-training (YaRN extrapolation) / سياق أطول دون إعادة تدريب (استقراء YaRN)
python eval_llm.py --weight full_sft --inference_rope_scaling

# Local web chat interface / واجهة حوار ويب محلية
streamlit run .\scripts\web_demo.py

# OpenAI-compatible API server (discovers the certified full_sft record; chat-only) / خادم واجهة متوافقة مع OpenAI (يكتشف سجل full_sft الموثّق وللمحادثة فقط)
python .\scripts\serve_openai_api.py
```

> The CLI, OpenAI server, tool evaluator, understanding evaluator and WebUI discover one certified generation from its record instead of assuming 768, reject unverified chat models, and use the shared SFT-aligned prompt formatter with first-real-stop termination. `eval_understanding.py --score-only` remains model-free. / تكتشف الواجهات والخادم والمقيّمان سجلًا موثّقًا واحدًا بدل افتراض 768، وترفض نماذج المحادثة غير الموثّقة، وتستخدم منسّق المطالبات المشترك مع التوقف عند أول رمز نهاية حقيقي؛ ويبقى `eval_understanding.py --score-only` بلا نموذج.

---

# 📌 Data Introduction / مقدمة البيانات

## Ⅰ Tokenizer

A tokenizer can be roughly seen as the “dictionary” an LLM reads: it maps natural language to token ids and decodes token ids back into text; the project also ships `train_tokenizer.py` as a vocabulary-training example. Retraining the tokenizer is not recommended, because once the vocabulary and the splitting rules change, compatibility with the model weights, the data format, the inference API and the community ecosystem all drop, and the model spreads less easily. The tokenizer also affects per-token metrics such as PPL, so when comparing across tokenizers, BPB (Bits Per Byte) is usually more meaningful — see [this article](https://skeptric.com/perplexity/).
يمكن اعتبار الـ tokenizer بمثابة «قاموس» يستخدمه النموذج اللغوي: يحوّل اللغة الطبيعية إلى معرّفات رموز ويعيد فكّها إلى نص؛ ويوفّر المشروع أيضًا train_tokenizer.py كمثال لتدريب المفردات. لا يُنصح بإعادة تدريب المُرمِّز، لأن تغيير المفردات وقواعد التقطيع يُضعف توافق الأوزان وصيغة البيانات وواجهة الاستدلال ومنظومة المجتمع، كما يؤثر على مقاييس مثل PPL؛ لذلك يُعد BPB أنفع عند المقارنة بين المرمّزات.
For small models like Wameed-LLM the vocabulary size also directly drives the share of parameters in the embedding and output layers, so keeping the vocabulary slim is usually the better trade-off.
بالنسبة للنماذج الصغيرة مثل Wameed-LLM يؤثر حجم المفردات مباشرة على نسبة المعاملات في طبقتي التضمين والإخراج، لذا يبقى الاختيار الأنسب غالبًا هو مفردات مختصرة.

<details>
<summary>Tokenizer introduction / مقدمة عن المُرمِّز</summary>

The vocabulary sizes of several strong third-party tokenizers are compared below:

تُقارن فيما يلي أحجام مفردات عدة مرمّزات خارجية قوية:

<table>
  <tr><th>Tokenizer / المرمّز</th><th>Vocab size / حجم المفردات</th><th>Origin / المصدر</th></tr>
  <tr><td>Yi</td><td>64,000</td><td>01.AI (China / الصين)</td></tr>
  <tr><td>Qwen2</td><td>151,643</td><td>Alibaba Cloud (China / الصين)</td></tr>
  <tr><td>ChatGLM</td><td>151,329</td><td>Zhipu AI (China / الصين)</td></tr>
  <tr><td>Mistral</td><td>32,000</td><td>Mistral AI (France / فرنسا)</td></tr>
  <tr><td>Llama 3</td><td>128,000</td><td>Meta (USA / الولايات المتحدة)</td></tr>
  <tr><td>Wameed-LLM</td><td>8,192</td><td>Custom Arabic BPE / مخصص عربي</td></tr>
</table>

> To keep the vocabulary unambiguous and the overall size under control, the mainline uses only `wameed_tokenizer`; the `mistral_tokenizer` variant is no longer maintained. / لإبقاء المفردات واضحة وضبط الحجم الإجمالي، يستخدم الخط الرئيسي wameed_tokenizer فقط ولم يعد مُجزّئ mistral_tokenizer مدعومًا.

Although `wameed_tokenizer` has only `8192` entries and encodes less efficiently than large multilingual tokenizers such as `qwen2` or `glm`, it shrinks the embedding and output layers dramatically, which suits the size budget of small models like Wameed-LLM. In practice this tokenizer has not caused noticeable failures on rare words and stays stable enough to use, so the mainline keeps a single vocabulary instead of forked variants.

رغم أن wameed_tokenizer يملك 8192 مدخلًا فقط وأن كفاءته في الترميز أقل من المرمّزات متعددة اللغات الكبيرة مثل qwen2 وglm، فإنه يقلّص بشدة طبقتي التضمين والإخراج بما يناسب حجم نماذج Wameed-LLM الصغيرة. وعمليًا لم تُسبّب هذه المفردات فشلًا ملحوظًا في فك الكلمات النادرة وما زالت مستقرة، لذا يواصل الخط الرئيسي استخدام مفردات واحدة بدل فروع متعددة.

**Effective tokenizer identity.** Identity is computed from the loaded tokenizer, not from a filename or today's checkout: it includes the effective token/id mapping, added tokens, special ids, chat template and a deterministic canonical serialization of the backend (normalization, pre-tokenizer, vocabulary/merges and post-processor). Two tokenizers with identical vocabularies and ids but different merges or normalization therefore have different identities. Older v1 fingerprints are treated as identity mismatches and refused at resume, SFT base loading and runtime; they are never migrated, reinterpreted or inferred, and this checkout does not claim a verified historical tokenizer.<br>
**هوية المجزّئ الفعلي.** تُحسب الهوية من المجزّئ المحمّل لا من اسم ملف أو من مستودع اليوم، وتشمل خريطة الرموز والمعرّفات والرموز المضافة والمعرّفات الخاصة وقالب الحوار وتسلسلًا قياسيًا للخلفية (التطبيع والتقسيم المسبق والمفردات والدمج والمعالج اللاحق). لذلك يختلف مجزّئان لهما المفردات والمعرّفات نفسها لكن بدمج أو تطبيع مختلف. تُعدّ بصمات v1 القديمة غير مطابقة وتُرفض عند الاستئناف وتحميل قاعدة SFT والتشغيل، ولا تُهاجَر ولا تُعاد تفسيرها ولا تُستنتج، ولا تدّعي هذه النسخة التحقق من مجزّئ تاريخي.

</details>

## Ⅱ Pretrain data / بيانات التدريب المسبق

**Current corpus default.** The pretraining corpus used by the documented dense run and by `trainer/train_pretrain.py` is `dataset/pretrain_real_arabic.jsonl` (20 000 real Arabic paragraphs; see Project Structure). **Historical template files.** `pretrain_t2t.jsonl` and `pretrain_t2t_mini.jsonl` belong to the earlier Wameed-3 template plan: `pretrain_t2t_mini.jsonl` ships here for reference only and is not trained on, while `pretrain_t2t.jsonl` is not bundled.
**المتن الافتراضي الحالي.** متن التدريب المسبق المستخدم في الجولة الكثيفة الموثّقة وفي `trainer/train_pretrain.py` هو `dataset/pretrain_real_arabic.jsonl` (20000 فقرة عربية حقيقية؛ راجع هيكل المشروع). **ملفات القوالب التاريخية.** ينتمي `pretrain_t2t.jsonl` و`pretrain_t2t_mini.jsonl` إلى خطة Wameed-3 القالبية السابقة: يُرفَق `pretrain_t2t_mini.jsonl` هنا للمرجع فقط ولا يُدرَّب عليه، بينما `pretrain_t2t.jsonl` غير مضمّن.

The corpus uses the unified `text -> next token prediction` format, aiming to balance the following on modest compute:
يستخدم المتن تنسيق «نص ← توقع الرمز التالي» الموحّد ليساوي بين ما يلي بقدرة حوسبة محدودة:

- Text quality. / جودة النص.
- Length distribution. / توزيع الأطوال.
- Mixed Arabic–English ability. / القدرة على مزج العربية والإنجليزية.
- Template continuity with the later SFT / Tool Calling / RLAIF stages. / توافق القوالب مع مراحل SFT واستدعاء الأدوات وRLAIF لاحقًا.

Sources include, but are not limited to, general text corpora, cleaned dialogue corpora, distilled supplementary corpora and other public datasets; the mainline data goes through cleaning, deduplication, length control and format unification before training. Main sources: Arabic web crawls, Arabic instruction and dialogue corpora, and distilled supplementary sets.

تشمل المصادر مدوّنات النص العام وبيانات الحوار المنظمة وبيانات التقطير التكميلية ومجموعات عامة أخرى؛ تُنظَّف البيانات وتُزال منها التكرارات وتُضبط أطوالها وتُوحَّد صيغتها قبل التدريب. أبرز المصادر: مدوّنات الويب العربية ومجموعات التعليمات والحوار العربية ومجموعات التقطير.

Where:

- `pretrain_real_arabic.jsonl` is the current default real corpus used by the documented dense run. / مجموعة `pretrain_real_arabic.jsonl` هي المتن الحقيقي الافتراضي الحالي للجولة الكثيفة الموثّقة.
- `pretrain_t2t_mini.jsonl` is the historical template-built file kept for reference only; `train_pretrain.py` does not train on it. / مجموعة `pretrain_t2t_mini.jsonl` ملف قوالب تاريخي للمرجع فقط ولا يتدرب عليه `train_pretrain.py`.
- `pretrain_t2t.jsonl` is the historical template file named by the larger pipeline and is not bundled here. / مجموعة `pretrain_t2t.jsonl` ملف القوالب التاريخي للخط الأكبر وغير مضمّن هنا.

The file format is / صيغة الملف هي

```jsonl
{"text": "تشرق الشمس من الشرق وتغرب من الغرب بسبب دوران الأرض حول محورها."}
{"text": "تعلّم الآلة أحد فروع الذكاء الاصطناعي، ويعتمد على البيانات لاستخلاص الأنماط."}
{"text": "تُعدّ اللغة العربية من أكثر لغات العالم انتشارًا، وهي لغة رسمية في اثنين وعشرين بلدًا."}
```

## Ⅲ SFT data / بيانات الضبط الخاضع للإشراف

**Current SFT corpus default in this checkout.** The shipped real Arabic SFT files are `sft_real_arabic.jsonl`, `sft_wameed_brand.jsonl` and `sft_weather_qa.jsonl` (with their provenance files). No SFT run or chat checkpoint has been produced here, so the shipped data and trainer code are not SFT results. **Historical template files.** `sft_t2t.jsonl` and `sft_t2t_mini.jsonl` belong to the earlier Wameed-3 template plan; they are not bundled and are not the current corpus defaults.

**الافتراضي الحالي لبيانات SFT في هذه النسخة.** ملفات SFT العربية الحقيقية المضمَّنة هي `sft_real_arabic.jsonl` و`sft_wameed_brand.jsonl` و`sft_weather_qa.jsonl` مع ملفات مصدرها. لم تُنفَّذ هنا جولة ضبط ولا أُنتج وزن حوار، فوجود البيانات والشيفرة ليس نتيجة SFT. **ملفات القوالب التاريخية.** ينتمي `sft_t2t.jsonl` و`sft_t2t_mini.jsonl` إلى خطة Wameed-3 القالبية السابقة، وهما غير مضمّنين وليسا الافتراضي الحالي للمتن.

The earlier template plan stressed: / خطة القوالب السابقة كانت تؤكّد على:

- One shared template; / قالب موحّد.
- Mixed training that fits dialogue + thinking tags + Tool Calling; / تدريب مشترك يناسب الحوار ووسوم التفكير واستدعاء الأدوات.
- Fewer preprocessing forks, so reproduction is cheaper. / تقليل فروع معالجة البيانات ليكون إعادة الإنتاج أرخص.

Its sources include, but are not limited to, high-quality instruction-following data, public dialogue data and model-distilled synthetic data; before entering the `t2t` mainline everything is converted into the multi-turn dialogue format used by this repository. The template mainline (which is not bundled here) is described as mixing in synthetic `tool call` and `reasoning` samples produced from a distilled model. The SFT files that do ship (`sft_real_arabic.jsonl`, `sft_wameed_brand.jsonl`, `sft_weather_qa.jsonl`) carry their own provenance rows. Key community sources: Arabic instruction corpora and distillation-generated dialogue sets. The full data provenance and processing chain are documented alongside each dataset.

تشمل مصادرها بيانات تعليمات عالية الجودة وحوارات عامة وبيانات مولّدة بالتقطير؛ وتُحوَّل كلها إلى صيغة الحوار متعدد الأدوار المستخدمة في هذا المستودع قبل دخول الخط الرئيسي t2t. ويُوصف الخط الرئيسي القالبي (غير المضمَّن هنا) بأنه يمزج عيّنات tool call وreasoning اصطناعية مولّدة من نموذج مُقطَّر. أما ملفات SFT المضمَّنة (sft_real_arabic.jsonl وsft_wameed_brand.jsonl وsft_weather_qa.jsonl) فلها صفوف مصدر خاصة بها. وأبرز مصادر المجتمع: مجموعات تعليمات عربية ومجموعات حوار مولّدة بالتقطير. ويوثَّق مصدر البيانات وسلسلة المعالجة مع كل مجموعة.

Where:

- `sft_real_arabic.jsonl`: shipped real Arabic SFT data; suited to the SFT stage, with its own `.provenance.jsonl`. / بيانات SFT العربية الحقيقية المضمَّنة ومناسبة لمرحلة الضبط مع ملف مصدرها.
- `sft_wameed_brand.jsonl` and `sft_weather_qa.jsonl`: shipped small SFT sets (the weather set includes tool-call samples), each with provenance rows. / مجموعتا SFT صغيرتان مضمَّنتان (وتحوي مجموعة الطقس عيّنات استدعاء أدوات) ولكل منهما صفوف مصدر.
- `sft_t2t_mini.jsonl`: historical template SFT file (with some Tool Call samples) for the earlier plan, not bundled. / ملف SFT قوالب تاريخي (فيه عيّنات Tool Call) للخطة السابقة وغير مضمّن.
- `sft_t2t.jsonl`: historical template SFT file for full reproduction of the template plan, not bundled. / ملف SFT قوالب تاريخي لإعادة إنتاج خطة القوالب كاملة وغير مضمّن.
- `toolcall` ability is already merged into the mainline SFT data. / قدرة استدعاء الأدوات مدمجة بالفعل في بيانات SFT الرئيسية.

All SFT files use the same format (covering dialogue data and Tool Use data) / جميع ملفات SFT بنفس الصيغة (وتشمل بيانات الحوار واستخدام الأدوات)

```jsonl
{
    "conversations": [
        {"role": "user", "content": "مرحبًا"},
        {"role": "assistant", "content": "مرحبًا!"},
        {"role": "user", "content": "إلى اللقاء"},
        {"role": "assistant", "content": "إلى اللقاء!"}
    ]
}
{
    "conversations": [
        {"role": "system", "content": "# Tools ...", "tools": "[...]"},
        {"role": "user", "content": "ترجم عبارة «مرحبًا بالعالم» إلى الإنجليزية"},
        {"role": "assistant", "content": "", "tool_calls": "[{\"name\":\"translate_text\",\"arguments\":{\"text\":\"مرحبًا بالعالم\",\"target_language\":\"english\"}}]"},
        {"role": "tool", "content": "{\"translated_text\":\"Hello World\"}"},
        {"role": "assistant", "content": "Hello World"}
    ]
}
```

## Ⅳ RL data / بيانات التعلم المعزز

The current mainline RL data of `Wameed-LLM` is `dpo.jsonl`, sampled from [DPO-En-Zh-20k](https://huggingface.co/datasets/llamafactory/DPO-En-Zh-20k).  
بيانات RL الحالية في الخط الرئيسي هي dpo.jsonl، وقد أُخذت بالعَيّنة من مجموعة DPO-En-Zh-20k.

The mainline reassembles these samples into the preference-learning format used by this repository, for the reward-model or preference-optimisation stage; `chosen` is the preferred answer and `rejected` the weaker one.  
يُعاد تنظيم هذه العيّنات في صيغة تعلّم التفضيلات المستخدمة في المستودع لمرحلة نموذج المكافأة أو تحسين التفضيلات؛ حيث chosen هي الإجابة المفضّلة وrejected هي الأضعف.

The `dpo.jsonl` format is / صيغة dpo.jsonl هي

```json
{
  "chosen": [
    {"content": "Q", "role": "user"}, 
    {"content": "good answer", "role": "assistant"}
  ], 
  "rejected": [
    {"content": "Q", "role": "user"}, 
    {"content": "bad answer", "role": "assistant"}
  ]
}
```

Besides that, the other RL files keep the SFT format: they are usually filtered from the SFT data by total length and number of turns, with the last `assistant` slot left empty so the rollout stage can continue it.  
أما بقية ملفات RL فتبقى بنفس صيغة SFT، وعادة تُنتقى من بيانات SFT حسب الطول الإجمالي وعدد الأدوار، ويُترك موضع assistant الأخير فارغًا ليُكملها مرحلة rollout.

## Ⅴ Wameed-LLM training datasets / مجموعات بيانات تدريب Wameed-LLM

> [!NOTE]
> The real Arabic pretraining/SFT corpus used by the documented run is already prepared in `./dataset/`, so you do not have to preprocess it yourself. The larger template and RL corpora named below are described for the pipeline but are not bundled.<br>
> مجموعة التدريب والضبط العربية الحقيقية المستخدمة في الجولة الموثّقة جاهزة بالفعل في مجلد dataset، فلا حاجة لمعالجتها بنفسك؛ أما مجموعات القوالب والتعلم المعزز الأكبر المذكورة أدناه فموصوفة لسلسلة التدريب وغير مضمّنة في النسخة.

> Keep only the files your stage requires. / اكتفِ بالملفات التي تحتاجها مرحلتك.

The dataset files that ship live in the `./dataset/` directory:<br>
الملفات الموجودة فعليًا في مجلد dataset هي:

```bash
./dataset/
├── pretrain_real_arabic.jsonl   # 20 000 real Arabic paragraphs, default pretraining corpus
├── sft_real_arabic.jsonl        # Arabic SFT conversations (with .provenance.jsonl)
├── sft_wameed_brand.jsonl       # small brand-fact SFT set
├── sft_weather_qa.jsonl         # weather/tool-call QA SFT samples
├── eval_understanding.jsonl     # held-out evaluation prompts (with .provenance.jsonl)
└── pretrain_t2t_mini.jsonl      # earlier template-built samples, reference only (not trained on)
```

The larger stage corpora referenced by the pipeline code (`pretrain_t2t.jsonl`, `sft_t2t.jsonl`, `sft_t2t_mini.jsonl`, `dpo.jsonl`, `rlaif.jsonl`, `agent_rl.jsonl`, `agent_rl_math.jsonl`) are not bundled in this checkout and no download for them is offered here; the file names and formats below document what each trainer expects. The only corpus actually used for the documented run is `pretrain_real_arabic.jsonl`.

<details>
<summary>Note: short introduction of each dataset / ملاحظات: تعريف كل مجموعة بيانات</summary>

* `agent_rl.jsonl` -- mainline Agentic RL training data, used by `train_agent.py` for multi-turn Tool-Use / CISPO / GRPO training / بيانات التدريب الرئيسية لتدريب الوكيل بالتعزيز، تُستخدم في train_agent.py للتدريب متعدد الأدوار على استخدام الأدوات مع CISPO / GRPO
* `agent_rl_math.jsonl` -- pure-math supplement for Agentic RL, suited to multi-turn reasoning / tool use with a final verifiable target (used for RLVR) / بيانات رياضية إضافية لتدريب الوكيل، تناسب الاستدلال متعدد الأدوار مع هدف نهائي قابل للتحقق (تُستخدم لـ RLVR)
* `dpo.jsonl` -- preference data for the RLHF stage (DPO) / بيانات التفضيل لمرحلة RLHF (DPO)
* `pretrain_t2t_mini` -- lightweight template pretraining data from the earlier stage, kept for reference only; the documented dense run does not train on it / بيانات قوالب تدريب مسبق خفيفة تُحفظ للمرجع فقط، والجولة الكثيفة الموثّقة لا تُدرَّب عليها
* `pretrain_t2t` -- full template pretraining data for the larger reference presets (not bundled) / بيانات تدريب مسبق بالقوالب الخط الرئيسي للإعدادات المرجعية الأكبر (غير مضمّنة)
* `rlaif.jsonl` -- RLAIF dataset used to train PPO / GRPO / CISPO and similar RL algorithms (not bundled) / مجموعة بيانات RLAIF تُستخدم لتدريب خوارزميات PPO وGRPO وCISPO (غير مضمّنة)
* `sft_t2t_mini.jsonl` -- lightweight template SFT data with some Tool Call samples (not bundled) / بيانات SFT قوالب خفيفة تحوي عينات Tool Call (غير مضمّنة)
* `sft_t2t.jsonl` -- mainline template SFT data for a full reproduction, also mixed with Tool Call samples (not bundled) / بيانات SFT قوالب رئيسية لإعادة الإنتاج الكاملة وتحوي كذلك عينات Tool Call (غير مضمّنة)

The dense experiment in this checkout was trained with `--max_seq_len 340` on `pretrain_real_arabic.jsonl`; the `max_seq_len` values below are only rough per-dataset estimates for the larger reference configurations.

The training parameter `max_seq_len` currently means a token length, not an absolute character count.  
المعامل max_seq_len يشير حاليًا إلى طول بالرموز وليس عدد أحرف مطلقًا.
This project's tokenizer gives roughly `3.46 characters/token` on the real Arabic corpus and `4~5 characters/token` on pure English; the ratio fluctuates with the data distribution.<br>
يعطي المُرمِّز نحو 3.46 حرف لكل رمز على المتن العربي الحقيقي و4~5 حرف في الإنجليزية، وتتفاوت النسبة حسب توزيع البيانات.
For the “max length” written in the dataset names, characters are meant; a 100-character string converts roughly to `100/3.46≈29` tokens.<br>
أما «أقصى طول» في أسماء المجموعات فهو بالأحرف؛ فعينة من 100 حرف تعادل تقريبًا 29 رمزًا.

For example: / أمثلة:

* Arabic: a word such as `مستشفى` is usually split into several sub-word tokens, so Arabic needs more tokens per word than English; / عربية: الكلمة مثل `مستشفى` تُقسَّم غالبًا إلى عدة رموز فرعية، لذا يبقى عدد الرموز لكل كلمة عربية أعلى من الإنجليزية;
* English: `The sun sets in the west` (24 characters) may be split into 6 tokens: [`The `,`sun `,`sets `,`in `,`the`,`west`] / إنجليزية: عبارة من 24 حرفًا قد تُقسَّم إلى 6 رموز

The “recommended settings” give a rough estimate of the maximum token length for each dataset.  
تعطي «الإعدادات الموصى بها» تقديرًا تقريبيًا لأقصى طول بالرموز لكل مجموعة.
Keep in mind that `max_seq_len` can be tuned aggressively, conservatively or in between, because neither a larger nor a smaller value avoids side effects: some samples become shorter than `max_seq_len` and waste compute on padding, others are longer and get truncated semantically.
اعلم أن max_seq_len قابل للضبط بعدوانية أو بحذر أو بتوازن، فكلٌّ من تكبيره وتصغيره له آثار جانبية: بعض العينات تصير أقصر من الحد فتُهدر الحوسبة في الحشو، وأخرى تُبتَر في المعنى.

Just find the balance between compute efficiency and semantic completeness.  
فقط ابحث عن التوازن بين كفاءة الحوسبة وكمال المعنى.

</details>

> Sketch of the Wameed-LLM mainline training-data composition and recommended combinations  
> رسم توضيحي لتركيب بيانات تدريب الخط الرئيسي في Wameed-LLM والتوليفات الموصى بها

<details>
<summary>Notes & recommended training plan / ملاحظات وخطة التدريب الموصى بها</summary>

> The plan below is generic pipeline guidance for the larger reference configurations; the corpora it names are not bundled and none of these combinations has been run to a released chat/`Zero` checkpoint in this checkout. / الخطة أدناه إرشادات عامة لسلسلة التدريب للإعدادات المرجعية الأكبر؛ المتون المذكورة غير مضمَّنة، ولم تُنفَّذ أيٌّ من هذه التوليفات حتى وزن حوار/Zero منشور في هذه النسخة.

* For `wameed-3` the mainline recommends the staged combination `pretrain_t2t` + `sft_t2t` + `rlaif/agent_rl`. / للخط الرئيسي wameed-3 يُنصح بالتدريب المرحلي pretrain_t2t + sft_t2t + rlaif/agent_rl.

* To get a Zero model from scratch as fast as possible, use `pretrain_t2t_mini.jsonl` + `sft_t2t_mini.jsonl`. / للحصول على نموذج Zero من الصفر بأسرع وقت استخدم pretrain_t2t_mini.jsonl + sft_t2t_mini.jsonl.

* Friends with some compute budget or who care about quality are recommended to reproduce `wameed-3` fully; those with a single GPU or who mainly want a fast reproduction are strongly advised to use the mini combination. / من يملك قدرة حوسبة أو يهتم بالجودة يُنصح بإعادة إنتاج wameed-3 كاملة، ومن يملك بطاقة واحدة أو يريد سرعة إعادة الإنتاج يُنصح بقوة بالتوليفة المصغّرة.

* `sft_t2t / sft_t2t_mini` already contain Tool Call data, so a separate supervised Tool-Calling round is usually unnecessary. / تحتوي sft_t2t / sft_t2t_mini بالفعل على بيانات Tool Call لذا لا حاجة غالبًا لجولة ضبط مستقلة لاستدعاء الأدوات.

</details>

# 📌 Model / النموذج

## Architecture / البنية

`wameed-3` Dense uses a Transformer decoder-only structure whose configuration follows mainstream Transformers conventions, making conversion to `transformers / llama.cpp / vllm` easy:<br>
يستخدم wameed-3 Dense بنية Transformer فكالتشفير فقط، وتسير إعداداتها وفق الأعراف الشائعة في منظومة Transformers ليسهل تحويلها إلى الأنظمة الخارجية.

* Pre-Norm with RMSNorm. / Pre-Norm مع RMSNorm.
* SwiGLU activation. / تفعيل SwiGLU.
* RoPE rotary positional encoding with YaRN extrapolation support. / ترميز مواضع دوّار RoPE مع دعم استقراء YaRN.
* `q_heads=8`, `kv_heads=4`, `max_position_embeddings=32768`, `rope_theta=1e6`. / قيم المعاملات كما هو موضح.

`wameed-3-moe` extends the same structure with MoE feed-forward layers using a standard multi-expert configuration (shared expert removed).  
يمتد wameed-3-moe بنفس البنية مع طبقات MoE وبتخطيط خبراء معتاد بعد إزالة الخبير المشترك.

* The current default is `4 experts / top-1 routing`, gaining more capacity for fewer activated parameters. / الإعداد الافتراضي الحالي 4 خبراء / توجيه top-1 للحصول على سعة أكبر بمعاملات مُفعّلة أقل.
* Adding more experts usually makes real runtimes far slower than a dense model of the same size, which looks counter-intuitive next to “MoE is faster for inference”; it is natural, though, because training buckets tokens per expert and runs a forward pass for each bucket, so the kernel launch and scheduling overhead of native training grows sharply. It needs MoE kernel-fused libraries such as Triton-based custom kernels, `DeepSpeed-MoE` or `Megatron-LM` to be optimised. This project still wants to keep native PyTorch generality, so the design is a practical compromise: with the current implementation the sweet spot `4 experts / top-1` is only about `50%` slower than the dense model.
* زيادة الخبراء تجعل الزمن الفعلي غالبًا أعلى بكثير من نموذج كثيف بنفس الحجم، وهو ما يبدو غريبًا بجانب أن «MoE أسرع في الاستدلال»؛ والسبب أن التدريب يوزّع الرموز على الخبراء ثم يمرّ على كلٍّ منها، فتقفز تكلفة بدء النواة وجدولتها في PyTorch الأصلي. تحتاج إلى مكتبات تدعم دمج نواة MoE مثل نوى Triton المخصصة وDeepSpeed-MoE وMegatron-LM لتحصين ذلك. ومع ذلك يحتفظ المشروع بعمومية PyTorch الأصلي، فكان الحل وسطًا عمليًا: إعداد 4 خبراء / top-1 أبطأ بنحو 50% فقط من النموذج الكثيف.

Structure of the `wameed-3` series: / بنية سلسلة wameed-3 كما في الشكل:

To modify the model configuration see [./model/model_wameed.py](./model/model_wameed.py). The table lists the larger **reference presets / script defaults** (`WameedConfig` and the `--hidden_size`/`--num_hidden_layers` defaults), **not** the small dense run actually trained in this checkout:<br>
لتعديل إعدادات النموذج راجع model/model_wameed.py؛ يوضح الجدول الإعدادات المرجعية الأكبر والقيم الافتراضية للسكريبتات (في WameedConfig ومعاملَي --hidden_size و--num_hidden_layers)، وهو لا يصف الجولة الكثيفة الصغيرة المدرَّبة فعليًا في هذه النسخة:

| Model Name / اسم النموذج | params / المعاملات | len_vocab / المفردات | max_pos | rope_theta | n_layers / الطبقات | d_model | kv_heads | q_heads | note / ملاحظة |
|------------|--------|-----------|---------|------------|----------|---------|----------|---------|------|
| wameed-3 | 64M | 6400 | 32768 | 1e6 | 8 | 768 | 4 | 8 | Dense / كثيف |
| wameed-3-moe | 198M-A64M | 6400 | 32768 | 1e6 | 8 | 768 | 4 | 8 | 4 experts / top-1 / أربعة خبراء |

The dense experiment documented in the Project Structure section is smaller than these presets: `--hidden_size 384 --num_hidden_layers 6`, an 8 192-entry vocabulary read from `dataset/wameed_tokenizer.json`, a 340-token training window and about 14.2 M parameters. The `len_vocab` column shows only the legacy `WameedConfig` fallback (6400); at run time the real size always comes from the tokenizer. No public download or published weight is provided for the presets above. / التجربة الكثيفة الموثّقة في قسم هيكل المشروع أصغر من هذه الإعدادات: hidden_size 384 وnum_hidden_layers 6 ومعجم من 8192 رمزًا يُقرأ من dataset/wameed_tokenizer.json ونافذة 340 رمزًا ونحو 14.2 مليون مُعامل. عمود len_vocab لا يوضح سوى الافتراضي القديم في WameedConfig (6400)، أما الحجم الفعلي فيُقرأ دائمًا من المجزّئ وقت التشغيل. ولا يُوفَّر تنزيل عام ولا أوزان منشورة للإعدادات أعلاه.

Smaller widths such as `d_model=512` or `640`, and deeper layouts with more layers, are also reachable through the `--hidden_size` and `--num_hidden_layers` arguments of every training script. / كما يمكن استخدام عروض أصغر مثل d_model=512 أو 640 وتخطيطات أعمق عبر المعاملين --hidden_size و--num_hidden_layers في كل سكربت تدريب.

## Model configuration / إعداد النموذج

About the parameter configuration of LLMs, [MobileLLM](https://arxiv.org/pdf/2402.14905) provides a very representative systematic study of small models. For hundred-million-scale models like Wameed-LLM, the trade-off between `d_model` and `n_layers` is not only a parameter-allocation question; it also directly affects training stability and final quality.  
أما إعداد معاملات النماذج اللغوية فقد درست MobileLLM النماذج الصغيرة دراسة منهجية ممثلة جدًا؛ وبالنسبة لنماذج بمئات الملايين مثل Wameed-LLM فإن المفاضلة بين d_model وn_layers ليست مجرد توزيع معاملات بل تؤثر مباشرة على استقرار التدريب والنتيجة النهائية.

The `WameedConfig` default is `dim=768, n_layers=8`, an engineering compromise for the larger presets: a shallower network trains faster while `dim` is not so small as to cause mode collapse. The dense experiment actually documented in this checkout instead uses `dim=384, n_layers=6`, which fits comfortably on a CPU.<br>
الإعداد الافتراضي في WameedConfig هو dim=768 وn_layers=8 وهو حل وسط هندسي للإعدادات الأكبر: شبكات أضيق تتدرب أسرع مع بُعد لا يصغر حتى يسبب انهيار الأنماط؛ أما التجربة الكثيفة الموثّقة فعليًا في هذه النسخة فتستخدم dim=384 وn_layers=6 التي تعمل بسهولة على المعالج.

<details>
<summary>See the detailed explanation / اقرأ الشرح التفصيلي</summary>

Scaling Laws often behave differently for small models than for large ones. The core parameters that decide the scale of a Transformer are mainly `d_model` and `n_layers`:  
غالبًا ما تتصرف قوانين التوسع في النماذج الصغيرة بشكل مختلف عن الكبيرة؛ وأهم العاملين في حجم معاملات Transformer هما d_model وn_layers:

* `d_model`↑ + `n_layers`↓ -> short and wide / نموذج قصير عريض
* `d_model`↓ + `n_layers`↑ -> tall and narrow / نموذج طويل ضيّق

Classical Scaling Laws stress the decisive role of data volume, parameter count and training steps and tend to downplay architectural differences; in the small-model regime this conclusion does not always hold.
تركّز قوانين التوسع الكلاسيكية على حجم البيانات وعدد المعاملات والخطوات وتُقلّل من أثر البنية، لكن هذا لا يصدق دائمًا في نطاق النماذج الصغيرة.
A core observation of MobileLLM is that, at fixed parameter count, depth matters more than width: a “deep and narrow” model learns abstract concepts more easily than a “wide and shallow” one.
من أهم ملاحظات MobileLLM أن العدد الثابت من المعاملات يجعل العمق أهم من العرض؛ فالنموذج العميق الضيّق يتعلم المفاهيم المجردة أسهل من العريض القصير.
For instance, when the parameter count is fixed at `125M` or `350M`, a slender `30~42`-layer architecture usually beats a squat one of about `12` layers, showing the same trend across commonsense reasoning, QA and reading-comprehension benchmarks.
فعند تثبيت المعاملات عند 125M أو 350M يتفوق عادة هيكل رفيع من 30~42 طبقة على هيكل قصير من نحو 12 طبقة في اختبارات الاستدلال بالمعارف العامة والأسئلة وفهم المقروء.

This matches what we observed while allocating parameters around `d_model` and `n_layers` when training Wameed-LLM. Still, “narrow” has a floor: when `d_model < 512` the disadvantage of too-small embedding dimensions grows markedly, and adding layers is often not enough to compensate for the small `d_head` under a fixed `q_head`.
يتوافق ذلك مع ملاحظاتنا أثناء توزيع المعاملات حول d_model وn_layers في تدريب Wameed-LLM. ومع ذلك فالضيق له حدٌّ أدنى: عندما يصغر d_model عن 512 تتفاقم سلبية صغر أبعاد التضمين، ولا يكفي زيادة الطبقات لتعويض صغر d_head مع q_head ثابت.
Conversely, when `d_model > 1536`, adding layers tends to be more worthwhile than simply widening further, giving a better parameter-to-quality return.
وبالعكس، عندما يتجاوز d_model قيمة 1536 تميل إضافة الطبقات إلى أن تكون أنفع من مجرد توسيع العرض.

For reference, the parameter settings of GPT-3 are:  
للمقارنة، إعدادات معاملات GPT-3 كما يلي:
![gpt3_config.png](./images/gpt3_config.png)

</details>

---

# 📌 Experiments / التجارب

## Ⅰ Training Cost / تكلفة التدريب

The only run executed and reported in this checkout is the dense pretraining experiment documented in the Project Structure section: 384×6 layers, 8 192 vocabulary, 340-token window, about 14.2 M parameters, trained from scratch on 20 000 real Arabic paragraphs. On a single CPU it costs roughly two and a half hours per epoch (the 20 000 paragraphs are about 3.1 M tokens). No GPU rental price, RMB cost or multi-GPU timing is claimed here, and the downstream SFT/RL stages have not been run on a released checkpoint.<br>
التجربة الوحيدة المنفَّذة والموثَّقة في هذه النسخة هي التدريب المسبق الكثيف الواردة في قسم هيكل المشروع: 384 وحدة على ست طبقات ومعجم 8192 ونافذة 340 ونحو 14.2 مليون مُعامل، ودُرّب من الصفر على 20000 فقرة عربية حقيقية. على معالج واحد تكلّف الجولة نحو ساعتين ونصف (العشرون ألف فقرة تعادل نحو 3.1 مليون رمز). ولا تُدَّعى هنا أسعار استئجار بطاقات ولا تكلفة بالرنمنبي ولا أزمنة متعددة البطاقات، ولم تُجرَ مراحل الضبط والتعلم المعزز على وزن منشور.

The remaining stages (SFT, LoRA, distillation, DPO, PPO/GRPO/CISPO, Tool Use, Agentic RL) are provided as runnable code, but no finished chat model, `Zero` weight or published checkpoint has been produced from them in this checkout, and none is offered for download. The completions shown in the Project Structure section are the only generation evidence recorded here; they come from greedy decoding of a small dense model and are not a benchmark, a validation score or proof of general ability.<br>
بقية المراحل (الضبط وLoRA والتقطير وDPO وPPO/GRPO/CISPO واستخدام الأدوات وتدريب الوكيل) متوفرة كشيفرة قابلة للتشغيل، لكن لم يُنتَج في هذه النسخة نموذج حوار نهائي ولا وزن Zero ولا نقطة استئناف منشورة، ولا يُقدَّم أي منها للتنزيل. التكميلات الواردة في قسم هيكل المشروع هي وحدها دليل التوليد المسجَّل هنا؛ وهي ناتجة عن أخذ عينات جشعة لنموذج كثيف صغير وليست مقياسًا ولا درجة تحقق ولا برهانًا على قدرة عامة.

---

## Ⅱ Main Training (required) / التدريب الرئيسي (إلزامي)

> Run all training scripts from the `cd ./trainer` directory / نفّذ جميع سكربتات التدريب بعد `cd ./trainer`

### 1' Pretrain / التدريب المسبق:

The first thing an LLM has to learn is to absorb as much basic knowledge and as many language regularities as possible into its parameters. Only once this step is solid can the model understand questions, organise its expressions and gradually build decent generation ability. Pretraining is essentially making the model read a huge amount of text first — encyclopedias, news, books, dialogue corpora — and learn factual knowledge, language patterns and the statistical relations between contexts from it. This stage is usually "unsupervised": humans do not have to tell the model item by item what is right or wrong; it summarises the regularities from the corpus itself and progressively builds internal representations of world knowledge and language structure.

الشيء الأول الذي يتعين على النموذج اللغوي الكبير تعلمه هو استيعاب أكبر قدر ممكن من المعرفة الأساسية وقواعد اللغة داخل معامله. فقط عندما تثبت هذه الخطوة يستطيع النموذج فهم الأسئلة وتنظيم تعبيراته وتكوين قدرة توليد محترمة تدريجيًا. جوهر التدريب المسبق هو جعل النموذج يقرأ أولًا كميات ضخمة من النصوص — موسوعات وأخبار وكتب وسجلات حوار — ليتعلم منها المعرفة الوقائعية وأنماط اللغة والعلاقات الإحصائية بين السياقات. هذه المرحلة عادة «غير خاضعة للإشراف»: لا يحتاج البشر إلى إخبار النموذج سطراً سطراً بما يصح وما يخطئ، بل يستخلص القواعد من النصوص بنفسه ويبني تمثيلات داخلية لمعارف العالم وبنية اللغة تدريجيًا.

Put bluntly, the core objective of this stage is **high-quality word chaining**: given the input "العاصمة المغربية هي", the model should be able to continue with something semantically and factually consistent, such as "الرباط".

بعبارة أبسط، الهدف الأساسي للنموذج في هذه المرحلة هو **تعلّم إكمال الكلمات بجودة عالية**: فمثلًا عند إدخال «العاصمة المغربية هي» يجب أن يستطيع توليد تكملة متسقة مع المعنى والمعرفة العامة مثل «الرباط».

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_pretrain.py # 1 means single-GPU training; adjust it to your hardware (set >=2) / القيمة 1 تعني التدريب على بطاقة واحدة، عدّلها حسب عتادك (اضبطها >=2)
# Option 2 / الخيار 2
python train_pretrain.py
# Explicit configuration / إعداد صريح بالمعاملات
python train_pretrain.py --hidden_size 768 --epochs 2 --batch_size 32 --learning_rate 5e-4
# Small smoke test that any machine can finish / تجربة صغيرة ينهيها أي جهاز
python train_pretrain.py --hidden_size 128 --num_hidden_layers 4 --epochs 1 --save_interval 200
```

> By default the trained weights are saved every `save_interval` steps as `pretrain_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `pretrain_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

> Loss curve of the `768dim` configuration during pretraining / منحنى الخسارة لإعداد `768dim` في مرحلة التدريب المسبق

```bash
# Quick sanity check of the pretrained result: / اختبار بسيط لنتيجة التدريب المسبق:
python eval_llm.py --weight pretrain

```

### 2' Supervised Fine-Tuning (SFT) / الضبط الخاضع للإشراف:

SFT does more than make the model "better at chatting"; it can keep injecting new knowledge, behaviour patterns and answering styles into it. In particular, the large template SFT corpus described for the Wameed-LLM mainline (not bundled in this checkout) is no longer simple format alignment — it is closer to a continuous reinforcement with a `mid training` character.
If pretraining is broadly reading books to build basic language ability, SFT is further refinement on higher-quality, more targeted data. On the one hand it adapts the model to multi-turn dialogue, QA, tool calling and thinking tags; on the other hand it keeps pressing specific knowledge distributions, task patterns and assistant style into the parameters.
Concretely for Wameed-LLM, the SFT stage adapts the model to the multi-turn dialogue template used in this repository. It gradually understands the `user / assistant / system / tool` role structure while further strengthening instruction following, stable answering and task completion.
The current training truncates instructions and answers by length, mainly to balance VRAM usage and training efficiency; if you later need longer context, just prepare a few long samples for incremental fine-tuning. At inference time, enabling YaRN extrapolation extends the context to 2048 and beyond without any training.

لا يقتصر الضبط الخاضع للإشراف على جعل النموذج «أحسن في الحوار»، بل يستطيع مواصلة ضخّ معارف جديدة وأنماط سلوك وأسلوب إجابة فيه. وخصوصًا مجموعة بيانات SFT القالبية الكبيرة الموصوفة للخط الرئيسي (غير المضمّنة في هذه النسخة)، فهي لم تعد مجرد مواءمة تنسيق، بل تقترب من عملية تعزيز مستمر ذات طبيعة `mid training`.
إذا كان التدريب المسبق يعني أن يقرأ النموذج على نطاق واسع ليكوّن قدرة لغوية أساسية، فإن SFT أقرب إلى تكرير عميق على بيانات أعلى جودة وأكثر تحديدًا؛ فمن جهة يُكيّف النموذج على الحوار متعدد الأدوار والإجابة عن الأسئلة واستدعاء الأدوات ووسوم التفكير، ومن جهة أخرى يواصل ضغط توزيعات معرفية وأنماط مهام وأسلوب مساعد داخل المعاملات.
وبالتحديد في Wameed-LLM، تُكيّف مرحلة SFT النموذج مع قالب الحوار متعدد الأدوار المستخدم في المستودع، فيتفهم تدريجيًا بنية الأدوار `user / assistant / system / tool` ويقوّي في الوقت نفسه اتباع التعليمات وثبات الرد وإكمال المهمة.
يتحكم التدريب حاليًا في طول التعليمات والردود بالاقتطاع، لموازنة استهلاك الذاكرة وسرعة التدريب؛ وإذا احتجت لاحقًا سياقًا أطول يكفي تجهيز عينات طويلة قليلة لضبط تدريجي. وعند الاستدلال يتيح تفعيل استقراء YaRN تمديد السياق إلى 2048 وأكثر دون تدريب.

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_full_sft.py
# Option 2 / الخيار 2
python train_full_sft.py
# Explicit configuration with a chosen dataset / إعداد صريح مع تحديد مجموعة البيانات
python train_full_sft.py --hidden_size 768 --epochs 2 --batch_size 16 --data_path ../dataset/sft_t2t_mini.jsonl
```

> By default the trained weights are saved every `save_interval` steps as `full_sft_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `full_sft_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

> Loss curve of the `768dim` configuration during SFT / منحنى الخسارة لإعداد `768dim` في مرحلة الضبط الخاضع للإشراف

```bash
# Quick sanity check of the SFT result: / اختبار بسيط لنتيجة الضبط الخاضع للإشراف:
python eval_llm.py --weight full_sft

```

## Ⅲ Other Training (optional) / التدريب الآخر (اختياري)

> Run all training scripts from the `cd ./trainer` directory / نفّذ جميع سكربتات التدريب بعد `cd ./trainer`

### 3' Knowledge Distillation (KD) / تقطير المعرفة

Distillation is broadly split into black-box and white-box. The current Wameed-LLM mainline touches both, only with different emphasis.
* **Black-box distillation**: more common, and closer to what this mainline actually does. Strictly speaking it is still supervised fine-tuning on the teacher's outputs, i.e. continued training on hard labels; it is only that with the rise of LLMs, "fine-tuning on a strong model's outputs" has been loosely grouped under distillation, hence the name black-box. What it learns is mainly the answer, the style and the behaviour pattern: the student only sees "what the teacher said", not how the teacher internally reached that judgement. High-quality answers from `DeepSeek R1` and `Qwen3`, as well as `tool call`, `reasoning` and chain-of-thought data, can all be seen as black-box distillation signals; a considerable part of the current Wameed-LLM `full_sft` data is already of this kind.
* **White-box distillation**: one step further — instead of learning only the teacher's final output, it also learns the teacher's preferences at the token-distribution level. Compared with black-box, it exploits the finer-grained distribution of the teacher's output layer, so the student acquires not just the "standard answer" but also the teacher's relative tendencies between candidate tokens. In `train_distillation.py` the current implementation starts from already-SFT weights and keeps training the student with the distributional signal provided by the teacher, which makes it a good reference for understanding the Wameed-LLM distillation flow.

التقطير ينقسم عمومًا إلى صندوق أسود وصندوق أبيض، والخط الرئيسي الحالي في Wameed-LLM يلامس الاثنين مع اختلاف التركيز.
* **التقطير الصندوق الأسود**: أكثر شيوعًا وأقرب إلى الممارسة الفعلية في هذا الخط. وبالمعنى الدقيق هو لا يزال ضبطًا خاضعًا للإشراف على مخرجات المعلّم، أي تدريبًا مستمرًا على تسميات صلبة؛ غير أنه مع انتشار النماذج اللغوية صارت طريقة «الضبط على مخرجات نموذج قوي» تُدرج بشكل فضفاض تحت التقطير، ومن هنا جاء الاسم. ما يتعلمه أساسًا هو الجواب والأسلوب ونمط السلوك: فالطالب يرى «ماذا قال المعلّم» لكنه لا يرى كيف وصل إلى هذا الحكم داخليًا. يمكن اعتبار الإجابات عالية الجودة من DeepSeek R1 وQwen3 فضلًا عن بيانات tool call وreasoning وسلسلة التفكير إشارات تقطير صندوق أسود؛ وجزء لا بأس به من بيانات full_sft الحالية في Wameed-LLM من هذا النوع.
* **التقطير الصندوق الأبيض**: خطوة أبعد، فبدل تعلّم المخرج النهائي للمعلّم فقط، يتعلم أيضًا تفضيلاته على مستوى توزيع الرموز. وبالمقارنة بالصندوق الأسود فهو يستفيد من المعلومات التوزيعية الأدق لطبقة إخراج المعلّم، فيكتسب الطالب ليس «الإجابة القياسية» فحسب بل أيضًا ميول المعلّم النسبية بين الرموز المرشحة. وفي `train_distillation.py` يبدأ التنفيذ الحالي من أوزان أنهت SFT ويواصل تدريب الطالب بإشارات التوزيع من المعلّم، لذا يصلح كمرجع لفهم مسار التقطير في Wameed-LLM.

Black-box distillation is essentially equivalent to supervised fine-tuning on the teacher-generated answers:
التقطير الصندوق الأسود يعادل في جوهره ضبطًا خاضعًا للإشراف على الإجابات المولّدة من المعلّم:
```math
\mathcal{L}_{blackbox} = \mathrm{CE}(y_{teacher}, p_{student})
```

White-box distillation usually additionally fits the teacher distribution on top of the supervised loss:
أما التقطير الصندوق الأبيض فيضيف عادةً ملاءمة توزيع المعلّم فوق خسارة الإشراف:
```math
\mathcal{L}_{whitebox} = \alpha \mathcal{L}_{CE} + (1-\alpha) T^2 \mathrm{KL}(p_t^T \parallel p_s^T)
```

The `train_distillation.py` provided in this repository is best read as a reference implementation for the white-box flow: it fully shows loading two teacher/student models, the `CE + KL` mixed loss, temperature scaling, MoE-with-dense distillation, plus checkpoint resumption and distributed training.
الملف `train_distillation.py` في المستودع يصلح كتنفيذ مرجعي لمسار الصندوق الأبيض: فهو يوضّح بالكامل تحميل نموذجي المعلّم والطالب، والخسارة المختلطة `CE + KL`، وتحجيم الحرارة، وتقطير MoE مع dense، فضلًا عن الاستئناف من نقطة التوقف والتدريب الموزّع.

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_distillation.py
# Option 2 / الخيار 2
python train_distillation.py
```

### 4' LoRA (Low-Rank Adaptation)

LoRA is a common parameter-efficient fine-tuning (PEFT) method. Compared with full-parameter fine-tuning it updates only a small set of newly added parameters while keeping the original main weights frozen, so training is cheaper and it fits vertical-domain adaptation better.
Its core idea is to attach low-rank incremental branches next to the existing weight matrices and train only those low-rank parameters, transferring capability at a small cost. See `model_lora.py` and `train_lora.py`; the whole pipeline is hand-written without third-party wrappers.

LoRA طريقة شائعة للضبط الخاضع للإشراف قليل المعاملات (PEFT). وبالمقارنة مع الضبط بكامل المعاملات فهي تحدّث عددًا صغيرًا من المعاملات المضافة الجديدة وتُبقي أوزان النموذج الأصلية كما هي، لذا تكلفتها أقل ومناسبة أكثر للتكيّف مع المجالات المتخصصة.
فكرتها الأساسية هي إضافة فروع زيادات منخفضة الرتبة إلى جوار مصفوفات الأوزان الحالية وتدريب هذه المعاملات منخفضة الرتبة فقط، فتتم نقلة القدرة بتكلفة صغيرة. راجع `model_lora.py` و`train_lora.py`؛ كامل المسار مكتوب يدويًا دون تغليف من مكتبات خارجية.

```bash
# train_lora.py usually runs quite comfortably on a CPU too / عادةً ما يعمل train_lora.py بسلاسة على المعالج المركزي أيضًا
# Option 1 / الخيار 1
cd trainer && torchrun --nproc_per_node 1 train_lora.py
# Option 2 / الخيار 2
cd trainer && python train_lora.py
```

> By default the trained weights are saved every `save_interval` steps as `lora_xxx_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `lora_xxx_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

LoRA is ideal for questions like "how to make a model quickly adapt to a private domain or vertical scenario while preserving its general ability as much as possible". For instance, if the base model lacks medical knowledge, you can stack a medical-scenario LoRA on top of it and get better domain performance at a small cost.
Usually it is enough to prepare the same multi-turn dialogue format data in `lora_xxx.jsonl` and run `cd trainer && python train_lora.py` from the repository root to obtain new `LoRA` weights.

يناسب LoRA تمامًا مسائل مثل «كيف يُكيَّف النموذج سريعًا مع مجال خاص أو سيناريو عمودي مع الحفاظ على قدراته العامة». فمثلًا إذا كانت المعرفة الطبية لدى النموذج الأساسي ناقصة، يمكن وضع طبقة أوزان LoRA طبية فوقه فنحصل على أداء أفضل في المجال بتكلفة صغيرة.
وغالبًا يكفي تجهيز بيانات بنفس صيغة الحوار متعدد الأدوار في `lora_xxx.jsonl` ثم تنفيذ `cd trainer && python train_lora.py` من جذر المستودع للحصول على أوزان `LoRA` جديدة.

Example 1: vertical-domain data / المثال 1: بيانات مجال متخصص

```jsonl
 {"conversations": [{"role": "user", "content": "ما أفضل طريقة للتعامل مع آلام الرقبة؟"}, {"role": "assistant", "content": "يعتمد ذلك على السبب، لكن يُنصح بضبط وضعية الجلوس..."}]}
 {"conversations": [{"role": "user", "content": "سؤالك هنا..."}, {"role": "assistant", "content": "إجابة النموذج هنا..."}]}
```

Example 2: self-identity data / المثال 2: بيانات التعريف بالنفس

You can then combine [base model + LoRA weights], enhancing specific-domain performance while keeping the base model's general ability. After training, a quick test via `eval_llm.py` is also possible.
يمكن حينئذٍ دمج [النموذج الأساسي + أوزان LoRA]، فتتحسّن الأداء في المجال المحدد مع الحفاظ على قدرات النموذج الأساسي العامة. وبعد اكتمال التدريب يمكن إجراء اختبار بسيط عبر `eval_llm.py`.

```bash
# Note: --weight specifies the base model type and must match the one used during train_lora
# ملاحظة: يحدد weight نوع النموذج الأساسي ويجب أن يطابق المستخدم أثناء train_lora
python eval_llm.py  --weight full_sft --lora_weight lora_medical

python eval_llm.py  --weight full_sft --lora_weight lora_identity

```

PS: with more abundant data you can also run full-parameter `full_sft` directly; that usually requires more careful mixing of general and domain data, otherwise the model easily overfits the vertical samples and loses its original generality.
ملاحظة: مع بيانات أكثر يمكن إجراء الضبط بكامل المعاملات `full_sft` مباشرة؛ وهذا يتطلب عادةً مزجًا أكثر حرصًا للبيانات العامة والمتخصصة، وإلا فإن النموذج قد يقع في الإفراط في المطابقة مع عينات المجال ويفقد عموميته.

> `LoRA` weights can be merged back into the base model and exported as a new full model, using `convert_merge_base_lora` in `scripts/convert_model.py`:
> يمكن دمج أوزان `LoRA` في النموذج الأساسي وتصديرها كنموذج كامل جديد عبر `convert_merge_base_lora` في `scripts/convert_model.py`:

```bash
cd scripts && python convert_model.py
```

### **5' Tool Calling & Adaptive Thinking / استدعاء الأدوات والتفكير التكيّفي**

The repository no longer ships a standalone `train_reason.py`.
Thinking behaviour is modelled uniformly instead of through separate `reason_*.pth` weights: "whether to emit an explicit thinking process" is controlled by `chat_template`, the `<think>` tag, the `open_thinking` switch and the subsequent SFT / RLAIF pipelines.

لم يعد المستودع يتضمن الملف المستقل train_reason.py، ولم تعد تُحفظ أوزان reason_*.pth منفصلة؛ بل تُنمذج مسألة «هل يُخرج النموذج عملية التفكير صراحةً» عبر chat_template ووسم think ومفتاح open_thinking ومساري SFT وRLAIF اللاحقين.

#### 5.1 Tool Calling

The `toolcall` capability is now merged into the `sft_t2t` / `sft_t2t_mini` mainline data, so a separate Tool-Calling training round is usually no longer needed; the default `full_sft` weights already have basic Tool Call ability. This part of the training data is mainly about `100k` samples produced by `qwen3-4b`, and the tool list mainly covers about `10` simulated custom tools (querying the time, math calculation, getting the weather, etc.), so there is no real generalisation yet. Tool-Calling samples follow the OpenAI-style multi-turn message format:

أُدمجت قدرة `toolcall` في بيانات الخط الرئيسي `sft_t2t` / `sft_t2t_mini`، لذا لم نحتاج عادةً إلى جولة تدريب منفصلة لاستدعاء الأدوات؛ فأوزان `full_sft` الافتراضية تمتلك قدرة Tool Call أساسية. تتكون هذه البيانات بشكل رئيسي من نحو `100k` عيّنة ولّدتها `qwen3-4b`، ويغطي قائمة الأدوات نحو `10` أدوات محاكاة مخصصة (الوقت، الحساب الرياضي، حالة الطقس…)، لذلك لا يمكن الحديث بعد عن تعميم حقيقي. تتبع عينات Tool Calling صيغة رسائل OpenAI متعددة الأدوار:

```jsonl
{
  "conversations": [
    {"role": "system", "content": "# Tools ...", "tools": "[...]"},
    {"role": "user", "content": "احسب لي 256 × 37 كم تساوي؟"},
    {"role": "assistant", "content": "", "tool_calls": "[{\"name\":\"calculate_math\",\"arguments\":{\"expression\":\"256 * 37\"}}]"},
    {"role": "tool", "content": "{\"result\":\"9472\"}"},
    {"role": "assistant", "content": "ناتج 256 × 37 هو 9472."}
  ]
}
```

Here `tools` is attached to the `system` message and `tool_calls` to the `assistant` message; during training `chat_template` expands them automatically into `<tool_call>...</tool_call>` and `<tool_response>...</tool_response>` fragments, so the model can now learn the native tool-call format directly.

يُرفق `tools` مع رسالة `system` ويُرفق `tool_calls` مع رسالة `assistant`؛ وعند التدريب يوسّعها `chat_template` تلقائيًا إلى مقطعَي `tool_call...` و`tool_response...`، لذا يستطيع النموذج تعلّم صيغة استدعاء الأدوات الأصلية مباشرة.

The Tool-Calling chat template now supports parsing into:
أصبح قالب الدردشة الخاص باستدعاء الأدوات يدعم التحليل إلى:

```text
<tool_call>{"name": "...", "arguments": {...}}</tool_call>
<tool_response>{...tool result...}</tool_response>
```

A quick test via `eval_toolcall.py` is also possible:
يمكن أيضًا إجراء اختبار بسيط عبر `eval_toolcall.py`:

```bash
python eval_toolcall.py --weight full_sft

💬: كم الساعة الآن؟
🧠: <tool_call>{"name": "get_current_time", "arguments": {"timezone": "Asia/Riyadh"}}</tool_call>
📞 [Tool Calling]: get_current_time
✅ [Tool Called]: {"datetime": "2026-03-15 17:18:22", "timezone": "Asia/Riyadh"}
🧠: الساعة الآن 17:18 بتاريخ 3/15/2026.
```

#### 5.2 Adaptive Thinking

`wameed` pushes the explicit-thinking capability down to the template layer, which is consistent with the template design of many mainstream large models:

- `open_thinking=0`: an empty `<think>\n\n</think>` is injected by default, so the model tends to answer directly;
- `open_thinking=1`: the template pre-injects the opening `<think>` tag and the model then emits an explicit thinking process followed by the final answer;
- all three entry points — CLI, OpenAI-API and WebUI — support this switch.

يُنزل `wameed` قدرة التفكير الصريح إلى طبقة القالب، وهو ما يتسق مع تصميم قوالب كثير من النماذج الكبيرة السائدة:

- `open_thinking=0`: يُحقن افتراضيًا `<think>\n\n</think>` فارغ، فيميل النموذج إلى الإجابة المباشرة؛
- `open_thinking=1`: يحقن القالب وسم البدء `<think>` مسبقًا ثم يُخرج النموذج عملية التفكير صراحةً متبوعةً بالإجابة النهائية؛
- جميع المداخل الثلاثة CLI وOpenAI-API وWebUI تدعم هذا المفتاح.

More precisely, there is no longer a separate "thinking model"; instead the choice of thinking explicitly is pushed into `chat_template`. The template layer reserves the `<think></think>` structure first, and the same model switches dynamically at inference time via `open_thinking`; during training, a mix of empty `think`, explicit `reasoning_content` and `thinking_ratio` sampling lets the model progressively see the mixed pattern of "think when thinking is needed, answer directly when direct answering is better".
وبالمعنى الأدق، لم يعد هناك «نموذج تفكير» مُدرَّب بشكل منفصل؛ بل أُنزلت مسألة التفكير الصريح إلى `chat_template`. تحجز طبقة القالب بنية `<think></think>` أولًا، ثم يبدّل النموذج نفسه ديناميكيًا عند الاستدلال عبر `open_thinking`؛ وأثناء التدريب يُظهر المزج بين `think` الفارغ و`reasoning_content` الصريح وعيّنات `thinking_ratio` للنموذج تدريجيًا نمط «يفكّر عند الحاجة ويجيب مباشرة عند الأجدى».

```bash
# Test the answer / اختبار الإجابة
python eval_llm.py --load_from ./wameed-3 --open_thinking 1
```

OpenAI-API-SDK usage / استخدام OpenAI-API-SDK:

```python
response = client.chat.completions.create(
    model="wameed",
    # ...
    extra_body={"chat_template_kwargs": {"open_thinking": True}} # thinking switch / مفتاح التفكير
)
```

Note: with both Tool Call and explicit thinking enabled, the model does not yet reliably emit a thinking process. The reason is that the current training data lacks joint distillation samples where "reasoning and tool call coexist", so the model has not fully learned to combine the two capabilities.
ملاحظة: عند تفعيل Tool Call والتفكير الصريح معًا لا يُخرج النموذج عملية التفكير بشكل مستقر بعد. والسبب أن بيانات التدريب الحالية تفتقر إلى عينات تقطير مشتركة يجتمع فيها reasoning مع tool call، فلم يتعلم النموذج بعد التنسيق الكامل بين القدرتين.

## Ⅳ Reinforcement Learning (optional) / التعلم المعزز (اختياري)

In the post-training practice of LLMs there are two common reinforcement-learning paths:

1. **Reinforcement Learning from Human Feedback (RLHF)**

- The model is trained from **human** preference judgements on its outputs, so that it generates content that better matches human values and preferences.

2. **Reinforcement Learning from AI Feedback (RLAIF)**

- Feedback comes from **AI models** or other automatically verifiable mechanisms instead of direct human annotation.
- In a broad sense, "AI feedback" here can also extend to rule rewards, Ground-Truth checking, code interpreters, environment feedback and other automated signals.

في ممارسات ما بعد التدريب للنماذج اللغوية الكبيرة يوجد مساران شائعان للتعلم المعزز:

1. **التعلم المعزز من تغذية البشر الراجعة (RLHF)**

- يُدرَّب النموذج عبر تقييم **البشر** لتفضيلاتهم على مخرجاته، ليولّد محتوى أقرب إلى قيم البشر وتفضيلاتهم.

2. **التعلم المعزز من تغذية الذكاء الاصطناعي الراجعة (RLAIF)**

- تأتي التغذية الراجعة من **نماذج ذكاء اصطناعي** أو آليات قابلة للتحقق آليًا بدل الاعتماد المباشر على توسيم البشر.
- ويمكن أن يتسع مفهوم «AI feedback» هنا ليشمل مكافآت القواعد والتحقق من Ground Truth ومفسّر الشيفرة وتغذية البيئة… إلخ من الإشارات الآلية.

| Type / النوع | Judge / المحكّم | Pros / المزايا | Cons / العيوب |
|-------|----|-----------|------------|
| RLHF  | Humans / البشر | Closer to real human preference / أقرب إلى تفضيل البشر الحقيقي | Costly, low efficiency / مرتفع التكلفة وبطيء |
| RLAIF | Models / النماذج | Automated, highly scalable / آلي وقابل للتوسع | May drift from real human preference / قد يبتعد عن تفضيل البشر الحقيقي |

In essence both are reinforcement-learning paradigms that optimise model behaviour through some form of "**feedback**".

In practice, however, they differ in more than the source of feedback: whether the reward is verifiable, continuous, dependent on environment interaction, or deferred to the end of an episode all directly shape the training form and the engineering implementation.

وجوهرهما معًا نموذجان من التعلم المعزز يُحسّنان سلوك النموذج عبر شكل من أشكال «**التغذية الراجعة**». لكن عمليًا لا يقتصر الاختلاف على مصدر التغذية: فأهلية المكافأة للتحقق، واستمراريتها، واعتمادها على تفاعل البيئة، وتأجيلها إلى نهاية الحلقة — كل ذلك يؤثر مباشرة على شكل التدريب وتنفيذه الهندسي.

### 👀 A Unified View of PO Algorithms / رؤية موحدة لخوارزميات PO

Before introducing the concrete algorithms, let me first describe, from my own deliberately minimal perspective, the common structure shared by all Policy Optimization (PO) algorithms.

قبل عرض الخوارزميات المحددة، أوضّح أولًا — من منظور مبسّط شخصي — القاسم المشترك بين جميع خوارزميات تحسين السياسة (PO).

At bottom, all the PO algorithms discussed here merely optimise one expectation:

$$\mathcal{J}_{PO} = \mathbb{E}_{q \sim P(Q),\, o \sim \pi_\theta(\cdot \mid q)} \left[ \underbrace{\Phi(r_t, A_t)}_{\text{policy objective}} - \underbrace{h(\text{KL}_t)}_{\text{regularizer}} \right]$$

During training one only needs to **minimise the negative objective**, i.e.:
أثناء التدريب يكفي **تصغير الدالة الهدف السالبة**، أي:

$$\mathcal{L}_{PO} = -\mathcal{J}_{PO}$$

This framework contains only three core components:
* **Policy term** $\Phi(r_t, A_t)$: how to combine the probability ratio $r_t$ and the advantage $A_t$ to update the policy
* **Advantage term** $A_t$: how the advantage is computed — this matters a lot! It is not surprising that a large model gets a definite integral right, and for a small model a correct addition or subtraction usually has a positive advantage
* **Regularizer** $h(\text{KL}_t)$: how to constrain the amount of change $\text{KL}_t$, preventing both drift and over-restriction

يتضمن هذا الإطار ثلاثة مكوّنات أساسية فقط:
* **حد السياسة** $\Phi(r_t, A_t)$: كيف تُدمج نسبة الاحتمال $r_t$ مع الأفضلية $A_t$ لتحديث السياسة
* **حد الأفضلية** $A_t$: كيف تُحسب الأفضلية، وهذا مهم! فليس مستغربًا أن يحسب نموذج كبير تكاملًا محددًا صحيحًا، ولدى النماذج الصغيرة فإن الإجابة الصحيحة عن جمع أو طرح تكون أفضليتها موجبة عادة
* **حد التنظيم** $h(\text{KL}_t)$: كيف يُقيَّد مقدّر التغيّر $\text{KL}_t$، بما يمنع الانحراف ويمنع التقييد الشديد معًا

<details>
<summary>(expand) Notation / (توسيع) شرح الرموز</summary>

| Symbol / الرمز | Meaning / المعنى | Description / الوصف | Range / المجال |
|------|------|------|------|
| $q$ | Question / prompt / سؤال أو مطالبة | Sampled from the dataset $P(Q)$ / مأخوذ من مجموعة البيانات | - |
| $o$ | Model output sequence / متتالية إخراج النموذج | Generated by the policy $\pi$ / تُولَّد بواسطة السياسة | - |
| $r_t$ | Probability ratio / نسبة الاحتمال | $r_t = \frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\mathrm{old}}(o_t \mid q, o_{<t})}$ | $(0, +\infty)$ |
| $A_t$ | Advantage function / دالة الأفضلية | How good an action is compared with the baseline / مدى جودة الفعل مقارنة بالخط الأساس | $(-\infty, +\infty)$ |
| $\text{KL}_t$ | KL divergence / تباعد KL | Keeps the policy from drifting too far from the reference model / يمنع ابتعاد السياسة كثيرًا عن النموذج المرجعي | $[0, +\infty)$ |

</details>

Different **xxPO algorithms** are essentially just instantiations of different designs for these three components!
الخوارزميات المختلفة من نوع **xxPO** ليست في الجوهر إلا تجسيدًا لتصاميم متعددة لهذه المكوّنات الثلاثة!

---

### **6' Reinforcement Learning from Human Feedback (RLHF) / التعلم المعزز من تغذية البشر الراجعة**

In the previous training steps the model has already acquired basic conversational ability, but that ability rests entirely on word chaining and lacks the incentive of positive and negative examples.
The model does not yet know which answers are good and which are bad; we want it to match human preferences better and to lower the probability of producing unsatisfying answers.
The process is like sending the model to a new training course, using exemplary employees as positive cases and passive ones as negative cases to learn how to reply better.

في خطوات التدريب السابقة اكتسب النموذج قدرة حوارية أساسية، لكن هذه القدرة تقوم كليًا على إكمال الكلمات وتفتقر إلى حافز العينات الإيجابية والسلبية. ولا يعرف النموذج بعد أي الإجابات جيدة وأيها رديئة؛ نريد منه أن يطابق تفضيلات البشر أكثر ويخفّض احتمال إنتاج إجابات غير مُرضية. تشبه هذه العملية إرسال النموذج إلى دورة تدريب جديدة، نتخذ فيها الموظف المثال قدوةً والموظف السلبي مثالًا معاكسًا ليتعلم كيف يردّ بشكل أفضل.

#### 6.1 Direct Preference Optimization / التحسين المباشر للتفضيلات

The Direct Preference Optimization (DPO) algorithm has the loss:
خسارة خوارزمية التحسين المباشر للتفضيلات (DPO) هي:

$$\mathcal{L}_{DPO} = -\mathbb{E}\left[\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right]\right)\right]$$

where: / حيث:
- **Policy term**: $f(r_t) = \log r_w - \log r_l$ (compares the probability ratio of chosen vs rejected) / حد السياسة: تقارن نسبة الاحتمال بين chosen وrejected
- **Advantage term**: $g(A_t)$ = no explicit advantage term (implicit in the preference contrast) / حد الأفضلية: لا يوجد حد أفضلية صريح (يظهر ضمنيًا عبر مقارنة التفضيلات)
- **Regularizer**: $h(\text{KL}_t)$ = implicit in $\beta$ (controls the deviation from the reference model) / حد التنظيم: ضمني في $\beta$ (يتحكم في مدى الابتعاد عن النموذج المرجعي)

In particular,
- DPO derives an analytic training objective for preference pairs from PPO's KL-constrained objective, directly maximising the log-odds that "chosen beats rejected", without training a Reward/Value model in parallel. DPO only runs the `actor` and `ref` models, so it uses little VRAM, converges stably and is simple to implement.
- Training paradigm: off-policy, on a static preference dataset that can be reused for many epochs; the ref model is frozen (its outputs can be cached in advance).
- The limitation of DPO is that it does no online exploration; it is used mostly for "preference/safety" human-value alignment and improves intellectual ability ("can it solve the problem") only marginally — of course this also depends on the dataset, and collecting positive and negative samples at scale with human evaluation is difficult.

وبالتحديد:
- اشتقّ DPO هدفًا تحليليًا للتدريب على أزواج التفضيل من هدف PPO مع قيد KL، فيُقصي لوغاريتم الأرجحية أن «chosen أفضل من rejected» دون تدريب نموذج Reward/Value بالتوازي؛ ويكتفي بتشغيل نموذجَي `actor` و`ref`، لذا يستهلك ذاكرة أقل ويتقارب بثبات وسهل التنفيذ.
- نموذج التدريب: off-policy على مجموعة تفضيلات ثابتة يمكن إعادة استخدامها عدة جولات؛ بينما النموذج المرجعي Ref مثبّت (تُخزَّن مخرجاته مسبقًا).
- قصور DPO أنه لا يستكشف عبر الإنترنت، ويُستخدم أكثر لمواءمة القيم البشرية في «التفضيل/السلامة»، وتحسين القدرات الذهنية («هل يحلّ المسألة فعلًا») يبقى محدودًا — وهذا يعتمد على البيانات أيضًا، فجمع عينات موجبة وسالبة على نطاق واسع مع تقييم بشري أمر شاق.

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_dpo.py
# Option 2 / الخيار 2
python train_dpo.py
```

> By default the trained weights are saved every `save_interval` steps as `dpo_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `dpo_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

### 7' Reinforcement Learning from AI Feedback (RLAIF) / التعلم المعزز من تغذية الذكاء الاصطناعي الراجعة

A brief digression: I would still prefer to call this section `RLAIF`, even though strictly speaking the name is not entirely accurate. Routes such as RLVR that rely on verifiable rewards have their own lineage and cannot simply be folded into a narrow definition of AI feedback.
But if "AI" is understood a bit more broadly, the name is not unreasonable either: the reward can come from explicit agents such as a reward model or a judge model, and also from automatically obtainable signals such as rule functions, Ground-Truth checks, tool-call results and environment states. Once the rules are complex enough and the symbolic system rich enough, the boundary between them and "intelligent feedback" was never that sharp.
So what this chapter really discusses is how an LLM, after SFT, continues to be optimised with reinforcement learning using all kinds of **non-human, automatically obtainable feedback signals** — whether a math answer is correct, whether generated code passes the test cases, whether the reasoning format is valid, and so on, all of which can be judged automatically.
For single-turn verifiable tasks such feedback is usually "scored immediately"; in Agentic RL scenarios, however, the reward more often appears as a deferred settlement after several interaction steps, or even comes directly from the environment.
Their shared characteristics are usually **on-policy** sampling and **strong scalability** — no expensive human annotation is needed, huge numbers of training samples can be generated, and the model evolves quickly through massive online trial and error.

شرح مختصر: أفضّل تسمية هذا القسم `RLAIF` رغم أن التسمية ليست دقيقة تمامًا بالمعنى الصارم. فالمسارات التي تعتمد على مكافآت قابلة للتحقق مثل RLVR لها سياقات مستقلة نسبيًا ولا تُدمج بسهولة في تعريف ضيق لـ AI feedback.
لكن إذا فسرنا «AI» بمعنى أوسع قليلًا فلن تكون التسمية غريبة: فالمكافأة قد تأتي من وكالات صريحة مثل نموذج المكافأة أو نموذج الحكم، وقد تأتي من إشارات مؤتمتة الحصول مثل دوال القواعد والتحقق من Ground Truth ونتائج استدعاء الأدوات وحالة البيئة. وحين تتعقد القواعد ويغتني النظام الرمزي، فإن الحدود بينها وبين «التغذية الذكية» لم تكن يومًا فاصلة.
لذا ما يناقشه هذا الفصل فعلًا هو كيف يواصل النموذج اللغوي بعد SFT تحسين نفسه بالتعلم المعزز مستعينًا بإشارات **غير بشرية ومؤتمتة الحصول** — كصحة جواب المسألة، ونجاح الشيفرة في اختبارات الحالات، وسلامة تنسيق الاستدلال… فكل ذلك يُحكم عليه آليًا.
في المهام أحادية الدور القابلة للتحقق تكون هذه التغذية أقرب إلى «تقييم فوري»؛ أما في سيناريوهات Agentic RL فتظهر المكافأة غالبًا كتسوية مؤجلة بعد عدة خطوات تفاعل، أو تأتي من البيئة نفسها.
وقاسمها المشترك عادةً أنها **On-Policy** و**قابلة للتوسع**: فلا تحتاج توسيمًا بشريًا مكلفًا، بل يمكن توليد عينات تدريب هائلة ليتطور النموذج سريعًا عبر المحاولة والخطأ على نطاق واسع.

Wameed-LLM implements **2+N** basic plus frontier RLAIF methods:
* **PPO** and **GRPO**: classical RL algorithms validated at scale
* N frontier RL algorithms (updated from time to time as experimental work)

يعمل Wameed-LLM على تنفيذ **2+N** من طرق RLAIF الأساسية والمتقدمة:
* **PPO** و**GRPO**: خوارزميتا RL كلاسيكيتان اختُبرتا على نطاق واسع
* N من خوارزميات RL المتقدمة (تُحدّث من حين لآخر بطبيعة تجريبية)

**1️⃣ Dataset preparation (required) / تجهيز البيانات (إلزامي)**

The mainline uses `rlaif.jsonl` as RLAIF training data. It is about `20MB` and is well suited to directly verifying the effect of PPO / GRPO / CISPO training.

يعتمد الخط الرئيسي rlaif.jsonl كبيانات لتدريب RLAIF، وحجمها نحو `20MB`، وهي أنسب للتحقق المباشر من أثر تدريب PPO / GRPO / CISPO.

The data format is the same as SFT, but the assistant field does not need real content, because during training it is sampled online entirely by the policy $\Pi$. So it looks like:

صيغة البيانات مطابقة لـ SFT، لكن حقل assistant لا يحتاج محتوى حقيقيًا، لأنه أثناء التدريب يُعيَّن لحظيًا بالكامل بواسطة سياسة $\Pi$. لذلك يكون الشكل كالآتي:

```json
{
    "conversations": [
        {"role": "user", "content": "اشرح لي ما هو البناء الضوئي؟"},
        {"role": "assistant", "content": "غير متاح"}
    ]
}
```

During RLAIF training the model generates one or several candidate answers for the user's question, which are then scored by a reward function or reward model. Highly scored answers are encouraged (the $\Pi$ policy probability increases) and lowly scored ones are suppressed (the probability decreases). This "score -> adjust" loop is the core of reinforcement learning.

أثناء تدريب RLAIF يولّد النموذج جوابًا مرشحًا واحدًا أو عدة أجوبة لسؤال المستخدم، ثم تُقيَّم هذه الأجوبة بدالة مكافأة أو نموذج مكافأة؛ والجواب الأعلى درجة يُشجَّع (تزداد احتمالية سياسة $\Pi$ له)، والأدنى يُكبَح (تقلّ احتماليته). وهذه الحلقة من «تقييم ← تعديل» هي جوهر التعلم المعزز.

**2️⃣ Reward mechanism preparation (required) / تجهيز آلية المكافأة (إلزامي)**

RLAIF training needs some computable reward signal; it can come from a reward model, or from rule functions, Ground-Truth checks and environment feedback. Wameed-LLM currently demonstrates the Reward-Model route by default.

يحتاج تدريب RLAIF إلى إشارة مكافأة قابلة للحساب؛ قد تأتي من نموذج مكافأة، وقد تأتي من دوال القواعد أو التحقق من Ground Truth أو تغذية البيئة. وما يعرضه Wameed-LLM افتراضيًا حاليًا هو مسار نموذج المكافأة.

Here the small yet high-quality [`InternLM2-1.8B-Reward`](https://huggingface.co/internlm/internlm2-1_8b-reward) is used as the base reward model.

After downloading, the reward model must be placed in a **sibling directory** of the wameed project; the recommended layout is:

نختار هنا نموذج المكافأة الصغير وعالي الجودة `InternLM2-1.8B-Reward` كنموذج مكافأة أساسي. وبعد تنزيل نموذج المكافأة يجب وضعه في **مجلد أخ** لمشروع wameed، والبنية الموصى بها كالآتي:

```
root/
├── wameed/                    # Wameed-LLM project / مشروع Wameed-LLM
│   ├── model/
│   └── ...
└── internlm2-1_8b-reward/       # Reward model / نموذج المكافأة
    ├── config.json
    ├── model.safetensors
    └── ...
```

<details>
<summary><b>Reward mechanism choices and Wameed-LLM limitations (click to expand) / خيارات آلية المكافأة وقيود Wameed-LLM (اضغط للتوسيع)</b></summary>

**1. The diversity of reward mechanisms / تنوع آليات المكافأة**

The "reward signal" in RLAIF can come from very flexible sources:

- **Model-based reward**: a dedicated Reward Model (e.g. InternLM2-Reward), or a general LLM scored through a prompt (e.g. Qwen3-as-a-Judge). Both the scale and the architecture of the reward model are flexible choices.

- **Rule-based reward**: the signal can be built from rule functions, for example:
  - Correctness of math answers (Ground Truth comparison)
  - SQL execution success rate and result accuracy
  - Code interpreter output (pass@k)
  - Tool-call return status (API success/failure)
  - Format compliance checks (JSON/XML parsing)
  - Completeness of the reasoning chain (number of CoT steps)

- **Environment-based reward**: in Agent scenarios the environment feedback itself is a natural reward (game score, research completeness, task completion, etc.).

Any mechanism that can quantify "answer quality" can serve as an RL reward source. DeepSeek R1 is a typical case: it uses a rule function to verify mathematical correctness as the reward, with no extra Reward Model.

في RLAIF يمكن أن تأتي «إشارة المكافأة» من مصادر مرنة جدًا:

- **مكافأة model-based**: نموذج Reward مخصص (مثل InternLM2-Reward)، أو نموذج LLM عام يُستخدم للتقييم عبر مطالبة (مثل Qwen3-as-a-Judge). وحجم نموذج المكافأة وبنيته كلاهما اختيار حر.

- **مكافأة rule-based**: تبنى من دوال قواعد، مثل:
  - التحقق من صحة جواب المسألة الرياضية (مقارنة Ground Truth)
  - نجاح تنفيذ SQL ودقة النتيجة
  - ناتج مفسّر الشيفرة (pass@k)
  - حالة إرجاع استدعاء الأداة (نجاح أو فشل API)
  - فحص مطابقة التنسيق (تحليل JSON/XML)
  - اكتمال سلسلة الاستدلال (عدد خطوات CoT)

- **مكافأة environment-based**: في سيناريوهات الوكيل تُعد تغذية البيئة نفسها مكافأة طبيعية (نقاط اللعبة، اكتمال البحث، إنجاز المهمة…).

أي آلية تستطيع قياس «جودة الإجابة» تصلح مصدرًا للمكافأة في RL. وDeepSeek R1 مثال نموذجي: فهو يستخدم دالة قواعد للتحقق من صحة الحلول الرياضية كمكافأة دون الحاجة إلى Reward Model إضافي.

**2. Wameed-LLM limitation: sparse reward / قيد Wameed-LLM: ندرة المكافأة**

RLAIF training can target both reasoning and non-reasoning models; the only difference is the format.

يمكن أن يستهدف تدريب RLAIF نماذج الاستدلال وغير الاستدلال على السواء، ولا فرق إلا في التنسيق.

For a weak 0.1B-parameter model such as Wameed-LLM, however, general tasks (such as R1-style math datasets) suffer severely from **reward sparsity**:

- **Symptom**: almost all candidate answers generated by the model are wrong, so every reward $r(x,y) \approx 0$
- **Consequence**: the advantage $A(x,y) = r(x,y) - b(x) \approx 0$, the policy-gradient signal vanishes, and the parameters $\theta$ cannot be updated effectively

It is like asking a primary-school pupil to solve university entrance-exam maths: no matter how many attempts, the score stays zero, so nothing can be learned from score differences. This is a fundamental limitation of RL algorithms under sparse rewards.

To mitigate it, the Wameed-LLM implementation chooses a **continuous model-based reward signal**:

أما نموذج ضعيف بحجم 0.1B مثل Wameed-LLM فيواجه مشكلة **ندرة المكافأة** (Reward Sparsity) الخطيرة في المهام العامة (كبيانات الرياضيات بأسلوب R1):

- **المظهر**: تكاد كل الأجوبة المرشحة المولّدة تكون خاطئة، فتصير جميع درجات المكافأة $r(x,y) \approx 0$
- **النتيجة**: دالة الأفضلية $A(x,y) = r(x,y) - b(x) \approx 0$، فتختفي إشارة تدرّج السياسة ولا يمكن تحديث المعاملات $\theta$ بفاعلية

الأمر كتكليف تلميذ في المرحلة الابتدائية بحل مسائل رياضيات في امتحان القبول الجامعي: مهما حاول حصل على صفر، فلا يتعلم من فوارق الدرجات. وهذا قيد جوهري لخوارزميات RL حين تندر المكافأة.
وللتخفيف من هذه المشكلة اختارت Wameed-LLM **إشارة مكافأة متصلة model-based**:

- The Reward Model outputs a continuous score (e.g. -2.5 to +3.0) instead of a binary 0/1
- Even when all answers are poor, it can still distinguish "worse" (-3.0) from "less bad" (-2.8). Such a **dense and continuous** reward gives the advantage $A(x,y)$ a non-zero gradient, so the policy network can be optimised progressively
- Several reward sources can also be mixed: $r_{\text{total}} = \alpha \cdot r_{\text{model}} + \beta \cdot r_{\text{rule}}$ (for instance a reward for the thinking-tag format together with a reward for the answer quality itself)
- In practice Wameed-LLM avoids combining binary rule-based rewards with out-of-scope data (e.g. MATH500), which easily yields all-zero rewards
- While monitoring training, watch the variance $\text{Var}(r)$ of the reward scores; if it stays near 0, adjust the data or the reward mechanism

- يُخرج نموذج المكافأة درجة متصلة (من -2.5 إلى +3.0 مثلًا) لا قيمة ثنائية 0/1
- وحتى لو كانت كل الإجابات رديئة يمكن التمييز بين «أسوأ» (-3.0) و«أقل سوءًا» (-2.8)؛ فهذه الإشارة **الكثيفة والمتصلة** تمدّ دالة الأفضلية $A(x,y)$ بتدرّج غير صفري فيمكن تحسين شبكة السياسة تدريجيًا
- يمكن أيضًا مزج عدة مصادر مكافأة: $r_{\text{total}} = \alpha \cdot r_{\text{model}} + \beta \cdot r_{\text{rule}}$ (كمزج مكافأة تنسيق وسم thinking مع مكافأة جودة الجواب نفسه)
- تتجنب Wameed-LLM عمليًا الجمع المباشر بين مكافأة قواعد ثنائية وبيانات تفوق قدرة النموذج (كـ MATH500) لأنها تؤول إلى أصفار
- راقب تباين درجات المكافأة $\text{Var}(r)$ أثناء التدريب، فإذا ظل قريبًا من الصفر فعليك تعديل البيانات أو آلية المكافأة

**For production-scale Agentic RL scenarios / لسيناريوهات Agentic RL في النماذج الإنتاجية**:

In a real Agent system (code generation, tool calling, a multi-turn retrieve-plan-execute chain) the reward follows a different paradigm: it is settled once for the whole episode:

- The LLM must emit tool-call instructions token by token (tool_call), go through parsing (tool_parse) and execution (tool_exec), then splice the result back into the context for the next step — looping until the task completes.
- One full task chain involves several calls and thinking steps, and the total reward is computed only when a termination condition is met (was the task completed, did the tests pass, was the goal hit).

في نظام وكيل حقيقي (توليد شيفرة، استدعاء أدوات، سلسلة متعددة الأدوار للبحث والتخطيط والتنفيذ) تتبع المكافأة نموذجًا مختلفًا: تُسوّى مرة واحدة عند نهاية الحلقة:

- على النموذج توليد أوامر استدعاء الأدوات رمزًا برمز (tool_call)، ثم المرور بالتحليل (tool_parse) والتنفيذ (tool_exec)، ثم لصق النتيجة في السياق للخطوة التالية — وهكذا دورًا حتى يكتمل العمل.
- تحتوي سلسلة المهمة الكاملة على عدة استدعاءات وخطوات تفكير، ولا تُحسب المكافأة الكلية إلا عند تحقق شرط الإنهاء (هل أُنجزت المهمة، هل نجحت الاختبارات، هل أُصيب الهدف).

Agentic RL is therefore closer to a sparse / delayed-reward setting: gradients flow back only "after the whole episode ends", which differs a lot from non-Agentic RL tasks that "score and update immediately" within a single dialogue turn. This also explains why Agent tasks favour environment feedback (environment-based reward) rather than static scoring by a Reward Model.

- **Environment interaction feedback**: the execution result is the final arbiter (did the code run, did the API succeed, were sub-goals completed);
- **Limits of model-based reward**: it captures long executable chains only partially and will likely disagree with the real environment feedback (reward hacking).

لذلك يقترب Agentic RL من إعداد المكافأة النادرة/المؤجلة: يعود انتقال التدرّج «بعد انتهاء الحلقة كلها»، وهو ما يختلف كثيرًا عن مهام RL غير الوكيلة التي تُقيَّم وتُحدَّث فورًا داخل دور حواري واحد. وهذا يفسر ميل مهام الوكيل إلى تغذية البيئة (environment-based reward) بدل التقييم الساكن عبر نموذج Reward.

- **تغذية تفاعل البيئة**: المعيار النهائي هو نتيجة التنفيذ (هل عملت الشيفرة، هل نجح API، هل أُنجزت الأهداف الفرعية)؛
- **قصور المكافأة model-based**: قدرته على التقاط السلاسل الطويلة ذات الدلالة القابلة للتنفيذ محدودة، وغالبًا لا تتفق مع تغذية البيئة الحقيقية (reward hacking).

</details>

---

#### 7.1 [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)

PPO is a classical reinforcement-learning algorithm proposed by OpenAI in 2017 and one of the most common baselines in LLM RL.

**PPO loss / خسارة PPO**:
$$\mathcal{L}_{PPO} = -\mathbb{E}\left[\min(r_t \cdot A_t, \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)\right] + \beta \cdot \mathbb{E}[\text{KL}]$$

where: / حيث:
- **Policy term**: $f(r_t) = \min(r_t, \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon))$ (clipping the probability ratio prevents over-aggressive updates) / حد السياسة: قصّ نسبة الاحتمال يمنع التحديثات العنيفة
- **Advantage term**: $A_t$ is usually estimated by the Critic network and can also be computed with GAE / حد الأفضلية: تُقدَّر $A_t$ عادة بشبكة Critic ويمكن حسابها بـ GAE
- **Regularizer**: $h(\text{KL}_t) = \beta \cdot \mathbb{E}[\text{KL}]$ (a global KL-divergence constraint) / حد التنظيم: قيد عالمي على تباعد KL

Compared with DPO:
- DPO (Off-Policy): the training data are static preference pairs (chosen vs rejected) and the same batch can be reused for many epochs, like conventional supervised learning. High data efficiency, low cost, and no Reward Model needed.
- PPO (On-Policy): new data must be sampled online with the current policy; data from older policies can only be reused limitedly, otherwise distribution shift appears. Importance sampling and clipping tolerate a slight offset, but fundamentally the data should still come from a recent policy. Lower data efficiency, yet better suited to exploratory learning.

In short:

- the former learns from an offline, pre-defined "good/bad" standard;
- the latter samples online from the latest policy and corrects itself in real time.

بالمقارنة مع DPO:
- DPO (Off-Policy): بيانات التدريب أزواج تفضيل ثابتة (chosen مقابل rejected) ويمكن إعادة استخدام نفس الدفعة عدة جولات كالضبط التقليدي؛ كفاءة بيانات عالية وتكلفة أقل ولا تحتاج Reward Model.
- PPO (On-Policy): يجب تعيين بيانات جديدة لحظيًا من السياسة الحالية، ولا تُعاد استخدام بيانات السياسات القديمة إلا بشكل محدود وإلا حدث انزياح في التوزيع. والسماحة الصغيرة التي توفرها importance sampling والقصّ لا تغيّر أن البيانات يجب أن تأتي من سياسة حديثة؛ وكفاءة البيانات أقل لكنها أنسب للتعلم الاستكشافي.

وباختصار:

- الأول يتعلم من معيار «جيد/رديء» محدّد مسبقًا دون اتصال؛
- والثاني يعيّن عبر الإنترنت من أحدث policy ويصحح نفسه لحظيًا.

The Wameed-LLM PPO implementation contains an Actor (generates answers), a Critic (estimates answer value) and a full GAE (Generalized Advantage Estimation) computation.

**Training commands / أوامر التدريب**:

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node N train_ppo.py
# Option 2 / الخيار 2
python train_ppo.py
```

> By default the trained weights are saved every `save_interval` steps as `ppo_actor_*.pth` (* is the model dimension)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `ppo_actor_*.pth` (النجمة تمثل dimension النموذج)

> Wameed-LLM's optimisation trend during the PPO stage
> اتجاه تحسين Wameed-LLM في مرحلة تدريب PPO

The curves show that PPO suffers from **slow reward growth**. I believe this mainly comes from the **joint optimisation of two networks**: the Critic must converge step by step to estimate the value function accurately, while the Actor's policy update depends on the advantages provided by the Critic, so the two inter-dependencies make the optimisation process complex. Early in training an inaccurate Critic distorts the Actor's gradient direction and slows overall convergence. In addition, PPO has to maintain two networks, so under the current implementation it uses roughly 1.5–2 times the VRAM of single-network methods.

تُظهر المنحنيات أن PPO يعاني من **بطء ارتفاع الـ reward**. وأرى أن السبب الرئيسي هو **التحسين المشترك لشبكتين**: تحتاج شبكة Critic إلى التقارب تدريجيًا لتقدير دالة القيمة بدقة، بينما تحديث سياسة Actor يعتمد على الأفضليات التي توفرها Critic، فيتولّد اعتماد متبادل يعقّد عملية التحسين. وفي بداية التدريب يُخطئ Critic في التقدير فتتشوّه اتجاه تدرّج Actor ويتباطأ التقارب العام. فضلًا عن أن PPO يحتفظ بشبكتين، لذا يستهلك في المعالجة الحالية نحو 1.5–2 ضعف ذاكرة طرق الشبكة الواحدة.

#### 7.2 [Group Relative Policy Optimization](https://arxiv.org/pdf/2402.03300)

In early 2025, as DeepSeek-R1 became hugely popular, GRPO from the DeepSeekMath paper also entered the mainstream and for a while was one of the most watched RL algorithms. The AI field, however, iterates extremely fast: by now GRPO has largely become the common baseline of many XXPO variants (DAPO, GSPO, CISPO, etc.). In one sentence, its core innovation is "group-relative value estimation".

في أوائل 2025، ومع شهرة DeepSeek-R1 الواسعة، دخلت GRPO القادمة من ورقة DeepSeekMath إلى دائرة الاهتمام وأصبحت أحد أكثر خوارزميات RL متابعة. لكن مجال الذكاء الاصطناعي سريع التطور، فصارت GRPO اليوم أقرب إلى أساس مشترك لمشتقات XXPO كثيرة (DAPO وGSPO وCISPO…). وباختصار، ابتكارها الجوهري هو «تقدير القيمة النسبي داخل المجموعة».

**GRPO loss / خسارة GRPO**:

$$\mathcal{L}_{GRPO} = -\mathbb{E}\left[\min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t) - \beta \cdot \text{KL}_t\right]$$

where: / حيث:
- **Policy term**: $f(r_t, A_t) = \min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)$ (clips the ratio and the advantage together to prevent over-aggressive updates) / حد السياسة: يقصّ نسبة الاحتمال والأفضلية معًا لمنع التحديثات العنيفة
- **Advantage term**: $g(A_{i,j}) = \frac{R_{i,j} - \mu_i}{\sigma_i + \epsilon}$ (within-group normalisation, which removes the Critic network) / حد الأفضلية: تطبيع داخل المجموعة يلغي الحاجة إلى شبكة Critic
- **Regularizer**: $h(\text{KL}_t) = \beta \cdot \text{KL}_t$ (token-level KL constraint) / حد التنظيم: قيد KL على مستوى الرمز

For the same question the model generates N answers and computes a reward for each, then uses the group's mean reward as the baseline. Answers above the baseline are encouraged and those below are suppressed, so no extra critic network has to be trained.

بالنسبة إلى السؤال نفسه يولّد النموذج N من الأجوبة ويحسب مكافأة كل منها، ثم يتخذ متوسط مكافآت المجموعة خطًا أساسيًا. ما يرتفع فوق الخط الأساس يُشجَّع وما ينخفض عنه يُكبَح، فلا حاجة لتدريب شبكة critic إضافية.

A more prominent issue with GRPO is degenerate groups: if the rewards of the N answers for some question are nearly identical, the learning signal of that group is close to 0. On an extremely small model such as Wameed-LLM this is especially visible, so training must stay within a reasonable capability boundary.

المشكلة الأبرز في GRPO هي المجموعات المنحطة (Degenerate Groups): إذا كانت مكافآت الأجوبة الـ N تكاد تتساوى في سؤال ما، فتصبح إشارة التعلم في هذه المجموعة قريبة من الصفر. وتظهر هذه المشكلة جلية في نموذج صغير جدًا مثل Wameed-LLM، لذا يجب إبقاء التدريب داخل حدود القدرة المعقولة.

**Training commands / أوامر التدريب**:

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node N train_grpo.py
# Option 2 / الخيار 2
python train_grpo.py
```

> By default the trained weights are saved every `save_interval` steps as `grpo_*.pth`
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `grpo_*.pth`

> Wameed-LLM's optimisation trend during the GRPO stage
> اتجاه تحسين Wameed-LLM في مرحلة تدريب GRPO

The curves show that GRPO's **reward rises in a more stable way**, reaching about 4, which indicates that GRPO exploits RLAIF signals better. Compared with PPO's two-network optimisation, the single-network GRPO trains more stably and has a higher convergence ceiling.

تُظهر المنحنيات أن **reward في GRPO يرتفع بشكل أكثر استقرارًا** ويبلغ نحو 4، ما يدل على أن GRPO يستغل إشارات RLAIF أفضل. وبالمقارنة مع تحسين الشبكتين في PPO، فإن البنية أحادية الشبكة في GRPO أكثر ثباتًا في التدريب وسقف تقاربها أعلى.

It is worth stressing that Policy Loss is not a supervised-style "lower is better" loss: it is a surrogate objective constructed so that its first derivative equals the policy gradient (TRPO-like), and each round normalises the advantages within the group, so its absolute value depends mainly on how far the current policy is from the sampling distribution — a smoothly decreasing curve does not mean the model is improving. To judge whether GRPO has converged, look at the reward and at the actual generation quality.

والجدير بالذكر أن Policy Loss ليست خسارة إشرافية يعني انخفاضها التحسن: إنها هدف بديل بُني ليكون مشتقه الأول مساويًا لتدرّج السياسة (على غرار TRPO)، وتُطبَّع الأفضليات داخل كل مجموعة في كل جولة، لذا تعتمد قيمتها المطلقة أساسًا على مدى بُعد السياسة الحالية عن توزيع العيّنات — والانخفاض المستقر لا يعني أن النموذج يتحسن. ولحكم على تقارب GRPO انظر إلى reward وإلى جودة التوليد الفعلية.

#### 7.3 [Clipped Importance Sampling Policy Optimization](https://huggingface.co/papers/2506.13585)

Among the dazzling variety of XXPO algorithms I was particularly impressed by this one: CISPO does not reinvent a whole complex framework, instead it targets a long-standing awkwardness in PPO/GRPO — once the ratio is clipped, the gradient flow is hard-truncated.
What CISPO focuses on is not redesigning the group baseline, but fixing this problem directly with a very small loss change.

من بين كثرة مشتقات XXPO شدّني هذا العمل تحديدًا: فـ CISPO لا يخترع إطارًا معقدًا جديدًا، بل يعالج مسألة مزعجة قائمة منذ زمن في PPO/GRPO — وهي أن تدفق التدرّج ينقطع قصريًا بمجرد قصّ ratio.
وليس محور CISPO إعادة تصميم خط الأساس الجماعي، بل تصحيح هذه المشكلة مباشرة بتعديل صغير جدًا في الخسارة.

**CISPO loss / خسارة CISPO**:

$$\mathcal{L}_{CISPO} = -\mathbb{E}\left[\min(r_t, \varepsilon_{\mathrm{high}}) \cdot A_t \cdot \log \pi_\theta(a_t|s) - \beta \cdot \text{KL}_t\right]$$

where: / حيث:
- **Policy term**: $f(r_t) = \min(r_t, \varepsilon_{\mathrm{high}}) \cdot \log \pi_\theta(a_t|s)$ (the ratio only acts as a clipped weight) / حد السياسة: نسبة الاحتمال تعمل كوزن مقصوص فقط
- **Advantage term**: $g(A_{i,j}) = \frac{R_{i,j} - \mu_i}{\sigma_i + \epsilon}$ (can reuse GRPO's within-group relative advantage directly) / حد الأفضلية: يعيد استخدام أفضلية GRPO الجماعية كما هي
- **Regularizer**: $h(\text{KL}_t) = \beta \cdot \text{KL}_t$ (token-level KL constraint) / حد التنظيم: قيد KL على مستوى الرمز

Building on GRPO, CISPO rewrites the policy term — which would otherwise be clipped into a constant — as "clipped weight × log probability". This way, even when the ratio is truncated, the gradient path is not truncated with it. CISPO can therefore be implemented simply as a loss variant of GRPO rather than a separate script; no separate experiment is listed here. Just set `loss_type` to `cispo` in `train_grpo.py` and keep GRPO's group sampling, reward computation and advantage construction.

تبني CISPO على GRPO فتعيد كتابة حد السياسة الذي كان يُقصّ إلى ثابت على صورة «وزن مقصوص × لوغاريتم الاحتمال»، وبذلك لا ينقطع مسار التدرّج حتى لو انقطعت نسبة الاحتمال. لذا يمكن تنفيذ CISPO كمشتق خسارة لـ GRPO بدل صيانة سكربت مستقل، ولم تُدرج تجربة منفصلة هنا: يكفي ضبط `loss_type` على `cispo` في `train_grpo.py` مع الإبقاء على أخذ العينات الجماعي وحساب المكافأة وبناء الأفضلية كما في GRPO.

#### 7.4 Agentic RL 🔥

"Agentic" is actually a very broad concept, so the Agentic used here is a deliberately narrow reading: it focuses on letting a ~100M-scale model such as Wameed-LLM learn basic calling, observation and re-planning over a limited tool set, rather than covering the wider state management, long-term memory and complex workflow orchestration of a full Agent system.

مفهوم «Agentic» واسع جدًا في الحقيقة، لذلك ما نقصده هنا قراءة ضيّقة متعمّدة: تركّز على أن يتعلم نموذج صغير بحجم ~100M مثل Wameed-LLM أساس الاستدعاء والملاحظة وإعادة التخطيط على مجموعة أدوات محدودة، لا أن يغطي إدارة الحالة والذاكرة الطويلة وتنسيق سير العمل في نظام وكيل كامل.

The repository also provides `train_agent`, supporting a kind of multi-turn Tool-Use RL that is much closer to real interaction flows. It is one of my favourite training scripts: it blends the RLVR / RLAIF style of organising data with the rollout process of online RL. I revised it many times and hit bugs such as convergence failure, reward hacking and mis-aligned multi-turn context, yet it still keeps Wameed-LLM's usual simplicity and readability.

يوفر المستودع أيضًا train_agent الذي يدعم نوعًا من تعلم الوكيل المعزز متعدد الأدوار لاستخدام الأدوات، وهو أقرب إلى مسارات التفاعل الحقيقية. وهذا من سكربتات التدريب التي أحبها: يمزج طريقة تنظيم البيانات في RLVR / RLAIF مع عملية rollout في التعلم المعزّز المباشر. عدّلته مرات كثيرة وواجهت أخطاء كتوقف التقارب وتلاعب بالمكافأة واختلال سياق الأدوار المتعددة، ومع ذلك حافظ على بساطة Wameed-LLM وقابليته للقراءة كالعادة.

The data for this part is `agent_rl.jsonl` / `agent_rl_math.jsonl`. Compared with ordinary dialogue data they add `gt` as the final verification target; if a sample is written as $(x, \mathcal{T}, gt)$, then what training optimises is no longer a single-turn answer $y$ but a multi-turn trajectory $\tau$:

بيانات هذا الجزء هي `agent_rl.jsonl` / `agent_rl_math.jsonl`. وبالمقارنة ببيانات الحوار العادية تحتوي على حقل `gt` كهدف تحقق نهائي؛ وإذا كتبنا عيّنة على الصورة $(x, \mathcal{T}, gt)$ فإن ما يُحسَّن في التدريب لم يعد جوابًا أحاديًا $y$ بل مسارًا متعدد الأدوار $\tau$:

$$
\tau = (a_1, o_1, a_2, o_2, \dots, a_T), \quad a_t \sim \pi_\theta(\cdot \mid s_t, \mathcal{T})
$$

Here `chat_template` organises the `tools / tool_calls / tool` messages uniformly; if some step emits a `tool_call`, the tool is executed and the observation is spliced back into the context before the rollout continues.

ينظّم `chat_template` رسائل `tools / tool_calls / tool` بشكل موحّد؛ فإذا أخرجت خطوة ما `tool_call` نُفِّذت الأداة وأُضيفت ملاحظتها (observation) إلى السياق ثم واصلنا الـ rollout.

The mainline pipeline can be compressed into:
يمكن اختصار مسار الخط الرئيسي إلى:

$$
\texttt{rollout batch} \rightarrow \texttt{calculate rewards} \rightarrow \texttt{policy update}
$$

The reward jointly scores the whole trajectory:
كما تُقيَّم المكافأة المسار بالكامل تقييمًا مشتركًا:

$$
R(\tau) = R_{\text{answer}} + R_{\text{tool}} + R_{\text{format}} + R_{\text{rm}} - R_{\text{unfinished}}
$$

This accounts simultaneously for tool-call validity, hitting `gt`, closing the format, the unfinished penalty and the Reward-Model score. Compared with ordinary PPO / GRPO, this is multi-turn rollout with a delayed reward.

ويراعى هنا معًا صحة استدعاء الأداة، وإصابة `gt`، وإغلاق التنسيق، وعقوبة عدم الإكمال، ودرجة Reward Model. وبالمقارنة مع PPO / GRPO الاعتياديين، فهذا rollout متعدد الأدوار مع مكافأة مؤجلة.

**Training commands / أوامر التدريب**:

```bash
# ① Use torch for the rollout by default / استخدم torch افتراضيًا في الـ rollout
# Option 1 / الخيار 1
torchrun --nproc_per_node N train_agent.py
# Option 2 / الخيار 2
python train_agent.py
```

```bash
# ② Use sglang for the rollout / استخدم sglang في الـ rollout
# Start the sglang server first / شغّل خادم sglang أولًا:
python -m sglang.launch_server --model-path ./wameed-3 --attention-backend triton --host 0.0.0.0 --port 8998
# Training arguments can be set like: / يمكن ضبط معاملات التدريب كالآتي:
python train_agent.py --rollout_engine sglang --sglang_base_url http://localhost:8998 --sglang_shared_path ./ckpt_mm --data_path ../dataset/agent_rl_math.jsonl --use_wandb
```

> By default the trained weights are saved every `save_interval` steps as `agent_*.pth`
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `agent_*.pth`

> Wameed-LLM's optimisation trend during Agentic RL training
> اتجاه تحسين Wameed-LLM في مرحلة تدريب تعلم الوكيل

A word about `rollout_engine` while we are here. "Separating training and inference" means splitting **parameter update** from **trajectory rollout**: the training side optimises the policy, the rollout side does high-throughput sampling, and the interface between them is uniform — "give me the prompts, get the rollouts back; after the update, sync the new weights over". So the training script does not care whether the underlying generation is a local `generate` or a remote inference engine. Note that the current implementation is still **synchronous** (sample a batch, then update), not asynchronous training over a rollout buffer.

وبالمناسبة نذكر `rollout_engine`: «فصل التدريب عن الاستدلال» يعني فصل **تحديث المعاملات** عن **توسيع المسارات**: جهة التدريب تُحسّن السياسة، وجهة الـ rollout تقوم بأخذ العينات عالي الإنتاجية، ويظهر بينهما واجهة موحّدة — «أعطني المطالبات فأرجع نتائج الـ rollout، ثم بعد التحديث تزامن الأوزان الجديدة». لذا لا يهم سكربت التدريب هل التوليد محلي عبر `generate` أم محرك استدلال بعيد. والجدير بالذكر أن المعالجة الحالية ما تزال **متزامنة** (نأخذ عيّنات دفعة ثم نحدّث)، وليست تدريبًا غير متزامن عبر مخزن rollouts.

> Schematic of the RL structure in Wameed-LLM, decoupling the training side, the trajectory side and the rollout side
> مخطط بنية RL في Wameed-LLM، يفصل جهة التدريب وجهة المسارات وجهة الـ rollout

Mapped onto larger systems, it already resembles large-scale RL frameworks such as openrlhf / verl / slime:

- the left side is the training side, responsible for updating the policy
- the right side is the rollout / inference side, responsible for high-throughput sampling
- the two are connected through trajectory and weight synchronisation
- tool execution and environment feedback do not enter the loss directly, but they strongly affect the reward quality of the whole trajectory

وبالقيس على الأنظمة الأكبر، فإن هذه البنية تحمل سمات أطر RL واسعة النطاق مثل openrlhf وverl وslime:

- الجهة اليسرى جهة تدريب مسؤولة عن تحديث policy
- الجهة اليمنى جهة rollout / استدلال مسؤولة عن أخذ العينات عالي الإنتاجية
- يتم الوصل بينهما عبر مزامنة المسارات والأوزان
- لا تدخل نتيجة تنفيذ الأدوات وتغذية البيئة في الـ loss مباشرة، لكنها تؤثر في جودة مكافأة المسار كله

So I regard this implementation as an interesting transitional design inside Wameed-LLM: far from an industrial Agent-training framework, yet it already strings together, at a minimal level, the key elements of **template organisation, tool execution, multi-turn rollout, delayed reward and train/inference separation** (there may currently be nothing more concise than it).

لذلك أرى هذه المعالجة حلاً انتقاليًا ممتعًا داخل Wameed-LLM: فهي بعيدة عن أطر تدريب الوكلاء الصناعية، لكنها تربط أدنى ربط لعناصر أساسية هي **تنظيم القالب، وتنفيذ الأدوات، و rollout متعدد الأدوار، والمكافأة المؤجلة، وفصل التدريب عن الاستدلال** (وربما لا يوجد الآن أبسط منها).

```bash
# Test the final model's Tool-Use ability / اختبار قدرة النموذج النهائي على استخدام الأدوات
python eval_toolcall.py --weight agent

💬: كم الساعة الآن؟
🧠: <tool_call>{"name": "get_current_time", "arguments": {"timezone": "Asia/Riyadh"}}</tool_call>
📞 [Tool Calling]: get_current_time
✅ [Tool Called]: {"datetime": "2026-03-15 21:22:33", "timezone": "Asia/Riyadh"}
🧠: الساعة الآن 21:22 بتاريخ 3/15/2026.

💬: ولّد عددًا عشوائيًا بين 1 و1000 ثم احسب مربّعه
🧠: <tool_call>{"name": "random_number", "arguments": {"min": 1, "max": 1000}}</tool_call>
📞 [Tool Calling]: random_number
✅ [Tool Called]: {"result": 71}
🧠: <tool_call>{"name": "calculate_math", "arguments": {"expression": "71**2"}}</tool_call>
📞 [Tool Calling]: calculate_math
✅ [Tool Called]: {"result": "5041"}
🧠: العدد العشوائي هو 71 ومربّعه 5041.
```

> Tested with the Agent-RL result; supports thinking display, tool selection and multi-turn Tool-Use interaction
> اختُبر بنتيجة تدريب AgentRL، ويدعم عرض التفكير واختيار الأداة والتفاعل متعدد الأدوار مع الأدوات

### 🖊️ RL Summary / ملخص التعلم المعزز

We return to the "**unified framework**": different PO algorithms are essentially just different instantiations of three core components, as the table below shows.

نعود إلى «**الإطار الموحد**»: فمختلف خوارزميات PO ليست إلا تجسيدات مختلفة للمكوّنات الثلاثة الأساسية، كما يبيّن الجدول.

| Algorithm / الخوارزمية | Policy term / حد السياسة $f(r_t)$ | Advantage term / حد الأفضلية $g(A_t)$ | Regularizer / حد التنظيم $h(\text{KL}_t)$ | Models trained / عدد النماذج |
|------|----------------|----------------|----------------------|----------|
| **DPO** | $\log r_w - \log r_l$ | No explicit advantage term / لا حد أفضلية صريح | Implicit in $\beta$ / ضمني في $\beta$ | 1 (2 in the forward pass / 2 في التمرير الأمامي) | 
| **PPO** | $\min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)$ | $A_t$ (usually estimated by the Critic, GAE also possible / تقدّرها Critic أو GAE) | $\beta \cdot \mathbb{E}[\text{KL}]$ | 2 |
| **GRPO** | $\min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)$ | $A_{i,j}=\frac{R_{i,j}-\mu_i}{\sigma_i+\epsilon}$ | $\beta \cdot \text{KL}_t$ | 1 |
| **CISPO** | $\mathrm{clip}(r, 0, \varepsilon_{\mathrm{high}}) \cdot A_t \cdot \log \pi_\theta$ | $\frac{R - \mu}{\sigma}$ | $\beta \cdot \text{KL}_t$ | 1 | 

**Put simply, these RL algorithms are not disconnected: under a unified optimisation view they are natural variants of the same objective resulting from different design trade-offs, forming an elegant and self-consistent whole.**

**وببساطة، ليست خوارزميات RL هذه منعزلة؛ ففي ظل رؤية تحسين موحدة هي مشتقات طبيعية لهدف واحد نتجت عن موازنات تصميم مختلفة، فتُشكّل وحدة أنيقة متسقة داخليًا.**

---

# 📌 Evaluation / التقييم

---

## Ⅰ RoPE Length Extrapolation / استقراء طول RoPE

Wameed-LLM supports length extrapolation of RoPE positional encoding through the YaRN algorithm, so the model can handle sequences longer than the training length more stably.

يدعم Wameed-LLM استقراء طول ترميز المواضع RoPE بخوارزمية YaRN، ليستطيع معالجة نصوص أطول من طول التدريب بثبات أكبر.

For a native torch model, inference with `eval_llm.py` only needs the `--inference_rope_scaling` argument to enable RoPE extrapolation:

بالنسبة لنموذج torch الأصلي، يكفي إضافة معامل `--inference_rope_scaling` عند الاستدلال بـ `eval_llm.py` لتفعيل استقراء RoPE:

```bash
python eval_llm.py --weight full_sft --inference_rope_scaling
```

For a `Transformers`-format model, the same extrapolation can be enabled by adding the following entry to `config.json`:

أما نموذج بصيغة `Transformers` فيمكن تفعيل الاستقراء بإضافة الإعداد التالي إلى `config.json`:

```json
"rope_scaling": {
    "type": "yarn",
    "factor": 16.0,
    "original_max_position_embeddings": 2048,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "attention_factor": 1.0
}
```

Below, using Wameed-LLM as an example, we feed long passages of different lengths and compare the perplexity (PPL) before and after enabling RoPE scaling. In long-text scenarios the PPL drops clearly once YaRN extrapolation is enabled:

في المثال التالي نستخدم Wameed-LLM ونُدخل فقرات بأطوال مختلفة، ثم نقارن درجة الحيرة (PPL) قبل وبعد تفعيل RoPE scaling. نلاحظ أن PPL تنخفض بوضوح في النصوص الطويلة عند تفعيل استقراء YaRN:

<div align="center">
<img src="./images/rope_ppl.png">
</div>

> PPL comparison for Wameed-LLM at different text lengths, with and without YaRN
> مقارنة PPL لـ Wameed-LLM عند أطوال نصوص مختلفة قبل وبعد YaRN

---

## Ⅱ Objective Benchmarks / التقييم الموضوعي

Now for the much-loved `benchmark` part. A few tiny models are compared side by side on C-Eval, CMMLU, ARC-Easy, PIQA, OpenBookQA, HellaSwag and Social-IQa (all but the first two are English datasets).

ونصل إلى فقرة `benchmark` المحببة، إذ نقارن أفقيًا بين عدة نماذج متناهية الصغر على مجموعات C-Eval وCMMLU وARC-Easy وPIQA وOpenBookQA وHellaSwag وSocial-IQa (باستثناء الأوليين فهي مجموعات إنجليزية).

The evaluation framework used is [lm-evaluation](https://github.com/EleutherAI/lm-evaluation-harness)

إطار التقييم المختار هو [lm-evaluation](https://github.com/EleutherAI/lm-evaluation-harness)

```bash
# Install / التثبيت
git clone https://github.com/EleutherAI/lm-evaluation-harness
cd lm-evaluation-harness && pip install -e .
```

```bash
# Start the test / تشغيل الاختبار
# Datasets used: ceval-valid/cmmlu/arc_easy/piqa/openbookqa/hellaswag/social_iqa # to list supported datasets: lm_eval ls tasks / لعرض المجموعات المدعومة
# Instruction models need --apply_chat_template; pure base models such as gpt2 do not. / نماذج التعليمات تحتاج --apply_chat_template، أما النماذج الأساسية كـ gpt2 فلا تحتاجها.
HF_ENDPOINT=https://hf-mirror.com lm_eval --model hf --model_args pretrained="/path/to/model",dtype=auto --tasks "task" --batch_size 16 --device cpu --trust_remote_code --apply_chat_template
```

> Note: this kind of multiple-choice benchmark usually does not let the model generate its own full answer. Given the question context `y` and several candidates `x`, it directly compares the conditional probabilities `p(x | y)` and takes the most probable option as the prediction. If a candidate maps to a single token, comparing that token's predicted probability is enough; if it spans several tokens, the usual practice is to sum the conditional log-probabilities over the whole candidate. The candidates are not necessarily `A`, `B`, `C`, `D` — some datasets have only two options. Consequently random guessing is already a strong lower bound, and models of this size indeed hover around it.
> ملاحظة: هذا النوع من اختبارات الاختيار من متعدد لا يترك النموذج يولّد إجابة من إنشائه، بل يعطي سياق السؤال `y` وبضعة خيارات `x` ويقارن احتمالاتها الشرطية `p(x | y)` مباشرة، ويختار الأعلى احتمالًا كتنبّؤ. وإذا كان الخيار رمزًا واحدًا فتكفي مقارنة احتمال ذلك الرمز؛ وإذا كان عدة رموز فالأشيع جمع لوغاريتمات الاحتمال الشرطي على كامل الخيار. وليست الخيارات بالضرورة `A` و`B` و`C` و`D`، فبعض المجموعات فيها خياران فقط. لذلك تُعد الإجابة العشوائية سقفًا أدنى قويًا، والنماذج بهذا الحجم تدور حوله فعلًا.

No Wameed model has been scored on these benchmarks in this checkout, so no Wameed row is reported below. The table lists third-party small models only as external reference points, taken from their own sources; Wameed-LLM's corpus is dominated by Arabic and it is not aligned to this Chinese/English multiple-choice format, so it would be expected to hover near the random-guess lower bound described in the note. These figures are not a claim of Wameed capability:

لم يُقاس أي نموذج Wameed على هذه المجموعات في هذه النسخة، لذلك لا يوجد صف Wameed في الجدول أدناه. يدرج الجدول نماذج خارجية صغيرة فقط كنقاط مرجعية مأخوذة من مصادر نفسها؛ ومدوّنة Wameed-LLM تهيمن عليها العربية وهي غير مواءَمة لصيغة الاختيار من المتعدد الصينية/الإنجليزية، لذا يُتوقّع أن تدور حول حدّ التخمين العشوائي المبيَّن في الملاحظة. وهذه الأرقام ليست دعوى عن قدرة Wameed:

| model name | from | params | zh (ceval / cmmlu) | en (arc / piqa / obqa / hellaswag / siqa) |
|---|---|---|---|---|
| [Steel-LLM](https://huggingface.co/gqszhanshijin/Steel-LLM) | ZhanShiJin | 1121M | 24.89 / 25.32 | 39.69 / 65.13 / 26.00 / 35.73 / 39.15 |
| [gpt2-medium](https://huggingface.co/openai-community/gpt2-medium) | OpenAI | 360M | 23.18 / 25.00 | 43.60 / 66.38 / 30.20 / 39.38 / 39.10 |
| [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | TinyLlama | 1100M | 25.71 / 25.03 | 54.80 / 74.43 / 35.60 / 60.38 / 43.09 |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | HuggingFace | 135M | 24.44 / 24.71 | 58.50 / 68.17 / 32.80 / 43.15 / 39.46 |
| [Aquila-135M](https://huggingface.co/BAAI/Aquila-135M-Instruct) | BAAI | 135M | 25.19 / 25.10 | 54.59 / 67.52 / 34.40 / 41.67 / 39.66 |

> **The resolution of this table**: `lm_eval` reports a `stderr` for every metric, determined mainly by the test-set size, so the values below apply approximately to all models in the table (they vary slightly with accuracy):
>
> | Dataset / المجموعة | obqa | ceval | piqa | siqa | arc | hellaswag | cmmlu |
> |---|---|---|---|---|---|---|---|
> | Samples / عدد العينات | 500 | ~1.3k | 1838 | 1954 | 2376 | 10042 | 11582 |
> | ± standard error / الخطأ المعياري | **1.9** | 1.2 | 1.2 | 1.1 | 0.9 | 0.5 | **0.4** |
>
> When comparing two models the standard error of the difference is about `√2` times that of a single value. So differences below roughly 5 points on obqa and 3 points on ceval / piqa / siqa are not enough to tell the models apart — which is also why the ordering of same-magnitude models here should not be over-interpreted.
> **دقة هذا الجدول**: يُخرج `lm_eval` خطأً معياريًا `stderr` لكل مقياس، ويتحدّد أساسًا بحجم مجموعة الاختبار، لذا تنطبق القيم أدناه تقريبًا على كل النماذج في الجدول (تتغيّر قليلًا مع الدقة):
>
> وعند مقارنة نموذجين فإن الخطأ المعياري للفرق يساوي نحو `√2` ضعف الخطأ الفردي. لذا أي فرق أقل من نحو 5 نقاط في obqa و3 نقاط في ceval / piqa / siqa لا يكفي للتمييز بين النموذجين — وهذا يفسّر لماذا لا ينبغي المبالغة في تفسير ترتيب النماذج المتقاربة الحجم في هذا الجدول.

<details>
<summary><strong>Additional notes (source / no contamination / reproduction) / ملاحظات إضافية (المصدر / عدم التلوث / إعادة الإنتاج)</strong></summary>

The 7 datasets used here do not overlap with this repository's training corpora, so data contamination is not expected. As a caveat, fine-tuning directly on overlapping data badly distorts scores for such small models, so any benchmark result must always be read together with its training-data provenance.

لا تتقاطع المجموعات السبع المستخدمة هنا مع متون التدريب في هذا المستودع، لذا لا يُتوقَّع وجود تلوث في البيانات. وكتحفّظ، فإن الضبط الدقيق على بيانات متقاطعة يُشوّه درجات النماذج الصغيرة بوضوح، لذلك يجب قراءة أي نتيجة تقييم دائمًا مع مصدر بيانات تدريبها.

For this kind of benchmark the bottleneck of a small model is not necessarily knowledge itself — it may simply be an unaligned input format, so a model that has not been aligned to the multiple-choice template will score low even when it understands the content. No Wameed score is reported above; this note describes the methodology only.

في هذا النوع من التقييمات قد لا تكون عنق الزجاجة في النموذج الصغير مكمونة في المعرفة ذاتها، بل في عدم مواءمة صيغة الإدخال، فهو يسجّل منخفضًا حتى لو فهم المحتوى. ولا تُدرَج أعلاه أي درجة لـ Wameed؛ هذه الملاحظة تصف المنهجية فحسب.

</details>

# 📌 Deployment / النشر والتكامل

## 🔧 Model conversion / تحويل النموذج

* [./scripts/convert_model.py](./scripts/convert_model.py) can convert between the `torch` and `transformers` model formats in both directions.
* [./scripts/convert_model.py](./scripts/convert_model.py) يُستخدم للتحويل في الاتجاهين بين صيغة `torch` وصيغة `transformers`.
* Native Wameed conversion is driven from the CLI and routes through the verified strict CPU loader: it resolves the single certified generation, validates dimensions and stage, never mutates the source artifacts, and refuses unverified chat weights. Historical unrecorded raw weights require `--task_mode pretrain --allow_legacy 1 --expected_legacy_sha256 <sha256>`. Example: `python scripts/convert_model.py --save_dir ./out --weight full_sft --task_mode chat --output_dir ./wameed-3`.
* التحويل الأصلي لـ Wameed يُنفَّذ من سطر الأوامر عبر المُحمِّل الصارم الموثّق: يختار الجيل الموثّق الوحيد ويتحقق من الأبعاد والمرحلة ولا يغيّر ملفات المصدر ويرفض أوزان المحادثة غير الموثّقة. الأوزان الخام التاريخية غير المسجّلة تتطلب `--task_mode pretrain --allow_legacy 1 --expected_legacy_sha256 <sha256>`. مثال: `python scripts/convert_model.py --save_dir ./out --weight full_sft --task_mode chat --output_dir ./wameed-3`.
* Unless stated otherwise, the models on the `Wameed-LLM` mainline are usually provided in `Transformers` format; if you use native `torch` weights, run the `torch2transformers` conversion first.
* ما لم يُذكر خلاف ذلك، نماذج خط Wameed-LLM الرئيسي تُوفَّر عادةً بصيغة Transformers؛ وإذا استخدمت أوزان torch الأصلية فنفّذ تحويل torch2transformers أولًا.

## 🖥️ API service interface based on Wameed-LLM / واجهة خدمة API مبنية على Wameed-LLM

* [./scripts/serve_openai_api.py](./scripts/serve_openai_api.py) provides an OpenAI-API-compatible lightweight chat service, making it easy to connect your own model to third-party UIs such as FastGPT, OpenWebUI and Dify.
* [./scripts/serve_openai_api.py](./scripts/serve_openai_api.py) يوفّر خدمة دردشة خفيفة متوافقة مع OpenAI API، ليسهل ربط نموذجك بواجهات خارجية مثل FastGPT وOpenWebUI وDify.
* The current interface additionally supports fields such as `reasoning_content`, `tool_calls` and `open_thinking`, which fits Tool Calling / Thinking scenarios directly.
* تدعم الواجهة الحالية أيضًا حقولًا مثل `reasoning_content` و`tool_calls` و`open_thinking`، وهي مناسبة مباشرة لسيناريوهات Tool Calling / Thinking.
* The server is chat-only and discovers the single certified `full_sft` generation when dimensions are omitted (no hardcoded 768), rejects unverified chat models, and uses the shared SFT-aligned prompt formatter plus first-real-stop termination in both streamed and non-streamed responses. Client overrides and API endpoint behavior are preserved.
* الخادم للمحادثة فقط ويكتشف جيل `full_sft` الموثّق الوحيد عند حذف الأبعاد (بلا افتراض 768)، ويرفض نماذج المحادثة غير الموثّقة، ويستخدم منسّق المطالبات المشترك مع التوقف عند أول رمز نهاية حقيقي في الاستجابات المبثوثة وغير المبثوثة مع الحفاظ على تخطيات العميل وسلوك نقطة API.

* A typical directory layout of the weights looks like this:
* يكون هيكل المجلدات للأوزان كما في المثال:
    ```
    wameed (root dir)
    ├─<Wameed-Model-Name> (e.g. wameed-3 / مثال wameed-3)
    |  ├── config.json
    |  ├── generation_config.json
    |  ├── model_wameed.py (optional, depending on how the model is exported)
    |  ├── pytorch_model.bin or model.safetensors
    |  ├── special_tokens_map.json
    |  ├── tokenizer_config.json
    |  ├── tokenizer.json
    ```

* Start the server / تشغيل الخادم
    ```bash
    cd scripts && python serve_openai_api.py
    ```
* Test the service endpoint / اختبار واجهة الخدمة
    ```bash
    cd scripts && python chat_api.py
    ```
* Example API request (OpenAI API compatible) / مثال على طلب API (متوافق مع صيغة OpenAI)
    ```bash
    curl http://localhost:8998/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{ 
        "model": "model-identifier",
        "messages": [ 
          { "role": "user", "content": "ما أعلى جبل في العالم؟" } 
        ], 
        "temperature": 0.7, 
        "max_tokens": 1024,
        "stream": true,
        "open_thinking": true
    }'
    ```

## [SGLang](https://github.com/sgl-project/sglang)

SGLang is a high-performance LLM inference engine supporting optimisations such as RadixAttention and continuous batching, giving low latency and high throughput.

SGLang محرك استدلال عالي الأداء للنماذج اللغوية الكبيرة، يدعم تقنيات تحسين مثل RadixAttention والمعالجة الدفعية المستمرة، مما يوفر زمن استجابة منخفضًا وإنتاجية عالية.

> ⚠️ A CUDA environment is required; use it if you need it. SGLang can also be selected as the rollout / inference engine in the RL training scripts to raise training throughput.
> ⚠️ يتطلب بيئة CUDA، استخدمه عند الحاجة. ويمكن أيضًا اختيار SGLang كمحرك rollout / استدلال في سكربتات التدريب المعزز لرفع إنتاجية التدريب.

Start the model as an OpenAI-compatible API server:

لتشغيل النموذج في شكل OpenAI-compatible API server:

```bash
python -m sglang.launch_server --model-path /path/to/model --attention-backend triton --host 0.0.0.0 --port 8998
```

## [vllm](https://github.com/vllm-project/vllm)

vLLM is one of the most widely used efficient inference frameworks; it is good for quickly deploying large models while balancing VRAM utilisation and throughput well.

vLLM من أكثر أطر الاستدلال الفعّال استخدامًا حاليًا؛ فهي مناسبة للنشر السريع للنماذج الكبيرة مع توازن جيد بين استغلال ذاكرة العرض والإنتاجية.

> ⚠️ A CUDA environment is required; use it if you need it.
> ⚠️ يتطلب بيئة CUDA، استخدمه عند الحاجة.

Start the model as an OpenAI-compatible API server:

لتشغيل النموذج في شكل OpenAI-compatible API server:

```bash
vllm serve /path/to/model --model-impl transformers --served-model-name "wameed" --port 8998
```

## [llama.cpp](https://github.com/ggerganov/llama.cpp)

llama.cpp is a lightweight and practical C++ inference framework that can be used directly from the command line, supports multi-threaded inference and offers some GPU acceleration options.

llama.cpp إطار استدلال بلغة C++ خفيف وعملي، يمكن استخدامه مباشرة من سطر الأوامر، ويدعم الاستدلال متعدد الخيوط وبعض حلول تسريع GPU.

**Directory layout**: it is recommended to put `llama.cpp` at the same level as the model directory

**هيكل المجلدات**: يُنصح بوضع `llama.cpp` في نفس مستوى مجلد النموذج

```
parent/
├── project/           # your project directory / مجلد مشروعك
│   ├── wameed model path/   # HuggingFace-format model directory / مجلد النموذج بصيغة HuggingFace
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   └── ...
│   └── ...
└── llama.cpp/         # llama.cpp project directory / مجلد مشروع llama.cpp
    ├── build/
    ├── convert_hf_to_gguf.py
    └── ...
```

0. Install it following the `llama.cpp` official documentation (dependencies such as `cmake`)

٠. أكمل التثبيت بالرجوع إلى وثائق `llama.cpp` الرسمية (مثل اعتماديات `cmake`)

1. Append the following at the end of the `get_vocab_base_pre` function in `convert_hf_to_gguf.py`:

١. أضف ما يلي في نهاية الدالة `get_vocab_base_pre` في الملف `convert_hf_to_gguf.py`:

```python
# Add Wameed-LLM tokenizer support (here a compatible entry such as qwen2 is temporarily reused)
if res is None:
    res = "qwen2"
```

2. Convert the HuggingFace-format wameed model to GGUF:

٢. حوّل نموذج wameed بصيغة HuggingFace إلى GGUF:

```bash
# Run this inside the llama.cpp directory; the corresponding gguf file is generated in the model directory
python convert_hf_to_gguf.py /path/to/wameed-model
```

3. Quantise the model (optional) / تكميم النموذج (اختياري)

```bash
./build/bin/llama-quantize /path/to/model/xxxx.gguf /path/to/model/xxxx.q8.gguf Q8_0
```

4. Command-line inference test / اختبار الاستدلال من سطر الأوامر

```bash
./build/bin/llama-cli -m /path/to/model/xxxx.gguf
```

## [MNN](https://github.com/alibaba/MNN)

MNN is an on-device AI inference engine supporting lightweight deployment and high-performance inference for many LLMs.

MNN محرك استدلال للذكاء الاصطناعي موجّه للأجهزة الطرفية، يدعم النشر خفيف الوزن والاستدلال عالي الأداء للعديد من نماذج LLM.

1. Model conversion / تحويل النموذج
```bash
cd MNN/transformers/llm/export
# Export an MNN model quantised to 4-bit HQQ / صدّر نموذج MNN مكمّمًا إلى 4-bit HQQ
python llmexport.py --path /path/to/model/ --export mnn --hqq --dst_path model-path-mnn
```

2. Test on Mac or mobile / الاختبار على Mac أو الهاتف
```bash
./llm_demo /path/to/model-path-mnn/config.json prompt.txt
```
Or download the APP to test / أو تنزيل التطبيق لإجراء الاختبار

> For more usage of the third-party frameworks above, please refer to their official documentation 😊
> لمزيد من الاستخدامات الخاصة بأطر الطرف الثالث أعلاه، يرجى الرجوع إلى وثائقها الرسمية 😊

# 🛠️ Troubleshooting & FAQ / استكشاف الأخطاء وحلولها

## Ⅰ Common problems / مشاكل شائعة

| Problem / المشكلة | Fix / الحل |
|---|---|
| `pip install` fails on `torch` / فشل تثبيت torch | Install PyTorch from the official index first, then rerun `pip install -r requirements.txt` / ثبّت PyTorch من مصدره الرسمي أولًا ثم أعد تثبيت المتطلبات |
| `python.exe application error` or out-of-memory / خطأ التطبيق أو نفاد الذاكرة | Lower `--batch_size`, raise `--accumulation_steps`, or use a smaller `--hidden_size` / قلّل حجم الدفعة أو زِد خطوات التجميع أو استخدم بُعد نموذج أصغر |
| DataLoader crashes on Windows / تعطل محمّل البيانات على ويندوز | Keep `--num_workers 0` (the default on Windows) / أبقِ عدد خيوط التحميل صفرًا وهو الافتراضي على ويندوز |
| `bfloat16` not supported / عدم دعم bfloat16 | Use `--dtype float16` on older GPUs, or `--dtype float32` on CPU / استخدم float16 على البطاقات القديمة أو float32 على المعالج |
| `.\venv\Scripts\Activate.ps1` is blocked / منع تفعيل البيئة الافتراضية | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` / طبّق سياسة التنفيذ للمستخدم الحالي |
| CUDA out of memory during RL / امتلاء ذاكرة CUDA أثناء التدريب المعزز | Reduce `--batch_size`, set `--use_compile 0`, or pick the `torch` rollout engine / قلّل حجم الدفعة أو عطّل torch.compile أو اختر محرك rollout الخاص بـ torch |
| The WebUI lists no model / لا تعرض واجهة الويب أي نموذج | Copy the Transformers-format folder into `./scripts/`; `web_demo.py` only scans that directory / انسخ مجلد نموذج Transformers إلى scripts/ لأن web_demo يفحص هذا المجلد فقط |
| Training restarts from the beginning / يعيد التدريب البدء من الصفر | Add `--from_resume 1` (pretrain/full_sft); a refused resume exits nonzero and leaves prior outputs unchanged; the saved state lives in `./checkpoints/` / أضف --from_resume 1 (للتدريب المسبق وضبط التعليمات)؛ الاستئناف المرفوض يخرج برمز غير صفري ويترك المخرجات السابقة دون تغيير، والحالة في مجلد checkpoints |
| Loading a model fails with a dimension, stage or legacy error / فشل تحميل النموذج بخطأ أبعاد أو مرحلة أو وزن قديم | Omit `--hidden_size/--num_hidden_layers/--use_moe` to discover the single certified generation; use `--task_mode pretrain` for raw weights; historical raw needs `--allow_legacy 1` and `--expected_legacy_sha256`; unverified chat weights are refused / احذف أبعاد النموذج لاكتشاف الجيل الموثّق الوحيد، واستخدم `--task_mode pretrain` للأوزان الخام، والأوزان الخام التاريخية تحتاج `--allow_legacy 1` وبصمة متوقعة، وتُرفض أوزان المحادثة غير الموثّقة |
| Tool-call test reports an unknown timezone / أبلغ اختبار الأدوات عن منطقة زمنية مجهولة | Use one of the zones listed in `trainer/train_agent.py` (for example `Asia/Riyadh`) / استخدم إحدى المناطق المدرجة في train_agent.py مثل Asia/Riyadh |

## Ⅱ FAQ / أسئلة شائعة

- **Can the project run on a CPU?** Yes — the documented dense pretraining (384×6, ~14.2 M params) ran on a CPU, and small tests like `train_lora.py` also fit on CPU. A GPU mainly speeds up the larger reference presets and the RL stages. / هل يمكن التشغيل بالمعالج المركزي؟ نعم — التدريب المسبق الكثيف الموثّق (384×6 ونحو 14.2 مليون مُعامل) جرى على المعالج، والتجارب الصغيرة مثل train_lora.py تعمل عليه أيضًا؛ والبطاقة تسرّع أساسًا الإعدادات المرجعية الأكبر ومراحل التعلم المعزز.
- **Why a small vocabulary?** The Arabic BPE tokenizer ships with 8 192 entries; a small vocabulary shrinks the embedding and output layers, which dominate the parameter budget of a ~14 M model. / لماذا المفردات صغيرة؟ المجزّئ العربي يُوزَّع بـ 8192 رمزًا، والمفردات الصغيرة تقلّص طبقتي التضمين والإخراج اللتين تستحوذان على ميزانية المعاملات في نموذج بحجم 14 مليون مُعامل تقريبًا.
- **Is a chat model provided?** No finished chat/`Zero` model has been produced or published in this checkout; a chat model additionally requires running SFT (see the honest notes in the Experiments section). / هل يُقدَّم نموذج حوار؟ لم يُنتَج ولا يُنشَر أي نموذج حوار/Zero في هذه النسخة؛ نموذج الحوار يحتاج فوق ذلك تشغيل مرحلة الضبط (راجع الملاحظات الصريحة في قسم التجارب).
- **Do I still need a separate Tool-Calling training round?** No, the tool-call samples are already mixed into the mainline SFT data. / هل أحتاج جولة تدريب منفصلة لاستدعاء الأدوات؟ لا، فعينات Tool Call مدمجة أصلًا في بيانات SFT الرئيسية.
- **How do I get a longer context without training?** Enable YaRN extrapolation, either with `--inference_rope_scaling` in `eval_llm.py` or through the RoPE fields written into `config.json`. / كيف أحصل على سياق أطول دون تدريب؟ فعّل استقراء YaRN عبر --inference_rope_scaling في eval_llm.py أو بضبط حقول RoPE في config.json.
- **Are there Wameed benchmark scores?** No Wameed model was scored on the objective benchmarks in this checkout, so none is reported; a small Arabic-first model not aligned to the multiple-choice template would be expected to sit near the random-guess lower bound. / هل توجد درجات اختبارات لـ Wameed؟ لم يُقَس أي نموذج Wameed على التقييمات الموضوعية في هذه النسخة فلا تُدرَج درجات؛ ويُتوقَّع لنموذج صغير يغلب عليه العربية وغير مواءَم على قالب الاختيار من متعدد أن يدور حول حدّ التخمين العشوائي الأدنى.

---

# 🤝 Contributing / المساهمة

Documentation fixes, bug reports, new training recipes and evaluation results are all welcome. / تصحيحات الوثائق وتقارير الأخطاء وصفقات التدريب الجديدة ونتائج التقييم كلها مرحّب بها.

1. Open an issue with the exact command, the full log and the configuration you used (`hidden_size`, data path, GPU model). / افتح مسألة تذكر فيها الأمر الكامل والسجل والإعدادات المستخدمة.
2. Send small, reviewable pull requests — one topic per pull request, with the motivation and the measured effect. / أرسل طلبات سحب صغيرة قابلة للمراجعة، موضوع واحد لكل طلب مع الدافع والنتيجة المقاسة.
3. Keep the code style of the repository: native PyTorch implementations, no extra framework wrappers, and `English / Arabic` comments. / حافظ على أسلوب الشيفرة: PyTorch أصلي دون أغلفة إضافية وتعليقات بالإنجليزية والعربية.
4. Verify every changed Python file compiles: `python -m py_compile <file>`; keep documentation bilingual and inside this README. / تحقق من سلامة كل ملف معدّل عبر python -m py_compile، وأبقِ التوثيق ثنائي اللغة داخل هذا الملف.
5. Do not delete the corpora in `./dataset/` or the weights in `./out/`; they are the reference state of the mainline. / لا تحذف مجموعات البيانات في dataset ولا الأوزان في out، فهي الحالة المرجعية للخط الرئيسي.
6. Update this file whenever behaviour changes: it is the single documentation entry point of the project. / حدّث هذا الملف كلما تغيّر السلوك، فهو نقطة التوثيق الوحيدة للمشروع.

---

# 📜 Code of Conduct / مدونة السلوك

## Our pledge / تعهدنا

We as members, contributors and leaders pledge to make participation in our community a safe and respectful experience for everyone, regardless of age, body size, visible or invisible disability, ethnicity, sex characteristics, gender identity and expression, level of experience, education, socio-economic status, nationality, personal appearance, race, religion, or sexual identity and orientation. We pledge to act and interact in ways that contribute to a welcoming, diverse, inclusive and healthy community.  
نتعهد نحن أعضاءً ومساهمين وقادةً بجعل المشاركة في مجتمعنا تجربة آمنة ومحترمة للجميع، بغضّ النظر عن العمر أو الشكل أو القدرة الجسدية أو العرق أو الدين أو الهوية أو مستوى الخبرة. ونتعهد بالتصرف بما يبني مجتمعًا مرحّبًا ومتنوعًا وشاملًا وسليمًا.

## Our standards / معاييرنا

Examples of behaviour that contributes to a positive environment:

* Demonstrating empathy and kindness toward other people. / التعاطف واللطف مع الآخرين.
* Being respectful of differing opinions, viewpoints and experiences. / احترام الآراء والرؤى والتجارب المختلفة.
* Giving and gracefully accepting constructive feedback. / تقديم الملاحظات البنّاءة وقبولها برحابة.
* Accepting responsibility and apologising to those affected by our mistakes, and learning from the experience. / تحمّل المسؤولية والاعتذار عمّن تضرّر من أخطائنا والتعلم من التجربة.
* Focusing on what is best for the community, not only for ourselves. / تقديم مصلحة المجتمع على المصلحة الفردية.

Examples of unacceptable behaviour:

* The use of sexualised language or imagery, and sexual attention or advances of any kind. / استخدام لغة أو صور ذات طابع جنسي أو توجيه انتباه أو مضايقة من هذا النوع.
* Trolling, insulting or derogatory comments, and personal or political attacks. / الاستفزاز أو الإهانة أو الهجمات الشخصية أو السياسية.
* Public or private harassment. / التحرش العلني أو الخاص.
* Publishing others' private information, such as a physical or email address, without their explicit permission. / نشر معلومات الآخرين الخاصة دون إذن صريح.
* Other conduct which could reasonably be considered inappropriate in a professional setting. / أي سلوك آخر يُعد غير لائق في سياق مهني.

## Enforcement responsibilities / مسؤوليات التنفيذ

Community leaders are responsible for clarifying and enforcing the standards above and will take appropriate and fair corrective action in response to any behaviour they deem inappropriate, threatening, offensive or harmful. They have the right and responsibility to remove, edit or reject comments, commits, code, wiki edits, issues and other contributions that are not aligned to this Code of Conduct, and will communicate reasons for moderation decisions when appropriate.  
يقود مسؤولو المجتمع توضيح المعايير وتطبيقها، ويتخذون إجراءات تصحيحية مناسبة وعادلة إزاء أي سلوك غير لائق أو تهديدي أو مسيء أو ضار، ولهم حق إزالة أو تعديل أو رفض التعليقات أو الالتزامات أو الشيفرة أو المساهمات غير المتوافقة مع هذه المدونة مع بيان الأسباب عند اللزوم.

## Scope / النطاق

This Code of Conduct applies within all community spaces, and also when an individual officially represents the community in public spaces — for example with an official e-mail address, a social-media account, or as an appointed representative at an online or offline event.  
تنطبق هذه المدونة داخل كل فضاءات المجتمع، وأيضًا عندما يمثّل فردٌ المجتمع رسميًا في فضاءات عامة، كاستخدام بريد إلكتروني رسمي أو حساب تواصل اجتماعي أو الحضور ممثلًا للمجتمع في فعالية.

## Enforcement / آليات التنفيذ

Instances of abusive, harassing or otherwise unacceptable behaviour may be reported to the community leaders responsible for enforcement through the project's issue tracker or contact channels. All complaints are reviewed and investigated promptly and fairly. All community leaders are obligated to respect the privacy and security of the reporter of any incident.  
تُبلَّغ حالات الإساءة أو التحرش أو السلوك غير المقبول إلى مسؤولي التنفيذ عبر أدوات تتبع المسائل أو قنوات التواصل الخاصة بالمشروع، وتُراجَع كل الشكاوى وتُحقَّق بسرعة وإنصاف، مع التزام القادة بحماية خصوصية المبلِّغ وأمنه.

## Enforcement guidelines / إرشادات التنفيذ

Community leaders will follow these Community Impact Guidelines when deciding the consequences of any action they deem in violation of this Code of Conduct:

### 1. Correction / تصحيح

**Community Impact**: use of inappropriate language or other behaviour deemed unprofessional or unwelcome.  
**Consequence**: a private, written warning from community leaders, providing clarity around the nature of the violation and an explanation of why the behaviour was inappropriate. A public apology may be requested.  
**أثرها على المجتمع**: استخدام لغة غير لائقة أو سلوك غير مهني. **النتيجة**: تحذير خطي خاص من قادة المجتمع يوضح طبيعة المخالفة وسبب عدم لياقة السلوك، وقد يُطلب اعتذار علني.

### 2. Warning / إنذار

**Community Impact**: a violation through a single incident or series of actions.  
**Consequence**: a warning with consequences for continued behaviour, no interaction with the people involved — including unsolicited interaction with those enforcing the Code of Conduct — for a specified period, covering both community spaces and external channels such as social media. Violating these terms may lead to a temporary or permanent ban.  
**أثرها**: مخالفة بواقعة واحدة أو بسلسلة أفعال. **النتيجة**: إنذار مع عواقب للاستمرار، ومنع التفاعل مع المعنيين لفترة محددة في فضاءات المجتمع والقنوات الخارجية، وقد يؤدي خرق الشروط إلى حظر مؤقت أو دائم.

### 3. Temporary Ban / حظر مؤقت

**Community Impact**: a serious violation of community standards, including sustained inappropriate behaviour.  
**Consequence**: a temporary ban from any sort of interaction or public communication with the community for a specified period, with no public or private interaction with the people involved, including unsolicited interaction with those enforcing the Code of Conduct. Violating these terms may lead to a permanent ban.  
**أثرها**: مخالفة جسيمة لمعايير المجتمع، أو سلوك غير لائق مستمر. **النتيجة**: حظر مؤقت من أي تفاعل أو تواصل عام مع المجتمع لفترة محددة، مع منع أي تواصل مع المعنيين، وخرق ذلك قد يفضي إلى حظر دائم.

### 4. Permanent Ban / حظر دائم

**Community Impact**: demonstrating a pattern of violation of community standards, including sustained inappropriate behaviour, harassment of an individual, or aggression toward or disparagement of classes of individuals.  
**Consequence**: a permanent ban from any sort of public interaction within the community.  
**أثرها**: نمط متكرر من مخالفة معايير المجتمع أو مضايقة فرد أو عدوان أو تحقير لفئات من الأشخاص. **النتيجة**: حظر دائم من أي تفاعل عام داخل المجتمع.

---

# 📌 Acknowledgements / الشكر والتقدير

> [!NOTE]
> If the `Wameed-LLM` family of projects has been useful to you, a ⭐ on GitHub is welcome<br/>
> إذا كان مشروع Wameed-LLM وعائلته مفيدًا لك، فنحن نقدّر وضع ⭐ على GitHub<br/>
> This documentation is long and omissions are unavoidable; feedback via Issues or a PR to improve the project together is very welcome<br/>
> طول هذه الوثائق يجعل وجود بعض السهو أمرًا شبه حتمي، نرحّب بملاحظاتك عبر Issues أو بتقديم PR لتحسين المشروع معًا<br/>
> Your support and suggestions are both important driving forces for this project's continuous iteration!<br/>
> دعمكم واقتراحاتكم كلاهما محرك مهم لاستمرار تطور هذا المشروع!

## 😊 Special thanks / شكر خاص

Thanks to the following excellent papers and projects:

شكرًا للأوراق والمشاريع المتميزة التالية:

- [https://github.com/meta-llama/llama3](https://github.com/meta-llama/llama3)
- [https://github.com/karpathy/llama2.c](https://github.com/karpathy/llama2.c)
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
- [Mistral-MoE](https://arxiv.org/pdf/2401.04088)
- [https://github.com/Tongjilibo/build_MiniLLM_from_scratch](https://github.com/Tongjilibo/build_MiniLLM_from_scratch)
- [https://github.com/jzhang38/TinyLlama](https://github.com/jzhang38/TinyLlama)
- [https://github.com/AI-Study-Han/Zero-Chatgpt](https://github.com/AI-Study-Han/Zero-Chatgpt)
- [https://github.com/xusenlinzy/api-for-open-llm](https://github.com/xusenlinzy/api-for-open-llm)

---

# 🎓 Citation / الاستشهاد

If `Wameed-LLM` is useful for your research or work, please cite:

إذا كان `Wameed-LLM` مفيدًا في بحثك أو عملك، فيسرّنا الاستشهاد به:

```bibtex
@misc{wameed-llm,
  title  = {WAMEED-LLM: Arabic Small Language Model Trained from Scratch},
  author = {Wameed-LLM Contributors},
  year   = {2026},
  note   = {Wameed-LLM: an Arabic small language model trained from scratch}
}
```

