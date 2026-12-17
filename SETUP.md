# WAMEED-LLM — Setup Guide (Windows PowerShell)

# WAMEED-LLM — دليل الإعداد (Windows PowerShell)

**Arabic Small Language Model from Scratch — based on the wameed architecture.** / **نموذج لغوي صغير عربي مبني من الصفر — استنادًا إلى بنية wameed.**

---

## 1. Prerequisites / المتطلبات الأساسية

- Python `3.9+` (tested with `3.10`) / بايثون الإصدار `3.9+` (تمت التجربة على `3.10`)
- Git (optional, for cloning the repository) / أداة Git (اختيارية لاستنساخ المستودع)
- NVIDIA GPU with CUDA for real training (a CPU can only run tiny smoke tests) / بطاقة رسومية من NVIDIA مدعومة بـ CUDA للتدريب الفعلي، أما المعالج المركزي فيصلح فقط لتجارب صغيرة جدًا
- About `8 GB` free disk space for checkpoints and datasets / نحو `8 جيجابايت` مساحة حرة لنقاط التوقف ومجموعات البيانات

Check your Python version first / تحقق من إصدار بايثون أولًا:

```powershell
python --version
```

---

## 2. Create the virtual environment / إنشاء البيئة الافتراضية

Run the commands below from the project root (`C:\Users\Misrtech\Sources\wameed-llm`): / نفّذ الأوامر التالية من جذر المشروع:

```powershell
# 1. Create the venv folder / 1. إنشاء مجلد البيئة الافتراضية
python -m venv venv

# 2. Activate it / 2. تفعيل البيئة
.\venv\Scripts\Activate.ps1

# 3. Install the dependencies / 3. تثبيت الاعتماديات
pip install -r requirements.txt
```

After activation the prompt starts with `(venv)`. / بعد التفعيل يبدأ سطر الأوامر بـ `(venv)`.

### If activation is blocked by PowerShell / إذا منع PowerShell التفعيل

PowerShell blocks unsigned scripts by default. Allow them for the current user only: / يمنع PowerShell السكربتات غير الموقّعة افتراضيًا، لذا اسمح بها للمستخدم الحالي فقط:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

Alternative if you cannot change the policy / بديل في حال تعذر تغيير السياسة:

```powershell
.\venv\Scripts\activate.bat   # cmd.exe only / خاص بسطر أوامر cmd فقط
```

### PyTorch with CUDA / مكتبة PyTorch مع CUDA

`torch` is commented out in `requirements.txt` so that every platform can choose the right build. Install it manually: / مكتبة `torch` معطّلة بالتعليق في `requirements.txt` ليختار كل منصة النسخة المناسبة، ثبّتها يدويًا:

```powershell
# CUDA 12.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU only / نسخة المعالج المركزي فقط
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Verify / للتحقق:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 3. Project layout & data check / هيكل المشروع وفحص البيانات

```
wameed-llm/
├── dataset/                     # Tokenizer + training corpora / المجزّئ + بيانات التدريب
│   ├── pretrain_t2t_mini.jsonl  # Pretraining samples / عيّنات التدريب المسبق
│   ├── wameed_tokenizer.json    # Arabic BPE tokenizer (fast) / مجزّئ BPE العربي (سريع)
│   ├── wameed_tokenizer.txt     # Arabic BPE vocabulary (text) / مفردات BPE العربية (نص)
│   └── lm_dataset.py            # Dataset classes / أصناف مجموعات البيانات
├── model/                       # Architecture + default tokenizer / البنية + المجزّئ الافتراضي
├── trainer/                     # Training scripts / سكربتات التدريب
├── scripts/                     # Conversion, API server, web demo / التحويل وواجهة الخدمة والعرض
├── out/                         # Trained weights (*.pth) / أوزان النموذج المدرب
└── checkpoints/                 # Resume states / حالات الاستئناف
```

Make sure the Wameed data files exist and are never deleted: / تأكد من وجود ملفات بيانات Wameed وألّا تُحذف أبدًا:

```powershell
Get-ChildItem .\dataset\pretrain_t2t_mini.jsonl, .\dataset\wameed_tokenizer.json, .\dataset\wameed_tokenizer.txt
```

> Note: the training scripts load the tokenizer from the `model/` folder (hard-coded default `tokenizer_path='../model'` in `trainer/trainer_utils.py`). To train with the Arabic Wameed tokenizer, copy `dataset/wameed_tokenizer.json` to `model/tokenizer.json` (and keep a matching `model/tokenizer_config.json`), or pass another folder to `init_model`.
>
> ملاحظة: تقرأ سكربتات التدريب المجزّئ من مجلد `model/` (القيمة الافتراضية `tokenizer_path='../model'` في الملف `trainer/trainer_utils.py`). وللتدريب بالمجزّئ العربي الخاص بـ Wameed انسخ `dataset/wameed_tokenizer.json` إلى `model/tokenizer.json` (مع إبقاء `model/tokenizer_config.json` مطابقًا)، أو مرّر مجلدًا آخر إلى `init_model`.

---

## 4. Run training / تشغيل التدريب

All training scripts must be launched from the `trainer` directory. / يجب تشغيل جميع سكربتات التدريب من داخل مجلد `trainer`.

```powershell
cd .\trainer
```

### 4.1 Pretraining (required) / التدريب المسبق (إلزامي)

```powershell
# Single GPU / بطاقة واحدة
python train_pretrain.py --hidden_size 768 --epochs 2 --batch_size 32 --learning_rate 5e-4

# Multi-GPU (torchrun) / بطاقات متعددة
torchrun --nproc_per_node 2 train_pretrain.py --hidden_size 768

# Quick smoke test on a small model / تجربة سريعة على نموذج صغير
python train_pretrain.py --hidden_size 128 --num_hidden_layers 4 --epochs 1 --save_interval 200
```

> Weights are saved to `../out/pretrain_{hidden_size}.pth` every `save_interval` steps. / تُحفظ الأوزان في `../out/pretrain_{hidden_size}.pth` كل `save_interval` خطوة.

### 4.2 Supervised fine-tuning (required) / الضبط الخاضع للإشراف (إلزامي)

```powershell
python train_full_sft.py --hidden_size 768 --epochs 2 --batch_size 16 --data_path ../dataset/sft_t2t_mini.jsonl
```

### 4.3 Optional stages / المراحل الاختيارية

```powershell
python train_lora.py --hidden_size 768 --lora_name lora_identity --data_path ../dataset/lora_identity.jsonl
python train_dpo.py --hidden_size 768 --batch_size 8
python train_ppo.py --hidden_size 768
python train_grpo.py --hidden_size 768
python train_agent.py --hidden_size 768
python train_distillation.py --hidden_size 768
```

### 4.4 Resume an interrupted run / استئناف تدريب متوقف

```powershell
python train_pretrain.py --hidden_size 768 --from_resume 1
```

> `--from_resume 1` reads the last state from `../checkpoints` (for example `pretrain_128_resume.pth`). / تقرأ القيمة `1` آخر حالة من `../checkpoints` مثل `pretrain_128_resume.pth`.

---

## 5. Evaluate and chat with the model / تقييم النموذج والحوار معه

```powershell
# Back to the project root / عُد إلى جذر المشروع
cd ..

# Quick sanity check of a trained weight / فحص سريع لوزن مدرَّب
python eval_llm.py --weight pretrain --hidden_size 768

# Longer context without re-training (YaRN extrapolation) / سياق أطول دون إعادة تدريب (استقراء YaRN)
python eval_llm.py --weight full_sft --hidden_size 768 --inference_rope_scaling

# Local web chat interface / واجهة حوار ويب محلية
streamlit run .\scripts\web_demo.py

# OpenAI-compatible API server / خادم واجهة متوافقة مع OpenAI
python .\scripts\serve_openai_api.py
```

---

## 6. Common problems / مشاكل شائعة

| Problem / المشكلة | Fix / الحل |
|---|---|
| `pip install` fails on `torch` / فشل تثبيت torch | Install it from the PyTorch index first, then rerun `pip install -r requirements.txt` / ثبّته من مصدر PyTorch أولًا ثم أعد تشغيل تثبيت المتطلبات |
| `python.exe application error` or OOM / خطأ التطبيق أو نفاد الذاكرة | Lower `--batch_size`, raise `--accumulation_steps`, or use a smaller `--hidden_size` / قلّل حجم الدفعة أو زود خطوات التجميع أو استخدم بُعد نموذج أصغر |
| DataLoader crashes on Windows / تعطل محمّل البيانات على ويندوز | Keep `--num_workers 0` (the default on Windows) / أبقِ عدد خيوط التحميل صفرًا وهو الافتراضي على ويندوز |
| `bfloat16` not supported / عدم دعم bfloat16 | Use `--dtype float16` on older GPUs, or `--dtype float32` on CPU / استخدم float16 على البطاقات القديمة أو float32 على المعالج |
| `.\venv\Scripts\Activate.ps1` is blocked / منع تفعيل البيئة الافتراضية | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` / طبّق سياسة التنفيذ للمستخدم الحالي |
| CUDA out of memory during RL / امتلاء ذاكرة CUDA أثناء التدريب المعزز | Reduce `--batch_size`, set `--use_compile 0`, or pick the `torch` rollout engine / قلّل حجم الدفعة أو عطّل torch.compile أو اختر محرك rollout الخاص بـ torch |

---

## 7. One-shot recap / ملخّص سريع لأوامر التثبيت

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
cd .\trainer
python train_pretrain.py --hidden_size 768
python train_full_sft.py --hidden_size 768
cd ..
python eval_llm.py --weight full_sft --hidden_size 768
```

Training is finished when the loss plateaus; then evaluate the chat quality with `eval_llm.py` or `web_demo.py`. / ينتهي التدريب عند استقرار الخسارة، ثم قيّم جودة الحوار عبر `eval_llm.py` أو `web_demo.py`.
