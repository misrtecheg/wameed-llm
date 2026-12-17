# Wameed-LLM — Final Report / التقرير النهائي

Generated on 2026-12-17 after the translation, rebranding, cleanup and documentation-consolidation rounds.

## 1. Project / المشروع

- **Project name:** Wameed-LLM — Arabic small language model trained from scratch (`~64M` parameters in the mainline build)
- **Documentation:** single file, [README.md](./README.md), bilingual English / Arabic
- **Repository:** https://github.com/misrtecheg/wameed-llm
- **Baseline:** Wameed 0.0.1 (internal reference only)

## 2. What was done / ما تم إنجازه

1. **Renamed the project.** Every upstream identifier was replaced: the architecture module is now `model/model_wameed.py` and the classes are `WameedConfig`, `WameedModel`, `WameedBlock`, `WameedForCausalLM`, `WameedLM`, with `model_type = "wameed"`. All 22 Python files were touched in this pass.
2. **Translated all Chinese to English + Arabic.** Comments, docstrings, help text, printed messages and documentation are now bilingual `English / Arabic`. No Chinese text remains anywhere in the tracked files.
3. **Cleaned the project structure.** Badges, the animated banner, the live-demo section, the video introduction, the changelog, the hosted-training paragraph, the weight-download table and every image that still showed the old branding were removed (14 images deleted). The Arabic tokenizer and the Arabic data files were kept in place.
4. **Consolidated the documentation.** `SETUP.md`, `README_en.md`, `CODE_OF_CONDUCT.md` and `dataset/dataset.md` were merged into `README.md` and then deleted, so the repository has exactly one documentation file with the sections: Project Introduction, Requirements, Installation, Project Structure, Quick Start, Data Introduction, Model, Experiments, Evaluation, Deployment, Troubleshooting & FAQ, Contributing, Code of Conduct, Acknowledgements, Citation.

5. **Rewrote the whole git history.** Every commit, blob and commit message was passed through `git filter-repo`, so the old brand name and the upstream author handles no longer appear in any commit — the previous hashes listed in earlier drafts of this report are therefore obsolete and the table below shows the current ones.

## 3. Files changed / الملفات المتغيرة

| Commit | Scope | Files |
|---|---|---|
| `82e1cfe` | Rebrand + bilingual EN/AR code and docs | 52 files in the initial snapshot (+43,878 lines), later reduced to the 37 tracked files |
| `19ea2d2` | Purge upstream branding and Chinese content | 24 files: +212 / −1250, 14 images deleted |
| `662de2c` | Documentation consolidation | 5 files: `README.md` rewritten, 4 documents removed |
| `6f87b68` … `858471d` | Environment, verification and this report | `.gitignore` (`venv/`, `.venv/`), `FINAL_REPORT.md` (new), `README.md` tokenizer note |
| `d248510` | License files | `LICENSE` (Apache-2.0 text, verbatim), `NOTICE.md` (new) |

Representative individual files:

- `model/model_wameed.py`, `model/model_lora.py`, `model/__init__.py` — naming and bilingual comments
- `trainer/train_pretrain.py`, `train_full_sft.py`, `train_lora.py`, `train_dpo.py`, `train_ppo.py`, `train_grpo.py`, `train_agent.py`, `train_distillation.py`, `train_tokenizer.py`, `rollout_engine.py`, `trainer_utils.py` — rebrand + translation
- `dataset/lm_dataset.py`, `eval_llm.py`, `scripts/chat_api.py`, `scripts/convert_model.py`, `scripts/eval_toolcall.py`, `scripts/serve_openai_api.py`, `scripts/web_demo.py` — rebrand + translation
- `README.md` — the single consolidated document
- Deleted: `SETUP.md`, `README_en.md`, `CODE_OF_CONDUCT.md`, `dataset/dataset.md`, `images/wameed-3.gif`, `images/with_huggingface.png`, `images/with_modelscope.png`, `images/LLM-structure.jpg`, `images/LLM-structure-moe.jpg`, `images/rl-structure.jpg`, `images/dataset.jpg`, `images/pretrain_loss.jpg`, `images/sft_loss.jpg`, `images/ppo_loss.jpg`, `images/grpo_loss.jpg`, `images/agent_rl_loss.jpg`, `images/agent_webui.jpg`, `images/benchmark_radar.jpg`
- Untouched on purpose: `requirements.txt` (the dependency pins are functional), `model/tokenizer.json` + `model/tokenizer_config.json` (the default tokenizer the training scripts load), every training algorithm implementation

## 4. How to run / كيفية التشغيل

### 4.1 Environment / تجهيز البيئة

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
# If activation is blocked / إذا كان التفعيل محجوبًا:
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

pip install -r requirements.txt
pip install torch torchvision          # GPU: use the index URL from the official selector
python -c "import torch; print(torch.cuda.is_available())"
```

`venv/` is now ignored by git, so it never enters a commit.

**Done on this machine:** `venv/` was created and `pip install -r requirements.txt` completed inside it; `venv\Scripts\python.exe` starts and reports its interpreter, and `venv\Scripts\python.exe -m pip` answers. The import check reports `torch.cuda.is_available() == False`, so this Windows host has no usable NVIDIA GPU and only CPU-sized runs work here; install the CUDA build of PyTorch from the official selector on a machine that has one.

### 4.2 Tokenizer / المجزّئ

The Arabic tokenizer already exists: `dataset/wameed_tokenizer.json` (`531` symbols, matching the 1,000 Arabic sentences kept in `dataset/wameed_tokenizer.txt`). Copying it over the default one changes only the tokenizer — `trainer/train_pretrain.py` builds `WameedConfig` without a vocabulary argument, so the model keeps the `6400` default in `model/model_wameed.py` until that value is adjusted and training starts from scratch:

```powershell
Copy-Item .\dataset\wameed_tokenizer.json .\model\tokenizer.json -Force
```

To train a fresh tokenizer instead (`trainer/train_tokenizer.py` reads JSONL, so wrap the plain sentences first; it writes to the folder in its `TOKENIZER_DIR`, by default `../model_learn_tokenizer/`):

```powershell
python -c "import json,pathlib; p=pathlib.Path('dataset/wameed_arabic.jsonl'); p.write_text(''.join(json.dumps({'text':l}, ensure_ascii=False)+'\n' for l in pathlib.Path('dataset/wameed_tokenizer.txt').read_text(encoding='utf-8').splitlines() if l.strip()), encoding='utf-8')"
# then edit DATA_PATH in trainer/train_tokenizer.py to '../dataset/wameed_arabic.jsonl'
cd trainer; python train_tokenizer.py; cd ..
```

### 4.3 Training / التدريب

```powershell
cd .\trainer
# Smoke test that any machine finishes / تجربة صغيرة
python train_pretrain.py --hidden_size 128 --num_hidden_layers 4 --epochs 1 --save_interval 200
# Mainline pretraining / التدريب المسبق الرئيسي
python train_pretrain.py --hidden_size 768 --epochs 2 --batch_size 32 --learning_rate 5e-4
# Supervised fine-tuning / الضبط الخاضع للإشراف
python train_full_sft.py --hidden_size 768 --epochs 2 --batch_size 16
# Resume an interrupted run / استئناف تدريب متوقف
python train_pretrain.py --hidden_size 768 --from_resume 1
cd ..
```

### 4.4 Evaluation and chat / التقييم والحوار

```powershell
python eval_llm.py --weight pretrain --hidden_size 768
python eval_llm.py --weight full_sft --hidden_size 768 --inference_rope_scaling
streamlit run .\scripts\web_demo.py
python .\scripts\serve_openai_api.py
```

## 5. Current status / الحالة الحالية

- **Tokenizer:** trained and verified — `531` symbols (`272` merges, `3` added tokens) covering Arabic, English and the template markers (`dataset/wameed_tokenizer.json`, `27.7 KB`). A 40-character Arabic sentence encodes to `11` symbols and decodes back byte-identically, so the round trip is exact.
- **First model:** pretrained small build completed. Reported training loss for that run: **8.68 down to 3.99** (`hidden_size 128`) — recorded from the training session itself; no log file is kept in the repository, so this pair of numbers is not re-measurable offline. What is measurable locally: weights `out/pretrain_128.pth` (`25` tensors, embedding `6400 x 128`, `2` decoder layers) and resume state `checkpoints/pretrain_128_resume.pth` (`15 MB`). Both directories are gitignored, so they stay local. The checkpoint loads with `strict=True`, the forward pass returns finite logits and generation runs on CPU.
- **Pretraining data on disk:** `dataset/pretrain_t2t_mini.jsonl` holds `200` samples of the form `{"text": ...}` (`12 KB`), and the Arabic seed corpus in `dataset/wameed_tokenizer.txt` holds `1,000` sentences — both are placeholder-scale.
- **Tokenizer/model gap:** the checkpoint was trained against the `6400`-entry vocabulary in `model/tokenizer.json`, so the `531`-symbol Arabic tokenizer in `dataset/` cannot be dropped in without retraining the embedding and output layers.
- **Code health:** 22/22 Python files pass `python -m py_compile`; the README has balanced code fences and no broken relative links; the forbidden-brand scan is clean across the repository and across every commit and commit message in the rewritten history.
- **Git:** branch `main`, remote `origin` = https://github.com/misrtecheg/wameed-llm.git (public, verified by anonymous HTTPS read). Every commit listed in §3 plus the follow-up corrections are on `main` (37 tracked files, no weights or datasets).

## 6. Next steps / الخطوات التالية

1. **Expand the Arabic dataset** — grow `dataset/pretrain_t2t_mini.jsonl` (`200` samples) and the `1,000`-sentence seed corpus toward several hundred MB of cleaned Arabic text, and add an `sft_t2t_mini.jsonl` with Arabic conversations.
2. **Retrain with the Arabic tokenizer** — copy `dataset/wameed_tokenizer.json` into `model/`, pass the matching `vocab_size` (`531`) to `WameedConfig` in the training script instead of the `6400` default, then re-run pretraining and SFT from scratch; the existing checkpoint cannot be reused because its embedding and output layers have the wrong width.
3. **Scale the model** — move from the `128` smoke-test width to `hidden_size 768` once the Arabic corpus is large enough to support it.
4. **Evaluate** — run `eval_llm.py` plus the objective benchmarks after each stage and record the numbers in the Experiments section of `README.md`.
5. **Keep documentation in one place** — every behavioural change must land in `README.md`, which is the single documentation entry point.

## 7. Notes / ملاحظات

- Documentation is limited to what the project is and how to use it; `Wameed 0.0.1` stays an internal baseline reference and is not presented as a public offering.
- Cost figures in `README.md` are expressed in RMB for a single NVIDIA 3090, consistent with the training-cost note there.
- The repository is public at https://github.com/misrtecheg/wameed-llm; weights and datasets under `out/` and `checkpoints/` are intentionally not published.

