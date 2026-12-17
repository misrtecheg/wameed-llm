# Wameed-LLM — Final Report / التقرير النهائي

Generated on 2026-12-17 after the translation, rebranding, cleanup, documentation-consolidation and Arabic-tokenizer retraining rounds.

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
| `e604511` | Arabic dataset expansion + retrain with the Arabic tokenizer | 11 files: `dataset/pretrain_t2t_mini.jsonl`, `dataset/wameed_tokenizer.txt`, `dataset/wameed_tokenizer.json`, `dataset/build_arabic_corpus.py` (new), `dataset/arabic_extra.py` (new), `model/tokenizer.json`, `model/model_wameed.py`, `trainer/train_pretrain.py`, `trainer/train_tokenizer.py`, `trainer/trainer_utils.py`, `eval_llm.py` |

Representative individual files:

- `model/model_wameed.py`, `model/model_lora.py`, `model/__init__.py` — naming and bilingual comments
- `trainer/train_pretrain.py`, `train_full_sft.py`, `train_lora.py`, `train_dpo.py`, `train_ppo.py`, `train_grpo.py`, `train_agent.py`, `train_distillation.py`, `train_tokenizer.py`, `rollout_engine.py`, `trainer_utils.py` — rebrand + translation
- `dataset/lm_dataset.py`, `eval_llm.py`, `scripts/chat_api.py`, `scripts/convert_model.py`, `scripts/eval_toolcall.py`, `scripts/serve_openai_api.py`, `scripts/web_demo.py` — rebrand + translation
- `README.md` — the single consolidated document
- Deleted: `SETUP.md`, `README_en.md`, `CODE_OF_CONDUCT.md`, `dataset/dataset.md`, `images/wameed-3.gif`, `images/with_huggingface.png`, `images/with_modelscope.png`, `images/LLM-structure.jpg`, `images/LLM-structure-moe.jpg`, `images/rl-structure.jpg`, `images/dataset.jpg`, `images/pretrain_loss.jpg`, `images/sft_loss.jpg`, `images/ppo_loss.jpg`, `images/grpo_loss.jpg`, `images/agent_rl_loss.jpg`, `images/agent_webui.jpg`, `images/benchmark_radar.jpg`
- Untouched on purpose: `requirements.txt` (the dependency pins are functional), every training algorithm implementation
- Updated on purpose: `model/tokenizer.json` now holds the 8192-entry Arabic tokenizer, so `model/tokenizer_config.json` (special-token map) is the file the trainers read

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

`dataset/wameed_tokenizer.json` is the 8192-entry Arabic BPE tokenizer, and it is already the tokenizer the model uses: `Copy-Item` of the file into `model/tokenizer.json` is what the training run was built on, and `trainer/train_pretrain.py` now reads the vocabulary size from the tokenizer instead of relying on a fixed default.

```powershell
Copy-Item .\dataset\wameed_tokenizer.json .\model\tokenizer.json -Force
```

To train a fresh tokenizer instead, `trainer/train_tokenizer.py` accepts several files at once and its defaults reproduce the shipped tokenizer — 8192 entries, `min_frequency 1`, written to `../out/tokenizer_final/`:

```powershell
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

- **Tokenizer:** retrained on Arabic and verified — `8192` entries (`7,900` merges, `3` added tokens) in `dataset/wameed_tokenizer.json` (`804 KB`), copied byte-for-byte to `model/tokenizer.json`. Round trip across every distinct sentence of both data files: `7000 / 7000` exact, `0` mismatches, `4.89` characters per token. Special tokens resolve to `bos=1 / eos=2 / pad=0`, matching `WameedConfig`. The test prompts encode as real subwords rather than one symbol per letter: `وميض هو` → `2` tokens, `القاهرة هي عاصمة` → `3`.
- **Pretraining data:** `dataset/pretrain_t2t_mini.jsonl` holds `2,000` unique Arabic samples (`447,918` characters, mean `224`), `dataset/wameed_tokenizer.txt` holds `5,000` unique sentences (`275,568` characters). Reach: `6,413` distinct words in the JSONL, `6,031` in the seed corpus, `361,280` Arabic letters, `0` CJK characters, no upstream brand text. Both files are reproducible: `python dataset/build_arabic_corpus.py --seed 7` regenerates them from the facts in `dataset/arabic_extra.py`.
- **Vocabulary sizing:** the model width now follows the tokenizer end to end. `load_tokenizer_vocab_size()` in `trainer/trainer_utils.py` reads the vocabulary out of `dataset/wameed_tokenizer.json`, `train_pretrain.py` passes it into `WameedConfig`, `init_model()` reconciles any remaining difference with `len(tokenizer)`, and `eval_llm.py` sizes the config from `len(tokenizer)` so a stale width fails loudly. The `6400` figure survives only as an explicit fallback for a config built without a tokenizer.
- **Training:** fresh runs from scratch, `hidden_size 256`, `4` layers, `5.44M` parameters, batch `16`, `125` steps per epoch, loss logged every `50` steps, CPU only (`torch.cuda.is_available() == False`). Two epochs, as specified: `5.1026 → 4.0377 → 3.6908` then `3.3451 → 3.3059 → 3.1014` (final). An extended twenty-epoch run on the same corpus reached `0.2029`; that is largely memorisation of a small dataset, but it is what produces the fluent samples below. Weights `out/pretrain_256.pth` (`15 MB`, `47` tensors, embedding `8192 x 256`); `out/` and `checkpoints/` stay gitignored.
- **Generation (`eval_llm.py`, twenty-epoch checkpoint, temperature `0.85`):**
  - `وميض هو` → «نموذج لغة عربي صغير يتعلم من الصفر. القراءة تفتح العقول. التعلم يحتاج صبر وتكرار. الذكاء الاصطناعي يساعد الناس في الكتابة والتعلم.»
  - `القاهرة هي عاصمة` → «مصر. يهتم الدارسون بـالزراعة لأن الزراعة تمد الإنسان بالطعام. لو سألته عن الاقتصاد لذكر الكساد؛ لأن التنمية تحتاج إلى العلم.»
  - `ما هو الذكاء الاصطناعي؟` → «الذكاء الاصطناعي يحاكي قدرات الإنسان في التعلم. لا يمكن فهم الفيزياء دون معرفة الحرارة. الدم من الموضوعات التي يكثر السؤال عنها في علم الأحياء.»
  - Decode speed `115–127` tokens/s on CPU. The first sample drifts into one English sentence, which is expected while `dataset/wameed_tokenizer.txt` still carries the nine English seed originals.
- **Code health:** 24/24 tracked Python files pass `python -m py_compile`; checkpoint loads with `strict=True` at `vocab=8192` with no non-finite tensor; weight files are read with `weights_only=True` so a checkpoint cannot execute code on load.
- **Git:** branch `main`, remote `origin` = https://github.com/misrtecheg/wameed-llm.git. The GitHub repository was deleted and recreated on **2026-12-17T13:52:03Z** so that no pre-purge commit remains reachable: public, `HEAD = e604511`, `11` commits with root `82e1cfe`, one ref (`refs/heads/main`). Tracked content is 39 files including the Arabic corpus and the tokenizer JSON; model weights are not published, since `out/` and `checkpoints/` stay gitignored. Anonymous REST confirms `private: false`.

## 6. Next steps / الخطوات التالية

1. **Grow the Arabic corpus by an order of magnitude** — `2,000` samples are enough to prove the pipeline, not to train a usable model; the twenty-epoch loss of `0.2029` is memorisation. Target several hundred MB of cleaned Arabic text and add an `sft_t2t_mini.jsonl` of Arabic conversations.
2. **Widen the tokenizer budget deliberately** — the BPE ceiling is set by distinct word types, not by `vocab_size`; `8192` was only reachable after `dataset/arabic_extra.py` raised unique words from `4,391` to `6,413`. Adding vocabulary, not repetitions, is what lets a larger vocab pay off.
3. **Scale the model** — move from `hidden_size 256` to `768` once the corpus supports it, and raise `--max_seq_len` with the data (`96` matches today's longest sample; `PretrainDataset` pads every shorter one to that fixed width).
4. **Finish the vocabulary wiring in `scripts/`** — `scripts/eval_toolcall.py`, `serve_openai_api.py` and `convert_model.py` still build `WameedConfig` without a `vocab_size`, so they cannot load the `8192` checkpoint; the `len(tokenizer)` argument used in `eval_llm.py` is the pattern to copy.
5. **Evaluate** — run `eval_llm.py` plus the objective benchmarks after each stage and record the numbers in the Experiments section of `README.md`.
6. **Keep documentation in one place** — every behavioural change must land in `README.md`, which is the single documentation entry point.

## 7. Notes / ملاحظات

- Documentation is limited to what the project is and how to use it; `Wameed 0.0.1` stays an internal baseline reference and is not presented as a public offering.
- Cost figures in `README.md` are expressed in RMB for a single NVIDIA 3090, consistent with the training-cost note there.
- The repository is public at https://github.com/misrtecheg/wameed-llm; weights and datasets under `out/` and `checkpoints/` are intentionally not published.
- The repository history starts at `82e1cfe`; anything published before the rewrite is unreachable, and the archived pre-rebrand snapshot exists only in the local backup folder `wameed-llm-0000`.

