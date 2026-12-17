# COMPARISON — Wameed-LLM (A) vs wameed-llm-0000 (B)

| | |
|---|---|
| **A** | `C:\Users\Misrtech\Sources\wameed-llm` — neural Arabic SLM built from scratch, published at `github.com/misrtecheg/wameed-llm` |
| **B** | `C:\Users\Misrtech\Sources\wameed-llm-0000` — the earlier offline statistical engine + Arabic weather-QA prototype (formerly `weather-model-00000001`) |
| **Date** | 2026-12-17 |
| **Method** | Read-only filesystem and git probes (`out/_compare_b*.py`, all under gitignored `out/`). |
| **Scope** | Comparison only. **No file was copied from B into A**, and no merge was performed. |

**Verdict in one line:** A and B do not overlap in code — B owns **data, evidence and evaluation discipline**, A owns **the model, the training pipeline and the serving stack**. What is worth migrating from B is a slice of its 2.77 GB licensed real-Arabic corpus, 8 measured tokenizer vocabularies, 155 Arabic QA pairs, 24 held-out evaluation cases and a test habit — not the n-gram engine.

---

## 1. Structure of B

### 1.1 Top level (measured, build caches listed separately)

| Path | Files | Bytes | What it is |
|---|---|---|---|
| `README.md` | 1 | 23,187 | Full project description: goals, entry points, DEC-ARCH decisions, measured results |
| `AGENTS.md` | 1 | 17,346 | Agent working contract (gates, evidence rules, comment policy) |
| `pyproject.toml` | 1 | 491 | `name = "wameed-llm"`, `requires-python = ">=3.10"`, **`dependencies = []`**, console script `wameed-llm = "language_model.__main__:main"` |
| `.gitignore` / `.gitattributes` | 2 | 288 | `build/`, `*.egg-info/`, `.venv/`, `.qoder/` are **not tracked** |
| `src/` | 44 `.py` | 323,794 | 3 root scripts + the `language_model` package (5,584 lines) |
| `tools/` | 71 | 622,123 | 26 experiment/audit CLIs + 1 data file + **44 `test_*.py` modules** |
| `docs/` | 52 | 888,231 | Architecture, decision log (69,823 B), CHANGELOG (118,416 B), ROADMAP (52,588 B), R02/R03 evidence, `TOKENIZER-EXPERIMENT.md` (61,004 B) |
| `data/` | 18 | 221,154 | Arabic/EN/ZH reference JSONL, weather corpus, r02/r03 selection locks, `tok/results.tsv` |
| `evaluation/` | 1 | 7,737 | `corpus_analysis_schema.json` — schema for the analysis report |
| `reports/` | 2 | 417,069 | `corpus_analysis.json` (413,921 B measured statistics) + 3,148 B markdown digest |
| `build/` (working copy only) | 248 | 1,037,090 | One-off probe scripts, `.out`/`.log` captures, commit-msg drafts, `build/lib` package copy |
| `build/tok-cache/` (untracked) | 20 | **2,772,410,421** | Real Arabic corpus + 8 trained vocabs + `manifest.json` |
| `build/tok-venv/` (untracked) | 2,968 | 143,109,726 | Throwaway venv holding `tokenizers` / `datasets` |
| `.qoder/repowiki` (untracked) | 159 | 2,970,215 | IDE-generated wiki |
| `LICENSE` | — | **absent** | B has no license file; A has `LICENSE` + `NOTICE.md` |

### 1.2 Source layout (`src/`)

```
src/
├── gui.py                     498 L  tkinter chat window, Arabic RTL, threaded inference
├── model.py                   249 L  historical prototype (QA pairs, keyword matching) - superseded
├── weather_ngram_qa.py        537 L  Arabic weather assistant CLI (demo / ask / interactive / selftest)
└── language_model/
    ├── __main__.py             71 L  CLI: predict|generate|retrieve|inspect|evaluate
    ├── application.py         167 L  ResearchSession façade (from_dataset / from_reference_manifest)
    ├── contracts.py  generation.py  sampling.py  vocabulary.py  text.py  ngram.py  retrieval.py
    ├── languages.py            41 L  LanguageRegistry: en / ar / unicode policies
    ├── legacy_application.py    44 L  bridge to the original Arabic engine
    ├── legacy_arabic/    corpus 78 · engine 128 · model 234 · retrieval 143 · text 276
    ├── datasets/         contracts 126 · eligibility 246 · isolation 136 · jsonl 194 ·
    │                   provenance 239 · reference 245 · serialization 25
    ├── evaluation/       aggregation 161 · analysis 189 · byte_likelihood 87 · duplicates 329 ·
    │                   findings 61 · prediction 77 · report 162 · statistics 88 · structural 279
    ├── inference/predictor.py 15 L   typing.Protocol only
    └── training/{pretraining 17, trainer 24}   stubs — no optimiser, no gradients
```

### 1.3 How B works

1. **Load & vet data** — `datasets/jsonl.py` parses records; `provenance.py` fingerprints every file with SHA-256 and builds split manifests; `eligibility.py` + `isolation.py` guarantee that evaluation partitions never enter training; `reference.py` resolves `--domain` / `--partition` selection against a lock file.
2. **Language policy** — `languages.LanguageRegistry` picks a tokenizer/normaliser per language (`ar` uses `legacy_arabic/text.py`: diacritic normalisation, stemming, stop-words; `en` is lowercase word-split; `unicode` covers CJK by character).
3. **Model** — a **statistical** n-gram LM (default order 3) over hashed word keys plus a **TF-IDF field index** for retrieval (`retrieval.Retriever`, `_FieldIndex`, `Match`). No tensors, no gradients, no external packages.
4. **Run modes** — `predict` (next-token candidates), `generate` (greedy/seeded sampling), `retrieve` (QA lookup with `--min-score`, `--fallback`, `--explain`), `inspect` (dataset statistics), `evaluate` (byte-likelihood, duplicate/leakage audit, structural checks) — all printed as **ASCII-safe JSON** so the legacy Windows console survives.
5. **Interfaces** — the same engine behind `src/gui.py` (tkinter chat UI) and `src/weather_ngram_qa.py` (15 CLI flags, `--demo`, `-i` interactive REPL, `--stats`, `--selftest`, pickle model cache).
6. **Guard rails** — `tools/architecture_guard.py` (14,721 B) enforces the stdlib-only contract; 44 test modules / 60 classes / **372 test methods** run on the stdlib `unittest` runner.

### 1.4 B's git state

`HEAD = de5f17a` ("feat(tok): extend BPE range from cache, price marginal return, guard generated characters"), clean working tree, and — **important** — `origin` still points to `https://github.com/misrtecheg/wameed-llm.git`, i.e. the repository that was deleted and recreated for A. B is therefore the only surviving copy of the legacy history (root of that history is unrelated to A's `82e1cfe`).

---

## 2. What B can do that A cannot do yet

| # | Capability in B | Evidence in B | State in A |
|---|---|---|---|
| 2.1 | **Runs with zero third-party dependencies** — plain `python -m language_model` on a bare interpreter | `pyproject.toml` → `dependencies = []`; grep across `src/`+`tools/`: `torch` 0, `transformers` 0, `numpy` 0 | Needs `torch`, `transformers`, `streamlit`, `gradio` (`requirements.txt`, 35 lines) |
| 2.2 | **Offline Arabic QA over a curated corpus** — 526-line weather corpus, **155 `[سؤال]/[جواب]` pairs**, ranked retrieval, score threshold, explicit fallback text, `--explain` trace | `data/weather_sentences.txt` 72,599 B, 32,217 Arabic chars, 1,724 unique words, 0 CJK | `eval_llm.py` can chat, but A has **no QA/eval dataset and no fallback policy** |
| 2.3 | **Native desktop GUI with Arabic RTL** — tkinter window, streaming reply off the UI thread | `src/gui.py` 498 lines + `tools/test_gui.py` 11,114 B | UI is browser-only (`scripts/web_demo.py`, Streamlit/Gradio style) |
| 2.4 | **Dataset provenance & leakage control** — SHA-256 fingerprints, split manifests, train/validation/test isolation, duplicate & leakage audits, `--engineering` reference locks | `datasets/{provenance,isolation,eligibility,reference}.py`, `evaluation/{duplicates,structural}.py`, `tools/leakage_audit.py`, `data/r02/*.lock.v1.json` | A has none: one flat `dataset/pretrain_t2t_mini.jsonl`, no splits, no fingerprints |
| 2.5 | **Held-out behavioural evaluation design** — 24 trilingual cases (8 ar / 8 en / 8 zh) around one concept with `role`, `realization_type`, `expected_answer`, `expected_behavior`, plus a blind human/LLM check protocol | `data/r03/p1/records.jsonl` (24), `case-index.tsv` (8 columns), `docs/R03-EVALUATION-DESIGN.md` 13,860 B, `docs/r02-review/blind-check/` | A's "evaluation" = eyeballing 3 generations |
| 2.6 | **A measured tokenizer study on real Arabic** — 8 trained vocabularies priced on 3 registers, tokens/word, whole-word rate, lone-mark rate, affix coverage, embedding cost | `data/tok/results.tsv` (37 measured rows), `docs/TOKENIZER-EXPERIMENT.md` 61,004 B | A trained one 8,192 BPE on synthetic text; no comparison against alternatives |
| 2.7 | **2.77 GB of licensed real Arabic text on disk** — 574,178 documents, three registers + heritage eval-only set, train/eval splits | `build/tok-cache/` 2,772,410,421 B; `corpus/train.txt` 449.7 MB; `sample/{fusha,egyptian,gulf}.txt` 763.2/288.2/25.7 MB; `manifest.json` with `corpus_sha256` | `dataset/pretrain_t2t_mini.jsonl` = 2,000 synthetic docs, 447,918 B (~0.45 MB) |
| 2.8 | **Automated test suite** — 44 modules, 372 test methods, deterministic fixtures | `tools/test_*.py` | **0 tests** (39 tracked files, 24 `.py`, no `test_*.py`) |
| 2.9 | **Architecture enforcement script** — a CI-less guard that fails the build if the dependency contract breaks | `tools/architecture_guard.py`, `docs/ARCHITECTURE-{ENFORCEMENT,CERTIFICATION}.md` | Nothing equivalent |
| 2.10 | **Corpus analytics report generator** — schema-validated `corpus_analysis.json` (413,921 B) with per-language statistics | `tools/analyze_corpus.py` 11,111 B + `evaluation/corpus_analysis_schema.json` | `dataset/build_arabic_corpus.py` prints a short summary only |
| 2.11 | **Multilingual reference rows with metadata** — 40 ar + 40 en + 40 zh engineering records across weather/biology/computing/physics + manifests | `data/reference/*.engineering.jsonl` | A's JSONL has `{"text": ...}` only |

**B does not have:** any neural model, any GPU path, any HTTP/API server (`http.server` 0, `flask` 0, `fastapi` 0, `gradio` 0 hits), any RL stage, any model export, and no `LICENSE`.

---

## 3. What A can do that B cannot

| # | Capability in A | Evidence in A | State in B |
|---|---|---|---|
| 3.1 | **Transformer decoder LM from scratch** — RoPE, group-query attention, RMSNorm, MoE experts, LoRA adapters | `model/model_wameed.py` 297 L, `model/model_lora.py` 70 L | `training/trainer.py` is a 24-line stub |
| 3.2 | **Tokenizer learning** — BPE trainer wired to the repo, 8,192-entry Arabic vocabulary, 7,900 merges, round-trip verified 7,000/7,000, 4.89 chars/token | `trainer/train_tokenizer.py` 222 L, `dataset/wameed_tokenizer.json` 804 KB (copied to `model/tokenizer.json`) | Uses the `tokenizers` library only inside `tools/tok_experiment.py`; no integration with a model |
| 3.3 | **Pretraining** | `trainer/train_pretrain.py` 173 L + `trainer/trainer_utils.py` 268 L (resume, checkpoint naming, `init_model` vocab sync) | none |
| 3.4 | **Instruction fine-tuning (full SFT)** | `trainer/train_full_sft.py` 167 L | none |
| 3.5 | **LoRA fine-tuning** | `trainer/train_lora.py` 181 L | none |
| 3.6 | **Preference optimisation (DPO)** | `trainer/train_dpo.py` 221 L | none |
| 3.7 | **RL post-training** — PPO, GRPO, agent RL, rollout engine, distillation | `train_ppo.py` 444 L, `train_grpo.py` 322 L, `train_agent.py` 485 L, `rollout_engine.py` 225 L, `train_distillation.py` 243 L | none |
| 3.8 | **Autoregressive generation with KV cache + YaRN extrapolation** | `eval_llm.py` 110 L (`vocab_size=len(tokenizer)`, `--inference_rope_scaling`) | `generate` mode emits n-gram word sequences, no sampling temperature, no cache |
| 3.9 | **A trained, loadable checkpoint** | `out/pretrain_256.pth` 15,093,919 B — 5.44 M params, loss 3.1014 @ 2 epochs / 0.2029 @ 20 epochs, 3 coherent Arabic samples in `FINAL_REPORT.md` | B stores a n-gram pickle; no weights |
| 3.10 | **OpenAI-compatible API server** | `scripts/serve_openai_api.py` 277 L | absent (0 server imports) |
| 3.11 | **Web chat UI with streaming + bilingual slogan** | `scripts/web_demo.py` 422 L, `scripts/chat_api.py` 46 L | tkinter desktop only |
| 3.12 | **HuggingFace-format export (`WameedConfig`/`WameedForCausalLM.auto_map`), ollama & vLLM path** | `scripts/convert_model.py` 146 L, README quick start | no export concept |
| 3.13 | **Tool-call evaluation harness** | `scripts/eval_toolcall.py` 243 L | `evaluation/` measures n-gram byte likelihood |
| 3.14 | **Reproducible Arabic corpus builder** — 2,000 documents / 5,000 sentences from `--seed 7`, 6,413 unique words, 0 CJK | `dataset/build_arabic_corpus.py` 620 L, `dataset/arabic_extra.py` 412 L | `tools/expand_corpus.py` exists but expands the weather corpus |
| 3.15 | **Publishable identity** — MIT `LICENSE`, `NOTICE.md`, single bilingual README, purged 11-commit history (`root 82e1cfe`), live GitHub repo | `git ls-files` → 39 files | no LICENSE, no remote that matches its own content |
| 3.16 | **Bilingual EN/AR comment convention applied repo-wide** | every `.py` in A carries an Arabic counterpart comment | B documents "Egyptian Arabic comments" (DEC-ARCH-029) but only in parts of `src/` |

**A's own open gaps (found while comparing, none of them require B):**

- `scripts/serve_openai_api.py:33-39` and `scripts/eval_toolcall.py:60` construct `WameedConfig(...)` **without `vocab_size`**, so they fall back to `6400` (`model/model_wameed.py:23`) and cannot `strict=True`-load the 8,192 checkpoint. `eval_llm.py` is correct.
- `README.md:214`, `:216`, `:405`, `:407` still describe the tokenizer as "531 symbols / 1,000 sentences / 6,400 entries" and the model table still says vocab 6400 — stale since the 8,192 retrain.
- 2,000 synthetic documents with **no held-out split**; the 20-epoch loss `0.2029` is memorisation, not generalisation.
- 0 automated tests, no CI, no architecture guard.

---

## 4. Reusable Arabic assets in B — and whether they carry the old brand

### 4.1 Brand scan (case-insensitive, `src/`, `tools/`, `data/`, `docs/`, root files; `tok-cache`/`tok-venv`/`.git` excluded)

| Identifier | Hits | Files | Where |
|---|---|---|---|
| `minimind` | **0** | 0 | — |
| `jingyaogong` | **0** | 0 | — |
| `weather-model` | 53 | 28 | `docs/` (CHANGELOG, DECISION-LOG, ROADMAP, PROJECT-CONTEXT, OWNER-AGENT-WORKFLOW, BASELINE, M04-R01-ACCEPTANCE, ARCHITECTURE, EVALUATION-METHODOLOGY, EXECUTION-*), `README.md`, `AGENTS.md`, `build/*` scratch, `.qoder/repowiki`. **0 files under `src/`, `tools/` or `data/`** |
| `misrtech` | 109 | 37 | `docs/`, `build/diskreport.txt` (absolute user paths), `build/u_err*.txt`, `.qoder/repowiki`, and `src/misrtech_language_model.egg-info/{SOURCES,entry_points}.txt` — the last is a stale build artifact and is gitignored |
| `Wameed-LLM` / `wameed-llm` | 228 | 49 | already the current name; no action |

**Conclusion — the reuse boundary is clean:** every old-brand hit lives in prose, IDE cache or build scratch. **`src/**/*.py`, `tools/*.py` and `data/**` contain zero `weather-model` and zero `misrtech` occurrences** (the only `src/` matches are inside the auto-generated `*.egg-info` folder, which `build/`-style gitignore rules already exclude from B's history). So Arabic **data and code** can be reused in A without importing the old identity; only B's `docs/` narrative cannot move as-is.

### 4.2 Asset-by-asset audit

| Asset (in B) | Size | Content | Brand clean | Licence / rights | Reusable in A as |
|---|---|---|---|---|---|
| `data/weather_sentences.txt` | 72,599 B · 526 lines · 155 QA pairs · 32,217 Arabic chars · 0 CJK | Self-authored Arabic weather sentences + `[سؤال]/[جواب]` pairs, batch header states they are **training examples, not live forecasts** | Yes | Authored in-house → owned | Seed for SFT instruction rows **and** a weather-domain eval set |
| `data/r03/p1/records.jsonl` | 27,889 B · 24 rows | `record{record_id, source_id, document_id, concept_id, batch_version, text, language, domain, content_type, purpose, partition, fingerprint}` + `lineage` + `validation`. Verified composition: **1 concept cluster** (`wx-rain-gauge-exposure`) × `ar` 8 / `en` 8 / `zh` 8, domain `weather`, partition `validation` | Yes | In-house | A's first **held-out Arabic evaluation set** (schema verified this session, field names clean) |
| `data/r03/p1/case-index.tsv` | 4,184 B · 25 lines | `record_id, cluster_id, role, realization_type, sibling_attribute, sibling_value, expected_answer, expected_behavior`; measured: role = core 3 / realization 15 / sibling 3 / abstain 3, realization_type = question_answer 9 / statement 3 / paraphrase 3 / instruction 3 / typo 3 / abbreviation 3, expected_behavior = answer 21 / abstain 3 | Yes | In-house | Eval harness column contract for A |
| `data/reference/arabic.engineering.jsonl` | 4,831 B · 40 rows | ar × {weather, biology, computing, physics} = 10 each, 1,344 Arabic chars | Yes | In-house | Domain-balanced SFT/eval rows |
| `data/reference/multilingual.engineering.jsonl` | 8,691 B · 80 rows | en 40 + ar 40, same 4 domains | Yes | In-house | Cross-lingual eval rows |
| `data/reference/chinese.engineering.jsonl` + `english.engineering.jsonl` + manifests | 3,022 / 3,860 B | zh 40 rows (334 CJK) / en 40 rows | Yes | In-house | Optional — A is Arabic-first; CJK rows conflict with A's 0-CJK tokenizer policy |
| `build/tok-cache/vocabs/bpe-{32000,50000,64000,85000,100000}.json` | 5 files, HF `tokenizers` JSON (`version/truncation/padding/added_tokens/normalizer/pre_tokenizer/model`) | Real BPE trained on 574,178 documents | Yes | Vocabulary derived from ODC-BY text — redistribution of the *vocab* is a derived artifact; keep attribution | A's next tokenizer generation; loads straight into `model/tokenizer.json` + `AutoTokenizer.from_pretrained` |
| `build/tok-cache/vocabs/unigram-{32000,50000,64000}.json` | 3 files | Unigram alternatives (measured worse than BPE at equal size) | Yes | as above | Reference only |
| `build/tok-cache/corpus/train.txt` | **449.7 MB** · 574,178 docs | Real mixed Arabic web text (sampled 4 MB: 516/516 Arabic lines, 3,139,486 Arabic chars vs 57,365 Latin) | Yes | `HuggingFaceFW/fineweb-2` `arb_Arab`, **ODC-BY** | **Pretraining corpus** — the single biggest win |
| `build/tok-cache/sample/{fusha,egyptian,gulf}.txt` | 763.2 / 288.2 / 25.7 MB | Register-stratified samples (fusha 0.70 / egyptian 0.25 / gulf 0.05 mix) | Yes | fineweb-2 (ODC-BY) · `Omartificial-Intelligence-Space/FineWeb2-Egyptian-Arabic` (ODC-BY) · `AhmedSSabir/Gulf-Arabic-Tweets-2018-2020` (**social-media text — privacy review before any redistribution**) | A's real-Arabic pretrain/SFT pools |
| `build/tok-cache/split/{fusha,egyptian,gulf}.{train,eval}.txt` | 761.2 / 285.2 / 23.0 MB + 1.9 / 1.9 / 2.6 MB eval | Already split train vs held-out eval, one document per line | Yes | as above | Gives A the split discipline it lacks today |
| `build/tok-cache/…/tashkeela` heritage set | 2 MB eval-only, `holdout=all` | Classical/heritage Arabic with diacritics | Yes | `community-datasets/tashkeela`, **CC-BY-4.0** | Diacritised hold-out for robustness tests |
| `data/tok/results.tsv` | 4,600 B · 37 rows | Marginal-return table (see 4.3) | Yes | Derived measurement | Documentation/evidence in A |
| `build/tok-cache/manifest.json` | 11,361 B | `corpus_documents: 574178`, `corpus_sha256: a0d18318…`, `selection_seed: 1337`, `train_seconds` per candidate | Yes | — | Reproducibility record to copy into A |
| `src/language_model/legacy_arabic/text.py` | 276 lines | `normalize_arabic`, `stem_token`, `norm_key`, `tokenize`, `is_word`, `split_sentences`, `extract_keywords`, `detokenize`, `balance_brackets`, `choose_terminal`, `finalize_sentence` — stdlib only, Arabic comments | Yes | In-house | A's Arabic normaliser for eval-time fuzzy matching (code → later round) |
| `docs/TOKENIZER-EXPERIMENT.md`, `docs/R03-EVALUATION-DESIGN.md`, `docs/EVALUATION-METHODOLOGY.md` | 61,004 / 13,860 / 11,805 B | Method, not brand | **No — `weather-model` appears in these files** | In-house | **Re-author** the method into A's docs; do not copy the files |
| `docs/CHANGELOG.md`, `DECISION-LOG.md`, `ROADMAP.md`, `PROJECT-CONTEXT.md`, `AGENTS.md`, `README.md`, `.qoder/`, `build/` | ~330 KB | Legacy narrative + old brand + absolute user paths | **No** | — | Stay in B |

### 4.3 The one number that decides A's next tokenizer step

From `data/tok/results.tsv`, record `ALL` = the combined held-out evaluation partition: 17,963 documents (241 fusha + 6,975 egyptian + 10,747 gulf), 653,766 words, 3,693,406 characters.

| Candidate | tokens/word | tokens/char | whole-word rate | lone-mark rate | embedding params @ width 2048 | affix coverage (`ين ات ون ها هم`) |
|---|---|---|---|---|---|---|
| `baseline-gpt2` (50,257) | 5.5715 | 0.9862 | 0.0099 | 0.0056 | 102.9 M | passes ال/و/ب/ل, **fails ين/ات/ون/ها/هم (0)** |
| `bpe-32000` | 1.3860 | 0.2453 | 0.5144 | 0.0022 | 65.5 M | pass |
| `bpe-50000` | 1.3055 | 0.2311 | 0.5882 | 0.0020 | 102.4 M | pass |
| `bpe-64000` | 1.2672 | 0.2243 | 0.6273 | 0.0019 | 131.1 M | pass |
| `bpe-85000` | 1.2269 | 0.2172 | 0.6718 | 0.0018 | 174.1 M | pass |
| `bpe-100000` | 1.2062 | 0.2135 | 0.6960 | 0.0017 | 204.8 M | pass |
| `unigram-32000 / 50000 / 64000` | 1.5248 / 1.4629 / 1.4390 | 0.2699 / 0.2589 / 0.2547 | 0.4559 / 0.5016 / 0.5212 | 0.0017 / 0.0016 / 0.0015 | 65.5 / 102.4 / 131.1 M | pass |
| A's current `wameed_tokenizer` (8,192, synthetic text) | 4.89 chars/token measured on A's own corpus | — | — | — | 8,192 × 256 ≈ 2.1 M | not measured |

Reading: BPE beats Unigram at every size; 32 k → 100 k buys only **13 %** fewer tokens per word for **3.1×** the embedding parameters; GPT-2 cannot even hold Arabic affixes. **Consequence for A:** the 8,192 vocabulary is the right choice while the model is a 5.44 M-param toy at `hidden_size=256`, and `bpe-32000` becomes the right choice the moment A goes to `hidden_size ≥ 512` and real data — the numbers to justify that step already exist in B.

---

## 5. Recommendation table

### 5.1 TAKE from B into A (ordered, nothing executed yet)

| Pri | Item | Destination in A | Why | Effort | Risk / condition |
|---|---|---|---|---|---|
| **P0** | Real Arabic corpus — stratified 20–40 MB slice of `split/*.train.txt` (+ the `*.eval.txt` slices as A's first hold-out) | `dataset/raw/` (gitignored) converted by a new `dataset/build_real_corpus.py` into `dataset/pretrain_arabic.jsonl`; commit only the **manifest** | A currently pretrains on 0.45 MB of synthetic text; B holds 574,178 real documents. This is the difference between memorising 2,000 sentences and actually learning Arabic | M | **Do not `git add` the 2.77 GB cache.** ODC-BY + CC-BY-4.0 attribution file must land with it; Gulf tweets are social text → filter for PII before any publication |
| **P0** | `build/tok-cache/vocabs/bpe-32000.json` + `data/tok/results.tsv` + `manifest.json` | `dataset/vocabs/` (untracked) / `docs/tokenizer-study.md` | Evidence-backed upgrade path for the 8,192 tokenizer, already priced on real Arabic | S | Pairing 32 k vocab with `hidden_size=256` inflates embeddings to 8.4 M params (1.5× the whole model) → adopt only with a wider model, else keep 8,192 |
| **P1** | `data/weather_sentences.txt` (155 QA pairs) + `data/reference/arabic.engineering.jsonl` (40 ar) + `multilingual.engineering.jsonl` (80) | `dataset/sft_arabic.jsonl` (A's SFT schema), original files kept as `dataset/legacy_seeds/` | 195+ clean, self-authored Arabic instruction-shaped rows — exactly what A lacks for `train_full_sft.py`; the batch header already disclaims "not live forecasts" | S | Weather-domain skew — mix with general Arabic or label the domain |
| **P1** | r03 eval assets: `records.jsonl` (24) + `case-index.tsv` + the expected-behaviour column contract | `dataset/eval/r03.jsonl` + a new `eval_holdout.py` in A | A has no held-out metric; this gives one weather concept realised **8 ways in Arabic** (statement, paraphrase, instruction, typo, abbreviation, QA, sibling, abstain) mirrored in EN/ZH, each with an `expected_answer` / `expected_behavior` | M | One concept only (24 cases) → a smoke suite, not a benchmark; `zh` rows conflict with A's 0-CJK policy, migrate `ar` + `en` |
| **P2** | `legacy_arabic/text.py` Arabic normaliser (276 L, stdlib-only, brand-free) | `dataset/arabic_text.py` (re-homed, A comment style) | Needed for fuzzy Arabic matching in eval (diacritics, ال/و/ب/ل prefixes) — `eval_llm.py` currently compares raw strings | S | Keep the API, drop the `legacy_arabic` package path |
| **P2** | Test discipline: 44-module `unittest` layout, `architecture_guard.py` pattern, `docs/{DECISION-LOG,CHANGELOG}` habit | `tests/` + `tools/architecture_guard.py` + `docs/` in A | A ships 24 `.py` with 0 tests; the guard is what would have caught the missing `vocab_size` in `scripts/` | M | Write new tests for A; do **not** copy B's tests (they assert B's stdlib-only contract, which A breaks by design) |
| **P3** | The **method text** of `TOKENIZER-EXPERIMENT.md` / `R03-EVALUATION-DESIGN.md` / blind-check protocol | Re-authored as A's `docs/EVALUATION.md` | Reusable scientific method; the files themselves carry the old brand | M | Re-author, never copy-paste |

### 5.2 LEAVE in B (do not migrate, do not delete either)

| Item | Why it stays |
|---|---|
| `build/tok-cache/` raw corpus (2.77 GB, 20 files) | Regenerable only with network + HF `datasets`; keep it local as the source for the P0 slice, exclude from git permanently |
| `src/language_model/` (n-gram + TF-IDF engine, 41 modules / 4,300 lines) | Superseded by A's neural stack; still the reference implementation of "works with zero dependencies" and the provenance machinery A lacks |
| `src/weather_ngram_qa.py` (537 L) + `src/model.py` (249 L) | The offline fallback demo; A has no CPU-only/no-GPU path, so this remains the only thing that runs anywhere |
| `src/gui.py` (498 L, tkinter RTL) + `tools/test_gui.py` | A's UI needs a GPU-grade stack; the offline RTL desktop client is a different product. Revisit only if an air-gapped demo is requested |
| `tools/*.py` experiment harness (26 CLIs, incl. `tok_experiment.py` 81 KB) | Bound to B's stdlib-only architecture contract; A needs ~200 lines of it, which `trainer/train_tokenizer.py` already covers |
| `docs/` 52 files (888 KB), `README.md`, `AGENTS.md` | B's governance narrative, dense with `weather-model`/`misrtech` and B-specific decisions; moving it would re-import the old brand into A |
| `reports/corpus_analysis.json` (413,921 B) + `evaluation/corpus_analysis_schema.json` | Evidence tied to B's corpora; cite it, don't ship it |
| B's git history (`HEAD de5f17a`) | Sole backup of the legacy work; A's history (`root 82e1cfe`) must stay unrelated |
| `data/reference/chinese.engineering.jsonl` (334 CJK) | A's tokenizer is deliberately 0-CJK; keeping Chinese rows would silently change the vocabulary budget |

### 5.3 DELETE (from B's working copy) / NEVER-MIGRATE (into A)

| Item | Action | Reason |
|---|---|---|
| `build/` one-off scratch: 248 files / ~1.04 MB (`*.out`, `*.log`, `chk*.out`, `round*_added.txt`, `commit-msg*.txt`, `u_err*.txt`, `hygiene.txt`, `blob.md`, `arabic_tools.txt` 182 KB, `arabic_flags.txt` 42 KB, `diskreport.txt`) | Delete after the P0 slice is taken | Already gitignored, superseded by `docs/` summaries, and they are the densest cluster of old-brand + absolute-user-path hits |
| `build/lib/` (32 files, 109,472 B) | Delete | setuptools copy of `src/` — a duplicate that will silently diverge |
| `build/tok-venv/` (2,968 files, 143 MB) | Delete | Recreate with `pip install tokenizers datasets`; pure waste on disk |
| `src/misrtech_language_model.egg-info/` | Delete | Stale build artifact carrying the retired distribution name `misrtech-language-model` |
| `.qoder/repowiki/` (159 files, 2.97 MB) | Delete or regenerate | IDE cache describing B under the old name |
| `data/r02/candidates.lock.v1.json` (25,314 B), `data/reference/independent-*.json` | Keep in B, do **not** migrate | Candidate-selection locks meaningful only for B's retrieval experiments |
| — | **Never migrate:** the strings `weather-model` / `weather-model-00000001` / `misrtech` into any A file; B's `pyproject.toml` **distribution name `wameed-llm`** (it collides with A's identity — rename it if B is ever archived as a package); B's ASCII-only JSON stdout habit (A writes UTF-8) | Brand and identity hygiene for the public repo |
| — | **Act now (safety, not a merge):** B's `origin` → `https://github.com/misrtecheg/wameed-llm.git` still points at A's freshly recreated repository | An accidental `git push --mirror` from B would rewrite A's published history. Remove or retarget that remote before doing anything else in B |

### 5.4 Fixes A must make regardless of B

1. Add `vocab_size=len(tokenizer)` to `scripts/serve_openai_api.py` and `scripts/eval_toolcall.py` (mirroring `eval_llm.py:22`), or have `WameedConfig` read the size from `model/tokenizer.json` when `vocab_size` is omitted — otherwise the API server, web demo and tool-call evaluation cannot load `out/pretrain_256.pth`.
2. Update `README.md:214/216/405/407` and the model table (`:607-608`) from `531 symbols / 1,000 sentences / 6,400 entries` to the verified `8,192 entries / 7,900 merges / 5,000 sentences`.
3. Add a held-out split + perplexity metric before the next training round, so a loss of `0.2029` can be distinguished from memorisation.

---

## 6. Suggested merge order (for the next round — none of it executed)

| Step | Action | Acceptance check |
|---|---|---|
| 0 | Detarget B's `origin` remote | `git -C …-0000 remote -v` no longer resolves to A's repo |
| 1 | Take the corpus slice + manifest + attribution (P0) | `dataset/pretrain_arabic.jsonl` ≥ 20 MB real Arabic; `git status` clean of it or explicitly `.gitignore`d; `dataset/PROVENANCE.md` names fineweb-2 / FineWeb2-Egyptian / Gulf tweets / tashkeela + licenses |
| 2 | Rebuild or adopt a tokenizer on real text (P0) | Round-trip 100 %, tokens/word reported, `WameedConfig.vocab_size` == `len(tokenizer)` everywhere |
| 3 | Move QA + r03 eval data + normaliser (P1/P2) | `eval_holdout.py` prints a perplexity + concept-accuracy number on data the model never saw |
| 4 | Port tests + guard (P2) | `python -m unittest discover -s tests` green; guard fails a deliberately broken `vocab_size` |
| 5 | Clean B's `build/` scratch (5.3) | Only `build/tok-cache/` remains, and only until step 1 is verified |

---

## Appendix — evidence collected for this comparison

| Probe | Output | Covered |
|---|---|---|
| `out/_compare_b.py` | `out/_compare_b.txt` | B top level, `data/` inventory, brand/neural scan, entry-point CLI flags |
| `out/_compare_b2.py` | `out/_compare_b2.txt` | vocab JSON format, corpus language mix, Arabic text-util surface, cache manifest |
| `out/_compare_b3.py` | `out/_compare_b3.txt` | per-file old-brand hit map (73 files), r03 case list, weather QA line format |
| `out/_compare_b4.py` | `out/_compare_b4.txt` | B directory byte counts, 44 `src/` modules, 71 `tools/` files, `data/` inventory, B git state, A module LOC, A artifact sizes |
| `out/_compare_b5.py` | `out/_compare_b5.txt` | 44 test modules / 372 methods, zero server+torch+numpy imports in B, `__main__.py` contract, A script wiring audit, A `git ls-files` |

All probes are read-only, live in A's gitignored `out/`, and **no file was copied from B into A**.
