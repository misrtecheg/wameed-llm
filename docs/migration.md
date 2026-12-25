# Migrating Wameed to the approved P5 tree — baseline reconciliation

[العربية](migration.ar.md)

**Status:** P5.0 inventory baseline (23 December 2026), corrected and extended in P5.1 documentation (23 December 2026), extended in P5.2 implementation documentation (24 December 2026), extended in P5.3 implementation documentation (24 December 2026), extended in P5.4 implementation documentation (24 December 2026), and extended in P5.5 storage documentation (25 December 2026). This guide records the inventory and reconciliation of the tracked tree against the approved P5 tree; it pairs with the architecture contract in [architecture.md](architecture.md). The P5.0 and P5.1 snapshots below remain historical; P5.2 implementation changes, mapping notes and verification are recorded separately in section 10, and P5.3 implementation changes, mapping notes and verification are recorded separately in section 11; neither alters the 76-row map or the historical P5.2 record. P5.0 added only `docs/migration.md` and `docs/migration.ar.md`; P5.1 adds the architecture pair and corrects the notes marked below without changing the P5.0 inventory snapshot; P5.2 adds the bounded package, strategy, context and test paths listed in section 10 without moving, renaming or deleting any legacy path, changing runtime dependencies, authorizing cleanup or retention changes, or starting P5.3; P5.3 adds the two shared training engine modules and updates the four paths listed in section 11 without moving, renaming or deleting any legacy path, changing runtime dependencies, authorizing cleanup or retention changes, or starting P5.4; P5.4 records the test organization under `tests/` and compatibility verification in section 12 without changing production code, runtime dependencies, cleanup/retention or starting P5.5. P5.5 adds the storage primitive modules and lock fixes recorded in section 13 and the focused storage test modules without moving, renaming or deleting any legacy path, changing lock/checkpoint layouts, schemas, dependencies, evaluation code, cleanup or retention, or starting P5.6.

## 1. Inventory baseline and tree comparison

| Item | Recorded value |
|---|---|
| Work branch | `p1-resume-sft-protection` |
| Map baseline | `a936b305d9696ed167c4f1f914fcdb9e051db4cb` |
| Published starting HEAD | `7f62b85306bd200a184e523c83d62bc801a2fdab` |
| Corrected pre-inventory commit | `ce38052830bd17aa9f4471a28972dbf4ff0e3121` |
| Tracked files at map baseline and starting HEAD | 76 |
| Tracked files at corrected pre-inventory commit | 76 (78 after this commit adds the two guides) |
| Tracked files at P5.0 commit and P5.1 starting HEAD | 78 (76 source/data paths plus both migration guides) |
| Approved tree index | 263 original entries + 29 added entries = 292 entries, including directories, examples and conditional paths; not a Git file quota |

Six P4-R1 commits are between the map baseline and the published starting HEAD, each with one direct parent in order: `6632c6f` (restore P4.0 recovery coverage), `ac03bb6` (align control acknowledgements and CLI outcomes), `f1e5f7d` (preserve stop requests, bound admission, settle competing commands), `aafa6ad` (shared epoch-local validation schedule), `1512059` (supply validation interval to recovery stub), `7f62b85` (retry transient Windows atomic replace sharing violations). Two P4-R2 commits follow: `8646e98` (bind resume retries to the original operation) and `ce38052` (apply the command deadline through lock contention to admission).

`git diff --name-status -M` results:

- Map baseline → starting HEAD: 11 modified paths, 0 additions, 0 deletions, 0 renames; 76 tracked files at both snapshots.
- Starting HEAD → corrected pre-inventory commit: 5 modified paths, 0 additions, 0 deletions, 0 renames; 76 tracked files at both snapshots. The 5 paths are `README.md`, `scripts/training_session.py`, `trainer/session_manager.py`, `trainer/test_p4_control.py` and `trainer/test_p4_sessions.py`.
- Corrected tree count: 76 tracked files before the documentation pair plus 2 new guides equals 78 tracked files after this commit. The approved index count of 292 entries includes directories, examples and conditional paths, so it must not be compared with or enforced as a Git file count.

### Local working state checked separately

Staged changes: none. Unstaged tracked changes: none at the corrected pre-inventory commit. Untracked files: one unrelated local patch file, preserved outside staging and not added to Git. Ignored local-only categories present: legacy output artifacts, legacy checkpoints, the Python virtual environment and Python bytecode caches. Managed `runs/` and `.local/` directories are absent. At the P5.0 commit and P5.1 starting HEAD `d4cb6dcc1908d1474b34919d57daff677d4e612c`, `.local/` is absent from the tracked ignore rules: `git check-ignore --no-index -v .local` exits 1 with no output, and the directory itself is absent. The metadata-only scan of local output, checkpoint and environment directories did not read private contents and skipped reparse points (0 skipped); exact counts and sizes stay in the operator handoff, not in public Git. No other work directory or private inventory commit was created. Both main branches remain untouched.

## 2. Behavior-modified files (names may be unchanged)

These 11 paths differ between the map baseline and the corrected pre-inventory commit. They must keep their approved targets and compatibility requirements even where the path name is unchanged.

| Path | Behavior modified since map baseline | Compatibility requirement | Disposition |
|---|---|---|---|
| `README.md` | Managed-session documentation gained R2.1 resume operation identity and R2.2 admission-deadline contracts in both languages (2,020 → 2,027 → 2,029 lines). | Keep both language sections equivalent; P5.10 later shortens root landing pages and splits topic guides. | Short paired landing pages, indexes and topic guides in P5.10 |
| `scripts/training_session.py` | Single monotonic deadline through lock contention, admission, duplicate resolution and ack waits; exit 14 pre-admission payload; zero/non-finite timeout rules; custom `--runs-root` in retrieval; resume operation identity and retry/result resolution. | Preserve CLI subcommands, aliases, exit codes 0/1/2/8/12/13/14, JSON payload fields, result retrieval and Windows behavior; entry stays thin. | Split implementation from entrypoint |
| `trainer/session_manager.py` | Durable restart reservation and single settlement; deadline-bounded control lock and spawn lock; duplicate admission race resolution; final Windows atomic replace retry; control queue/stop precedence and shutdown settlement. | Preserve request/ack schemas, lock files, attempt identity, deadline and unresolved contracts, and session state ownership; keep stdlib-only import safety. | Distribute with compatibility entrypoint |
| `trainer/test_p4_control.py` | Added restart-reservation, control deadline bound, control queue precedence and competing-command coverage (19 → 21 cases). | Preserve every case and behavior; update import/patch targets with code moves; rerun on Windows. | Distribute (move to tests/unit) |
| `trainer/test_p4_recovery.py` | Restored reference coherence, save-schedule and malformed-reference refusal coverage (8 cases). | Preserve case names/behavior and runpy-based trainer hooks. | Distribute |
| `trainer/test_p4_sessions.py` | Added resume retry/reservation/concurrency and R2.2 lock-contention, duplicate-race, zero/non-finite timeout, stop-priority and custom-runs-root tests (10 → 21 cases). | Preserve deterministic barriers, child-process reaping and exact CLI payload checks; update import/patch points with moves. | Distribute (move to tests/integration) |
| `trainer/test_p4_validation.py` | Added validation schedule, equivalence, independent-data rejection/overlap and Windows atomic replace retry coverage (14 cases). | Preserve case count/behavior and trainer invocation via runpy/subprocess. | Distribute |
| `trainer/train_full_sft.py` | Validation schedule and frozen identity wiring, SFT base/tokenizer checks, resume hooks and Windows atomic text replacement path. | Preserve CLI options/defaults, checkpoint keys, resume parity and cwd-independent invocation through compatibility entrypoint. | Distribute with compatibility entrypoint |
| `trainer/train_pretrain.py` | Validation schedule/frozen identity hooks, shared train loop behavior and resume/save integration. | Preserve CLI options/defaults, checkpoint keys, resume parity and cwd-independent invocation through compatibility entrypoint. | Distribute with compatibility entrypoint |
| `trainer/trainer_utils.py` | Windows atomic replace retry, reference/commit validation, tokenizer identity, RNG/optimizer resume validation, save schedule helpers and completion/selection safety. | Re-export every imported and monkeypatched symbol until callers/tests migrate; preserve model keys, tokenizer identity and verified selection. | Distribute with compatibility entrypoint |
| `trainer/validation.py` | Independent validation acceptance/overlap checks, deterministic datasets, causal CE targets, shared epoch-local evaluation schedule and validation execution. | Preserve validation as opt-in only, held-out rejection and frozen identity; update lazy imports with moves. | Distribute with compatibility entrypoint |

Later P5.1 changes are recorded separately in section 6 and do not alter this historical snapshot: Items 1 and 2 later modified `scripts/training_session.py`, `trainer/session_manager.py`, `trainer/test_p4_sessions.py`, `trainer/test_p4_control.py` and `README.md`.

Later P5.2 changes are recorded separately in section 10 and do not alter this historical snapshot: Items 1–5 modified `trainer/session_manager.py`, `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, `trainer/test_p4_control.py`, `trainer/test_p4_sessions.py`, `trainer/test_p4_resume.py`, `trainer/test_p4_recovery.py` and `tests/architecture/test_imports.py`, and added the ten tracked paths listed in section 10; no tracked path was moved, renamed or deleted.

## 3. Reconciliation of all 76 tracked source paths

Every tracked source path is listed below. Targets are copied from section 7 of the approved architecture tree; paths under `wameed/`, `tests/`, `data/` and `assets/` are planned destinations (new files and packages were not created in P5.0 or P5.1; the specific P5.2 additions are listed in section 10 and do not change this 76-row map), and a slash target such as `docs/` is a directory target, not a new file. Dispositions that include a compatibility entrypoint keep the old path temporarily while callers/tests migrate; rows identified as input or legacy examples are conditional examples, not default training data; dispositions marked for P5.10 or P6 are reserved and not created now; local-only artifacts (`out/`, `checkpoints/`, `runs/`, `venv/` and `.local/`) remain outside Git and have no tracked target, and at starting HEAD `.local/` is not covered by the tracked ignore rules (section 7).

### 3.1 Root files, images and documentation — 13 paths

| Source path | Role | Approved target(s) | Compatibility requirement | Disposition |
|---|---|---|---|---|
| `.gitignore` | Excludes managed runs, virtual environment, local/private outputs and caches. | `.gitignore` | Keep rules preventing local sessions, weights, env and caches from entering Git. | Remains in place |
| `COMPARISON.md` | Historical comparison report. | `docs/history/COMPARISON.md`<br>`docs/history/COMPARISON.ar.md` | Preserve original content, attribution and date; produce the English/Arabic pair without rewriting history. | Move with original report reference/date |
| `FINAL_REPORT.md` | Historical experiment report. | `docs/history/FINAL_REPORT.md`<br>`docs/history/FINAL_REPORT.ar.md` | Preserve original content, attribution and date; produce the English/Arabic pair. | Move with original report reference/date |
| `LICENSE` | Project license. | `LICENSE` | Preserve legal terms and notices. | Remains in place |
| `NOTICE.md` | Rights and attribution notices. | `NOTICE.md` | Preserve all attribution and legal notices. | Remains in place |
| `README.md` | Long bilingual landing and usage guide (2,029 lines at the corrected pre-inventory commit). | `README.md`<br>`README.ar.md`<br>`docs/README.md`<br>`docs/README.ar.md`<br>`docs/` | Keep legal notices and equivalent bilingual content; P5.10 shortens root pages and splits topic guides; topic paths are reserved, not created now. | Short paired landing pages, indexes and topic guides in P5.10 |
| `docs/P1_W01_W02_NOTES.md` | Historical P1 protection notes. | `docs/history/P1_W01_W02_NOTES.md`<br>`docs/history/P1_W01_W02_NOTES.ar.md` | Preserve original reference and date; translate as a paired historical document. | Move with original report reference/date |
| `eval_llm.py` | Legacy inference CLI entrypoint. | `wameed/evaluation/inference.py`<br>`eval_llm.py` | Preserve CLI discovery/defaults, output behavior, stop handling and offline generation-budget validation. | Split implementation from entrypoint |
| `images/gpt3_config.png` | Reference documentation image. | `images/gpt3_config.png` | Keep image and existing references valid. | Remains in place |
| `images/logo.png` | Project logo image. | `images/logo.png` | Keep image and existing references valid. | Remains in place |
| `images/logo2.png` | Alternate project logo image. | `images/logo2.png` | Keep image and existing references valid. | Remains in place |
| `images/rope_ppl.png` | Reference plot image. | `images/rope_ppl.png` | Keep image and existing references valid. | Remains in place |
| `requirements.txt` | Compatible dependency install entrypoint. | `requirements.txt` | Keep install compatibility until packaging changes are separately approved. | Remains in place |

### 3.2 Model, tokenizer and data — 33 paths

| Source path | Role | Approved target(s) | Compatibility requirement | Disposition |
|---|---|---|---|---|
| `dataset/__init__.py` | Legacy dataset package import entry. | `wameed/data/__init__.py` | Preserve old package import while callers migrate. | Move with compatibility entrypoint |
| `dataset/arabic_extra.py` | Authored Arabic reference examples. | `wameed/data/legacy/arabic_extra.py` | Preserve content/provenance; keep outside default training path. | Move |
| `dataset/build_arabic_corpus.py` | Legacy synthetic Arabic corpus builder. | `wameed/data/legacy/build_arabic_corpus.py` | Preserve explicit legacy behavior and guard against default training use. | Move |
| `dataset/build_real_corpus.py` | Real pretraining corpus builder. | `wameed/data/build/pretrain.py` | Preserve deterministic build rules, provenance and old invocation path while used. | Move with compatibility entrypoint |
| `dataset/build_sft_corpus.py` | SFT corpus builder. | `wameed/data/build/sft.py` | Preserve deterministic SFT construction, assistant-only rules and old invocation path while used. | Move with compatibility entrypoint |
| `dataset/eval_understanding.jsonl` | Final held-out understanding benchmark questions. | `data/evaluation/eval_understanding.jsonl` | Preserve content and identity; never use for training or tuning; move with its provenance. | Move |
| `dataset/eval_understanding.provenance.jsonl` | Provenance for final evaluation questions. | `data/evaluation/eval_understanding.provenance.jsonl` | Preserve line-order correspondence with the benchmark file. | Move |
| `dataset/extract_weather_qa.py` | Weather QA source extraction. | `wameed/data/sources/weather.py` | Preserve extraction rules, source attribution and deterministic output. | Move |
| `dataset/fetch_gutenberg_en.py` | English Gutenberg source connector. | `wameed/data/sources/gutenberg.py` | Preserve source record, license and deterministic fetch behavior. | Move |
| `dataset/fetch_wikipedia_ar.py` | Arabic Wikipedia source connector. | `wameed/data/sources/wikipedia.py` | Merge by language without changing records or attribution. | Consolidate by language |
| `dataset/fetch_wikipedia_en.py` | English Wikipedia source connector. | `wameed/data/sources/wikipedia.py` | Merge by language without changing records or attribution. | Consolidate by language |
| `dataset/live_check_samples.py` | On-demand live source sample audit. | `wameed/data/audit/live_sources.py` | Preserve opt-in network behavior and audit evidence format. | Move |
| `dataset/lm_dataset.py` | Dataset classes, prompt formatting, masking and training-split guards. | `wameed/tokenization/prompts.py`<br>`wameed/data/datasets/pretrain.py`<br>`wameed/data/datasets/sft.py`<br>`wameed/data/datasets/preferences.py`<br>`wameed/data/datasets/agent.py`<br>`wameed/data/audit/overlap.py` | Re-export `PretrainDataset`, `SFTDataset`, `DPODataset`, `RLAIFDataset`, `AgentRLDataset`, `assert_training_split` and prompt helpers until trainers/tests/CLI migrate; preserve assistant masking and prompt parity. | Distribute with compatibility entrypoint |
| `dataset/pretrain_real_arabic.jsonl` | Real Arabic pretraining corpus. | `data/pretrain/pretrain_real_arabic.jsonl` | Preserve file bytes, row order and source role; not synthetic. | Move |
| `dataset/pretrain_t2t_mini.jsonl` | Legacy synthetic pretraining toy corpus. | `data/legacy/pretrain_t2t_mini.jsonl` | Keep excluded from default training and preserve bytes. | Move |
| `dataset/pronoun_scenarios.py` | Pronoun scenario builder data. | `wameed/data/build/pronouns.py` | Preserve scenarios and deterministic ordering. | Move |
| `dataset/sft_audit.json` | Historical SFT audit result. | `data/audits/sft_audit.json` | Preserve historical audit content and identity. | Move |
| `dataset/sft_real_arabic.jsonl` | Real SFT instruction/response corpus. | `data/sft/sft_real_arabic.jsonl` | Preserve bytes, row order and assistant target semantics. | Move |
| `dataset/sft_real_arabic.provenance.jsonl` | Provenance for SFT corpus rows. | `data/sft/sft_real_arabic.provenance.jsonl` | Preserve line-order correspondence with `sft_real_arabic.jsonl`. | Move |
| `dataset/sft_wameed_brand.jsonl` | Wameed brand input examples. | `data/inputs/sft_wameed_brand.jsonl` | Preserve content and provenance; input example only. | Move |
| `dataset/sft_weather_qa.jsonl` | Weather QA input examples. | `data/inputs/sft_weather_qa.jsonl` | Preserve content and provenance; input example only. | Move |
| `dataset/slice_real_arabic.py` | Arabic web text extraction/slicing helper. | `wameed/data/sources/arabic_web.py` | Preserve source extraction rules and attribution. | Move |
| `dataset/test_sft_corpus.py` | SFT corpus/data regression tests (11 cases). | `tests/regression/test_sft_corpus.py` | Preserve all 11 cases and behavior; update `sys.path` and `scripts.eval_understanding` coupling in the same move. | Move |
| `dataset/understanding_data.py` | Evaluation split/fact-slot builder. | `wameed/data/build/splits.py` | Preserve held-out split and answer normalization behavior. | Move |
| `dataset/verify_real_corpus.py` | Pretraining corpus auditor. | `wameed/data/audit/pretrain.py` | Preserve audit rules and old invocation path while used. | Move with compatibility entrypoint |
| `dataset/verify_sft_corpus.py` | SFT corpus auditor. | `wameed/data/audit/sft.py` | Preserve audit rules and old invocation path while used. | Move with compatibility entrypoint |
| `dataset/wameed_tokenizer.json` | Tokenizer JSON reference (same blob digest as `model/tokenizer.json` at baseline). | `assets/tokenizers/arabic/tokenizer.json` | Preserve tokenizer JSON content and identity fingerprint; historical-session identity remains to be verified before merging paths. | Unified reference |
| `dataset/wameed_tokenizer.txt` | Historical tokenizer text reference. | `assets/tokenizers/legacy/wameed_tokenizer.txt` | Preserve historical bytes and reference status. | Move |
| `model/__init__.py` | Legacy model package import entry. | `wameed/model/__init__.py` | Preserve old imports while callers migrate. | Move with compatibility entrypoint |
| `model/model_lora.py` | LoRA adapters and load/save/merge helpers. | `wameed/model/lora.py` | Preserve LoRA key naming, merge behavior and old imports. | Move with compatibility entrypoint |
| `model/model_wameed.py` | Wameed config, layers, MoE blocks, model and causal LM. | `wameed/model/config.py`<br>`wameed/model/layers.py`<br>`wameed/model/transformer.py`<br>`wameed/model/causal_lm.py`<br>`wameed/model/generation.py` | Preserve `WameedConfig`, `WameedModel`, `WameedForCausalLM`, all state-dict key names/shapes and generation behavior; old import entry stays until migration is verified. | Distribute with compatibility entrypoint |
| `model/tokenizer.json` | Runtime tokenizer JSON reference (same blob digest as `dataset/wameed_tokenizer.json` at baseline). | `assets/tokenizers/arabic/tokenizer.json` | Preserve tokenizer content, special tokens and identity fingerprint; do not assume historical identity from the shared blob alone. | Unified reference |
| `model/tokenizer_config.json` | Tokenizer settings and chat template. | `assets/tokenizers/arabic/tokenizer_config.json` | Preserve chat template, special tokens and stop-id resolution behavior. | Move |

### 3.3 Run entrypoints — 7 paths

| Source path | Role | Approved target(s) | Compatibility requirement | Disposition |
|---|---|---|---|---|
| `scripts/chat_api.py` | Chat client CLI entrypoint. | `wameed/config/runtime.py`<br>`wameed/serving/client.py`<br>`scripts/chat_api.py` | Preserve CLI defaults, prompt formatting, stop ids and client behavior. | Split implementation from entrypoint |
| `scripts/convert_model.py` | Model conversion/export CLI entrypoint. | `wameed/export/transformers.py`<br>`scripts/convert_model.py` | Preserve conversion modes, weight/key mapping, tokenizer export and CLI validation. | Split implementation from entrypoint |
| `scripts/eval_toolcall.py` | Tool-call evaluation CLI entrypoint. | `wameed/evaluation/tool_calls.py`<br>`scripts/eval_toolcall.py` | Preserve parser, offline behavior, prompt parity and scoring semantics. | Split implementation from entrypoint |
| `scripts/eval_understanding.py` | Understanding evaluation CLI entrypoint. | `wameed/evaluation/understanding.py`<br>`scripts/eval_understanding.py` | Preserve generate/score modes, path discovery, prompt parity and `sys.path`/import ordering workaround. | Split implementation from entrypoint |
| `scripts/serve_openai_api.py` | OpenAI-compatible serving CLI entrypoint. | `wameed/config/runtime.py`<br>`wameed/serving/api.py`<br>`scripts/serve_openai_api.py` | Preserve request/stream structure, stop behavior, parser and no-port usage. | Split implementation from entrypoint |
| `scripts/training_session.py` | Managed-session CLI entrypoint and orchestration. | `wameed/runtime/sessions/control.py`<br>`wameed/runtime/sessions/worker.py`<br>`wameed/config/training.py`<br>`wameed/config/paths.py`<br>`scripts/training_session.py` | Preserve all subcommands/flags/aliases, JSON output, exit codes 0/1/2/8/12/13/14, result retrieval with custom `--runs-root`, timeout validation and Windows behavior; keep script thin. | Split implementation from entrypoint |
| `scripts/web_demo.py` | Local web demo CLI entrypoint. | `wameed/serving/web_demo.py`<br>`scripts/web_demo.py` | Preserve UI/chat behavior, prompt formatting and CLI options. | Split implementation from entrypoint |

### 3.4 Training and sessions — 14 paths

| Source path | Role | Approved target(s) | Compatibility requirement | Disposition |
|---|---|---|---|---|
| `trainer/rollout_engine.py` | Rollout/trajectory generation engine. | `wameed/training/advanced/rollout.py` | Preserve rollout interfaces and old import path while advanced trainers migrate. | Move with compatibility entrypoint |
| `trainer/runtime_resolution.py` | Model/config resolution, verified loading, prompts, special tokens and stop ids. | `wameed/runtime/loading/resolution.py`<br>`wameed/runtime/loading/model_loader.py`<br>`wameed/tokenization/prompts.py`<br>`wameed/tokenization/special_tokens.py`<br>`wameed/config/runtime.py` | Preserve discovery/verified-record rules, tokenizer identity checks, prompt parity and consumers; keep old import path for scripts/tests. | Distribute with compatibility entrypoint |
| `trainer/session_manager.py` | Managed session state, control channel, locking, spawning, progress and metrics, plus atomic/lock helpers. | `wameed/runtime/sessions/session.py`<br>`wameed/runtime/sessions/state.py`<br>`wameed/runtime/sessions/registry.py`<br>`wameed/runtime/sessions/control.py`<br>`wameed/runtime/sessions/worker.py`<br>`wameed/runtime/sessions/progress.py`<br>`wameed/runtime/sessions/metrics.py`<br>`wameed/config/paths.py`<br>`wameed/storage/atomic.py`<br>`wameed/storage/locks.py`<br>`wameed/storage/integrity.py` | Preserve run/status/request/ack schemas, `run.json`/`writer.json` contracts, writer/spawn/control locks, restart reservation and settlement, deadline bounds, stop priority, exit 13/14 payloads and stdlib-only import safety; keep compatibility module and patched symbols. | Distribute with compatibility entrypoint |
| `trainer/train_agent.py` | Multi-turn agent trainer. | `wameed/training/advanced/agent.py` | Preserve CLI/import compatibility and existing training behavior. | Move with compatibility entrypoint |
| `trainer/train_distillation.py` | Knowledge distillation trainer. | `wameed/training/advanced/distillation.py` | Preserve CLI/import compatibility and existing training behavior. | Move with compatibility entrypoint |
| `trainer/train_dpo.py` | DPO preference trainer. | `wameed/training/advanced/dpo.py` | Preserve CLI/import compatibility and existing training behavior. | Move with compatibility entrypoint |
| `trainer/train_full_sft.py` | Full SFT trainer entrypoint, dataset/base validation, train loop and resume/validation hooks. | `wameed/training/engine.py`<br>`wameed/training/context.py`<br>`wameed/training/optimization.py`<br>`wameed/training/schedules.py`<br>`wameed/training/strategies/full_sft.py`<br>`wameed/config/training.py` | Preserve CLI flags/defaults, base/tokenizer gates, checkpoint keys, save/validation schedules, resume parity and legacy cwd invocation. | Distribute with compatibility entrypoint |
| `trainer/train_grpo.py` | GRPO trainer. | `wameed/training/advanced/grpo.py` | Preserve CLI/import compatibility and existing training behavior. | Move with compatibility entrypoint |
| `trainer/train_lora.py` | LoRA trainer. | `wameed/training/advanced/lora.py` | Preserve CLI/import compatibility and adapter behavior. | Move with compatibility entrypoint |
| `trainer/train_ppo.py` | PPO trainer. | `wameed/training/advanced/ppo.py` | Preserve CLI/import compatibility and existing training behavior. | Move with compatibility entrypoint |
| `trainer/train_pretrain.py` | Pretraining entrypoint, dataset setup, train loop and resume/validation hooks. | `wameed/training/engine.py`<br>`wameed/training/context.py`<br>`wameed/training/optimization.py`<br>`wameed/training/schedules.py`<br>`wameed/training/strategies/pretrain.py`<br>`wameed/config/training.py` | Preserve CLI flags/defaults, checkpoint keys, save/validation schedules, resume parity and legacy cwd invocation. | Distribute with compatibility entrypoint |
| `trainer/train_tokenizer.py` | Tokenizer training trainer entrypoint. | `wameed/tokenization/train.py`<br>`scripts/train_tokenizer.py` | Preserve CLI/import behavior and tokenizer output identity. | Distribute with compatibility entrypoint |
| `trainer/trainer_utils.py` | Shared utilities: schedules/sampling/distributed, checkpoint safety, loading, tokenizer identity, locks/atomic I/O, RNG/optimizer and completion records. | `wameed/training/schedules.py`<br>`wameed/training/sampling.py`<br>`wameed/training/distributed.py`<br>`wameed/training/advanced/rewards.py`<br>`wameed/runtime/checkpoints/schema.py`<br>`wameed/runtime/checkpoints/ownership.py`<br>`wameed/runtime/checkpoints/writer.py`<br>`wameed/runtime/checkpoints/commit.py`<br>`wameed/runtime/checkpoints/reader.py`<br>`wameed/runtime/checkpoints/validation.py`<br>`wameed/runtime/checkpoints/optimizer.py`<br>`wameed/runtime/checkpoints/random_state.py`<br>`wameed/runtime/checkpoints/resume.py`<br>`wameed/runtime/checkpoints/completion.py`<br>`wameed/runtime/checkpoints/retention.py`<br>`wameed/runtime/checkpoints/legacy.py`<br>`wameed/runtime/loading/resolution.py`<br>`wameed/runtime/loading/model_loader.py`<br>`wameed/tokenization/identity.py`<br>`wameed/storage/atomic.py`<br>`wameed/storage/locks.py`<br>`wameed/storage/integrity.py` | Preserve model/state-dict keys, tokenizer identity, verified generation selection, generation pair atomicity, Windows replace retries, lock ownership, completion records and all monkeypatched symbols (`commit_generation`, `get_lr`, `_release_lock`, `_assert_pair_consistent`, `resolve_weight_path`, etc.) until callers/tests migrate. | Distribute with compatibility entrypoint |
| `trainer/validation.py` | Independent validation data checks, validation datasets, causal CE, schedule and evaluator. | `wameed/training/validation.py`<br>`wameed/data/datasets/sft.py`<br>`wameed/data/audit/overlap.py` | Preserve held-out rejection, exact-match overlap limits, assistant-only SFT targets, deterministic evaluation and lazy imports; keep compatibility module. | Distribute with compatibility entrypoint |

### 3.5 Trainer/runtime tests — 9 paths

| Source path | Role | Approved target(s) | Compatibility requirement | Disposition |
|---|---|---|---|---|
| `trainer/test_p1_protections.py` | SFT base certification, resume refusal and protection tests (52 collected cases; helper class not collected). | `tests/integration/test_sft_base.py`<br>`tests/regression/test_resume_integrity.py` | Preserve all cases, runpy/subprocess trainer hooks and sandbox environment variables; update import/patch targets in the same change. | Distribute |
| `trainer/test_p3_runtime.py` | Runtime resolution, prompt parity, consumer and API termination/stream tests (32 cases). | `tests/unit/test_runtime_resolution.py`<br>`tests/integration/test_clients.py` | Preserve all cases, `__import__` discovery checks and offline API expectations. | Distribute |
| `trainer/test_p4_control.py` | Session control transitions, queue precedence, locks, restart reservation and deadlines (21 cases). | `tests/unit/test_session_control.py` | Preserve all cases including R2.1/R2.2 concurrency/deadline coverage and patched `write_ack`/`RunLock` points. | Move |
| `trainer/test_p4_progress.py` | Progress counters, rendering, stale information and safe print (5 cases). | `tests/unit/test_progress.py` | Preserve exact progress numbers/rendering and ASCII-safe output checks. | Move |
| `trainer/test_p4_recovery.py` | Reference coherence, save-schedule and malformed-reference refusal tests (8 cases). | `tests/unit/test_schedules.py`<br>`tests/integration/test_recovery.py` | Preserve all cases and runpy trainer injection hooks. | Distribute |
| `trainer/test_p4_resume.py` | Managed resume parity, restart and counter reconciliation tests (7 cases). | `tests/integration/test_resume_parity.py` | Preserve all cases, subprocess CLI runner and Windows process cleanup. | Move |
| `trainer/test_p4_sessions.py` | Managed session CLI lifecycle, control/result retrieval, resume operation identity and deadline admission tests (21 cases). | `tests/integration/test_managed_sessions.py` | Preserve all cases, deterministic barriers, spawn wrapper patch points and child-process reaping. | Move |
| `trainer/test_p4_validation.py` | Validation loss/schedule/data identity and Windows atomic replace tests (14 cases). | `tests/unit/test_validation_loss.py`<br>`tests/integration/test_validation.py` | Preserve all cases, dataset/trainer equivalence checks and Windows retry regression. | Distribute |
| `trainer/test_review_corrections.py` | Ownership, generation selection, resume integrity, tokenizer identity, prompt parity, entrypoints, destination binding, publication and warm-start regressions (82 cases). | `tests/regression/test_ownership.py`<br>`tests/regression/test_generation_selection.py`<br>`tests/regression/test_resume_integrity.py`<br>`tests/regression/test_tokenizer_identity.py`<br>`tests/regression/test_prompt_parity.py`<br>`tests/regression/test_runtime_entrypoints.py`<br>`tests/regression/test_destination_binding.py`<br>`tests/regression/test_publication.py`<br>`tests/regression/test_warm_start.py` | Preserve all cases, source/runpy/subprocess hooks, monkeypatched attributes and model/tokenizer/generation contracts. | Distribute |

## 4. Dependencies, hidden coupling and duplication found in the source

Measured on the P5.1 starting HEAD `d4cb6dcc1908d1474b34919d57daff677d4e612c` (source files identical to `ce38052830bd17aa9f4471a28972dbf4ff0e3121`, plus the P5.0 documentation pair), decoding tracked files as UTF-8 and counting with `str.splitlines()` so an unterminated final line is counted. Full measurement tables and the review-prompt thresholds are in [architecture.md](architecture.md): 51 Python files, 13 non-test files over 400 lines and 8 test files over 500 lines.

- **Language and cycles:** 51 Python files; static import analysis (including relative imports and lazy imports) finds 0 dependency cycles. `trainer/session_manager.py` imports only the standard library and is safe to import without torch. `trainer/trainer_utils.py` eagerly imports torch, numpy, transformers and `model.model_wameed`. `trainer/runtime_resolution.py` imports torch, transformers, model and trainer_utils. `model/model_wameed.py` and `model/model_lora.py` are imported directly by scripts, trainers and tests.
- **Current dependency directions:** trainers import `model.model_wameed`, `dataset.lm_dataset`, `trainer.trainer_utils`, `trainer.session_manager` and `trainer.validation`; `scripts/training_session.py` imports `trainer.session_manager` at top level and lazily imports `trainer.trainer_utils`, `trainer.validation` and `dataset.lm_dataset`; `scripts/eval_understanding.py` adds the `dataset` directory to `sys.path` before importing `trainer.runtime_resolution`; `dataset/test_sft_corpus.py` imports `scripts.eval_understanding`; `trainer/validation.py` lazily imports `dataset.lm_dataset` and `trainer.trainer_utils` and uses `__import__('hashlib')`; trainers import `datasets` before torch as a Windows DLL workaround.
- **Path, CLI and subprocess coupling:** `scripts/training_session.py` resolves `ROOT` from `__file__` and calls `git rev-parse HEAD` in that root; `trainer/session_manager.py` sets `REPO_ROOT` from `__file__` and spawns `trainer/train_pretrain.py` or `trainer/train_full_sft.py` with `cwd=REPO_ROOT`; trainers default to relative paths `../dataset/pretrain_real_arabic.jsonl`, `../dataset/sft_real_arabic.jsonl`, `../dataset/wameed_tokenizer.json`, `../model` and `../out` resolved by the CLI relative to the repo root, so invocation from the legacy `trainer/` working directory must keep working.
- **Test patching and hidden hooks:** tests patch globals and module attributes (`trainer.session_manager.write_ack`, `spawn_trainer`, `RunLock.acquire`; `trainer.trainer_utils.commit_generation`, `get_lr`, `_release_lock`, `_assert_pair_consistent`; `lm_dataset.random.random`; `builtins.input`), run trainers with `runpy.run_path(..., run_name='__main__')`, inspect `sys.modules`, spawn child CLIs/wrappers, and use environment sandboxes (`P1_*`, `P4*`, `I3_*`, `WAMEED_P1_SANDBOX`). Moving a symbol without keeping its patch/import surface breaks these tests; update tests and forwarding shims in the same reviewable change.
- **Measured large units:** `trainer/trainer_utils.py` is 2,718 lines (largest functions: `load_resume_strict` 218 lines, `commit_generation` 160, `VerifiedSelection` class 113 at L552–L664, `validate_committed_loaded` 107, `_validate_param_trace` 90, `publish_final_output` 85, `make_pair_payloads` 79); `trainer/session_manager.py` is 2,061 lines with `ManagedSession` class spanning 887 lines (L1025–L1911); `scripts/training_session.py` is 966 lines; `trainer/runtime_resolution.py` is 726 lines; `trainer/train_full_sft.py` is 601 lines; `trainer/train_pretrain.py` is 459 lines; `dataset/lm_dataset.py` is 396 lines; `model/model_wameed.py` is 316 lines. Reconciliation: the earlier 2,717 / 600 / 458 figures came from counting newline-terminated lines; 12 tracked Python files lack a trailing newline (`dataset/__init__.py`, `eval_llm.py`, `model/__init__.py`, `model/model_wameed.py`, `trainer/train_distillation.py`, `trainer/train_dpo.py`, `trainer/train_full_sft.py`, `trainer/train_grpo.py`, `trainer/train_lora.py`, `trainer/train_ppo.py`, `trainer/train_pretrain.py`, `trainer/trainer_utils.py`), and `splitlines()` yields 2,718 / 601 / 459. All other earlier figures match.
- **Duplicated logic:** `train_epoch` is 135 lines in `trainer/train_pretrain.py` (L46–L180) and 135 lines in `trainer/train_full_sft.py` (L44–L178); the two function bodies are textually identical (similarity 1.0) at the corrected commit and starting HEAD. `trainer_utils.py` and `session_manager.py` both define `sha256_file` and separate Windows atomic-replace retry/fsync helpers (`_replace_with_retry`/`write_atomic_text` and `atomic_replace`/`_fsync_file`). Lock logic exists in both `session_manager.RunLock` and `trainer_utils._acquire_lock`/`_release_lock`. Large test modules: `test_review_corrections.py` 5,320 lines/82 cases, `test_p4_sessions.py` 1,664/21, `test_p4_validation.py` 1,411/14, `test_p4_resume.py` 1,178/7, `test_p1_protections.py` 873/52 collected, `test_p4_control.py` 775/21, `test_p4_recovery.py` 532/8, `test_p3_runtime.py` 510/32.

## 5. Small classes/strategies versus pure functions, and proposed staging

**Approved decision:** the unified tree and section 7 targets from the architecture document are the destination authority; it allows coherent small modules to be merged during implementation and requires import direction and compatibility checks. **Proposal only (not approved and not started here):** the following classification and staging is a recommendation for later review, one responsibility per change; the ownership and dependency contract is defined in [architecture.md](architecture.md).

- **State owners/classes:** `ManagedSession` (session lifecycle, pause/resume, control settlement, progress/metrics), `RunLock` and `_ControlLock` (lock ownership/context), `SessionError`/`AdmissionExpired`/`_ControlLockDeadline`/`StopTraining`/`PausedResume` (small error/signal types), `VerifiedSelection` (immutable hash-pinned class selecting one certified weight/resume pair; 113 lines, L552–L664), `RecordResult` (record class, 13 lines) and `ResumeError` (exception class, 7 lines), `SkipBatchSampler` and `LMForRewardModel` (small training adapters), `WameedConfig`/`WameedModel`/`WameedForCausalLM` and LoRA helpers (model objects). Proposed strategy contract: `TrainingStrategy` base with `PretrainingStrategy` and `FullSFTStrategy`; `TrainingEngine` owns the batch loop and `TrainingContext` owns attempt state; advanced trainers stay independent until their workflow compatibility is proven.
- **Pure calculations versus effects:** keep pure calculations — path/run-ID/request-ID validation, digest helpers over values, schedule helpers (`get_lr`, `expected_update_attempts`, `next_epoch_save_step`, shared validation-due rule), sampling/skip helpers, checkpoint reference/payload validation, progress counters/render helpers and independent validation overlap/normalization — separate from state owners and from effects: filesystem reads/writes and JSON/atomic file helpers, hashing files, lock ownership, process control, RNG capture/restore mutation and optimizer state restoration/mutation. Those effects are not pure functions. Keeping pure helpers separate lets both trainers share one implementation without sharing mutable session state.
- **Proposed stages (review each separately):**
  1. Unify storage primitives and pure helpers (`atomic.py`, `locks.py`, `integrity.py`, pure hashing, path/ID validation) with old re-exports; keep lock files and Windows retry semantics unchanged; keep pure calculations separate from filesystem, process, RNG and optimizer effects.
  2. Extract the shared training loop into `wameed/training/engine.py`, attempt state into `context.py` and the two strategies; delete no compatibility entrypoint; preserve model keys, checkpoint formats, CLI defaults and resume parity.
  3. Split checkpoint state into `wameed/runtime/checkpoints/*`, keeping `trainer_utils` forwarding names and test hooks; preserve verified generation selection, pair atomicity and completion records.
  4. Split sessions/control/worker/progress/metrics and CLI orchestration into `wameed/runtime/sessions/*` and config; keep request/ack schemas, restart reservation, deadline/exit contracts and compatibility imports.
  5. Separate model, tokenizer/prompt and data modules into `wameed/model/`, `wameed/tokenization/`, `wameed/data/`; retain `model/` and `dataset/` shims and tokenizer files until historical tokenizer identity is resolved.
  6. Move evaluation/serving/export/loading implementations behind thin `scripts/` and `eval_llm.py` entrypoints; preserve CLI/consumer/API tests and Windows cross-directory invocation.
  7. Relocate tests by behavior into `tests/` and add architecture/import/compatibility guards; then handle the approved docs split in P5.10 after P5.9. Cleanup/retention remains a separate, later approval.

## 6. Ten-suite behavioral baseline and post-move verification

Historical columns are labeled by commit: `Before P4-R1` is `a936b305d9696ed167c4f1f914fcdb9e051db4cb` (222 cases), `After P4-R1` is `7f62b85306bd200a184e523c83d62bc801a2fdab` (240), `After P4-R2` is `ce38052830bd17aa9f4471a28972dbf4ff0e3121` (253), and the P5.0 documentation commit `d4cb6dcc1908d1474b34919d57daff677d4e612c` is unchanged at 253. P4-R2 focused runs on the corrected commit passed: control 21, sessions 21; all six P4 suites passed (control 21, progress 5, recovery 8, resume 7, sessions 21, validation 14). Later P5.1 additions are recorded separately below and do not alter these historical columns.

| Suite | Before P4-R1 (`a936b305`) | After P4-R1 (`7f62b853`) | After P4-R2 (`ce380528`) | Approved target test paths | Critical behavior checked |
|---|---|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | 52 | `tests/integration/test_sft_base.py`, `tests/regression/test_resume_integrity.py` | SFT base certification, resume refusal/integrity, checkpoint keys and pair publication. |
| `dataset/test_sft_corpus.py` | 11 | 11 | 11 | `tests/regression/test_sft_corpus.py` | Corpus provenance, held-out splits, assistant masking, data guards. |
| `trainer/test_p3_runtime.py` | 32 | 32 | 32 | `tests/unit/test_runtime_resolution.py`, `tests/integration/test_clients.py` | Resolution, tokenizer/prompt/stop parity, consumer entrypoints and no-port APIs. |
| `trainer/test_review_corrections.py` | 82 | 82 | 82 | `tests/regression/test_ownership.py`, `tests/regression/test_generation_selection.py`, `tests/regression/test_resume_integrity.py`, `tests/regression/test_tokenizer_identity.py`, `tests/regression/test_prompt_parity.py`, `tests/regression/test_runtime_entrypoints.py`, `tests/regression/test_destination_binding.py`, `tests/regression/test_publication.py`, `tests/regression/test_warm_start.py` | Ownership/locks, generation selection, resume/RNG/optimizer, tokenizer identity, prompt parity, CLI entrypoints, destinations, publication, warm start. |
| `trainer/test_p4_recovery.py` | 8 | 8 | 8 | `tests/unit/test_schedules.py`, `tests/integration/test_recovery.py` | Reference coherence, save schedule and malformed-reference refusal. |
| `trainer/test_p4_sessions.py` | 7 | 10 | 21 | `tests/integration/test_managed_sessions.py` | CLI/control/result retrieval, resume operation identity, lock contention/deadline admission, stop priority. |
| `trainer/test_p4_progress.py` | 5 | 5 | 5 | `tests/unit/test_progress.py` | Counters, rendering, stale information and safe print. |
| `trainer/test_p4_control.py` | 8 | 19 | 21 | `tests/unit/test_session_control.py` | Control transitions, queue/precedence, writer/spawn locks, restart reservation, deadline bounds. |
| `trainer/test_p4_resume.py` | 7 | 7 | 7 | `tests/integration/test_resume_parity.py` | Resume parity, counters, plan identity and multi-rank refusal. |
| `trainer/test_p4_validation.py` | 10 | 14 | 14 | `tests/unit/test_validation_loss.py`, `tests/integration/test_validation.py` | Validation schedule/equivalence, data rejection/overlap, causal CE, Windows atomic replace retry. |
| **Total** | **222** | **240** | **253** | | |

**Later P5.1 additions (separate from the historical columns):** Item 1 (`1ac2fbf`) added 5 cases to `trainer/test_p4_sessions.py` (21 → 26) and Item 2 (`32e4ca9`) added 2 cases to `trainer/test_p4_control.py` (21 → 23); the ten-suite total becomes 260. These additions are verified by the P5.1 final gate and are not attributed retroactively to the historical commits.

**Later P5.2 additions (separate from the historical columns):** five commits between `3ace9824` and `12d4312` added 5 cases to the ten behavior suites (resume 7 → 8, control 23 → 26, sessions 26 → 27) and 34 cases across all 14 listed suites (ten-suite total 260 → 265; architecture imports 11 → 16; new resume-parity 7 and SFT-base 17 integration suites). Details, mapping notes and the complete 14-suite count table are in section 10; the historical columns above are unchanged.

**Verification rules after each future move:** run each suite separately from the repository root with `venv\Scripts\python.exe -B`, clearing inherited managed-run variables (`WAMEED_MANAGED_*`, `WAMEED_RUN_ID`, `WAMEED_ATTEMPT_ID`, `WAMEED_RUNS_ROOT`, `WAMEED_SESSION_STAGE`, `WORLD_SIZE`, `RANK`, `LOCAL_RANK`) and test sandbox variables; require exit 0, no skips, no weakened checks, and exact or traceably increased case counts. Rerun the new concurrency/deadline regressions three consecutive times on Windows, counting the full-suite run as the first, and record every result. Keep each critical anchor: model state-dict keys and tokenizer identity (test_review_corrections Item2/3/4/8/9/10/11, test_p3_runtime, test_p4_recovery); verified generation selection and checkpoint pair integrity (p1, review Item1/3/8/9/10/11, p4 recovery/resume); control schemas, lock files, restart reservation, stop priority and exit 13/14 contracts (p4 control/sessions); shared validation schedule and independent-validation boundaries (p4 recovery/validation); Windows replace retry and cross-cwd legacy invocation (p4 validation/sessions/control); CLI entrypoints and data corpus guards (p3, review Item5/6, p4 sessions, sft corpus). Preserve the test-visible patch points listed in section 4 until tests are updated in the same change.

## 7. Unresolved owner decisions, open risks and conventions

- **P5.10 docs split is approved after P5.9:** root landing pages stay long until P5.9 completes; P5.10 is approved to follow P5.9 with the short `README` pair, indexes and topic guides under `docs/` reserved, not created now. P5.0 added only the bilingual migration guide pair and P5.1 adds the bilingual architecture pair. English uses `.md`; Arabic uses Modern Standard Arabic with suffix `.ar.md`; each page toggles language at the top and internal links follow page language. Preserve `LICENSE`, `NOTICE.md`, attribution and historical report references/dates.
- **Validation data in P6:** `data/validation/` and its README pair are reserved for P6; no validation data is fabricated or moved now. `data/evaluation/eval_understanding.jsonl` remains held-out and must not be used for training or tuning.
- **Tokenizer identity:** `dataset/wameed_tokenizer.json` and `model/tokenizer.json` share one blob digest (`c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3`) at baseline; this does not prove which tokenizer a historical session used. Verify historical identity before merging or removing either path; do not infer it.
- **Historical Windows resume failure:** its root cause was not conclusively established from the available evidence. Current tests cover transient sharing-violation retries, lock ownership, cross-process resume and cleanup, but passing them does not prove the original incident's cause; the P5.1 explicit restart-settlement and admission-deadline fixes do not establish it either. Treat it as an open risk during movement.
- **Local-only artifacts and cleanup:** `runs/`, `out/`, `checkpoints/` and `venv/` are covered by the tracked ignore rules; `.local/` is intended to be private but is absent from the tracked ignore rules at `d4cb6dcc1908d1474b34919d57daff677d4e612c`: `git check-ignore --no-index -v .local` exits 1 with no output, and the directory itself is absent. P5.1 neither creates `.local/` nor changes `.gitignore`; until a separate policy decision it must stay untracked manually. None of these local-only artifacts were moved, cleaned or committed. No deletion or retention approval exists; historical session paths and any external archive/backup must be reviewed before archiving or removing anything. Exact local counts/sizes are in the operator handoff, not in public Git.
- **Implementation latitude:** the approved tree fixes destinations and import direction and allows merging coherent small modules and adding package `__init__.py` files only on actual need; module-level APIs, extraction order and internal interface shapes are pending implementation details for per-change review, not settled by this inventory, and no speculative placeholder classes are authorized. Any new or untracked file must be mapped before a move; absence from this 76-row list is not a reason to delete a file.

## 8. P5.0 verification record

This documentation-only change was checked programmatically before commit: both language maps list the same 76 source paths and identical approved target sets (matching section 7 of the architecture document, including the directory target `docs/`); every Markdown link resolves locally; no machine paths, private filenames, raw logs, credentials, local data or generated outputs are staged; only `docs/migration.md` and `docs/migration.ar.md` are added, with clean whitespace and no self-referential commit hash. No source file moves or P5.1 work are included; the final gate runs all ten suites and the repeated concurrency/deadline regressions after this commit.

## 9. P5.1 documentation correction record

This P5.1 documentation change adds `docs/architecture.md` and `docs/architecture.ar.md` and corrects both migration guides in one commit. It reconfirms the approved phase boundaries — P5.10 after P5.9, P6 validation data, historical tokenizer evidence, retention decisions and the unproven historical Windows resume cause remain separate — corrects the section 6 timeline to measured commit snapshots (222 before P4-R1 at `a936b305`, 240 after P4-R1 at `7f62b853`, 253 after P4-R2 at `ce380528`, unchanged by P5.0 `d4cb6dc`) while recording later P5.1 additions separately, corrects the section 4 measurement method to UTF-8 `splitlines()` (2,718 / 601 / 459 lines) with the trailing-newline reconciliation, classifies `VerifiedSelection` as a class and separates pure calculations from effects in section 5, and records the `.local/` ignore-rule finding in section 7. The four documentation files were validated as a paired English/Arabic set: matching section and table structure, resolved local links and language toggles, equivalent source-path coverage, preserved historical anchors, no machine-specific paths, no private evidence files, no raw logs or external design copy, clean whitespace and no self-referential commit hash. No source file, test or package was moved, added or changed in this item.

## 10. P5.2 implementation and verification record

**Snapshot:** P5.2 starts at `3ace9824e0764994e4539e1280182c1811836cca`; its five implementation commits are `56adf06` (Item 1), `0359767` (Item 2), `d96ac97` (Item 3), `9c2a83d` (Item 4) and `12d4312` (Item 5). P5.2 changed 82 tracked files to 92 (10 additions, 8 modifications, 0 deletions, 0 renames); no legacy path was moved, renamed or deleted, no runtime dependency was removed or silently altered, and the P5.0 inventory snapshot and all 76 rows of section 3 remain unchanged. The historical measurements in sections 4, 6 and 7 also remain historical snapshots.

### Actual new paths, roles and active callers — 10 tracked additions

| Path | Role implemented in P5.2 | Active caller(s) |
|---|---|---|
| `wameed/__init__.py` | Lightweight package initializer, docstring only (5 lines). | Imported implicitly by `wameed.training.*` imports from both trainers and tests. |
| `wameed/training/__init__.py` | Lightweight training package initializer, docstring only (4 lines). | Package parent for `wameed.training.context` and stage strategies. |
| `wameed/training/context.py` | `TrainingContext` attempt-local state with `__slots__`, explicit references, start/committed positions, publication expectations, optimizer-attempt flag, `initialize`, `note_optimizer_attempt`, `publication_kwargs`, `record_commit` and `should_publish` (133 lines). | `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, `tests/integration/test_resume_parity.py`, `trainer/test_p4_recovery.py`. |
| `wameed/training/strategies/__init__.py` | Package docstring only (1 line). | Package parent for strategy imports. |
| `wameed/training/strategies/base.py` | `TrainingStrategy` contract plus shared `prepare_datasets` and `build_run_metadata` (73 lines). | Subclassed by both concrete strategies; imported directly by `tests/integration/test_sft_base.py` and indirectly through both trainers. |
| `wameed/training/strategies/pretrain.py` | Stateless `PretrainingStrategy` (36 lines): combined resume/warm-start refusal, managed-resume `init_from='none'`, `init_model` service delegation. | `trainer/train_pretrain.py` constructs `STRATEGY = PretrainingStrategy()` and calls its five methods; `tests/integration/test_sft_base.py`. |
| `wameed/training/strategies/full_sft.py` | Stateless `FullSFTStrategy` (138 lines): base/data startup guards, output alias guard, base selection/legacy evidence/frozen cross-check, model loading/tokenizer identity, SFT metadata fields. | `trainer/train_full_sft.py` constructs `STRATEGY = FullSFTStrategy()` and calls its methods; `tests/integration/test_sft_base.py`. |
| `tests/fixtures/synthetic_runs.py` | Test-only bounded worker rendezvous fixture for pause/recovery synchronization (284 lines); production trainers never import it. | `trainer/test_p4_resume.py` and its test-only worker rendezvous. |
| `tests/integration/test_resume_parity.py` | 7 context/loop compatibility cases: explicit context state, independent in-process invocations, failed-save retry, commit advancement, scaler skip, old `train_epoch` signature and terminal resume (475 lines). | Directly run as a suite; imports both trainers and `TrainingContext`. |
| `tests/integration/test_sft_base.py` | 17 strategy contract and entrypoint refusal cases (12 contract unit cases plus 5 real entrypoint/wiring cases; 660 lines). | Directly run as a suite; imports concrete strategies and launches both trainer entrypoints in isolated subprocesses. |

### Modified tracked paths — 8

| Path | P5.2 change | Compatibility retained |
|---|---|---|
| `trainer/session_manager.py` | Item 2 closes the request/reservation publication deadline gap: optional deadline on `atomic_replace`, `_PublicationDeadline`, `_atomic_write_json_before_deadline`, deadline rechecks before replace attempts, reconciliation after expiry, and ack completion once a request published. | Standard-library-only compatibility module; existing request/ack schemas, lock files, exit 13/14 payloads and stop priority remain. |
| `trainer/train_pretrain.py` | Items 4–5 wire `TrainingContext`, `STRATEGY`/`_STAGE` and a `SimpleNamespace` of services; startup, model loading, dataset/validation preparation and run metadata delegate to `PretrainingStrategy`. | CLI flags/defaults, exit codes, Windows import order, module globals, old `train_epoch` signature and `train_epoch` batch loop remain. |
| `trainer/train_full_sft.py` | Items 4–5 wire `TrainingContext`, `STRATEGY`/`_STAGE` and services; base/data guards, output alias guard, base selection/legacy/frozen logic, model loading/tokenizer identity, dataset/validation preparation and metadata delegate to `FullSFTStrategy`. | CLI/import order/hooks remain; `check_base_weight` and `check_training_data` stay in the trainer for the isolated corpus test; SFT `train_epoch` loop remains. |
| `trainer/test_p4_control.py` | Item 2 adds 3 deadline-bounded publication/reconciliation cases (23 → 26). | All earlier cases and patch points remain. |
| `trainer/test_p4_sessions.py` | Item 2 adds 1 pause/resume expiry-after-temp-preparation case (26 → 27). | All earlier concurrency/deadline cases remain. |
| `trainer/test_p4_resume.py` | Item 1 makes pause/recovery holds deterministic at scoped run/attempt/epoch/batch points and adds 1 late-pause safe-boundary case (7 → 8). | All earlier resume cases, child cleanup and CLI checks remain. |
| `trainer/test_p4_recovery.py` | Item 4 constructs `TrainingContext` in `SaveScheduleTests` and passes `ctx=ctx` to `train_epoch`. | All 8 cases and runpy trainer hooks remain. |
| `tests/architecture/test_imports.py` | Item 3 hardens the scanner (11 → 16 cases): empty-scan refusal, nested legacy/alias imports, third-party imports in standard-library-only components and package initializers, runtime checkpoints/loading isolation, and dynamic imports reported as limitations. | Existing boundary/cycle checks remain; the current tree scan is clean. |

### Mapping notes and deferred targets

- The new `tests/integration/test_resume_parity.py` (7 context/loop compatibility cases) now occupies the planned target path listed for `trainer/test_p4_resume.py` (still 8 cases in place). Future relocation of `trainer/test_p4_resume.py` must merge or retain all old cases and preserve its subprocess CLI runner and Windows process cleanup, and must not overwrite the new P5.2 file.
- The new `tests/integration/test_sft_base.py` (17 strategy/entrypoint cases) now occupies one of the two planned target paths listed for `trainer/test_p1_protections.py` (still 52 collected cases in place). Future relocation must merge or retain all old cases, preserve runpy/subprocess trainer hooks and sandbox environment variables, and keep `tests/regression/test_resume_integrity.py` as the other target; it must not overwrite the new P5.2 file.
- P5.2 created the planned targets `wameed/training/context.py`, `wameed/training/strategies/pretrain.py` and `wameed/training/strategies/full_sft.py`, and also added the package initializers and `wameed/training/strategies/base.py`. Planned targets `wameed/training/engine.py`, `wameed/training/optimization.py`, `wameed/training/schedules.py`, `wameed/config/training.py`, the other `wameed/*` component modules, `tests/**` relocation, data/assets moves and script/evaluation/serving/export extraction remain deferred to separately approved stages.
- Exactly 10 tracked files were added and 8 modified; no row in the 76-row map was deleted or retargeted. The approved tree index remains 292 entries (including directories, examples and conditional paths) and is not a Git file quota.

### Responsibilities moved, retained compatibility and Transformers distinction

- Moved or implemented in P5.2: shared attempt-local `TrainingContext` state and publication expectations; `TrainingStrategy` contract plus shared dataset/validation preparation and metadata; `PretrainingStrategy` startup/model delegation and combined resume/warm-start refusal; `FullSFTStrategy` base/data/output-alias guards, verified base selection, legacy evidence, frozen cross-check, model load/tokenizer identity and SFT metadata. `trainer/session_manager.py` gained a deadline-bounded publication path (optional deadline on `atomic_replace`, `_PublicationDeadline`, `_atomic_write_json_before_deadline`, reconciliation after expiry, ack completion after successful publication).
- Retained outside or at boundaries: both legacy trainer entrypoints and CLIs remain active with unchanged flags, defaults, exit codes, Windows import order, module globals and test patch points; the old `train_epoch` signature and duplicated loop bodies remain; `check_base_weight`/`check_training_data` remain local to `trainer/train_full_sft.py`; `trainer/session_manager.py` remains the standard-library-only compatibility module; `trainer/trainer_utils.py`, `trainer/validation.py`, `model/`, `dataset/` and `scripts/` were not moved or changed. Storage/checkpoint/session distribution, auxiliary trainers, model/tokenizer/data split, evaluation/serving/export extraction, test relocation, the P5.10 documentation split and retention/cleanup are deferred.
- **Legacy Transformers imports versus target dependency rules:** the architecture section 2 `model` row is the target rule for the planned `wameed/model/*` package (no project imports; standard library and torch only). The current legacy `model/model_wameed.py` still imports `transformers` (`ACT2FN`, `PreTrainedModel`, `GenerationMixin`, `PretrainedConfig`, `MoeCausalLMOutputWithPast`) and `torch`; `model/model_lora.py` uses `torch`; `requirements.txt` keeps `transformers==4.57.6`, `datasets==3.6.0` and the torch runtime dependency. P5.2 neither moved the model nor removed or silently altered any runtime dependency; before future extraction to `wameed/model/*`, either the target rule or a separately approved dependency/packaging decision must cover the model's actual imports. The scanner's standard-library-only checks cover `wameed` package initializers, `config`, `storage` and `runtime.sessions`, not legacy `model/`.
- Dependency and isolation facts: `wameed/training/context.py` imports nothing; strategy modules import only standard-library `os` and `wameed.training.strategies.base`; package initializers are docstrings only; `wameed/` imports no `trainer`, `model`, `dataset`, `scripts` or `runtime.sessions`.

### Recomputed UTF-8 splitlines() metrics, remaining duplication and P5.3 handoff

Tracked `.py` blobs were decoded as UTF-8 and counted with `str.splitlines()` at each commit; full per-file tables are in architecture section 6.

| Revision | Python files | Non-test | Test | Non-test files over 400 lines | Test files over 500 lines |
|---|---|---|---|---|---|
| `d4cb6dc` (P5.1 start) | 51 | 41 | 10 | 13 | 8 |
| `3ace9824` (P5.2 start) | 53 | 41 | 12 | 13 | 9 |
| `12d4312` (P5.2 implementation end) | 63 | 48 | 15 | 13 | 10 |

Thresholds remain responsibility-review prompts; no file was split to satisfy a line quota. Remaining duplication: `train_epoch` is still 145 lines in each trainer (`trainer/train_pretrain.py` L47–L191 and `trainer/train_full_sft.py` L47–L191) with textually identical 8,338-character bodies at `12d4312` (135 lines / 7,787 characters at `d4cb6dc`); `sha256_file`, Windows atomic/fsync helpers and lock logic remain duplicated. P5.3 handoff (not started): implement `TrainingEngine` (`wameed/training/engine.py`) owning the one shared batch loop and safe-boundary order; replace the duplicated loop bodies with compatibility calls while preserving legacy entrypoints, old signatures, globals, CLI behavior and test hooks; extend `TrainingContext` for remaining attempt collaborators without filesystem/process writes, global state or silent RNG/optimizer mutation; keep stage policy in the two strategies and preserve dataset order, causal shift/padding, assistant-only targets, validation opt-in/schedule, checkpoint keys/formats and resume parity; leave deferred areas to separately approved stages and reconcile planned test targets without overwriting the new P5.2 integration files.

### Test counts at P5.1 end and P5.2 end

| Suite | At `3ace9824` (P5.1 end) | At `12d4312` (P5.2 end) | P5.2 change |
|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | unchanged |
| `dataset/test_sft_corpus.py` | 11 | 11 | unchanged |
| `trainer/test_p3_runtime.py` | 32 | 32 | unchanged |
| `trainer/test_review_corrections.py` | 82 | 82 | unchanged |
| `trainer/test_p4_recovery.py` | 8 | 8 | unchanged |
| `trainer/test_p4_sessions.py` | 26 | 27 | +1 (Item 2) |
| `trainer/test_p4_progress.py` | 5 | 5 | unchanged |
| `trainer/test_p4_control.py` | 23 | 26 | +3 (Item 2) |
| `trainer/test_p4_resume.py` | 7 | 8 | +1 (Item 1) |
| `trainer/test_p4_validation.py` | 14 | 14 | unchanged |
| **Ten behavior suites total** | **260** | **265** | **+5** |
| `tests/architecture/test_imports.py` | 11 | 16 | +5 (Item 3) |
| `tests/architecture/test_compatibility.py` | 8 | 8 | unchanged |
| `tests/integration/test_resume_parity.py` | — | 7 | new suite (Item 4) |
| `tests/integration/test_sft_base.py` | — | 17 | new suite (Item 5) |
| **All 14 listed suites total** | **279** | **313** | **+34** |

The historical section 6 columns are unchanged and these P5.2 additions are not attributed retroactively to earlier commits.

### Documentation verification

All four documentation files — `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md` and `docs/migration.ar.md` — were checked together before this commit for matching section and table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved P5.0/P5.1 snapshots and the 76-row map; absence of machine-specific paths, private evidence files, raw logs or copies of the external design; clean whitespace; and no self-referential commit hash. No source file, test or package changed in this documentation item. The P5.2 final gate runs all 14 suites separately on the final HEAD after this documentation commit, repeats the resume suite three consecutive times counting the full-suite run as the first, and repeats the new concurrency/deadline cases three times; results remain in operator evidence, not Git.

## 11. P5.3 implementation record and verification

**Snapshot:** P5.3 starts at `0c1bbe8e3bbfb64985cedbc383de659f007ac79f` (after separately approved E1 work; 114 tracked files at this starting point). Its three implementation commits are `b838b7aae2dc674dd2df3ed58ff45dbd13cdb3fd` (Item 1), `abe14118697ea6f3b65418f2f70eeda6a4fa88d6` (Item 2) and `479196ac2988572060b91fe95ecbbf83cd2f7fc0` (Item 3); Item 4 is this documentation change. P5.3 changes tracked files from 114 to 116: 2 additions, 8 modifications (4 implementation/test files plus these 4 documentation files), 0 deletions and 0 renames. No legacy path was moved, renamed or deleted; the E1 additions, the P5.0 76-row inventory, the P5.1 corrections and the P5.2 record in section 10 remain unchanged.

### Actual new paths and active callers — 2 tracked additions

| Path | Role implemented in P5.3 | Active caller(s) |
|---|---|---|
| `wameed/training/optimization.py` | Shared `set_learning_rate` (applies the LR to every optimizer parameter group) and `accumulate_and_step` (scaled backward; at the one safe boundary unscale, clip, scaler step/update, `zero_grad(set_to_none=True)`, scale-drop detection and one `note_optimizer_attempt`; non-boundary returns `(False, None)`; imports only `torch`; 38 lines). | `wameed/training/engine.py` calls both operations per batch; exercised through both legacy trainers and `tests/integration/test_resume_parity.py`. |
| `wameed/training/engine.py` | `TrainingEngine` explicit-dependency class and one shared batch loop: `run` (61 lines, L51–L111, one iterator loop), `_handle_save` (49 lines, L113–L161, two loop nodes), `_handle_validation` (14 lines, L163–L176), `_verify_boundary` (14 lines, L178–L191), `_dispatch_boundary` (9 lines, L193–L201); 201 lines; imports only standard-library `time` and `wameed.training.optimization`. | The `train_epoch` compatibility wrappers in `trainer/train_pretrain.py` and `trainer/train_full_sft.py`; `tests/integration/test_resume_parity.py` `EngineForwardingTests`. |

### Modified tracked paths — 8

| Path | P5.3 change | Compatibility retained |
|---|---|---|
| `trainer/train_pretrain.py` | Item 2 routes optimizer accumulation/step through `optimization.py`; Item 3 replaces the 145-line `train_epoch` body with a 42-line forwarding wrapper (L48–L89) constructing `TrainingEngine` from currently bound trainer dependencies and calling `run` once (470 → 368 lines). | CLI flags/defaults, exit codes, Windows import order, module globals/test patch points, old `train_epoch` signature, implicit `None` return, runpy/monkeypatch hooks, outer epoch loop, loader/sampler, RNG handling and final publication remain. |
| `trainer/train_full_sft.py` | Same extraction and 42-line forwarding wrapper (L48–L89; 554 → 452 lines); SFT guards and local `check_base_weight`/`check_training_data` remain. | Same preserved entrypoint/hook surface, including SFT base/data guards and metadata behavior. |
| `wameed/training/strategies/base.py` | Ownership docstring updated: entry points own the outer epoch loop and shared `TrainingEngine` owns the batch loop (73 lines, unchanged count). | Strategy contract and shared dataset/metadata behavior unchanged. |
| `tests/integration/test_resume_parity.py` | Item 1 adds 5 deterministic characterization/save-reuse cases (4 `CharacterizationTests` plus 1 `SaveReuseTests`; 7 → 12 cases, 475 → 1,447 lines); Item 3 adds 3 `EngineForwardingTests` (forwarding once with correct dependencies, actual verification rejection, thin wrappers with no batch loops; 12 → 15 cases, 1,647 lines). | All 7 earlier compatibility cases and direct script runners remain; tests work without temporary files or Git history. |
| `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md`, `docs/migration.ar.md` | Item 4 updates the status headers and appends the P5.3 implementation records (section 7 in architecture; section 11 here). | Historical sections, the 76-row map, E1 additions and P5.2 records preserved; documentation only, no code or test change. |

### Mapping notes and deferred targets

- `wameed/training/engine.py` and `wameed/training/optimization.py` now occupy planned targets previously deferred in section 10. Still deferred to separately approved stages: `wameed/training/schedules.py`, `wameed/training/sampling.py`, `wameed/training/validation.py`, `wameed/config/training.py`, the other `wameed/*` component modules, storage/checkpoint distribution from `trainer/trainer_utils.py`, session/control distribution and CLI split, model/tokenization/data split (including the Transformers dependency decision), evaluation/serving/export entrypoint extraction, test relocation under `tests/**`, the P5.10 root README/documentation split and retention/cleanup.
- `tests/integration/test_resume_parity.py` remains at the planned target path listed for `trainer/test_p4_resume.py` and now has 15 cases (7 → 15) and 1,647 lines. Future relocation of `trainer/test_p4_resume.py` must merge or retain all 8 old cases, its subprocess CLI runner and Windows process cleanup, and must not overwrite the P5.2/P5.3 file. `tests/integration/test_sft_base.py` remains unchanged at 17 cases and still occupies one planned target path for `trainer/test_p1_protections.py` (52 collected cases still in place); it must not be overwritten either.
- Exactly 2 tracked files were added and 8 modified; no row in the 76-row map was deleted or retargeted. The approved tree index remains 292 entries (including directories, examples and conditional paths) and is not a Git file quota.

### Responsibilities moved, retained compatibility and wrapper behavior

- Moved or implemented in P5.3: shared LR application and gradient-accumulation/optimizer-step operations in `optimization.py`; `TrainingEngine` in `engine.py` owning one real batch iterator, one safe-boundary decision per batch, accumulation/autocast/combined-loss/backward/clipping/scaler/optimizer mechanics, logging/metrics values, save-before-validation-before-control dispatch, and terminal handling. Both `train_epoch` wrappers are thin forwarding shims (42 lines, 1,684 characters, zero loop nodes each) that construct exactly one engine and call `run` once.
- Retained or boundary-owned: both legacy trainer entrypoints and CLIs remain active with unchanged flags, defaults, exit codes, Windows import order, module globals and test patch points. `TrainingContext` remains attempt-local; an omitted `ctx` creates and initializes a compatibility context, while an explicit initialized context retains session, validation data, paths, metadata, position and publication expectations across epochs. Wrappers resolve currently bound trainer dependencies at call time, preserving `get_lr`, `Logger`, `make_pair_payloads`, `commit_generation` and validation hook instrumentation. Prepared labels are forwarded unchanged; causal shift/padding, assistant-only SFT masking, base certification, warm-start refusal and stage metadata remain strategy/entrypoint/dataset policy. Save/validation/control services remain injected: managed saves preserve verified reuse without advancing the expected save, sandbox checks, `session_counters`, pair publication, post-commit expectation update, model-mode restoration and `fail_save`; unmanaged payload calls remain compatible with stubs that accept no `session_counters` keyword; validation is accessed lazily when enabled and due; `_verify_boundary` rejects mismatched committed generation, reference position or context position with `ResumeError` code 10; `_dispatch_boundary` keeps the original verification callback, skips `apply_save_requests` at the terminal boundary and propagates exceptions. No warm-start reapplication, premature certification or terminal rewrite was added, and no checkpoint key/format, hyperparameter, data order, model math, session/checkpoint internal, auxiliary trainer, CLI option/default/exit code or runtime dependency changed.
- Excluded and deferred: `trainer/trainer_utils.py`, `trainer/validation.py`, `trainer/session_manager.py` (including the separately excluded final-retry deadline fix), `model/`, `dataset/` and `scripts/` were not moved or changed. Storage/checkpoint/session distribution, auxiliary trainers, model/tokenizer/data split, evaluation/serving/export extraction, test relocation, the P5.10 documentation split and retention/cleanup remain deferred. SFT base authorization remains single-owner in `trainer/train_full_sft.py` and is supplied to the strategy as services.

### Recomputed UTF-8 splitlines() metrics, before/after loop and file sizes

Tracked `.py` blobs were decoded as UTF-8 and counted with `str.splitlines()` at each commit; full per-file tables for `479196a` are in architecture section 7.

| Revision | Python files | Non-test | Test | Non-test files over 400 lines | Test files over 500 lines |
|---|---|---|---|---|---|
| `d4cb6dc` (P5.1 start) | 51 | 41 | 10 | 13 | 8 |
| `3ace9824` (P5.2 start) | 53 | 41 | 12 | 13 | 9 |
| `12d4312` (P5.2 implementation end) | 63 | 48 | 15 | 13 | 10 |
| `0c1bbe8` (P5.3 start) | 85 | 60 | 25 | 21 | 15 |
| `479196a` (P5.3 implementation end) | 87 | 62 | 25 | 20 | 16 |

Between `12d4312` and `0c1bbe8`, separately approved E1 work added 22 tracked files (92 → 114; 22 Python files, 63 → 85; non-test 48 → 60, test 15 → 25; thresholds 13/10 → 21/15); those additions remain and are not attributed to P5.3. P5.3 adds 2 tracked production Python files (85 → 87; non-test 60 → 62, test 25 unchanged). The production threshold count drops 21 → 20 because `trainer/train_pretrain.py` falls below 400 (470 → 368) while `trainer/train_full_sft.py` stays above (554 → 452); `engine.py` (201) and `optimization.py` (38) are below 400. The test threshold count rises 15 → 16 because `tests/integration/test_resume_parity.py` crosses 500 (475 → 1,647); thresholds remain review prompts and no file was split to satisfy a line quota.

| Item | At `0c1bbe8` (before) | At `479196a` (after) |
|---|---|---|
| `trainer/train_pretrain.py` | 470 lines | 368 lines |
| `train_epoch` in `trainer/train_pretrain.py` | 145 lines, L47–L191; 8,338 chars; 4 AST loop nodes | 42 lines, L48–L89; 1,684 chars; 0 loop nodes |
| `trainer/train_full_sft.py` | 554 lines | 452 lines |
| `train_epoch` in `trainer/train_full_sft.py` | 145 lines, L47–L191; 8,338 chars; 4 AST loop nodes | 42 lines, L48–L89; 1,684 chars; 0 loop nodes |
| `wameed/training/engine.py` | absent | 201 lines; `run` 61 lines L51–L111 (1 loop), `_handle_save` 49 lines L113–L161 (2 loops), `_handle_validation` 14, `_verify_boundary` 14, `_dispatch_boundary` 9 |
| `wameed/training/optimization.py` | absent | 38 lines; `set_learning_rate` 5 lines L11–L15, `accumulate_and_step` 21 lines L18–L38 |
| `wameed/training/strategies/base.py` | 73 lines | 73 lines (docstring updated) |
| `wameed/training/context.py` | 133 lines | 133 lines |
| `wameed/training/strategies/pretrain.py` / `full_sft.py` | 36 / 138 lines | 36 / 138 lines |
| `tests/integration/test_resume_parity.py` | 475 lines, 7 cases | 1,647 lines, 15 cases (1,447 lines, 12 cases after Item 1) |
| `tests/integration/test_sft_base.py` | 660 lines | 660 lines |
| `tests/architecture/test_imports.py` | 1,643 lines | 1,643 lines |
| `tests/architecture/test_compatibility.py` | 390 lines | 390 lines |

Remaining duplication: the duplicated `train_epoch` batch loop is removed; both wrappers are textually identical forwarding shims and no batch loops remain (structurally checked). `sha256_file`, Windows atomic replace/fsync helpers and lock logic still have separate definitions in `trainer/trainer_utils.py` and `trainer/session_manager.py`; SFT base authorization remains single-owner in `trainer/train_full_sft.py` and supplied via services.

### Test counts at P5.2 end and P5.3 start/end

| Suite | At `12d4312` (P5.2 end) | At `0c1bbe8` (P5.3 start) | At `479196a` (P5.3 end) | P5.3 change |
|---|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | 52 | unchanged |
| `dataset/test_sft_corpus.py` | 11 | 11 | 11 | unchanged |
| `trainer/test_p3_runtime.py` | 32 | 32 | 32 | unchanged |
| `trainer/test_review_corrections.py` | 82 | 82 | 82 | unchanged |
| `trainer/test_p4_recovery.py` | 8 | 8 | 8 | unchanged |
| `trainer/test_p4_sessions.py` | 27 | 27 | 27 | unchanged |
| `trainer/test_p4_progress.py` | 5 | 5 | 5 | unchanged |
| `trainer/test_p4_control.py` | 26 | 26 | 26 | unchanged |
| `trainer/test_p4_resume.py` | 8 | 8 | 8 | unchanged |
| `trainer/test_p4_validation.py` | 14 | 14 | 14 | unchanged |
| **Ten behavior suites total** | **265** | **265** | **265** | **unchanged** |
| `tests/architecture/test_imports.py` | 16 | 16 | 16 | unchanged |
| `tests/architecture/test_compatibility.py` | 8 | 8 | 8 | unchanged |
| `tests/integration/test_resume_parity.py` | 7 | 7 | 15 | +8 (5 Item 1, 3 Item 3) |
| `tests/integration/test_sft_base.py` | 17 | 17 | 17 | unchanged |
| **All 14 listed suites total** | **313** | **313** | **321** | **+8** |

E1 added other tracked test files outside this historical 14-suite list; they were untouched by P5.3 and do not change these counts. The eight-file final gate (imports, compatibility, resume parity, SFT base, progress, recovery, resume and validation) covers 83 starting cases plus 8 added cases = 91 at `479196a`; the four targeted existing P1/review-correction cases run separately with `-m unittest -v` on their full dotted names. The historical section 6 and section 10 columns are unchanged and P5.3 additions are not attributed retroactively to earlier commits.

### Verification record, limits and documentation checks

Item 1 froze deterministic CPU traces for pretraining and full SFT outside Git (10 batches, accumulation 4, save/evaluation interval 3, distinct pretrain and assistant-masked SFT labels) covering sample order, per-batch LR/loss, optimizer attempts/updates, cleared gradients, save/validation positions, ordered session events and final FP32 model/optimizer/scaler/RNG state, with a comparator that detects perturbed scalars, tensors and ordering. Item 3 compared both stages against their frozen pre-refactor traces after extraction with zero differences across tensors (values, dtypes, shapes), optimizer/RNG state, positions, counts and event order; focused import, compatibility, parity and save-schedule checks passed. The final P5.3 gate runs the eight required suites separately once on the final committed candidate and the four targeted existing cases separately as specified, reuses deterministic P5.2 coverage for early pause (0,4), late pause (0,8), crash recovery and fresh-process parity, confirms saves at 4/8/10 for 10 batches with accumulation 4/interval 3, validation at those positions for a one-epoch plan, resume saves at 500/750/1000/1250 from batch 250 with interval 250/accumulation 1, and checks no warm-start reapplication, premature certification or terminal rewrite. Evidence is synthetic CPU only; GPU and multi-rank behavior were not exercised, and exact run results stay in operator evidence, not Git.

All four documentation files — `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md` and `docs/migration.ar.md` — were checked together before this commit for matching section and table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved P5.0/P5.1/P5.2 snapshots, the 76-row map and E1 additions; absence of machine-specific paths, private evidence files, raw logs or copies of the external design; clean whitespace; and no self-referential commit hash. No source file, test or package changed in this documentation item.

## 12. P5.4 test-organization record and verification

**Snapshot:** P5.3-R1 is completed at `006b8144c78a8db3f2da9484095d4b930f2401a2` (`fix(sessions): report deadline expiry after the final publication retry`), which added the two final-retry deadline regressions `test_pause_expiry_after_last_replace_retry` and `test_restart_expiry_after_last_replace_retry` and the session-manager fix; P5.4 starts from this commit. Its seven implementation commits are `c1fdbe00eb95a9507f05cc8502f1c78af6bb7ae3` (Item 1), `7f74fe6b6ddccb8899653cc9bcfb4ecf3b25c51d` (Item 2), `16718b7807a6fbb3325dc4502306de489fb840df` (Item 3), `9940fe0f5a1e5706cdeb6721530ff7ade6eaa811` (Item 4), `d33734d57a796385faf3c2943ca3fd14fb71e0b9` (Item 5), `da81a879df3972b6b52f8d79bbdb663b8f233aa8` (Item 6) and `b11a150fed967d08ff6de9da0f424b064b4d3380` (Item 7); Item 8 is this documentation change. P5.4 changes tracked files from 116 to 204: 88 added test/fixture modules and 12 modified original test/entrypoint files, plus these four documentation files. No production code, legacy runtime path, license, `.gitignore`, dataset, model, script, evaluation test or architecture test changed; the historical sections 1–11, the 76-row map and the E1 additions remain unchanged, and no row of the 76-row map was deleted or retargeted.

### Current test locations and commands

The 299 ordinary behavior cases from the 12 starting suites are collected once each in 24 public modules under `tests/`; the remaining modules under `tests/fixtures/` and private `_` mixins/helpers are not collected:

- `tests/unit` (6 modules, 71 cases): `test_progress.py` (5), `test_session_control.py` (28), `test_schedules.py` (2), `test_validation_loss.py` (10), `test_resume_state.py` (2), `test_runtime_resolution.py` (24).
- `tests/integration` (8 modules, 94 cases): `test_clients.py` (8), `test_managed_resume.py` (6), `test_managed_sessions.py` (27), `test_recovery.py` (6), `test_resume_parity.py` (15), `test_sft_base.py` (17), `test_sft_certification.py` (11), `test_validation.py` (4).
- `tests/regression` (10 modules, 134 cases): `test_destination_binding.py` (11), `test_generation_selection.py` (9), `test_ownership.py` (18), `test_prompt_parity.py` (8), `test_publication.py` (4), `test_resume_integrity.py` (51 = 30 `HelperUnit` + 11 `PretrainIntegration` + 10 `Item3ResumeStateTests`), `test_runtime_entrypoints.py` (8), `test_sft_corpus.py` (11), `test_tokenizer_identity.py` (10), `test_warm_start.py` (4).

All 12 original test paths remain runnable from the repository root with their original selection and exit behavior, including `dataset/test_sft_corpus.py`, the `trainer/test_p4_*.py` files, `trainer/test_p3_runtime.py`, `trainer/test_p1_protections.py`, `trainer/test_review_corrections.py`, `tests/integration/test_resume_parity.py` and `tests/integration/test_sft_base.py`, with `P4_ONLY`, `P1_ONLY`/`P1_FORCE_FAIL`/`P1_EVIDENCE` and `CORR_ONLY` still honored and legacy dotted selectors still resolving (including the two R1 methods, `PretrainIntegration.test_resume_plan_end_no_rewrite`, `PretrainIntegration.test_terminal_position_without_record_reports_incomplete`, `SftIntegration.test_official_completed_base_and_final` and `Item3ResumeStateTests.test_uninterrupted_matches_fresh_process_resume_with_randomness`). New focused entrypoints are the canonical modules, for example:

```
venv\Scripts\python.exe -B tests\unit\test_session_control.py
venv\Scripts\python.exe -B tests\integration\test_managed_sessions.py
venv\Scripts\python.exe -B tests\regression\test_ownership.py
venv\Scripts\python.exe -B -m unittest -v tests.regression.test_resume_integrity.Item3ResumeStateTests
```

Shared fixtures under `tests/fixtures/` derive the checkout root from `__file__`. Fixtures requiring repository-relative containment create unique task-owned roots (for example `.corr_tmp_<module>_`, `.p4_recovery_tmp_` and `.p3_tmp_`); other fixtures use unique system-temp prefixes (`p4_control_`, `p4_sessions_`, `p1sft_root_`, `p1pt_root_`, `p1_evidence_`). Module and class fixtures snapshot the real `out/` and `checkpoints/` listings, clean up only their own roots and preserve module/class lifecycle; `tests/fixtures/synthetic_runs.py` and its rendezvous protocol are unchanged. P1 child probes use unique evidence directories, and the deliberate child failure remains outside normal discovery.

### Verified counts, metrics and remaining large files

Baseline and canonical collection agree: 299 unique ordinary `ClassName.test_method` identifiers (sorted LF-terminated UTF-8 SHA-256 `b2f1f7233c21309449c346464a2775a15ebf76ff8997fcb1dc8a1c706761c715`), 299 collected canonical cases, 0 missing, 0 duplicates and 0 unmapped canonical cases. Original unfiltered compatibility runners passed with exit 0: Item 1 11 + 5 = 16; Item 2 28 + 27 = 55; Item 3 8 + 14 = 22; Item 4 8 + 15 = 23; Item 5 32; Item 6 52 + 17 = 69; Item 7 82; total 299. The Item 6 P1 runner was re-run once after Item 7 extended its `tests/regression/test_resume_integrity.py` dependency: 52 passed, exit 0. The architecture suites ran separately once on the final code tree: `tests/architecture/test_imports.py` 16 and `tests/architecture/test_compatibility.py` 8, both exit 0; total 299 + 24 = 323 distinct top-level passes, zero unexpected skips and zero errors. Evidence is synthetic CPU only; no real training, model evaluation or E1 activity occurred. Two development attempts of Item 11 hit host scheduling slowdown against the unchanged 25-second subprocess timeout; the test body and limit were preserved and the full original runner passed 82/82 once; exact logs remain in operator evidence, not Git.

| Revision | Python files | Non-test | Test | Non-test files over 400 lines | Test files over 500 lines |
|---|---|---|---|---|---|
| `479196a` (P5.3 end) | 87 | 62 | 25 | 20 | 16 |
| `006b814` (P5.4 start, after P5.3-R1) | 87 | 62 | 25 | 20 | 16 |
| `b11a150` (P5.4 implementation end) | 175 | 62 | 113 | 20 | 11 |

P5.4 changes no non-test Python file, so the 20 non-test files over 400 lines listed in architecture section 7 remain (`trainer/session_manager.py` is 2,216 lines after P5.3-R1's two-line fix). The 11 test files over 500 lines at `b11a150` are:

| File | Lines | Reason |
|---|---|---|
| `tests/architecture/test_imports.py` | 1,643 | Unchanged; architecture test outside P5.4 scope. |
| `tests/evaluation/test_e1_runtime.py` | 934 | Unchanged E1 evaluation suite; outside P5.4 scope. |
| `tests/evaluation/test_e1_scoring.py` | 820 | Unchanged E1 evaluation suite; outside P5.4 scope. |
| `tests/regression/_review_item5_mixin.py` | 732 | Private verbatim Item 5 review-correction bodies; one cohesive original item consumed by a thin public class. |
| `tests/evaluation/test_e1_workflow_integration.py` | 694 | Unchanged E1 evaluation suite; outside P5.4 scope. |
| `tests/regression/_review_item10_mixin.py` | 669 | Private verbatim Item 10 review-correction bodies; one cohesive original item consumed by a thin public class. |
| `tests/regression/_review_item9_mixin.py` | 662 | Private verbatim Item 9 review-correction bodies; one cohesive original item consumed by a thin public class. |
| `tests/regression/_review_item3_mixin.py` | 604 | Private verbatim Item 3 review-correction bodies; shares `test_resume_integrity.py` with P1 resume checks. |
| `tests/evaluation/test_e1_packets.py` | 592 | Unchanged E1 evaluation suite; outside P5.4 scope. |
| `tests/regression/_review_item8_mixin.py` | 539 | Private verbatim Item 8 review-correction bodies; one cohesive original item consumed by a thin public class. |
| `tests/evaluation/test_e1_metrics.py` | 510 | Unchanged E1 evaluation suite; outside P5.4 scope. |

All legacy source suites formerly over 500 lines now fall below that threshold; the five private review-correction mixins remain above 500 only because they retain the original case bodies verbatim by review item. The `session_manager.py` change belongs to P5.3-R1, not P5.4.

All four documentation files — `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md` and `docs/migration.ar.md` — were checked together before this commit for matching section and table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved P5.0/P5.1/P5.2/P5.3 snapshots, the 76-row map and E1 additions; absence of machine-specific paths, private evidence files, raw logs or copies of the external design; clean whitespace; and no self-referential commit hash. No source file, production module or test changed in this documentation item.

## 13. P5.5 storage and lock record and verification

**Snapshot:** P5.5 starts at `d5645b771e59f275c69a1bec24e055524adde4a9`; its five implementation commits are `94410a5a8db6f05ffea7f172f1dee0b042b9475a` (Item 1), `2d97f45b72e345a085f51eb96c86f325cc3eca2e` (Item 2), `191ea0c52923788eec94cd0f67257ecabd204993` (Item 3), `24c76f47b81c06210781950f508bf2a8d3330e2f` (Item 4) and `a1216d8645e514829b749ee74d51ced0de6f4c27` (Item 5); Item 6 is this documentation change. Sections 1–12, the 76-row baseline map and the E1 notes remain unchanged. P5.5 adds four production modules (`wameed/storage/__init__.py`, `locks.py`, `atomic.py`, `integrity.py`), adds focused tests in `tests/unit/test_storage.py` and `tests/integration/test_storage_locks.py`, modifies `trainer/session_manager.py` and `trainer/trainer_utils.py`, and updates these four documentation files. No legacy path, lock/checkpoint layout, schema, CLI contract, dependency, evaluation file, cleanup or retention policy moved or changed.

| Path | P5.5 change | Compatibility retained |
|---|---|---|
| `wameed/storage/__init__.py`, `locks.py`, `atomic.py`, `integrity.py` | Docstring-only initializer; OS guard/`RunLock`/checkpoint token primitives; shared flush/fsync, capped backoff and replace retry; one streaming `sha256_file`. | Standard-library-only, explicit paths, no import-time I/O; legacy symbols re-exported or aliased with old signatures and patch seams. |
| `trainer/session_manager.py` | `RunLock` imported from storage; `_ControlLock` unwinds failure paths; fsync/replace/backoff use shared mechanics; local `sha256_file` removed. | Session/control ownership, lock and schema layouts, exit 12/13/14, unique temp names, JSON bytes, cleanup, 50-attempt deadline policy and `read_json` fallback/retry preserved. |
| `trainer/trainer_utils.py` | Checkpoint locks and held-token aliases moved to storage; failure-path counter/retry borrowed from shared mechanics; local `sha256_file` removed. | Checkpoint lock error (`ResumeError` 10), configurable attempts, Windows-only winerror 5/32/33 retry, generation switch/completion verification, fixed temp/newline/cleanup rules and tokenizer/model identity policies preserved. |
| `tests/unit/test_storage.py`, `tests/integration/test_storage_locks.py` | Focused P5.5 unit and integration coverage for guards, timeout bounds, control-lock unwind, checkpoint token ownership, shared atomics/policies and shared integrity. | Existing tests, selectors, limits and runner behavior intact; new cases counted separately from the 59 existing budget cases. |

- **Failure behavior:** stale-lock verdicts are revalidated under the stable guard, removal failure cannot spin past the bounded monotonic budget and live owners are never evicted by age; failed `_ControlLock` entry no longer leaks thread/OS ownership or depth; shared atomic/integrity extraction keeps the previously observed success/failure and error-mapping behavior.
- **Platforms tested:** Windows Python 3.12 venv with synthetic fixtures and real processes/threads/locks; non-Windows lock/liveness branches were not exercised.
- **Remaining work:** legacy callers still use these shared primitives; full storage/checkpoint/session distribution, model/tokenizer/data split, retention/cleanup, config migration, P5.10 documentation split and P5.6 onward remain separate approvals.

**P5.5-R1 lock correction:** `wameed/storage/locks.py` writes the unchanged owner JSON record `{"pid": <positive int>, "token": "<nonempty string>"}` in `<target>.wlock` to completion before registering ownership in this process, and release requires matching local and on-disk PID/token; the new persistent auxiliary OS guard file `<target>.wlock.guard` is created on first use, never unlinked and released by the OS on process death. Nonempty ambiguous or invalid records and indeterminate liveness are preserved; only a valid record with reliable evidence of death is reclaimed, and Windows PID probing never uses `os.kill`. The historical P5.5 snapshot, commit list and verification evidence above are preserved.

All four documentation files were checked together before this commit for matching section/table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved P5.0–P5.4 snapshots, the 76-row map and E1 notes; clean whitespace; and no private paths, evidence files or raw logs.
