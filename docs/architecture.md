[العربية](architecture.ar.md)

# Wameed architecture contract — P5.1 baseline and P5.2 implementation record

**Status:** P5.1 documentation contract (23 December 2026), extended in P5.2 (24 December 2026) by the implementation record in section 6. This page defines the component boundaries, dependency directions, ownership and handoff rules, and reproducible measurements for the approved P5 tree. It pairs with the inventory in [migration.md](migration.md). P5.1 created documentation only and authorized no source move, package scaffolding, cleanup or retention change. P5.2 separately implements the bounded items in section 6 without moving legacy `trainer/`, `model/`, `dataset/` or `scripts/` paths, changing cleanup/retention or starting P5.3. The approved unified tree remains the destination authority; internal module APIs and the extraction order remain proposals for per-change review.

## 1. Approved destination and phase boundaries

| Boundary | Contract |
|---|---|
| Unified tree | The approved P5 tree is the destination authority. Its index counts directories, examples and conditional paths (263 original + 29 added = 292 entries), not Git files; the starting HEAD `d4cb6dcc1908d1474b34919d57daff677d4e612c` has 78 tracked files including both migration guides. |
| P5.10 documentation split | P5.10 is approved to follow P5.9: shorten the root `README.md` landing page into a bilingual pair, add indexes and split topic guides under `docs/` with `.md` and `.ar.md` pairs. Those topic paths are reserved and are not created now. |
| P5.1 architecture pair | `docs/architecture.md` and `docs/architecture.ar.md` are added in P5.1 as the architecture contract, together with corrections to the migration pair; no source moves or package scaffolding are authorized. |
| Pending implementation detail | The approved tree fixes destinations and import direction. Extraction order, module-level function names and internal API shapes are proposals only and require per-change review; the tree does not authorize speculative placeholder classes. |
| P6 validation data | `data/validation/` and its README pair are reserved for P6. No validation data is fabricated, moved or used now; `data/evaluation/eval_understanding.jsonl` stays held out from training and tuning. |
| Historical tokenizer evidence | `dataset/wameed_tokenizer.json` and `model/tokenizer.json` share one blob digest (`c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3`) at baseline. That shared blob does not prove which tokenizer a historical session used; verify historical identity before merging or removing either path. |
| Retention and cleanup | Retention policy and cleanup remain separate, later approvals. Protected generations are determined by policy; an archive or backup and historical session paths must be reviewed before any move or removal; no deletion, cleanup or retention change is authorized here. |
| Historical Windows resume cause | The root cause of the historical Windows resume incident was not conclusively established from available evidence. Passing transient sharing-retry, lock-ownership, cross-process resume and cleanup tests does not prove the original cause; it remains an open risk during movement. |
| Local-only artifacts | `runs/`, `out/`, `checkpoints/` and `venv/` are covered by the tracked ignore rules, and `.local/` is intended to be private. At starting HEAD `d4cb6dcc1908d1474b34919d57daff677d4e612c`, `.local/` is absent from the tracked ignore rules: `git check-ignore --no-index -v .local` exits 1 with no output, and the directory itself is absent. P5.1 neither creates `.local/` nor changes `.gitignore`; until a separate policy decision it must stay untracked manually. Exact local counts and sizes stay in the operator handoff, not public Git. |

## 2. Component dependency directions

Rules for every module inside `wameed/`:

- An arrow means "may import". Dependencies point from higher components to allowed lower components; dependency cycles are forbidden.
- `wameed/` never imports `scripts/*`, `eval_llm.py`, legacy top-level `trainer/`, `model/` or `dataset/` wrappers, `.github/` or `tests/`.
- Importing `wameed.runtime.sessions.*` must succeed with only the Python standard library plus `wameed.config.paths` and `wameed.storage` primitives (`atomic`, `locks`, `integrity`): no torch, transformers, datasets, model, tokenization, data, training, evaluation, serving, export, loading or checkpoint modules. `wameed/__init__.py` and any package `__init__.py` added later must stay lightweight for the same reason.
- The model stays independent: `wameed/model/*` imports no other project component, and in particular no training control, runtime, storage, configuration, server or CLI code.
- Package modules are independent of the current working directory: entrypoints resolve CLI defaults and legacy relative paths, then pass explicit absolute paths and values into package functions.
- Callers supply services explicitly: entrypoints parse the CLI and read `configs/` through `config`; they construct model, tokenizer and dataset objects, build `TrainingContext`, and pass a strategy, checkpoint reader/writer services, an optional session observer, validation evaluator and metrics sink into the engine and strategies. Package code does not read global CLI state, module-level mutable `args`/`session` globals or current-directory-relative defaults; the only environment handoff is the documented managed-worker protocol that provides run and attempt identity, which is validated against `run.json` and `writer.json`.
- Static imports are the rule. Dynamic imports (`importlib`, `__import__`) are not a boundary bypass; architecture tests report remaining dynamic project imports as limitations rather than silently accepting them.

| Component | Responsibility | Allowed project imports | Forbidden reverse imports and protections |
|---|---|---|---|
| `model` | Network configuration, layers, transformer blocks, causal LM head/loss, generation attention cache and LoRA composition. | None (standard library and torch only). | Must never import training, runtime, tokenization, data, config, storage, evaluation, serving, export, entrypoints or compatibility wrappers; protects model independence from training control, storage and servers. |
| `tokenization` | Tokenizer training, tokenizer identity, shared prompt/chat formatting and special/stop-token rules. | `config`, `storage` (at most integrity/atomic primitives). | Never training, runtime, data, model, evaluation, serving, export or entrypoints; lower leaves `config` and `storage` never import tokenization back. |
| `storage` | Atomic writes/replace retries/fsync, lock primitives, digests/integrity, inventory, previewed cleanup plans and archive/restore on explicit roots. | None (standard library only). | Never imports higher components, runtime sessions/control, training, model, data, config, evaluation, serving, export or entrypoints; takes explicit paths and roots. |
| `config` (configuration) | Reads `configs/` TOML values, validates training/runtime options, builds effective values and resolves new and legacy paths. | None (standard library/TOML and path handling only). | Never imports training, runtime, model, tokenization, data, storage, evaluation, serving, export or entrypoints; carries no session state and does not start work. |
| `data` | Dataset adapters (pretrain, SFT, preferences, agent), source connectors, corpus/split builders, quality/overlap audits and legacy builders. | `config`, `storage`, `tokenization`. | Never model, training, runtime, evaluation, serving, export or entrypoints; held-out split builders return data/rules instead of importing evaluation code. |
| `runtime` | Sessions/control/worker/progress/metrics, checkpoint schema/ownership/writer/commit/reader/validation/optimizer/random_state/resume/completion/retention/legacy, and model/config resolution/loading. | `config`, `storage`, `model`, `tokenization`. | Never training, data, evaluation, serving, export or entrypoints. Internal split: `runtime.sessions` may import only standard library, `config.paths` and `storage.atomic`/`locks`/`integrity` (lightweight import); `runtime.checkpoints` and `runtime.loading` may also use `model`/`tokenization` as listed; neither subpackage imports the other. |
| `training` | Shared batch loop/context/optimization/schedules/sampling/validation/distributed, pretraining and full-SFT strategies, and independent advanced trainers. | `config`, `storage` (atomic/integrity primitives), `model`, `tokenization`, `data`, `runtime.checkpoints`, `runtime.loading`. | Never evaluation, serving, export, entrypoints or wrappers, and never `runtime.sessions` directly; the engine receives a session observer by injection from the entrypoint. Advanced trainers stay independent until their workflow compatibility is proven. |
| `evaluation` | Inference runner, understanding evaluation and tool-call evaluation. | `config`, `model`, `tokenization`, `data`, `runtime.loading`. | Never training, runtime.sessions, runtime.checkpoints, serving, export or entrypoints; evaluation never owns training state or checkpoint publication. |
| `serving` | OpenAI-compatible API/streaming, chat client and local web demo. | `config`, `model`, `tokenization`, `runtime.loading`. | Never training, data, evaluation, export, runtime.sessions, runtime.checkpoints or entrypoints; servers do not import training control or storage management. |
| `export` | Conversion/export to Transformers-style weights, config and tokenizer. | `config`, `storage`, `model`, `tokenization`, `runtime.loading`. | Never training, data, evaluation, serving, runtime.sessions, runtime.checkpoints or entrypoints; export reads verified inputs and writes only to the caller-supplied destination. |
| Entrypoints | Thin `scripts/*.py`, `eval_llm.py`, and temporary compatibility wrappers in `trainer/`, `model/` and `dataset/`. | Public components of `wameed`; thin scripts call package APIs only and compatibility wrappers only forward or re-export while old callers and tests migrate. | Package code never imports entrypoints, scripts or wrappers; target entrypoints contain no implementation logic, no experimental framework and no third control protocol. |

## 3. Ownership and handoff rules

| Owner | Owns | Receives / handoff | Must not own |
|---|---|---|---|
| `TrainingEngine` | One shared batch loop for pretraining and full SFT: accumulation window, forward/backward invocation through the model, clipping, scaler/optimizer step, logging/metrics values, safe-boundary dispatch of save, validation and control actions. | A strategy, `TrainingContext`, checkpoint reader/writer services, an optional session observer, an optional validation evaluator and a metrics sink, all passed explicitly by the entrypoint; it returns control when the plan completes, pauses, stops or fails. | CLI parsing, config file reading, dataset/loss policy, checkpoint file layout or publication mechanics, process spawning or session state files. |
| `TrainingContext` | Attempt-local state and explicit dependencies: model/tokenizer/optimizer/scaler references, device/dtype/plan counters `(epoch, step, global step, processed counts, update attempts)`, work-produced flag, expected previous generation id/owner/new-session permission, resume position/counters and the verified resume selection; it exposes snapshots to hand to checkpoint services. | Explicit constructor values from the entrypoint/strategy and verified resume evidence; it returns snapshots and commit expectations. | Filesystem writes, process control, session/control files, global module state or silent RNG/optimizer mutation. |
| `PretrainingStrategy` | Pretraining task setup and constraints: pretraining dataset preparation, LM input/label shift and padding policy, stage identity and vocabulary/tokenizer plan constraints. | Effective training plan, tokenizer and model services from the entrypoint; it supplies prepared datasets/batches and task constraints to the engine. | Shared batch loop, optimizer/accumulation mechanics, checkpoint commit mechanics, CLI parsing or session control. |
| `FullSFTStrategy` | Full-SFT task setup and constraints: SFT dataset with assistant-only target masking, base-weight certification (reusing checkpoint completion verification), tokenizer/base gates, stage identity and resume parity constraints. | Effective plan, tokenizer/model services and checkpoint completion/reader services; it supplies masked SFT batches and base-validation verdicts to the engine. | A second copy of the batch loop, warm-start reapplication on managed resume, checkpoint publication, CLI parsing or session control. |
| `TrainingSession` | One managed run's coordination and session state: run/attempt identity and state transitions (`state.py`), registry metadata reading/writing (`registry.py`), writer lock ownership, control request polling/ack settlement, restart reservation/settlement and admission deadline handling (`control.py`), spawning and readiness/writer verification (`worker.py`), progress/status rendering (`progress.py`) and attempt-bound metrics (`metrics.py`). | Run metadata/plan and attempt identity from the worker/CLI; boundary events and verified save `(epoch, step, gid)` evidence from the engine/checkpoint writer. It returns control outcomes (pause/stop/terminal acknowledgements) to the engine observer. | Model/torch/checkpoint payload internals, choosing or reading checkpoint generations, publishing files, validation math or CLI parsing; never holds the control lock while waiting for a worker. |
| `CheckpointReader` | Read-only selection and validation: resolves committed references to one generation, verifies weight and resume artifacts (bytes, sizes, digests, binding, schema, owner session, metadata and counters), and returns an immutable `VerifiedSelection` instance plus loaded payloads. | Explicit weight/resume paths, expected stage/session/metadata, expected counters and payload bytes supplied by the caller; returns verified selection/payload or a typed refusal. | Any file write, pointer/alias rewrite, deletion, session state write or applying model/optimizer/RNG state to live objects. |
| `CheckpointWriter` | Preparation and publication of one committed generation pair: serializes weight and resume payloads, writes temporary files with fsync, validates pair consistency, commits the generation id, binding and generation reference/aliases atomically, and reports the new generation id and position evidence. | Objects and metadata from the context/strategy, commit expectations (previous generation id/owner/new-session permission) and retention policy supplied by the caller; returns new generation evidence or raises without partial commit. | Deciding plan completion, acknowledging save requests directly, writing session/status/control files or invoking cleanup outside a separately approved plan. |

### One safe batch boundary

A batch boundary is safe only when the accumulation window is closed (`step % accumulation_steps == 0` or the final `step == iters`, including a partial final group), the optimizer update was applied or definitively skipped for overflow, gradients are cleared and the model is back in training mode; counters are exactly `(epoch, step)` for the completed batch. All state-changing actions — save, validation, pause, stop and completion — are dispatched only at such a boundary and never mid-accumulation. The engine keeps the existing tested order at the boundary: report batch metrics/progress; perform a periodic or requested save when due (reusing a verified save at the same position, otherwise committing a new generation and marking it verified); run validation when the shared schedule says due; then settle control actions (pause/stop/terminal) and save acknowledgements. A save is acknowledged only after its generation commits and verifies; a stop or pause is confirmed only after the boundary state verifies; pause never drops a pending stop request.

### Restart evidence

A restart is accepted only from a committed generation pair selected by `CheckpointReader`, never from the existence of a file, a lock or a stopped state. The reader resolves the committed reference to one generation, verifies both artifacts against pinned bytes/sizes/digests/bindings and returns an immutable `VerifiedSelection` class instance; strict resume loading then validates expected metadata, counters, optimizer/scaler state and RNG-state structure before any mutation. Applied restart state is the persisted epoch/step and processed/update-attempt counters consistent with the resumed plan, verified model/optimizer/scaler state, and RNG state restored at the first remaining batch of the resumed epoch after skipping completed batches. Managed resume never reapplies the initial warm start and full resume is never combined with warm start. Loading a resume state does not certify stage completion: a final weight is eligible for the next stage only when the completion record verifies the terminal plan position, stage, session identity and pinned artifact digests. If the plan is already complete, the caller verifies publication and finishes without an update or rewrite. Managed-session startup evidence is settled at the real lifecycle event: pre-launch failure persists a definitive error before any child exists; an uncertain outcome after a child may have started stays unresolved; readiness, fast verified completion or pre-ready failure is recorded once and later stops, failures or attempts cannot rewrite that historical outcome while current run state remains separate.

### Checkpoint publication

Only `CheckpointWriter` publishes checkpoint or output generations. At a safe boundary it prepares the weight/resume pair from the current model, optimizer, scaler and context metadata, writes temporary files with fsync, validates pair consistency and commits exactly one generation id atomically through the generation binding/reference switch; the previous committed generation stays usable until the new reference commits. Only after success does it return the new generation id and position evidence; the engine then marks the save verified on the session observer and resolves save requests. A failed publication leaves the previous committed state intact, reports through the session save-failure path and never produces a success acknowledgement. Canonical aliases and generation references are updated only by the writer/commit path; readers never rewrite them. Retention is not part of publication: `runtime/checkpoints/retention.py` determines protected generations and candidates from policy supplied from `configs/retention.toml`, and any actual removal or archiving requires separate approval; `storage/cleanup.py` previews and isolates only an approved plan after ownership checks, and no cleanup is authorized in P5.1. The final completion record is published separately by the completion path only after the plan completes and final outputs verify.

### Validation scheduling

Validation is opt-in: without an explicit validation dataset it is unavailable and is never invented. The shared epoch-local rule is pure calculation: `initial_validation_due(completed_step, eval_interval)` reconstructs the next due point after resume, and `validation_due(...)` returns due at accumulation-safe boundaries (including each epoch's final partial group), coalescing interval multiples reached by that boundary; the final plan boundary always evaluates once, and `eval_interval == 0` means final only. Saves never shift validation and validation never shifts saves. At a due safe boundary the evaluator runs deterministically in eval mode with no gradients over the validation dataset, restores the prior model mode and RNG state even on error, and independent-validation data is checked for held-out/overlap rejection before training starts. Validation results reach status/metrics through the session observer only when present. RNG capture/restore and live model-mode changes are evaluation effects, kept outside the pure schedule calculation.

### Pure calculations and effects

- **Pure calculations:** schedule helpers (`get_lr`, `expected_update_attempts`, `next_epoch_save_step`, `initial_validation_due`, `validation_due`, `is_safe_boundary`), progress counters/rendering, prompt and assistant-target construction over already-supplied tokens, normalization/overlap predicates, in-memory record/reference predicates and sampling/skip index arithmetic.
- **Filesystem operations (not pure):** path resolution/existence checks, hashing file bytes, tokenizer JSON file fingerprints, JSON reads/writes, atomic temp write/replace/fsync and archive/cleanup I/O; these belong in `storage`/service modules that receive explicit paths.
- **Process control (not pure):** spawning, signals, lock acquisition/probing, PID liveness checks and readiness waits; these belong to `runtime.sessions`/worker or tooling entrypoints.
- **RNG mutation and optimizer restoration (not pure):** capturing/restoring torch RNG state and loading optimizer/scaler/model state mutate global or object state; keep them as explicit effect operations called by the attempt setup/resume path, not inside pure helpers. Validating the structure of captured RNG/optimizer data is a read-only check over explicit data.

### Migration from `ManagedSession`

At starting HEAD, `ManagedSession` spans 887 lines (`trainer/session_manager.py` L1025–L1911) inside a 2,061-line module that also contains storage/lock helpers, request/ack/restart-reservation functions, spawning, progress and metrics. The target composition is one owner per state:

- `TrainingSession` (`wameed/runtime/sessions/session.py`) coordinates session lifecycle and composes `state.py` (states and allowed transitions), `registry.py` (run creation/loading/listing), `control.py` (commands, acknowledgements, restart reservation and single settlement, admission deadline, stop priority), `worker.py` (spawn, readiness and writer ownership checks), `progress.py` (counters/rendering) and `metrics.py` (attempt-bound metrics).
- `config/paths.py` owns path/run-ID/request-ID rules; `storage/atomic.py`, `locks.py` and `integrity.py` own atomic writes/replace retries/fsync, lock primitives and digests; `runtime/checkpoints/*` owns generations, verification, completion and retention policy.
- `TrainingSession` is the single owner of session state (`run.json` registry metadata, `status.json`, `writer.json`, writer lock, control request/ack files under the control lock and attempt identity) and the single writer of session lifecycle transitions; the engine, context and checkpoint services never write status or control files, and the session never reads checkpoint payload bytes.
- `trainer/session_manager.py` stays as a standard-library-only compatibility module forwarding the existing symbols (`ManagedSession`, `RunLock`, `_ControlLock`, `create_request`, `reserve_restart_request`, `settle_restart_request`, `write_ack`, `read_ack`, `submit_command`, `spawn_trainer`, `attempt_start_outcome`, `write_status`, `read_json`, `atomic_write_json`, `sha256_file` and the rest) so test patches such as `write_ack`, `spawn_trainer`, `RunLock.acquire`, clock/control-lock hooks and existing schemas and exit 13/14 contracts keep working until callers and tests migrate.
- Preserved session contracts: single-writer exclusion, bounded settled acknowledgement history (`CONTROL_HISTORY_RETAIN = 128`), once-only durable restart settlement at the actual lifecycle event, admission deadline recheck immediately before the first irreversible publication, release of the control lock while waiting for a worker, thin CLI entrypoint behavior and all existing state/schema/lock files.

## 4. Reproducible starting-tree measurements

Method at starting HEAD `d4cb6dcc1908d1474b34919d57daff677d4e612c`: list tracked paths with `git ls-tree -r --name-only d4cb6dcc1908d1474b34919d57daff677d4e612c`; for each `.py` path, read the blob (`git show <rev>:<path>`), decode as UTF-8 and count `str.splitlines()`, which includes an unterminated final line. The tree has **51 Python files** (41 non-test, 10 test), **13 non-test files over 400 lines** and **8 test files over 500 lines**.

### Non-test files over 400 lines — 13

| File | Lines |
|---|---|
| `trainer/trainer_utils.py` | 2,718 |
| `trainer/session_manager.py` | 2,061 |
| `dataset/build_sft_corpus.py` | 1,219 |
| `scripts/training_session.py` | 966 |
| `trainer/runtime_resolution.py` | 726 |
| `dataset/build_arabic_corpus.py` | 718 |
| `trainer/train_full_sft.py` | 601 |
| `trainer/train_agent.py` | 485 |
| `trainer/train_pretrain.py` | 459 |
| `trainer/train_ppo.py` | 444 |
| `dataset/fetch_wikipedia_ar.py` | 431 |
| `scripts/web_demo.py` | 426 |
| `dataset/arabic_extra.py` | 412 |

### Test files over 500 lines — 8

| File | Lines |
|---|---|
| `trainer/test_review_corrections.py` | 5,320 |
| `trainer/test_p4_sessions.py` | 1,664 |
| `trainer/test_p4_validation.py` | 1,411 |
| `trainer/test_p4_resume.py` | 1,178 |
| `trainer/test_p1_protections.py` | 873 |
| `trainer/test_p4_control.py` | 775 |
| `trainer/test_p4_recovery.py` | 532 |
| `trainer/test_p3_runtime.py` | 510 |

**Thresholds are review prompts:** crossing 400 lines in a non-test file or 500 in a test file is a prompt to review responsibility coherence before any split; there is no forced line limit, no mandatory splitting and no file split in P5.1.

### Duplication and reconciliation

`train_epoch` is 135 lines in `trainer/train_pretrain.py` (L46–L180) and 135 lines in `trainer/train_full_sft.py` (L44–L178); the two function bodies are textually identical at `d4cb6dc` (7,787 characters each, similarity 1.0). This duplicate loop is the main evidence for extracting the shared engine.

Reconciliation with the earlier P5.0 note: 12 tracked Python files at `d4cb6dc` have no terminating newline (`dataset/__init__.py`, `eval_llm.py`, `model/__init__.py`, `model/model_wameed.py`, `trainer/train_distillation.py`, `trainer/train_dpo.py`, `trainer/train_full_sft.py`, `trainer/train_grpo.py`, `trainer/train_lora.py`, `trainer/train_ppo.py`, `trainer/train_pretrain.py`, `trainer/trainer_utils.py`). The previous 2,717 / 600 / 458 figures for `trainer/trainer_utils.py`, `trainer/train_full_sft.py` and `trainer/train_pretrain.py` came from newline counting; `str.splitlines()` includes the unterminated last line, giving 2,718 / 601 / 459. All other earlier measurements match, and section 4 of [migration.md](migration.md) records the corrected rule.

### Largest responsibilities

- `trainer/trainer_utils.py` (2,718 lines) mixes shared training utilities, checkpoint schema/ownership/pair/commit/completion, verified loading, tokenizer identity, locks and atomic helpers. Largest units: `load_resume_strict` 218 lines (L1126–L1343), `commit_generation` 160 (L1940–L2099), the `VerifiedSelection` class 113 (L552–L664), `validate_committed_loaded` 107 (L2229–L2335), `_validate_param_trace` 90 (L953–L1042), `publish_final_output` 85 (L2485–L2569) and `make_pair_payloads` 79 (L1855–L1933).
- `trainer/session_manager.py` (2,061 lines) mixes session lifecycle, control, locks, spawning, progress and metrics; `ManagedSession` alone is 887 lines (L1025–L1911).
- `scripts/training_session.py` (966 lines) holds managed-session CLI orchestration and result retrieval; `trainer/runtime_resolution.py` (726 lines) holds model/config resolution, verified loading, prompts and special tokens.
- `trainer/train_full_sft.py` (601 lines) and `trainer/train_pretrain.py` (459 lines) hold the duplicated loop plus setup, CLI and resume/validation hooks; `dataset/build_sft_corpus.py` (1,219 lines) and `dataset/build_arabic_corpus.py` (718 lines; legacy synthetic builder outside default training) hold large data-builder responsibilities; `dataset/arabic_extra.py` (412 lines) is legacy reference data.
- `trainer/train_agent.py` (485), `trainer/train_ppo.py` (444), `dataset/fetch_wikipedia_ar.py` (431) and `scripts/web_demo.py` (426) exceed the review prompt in independent workflows; each is reviewed separately and none is merged by this contract. Large test modules are listed in section 4 of [migration.md](migration.md).

### Proposed extraction order and compatibility tests

This order is a proposal for per-change review, not an approved step schedule; each step keeps old entrypoints/shims and preserves behavior.

| Step | Proposed move | Compatibility tests and anchors |
|---|---|---|
| 1 | Storage primitives and pure-helper separation (`storage/atomic.py`, `locks.py`, `integrity.py`, pure validation/schedule helpers) with old re-exports; keep lock files and Windows retry semantics unchanged. | `trainer/test_review_corrections.py` ownership/commit/selection items, `trainer/test_p1_protections.py` (52), `trainer/test_p4_recovery.py` (8), `trainer/test_p4_control.py` (23), `trainer/test_p4_validation.py` (14, including Windows atomic replace retry). |
| 2 | Shared engine/context/strategies (`training/engine.py`, `context.py`, `optimization.py`, `schedules.py`, `sampling.py`, `validation.py`, `strategies/pretrain.py`, `strategies/full_sft.py`); unify the identical loop and keep both trainer CLIs forwarding. | `trainer/test_p1_protections.py` (52), `trainer/test_review_corrections.py` (82), `trainer/test_p4_recovery.py` (8), `trainer/test_p4_resume.py` (7), `trainer/test_p4_validation.py` (14), plus checkpoint keys, resume parity and SFT base gates. |
| 3 | Checkpoint modules under `runtime/checkpoints/*` with `trainer_utils` re-exports and test patch points preserved. | `trainer/test_review_corrections.py` Items 1/2/3/8/9/10/11, `trainer/test_p1_protections.py`, `trainer/test_p3_runtime.py` (32 tokenizer identity), `trainer/test_p4_recovery.py`, `trainer/test_p4_resume.py`, `trainer/test_p4_validation.py`. |
| 4 | Session/control/worker/progress/metrics/registry/session and CLI split into `runtime/sessions/*` and `config`; compatibility `trainer/session_manager.py` stays. | `trainer/test_p4_control.py` (23), `trainer/test_p4_sessions.py` (26), `trainer/test_p4_progress.py` (5), `trainer/test_p4_resume.py` (7), `trainer/test_p3_runtime.py` and the architecture compatibility suite. |
| 5 | Model/tokenization/data split with `model/` and `dataset/` shims; do not merge tokenizer paths until historical identity is verified. | `trainer/test_review_corrections.py` tokenizer/prompt/checkpoint items, `trainer/test_p3_runtime.py` (32), `dataset/test_sft_corpus.py` (11), `trainer/test_p4_validation.py` data rejection/overlap. |
| 6 | Loading, evaluation, serving and export behind thin `scripts/` and `eval_llm.py` entrypoints. | `trainer/test_review_corrections.py` Item 5/Item 6/Item 9 entrypoint/conversion/API checks, `trainer/test_p3_runtime.py` (32 clients/consumers), architecture compatibility suite. |
| 7 | Relocate tests by behavior under `tests/`, extend architecture guards under `tests/architecture/`, then the approved P5.10 docs split after P5.9; retention/cleanup remains a separate approval. | All ten behavior suites plus `tests/architecture/test_imports.py` and `tests/architecture/test_compatibility.py`; P6 validation data remains reserved. |

## 5. Scope and verification of this contract

This contract authorizes documentation only: no source relocation, package scaffolding, shared engine implementation, broad refactor, cleanup, CI, README split or P5.2 work. It keeps `LICENSE` and `NOTICE.md`, all local artifacts, the single-writer exclusion, generation selection, checkpoint formats and the exit 13/14 distinction unchanged. The [migration.md](migration.md) pair remains the inventory and path-mapping authority; this pair is the architecture reference for moves that follow. The separately approved P5.2 implementation is recorded in section 6; it changed only the paths, tests and compatibility surfaces listed there and does not alter the P5.1 contract snapshot in sections 1–5.

Before commit, both architecture files are checked together with both migration files: matching section and table structure, identical paths, requirements, commands and anchors in both languages, working local links (including language toggles), accurate historical test counts and measurement reconciliation, and absence of personal paths, local evidence files, raw logs or copies of the external design. The checks are documentation checks only; they do not move or execute training code.

## 6. P5.2 implementation record

**Snapshot:** P5.2 starts at `3ace9824e0764994e4539e1280182c1811836cca` and its five implementation commits are `56adf06` (Item 1), `0359767` (Item 2), `d96ac97` (Item 3), `9c2a83d` (Item 4) and `12d4312` (Item 5). Sections 1–5 remain the historical P5.1 contract and the `d4cb6dc` measurement snapshot; this section records what P5.2 actually added, moved, retained and deferred. No legacy path was moved, renamed or deleted, and no runtime dependency was removed.

### Actual new paths and active callers — 10 tracked additions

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

### Responsibilities moved and retained

| Responsibility | P5.2 implementation | Retained outside or boundary |
|---|---|---|
| Startup and output guards | `check_startup` refuses invalid stage startup before destinations/data/loading; SFT `check_output_paths` refuses output aliasing the base weight before destination binding and directory creation; pretraining refuses combined full resume and warm start. | Entrypoints still resolve destination paths, check destination binding, create directories, enforce fresh/overwrite rules and own managed-session setup. |
| Base selection, loading and metadata | SFT `prepare_startup`/`load_model` own verified base selection, legacy opt-in/digest/absent-record rules, frozen `run.json` cross-checks, managed-resume fresh load with frozen weight digest, tokenizer identity refusal and SFT metadata fields; pretraining delegates `init_model_protected`; both share `build_run_metadata`. | `check_base_weight`, `check_training_data`, `inspect_completion_record`, `legacy_base_evidence`, `build_and_load_model` implementations stay in `trainer/train_full_sft.py` and `trainer/trainer_utils.py`; checkpoint/resume mechanics stay in trainers/services. |
| Dataset and validation preparation | Shared `prepare_datasets` builds the training dataset through the injected factory, checks/builds opt-in independent validation data, logs bilingual status and sets session validation status. | Dataset order/classes, causal LM shift/padding, assistant-only SFT masking, loaders/samplers, validation schedule/evaluator and `train_epoch` batch iteration remain in `trainer/`, `dataset/` and `trainer/validation.py`. |
| Attempt-local state | `TrainingContext` holds explicit attempt collaborators, positions, publication expectations and optimizer-attempt flag; `publication_kwargs` feeds `commit_generation`, `record_commit` advances expectations only after success, and `should_publish` reflects work attempted. | Model/tokenizer/optimizer/scaler references, plan/durable counters, session observer, filesystem/process effects, RNG/optimizer mutation and all loop mechanics remain in trainers/session; the context performs no direct I/O or global mutation. |
| Dependency injection | Both trainers construct a `SimpleNamespace` service object explicitly. `wameed/training/context.py` imports nothing; strategy modules import only standard-library `os` and `wameed.training.strategies.base`; package initializers are docstrings only. | `wameed/` does not import `trainer`, `model`, `dataset`, `scripts` or `runtime.sessions`; all legacy imports in trainers and tests remain as compatibility paths. |

### Compatibility paths and runtime dependencies retained

- Both legacy entrypoints remain the active CLIs with unchanged flags, defaults, exit codes, root `sys.path` append and Windows import order (`datasets` before torch); module globals (`session`, `val_ds`, `args`, `model`, `optimizer`, `scaler`) and test patch points remain available. `train_epoch` accepts the old call signature and creates/initializes a compatibility `TrainingContext` when `ctx` is omitted; callers may pass an initialized `ctx`. `check_base_weight`/`check_training_data` remain local to `trainer/train_full_sft.py` for the isolated source test. `trainer/session_manager.py` remains the compatibility module. `trainer/trainer_utils.py`, `trainer/validation.py`, `model/`, `dataset/` and `scripts/` were not moved or changed in P5.2; no CLI flags, checkpoint keys/schema, ignore rules, cleanup or retention policy changed.
- **Legacy Transformers imports versus target dependency rules:** the section 2 `model` row is the target rule for the planned `wameed/model/*` package (no project imports, standard library and torch only). The current legacy `model/model_wameed.py` still imports `transformers` (`ACT2FN`, `PreTrainedModel`, `GenerationMixin`, `PretrainedConfig`, `MoeCausalLMOutputWithPast`) and `torch`; `model/model_lora.py` uses `torch`; `requirements.txt` keeps `transformers==4.57.6`, `datasets==3.6.0` and the torch runtime dependency. P5.2 neither moved the model nor removed or silently altered any runtime dependency. Before future extraction to `wameed/model/*`, either the target rule or a separately approved dependency/packaging decision must cover the model's actual imports; the scanner's standard-library-only checks apply to `wameed` package initializers, `config`, `storage` and `runtime.sessions`, not to legacy `model/`.

### Recomputed UTF-8 splitlines() metrics

Method: list tracked `.py` paths from the commit tree (`git ls-tree -r --name-only <rev>`), read each blob, decode UTF-8 and count `str.splitlines()` (including an unterminated final line). The P5.1 snapshot at `d4cb6dc` is preserved in section 4; P5.2 snapshots are:

| Revision | Python files | Non-test | Test | Non-test files over 400 lines | Test files over 500 lines |
|---|---|---|---|---|---|
| `d4cb6dc` (P5.1 start) | 51 | 41 | 10 | 13 | 8 |
| `3ace9824` (P5.2 start) | 53 | 41 | 12 | 13 | 9 |
| `12d4312` (P5.2 implementation end) | 63 | 48 | 15 | 13 | 10 |

`3ace9824` already has 53 Python files, 13 non-test files over 400 lines and 9 test files over 500 lines compared with 51/13/8 before P5.1 (the added P5.1 files were two architecture tests and no non-test files). P5.2 adds 10 tracked Python files (7 package files and 3 test/fixture files), so at `12d4312` there are 63 Python files (48 non-test, 15 test), 13 non-test files over 400 lines and 10 test files over 500 lines.

#### Non-test files over 400 lines at `12d4312` — 13

| File | Lines |
|---|---|
| `trainer/trainer_utils.py` | 2,718 |
| `trainer/session_manager.py` | 2,214 |
| `dataset/build_sft_corpus.py` | 1,219 |
| `scripts/training_session.py` | 982 |
| `trainer/runtime_resolution.py` | 726 |
| `dataset/build_arabic_corpus.py` | 718 |
| `trainer/train_full_sft.py` | 554 |
| `trainer/train_agent.py` | 485 |
| `trainer/train_pretrain.py` | 470 |
| `trainer/train_ppo.py` | 444 |
| `dataset/fetch_wikipedia_ar.py` | 431 |
| `scripts/web_demo.py` | 426 |
| `dataset/arabic_extra.py` | 412 |

#### Test files over 500 lines at `12d4312` — 10

| File | Lines |
|---|---|
| `trainer/test_review_corrections.py` | 5,320 |
| `trainer/test_p4_sessions.py` | 2,304 |
| `tests/architecture/test_imports.py` | 1,643 |
| `trainer/test_p4_control.py` | 1,449 |
| `trainer/test_p4_validation.py` | 1,411 |
| `trainer/test_p4_resume.py` | 1,349 |
| `trainer/test_p1_protections.py` | 873 |
| `tests/integration/test_sft_base.py` | 660 |
| `trainer/test_p4_recovery.py` | 544 |
| `trainer/test_p3_runtime.py` | 510 |

**Thresholds remain review prompts:** the count of non-test files over 400 lines is unchanged at 13 while individual files moved (`trainer/session_manager.py` 2,061 → 2,214; `scripts/training_session.py` 966 → 982; `trainer/train_full_sft.py` 601 → 554; `trainer/train_pretrain.py` 459 → 470); `context.py` (133) and the strategies stay below 400. Test files over 500 lines rose from 8 to 10: `tests/architecture/test_imports.py` (1,643) and `tests/integration/test_sft_base.py` (660) join the list, while `trainer/test_p4_sessions.py` (1,664 → 2,304), `trainer/test_p4_control.py` (775 → 1,449), `trainer/test_p4_resume.py` (1,178 → 1,349) and `trainer/test_p4_recovery.py` (532 → 544) grew with new coverage. Each threshold triggers responsibility review; P5.2 does not split files to satisfy a line quota.

### Remaining duplication and P5.3 handoff

`train_epoch` remains the principal duplicated loop: at `12d4312` it is 145 lines in each trainer (`trainer/train_pretrain.py` L47–L191 and `trainer/train_full_sft.py` L47–L191) with textually identical 8,338-character bodies. The growth from 135 lines at `d4cb6dc` reflects explicit `TrainingContext` threading, not extraction. Other section 4 duplication remains because storage, checkpoint and session distribution is not part of P5.2: `sha256_file`, Windows atomic/fsync helpers and lock logic still have separate definitions. SFT base guards remain in one trainer file and are supplied to the strategy as services, avoiding a second authorization copy.

P5.3 handoff (not started in P5.2):

- Implement `TrainingEngine` (approved path `wameed/training/engine.py`) owning the one shared batch loop for pretraining and full SFT per section 3: accumulation window, forward/backward through the model with stage-prepared batches, clipping, scaler/optimizer step, logging/metrics values, and the safe-boundary order (metrics/progress, save, validation, control/ack settlement); return control on completion, pause, stop or failure.
- Replace the duplicated `train_epoch` bodies in both trainers with compatibility calls into the engine while keeping both legacy entrypoints, old signatures, module globals/test patch points, CLI defaults/exit codes/import order and existing test hooks working. Error, session and checkpoint publication mechanics remain injected services; the engine must not import `runtime.sessions`, `trainer/`, `model/`, `dataset/` or `scripts/`.
- Extend `TrainingContext` or its explicit handoff as needed for remaining attempt collaborators (model/tokenizer/optimizer/scaler references and plan counters) without adding filesystem writes, process control, session/control files, global state or silent RNG/optimizer mutation.
- Keep stage policy in `PretrainingStrategy` and `FullSFTStrategy`; move remaining stage-specific batch/target rules that belong to strategy/engine boundaries (pretraining causal LM shift/padding and SFT assistant-only masking behavior) only through interfaces that preserve dataset order, causal shift/padding, assistant-only targets, validation opt-in/schedule, checkpoint keys/formats, save/validation schedules and resume parity.
- Leave auxiliary trainers, `trainer/trainer_utils.py` storage/checkpoint distribution, session/control distribution, model/tokenizer/data split (including the Transformers dependency decision), evaluation/serving/export entrypoint extraction, test relocation, the P5.10 documentation split and retention/cleanup for their separately approved stages. Reconcile the planned test target paths without overwriting the new P5.2 integration files, as recorded in the [migration.md](migration.md) P5.2 record.
