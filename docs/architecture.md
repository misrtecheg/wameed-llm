[العربية](architecture.ar.md)

# Wameed architecture contract — P5.1 baseline and P5.2–P5.7.2 implementation records

**Status:** P5.1 documentation contract (23 December 2026), extended in P5.2 (24 December 2026) by the implementation record in section 6, in P5.3 (24 December 2026) by the implementation record in section 7, and in P5.4 (24 December 2026) by the current test-organization record in section 8, in P5.5 (25 December 2026) by the storage and lock record in section 9, in P5.6.1 (25 December 2026) by the managed-session record in section 10, and in P5.6.2 and P5.6.3 (25 December 2026) by the checkpoint and model-selection/loading record in section 11, and in P5.7.1 and P5.7.2 (25 December 2026) by the model and tokenizer/prompt record in section 12. This page defines the component boundaries, dependency directions, ownership and handoff rules, and reproducible measurements for the approved P5 tree. It pairs with the inventory in [migration.md](migration.md). P5.1 created documentation only and authorized no source move, package scaffolding, cleanup or retention change. P5.2 separately implements the bounded items in section 6 without moving legacy `trainer/`, `model/`, `dataset/` or `scripts/` paths, changing cleanup/retention or starting P5.3. P5.3 separately implements the bounded shared training engine items in section 7 without moving legacy paths, changing cleanup/retention or starting P5.4. P5.4 separately organizes the existing behavior tests under `tests/` in section 8 without changing production code, training behavior or evaluation, or starting P5.5. P5.5 separately implements the bounded storage primitives and lock fixes in section 9 without starting P5.6. P5.6.1 separately fixes the start/resume launch race and moves active managed-session behavior into the approved seven modules under `wameed/runtime/sessions/` in section 10 without moving legacy paths, changing dependencies or starting P5.6.2. P5.6.2 and P5.6.3 separately implement the bounded checkpoint and model-selection/loading extractions recorded in section 11 without moving legacy paths, changing dependencies, changing persistence/retention policy or starting P5.7.1. P5.7.1 and P5.7.2 separately implement the bounded model and tokenizer/prompt extractions recorded in section 12 without moving or deleting legacy paths, changing training behavior, retraining the tokenizer, performing a real model/weight/checkpoint export, changing dependencies or starting P5.7.3. The approved unified tree remains the destination authority; internal module APIs and the extraction order remain proposals for per-change review.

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

## 7. P5.3 implementation record

**Snapshot:** P5.3 starts at `0c1bbe8e3bbfb64985cedbc383de659f007ac79f` (after separately approved E1 work; 114 tracked files and 85 Python files at this starting point). Its three implementation commits are `b838b7aae2dc674dd2df3ed58ff45dbd13cdb3fd` (Item 1), `abe14118697ea6f3b65418f2f70eeda6a4fa88d6` (Item 2) and `479196ac2988572060b91fe95ecbbf83cd2f7fc0` (Item 3); Item 4 is this documentation change. Sections 1–6 remain the historical P5.1 contract and P5.2 implementation record, including the original 76-row map and E1 additions. P5.3 added 2 tracked files, modified 8 tracked files (4 implementation/test files and these 4 documentation files), and moved, renamed or deleted none.

### Actual new paths and active callers — 2 tracked additions

| Path | Role implemented in P5.3 | Active caller(s) |
|---|---|---|
| `wameed/training/optimization.py` | Shared `set_learning_rate` (applies the LR to every optimizer parameter group) and `accumulate_and_step` (scaled backward; at the one safe boundary unscale, clip, scaler step/update, `zero_grad(set_to_none=True)`, scale-drop detection and one `note_optimizer_attempt`; a non-boundary batch returns `(False, None)`; imports only `torch`; 38 lines). | `wameed/training/engine.py` calls both operations per batch; exercised through both legacy trainers and `tests/integration/test_resume_parity.py`. |
| `wameed/training/engine.py` | `TrainingEngine` with explicit dependencies and the one shared batch loop: `run` (61 lines, L51–L111, one iterator loop), `_handle_save` (49 lines, L113–L161, two loop nodes), `_handle_validation` (14 lines, L163–L176), `_verify_boundary` (14 lines, L178–L191) and `_dispatch_boundary` (9 lines, L193–L201); 201 lines; imports only standard-library `time` and `wameed.training.optimization`. | The `train_epoch` compatibility wrappers in `trainer/train_pretrain.py` and `trainer/train_full_sft.py`; `tests/integration/test_resume_parity.py` `EngineForwardingTests`. |

### Modified tracked paths — 8

| Path | P5.3 change | Compatibility retained |
|---|---|---|
| `trainer/train_pretrain.py` | Item 2 routes optimizer accumulation/step through `optimization.py`; Item 3 replaces the 145-line `train_epoch` body with a 42-line forwarding wrapper (L48–L89) that constructs `TrainingEngine` from the currently bound trainer dependencies and calls `run` once (470 → 368 lines). | CLI flags/defaults, exit codes, Windows import order, module globals/test patch points, old `train_epoch` signature, implicit `None` return, runpy/monkeypatch hooks, outer epoch loop, loader/sampler, RNG handling and final publication remain in the entrypoint. |
| `trainer/train_full_sft.py` | Same extraction and 42-line forwarding wrapper (L48–L89; 554 → 452 lines). SFT guard functions and local `check_base_weight`/`check_training_data` remain in place. | Same preserved entrypoint/hook surface as pretraining, including SFT base/data guards and metadata behavior. |
| `wameed/training/strategies/base.py` | Ownership docstring updated to state that entry points own the outer epoch loop and shared `TrainingEngine` owns the batch loop (73 lines, unchanged count). | Strategy contract and shared dataset/metadata behavior unchanged. |
| `tests/integration/test_resume_parity.py` | Item 1 adds 5 deterministic characterization/save-reuse cases (4 `CharacterizationTests` plus 1 `SaveReuseTests`; 7 → 12 cases, 475 → 1,447 lines); Item 3 adds 3 `EngineForwardingTests` (forwarding once with correct dependencies, actual verification rejection, thin wrappers with no batch loops; 12 → 15 cases, 1,647 lines). | All 7 earlier compatibility cases and direct script runners remain; tests work without temporary files or Git history. |
| `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md`, `docs/migration.ar.md` | Item 4 updates the status headers and appends the P5.3 implementation records (section 7 here; section 11 in migration). | Historical sections, the 76-row map, E1 additions and P5.2 records preserved; documentation only, no code or test change. |

### Ownership, active callers and wrapper compatibility

- Active loop path: both legacy trainer entrypoints call their `train_epoch` wrapper once per epoch; each wrapper builds exactly one `TrainingEngine` and calls `run` once. The engine receives the strategy, attempt-local `TrainingContext`, effective plan, model/optimizer/scaler/autocast, optional session observer, validation dataset, effective paths/metadata and existing services explicitly. It owns one real batch iterator, performs no module namespace lookup inside the engine and imports nothing from `trainer/`, top-level `model/`, `dataset/`, `scripts/`, `runtime.sessions`, evaluation, serving or export.
- Loop order and owners: the engine polls before computation (starting at `start_step + 1`), computes LR at `epoch * iters + step` for every group, runs forward/combined loss divided by the configured `accumulation_steps` under autocast, dispatches one safe-boundary decision to optimization and later dispatch, logs with existing cadence/fields/ETA and calls `on_batch` once per managed batch, then handles saves before validation and control dispatch. Prepared labels are forwarded unchanged: causal shift/padding and SFT assistant-only masking remain stage/dataset policy, and warm-start/certification logic remains in the strategies and entrypoints. Save mechanics remain in the injected checkpoint/session services: managed saves keep verified reuse without advancing the expected save, sandbox checks, `session_counters`, pair publication with publication kwargs, post-commit expectation update, model-mode restoration and `fail_save`; the unmanaged main-process branch keeps its call shape without a `session_counters` keyword. Validation is accessed lazily only when enabled and due, using the existing schedule and evaluator. `_verify_boundary` rejects a mismatched committed generation, reference position or context position with `ResumeError` code 10; `_dispatch_boundary` passes the original verification callback to `act_on_boundary`, skips `apply_save_requests` at the terminal boundary and lets exceptions propagate.
- Wrapper compatibility: the exact signature `def train_epoch(epoch, loader, iters, weight_path, resume_path, run_meta, start_step=0, wandb=None, ctx=None)` and its implicit `None` return are preserved. When `ctx` is omitted, the wrapper creates and initializes a compatibility `TrainingContext` from the currently bound module session/validation/paths/metadata at `(epoch, start_step)`; an explicit initialized context retains its session, validation data, paths, metadata, position and publication expectations across epochs. Both wrappers resolve currently bound trainer globals at call time, preserving module monkeypatches and runpy instrumentation (`get_lr`, `Logger`, `make_pair_payloads`, `commit_generation`, validation hooks and related names). Fixtures may omit `batch_size` when validation is disabled and may omit the tokenizer entirely; inactive collaborators are not accessed eagerly. Entry points retain CLI parsing, managed-session setup, destination checks, model/optimizer construction, outer epoch loop, loader/sampler creation, RNG restoration after iterator creation, distributed wrapping, final publication and exception handling. No CLI option/default/exit code, checkpoint key/format, training hyperparameter, data order, model math, session/checkpoint internal or auxiliary trainer changed.

### Remaining duplication and deferred paths

The duplicated `train_epoch` batch loop is removed; both wrappers are textually identical forwarding shims (42 lines, 1,684 characters, zero loop nodes each) and structural tests enforce the thin form. Remaining duplication from section 4 stays because storage, checkpoint and session distribution is not part of P5.3: `sha256_file`, Windows atomic replace/fsync helpers and lock logic still have separate definitions in `trainer/trainer_utils.py` and `trainer/session_manager.py`. SFT base authorization remains single-owner in `trainer/train_full_sft.py` and is supplied to the strategy as services.

Still deferred to separately approved stages: `wameed/training/schedules.py`, `wameed/training/sampling.py`, `wameed/training/validation.py`, `wameed/config/training.py`, the other `wameed/*` component modules, storage/checkpoint distribution from `trainer/trainer_utils.py`, session/control distribution and CLI split, model/tokenization/data split (including the Transformers dependency decision), evaluation/serving/export entrypoint extraction, test relocation under `tests/**`, the P5.10 root README/documentation split and retention/cleanup. The planned test target paths `tests/integration/test_resume_parity.py` and `tests/integration/test_sft_base.py` remain occupied by the P5.2/P5.3 files and must not be overwritten by future relocation. The final-retry deadline fix in `trainer/session_manager.py` is excluded from P5.3 and remains a separate change.

### Recomputed UTF-8 splitlines() metrics

Method: list tracked `.py` paths from the commit tree (`git ls-tree -r --name-only <rev>`), read each blob, decode UTF-8 and count `str.splitlines()` (including an unterminated final line). Rows through `12d4312` preserve the historical P5.1/P5.2 records; P5.3 snapshots are:

| Revision | Python files | Non-test | Test | Non-test files over 400 lines | Test files over 500 lines |
|---|---|---|---|---|---|
| `d4cb6dc` (P5.1 start) | 51 | 41 | 10 | 13 | 8 |
| `3ace9824` (P5.2 start) | 53 | 41 | 12 | 13 | 9 |
| `12d4312` (P5.2 implementation end) | 63 | 48 | 15 | 13 | 10 |
| `0c1bbe8` (P5.3 start) | 85 | 60 | 25 | 21 | 15 |
| `479196a` (P5.3 implementation end) | 87 | 62 | 25 | 20 | 16 |

Between `12d4312` and `0c1bbe8`, separately approved E1 work added 22 tracked files (92 → 114; 22 Python files, 63 → 85; non-test 48 → 60, test 15 → 25; thresholds 13/10 → 21/15); those E1 additions remain in place and are not attributed to P5.3. P5.3 itself adds 2 tracked production Python files (85 → 87; non-test 60 → 62, test 25 unchanged). Non-test files over 400 lines drop from 21 to 20 because `trainer/train_pretrain.py` falls below the threshold (470 → 368), while `trainer/train_full_sft.py` stays above it (554 → 452) and the new `engine.py` (201) and `optimization.py` (38) are below; test files over 500 lines rise from 15 to 16 because `tests/integration/test_resume_parity.py` crosses it (475 → 1,647).

#### Non-test files over 400 lines at `479196a` — 20

| File | Lines |
|---|---|
| `trainer/trainer_utils.py` | 2,718 |
| `trainer/session_manager.py` | 2,214 |
| `wameed/evaluation/e1_workflow.py` | 1,298 |
| `dataset/build_sft_corpus.py` | 1,219 |
| `scripts/training_session.py` | 982 |
| `wameed/evaluation/e1_scoring.py` | 808 |
| `wameed/evaluation/e1_runtime.py` | 753 |
| `trainer/runtime_resolution.py` | 726 |
| `dataset/build_arabic_corpus.py` | 718 |
| `wameed/evaluation/e1_metrics.py` | 661 |
| `wameed/evaluation/e1_selection.py` | 641 |
| `wameed/evaluation/e1_packets.py` | 616 |
| `scripts/eval_e1.py` | 564 |
| `trainer/train_agent.py` | 485 |
| `trainer/train_full_sft.py` | 452 |
| `trainer/train_ppo.py` | 444 |
| `wameed/evaluation/e1_inputs.py` | 441 |
| `dataset/fetch_wikipedia_ar.py` | 431 |
| `scripts/web_demo.py` | 426 |
| `dataset/arabic_extra.py` | 412 |

#### Test files over 500 lines at `479196a` — 16

| File | Lines |
|---|---|
| `trainer/test_review_corrections.py` | 5,320 |
| `trainer/test_p4_sessions.py` | 2,304 |
| `tests/integration/test_resume_parity.py` | 1,647 |
| `tests/architecture/test_imports.py` | 1,643 |
| `trainer/test_p4_control.py` | 1,449 |
| `trainer/test_p4_validation.py` | 1,411 |
| `trainer/test_p4_resume.py` | 1,349 |
| `tests/evaluation/test_e1_runtime.py` | 934 |
| `trainer/test_p1_protections.py` | 873 |
| `tests/evaluation/test_e1_scoring.py` | 820 |
| `tests/evaluation/test_e1_workflow_integration.py` | 694 |
| `tests/integration/test_sft_base.py` | 660 |
| `tests/evaluation/test_e1_packets.py` | 592 |
| `trainer/test_p4_recovery.py` | 544 |
| `tests/evaluation/test_e1_metrics.py` | 510 |
| `trainer/test_p3_runtime.py` | 510 |

**Thresholds remain review prompts:** no file was split to satisfy a line quota. The new engine and optimizer modules stay below the production threshold; `tests/integration/test_resume_parity.py` crossed the test threshold because it now holds characterization, save-reuse and engine-forwarding/verification cases, and is kept as one cohesive compatibility suite.

### Measured before/after loop and file sizes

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

### Test counts at P5.3 start and end

| Suite | At `0c1bbe8` (P5.3 start) | At `479196a` (P5.3 end) | P5.3 change |
|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | unchanged |
| `dataset/test_sft_corpus.py` | 11 | 11 | unchanged |
| `trainer/test_p3_runtime.py` | 32 | 32 | unchanged |
| `trainer/test_review_corrections.py` | 82 | 82 | unchanged |
| `trainer/test_p4_recovery.py` | 8 | 8 | unchanged |
| `trainer/test_p4_sessions.py` | 27 | 27 | unchanged |
| `trainer/test_p4_progress.py` | 5 | 5 | unchanged |
| `trainer/test_p4_control.py` | 26 | 26 | unchanged |
| `trainer/test_p4_resume.py` | 8 | 8 | unchanged |
| `trainer/test_p4_validation.py` | 14 | 14 | unchanged |
| **Ten behavior suites total** | **265** | **265** | **unchanged** |
| `tests/architecture/test_imports.py` | 16 | 16 | unchanged |
| `tests/architecture/test_compatibility.py` | 8 | 8 | unchanged |
| `tests/integration/test_resume_parity.py` | 7 | 15 | +8 (5 Item 1, 3 Item 3) |
| `tests/integration/test_sft_base.py` | 17 | 17 | unchanged |
| **All 14 listed suites total** | **313** | **321** | **+8** |

The eight-file final gate (imports, compatibility, resume parity, SFT base, progress, recovery, resume and validation) therefore covers 83 starting cases plus 8 added cases = 91 at `479196a`, with the four targeted existing P1/review-correction cases run separately. E1 test files are outside this historical 14-suite list and were untouched by P5.3.

### Verification record and limits

Item 1 froze deterministic CPU traces for pretraining and full SFT outside Git: 10 batches, accumulation 4, save/evaluation interval 3, distinct pretrain and assistant-masked SFT labels, capturing sample order, per-batch LR/loss, optimizer attempts and applied updates, cleared gradients, save and validation positions, ordered session events and final FP32 model/optimizer/scaler/RNG state, plus a comparator that detects perturbed scalars, tensors and ordering. Item 3 compared each stage against its frozen pre-refactor trace after extraction: both stages matched with zero differences across tensors (values, dtypes, shapes), optimizer and RNG state, positions, counts and event order. Focused import, compatibility, parity and save-schedule checks passed on the implementation commits. The final P5.3 gate runs the eight required suites separately once on the final committed candidate, runs the four targeted existing cases separately as specified, reuses the deterministic P5.2 tests for early pause (0,4), late pause (0,8), crash recovery and fresh-process parity, confirms saves at 4/8/10 for 10 batches with accumulation 4/interval 3, validation at those positions for a one-epoch plan, and resume saves at 500/750/1000/1250 from batch 250 with interval 250/accumulation 1, and checks no warm-start reapplication, premature certification or terminal rewrite. The evidence is synthetic CPU only; GPU and multi-rank behavior were not exercised. Exact run results stay in operator evidence, not Git.

## 8. P5.4 test-organization record

**Snapshot:** P5.3-R1 is completed at `006b8144c78a8db3f2da9484095d4b930f2401a2` (`fix(sessions): report deadline expiry after the final publication retry`), which added the two final-retry deadline regressions `test_pause_expiry_after_last_replace_retry` and `test_restart_expiry_after_last_replace_retry` and the session-manager fix; P5.4 starts from this commit. Its seven implementation commits are `c1fdbe00eb95a9507f05cc8502f1c78af6bb7ae3` (Item 1), `7f74fe6b6ddccb8899653cc9bcfb4ecf3b25c51d` (Item 2), `16718b7807a6fbb3325dc4502306de489fb840df` (Item 3), `9940fe0f5a1e5706cdeb6721530ff7ade6eaa811` (Item 4), `d33734d57a796385faf3c2943ca3fd14fb71e0b9` (Item 5), `da81a879df3972b6b52f8d79bbdb663b8f233aa8` (Item 6) and `b11a150fed967d08ff6de9da0f424b064b4d3380` (Item 7); Item 8 is this documentation change. P5.4 changes tracked files from 116 to 204: 88 added test/fixture modules and 12 modified original test/entrypoint files, plus these four documentation files. No production code, legacy runtime path, license, `.gitignore`, dataset, model, script, evaluation test or architecture test changed; sections 1–7 remain the historical P5.1–P5.3 records, including the 76-row map and E1 additions.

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

P5.4 changes no non-test Python file, so the 20 non-test files over 400 lines listed in section 7 remain (`trainer/session_manager.py` is 2,216 lines after P5.3-R1's two-line fix). The 11 test files over 500 lines at `b11a150` are:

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

## 9. P5.5 storage and lock record

**Snapshot:** P5.5 starts at `d5645b771e59f275c69a1bec24e055524adde4a9`. Its five implementation commits are `94410a5a8db6f05ffea7f172f1dee0b042b9475a` (serialize stale-lock recovery and bound retries), `2d97f45b72e345a085f51eb96c86f325cc3eca2e` (unwind failed control lock entry), `191ea0c52923788eec94cd0f67257ecabd204993` (share lock primitives), `24c76f47b81c06210781950f508bf2a8d3330e2f` (share atomic publication mechanics) and `a1216d8645e514829b749ee74d51ced0de6f4c27` (unify file integrity computation); Item 6 is this documentation change. It adds `wameed/storage/__init__.py` (docstring only), `locks.py`, `atomic.py`, `integrity.py` and the focused `tests/unit/test_storage.py` and `tests/integration/test_storage_locks.py`, and modifies only `trainer/session_manager.py` and `trainer/trainer_utils.py` in production. No legacy path, lock/checkpoint layout, schema, CLI contract, dependency, evaluation code, cleanup or retention changed; sections 1–8 remain historical records, including the 76-row map and E1 notes.

| Owner | Actual ownership in P5.5 |
|---|---|
| `wameed/storage/locks.py` | Stable OS byte-range guard file (never unlinked, auto-released on process death) with per-normalized-path thread lock; lifetime `RunLock`; checkpoint token ownership and shared held-token registry. |
| `wameed/storage/atomic.py` | Strict/best-effort flush/fsync, capped linear backoff bound by an optional monotonic deadline, and the shared replace retry loop. |
| `wameed/storage/integrity.py` | One streaming `sha256_file(path, chunk=1 << 20)`. |
| Legacy callers | `trainer/session_manager.py` keeps session/control ownership, request/ack admission policy (50 attempts, PermissionError/winerror 5/32, unique temp names, JSON bytes, cleanup), `read_json` fallback/retry and identity schemas. `trainer/trainer_utils.py` keeps checkpoint locking policy, generation switch/completion verification, tokenizer fingerprints/model verification, fixed temp names/newline rules/cleanup and checkpoint retry policy (configurable attempts, Windows-only winerror 5/32/33). |

**P5.5-R1 lock correction:** `wameed/storage/locks.py` writes the unchanged owner JSON record `{"pid": <positive int>, "token": "<nonempty string>"}` in `<target>.wlock` to completion before registering ownership in this process, and release requires matching local and on-disk PID/token; the new persistent auxiliary OS guard file `<target>.wlock.guard` is created on first use, never unlinked and released by the OS on process death. Nonempty ambiguous or invalid records and indeterminate liveness are preserved; only a valid record with reliable evidence of death is reclaimed, and Windows PID probing never uses `os.kill`.

- **Compatibility:** Legacy names (`RunLock`, `sha256_file`, lock and atomic helpers), return values, signatures, exception types and patch seams (`sm.time`, `sm.os.replace`, `sm._fsync_file`, `tu.time`, `os.replace`, `os.fsync`, `RunLock.acquire`) remain; one shared held-token registry serves both imports, a forked child cannot release its parent's token, `lock_probe` releases a successful probe, and legacy imports work from the root and `trainer/` without external `PYTHONPATH`. `wameed.storage` stays standard-library-only with explicit paths and no import-time I/O.
- **Failure behavior changes:** Stale checkpoint-lock reclamation and token-checked release now share the short guard, revalidate under exclusion and honor one bounded monotonic budget including guard waits and failed reclamation; a live owner is never evicted by age, `timeout=0` still attempts once and expired contention raises `ResumeError` code 10. `_ControlLock` unwinds exactly its acquired thread/OS lock and depth on any failed entry, preserving the original error. Shared atomic/integrity extraction preserves caller policies and error mapping (session deadline vs original exhaustion error, checkpoint original error, missing digest `FileNotFoundError`).
- **Platforms tested:** Windows with the repository Python 3.12 virtual environment and synthetic fixtures (real processes, threads and locks). Non-Windows `fcntl`/`os.kill` branches were not exercised in this run.
- **Remaining work:** Legacy `trainer/` modules still call the primitives directly; distribution into `wameed.runtime.sessions`, `runtime.checkpoints` and `training`, the session/CLI split, model/tokenizer/data split, retention/cleanup, config migration, P5.10 documentation split and P5.6 onward remain separate approvals. The original Windows resume incident root cause remains open.

## 10. P5.6.1 managed training session record

**Snapshot:** P5.6.1 starts at `b8005e181e2ed4c8a4389d7ab716848f644ad77a`. Its six implementation commits are `6dea53e60d92d50898d08cffeb46fffa2b3befc5` (serialize initial launch with concurrent resume), `8b4820fd28124ea9336e8b0cb02f1ffe48552c3e` (separate session state and run registry), `48aac46a5da8de69b057eea47d4c1c6384488337` (isolate progress and attempt metrics), `4f4e613a7459828b09a20408675b8c79970e9467` (isolate durable control and request settlement), `c75ff988483bb1c32334da7e364177513012b6ef` (compose the training session lifecycle) and `e1c6967872738ca3957b3479e0191d22e4f71b87` (move worker orchestration behind the CLI); Item 7 is this documentation change. It adds `wameed/config/__init__.py`, `wameed/config/paths.py`, `wameed/runtime/__init__.py`, `wameed/runtime/sessions/__init__.py`, the seven session modules (`state.py`, `registry.py`, `progress.py`, `metrics.py`, `control.py`, `session.py`, `worker.py`) and focused tests under `tests/`; it modifies only `trainer/session_manager.py`, `scripts/training_session.py` and these four documentation files. Sections 1–9 remain historical records, including the `d4cb6dc` measurements, the 76-row map and E1 notes. No trainer entrypoint, engine, strategy, model, tokenizer, dataset, storage primitive, checkpoint, runtime-resolution, evaluation or dependency path changed; no CLI feature, configuration redesign, cleanup, retention or P5.6.2 work was added.

### Launch race fix

At Base `scripts/training_session.py` published `run.json` and `status.json` before acquiring the run's `control/spawn.lock`. A resume starting in that publication window could acquire the launch lock first; start's later acquisition then failed while both paths could still reach the launch hook with different attempt IDs. The deterministic two-process regression was captured failing on that old path before production changed.

Item 1 reserves the new run directory exclusively, acquires the existing `control/spawn.lock` before any valid `run.json` is visible to resume, publishes metadata and initial status, and holds the lock through the launch/readiness decision; the internal directory and publication helpers are shared with `create_run`. Failed spawn-lock acquisition fails closed with the existing contention code 12: no launch, no false ready response, no foreign status mutation, no lock deletion and no release of another owner's lock; errors unwind only owned resources. Duplicate-run refusal, lock ordering, the separate lifetime writer lock, startup-timeout behavior and restart request semantics are preserved. `tests/integration/test_session_launch.py` (3 cases) uses two processes, a private runs root, tiny synthetic inputs, real `RunLock` objects and bounded pipe/event barriers without fixed sleeps; the controlled overlap records exactly one launch from start, zero from resume, the original attempt identity and clean lock release, a forced failed initial acquisition records zero launches, and duplicate start, normal start and failure cleanup are covered. This proves the launch decision overlap only; it does not claim two real writers or prior data loss.

### Current owners and callers

| Path | Ownership | Active callers |
|---|---|---|
| `wameed/config/paths.py` | Canonical repository, scripts and default-runs roots, ID regexes, `PathError`, `canonical_path`, run/request ID validation and run-path resolution; root, `scripts/`, absolute-path, environment and custom `--runs-root` behavior is unchanged. | `registry.py`, `control.py`, `session.py`, `worker.py`, legacy `trainer/session_manager.py` aliases and the CLI worker services. |
| `wameed/runtime/sessions/state.py` | Standard-library leaf with schemas, commands, active/terminal states, exit 13/14 constants, 128 settled-history and 64 non-stop-outstanding limits, session error types, UTC timestamp and attempt identity, path-error mapping and transition records; no I/O. | All sibling session modules and the legacy compatibility surface. |
| `wameed/runtime/sessions/registry.py` | Run layout, exclusive directory reservation, shared creation/publication helpers, create/load/list/status persistence, file/directory identity, row counting and frozen plan/input validation using existing storage primitives. | `session.py`, `control.py`, `worker.py`, legacy `session_manager.py` wrappers and CLI worker services. |
| `wameed/runtime/sessions/progress.py` | Global/epoch positions, active elapsed time, pause accounting, speed, ETA, status fields and bar/progress rendering; terminal presentation stays at the CLI boundary through compatible delegated renderers. | `session.py` and the legacy `ManagedSession` delegated renderers. |
| `wameed/runtime/sessions/metrics.py` | Attempt-bound metric row construction and append-only `metrics.jsonl` writing with validation, verified-save and completion events; validation rows are recorded only at actual evaluation events. | `session.py` and the legacy surface. |
| `wameed/runtime/sessions/control.py` | Reentrant control lock, admission, request/ack publication, retry bounds, pruning, duplicate-id observation, stop priority, restart reservation and one-time settlement, and result retrieval; never waits for the worker under the control lock. | `session.py`, `worker.py`, legacy `session_manager.py` wrappers and CLI worker services. |
| `wameed/runtime/sessions/session.py` | `SessionDependencies` and `TrainingSession`, the single coordinator and mutable-state owner of one attempt: constructor/`from_env`, signals, writer lock, update boundaries, pause/resume, save verification callbacks, stop acknowledgement after writer release, completion, failure and recovery. | Legacy `session_manager.py` (`ManagedSession` subclasses it with late-bound dependencies), `worker.py` and trainer entrypoints through the legacy surface. |
| `wameed/runtime/sessions/worker.py` | Spawn decisions, trainer arguments/environment, readiness evidence, handoff, restart coordination, process checks and command orchestration for start/list/status/watch/save/pause/resume/stop/result. | `scripts/training_session.py` directly through `WorkerServices`, and legacy `session_manager.py` spawn/readiness/tail wrappers. |
| `trainer/session_manager.py` | Thin compatibility surface: late-bound proxies and `_late_*` adapters, `_json_store`, `_ControlLock` subclass, `ManagedSession` subclass, symbols and wrappers; `counters_from_checkpoint` stays here because checkpoint parsing remains outside sessions. | `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, `scripts/training_session.py` and existing tests. |
| `scripts/training_session.py` | Argument parser, rendering, error-to-exit mapping and worker-service assembly; command handlers delegate to `worker.py`. | Command line from the repository root and `scripts/` directory, and existing CLI and compatibility tests. |

### Residual adapters and preserved seams

- `trainer/session_manager.py` keeps only compatibility glue: `_json_store` binds `time`, `os`, `_fsync_file` and `read_json` at call time; `_ClockProxy`, `_OSProxy`, `_SubprocessProxy` and `_late_*` wrappers preserve late binding; `_ControlLock` binds the module clock; `ManagedSession` injects `_session_dependencies()`. Public names, signatures, schemas, exit codes and active patch points including `sm.time`, `cli.time`, `sm.os`, `sm._fsync_file`, `sm.read_json`, `sm.write_ack`, `sm._outstanding_nonstop_locked`, `sm.spawn_trainer`, `sm.subprocess.Popen`, `RunLock.acquire`, `_ControlLock` and `ManagedSession.on_batch` remain effective.
- `scripts/training_session.py` retains `_LateClock`, `_LateOS`, `_LateSubprocess` and the narrow lazy adapters `_base_validation`, `_validate_validation_data`, `_assert_training_split` and `_torch_cuda_available`; heavyweight base/data validation, dataset split checks and device selection stay outside `wameed.runtime.sessions` and are supplied explicitly through `WorkerServices`.
- Sessions import only the standard library, sibling session modules, `wameed.config.paths` and existing storage primitives (`atomic`, `locks`, `integrity`); there are no reverse imports into `trainer/` or `scripts/` and no torch, training, checkpoint, dataset or transformer imports. No shadow state, new monolith, wildcard import, runtime source execution, global module replacement or service locator was introduced; the engine observer remains injected.

### File and largest-class sizes

| File | Lines | Largest class (lines) |
|---|---|---|
| `wameed/config/__init__.py` | 5 | — (docstring only) |
| `wameed/config/paths.py` | 74 | `PathError` (7); largest function `canonical_path` (23) |
| `wameed/runtime/__init__.py` | 4 | — (docstring only) |
| `wameed/runtime/sessions/__init__.py` | 5 | — (docstring only) |
| `wameed/runtime/sessions/state.py` | 101 | `AdmissionExpired` (15) |
| `wameed/runtime/sessions/registry.py` | 508 | `JsonPersistence` (102) |
| `wameed/runtime/sessions/progress.py` | 217 | — (no classes; largest function `render_progress`, 45) |
| `wameed/runtime/sessions/metrics.py` | 61 | `AttemptMetrics` (51) |
| `wameed/runtime/sessions/control.py` | 832 | `ControlLock` (85); largest function `reserve_restart_request` (87) |
| `wameed/runtime/sessions/session.py` | 869 | `TrainingSession` (765); `SessionDependencies` (72) |
| `wameed/runtime/sessions/worker.py` | 865 | `WorkerServices` (154); largest function `start_command` (129) |
| `trainer/session_manager.py` | 479 | `_ClockProxy` (11); largest function `counters_from_checkpoint` (36) |
| `scripts/training_session.py` | 571 | `_LateClock` (11); largest function `_base_validation` (110) |
| `tests/integration/test_session_launch.py` | 396 | `SessionLaunchTests` (194); 3 cases |
| `tests/unit/test_session_composition.py` | 846 | `SessionCollaboratorTests` (787); 14 cases |

### Tests, verification and limitations

- **Focused tests:** `tests/integration/test_session_launch.py` covers the two-process launch overlap, forced failed initial acquisition and duplicate/normal/failure cleanup. `tests/unit/test_session_composition.py` covers paths, state, registry, progress, metrics, control, session, worker services, compatibility seams and CLI rendering. Existing assertions, selectors, discovery, timeouts, architecture rules and test files stayed intact.
- **Final selection:** the final code candidate (`e1c6967872738ca3957b3479e0191d22e4f71b87`) was verified with Windows Python 3.12 from `venv\Scripts\python.exe -B -m unittest -v` in UTF-8, a clean environment and separate sequential processes: 102 distinct existing cases across the named architecture/unit/integration suites and five method selectors plus 17 new cases (3 + 14), 119 distinct total, all passed with zero unexpected skips, no empty selections, no loader errors and all exits 0. The final test candidate preceded this documentation commit; the only later changes are the four documentation files. The legacy P4 runner wrappers (six P4 wrappers plus `trainer/test_p3_runtime.py`) were checked for their expected test-class mappings (7 wrappers, 14 classes) without re-running the slow cases.
- **Trace and import parity:** deterministic traces from the extracted corrected Item 1 baseline commit `6dea53e60d92d50898d08cffeb46fffa2b3befc5` and the final code matched in 36 records after normalizing only generated IDs, timestamps, PIDs and temporary root prefixes, preserving state, command order, codes, counts, verified positions and recorded losses exactly. `wameed/config/paths.py` and the seven session modules import under `-B -S` with no external `PYTHONPATH`, no forbidden heavyweight or legacy imports and no repository writes on import.
- **Platforms and scope tested:** Windows Python 3.12 virtual environment with synthetic temporary fixtures, tiny CPU subprocesses and real processes/threads/locks only. Non-Windows lock/process branches were not exercised; no actual user session, real weights, corpus training, model evaluation, service or network beyond Git was used. The historical Windows resume incident root cause remains open.
- **Justified review-prompt exceptions:** `session.py` (869), `worker.py` (865), `control.py` (832) and `registry.py` (508) exceed 400 lines as cohesive single owners of lifecycle, orchestration, durable control and registry; `trainer/session_manager.py` (479) and `scripts/training_session.py` (571) remain above 400 as the thin compatibility surface and CLI boundary/adapters; `tests/unit/test_session_composition.py` (846) exceeds 500 as one cohesive cross-module composition suite. Existing large historical files were not compressed or split to meet a quota. Repository Python counts changed from 183 tracked files (66 non-test, 117 test; 21 non-test over 400, 15 test over 500) at Base to 196 (77 non-test, 119 test; 25 non-test over 400, 16 test over 500) at `e1c6967`.
- **Remaining work:** distribution of storage/checkpoints/training/model/tokenizer/data, retention/cleanup, configuration migration, the P5.10 documentation split and P5.6.2 onward remain separate approvals.

All four documentation files — `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md` and `docs/migration.ar.md` — were checked together before this commit for matching section/table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved historical P5.0–P5.5 records, the 76-row map, E1 notes and earlier corrections; clean whitespace; and absence of private data, machine-specific paths, tokens, raw logs or generated reports. No source file, production module or test changed in this documentation item.

## 11. P5.6.2 checkpoints and P5.6.3 model selection/loading record

**Snapshot:** P5.6.2 and P5.6.3 start at `3e067b1475bad14ba9cf086eb2ec76bdaa73e8c8`; their eight implementation commits are `41f03155bea3fc677ad4be7393f623e28ac3d4d6` (Item 1, narrow P5.6.1 launch-publication fix), `0efd44fba7a00ece00ece2b02281e5c2906fa77c` (Item 2, schema and ownership), `f38d1c624960c7f4c38df0cec9e40026d835afed` (Item 3, writer, commit and retention), `3f47771fdf0f4b73ea9f122b8be5e50dc5a30679` (Item 4, reader and validation), `cbd847faf17e1bf50e7707746f8b9ba7ba2ec394` (Item 5, optimizer, random state and resume), `96b8e4173339769b97d0df9a042131ac761b99fc` (Item 6, completion and legacy), `c841a8f142517e003bbd40924269f2550b4b5db6` (Item 7, runtime resolution) and `159c4b05b5e25800fb04cd69de5574b8fb350e51` (Item 8, model construction and loading); Item 9 is this documentation change. Sections 1–10, the 76-row map and the E1 notes remain unchanged. P5.6.2 adds the docstring-only `wameed/runtime/checkpoints/__init__.py` and twelve checkpoint modules (`schema.py`, `ownership.py`, `writer.py`, `commit.py`, `retention.py`, `reader.py`, `validation.py`, `optimizer.py`, `random_state.py`, `resume.py`, `completion.py`, `legacy.py`); P5.6.3 adds the docstring-only `wameed/runtime/loading/__init__.py` and two loading modules (`resolution.py`, `model_loader.py`); both add focused tests `tests/unit/test_loading_resolution.py` and `tests/unit/test_loading_model_loader.py`. They modify only `trainer/trainer_utils.py` and `trainer/runtime_resolution.py` for legacy wiring, `wameed/runtime/sessions/registry.py` and `wameed/runtime/sessions/worker.py` for Item 1, `tests/integration/test_session_launch.py` and these four documentation files (23 changed paths at Item 8 plus the four documents at Item 9). No legacy path moved, renamed or deleted; no model, tokenizer, corpus, engine, strategy, storage primitive, configuration policy, other trainer, entrypoint, dependency, E1, public endpoint, persistence format, retention policy or general cleanup changed; no P5.7.1 work started.

### Launch publication fix

- At the P5.6.2/P5.6.3 start `3e067b1475bad14ba9cf086eb2ec76bdaa73e8c8`, start already held `control/spawn.lock` from P5.6.1 Item 1 (`6dea53e60d92d50898d08cffeb46fffa2b3befc5`). The defect Item 1 fixed was early visibility of `run.json` before the initial status write succeeded and use of stale metadata after a rollback: `41f03155bea3fc677ad4be7393f623e28ac3d4d6` publishes `run.json` last, after the metrics file and initial status succeed while `control/spawn.lock` is held, removes only its own metadata on failure before lock release and unwinding, and reloads the current run under the lock in `worker.resume_command` before restart admission, refusing a stale snapshot. This is distinct from `validate_frozen_identities`, which remains the separate frozen-identity check and was not changed by that commit.
- The two failed-publication orderings are covered in `tests/integration/test_session_launch.py`: failure of the initial status write before cleanup with paused A/B, and a resume snapshot taken before the publication failure. Both prove zero launch calls, no false readiness or orphan restart evidence and a safe retry, together with the existing success, contention and cleanup cases; the module now has five cases (was three), of which three were pre-existing P5.6.1 launch cases and two were net additions. Only Item 1 changed session files after P5.6.1; Windows and POSIX lock semantics remain distinct and no sleeps or deadlines changed.

### Current owners and callers

| Path | Current owner | Active callers |
|---|---|---|
| `wameed/runtime/checkpoints/__init__.py`, `wameed/runtime/loading/__init__.py` | Docstring-only initializers (5 lines each). | Package imports only. |
| `wameed/runtime/checkpoints/schema.py` | Record/stage/format/position rules, path resolution, schemas and validators, tokenizer identity, run-meta and expected-update helpers, `ResumeError` and UTF-8 console handling. | All sibling checkpoint modules and legacy `trainer/trainer_utils.py` aliases/wrappers. |
| `wameed/runtime/checkpoints/ownership.py` | Target identity, normalized paths, destination binding, owner checks, ordered dual-destination lock coordination and held-token registry/guard/timeout. | Reader, validation, commit, completion and legacy wrappers. |
| `wameed/runtime/checkpoints/writer.py` | `CheckpointWriter`, `make_pair_payloads`, `save_resume` and durable atomic write/copy/fsync/replace/reference helpers. | Commit, completion and legacy wrappers. |
| `wameed/runtime/checkpoints/commit.py` | `commit_generation`: single `.genref.json` commit point, destination binding, expected owner/generation under lock, alias refresh, failure-injection seams and retention call. | Legacy `commit_generation` wrapper and tests. |
| `wameed/runtime/checkpoints/retention.py` | `prune_generations`: ownership-proven pruning protecting certified/current/preceding/foreign/unowned generations. | Commit and legacy wrappers. |
| `wameed/runtime/checkpoints/reader.py` | `CheckpointReader` read-only committed-generation resolution and verified byte reads plus immutable `VerifiedSelection`; never publishes, prunes, mutates live state or falls back to stale aliases. | Validation, completion, legacy wrappers and loading through `VerifiedSelection.load_weight()`. |
| `wameed/runtime/checkpoints/validation.py` | Pair and record binding validation, shapes/finite/FP16-vs-converted checks and format-specific exceptions. | Writer, completion and legacy wrappers. |
| `wameed/runtime/checkpoints/optimizer.py` | Optimizer group-settings, parameter-trace and scaler validation. | Resume and legacy wrappers. |
| `wameed/runtime/checkpoints/random_state.py` | Capture, validation and restore of RNG state. | Writer, resume and legacy wrappers. |
| `wameed/runtime/checkpoints/resume.py` | `load_resume_strict`: strict validate-before-apply plan, data, tokenizer, world-size and order checks. | Legacy `load_resume_strict` wrapper and trainer consumers through it. |
| `wameed/runtime/checkpoints/completion.py` | `RecordResult`, `inspect_completion_record`, `verify_final_output` and `publish_final_output`. | Legacy wrappers and loading through injected functions. |
| `wameed/runtime/checkpoints/legacy.py` | `load_legacy_pinned` and `legacy_base_evidence`: explicit opt-in, independent-digest legacy path. | Legacy wrappers and `model_loader` through injected `_load_legacy_pinned`. |
| `wameed/runtime/loading/resolution.py` | Active stage mapping, explicit/discovered candidate selection, typed `Resolved`/`ResolutionError`, digest and config conflict checks, dense/MoE/layer/width/head/vocab/tokenizer identity and ambiguity refusals. | `model_loader.py` and legacy `trainer/runtime_resolution.py` aliases/wrappers. |
| `wameed/runtime/loading/model_loader.py` | `check_selection_config`, `init_model_protected`, `build_and_load_model` and `load_verified_native`: resolves once, loads exact verified bytes with injected tokenizer/model/config factories and checkpoint services, preserves strictness, device/dtype, safe weights-only reads, special IDs, head/embedding checks and return/info shapes; never re-selects by scan, alias, newest or current pointer. | Legacy `trainer/runtime_resolution.py` wrappers and tests. |
| `trainer/trainer_utils.py` | Thin compatibility wiring and aliases; still owns `lm_checkpoint`, `init_model` (auxiliary trainers unchanged), `SkipBatchSampler`, `LMForRewardModel`, `safe_math_eval` and call-time injection of services/factories and patchable lambdas; wrappers include `save_resume`, `make_pair_payloads`, `commit_generation` (constructs `CheckpointWriter` with legacy callbacks), `publish_final_output`, `acquire_dest_locks` and the verified read/validation helpers. | Protected and auxiliary trainers, evaluation/scripts consumers and existing tests. |
| `trainer/runtime_resolution.py` | Resolution aliases/types and wrappers injecting `default_tokenizer_path=os.path.join(_ROOT,'model')`, factories and `trainer_utils` services into `load_verified_native`; still owns special token IDs, prompt formatting and stopping (`DOC_END_TOKEN`, `TURN_END_TOKEN`, `_resolve_special_token`, `_check_special_attr`, `resolve_special_ids`, `chat_stop_ids`, `cut_after_first_stop`, `format_chat_input`, `format_pretrain_input`, `resolve_context_limit`, `prepare_generation_inputs`). | Trainers, scripts/evaluation and existing tests. |
| `wameed/runtime/sessions/registry.py`, `worker.py` | Item 1 changes only: `run.json` is published last after the initial status succeeds while `control/spawn.lock` is held, metadata is revoked on failure before release, and `resume_command` reloads the current run under the lock before restart admission and refuses a stale snapshot. `validate_frozen_identities` remains a separate check and was not changed. | Existing session/control/worker, CLI and legacy wrapper callers unchanged. |

### Residual adapters and preserved seams

- `trainer/trainer_utils.py` retains the legacy public alias surface and call-time wrappers, preserving patch points such as `_COMMIT_HOOK`, `_PUBLISH_HOOK`, `_HELD_LOCKS`, `_HELD_LOCK_PIDS`, `time`, `_replace_with_retry`, `sha256_file`, `_load_legacy_pinned` and `inspect_completion_record`; `commit_generation` constructs `CheckpointWriter` with legacy callbacks. The old `lm_checkpoint`/`init_model` surface remains effective for auxiliary trainers.
- `trainer/runtime_resolution.py` keeps resolution aliases/types and wrappers with the default tokenizer path, factories and `trainer_utils` services; special-token, prompt formatting and stopping behavior is untouched. No package imports `trainer`, `scripts`, the legacy model or dataset; dependency injection is passed from the existing composition points, with no dynamic-import workaround, global service registry, shadow implementation or reverse forwarding.
- `runtime.checkpoints` and `runtime.loading` have no imports between them in either direction and neither imports sessions; there are no imports of legacy `trainer/`, `scripts/`, `model/`, `dataset/` or CLI code. Project import directions are distinct from third-party imports: at `6fa6f72292db579c423e5113baed378032d7d27a`, eight of the twelve checkpoint modules (`completion.py`, `legacy.py`, `optimizer.py`, `random_state.py`, `reader.py`, `resume.py`, `validation.py`, `writer.py`) import torch, `random_state.py` also imports numpy, and `loading/model_loader.py` imports torch; `loading.resolution` is standard-library only, as are the remaining four checkpoint modules. Type identity (`ResumeError`, `VerifiedSelection`, `ResolutionError`, `Resolved`, `RecordResult`) is preserved.

### Behavior and failure guarantees

- **Commit and retention:** `.genref.json` is the single commit point; destination binding and expected owner/generation are checked under the ordered destination locks. An interruption before publication preserves the prior committed pair; after publication the new pair is recoverable even when aliases lag. Retention protects certified, current, preceding, foreign and unowned generations and never performs directory-wide cleanup or a new persistence format.
- **Reader and validation:** `CheckpointReader` validates and reads only exact bytes with no stale-alias fallback and mutates no live state. Validation covers both targets, root containment, relocation, sizes, hashes, generation, position, stage, session, metadata, shapes, finiteness and exact FP16 weight versus converted resume consistency.
- **Strict resume:** validation happens before any apply in plan/data/tokenizer/world-size/order sequence, resumes at the first unprocessed batch and never falls back to a fresh start, rewrites a terminal position or replays a warm start.
- **Legacy base:** the legacy path requires genuine absence of a valid record, explicit opt-in and an independent digest; a present invalid record cannot become legacy, no retroactive certificate is issued and chat/SFT-base rules are preserved.
- **Loading:** verified versus legacy states, tokenizer identity, equal-vocab ambiguity refusals, dense/MoE/dimension/vocab checks, CPU weights-only loading before device placement, special IDs/stopping and exact return/info shapes are preserved. `load_verified_native` resolves once and loads the exact verified bytes; it never re-selects by scan, alias, newest or current pointer.
- **Pointer-switch proof:** with certified A and later-committed B, both discovered (`hidden_size=None`) and explicit (`hidden_size=16`) selection modes, through the direct package and the legacy wrapper, load A's verified bytes and report A from real tiny loaders. Tampering with or deleting an A member refuses with `E_MIXED`/`ResumeError` code 10 and never loads B; canonical B remains unchanged.

### File and largest-class sizes

| File | Lines | Largest class (lines) |
|---|---|---|
| `wameed/runtime/checkpoints/__init__.py` | 5 | — (docstring only) |
| `wameed/runtime/checkpoints/schema.py` | 366 | `ResumeError` (7); largest function `tokenizer_identity` (55) |
| `wameed/runtime/checkpoints/ownership.py` | 299 | — (no classes; largest function `check_destination_targets`, 52) |
| `wameed/runtime/checkpoints/writer.py` | 236 | `CheckpointWriter` (39); largest function `make_pair_payloads` (81) |
| `wameed/runtime/checkpoints/commit.py` | 187 | — (no classes; `commit_generation`, 167) |
| `wameed/runtime/checkpoints/retention.py` | 71 | — (no classes; `prune_generations`, 58) |
| `wameed/runtime/checkpoints/reader.py` | 215 | `VerifiedSelection` (113); `CheckpointReader` (71) |
| `wameed/runtime/checkpoints/validation.py` | 241 | — (no classes; largest function `validate_committed_loaded`, 107) |
| `wameed/runtime/checkpoints/optimizer.py` | 220 | — (no classes; largest function `validate_param_trace`, 90) |
| `wameed/runtime/checkpoints/random_state.py` | 122 | — (no classes; largest function `validate_rng_state`, 58) |
| `wameed/runtime/checkpoints/resume.py` | 236 | — (no classes; `load_resume_strict`, 218) |
| `wameed/runtime/checkpoints/completion.py` | 202 | `RecordResult` (13); largest function `publish_final_output` (95) |
| `wameed/runtime/checkpoints/legacy.py` | 45 | — (no classes; largest function `load_legacy_pinned`, 18) |
| `wameed/runtime/loading/__init__.py` | 5 | — (docstring only) |
| `wameed/runtime/loading/resolution.py` | 378 | `Resolved` (14), `ResolutionError` (5); largest function `resolve_native` (127) |
| `wameed/runtime/loading/model_loader.py` | 293 | — (no classes; largest function `load_verified_native`, 91) |
| `trainer/trainer_utils.py` | 694 | `SkipBatchSampler` (24), `LMForRewardModel` (18); largest function `lm_checkpoint` (49) |
| `trainer/runtime_resolution.py` | 390 | — (no classes; largest function `_resolve_special_token`, 50) |
| `wameed/runtime/sessions/registry.py` | 520 | `JsonPersistence` (102); largest function `create_initial_run` (47) |
| `wameed/runtime/sessions/worker.py` | 871 | `WorkerServices` (154); largest function `start_command` (129) |
| `tests/integration/test_session_launch.py` | 551 | `SessionLaunchTests` (287), `_Child` (98); 5 cases |
| `tests/unit/test_loading_resolution.py` | 239 | `LoadingResolutionDirectTests` (148), `LoadingResolutionDelegationTests` (44); 7 cases |
| `tests/unit/test_loading_model_loader.py` | 422 | `LoadingModelLoaderDelegationTests` (171), `PointerSwitchLoadingTests` (124); 6 cases |

### Tests, verification and limitations

- **Focused tests:** `tests/unit/test_loading_resolution.py` covers direct resolution selection, digest/config conflicts, dense/MoE/dimension/vocab/tokenizer identity and ambiguity refusals plus legacy delegation (7 cases). `tests/unit/test_loading_model_loader.py` covers direct and legacy delegation and pointer-switch loading through tiny CPU loaders (6 cases). `tests/integration/test_session_launch.py` covers the two failed-publication orderings, two-process launch overlap, forced failed initial acquisition and duplicate/normal/failure cleanup (5 cases: 3 pre-existing P5.6.1 cases plus 2 net additions). Existing assertions, selectors, discovery, timeouts, architecture rules and test files stayed intact.
- **Final selection:** the final code candidate (`159c4b05b5e25800fb04cd69de5574b8fb350e51`) was verified with Windows Python 3.12 from `venv\Scripts\python.exe -B -m unittest -v` in UTF-8, a clean environment and separate sequential processes: 149 distinct selected cases, all passed with zero unexpected skips, no empty selections, no loader errors and all exits 0. The selection comprised 75 boundary/caller cases (`tests.architecture.test_imports`, `tests.architecture.test_compatibility`, `tests.unit.test_runtime_resolution`, `tests.integration.test_clients`, `tests.integration.test_sft_base`; this group was already passing on the same unchanged code and was reused), 30 checkpoint-protection cases (`tests.integration.test_storage_locks`, `tests.regression.test_generation_selection`, `tests.regression.test_publication`, `tests.regression.test_resume_integrity.Item3ResumeStateTests`), 20 targeted non-duplicate selectors (ownership Item 1, 2; ownership Item 8, 4; destination binding, 7; `PretrainIntegration`, 3; warm start, 2; tokenizer mismatch, 1; offline consumer, 1; the invalid-record case was also inside the 75-case suite and rerun individually), the managed-resume resume pair (2), `tests.integration.test_resume_parity.CharacterizationTests` (4) and the 18 selected cases in the launch and two loading files (5 + 7 + 6), which include the 3 pre-existing launch cases; net additions were therefore 2 + 7 + 6 = 15. The 149 distinct selected cases split into 75 reused cases and 74 fresh cases, preserving the original reported selection and verification scope. The managed-resume tests matched ordered epoch/LR samples, session counters 4/4 and model/optimizer/scaler/param_trace/rng_state/run_meta against continuous synthetic baselines, with no premature completion or base replay, SFT base untouched and warm start not reapplied. The final test candidate preceded this documentation commit; the only later changes are the four documentation files.
- **Trace and delegation parity:** frozen deterministic traces before and after both extractions matched in 60 records (43 checkpoint and 17 loading), 71,840 bytes, SHA-256 `588d52f3e1b809146ac6c1cf06b217ad54bbf528166d8846dda2bfe31bf5e0f8`, after normalizing only generated IDs, timestamps, PIDs and temporary path prefixes; each digest was verified against its own actual bytes and cross-artifact relationships were preserved. A direct-package versus legacy-wrapper delegation check passed (`DELEGATION_OK`) for all 12 checkpoint modules and loading aliases/wrappers, including type identity, and the new tests cover loading direct and legacy paths.
- **Platforms and scope tested:** Windows Python 3.12 virtual environment with synthetic temporary fixtures and tiny CPU loaders/subprocesses only. Windows and POSIX launch/lock semantics remain distinct and non-Windows lock/process branches were not exercised; no real training, inference, evaluation, real weights, live service or network beyond Git was used. The historical Windows resume incident root cause remains open.
- **Sizes and justified review-prompt exceptions:** every new production module is at most 378 lines (below 400); `trainer/trainer_utils.py` (694) remains above 400 as the legacy compatibility and wiring surface, `tests/integration/test_session_launch.py` (551) exceeds 500 as one cohesive launch regression suite, `tests/unit/test_loading_model_loader.py` (422) and `tests/unit/test_loading_resolution.py` (239) stay below 500, and the session `registry.py` (520) and `worker.py` (871) remain historical cohesive owners. Existing large historical files were not compressed or split to meet a quota. Repository Python counts changed from 196 tracked files (77 non-test, 119 test; 25 non-test over 400, 16 test over 500) at `e1c6967` to 214 (93 non-test, 121 test; 24 non-test over 400, 17 test over 500) at `159c4b0`.
- **Remaining work:** distribution of training/model/tokenizer/data, retention/cleanup policy, configuration migration, the P5.9 unresolved issues, the P5.10 documentation split and P5.7.1 onward remain separate approvals.

All four documentation files — `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md` and `docs/migration.ar.md` — were checked together before this commit for matching section/table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved historical P5.0–P5.6.1 records, the 76-row map, E1 notes and earlier corrections; clean whitespace; and absence of private data, machine-specific paths, tokens, raw logs or generated reports. No source file, production module or test changed in this documentation item.

## 12. P5.7.1 model and P5.7.2 tokenizer and prompts record

**Snapshot:** P5.7.1 and P5.7.2 start at `6fa6f72292db579c423e5113baed378032d7d27a`; their seven implementation commits are `bad1a0033912d29fcf89a68a800ff89e63e14cd5` (Item 1, pre-move regression contracts), `1bae666c95e538db747bf11632360e8821fe9605` (Item 2, model config and layers), `a712bec8cddfe1928d3779945a67cd9d5319cd86` (Item 3, transformer, causal LM and generation), `54bb035264cbc34e3f9efd70755e0cbeb8e5073e` (Item 4, LoRA), `436df967d3fe249c80d7f954fd38d6f3f211c492` (Item 5, tokenizer training utility and canonical assets), `5fd707fe926005334a8e451cdb3bf55f0ffe621a` (Item 6, tokenizer identity and special-token rules) and `1e2a0857025adfcd61ae286691049ee59598ce69` (Item 7, shared prompt formatting and limits); Item 8 is this documentation change. Sections 1–11, the 76-row map and the E1 notes remain historical records. P5.7.1 adds the docstring-only `wameed/model/__init__.py` and six model modules (`config.py`, `layers.py`, `transformer.py`, `causal_lm.py`, `generation.py`, `lora.py`), five thin compatibility modules under `model/` (`config.py`, `layers.py`, `transformer.py`, `causal_lm.py`, `generation.py`) and tests `tests/regression/test_p57_model_contracts.py`, `test_p57_model_package_routes.py`, `test_p57_generation_contracts.py`, `test_p57_lora_contract.py` and `test_p57_export_standalone.py`. P5.7.2 adds the docstring-only `wameed/tokenization/__init__.py` and four tokenization modules (`train.py`, `identity.py`, `special_tokens.py`, `prompts.py`), `scripts/train_tokenizer.py`, three copies under `assets/tokenizers/` and ten further regression modules (`test_p57_train_tokenizer_utility.py`, `test_p57_tokenizer_assets_canonical.py`, `test_p57_tokenizer_assets_identity.py`, `test_p57_tokenizer_train_cli.py`, `test_p57_tokenization_identity.py`, `test_p57_special_tokens.py`, `test_p57_tokenization_special_tokens.py`, `test_p57_prompt_contracts.py`, `test_p57_tokenization_prompts.py` and `test_p57_frozen_directory_identity.py`). It modifies `model/model_wameed.py`, `model/model_lora.py`, `trainer/train_tokenizer.py`, `trainer/runtime_resolution.py`, `trainer/trainer_utils.py`, `dataset/lm_dataset.py`, `wameed/runtime/checkpoints/schema.py`, `scripts/eval_understanding.py` and these four documentation files (44 implementation, test and asset paths changed at Item 7 plus the four documents at Item 8). No legacy path was moved, renamed or deleted; no training behavior, validation policy, retention/cleanup, optimizer, checkpoint format, config default, dependency installation, tokenizer retraining, corpus rebuild or real model/weight/checkpoint export changed; no P5.7.3 work started.

### P5.6 factual corrections

- **Launch publication at `3e067b1` and `41f0315`:** at the P5.6.2/P5.6.3 start `3e067b1`, start already held `control/spawn.lock` (P5.6.1 Item 1). The defect was early visibility of `run.json` before the initial status succeeded and use of stale metadata after rollback; `41f0315` publishes `run.json` last and reloads the current run under the lock before restart admission. This is distinct from `validate_frozen_identities`, which remains a separate frozen-identity check. The P5.6.1 Base statements in section 10 remain historical and unchanged.
- **Checkpoint and loading third-party imports at `6fa6f72`:** eight of twelve checkpoint modules import torch, `random_state.py` also imports numpy, and `loading/model_loader.py` imports torch; `loading.resolution` is standard-library only. Project import directions and third-party imports are different checks and are recorded separately.
- **P5.6.2/P5.6.3 test counts:** the 18 selected cases in the launch and two loading files (5 + 7 + 6) include 3 pre-existing P5.6.1 launch cases; net additions were 2 + 7 + 6 = 15. The original 149 reported distinct cases and the 75 reused/74 fresh split are preserved. The original revisions `3e067b1`, `6fa6f72` and `159c4b0` and their verification scope are preserved.

### Current owners and callers

| Path | Ownership | Active callers |
|---|---|---|
| `wameed/model/__init__.py` | Docstring-only initializer (1 line); no third-party imports or I/O. | Package imports only. |
| `wameed/model/config.py` | `MODEL_TYPE` and `init_wameed_config` (52 lines; largest function `init_wameed_config`, 41 lines); imports `math` only; configuration fields, RoPE scaling and defaults preserved. | `model/config.py`, `model/model_wameed.py` and tests. |
| `wameed/model/layers.py` | RMSNorm, rotary helpers, GQA attention, dense and MoE feed-forward plus `set_activation_lookup` (169 lines; largest class `Attention`, 46 lines; imports `math`, `torch` and `torch.nn.functional`). | Sibling `wameed/model/transformer.py`, `model/layers.py`, `model/model_wameed.py` and tests. |
| `wameed/model/transformer.py` | `WameedBlock` and `WameedModel` (73 lines; largest class `WameedModel`, 37 lines; imports `torch` and `.layers`). | Sibling `wameed/model/causal_lm.py`, `model/transformer.py`, `model/model_wameed.py` and tests. |
| `wameed/model/causal_lm.py` | `CausalLMOutput`, `build_causal_lm`, `shifted_cross_entropy` and `causal_lm_forward` (46 lines; largest class `CausalLMOutput`, 7 lines; imports `torch` and `.transformer`). | `model/causal_lm.py`, `model/model_wameed.py` and tests. |
| `wameed/model/generation.py` | `generate` with cache, streaming, stop sets and first-stop trimming (68 lines; largest function `generate`, 56 lines; imports `math` and `torch`). | `model/generation.py`, `model/model_wameed.py` and tests. |
| `wameed/model/lora.py` | `LoRA`, `apply_lora`, `load_lora`, `save_lora` and `merge_lora` (75 lines; largest class `LoRA`, 15 lines; imports `torch`). | `model/model_lora.py` and tests. |
| `wameed/tokenization/__init__.py` | Docstring-only initializer (1 line); lightweight with no third-party imports or I/O. | Package imports only. |
| `wameed/tokenization/train.py` | Tokenizer training and evaluation utility: `get_texts`, `train_tokenizer`, `eval_tokenizer`, constants, `build_parser` and `main` (259 lines; largest function `train_tokenizer`, 87 lines; imports `argparse`, `json`, `os`, `tokenizers`, with lazy `transformers.AutoTokenizer` inside `eval_tokenizer`). | `scripts/train_tokenizer.py`, legacy `trainer/train_tokenizer.py` and tests. |
| `wameed/tokenization/identity.py` | Standard-library-only tokenizer identity helpers: `SPECIAL_TOKEN_ATTRS`, `TOKENIZER_IDENTITY_VERSION=2`, `_tokenizer_backend_serialization`, `tokenizer_identity` and `load_tokenizer_vocab_size` (123 lines; largest function `tokenizer_identity`, 55 lines; imports `hashlib` and `json`). | `wameed/runtime/checkpoints/schema.py` aliases, `trainer/trainer_utils.py` and tests. |
| `wameed/tokenization/special_tokens.py` | Standard-library-only special-token constants, expected IDs 0/2, `E_DIMS=9`, own `ResolutionError`, strict resolution, `chat_stop_ids_from_special`, `chat_stop_ids` and `cut_after_first_stop` (170 lines; largest class `ResolutionError`, 6 lines; largest function `_resolve_special_token`, 50 lines). | Sibling `wameed/tokenization/prompts.py`, `trainer/runtime_resolution.py` and tests. |
| `wameed/tokenization/prompts.py` | Shared prompt construction: constants, wrappers, masking, stripping, `format_chat_input`, `format_pretrain_input`, `render_chat_prompt`, `resolve_context_limit`, validation and `_validate_and_tokenize_generation_inputs` (200 lines; largest function `_validate_and_tokenize_generation_inputs`, 33 lines; imports `torch` and sibling `special_tokens`). | `trainer/runtime_resolution.py`, `dataset/lm_dataset.py` and tests. |
| `model/model_wameed.py` | Outer Transformers adapter only: binds `PretrainedConfig`, `PreTrainedModel`, `GenerationMixin`, `ACT2FN`, `MoeCausalLMOutputWithPast`; imports package `.config`, `.layers`, `.transformer`, `.causal_lm`, `.generation`; calls `set_activation_lookup(ACT2FN.__getitem__)`; keeps original class registration, `_tied_weights_keys`, `post_init`, methods and signatures; packaging glue `_PACKAGE_MODEL_DIR`, `_PACKAGE_EXPORT_FILES`, `_sync_standalone_package` (82 lines, was 317; largest class `WameedForCausalLM`, 30 lines). | Existing trainers, scripts, services, `save_pretrained`/offline reload and tests. |
| `model/config.py`, `model/layers.py`, `model/transformer.py`, `model/causal_lm.py`, `model/generation.py` | Thin compatibility shims re-exporting the canonical `wameed/model/` owners (4, 22, 4, 14 and 4 lines). | Legacy `model.*` import paths and existing callers. |
| `model/model_lora.py` | Compatibility re-export of `wameed.model.lora` (4 lines, was 70). | Existing LoRA callers, scripts and tests. |
| `scripts/train_tokenizer.py` | Cwd-independent CLI adapter (32 lines; largest function `build_parser`, 3 lines) with repository defaults `dataset/pretrain_real_arabic.jsonl` and `out/tokenizer_final`, forwarding explicit arguments to `wameed.tokenization.train`. | Command line from root and `scripts/`, and tests. |
| `trainer/train_tokenizer.py` | Legacy compatibility adapter (48 lines, was 232; largest function `train_tokenizer`, 4 lines) preserving relative defaults `../dataset/pretrain_real_arabic.jsonl` and `../out/tokenizer_final`, constants, imports and signatures, delegating to `wameed.tokenization.train`. | Existing trainer/script callers and tests. |
| `trainer/runtime_resolution.py` | Resolution aliases/types and wrappers plus special-token and prompt adapters on the package owners (180 lines, was 390; largest function `load_verified_native`, 31 lines); translates package `ResolutionError` through `_raise_resolution_error`; preserves module-global `resolve_context_limit` monkeypatch seam and `default_tokenizer_path=os.path.join(_ROOT,'model')`. | Trainers, scripts/evaluation and existing tests. |
| `dataset/lm_dataset.py` | Dataset classes, labels, role masks and RNG order unchanged; shared prompt rendering delegated to `wameed.tokenization.prompts` through the existing `_ROOT` sys.path insertion, with `post_processing_chat` marker check and stochastic empty-think removal kept here (347 lines, was 396; largest class `SFTDataset`, 92 lines). | Trainers, dataset builders and tests. |
| `trainer/trainer_utils.py` | Keeps legacy alias surface; `load_tokenizer_vocab_size` now imported from `wameed.tokenization.identity` instead of being defined inline (675 lines, was 694; largest class `SkipBatchSampler`, 24 lines; largest function `lm_checkpoint`, 49 lines). | Protected/auxiliary trainers, scripts and tests. |
| `wameed/runtime/checkpoints/schema.py` | Keeps schema, error and helper surface; aliases `SPECIAL_TOKEN_ATTRS`, `TOKENIZER_IDENTITY_VERSION`, `_tokenizer_backend_serialization` and `tokenizer_identity` from `wameed.tokenization.identity` (279 lines, was 366; largest class `ResumeError`, 7 lines; largest function `build_run_meta`, 51 lines). | Sibling checkpoint modules, legacy `trainer_utils` aliases and tests. |
| `scripts/eval_understanding.py` | Single non-frozen evaluation consumer wired to the canonical tokenizer assets through `load_verified_native(... tokenizer_path=str(ROOT / 'assets' / 'tokenizers' / 'arabic'), ...)`; lazy runtime imports, explicit checkpoint path and all other options preserved (184 lines, was 183; largest function `generate`, 62 lines). | Command line and evaluation tests. |

### Retained compatibility paths and verified import boundaries

- **Model core and outer adapter:** `wameed/model/` imports only the standard library, torch and its own siblings; it imports no Transformers, tokenization, runtime, storage, config, trainer, dataset or CLI code. `model/model_wameed.py` is the only Transformers adapter and owns package binding, class registration, `_tied_weights_keys`, `post_init`, methods/signatures and `save_pretrained` packaging glue. The `wameed/model/__init__.py` initializer stays lightweight with no third-party imports or I/O; direct import checks passed.
- **Tokenization owner and callers:** `wameed/tokenization/identity.py` and `special_tokens.py` are standard-library only; `prompts.py` imports torch and sibling `special_tokens` only; `train.py` imports the standard library, `tokenizers`, and lazy `transformers.AutoTokenizer` only inside `eval_tokenizer`. No tokenization module imports trainer, dataset, model, runtime or CLI code; `wameed/tokenization/__init__.py` stays lightweight. `wameed.model` does not import tokenization or any other project component, and `wameed.runtime.checkpoints`/`loading` remain independent of each other and of sessions.
- **Canonical tokenizer assets:** the table records measured byte lengths and SHA-256 digests; compatibility copies are retained without symlinks, runtime copying or import-time writes, and no historical P0 identity claim is made.

| Path | Bytes | SHA-256 | Identical compatibility copies |
|---|---:|---|---|
| `assets/tokenizers/arabic/tokenizer.json` | 774,952 | `c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3` | `model/tokenizer.json`, `dataset/wameed_tokenizer.json` |
| `assets/tokenizers/arabic/tokenizer_config.json` | 13,645 | `1fa72ae55c85419b2f63336bab6d71efb345c22806e44e96be661c9f7510fbdf` | `model/tokenizer_config.json` |
| `assets/tokenizers/legacy/wameed_tokenizer.txt` | 499,366 | `416422f6c0751dffe189ab83c1738aa1774cb49c7da7d654790d9b5032121e54` | `dataset/wameed_tokenizer.txt` |

- **Preserved seams:** `trainer/runtime_resolution.py` keeps module-global `resolve_context_limit`, factories, `default_tokenizer_path=os.path.join(_ROOT,'model')`, error translation and all legacy public names/signatures; `dataset/lm_dataset.py` keeps `post_processing_chat` with its marker check and `random.random() > empty_think_ratio`, dataset classes, labels, role masks and RNG order; `trainer/trainer_utils.py` keeps its alias surface; `wameed/runtime/checkpoints/schema.py` keeps schema/error helpers and aliases; `model/model_lora.py` re-exports `wameed.model.lora`; `scripts/train_tokenizer.py` and legacy `trainer/train_tokenizer.py` preserve their own default paths and explicit arguments; `scripts/eval_understanding.py` is the single non-frozen evaluation consumer wired to canonical `assets/tokenizers/arabic` with all options and lazy imports preserved. No reverse dependencies, dynamic bypasses, `sys.path` mutations in packages, duplicate implementations, changed defaults, loosened loading or new features were added; no legacy path was deleted or renamed.

### Frozen-directory implications

- `directory_identity(path)` fingerprints every direct regular file by default; `validate_frozen_identities` stays fail-closed and original schemas/paths are retained. In the mixed model directory the sorted direct files are `['model_lora.py','model_wameed.py','tokenizer.json','tokenizer_config.json']` with digest `553323307fc3e4deda95669459d6360b122e82504b0638d24b293c7f390b05bd`. Changing only `model_wameed.py` leaves the `tokenizer.json` SHA unchanged but changes the directory digest; `validate_frozen_identities` rejects with `SessionError` code 5 `tokenizer directory changed versus frozen run identity / تغيّر مجلد المجزّئ` without mutating `run`, and restoring the exact bytes restores acceptance.
- In the tokenizer-only directory (`tokenizer.json`, `tokenizer_config.json`) the digest is `cc4d450a03744ed47734f086afff3bf96871202a84ae5f63aeab0c66c0ef5a41`; appending to `tokenizer.json` rejects with code 5 `tokenizer json changed versus frozen run identity / تغيّر ملف المجزّئ`, restoring accepts, adding `helper.py` rejects with directory-changed code 5, and removing it accepts. Manifests are never rewritten, changes are never ignored and targets are never silently retargeted; existing mixed-directory sessions whose digest changed need their matching original environment or a separately approved migration. Default-policy migration is deferred to P5.8.1.

### Standalone export implications and limits

- **Preserved offline export/reload:** outer-adapter packaging glue defines `_PACKAGE_MODEL_DIR`, `_PACKAGE_EXPORT_FILES=("config.py","layers.py","transformer.py","causal_lm.py","generation.py")` and `_sync_standalone_package(save_directory)`, which copies those five canonical `wameed/model/` modules over copied shims when `model_wameed.py` is present; `WameedConfig.save_pretrained` and `WameedForCausalLM.save_pretrained` call it.
- **Tiny synthetic CPU verification:** `WameedConfig(hidden_size=16, num_hidden_layers=2, vocab_size=48, num_attention_heads=4, num_key_value_heads=2, intermediate_size=32, max_position_embeddings=32, tie_word_embeddings=True)` with seed 11, `register_for_auto_class`, `model.to(float16)` and `save_pretrained(export_dir, safe_serialization=False)` exported python texts matching local `model/` and `wameed/` sources; `config.json` selected fields are `model_type='wameed'`, `hidden_size=16`, `num_hidden_layers=2`, `vocab_size=48`, `auto_map={'AutoConfig':'model_wameed.WameedConfig','AutoModelForCausalLM':'model_wameed.WameedForCausalLM'}` and `architectures=['WameedForCausalLM']`. With fixed input IDs `[[1,5,7,9,11,13]]`, the logits SHA-256 was `6fe85a7b78687ddddcf60f34e3304052f8d4a0d72a354afeadbba59f536b84fa` for original fp16, `1637054243a73afe2b7c51a453953ad2d2ed3840e20e257abec19280357f8dc7` for reloaded default fp32 and `5092d8b17fbd8df58a9121a53a89b8f5759da6fd0302383a49e8bc1938515f8c` for reloaded fp16; the reloaded class is `WameedForCausalLM` with shape `(1,6,48)` and dtype float32.
- **Clean offline child:** a child process (`sys.executable -I -B`) with no repository path on `sys.path`, offline flags, isolated caches/preferences and bounded timeout reloaded the exported bundle with class `WameedForCausalLM`, shape `[1,6,48]`, dtype `torch.float32` and logits SHA equal to the reloaded fp32 value.
- **Limits:** Transformers `custom_object_save` copies only `model_wameed.py` and relative-import siblings; the narrow glue replaces copied shims with the five canonical package modules only at save time. The export is a point-in-time source snapshot, not live-linked to later package edits; re-saving an already exported standalone directory cannot refresh from the package because the canonical source path is absent. LoRA is not part of the `auto_map` bundle. `trust_remote_code=True` was used only for the locally generated synthetic bundle verified against local sources, with no remote code fetch or execution; only tiny synthetic weights were exported, not a real model export.

### File sizes

| File | Lines | Largest class (lines) | Largest function (lines) |
|---|---:|---|---|
| `wameed/model/__init__.py` | 1 | — (docstring only) | — |
| `wameed/model/config.py` | 52 | — | `init_wameed_config` (41) |
| `wameed/model/layers.py` | 169 | `Attention` (46) | `precompute_freqs_cis` (17) |
| `wameed/model/transformer.py` | 73 | `WameedModel` (37) | — |
| `wameed/model/causal_lm.py` | 46 | `CausalLMOutput` (7) | `causal_lm_forward` (11) |
| `wameed/model/generation.py` | 68 | — | `generate` (56) |
| `wameed/model/lora.py` | 75 | `LoRA` (15) | `apply_lora` (12) |
| `model/model_wameed.py` | 82 | `WameedForCausalLM` (30) | `_sync_standalone_package` (9) |
| `model/config.py`, `model/layers.py`, `model/transformer.py`, `model/causal_lm.py`, `model/generation.py` | 4, 22, 4, 14, 4 | — (re-exports only) | — |
| `model/model_lora.py` | 4 | — (re-export only) | — |
| `wameed/tokenization/__init__.py` | 1 | — (docstring only) | — |
| `wameed/tokenization/train.py` | 259 | — | `train_tokenizer` (87) |
| `wameed/tokenization/identity.py` | 123 | — | `tokenizer_identity` (55) |
| `wameed/tokenization/special_tokens.py` | 170 | `ResolutionError` (6) | `_resolve_special_token` (50) |
| `wameed/tokenization/prompts.py` | 200 | — | `_validate_and_tokenize_generation_inputs` (33) |
| `scripts/train_tokenizer.py` | 32 | — | `build_parser` (3) |
| `trainer/train_tokenizer.py` | 48 | — | `train_tokenizer` (4) |
| `trainer/runtime_resolution.py` | 180 | — | `load_verified_native` (31) |
| `dataset/lm_dataset.py` | 347 | `SFTDataset` (92) | `pre_processing_chat` (21) |
| `trainer/trainer_utils.py` | 675 | `SkipBatchSampler` (24) | `lm_checkpoint` (49) |
| `wameed/runtime/checkpoints/schema.py` | 279 | `ResumeError` (7) | `build_run_meta` (51) |
| `scripts/eval_understanding.py` | 184 | — | `generate` (62) |

| File | Lines | Largest class (lines) | Cases |
|---|---:|---|---:|
| `tests/regression/test_p57_export_standalone.py` | 171 | `ExportStandaloneContractTests` (125) | 1 |
| `tests/regression/test_p57_frozen_directory_identity.py` | 120 | `FrozenDirectoryIdentityTests` (91) | 2 |
| `tests/regression/test_p57_generation_contracts.py` | 168 | `GenerationContractTests` (123), `ListStreamer` (9) | 3 |
| `tests/regression/test_p57_lora_contract.py` | 255 | `LoraContractTests` (217) | 3 |
| `tests/regression/test_p57_model_contracts.py` | 338 | `DenseAndMoeContractTests` (161), `ConfigAndLayerTests` (131) | 7 |
| `tests/regression/test_p57_model_package_routes.py` | 248 | `PackageRouteTests` (203) | 4 |
| `tests/regression/test_p57_prompt_contracts.py` | 257 | `PromptContractTests` (206) | 4 |
| `tests/regression/test_p57_special_tokens.py` | 119 | `SpecialTokenContractTests` (101) | 3 |
| `tests/regression/test_p57_tokenization_identity.py` | 207 | `TokenizationIdentityOwnerTests` (170) | 5 |
| `tests/regression/test_p57_tokenization_prompts.py` | 455 | `PromptOwnerTests` (400) | 5 |
| `tests/regression/test_p57_tokenization_special_tokens.py` | 204 | `SpecialTokenOwnerTests` (180) | 4 |
| `tests/regression/test_p57_tokenizer_assets_canonical.py` | 114 | `CanonicalTokenizerAssetsTests` (77) | 3 |
| `tests/regression/test_p57_tokenizer_assets_identity.py` | 129 | `TokenizerAssetIdentityContractTests` (95) | 3 |
| `tests/regression/test_p57_tokenizer_train_cli.py` | 142 | `TokenizerTrainCliTests` (110), `RecordingDouble` (6) | 4 |
| `tests/regression/test_p57_train_tokenizer_utility.py` | 67 | `TokenizerTrainUtilityContractTests` (47) | 2 |

### Tests, verification and limitations

- **Focused tests:** the 15 new regression modules cover 53 unique cases: model config, layers, dense/MoE contracts (7), package routes/shims and import boundary (4), generation cache/streaming/stop contracts (3), LoRA apply/save/load/merge (3) and standalone offline export/reload (1); tokenizer training utility (2), canonical assets (3), asset identity (3), CLI adapter (4), tokenization identity owner (5), special-token contracts (3), special-token owner (4), prompt contracts (4), prompt owner (5) and frozen-directory identity (2). Existing assertions, selectors, discovery, timeouts, architecture rules and test files stayed intact.
- **Final selection:** the final code candidate (`1e2a0857025adfcd61ae286691049ee59598ce69`) was verified with Windows Python 3.12 from `venv\Scripts\python.exe -B -m unittest -v` in UTF-8, a clean environment and separate sequential processes with no fault/selection flags or duplicate legacy runners: 37 selectors selected 166 unique cases, all fresh (0 reused), all passed with zero unexpected skips, no empty selections, no loader errors and all exits 0. The selection comprised nine required modules (100 cases: `tests.architecture.test_imports` 16, `tests.architecture.test_compatibility` 10, `tests.unit.test_runtime_resolution` 24, `tests.unit.test_loading_resolution` 7, `tests.unit.test_loading_model_loader` 6, `tests.integration.test_clients` 8, `tests.regression.test_tokenizer_identity` 10, `tests.regression.test_prompt_parity` 8 and `tests.regression.test_sft_corpus` 11), the 15 new P5.7 regression modules (53), two trainer fixed-input parity selectors from `tests.integration.test_resume_parity.CharacterizationTests` (pretrain and SFT, 2), three `tests.regression.test_runtime_entrypoints.Item5EntryPointTests` selectors for convert, evaluation and understanding entrypoints (3), and eight SFT-base/resume-refusal selectors in `tests.integration.test_sft_base.StrategyContractTests` (4), `tests.integration.test_sft_certification.SftIntegration` (3) and `tests.regression.test_resume_integrity.Item3ResumeStateTests` (1). The final test candidate preceded this documentation commit; the only later changes are the four documentation files.
- **Trace, import and caller checks:** the pre-move trace (equal to its frozen golden copy) and the final trace matched exactly after normalizing only temporary work-directory prefixes, with 13 top-level sections (configs, dense, moe, lora, generation, export, inputs, prompts, special_tokens, special_probes, tokenizer, train_tokenizer, frozen_directory), normalized JSON 56,147 bytes, SHA-256 `d857d0a92d25ff76e01d0279f87343ce2cf94d0a22dd2b9a56eaef052df1f8e7`. Direct import checks passed (`MODEL_CORE_IMPORT_OK` with no forbidden imports; managed sessions imported under `-B -S` with no heavy dependencies), and every new module has live callers as listed above.
- **Platforms and scope tested:** Windows Python 3.12 virtual environment with synthetic temporary fixtures, tiny CPU models and a bounded isolated child process only; no real model, weights, checkpoint, corpus training, tokenizer retraining, model evaluation, service or network beyond Git was used. Only the locally generated synthetic standalone export bundle was reloaded with `trust_remote_code=True`; no remote code was fetched or executed.
- **Sizes and justified review-prompt exceptions:** every new production module is at most 259 lines (below 400) and every new test file is at most 455 lines (below 500, largest class 400). `trainer/trainer_utils.py` (675), `dataset/lm_dataset.py` (347), `trainer/runtime_resolution.py` (180) and `wameed/runtime/checkpoints/schema.py` (279) remain historical surfaces; existing large historical files were not compressed or split to meet a quota. Repository Python counts changed from 214 tracked files (93 non-test, 121 test; 24 non-test over 400, 17 test over 500) at `6fa6f72` to 247 (111 non-test, 136 test; 24 non-test over 400, 17 test over 500) at `1e2a085`.
- **Remaining work:** distribution of training/data and any further P5.7 work, P5.7.3 onward, default-policy frozen-identity migration (deferred to P5.8.1), retention/cleanup policy, configuration migration, the P5.9 unresolved issues and the P5.10 documentation split remain separate approvals.

All four documentation files — `docs/architecture.md`, `docs/architecture.ar.md`, `docs/migration.md` and `docs/migration.ar.md` — were checked together before this commit for matching section/table structure and identical paths, numbers, commands and anchors in both languages; resolved local links and language toggles; preserved historical P5.0–P5.6.1 records, the 76-row map, E1 notes and earlier corrections; clean whitespace; and absence of private data, machine-specific paths, tokens, raw logs or generated reports. No source file, production module or test changed in this documentation item.
