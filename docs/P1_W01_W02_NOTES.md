# P1 | W02 Resume Protection & W01 SFT Final-Output Binding

Base commit / النقطة المرجعية: 825e2cd4c460de4301e8274ad7e2bd0f2a259297
Scope: trainer/train_pretrain.py, trainer/train_full_sft.py, trainer/trainer_utils.py.
This note documents the code changes only. It ships no weights and no private logs.

## W02 - Explicit resume must be honoured, never silently ignored
English: with --from_resume 1 the trainer now REJECTS a missing, corrupt,
field-incomplete or incompatible resume state with a non-zero exit and a clear
message BEFORE the first optimizer update or save. It never falls back to a
from-scratch run. Loading uses weights_only=True + map_location="cpu" and the
state is validated before it is applied.
العربية: مع --from_resume 1 يرفض المدرّب الآن الاستئناف المفقود أو التالف أو
ناقص الحقول أو غير المتوافق بخروج غير صفري ورسالة واضحة قبل أول تحديث أو حفظ،
ولا يعود إلى التدريب من الصفر. يتم التحميل بـ weights_only=True و
map_location="cpu" وتُتحقق الحالة قبل تطبيقها.

Verified before applying a resume: stage, model structure (hidden_size /
num_hidden_layers / vocab / max_seq_len / use_moe), tokenizer fingerprint,
data fingerprint, step plan (epochs), batch size, gradient accumulation,
optimizer position (epoch/step), and the scaler when enabled. A world_size
change is refused for an exact resume. Fresh start (--from_resume 0) still
protects a completed session and a user save target (including the existing
pretrain_real_384.pth) from being overwritten.

Resume advances to the NEXT batch with no repeat and no skip; at epoch end it
moves to the next epoch; at plan end it returns a "completed" state with no
further update or rewrite. Batch counting is separated from optimizer updates,
and saving happens only at accumulation-safe boundaries.

## W01 - Full SFT is tied to a valid, verifiable final output
English: a single inspect-and-load path is used, with strict=True in the
protected path. The ACTUAL tokenizer identity used in init_model is verified,
not just the file that sets the vocabulary size. The official path requires a
completed base. An explicit experimental from-scratch start (no base) is kept,
is distinguished in the log, and is never used as an automatic fallback when a
resume fails.
العربية: مسار واحد للفحص والتحميل مع strict=True في المسار المحمي. تُتحقق هوية
المجزّئ الفعلي المستخدم في init_model وليس فقط الملف الذي يحدد حجم المفردات.
المسار الرسمي يتطلب أساسًا مكتملًا. ويحافظ البدء التجريبي الصريح بلا أساس على
تمييزه في السجل ولا يُستخدم بديلًا تلقائيًا عند فشل الاستئناف.

After the last update and after BOTH files (weight + resume) are saved and
re-verified, a completion record is published (temp write then atomic os.replace
publish). The record binds session, stage, plan, counters, model config, data
source, tokenizer and full SHA-256 fingerprints to the actual files. A failure
between the two writes never yields an accepted pair and never corrupts the last
valid pair.

## Exit-code contract (trainer process exit code)
0  success
2  SFT base guard: synthetic base weight (pretrain/pretrain_384 etc.) or missing base weight
3  requested resume file not found
4  resume unreadable / corrupt (weights_only) / payload is not a dict
5  resume incompatible (missing field, config mismatch, world_size change, no run_meta)
6  publish requested but one of the output files is missing
7  fresh/overwrite guard: would clobber a completed session or a user save target
8  official base not final / completion record path or hash mismatch / legacy
   import missing or mismatching operator evidence / present-but-invalid base record
9  write target escapes the sandbox root
10 certification / save-integrity refusal: a terminal position whose publication is
   missing or invalid (never silently certified), publishing an incomplete plan, the
   FP16 export not equal to the checkpoint model halved, or a competing/partial generation
   pair. A rejected resume never falls back to a fresh run.

The checker (test) exit code is reported separately from the trainer exit code.

## Completion record schema (wameed.final.v1)
{schema, stage, session_id, created_utc, plan_complete, final_position:{epoch,step},
artifacts_root, run_meta, files:{weight:{path,relpath,sha256,bytes},
resume:{path,relpath,sha256,bytes}}}. Verification is strict and typed: it separates a
genuinely ABSENT record from an unreadable or INVALID one, requires the exact schema
version, the expected stage, a nonempty session id created at run start and preserved on
resume, a completed plan, BOTH file entries bound to the declared artifacts_root (so a
relocated bundle with the same identity and relative layout still verifies), the content
hashes, and a final re-check that the FP16 export equals the checkpoint model converted to
FP16 (rejecting mixed generations). A full_sft record can never qualify as a pretrain base.

## R1 five confirmed corrections
A Completion records: publish/verify enforce the v1 schema above, require a nonempty
session id and a terminal (E-1, B) position, bind BOTH weight and resume entries to the
declared artifacts root independent of the shell working directory, and re-check the real
final checkpoint keys/shapes/dtypes/finite values with exact FP16 tensor equality before
any certificate is minted. A terminal position whose publication is missing or invalid is
reported incomplete (exit 10) and is never silently certified.
B Legacy import (train_full_sft only): a typed RecordResult distinguishes genuine absence
from corruption; only genuine absence may enter legacy import, and only with an explicit
--allow_legacy_base 1 PLUS independent operator-supplied --legacy_base_sha256 evidence of
the approved historical pretrain weight. The expected digest is never derived from the
candidate itself. Missing evidence, a digest mismatch, or any present-but-invalid record
exits 8 even when legacy import is enabled. The synthetic-base guard is preserved, no
certificate is ever issued for a legacy weight, and the base weight is protected from
output aliasing (exit 7) even when --overwrite 1 is requested.
C Resume state and position: load_resume_strict validates everything BEFORE any state is
applied to the live model/optimizer, parameters are updated or outputs are written, using
weights_only=True, CPU loading and strict model validation. run_meta must be a dict;
stage/model/data/tokenizer/optimizer/precision/schedule/seed/accumulation/world_size are
type- and compatibility-checked; optimizer state, tensor shapes and finite values (and the
scaler when required) are validated. Counters use the saved-position convention (the
checkpoint stores the last completed batch): positive non-boolean ints, 0 <= epoch < E and
1 <= step <= B, and step % A == 0 or step == B. The only terminal position is (E-1, B);
(e.g. E=6,B=1250 -> (5,1250) terminal, (6,0) invalid). A nonterminal epoch end continues
with batch 1 of the next epoch, a valid completed run returns success without any update or
rewrite, and completed batches are reconciled against optimizer update attempts using
epoch*ceil(B/A) + ceil(step/A). Exit codes 3, 4 and 5 keep their meanings.
D Runtime tokenizer identity: the tokenizer actually loaded from tokenizer_path is
fingerprinted (canonical token-to-id mapping, added/special tokens, normalization, pre-
tokenization, tokenization model and merges, post-processing and chat template) into
tokenizer_identity_sha256, stored in run_meta and compared at resume and at official SFT
base selection. The tokenizer_json FILE digest is tracked separately, so an ID swap in the
runtime tokenizer with unchanged vocabulary size and an unchanged tokenizer_json is caught.
E Recoverable saves: each (weight, resume) pair is written to a uniquely named generation
and verified, then ONE atomic reference (.genref.json) is switched to that pair; the
previous valid generation stays authoritative until the new one is durable, and a single
writer lock prevents competing writers and mixed generations. Periodic saves stay distinct
from final certification. A save requested during accumulation is coalesced to the next
safe boundary and the final partial group is preserved (with B=10, A=4, save_interval=3 the
saves land on batches 4, 8 and 10).

## Untested limitations
The tokenizer-identity, generation-interruption and legacy paths are exercised only with
tiny synthetic CPU fixtures; no real weight, backup, out/ or checkpoints/ file is opened or
modified by these tests, and no multi-GPU / distributed (world_size > 1) run, real training,
or bfloat16 autocast numerics are covered. Interruption durability is simulated in-process
via commit/publish hooks and a hard child exit rather than a true machine power loss.

## Backward compatibility
init_model and lm_checkpoint keep their original behaviour and defaults, so the
other shared trainers (lora, dpo, grpo, ppo, ppo, distillation, agent) are not
behaviourally changed by this patch. The new strict helpers are used only by
train_pretrain.py and train_full_sft.py, and were exercised by isolated CPU
acceptance tests before delivery.