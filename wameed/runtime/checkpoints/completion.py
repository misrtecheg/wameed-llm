"""Completion-record inspection, verification and final certification publication.

Owns the typed completion-record gate (``RecordResult``), the boolean
verification wrapper and publication of a terminal completion record binding
both exact committed artifacts and the run identity. Publication resolves and
re-validates the committed generation under the destination locks before
atomically publishing the record; it never certifies a scratch, intermediate or
absent-session state.
"""
import json
import os
import time

import torch

from wameed.runtime.checkpoints import ownership, reader, schema, validation, writer


class RecordResult:
    """Typed completion-record inspection: state is one of 'absent', 'unreadable',
    'invalid', 'valid'. Lets callers tell a genuine no-record output from a corrupt or
    mismatched one. A valid result carries the immutable VerifiedSelection that every
    loader must use instead of re-resolving aliases. حالة سجل نوعية لتمييز الغياب عن التلف."""
    def __init__(self, state, ok, reason, record=None, selection=None):
        self.state = state
        self.ok = ok
        self.reason = reason
        self.record = record
        self.selection = selection
        self.weight_path = selection.weight_path if selection is not None else None
        self.resume_path = selection.resume_path if selection is not None else None


PUBLISH_HOOK = {'fail_before_record': False}


def inspect_completion_record(weight_path, expected_stage=None, expected_session_id=None, artifacts_root=None):
    """Strict typed gate (R1-A). Validates schema/version, expected stage, a nonempty session,
    a completed plan, BOTH file entries (recorded path, size, sha256), re-checks the FP16
    export against the checkpoint model, and binds the record to the real checkpoint metadata
    and terminal counters. Returns an immutable VerifiedSelection on success so callers load
    the exact certified pair instead of re-resolving pointers/aliases.
    بواب سجل صارم يميّز الغياب عن التلف ويعيد اختيارًا غير قابل للتغيير."""
    rec_path = schema.record_path(weight_path)
    if not os.path.exists(rec_path):
        return RecordResult('absent', False, 'no completion record (intermediate or undocumented output)', None)
    try:
        with open(rec_path, encoding='utf-8') as fh:
            record = json.loads(fh.read())
    except Exception as exc:
        return RecordResult('unreadable', False, f'unreadable completion record: {type(exc).__name__}', None)
    if not isinstance(record, dict) or record.get('schema') != schema.RECORD_SCHEMA:
        return RecordResult('invalid', False, 'completion record schema/version mismatch', record)
    if record.get('stage') not in ('pretrain', 'full_sft'):
        return RecordResult('invalid', False, 'completion record stage missing or unknown', record)
    if expected_stage is not None and record.get('stage') != expected_stage:
        return RecordResult('invalid', False, f'record stage {record.get("stage")!r} != required {expected_stage!r}', record)
    sid = record.get('session_id')
    if not sid or not isinstance(sid, str):
        return RecordResult('invalid', False, 'completion record has no session id', record)
    if expected_session_id is not None and sid != expected_session_id:
        return RecordResult('invalid', False, 'completion record session id mismatch', record)
    if record.get('plan_complete') is not True:
        return RecordResult('invalid', False, 'completion record plan is not marked complete', record)
    files = record.get('files', {})
    if not isinstance(files, dict) or 'weight' not in files or 'resume' not in files:
        return RecordResult('invalid', False, 'record must bind BOTH weight and resume entries', record)
    w, r = files['weight'], files['resume']
    for name, ent in (('weight', w), ('resume', r)):
        if not isinstance(ent, dict) or ent.get('sha256') is None or ent.get('bytes') is None \
                or (not ent.get('path') and not ent.get('relpath')):
            return RecordResult('invalid', False, f'{name} record entry is incomplete', record)
    root = os.path.abspath(artifacts_root or os.path.dirname(os.path.abspath(weight_path)))
    w_ok, w_act = validation.entry_matches(w, root)
    if not w_ok:
        return RecordResult('invalid', False, 'weight content/path changed versus completion record', record)
    r_ok, r_act = validation.entry_matches(r, root)
    if not r_ok or r_act is None:
        return RecordResult('invalid', False, 'resume file missing or changed versus completion record', record)
    try:
        validation.assert_pair_consistent(w_act, r_act)
    except schema.ResumeError as exc:
        return RecordResult('invalid', False, f'weight/resume generation mismatch: {exc.msg}', record)
    try:
        ckp = torch.load(r_act, map_location='cpu', weights_only=True)
    except Exception as exc:
        return RecordResult('invalid', False, f'resume unreadable during record verification: {type(exc).__name__}', record)
    b_ok, b_reason = validation.validate_record_binding(record, ckp, w_act, r_act, weight_path)
    if not b_ok:
        return RecordResult('invalid', False, b_reason, record)
    gid = (record.get('generation') or {}).get('gid')
    selection = reader.VerifiedSelection(
        weight_path=w_act, resume_path=r_act,
        weight_sha256=w.get('sha256'), resume_sha256=r.get('sha256'),
        weight_bytes=w.get('bytes'), resume_bytes=r.get('bytes'),
        record=record, run_meta=ckp['run_meta'], gid=gid)
    return RecordResult('valid', True, 'final output verified', record, selection=selection)


def publish_final_output(weight_path, resume_path, run_meta, stage, session_id=None, artifacts_root=None,
                         expected_gid=None, allow_legacy_uncommitted=False, *,
                         acquire_dest_locks_fn=None, release_lock_fn=None,
                         write_text_fn=None, publish_hook=None):
    """Certify the COMMITTED generation pair: resolve it, verify final counters + FP16-vs-
    checkpoint tensor equality + finite values, then atomically publish a record binding both
    entries and the run identity. Never certifies a scratch/mid-plan/absent-session state.
    يوثّق الجيل المنشور بعد التحقق ثم ينشر سجلًا ذرّيًا."""
    if acquire_dest_locks_fn is None:
        acquire_dest_locks_fn = ownership.acquire_dest_locks
    if release_lock_fn is None:
        release_lock_fn = ownership.release_lock
    if write_text_fn is None:
        write_text_fn = writer.write_atomic_text
    if publish_hook is None:
        publish_hook = PUBLISH_HOOK
    schema.ensure_utf8_console()
    if stage not in ('pretrain', 'full_sft'):
        raise schema.ResumeError(10, f'[FINAL] publish requires a known stage, got {stage!r} / مرحلة غير معروفة')
    if not session_id or not isinstance(session_id, str):
        raise schema.ResumeError(6, '[FINAL] publish requires a nonempty session id / معرّف جلسة مفقود')
    owner = ownership.read_owner(weight_path)
    if owner is not None:
        if owner.get('schema') != schema.OWNER_SCHEMA:
            raise schema.ResumeError(10, f'[FINAL] target ownership marker is unreadable: {schema.owner_path(weight_path)} / علامة المالك تالفة')
        if owner.get('session_id') != session_id:
            raise schema.ResumeError(10, f'[FINAL] target is owned by session {owner.get("session_id")!r}, not {session_id!r} / جلسة أخرى تملك الهدف')
    locks = acquire_dest_locks_fn(weight_path, resume_path)
    try:
        ownership.check_destination_targets(weight_path, resume_path,
                                            allow_legacy_uncommitted=allow_legacy_uncommitted)
        # Recheck ownership under the writer locks immediately before publication.
        state, ref_now = ownership.load_ref_readonly(weight_path)
        if state == 'invalid':
            raise schema.ResumeError(10, f'[FINAL] committed generation reference is unreadable: {schema.ref_path(weight_path)} / مرجع الجيل تالف')
        owner_now = ownership.read_owner(weight_path)
        if owner_now is not None:
            if owner_now.get('schema') != schema.OWNER_SCHEMA:
                raise schema.ResumeError(10, f'[FINAL] target ownership marker is unreadable: {schema.owner_path(weight_path)} / علامة المالك تالفة')
            if owner_now.get('session_id') != session_id:
                raise schema.ResumeError(10, f'[FINAL] target is owned by session {owner_now.get("session_id")!r}, not {session_id!r} / جلسة أخرى تملك الهدف')
        if state == 'ok' and isinstance(ref_now, dict) and ref_now.get('schema') == schema.GENREF_SCHEMA:
            if ref_now.get('owner_session') is not None and ref_now.get('owner_session') != session_id:
                raise schema.ResumeError(10, f'[FINAL] committed generation owner {ref_now.get("owner_session")!r} != publisher {session_id!r} / مالك الجيل لا يطابق الناشر')
        if expected_gid is not None:
            gid_now = ref_now.get('gid') if isinstance(ref_now, dict) else None
            if state != 'ok' or gid_now != expected_gid:
                raise schema.ResumeError(10, f'[FINAL] stale publisher: expected committed generation {expected_gid!r} but current is {gid_now!r} / ناشر متأخر')
        w_act, r_act, _ref = reader.resolve_committed(
            weight_path, resume_path, allow_legacy_uncommitted=allow_legacy_uncommitted)
        for p in (w_act, r_act):
            if not os.path.exists(p):
                raise schema.ResumeError(6, f'[FINAL] required committed output missing: {p} / مخرج إلزامي مفقود')
        validation.assert_pair_consistent(w_act, r_act)
        ckp = torch.load(r_act, map_location='cpu', weights_only=True)
        validation.validate_committed_loaded(_ref, weight_path, resume_path, w_act, r_act, ckp,
                                             allow_legacy=allow_legacy_uncommitted)
        e, st = int(ckp['epoch']), int(ckp['step'])
        rmeta = ckp.get('run_meta') or {}
        E, B = rmeta.get('epochs'), rmeta.get('iters_per_epoch')
        if not schema.is_int(E) or not schema.is_int(B) or not (e == E - 1 and st == B):
            raise schema.ResumeError(10, f'[FINAL] cannot certify an incomplete plan position (epoch={e}, step={st}, E={E}, B={B}) / الخطة غير مكتملة')
        root = os.path.abspath(artifacts_root or os.path.dirname(os.path.abspath(weight_path)))
        if publish_hook['fail_before_record']:
            raise RuntimeError('[TEST] injected failure just before publication')
        w_ent = validation.record_files_entry(w_act, root)
        r_ent = validation.record_files_entry(r_act, root)
        record = {
            'schema': schema.RECORD_SCHEMA, 'stage': stage, 'session_id': session_id,
            'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'plan_complete': True,
            'final_position': {'epoch': e, 'step': st},
            'artifacts_root': root,
            'run_meta': run_meta,
            'generation': {
                'gid': _ref.get('gid') if isinstance(_ref, dict) else None,
                'weight_relpath': w_ent['relpath'],
                'resume_relpath': r_ent['relpath'],
            },
            'target': {
                'weight': os.path.basename(os.path.abspath(weight_path)),
                'resume': os.path.basename(os.path.abspath(resume_path)),
            },
            'files': {'weight': w_ent, 'resume': r_ent},
        }
        # Validate the FULL candidate record against the selected checkpoint under the
        # held locks before replacing any previously valid completion record.
        ok_bind, bind_reason = validation.validate_record_binding(record, ckp, w_act, r_act, weight_path)
        if not ok_bind:
            raise schema.ResumeError(10, f'[FINAL] candidate completion record rejected: {bind_reason} / سجل إكمال مرفوض')
        rec = write_text_fn(schema.record_path(weight_path), json.dumps(record, ensure_ascii=False, indent=2))
        return rec, record
    finally:
        for _lp in reversed(locks):
            release_lock_fn(_lp)


def verify_final_output(weight_path, expected_stage=None, expected_session_id=None, artifacts_root=None):
    """Boolean gate over inspect_completion_record; returns (ok, reason, record). Rejects an
    intermediate output, a wrong stage/session, a changed weight or a missing/tampered resume.
    بوابة صح/خطأ فوق الفحص النوعي."""
    rr = inspect_completion_record(weight_path, expected_stage, expected_session_id, artifacts_root)
    return rr.ok, rr.reason, rr.record
