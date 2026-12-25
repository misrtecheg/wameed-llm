"""Atomic generation commit orchestration for a checkpoint target pair.

The single ``.genref.json`` text write is the commit point for ownership and
the committed generation together. Pre-lock checks are read-only; ownership,
expected prior generation, monotonic position and replacement decisions are
re-evaluated under both destination locks before any mutation. Durable payload
writes, reference publication and alias refresh are delegated to
``CheckpointWriter`` and ownership-proven pruning to ``retention``.
"""
import json
import os
import uuid

from wameed.runtime.checkpoints import ownership, retention, schema, writer as writer_module


# Deterministic test hook; the shipped trainers never set it.
COMMIT_HOOK = {'fail_after': None}          # raise after N durable generation writes


def commit_generation(weight_path, resume_path, weight_obj, resume_data, artifacts_root=None,
                      allow_new_session=False, expected_prev_gid=None, expected_owner_session=None,
                      *, writer=None, acquire_dest_locks_fn=None, release_lock_fn=None,
                      prune_generations_fn=None, commit_hook=None):
    """Stage the (weight, resume) pair into a uniquely named generation and verify it, then
    switch ONE reference atomically. That single reference write is the commit point for
    both ownership and the committed generation: an interruption before it leaves the
    previous owner/generation authoritative, and ownership never changes through a
    separate marker file. Pre-lock checks are read-only; ownership, expected prior
    generation, monotonic position and replacement decisions are re-evaluated under the
    writer lock before any mutation. The save path never deletes unowned files.
    نشر جيل موثّق ثم تبديل مرجع واحد ذرّي يضم المالك والجيل معًا."""
    if writer is None:
        writer = writer_module.CheckpointWriter()
    if acquire_dest_locks_fn is None:
        acquire_dest_locks_fn = ownership.acquire_dest_locks
    if release_lock_fn is None:
        release_lock_fn = ownership.release_lock
    if prune_generations_fn is None:
        prune_generations_fn = retention.prune_generations
    if commit_hook is None:
        commit_hook = COMMIT_HOOK

    schema.assert_within_sandbox(weight_path)
    schema.assert_within_sandbox(resume_path)
    root = os.path.abspath(artifacts_root or os.path.dirname(os.path.abspath(weight_path)))
    run_meta = resume_data.get('run_meta') if isinstance(resume_data, dict) else None
    session_id = run_meta.get('session_id') if isinstance(run_meta, dict) else None
    if not isinstance(session_id, str) or not session_id.strip():
        raise schema.ResumeError(10, '[SAVE] generation commit requires a nonempty session owner in run_meta / لا يمكن نشر جيل بلا مالك جلسة')
    if not isinstance(resume_data, dict) or not schema.is_int(resume_data.get('epoch')) \
            or not schema.is_int(resume_data.get('step')) \
            or resume_data['epoch'] < 0 or resume_data['step'] < 0:
        raise schema.ResumeError(10, '[SAVE] generation commit requires typed epoch/step counters / موضع الجيل غير صالح')
    # Read-only pre-check so an obvious foreign writer or cross-target destination is
    # refused promptly without touching any file; the authoritative decision is made
    # under BOTH destination locks below.
    ownership.check_session_owner(weight_path, session_id, allow_new_session=allow_new_session)
    ownership.check_destination_targets(weight_path, resume_path)
    locks = acquire_dest_locks_fn(weight_path, resume_path)
    try:
        ownership.check_destination_targets(weight_path, resume_path)
        state, prev_ref = ownership.load_ref_readonly(weight_path)
        if state == 'invalid':
            raise schema.ResumeError(10, f'[SAVE] committed generation reference is unreadable: {schema.ref_path(weight_path)} / مرجع الجيل تالف')
        legacy_owner = ownership.read_owner_legacy_only(weight_path)
        if legacy_owner is not None and legacy_owner.get('schema') != schema.OWNER_SCHEMA:
            raise schema.ResumeError(10, f'[SAVE] target ownership marker is unreadable: {schema.owner_path(weight_path)} / علامة المالك تالفة')
        prev_gid = prev_ref.get('gid') if isinstance(prev_ref, dict) else None
        prev_owner = None
        prev_pos = None
        replaced = []
        owned = []
        if isinstance(prev_ref, dict) and prev_ref.get('schema') == schema.GENREF_SCHEMA:
            prev_owner = prev_ref.get('owner_session')
            pos = prev_ref.get('position')
            if isinstance(pos, dict) and schema.is_int(pos.get('epoch')) and schema.is_int(pos.get('step')):
                prev_pos = (int(pos['epoch']), int(pos['step']))
            if isinstance(prev_ref.get('replaced_sessions'), list):
                replaced = [s for s in prev_ref['replaced_sessions'] if isinstance(s, str)]
            if isinstance(prev_ref.get('owned_gids'), list):
                owned = [g for g in prev_ref['owned_gids'] if isinstance(g, str) and g]
        elif isinstance(legacy_owner, dict) and legacy_owner.get('schema') == schema.OWNER_SCHEMA:
            prev_owner = legacy_owner.get('session_id')
        if prev_owner is None and isinstance(legacy_owner, dict) and legacy_owner.get('schema') == schema.OWNER_SCHEMA:
            prev_owner = legacy_owner.get('session_id')

        if prev_owner is not None and session_id is None:
            raise schema.ResumeError(10, f'[SAVE] target {weight_path} is owned by session {prev_owner!r}; a writer without a session cannot replace it / هدف الكتابة يملكه جلسة أخرى')
        replacement = False
        if prev_owner is not None and session_id is not None and prev_owner != session_id:
            if not allow_new_session:
                raise schema.ResumeError(10, f'[SAVE] target {weight_path} is owned by session {prev_owner!r}, not {session_id!r}; refusing an interleaved write / هدف الكتابة يملكه جلسة أخرى')
            if session_id in replaced:
                raise schema.ResumeError(10, f'[SAVE] session {session_id!r} previously owned this target and cannot reclaim it by alternating overwrites / جلسة سابقة لا تستعيد الهدف بتبادل الكتابة')
            if expected_prev_gid is not None and expected_prev_gid != prev_gid:
                raise schema.ResumeError(10, f'[SAVE] stale writer: expected prior generation {expected_prev_gid!r} but committed generation is {prev_gid!r} / كاتب متأخر')
            if expected_owner_session is not None and expected_owner_session != prev_owner:
                raise schema.ResumeError(10, f'[SAVE] stale writer: expected owner {expected_owner_session!r} but current owner is {prev_owner!r} / كاتب متأخر')
            replacement = True
        else:
            if expected_prev_gid is not None and expected_prev_gid != prev_gid:
                raise schema.ResumeError(10, f'[SAVE] stale writer: expected prior generation {expected_prev_gid!r} but committed generation is {prev_gid!r} / كاتب متأخر')
            if expected_owner_session is not None and prev_owner is not None and expected_owner_session != prev_owner:
                raise schema.ResumeError(10, f'[SAVE] stale writer: expected owner {expected_owner_session!r} but current owner is {prev_owner!r} / كاتب متأخر')
            if prev_owner is not None and prev_owner == session_id and prev_pos is not None \
                    and isinstance(resume_data, dict) \
                    and schema.is_int(resume_data.get('epoch')) and schema.is_int(resume_data.get('step')):
                new_pos = (int(resume_data['epoch']), int(resume_data['step']))
                if new_pos < prev_pos:
                    raise schema.ResumeError(10, f'[SAVE] session {session_id!r} cannot roll the committed position back from {prev_pos} to {new_pos} / تراجع عن موضع الجيل المنشور')

        gid = uuid.uuid4().hex[:12]
        gw = f'{os.path.splitext(weight_path)[0]}.gen.{gid}.pth'
        gr = f'{os.path.splitext(resume_path)[0]}.gen.{gid}.pth'
        save_data = resume_data
        if isinstance(resume_data, dict):
            save_data = dict(resume_data)
            rdir = os.path.dirname(os.path.abspath(resume_path))
            save_data['_wameed_binding'] = {
                'schema': schema.PAYLOADBIND_SCHEMA,
                'gid': gid,
                'session_id': session_id,
                'weight_target': os.path.relpath(os.path.abspath(weight_path), rdir),
                'resume_target': os.path.relpath(os.path.abspath(resume_path), rdir),
                'epoch': int(resume_data['epoch']) if schema.is_int(resume_data.get('epoch')) else None,
                'step': int(resume_data['step']) if schema.is_int(resume_data.get('step')) else None,
            }
        writer.write_payload(weight_obj, gw)
        if commit_hook['fail_after'] == 1:
            raise RuntimeError('[TEST] injected failure after the first file replacement')
        writer.write_payload(save_data, gr)
        if commit_hook['fail_after'] == 2:
            raise RuntimeError('[TEST] injected failure before the reference switch')
        try:
            writer.verify_pair(gw, gr)
        except Exception:
            writer.discard_staged(gw, gr)
            raise
        wmeta = writer.metadata(gw)
        rmeta = writer.metadata(gr)
        ref_path = schema.ref_path(weight_path)
        base = os.path.dirname(os.path.abspath(ref_path))
        new_replaced = list(replaced)
        if replacement and prev_owner and prev_owner not in new_replaced:
            new_replaced.append(prev_owner)
        if replacement:
            new_owned = [gid]
        else:
            new_owned = list(owned)
            if gid not in new_owned:
                new_owned.append(gid)
        pos_dict = {'epoch': int(resume_data['epoch']), 'step': int(resume_data['step'])}
        ref = {
            'schema': schema.GENREF_SCHEMA, 'gid': gid, 'artifacts_root': root,
            'weight': {'relpath': os.path.relpath(os.path.abspath(gw), root),
                       'sha256': wmeta['sha256'], 'bytes': wmeta['bytes']},
            'resume': {'relpath': os.path.relpath(os.path.abspath(gr), root),
                       'sha256': rmeta['sha256'], 'bytes': rmeta['bytes']},
            'target': {
                'weight': os.path.relpath(os.path.abspath(weight_path), base),
                'resume': os.path.relpath(os.path.abspath(resume_path), base),
            },
            'owner_session': session_id,
            'position': pos_dict,
            'replaced_sessions': new_replaced,
            'owned_gids': new_owned,
        }
        bstate, bnow = ownership.load_binding_readonly(resume_path)
        if bstate == 'invalid':
            raise schema.ResumeError(10, f'[SAVE] destination binding is unreadable: {schema.binding_path(resume_path)} / ربط الوجهة تالف')
        if bstate == 'ok':
            if not ownership.binding_matches_target(bnow, weight_path, resume_path):
                raise schema.ResumeError(10, f'[SAVE] resume destination {resume_path} is bound to a different output target / وجهة الاستئناف مرتبطة بهدف آخر')
        else:
            writer.publish_reference(schema.binding_path(resume_path),
                                     ownership.binding_target_payload(weight_path, resume_path))
        writer.publish_reference(ref_path, ref)
        if commit_hook['fail_after'] == 3:
            raise RuntimeError('[TEST] injected failure after publication of the reference')
        writer.refresh_aliases(gw, weight_path, gr, resume_path)
        prune_generations_fn(weight_path, resume_path, keep_gid=gid,
                             keep_gids=(prev_gid,) if prev_gid else (), owned_gids=new_owned)
        return gid, ref
    finally:
        for _lp in reversed(locks):
            release_lock_fn(_lp)
