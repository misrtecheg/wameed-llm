"""Checkpoint destination ownership, generation references and lock coordination.

This module owns the read-only generation/owner/binding inspection helpers, the
shared held-token registry aliases, single-writer lock helpers and deterministic
two-destination lock ordering. Writers and readers depend on it for ownership and
destination checks, but it never publishes artifacts or mutates live state except
for the explicit lock and legacy owner-marker helpers.
"""
import json
import os
import time

from wameed.storage import locks as storage_locks
from wameed.runtime.checkpoints import schema


HELD_LOCKS = storage_locks.HELD_TOKEN_LOCKS
HELD_LOCK_PIDS = storage_locks.HELD_TOKEN_PIDS


def pid_alive(pid):
    return storage_locks.pid_is_alive(pid)


def read_lock(lp):
    return storage_locks.read_lock_file(lp)


def lock_stale(lp, *, clock=None, pid_check=None):
    return storage_locks.lock_is_stale(
        lp,
        clock=time if clock is None else clock,
        pid_check=pid_alive if pid_check is None else pid_check,
    )


def write_lock_owner(lp, token):
    return storage_locks.write_lock_owner(lp, token)


def try_acquire_under_guard(lp, token, stale_check=None):
    if stale_check is None:
        stale_check = lock_stale
    return storage_locks.try_acquire_under_guard(lp, token, stale_check)


def acquire_lock(base_path, timeout=None, *, stale_check=None, clock=None):
    """Single-writer lock so a competing process cannot interleave a generation commit.
    Records pid + a per-acquisition token; a live owner never loses its lock regardless of
    file age and only its token can release it. قفل كاتب واحد يمنع تداخل جيلين."""
    if timeout is None:
        try:
            timeout = float(os.environ.get('WAMEED_LOCK_TIMEOUT', '10'))
        except ValueError:
            timeout = 10.0
    if clock is None:
        clock = time
    if stale_check is None:
        stale_check = lambda path: lock_stale(path, clock=clock)
    lp = schema.lock_path(base_path)
    token = storage_locks.acquire_checkpoint_lock(
        lp, timeout, stale_check, clock=clock)
    if token is None:
        raise schema.ResumeError(10, '[SAVE] another writer holds the save lock; refusing a competing save / كاتب آخر يشغل القفل')
    return lp


def release_lock(lp, token=None, *, clock=None):
    """Remove the lock ONLY when the caller owns it (matching acquisition token).
    Returns True when removed; a non-owner attempt leaves the lock untouched."""
    return storage_locks.release_checkpoint_lock(
        lp, token=token, clock=time if clock is None else clock)


def acquire_dest_locks(weight_path, resume_path, timeout=None, *,
                       acquire_lock_fn=None, release_lock_fn=None):
    """Acquire the writer locks for BOTH output destinations in a deterministic order.
    On partial acquisition failure every already-held lock is released; otherwise a
    refused contender would leave a new lock file behind."""
    if acquire_lock_fn is None:
        acquire_lock_fn = acquire_lock
    if release_lock_fn is None:
        release_lock_fn = release_lock
    seen = {}
    for base in (weight_path, resume_path):
        lp = schema.lock_path(base)
        key = os.path.normcase(os.path.abspath(lp))
        if key not in seen:
            seen[key] = (lp, base)
    items = sorted(seen.values(), key=lambda t: os.path.normcase(os.path.abspath(t[0])))
    acquired = []
    try:
        for _lp, base in items:
            acquired.append(acquire_lock_fn(base, timeout=timeout))
        return acquired
    except BaseException:
        for lp in reversed(acquired):
            try:
                release_lock_fn(lp)
            except Exception:
                pass
        raise


def load_ref_readonly(weight_path):
    """Read the committed generation reference without mutating anything. Returns
    (state, ref) where state is 'absent', 'invalid' or 'ok'. A corrupt modern reference is
    never silently ignored or downgraded to an older/legacy/raw state."""
    rp = schema.ref_path(weight_path)
    if not os.path.exists(rp):
        return 'absent', None
    try:
        with open(rp, encoding='utf-8') as fh:
            obj = json.loads(fh.read())
    except Exception:
        return 'invalid', None
    if not isinstance(obj, dict):
        return 'invalid', None
    ref_schema = obj.get('schema')
    if ref_schema == schema.GENREF_SCHEMA:
        if not schema.valid_genref_v2(obj):
            return 'invalid', None
        return 'ok', obj
    if ref_schema == schema.GENREF_LEGACY_SCHEMA:
        if not isinstance(obj.get('gid'), str) or not obj.get('gid'):
            return 'invalid', None
        return 'ok', obj
    return 'invalid', None


def read_owner_legacy_only(weight_path):
    p = schema.owner_path(weight_path)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding='utf-8') as fh:
            obj = json.loads(fh.read())
        return obj if isinstance(obj, dict) and obj.get('schema') == schema.OWNER_SCHEMA else {'schema': None}
    except Exception:
        return {'schema': None}


def read_committed_state(weight_path):
    """Read-only snapshot of the committed generation owner/position for trainer
    preflight. Never writes or creates an owner marker."""
    state, ref = load_ref_readonly(weight_path)
    if state == 'invalid':
        raise schema.ResumeError(10, f'[SAVE] committed generation reference is unreadable: {schema.ref_path(weight_path)} / مرجع الجيل تالف')
    if state == 'absent':
        owner = read_owner_legacy_only(weight_path)
        if owner is not None and owner.get('schema') != schema.OWNER_SCHEMA:
            raise schema.ResumeError(10, f'[SAVE] target ownership marker is unreadable: {schema.owner_path(weight_path)} / علامة المالك تالفة')
        return {'gid': None, 'owner': owner.get('session_id') if isinstance(owner, dict) else None,
                'position': None, 'ref': None}
    owner_sid = ref.get('owner_session') if ref.get('schema') == schema.GENREF_SCHEMA else None
    if owner_sid is None and ref.get('schema') == schema.GENREF_LEGACY_SCHEMA:
        legacy = read_owner_legacy_only(weight_path)
        if legacy is not None and isinstance(legacy, dict) and legacy.get('schema') == schema.OWNER_SCHEMA:
            owner_sid = legacy.get('session_id')
    pos = ref.get('position') if ref.get('schema') == schema.GENREF_SCHEMA else None
    if not isinstance(pos, dict):
        pos = None
    return {'gid': ref.get('gid'), 'owner': owner_sid, 'position': pos, 'ref': ref}


def read_owner(weight_path):
    state, ref = load_ref_readonly(weight_path)
    if state == 'invalid':
        return {'schema': None}
    if state == 'ok':
        if ref.get('schema') == schema.GENREF_SCHEMA:
            sid = ref.get('owner_session')
            if sid is None:
                return None
            return {'schema': schema.OWNER_SCHEMA, 'session_id': sid, 'target': os.path.abspath(weight_path)}
        return read_owner_legacy_only(weight_path)
    return read_owner_legacy_only(weight_path)


def write_owner(weight_path, session_id, *, write_text):
    write_text(schema.owner_path(weight_path), json.dumps(
        {'schema': schema.OWNER_SCHEMA, 'session_id': session_id,
         'target': os.path.abspath(weight_path),
         'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
        ensure_ascii=False, indent=2))


def check_session_owner(weight_path, session_id, allow_new_session=False):
    """Read-only ownership pre-check. It never writes an owner marker: ownership changes
    only at the single atomic reference commit under the writer lock. A corrupt marker or
    reference is refused; a different owner is refused unless the caller is allowed to
    request an explicit replacement under the lock."""
    state, _ref = load_ref_readonly(weight_path)
    if state == 'invalid':
        raise schema.ResumeError(10, f'[SAVE] committed generation reference is unreadable: {schema.ref_path(weight_path)} / مرجع الجيل تالف')
    owner = read_owner(weight_path)
    if owner is None:
        return
    if owner.get('schema') != schema.OWNER_SCHEMA:
        raise schema.ResumeError(10, f'[SAVE] target ownership marker is unreadable: {schema.owner_path(weight_path)} / علامة المالك تالفة')
    current = owner.get('session_id')
    if current == session_id:
        return
    if session_id is not None and allow_new_session:
        return
    raise schema.ResumeError(10, f'[SAVE] target {weight_path} is owned by session {current!r}, not {session_id!r}; refusing an interleaved write / هدف الكتابة يملكه جلسة أخرى')


def binding_target_payload(weight_path, resume_path):
    bd = os.path.dirname(os.path.abspath(schema.binding_path(resume_path)))
    return {
        'schema': schema.DESTBIND_SCHEMA,
        'weight': os.path.relpath(os.path.abspath(weight_path), bd),
        'resume': os.path.relpath(os.path.abspath(resume_path), bd),
    }


def load_binding_readonly(resume_path):
    bp = schema.binding_path(resume_path)
    if not os.path.exists(bp):
        return 'absent', None
    try:
        with open(bp, encoding='utf-8') as fh:
            obj = json.loads(fh.read())
    except Exception:
        return 'invalid', None
    if not isinstance(obj, dict) or obj.get('schema') != schema.DESTBIND_SCHEMA:
        return 'invalid', None
    for key in ('weight', 'resume'):
        v = obj.get(key)
        if not isinstance(v, str) or not v or os.path.isabs(v):
            return 'invalid', None
    return 'ok', obj


def binding_matches_target(bind, weight_path, resume_path):
    if not isinstance(bind, dict) or bind.get('schema') != schema.DESTBIND_SCHEMA:
        return False
    bd = os.path.dirname(os.path.abspath(schema.binding_path(resume_path)))
    try:
        bw = os.path.normpath(os.path.join(bd, bind['weight']))
        br = os.path.normpath(os.path.join(bd, bind['resume']))
    except Exception:
        return False
    return schema.paths_same(bw, weight_path) and schema.paths_same(br, resume_path)


def check_destination_targets(weight_path, resume_path, allow_legacy_uncommitted=False):
    """Read-only binding check for BOTH destinations: the resume destination binding and
    the committed reference must name exactly the requested (weight, resume) target.
    Refuses cross-target shared resume directories, inverse layouts, corrupt bindings and
    legacy references unless the explicit legacy compatibility path is requested."""
    if schema.paths_same(weight_path, resume_path):
        raise schema.ResumeError(10, f'[SAVE] weight and resume destinations are the same path: {weight_path} / مسارا الحفظ متطابقان')
    bstate, bind = load_binding_readonly(resume_path)
    if bstate == 'invalid':
        raise schema.ResumeError(10, f'[SAVE] destination binding is unreadable: {schema.binding_path(resume_path)} / ربط الوجهة تالف')
    if bstate == 'ok' and not binding_matches_target(bind, weight_path, resume_path):
        raise schema.ResumeError(10, f'[SAVE] resume destination {resume_path} is bound to a different output target; refusing cross-target use / وجهة الاستئناف مرتبطة بهدف آخر')
    rstate, ref = load_ref_readonly(weight_path)
    if rstate == 'invalid':
        raise schema.ResumeError(10, f'[SAVE] committed generation reference is unreadable: {schema.ref_path(weight_path)} / مرجع الجيل تالف')
    if rstate != 'ok':
        return {'binding_state': bstate, 'binding': bind, 'ref_state': rstate, 'ref': None}
    ref_schema = ref.get('schema')
    if ref_schema == schema.GENREF_LEGACY_SCHEMA and not allow_legacy_uncommitted:
        raise schema.ResumeError(10, f'[SAVE] legacy v1 generation reference requires the explicit legacy compatibility path: {schema.ref_path(weight_path)} / مرجع قديم يحتاج مسارًا صريحًا')
    if ref_schema not in (schema.GENREF_SCHEMA, schema.GENREF_LEGACY_SCHEMA):
        raise schema.ResumeError(10, f'[SAVE] committed generation reference has an unknown schema: {schema.ref_path(weight_path)} / مخطط مرجع غير معروف')
    base = os.path.dirname(os.path.abspath(schema.ref_path(weight_path)))
    tgt = ref.get('target')
    strict_v2 = ref_schema == schema.GENREF_SCHEMA
    if strict_v2:
        if not schema.valid_genref_v2(ref):
            raise schema.ResumeError(10, f'[SAVE] committed generation reference is malformed or incomplete: {schema.ref_path(weight_path)} / مرجع الجيل تالف أو ناقص')
        if bstate != 'ok':
            raise schema.ResumeError(10, f'[SAVE] committed generation reference has no valid destination binding: {schema.binding_path(resume_path)} / ربط الوجهة مفقود')
        if not isinstance(tgt, dict) or not isinstance(tgt.get('weight'), str) or not tgt.get('weight') \
                or not isinstance(tgt.get('resume'), str) or not tgt.get('resume'):
            raise schema.ResumeError(10, f'[SAVE] committed generation reference lacks target binding: {schema.ref_path(weight_path)} / مرجع بلا ربط هدف')
    if isinstance(tgt, dict) and tgt.get('weight') is not None and tgt.get('resume') is not None:
        tw, tr = tgt.get('weight'), tgt.get('resume')
        if not isinstance(tw, str) or not tw or not isinstance(tr, str) or not tr:
            raise schema.ResumeError(10, f'[SAVE] committed generation target binding is malformed: {schema.ref_path(weight_path)} / ربط الهدف تالف')
        if os.path.isabs(tw) or os.path.isabs(tr):
            raise schema.ResumeError(10, f'[SAVE] committed generation target binding must be relative: {schema.ref_path(weight_path)} / ربط الهدف تالف')
        if not schema.paths_same(os.path.normpath(os.path.join(base, tw)), weight_path) or \
                not schema.paths_same(os.path.normpath(os.path.join(base, tr)), resume_path):
            raise schema.ResumeError(10, f'[SAVE] requested destinations ({weight_path}, {resume_path}) do not match the committed target of {schema.ref_path(weight_path)} / الوجهتان لا تطابقان الهدف الملتزم')
    elif tgt is not None and not allow_legacy_uncommitted:
        raise schema.ResumeError(10, f'[SAVE] committed generation target binding is malformed: {schema.ref_path(weight_path)} / ربط الهدف تالف')
    for key, req in (('weight', weight_path), ('resume', resume_path)):
        ent = ref.get(key)
        if not isinstance(ent, dict) or not isinstance(ent.get('relpath'), str) or not ent.get('relpath'):
            raise schema.ResumeError(10, f'[SAVE] committed generation reference is missing the {key} relpath: {schema.ref_path(weight_path)} / مرجع ناقص')
        member = os.path.normpath(os.path.join(base, ent['relpath']))
        if not schema.paths_same(os.path.dirname(member), os.path.dirname(os.path.abspath(req))):
            raise schema.ResumeError(10, f'[SAVE] committed {key} member directory does not match the requested destination directory / مجلد العضو لا يطابق الوجهة')
    return {'binding_state': bstate, 'binding': bind, 'ref_state': rstate, 'ref': ref}
