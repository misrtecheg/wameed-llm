"""Checkpoint pair, committed-load and completion-record binding validation.

Owns verification of one immutable (FP16 weight, FP32 resume) generation,
validation of a loaded committed pair against its reference before application,
and the pure record/artifact binding checks. All checks raise the shared typed
``ResumeError`` (or return typed refusal reasons) without mutating checkpoints
or live training state.
"""
import os

import torch

from wameed.storage.integrity import sha256_file
from wameed.runtime.checkpoints import ownership, reader, schema


def assert_pair_consistent(weight_file, resume_file):
    """Require the FP16 export and FP32 resume to be one immutable generation:
    expected dtypes (weight float16, resume model float32), matching keys and shapes,
    finite values in BOTH representations and exact FP32->FP16 conversion equality.
    An FP32 value whose FP16 export overflows to infinity is therefore rejected before
    any pointer or record publication. رتبط تصدير FP16 بحالة نقطة الاستئناف."""
    w = torch.load(weight_file, map_location='cpu', weights_only=True)
    ck = torch.load(resume_file, map_location='cpu', weights_only=True)
    if not isinstance(w, dict) or not isinstance(ck, dict):
        raise schema.ResumeError(10, '[SAVE] pair payload is not a dict / الحمولة ليست قاموسًا')
    m = ck.get('model')
    if not isinstance(m, dict):
        raise schema.ResumeError(10, '[SAVE] resume carries no model state / لا توجد حالة نموذج')
    if set(w.keys()) != set(m.keys()):
        raise schema.ResumeError(10, '[SAVE] weight/resume key mismatch / اختلاف مفاتيح الحالة')
    for k, v in m.items():
        t = w[k]
        if not torch.is_tensor(v) or not torch.is_tensor(t):
            raise schema.ResumeError(10, f'[SAVE] non-tensor entry on {k} / مدخل ليس موترًا')
        if tuple(t.shape) != tuple(v.shape):
            raise schema.ResumeError(10, f'[SAVE] shape mismatch on {k} / اختلاف الأشكال')
        if v.dtype != torch.float32:
            raise schema.ResumeError(10, f'[SAVE] resume model dtype on {k} is {v.dtype}, expected float32 / نوع موتر الاستئناف غير متوقع')
        if t.dtype != torch.float16:
            raise schema.ResumeError(10, f'[SAVE] weight export dtype on {k} is {t.dtype}, expected float16 / نوع التصدير غير متوقع')
        if not bool(torch.isfinite(v).all()):
            raise schema.ResumeError(10, f'[SAVE] non-finite checkpoint value in {k} / قيم غير منتهية')
        if not bool(torch.isfinite(t).all()):
            raise schema.ResumeError(10, f'[SAVE] non-finite FP16 export value in {k} (possible overflow) / قيم تصدير غير منتهية')
        if not torch.equal(t, v.to(torch.float16)):
            raise schema.ResumeError(10, f'[SAVE] FP16 export != resume model on {k} / عدم تطابق التحويل')
    return True


def validate_committed_loaded(ref, canonical_weight, canonical_resume, w_act, r_act, ckp,
                              allow_legacy=False):
    """Validate the SELECTED bytes and payload of a loaded checkpoint against the committed
    reference before any model/optimizer state is applied: member paths, generation id,
    sha256/size, destination binding, payload generation/session/position and target paths.
    Returns True; raises ResumeError(10) on any mismatch."""
    if not isinstance(ckp, dict):
        raise schema.ResumeError(10, '[RESUME] loaded checkpoint payload is not a dict / حمولة الاستئناف غير صالحة')
    if ref is None:
        if not allow_legacy:
            raise schema.ResumeError(10, '[RESUME] uncommitted canonical checkpoint has no committed generation reference / استئناف غير ملتزم')
        if not schema.paths_same(w_act, canonical_weight) or not schema.paths_same(r_act, canonical_resume):
            raise schema.ResumeError(10, '[RESUME] legacy selected paths do not match the canonical destinations / مسارات قديمة غير مطابقة')
        return True
    if not isinstance(ref, dict):
        raise schema.ResumeError(10, '[RESUME] committed generation reference is invalid / مرجع الجيل غير صالح')
    ref_schema = ref.get('schema')
    strict_v2 = ref_schema == schema.GENREF_SCHEMA
    if ref_schema == schema.GENREF_LEGACY_SCHEMA:
        if not allow_legacy:
            raise schema.ResumeError(10, '[RESUME] legacy v1 generation reference requires the explicit legacy path / مرجع قديم يحتاج مسارًا صريحًا')
    elif ref_schema != schema.GENREF_SCHEMA:
        raise schema.ResumeError(10, '[RESUME] unknown committed generation reference schema / مخطط مرجع غير معروف')
    if strict_v2 and not schema.valid_genref_v2(ref):
        raise schema.ResumeError(10, '[RESUME] committed generation reference is malformed or incomplete / مرجع الجيل تالف أو ناقص')
    gid = ref.get('gid')
    if not isinstance(gid, str) or not gid:
        raise schema.ResumeError(10, '[RESUME] committed generation reference has no generation id / مرجع بلا معرّف جيل')
    base = os.path.dirname(os.path.abspath(schema.ref_path(canonical_weight)))
    for key, canon, act in (('weight', canonical_weight, w_act), ('resume', canonical_resume, r_act)):
        ent = ref.get(key)
        if not isinstance(ent, dict) or not isinstance(ent.get('relpath'), str) or not ent.get('relpath'):
            raise schema.ResumeError(10, f'[RESUME] committed reference is missing the {key} entry / مرجع ناقص')
        member = os.path.normpath(os.path.join(base, ent['relpath']))
        if not schema.paths_same(member, act):
            raise schema.ResumeError(10, f'[RESUME] selected {key} path does not match the committed generation record / المسار المختار لا يطابق الجيل')
        expected = os.path.join(os.path.dirname(os.path.abspath(canon)),
                                f'{os.path.splitext(os.path.basename(canon))[0]}.gen.{gid}.pth')
        if not schema.paths_same(act, expected):
            raise schema.ResumeError(10, f'[RESUME] selected {key} file does not match generation id {gid} / ملف الجيل لا يطابق المعرّف')
        if not os.path.exists(act):
            raise schema.ResumeError(10, f'[RESUME] selected {key} file is missing: {act} / ملف مفقود')
        if strict_v2:
            reader.read_verified_member_bytes(act, ent, key)
        else:
            if ent.get('sha256') is not None and sha256_file(act) != ent.get('sha256'):
                raise schema.ResumeError(10, f'[RESUME] selected {key} bytes changed versus committed generation (sha256 mismatch) / تغيّرت بايتات الجيل')
            if ent.get('bytes') is not None and os.path.getsize(act) != ent.get('bytes'):
                raise schema.ResumeError(10, f'[RESUME] selected {key} size changed versus committed generation / تغيّر حجم الجيل')
    require_pb = strict_v2 and not allow_legacy
    if require_pb:
        try:
            ownership.check_destination_targets(canonical_weight, canonical_resume)
        except schema.ResumeError as exc:
            raise schema.ResumeError(10, exc.msg)
        bstate, _bind = ownership.load_binding_readonly(canonical_resume)
        if bstate != 'ok':
            raise schema.ResumeError(10, f'[RESUME] destination binding is missing/invalid for {canonical_resume} / ربط الوجهة مفقود')
    pb = ckp.get('_wameed_binding')
    if pb is not None:
        if not isinstance(pb, dict) or pb.get('schema') != schema.PAYLOADBIND_SCHEMA:
            raise schema.ResumeError(10, '[RESUME] payload generation binding is malformed / ربط حمولة الجيل تالف')
        if pb.get('gid') != gid:
            raise schema.ResumeError(10, f'[RESUME] payload belongs to generation {pb.get("gid")!r}, not {gid!r} / حمولة الجيل لا تطابق المرجع')
        if schema.is_int(ckp.get('epoch')) and schema.is_int(ckp.get('step')):
            if pb.get('epoch') != int(ckp['epoch']) or pb.get('step') != int(ckp['step']):
                raise schema.ResumeError(10, '[RESUME] payload binding position does not match checkpoint counters / موضع ربط الحمولة لا يطابق')
        rdir = os.path.dirname(os.path.abspath(r_act))
        pwt, prt = pb.get('weight_target'), pb.get('resume_target')
        if not isinstance(pwt, str) or not pwt or os.path.isabs(pwt) \
                or not isinstance(prt, str) or not prt or os.path.isabs(prt):
            raise schema.ResumeError(10, '[RESUME] payload binding target paths are malformed / مسارات ربط الحمولة تالفة')
        if not schema.paths_same(os.path.normpath(os.path.join(rdir, pwt)), canonical_weight) or \
                not schema.paths_same(os.path.normpath(os.path.join(rdir, prt)), canonical_resume):
            raise schema.ResumeError(10, '[RESUME] payload is bound to different output destinations / حمولة الجيل مرتبطة بوجهة أخرى')
        rmeta = ckp.get('run_meta') if isinstance(ckp.get('run_meta'), dict) else {}
        sess = pb.get('session_id')
        if require_pb and (not isinstance(sess, str) or not sess.strip()):
            raise schema.ResumeError(10, '[RESUME] payload binding lacks a nonempty session owner / جلسة ربط الحمولة مفقودة')
        if sess is not None and rmeta.get('session_id') is not None and sess != rmeta.get('session_id'):
            raise schema.ResumeError(10, '[RESUME] payload binding session does not match checkpoint session / جلسة ربط الحمولة لا تطابق')
    elif require_pb:
        raise schema.ResumeError(10, '[RESUME] committed generation payload lacks its binding record / الحمولة تفتقد ربط الجيل')
    owner = ref.get('owner_session')
    rmeta = ckp.get('run_meta') if isinstance(ckp.get('run_meta'), dict) else {}
    if strict_v2:
        saved_session = rmeta.get('session_id')
        if not isinstance(saved_session, str) or not saved_session.strip():
            raise schema.ResumeError(10, '[RESUME] saved checkpoint lacks a nonempty session owner / جلسة الحمولة مفقودة')
        if owner != saved_session:
            raise schema.ResumeError(10, f'[RESUME] committed owner {owner!r} != saved session {saved_session!r} / مالك الجيل لا يطابق الجلسة')
    elif isinstance(owner, str) and owner and rmeta.get('session_id') is not None \
            and owner != rmeta.get('session_id'):
        raise schema.ResumeError(10, f'[RESUME] committed owner {owner!r} != saved session {rmeta.get("session_id")!r} / مالك الجيل لا يطابق الجلسة')
    pos = ref.get('position')
    if strict_v2:
        if not schema.valid_ref_position(pos):
            raise schema.ResumeError(10, '[RESUME] committed generation reference lacks a typed position / موضع الجيل غير صالح')
        if not schema.is_int(ckp.get('epoch')) or not schema.is_int(ckp.get('step')):
            raise schema.ResumeError(10, '[RESUME] checkpoint counters are not typed ints / عدّادات الحمولة غير صالحة')
        if (pos['epoch'], pos['step']) != (int(ckp['epoch']), int(ckp['step'])):
            raise schema.ResumeError(10, f'[RESUME] committed position {pos} does not match checkpoint counters / موضع الجيل لا يطابق')
    elif isinstance(pos, dict) and schema.is_int(pos.get('epoch')) and schema.is_int(pos.get('step')) \
            and schema.is_int(ckp.get('epoch')) and schema.is_int(ckp.get('step')):
        if (int(pos['epoch']), int(pos['step'])) != (int(ckp['epoch']), int(ckp['step'])):
            raise schema.ResumeError(10, f'[RESUME] committed position {pos} does not match checkpoint counters / موضع الجيل لا يطابق')
    return True


def record_files_entry(path, root):
    return {'path': os.path.abspath(path),
            'relpath': os.path.relpath(os.path.abspath(path), root),
            'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}


def resolve_entry(ent, root):
    """Resolve a record entry ONLY from its recorded location: the stored relpath
    relative to the inspected artifact root (relocatable) or, for old records without a
    relpath, the stored absolute path. A caller-supplied canonical/alias path is never
    consulted, so a mutable alias can never stand in for the certified generation."""
    if not isinstance(ent, dict):
        return None
    rel = ent.get('relpath')
    if isinstance(rel, str) and rel:
        cand = os.path.normpath(os.path.join(os.path.abspath(root), rel))
        return cand if os.path.exists(cand) else None
    absp = ent.get('path')
    if isinstance(absp, str) and absp:
        return absp if os.path.exists(absp) else None
    return None


def entry_matches(ent, root):
    target = resolve_entry(ent, root)
    if target is None:
        return False, None
    if sha256_file(target) != ent.get('sha256') or os.path.getsize(target) != ent.get('bytes'):
        return False, target
    return True, target


def validate_record_binding(record, ckp, w_act, r_act, inspected_weight_path=None):
    """Bind the record to the real checkpoint payload and terminal counters. Returns
    (ok, reason). Rejects altered metadata/session/stage/position/generation/target."""
    if not isinstance(ckp, dict):
        return False, 'resume payload is not a dict'
    rmeta = ckp.get('run_meta')
    if not isinstance(rmeta, dict):
        return False, 'checkpoint run_meta is missing or not a dict'
    rec_meta = record.get('run_meta')
    if not isinstance(rec_meta, dict) or rec_meta != rmeta:
        return False, 'record metadata differs from committed checkpoint metadata'
    if not schema.is_int(ckp.get('epoch')) or not schema.is_int(ckp.get('step')):
        return False, 'checkpoint epoch/step are not plain ints'
    E, B = rmeta.get('epochs'), rmeta.get('iters_per_epoch')
    if not schema.is_int(E) or not schema.is_int(B) or E <= 0 or B <= 0:
        return False, 'checkpoint plan counters (epochs/iters) are missing or invalid'
    e, st = int(ckp['epoch']), int(ckp['step'])
    if not (e == E - 1 and st == B):
        return False, f'checkpoint position (epoch={e}, step={st}) is not terminal for plan {E}x{B}'
    pos = record.get('final_position')
    if not isinstance(pos, dict) or pos.get('epoch') != e or pos.get('step') != st \
            or isinstance(pos.get('epoch'), bool) or isinstance(pos.get('step'), bool):
        return False, 'record final_position does not match checkpoint counters'
    if 'stage' in rmeta and record.get('stage') != rmeta.get('stage'):
        return False, f'record stage {record.get("stage")!r} != checkpoint stage {rmeta.get("stage")!r}'
    sid = rmeta.get('session_id')
    if isinstance(sid, str) and sid and record.get('session_id') != sid:
        return False, 'record session_id does not match checkpoint session metadata'
    gen = record.get('generation')
    if not isinstance(gen, dict):
        return False, 'completion record lacks generation binding'
    gid = gen.get('gid')
    if gid is not None and (not isinstance(gid, str) or not gid):
        return False, 'completion record generation id is invalid'
    files = record.get('files') or {}
    w_rel = (files.get('weight') or {}).get('relpath') if isinstance(files.get('weight'), dict) else None
    r_rel = (files.get('resume') or {}).get('relpath') if isinstance(files.get('resume'), dict) else None
    if gen.get('weight_relpath') != w_rel or gen.get('resume_relpath') != r_rel:
        return False, 'record generation binding does not match recorded artifact relpaths'
    if gid is not None:
        tag = '.gen.' + gid + '.'
        if tag not in os.path.basename(w_act) or tag not in os.path.basename(r_act):
            return False, 'record generation id does not match bound artifact filenames'
    tgt = record.get('target')
    if not isinstance(tgt, dict) or not isinstance(tgt.get('weight'), str) or not tgt.get('weight'):
        return False, 'completion record lacks target binding'
    if inspected_weight_path is not None and \
            os.path.basename(os.path.abspath(inspected_weight_path)) != tgt.get('weight'):
        return False, 'completion record target does not match inspected weight path'
    return True, 'bound to checkpoint metadata and terminal counters'
