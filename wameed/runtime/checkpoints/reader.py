"""Read-only checkpoint selection, generation resolution and verified byte reads.

``CheckpointReader`` resolves the authoritative committed pair without publishing,
pruning or mutating live state: it validates destination bindings and generation
references, resolves only committed generation members and reads artifact bytes
once against their mandatory digest/size metadata. ``VerifiedSelection`` is the
immutable, hash-pinned pair handed to loading so a later pointer switch or alias
rewrite cannot swap what is loaded.
"""
import hashlib
import io
import json
import os

import torch

from wameed.storage.integrity import sha256_file
from wameed.runtime.checkpoints import ownership, schema


class VerifiedSelection:
    """Immutable, hash-pinned selection of ONE certified (weight, resume) pair.

    Produced by inspect_completion_record after validating the record's bindings to
    the real checkpoint metadata and terminal counters. Paths, sizes, SHA-256 digests,
    generation id, record and run metadata are frozen at validation time. Loading
    re-checks BOTH artifacts byte-for-byte against the pinned digests and deserialises
    only from those verified bytes, so a later pointer switch, canonical alias rewrite
    or metadata edit can never swap what is loaded.
    اختيار غير قابل للتغيير لجيل موثّق واحد مع تثبيت البصمات والبيانات الوصفية."""
    __slots__ = ('_weight_path', '_resume_path', '_weight_sha256', '_resume_sha256',
                 '_weight_bytes', '_resume_bytes', '_record_json', '_run_meta_json',
                 '_gid', '_frozen')

    def __init__(self, weight_path, resume_path, weight_sha256, resume_sha256,
                 weight_bytes, resume_bytes, record, run_meta, gid=None):
        object.__setattr__(self, '_weight_path', os.path.abspath(weight_path))
        object.__setattr__(self, '_resume_path', os.path.abspath(resume_path))
        object.__setattr__(self, '_weight_sha256', str(weight_sha256))
        object.__setattr__(self, '_resume_sha256', str(resume_sha256))
        object.__setattr__(self, '_weight_bytes', int(weight_bytes))
        object.__setattr__(self, '_resume_bytes', int(resume_bytes))
        object.__setattr__(self, '_record_json', json.dumps(record, sort_keys=True, ensure_ascii=False, default=str))
        object.__setattr__(self, '_run_meta_json', json.dumps(run_meta, sort_keys=True, ensure_ascii=False, default=str))
        object.__setattr__(self, '_gid', gid)
        object.__setattr__(self, '_frozen', True)

    def __setattr__(self, name, value):
        raise AttributeError('VerifiedSelection is immutable')

    def __delattr__(self, name):
        raise AttributeError('VerifiedSelection is immutable')

    @property
    def weight_path(self):
        return self._weight_path

    @property
    def resume_path(self):
        return self._resume_path

    @property
    def weight_sha256(self):
        return self._weight_sha256

    @property
    def resume_sha256(self):
        return self._resume_sha256

    @property
    def weight_bytes(self):
        return self._weight_bytes

    @property
    def resume_bytes(self):
        return self._resume_bytes

    @property
    def gid(self):
        return self._gid

    @property
    def record(self):
        return json.loads(self._record_json)

    @property
    def run_meta(self):
        return json.loads(self._run_meta_json)

    def _read_pinned(self, path, sha, size, label):
        try:
            with open(path, 'rb') as fh:
                data = fh.read()
        except OSError as exc:
            raise schema.ResumeError(10, f'[VERIFY] certified {label} disappeared after verification: {path} ({type(exc).__name__}) / اختفى الملف الموثّق')
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise schema.ResumeError(10, f'[VERIFY] certified {label} changed after verification: {path} / تغيّر الملف الموثّق')
        return data

    def verify_unchanged(self):
        """Re-hash BOTH bound artifacts; raise code 10 on any missing/changed byte."""
        for path, sha, size, label in (
                (self._weight_path, self._weight_sha256, self._weight_bytes, 'weight artifact'),
                (self._resume_path, self._resume_sha256, self._resume_bytes, 'resume artifact')):
            if not os.path.exists(path):
                raise schema.ResumeError(10, f'[VERIFY] certified {label} disappeared after verification: {path} / اختفى الملف الموثّق')
            if os.path.getsize(path) != size or sha256_file(path) != sha:
                raise schema.ResumeError(10, f'[VERIFY] certified {label} changed after verification: {path} / تغيّر الملف الموثّق')
        return True

    def load_weight(self):
        """Verify BOTH artifacts are unchanged, then deserialise the weight from the
        exact verified bytes (never reopening a mutable alias or current pointer)."""
        self._read_pinned(self._resume_path, self._resume_sha256, self._resume_bytes, 'resume artifact')
        data = self._read_pinned(self._weight_path, self._weight_sha256, self._weight_bytes, 'weight artifact')
        try:
            return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        except Exception as exc:
            raise schema.ResumeError(10, f'[VERIFY] certified weight payload unreadable: {type(exc).__name__}: {exc} / تعذّر قراءة الوزن الموثّق')

    def load_resume(self):
        """Verify BOTH artifacts are unchanged, then deserialise the resume payload from
        the exact verified bytes."""
        self._read_pinned(self._weight_path, self._weight_sha256, self._weight_bytes, 'weight artifact')
        data = self._read_pinned(self._resume_path, self._resume_sha256, self._resume_bytes, 'resume artifact')
        try:
            return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        except Exception as exc:
            raise schema.ResumeError(10, f'[VERIFY] certified resume payload unreadable: {type(exc).__name__}: {exc} / تعذّر قراءة الاستئناف الموثّق')

    def __repr__(self):
        return 'VerifiedSelection(weight_path=%r, resume_path=%r, gid=%r, weight_sha256=%r)' % (
            self._weight_path, self._resume_path, self._gid, self._weight_sha256)


class CheckpointReader:
    """Read-only reader for committed checkpoint generations and verified bytes.

    Every failure is a hard typed refusal: malformed bindings/references, target
    mismatches, missing members, unbound canonical resumes, changed bytes and
    generation/destination mismatches never silently fall back to stale aliases.
    The reader never publishes, prunes or mutates live training state.
    """
    def read_verified_member_bytes(self, path, ent, key='artifact'):
        """Read an artifact once and prove its size and full SHA-256 against the mandatory
        reference metadata. Returns the verified bytes so deserialization never re-reads a
        mutable file. / قراءة وحدة التحقق مرة واحدة وإعادة البايتات الموثقة."""
        if not isinstance(ent, dict) or not schema.valid_sha256(ent.get('sha256')) or not schema.valid_size(ent.get('bytes')):
            raise schema.ResumeError(10, f'[SAVE] committed reference {key} entry lacks a valid full digest/size / مرجع بلا بصمة أو حجم صالح')
        if not os.path.exists(path):
            raise schema.ResumeError(10, f'[SAVE] committed {key} member is missing: {path} / عضو مرجع مفقود')
        try:
            with open(path, 'rb') as fh:
                data = fh.read()
        except OSError as exc:
            raise schema.ResumeError(10, f'[SAVE] committed {key} member cannot be read: {path}: {exc} / تعذّر قراءة عضو المرجع')
        if len(data) != ent['bytes']:
            raise schema.ResumeError(10, f'[SAVE] committed {key} bytes changed versus committed generation (size mismatch) / تغيّر حجم الجيل')
        if hashlib.sha256(data).hexdigest() != ent['sha256']:
            raise schema.ResumeError(10, f'[SAVE] committed {key} bytes changed versus committed generation (sha256 mismatch) / تغيّرت بايتات الجيل')
        return data

    def resolve_committed(self, weight_path, resume_path, allow_legacy_uncommitted=False):
        """Return the authoritative committed (weight, resume) paths. The destination binding
        and generation reference are authoritative: a malformed binding/reference, a target
        mismatch, a missing member or an unbound canonical resume is a hard refusal (never a
        silent fallback). Only genuinely absent state with no bound destination falls back to
        canonical names (so strict resume reports a missing checkpoint), and uncommitted/legacy
        inputs require the explicit legacy compatibility path.
        إرجاع ملفات الجيل المنشور؛ الربط والمرجع حاسمان ولا يوجد رجوع صامت."""
        ck = ownership.check_destination_targets(
            weight_path, resume_path, allow_legacy_uncommitted=allow_legacy_uncommitted)
        rstate = ck['ref_state']
        bstate = ck['binding_state']
        if rstate == 'absent':
            if bstate == 'ok':
                raise schema.ResumeError(10, f'[SAVE] committed generation reference is missing for bound destination {schema.ref_path(weight_path)}; refusing stale aliases / مرجع مفقود لوجهة مرتبطة')
            if os.path.exists(resume_path):
                if not allow_legacy_uncommitted:
                    raise schema.ResumeError(10, f'[SAVE] uncommitted canonical resume {resume_path} has no destination binding or committed reference; use the explicit legacy path / استئناف غير ملتزم يحتاج مسارًا قديمًا صريحًا')
                return weight_path, resume_path, None
            return weight_path, resume_path, None
        ref = ck['ref']
        ref_schema = ref.get('schema')
        if ref_schema == schema.GENREF_LEGACY_SCHEMA and not allow_legacy_uncommitted:
            raise schema.ResumeError(10, f'[SAVE] legacy v1 generation reference requires the explicit legacy compatibility path: {schema.ref_path(weight_path)} / مرجع قديم يحتاج مسارًا صريحًا')
        gid = ref.get('gid')
        if not isinstance(gid, str) or not gid:
            raise schema.ResumeError(10, f'[SAVE] committed generation reference has no generation id: {schema.ref_path(weight_path)} / مرجع بلا معرّف جيل')
        base = os.path.dirname(os.path.abspath(schema.ref_path(weight_path)))
        w = os.path.normpath(os.path.join(base, ref['weight']['relpath']))
        r = os.path.normpath(os.path.join(base, ref['resume']['relpath']))
        if not os.path.exists(w) or not os.path.exists(r):
            raise schema.ResumeError(10, f'[SAVE] committed generation reference points to missing member(s): {w} / {r} / عضو مرجع مفقود')
        expected_w = os.path.join(os.path.dirname(os.path.abspath(weight_path)),
                                  f'{os.path.splitext(os.path.basename(weight_path))[0]}.gen.{gid}.pth')
        expected_r = os.path.join(os.path.dirname(os.path.abspath(resume_path)),
                                  f'{os.path.splitext(os.path.basename(resume_path))[0]}.gen.{gid}.pth')
        if not schema.paths_same(w, expected_w) or not schema.paths_same(r, expected_r):
            raise schema.ResumeError(10, f'[SAVE] committed generation members do not match generation id {gid} and requested destinations: {w} / {r} / أعضاء الجيل لا تطابق المعرّف والوجهة')
        if ref_schema == schema.GENREF_SCHEMA and not allow_legacy_uncommitted and bstate != 'ok':
            raise schema.ResumeError(10, f'[SAVE] committed generation reference has no valid destination binding: {schema.binding_path(resume_path)} / ربط الوجهة مفقود')
        if ref_schema == schema.GENREF_SCHEMA:
            self.read_verified_member_bytes(w, ref['weight'], 'weight')
            self.read_verified_member_bytes(r, ref['resume'], 'resume')
        return w, r, ref


def read_verified_member_bytes(path, ent, key='artifact'):
    return CheckpointReader().read_verified_member_bytes(path, ent, key=key)


def resolve_committed(weight_path, resume_path, allow_legacy_uncommitted=False):
    return CheckpointReader().resolve_committed(
        weight_path, resume_path, allow_legacy_uncommitted=allow_legacy_uncommitted)
