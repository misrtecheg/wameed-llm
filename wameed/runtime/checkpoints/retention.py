"""Ownership-proven stale generation pruning for one checkpoint target pair.

Only staged generation files positively owned by the committed reference for
this exact target pair may be removed. Certified, current, preceding, foreign,
unowned and uncertainly-owned files are always retained; there is no
directory-wide cleanup.
"""
import json
import os

from wameed.runtime.checkpoints import schema


def prune_generations(weight_path, resume_path, keep_gid, keep_gids=(), owned_gids=None):
    """Remove ONLY stale staged generation files that this target positively owns:
    a gid is deletable only when it is listed in the committed reference's owned_gids
    list for THIS target pair. Filename shape alone never establishes ownership, so
    unowned/foreign files, sentinels, other targets (including overlapping prefixes),
    the current generation, the preceding recoverable pair and any generation referenced
    by a completion record are preserved. When ownership is uncertain files are retained.
    يحذف أجيال الهدف نفسه المؤكدة الملكية فقط بعد النشر الحالي."""
    if owned_gids is None:
        owned_gids = []
    owned_set = {g for g in owned_gids if isinstance(g, str) and g}
    if keep_gid not in owned_set:
        return  # ownership of the current generation is uncertain: delete nothing
    targets = []
    for p in (weight_path, resume_path):
        ap = os.path.abspath(p)
        d = os.path.dirname(ap)
        stem = os.path.basename(os.path.splitext(ap)[0])
        targets.append((d, stem))
    protected_gids = {keep_gid}
    for g in keep_gids:
        if g:
            protected_gids.add(g)
    protected_names = set()
    rec_p = schema.record_path(weight_path)
    if os.path.exists(rec_p):
        try:
            with open(rec_p, encoding='utf-8') as fh:
                rec = json.loads(fh.read())
            files = rec.get('files', {}) if isinstance(rec, dict) else {}
            for ent in files.values():
                if isinstance(ent, dict):
                    for key in ('path', 'relpath'):
                        v = ent.get(key)
                        if v:
                            protected_names.add(os.path.basename(v))
        except Exception:
            pass
    for d, stem in targets:
        prefix = stem + '.gen.'
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if not (n.startswith(prefix) and n.endswith('.pth')):
                continue
            if n in protected_names:
                continue
            gid = n[len(prefix):-4]
            if gid not in owned_set:
                continue  # ownership not proven for this target: retain
            if gid in protected_gids:
                continue
            try:
                os.remove(os.path.join(d, n))
            except OSError:
                pass
