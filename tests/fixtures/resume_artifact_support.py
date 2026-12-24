"""Artifact, status comparison and log segmentation helpers for resume tests."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import io
import re

import torch
import trainer.trainer_utils as tu
from tests.fixtures.resume_session_support import read_lines


def parse_segments(rdir):
    segs = []
    cur = None
    for line in read_lines(rdir):
        m = re.match(r'^\[SESSION\] attempt=(\S+) resume=(True|False)\b', line.strip())
        if m:
            cur = {'attempt': m.group(1), 'resume': m.group(2) == 'True', 'lines': []}
            segs.append(cur)
        elif cur is not None:
            cur['lines'].append(line)
    return segs


def epoch_sig(lines):
    out = []
    for line in lines:
        s = line.strip()
        if s.startswith('Epoch:['):
            out.append(s.split(', epoch_time:')[0])
    return out

def state_diff(a, b, path='state'):
    """Return None when two deterministic snapshots are identical, else a path string."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return path + ' tensor/non-tensor'
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape) or not torch.equal(a, b):
            return path + ' tensor value/dtype/shape differs'
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return '%s keys differ: %s' % (path, sorted(set(a.keys()) ^ set(b.keys()), key=str))
        for key in a.keys():
            d = state_diff(a[key], b[key], '%s.%s' % (path, key))
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return path + ' length differs'
        for i, (x, y) in enumerate(zip(a, b)):
            d = state_diff(x, y, '%s[%d]' % (path, i))
            if d:
                return d
        return None
    if a != b:
        return '%s differs: %r != %r' % (path, a, b)
    return None

def output_paths(rdir, run):
    opts = run.get('trainer_options') or {}
    save_dir = os.path.join(rdir, 'exports')
    resume_dir = os.path.join(rdir, 'checkpoints')
    weight = tu.resolve_weight_path(save_dir, opts.get('save_weight'),
                                    opts.get('hidden_size'), bool(opts.get('use_moe')))
    resume = tu.resolve_resume_path(resume_dir, opts.get('save_weight'),
                                    opts.get('hidden_size'), bool(opts.get('use_moe')))
    return weight, resume


def load_payload(rdir, run):
    weight, resume = output_paths(rdir, run)
    w_act, r_act, ref = tu.resolve_committed(weight, resume)
    raw = tu.read_verified_member_bytes(r_act, ref['resume'], 'resume') \
        if isinstance(ref, dict) and ref.get('schema') == 'wameed.genref.v2' else None
    if raw is not None:
        payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    else:
        payload = torch.load(r_act, map_location='cpu', weights_only=True)
    return {'payload': payload, 'ref': ref, 'weight': weight, 'resume': resume,
            'w_act': w_act, 'r_act': r_act}
