"""Shared paths and module lifecycle helpers for the P4 recovery tests.

The temporary root is created beneath this checkout with a unique task-owned
name and is removed only after the real out/ and checkpoints/ listings are
checked to be unchanged.
"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PY = sys.executable
PRETRAIN = os.path.join(ROOT, 'trainer', 'train_pretrain.py')
SFT = os.path.join(ROOT, 'trainer', 'train_full_sft.py')
TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
TOK_PATH = os.path.join(ROOT, 'model')
_REAL_OUT = os.path.join(ROOT, 'out')
_REAL_CKPT = os.path.join(ROOT, 'checkpoints')


def _listing(path):
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


def begin_module():
    tmp_root = tempfile.mkdtemp(prefix='.p4_recovery_tmp_', dir=ROOT)
    snap = {'out': _listing(_REAL_OUT), 'ckpt': _listing(_REAL_CKPT)}
    return tmp_root, snap


def end_module(tmp_root, snap):
    assert _listing(_REAL_OUT) == snap['out'], 'P4 tests wrote to real out/'
    assert _listing(_REAL_CKPT) == snap['ckpt'], 'P4 tests wrote to real checkpoints/'
    shutil.rmtree(tmp_root, ignore_errors=True)
