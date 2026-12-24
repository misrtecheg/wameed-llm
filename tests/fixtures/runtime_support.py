"""Shared synthetic fixtures for P3 runtime resolution and client tests."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import shutil
import tempfile
from types import SimpleNamespace

import torch

import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM

MODEL_DIR = os.path.join(ROOT, 'model')
DOC_END = 0
TURN_END = 2
ORD_A = 111
ORD_B = 222

_REAL_OUT = os.path.join(ROOT, 'out')
_REAL_CKPT = os.path.join(ROOT, 'checkpoints')


def _listing(path):
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


def begin_module():
    tmp_root = tempfile.mkdtemp(prefix='.p3_tmp_', dir=ROOT)
    snap = {'out': _listing(_REAL_OUT), 'checkpoints': _listing(_REAL_CKPT)}
    return tmp_root, snap


def end_module(tmp_root, snap):
    assert _listing(_REAL_OUT) == snap['out'], 'test wrote to real out/'
    assert _listing(_REAL_CKPT) == snap['checkpoints'], 'test wrote to real checkpoints/'
    shutil.rmtree(tmp_root, ignore_errors=True)


def _tiny_config(vocab, hidden=16, layers=2, heads=2, kv=1):
    return WameedConfig(hidden_size=hidden, num_hidden_layers=layers,
                        num_attention_heads=heads, num_key_value_heads=kv,
                        vocab_size=vocab, use_moe=False)


def _build_tiny(vocab, hidden=16, layers=2, heads=2, kv=1):
    torch.manual_seed(0)
    return WameedForCausalLM(_tiny_config(vocab, hidden, layers, heads, kv))


def _run_meta(tok, hidden, layers, heads, kv, stage, E, B, identity=None, vocab=None):
    return {
        'stage': stage, 'save_weight': stage, 'hidden_size': hidden,
        'num_hidden_layers': layers, 'num_attention_heads': heads,
        'num_key_value_heads': kv, 'use_moe': False,
        'vocab_size': len(tok) if vocab is None else vocab,
        'epochs': E, 'iters_per_epoch': B, 'accumulation_steps': 1,
        'tokenizer_identity_sha256': identity if identity is not None else tu.tokenizer_identity(tok),
    }


def _make_verified(save_dir, weight, model, tok, stage='full_sft', E=2, B=5,
                   hidden=16, layers=2, heads=2, kv=1,
                   identity=None, vocab=None, meta_hidden=None):
    os.makedirs(save_dir, exist_ok=True)
    meta = _run_meta(tok, hidden, layers, heads, kv, stage, E, B, identity, vocab)
    if meta_hidden is not None:
        meta['hidden_size'] = meta_hidden
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
    wpath = tu.resolve_weight_path(save_dir, weight, hidden, False)
    rpath = wpath[:-4] + '_resume.pth'
    tu.atomic_torch_save(wobj, wpath)
    tu.atomic_torch_save(rdata, rpath)
    tu.publish_final_output(wpath, rpath, meta, stage, session_id='sess-test-1',
                            allow_legacy_uncommitted=True)
    return wpath, rpath, meta


def _publish_with_meta(save_dir, weight, model, meta, hidden):
    os.makedirs(save_dir, exist_ok=True)
    E, B = int(meta['epochs']), int(meta['iters_per_epoch'])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
    wpath = tu.resolve_weight_path(save_dir, weight, hidden, False)
    rpath = wpath[:-4] + '_resume.pth'
    tu.atomic_torch_save(wobj, wpath)
    tu.atomic_torch_save(rdata, rpath)
    tu.publish_final_output(wpath, rpath, meta, meta['stage'],
                            session_id=meta.get('session_id') or 'sess-agree',
                            allow_legacy_uncommitted=True)
    return wpath, rpath


def _scripted(vocab, script):
    """Real WameedForCausalLM whose forward emits deterministic scripted logits."""
    model = WameedForCausalLM(_tiny_config(vocab, hidden=16, layers=1, heads=2, kv=1))
    state = {'base': None, 'step': 0}

    def forward(input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kw):
        seq = input_ids.shape[1]
        if state['base'] is None or seq <= state['base']:
            state['base'] = seq
            state['step'] = 0
        logits = torch.zeros(input_ids.shape[0], seq, vocab)
        for b in range(input_ids.shape[0]):
            toks = script[b] if b < len(script) else script[0]
            t = toks[state['step']] if state['step'] < len(toks) else toks[-1]
            logits[b, -1, t] = 100.0
        state['step'] += 1
        return SimpleNamespace(logits=logits, past_key_values=None)

    model.forward = forward
    model.eval()
    return model


class _ListStreamer:
    def __init__(self):
        self.chunks = []
        self.ended = False

    def put(self, value):
        self.chunks.append(value)

    def end(self):
        self.ended = True
