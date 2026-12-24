"""Tiny CPU fixtures and CLI argument builders for P4 recovery tests."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.recovery_support import TOK_JSON, TOK_PATH


def tiny_config():
    return WameedConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                        num_key_value_heads=2, vocab_size=64, use_moe=False)


def tiny_model(seed=3):
    torch.manual_seed(3)
    return WameedForCausalLM(tiny_config())


def fixture_meta(**over):
    m = {
        'stage': 'pretrain', 'save_weight': 't', 'hidden_size': 32, 'num_hidden_layers': 1,
        'use_moe': False, 'vocab_size': 64, 'num_attention_heads': 4, 'num_key_value_heads': 2,
        'max_seq_len': 16, 'epochs': 2, 'batch_size': 1, 'accumulation_steps': 1,
        'learning_rate': 1e-3, 'seed': 42, 'save_interval': 250, 'iters_per_epoch': 300,
        'total_steps': 600, 'session_id': 'sessA',
    }
    m.update(over)
    return m


def snapshot_dir(path):
    out = {}
    for base, _dirs, files in os.walk(path):
        for name in sorted(files):
            p = os.path.join(base, name)
            rel = os.path.relpath(p, path)
            with open(p, 'rb') as f:
                out[rel] = f.read()
    return out


def write_pretrain_data(path, n=4):
    with open(path, 'w', encoding='utf-8') as f:
        for i in range(n):
            f.write(json.dumps({'text': 'جملة اختبار رقم %d.' % (i + 1)}, ensure_ascii=False) + '\n')


def build_args(out_dir, ckp_dir, data_path, **over):
    d = {'tokenizer_json': TOK_JSON, 'tokenizer_path': TOK_PATH, 'device': 'cpu',
         'hidden_size': 384, 'num_hidden_layers': 1, 'max_seq_len': 16, 'batch_size': 1,
         'epochs': 2, 'accumulation_steps': 1, 'save_interval': 2, 'log_interval': 1,
         'from_weight': 'none', 'save_weight': 't', 'learning_rate': 0.0005, 'seed': 42,
         'save_dir': out_dir, 'resume_dir': ckp_dir, 'resume_dir_alias': None,
         'data_path': data_path}
    d.pop('resume_dir_alias')
    d.update(over)
    args = []
    for k, v in d.items():
        if v is None:
            continue
        args += ['--' + k, str(v)]
    return args


def make_fixture(tmp, step=250, session='sessA'):
    os.makedirs(os.path.join(tmp, 'out'), exist_ok=True)
    os.makedirs(os.path.join(tmp, 'ckp'), exist_ok=True)
    w = os.path.join(tmp, 'out', 't_32.pth')
    r = os.path.join(tmp, 'ckp', 't_32_resume.pth')
    meta = fixture_meta(session_id=session)
    model = tiny_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = sum((p * 0.0).sum() for p in model.parameters())
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    for st in opt.state.values():
        if isinstance(st, dict) and 'step' in st:
            st['step'] = torch.tensor(step)
    wobj, rdata = tu.make_pair_payloads(model, opt, None, 0, step, meta)
    gid, ref = tu.commit_generation(w, r, wobj, rdata)
    return w, r, meta, model, opt, gid, ref


def fresh_model_opt():
    m = tiny_model()
    o = torch.optim.AdamW(m.parameters(), lr=1e-3)
    return m, o
