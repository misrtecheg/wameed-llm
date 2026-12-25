"""Shared fixtures for the review-correction regression suites."""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, 'trainer')
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedConfig, WameedForCausalLM

PY = sys.executable
MODEL_DIR = os.path.join(ROOT, 'model')
_REAL_OUT = os.path.join(ROOT, 'out')
_REAL_CKPT = os.path.join(ROOT, 'checkpoints')


def _listing(path):
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


def make_review_root(prefix):
    return tempfile.mkdtemp(prefix=prefix, dir=ROOT)


def snapshot_real_dirs():
    return {'out': _listing(_REAL_OUT), 'checkpoints': _listing(_REAL_CKPT)}


def finish_review_root(root, snap):
    try:
        assert _listing(_REAL_OUT) == snap['out'], 'test wrote to real out/'
        assert _listing(_REAL_CKPT) == snap['checkpoints'], 'test wrote to real checkpoints/'
    finally:
        if root:
            shutil.rmtree(root, ignore_errors=True)


def tiny_model(seed, hidden=32, layers=1, heads=4, kv=2, vocab=64):
    torch.manual_seed(seed)
    cfg = WameedConfig(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                       num_key_value_heads=kv, vocab_size=vocab, use_moe=False)
    return WameedForCausalLM(cfg)


def tiny_meta(stage='pretrain', session_id='sessA', E=1, B=2, hidden=32, vocab=64,
              layers=1, heads=4, kv=2, weight='w'):
    return {
        'stage': stage, 'save_weight': weight, 'hidden_size': hidden,
        'num_hidden_layers': layers, 'use_moe': False, 'vocab_size': vocab,
        'num_attention_heads': heads, 'num_key_value_heads': kv, 'max_seq_len': 16,
        'epochs': E, 'batch_size': 1, 'accumulation_steps': 1, 'learning_rate': 1e-3,
        'seed': 42, 'save_interval': 1, 'iters_per_epoch': B, 'total_steps': E * B,
        'session_id': session_id,
    }


def build_pair(seed, meta, step=None):
    model = tiny_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                       heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'],
                       vocab=meta['vocab_size'])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    if step is None:
        step = int(meta['iters_per_epoch'])
    return tu.make_pair_payloads(model, opt, None, 0, step, meta)


def sha(path):
    return tu.sha256_file(path)


def ref_paths(wpath):
    ref = json.loads(open(tu._ref_path(wpath), encoding='utf-8').read())
    base = os.path.dirname(os.path.abspath(tu._ref_path(wpath)))
    return (os.path.join(base, ref['weight']['relpath']),
            os.path.join(base, ref['resume']['relpath']), ref)


def publish_pair(tmp, weight, session, stage='pretrain', seed=1, E=1, B=2, hidden=32):
    meta = tiny_meta(stage=stage, session_id=session, E=E, B=B, hidden=hidden, weight=weight)
    wpath = os.path.join(tmp, 'out', '%s_%d.pth' % (weight, hidden))
    rpath = os.path.join(tmp, 'ckp', '%s_%d_resume.pth' % (weight, hidden))
    wobj, rdata = build_pair(seed, meta)
    tu.commit_generation(wpath, rpath, wobj, rdata)
    tu.publish_final_output(wpath, rpath, meta, stage=stage, session_id=session)
    return wpath, rpath, meta, wobj


_RT = {}


def real_tok():
    if 'tok' not in _RT:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        _RT['tok'] = tok
        _RT['vocab'] = len(tok)
        _RT['ident'] = tu.tokenizer_identity(tok)
    return _RT['tok'], _RT['vocab'], _RT['ident']


def rt_model(seed, hidden=16, layers=1, heads=2, kv=1, vocab=None):
    _tok, v, _ident = real_tok()
    vocab = v if vocab is None else vocab
    torch.manual_seed(seed)
    cfg = WameedConfig(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                       num_key_value_heads=kv, vocab_size=vocab, use_moe=False)
    return WameedForCausalLM(cfg)


def rt_meta(stage='pretrain', session='sessA', E=6, B=1250, hidden=16, layers=1, heads=2, kv=1,
            weight='pretrain_real', vocab=None):
    _tok, v, ident = real_tok()
    return {'stage': stage, 'save_weight': weight, 'hidden_size': hidden,
            'num_hidden_layers': layers, 'use_moe': False,
            'vocab_size': v if vocab is None else vocab,
            'num_attention_heads': heads, 'num_key_value_heads': kv, 'max_seq_len': 340,
            'dtype': 'fp32', 'epochs': E, 'batch_size': 1, 'accumulation_steps': 1,
            'learning_rate': 1e-3, 'seed': 42, 'save_interval': 1,
            'iters_per_epoch': B, 'total_steps': E * B, 'session_id': session,
            'tokenizer_identity_sha256': ident}


def rt_pair(seed, meta, epoch, step):
    model = rt_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                     heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'])
    opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
    attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                           meta['accumulation_steps'], step)
    for p in model.parameters():
        opt.state[p] = {'step': torch.tensor(float(attempts)),
                        'exp_avg': torch.zeros_like(p),
                        'exp_avg_sq': torch.zeros_like(p)}
    return tu.make_pair_payloads(model, opt, None, epoch, step, meta), model


def rt_paths(tmp, weight, hidden=16):
    return (os.path.join(tmp, 'out', '%s_%d.pth' % (weight, hidden)),
            os.path.join(tmp, 'ckp', '%s_%d_resume.pth' % (weight, hidden)))


def rec_weight_path(wpath, record):
    root = os.path.join(os.path.dirname(os.path.abspath(wpath)), '')
    return os.path.join(root, record['files']['weight']['relpath'])


def rec_resume_path(wpath, record):
    root = os.path.join(os.path.dirname(os.path.abspath(wpath)), '')
    return os.path.join(root, record['files']['resume']['relpath'])


def rec_gid(record):
    gen = record.get('generation')
    if isinstance(gen, dict) and gen.get('gid'):
        return gen['gid']
    import re as _re
    m = _re.search(r'\.gen\.([0-9a-f]+)\.pth$', record['files']['weight'].get('relpath', ''))
    return m.group(1) if m else None


I3_TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
I3_PRETRAIN = os.path.join(ROOT, 'trainer', 'train_pretrain.py')
I3_SFT = os.path.join(ROOT, 'trainer', 'train_full_sft.py')


def i3_meta(**over):
    meta = {
        'stage': 'pretrain', 'save_weight': 'pretrain_real', 'hidden_size': 32,
        'num_hidden_layers': 1, 'use_moe': False, 'vocab_size': 64,
        'num_attention_heads': 4, 'num_key_value_heads': 2, 'max_seq_len': 16,
        'dtype': 'bfloat16', 'epochs': 1, 'batch_size': 1, 'accumulation_steps': 1,
        'learning_rate': 1e-3, 'warmup_ratio': 0.0, 'grad_clip': 1.0, 'seed': 42,
        'save_interval': 1, 'iters_per_epoch': 2, 'total_steps': 2, 'session_id': 'sessA',
        'tokenizer_identity_sha256': 'a' * 64, 'tokenizer_json_sha256': 'b' * 64,
        'data_sha256': 'c' * 64, 'data_lines': 5,
        'base_weight_sha256': 'd' * 64, 'from_weight': 'pretrain_real',
        'allow_legacy_base': False,
    }
    meta.update(over)
    return meta


def i3_model(meta, seed=1, freeze_first=False):
    torch.manual_seed(seed)
    cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                       num_attention_heads=meta['num_attention_heads'],
                       num_key_value_heads=meta['num_key_value_heads'],
                       vocab_size=meta['vocab_size'], use_moe=bool(meta['use_moe']))
    model = WameedForCausalLM(cfg)
    if freeze_first:
        next(model.parameters()).requires_grad_(False)
    return model


def i3_fresh(meta, seed=7, freeze_first=False):
    model = i3_model(meta, seed=seed, freeze_first=freeze_first)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=meta['learning_rate'])
    return model, opt


def i3_payload(meta, seed=1, epoch=0, step=None, attempts=None, scaler_state=None,
               freeze_first=False, opt=None, model=None, stateless_ids=()):
    if step is None:
        step = meta['iters_per_epoch']
    if model is None:
        model = i3_model(meta, seed=seed, freeze_first=freeze_first)
    if opt is None:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=meta['learning_rate'])
    if attempts is None:
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
    stateless = {int(x) for x in stateless_ids}
    seen = set()
    oid = 0
    for g in opt.param_groups:
        for p in g['params']:
            if id(p) in seen:
                continue
            seen.add(id(p))
            cur = oid
            oid += 1
            if cur in stateless:
                continue
            opt.state[p] = {'step': torch.tensor(float(attempts)),
                            'exp_avg': torch.zeros_like(p),
                            'exp_avg_sq': torch.full_like(p, 0.25)}
    payload = tu.make_pair_payloads(model, opt, None, epoch, step, dict(meta))[1]
    payload['scaler'] = scaler_state
    return payload, model, opt


I3_VALID_SCALER = {'scale': 65536.0, 'growth_factor': 2.0, 'backoff_factor': 0.5,
                   'growth_interval': 2000, '_growth_tracker': 0}

I3_RUNNER = r'''
import os, sys, json, runpy
sys.path.insert(0, os.environ['I3_ROOT'])
import torch
import model.model_wameed as mw
_OrigConfig = mw.WameedConfig
class _DropoutConfig(_OrigConfig):
    def __init__(self, *a, **k):
        k.setdefault('dropout', 0.15)
        super().__init__(*a, **k)
mw.WameedConfig = _DropoutConfig
import trainer.trainer_utils as tu
LOG = os.environ.get('I3_EVENT_LOG')
def _ev(kind, *vals):
    if LOG:
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps([kind] + list(vals)) + '\n')
_orig_lr = tu.get_lr
def _lr(*a, **k):
    r = _orig_lr(*a, **k)
    _ev('lr', int(a[0]) if a else None, float(r))
    return r
tu.get_lr = _lr
try:
    import dataset.lm_dataset as lmd
    _orig_get = lmd.PretrainDataset.__getitem__
    def _get(self, idx):
        _ev('sample', int(idx))
        return _orig_get(self, idx)
    lmd.PretrainDataset.__getitem__ = _get
except Exception:
    pass
_orig_step = torch.optim.AdamW.step
def _step(self, *a, **k):
    first = None
    for g in self.param_groups:
        if g.get('params'):
            first = (g['params'][0].detach().clone(), float(g.get('lr', 0.0)))
            break
    r = _orig_step(self, *a, **k)
    changed = False
    if first is not None:
        p = self.param_groups[0]['params'][0].detach()
        changed = not torch.equal(first[0], p)
    _ev('update', first[1] if first is not None else None, bool(changed))
    return r
torch.optim.AdamW.step = _step
_orig_commit = tu.commit_generation
_n = [0]
STOP = int(os.environ.get('I3_STOP_AFTER', '0') or '0')
def _commit(*a, **k):
    r = _orig_commit(*a, **k)
    _n[0] += 1
    if STOP and _n[0] >= STOP:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return r
tu.commit_generation = _commit
runpy.run_path(os.environ['I3_TRAINER'], run_name='__main__')
'''


I4_TOK_JSON = os.path.join(MODEL_DIR, 'tokenizer.json')
I4_TOK_CONFIG = os.path.join(MODEL_DIR, 'tokenizer_config.json')


def i4_old_fingerprint(tokenizer):
    """Exact snapshot of the pre-correction-4 fingerprint algorithm (historical digest)."""
    import hashlib as _hashlib
    payload = {'class': type(tokenizer).__name__}
    payload['vocab'] = {str(k): int(v) for k, v in tokenizer.get_vocab().items()}
    payload['added'] = sorted(str(t) for t in tokenizer.get_added_vocab().keys())
    specials = {}
    for a in tu.SPECIAL_TOKEN_ATTRS:
        v = getattr(tokenizer, a, None)
        if v is None:
            continue
        specials[a] = sorted(str(x) for x in v) if isinstance(v, (list, tuple, set)) else str(v)
    payload['special'] = specials
    payload['chat_template'] = getattr(tokenizer, 'chat_template', None)
    try:
        fast = getattr(tokenizer, '_tokenizer', None)
        payload['serialized'] = fast.save() if hasattr(fast, 'save') else None
    except Exception:
        payload['serialized'] = None
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return _hashlib.sha256(blob.encode('utf-8')).hexdigest()


def i4_make_tokenizer_variant(dst, kind):
    """Copy the repository tokenizer into a task-owned directory and change only:
    'merges' removes one real BPE merge; 'normalizer' adds a Replace normalizer.
    Vocabulary and token IDs stay identical while tokenization genuinely changes."""
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(I4_TOK_JSON, os.path.join(dst, 'tokenizer.json'))
    shutil.copy2(I4_TOK_CONFIG, os.path.join(dst, 'tokenizer_config.json'))
    with open(os.path.join(dst, 'tokenizer.json'), encoding='utf-8') as f:
        data = json.load(f)
    if kind == 'merges':
        merges = data['model']['merges']
        vocab = data['model']['vocab']
        drop = None
        for i, m in enumerate(merges):
            joined = ''.join(m) if isinstance(m, (list, tuple)) else str(m).replace(' ', '', 1)
            if joined in vocab:
                drop = i
                break
        if drop is None:
            raise AssertionError('no merge candidate found in repository tokenizer')
        del merges[drop]
    elif kind == 'normalizer':
        data['normalizer'] = {'type': 'Replace', 'pattern': {'String': 'مصر'}, 'content': 'تونس'}
    else:
        raise ValueError(kind)
    with open(os.path.join(dst, 'tokenizer.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    return dst


class _I4TokProxy:
    def __init__(self, base, **over):
        self.__dict__['_base'] = base
        for k, v in over.items():
            self.__dict__[k] = v

    def __getattr__(self, name):
        return getattr(self.__dict__['_base'], name)

    def __len__(self):
        return len(self.__dict__['_base'])


class _I4StaticBackend:
    def __init__(self, blob):
        self.blob = blob

    def to_str(self):
        return self.blob


class _I4Backend:
    def __init__(self, mode):
        self.mode = mode

    def to_str(self):
        if self.mode == 'raise':
            raise RuntimeError('injected to_str failure')
        if self.mode == 'badjson':
            return '{not-json'
        if self.mode == 'none':
            return None
        if self.mode == 'empty':
            return '   '
        if self.mode == 'emptyobj':
            return '{}'
        if self.mode == 'list':
            return '[]'
        return '{"model": {"type": "BPE"}, "normalizer": null}'


class _I4NoToStrBackend:
    def save(self, *a, **k):
        raise TypeError('save() needs a path like tokenizers.Tokenizer.save')


I10_RUNNER = r'''
import os, sys, runpy
sys.path.insert(0, os.environ['I10_ROOT'])
if os.environ.get('I10_DROPOUT') == '1':
    import model.model_wameed as mw
    _OrigConfig = mw.WameedConfig
    class _DropoutConfig(_OrigConfig):
        def __init__(self, *a, **k):
            k.setdefault('dropout', 0.15)
            super().__init__(*a, **k)
    mw.WameedConfig = _DropoutConfig
import torch
import trainer.trainer_utils as tu
if os.environ.get('I10_BAD_SAVE') == '1':
    _orig_make = tu.make_pair_payloads
    def _bad_make(model, optimizer, scaler, epoch, step, run_meta, wandb=None):
        wobj, rdata = _orig_make(model, optimizer, scaler, epoch, step, run_meta, wandb=wandb)
        key = sorted(rdata['model'].keys())[0]
        rdata['model'][key] = torch.full_like(rdata['model'][key].float(), 70000.0)
        wobj[key] = rdata['model'][key].half()
        return wobj, rdata
    tu.make_pair_payloads = _bad_make
_orig_commit = tu.commit_generation
_n = [0]
STOP = int(os.environ.get('I10_STOP_AFTER', '0') or '0')
def _commit(*a, **k):
    r = _orig_commit(*a, **k)
    _n[0] += 1
    if STOP and _n[0] >= STOP:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return r
tu.commit_generation = _commit
runpy.run_path(os.environ['I10_TRAINER'], run_name='__main__')
'''
