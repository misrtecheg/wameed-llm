"""Shared constants and tiny synthetic fixtures for the P1 protection and resume tests."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trainer.trainer_utils as tu

PY = sys.executable
PRETRAIN = os.path.join(ROOT, 'trainer', 'train_pretrain.py')
SFT = os.path.join(ROOT, 'trainer', 'train_full_sft.py')
TOK_JSON = os.path.join(ROOT, 'dataset', 'wameed_tokenizer.json')
TOK_PATH = os.path.join(ROOT, 'model')

PRE_DEFAULTS = {'tokenizer_json': TOK_JSON, 'tokenizer_path': TOK_PATH, 'device': 'cpu',
                'hidden_size': 384, 'num_hidden_layers': 1, 'max_seq_len': 16, 'batch_size': 2,
                'epochs': 1, 'accumulation_steps': 1, 'save_interval': 1, 'log_interval': 1,
                'from_weight': 'none', 'save_weight': 't', 'learning_rate': 0.0005, 'seed': 42}
SFT_DEFAULTS = {'tokenizer_json': TOK_JSON, 'tokenizer_path': TOK_PATH, 'device': 'cpu',
                'hidden_size': 384, 'num_hidden_layers': 1, 'max_seq_len': 16, 'batch_size': 2,
                'epochs': 1, 'accumulation_steps': 1, 'save_interval': 1, 'log_interval': 1,
                'save_weight': 'sft', 'learning_rate': 0.00001, 'seed': 42}

# A pretrain runner that logs every committed generation and can hard-exit after N of them,
# so a genuine intermediate checkpoint is produced without ever editing a saved counter.
RUNNER = r'''
import os, sys, runpy
sys.path.insert(0, os.environ['P1_ROOT'])
import trainer.trainer_utils as tu
LOG = os.environ.get('P1_SAVE_LOG')
STOP = int(os.environ.get('P1_STOP_AFTER', '0') or '0')
_orig = tu.commit_generation
_n = [0]
def wrapped(weight_path, resume_path, weight_obj, resume_data, *a, **k):
    if LOG:
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write('%d,%d\n' % (int(resume_data['epoch']), int(resume_data['step'])))
    r = _orig(weight_path, resume_path, weight_obj, resume_data, *a, **k)
    _n[0] += 1
    if STOP and _n[0] >= STOP:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return r
tu.commit_generation = wrapped
runpy.run_path(os.environ['P1_TRAINER'], run_name='__main__')
'''


def build_args(out_dir, base_dir, resume_dir, data_path, defaults, **over):
    # Trainers' argparse uses underscore option names; do not dash-convert.
    d = dict(defaults)
    d['save_dir'] = out_dir
    if base_dir:
        d['base_dir'] = base_dir
    d['resume_dir'] = resume_dir
    d['data_path'] = data_path
    d.update(over)
    a = []
    for k, v in d.items():
        a += ['--' + k, str(v)]
    return a


def _env(tmp):
    env = dict(os.environ)
    env['WAMEED_P1_SANDBOX'] = tmp
    env['PYTHONIOENCODING'] = 'utf-8'
    return env


def run_trainer(script, tmp, args):
    os.makedirs(os.path.join(tmp, 'out'), exist_ok=True)
    os.makedirs(os.path.join(tmp, 'ckp'), exist_ok=True)
    p = subprocess.run([PY, '-B', script] + args, cwd=tmp, env=_env(tmp),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace', timeout=900)
    return p.returncode, p.stdout


def run_pretrain_logged(tmp, args, stop_after=0):
    """Run train_pretrain through the logging/stop runner; returns (rc, stdout, log_path)."""
    os.makedirs(os.path.join(tmp, 'out'), exist_ok=True)
    os.makedirs(os.path.join(tmp, 'ckp'), exist_ok=True)
    runner = os.path.join(tmp, '_p1_runner.py')
    with open(runner, 'w', encoding='utf-8') as f:
        f.write(RUNNER)
    log = os.path.join(tmp, 'saves.log')
    env = _env(tmp)
    env.update({'P1_ROOT': ROOT, 'P1_TRAINER': PRETRAIN, 'P1_SAVE_LOG': log,
                'P1_STOP_AFTER': str(stop_after)})
    p = subprocess.run([PY, '-B', runner] + args, cwd=tmp, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace', timeout=900)
    positions = []
    if os.path.exists(log):
        for line in open(log, encoding='utf-8'):
            line = line.strip()
            if line:
                e, s = line.split(',')
                positions.append((int(e), int(s)))
    return p.returncode, p.stdout, positions


def write_pretrain_data(path, n=6):
    with open(path, 'w', encoding='utf-8') as f:
        for i in range(n):
            f.write(json.dumps({'text': 'جملة اختبار حماية رقم %d.' % (i + 1)}, ensure_ascii=False) + '\n')


def write_sft_data(path):
    rows = [{'instruction': 'ما عاصمة مصر؟', 'response': 'القاهرة.'},
            {'instruction': 'كم يساوي اثنان زائد اثنان؟', 'response': 'أربعة.'},
            {'instruction': 'ما لون السماء؟', 'response': 'أزرق.'},
            {'instruction': 'What is two plus two?', 'response': 'Four.'}]
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def wpath(tmp, name, h=384, moe=''):
    return os.path.join(tmp, 'out', '%s_%d%s.pth' % (name, h, moe))


def rpath(tmp, name, h=384, moe=''):
    return os.path.join(tmp, 'ckp', '%s_%d%s_resume.pth' % (name, h, moe))


def sha(path):
    return tu.sha256_file(path)


def _meta(**over):
    m = {'stage': 'pretrain', 'save_weight': 't', 'hidden_size': 384, 'num_hidden_layers': 1,
         'use_moe': False, 'vocab_size': 8192, 'num_attention_heads': 8, 'num_key_value_heads': 4,
         'max_seq_len': 16, 'epochs': 1, 'batch_size': 2, 'accumulation_steps': 1,
         'learning_rate': 0.0005, 'seed': 42, 'save_interval': 1, 'iters_per_epoch': 3, 'total_steps': 3,
         'session_id': 's1'}
    m.update(over)
    return m


def _sync_ref_resume_meta(weight_path):
    """P4.0 fixture migration: modern references carry mandatory full digest/size, so a
    test that intentionally mutates a generation payload updates the reference metadata to
    keep exercising the deeper payload validation path instead of byte-integrity refusal."""
    rp = tu._ref_path(weight_path)
    ref = json.load(open(rp, encoding='utf-8'))
    base = os.path.dirname(os.path.abspath(rp))
    gr = os.path.normpath(os.path.join(base, ref['resume']['relpath']))
    ref['resume']['sha256'] = sha(gr)
    ref['resume']['bytes'] = os.path.getsize(gr)
    tu.write_atomic_text(rp, json.dumps(ref, ensure_ascii=False, indent=2))


def make_swapped_tokenizer_dir(dst):
    """Copy the runtime tokenizer dir and swap two non-added token IDs in place. Vocabulary
    size and the separate tokenizer_json file stay identical, but the mapping (and therefore
    encoding) genuinely changes. Returns (dir, tok_a, tok_b)."""
    shutil.copytree(TOK_PATH, dst)
    tj = os.path.join(dst, 'tokenizer.json')
    data = json.load(open(tj, encoding='utf-8'))
    vocab = data['model']['vocab']
    added_ids = {int(a['id']) for a in data.get('added_tokens', [])}
    items = sorted(((t, i) for t, i in vocab.items() if i not in added_ids), key=lambda x: x[1])
    (t1, i1), (t2, i2) = items[0], items[1]
    vocab[t1], vocab[t2] = i2, i1
    with open(tj, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    return dst, t1, t2

P1_RUNNER = os.path.join(ROOT, 'trainer', 'test_p1_protections.py')
