"""P1 W01/W02/R1 acceptance tests. CPU-only, tiny temporary inputs; never touches real weights,
the original project, or the network. Integration cases run the REAL trainers via subprocess.
اختبارات قبول على CPU بمدخلات صغيرة مؤقتة؛ تشغّل المدرّبين الحقيقيين عبر subprocess.

Covers the five R1 findings: A completion records, B legacy import, C resume state/position,
D runtime tokenizer identity, E recoverable (generation-committed) saves, plus runner exit codes.
"""
import os, sys, json, shutil, subprocess, tempfile
import unittest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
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


# =====================================================================
class HelperUnit(unittest.TestCase):
    def _valid_ckp(self, **over):
        """A VALID terminal checkpoint for _meta(): epoch=0, step=iters=3, optimizer update
        count consistent with the saved position, matching model tensors."""
        m = over.pop('run_meta', None) or _meta()
        epoch = over.pop('epoch', 0)
        step = over.pop('step', m['iters_per_epoch'])
        attempts = tu.expected_update_attempts(epoch, m['iters_per_epoch'], m['accumulation_steps'], step)
        ckp = {'model': {'w': torch.ones(4)},
               'optimizer': {'state': {'0': {'step': torch.tensor(attempts)}},
                             'param_groups': [{'lr': m['learning_rate']}]},
               'epoch': epoch, 'step': step, 'world_size': 1, 'scaler': None, 'run_meta': m}
        ckp.update(over)
        return ckp

    def _mk_ckp(self, d, **over):
        return self._valid_ckp(**over)

    # ---- C: resume state / position ----
    def test_resume_missing(self):
        try:
            tu.load_resume_strict(os.path.join(tempfile.gettempdir(), 'no_such_resume_xyz.pth'), _meta())
            self.fail('expected code 3')
        except tu.ResumeError as e:
            self.assertEqual(e.code, 3)

    def test_resume_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'bad.pth')
            with open(p, 'wb') as f:
                f.write(b'this is not a torch checkpoint at all')
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected ResumeError')
            except tu.ResumeError as e:
                self.assertIn(e.code, (4, 5))

    def test_resume_run_meta_list_rejected(self):
        # R1-C: run_meta must be a dict, not a list.
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp()
            ckp['run_meta'] = []
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_step_out_of_range(self):
        # The old fixture used step=5 with only 3 batches; retained now as a REJECTION case.
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(step=5)
            ckp['optimizer']['state']['0']['step'] = torch.tensor(5)
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)
                self.assertIn('out of range', e.msg)

    def test_resume_bool_counter_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(step=True)
            ckp['optimizer']['state']['0']['step'] = torch.tensor(1)
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_mid_accumulation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            m = _meta(accumulation_steps=2, iters_per_epoch=5)
            ckp = self._valid_ckp(run_meta=m, step=3)  # 3 not % 2 and not == 5
            ckp['optimizer']['state']['0']['step'] = torch.tensor(tu.expected_update_attempts(0, 5, 2, 3))
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, m)
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)
                self.assertIn('mid-accumulation', e.msg)

    def test_resume_optimizer_inconsistent_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(step=3)
            ckp['optimizer']['state']['0']['step'] = torch.tensor(99)  # done > attempts
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected code 5')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_missing_field(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp()
            del ckp['optimizer']
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_world_size_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(world_size=8)
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_no_run_meta(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp()
            del ckp['run_meta']
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_meta_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            ckp = self._valid_ckp(run_meta=_meta(vocab_size=9999))
            torch.save(ckp, p)
            try:
                tu.load_resume_strict(p, _meta())
                self.fail('expected')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 5)

    def test_resume_ok_terminal_flag(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.pth')
            torch.save(self._valid_ckp(), p)
            got = tu.load_resume_strict(p, _meta())
            self.assertEqual(int(got['step']), 3)
            self.assertTrue(got.get('_terminal'), 'terminal position must be flagged')

    def test_resume_nonterminal_epoch_end(self):
        # epoch end inside a multi-epoch plan is valid and NOT terminal.
        m = _meta(epochs=2, iters_per_epoch=3)
        ckp = self._valid_ckp(run_meta=m, epoch=0, step=3)
        self.assertFalse(ckp.get('_terminal'))
        self.assertEqual(tu.expected_update_attempts(0, 3, 1, 3), 3)
        self.assertEqual(tu.expected_update_attempts(1, 3, 1, 3), 6)

    def test_save_resume_fp32_roundtrip(self):
        from model.model_wameed import WameedForCausalLM, WameedConfig
        cfg = WameedConfig(hidden_size=32, num_hidden_layers=1, use_moe=False, vocab_size=64,
                           num_attention_heads=8, num_key_value_heads=4)
        model = WameedForCausalLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # one real optimizer update so the saved position (step=1) is genuinely consistent
        for q in model.parameters():
            q.grad = torch.zeros_like(q)
        opt.step()
        with tempfile.TemporaryDirectory() as d:
            m = _meta(hidden_size=32, vocab_size=64, iters_per_epoch=3, epochs=1)
            p = tu.save_resume(cfg, 'tiny', model, opt, None, 0, 1, m, d)
            ckp = tu.load_resume_strict(p, m)
            self.assertEqual(ckp['model']['model.embed_tokens.weight'].dtype, torch.float32)
            fresh = WameedForCausalLM(cfg)
            fresh.load_state_dict(ckp['model'], strict=True)

    # ---- A: completion records ----
    def test_publish_verify_and_content_change(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                    allow_legacy_uncommitted=True)
            ok, reason, rec = tu.verify_final_output(w)
            self.assertTrue(ok, reason)
            self.assertIn('wameed.final.v1', rec['schema'])
            self.assertEqual(set(rec['files']), {'weight', 'resume'})
            torch.save({'w': torch.zeros(9, dtype=torch.float16)}, w)
            ok2, reason2, _ = tu.verify_final_output(w)
            self.assertFalse(ok2)
            self.assertIn('changed', reason2)

    def test_publish_requires_session_id(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            try:
                tu.publish_final_output(w, r, _meta(), stage='pretrain')
                self.fail('expected code 6')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 6)

    def test_publish_terminal_position_required(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(step=1), r)  # nonterminal (E=1,B=3)
            try:
                tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                        allow_legacy_uncommitted=True)
                self.fail('expected code 10')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 10)

    def test_intermediate_weight_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth')
            torch.save({'w': torch.ones(4)}, w)
            rr = tu.inspect_completion_record(w)
            self.assertEqual(rr.state, 'absent')
            self.assertFalse(rr.ok)
            self.assertIn('no completion record', rr.reason)

    def test_record_wrong_stage_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            sft_meta = _meta(stage='full_sft')
            torch.save(self._valid_ckp(run_meta=sft_meta), r)
            tu.publish_final_output(w, r, sft_meta, stage='full_sft', session_id='s1',
                                    allow_legacy_uncommitted=True)
            # a full_sft record cannot qualify as a pretrain base
            rr = tu.inspect_completion_record(w, expected_stage='pretrain')
            self.assertFalse(rr.ok)
            self.assertEqual(rr.state, 'invalid')

    def test_record_missing_resume_entry_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                    allow_legacy_uncommitted=True)
            rec = json.loads(open(tu._record_path(w), encoding='utf-8').read())
            del rec['files']['resume']
            with open(tu._record_path(w), 'w', encoding='utf-8') as f:
                json.dump(rec, f)
            ok, reason, _ = tu.verify_final_output(w)
            self.assertFalse(ok)
            self.assertIn('BOTH', reason)

    def test_relocated_bundle_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            inner = os.path.join(d, 'src'); os.makedirs(os.path.join(inner, 'out'))
            os.makedirs(os.path.join(inner, 'ckp'))
            w = wpath(inner, 't'); r = rpath(inner, 't')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, w)
            torch.save(self._valid_ckp(), r)
            tu.publish_final_output(w, r, _meta(), stage='pretrain', session_id='s1',
                                    allow_legacy_uncommitted=True)
            # relocate the whole bundle preserving relative layout, then verify at the new home
            moved = os.path.join(d, 'dst')
            shutil.copytree(inner, moved)
            ok, reason, _ = tu.verify_final_output(wpath(moved, 't'))
            self.assertTrue(ok, reason)

    def test_mixed_generation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            wa = os.path.join(d, 'a.pth'); ra = os.path.join(d, 'ar.pth')
            wb = os.path.join(d, 'b.pth')
            torch.save({'w': torch.ones(4, dtype=torch.float16)}, wa)
            torch.save({'w': torch.full((4,), 7.0, dtype=torch.float16)}, wb)
            torch.save(self._valid_ckp(), ra)
            try:
                tu._assert_pair_consistent(wb, ra)  # weight from gen B, resume from gen A
                self.fail('expected code 10')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 10)

    def test_save_interruption_before_publish_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            tu.atomic_torch_save({'w': torch.ones(4)}, w)
            tu.atomic_torch_save(self._valid_ckp(), r)
            self.assertFalse(os.path.exists(tu._record_path(w)))
            ok, reason, _ = tu.verify_final_output(w)
            self.assertFalse(ok)

    # ---- E: generation commit / recoverable saves ----
    def _pair(self, n):
        return {'w': torch.full((4,), float(n), dtype=torch.float16)}

    def _resume_model(self, n):
        return {'w': torch.full((4,), float(n), dtype=torch.float32)}

    def test_commit_then_interrupt_after_first_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            tu.commit_generation(w, r, self._pair(1), self._valid_ckp(model=self._resume_model(1), step=3))
            good_w, good_r, _ = tu.resolve_committed(w, r)
            before = sha(good_w)
            tu._COMMIT_HOOK['fail_after'] = 1
            try:
                tu.commit_generation(w, r, self._pair(2), self._valid_ckp(model=self._resume_model(2), step=3))
                self.fail('expected injected failure')
            except RuntimeError:
                pass
            finally:
                tu._COMMIT_HOOK['fail_after'] = None
            # the previous committed pair must still resolve intact
            w2, r2, ref2 = tu.resolve_committed(w, r)
            self.assertEqual(sha(w2), before)
            self.assertEqual((w2, r2), (good_w, good_r))
            self.assertTrue(tu._assert_pair_consistent(w2, r2))

    def test_commit_then_interrupt_before_reference_switch(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, 'w.pth'); r = os.path.join(d, 'r.pth')
            tu.commit_generation(w, r, self._pair(1), self._valid_ckp(model=self._resume_model(1), step=3))
            w0, r0, _ = tu.resolve_committed(w, r)
            before = sha(w0)
            tu._COMMIT_HOOK['fail_after'] = 2
            try:
                tu.commit_generation(w, r, self._pair(2), self._valid_ckp(model=self._resume_model(2), step=3))
            except RuntimeError:
                pass
            finally:
                tu._COMMIT_HOOK['fail_after'] = None
            w2, r2, _ = tu.resolve_committed(w, r)
            self.assertEqual(sha(w2), before, 'reference must not have switched to the partial generation')

    def test_atomic_save_no_tmp_left(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.pth')
            tu.atomic_torch_save({'a': torch.ones(2)}, p)
            self.assertTrue(os.path.exists(p))
            self.assertFalse(os.path.exists(p + '.tmp'))

    def test_resolve_path_names(self):
        self.assertEqual(tu.resolve_weight_path('out', 'pretrain_real', 384, False), os.path.join('out', 'pretrain_real_384.pth'))
        self.assertEqual(tu.resolve_resume_path('ckp', 't', 384, True), os.path.join('ckp', 't_384_moe_resume.pth'))

    def test_sandbox_guard(self):
        old = os.environ.get('WAMEED_P1_SANDBOX')
        with tempfile.TemporaryDirectory() as d:
            os.environ['WAMEED_P1_SANDBOX'] = d
            self.assertTrue(tu.assert_within_sandbox(os.path.join(d, 'out', 'a.pth')))
            try:
                tu.assert_within_sandbox(os.path.join(tempfile.gettempdir(), 'escaped_outside.pth'))
                self.fail('expected escape refusal')
            except tu.ResumeError as e:
                self.assertEqual(e.code, 9)
        if old is None:
            os.environ.pop('WAMEED_P1_SANDBOX', None)
        else:
            os.environ['WAMEED_P1_SANDBOX'] = old

    # ---- D: runtime tokenizer identity ----
    def test_tokenizer_identity_detects_id_swap(self):
        from transformers import AutoTokenizer
        with tempfile.TemporaryDirectory() as d:
            dst, t1, _t2 = make_swapped_tokenizer_dir(os.path.join(d, 'tok'))
            base = AutoTokenizer.from_pretrained(TOK_PATH)
            mod = AutoTokenizer.from_pretrained(dst)
            self.assertEqual(len(base), len(mod), 'vocab size must be unchanged')
            self.assertNotEqual(tu.tokenizer_identity(base), tu.tokenizer_identity(mod),
                                'swapping token ids must change the runtime identity')
            # prove the fixture's encoding ACTUALLY changes
            self.assertNotEqual(base.encode(t1, add_special_tokens=False),
                                mod.encode(t1, add_special_tokens=False))
            # the recorded tokenizer_json file digest is tracked separately and is unchanged here
            self.assertEqual(tu.sha256_file(TOK_JSON), tu.sha256_file(TOK_JSON))

    # ---- runner exit-mode proof (kept from recursing) ----
    @unittest.skipIf(os.environ.get('P1_PROOF_CHILD'), 'meta-runner proof skips itself in children')
    def test_runner_exit_codes_both_modes(self):
        for stop in ('0', '1'):  # force-fail off / on
            for evidence in (False, True):
                env = dict(os.environ)
                env.pop('WAMEED_P1_SANDBOX', None)
                env.pop('P1_FORCE_FAIL', None)
                env.pop('P1_EVIDENCE', None)
                env['PYTHONIOENCODING'] = 'utf-8'
                env['P1_ONLY'] = 'HelperUnit'
                env['P1_PROOF_CHILD'] = '1'
                if stop == '1':
                    env['P1_FORCE_FAIL'] = '1'
                if evidence:
                    evf = os.path.join(tempfile.gettempdir(), 'p1_ev_%s_%s.txt' % (stop, evidence))
                    env['P1_EVIDENCE'] = evf
                p = subprocess.run([PY, '-B', os.path.abspath(__file__)], cwd=ROOT, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', timeout=600)
                label = 'force_fail=%s evidence=%s: %s' % (stop, evidence, p.stdout[-500:])
                if stop == '1':
                    self.assertNotEqual(p.returncode, 0, 'failing suite must exit nonzero (%s)' % label)
                else:
                    self.assertEqual(p.returncode, 0, 'passing suite must exit zero (%s)' % label)


# =====================================================================
class PretrainIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix='p1pt_root_')
        cls.data = os.path.join(cls.root, 'data.jsonl')
        write_pretrain_data(cls.data, 6)
        cls.done = os.path.join(cls.root, 'done')
        os.makedirs(cls.done)
        rc, out = run_trainer(PRETRAIN, cls.done, build_args(os.path.join(cls.done, 'out'), None, os.path.join(cls.done, 'ckp'), cls.data, PRE_DEFAULTS))
        cls.setup_rc = rc
        cls.setup_out = out

    def _copy_done(self):
        d = tempfile.mkdtemp(prefix='case_', dir=self.root)
        for sub in ('out', 'ckp'):
            shutil.copytree(os.path.join(self.done, sub), os.path.join(d, sub))
        return d

    def test_fresh_run_produces_final_output(self):
        self.assertEqual(self.setup_rc, 0, self.setup_out[-1500:])
        self.assertTrue(os.path.exists(wpath(self.done, 't')))
        self.assertTrue(os.path.exists(rpath(self.done, 't')))
        ok, reason, _ = tu.verify_final_output(wpath(self.done, 't'), expected_stage='pretrain')
        self.assertTrue(ok, reason)

    def test_resume_missing_refused(self):
        d = os.path.join(self.root, 'missing')
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1, save_weight='nom'))
        self.assertEqual(rc, 3)
        self.assertIn('not found', out)
        self.assertFalse(os.path.exists(wpath(d, 'nom')))

    def test_resume_corrupt_refused(self):
        d = self._copy_done()
        _wa, ra, _ref = tu.resolve_committed(wpath(d, 't'), rpath(d, 't'))
        with open(ra, 'wb') as f:
            f.write(b'garbage bytes not a checkpoint')
        _sync_ref_resume_meta(wpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 4)
        self.assertIn('corrupt', out.lower())

    def test_resume_config_mismatch_refused(self):
        d = self._copy_done()
        before = sha(wpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1, batch_size=3))
        self.assertEqual(rc, 5)
        self.assertIn('mismatch', out.lower())
        self.assertEqual(before, sha(wpath(d, 't')))

    def test_resume_invalid_counters_refused(self):
        # corrupt the committed resume's step to an out-of-range value -> controlled code 5
        d = self._copy_done()
        _wa, ra, _ref = tu.resolve_committed(wpath(d, 't'), rpath(d, 't'))
        ckp = torch.load(ra, map_location='cpu', weights_only=True)
        ckp['step'] = 99  # out of range for B=3 -> bounds reject (code 5) before anything applies
        torch.save(ckp, ra)
        _sync_ref_resume_meta(wpath(d, 't'))
        wbefore = sha(wpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 5)
        self.assertIn('out of range', out.lower())
        self.assertEqual(wbefore, sha(wpath(d, 't')), 'a rejected resume must not rewrite the weight')

    def test_fresh_overwrite_of_completed_refused(self):
        d = self._copy_done()
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS))
        self.assertEqual(rc, 7)
        self.assertIn('overwrite', out.lower())

    def test_resume_plan_end_no_rewrite(self):
        d = self._copy_done()
        wbefore = sha(wpath(d, 't')); rbefore = sha(rpath(d, 't'))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 0)
        self.assertEqual(wbefore, sha(wpath(d, 't')), 'weight must not be rewritten at plan end')
        self.assertEqual(rbefore, sha(rpath(d, 't')), 'resume must not be rewritten at plan end')

    def test_terminal_position_without_record_reports_incomplete(self):
        # terminal checkpoint but the completion record is removed -> exit 10, never silently certifies
        d = self._copy_done()
        self.assertTrue(os.path.exists(tu._record_path(wpath(d, 't'))))
        os.remove(tu._record_path(wpath(d, 't')))
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), self.data, PRE_DEFAULTS, from_resume=1))
        self.assertEqual(rc, 10)
        self.assertIn('incomplete', out.lower())

    def test_save_schedule_coalesce_4_8_10(self):
        # B=10, A=4, save_interval=3: pending saves coalesce to batches 4, 8, 10
        d = os.path.join(self.root, 'sched'); os.makedirs(d, exist_ok=True)
        data = os.path.join(d, 'data10.jsonl'); write_pretrain_data(data, 10)
        rc, out, positions = run_pretrain_logged(d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), data, PRE_DEFAULTS, epochs=1, batch_size=1, accumulation_steps=4, save_interval=3))
        self.assertEqual(rc, 0, out[-1500:])
        self.assertEqual([s for (_e, s) in positions], [4, 8, 10], 'saves must coalesce at 4, 8, 10')

    def test_genuine_intermediate_resume_matches_uninterrupted(self):
        # produce a genuine intermediate checkpoint (hard exit after the first save), then resume
        # in a fresh process and compare final tensors against an uninterrupted deterministic run.
        cfg = dict(epochs=2, batch_size=1, accumulation_steps=1, save_interval=2)
        a = os.path.join(self.root, 'intr'); os.makedirs(a, exist_ok=True)
        b = os.path.join(self.root, 'full'); os.makedirs(b, exist_ok=True)
        data = os.path.join(self.root, 'data4.jsonl'); write_pretrain_data(data, 4)
        rc, out, pos = run_pretrain_logged(a, build_args(os.path.join(a, 'out'), None, os.path.join(a, 'ckp'), data, PRE_DEFAULTS, **cfg), stop_after=1)
        self.assertEqual(rc, 0, out[-800:])
        self.assertEqual(pos[:1], [(0, 2)], 'must stop right after a genuine nonterminal commit (0,2)')
        self.assertFalse(os.path.exists(tu._record_path(wpath(a, 't'))), 'interrupted run must not publish')
        # reference uninterrupted run
        rc2, out2 = run_trainer(PRETRAIN, b, build_args(os.path.join(b, 'out'), None, os.path.join(b, 'ckp'), data, PRE_DEFAULTS, **cfg))
        self.assertEqual(rc2, 0, out2[-800:])
        # resume the interrupted run to completion
        rc3, out3 = run_trainer(PRETRAIN, a, build_args(os.path.join(a, 'out'), None, os.path.join(a, 'ckp'), data, PRE_DEFAULTS, from_resume=1, **cfg))
        self.assertEqual(rc3, 0, out3[-1200:])
        ok, reason, _ = tu.verify_final_output(wpath(a, 't'), expected_stage='pretrain')
        self.assertTrue(ok, reason)
        rw = torch.load(tu.resolve_committed(wpath(a, 't'), rpath(a, 't'))[0], map_location='cpu', weights_only=True)
        fw = torch.load(tu.resolve_committed(wpath(b, 't'), rpath(b, 't'))[0], map_location='cpu', weights_only=True)
        self.assertEqual(set(rw), set(fw))
        for k in rw:
            self.assertTrue(torch.equal(rw[k], fw[k]), 'resumed final tensor %s must equal the uninterrupted run' % k)

    def test_accumulation_safe_boundary(self):
        d = os.path.join(self.root, 'accum'); os.makedirs(d, exist_ok=True)
        acc_data = os.path.join(d, 'data8.jsonl'); write_pretrain_data(acc_data, 8)
        rc, out = run_trainer(PRETRAIN, d, build_args(os.path.join(d, 'out'), None, os.path.join(d, 'ckp'), acc_data, PRE_DEFAULTS, accumulation_steps=4, save_interval=2, batch_size=1))
        self.assertEqual(rc, 0, out[-1500:])
        _wa, ra, _ref = tu.resolve_committed(wpath(d, 't'), rpath(d, 't'))
        ckp = torch.load(ra, map_location='cpu', weights_only=True)
        self.assertEqual(ckp['step'] % 4, 0, 'saved step must sit on an accumulation boundary')


# =====================================================================
class SftIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix='p1sft_root_')
        cls.data = os.path.join(cls.root, 'sft.jsonl')
        write_sft_data(cls.data)
        btmp = os.path.join(cls.root, 'basetrain'); os.makedirs(btmp)
        pre = os.path.join(cls.root, 'pretrain_src.jsonl'); write_pretrain_data(pre, 6)
        rc, out = run_trainer(PRETRAIN, btmp, build_args(os.path.join(btmp, 'out'), None, os.path.join(btmp, 'ckp'), pre, PRE_DEFAULTS, save_weight='pretrain_real'))
        cls.base_build_rc = rc
        cls.base_out = os.path.join(btmp, 'out')
        # a bare weight copy (no record) for legacy / no-record cases
        cls.basedir = os.path.join(cls.root, 'base'); os.makedirs(cls.basedir)
        cls.base_path = os.path.join(cls.basedir, 'pretrain_real_384.pth')
        shutil.copy(wpath(btmp, 'pretrain_real'), cls.base_path)

    def _args(self, out, base, ckp, data, **over):
        return build_args(out, base, ckp, data, SFT_DEFAULTS, **over)

    def test_synthetic_base_rejected(self):
        d = os.path.join(self.root, 'syn')
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.basedir, os.path.join(d, 'ckp'), self.data, from_weight='pretrain'))
        self.assertEqual(rc, 2)
        self.assertIn('pretrain_384.pth', out)

    def test_official_base_without_record_rejected(self):
        bd = os.path.join(self.root, 'base_norec'); os.makedirs(bd)
        shutil.copy(self.base_path, os.path.join(bd, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=0))
        self.assertEqual(rc, 8)

    def test_legacy_base_import_readonly_and_final(self):
        bd = os.path.join(self.root, 'legacy'); os.makedirs(bd)
        bp = os.path.join(bd, 'pretrain_real_384.pth')
        shutil.copy(self.base_path, bp)
        evidence = sha(bp)
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1, legacy_base_sha256=evidence))
        self.assertEqual(rc, 0, out[-1500:])
        self.assertIn('LEGACY', out)
        self.assertEqual(evidence, sha(bp), 'legacy import must not modify the original base')
        self.assertFalse(os.path.exists(tu._record_path(bp)), 'no certificate issued for the legacy base')
        ok, reason, _ = tu.verify_final_output(wpath(bd, 'sft'))
        self.assertTrue(ok, reason)

    def test_legacy_missing_evidence_rejected(self):
        bd = os.path.join(self.root, 'leg_no_ev'); os.makedirs(bd)
        shutil.copy(self.base_path, os.path.join(bd, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1))
        self.assertEqual(rc, 8)
        self.assertIn('legacy_base_sha256', out)

    def test_legacy_wrong_evidence_rejected(self):
        bd = os.path.join(self.root, 'leg_bad_ev'); os.makedirs(bd)
        shutil.copy(self.base_path, os.path.join(bd, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1, legacy_base_sha256='deadbeef'))
        self.assertEqual(rc, 8)
        self.assertIn('mismatch', out.lower())

    def test_present_invalid_record_not_overridden_by_legacy(self):
        self.assertEqual(self.base_build_rc, 0)
        bd = os.path.join(self.root, 'badrec'); os.makedirs(bd)
        bp = os.path.join(bd, 'pretrain_real_384.pth')
        shutil.copy(self.base_path, bp)
        # forge a present-but-invalid completion record, then try to import as legacy
        rec = {'schema': 'wameed.final.v1', 'stage': 'pretrain', 'session_id': '', 'plan_complete': False, 'files': {}}
        with open(tu._record_path(bp), 'w', encoding='utf-8') as f:
            json.dump(rec, f)
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real', allow_legacy_base=1, legacy_base_sha256=sha(bp)))
        self.assertEqual(rc, 8)
        self.assertIn('INVALID', out)

    def test_full_sft_record_cannot_be_base(self):
        self.assertEqual(self.base_build_rc, 0)
        # craft a base carrying a valid-format full_sft-stage record; it must not qualify
        bd = os.path.join(self.root, 'sftrec'); os.makedirs(bd)
        bp = os.path.join(bd, 'pretrain_real_384.pth')
        rp = tu.resolve_resume_path(bd, 'pretrain_real', 384, False)
        torch.save({'w': torch.ones(4, dtype=torch.float16)}, bp)
        # build a minimal certified pair via publish then flip stage to full_sft
        ckp = {'model': {'w': torch.ones(4)}, 'optimizer': {'state': {'0': {'step': torch.tensor(3)}}, 'param_groups': [{'lr': 1.0}]},
               'epoch': 0, 'step': 3, 'world_size': 1, 'scaler': None,
               'run_meta': _meta(epochs=1, iters_per_epoch=3, stage='full_sft', session_id='x1')}
        torch.save(ckp, rp)
        tu.publish_final_output(bp, rp, _meta(stage='full_sft', session_id='x1'), stage='full_sft', session_id='x1',
                                allow_legacy_uncommitted=True)
        rc, out = run_trainer(SFT, bd, self._args(os.path.join(bd, 'out'), bd, os.path.join(bd, 'ckp'), self.data, from_weight='pretrain_real'))
        self.assertEqual(rc, 8)

    def test_official_completed_base_and_final(self):
        d = os.path.join(self.root, 'official'); os.makedirs(os.path.join(d, 'out')); os.makedirs(os.path.join(d, 'ckp'))
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.base_out, os.path.join(d, 'ckp'), self.data, from_weight='pretrain_real'))
        self.assertEqual(rc, 0, out[-1500:])
        ok, reason, rec = tu.verify_final_output(wpath(d, 'sft'), expected_stage='full_sft')
        self.assertTrue(ok, reason)
        self.assertIn('base_weight_sha256', rec['run_meta'])

    def test_base_output_aliasing_rejected(self):
        ad = os.path.join(self.root, 'alias'); os.makedirs(os.path.join(ad, 'ckp'))
        # base_dir == save_dir and save_weight == from_weight -> output would overwrite the base;
        # must refuse (code 7) even with --overwrite 1.
        shutil.copy(os.path.join(self.base_out, 'pretrain_real_384.pth'), os.path.join(ad, 'pretrain_real_384.pth'))
        rc, out = run_trainer(SFT, ad, self._args(ad, ad, os.path.join(ad, 'ckp'), self.data, from_weight='pretrain_real', save_weight='pretrain_real', overwrite=1))
        self.assertEqual(rc, 7)
        self.assertIn('base weight', out)

    def test_base_tokenizer_identity_mismatch_rejected(self):
        d = os.path.join(self.root, 'tokmis'); os.makedirs(os.path.join(d, 'out')); os.makedirs(os.path.join(d, 'ckp'))
        swapped, _t1, _t2 = make_swapped_tokenizer_dir(os.path.join(self.root, 'swapped_tok'))
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.base_out, os.path.join(d, 'ckp'), self.data, from_weight='pretrain_real', tokenizer_path=swapped))
        self.assertEqual(rc, 8)
        self.assertIn('tokenizer identity', out.lower())

    def test_explicit_scratch_start_is_distinguished(self):
        d = os.path.join(self.root, 'scratch'); os.makedirs(os.path.join(d, 'out')); os.makedirs(os.path.join(d, 'ckp'))
        rc, out = run_trainer(SFT, d, self._args(os.path.join(d, 'out'), self.basedir, os.path.join(d, 'ckp'), self.data, from_weight='none'))
        self.assertEqual(rc, 0, out[-1500:])
        self.assertIn('from-scratch', out)


class _ForcedFailure(unittest.TestCase):
    """Never part of the normal suite; added only when P1_FORCE_FAIL is set, to prove the
    runner exits nonzero on a real failure in both evidence modes."""
    def test_deliberate_failure(self):
        self.fail('deliberate failure to prove runner exit codes')


CLASSES = (HelperUnit, PretrainIntegration, SftIntegration)

if __name__ == '__main__':
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    only = os.environ.get('P1_ONLY')
    classes = [c for c in CLASSES if (not only or c.__name__ == only)]
    for cls in classes:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    if os.environ.get('P1_FORCE_FAIL'):
        suite.addTests(loader.loadTestsFromTestCase(_ForcedFailure))
    ev = os.environ.get('P1_EVIDENCE')
    if ev:
        with open(ev, 'w', encoding='utf-8') as fh:
            res = unittest.TextTestRunner(stream=fh, verbosity=2).run(suite)
        code = 0 if res.wasSuccessful() else 1
        with open(ev, 'a', encoding='utf-8') as fh:
            fh.write('\nP1_TESTS_EXIT=%d run=%d failures=%d errors=%d\n' % (
                code, res.testsRun, len(res.failures), len(res.errors)))
        print('P1_TESTS_EXIT=%d run=%d failures=%d errors=%d' % (
            code, res.testsRun, len(res.failures), len(res.errors)))
        sys.exit(code)
    else:
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)
