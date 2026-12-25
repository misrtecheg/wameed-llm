"""Mixin implementation for review correction Item 8 (Item8OwnershipCommitTests)."""
import os
import json
import shutil
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.review_corrections_support import (
    I3_PRETRAIN, I3_RUNNER, I3_TOK_JSON, MODEL_DIR,
    PY, ROOT, sha, tiny_model,
)

TMP_ROOT = None


class _Item8OwnershipCommitMixin:
    """C8: ownership and committed generation switch at the same atomic commit point."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i8_', dir=TMP_ROOT)
        os.makedirs(os.path.join(self.tmp, 'out'), exist_ok=True)
        os.makedirs(os.path.join(self.tmp, 'ckp'), exist_ok=True)
        self.w = os.path.join(self.tmp, 'out', 'pretrain_real_32.pth')
        self.r = os.path.join(self.tmp, 'ckp', 'pretrain_real_32_resume.pth')

    def tearDown(self):
        tu._COMMIT_HOOK['fail_after'] = None
        tu._PUBLISH_HOOK['fail_before_record'] = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _meta(self, session='sessA', E=1, B=500, save_interval=250):
        return {'stage': 'pretrain', 'save_weight': 'pretrain_real', 'hidden_size': 32,
                'num_hidden_layers': 1, 'use_moe': False, 'vocab_size': 64,
                'num_attention_heads': 4, 'num_key_value_heads': 2, 'max_seq_len': 16,
                'epochs': E, 'batch_size': 1, 'accumulation_steps': 1,
                'learning_rate': 1e-3, 'seed': 42, 'save_interval': save_interval,
                'iters_per_epoch': B, 'total_steps': E * B, 'session_id': session}

    def _pair(self, seed, meta, epoch, step):
        model = tiny_model(seed, hidden=meta['hidden_size'], layers=meta['num_hidden_layers'],
                           heads=meta['num_attention_heads'], kv=meta['num_key_value_heads'],
                           vocab=meta['vocab_size'])
        opt = torch.optim.AdamW(model.parameters(), lr=meta['learning_rate'])
        attempts = tu.expected_update_attempts(epoch, meta['iters_per_epoch'],
                                               meta['accumulation_steps'], step)
        seen = set()
        for g in opt.param_groups:
            for p in g['params']:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                opt.state[p] = {'step': torch.tensor(float(attempts)),
                                'exp_avg': torch.zeros_like(p),
                                'exp_avg_sq': torch.full_like(p, 0.25)}
        return tu.make_pair_payloads(model, opt, None, epoch, step, meta), model

    def _snapshot(self, *dirs):
        out = {}
        for d in dirs:
            for base, _sub, files in os.walk(d):
                for fn in sorted(files):
                    p = os.path.join(base, fn)
                    out[os.path.relpath(p, self.tmp)] = (os.path.getsize(p), sha(p), open(p, 'rb').read())
        return out

    def _load_pair(self, meta, meta_tag=None):
        wact, ract, ref = tu.resolve_committed(self.w, self.r)
        torch.manual_seed(0)
        cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                           num_attention_heads=meta['num_attention_heads'],
                           num_key_value_heads=meta['num_key_value_heads'],
                           vocab_size=meta['vocab_size'], use_moe=False)
        m = WameedForCausalLM(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
        ckp = tu.load_resume_strict(ract, meta, model=m, optimizer=opt, require_session=True)
        m.load_state_dict(ckp['model'], strict=True)
        opt.load_state_dict(ckp['optimizer'])
        return wact, ract, ref, ckp, m, opt

    def _state_is(self, gid, owner, pos):
        st = tu.read_committed_state(self.w)
        self.assertEqual(st['gid'], gid)
        self.assertEqual(st['owner'], owner)
        self.assertEqual(st['position'], pos)
        self.assertFalse(os.path.exists(tu._owner_path(self.w)),
                         'ownership must be bound in the generation reference only')

    def _write_child(self, name, body):
        p = os.path.join(self.tmp, name)
        with open(p, 'w', encoding='utf-8') as f:
            f.write(body)
        return p

    def test_overwrite_interrupt_1_2_preserves_a_and_a_resumes_in_fresh_process(self):
        meta_a = self._meta('sessA', E=1, B=500)
        (wa, ra), _ = self._pair(1, meta_a, 0, 250)
        gid_a, _ref = tu.commit_generation(self.w, self.r, wa, ra)
        gw, gr, _ = tu.resolve_committed(self.w, self.r)
        before_bytes = {p: open(p, 'rb').read() for p in (gw, gr, self.w, self.r)}
        ref_before = open(tu._ref_path(self.w), 'rb').read()
        meta_b = self._meta('sessB', E=1, B=500)
        (wb, rb), _ = self._pair(2, meta_b, 0, 250)
        for fail in (1, 2):
            tu._COMMIT_HOOK['fail_after'] = fail
            try:
                with self.assertRaises(RuntimeError):
                    tu.commit_generation(self.w, self.r, wb, rb, allow_new_session=True,
                                         expected_prev_gid=gid_a, expected_owner_session='sessA')
            finally:
                tu._COMMIT_HOOK['fail_after'] = None
            self._state_is(gid_a, 'sessA', {'epoch': 0, 'step': 250})
            self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_before)
            for p, b in before_bytes.items():
                self.assertEqual(open(p, 'rb').read(), b, 'A bytes changed after interrupt %d: %s' % (fail, p))
            # A remains usable by the resolver after each interruption
            self.assertEqual(tu.resolve_committed(self.w, self.r)[0], gw)
        # resume A in a fresh process, apply one optimizer update and save the next generation
        script = self._write_child('resume_a.py', r'''
import json, os, sys
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(os.environ['C8_META'])
w, r = os.environ['C8_W'], os.environ['C8_R']
wact, ract, ref = tu.resolve_committed(w, r)
torch.manual_seed(0)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
ckp = tu.load_resume_strict(ract, meta, model=m, optimizer=opt, require_session=True)
assert int(ckp['step']) == 250 and int(ckp['epoch']) == 0, (ckp['epoch'], ckp['step'])
m.load_state_dict(ckp['model'], strict=True)
opt.load_state_dict(ckp['optimizer'])
for p in m.parameters():
    p.grad = torch.zeros_like(p)
opt.step(); opt.zero_grad(set_to_none=True)
sid = ckp['run_meta']['session_id']
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 251, meta)
gid, _ = tu.commit_generation(w, r, wobj, rdata, allow_new_session=False,
                              expected_prev_gid=os.environ['C8_GID'],
                              expected_owner_session=sid)
print(json.dumps({'gid': gid, 'session': sid}))
''' % ROOT)
        env = dict(os.environ)
        env.update({'C8_META': json.dumps(meta_a), 'C8_W': self.w, 'C8_R': self.r,
                    'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        p = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=300, env=env)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:])
        got = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(got['session'], 'sessA')
        self.assertNotEqual(got['gid'], gid_a)
        self._state_is(got['gid'], 'sessA', {'epoch': 0, 'step': 251})
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_a)
        self.assertEqual(int(ckp['step']), 251)
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertTrue(os.path.exists(gw), 'preceding recoverable pair must be retained')

    def test_lock_timeout_overwrite_refusal_leaves_a_read_only(self):
        meta = self._meta('sessA', E=1, B=2)
        (wa, ra), _ = self._pair(1, meta, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta, stage='pretrain', session_id='sessA')
        record_path = tu._record_path(self.w)
        record_before = open(record_path, 'rb').read()
        self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain')[0])
        meta_b = self._meta('sessB', E=1, B=2)
        (wb, rb), _ = self._pair(2, meta_b, 0, 2)
        child = self._write_child('locked_overwrite.py', r'''
import json, sys
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(__import__('os').environ['C8_META'])
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
torch.manual_seed(2)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(2.0), 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 2, meta)
try:
    tu.commit_generation(__import__('os').environ['C8_W'], __import__('os').environ['C8_R'],
                         wobj, rdata, allow_new_session=True,
                         expected_prev_gid=__import__('os').environ['C8_GID'],
                         expected_owner_session='sessA')
    print('UNEXPECTED_OK'); sys.exit(0)
except tu.ResumeError as exc:
    print('RESUME_ERR %%d' %% exc.code); sys.exit(exc.code)
''' % ROOT)
        lp = tu._acquire_lock(self.w, timeout=1.0)
        try:
            before = self._snapshot(os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp'))
            env = dict(os.environ)
            env.update({'C8_META': json.dumps(meta_b), 'C8_W': self.w, 'C8_R': self.r,
                        'C8_GID': gid_a, 'WAMEED_LOCK_TIMEOUT': '0.3', 'PYTHONIOENCODING': 'utf-8'})
            p = subprocess.run([PY, '-B', child], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', timeout=300, env=env)
            self.assertEqual(p.returncode, 10, p.stdout[-1500:])
            self.assertIn('RESUME_ERR 10', p.stdout)
            after = self._snapshot(os.path.join(self.tmp, 'out'), os.path.join(self.tmp, 'ckp'))
            self.assertEqual(before, after, 'lock-timeout overwrite refusal mutated the target')
            self._state_is(gid_a, 'sessA', {'epoch': 0, 'step': 2})
            self.assertEqual(open(record_path, 'rb').read(), record_before)
            self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain')[0])
        finally:
            self.assertTrue(tu._release_lock(lp))
        # the rightful owner can still save after the refusal
        (wa2, ra2), _ = self._pair(3, meta, 0, 2)
        gid_a2, _ = tu.commit_generation(self.w, self.r, wa2, ra2,
                                         expected_prev_gid=gid_a, expected_owner_session='sessA')
        self._state_is(gid_a2, 'sessA', {'epoch': 0, 'step': 2})

    def test_fail_after_3_exception_b_committed_and_certified_a_loadable(self):
        meta_a = self._meta('sessA', E=1, B=2)
        (wa, ra), _ = self._pair(1, meta_a, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta_a, stage='pretrain', session_id='sessA')
        record_path = tu._record_path(self.w)
        record_before = open(record_path, 'rb').read()
        ok, reason, _ = tu.verify_final_output(self.w, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        sel_a = tu.inspect_completion_record(self.w).selection
        a_weight = sel_a.load_weight()
        a_files = {sel_a.weight_path: open(sel_a.weight_path, 'rb').read(),
                   sel_a.resume_path: open(sel_a.resume_path, 'rb').read()}
        meta_b = self._meta('sessB', E=1, B=2)
        (wb, rb), _ = self._pair(2, meta_b, 0, 2)
        tu._COMMIT_HOOK['fail_after'] = 3
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(self.w, self.r, wb, rb, allow_new_session=True,
                                     expected_prev_gid=gid_a, expected_owner_session='sessA')
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_b)
        self.assertEqual(ref['owner_session'], 'sessB')
        self.assertEqual(int(ckp['step']), 2)
        self.assertEqual(ckp['run_meta']['session_id'], 'sessB')
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertFalse(os.path.exists(tu._owner_path(self.w)))
        # last certified A stays independently loadable and byte-identical
        self.assertEqual(open(record_path, 'rb').read(), record_before)
        ok2, reason2, _ = tu.verify_final_output(self.w, expected_stage='pretrain',
                                                 expected_session_id='sessA')
        self.assertTrue(ok2, reason2)
        sel_a2 = tu.inspect_completion_record(self.w).selection
        a_weight2 = sel_a2.load_weight()
        for k in a_weight:
            self.assertTrue(torch.equal(a_weight[k], a_weight2[k]))
        for p, b in a_files.items():
            self.assertEqual(open(p, 'rb').read(), b)
        # B can continue and commit another recoverable generation
        (wb2, rb2), _ = self._pair(4, meta_b, 0, 2)
        gid_b2, _ = tu.commit_generation(self.w, self.r, wb2, rb2, allow_new_session=False,
                                         expected_prev_gid=ref['gid'], expected_owner_session='sessB')
        self._state_is(gid_b2, 'sessB', {'epoch': 0, 'step': 2})
        self.assertTrue(tu._assert_pair_consistent(*tu.resolve_committed(self.w, self.r)[:2]))

    def test_fail_after_3_process_termination_recovers_without_finally(self):
        meta_a = self._meta('sessA', E=1, B=2)
        (wa, ra), _ = self._pair(1, meta_a, 0, 2)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        tu.publish_final_output(self.w, self.r, meta_a, stage='pretrain', session_id='sessA')
        record_before = open(tu._record_path(self.w), 'rb').read()
        sel_a = tu.inspect_completion_record(self.w).selection
        a_files = {sel_a.weight_path: open(sel_a.weight_path, 'rb').read(),
                   sel_a.resume_path: open(sel_a.resume_path, 'rb').read()}
        meta_b = self._meta('sessB', E=1, B=2)
        script = self._write_child('crash_after_switch.py', r'''
import json, os, sys
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
meta = json.loads(os.environ['C8_META'])
torch.manual_seed(2)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(2.0), 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 2, meta)
tu._COMMIT_HOOK['fail_after'] = 3
tu._release_lock = lambda *a, **k: os._exit(77)
try:
    tu.commit_generation(os.environ['C8_W'], os.environ['C8_R'], wobj, rdata,
                         allow_new_session=True, expected_prev_gid=os.environ['C8_GID'],
                         expected_owner_session='sessA')
except RuntimeError:
    pass
print('SHOULD_NOT_RETURN'); sys.exit(1)
''' % ROOT)
        env = dict(os.environ)
        env.update({'C8_META': json.dumps(meta_b), 'C8_W': self.w, 'C8_R': self.r,
                    'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        p = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=300, env=env)
        self.assertEqual(p.returncode, 77, p.stdout[-1500:])
        # B is the committed session even though no finally block or canonical copy ran
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_b)
        self.assertEqual(ref['owner_session'], 'sessB')
        self.assertEqual(ckp['run_meta']['session_id'], 'sessB')
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertEqual(open(tu._record_path(self.w), 'rb').read(), record_before)
        self.assertTrue(tu.verify_final_output(self.w, expected_stage='pretrain',
                                               expected_session_id='sessA')[0])
        for fp, b in a_files.items():
            self.assertEqual(open(fp, 'rb').read(), b)
        # dead writer's lock is reclaimed and B can commit again
        self.assertTrue(os.path.exists(tu._lock_path(self.w)))
        (wb2, rb2), _ = self._pair(4, meta_b, 0, 2)
        gid_b2, _ = tu.commit_generation(self.w, self.r, wb2, rb2, allow_new_session=False,
                                         expected_prev_gid=ref['gid'], expected_owner_session='sessB')
        self._state_is(gid_b2, 'sessB', {'epoch': 0, 'step': 2})
        self.assertFalse(os.path.exists(tu._lock_path(self.w)))

    def test_stale_writer_and_alternating_overwrite_rejected_without_mutation(self):
        meta = self._meta('sessA', E=1, B=500)
        (wa, ra), _ = self._pair(1, meta, 0, 250)
        gid1, _ = tu.commit_generation(self.w, self.r, wa, ra)
        meta_b = self._meta('sessB', E=1, B=500)
        (wb, rb), _ = self._pair(2, meta_b, 0, 250)
        gid2, _ = tu.commit_generation(self.w, self.r, wb, rb, allow_new_session=True,
                                       expected_prev_gid=gid1, expected_owner_session='sessA')
        ref_after_b = open(tu._ref_path(self.w), 'rb').read()
        # stale writer C captured the pre-B expected generation/owner
        meta_c = self._meta('sessC', E=1, B=500)
        (wc, rc), _ = self._pair(3, meta_c, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, wc, rc, allow_new_session=True,
                                 expected_prev_gid=gid1, expected_owner_session='sessA')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid2, 'sessB', {'epoch': 0, 'step': 250})
        self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_after_b)
        # alternating overwrite: A cannot reclaim the target B replaced
        (wa2, ra2), _ = self._pair(4, meta, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, wa2, ra2, allow_new_session=True,
                                 expected_prev_gid=gid2, expected_owner_session='sessB')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid2, 'sessB', {'epoch': 0, 'step': 250})
        self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_after_b)
        # rightful B continues; a failed attempt can be retried at the same position
        (wb2, rb2), _ = self._pair(5, meta_b, 0, 251)
        tu._COMMIT_HOOK['fail_after'] = 2
        try:
            with self.assertRaises(RuntimeError):
                tu.commit_generation(self.w, self.r, wb2, rb2, expected_prev_gid=gid2,
                                     expected_owner_session='sessB')
        finally:
            tu._COMMIT_HOOK['fail_after'] = None
        self._state_is(gid2, 'sessB', {'epoch': 0, 'step': 250})
        gid3, _ = tu.commit_generation(self.w, self.r, wb2, rb2, expected_prev_gid=gid2,
                                       expected_owner_session='sessB')
        self.assertNotEqual(gid3, gid2)
        self._state_is(gid3, 'sessB', {'epoch': 0, 'step': 251})

    def test_same_session_rollback_rejected_and_epoch_transition_preserved(self):
        meta = self._meta('sessA', E=2, B=500)
        (w500, r500), _ = self._pair(1, meta, 0, 500)
        gid1, _ = tu.commit_generation(self.w, self.r, w500, r500)
        ref_before = open(tu._ref_path(self.w), 'rb').read()
        (w250, r250), _ = self._pair(2, meta, 0, 250)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, w250, r250,
                                 expected_prev_gid=gid1, expected_owner_session='sessA')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid1, 'sessA', {'epoch': 0, 'step': 500})
        self.assertEqual(open(tu._ref_path(self.w), 'rb').read(), ref_before)
        # genuine epoch transition (step resets, position advances) is valid
        (we, re), _ = self._pair(3, meta, 1, 1)
        gid2, _ = tu.commit_generation(self.w, self.r, we, re,
                                       expected_prev_gid=gid1, expected_owner_session='sessA')
        self._state_is(gid2, 'sessA', {'epoch': 1, 'step': 1})
        # a writer with the old expected generation is stale
        (w2, r2), _ = self._pair(4, meta, 1, 2)
        with self.assertRaises(tu.ResumeError) as ctx:
            tu.commit_generation(self.w, self.r, w2, r2,
                                 expected_prev_gid=gid1, expected_owner_session='sessA')
        self.assertEqual(ctx.exception.code, 10)
        self._state_is(gid2, 'sessA', {'epoch': 1, 'step': 1})

    def test_two_processes_overwrite_race_one_winner_and_stale_loser(self):
        meta_a = self._meta('sessA', E=1, B=500)
        (wa, ra), _ = self._pair(1, meta_a, 0, 250)
        gid_a, _ = tu.commit_generation(self.w, self.r, wa, ra)
        script = self._write_child('writer_race.py', r'''
import json, os, sys, time
sys.path.insert(0, %r)
import torch
import trainer.trainer_utils as tu
from model.model_wameed import WameedConfig, WameedForCausalLM
sid = os.environ['SID']
seed = int(os.environ['SEED'])
meta = json.loads(os.environ['C8_META'])
meta['session_id'] = sid
torch.manual_seed(seed)
cfg = WameedConfig(hidden_size=meta['hidden_size'], num_hidden_layers=meta['num_hidden_layers'],
                   num_attention_heads=meta['num_attention_heads'],
                   num_key_value_heads=meta['num_key_value_heads'],
                   vocab_size=meta['vocab_size'], use_moe=False)
m = WameedForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=meta['learning_rate'])
for p in m.parameters():
    opt.state[p] = {'step': torch.tensor(250.0), 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.full_like(p, 0.25)}
wobj, rdata = tu.make_pair_payloads(m, opt, None, 0, 250, meta)
if os.environ.get('SLOW') == '1':
    _orig = tu._assert_pair_consistent
    def slow_pair(a, b):
        print('HOLDING', flush=True)
        time.sleep(1.2)
        return _orig(a, b)
    tu._assert_pair_consistent = slow_pair
try:
    gid, _ = tu.commit_generation(os.environ['C8_W'], os.environ['C8_R'], wobj, rdata,
                                  allow_new_session=True,
                                  expected_prev_gid=os.environ['C8_GID'],
                                  expected_owner_session='sessA')
    print('OK ' + gid, flush=True)
except tu.ResumeError as exc:
    print('RESUME_ERR %%d' %% exc.code, flush=True)
    sys.exit(exc.code)
''' % ROOT)
        env1 = dict(os.environ)
        env1.update({'SID': 'sessB', 'SEED': '2', 'SLOW': '1', 'C8_META': json.dumps(meta_a),
                     'C8_W': self.w, 'C8_R': self.r, 'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
        p1 = subprocess.Popen([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env1)
        try:
            line = p1.stdout.readline().strip()
            self.assertEqual(line, 'HOLDING', line)
            env2 = dict(os.environ)
            env2.update({'SID': 'sessC', 'SEED': '3', 'SLOW': '0', 'C8_META': json.dumps(meta_a),
                         'C8_W': self.w, 'C8_R': self.r, 'C8_GID': gid_a, 'PYTHONIOENCODING': 'utf-8'})
            p2 = subprocess.run([PY, '-B', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', timeout=300, env=env2)
            self.assertEqual(p2.returncode, 10, p2.stdout[-1500:])
            self.assertEqual(p1.wait(timeout=300), 0)
            out1 = p1.stdout.readline().strip()
            self.assertTrue(out1.startswith('OK '), out1)
        finally:
            if p1.poll() is None:
                p1.kill()
        st = tu.read_committed_state(self.w)
        self.assertEqual(st['owner'], 'sessB')
        wact, ract, ref, ckp, _m, _opt = self._load_pair(meta_a)
        self.assertTrue(tu._assert_pair_consistent(wact, ract))
        self.assertEqual(ckp['run_meta']['session_id'], 'sessB')
        # winner keeps writing successfully
        meta_b = self._meta('sessB', E=1, B=500)
        (wb2, rb2), _ = self._pair(5, meta_b, 0, 250)
        gid_b2, _ = tu.commit_generation(self.w, self.r, wb2, rb2, allow_new_session=False,
                                         expected_prev_gid=ref['gid'], expected_owner_session='sessB')
        self.assertEqual(tu.read_committed_state(self.w)['gid'], gid_b2)

    def test_production_trainer_overwrite_lock_refusal_then_replacement(self):
        work = os.path.join(self.tmp, 'trainer_work')
        out = os.path.join(work, 'out')
        ckp = os.path.join(work, 'ckp')
        os.makedirs(out, exist_ok=True)
        os.makedirs(ckp, exist_ok=True)
        data = os.path.join(work, 'two.jsonl')
        with open(data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'text': 'جملة تدريب تجريبية قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        wpath = os.path.join(out, 'pretrain_real_32.pth')
        rpath = os.path.join(ckp, 'pretrain_real_32_resume.pth')
        meta_a = self._meta('sessA', E=1, B=2)
        meta_a['save_weight'] = 'pretrain_real'
        (wa, ra), _ = self._pair(1, meta_a, 0, 2)
        gid_a, _ = tu.commit_generation(wpath, rpath, wa, ra)
        tu.publish_final_output(wpath, rpath, meta_a, stage='pretrain', session_id='sessA')
        record_path = tu._record_path(wpath)
        record_before = open(record_path, 'rb').read()
        runner = os.path.join(self.tmp, 'c8_runner.py')
        with open(runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        args = ['--save_dir', out, '--resume_dir', ckp, '--save_weight', 'pretrain_real',
                '--data_path', data, '--tokenizer_json', I3_TOK_JSON,
                '--tokenizer_path', MODEL_DIR, '--device', 'cpu', '--dtype', 'bfloat16',
                '--hidden_size', '32', '--num_hidden_layers', '1', '--use_moe', '0',
                '--max_seq_len', '16', '--epochs', '1', '--batch_size', '1',
                '--learning_rate', '0.001', '--warmup_ratio', '0.0', '--grad_clip', '1.0',
                '--seed', '1234', '--accumulation_steps', '1', '--save_interval', '2',
                '--log_interval', '2', '--num_workers', '0', '--from_weight', 'none',
                '--from_resume', '0', '--overwrite', '1']

        def run(lock_timeout=None):
            env = dict(os.environ)
            env.update({'WAMEED_P1_SANDBOX': work, 'I3_ROOT': ROOT, 'I3_TRAINER': I3_PRETRAIN,
                        'I3_STOP_AFTER': '0', 'PYTHONIOENCODING': 'utf-8'})
            env.pop('I3_EVENT_LOG', None)
            if lock_timeout is not None:
                env['WAMEED_LOCK_TIMEOUT'] = lock_timeout
            else:
                env.pop('WAMEED_LOCK_TIMEOUT', None)
            p = subprocess.run([PY, '-B', runner] + args, cwd=work, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', timeout=900)
            return p.returncode, p.stdout

        lp = tu._acquire_lock(wpath, timeout=1.0)
        try:
            before = self._snapshot(out, ckp)
            rc, outmsg = run(lock_timeout='0.3')
            self.assertEqual(rc, 10, outmsg[-1500:])
            after = self._snapshot(out, ckp)
            self.assertEqual(before, after, 'trainer overwrite refusal mutated the target')
            self.assertEqual(open(record_path, 'rb').read(), record_before)
            st = tu.read_committed_state(wpath)
            self.assertEqual((st['gid'], st['owner']), (gid_a, 'sessA'))
            self.assertTrue(tu.verify_final_output(wpath, expected_stage='pretrain')[0])
        finally:
            self.assertTrue(tu._release_lock(lp))
        rc, outmsg = run()
        self.assertEqual(rc, 0, outmsg[-1500:])
        ok, reason, rec = tu.verify_final_output(wpath, expected_stage='pretrain')
        self.assertTrue(ok, reason)
        self.assertNotEqual(rec['session_id'], 'sessA')
        self.assertEqual(tu.read_committed_state(wpath)['owner'], rec['session_id'])
        self.assertFalse(os.path.exists(tu._owner_path(wpath)))
