"""Mixin implementation for review correction Item 4 (Item4TokenizerTests)."""
import os
import json
import shutil
import subprocess
import tempfile
import torch
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedConfig, WameedForCausalLM
from tests.fixtures.review_corrections_support import (
    I3_PRETRAIN, I3_RUNNER, I3_SFT, I3_TOK_JSON,
    MODEL_DIR, PY, ROOT, _I4Backend,
    _I4NoToStrBackend, _I4StaticBackend, _I4TokProxy, i4_make_tokenizer_variant,
    i4_old_fingerprint, rt_meta, rt_pair, rt_paths,
    sha,
)

TMP_ROOT = None


class _Item4TokenizerMixin:
    @classmethod
    def setUpClass(cls):
        cls.croot = tempfile.mkdtemp(prefix='i4c_', dir=TMP_ROOT)
        cls.runner = os.path.join(cls.croot, 'i4_runner.py')
        with open(cls.runner, 'w', encoding='utf-8') as f:
            f.write(I3_RUNNER)
        cls.pretrain_data = os.path.join(cls.croot, 'pretrain4.jsonl')
        with open(cls.pretrain_data, 'w', encoding='utf-8') as f:
            for i in range(4):
                f.write(json.dumps({'text': 'جملة اختبار رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')
        cls.sft_data = os.path.join(cls.croot, 'sft2.jsonl')
        with open(cls.sft_data, 'w', encoding='utf-8') as f:
            for i in range(2):
                f.write(json.dumps({'instruction': 'سؤال تدريبي رقم %d؟' % (i + 1),
                                    'response': 'إجابة قصيرة رقم %d.' % (i + 1)},
                                   ensure_ascii=False) + '\n')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.croot, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='i4_', dir=TMP_ROOT)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _read_events(path):
        if not os.path.exists(path):
            return []
        out = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    @staticmethod
    def _sha_tree(root):
        out = {}
        for base, _dirs, files in os.walk(root):
            for fn in sorted(files):
                p = os.path.join(base, fn)
                out[os.path.relpath(p, root)] = sha(p)
        return out

    @classmethod
    def _run_trainer(cls, work, args, stop_after=0, events=None, trainer=None):
        os.makedirs(os.path.join(work, 'out'), exist_ok=True)
        os.makedirs(os.path.join(work, 'ckp'), exist_ok=True)
        env = dict(os.environ)
        env['WAMEED_P1_SANDBOX'] = work
        env['PYTHONIOENCODING'] = 'utf-8'
        env['I3_ROOT'] = ROOT
        env['I3_TRAINER'] = trainer or I3_PRETRAIN
        env['I3_STOP_AFTER'] = str(stop_after)
        if events:
            if os.path.exists(events):
                os.remove(events)
            env['I3_EVENT_LOG'] = events
        else:
            env.pop('I3_EVENT_LOG', None)
        p = subprocess.run([PY, '-B', cls.runner] + args, cwd=work, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        return p.returncode, p.stdout

    @staticmethod
    def _pretrain_args(work, data_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'resume_dir': os.path.join(work, 'ckp'),
             'save_weight': 'pretrain_real', 'data_path': data_path,
             'tokenizer_json': I3_TOK_JSON, 'tokenizer_path': MODEL_DIR,
             'device': 'cpu', 'dtype': 'bfloat16', 'hidden_size': 32, 'num_hidden_layers': 1,
             'use_moe': 0, 'max_seq_len': 16, 'epochs': 1, 'batch_size': 1,
             'learning_rate': 0.001, 'warmup_ratio': 0.5, 'grad_clip': 1.0, 'seed': 1234,
             'accumulation_steps': 2, 'save_interval': 2, 'log_interval': 5,
             'num_workers': 0, 'from_weight': 'none', 'from_resume': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    @staticmethod
    def _sft_args(work, base_out, data_path, tokenizer_path, **over):
        d = {'save_dir': os.path.join(work, 'out'), 'base_dir': base_out,
             'resume_dir': os.path.join(work, 'ckp'), 'save_weight': 'full_sft',
             'data_path': data_path, 'tokenizer_json': I3_TOK_JSON,
             'tokenizer_path': tokenizer_path, 'device': 'cpu', 'dtype': 'bfloat16',
             'hidden_size': 16, 'num_hidden_layers': 1, 'use_moe': 0, 'max_seq_len': 64,
             'epochs': 1, 'batch_size': 1, 'learning_rate': 1e-5, 'warmup_ratio': 0.25,
             'grad_clip': 1.0, 'seed': 1234, 'accumulation_steps': 1, 'save_interval': 1,
             'log_interval': 2, 'num_workers': 0, 'from_weight': 'pretrain_real',
             'from_resume': 0, 'overwrite': 0, 'allow_legacy_base': 0}
        d.update(over)
        a = []
        for k, v in d.items():
            a += ['--' + k, str(v)]
        return a

    def _certified(self, root, stage='pretrain', weight='pretrain_real', seed=11, E=2, B=5,
                   hidden=16, layers=1, heads=2, kv=1, identity=None, session='i4cert'):
        os.makedirs(os.path.join(root, 'out'), exist_ok=True)
        os.makedirs(os.path.join(root, 'ckp'), exist_ok=True)
        from transformers import AutoTokenizer
        base_tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        meta = rt_meta(stage=stage, session=session, E=E, B=B, hidden=hidden, layers=layers,
                       heads=heads, kv=kv, weight=weight)
        meta['vocab_size'] = len(base_tok)
        meta['tokenizer_identity_sha256'] = (
            tu.tokenizer_identity(base_tok) if identity is None else identity)
        (wobj, rdata), model = rt_pair(seed, meta, E - 1, B)
        w, r = rt_paths(root, weight, hidden)
        tu.commit_generation(w, r, wobj, rdata, allow_new_session=True)
        tu.publish_final_output(w, r, meta, stage=stage, session_id=session)
        return os.path.join(root, 'out'), w, r, meta, model

    # ---- tokenizer identity ----
    def test_equal_vocab_different_merges_and_normalizer_identities_distinct_deterministic(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        merge_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_merges'), 'merges')
        norm_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_norm'), 'normalizer')
        merge_tok = AutoTokenizer.from_pretrained(merge_dir)
        norm_tok = AutoTokenizer.from_pretrained(norm_dir)
        self.assertEqual(base.get_vocab(), merge_tok.get_vocab(),
                         'merge variant must keep the exact vocabulary and ids')
        self.assertEqual(base.get_vocab(), norm_tok.get_vocab(),
                         'normalizer variant must keep the exact vocabulary and ids')
        self.assertEqual(len(base), len(merge_tok))
        self.assertEqual(len(base), len(norm_tok))
        for name in (rr.DOC_END_TOKEN, rr.TURN_END_TOKEN):
            self.assertEqual(base.convert_tokens_to_ids(name), merge_tok.convert_tokens_to_ids(name))
            self.assertEqual(base.convert_tokens_to_ids(name), norm_tok.convert_tokens_to_ids(name))
        self.assertNotEqual(base.encode('ال', add_special_tokens=False),
                            merge_tok.encode('ال', add_special_tokens=False),
                            'removing a merge must genuinely change tokenization')
        sample = 'القاهرة هي عاصمة مصر.'
        self.assertNotEqual(base.encode(sample, add_special_tokens=False),
                            norm_tok.encode(sample, add_special_tokens=False),
                            'changing normalization must genuinely change tokenization')
        base_blob = json.loads(base.backend_tokenizer.to_str())
        self.assertIn('merges', base_blob['model'])
        self.assertIn('normalizer', base_blob)
        id_base = tu.tokenizer_identity(base)
        id_merge = tu.tokenizer_identity(merge_tok)
        id_norm = tu.tokenizer_identity(norm_tok)
        self.assertEqual(len({id_base, id_merge, id_norm}), 3,
                         'merge and normalizer variants must have distinct fingerprints')
        self.assertEqual(id_base, tu.tokenizer_identity(base))
        self.assertEqual(id_merge, tu.tokenizer_identity(merge_tok))
        self.assertEqual(id_norm, tu.tokenizer_identity(norm_tok))
        # to_str() output itself must participate: two proxies with different backend
        # serializations but the same vocabulary/specials cannot share a fingerprint.
        b1 = _I4StaticBackend('{"model":{"type":"BPE","merges":[["a","b"]]},"normalizer":null}')
        b2 = _I4StaticBackend('{"model":{"type":"BPE","merges":[["a","c"]]},"normalizer":null}')
        p1 = _I4TokProxy(base, backend_tokenizer=b1, _tokenizer=b1)
        p2 = _I4TokProxy(base, backend_tokenizer=b2, _tokenizer=b2)
        self.assertNotEqual(tu.tokenizer_identity(p1), tu.tokenizer_identity(p2),
                            'backend to_str() serialization must bind the identity')

    def test_backend_serialization_failure_never_silently_dropped(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        for mode in ('raise', 'badjson', 'none', 'empty', 'emptyobj', 'list'):
            backend = _I4Backend(mode)
            proxy = _I4TokProxy(base, backend_tokenizer=backend, _tokenizer=backend)
            with self.assertRaises(RuntimeError, msg='mode %s must fail explicitly' % mode):
                tu.tokenizer_identity(proxy)
        no_to_str = _I4NoToStrBackend()
        proxy = _I4TokProxy(base, backend_tokenizer=no_to_str, _tokenizer=no_to_str)
        with self.assertRaises(RuntimeError, msg='backend without to_str() must fail explicitly'):
            tu.tokenizer_identity(proxy)

    # ---- resume / SFT base / runtime checks ----
    def test_runtime_rejects_equal_vocab_different_tokenization(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        for kind in ('merges', 'normalizer'):
            tmp = tempfile.mkdtemp(prefix='i4rt_' + kind, dir=self.tmp)
            variant_dir = i4_make_tokenizer_variant(os.path.join(tmp, 'tok'), kind)
            out_dir, _w, _r, _meta, _model = self._certified(
                os.path.join(tmp, 'bundle'), stage='full_sft', weight='full_sft',
                hidden=16, layers=1, heads=2, kv=1, seed=21, E=2, B=5)
            lm, _tok, info = rr.load_verified_native(out_dir, 'full_sft', hidden_size=16,
                                                     tokenizer_path=MODEL_DIR)
            self.assertTrue(info['verified'])
            with self.assertRaises(rr.ResolutionError) as ctx:
                rr.load_verified_native(out_dir, 'full_sft', hidden_size=16,
                                        tokenizer_path=variant_dir)
            self.assertEqual(ctx.exception.code, rr.E_MIXED,
                             '%s variant with equal vocab must be rejected at runtime' % kind)

    def test_resume_trainer_refuses_variant_tokenizer_before_any_update(self):
        variant_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_merges'), 'merges')
        work = os.path.join(self.tmp, 'work')
        ev1 = os.path.join(self.tmp, 'phase1_ev.jsonl')
        rc, out = self._run_trainer(work, self._pretrain_args(work, self.pretrain_data),
                                    stop_after=1, events=ev1)
        self.assertEqual(rc, 0, out[-1500:])
        w = os.path.join(work, 'out', 'pretrain_real_32.pth')
        r = os.path.join(work, 'ckp', 'pretrain_real_32_resume.pth')
        self.assertTrue(os.path.exists(w) and os.path.exists(r))
        self.assertFalse(os.path.exists(tu._record_path(w)))
        before = self._sha_tree(work)
        ev2 = os.path.join(self.tmp, 'phase2_ev.jsonl')
        rc2, out2 = self._run_trainer(
            work, self._pretrain_args(work, self.pretrain_data,
                                      tokenizer_path=variant_dir, from_resume=1), events=ev2)
        self.assertEqual(rc2, 5, 'variant tokenizer resume must be refused with code 5: %s' % out2[-1200:])
        self.assertIn('tokenizer_identity_sha256', out2)
        after = self._sha_tree(work)
        self.assertEqual(before, after, 'refused resume must leave prior outputs unchanged')
        self.assertFalse([e for e in self._read_events(ev2) if e[0] == 'update'],
                         'refused resume must perform zero updates')

    def test_sft_trainer_refuses_variant_tokenizer_base(self):
        variant_dir = i4_make_tokenizer_variant(os.path.join(self.tmp, 'tok_norm'), 'normalizer')
        base_out, _w, _r, _meta, _model = self._certified(
            os.path.join(self.tmp, 'base'), stage='pretrain', weight='pretrain_real',
            hidden=16, layers=1, heads=8, kv=4, seed=31, E=1, B=2, session='i4base')
        work = os.path.join(self.tmp, 'sftwork')
        ev = os.path.join(self.tmp, 'sft_ev.jsonl')
        rc, out = self._run_trainer(
            work, self._sft_args(work, base_out, self.sft_data, variant_dir),
            events=ev, trainer=I3_SFT)
        self.assertEqual(rc, 8, 'SFT base must refuse variant tokenizer with code 8: %s' % out[-1200:])
        self.assertIn('tokenizer identity', out.lower())
        self.assertFalse([e for e in self._read_events(ev) if e[0] == 'update'],
                         'refused SFT base load must perform zero updates')
        self.assertFalse(os.path.exists(os.path.join(work, 'out', 'full_sft_16.pth')))

    def test_old_fingerprint_is_rejected_not_inferred(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        old_id = i4_old_fingerprint(base)
        new_id = tu.tokenizer_identity(base)
        self.assertNotEqual(old_id, new_id,
                            'pre-correction fingerprint must not match the backend-bound one')
        self.assertEqual(len(new_id), 64)
        # runtime rejects a certified record carrying an older fingerprint
        out_dir, _w, _r, _meta, _model = self._certified(
            os.path.join(self.tmp, 'oldrt'), stage='full_sft', weight='full_sft',
            identity=old_id, hidden=16, layers=1, heads=2, kv=1, seed=41, E=2, B=5)
        with self.assertRaises(rr.ResolutionError) as ctx:
            rr.load_verified_native(out_dir, 'full_sft', hidden_size=16, tokenizer_path=MODEL_DIR)
        self.assertEqual(ctx.exception.code, rr.E_MIXED)
        # SFT base rejects a certified base carrying an older fingerprint
        out_dir2, _w2, _r2, _meta2, _model2 = self._certified(
            os.path.join(self.tmp, 'oldsft'), stage='pretrain', weight='pretrain_real',
            identity=old_id, hidden=16, layers=1, heads=8, kv=4, seed=42, E=1, B=2)
        cfg = WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=8,
                           num_key_value_heads=4, vocab_size=len(base), use_moe=False)
        with self.assertRaises(tu.ResumeError) as ctx2:
            tu.build_and_load_model(cfg, 'pretrain_real', out_dir2, MODEL_DIR, 'cpu',
                                    strict=True, selection=None, allow_legacy_canonical=False,
                                    expected_stage='pretrain')
        self.assertEqual(ctx2.exception.code, 8)
        # resume rejects a saved checkpoint carrying an older fingerprint
        meta_saved = rt_meta(stage='pretrain', session='olds', E=1, B=2, hidden=16, layers=1,
                             heads=2, kv=1, weight='pretrain_real')
        meta_saved['vocab_size'] = len(base)
        meta_saved['tokenizer_identity_sha256'] = old_id
        (wobj, rdata), _m = rt_pair(43, meta_saved, 0, 2)
        rp = os.path.join(self.tmp, 'olds_resume.pth')
        torch.save(rdata, rp)
        expect = dict(meta_saved)
        expect['tokenizer_identity_sha256'] = new_id
        with self.assertRaises(tu.ResumeError) as ctx3:
            tu.load_resume_strict(rp, expect, require_scaler=False)
        self.assertEqual(ctx3.exception.code, 5)

    # ---- special / stop ids ----
    def test_resolve_special_ids_reviewed_tokenizer_shared_pad_and_distinct_turn_end(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        vocab = tok.get_vocab()
        self.assertEqual(vocab[rr.DOC_END_TOKEN], 0)
        self.assertEqual(vocab[rr.TURN_END_TOKEN], 2)
        self.assertEqual(tok.convert_tokens_to_ids(rr.DOC_END_TOKEN), 0)
        self.assertEqual(tok.convert_tokens_to_ids(rr.TURN_END_TOKEN), 2)
        self.assertEqual(tok.convert_ids_to_tokens(0), rr.DOC_END_TOKEN)
        self.assertEqual(tok.convert_ids_to_tokens(2), rr.TURN_END_TOKEN)
        self.assertEqual(tok.pad_token, rr.DOC_END_TOKEN)
        self.assertEqual(tok.eos_token, rr.DOC_END_TOKEN)
        self.assertEqual(tok.pad_token_id, 0)
        sp = rr.resolve_special_ids(tok, strict=True)
        self.assertEqual(sp['doc_end'], 0)
        self.assertEqual(sp['turn_end'], 2)
        self.assertEqual(sp['pad'], 0, 'legitimate shared padding at document-end id 0 must be preserved')
        self.assertEqual(sp['doc_end'], sp['pad'])
        self.assertNotEqual(sp['doc_end'], sp['turn_end'],
                            'document end (0) and assistant turn end (2) must stay distinct')
        self.assertEqual(sp['chat_stop'], [0, 2])
        self.assertEqual(sp['raw_stop'], [0])
        self.assertEqual(rr.chat_stop_ids(tok), [0, 2])

    def test_resolve_special_ids_rejects_missing_failed_unknown_incompatible(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        turn = rr.TURN_END_TOKEN
        doc = rr.DOC_END_TOKEN

        def raise_turn(t):
            if t == turn:
                raise RuntimeError('lookup failed')
            return base.convert_tokens_to_ids(t)

        def unknown_as_unk(t):
            v = base.get_vocab()
            return base.unk_token_id if t not in v else int(v[t])

        cases = {
            'missing eos_token': _I4TokProxy(base, eos_token=None),
            'missing pad_token': _I4TokProxy(base, pad_token=None),
            'missing eos_token_id': _I4TokProxy(base, eos_token_id=None),
            'missing turn membership': _I4TokProxy(
                base, get_vocab=lambda: {k: v for k, v in base.get_vocab().items() if k != turn}),
            'missing doc membership': _I4TokProxy(
                base, get_vocab=lambda: {k: v for k, v in base.get_vocab().items() if k != doc}),
            'failed lookup': _I4TokProxy(base, convert_tokens_to_ids=raise_turn),
            'unknown substitution': _I4TokProxy(
                base, eos_token='<|definitely-missing|>', convert_tokens_to_ids=unknown_as_unk),
            'roundtrip mismatch': _I4TokProxy(
                base, convert_ids_to_tokens=lambda i, *a, **k: (
                    '<|wrong|>' if i == rr._TURN_END_EXPECTED_ID else base.convert_ids_to_tokens(i, *a, **k))),
            'incompatible eos_token_id': _I4TokProxy(base, eos_token_id=5),
            'incompatible pad_token': _I4TokProxy(base, pad_token=turn),
            'incompatible pad_token_id': _I4TokProxy(base, pad_token_id=9),
        }
        for name, tok in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(rr.ResolutionError) as ctx:
                    rr.resolve_special_ids(tok, strict=True)
                self.assertEqual(ctx.exception.code, rr.E_DIMS, name)

    def test_chat_stop_ids_rejects_failed_unknown_incompatible(self):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(MODEL_DIR)
        turn = rr.TURN_END_TOKEN

        def raise_turn(t):
            if t == turn:
                raise RuntimeError('lookup failed')
            return base.convert_tokens_to_ids(t)

        def unknown_as_unk(t):
            v = base.get_vocab()
            return base.unk_token_id if t not in v else int(v[t])

        cases = {
            'missing eos_token_id': _I4TokProxy(base, eos_token_id=None),
            'missing turn membership': _I4TokProxy(
                base, get_vocab=lambda: {k: v for k, v in base.get_vocab().items() if k != turn}),
            'failed lookup': _I4TokProxy(base, convert_tokens_to_ids=raise_turn),
            'unknown substitution': _I4TokProxy(
                base, convert_tokens_to_ids=lambda t: (
                    base.unk_token_id if t == turn else base.convert_tokens_to_ids(t))),
            'incompatible turn id': _I4TokProxy(
                base, convert_tokens_to_ids=lambda t: (
                    5 if t == turn else base.convert_tokens_to_ids(t))),
            'roundtrip mismatch': _I4TokProxy(
                base, convert_ids_to_tokens=lambda i, *a, **k: (
                    '<|wrong|>' if i == rr._TURN_END_EXPECTED_ID else base.convert_ids_to_tokens(i, *a, **k))),
        }
        for name, tok in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(rr.ResolutionError) as ctx:
                    rr.chat_stop_ids(tok)
                self.assertEqual(ctx.exception.code, rr.E_DIMS, name)

    # ---- scalar and multiple stop generation ----
    def _scripted_model(self, vocab, script):
        from types import SimpleNamespace
        torch.manual_seed(0)
        cfg = WameedConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           num_key_value_heads=1, vocab_size=vocab, use_moe=False)
        model = WameedForCausalLM(cfg)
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

    def test_scalar_and_multiple_stops_per_row_with_deterministic_logits(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        vocab = len(tok)
        stop = rr.chat_stop_ids(tok)
        self.assertEqual(stop, [0, 2])
        doc_stop, turn_stop = stop[0], stop[1]
        ord_a, ord_b, ord_c = 111, 222, 333
        prompt = torch.tensor([[1, 5, 9]])
        plen = 3
        # cut_after_first_stop scalar vs list
        seq = torch.tensor([ord_a, turn_stop, ord_b, doc_stop])
        self.assertEqual(rr.cut_after_first_stop(seq, [doc_stop, turn_stop]).tolist(), [ord_a])
        self.assertEqual(rr.cut_after_first_stop(seq, turn_stop).tolist(), [ord_a])
        self.assertEqual(rr.cut_after_first_stop(seq, doc_stop).tolist(), [ord_a, turn_stop, ord_b])
        seq2 = torch.tensor([ord_a, doc_stop, ord_b, turn_stop])
        self.assertEqual(rr.cut_after_first_stop(seq2, doc_stop).tolist(), [ord_a])
        self.assertEqual(rr.cut_after_first_stop(seq2, turn_stop).tolist(), [ord_a, doc_stop, ord_b])
        self.assertEqual(rr.cut_after_first_stop(torch.tensor([ord_a, ord_b]), turn_stop).tolist(),
                         [ord_a, ord_b])
        self.assertEqual(rr.cut_after_first_stop(torch.tensor([doc_stop, ord_a]), doc_stop).tolist(), [])
        # scalar stop generation: only the scalar stop token ends generation
        m1 = self._scripted_model(vocab, [[ord_a, doc_stop, ord_b, turn_stop, ord_c]])
        out1 = m1.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                           eos_token_id=turn_stop, use_cache=False)
        new1 = out1[0, plen:]
        self.assertEqual(new1.tolist(), [ord_a, doc_stop, ord_b, turn_stop])
        self.assertEqual(rr.cut_after_first_stop(new1, turn_stop).tolist(), [ord_a, doc_stop, ord_b])
        m2 = self._scripted_model(vocab, [[ord_a, turn_stop, ord_b, doc_stop, ord_c]])
        out2 = m2.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                           eos_token_id=doc_stop, use_cache=False)
        new2 = out2[0, plen:]
        self.assertEqual(new2.tolist(), [ord_a, turn_stop, ord_b, doc_stop])
        self.assertEqual(rr.cut_after_first_stop(new2, doc_stop).tolist(), [ord_a, turn_stop, ord_b])
        m3 = self._scripted_model(vocab, [[doc_stop, ord_a]])
        out3 = m3.generate(inputs=prompt, max_new_tokens=8, do_sample=False,
                           eos_token_id=doc_stop, use_cache=False)
        self.assertEqual(out3[0, plen:].tolist(), [doc_stop])
        self.assertEqual(rr.cut_after_first_stop(out3[0, plen:], doc_stop).tolist(), [])
        # multiple stops with different stop times per batch row
        batch_prompt = torch.tensor([[1, 5, 9], [1, 5, 9], [1, 5, 9]])
        batch_script = [[ord_a, turn_stop, ord_b, doc_stop],
                        [ord_b, ord_b, doc_stop, ord_a],
                        [ord_c, ord_c, ord_c]]
        mb = self._scripted_model(vocab, batch_script)
        outb = mb.generate(inputs=batch_prompt, max_new_tokens=4, do_sample=False,
                           eos_token_id=stop, use_cache=False)
        raw = [outb[b, plen:].tolist() for b in range(3)]
        cut = [rr.cut_after_first_stop(outb[b, plen:], stop).tolist() for b in range(3)]
        # HF batched generation may pad a finished row with pad_token_id for the remaining
        # steps; what matters is the first real stop position per row and that no content
        # generated after the stop ever leaks into the cut or the raw row.
        self.assertEqual(raw[0][:2], [ord_a, turn_stop], 'row0 must stop at turn end on step 2')
        self.assertEqual(cut[0], [ord_a])
        self.assertTrue(all(t == tok.pad_token_id for t in raw[0][2:]),
                        'row0 after its stop must only hold padding: %r' % (raw[0],))
        self.assertEqual(raw[1][:3], [ord_b, ord_b, doc_stop], 'row1 must stop at doc end on step 3')
        self.assertEqual(cut[1], [ord_b, ord_b])
        self.assertTrue(all(t == tok.pad_token_id for t in raw[1][3:]),
                        'row1 after its stop must only hold padding: %r' % (raw[1],))
        self.assertEqual(raw[2], [ord_c, ord_c, ord_c, ord_c], 'row2 must hit max_new_tokens')
        self.assertEqual(cut[2], [ord_c, ord_c, ord_c, ord_c])
        self.assertNotIn(ord_b, raw[0])
        self.assertNotIn(ord_a, raw[1])
        self.assertLess(len(cut[0]), len(cut[1]), 'rows must stop at different times')
