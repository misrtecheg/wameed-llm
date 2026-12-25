"""Mixin implementation for review correction Item 6 (Item6PromptParityTests)."""
import os
import json
import tempfile
import torch
import trainer.trainer_utils as tu
import trainer.runtime_resolution as rr
from model.model_wameed import WameedForCausalLM
from tests.fixtures.review_corrections_support import (
    MODEL_DIR, ROOT, real_tok, rt_meta,
    rt_model,
)

TMP_ROOT = None


class _Item6PromptParityMixin:
    """Correction 6: SFT/inference prompt parity, literal wrapper preservation, intentional
    thinking/tools, raw continuation, and first-stop honouring across real entry points."""

    @classmethod
    def setUpClass(cls):
        import contextlib
        import io
        from types import SimpleNamespace
        cls._ctx = contextlib
        cls._io = io
        cls._SimpleNamespace = SimpleNamespace
        cls.tmp = tempfile.mkdtemp(prefix='i6_', dir=TMP_ROOT)
        cls.tok, cls.vocab, cls.ident = real_tok()
        cls.EMPTY = rr.EMPTY_REASONING_WRAPPER
        cls.A = 100
        cls.B = 101
        cls.DOC_END = 0
        cls.TURN_END = 2
        cls._ctr = 0

    @staticmethod
    def _new_dir(parent):
        return tempfile.mkdtemp(prefix='i6c_', dir=parent)

    @classmethod
    def _make_fixture(cls, root, weight='full_sft', stage='full_sft', hidden=16,
                      layers=2, heads=2, kv=1, seed=3, E=1, B=1):
        out_dir = os.path.join(root, 'out')
        ckp_dir = os.path.join(root, 'ckp')
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(ckp_dir, exist_ok=True)
        meta = rt_meta(stage=stage, session='sess-i6-%d-%s-%s' % (hidden, weight, stage),
                       E=E, B=B, hidden=hidden, layers=layers, heads=heads, kv=kv,
                       weight=weight)
        model = rt_model(seed, hidden=hidden, layers=layers, heads=heads, kv=kv)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        wobj, rdata = tu.make_pair_payloads(model, opt, None, E - 1, B, meta)
        wpath = os.path.join(out_dir, '%s_%d.pth' % (weight, hidden))
        rpath = os.path.join(ckp_dir, '%s_%d_resume.pth' % (weight, hidden))
        tu.commit_generation(wpath, rpath, wobj, rdata)
        tu.publish_final_output(wpath, rpath, meta, stage=stage,
                                session_id=meta['session_id'])
        return {'root': root, 'out': out_dir, 'ckp': ckp_dir, 'wpath': wpath,
                'rpath': rpath, 'meta': meta}

    def _write_jsonl(self, rows):
        self._ctr += 1
        directory = self._new_dir(self.tmp)
        path = os.path.join(directory, 'synthetic_%d.jsonl' % self._ctr)
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        return path

    def _sft_dataset(self, rows, max_length=160):
        import dataset.lm_dataset as lm
        return lm.SFTDataset(self._write_jsonl(rows), self.tok, max_length=max_length), lm

    @staticmethod
    def _bos_eos(tok):
        bos = tok('%sassistant\n' % tok.bos_token, add_special_tokens=False).input_ids
        eos = tok('<|im_end|>\n', add_special_tokens=False).input_ids
        return bos, eos

    def _scripted_model(self, script, captured=None):
        from model.model_wameed import WameedConfig, WameedForCausalLM
        model = WameedForCausalLM(WameedConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=self.vocab, use_moe=False))
        fn = self._scripted_fn(script, captured)
        model.forward = lambda input_ids, attention_mask=None, past_key_values=None, \
            use_cache=False, **kw: fn(input_ids)
        model.eval()
        return model

    def _scripted_fn(self, script, captured=None):
        vocab = self.vocab
        state = {'base': None, 'step': 0}

        def fn(input_ids):
            seq = input_ids.shape[1]
            if state['base'] is None or seq <= state['base']:
                state['base'] = seq
                state['step'] = 0
                if captured is not None:
                    captured.append(input_ids.detach().clone())
            logits = torch.zeros(input_ids.shape[0], seq, vocab)
            for b in range(input_ids.shape[0]):
                toks = script[b] if b < len(script) else script[0]
                t = toks[state['step']] if state['step'] < len(toks) else toks[-1]
                logits[b, -1, t] = 100.0
            state['step'] += 1
            return self._SimpleNamespace(logits=logits, past_key_values=None)

        return fn

    def test_sft_instruction_and_multiturn_match_runtime_at_answer_tokens(self):
        from unittest import mock
        import dataset.lm_dataset as lm
        q1 = 'ما عاصمة ليبيا؟'
        a1 = 'طرابلس.'
        q2 = 'وكم عدد سكانها؟'
        a2 = 'حوالي سبعة ملايين.'
        # Arabic single-turn instruction format: labels start at the first supervised answer token.
        ds, lm_mod = self._sft_dataset([{'instruction': q1, 'response': a1}])
        ids, labels = ds[0]
        lab = labels.tolist()
        first = next(i for i, v in enumerate(lab) if v != -100)
        self.assertEqual(lab[first], ids[first].item())
        self.assertEqual(ids[first:first + len(labels[labels != -100])].tolist(),
                         labels[labels != -100].tolist())
        self.assertEqual(labels[labels != -100].tolist(),
                         self.tok(a1 + '<|im_end|>\n', add_special_tokens=False).input_ids)
        runtime = rr.format_chat_input(self.tok, [{'role': 'user', 'content': q1}],
                                       open_thinking=False)
        self.assertNotIn(self.EMPTY, runtime)
        self.assertEqual(self.tok(runtime).input_ids, ids[:first].tolist())
        self.assertEqual(runtime, '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' % q1)
        # Arabic multi-turn conversations format (deterministic no-system + remove-empty path).
        rows = [{'conversations': [
            {'role': 'user', 'content': q1},
            {'role': 'assistant', 'content': a1},
            {'role': 'user', 'content': q2},
            {'role': 'assistant', 'content': a2}]}]
        with mock.patch.object(lm_mod.random, 'random', return_value=0.99):
            ds2, _ = self._sft_dataset(rows)
            ids2, labels2 = ds2[0]
        lab2 = labels2.tolist()
        first2 = next(i for i, v in enumerate(lab2) if v != -100)
        self.assertEqual(lab2[first2], ids2[first2].item())
        self.assertEqual(self.tok(runtime).input_ids, ids2[:first2].tolist())
        bos, _eos = self._bos_eos(self.tok)
        # locate the second assistant header to measure the final turn's answer start
        positions = [i for i in range(first2, len(ids2) - len(bos) + 1)
                     if ids2[i:i + len(bos)].tolist() == bos]
        self.assertTrue(positions, 'second assistant header missing in SFT tokens')
        second_answer = positions[0] + len(bos)
        self.assertEqual(lab2[second_answer], ids2[second_answer].item())
        runtime2 = rr.format_chat_input(self.tok, [
            {'role': 'user', 'content': q1},
            {'role': 'assistant', 'content': a1},
            {'role': 'user', 'content': q2}], open_thinking=False)
        self.assertNotIn(self.EMPTY, runtime2)
        self.assertEqual(self.tok(runtime2).input_ids, ids2[:second_answer].tolist())

    def test_literal_wrapper_text_preserved_in_user_content_and_sft(self):
        from unittest import mock
        import dataset.lm_dataset as lm
        simple = 'نص ' + self.EMPTY + ' عادي'
        anchored = 'بداية <|im_start|>assistant\n' + self.EMPTY + ' نهاية'
        for text in (simple, anchored):
            # direct helper removes only generated wrapper after assistant header
            rendered = ('<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%sجواب<|im_end|>\n'
                        % (text, self.EMPTY))
            post = lm.post_processing_chat(rendered, remove_empty_think=True)
            self.assertIn(text, post)
            self.assertIn('<|im_start|>assistant\nجواب', post)
            self.assertNotIn('<|im_end|>\n<|im_start|>assistant\n' + self.EMPTY, post)
            # runtime prompt masks/restores literal text and drops only the generated wrapper
            runtime = rr.format_chat_input(self.tok, [{'role': 'user', 'content': text}],
                                           open_thinking=False)
            self.assertIn(text, runtime)
            self.assertTrue(runtime.endswith('<|im_start|>assistant\n'))
            self.assertNotIn('<|im_end|>\n<|im_start|>assistant\n' + self.EMPTY, runtime)
        # SFT instruction dataset preserves literal wrapper in the user prompt prefix
        ds, _ = self._sft_dataset([{'instruction': simple, 'response': 'جواب.'}])
        ids, labels = ds[0]
        first = next(i for i, v in enumerate(labels.tolist()) if v != -100)
        runtime = rr.format_chat_input(self.tok, [{'role': 'user', 'content': simple}],
                                       open_thinking=False)
        self.assertEqual(self.tok(runtime).input_ids, ids[:first].tolist())
        lit_tokens = self.tok(self.EMPTY, add_special_tokens=False).input_ids
        found = any(ids[i:i + len(lit_tokens)].tolist() == lit_tokens
                    for i in range(0, first))
        self.assertTrue(found, 'literal wrapper text was removed from SFT user content')
        # conversations SFT path (deterministic removal) also preserves literal user text
        rows = [{'conversations': [
            {'role': 'user', 'content': anchored},
            {'role': 'assistant', 'content': 'جواب.'}]}]
        with mock.patch.object(lm.random, 'random', return_value=0.99):
            ds2, _ = self._sft_dataset(rows)
            ids2, _labels2 = ds2[0]
        conv_prompt = ds2.create_chat_prompt(rows[0]['conversations'], remove_empty_think=True)
        self.assertIn(anchored, conv_prompt)
        self.assertIn('<|im_start|>assistant\nجواب.', conv_prompt)
        lit_tokens = self.tok(self.EMPTY, add_special_tokens=False).input_ids
        self.assertTrue(any(ids2[i:i + len(lit_tokens)].tolist() == lit_tokens
                            for i in range(0, len(ids2) - len(lit_tokens))),
                        'literal wrapper text was removed from SFT conversation user content')
        runtime2 = rr.format_chat_input(self.tok, [{'role': 'user', 'content': anchored}],
                                        open_thinking=False)
        hdr = '<|im_start|>assistant\n'
        prefix = conv_prompt[:conv_prompt.rfind(hdr) + len(hdr)]
        self.assertEqual(self.tok(runtime2).input_ids, self.tok(prefix).input_ids)

    def test_intentional_thinking_and_tools_preserved(self):
        import dataset.lm_dataset as lm
        q = 'اشرح الفكرة'
        thinking = 'نفكر خطوة بخطوة'
        msgs = [{'role': 'user', 'content': q},
                {'role': 'assistant', 'content': 'جواب', 'reasoning_content': thinking},
                {'role': 'user', 'content': q}]
        runtime = rr.format_chat_input(self.tok, msgs, open_thinking=False)
        self.assertIn('<|im_start|>assistant\n<think>\n%s\n</think>\n\nجواب'
                      % thinking, runtime)
        self.assertNotIn(self.EMPTY, runtime)
        open_prompt = rr.format_chat_input(
            self.tok, [{'role': 'user', 'content': q}], open_thinking=True)
        self.assertEqual(open_prompt, '<|im_start|>user\n%s<|im_end|>\n'
                                      '<|im_start|>assistant\n<think>\n' % q)
        # SFT helper preserves explicit reasoning and strips only the empty wrapper
        ds, _ = self._sft_dataset([{'instruction': q, 'response': 'جواب.'}])
        prompt = ds.create_chat_prompt(
            [{'role': 'user', 'content': q},
             {'role': 'assistant', 'content': 'جواب', 'reasoning_content': thinking}],
            remove_empty_think=True)
        self.assertIn('<think>\n%s\n</think>\n\nجواب' % thinking, prompt)
        self.assertNotIn('<|im_start|>assistant\n' + self.EMPTY, prompt)
        # tools banner preserved, tool description literal wrapper kept, no runtime empty wrapper
        tools = [{'type': 'function', 'function': {
            'name': 'get_weather',
            'description': 'طقس ' + self.EMPTY + ' مدينة',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
        tool_prompt = rr.format_chat_input(
            self.tok, [{'role': 'user', 'content': q}], tools=tools, open_thinking=False)
        self.assertIn('<tools>', tool_prompt)
        self.assertIn('get_weather', tool_prompt)
        self.assertIn(self.EMPTY, tool_prompt)
        self.assertTrue(tool_prompt.endswith('<|im_start|>assistant\n'))
        self.assertNotIn('<|im_start|>assistant\n' + self.EMPTY, tool_prompt)
        # SFT tools branch preserves the literal wrapper inside the serialized tool definition
        conv = [{'role': 'system', 'content': 'sys', 'tools': json.dumps(tools)},
                {'role': 'user', 'content': q},
                {'role': 'assistant', 'content': 'جواب'}]
        sft_tools = ds.create_chat_prompt(conv, remove_empty_think=True)
        self.assertIn('<tools>', sft_tools)
        self.assertIn('get_weather', sft_tools)
        self.assertIn(self.EMPTY, sft_tools)
        self.assertIn('<|im_start|>assistant\nجواب', sft_tools)
        self.assertNotIn('<|im_start|>assistant\n' + self.EMPTY, sft_tools)

    def test_raw_continuation_stays_distinct(self):
        text = 'نص خام للاستمرار'
        raw = rr.format_pretrain_input(self.tok, text)
        self.assertEqual(raw, (self.tok.bos_token or '') + text)
        self.assertNotIn('<|im_start|>user\n', raw)
        self.assertNotIn('assistant\n', raw)
        self.assertNotIn(self.EMPTY, raw)
        chat = rr.format_chat_input(self.tok, [{'role': 'user', 'content': text}],
                                    open_thinking=False)
        self.assertNotEqual(raw, chat)
        self.assertEqual(self.tok(raw).input_ids, self.tok((self.tok.bos_token or '') + text).input_ids)

    def test_consumers_wire_shared_formatter(self):
        for rel in ('eval_llm.py', 'scripts/serve_openai_api.py',
                    'scripts/eval_toolcall.py', 'scripts/eval_understanding.py',
                    'scripts/web_demo.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertIn('format_chat_input', src, rel)
        for rel in ('scripts/serve_openai_api.py', 'scripts/web_demo.py'):
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            self.assertNotIn('apply_chat_template', src, rel)

    def test_api_nonstream_and_stream_prompt_parity_and_first_stop(self):
        import scripts.serve_openai_api as srv
        messages = [
            {'role': 'user', 'content': 'ما عاصمة ليبيا؟'},
            {'role': 'assistant', 'content': 'طرابلس.'},
            {'role': 'user', 'content': 'وكم عدد سكانها؟'}]
        expected_prompt = self.tok(rr.format_chat_input(
            self.tok, messages, open_thinking=False)).input_ids
        srv.device = 'cpu'
        srv.tokenizer = self.tok
        srv.CHAT_STOP = [self.DOC_END, self.TURN_END]
        for script, expected_text, forbidden in (
                ([[self.A, self.TURN_END, self.B]], 'a', 'b'),
                ([[self.B, self.DOC_END, self.A]], 'b', 'a')):
            captured = []
            srv.model = self._scripted_model(script, captured)
            req = srv.ChatRequest(model='wameed', messages=messages, stream=False,
                                  temperature=0.0, max_tokens=5)
            res = srv.chat_completions(req)
            content = res['choices'][0]['message']['content']
            self.assertEqual(content, self.tok.decode([self.token_for(expected_text)]))
            self.assertNotIn(forbidden, content)
            self.assertEqual(res['choices'][0]['finish_reason'], 'stop')
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_prompt])
        for script, expected_token, forbidden in (
                ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                ([[self.B, self.DOC_END, self.A]], self.B, 'a')):
            captured = []
            srv.model = self._scripted_model(script, captured)
            chunks = list(srv.generate_stream_response(
                messages, 0.0, 1.0, 5, None, False))
            self.assertFalse(any('"error"' in c for c in chunks), chunks)
            text = ''.join(json.loads(c)['choices'][0]['delta'].get('content', '')
                           for c in chunks if '"delta"' in c)
            self.assertEqual(text, self.tok.decode([expected_token]))
            self.assertNotIn(forbidden, text)
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_prompt])

    @staticmethod
    def token_for(letter):
        return {'a': 100, 'b': 101}[letter]

    def test_cli_main_prompt_parity_and_first_stop(self):
        import eval_llm as el
        fx = self._make_fixture(os.path.join(self._new_dir(self.tmp), 'cli'),
                                weight='full_sft', stage='full_sft', hidden=16,
                                layers=2, heads=2, kv=1, seed=71)
        prompt_text = 'ما عاصمة ليبيا؟'
        orig_init = el.init_model
        for script, token, forbidden in (
                ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                ([[self.B, self.DOC_END, self.A]], self.B, 'a')):
            captured = []
            holder = {}

            def wrapped_init(args):
                with self._ctx.redirect_stdout(self._io.StringIO()):
                    model, tokenizer, info = orig_init(args)
                model.forward = lambda input_ids, attention_mask=None, past_key_values=None, \
                    use_cache=False, **kw: holder['fn'](input_ids)
                return model, tokenizer, info

            holder['fn'] = self._scripted_fn(script, captured)
            el.init_model = wrapped_init
            out = self._io.StringIO()
            try:
                with self._ctx.redirect_stdout(out):
                    el.main(['--save_dir', fx['out'], '--load_from', MODEL_DIR,
                             '--device', 'cpu', '--prompts', prompt_text,
                             '--max_new_tokens', '5', '--temperature', '0',
                             '--top_p', '1.0', '--stop_at_sentence', '0',
                             '--show_speed', '0', '--open_thinking', '0'])
            finally:
                el.init_model = orig_init
            expected_prompt = self.tok(rr.format_chat_input(
                self.tok, [{'role': 'user', 'content': prompt_text}],
                open_thinking=False)).input_ids
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_prompt])
            printed = out.getvalue()
            self.assertIn(self.tok.decode([token]), printed)
            self.assertNotIn(forbidden, printed)

    def test_toolcall_and_understanding_prompt_parity_and_first_stop(self):
        import scripts.eval_toolcall as tc
        import scripts.eval_understanding as eu
        from pathlib import Path
        instruction = 'احسب 2+2'
        tools = tc.get_tools(['calculate_math'])
        messages = [{'role': 'user', 'content': instruction}]
        expected_tool_prompt = self.tok(rr.format_chat_input(
            self.tok, messages, tools=tools, open_thinking=False)).input_ids
        args = self._SimpleNamespace(max_new_tokens=5, temperature=0.01, top_p=1.0,
                                     device='cpu', show_speed=0)
        for script, token, forbidden in (
                ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                ([[self.B, self.DOC_END, self.A]], self.B, 'a')):
            captured = []
            model = self._scripted_model(script, captured)
            with self._ctx.redirect_stdout(self._io.StringIO()):
                response = tc.generate(model, self.tok, messages, tools, args)
            self.assertEqual(response, self.tok.decode([token]))
            self.assertNotIn(forbidden, response)
            self.assertTrue(captured)
            self.assertEqual(captured[0].tolist(), [expected_tool_prompt])
        fx = self._make_fixture(os.path.join(self._new_dir(self.tmp), 'und'),
                                weight='full_sft', stage='full_sft', hidden=16,
                                layers=2, heads=2, kv=1, seed=72)
        expected_chat_prompt = self.tok(rr.format_chat_input(
            self.tok, [{'role': 'user', 'content': instruction}],
            open_thinking=False)).input_ids
        orig_forward = WameedForCausalLM.forward
        try:
            for idx, (script, token, forbidden) in enumerate((
                    ([[self.A, self.TURN_END, self.B]], self.A, 'b'),
                    ([[self.B, self.DOC_END, self.A]], self.B, 'a'))):
                captured = []
                fn = self._scripted_fn(script, captured)

                def forward(self_model, input_ids, attention_mask=None,
                            past_key_values=None, use_cache=False, **kw):
                    return fn(input_ids)

                WameedForCausalLM.forward = forward
                outdir = Path(self._new_dir(self.tmp)) / ('preds_%d' % idx)
                result = eu.generate(Path(fx['wpath']),
                                     [('sft_fit', [{'instruction': instruction}])],
                                     outdir, 5, 16, 2)
                prediction = result[0][0]['prediction']
                self.assertEqual(prediction, self.tok.decode([token]))
                self.assertNotIn(forbidden, prediction)
                self.assertTrue(captured)
                self.assertEqual(captured[0].tolist(), [expected_chat_prompt])
        finally:
            WameedForCausalLM.forward = orig_forward
