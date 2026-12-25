"""P5.7.2 regression: prompt owner, adapters, parity and edge contracts."""
import ast
import hashlib
import inspect
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer
import dataset.lm_dataset as lm
import trainer.runtime_resolution as rr
from wameed.runtime.loading import resolution
from wameed.tokenization import prompts as prompts
from wameed.tokenization import special_tokens as st

EMPTY = '<think>\n\n</think>\n\n'
HEADER = '<|im_start|>assistant\n'
SENT = 'WAMEED_EMPTY_REASONING_SENTINEL_9f3a7c'
ARABIC = '  ما   عاصمة   ليبيا؟ \n'
LITERAL_USER = ('نص ' + EMPTY + ' و ' + HEADER + EMPTY
                + ' ونهاية ' + SENT + ' و' + SENT + '_x')
LITERAL_SIMPLE = 'نص ' + EMPTY + ' و' + SENT + ' و' + SENT + '_x'
TOOLS = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'أداة ' + EMPTY + ' للطقس ' + SENT + ' ' + SENT + '_x',
        'parameters': {'type': 'object', 'properties': {
            'city': {'type': 'string',
                     'description': 'اسم المدينة ' + EMPTY}}},
    },
}]


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha_ids(ids):
    return sha_text(json.dumps(ids))


class PromptOwnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))

    def test_owner_bindings_signatures_and_moved_definitions(self):
        self.assertEqual(prompts.EMPTY_REASONING_WRAPPER, EMPTY)
        self.assertEqual(prompts._ASSISTANT_HEADER, HEADER)
        self.assertEqual(prompts._MASK_BASE, SENT)
        self.assertEqual(rr.EMPTY_REASONING_WRAPPER, EMPTY)
        self.assertEqual(rr._MASK_BASE, SENT)
        self.assertEqual(lm.EMPTY_REASONING_WRAPPER, EMPTY)
        self.assertEqual(lm._ASSISTANT_HEADER, HEADER)
        self.assertEqual(lm._MASK_BASE, SENT)
        self.assertIs(rr.format_chat_input, prompts.format_chat_input)
        self.assertIs(rr.format_pretrain_input, prompts.format_pretrain_input)
        self.assertIs(rr.resolve_context_limit, prompts.resolve_context_limit)
        for name in ('_choose_sentinel', '_mask_wrapper_strings',
                     '_mask_literal_wrappers'):
            self.assertIs(getattr(rr, name), getattr(prompts, name))
            self.assertIs(getattr(lm, name), getattr(prompts, name))

        self.assertEqual(str(inspect.signature(prompts.format_chat_input)),
                         '(tokenizer, messages, tools=None, open_thinking=False)')
        self.assertEqual(str(inspect.signature(prompts.format_pretrain_input)),
                         '(tokenizer, text)')
        self.assertEqual(
            str(inspect.signature(prompts.resolve_context_limit)),
            '(tokenizer, model=None, max_position_embeddings=None)')
        self.assertEqual(
            str(inspect.signature(prompts.prepare_generation_inputs)),
            '(tokenizer, text, max_new_tokens, *, model=None, '
            'max_position_embeddings=None, device=None)')
        self.assertEqual(
            str(inspect.signature(rr.prepare_generation_inputs)),
            '(tokenizer, text, max_new_tokens, *, model=None, '
            'max_position_embeddings=None, device=None)')
        self.assertEqual(
            str(inspect.signature(lm._render_chat_prompt)),
            '(tokenizer, messages, tools=None, add_generation_prompt=False, '
            'remove_empty_think=None, empty_think_ratio=0.2)')
        self.assertEqual(
            str(inspect.signature(lm.post_processing_chat)),
            '(prompt_content, empty_think_ratio=0.2, remove_empty_think=None)')

        with open(os.path.join(ROOT, 'wameed', 'tokenization', 'prompts.py'),
                  encoding='utf-8') as f:
            tree = ast.parse(f.read())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module)
        self.assertEqual(imports, {'torch', 'wameed.tokenization'})

        moved = {
            'wameed/tokenization/prompts.py': {
                '_choose_sentinel', '_mask_wrapper_strings', '_mask_literal_wrappers',
                'format_chat_input', 'format_pretrain_input', 'resolve_context_limit',
                'prepare_generation_inputs'},
            'trainer/runtime_resolution.py': {
                '_choose_sentinel', '_mask_wrapper_strings', '_mask_literal_wrappers',
                'format_chat_input', 'format_pretrain_input', 'resolve_context_limit'},
            'dataset/lm_dataset.py': {
                '_choose_sentinel', '_mask_wrapper_strings', '_mask_literal_wrappers'},
        }
        for rel, names in moved.items():
            with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
                src = f.read()
            tree = ast.parse(src, filename=rel)
            defs = {node.name for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
            if rel == 'wameed/tokenization/prompts.py':
                self.assertTrue(names.issubset(defs), rel)
            else:
                self.assertFalse(names & defs, rel)
                self.assertIn('_prompts', src, rel)
        with open(os.path.join(ROOT, 'dataset', 'lm_dataset.py'),
                  encoding='utf-8') as f:
            dataset_src = f.read()
        self.assertIn('def post_processing_chat(', dataset_src)
        self.assertIn('def _render_chat_prompt(', dataset_src)

    def test_runtime_render_text_and_ids_match_base_contracts(self):
        cases = {
            'one_turn_ar_ws': (
                [{'role': 'user', 'content': ARABIC}], None, False,
                '7bfa44860c99cb17b5450008b7c94f1af102c567a63f6907bdb92860d95e6384',
                'e3a0a3a280a2c34d8d06a2c7120915e46a3a6a39a375da429d78bd3b34e3c93d'),
            'one_turn_ar_open': (
                [{'role': 'user', 'content': ARABIC}], None, True,
                '2bcde5a4860bdd01b503fc7b7bf6fe55408f163ba1be37aa747556f8f30002a9',
                'e5245ec00d275de84ea7f7b631ed9c8a0b0355a801fab8c188877cff73b23b60'),
            'multi_reasoning': (
                [{'role': 'user', 'content': 'س1'},
                 {'role': 'assistant', 'content': 'ج1', 'reasoning_content': 'سبب'},
                 {'role': 'user', 'content': 'س2'}], None, False,
                'b92362dd08266011b8f7a1d2e8cbf728d929af4bc38ddbe3a38691c580e94fbc',
                'c539a9f9c3f012175487eaba9b147e54354ec427c1be69dae5db9fecaf8add70'),
            'multi_content_think': (
                [{'role': 'user', 'content': 'س'},
                 {'role': 'assistant',
                  'content': '<think>\nداخلي\n</think>\n\nظاهر'},
                 {'role': 'user', 'content': 'س2'}], None, False,
                'cb4a9b2e9ed3f303d30bb3096cd72920706900889c7a0a9808321a254cb353d2',
                '67affdcdc4da2982a9fa61ffdb5e8efd89b2e6cfc0a9bbd8e12de35b1e0119c3'),
            'tools_literal_collision': (
                [{'role': 'system',
                  'content': 'نظام ' + EMPTY + ' ' + SENT + ' ' + SENT + '_x'},
                 {'role': 'user', 'content': LITERAL_USER}], TOOLS, False,
                '346292e797d8eb2e40bcfd098d44e9266f0b75c46e295e5f2b5847bebc8541c2',
                '289c8378d63fccd8170751987e001fe0e47bd59ea2241f807a21949359092c02'),
            'tool_role_history': (
                [{'role': 'system', 'content': 'نظام'},
                 {'role': 'user', 'content': 'سؤال'},
                 {'role': 'assistant', 'content': 'سند'},
                 {'role': 'tool', 'content': 'نتيجة ' + EMPTY + ' ' + SENT},
                 {'role': 'user', 'content': 'تابع'}], TOOLS, True,
                '7ba49945dd5262bc0ebed951a01489381be5cfb6fde8e4553301edc954ae286f',
                '0eebf7ab248a86740dc6d388fc5276da67a560ee4606b7a2a7bc84b844a0cf16'),
            'whitespace_history': (
                [{'role': 'system', 'content': '  نظام\n\n '},
                 {'role': 'user', 'content': '   سؤال  \n '},
                 {'role': 'assistant', 'content': '  جواب  '},
                 {'role': 'user', 'content': '   '}], None, True,
                'df1e3518b9f9bd94d80a2a1bea9908038f074bdb764e48e0a62d189885371fd4',
                '27c1e036d5f84587f1a3e34fe2ba9c28922a81d267e8202cf73f8bdb0603bcae'),
        }
        for name, (messages, tools, open_think, text_sha, ids_sha) in cases.items():
            with self.subTest(name=name):
                rendered = rr.format_chat_input(
                    self.tok, messages, tools=tools, open_thinking=open_think)
                self.assertEqual(sha_text(rendered), text_sha, name)
                ids = self.tok(rendered).input_ids
                self.assertEqual(sha_ids(ids), ids_sha, name)
                if name == 'tools_literal_collision':
                    self.assertIn(LITERAL_USER, rendered)
                    self.assertIn(SENT, rendered)
                    self.assertIn(SENT + '_x', rendered)
                    self.assertIn('get_weather', rendered)
                if name == 'tool_role_history':
                    self.assertIn('<tool_response>', rendered)
                    self.assertIn('نتيجة ' + EMPTY + ' ' + SENT, rendered)

        raw = rr.format_pretrain_input(self.tok, ARABIC)
        self.assertEqual(
            sha_text(raw),
            '9e3ae92b4ff6df6be1bb40f382ec3e4bc4833cb364fa562ea06479ba65d9c8f8')
        self.assertEqual(
            sha_ids(self.tok(raw, add_special_tokens=False).input_ids),
            'fc0b33c6d01955c5ba2467da66aa635a72a49ea2d1e955b5e3cef9a58e7d00b8')

    def test_dataset_render_and_post_processing_contracts_match_base(self):
        self.assertEqual(
            lm.post_processing_chat(HEADER + EMPTY + 'x', remove_empty_think=True),
            HEADER + 'x')
        self.assertEqual(
            lm.post_processing_chat(HEADER + EMPTY + 'x', remove_empty_think=False),
            HEADER + EMPTY + 'x')
        post_cases = {
            'multi_boundary': (
                '<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n' + EMPTY
                + 'a<|im_end|>\n<|im_start|>assistant\n' + EMPTY
                + 'b<|im_end|>\n<|im_start|>assistant\n' + EMPTY + 'c',
                '49864b82ab7e6ea9eac355908b3fcf54ae261b5929238d0f06413b06aef1bf19',
                '824287b0ff5fd47db1d82a01f28d82e1c26133def46906874acd18cba8e0abb1'),
            'literal_user_only': (
                '<|im_start|>user\n' + EMPTY
                + 'x<|im_end|>\n<|im_start|>assistant\n' + EMPTY + 'جواب',
                'ef6c6af1d9fc08da07ac9046c3bea7865f7b1905b3761af1e3f0e46e94521ae5',
                '83e9ef47b639d60e17390b916589c55da8226b83cf1e624d1b91ec405e28992b'),
            'no_marker': (
                '<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\nجواب',
                '3a47babb7b5775f7acb5da45ca44df8295df1b0576c5ac5a1f7c173ba7f005ea',
                '3a47babb7b5775f7acb5da45ca44df8295df1b0576c5ac5a1f7c173ba7f005ea'),
        }
        for name, (text, true_sha, false_sha) in post_cases.items():
            with self.subTest(name=name):
                self.assertEqual(
                    sha_text(lm.post_processing_chat(text, remove_empty_think=True)),
                    true_sha, name)
                self.assertEqual(
                    sha_text(lm.post_processing_chat(text, remove_empty_think=False)),
                    false_sha, name)

        no_marker = post_cases['no_marker'][0]
        with mock.patch.object(lm.random, 'random', return_value=0.99) as draw:
            self.assertEqual(lm.post_processing_chat(no_marker), no_marker)
            draw.assert_not_called()
        with mock.patch.object(lm.random, 'random', return_value=0.1) as draw:
            self.assertEqual(lm.post_processing_chat(no_marker), no_marker)
            draw.assert_not_called()
        with mock.patch.object(lm.random, 'random', return_value=0.99) as draw:
            self.assertEqual(lm.post_processing_chat(HEADER + EMPTY + 'x'), HEADER + 'x')
            self.assertEqual(draw.call_count, 1)

        self.assertEqual(
            lm._choose_sentinel({'content': SENT + '_x'}, None), SENT + '_x_x')
        render_messages = [
            {'role': 'system',
             'content': 'نظام ' + EMPTY + ' ' + SENT + ' ' + SENT + '_x'},
            {'role': 'user', 'content': LITERAL_USER},
            {'role': 'assistant', 'content': 'جواب', 'reasoning_content': 'سبب'},
            {'role': 'user', 'content': ARABIC}]
        rendered = lm._render_chat_prompt(
            self.tok, render_messages, tools=TOOLS, add_generation_prompt=False,
            remove_empty_think=True)
        self.assertEqual(
            sha_text(rendered),
            '3d42c2b983a96f4cac7bc72704aec7412eacaa303d057e6cde4bad1975752fc4')
        self.assertEqual(
            sha_ids(self.tok(rendered).input_ids),
            '6bfbd62989cbba03001f11462f591a0f6714908f3278e6d582c505b1165be56f')
        self.assertIn(LITERAL_USER, rendered)
        self.assertIn('get_weather', rendered)
        self.assertIn(EMPTY, rendered)

    def test_sft_prefix_parity_and_pretrain_mode(self):
        work = tempfile.mkdtemp(prefix='wameed_p57_prompt_')
        self.addCleanup(shutil.rmtree, work, True)
        instr_rows = [
            {'instruction': ARABIC, 'response': 'طرابلس.'},
            {'instruction': LITERAL_USER, 'response': 'جواب <|im_end|>'},
            {'instruction': LITERAL_SIMPLE, 'response': 'جواب'},
        ]
        conv_rows = [
            {'conversations': [
                {'role': 'user', 'content': ARABIC},
                {'role': 'assistant', 'content': 'طرابلس.', 'reasoning_content': 'سبب'},
                {'role': 'user', 'content': LITERAL_USER},
                {'role': 'assistant', 'content': 'جواب'}]},
            {'conversations': [
                {'role': 'system', 'content': 'نظام',
                 'tools': json.dumps(TOOLS, ensure_ascii=False)},
                {'role': 'user', 'content': 'الطقس؟'},
                {'role': 'assistant', 'content': 'حسنًا',
                 'tool_calls': json.dumps(
                     [{'function': {'name': 'get_weather',
                                    'arguments': '{"city":"طرابلس"}'}}],
                     ensure_ascii=False)}]},
        ]
        instr_path = os.path.join(work, 'sft_instr.jsonl')
        conv_path = os.path.join(work, 'sft_conv.jsonl')
        with open(instr_path, 'w', encoding='utf-8') as f:
            for row in instr_rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        with open(conv_path, 'w', encoding='utf-8') as f:
            for row in conv_rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        sft = lm.SFTDataset(instr_path, self.tok, max_length=128)
        sft_conv = lm.SFTDataset(conv_path, self.tok, max_length=256)
        self.assertTrue(sft.instruction_format)
        self.assertFalse(sft_conv.instruction_format)
        with mock.patch.object(lm.random, 'random', return_value=0.99):
            i0, l0 = sft[0]
            i1, l1 = sft[1]
            i2, l2 = sft[2]
            c0, cl0 = sft_conv[0]
            c1, cl1 = sft_conv[1]
        expected_rows = {
            'instr0': (i0, l0, '1615761e887f1e6265564f6ad368d7d8789b7752195cd87e405181894f6fbdd2',
                       '544f9cb6b2ea5b247c01dcc592bbe60084f01b54cdb2d5ec212032366bd2b22b'),
            'instr1': (i1, l1, '714c83b2ed2cde3a63cd7ace39f3a92cb4d6f755a59b6412189c562e4480b08e',
                       'dc3b9c345995812f78ae32c5a6fdbcad5ccbef6571e3ed1a1f08feb367bcf439'),
            'conv0': (c0, cl0, 'fb8b2fabcd9f878e8401fd4fd8cc32bb03f2c208ec82665604fc7a281e417bf9',
                      'f481e818a0a22a54b9fc1de029db5b59744893499ba739fe3bd3a8c629998b01'),
            'conv1': (c1, cl1, 'e77e8aa835f4f772ce34762074d4ff1c7131bc7e37140ca467e001e3456c710b',
                      '89a20210a3fad8871b6f0336ebc342bcee8f9352ffde280220bc9b8db7ca6924'),
        }
        for name, (ids, labels, ids_sha, labels_sha) in expected_rows.items():
            self.assertEqual(sha_ids(ids.tolist()), ids_sha, name)
            self.assertEqual(sha_ids(labels.tolist()), labels_sha, name)

        def instruction_prefix(ids, labels):
            lab = labels.tolist()
            first = next(i for i, value in enumerate(lab) if value != -100)
            return ids[:first].tolist()

        def conversation_prefix(conversations):
            prompt = sft_conv.create_chat_prompt(conversations,
                                                 remove_empty_think=True)
            cut = prompt.rfind(HEADER) + len(HEADER)
            return self.tok(prompt[:cut]).input_ids

        parity_cases = [
            ('instr0', instruction_prefix(i0, l0),
             [{'role': 'user', 'content': ARABIC}], None),
            ('instr2', instruction_prefix(i2, l2),
             [{'role': 'user', 'content': LITERAL_SIMPLE}], None),
            ('conv0', conversation_prefix(conv_rows[0]['conversations']),
             [{'role': 'user', 'content': ARABIC},
              {'role': 'assistant', 'content': 'طرابلس.', 'reasoning_content': 'سبب'},
              {'role': 'user', 'content': LITERAL_USER}], None),
            ('conv1', conversation_prefix(conv_rows[1]['conversations']),
             [{'role': 'system', 'content': 'نظام'},
              {'role': 'user', 'content': 'الطقس؟'}], TOOLS),
        ]
        for name, prefix, messages, tools in parity_cases:
            with self.subTest(name=name):
                runtime = rr.format_chat_input(
                    self.tok, messages, tools=tools, open_thinking=False)
                runtime_ids = self.tok(runtime).input_ids
                self.assertEqual(runtime_ids, prefix, name)
                if name == 'conv0':
                    self.assertEqual(
                        sha_ids(runtime_ids),
                        '7508a974c7fb2dba821782f2d425b4f9c32737913fe2e7e9fa16e183e3dfbfbd')
                if name == 'conv1':
                    self.assertEqual(
                        sha_ids(runtime_ids),
                        'ed9e016d975695eb6906c80cc3dd2eba4bf103c346e15ef4f672c8e7649592fa')

        pretrain_path = os.path.join(work, 'pretrain.jsonl')
        with open(pretrain_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'text': ARABIC}, ensure_ascii=False) + '\n')
        pretrain = lm.PretrainDataset(pretrain_path, self.tok, max_length=32)
        input_ids, labels = pretrain[0]
        raw_ids = self.tok(ARABIC, add_special_tokens=False).input_ids
        expected = [self.tok.bos_token_id] + raw_ids + [self.tok.eos_token_id]
        self.assertEqual(input_ids.tolist()[:len(expected)], expected)
        self.assertEqual(labels.tolist()[:len(expected)], expected)
        self.assertEqual(labels.tolist()[len(expected):],
                         [-100] * (32 - len(expected)))
        self.assertEqual(rr.format_pretrain_input(self.tok, ARABIC),
                         '<|im_start|>' + ARABIC)

        resolved = rr.resolve_special_ids(self.tok, strict=True)
        self.assertEqual(resolved['raw_stop'], [0])
        self.assertEqual(rr.chat_stop_ids(self.tok), [0, 2])
        ids = torch.tensor([10, 2, 11, 0])
        self.assertEqual(rr.cut_after_first_stop(ids, [0, 2]).tolist(), [10])
        self.assertEqual(rr.cut_after_first_stop(ids, 0).tolist(), [10, 2, 11])
        self.assertEqual(rr.cut_after_first_stop(ids, None).tolist(), [10, 2, 11, 0])
        self.assertEqual(rr.cut_after_first_stop(torch.tensor([0]), [0, 2]).tolist(), [])
        self.assertEqual(rr.cut_after_first_stop(torch.tensor([10]), [0, 2]).tolist(), [10])

    def test_context_limits_and_generation_input_error_contract(self):
        tok = self.tok
        for fn in (rr.resolve_context_limit, prompts.resolve_context_limit):
            self.assertEqual(fn(tok, max_position_embeddings=128), 128)
            self.assertEqual(fn(tok), 131072)
            self.assertEqual(fn(tok, max_position_embeddings=10**12), 32768)
            self.assertEqual(fn(tok, max_position_embeddings=0), 32768)
            self.assertEqual(fn(tok, max_position_embeddings=-5), 32768)
            self.assertEqual(fn(tok, max_position_embeddings=True), 32768)
            self.assertEqual(fn(tok, max_position_embeddings=12.0), 32768)
            self.assertEqual(fn(tok, max_position_embeddings='64'), 32768)
            self.assertEqual(fn(tok, model=type('M', (), {
                'config': type('C', (), {'max_position_embeddings': 333})()})()), 333)
            self.assertEqual(fn(type('T', (), {'model_max_length': 10**30})()), 32768)

        pgi = rr.prepare_generation_inputs(
            tok, ARABIC, 4, max_position_embeddings=64, device='cpu')
        pgi_pkg = prompts.prepare_generation_inputs(
            tok, ARABIC, 4, max_position_embeddings=64, device='cpu')
        for enc in (pgi, pgi_pkg):
            self.assertEqual(enc['input_ids'].tolist(),
                             [[256, 456, 256, 256, 5356, 256, 256, 4419, 692, 256, 234]])
            self.assertEqual(enc['attention_mask'].tolist(), [[1] * 11])

        errors = [
            ('', 4, 64, 'prompt text must be a non-empty string'),
            (ARABIC, True, 64,
             'max_new_tokens must be a positive integer, got True'),
            (ARABIC, 0, 64,
             'max_new_tokens must be a positive integer, got 0'),
            (ARABIC * 20, 4, 16,
             'prompt length 220 exceeds context limit 16; refusing silent truncation'),
            (ARABIC, 1000, 64,
             'prompt length 11 + max_new_tokens 1000 exceeds context limit 64; '
             'refusing silent truncation of required content'),
        ]
        for text, budget, limit, message in errors:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as ctx:
                    rr.prepare_generation_inputs(
                        tok, text, budget, max_position_embeddings=limit)
                exc = ctx.exception
                self.assertIs(type(exc), resolution.ResolutionError)
                self.assertEqual(exc.code, rr.E_DIMS)
                self.assertEqual(str(exc), message)
                with self.assertRaises(Exception) as pkg_ctx:
                    prompts.prepare_generation_inputs(
                        tok, text, budget, max_position_embeddings=limit)
                self.assertIs(type(pkg_ctx.exception), st.ResolutionError)
                self.assertEqual(pkg_ctx.exception.code, st.E_DIMS)
                self.assertEqual(str(pkg_ctx.exception), message)

        with mock.patch.object(rr, 'resolve_context_limit',
                               side_effect=AssertionError('must validate args first')):
            with self.assertRaises(rr.ResolutionError) as ctx:
                rr.prepare_generation_inputs(tok, '', 4)
            self.assertEqual(ctx.exception.code, rr.E_DIMS)
        with mock.patch.object(rr, 'resolve_context_limit', return_value=5):
            with self.assertRaises(rr.ResolutionError) as ctx:
                rr.prepare_generation_inputs(tok, ARABIC, 1)
            self.assertEqual(
                str(ctx.exception),
                'prompt length 11 exceeds context limit 5; refusing silent truncation')


if __name__ == '__main__':
    unittest.main()
