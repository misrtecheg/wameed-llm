"""P5.7.2 pre-move contracts: prompt rendering, SFT labels and input budgets."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer
import dataset.lm_dataset as lm
import trainer.runtime_resolution as rr

EMPTY = '<think>\n\n</think>\n\n'
SENT = 'WAMEED_EMPTY_REASONING_SENTINEL_9f3a7c'
ARABIC = '  ما   عاصمة   ليبيا؟ \n'
LITERAL_USER = ('نص ' + EMPTY + ' و <|im_start|>assistant\n' + EMPTY
                + ' ونهاية ' + SENT)
TOOLS = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'أداة ' + EMPTY + ' للطقس ' + SENT,
        'parameters': {'type': 'object', 'properties': {
            'city': {'type': 'string',
                     'description': 'اسم المدينة ' + EMPTY}}},
    },
}]


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def canon_sha(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                     separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


class PromptContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))

    def test_chat_and_pretrain_rendering_contracts(self):
        tok = self.tok
        cases = {
            'single_ar': ([{'role': 'user', 'content': ARABIC}], None, False),
            'single_ar_open': ([{'role': 'user', 'content': ARABIC}], None, True),
            'multi_history': ([
                {'role': 'user', 'content': 'س1'},
                {'role': 'assistant', 'content': 'ج1', 'reasoning_content': 'سبب'},
                {'role': 'user', 'content': 'س2'}], None, False),
            'assistant_content_think': ([
                {'role': 'user', 'content': 'س'},
                {'role': 'assistant',
                 'content': '<think>\nداخلي\n</think>\n\nظاهر'},
                {'role': 'user', 'content': 'س2'}], None, False),
            'literal_nested': ([
                {'role': 'system', 'content': 'نظام ' + EMPTY + ' ' + SENT},
                {'role': 'user', 'content': LITERAL_USER}], None, False),
            'tools': ([
                {'role': 'system', 'content': 'أنت مساعد'},
                {'role': 'user', 'content': 'الطقس؟'}], TOOLS, False),
            'tools_literal': ([
                {'role': 'system', 'content': 'نظام ' + EMPTY},
                {'role': 'user', 'content': LITERAL_USER}], TOOLS, False),
            'whitespace': ([
                {'role': 'system', 'content': '  نظام\n\n '},
                {'role': 'user', 'content': '   سؤال  \n '},
                {'role': 'assistant', 'content': '  جواب  '},
                {'role': 'user', 'content': '   '}], None, True),
        }
        expected_text = {
            'single_ar': '7bfa44860c99cb17b5450008b7c94f1af102c567a63f6907bdb92860d95e6384',
            'single_ar_open': '2bcde5a4860bdd01b503fc7b7bf6fe55408f163ba1be37aa747556f8f30002a9',
            'multi_history': 'b92362dd08266011b8f7a1d2e8cbf728d929af4bc38ddbe3a38691c580e94fbc',
            'assistant_content_think': 'cb4a9b2e9ed3f303d30bb3096cd72920706900889c7a0a9808321a254cb353d2',
            'literal_nested': 'e9ae8188f91f4836291e336b145da31551ed2c852f34b1a1619084461b437d06',
            'tools': '523e1c2a095ff9ef11c56e88b5a64e0f81aaef6418b64bbf31d38a3e9226c302',
            'tools_literal': '89d836c38af68f32fbda381ae4f0f263b16058aae62269b1213ca5870065bef0',
            'whitespace': 'df1e3518b9f9bd94d80a2a1bea9908038f074bdb764e48e0a62d189885371fd4',
        }
        expected_ids = {
            'single_ar': 'e3a0a3a280a2c34d8d06a2c7120915e46a3a6a39a375da429d78bd3b34e3c93d',
            'single_ar_open': 'e5245ec00d275de84ea7f7b631ed9c8a0b0355a801fab8c188877cff73b23b60',
            'multi_history': 'c539a9f9c3f012175487eaba9b147e54354ec427c1be69dae5db9fecaf8add70',
            'assistant_content_think': '67affdcdc4da2982a9fa61ffdb5e8efd89b2e6cfc0a9bbd8e12de35b1e0119c3',
            'literal_nested': '3237796a50b21c70acbb56d14d2342c425b9994ebbf37ee5774f68ac77ece883',
            'tools': '522028359bb65d1b1c62e130ade265f9c572563719be849f41e37fba4d268953',
            'tools_literal': '9e622c28bc6f34f0f890e71a63fd8e90b3fab0dd37303aa2cb3bafd93397714e',
            'whitespace': '27c1e036d5f84587f1a3e34fe2ba9c28922a81d267e8202cf73f8bdb0603bcae',
        }
        for name, (msgs, tls, open_think) in cases.items():
            rendered = rr.format_chat_input(
                tok, msgs, tools=tls, open_thinking=open_think)
            self.assertEqual(sha_text(rendered), expected_text[name], name)
            ids = tok(rendered).input_ids
            self.assertEqual(sha_text(json.dumps(ids)), expected_ids[name], name)
        rendered_single = rr.format_chat_input(tok, cases['single_ar'][0])
        self.assertEqual(rendered_single,
                         '<|im_start|>user\n' + ARABIC
                         + '<|im_end|>\n<|im_start|>assistant\n')
        literal = rr.format_chat_input(tok, cases['literal_nested'][0])
        self.assertIn(LITERAL_USER, literal)
        self.assertIn(SENT, literal)
        self.assertEqual(rr.format_pretrain_input(tok, ARABIC),
                         '<|im_start|>' + ARABIC)
        self.assertEqual(
            tok(rr.format_pretrain_input(tok, ARABIC),
                add_special_tokens=False).input_ids,
            [1, 256, 456, 256, 256, 5356, 256, 256, 4419, 692, 256, 234])

    def test_post_processing_and_render_helpers(self):
        self.assertEqual(lm.post_processing_chat(
            '<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n'
            + EMPTY + 'a<|im_end|>\n<|im_start|>assistant\n' + EMPTY + 'b',
            remove_empty_think=True),
            '<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n'
            'a<|im_end|>\n<|im_start|>assistant\nb')
        self.assertEqual(lm.post_processing_chat(
            '<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n'
            + EMPTY + 'a<|im_end|>\n', remove_empty_think=False),
            '<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n'
            + EMPTY + 'a<|im_end|>\n')
        with mock.patch.object(lm.random, 'random', return_value=0.99):
            self.assertEqual(lm.post_processing_chat(
                '<|im_start|>assistant\n' + EMPTY + 'a'),
                '<|im_start|>assistant\na')
        rendered = lm._render_chat_prompt(
            self.tok, [
                {'role': 'user', 'content': LITERAL_USER},
                {'role': 'assistant', 'content': 'جواب',
                 'reasoning_content': 'سبب'},
                {'role': 'user', 'content': ARABIC}],
            tools=None, add_generation_prompt=False, remove_empty_think=True)
        self.assertEqual(
            sha_text(rendered),
            '14e77c17d09f619bf383fd2ad8e6e061eec67787534c5af1063af70647bb8fc1')
        self.assertIn(LITERAL_USER, rendered)

    def test_sft_dataset_rows_labels_and_prompts(self):
        work = tempfile.mkdtemp(prefix='wameed_p57_sft_')
        self.addCleanup(shutil.rmtree, work, True)
        instr_path = os.path.join(work, 'sft_instr.jsonl')
        with open(instr_path, 'w', encoding='utf-8') as f:
            for row in [
                    {'instruction': ARABIC, 'response': 'طرابلس.'},
                    {'instruction': LITERAL_USER,
                     'response': 'جواب <|im_end|>'}]:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        conv_path = os.path.join(work, 'sft_conv.jsonl')
        convs = [
            {'conversations': [
                {'role': 'user', 'content': ARABIC},
                {'role': 'assistant', 'content': 'طرابلس.',
                 'reasoning_content': 'سبب'},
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
        with open(conv_path, 'w', encoding='utf-8') as f:
            for row in convs:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        sft = lm.SFTDataset(instr_path, self.tok, max_length=96)
        sft_conv = lm.SFTDataset(conv_path, self.tok, max_length=160)
        self.assertTrue(sft.instruction_format)
        self.assertFalse(sft_conv.instruction_format)
        self.assertEqual(list(sft.bos_id), [1, 5857, 118, 5065, 119, 3077, 119, 234])
        self.assertEqual(list(sft.eos_id), [2, 234])
        self.assertEqual(list(sft_conv.bos_id), list(sft.bos_id))
        self.assertEqual(list(sft_conv.eos_id), [0, 234])
        with mock.patch.object(lm.random, 'random', return_value=0.99):
            i0, l0 = sft[0]
            i1, l1 = sft[1]
            c0, cl0 = sft_conv[0]
            c1, cl1 = sft_conv[1]
        rows = {
            'instr0': {'ids': i0.tolist(), 'labels': l0.tolist()},
            'instr1': {'ids': i1.tolist(), 'labels': l1.tolist()},
            'conv0': {'ids': c0.tolist(), 'labels': cl0.tolist()},
            'conv1': {'ids': c1.tolist(), 'labels': cl1.tolist()},
        }
        expected_rows = {
            'instr0': 'b3c793bff5d6cf1f6fba6e74c87ec9659ae2f59a2d62e4a14672758ce11243a3',
            'instr1': '4b55fa7225679f2e3ad4e8a940fe03a93ee23d9523e32d0d833876fa827d8b10',
            'conv0': '0a46ae52d70e37380c17b031aa66347d77c441b3a20dd8a978909fb522571044',
            'conv1': '2f7bcf4d0c593306e45499d05ba5fb594416815f8ea8e812553da06aa68063e1',
        }
        for name, row in rows.items():
            self.assertEqual(canon_sha(row), expected_rows[name], name)
        self.assertEqual(
            sha_text(sft_conv.create_chat_prompt(convs[0]['conversations'],
                                                 remove_empty_think=True)),
            '8d8f928309260f563655033be179352aba481156bdda871a74b90de2fa18e64a')
        self.assertEqual(
            sha_text(sft_conv.create_chat_prompt(convs[1]['conversations'],
                                                 remove_empty_think=True)),
            '3c9505d664058a06d6df689b71d4b6527fd1f9b980cfc383cc67e0bffbf9cb0c')

    def test_context_limits_and_generation_input_errors(self):
        tok = self.tok
        self.assertEqual(rr.resolve_context_limit(tok, max_position_embeddings=128), 128)
        self.assertEqual(rr.resolve_context_limit(tok), 131072)
        self.assertEqual(
            rr.resolve_context_limit(tok, max_position_embeddings=10**12), 32768)
        self.assertEqual(
            rr.resolve_context_limit(tok, max_position_embeddings=True), 32768)
        self.assertEqual(
            rr.resolve_context_limit(
                tok, model=SimpleNamespace(
                    config=SimpleNamespace(max_position_embeddings=333))), 333)
        pgi = rr.prepare_generation_inputs(
            tok, ARABIC, 4, max_position_embeddings=64, device='cpu')
        self.assertEqual(sorted(pgi.keys()),
                         ['attention_mask', 'input_ids', 'token_type_ids'])
        self.assertEqual(pgi['input_ids'].tolist(),
                         [[256, 456, 256, 256, 5356, 256, 256, 4419, 692, 256, 234]])
        self.assertEqual(pgi['attention_mask'].tolist(), [[1] * 11])
        errors = [
            ('', 4, 64, 'prompt text must be a non-empty string'),
            (ARABIC, True, 64,
             'max_new_tokens must be a positive integer, got True'),
            (ARABIC * 20, 4, 16,
             'prompt length 220 exceeds context limit 16; refusing silent truncation'),
            (ARABIC, 1000, 64,
             'prompt length 11 + max_new_tokens 1000 exceeds context limit 64; '
             'refusing silent truncation of required content'),
        ]
        for text, budget, limit, message in errors:
            with self.assertRaises(Exception) as ctx:
                rr.prepare_generation_inputs(
                    tok, text, budget, max_position_embeddings=limit)
            exc = ctx.exception
            self.assertEqual(type(exc).__name__, 'ResolutionError')
            self.assertEqual(getattr(exc, 'code', None), 9)
            self.assertEqual(str(exc), message)


if __name__ == '__main__':
    unittest.main()
