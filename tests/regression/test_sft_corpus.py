"""Lightweight data/guard/scoring tests; no training and no checkpoint loading."""
import ast
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset'))
sys.path.insert(0, str(ROOT))
from build_sft_corpus import facts_families, fact_questions, one_sentence, en_split, subject_name, mine_pronouns_ar, unambiguous_narrative
from pronoun_scenarios import AR_SCENARIOS, EN_SCENARIOS
from understanding_data import PRONOUN_TESTS, contains_reserved
from scripts.eval_understanding import score, token_f1


def isolated_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[fn], type_ignores=[])
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name]


class DataTests(unittest.TestCase):
    def test_single_sentence(self):
        for text in ('أحمد.', 'تبلغ الحرارة 24.5 درجة.', 'The answer is Mr. Darcy.', 'At 14:00 it is 34°C.'):
            with self.subTest(text=text):
                self.assertTrue(one_sentence(text))
        for text in ('أحمد', 'John. He works.', 'John. he works.', 'أحمد. ذهب إلى البيت.',
                     'الفكرة صحيحة.والنتيجة واضحة.', 'أحمد.\n'):
            if text.endswith('\n'):
                continue  # Surrounding whitespace is intentionally stripped.
            with self.subTest(text=text):
                self.assertFalse(one_sentence(text))

    def test_authored_scenarios(self):
        self.assertEqual(len(AR_SCENARIOS), 100)
        self.assertEqual(len(EN_SCENARIOS), 150)
        for group in (AR_SCENARIOS, EN_SCENARIOS):
            self.assertEqual(len({q for q, _, _ in group}), len(group))
            for q, a, _ in group:
                self.assertTrue(one_sentence(a), a)
                self.assertFalse(contains_reserved(q + ' ' + a), q)
        self.assertEqual({p for _, _, p in AR_SCENARIOS}, {'هو', 'هي', 'هم', 'هن', 'هما', 'أنا', 'أنت', 'نحن'})
        self.assertEqual({p.lower() for _, _, p in EN_SCENARIOS}, {'he', 'she', 'they', 'you', 'i', 'we', 'it'})

    def test_held_out_scenarios(self):
        self.assertEqual(len(PRONOUN_TESTS), 50)
        self.assertEqual(len({q for q, _, _ in PRONOUN_TESTS}), 50)
        for _, a, _ in PRONOUN_TESTS:
            self.assertTrue(one_sentence(a))
        self.assertTrue(contains_reserved('قالت وسارة شيئًا'))
        self.assertTrue(contains_reserved('YUSUF arrived'))
        self.assertTrue(contains_reserved('كتبت لعُمَر رسالة'))
        self.assertFalse(contains_reserved('العمران وتغير الطقس'))
        self.assertFalse(contains_reserved('programming'))

    def test_fact_slots(self):
        frames = dict(facts_families())
        sent = 'تأسست الجامعة في عام 1998.'
        q, a = fact_questions('year', frames['year'], sent, 'الجامعة', random.Random(1))
        self.assertNotIn('1998', q)
        self.assertEqual(a, sent)
        self.assertIsNone(fact_questions('population', frames['population'],
            'أما ثاني أكبر مدينة فهي بنغازي، وتقع في شرق ليبيا بعدد سكان يصل إلى 700.000 نسمة.',
            'ليبيا', random.Random(1)))
        self.assertIsNone(fact_questions('located', frames['located'],
            'غالباً ما يتحكم بالمشغل جين منظم يقع في محل آخر في المعقد الجيني للنواة.',
            'جين', random.Random(1)))
        self.assertIsNone(fact_questions('founded', frames['founded'],
            'تأسس نادي أبردين أويلرز فلوربول في عام 2007.', 'أبردين', random.Random(1)))

    def test_mined_quality_regressions(self):
        frames = dict(facts_families())
        rnd = random.Random(1)
        self.assertIsNone(fact_questions('definition', frames['definition'],
            'إسرائيل هي أيضاً في طليعة التكنولوجيا لتحلية المياه وإعادة تدوير المياه.', 'إسرائيل', rnd))
        self.assertIsNone(fact_questions('definition', frames['definition'],
            'كرة القدم النسائية هي إحدى الرياضات الأبرز في عدة بلدان.', 'كرة القدم', rnd))
        q, a = fact_questions('year', frames['year'],
            'رُبِطَت البحرين إلى شبكة الإنترنت في عام 1995 مع لاحقة المجال.', 'البحرين', rnd)
        self.assertIn('مع لاحقة', q)
        self.assertNotIn('1995', q)
        self.assertIsNone(subject_name('Without mentioning any names, I gave him the letter.'))
        self.assertEqual(len(en_split('It is called A. Smith. She works here.')), 2)
        mined = mine_pronouns_ar([{'text': 'العدو ما زال هو هو، وهو الذي يرفض الحديث عن الأحداث الماضية.'}], rnd, False)
        self.assertEqual(mined, {})

    def test_definition_and_truncation_regressions(self):
        frames = dict(facts_families())
        rejected = [
            ('المملكة المتحدة', 'المملكة المتحدة هي ثاني أكبر سوق استهلاكية في أوروبا.'),
            ('الصين', 'الصين هي ثاني دولة تقود مركبة فضائية على المريخ بعد الولايات المتحدة.'),
            ('كراكاس', 'كراكاس هي المدينة ذات أعلى تكلفة معيشة في البلاد.'),
            ('النرويج', 'النرويج هي أحد الأعضاء المؤسسين للأمم المتحدة وحلف شمال الأطلسي.'),
            ('سيرج كلارسفيلد', 'سيرج كلارسفيلد هو ابن أرنو ورايسا كلارسفيلد.'),
            ('البسملة', 'البسملة هي أول آية من سورة الفاتحة قال تعالى: .'),
        ]
        for title, sentence in rejected:
            with self.subTest(title=title):
                self.assertIsNone(fact_questions('definition', frames['definition'],
                                                sentence, title, random.Random(1)))
        for title, sentence in [
            ('طبقة الأوزون', 'طبقة الأوزون هي جزء من الغلاف الجوي لكوكب الأرض.'),
            ('طابا', 'طابا هي مدينة مصرية تتبع محافظة جنوب سيناء وتقع على رأس خليج العقبة.'),
        ]:
            self.assertIsNotNone(fact_questions('definition', frames['definition'],
                                               sentence, title, random.Random(1)))

    def test_location_binding_and_narrative_regressions(self):
        frames = dict(facts_families())
        self.assertIsNone(fact_questions('located', frames['located'],
            'البحرين لديها مطار دولي رئيسي واحد، ومطار البحرين الدولي الذي يقع في جزيرة المحرق.',
            'البحرين', random.Random(1)))
        self.assertIsNotNone(fact_questions('located', frames['located'],
            'محمية العقبة البحرية محمية طبيعية تقع في محافظة العقبة على مساحة كبيرة.',
            'محمية العقبة البحرية', random.Random(1)))
        self.assertFalse(unambiguous_narrative('Joe greeted me, and the stranger looked at me.'))
        self.assertFalse(unambiguous_narrative('Maria was born here; her father was an economist.'))
        self.assertTrue(unambiguous_narrative('Alice walked along the garden path.'))
        self.assertIsNone(fact_questions('year', frames['year'],
            'الصحابة: آخرهم عامر بن واثلة، توفي سنة 102 هـ وقيل 110 هـ.', 'الصحابة', random.Random(1)))

    def test_scoring(self):
        rows = [{'instruction': 'q1', 'response': 'أحمد.'}, {'instruction': 'q2', 'response': 'The kettle.'}]
        pred = [{'instruction': 'q1', 'prediction': 'أحمد.'}, {'instruction': 'q2', 'prediction': 'Wrong.'}]
        self.assertEqual(score(rows, pred)['exact'], 0.5)
        self.assertEqual(token_f1('the kettle', 'The kettle.'), 1)
        self.assertEqual(token_f1('x', 'The kettle.'), 0)
        with self.assertRaises(ValueError):
            score(rows, pred[:1])
        with self.assertRaises(ValueError):
            score(rows, [{'instruction': 'q1', 'response': 'أحمد.'}])
        with self.assertRaises(ValueError):
            score(rows, pred + [pred[0]])

    def test_defaults_and_synthetic_guard(self):
        path = ROOT / 'trainer' / 'train_full_sft.py'
        source = path.read_text(encoding='utf-8')
        self.assertIn("default='pretrain_real'", source)
        self.assertIn('default="../dataset/sft_real_arabic.jsonl"', source)
        messages = []
        guard = isolated_function(path, 'check_base_weight', {
            'os': os, 'Logger': messages.append,
            'SYNTHETIC_BASE_WEIGHTS': ('pretrain_384.pth', 'pretrain_256.pth', 'pretrain_128.pth')})
        with self.assertRaises(SystemExit) as caught:
            guard(SimpleNamespace(hidden_size=384, use_moe=False), SimpleNamespace(from_weight='pretrain'))
        self.assertEqual(caught.exception.code, 2)
        self.assertIn('pretrain_384.pth', messages[0])
        guard(SimpleNamespace(hidden_size=384, use_moe=False), SimpleNamespace(from_weight='none'))

    def test_assistant_labels_stop_before_padding(self):
        path = ROOT / 'dataset' / 'lm_dataset.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SFTDataset')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'generate_labels')
        namespace = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
        sample = SimpleNamespace(bos_id=[1, 9], eos_id=[2, 3], max_length=20)
        ids = [1, 8, 7, 2, 3, 1, 9, 10, 11, 2, 3, 0, 0]
        labels = namespace['generate_labels'](sample, ids)
        self.assertEqual([n for n in labels if n != -100], [10, 11, 2, 3])
        self.assertEqual(labels[-2:], [-100, -100])
        source = path.read_text(encoding='utf-8')
        self.assertIn("'<|im_end|>' if self.instruction_format", source)

    def test_held_out_training_guard(self):
        path = ROOT / 'dataset' / 'lm_dataset.py'
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            held = base / 'eval_understanding.jsonl'
            held.write_text(json.dumps({'instruction': 'held question', 'response': 'Answer.'}) + '\n', encoding='utf-8')
            guard = isolated_function(path, 'assert_training_split', {
                'os': os, 'json': json, '__file__': str(base / 'lm_dataset.py')})
            with self.assertRaises(ValueError):
                guard(held)
            copied = base / 'renamed.jsonl'
            copied.write_text(held.read_text(encoding='utf-8'), encoding='utf-8')
            with self.assertRaises(ValueError):
                guard(copied)
            copied.write_text(json.dumps({'conversations': [{'role': 'user', 'content': 'held question'}]}) + '\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                guard(copied)
            copied.write_text(json.dumps({'instruction': 'training question', 'response': 'Answer.'}) + '\n', encoding='utf-8')
            guard(copied)


if __name__ == '__main__':
    unittest.main()
