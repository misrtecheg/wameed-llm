"""Held-out understanding cases and split construction; never imported by training."""
import json
import re
from pathlib import Path

# All names occurring in the hand-written test contexts are reserved before SFT selection.
RESERVED_NAMES = ('يوسف', 'سارة', 'خالد', 'ليلى', 'مريم', 'عمر', 'هدى', 'نبيل', 'سلمى', 'رامي',
                  'Yusuf', 'Sarah', 'Khalid', 'Layla', 'Maryam', 'Omar', 'Huda', 'Nabil', 'Salma', 'Rami')


def contains_reserved(text):
    text = re.sub(r'[\u064B-\u0652\u0670\u0640]', '', text).casefold()
    for name in RESERVED_NAMES:
        prefix = r'[وفبكل]{0,3}' if re.search(r'[\u0600-\u06ff]', name) else ''
        if re.search(r'(?<!\w)' + prefix + re.escape(name.casefold()) + r'(?!\w)', text):
            return True
    return False


# These are individually authored, fictional everyday situations, not Wikipedia facts.
# Contexts supply the answer; the test never requires knowledge of the fictional people.
PRONOUN_TESTS = [
    ('استعار يوسف كتابًا من المكتبة؛ هو سيعيده غدًا بعد أن ينهي قراءته. إلى من يعود «هو»؟', 'يوسف.', 'هو'),
    ('سارة انتهت من رسم الخريطة قبل زميلتها، وهي الآن تلوّن عنوانها. من المقصودة بـ«هي»؟', 'سارة.', 'هي'),
    ('خالد وليلى وصلا مبكرًا إلى المحطة؛ هما ينتظران القطار بجوار المدخل. إلى من يعود «هما»؟', 'خالد وليلى.', 'هما'),
    ('قالت مريم لعمر: «أنت تركت مظلتك في الحافلة». من المخاطب بضمير «أنت»؟', 'عمر.', 'أنت'),
    ('أجابت هدى عن سؤال الصحفي: «أنا أعمل في ترميم المخطوطات». من المتحدثة بضمير «أنا»؟', 'هدى.', 'أنا'),
    ('قال نبيل ورامي معًا: «نحن سنحمل الطاولة إلى القاعة». من المقصود بضمير «نحن»؟', 'نبيل ورامي.', 'نحن'),
    ('اجتمعت سارة ومريم وهدى على إعداد التقرير؛ هن سيقدمنه صباحًا. من المقصودات بـ«هن»؟', 'سارة ومريم وهدى.', 'هن'),
    ('غادر يوسف وخالد وعمر الملعب بعد انتهاء المباراة؛ هم ذاهبون إلى المنزل. إلى من يعود «هم»؟', 'يوسف وخالد وعمر.', 'هم'),
    ('رامي لم يشتر التذكرة لأن المحفظة ليست معه؛ هو سيعود لأخذها. من المقصود بـ«هو»؟', 'رامي.', 'هو'),
    ('ليلى اعتذرت عن الاجتماع، فهي مصابة بزكام وتحتاج إلى الراحة. من المقصودة بـ«هي»؟', 'ليلى.', 'هي'),
    ('سألت سلمى نبيل: «هل أنت مستعد لعرض الصور؟». إلى من تشير «أنت»؟', 'نبيل.', 'أنت'),
    ('كتب عمر في رسالته: «أنا وصلت إلى القرية قبل الغروب». من صاحب «أنا»؟', 'عمر.', 'أنا'),
    ('أعلنت ليلى وسارة: «نحن جمعنا التبرعات للمدرسة». من المتحدثتان بضمير «نحن»؟', 'ليلى وسارة.', 'نحن'),
    ('مريم وسلمى اتفقتا على تبادل الكتب؛ هما تحبان الروايات التاريخية. من المقصودتان بـ«هما»؟', 'مريم وسلمى.', 'هما'),
    ('خالد ونبيل ورامي اختاروا طريق النهر؛ هم يعرفون أنه أقصر. من يقصد النص بـ«هم»؟', 'خالد ونبيل ورامي.', 'هم'),
    ('هدى وليلى وسلمى أحضرن الشتلات إلى الحديقة؛ هن سيزرعنها قرب السور. إلى من تشير «هن»؟', 'هدى وليلى وسلمى.', 'هن'),
    ('وضع نبيل قبعته على الرف؛ هو لا يحتاج إليها داخل المسرح. من المقصود بـ«هو»؟', 'نبيل.', 'هو'),
    ('مريم تعرف مكان القاعة الجديدة، وهي سترافق الزائرات إليها. من المقصودة بـ«هي»؟', 'مريم.', 'هي'),
    ('قال يوسف لسارة: «أنت اخترت الموعد المناسب للرحلة». من المقصودة بـ«أنت»؟', 'سارة.', 'أنت'),
    ('قالت سلمى: «أنا سأراجع الحسابات قبل توقيع العقد». من المتحدثة؟', 'سلمى.', 'أنا'),
    ('قال خالد وعمر للمدرب: «نحن لم نتأخر عن التمرين». إلى من يعود «نحن»؟', 'خالد وعمر.', 'نحن'),
    ('يوسف ورامي كانا آخر من خرج من الورشة؛ هما أغلقا الباب. من المقصودان بـ«هما»؟', 'يوسف ورامي.', 'هما'),
    ('نبيل وخالد ويوسف يعملون في فريق الصيانة؛ هم أصلحوا المصعد. من المقصودون بـ«هم»؟', 'نبيل وخالد ويوسف.', 'هم'),
    ('ليلى ومريم وسلمى تدربن على الأغنية؛ هن سيغنين في الحفل. من المقصودات بـ«هن»؟', 'ليلى ومريم وسلمى.', 'هن'),
    ('سارة استعادت حقيبتها المفقودة، وهي سعيدة لأن أوراقها لم تتلف. إلى من تشير «هي»؟', 'سارة.', 'هي'),
    ('Yusuf put his camera away before the rain began; he wanted to keep it dry. Who is "he"?', 'Yusuf.', 'he'),
    ('Sarah has finished repairing the bicycle, and she is checking the brakes. Who does "she" refer to?', 'Sarah.', 'she'),
    ('Khalid and Omar left the keys with the caretaker; they will collect them tomorrow. Who are "they"?', 'Khalid and Omar.', 'they'),
    ('Layla told Nabil, "You can borrow my dictionary until Friday." Who is "you"?', 'Nabil.', 'you'),
    ('Maryam said, "I have already sent the invitation." Who is speaking as "I"?', 'Maryam.', 'I'),
    ('Huda and Salma said together, "We will sort the donated clothes." Who does "we" include?', 'Huda and Salma.', 'we'),
    ('Rami placed the kettle on the stove because it was full of cold water. What is "it"?', 'The kettle.', 'it'),
    ('Nabil missed the bus, so he decided to walk to the office. Who is "he"?', 'Nabil.', 'he'),
    ('Layla found the missing photograph; she had kept it inside an old notebook. Who is "she"?', 'Layla.', 'she'),
    ('Sarah and Maryam waited outside the clinic; they had arrived before it opened. Who are "they"?', 'Sarah and Maryam.', 'they'),
    ('Omar asked Huda, "Did you leave the window open?" Who is addressed as "you"?', 'Huda.', 'you'),
    ('Khalid wrote, "I cannot join the trip because my train is delayed." Who does "I" refer to?', 'Khalid.', 'I'),
    ('Yusuf and Rami announced, "We have finished painting the fence." Who are "we"?', 'Yusuf and Rami.', 'we'),
    ('Salma took the cake out of the oven after it had risen. What does "it" refer to?', 'The cake.', 'it'),
    ('Omar refused a second cup of coffee because he needed to sleep early. Who is "he"?', 'Omar.', 'he'),
    ('Huda checked every label before packing, and she noticed one spelling mistake. Who is "she"?', 'Huda.', 'she'),
    ('Khalid, Nabil, and Yusuf moved the piano together; they stopped at the doorway to rest. Who are "they"?', 'Khalid, Nabil, and Yusuf.', 'they'),
    ('Sarah said to Rami, "You should keep a copy of the receipt." Who is "you"?', 'Rami.', 'you'),
    ('Layla replied, "I remember where we parked." Who is the speaker represented by "I"?', 'Layla.', 'I'),
    ('Maryam and Salma told the librarian, "We would like to renew these books." Who are "we"?', 'Maryam and Salma.', 'we'),
    ('Nabil folded the map and placed it in a drawer. What is represented by "it"?', 'The map.', 'it'),
    ('Rami volunteered for the early shift; he prefers working before the shop gets busy. Who is "he"?', 'Rami.', 'he'),
    ('Salma watered the seedlings because she would be away for two days. Who is "she"?', 'Salma.', 'she'),
    ('Yusuf and Omar checked the timetable; they wanted to avoid missing the last train. Who are "they"?', 'Yusuf and Omar.', 'they'),
    ('Maryam pointed to the broken clock and said that it had stopped at noon. What does "it" mean here?', 'The broken clock.', 'it'),
]


def dump(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def build_held_out(sft, provenance, candidates, output, sidecar, valid_response=None):
    """50 pronouns, 50 unseen phrasings of seen facts, 50 SFT-unseen article facts.

    Fifty rephrasing tests cannot form complete triples: use 16 triples and one pair.
    The novel-fact articles are disjoint from ALL SFT sources, not just from its facts.
    Pretraining may have seen those articles; this is an SFT holdout, not a pretraining holdout.
    """
    rows, meta = [], []
    sft_questions = {r['instruction'].casefold() for r in sft}
    if any(contains_reserved(r['instruction'] + ' ' + r['response']) for r in sft):
        raise ValueError('Reserved evaluation name leaked into SFT')
    for q, a, pron in PRONOUN_TESTS:
        rows.append({'instruction': q, 'response': a})
        meta.append({'category': 'pronouns', 'pronoun': pron, 'source': 'authored fictional context'})
    seen_subjects = set()
    for p in provenance:
        if p['fam'] != 'definition' or p.get('src') != 'wiki_ar':
            continue
        title = p['title']
        if title in seen_subjects:
            continue
        seen_subjects.add(title)
        questions = [f'كيف تُعرِّف مصطلح «{title}»؟',
                     f'أحتاج شرحًا موجزًا لـ«{title}»، ماذا يعني؟',
                     f'وضّح بإيجاز طبيعة «{title}».']
        for q in questions:
            if q.casefold() in sft_questions:
                continue
            rows.append({'instruction': q, 'response': p['response']})
            meta.append(dict(p, category='rephrased', fact_id=title))
            if len(rows) == 100:
                break
        if len(rows) == 100:
            break
    if len(rows) != 100:
        raise ValueError('Not enough seen facts for 50 rephrasing tests')
    used_articles = {p['row'] for p in provenance if p.get('src') == 'wiki_ar'}
    used_answers = {r['response'].strip() for r in sft}
    novel_articles = set()
    for q0, a, p in candidates.get('definition', []):
        if valid_response is not None and not valid_response(a):
            continue
        if p.get('src') != 'wiki_ar' or p['row'] in used_articles | novel_articles or a in used_answers:
            continue
        title = p['title']
        q = f'اشرح لي باختصار ما يُقصد باسم «{title}».'
        if q.casefold() in sft_questions or contains_reserved(q):
            continue
        rows.append({'instruction': q, 'response': a})
        meta.append(dict(p, category='novel_fact', fact_id=title))
        novel_articles.add(p['row'])
        if len(rows) == 150:
            break
    if len(rows) != 150:
        raise ValueError('Not enough SFT-unseen Wikipedia articles for 50 novel facts')
    if len({r['instruction'].casefold() for r in rows}) != 150:
        raise ValueError('Duplicate held-out questions')
    dump(output, rows)
    dump(sidecar, [dict(m, **r) for m, r in zip(meta, rows)])
    return rows, meta
