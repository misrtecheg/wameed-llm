# -*- coding: utf-8 -*-
"""Build dataset/sft_real_arabic.jsonl — the supervised set for the real Arabic model.

Every example is instruction/response. Wikipedia fact answers are copied verbatim from
published text; pronoun answers are entities explicitly identified by their contexts.
Pronoun contexts include individually authored fictional situations, not invented facts.
Historical and encyclopedic facts come from the 5 398 Arabic Wikipedia articles in
out/wiki_ar_articles.jsonl, the English pronoun hosts from out/gut_en_books.jsonl (public
domain novels) and out/wiki_en_articles.jsonl, the weather pairs from B's authored exercise
sheet vendored by dataset/extract_weather_qa.py, and the brand answers are the project's own
statement about itself.

Sources and quotas (--report-only shows the candidate counts):
    brand / self description      150   dataset/sft_wameed_brand.jsonl
    weather question answer       155   dataset/sft_weather_qa.jsonl
    Arabic pronouns               400   mined, grammatically forced antecedents
    English pronouns              400   mined, grammatically forced antecedents
    real facts from Wikipedia   1 000   answer is a verbatim sentence of the article
    ---------------------------------------------------------------
    total                       ~2 105

Usage:
    python dataset/build_sft_corpus.py [--report-only] [--out ../dataset/sft_real_arabic.jsonl]
Writes dataset/sft_real_arabic.provenance.jsonl with the URL of every mined answer.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys

from pronoun_scenarios import AR_SCENARIOS, EN_SCENARIOS, candidates
from understanding_data import build_held_out, contains_reserved

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))

AR_ABC = r'\u0600-\u06FF'
TASHKEEL = re.compile(r'[\u064B-\u0652\u0670\u0640]')
SENT_AR = re.compile(r'(?<=[.！？。])\s+')
SENT_EN = re.compile(r'(?<=[.!?])\s+')
# a name is never allowed to be one of these: they look like proper nouns but carry no referent
AR_STOP = {'الذي', 'التي', 'الذين', 'اللاتي', 'ذلك', 'هذا', 'هذه', 'هنا', 'هناك', 'الآن',
           'أيضا', 'أي', 'أية', 'ابن', 'ابنة', 'ذو', 'إذا', 'إن', 'أن', 'لكن', 'أو', 'ثم',
           'كل', 'بعض', 'غير', 'قبل', 'بعد', 'عام', 'سنة', 'اليوم', 'الماضي', 'القادم'}
HUMAN_MARKERS = re.compile(
    r'\b(?:ولد في|توفي|توفى|نشأ|درس|الروائي|القاص|'
    r'عالم|عالمة|كاتب|كاتبة|شاعر|شاعرة|أديب|فيلسوف|مؤرخ|طبيب|مهندس|ضابط|'
    r'سياسي|سياسية|وزير|رئيس الوزراء|رئيس الجمهورية|لاعب|لاعبة|مدرب|ممثل|ممثلة|'
    r'مغني|مغنية|موسيقي|رسام|نحات|صحفي|صحافية|إعلامي|أكاديمي|باحث|'
    r'أستاذ|مخترع|مخترعة|قائد|أمير|ملك|ملكة|سلطان|والده|والدته|زوجته|'
    r'ابنته|ابنه|طفولته)')


def norm(t):
    """Strip diacritics and tatweel so a title matches the same word written with tashkeel."""
    return TASHKEEL.sub('', t or '').strip()


TASHK_CHARS = set(chr(c) for c in range(0x64B, 0x653)) | {'\u0670', '\u0640'}


def norm_map(t):
    """normalised text of t plus, for each kept character, the index it came from.

    Matching runs on the diacritic-free copy, but the corpus has to keep the published
    spelling, so every extracted span is mapped back to the original string with raw_span().
    """
    chars, idx = [], []
    for i, ch in enumerate(t or ''):
        if ch in TASHK_CHARS:
            continue
        chars.append(ch)
        idx.append(i)
    return ''.join(chars), idx


def raw_span(t, idx, a, b):
    """t[a:b] in the original text, given the index map of the normalised copy."""
    if not idx or a >= b or a >= len(idx):
        return ''
    b = min(b - 1, len(idx) - 1)
    return t[idx[a]:idx[b] + 1]


def has_word(word, text):
    """Whole-word test for Arabic, where a letter may not be glued to a neighbour."""
    if not word:
        return False
    return re.search(r'(?<![' + AR_ABC + r'])' + re.escape(word) + r'(?![' + AR_ABC + r'])',
                     text) is not None


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        with io.open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def ar_sentences(text, lo=40, hi=230):
    """Yield (sentence, previous_sentence) with terminators kept, for one document."""
    prev = ''
    for para in (text or '').split('\n'):
        para = para.strip()
        if len(para) < 60 or '==' in para or para[0] in '|*#;:':
            continue
        para = re.sub(r'\s+', ' ', para)
        for s in SENT_AR.split(para):
            s = s.strip()
            if lo <= len(s) <= hi:
                yield s, prev
            if len(s) > 15:
                prev = s


def clean_ar(s):
    """Housekeeping that never touches the wording: spaces before punctuation, brackets."""
    s = re.sub(r'\[\s*\d+\s*\]', '', s)                 # bare footnote markers left in the pool
    s = re.sub(r'\s+([،؛:.!?؟])', r'\1', s)
    s = re.sub(r'([،؛:])\s*', r'\1 ', s)
    s = re.sub(r'\s{2,}', ' ', s)
    return s.strip()


def bad_sentence(s):
    """Reject lines that are tables, links, headings or half a sentence."""
    if not s or s[-1] not in '.؛؟!':
        return True
    if not re.match(r'[\wءأإآىئ' + AR_ABC + r'«]', s):
        return True                             # a sentence starts with a word, not with punctuation
    if re.search(r'\(|\)|http|://|www\.|🡪|←|→', s):
        return True
    if s.count('،') > 8:
        return True
    if re.search(r'\d\s*[%−]\s*\d|\|', s):
        return True
    if re.search(r'[:،,]\s*[.؛؟!]$|\uFFFD', s):
        return True
    if s.count('"') % 2 or s.count('«') != s.count('»'):
        return True
    if re.search(r'(?<!\w)[وف]?[ء-ي]\.$', norm(s)):
        return True
    arab = len(re.findall('[' + AR_ABC + ']', s))
    return arab < 0.6 * max(len(s), 1)


def word_at(ntext, word):
    """Index of `word` standing as its own word, allowing a glued و/ال in front of it."""
    if not word:
        return -1
    for m in re.finditer(re.escape(word), ntext):
        i, j = m.start(), m.end()
        after = ntext[j:j + 1]
        if after and re.match('[' + AR_ABC + ']', after):
            continue
        before = ntext[:i]
        if not before or before[-1] in ' ،:؛(«[-' or before.endswith(('ال', 'وذ')):
            return i
    return -1


def gap_clean(nsent, i, j):
    """Between the subject and the verb of a frame: at most two words and no preposition.

    «ساهم محمد أحمد شعلان في تأسيس الاتحاد عام 1953» mentions a man and a founding, but the man
    was not founded in 1953 - the preposition in between is what tells the two readings apart.
    """
    a, b = sorted((i, j))
    toks = [t for t in nsent[a:b].strip(' ،:؛').split(' ') if t]
    return len(toks) <= 2 and not any(t in PREP_WORDS for t in toks)


# ============================================================================
# 1. real facts, answers copied verbatim out of the article they came from
# ============================================================================
# Each family: a tight frame inside a sentence that already names the article subject.
# The question is built by replacing only the answer slot with an interrogative of the same
# grammatical type, so the sentence keeps its word order and stays correct Arabic.
YEAR_RX = re.compile(
    r'(?P<y>(?:في\s+)?(?:عام|سنة)\s*\d{3,4}(?:\s*(?:ميلادي|هجرية|هـ|ق\s*\.?\s*م|قبل الميلاد|بعد الميلاد|م)(?![\u0600-\u06ff]))?)')
NUM_RX = re.compile(r'\d[\d,.]*')


def facts_families():
    """Frames are matched against the tashkeel-free sentence, so they carry no diacritics."""
    return (
        # <subject> is/are <definition>  ->  ما <subject>؟
        ('definition', re.compile(
            r'^(?:و|ف)?(?P<sub>[^.]{2,60}?)\s+'
            r'(?:هو|هي|يعد|تعد|يعتبر|تعتبر)\s+(?P<def>[^.]{12,150})[.]$')),
        # <city> is the capital of <country>  ->  ما عاصمة <country>؟
        ('capital', re.compile(
            r'^(?P<city>[^.،؛]{2,40}?)\s+(?:هي|هو)\s+عاصمة\s+(?P<country>[^.،؛]{2,40}?)[.]$')),
        # born / died, with exactly one year in the sentence
        ('born_died', re.compile(
            r'(?P<v>ولد|ولدت|مولود|توفي|توفيت|توفى|وفاة)(?P<mid>[^.،؛]{0,45}?)'
            r'(?P<y>(?:في\s+)?(?:عام|سنة)\s*\d{3,4}(?:\s*م)?)')),
        # founded / established in a year
        ('founded', re.compile(
            r'(?P<v>تأسس|تأسست|تأسيس|أسس|أسست|أنشئ|أنشئت|افتتح|افتتحت)(?P<mid>[^.،؛]{0,40}?)'
            r'(?P<y>(?:في\s+)?(?:عام|سنة)?\s*\d{3,4}(?:\s*(?:م|ميلادي|قبل الميلاد))?)')),
        # any other dated fact: <subject> ... في عام 1974 ...
        ('year', YEAR_RX),
        # how many people
        ('population', re.compile(
            r'(?:يبلغ\s+)?عدد\s+(?:سكان|السكان)(?P<mid>[^.،؛]{0,30}?)'
            r'(?P<n>\d[\d,.]*)\s*(?P<u>نسمة|نسمه|شخص)')),
        # what language / what currency
        ('official', re.compile(
            r'(?P<k>اللغة\s+الرسمية|العملة\s+الرسمية|العملة)(?P<mid>[^.]{0,35}?)'
            r'(?:هي|هو)?\s*(?P<a>[^.،،؛:]{2,40})[.,]')),
        # sits where
        ('located', re.compile(
            r'(?P<v>يقع|تقع|توجد|يوجد)\s+(?:في|داخل|على\s+ساحل|ب)\s+(?P<a>[^.,؛:]{3,55})')),
    )


def q_mark(text):
    """Every question ends with exactly one Arabic question mark."""
    text = re.sub(r'\s+', ' ', text or '').strip().rstrip('؟?.!,')
    return text + '؟'


def strip_slot(sent, slot):
    """Remove one slot from a sentence and tidy the punctuation left behind."""
    rest = clean_ar(sent.replace(slot, ' '))
    rest = re.sub(r'^[وف]\s+', '', rest)         # a conjunction stranded by the removed date
    rest = re.sub(r'^\s*[،,]\s*', '', rest)
    rest = re.sub(r'\s*[،,]\s*', ' ', rest)
    return rest.rstrip('.؛').strip()


def quotable(full):
    """A response must be plain published prose: no markup, no brackets, no tables."""
    if any(c in full for c in '«»()[]|{}'):
        return False
    if '%' in full or '://' in full or re.search(r'\d\s*-\s*\d', full):
        return False
    return True


def fact_questions(family, rx, sent, title, rnd):
    """(instruction, response) for one frame, or None when the frame is not trustworthy.

    The response is always the article sentence exactly as published; the instruction is the
    same sentence asked about, built only from wording the frame itself supports. Matching runs
    on the diacritic-free copy of the sentence while the answer stays published spelling, so the
    answer slot is located with norm_map/raw_span instead of string replace: a slot written with
    harakat would otherwise survive the replace and leak the answer into the question.
    """
    full = clean_ar(sent)
    if not full or bad_sentence(full) or not quotable(full) or len(full) > 200:
        return None
    nsent, idx = norm_map(full)
    ntitle = norm(title)
    m = rx.match(nsent) if family in ('definition', 'capital') else rx.search(nsent)
    if not m:
        return None
    at = word_at(nsent, ntitle)
    if at < 0:
        return None
    near = at <= 45
    starts = re.match(r'^(?:و|ف)?' + re.escape(ntitle), nsent)

    if family == 'definition':
        # the encyclopaedic lead: "<subject> is <definition>" - only sound when the sentence
        # really opens with the article subject and the definition is not a bare date or number
        if not starts or len(full) > 190 or norm(m.group('sub')) != ntitle:
            return None
        if not re.search(r'\s+(?:هو|هي)\s+', nsent):
            return None
        d = norm(m.group('def'))
        if d.startswith(('لا ', 'أن ', 'انه ', 'ما ', 'كيف', 'في ', 'أيضا ', 'كذلك ', 'اليوم ',
                         'الآن ', 'موطن ', 'واحدة من ', 'واحد من ')) or re.search(r'\d', d[:12]):
            return None
        if re.match(r'^(?:ال)?(?:أول|أولى|ثاني|ثانية|ثالث|ثالثة|رابع|رابعة|خامس|خامسة|'
                    r'أكبر|أصغر|أقدم|أغنى|أعلى|أحد|إحدى|ابن|ابنة|أب|أم)\b', d):
            return None
        if re.match(r'^(?:ال)?(?:مدينة|دولة|بلد)\s+(?:ذات|الأكثر|الأقل)\b', d):
            return None
        return rnd.choice([f'ما {title}؟', f'عرّف {title}.', f'ما المقصود بـ{title}؟',
                           f'حدّثني عن {title}.', f'{title}، ما هي؟']), full

    if family == 'capital':
        city = clean_ar(raw_span(full, idx, m.start('city'), m.end('city')))
        country = clean_ar(raw_span(full, idx, m.start('country'), m.end('country'))).rstrip('،,.')
        # the question names this article, so the country span must be the subject and nothing else
        if not loose_title(ntitle, norm(country)) or len(country) > 30:
            return None
        if len(country.split()) > 3 or any(t in PREP_WORDS for t in norm(country).split(' ')):
            return None
        if len(city.split()) > 3 or re.search(r'\d', city) or norm(city) in AR_STOP:
            return None
        return rnd.choice([f'ما عاصمة {country}؟', f'أي مدينة هي عاصمة {country}؟',
                           f'عاصمة {country} هي أي مدينة؟', f'اذكر عاصمة {country}.']), full

    if family in ('year', 'founded', 'born_died'):
        slot = m.group('y')
        raw_slot = raw_span(full, idx, m.start('y'), m.end('y')) or slot
        # exactly one dated fact in the sentence, otherwise the answer is ambiguous
        if len(re.findall(r'(?:عام|سنة)\s*\d{3,4}|\d{3,4}\s*(?:م|ميلادي)\b', nsent)) != 1:
            return None
        if not re.search(r'\d{3,4}', slot):
            return None
        if '=' in full or re.search(r'(?:قيل|وقيل)\s+\d{3,4}', nsent):
            return None
        unit = 'سنة' if 'سنة' in slot else 'عام'
        if family == 'founded':
            # the founding has to be this subject's own: no preposition between them
            vt = word_at(nsent, norm(m.group('v')))
            if vt < 0 or not (starts or near) or len(full) > 180:
                return None
            anchored = re.match(r'^(?:و|ف)?' + re.escape(norm(m.group('v'))) +
                                r'\s+' + re.escape(ntitle) + r'(?!\w)', nsent)
            if not (anchored or starts) or not gap_clean(nsent, at, vt):
                return None
            verb = 'تأسست' if re.search(r'تأسست|أنشئت|افتتحت', nsent) else 'تأسس'
            return rnd.choice([f'متى {verb} {title}؟', f'في أي {unit} {verb} {title}؟']), full
        if family == 'born_died':
            # the year must belong to this subject, so the verb has to sit right next to it
            vt = word_at(nsent, norm(m.group('v')))
            if vt < 0 or not near or not gap_clean(nsent, at, vt):
                return None
            verb = 'ولد' if re.search(r'ولد|ولدت|مولود', m.group('v')) else 'توفي'
            return rnd.choice([f'متى {verb} {title}؟', f'في أي {unit} {verb} {title}؟']), full
        if not (starts or near) or len(full) > 170:
            return None
        interrogative = f'في أي {unit}' if raw_slot.startswith('في ') else f'أي {unit}'
        q = q_mark(full.replace(raw_slot, interrogative))
        q = re.sub(r'^(في أي (?:عام|سنة))[،,]\s*', r'\1 ', q)
        if raw_slot in norm(q) or len(q) > 200:
            return None                       # never ship a question that still contains its answer
        if re.search(r'(?<=\s)[وفمءلا](?=\s)', norm(q)):
            return None                       # a one letter fragment left behind by the removal
        return q, full

    if family == 'located':
        if not starts or len(full) > 190:
            return None
        gap = nsent[at + len(ntitle):m.start('v')].strip().split()
        modifiers = {'هو', 'هي', 'مدينة', 'قرية', 'دولة', 'بلدية', 'محافظة', 'منطقة',
                     'محمية', 'طبيعية', 'سياحية', 'صغيرة', 'كبيرة', 'تاريخية', 'أثرية'}
        if len(gap) > 4 or any(token not in modifiers for token in gap):
            return None
        verb = 'يقع' if m.group('v') in ('يقع', 'يوجد') else 'تقع'
        return rnd.choice([f'أين {verb} {title}؟', f'في أي منطقة {verb} {title}؟',
                           f'حدّد موقع {title}.']), full

    if family == 'population':
        # one figure only, and the subject has to be the article
        if len(NUM_RX.findall(nsent)) != 1 or ':' in full:
            return None
        if not re.search(r'عدد\s+سكان\s+' + re.escape(ntitle) + r'(?!\w)', nsent):
            return None
        return rnd.choice([f'كم عدد سكان {title}؟', f'ما عدد سكان {title}؟',
                           f'كم يبلغ عدد سكان {title}؟']), full

    if family == 'official':
        if not (starts or near) or len(full) > 180:
            return None
        answer = clean_ar(raw_span(full, idx, m.start('a'), m.end('a')))
        if not answer or re.search(r'\d', answer) or len(answer.split()) > 4:
            return None
        if 'لغة' in norm(m.group('k')):
            return rnd.choice([f'ما اللغة الرسمية في {title}؟',
                               f'أي لغة هي اللغة الرسمية في {title}؟']), full
        return rnd.choice([f'ما عملة {title}؟', f'أي عملة تُستخدم في {title}؟']), full
    return None


# ============================================================================
# 2. pronouns: Arabic. Every example is a sentence whose grammar leaves one
#    possible antecedent, so the answer is read off the text instead of guessed.
# ============================================================================
PRON_HEAD = re.compile(r'^(?:و|ف)?\s*(هو|هي)\b')
APPOS = re.compile(r'[،,]\s*(وهو|وهي|فهو|فهي)\b')
# a definite plural right next to its own resumptive pronoun: الروم، هم / العالمات هن
PLURAL_DET = re.compile(r'(?P<a>ال[\wءأإآىئ]{3,}(?:\s+[\wء]{2,})?)[،,]?\s*(?:ف|و)?(?P<p>هم|هن)\b')
# two named entities coordinated and then referred to as a pair
PAIR_PRON = re.compile(r'(?P<a>(?:ال)?[\wءأإآىئ]{3,}(?:\s+(?:ال)?[\wء]{2,})?)\s+و'
                       r'(?P<b>(?:ال)?[\wءأإىئ]{3,}(?:\s+(?:ال)?[\wء]{2,})?)[،,]?\s*(?:ف|و)?'
                       r'(?P<p>هم|هن|هما)\b')
NP_STOP = {'في', 'على', 'إلى', 'عن', 'من', 'مع', 'عند', 'بعد', 'قبل', 'خلال', 'بين', 'داخل',
           'ضمن', 'حتى', 'هذا', 'هذه', 'ذلك', 'الذي', 'التي', 'الذين', 'اللاتي', 'أن', 'إن',
           'كان', 'كانت', 'كما', 'كل', 'بعض', 'غير', 'قد', 'لا', 'ما', 'لم', 'لن', 'هو', 'هي',
           'هم', 'هن', 'هما', 'أنا', 'نحن', 'أنت', 'أنتم', 'أي', 'بل', 'ثم', 'حيث', 'أو', 'ف',
           'عندما', 'حين', 'نحو', 'حوالي', 'حسب', 'وفق', 'بحسب', 'بسبب', 'بدون', 'دون', 'فوق',
           'تحت', 'وراء', 'أمام', 'خلف', 'جميع', 'كلها', 'أيضا', 'خاصة', 'عادة', 'مثلا', 'و',
           'ذا', 'ذات', 'نفس', 'بينما', 'إلا', 'الا', 'لكن', 'لكنّ', 'هنا', 'هناك', '-', '–',
           ':', '،', '؛', '(', ')', '=', '/'}


def loose_title(ntitle, np_n):
    """Does this noun phrase name the article subject? «الكيميائي التقني» does name «كيميائي».

    Arabic glues the definite article to the noun, so a whole-word test fails on the very
    examples that are correct; the anchor is therefore allowed to sit inside a longer word.
    """
    if not ntitle or not np_n:
        return False
    if ntitle in np_n:
        return True
    bare = ntitle[2:] if ntitle.startswith('ال') and len(ntitle) > 5 else ntitle
    return len(bare) >= 4 and bare in np_n


SAY_AR = (r'قال|قالت|قالا|قالوا|أضاف|أضافت|أوضح|أوضحت|أكد|أكدت|ذكر|ذكرت|كتب|كتبت|'
          r'صرح|صرحت|أشار|أشارت|أفاد|أفادت|تحدث|تحدثت|أجاب|أجابت|نادى|روى|روت|اعتذر|'
          r'رد|ردت|ناشد|طالب|حذر|نصح|وعد|وعدت|تمنى|تمنت|سأل|سألت|أعرب|اعرب|شرح|شرحت')
# the caller hands over the text up to the colon, so the colon itself is optional here
SPEAKER_AR = re.compile(r'((?:' + SAY_AR.rstrip('|') + r')\s+[^«"؛.،:]{3,55})\s*[:،]?\s*$', re.S)
SAY_TO_AR = re.compile(r'((?:' + SAY_AR.rstrip('|') + r')\s+ل(?:ل)?([\wء]{3,}(?:\s+[\wء]{2,})?)[^«"؛.]{0,40})'
                       r'\s*[:،]?\s*$', re.S)
VOCATIVE = re.compile(r'يا\s+((?:ال)?[\wء]{3,}(?:\s+(?:ال)?[\wء]{2,})?)')
QA_PRON = ['{c} من المقصود بضمير «{p}»؟', '{c} إلى من يعود {p}؟',
           '{c} أي اسم يحل محل {p}؟', '{c} من تقصده بـ«{p}»؟']
QI_PRON = ['{c} ما الاسم الذي يعود عليه {p}؟', '{c} أي اسم يحل محل {p}؟',
           '{c} إلى أي اسم تشير {p}؟']
Q_SPEAK = ['{c} من المتحدث؟', '{c} من قال هذا الكلام؟', '{c} إلى من يُنسب القول؟']
Q_VOC = ['{c} إلى من يوجَّه هذا الكلام؟', '{c} من المخاطب في هذا النداء؟']
PREP_WORDS = {'في', 'على', 'إلى', 'عن', 'من', 'مع', 'عند', 'بعد', 'قبل', 'خلال', 'بين', 'داخل',
              'ضمن', 'حتى', 'نحو', 'حسب', 'وفق', 'بحسب', 'بسبب', 'دون', 'بدون', 'فوق', 'تحت'}


def is_fem(np_n):
    """Written feminine marker of an Arabic noun phrase: the last word carrying ة."""
    toks = [t for t in np_n.split(' ') if t]
    return bool(toks) and (toks[-1].endswith('ة') or toks[-1].endswith('اه'))


def is_plural(np_n, pron):
    """Agreement between a definite noun phrase and هم/هن/هما, decided from the written form."""
    toks = [t for t in np_n.split(' ') if t]
    last = toks[-1] if toks else ''
    if toks and toks[0] in {'الذين', 'اللاتي', 'اللذان', 'اللتان', 'التي', 'الذي', 'ما', 'من'}:
        return False
    if pron == 'هم':
        return last.endswith('ون') or last.endswith('ين') or last.endswith('اء')
    if pron == 'هن':
        return last.endswith('ات')
    return last.endswith('ان') or last.endswith('تين')


def ar_lead_np(sent):
    """Subject noun phrase at the head of a sentence, in the published spelling, or None.

    The phrase stops at the first particle or verb of the predicate, and it is only trusted when
    it opens with a definite article (or a noun in idafa to one), which is what keeps a leading
    verb such as「يضع علماء التغذية」from being mistaken for the subject.
    """
    n = re.sub(r'\s+', ' ', clean_ar(sent)).strip()
    ns, idx = norm_map(n)
    head = re.sub(r'^[وف]', '', ns)
    toks = []
    for tok in head.split(' '):
        if len(toks) >= 4 or not tok or tok in NP_STOP or tok in AR_STOP:
            break
        toks.append(tok)
    np_n = ' '.join(toks)
    if not (3 <= len(np_n) <= 45):
        return None
    if not re.match(re.escape(np_n) + r'\s+(?:هو|هي)\s+', head):
        return None  # A lead with a finite verb cannot be safely parsed as a noun phrase here.
    if not np_n.startswith('ال') and not (len(toks) > 1 and toks[1].startswith('ال')):
        return None
    if not head.startswith(np_n):
        return None
    off = len(ns) - len(head)
    np_raw = clean_ar(raw_span(n, idx, off, off + len(np_n)))
    return np_raw if np_n in norm(np_raw) else None


def clean_name(np_raw, max_words=4):
    """Reject spans that are verbal or numeric fragments rather than names."""
    s = re.sub(r'\s+', ' ', (np_raw or '').strip(' ،:؛.')).strip()
    if not (3 <= len(s) <= 60) or len(s.split()) > max_words:
        return None
    if re.search(r'\d', s) or any(c in s for c in '«»()[]|'):
        return None
    first = s.split(' ')[0]
    if first in AR_STOP or first in NP_STOP:
        return None
    return s


def ar_pronoun_answer(rnd, pron, ent, plural=False):
    pool = ([f'الضمير «{pron}» يعود إلى {ent}.', f'المقصود بـ{pron} هو {ent}.',
             f'{ent} هم المقصودون بضمير {pron}.'] if plural else
            [f'يعود الضمير «{pron}» إلى {ent}.', f'المقصود هو {ent}.',
             f'الاسم المراد هو {ent}.', f'الضمير {pron} إشارة إلى {ent}.'])
    return rnd.choice(pool)


def prev_has_subject(prev, title):
    """The subject phrase of the previous sentence, when it is the article subject."""
    np_ = ar_lead_np(prev)
    if not np_:
        return None
    if not title:
        return np_
    return np_ if loose_title(norm(title), norm(np_)) else None


def ar_quote_windows(text, lo=60, hi=330):
    """Yield (lead_before_quote, inner, ctx) over whole paragraphs: splitting a quote with a
    sentence boundary would destroy the attribution that makes the example true."""
    for para in (text or '').split('\n'):
        para = re.sub(r'\s+', ' ', para.strip())
        if '«' not in para or len(para) < lo:
            continue
        for m in re.finditer(r'[:،]\s*[«"]([^»"]{10,150})[»"]', para):
            lead = para[:m.start()]
            cut = max((lead.rfind(t) for t in '.؛؟!'), default=-1)
            ctx = para[cut + 1:m.end()].strip()
            if lo <= len(ctx) <= hi:
                yield lead, m.group(1), ctx


def mine_pronouns_ar(rows, rnd, use_title=True, tag='wiki_ar', safe_only=True):
    """{sub-family: [(instruction, response, meta)]} from one Arabic pool.

    use_title anchors the answer on the article subject (Wikipedia rows); the sliced corpus has
    no title, so there the antecedent has to be provable from sentence position alone.
    """
    out = {}

    def add(fam, ctx, pron, ent, url, title, qpool=None, answer=None, plural=False):
        ctx = re.sub(r'\s+', ' ', clean_ar(ctx)).strip()
        ent = clean_name(ent, 5 if plural else 4)
        if not (25 <= len(ctx) <= 300) or not ent or any(t in NP_STOP for t in norm(ent).split()):
            return
        human = bool(HUMAN_MARKERS.search(norm(ctx))) or any(
            w in ent for w in ('بن ', 'بنت ', 'أبو ', 'الدين', 'السيدة', 'الدكتور', 'المهندس'))
        if qpool:
            q = rnd.choice(qpool).format(c=ctx + ' ', p=pron)
        else:
            q = rnd.choice(QA_PRON if human else QI_PRON).format(c=ctx + ' ', p=pron)
        if re.sub(r'\s+', ' ', clean_ar(ctx)).casefold() not in source_text:
            return
        ans = (answer or ent).rstrip('.') + '.'
        if not one_sentence(ans):
            return
        out.setdefault(fam, []).append((q, ans,
                                        {'url': url, 'title': title, 'fam': fam, 'src': tag,
                                         'row': row_no, 'pronoun': pron, 'answer_entity': ent,
                                         'context': ctx}))

    for row_no, d in enumerate(rows):
        title = (d.get('title') or '').strip() if use_title else ''
        ntitle = norm(title)
        url = d.get('url') or d.get('source') or ''
        text = d.get('text') or ''
        source_text = re.sub(r'\s+', ' ', clean_ar(text)).casefold()
        if use_title and len(ntitle) < 3:
            continue
        for sent, prev in ar_sentences(text):
            if bad_sentence(sent):
                continue
            ns, idx = norm_map(re.sub(r'\s+', ' ', clean_ar(sent)))
            # A published subject followed immediately by its resumptive pronoun is explicit.
            direct = re.match(r'^(?:و|ف)?(?P<entity>[^،.;:]{3,55}?)\s+(?P<p>هو|هي)\s+', ns)
            if direct:
                np_n = direct.group('entity')
                if (use_title and norm(np_n) == ntitle) or (not use_title and
                        np_n.startswith('ال') and len(np_n.split()) <= 3):
                    ent = title if use_title else raw_span(sent, idx, direct.start('entity'),
                                                          direct.end('entity'))
                    add('direct ' + direct.group('p'), sent, direct.group('p'), ent, url, title)
            # (a) a sentence opening with هو/هي continues the subject of the sentence before it,
            # so the antecedent is that subject phrase and its gender must agree with the pronoun
            m = PRON_HEAD.match(ns)
            if m and prev and (not ntitle or not has_word(ntitle, ns)):
                np_ = prev_has_subject(prev, title)
                if np_ and (not use_title or loose_title(ntitle, norm(np_))):
                    pn = m.group(1)
                    if (pn == 'هي') == is_fem(norm(np_)):
                        add('head ' + pn, f'{prev} {sent}', pn, np_, url, title)
            if safe_only:
                continue
            # (b) "TITLE …، وهو/وهي …" - an apposition that resumes the subject of its own
            # sentence. Rejected when a preposition owns the words before the comma, because then
            # the pronoun resumes the object of that preposition and not the subject.
            for m2 in APPOS.finditer(ns):
                if ntitle and not re.sub(r'^[وف]', '', ns).startswith(ntitle):
                    continue
                lead_np = ar_lead_np(sent)
                before = ns[:m2.start()].split(' ')
                if len(before) >= 2 and before[-2] in PREP_WORDS:
                    continue
                tail = ns[m2.start():]
                if ntitle and has_word(ntitle, tail[3:]):
                    continue
                if not lead_np:
                    break
                pn = m2.group(1)[1:]
                if (pn == 'هي') != is_fem(norm(lead_np)):
                    break
                add('appos ' + pn, sent, pn, lead_np, url, title)
                break
            # (c) definite plural + its resumptive pronoun, and coordinated pairs + هم/هن/هما
            for m3 in PLURAL_DET.finditer(ns):
                np_n = m3.group('a')
                if np_n in AR_STOP or not is_plural(np_n, m3.group('p')):
                    continue
                ent = raw_span(sent, idx, m3.start('a'), m3.end('a'))
                add('plural ' + m3.group('p'), sent, m3.group('p'), ent, url, title, plural=True)
            m4 = PAIR_PRON.search(ns)
            if m4 and not PLURAL_DET.search(ns):
                a = raw_span(sent, idx, m4.start('a'), m4.end('a'))
                b = raw_span(sent, idx, m4.start('b'), m4.end('b'))
                pair = f'{a} و{b}'
                if is_plural(norm(m4.group('a') + ' ' + m4.group('b')), m4.group('p')) or \
                        m4.group('p') == 'هما':
                    add('pair ' + m4.group('p'), sent, m4.group('p'), pair, url, title,
                        plural=True)
        if safe_only:
            continue
        # (d) quoted speech: the verb of saying names the speaker, the vocative names the listener
        for lead, inner, ctx in ar_quote_windows(text):
            ms = SPEAKER_AR.search(lead)
            if not ms:
                continue
            verb = re.match(r'^\S*', ms.group(1).strip()).group(0)
            phrase = re.sub(r'^' + SAY_AR.rstrip('|'), '', ms.group(1).strip()).strip()
            speaker = re.split(r'\s+(?:إلى|في|عن|خلال|أمام|لدى|بأن|أن)\s+', phrase)[0].strip(' ،:»"')
            speaker = clean_name(speaker, 4)
            if not speaker or len(inner) < 10:
                continue
            fem = bool(re.search(r'^(?:قالت|أضافت|أوضحت|أكدت|ذكرت|كتبت|صرحت|أشارت|أجابت|روت|'
                                 r'ردت|أفادت|تحدثت|شرحت|سألت|تمنت|وعدت|ناشدت)', verb))
            for pr in ('أنا', 'نحن'):
                if has_word(pr, inner):
                    ans = (f'المتحدثة هي {speaker}.' if fem else f'المتحدث هو {speaker}.')
                    add(f'quote {pr}', ctx, pr, speaker, url, title, qpool=Q_SPEAK, answer=ans)
            mv = VOCATIVE.search(inner)
            if mv and has_word('أنت', inner):
                name = re.sub(r'^يا\s+(?:أيها|أيتها)\s+', '', mv.group(0)).strip()
                name = clean_name(name, 3)
                if name:
                    add('quote أنت', ctx, 'أنت', name, url, title, qpool=Q_VOC,
                        answer=f'المخاطب هو {name}.')
            mt = SAY_TO_AR.search(lead)
            if mt and has_word('أنت', inner):
                name = clean_name(mt.group(1).strip(), 3)
                if name:
                    add('quote أنت', ctx, 'أنت', name, url, title, qpool=Q_VOC,
                        answer=f'المخاطب هو {name}.')
    return out


# ============================================================================
# 3. pronouns: English, from published prose (fiction for speech, Wikipedia for things)
# ============================================================================
EN_STOP = {'The', 'This', 'That', 'These', 'Those', 'When', 'While', 'After', 'Before', 'There',
           'Here', 'What', 'Which', 'Then', 'But', 'And', 'Or', 'So', 'For', 'Yet', 'One', 'Two',
           'It', 'He', 'She', 'They', 'We', 'You', 'I', 'No', 'Yes', 'All', 'Some', 'Many',
           'Most', 'Now', 'Also', 'However', 'Although', 'Since', 'Because', 'If', 'Only',
           'Other', 'Such', 'His', 'Her', 'Their', 'Its', 'My', 'Our', 'Your', 'Hers', 'Theirs',
           'Mine', 'Ours', 'Everybody', 'Everyone', 'Nobody', 'Someone', 'Something', 'Nothing',
           'Both', 'None', 'Each', 'Every', 'Who', 'Whom', 'Whose', 'Than', 'Thus', 'Hence',
           'Without', 'Despite', 'Except', 'Unless', 'As', 'Against', 'Until', 'Indeed',
           'Perhaps', 'Certainly', 'Instead', 'Having', 'Being', 'Still', 'Even', 'Nor',
           'Neither', 'Either', 'Just', 'Well', 'Again', 'Further', 'Everything', 'Anything',
           'Suddenly', 'Thank', 'Why', 'How', 'Where', 'Nevertheless'}
EN_TITLE = {'Mr', 'Mrs', 'Ms', 'Dr', 'St', 'Prof', 'Jr', 'Sr', 'Hon', 'Gen', 'Capt', 'Lt', 'Rev',
            'Sgt', 'Inc', 'Ltd', 'Co', 'vs', 'etc', 'Sir', 'Lord', 'Lady', 'Captain', 'Inspector'}
EN_ABBR = re.compile(r'\b(?:Mr|Mrs|Ms|Dr|St|Prof|Jr|Sr|Hon|Gen|Capt|Lt|Rev|Sgt|Inc|Ltd|vs|etc|No|Mt)'
                     r'\.')
EN_NAME = re.compile(r'([A-Z][a-z’]{2,}(?:\s+[A-Z][a-z’]{2,}){0,2})')
EN_LEAD = re.compile(r'^(?:But|And|Then|So|Yet|For|Now|There|Here|Again|Finally|Soon|Once|'
                     r'Meanwhile|Afterwards|Presently|In|At|On|By|With|During|When|While)\s+')
EN_HEAD = re.compile(r'^(?:[“"‘\'\s]*(He|She|They|It))\b')
EN_APP = re.compile(r'[;,]\s*(he|she|they|it)\s')
ATTRIB_POST = re.compile(r'["“]([^"”]{6,160})["”]\s*,?\s*(?:said|replied|cried|asked|answered|'
                         r'remarked|whispered|exclaimed|murmured|added|observed|shouted)'
                         r'\s+(?:to\s+([A-Z][a-z’]+)\s+)?([A-Z][a-z’]+(?:\s+[A-Z][a-z’]+){0,2})')
ATTRIB_PRE = re.compile(r'([A-Z][a-z’]+(?:\s+[A-Z][a-z’]+){0,2})\s*,?\s*(?:said|replied|cried|'
                        r'asked|answered|remarked|whispered|exclaimed|murmured|added|observed)'
                        r'\s*(?:to\s+([A-Z][a-z’]+))?\s*[,:]?\s*["“]([^"”]{6,160})["”]')
M_PRON = re.compile(r'\b(?:he|him|his)\b')
F_PRON = re.compile(r'\b(?:she|her|hers)\b')


def en_split(para):
    """Split a paragraph into sentences without breaking on Mr. or Mrs. Bennet."""
    prot, spans = para, []
    for m in EN_ABBR.finditer(para):
        spans.append((m.start(), m.end()))
    for a, b in reversed(spans):
        prot = prot[:b - 1] + '\u0001' + prot[b:]
    prot = re.sub(r'\b([A-Z])\.(?=\s)', lambda m: m.group(1) + '\u0001', prot)
    parts = SENT_EN.split(prot)
    return [p.replace('\u0001', '.').strip() for p in parts if p.strip()]


def en_sentences(text, lo=30, hi=240):
    prev = ''
    for para in (text or '').split('\n'):
        para = re.sub(r'\s+', ' ', para).strip()
        if len(para) < 40:
            continue
        for s in en_split(para):
            s = s.strip()
            if s[-1:] not in ('.', '!', '?', '”', '"'):
                continue                        # a fragment is not a sentence to ask about
            if lo <= len(s) <= hi:
                yield s, prev
            if len(s) > 20:
                prev = s


def subject_name(sent):
    """The capitalised subject at the head of an English sentence, or None."""
    s = re.sub(r'^[“"‘\'\s]+', '', sent.strip())
    s = EN_LEAD.sub('', s)
    m = re.match(r'([A-Z][a-z’]+)\s+and\s+([A-Z][a-z’]+)', s)
    if m and m.group(1) not in EN_STOP and m.group(2) not in EN_STOP:
        return f'{m.group(1)} and {m.group(2)}', 'pair'
    m = re.match(r'([A-Z][a-z’]{2,}(?:\s+[A-Z][a-z’]{2,}){0,1})', s)
    if not m or m.group(1) in EN_STOP:
        return None
    name = m.group(1)
    if '’' in name or "'" in name or name.split()[0] in {'Can', 'Could', 'Would', 'Should',
                                                     'May', 'Might', 'Must', 'Dear', 'Please'}:
        return None
    if name.split()[0] in EN_TITLE or name.split()[0] in EN_STOP:
        return None
    if not re.search(r'\s+(?:[a-z’]+)\b', s[len(name):]):
        return None                             # a subject with no predicate is a fragment
    return name, 'single'


def article_gender(text, title):
    """Whether the article itself writes about its subject with he or with she."""
    i = (text or '').lower().find(title.lower())
    win = (text or '')[max(i - 200, 0):i + 4000] if i >= 0 else ''
    m, f = len(M_PRON.findall(win.lower())), len(F_PRON.findall(win.lower()))
    if m >= 3 and m > 4 * f:
        return 'm'
    if f >= 3 and f > 4 * m:
        return 'f'
    return None


def build_gender_map(books, limit=6):
    """he or she is decided by the book itself: vote the pronouns that follow each name."""
    votes = {}
    for d in books:
        for s, _ in en_sentences(d['text']):
            if s.lstrip()[0] in '“"':
                continue                # a line of dialogue opens with an address, not a subject
            sn = subject_name(s)
            if not sn or sn[1] != 'single':
                continue
            name = sn[0].split()[0]
            m, f = len(M_PRON.findall(s)), len(F_PRON.findall(s))
            v = votes.setdefault(name, [0, 0])
            v[0] += m
            v[1] += f
    gender = {}
    for name, (m, f) in votes.items():
        if m >= limit and m > 3 * f:
            gender[name] = 'm'
        elif f >= limit and f > 3 * m:
            gender[name] = 'f'
    return gender


def unambiguous_narrative(previous):
    if any(quote in previous for quote in ('“', '”', '"')):
        return False
    return not re.search(r'\b(?:the|a|an|his|her|their)\s+(?:stranger|man|woman|boy|girl|'
                         r'father|mother|wife|husband|brother|sister|son|daughter|friend|'
                         r'visitor|guest|servant|master|mistress|gentleman|lady)\b', previous, re.I)


Q_EN = {'he': ['{c} Who does "he" refer to?', '{c} In that sentence, who is "he"?',
               '{c} Which name could replace "he"?'],
        'she': ['{c} Who does "she" refer to?', '{c} In that sentence, who is "she"?',
                '{c} Which name could replace "she"?'],
        'they': ['{c} Who does "they" refer to?', '{c} Which group is "they" about?',
                 '{c} In that sentence, who are "they"?'],
        'it': ['{c} What does "it" refer to?', '{c} Which thing is "it"?',
               '{c} What name could replace "it"?'],
        'you': ['{c} Who does "you" refer to?', '{c} In that sentence, who is being told this?']}
A_EN = ['The pronoun "{p}" refers to {e}.', 'The answer is {e}.', 'The name meant by "{p}" is {e}.']
Q_SPEAK_EN = ['{c} Who is speaking?', '{c} Whose words are these?', '{c} Who says this?']


def mine_pronouns_en(books, arts, rnd, tag_books='gut_en', tag_arts='wiki_en'):
    gender = build_gender_map(books)
    out = {}

    def add(fam, ctx, pron, ent, url, pkey=None, src='', row=0):
        ctx = re.sub(r'\s+', ' ', ctx).strip()
        ent = re.sub(r'\s+', ' ', (ent or '').strip(' ,.;:')).strip()
        if not (30 <= len(ctx) <= 330) or not ent or len(ent) > 50 or ent in EN_STOP:
            return
        if ctx[-1] not in '.!?"”':
            ctx += '.'                  # an attribution clause ends on a name, not on a stop
        if re.sub(r'\s+', ' ', clean_ar(ctx)).rstrip('.').casefold() not in source_text:
            return
        if not pron and (ent.split()[0] in EN_TITLE or ent in EN_STOP or len(ent) < 3
                         or (src == tag_books and ent.split()[0] not in gender)):
            return
        if pron:
            q = rnd.choice(Q_EN[pron.lower()]).format(c=ctx + ' ')
        else:
            q = rnd.choice(Q_SPEAK_EN).format(c=ctx + ' ')
        a = ent.rstrip('.') + '.'
        out.setdefault(fam, []).append((q, a.rstrip('.') + '.', {'url': url, 'fam': fam,
                                                                'pronoun': pron or pkey or '',
                                                                'answer_entity': ent,
                                                                'src': src, 'row': row,
                                                                'context': ctx}))

    # --- narrative he / she / they, and speech I / we / you, from the novels
    for bi, d in enumerate(books):
        source_text = re.sub(r'\s+', ' ', clean_ar(d['text'])).casefold()
        url = d.get('url', '')
        for s, prev in en_sentences(d['text']):
            m = EN_HEAD.match(s)
            if m and prev and prev.lstrip()[0] not in '“"' and s.lstrip()[0] not in '“"':
                pron = m.group(1)
                sn = subject_name(prev)
                if sn:
                    name, kind = sn
                    low = pron.lower()
                    ok = ((low in ('he', 'she') and kind == 'single' and
                           gender.get(name.split()[0]) == ('m' if low == 'he' else 'f')) or
                          (low == 'they' and kind == 'pair'))
                    if ok and unambiguous_narrative(prev):
                        add('en ' + low, f'{prev} {s}', pron, name, url,
                            src=tag_books, row=bi)
            for mm in ATTRIB_PRE.finditer(s):
                finish(mm.group(3), mm.group(1), mm.group(2), s, mm, rnd, url, add,
                       tag_books, bi)
            for mm in ATTRIB_POST.finditer(s):
                finish(mm.group(1), mm.group(3), mm.group(2), s, mm, rnd, url, add,
                       tag_books, bi)
    # --- people: the article itself decides the gender, so he and she are read off the prose
    for ai, d in enumerate(arts):
        source_text = re.sub(r'\s+', ' ', clean_ar(d['text'])).casefold()
        title = (d.get('title') or '').strip()
        if len(title) < 4 or d.get('group') not in ('person', 'woman', 'group', 'thing'):
            continue
        g = article_gender(d.get('text', ''), title) if d.get('group') in ('person', 'woman') else None
        ntitle = title.lower()
        for s, prev in en_sentences(d['text']):
            m = EN_HEAD.match(s)
            # the title has to open the previous sentence: that is what makes it the antecedent
            if not m or not re.match(r'^(?:The|A|An|His|Her|Their)?\s*' + re.escape(ntitle),
                                     (prev or '').lstrip(), re.I):
                continue
            pron = m.group(1).lower()
            if s.lstrip()[0] in '“"' or not unambiguous_narrative(prev):
                continue
            if pron in ('he', 'she') and g == ('m' if pron == 'he' else 'f'):
                add('en ' + pron, f'{prev} {s}', pron, title, d.get('url', ''),
                    src=tag_arts, row=ai)
            elif pron == 'it' and d.get('group') in ('thing', 'group'):
                add('en it', f'{prev} {s}', 'it', title, d.get('url', ''),
                    src=tag_arts, row=ai)
            elif pron == 'they' and d.get('group') == 'group':
                add('en they', f'{prev} {s}', 'they', title, d.get('url', ''),
                    src=tag_arts, row=ai)
    return out


def finish(inner, speaker, addressee, s, mm, rnd, url, add, src='', row=0):
    """Turn one attributed quotation into an I / we / you example."""
    speaker = (speaker or '').strip()
    if len(speaker.split()) > 3 or speaker in EN_STOP or speaker.split()[0] in EN_TITLE:
        return
    ctx = re.sub(r'\s+', ' ', mm.group(0)).strip()
    for pr in ('I',):
        # A single quoted speaker does not identify the entire group meant by "we".
        if re.search(r'\b' + pr + r'\b', inner) and len(speaker) > 2:
            add(f'en quote {pr.lower()}', ctx, None, speaker, url, pkey=pr.lower(),
                src=src, row=row)
    if addressee and re.search(r'\byou\b', inner, re.I):
        add('en quote you', ctx, 'you', addressee.strip(), url, src=src, row=row)
    elif re.search(r'\byou\b', inner, re.I):
        m = re.search(r'\bsaid\s+to\s+([A-Z][a-z’]+(?:\s+[A-Z][a-z’]+){0,2})', ctx)
        if not m:
            m = re.search(r'\bto\s+([A-Z][a-z’]+(?:\s+[A-Z][a-z’]+){0,2})', ctx)
        if m and len(speaker) > 2 and m.group(1).split()[0] not in EN_TITLE:
            add('en quote you', ctx, 'you', m.group(1), url, src=src, row=row)


# ============================================================================
# 4. driving the fact miner, allocation, and the files
# ============================================================================
FACT_CAPS = {'definition': 600, 'year': 800, 'located': 150, 'founded': 110, 'capital': 60,
             'population': 40, 'born_died': 45, 'official': 45}
QUOTA = {'brand': 150, 'weather': 155, 'facts': 1000, 'pron_ar': 400, 'pron_en': 400}


def mine_facts(arts, rnd, use_title=True, tag='wiki_ar'):
    """{family: [(instruction, response, meta)]} with the response copied from the article.

    Wikipedia rows carry a title, which anchors the question. The sliced paragraphs have no
    title, so there the subject of the sentence itself is used and only the frames that stay
    sound without an article are allowed. `tag` plus the row index let the audit reopen the
    exact source row and prove the response is published wording, not a paraphrase.
    """
    fams = facts_families()
    allow = None if use_title else ('definition', 'located', 'year')
    out, seen = {}, set()
    for row_no, d in enumerate(arts):
        raw_title = (d.get('title') or '').strip() if use_title else ''
        title = norm(raw_title)
        url = d.get('url') or d.get('source') or ''
        if use_title and len(title) < 3:
            continue
        for sent, _ in ar_sentences(d['text']):
            if bad_sentence(sent) or '؟' in sent:
                continue
            subj = raw_title if use_title else ar_lead_np(sent)
            if not subj:
                continue
            ns = norm(sent)
            if word_at(ns, norm(subj)) < 0:
                continue
            for name, rx in fams:
                if allow and name not in allow:
                    continue
                pair = fact_questions(name, rx, sent, subj, rnd)
                if not pair:
                    continue
                q, a = pair
                key = re.sub(r'\s+', ' ', q).strip()
                if key in seen or not a or len(q) > 320:
                    continue
                seen.add(key)
                out.setdefault(name, []).append((q, a, {'url': url, 'title': subj,
                                                        'fam': name, 'src': tag,
                                                        'row': row_no}))
    return out


def load_vendor(path, fam, src='vendor'):
    rows = []
    for row_no, r in enumerate(load_jsonl(path)):
        q, a = (r.get('instruction') or '').strip(), (r.get('response') or '').strip()
        if q and a:
            rows.append((q, a, {'fam': fam, 'file': os.path.basename(path),
                                'src': src, 'row': row_no}))
    return rows


def allocate(groups, quota, rnd):
    """Round-robin over families so no single pattern dominates the corpus."""
    pools = {f: list(v) for f, v in groups.items() if v}
    for f in pools:
        rnd.shuffle(pools[f])
    order = sorted(pools, key=lambda f: -len(pools[f]))
    taken, left = [], quota
    while left and any(pools[f] for f in order):
        for f in order:
            if not left:
                break
            if pools[f]:
                taken.append(pools[f].pop())
                left -= 1
    return taken


# Decimal dots and single-letter initials do not end a sentence.
NOT_END = re.compile(r'(?:(?<=\d)\.(?=\d)|\b[A-Za-z]\.(?=\s))')


def one_sentence(resp):
    """The audit rule: a response is a single sentence that stops."""
    r = EN_ABBR.sub(lambda m: m.group(0)[:-1] + '\x00', resp.strip())
    r = NOT_END.sub('\x00', r)
    if not r or r[-1] not in '.؛؟!':
        return False
    return not re.search(r'[.؛؟!](?=\s|$|[\u0600-\u06ff])', r[:-1]) and '\n' not in r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--wiki', default=os.path.join(ROOT, 'out', 'wiki_ar_articles.jsonl'))
    ap.add_argument('--slice', default=os.path.join(ROOT, 'out', 'real_slice_arabic.jsonl'))
    ap.add_argument('--books', default=os.path.join(ROOT, 'out', 'gut_en_books.jsonl'))
    ap.add_argument('--en', default=os.path.join(ROOT, 'out', 'wiki_en_articles.jsonl'))
    ap.add_argument('--en-women', default=os.path.join(ROOT, 'out', 'wiki_en_articles_women.jsonl'))
    ap.add_argument('--brand', default=os.path.join(HERE, 'sft_wameed_brand.jsonl'))
    ap.add_argument('--weather', default=os.path.join(HERE, 'sft_weather_qa.jsonl'))
    ap.add_argument('--out', default=os.path.join(HERE, 'sft_real_arabic.jsonl'))
    ap.add_argument('--prov', default=os.path.join(HERE, 'sft_real_arabic.provenance.jsonl'))
    ap.add_argument('--eval-out', default=os.path.join(HERE, 'eval_understanding.jsonl'))
    ap.add_argument('--eval-prov', default=os.path.join(HERE, 'eval_understanding.provenance.jsonl'))
    ap.add_argument('--report', default=os.path.join(ROOT, 'out', '_sft_build.txt'))
    ap.add_argument('--seed', type=int, default=13)
    ap.add_argument('--use-cache', action='store_true',
                    help='reuse explicitly created candidate pools for allocation-only changes')
    ap.add_argument('--report-only', action='store_true',
                    help='show what each family yields without writing the corpus')
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    arts = load_jsonl(args.wiki)
    slice_rows = load_jsonl(args.slice)
    books = load_jsonl(args.books)
    from fetch_gutenberg_en import BOOKS
    for book in books:
        if str(book.get('ebook')) in BOOKS:
            book['title'], book['author'] = BOOKS[str(book['ebook'])]
            book['licence'] = 'Public domain in the USA (Project Gutenberg); check local laws elsewhere'
    en_arts = load_jsonl(args.en) + load_jsonl(args.en_women)
    if len(arts) != 5398 or not slice_rows or not books or not en_arts:
        raise ValueError('Required downloaded source pools are missing or incomplete')
    rep = io.open(args.report, 'w', encoding='utf-8', buffering=1)

    def say(*a):
        rep.write(' '.join(str(x) for x in a) + '\n')

    def group_of(fam):
        if fam == 'brand':
            return 'brand'
        if fam == 'weather':
            return 'weather'
        if fam in FACT_CAPS:
            return 'facts'
        return 'pron_en' if fam.startswith('en ') else 'pron_ar'

    say(f'pools: arabic articles={len(arts)} arabic slice paragraphs={len(slice_rows)} '
        f'english articles={len(en_arts)} english books={len(books)}')

    cache = os.path.join(ROOT, 'out', '_sft_candidates.json')
    digest = hashlib.sha256()
    for path in (__file__, args.wiki, args.slice, args.books, args.en, args.en_women,
                 os.path.join(HERE, 'pronoun_scenarios.py'), os.path.join(HERE, 'fetch_gutenberg_en.py'),
                 os.path.join(HERE, 'understanding_data.py')):
        with open(path, 'rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
    fingerprint = digest.hexdigest()
    if args.use_cache:
        with open(cache, encoding='utf-8') as f:
            cached = json.load(f)
        if cached['seed'] != args.seed or cached.get('fingerprint') != fingerprint:
            raise ValueError('Candidate cache is stale; rebuild without --use-cache')
        facts, pr_ar, pr_en = cached['facts'], cached['pron_ar'], cached['pron_en']
        rnd.setstate(tuple([cached['random_state'][0], tuple(cached['random_state'][1]),
                            cached['random_state'][2]]))
    else:
        facts = mine_facts(arts, rnd)
        print('Wikipedia facts mined', flush=True)
        pr_ar = mine_pronouns_ar(arts, rnd)
        pr_ar.update(candidates(AR_SCENARIOS, 'ar'))
        print('Arabic pronouns mined', flush=True)
        pr_en = mine_pronouns_en(books, en_arts, rnd)
        pr_en.update(candidates(EN_SCENARIOS, 'en'))
        print('English pronouns mined', flush=True)
        with open(cache, 'w', encoding='utf-8') as f:
            json.dump({'seed': args.seed, 'fingerprint': fingerprint, 'facts': facts, 'pron_ar': pr_ar, 'pron_en': pr_en,
                       'random_state': rnd.getstate()}, f, ensure_ascii=False)
    pr_ar.update(candidates(AR_SCENARIOS, 'ar'))
    pr_en.update(candidates(EN_SCENARIOS, 'en'))
    brand = load_vendor(args.brand, 'brand', src='brand')
    weather = load_vendor(args.weather, 'weather', src='weather')

    # Reserve whole Wikipedia articles for the novel-fact holdout before any SFT selection.
    novel_rows = []
    for _, _, m in reversed(facts.get('definition', [])):
        if m['row'] not in novel_rows and not contains_reserved(m['title']):
            novel_rows.append(m['row'])
        if len(novel_rows) == 50:
            break
    reserved_articles = set(novel_rows)
    synthetic_sentences = {norm(s).strip() for r in load_jsonl(os.path.join(HERE, 'pretrain_t2t_mini.jsonl'))
                           for s in re.split(r'(?<=[.؟!])\s+', r.get('text', '')) if s.strip()}

    def eligible(groups, reserve_articles=True):
        return {fam: [(q, a, m) for q, a, m in pool
                      if one_sentence(a) and not contains_reserved(q + ' ' + a)
                      and norm(a).strip() not in synthetic_sentences
                      and not (reserve_articles and m.get('src') == 'wiki_ar'
                               and m['row'] in reserved_articles)]
                for fam, pool in groups.items()}

    fact_candidates = facts
    facts = eligible(facts)
    pr_ar = eligible({f: v for f, v in pr_ar.items()
                      if f.startswith(('direct ', 'head ', 'curated '))})
    pr_en = eligible(pr_en)

    say('\n--- mined candidates per family ---')
    for label, groups in (('facts', facts), ('arabic pronouns', pr_ar), ('english pronouns', pr_en)):
        say(f'{label}:')
        for f in sorted(groups, key=lambda x: -len(groups[x])):
            srcs = {}
            for _, _, meta in groups[f]:
                srcs[meta.get('src', '?')] = srcs.get(meta.get('src', '?'), 0) + 1
            mix = ' '.join(f'{k}={v}' for k, v in sorted(srcs.items()))
            say(f'   {len(groups[f]):5d}  {f}   [{mix}]')
    for label, rows in (('brand', brand), ('weather', weather)):
        say(f'   {len(rows):5d}  {label} (vendored)')

    if args.report_only:
        say('\n--- samples ---')
        for groups in (facts, pr_ar, pr_en):
            for f in sorted(groups):
                for q, a, meta in groups[f][:3]:
                    say(f'[{f}] {q}  ==>  {a}')
        rep.close()
        return 0

    # ---- assemble, honouring the quotas; reject rather than silently underfill ----
    picked, used_questions = [], set()

    def select(groups, count, label):
        unique = {}
        for fam, pool in groups.items():
            unique[fam] = []
            for q, a, m in pool:
                key = re.sub(r'\s+', ' ', q).strip().casefold()
                if key in used_questions or not one_sentence(a):
                    continue
                used_questions.add(key)
                unique[fam].append((q, a, m))
        batch = allocate(unique, count, rnd)
        if len(batch) != count:
            raise ValueError(f'{label}: need {count} valid unique examples, have {len(batch)}')
        picked.extend(batch)

    select({'brand': brand}, QUOTA['brand'], 'brand')
    select({'weather': weather}, QUOTA['weather'], 'weather')
    facts_capped = {}
    for f, pool in facts.items():
        rnd.shuffle(pool)
        facts_capped[f] = pool[:FACT_CAPS.get(f, 10 ** 6)]
    select(facts_capped, QUOTA['facts'], 'Wikipedia facts')
    select({'authored': pr_ar.pop('curated ar')}, len(AR_SCENARIOS), 'authored Arabic pronouns')
    select(pr_ar, QUOTA['pron_ar'] - len(AR_SCENARIOS), 'mined Arabic pronouns')
    select({'authored': pr_en.pop('curated en')}, len(EN_SCENARIOS), 'authored English pronouns')
    select(pr_en, QUOTA['pron_en'] - len(EN_SCENARIOS), 'mined English pronouns')

    seen_q, rows, prov, dropped = set(), [], [], {'dup': 0, 'bad': 0}
    for q, a, meta in picked:
        q, a = re.sub(r'\s+', ' ', q).strip(), re.sub(r'\s+', ' ', a).strip()
        if not one_sentence(a):
            dropped['bad'] += 1
            continue
        if q.lower() in seen_q:
            dropped['dup'] += 1
            continue
        seen_q.add(q.lower())
        rows.append({'instruction': q, 'response': a})
        prov.append(dict(meta, instruction=q, response=a))
    rnd.shuffle(rows)
    # the provenance list follows the shuffled corpus, so re-order it the same way
    order = {r['instruction']: i for i, r in enumerate(rows)}
    prov.sort(key=lambda p: order.get(p['instruction'], 10 ** 9))
    source_pools = {'wiki_ar': arts, 'slice_ar': slice_rows, 'gut_en': books, 'wiki_en': en_arts}
    for m in prov:
        if m.get('src') in source_pools:
            d = source_pools[m['src']][m['row']]
            m['licence'] = d.get('licence', d.get('license', 'See original source URL'))
            m['source_title'] = d.get('title', '')
        elif m['fam'] == 'weather':
            m['source'] = 'wameed-llm-0000:data/weather_sentences.txt; authored exercises, not live observations'
    for pool in fact_candidates.values():
        for _, _, m in pool:
            m['licence'] = arts[m['row']].get('licence', 'See original Wikipedia article')
    if len(rows) != sum(QUOTA.values()) or any(dropped.values()):
        raise ValueError(f'Invalid final corpus size {len(rows)}; dropped={dropped}')
    held_out, held_meta = build_held_out(rows, prov, fact_candidates,
                                        args.eval_out, args.eval_prov, valid_response=one_sentence)
    say(f'held-out: {len(held_out)} tests, 50 per category; never training data')

    with io.open(args.out, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with io.open(args.prov, 'w', encoding='utf-8', newline='\n') as f:
        for p in prov:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')

    say(f'\nwrote {len(rows)} examples -> {args.out}')
    say(f'provenance -> {args.prov}   dropped: {dropped}')
    tally = {}
    for p in prov:
        tally[group_of(p['fam'])] = tally.get(group_of(p['fam']), 0) + 1
        tally['   · ' + p['fam']] = tally.get('   · ' + p['fam'], 0) + 1
    say('\n--- final composition ---')
    for k in sorted(tally, key=lambda x: (x.startswith('   · '), x)):
        say(f'   {tally[k]:5d}  {k}')
    say('\n--- pronoun coverage in the written corpus ---')
    cov = {}
    for p in prov:
        pr = p.get('pronoun')
        if pr:
            cov[pr] = cov.get(pr, 0) + 1
    for k in sorted(cov, key=lambda x: -cov[x]):
        say(f'   {cov[k]:5d}  {k}')
    say('\n--- samples from each block ---')
    for grp in ('brand', 'weather', 'facts', 'pron_ar', 'pron_en'):
        shown = 0
        for p in prov:
            if group_of(p['fam']) == grp and shown < 4:
                say(f'[{grp}] {p["instruction"]}  ==>  {p["response"]}')
                shown += 1
    rep.close()
    print(f'wrote {len(rows)} examples -> {args.out}; report in {args.report}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
