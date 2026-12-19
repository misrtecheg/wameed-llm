# -*- coding: utf-8 -*-
"""Slice clean real Arabic articles out of the legacy engine's cached corpus.

يقطع شريحة عربية حقيقية نظيفة من متون المجلد القديم (wameed-llm-0000).

Source and licence (read from B's own manifest, build/tok-cache/manifest.json):
  fusha    HuggingFaceFW/fineweb-2, config arb_Arab     odc-by   ~137k docs
  egyptian Omartificial-Intelligence-Space/FineWeb2-Egyptian-Arabic  odc-by
The files are one document per line of raw web text, so they carry boilerplate,
Latin fragments, digit tables and menu junk that has to be filtered before use.
gulf (tweets) is deliberately not used: a tweet is not an article.
الملفات سطر لكل وثيقة، لذا تُفلتر الفضلات؛ tweets الخليج مستبعدة لأنها ليست مقالات.

Only a byte budget is taken (default 100MB) and only into the ignored out/ folder:
the 2.77GB is never copied into this repository.
تؤخذ شريحة 100 ميجابايت إلى out فقط، ولا تُنسخ الكتلة كلها إلى المستودع.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys

B_ROOT = r'C:\Users\Misrtech\Sources\wameed-llm-0000\build\tok-cache'
DEFAULT_SOURCES = [
    ('fusha', os.path.join(B_ROOT, 'sample', 'fusha.txt'), 'HuggingFaceFW/fineweb-2 (arb_Arab), ODbL/odc-by'),
    ('egyptian', os.path.join(B_ROOT, 'sample', 'egyptian.txt'), 'Omartificial-Intelligence-Space/FineWeb2-Egyptian-Arabic, odc-by'),
]

ARABIC = re.compile(r'[\u0600-\u06FF]')
LATIN = re.compile(r'[A-Za-z]')
WS_RUN = re.compile(r'[ \t]{6,}')

# Junk that never belongs in an article paragraph.
BAD_PATTERNS = [
    re.compile(r'https?://|www\.'),
    re.compile(r'<[a-zA-Z/][^>]{0,40}>'),                 # html left in the text
    re.compile(r'\{\{|\|\-|\!\!|\]\]'),                    # wiki markup leftovers
    re.compile(r'(?:function\(|var |window\.|\.php|\.js\b)'),  # code / script menus
    re.compile(r'\d{1,3}(?:[.,]\d{3})+\s*(?:\$|€|£|جنيه|ريال)'),  # price tables
    re.compile(r'(?:cookies|Privacy Policy|All Rights Reserved|حقوق الطبع|جميع الحقوق)', re.I),
    re.compile(r'(?:سجل الزيارات|اتصل بنا|أضف تعليق|شارك|تبويب|قائمة الرئيسية)'),   # site chrome
]

# Topic lexicons / معاجم المواضيع. A document is assigned to the bucket with the
# most distinct keyword hits; ties and misses fall back to daily life.
TOPIC_KEYS = {
    'science': ('الفيزياء', 'الكيمياء', 'الأحياء', 'الخلية', 'الطاقة', 'الالكترون', 'الإلكترون',
                'الفضاء', 'النجوم', 'المريخ', 'السرطان', 'اللقاح', 'الدماغ', 'الحاسوب', 'البرمجية',
                'الرياضيات', 'الهندسة', 'التلسكوب', 'الذرة', 'البحوث العلمية', 'الاختراع', 'الابتكار',
                'الجينات', 'الحمض النووي', 'الاحتباس الحراري', 'الطب', 'المستشفى', 'التشخيص', 'الفيروس'),
    'history': ('تاريخ', 'الحرب العالمية', 'الفرعون', 'الفراعنة', 'الدولة العثمانية', 'الخليفة',
                'السلطان', 'الحملات الصليبية', 'العصر العباسي', 'الأمويين', 'حضارة', 'الآثار',
                'المخطوطات', 'الثورة', 'الاستقلال', 'الاحتلال', 'القرن التاسع عشر', 'البابليين',
                'الآشوريين', 'الفينيقيين', 'الرومان', 'البيزنطيين', 'أحمد عرابي', 'صلاح الدين'),
    'geography': ('جغرافيا', 'المناخ', 'النهر', 'البحر', 'الجبل', 'الصحراء', 'العاصمة', 'المحافظات',
                  'الدولة تقع', 'قارة', 'خليج', 'مضيق', 'جزيرة', 'بحيرة', 'الحدود', 'المساحة',
                  'الكثافة السكانية', 'نهر النيل', 'الوطن العربي', 'أمريكا', 'أفريقيا', 'أوروبا', 'آسيا'),
    'religion': ('الإسلام', 'المسيحية', 'اليهودية', 'القرآن', 'السنة النبوية', 'الحديث', 'الفقه',
                 'الشريعة', 'الصلاة', 'الصيام', 'الحج', 'الزكاة', 'المسجد', 'الكنيسة', 'الدير',
                 'الفتوى', 'الصحابة', 'أمير المؤمنين', 'الائمة', 'الزيدية', 'الصوفية', 'العقيدة', 'الدين'),
    'sports': ('كرة القدم', 'المنتخب', 'النوادي', 'البطولة', 'الدوري', 'المباراة', 'الأهداف',
               'اللاعب', 'المدرب', 'الحكم', 'الأولمبي', 'الالعاب', 'السلة', 'الطائرة', 'التنس',
               'ألعاب القوى', 'المصارعة', 'رفع الأثقال', 'السباحة', 'الجولة النهائية', 'الوسام'),
    'daily': ('الطعام', 'المطبخ', 'الوصفة', 'المكونات', 'الصحة', 'الغذاء', 'الأسرة', 'التعليم',
              'المدرسة', 'الجامعة', 'الطالب', 'العمل', 'الوظيفة', 'الراتب', 'السوق', 'التسوق',
              'المنزل', 'الأثاث', 'الديكور', 'السيارة', 'المواصلات', 'الرحلة', 'السياحة', 'الفندق',
              'الزواج', 'الطفل', 'النوم', 'الرياضة اليومية', 'الطب البديل', 'الوصفات'),
}
TOPIC_QUOTA_MB = {
    'science': 20, 'history': 18, 'geography': 18, 'religion': 16, 'sports': 12, 'daily': 16,
}


def classify(text):
    """Pick the topic bucket with the most distinct keywords present."""
    best, best_n = None, 0
    for topic, keys in TOPIC_KEYS.items():
        n = sum(1 for k in keys if k in text)
        if n > best_n:
            best, best_n = topic, n
    return best if best_n >= 2 else 'daily'


def arabic_ratio(text):
    """Share of the letters that are Arabic / نسبة الحروف العربية من مجموع الحروف."""
    a, l = len(ARABIC.findall(text)), len(LATIN.findall(text))
    return a / (a + l) if a + l else 0.0


def clean(text):
    """Normalise whitespace so the doc is a plain run of paragraphs."""
    text = WS_RUN.sub(' ', text.replace('\r', ' ').replace('\t', ' '))
    return re.sub(r' {2,}', ' ', text).strip()


def acceptable(text, min_chars, max_chars):
    if not (min_chars <= len(text) <= max_chars):
        return False
    if arabic_ratio(text) < 0.85:
        return False
    if len(text) and sum(ch.isdigit() for ch in text) / len(text) > 0.12:
        return False
    words = text.split()
    if len(words) < 60 or len(set(words)) / len(words) < 0.30:
        return False
    return not any(p.search(text) for p in BAD_PATTERNS)


def main():
    ap = argparse.ArgumentParser(description='Slice real Arabic articles / تقطيع شريحة عربية حقيقية')
    ap.add_argument('--total-mb', type=float, default=100.0, help='byte budget of the slice')
    ap.add_argument('--min-chars', type=int, default=1500)
    ap.add_argument('--max-chars', type=int, default=20000)
    ap.add_argument('--keep-prob', type=float, default=0.35,
                    help='random share of the good documents collected (spreads the slice over '
                         'the whole file) / عينة عشوائية من الوثائق المقبولة')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--out', default='out/real_slice_arabic.jsonl')
    ap.add_argument('--report', default='out/_slice_report.txt')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    total_budget = int(args.total_mb * 1e6)
    weight_sum = sum(TOPIC_QUOTA_MB.values())
    budget = {t: int(total_budget * TOPIC_QUOTA_MB[t] / weight_sum) for t in TOPIC_QUOTA_MB}
    seen, scanned, rejected = set(), 0, {}
    pool = {t: [] for t in TOPIC_QUOTA_MB}
    scanned_lines = 0

    for source, path, licence in DEFAULT_SOURCES:
        if not os.path.exists(path):
            print(f'SKIP missing source: {path}', file=sys.stderr)
            continue
        print(f'reading {source}: {path}', file=sys.stderr)
        # FineWeb shards are grouped by crawl, so taking the first documents that pass
        # would fill the slice with one site's style. A random keep-share spreads the
        # collection over the whole file and the topic budgets are applied afterwards.
        # العينة العشوائية توزع المجموعة على كامل الملف، ثم تُطبَّق ميزانيات المواضيع.
        with io.open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                scanned_lines += 1
                text = clean(line)
                if not acceptable(text, args.min_chars, args.max_chars):
                    rejected[source] = rejected.get(source, 0) + 1
                    continue
                if rng.random() > args.keep_prob:
                    continue
                key = hashlib.md5(text.encode('utf-8')).hexdigest()
                head_key = hashlib.md5(text[:1200].encode('utf-8')).hexdigest()
                if key in seen or head_key in seen:
                    continue
                seen.add(key)
                seen.add(head_key)
                topic = classify(text)
                pool[topic].append({'topic': topic, 'source': source, 'licence': licence,
                                    'bytes': len(text.encode('utf-8')), 'text': text})

    # Fill each topic up to its own share; bytes freed by a short topic are handed to
    # the topics that still hold documents so the slice still reaches its budget.
    # ما يتبقى من ميزانية الموضوع القصير يوزع على المواضيع الغزيرة.
    for docs in pool.values():
        rng.shuffle(docs)
    order = list(TOPIC_QUOTA_MB)
    chosen, chosen_ids, used = [], set(), {t: 0 for t in order}

    def greedy(topics, cap_per_topic):
        for topic in topics:
            for doc in pool[topic]:
                if id(doc) in chosen_ids:
                    continue
                if used[topic] >= cap_per_topic[topic]:
                    break
                if sum(used.values()) + doc['bytes'] > total_budget:
                    return
                chosen.append(doc)
                chosen_ids.add(id(doc))
                used[topic] += doc['bytes']

    greedy(sorted(order, key=lambda t: -budget[t]), budget)
    relaxed = {t: total_budget for t in order}
    while sum(used.values()) < total_budget * 0.98:
        before = sum(used.values())
        greedy(sorted(order, key=lambda t: -len(pool[t])), relaxed)
        if sum(used.values()) == before:
            break

    stats = {t: sum(1 for d in chosen if d['topic'] == t) for t in order}
    pool_stats = {t: len(v) for t, v in pool.items()}
    total_bytes = sum(used.values())
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    rng.shuffle(chosen)
    with io.open(args.out, 'w', encoding='utf-8') as f:
        for doc in chosen:
            f.write(json.dumps({k: doc[k] for k in ('topic', 'source', 'licence', 'text')},
                               ensure_ascii=False) + '\n')

    lines = [
        f'scanned_lines={scanned_lines} rejected={rejected} collected={sum(pool_stats.values())} kept={len(chosen)}',
        f'slice_bytes={total_bytes} ({total_bytes/1e6:.1f}MB) chars={sum(len(d["text"]) for d in chosen)}',
        'collected_per_topic=' + ', '.join(f'{t}:{pool_stats[t]}' for t in sorted(pool_stats)),
        'docs_per_topic=' + ', '.join(f'{t}:{stats[t]}' for t in sorted(stats)),
        'MB_per_topic=' + ', '.join(f'{t}:{used[t]/1e6:.1f}' for t in sorted(used)),
        'per_source=' + ', '.join(f'{s}:{sum(1 for d in chosen if d["source"] == s)}' for s, _p, _l in DEFAULT_SOURCES),
        'output=' + args.out,
    ]
    io.open(args.report, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
