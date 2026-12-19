# -*- coding: utf-8 -*-
"""Download full Arabic Wikipedia articles and clean them into plain prose.

ينزّل مقالات ويكيبيديا العربية كاملة وينظّفها إلى فقرات نصية.

Why raw wikitext instead of prop=extracts: TextExtracts answers with a truncated or
intro-only text for many Arabic pages, and the task needs whole non-stub articles.
Each page is fetched with action=query&prop=revisions and the markup is removed here:
links, tables, <ref> references and [1] markers, categories, infobox templates,
headings, galleries and images.
يُنزّل النص الخام عبر revisions ثم تُزال الوصلات والجداول والمراجع والتصنيفات وصناديق
المعلومات والعناوين والصور في هذا الملف.

Layout note: Arabic Wikipedia puts articles in subcategories, so a top category such
as تصنيف:علوم holds only ~90 direct pages. Candidates are therefore collected through
each topic's categories *and* a random sample of their subcategories, and because the
category listings are alphabetical while this MediaWiki no longer accepts an alphabet
offset, each category is read in a random direction and the candidate titles are
shuffled before their text is fetched in batches of 50.
تُجمع المرشحات من التصنيفات ومن تصنيفاتها الفرعية، ويُقرأ كل تصنيف باتجاه عشوائي ثم تُخلط
العناوين وتُجلب نصوصها على دفعات من خمسين عنوانًا.

Licence: every article is CC BY-SA 4.0 and the page URL is stored per document so
attribution can be reconstructed later.
الترخيص CC BY-SA 4.0 ويُحفظ رابط كل مقال للنسبة.
"""
import argparse
import gzip
import io
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

API = 'https://ar.wikipedia.org/w/api.php'
UA = 'WameedLLM/1.0 (https://github.com/misrtecheg/wameed-llm; model training research) python-urllib'

# Verified against the live API (out/_cat_probe.txt). Both the bare and the definite
# form are listed because Arabic uses them inconsistently; dead names simply yield
# no members and are skipped.
TOPIC_CATEGORIES = {
    'science': ('علوم', 'الفيزياء', 'فيزياء', 'الكيمياء', 'كيمياء', 'علم الأحياء', 'أحياء',
                'الطب', 'طب', 'طب الأسنان', 'الفضاء', 'فضاء', 'الفلك', 'فلك', 'الرياضيات',
                'رياضيات', 'تقنية', 'الحاسوب', 'معلوماتية', 'الجيولوجيا', 'جيولوجيا', 'البيئة',
                'طاقة', 'اختراعات', 'كيمياء حيوية', 'علم الأعصاب'),
    'history': ('تاريخ', 'التاريخ', 'علم التاريخ', 'حضارات', 'تاريخ حسب البلد', 'مصر القديمة',
                'بلاد الرافدين', 'اليونان القديمة', 'الرومان', 'روما', 'الدولة العباسية',
                'الدولة الأموية', 'الدولة العثمانية', 'الأندلس', 'الحرب العالمية الأولى',
                'الحرب العالمية الثانية', 'آثار', 'الآثار', 'متاحف', 'متحف', 'ملوك', 'سلالات حاكمة',
                'ثورات', 'استعمار'),
    'geography': ('جغرافيا', 'الجغرافيا', 'دول', 'عواصم', 'مدن', 'جزر', 'جبال', 'جبل', 'أنهار',
                  'بحيرات', 'صحاري', 'محافظات', 'آسيا', 'أفريقيا', 'أوروبا', 'أمريكا الشمالية',
                  'أمريكا الجنوبية', 'أوقيانوسيا', 'محيطات', 'الخليج العربي', 'بحار', 'مضائق',
                  'مطارات', 'سكك حديدية', 'جغرافيا طبيعية'),
    'religion': ('أديان', 'الأديان الإبراهيمية', 'الإسلام', 'المسيحية', 'اليهودية', 'البوذية',
                 'الهندوسية', 'القرآن', 'قرآن', 'الفقه', 'فقه', 'الشريعة', 'العقيدة', 'عقيدة',
                 'الأنبياء', 'أنبياء', 'الصحابة', 'الحديث', 'حديث', 'العبادات', 'مساجد', 'كنائس',
                 'أديان مقارنة', 'تصوف', 'أخلاق'),
    'daily': ('حياة يومية', 'الثقافة', 'ثقافة', 'طعام', 'أطعمة', 'مطبخ', 'مشروبات', 'صحة',
              'الصحة', 'تغذية', 'تعليم', 'جامعة', 'مدرسة', 'سياحة', 'سفر', 'النقل', 'عائلة',
              'زواج', 'طفل', 'منزل', 'أثاث', 'أزياء', 'أسواق', 'تسوق', 'لغات', 'موسيقى',
              'سينما', 'مسرح', 'رياضة', 'عمل', 'وظيفة'),
    'sports': ('رياضات', 'الرياضة', 'رياضة', 'كرة القدم', 'كرة السلة', 'كرة اليد', 'الكرة الطائرة',
               'تنس', 'سباحة', 'ألعاب قوى', 'ألعاب أولمبية', 'الملاكمة', 'مصارعة', 'رفع الأثقال',
               'دراجات هوائية', 'فنون قتالية', 'جودو', 'تايكوندو', 'جمباز', 'رياضات بحرية',
               'رياضات ميكانيكية', 'ألعاب رياضية'),
}
MIN_WORDS = 500          # a stub is not an article / المقالة القصيرة غير مقبولة

COMMENT = re.compile(r'<!--.*?-->', re.S)
REF_SELF = re.compile(r'<ref[^>]*/>', re.S)
REF_PAIR = re.compile(r'<ref[^>]*>.*?</ref>', re.S | re.I)
BLOCK_TAGS = re.compile(
    r'<(gallery|imagemap|timeline|score|math|code|pre|div|span|table|tr|td|th|img|map|small|center)[^>]*>.*?</\1>',
    re.S | re.I)
SELF_TAGS = re.compile(r'<(br|hr|img|includeonly|noinclude|nowiki)\s*/?>', re.I)
ANY_TAG = re.compile(r'</?[a-zA-Z][^>]*>')
MAGIC = re.compile(r'__[A-Za-z]+__')
HEADING = re.compile(r"(?m)^\s*={1,6}\s*(.*?)\s*={1,6}\s*$")
CAT_LINK = re.compile(r'\[\[\s*(?:تصنيف|Category)\s*:[^\]]*\]\]', re.I)
FILE_LINK = re.compile(r'\[\[\s*(?:ملف|صورة|Media|File|Image)\s*:[^\]]*\]\]', re.I)
EXT_LINK = re.compile(r'\[(?:https?|ftp)\s*://[^\s\]]+(?:\s+([^\]]*))?\]')
BARE_URL = re.compile(r'<(?:https?|ftp)://[^>]+>')
LIST_LINE = re.compile(r'(?m)^\s*[*#:;]{1,4}\s')
ARABIC = re.compile(r'[\u0600-\u06FF]')
LATIN = re.compile(r'[A-Za-z]')
# pages that are not encyclopaedic articles: disambiguation, lists, portals, votes
BAD_TITLE = re.compile(r'\(توضيح\)|^قائمة|^قائمة_|بوابة:|نقاش:|مستخدم:|ويكيبيديا:|تصويت')


def _cut_balanced(text, open_tok, close_tok):
    """Remove nested {{...}} / {|...|} blocks by counting the delimiters.

    Regexes cannot span nesting, so an infobox ({{معلومات مدينة ... }}) is dropped by
    walking the string and matching brace depth instead. Newlines that fall inside a
    removed block are kept so the paragraph structure of the article survives.
    تُزال القوالب المتداخلة بعدّ الأقواس لأن التعبير النمطي لا يتعامل مع التداخل.
    """
    out, i, depth = [], 0, 0
    n = len(text)
    while i < n:
        if text.startswith(open_tok, i):
            depth += 1
            i += len(open_tok)
            continue
        if depth and text.startswith(close_tok, i):
            depth -= 1
            i += len(close_tok)
            continue
        if depth == 0:
            out.append(text[i])
        elif text[i] == '\n':
            out.append('\n')
        i += 1
    return ''.join(out)


def strip_templates(text):
    """Drop every template call, which also removes infoboxes and cleanup tags."""
    prev = None
    while prev != text:
        prev = text
        text = _cut_balanced(text, '{{', '}}')
    return text


def resolve_links(text):
    """[[target|label]] -> label, [[target]] -> target, nested links included."""
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r'\[\[[^\[\]]*\|([^\[\]|]*?)\]\]', r'\1', text)
        text = re.sub(r'\[\[([^\[\]|]*?)\]\]', r'\1', text)
    return re.sub(r'[\[\]]', '', text)          # stray brackets from broken markup


def clean_wikitext(text):
    """Full wikitext -> plain Arabic prose with blank-line paragraph breaks."""
    text = COMMENT.sub(' ', text)
    text = REF_PAIR.sub(' ', text)
    text = REF_SELF.sub(' ', text)
    text = BLOCK_TAGS.sub(' ', text)
    text = _cut_balanced(text, '{|', '|}')             # wikitable blocks
    text = strip_templates(text)
    text = ANY_TAG.sub(' ', text)
    text = SELF_TAGS.sub(' ', text)
    text = MAGIC.sub(' ', text)
    text = CAT_LINK.sub(' ', text)
    text = FILE_LINK.sub(' ', text)
    text = EXT_LINK.sub(lambda m: m.group(1) or ' ', text)
    text = BARE_URL.sub(' ', text)
    text = resolve_links(text)
    text = HEADING.sub(lambda m: '\n\n' + m.group(1) + '\n\n', text)
    text = LIST_LINE.sub('\n', text)
    text = text.replace("'''", '').replace("''", '')
    text = re.sub(r'\[\d{1,3}\]', ' ', text)            # leftover [1] reference markers
    # an emptied bracket pair is a template residue and never prose
    # القوس الفارغ بقايا قالب وليس نصًا
    text = re.sub(r'\(\s*\)|\[\s*\]|«\s*»|"\s*"', ' ', text)
    text = re.sub(r'[,،]\s*[.)\]]', lambda m: m.group(0)[-1], text)
    text = re.sub(r'[□■►◄•·|§]', ' ', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def arabic_ratio(text):
    a, l = len(ARABIC.findall(text)), len(LATIN.findall(text))
    return a / (a + l) if a + l else 0.0


def api_get(params, tries=4):
    """GET the API with a policy-compliant UA, gzip decoding and retry/backoff."""
    params = dict(params, format='json', formatversion='2')
    url = API + '?' + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept-Encoding': 'gzip'})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read()
                if r.headers.get('Content-Encoding') == 'gzip':
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode('utf-8'))
        except Exception as e:                                    # noqa: BLE001 - transient net errors
            if attempt == tries - 1:
                print(f'  api failed: {e}', file=sys.stderr)
                return None
            time.sleep(2.0 * (attempt + 1))
    return None


def subcategories(cat, rng, delay, sample=8):
    """One level of subcategories, shuffled, to reach the bulk of the articles."""
    d = api_get({'action': 'query', 'list': 'categorymembers', 'cmtitle': f'تصنيف:{cat}',
                 'cmtype': 'subcat', 'cmlimit': 300, 'maxlag': 5}, tries=2)
    if not d:
        return []
    names = [m['title'].split(':', 1)[-1] for m in d.get('query', {}).get('categorymembers', [])]
    rng.shuffle(names)
    time.sleep(delay)
    return names[:sample]


def enumerate_members(cat, rng, delay, pages=3, limit=200):
    """Collect page titles of one category through a few continuation pages.

    gcmstart is a timestamp parameter in this MediaWiki version, so an alphabetical
    offset cannot be requested; instead the listing direction is chosen at random per
    category and the titles are shuffled later, which spreads the sample across the
    Arabic letters without using an unsupported parameter.
    تُجمع عناوين التصنيف عبر عدّة صفحات متابعة، ويختار اتجاه السرد عشوائيًا لكل تصنيف
    لأن الوسيط gcmstart صار وسيطًا زمنيًا ولا يصلح للترتيب الأبجدي.
    """
    titles, cont, direction = [], {}, rng.choice(['ascending', 'descending'])
    for _ in range(pages):
        d = api_get({'action': 'query', 'list': 'categorymembers', 'cmtitle': f'تصنيف:{cat}',
                     'cmtype': 'page', 'cmlimit': limit, 'cmdir': direction, 'maxlag': 5, **cont},
                    tries=2)
        if not d:
            break
        batch = d.get('query', {}).get('categorymembers', [])
        titles.extend(m['title'] for m in batch)
        if not batch or 'continue' not in d:
            break
        cont = dict(d['continue'])
        time.sleep(delay)
    return titles


def fetch_pages(titles, delay):
    """Wikitext for up to 50 titles in one revisions request.

    rvlimit must stay out of the query: MediaWiki rejects it together with several
    titles, and one revision per page (the current one) is exactly what is wanted.
    لا يُستخدم rvlimit لأنه مرفوض مع عدة عناوين، والمطلوب نسخة واحدة لكل صفحة.
    A page size filter runs before this call: most sports and geography category
    members are short club or village pages, and pulling their full text only to drop
    them would waste most of the download.
    تُصفّى الصفحات بحجمها قبل جلب نصها لأن أغلب مرشحات الرياضة والجغرافيا قصيرة.
    """
    d = api_get({'action': 'query', 'prop': 'revisions', 'rvprop': 'content', 'rvslots': 'main',
                 'redirects': 1, 'titles': '|'.join(titles), 'maxlag': 5}, tries=3)
    time.sleep(delay)
    if not d:
        return []
    pages = []
    for p in d.get('query', {}).get('pages', []):
        if 'missing' in p or not p.get('revisions'):
            continue
        slot = p['revisions'][0].get('slots', {}).get('main', {})
        body = slot.get('content') or slot.get('*') or ''
        if body:
            pages.append((p.get('title', ''), p.get('pageid'), body))
    return pages


def page_sizes(titles, delay):
    """Return {title: revision_size_in_bytes} for a batch of titles (cheap pre-filter).

    rvprop=size costs a fraction of the full text, so a 500-word article can be picked
    out of a category of stubs before any content is transferred.
    يعطي حجم كل صفحة بتكلفة ضئيلة لاختيار المقالات الطويلة قبل تنزيل نصها.
    """
    d = api_get({'action': 'query', 'prop': 'revisions', 'rvprop': 'size', 'redirects': 1,
                 'titles': '|'.join(titles), 'maxlag': 5}, tries=3)
    time.sleep(delay)
    sizes = {}
    if d:
        for p in d.get('query', {}).get('pages', []):
            revs = p.get('revisions')
            if revs:
                sizes[p.get('title', '')] = revs[0].get('size', 0)
    return sizes


def acceptable_article(title, body, min_words):
    """Reject redirects, namespace pages, disambiguation and stub-after-cleaning."""
    if BAD_TITLE.search(title) or ':' in title or '/' in title:
        return None
    if body.lstrip().startswith(('#تحويل', '#REDIRECT', '#redirect')):
        return None
    text = clean_wikitext(body)
    if len(text.split()) < min_words or arabic_ratio(text) < 0.80:
        return None
    if sum(ch.isdigit() for ch in text) / max(1, len(text)) > 0.12:
        return None
    return text


def load_existing(path):
    """Read titles already fetched so a top-up run can continue one output file.

    يعيد العناوين المحمّلة سابقًا حتى تستكمل عملية لاحقة نفس الملف دون تكرار مقال.
    """
    counts, titles = {}, set()
    if not os.path.exists(path):
        return counts, titles
    with io.open(path, encoding='utf-8') as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except ValueError:
                continue
            topic, title = doc.get('topic'), doc.get('title')
            if not topic or not title:
                continue
            counts[topic] = counts.get(topic, 0) + 1
            titles.add(title)
    return counts, titles


def main():
    ap = argparse.ArgumentParser(description='Fetch full Arabic Wikipedia articles / تنزيل مقالات ويكيبيديا')
    ap.add_argument('--target', type=int, default=5000, help='articles to keep')
    ap.add_argument('--per-topic', type=int, default=0, help='override the per-topic share')
    ap.add_argument('--min-words', type=int, default=MIN_WORDS)
    ap.add_argument('--min-bytes', type=int, default=6000,
                    help='drop pages whose revision is smaller than this before downloading text '
                         '(500 Arabic words are ~6 kB of wikitext); 0 turns the pre-filter off')
    ap.add_argument('--subcat-sample', type=int, default=8)
    ap.add_argument('--enum-pages', type=int, default=3, help='categorymembers pages per category')
    ap.add_argument('--candidate-mul', type=float, default=4.0,
                    help='candidate titles collected per article wanted (pass rate is < 1)')
    ap.add_argument('--only-topics', default='', help='comma separated topics to (re)fill')
    ap.add_argument('--append', action='store_true',
                    help='keep --out and only fetch the missing share per topic')
    ap.add_argument('--delay', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--out', default='out/wiki_ar_articles.jsonl')
    ap.add_argument('--report', default='out/_wiki_report.txt')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    per_topic = args.per_topic or max(1, args.target // len(TOPIC_CATEGORIES))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    topics = [t.strip() for t in args.only_topics.split(',') if t.strip()] or list(TOPIC_CATEGORIES)
    unknown = [t for t in topics if t not in TOPIC_CATEGORIES]
    if unknown:
        raise SystemExit(f'unknown topic(s): {unknown}')
    done_counts, seen_titles = ({}, set())
    if args.append:
        done_counts, seen_titles = load_existing(args.out)

    got_by_topic, report = dict(done_counts), []
    with io.open(args.out, 'a' if args.append else 'w', encoding='utf-8') as fout:
        for topic in topics:
            # remaining quota: a top-up run only chases what the first run missed
            want = max(0, per_topic - done_counts.get(topic, 0))
            if want == 0:
                report.append(f'{topic}: already complete ({done_counts.get(topic, 0)}/{per_topic})')
                continue
            seeds = TOPIC_CATEGORIES[topic]
            # 1. candidate titles: seeds plus a random slice of their subcategories
            cats = list(seeds)
            for cat in seeds:
                cats.extend(subcategories(cat, rng, args.delay, args.subcat_sample))
            rng.shuffle(cats)
            want_candidates = int(want * args.candidate_mul)
            local, candidates = set(), []
            for cat in cats:
                if len(candidates) >= want_candidates:
                    break
                for title in enumerate_members(cat, rng, args.delay, args.enum_pages):
                    if title in seen_titles or title in local or ':' in title:
                        continue
                    local.add(title)
                    candidates.append((title, cat))
            rng.shuffle(candidates)
            print(f'[{topic}] categories={len(cats)} candidate titles={len(candidates)} want={want}',
                  file=sys.stderr)

            # 2. size pre-filter, then the wikitext, then keep the full articles
            got, size_calls, content_calls = 0, 0, 0
            for i in range(0, len(candidates), 50):
                if got >= want:
                    break
                batch = candidates[i:i + 50]
                cat_of = dict(batch)
                titles = [t for t, _c in batch]
                if args.min_bytes > 0:
                    size_calls += 1
                    sizes = page_sizes(titles, args.delay)
                    titles = [t for t in titles if sizes.get(t, 0) >= args.min_bytes]
                    if not titles:
                        continue
                content_calls += 1
                for title, pageid, body in fetch_pages(titles, args.delay):
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)
                    text = acceptable_article(title, body, args.min_words)
                    if not text or got >= want:
                        continue
                    got += 1
                    fout.write(json.dumps({
                        'topic': topic, 'source': 'ar.wikipedia.org', 'licence': 'CC BY-SA 4.0',
                        'title': title, 'pageid': pageid, 'category': cat_of.get(title, ''),
                        'url': 'https://ar.wikipedia.org/wiki/' + urllib.parse.quote(title.replace(' ', '_')),
                        'text': text}, ensure_ascii=False) + '\n')
                if content_calls % 10 == 0:
                    print(f'[{topic}] {got}/{want} articles after {content_calls} content requests',
                          file=sys.stderr)
            # cumulative per topic: the pool already held done_counts[topic] articles
            got_by_topic[topic] = done_counts.get(topic, 0) + got
            report.append(f'{topic}: kept {got_by_topic[topic]}/{per_topic} articles '
                          f'(new={got}, candidates={len(candidates)}, '
                          f'size requests={size_calls}, content requests={content_calls})')

    # the whole pool counts, not only the topics this run was asked to refill
    grand = sum(got_by_topic.values())
    report.insert(0, f'total_articles={grand} target={args.target} min_words={args.min_words} '
                     f'min_bytes={args.min_bytes} out={args.out}')
    if grand < args.target:
        report.append(f'WARNING short by {args.target - grand}; raise --per-topic or --subcat-sample')
    else:
        report.append('target reached')
    io.open(args.report, 'w', encoding='utf-8').write('\n'.join(report) + '\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
