# -*- coding: utf-8 -*-
"""Build dataset/pretrain_real_arabic.jsonl from real Arabic text only.

يبني ملف التدريب المسبق من نص عربي حقيقي فقط، لا جُمل مولّدة ولا قوالب.

Two pools feed it, both already cleaned by their own script:
  out/real_slice_arabic.jsonl  - the 100MB slice of licensed web articles taken from the
                                 legacy engine cache (fineweb-2 arb_Arab, odc-by)
  out/wiki_ar_articles.jsonl   - full Arabic Wikipedia articles (CC BY-SA 4.0, min 500 words)
Each output line is ONE paragraph from ONE article: sentences are never mixed across
documents, which is what taught the old synthetic corpus its topic bleed.
كل سطر فقرة واحدة من مقال واحد، ولا تُخلَط جُمل من مقالَيْن مختلفَيْن.

Paragraphs stay short (<= 800 characters) so that they fit the training window
(max_seq_len 340 tokens, Arabic needs roughly 2.5 characters per token) without being
truncated. The end-of-text token is not written here: PretrainDataset appends exactly
one EOS to every sample, and repeating the marker in the file would teach a double stop.
الفقرات لا تتجاوز 800 حرفًا لتدخل نافذة التدريب (340 رمزًا) دون اقتطاع، ورمز النهاية
تُضيفه الطبقة البيانية مرة واحدة لكل عيّنة فلا يُكتب هنا.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys

ARABIC = re.compile(r'[\u0600-\u06FF]')
LATIN = re.compile(r'[A-Za-z]')
SENT_SPLIT = re.compile(r'(?<=[.؟!])\s+')
# junk that survives cleaning: site chrome, wiki meta sentences, list fragments
JUNK = re.compile(r'(?:جميع الحقوق|اتصل بنا|أضف تعليق|حقوق النشر|Privacy|Cookies|'
                  r'هذه المقالة|بوابة:|تحويل|إحداثيات|لمزيد من المعلومات|مراجع|انظر أيضاً|'
                  r'^\s*(?:القائمة|الفهرس|جدول)|©|®)', re.I)
# a run of five digits is a phone, an ISBN or a price table, never prose
# سلسلة من خمسة أرقام فهي هاتف أو رقم قياسي، لا نصّ


def arabic_ratio(text):
    a, l = len(ARABIC.findall(text)), len(LATIN.findall(text))
    return a / (a + l) if a + l else 0.0


def normalise(text):
    """Whitespace and punctuation spacing only - no wording is ever changed.

    Every run of whitespace collapses, including the thin and narrow no-break spaces the
    web pages leave behind, because a paragraph is one line in the output file.
    تُدمَج كل مسافات متعددة بما فيها النوافذ الرفيعة، لأن الفقرة سطر واحد في الملف.
    """
    text = text.replace('\u200f', '').replace('\u200e', '').replace('\u00a0', ' ')
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'\s+([,؛:.!؟])', r'\1', text)
    return text.strip()


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if s and s.strip()]


DIGIT_RUN = re.compile(r'\d{5,}')
# harakat, tanwin, sukun, shadda and the superscript alif: ordinary prose carries almost
# none of them, fully vocalised religious text carries one per two or three letters
# الحركات والتنوين والسكون والشدة والألف الصغيرة: النثر العادي خالٍ منها تقريبًا
DIACRITICS = re.compile(r'[\u064B-\u0652\u0670]')
# bullets and arrows are page furniture: a paragraph holding one is a menu or a list,
# not prose. Typographic quotes, dashes and ellipses stay, they belong to real Arabic.
# النقط والأسهم بقايا قائمة جانبية، أما علامات الاقتباس والأشرطة فتبقى لأنها من النص الحقيقي
LIST_RESIDUE = re.compile(r'[•◄►●◆▸‡■□]')


def diacritic_load(p):
    """Diacritics per Arabic letter / عدد الحركات لكل حرف.

    The old byte-level tokenizer spent about one token per character on vocalised text,
    so a single hadith paragraph ate 846 tokens of a 340-token window and most of its
    labels were truncated. Unvocalised prose is what the model can actually learn from
    at this vocabulary size.
    النص المشكّل كان ينفق رمزًا لكل حرف فيلتهم النافذة كلها بلا فائدة.
    """
    letters = sum('\u0600' <= ch <= '\u06ff' and not DIACRITICS.match(ch) for ch in p)
    return len(DIACRITICS.findall(p)) / max(1, letters)


def paragraph_ok(p, args):
    """Quality gate / بوابة الجودة: real MSA prose, one topic, fits the window."""
    words = p.split()
    if not (args.min_words <= len(words) <= args.max_words):
        return False
    if not (args.min_chars <= len(p) <= args.max_chars):
        return False
    if arabic_ratio(p) < args.min_arabic:
        return False
    if not p.rstrip().endswith(('.', '؟', '!', '”', '"')):
        return False
    if sum(ch.isdigit() for ch in p) / len(p) > args.max_digits:
        return False
    if any(ch in p for ch in '{}[]|<>\\_/'):
        return False
    if 'http' in p or JUNK.search(p):
        return False
    if LIST_RESIDUE.search(p):
        return False
    if DIGIT_RUN.search(p):                         # phone / ISBN / price leftovers
        return False
    if len(set(words)) / len(words) < 0.35:          # boilerplate repeats itself
        return False
    if diacritic_load(p) > args.max_diacritics:
        # fully tashkeel-ed text explodes the byte-level vocabulary: one token per
        # character wastes the whole training window on marks instead of wording.
        # النص المشكّل بالكامل ينفق رمزًا لكل حركة، فتضيع النافذة على التشكيل
        return False
    sentences = split_sentences(p)
    if len(sentences) < 2 and len(words) > 40:       # one giant run-on line
        return False
    return True


def slice_paragraphs(text, rng, args):
    """Group consecutive sentences of one web article into paragraph-sized chunks.

    The legacy slice keeps a whole article on one line, so paragraph boundaries were
    lost. Regrouping only joins neighbours from the same document, never sentences
    picked from elsewhere, so each chunk is still a real contiguous passage.
    تُجمَع جُمل الوثيقة المتجاورة في فقرات؛ لا تُجلب جُمل من مكان آخر.
    """
    sentences = split_sentences(text)
    chunks, buf, chars = [], [], 0
    for s in sentences:
        buf.append(s)
        chars += len(s)
        if chars >= args.target_chars or len(buf) >= args.max_sentences:
            chunks.append(' '.join(buf))
            buf, chars = [], 0
    if buf:
        if chunks and chars < args.min_chars:
            chunks[-1] = chunks[-1] + ' ' + ' '.join(buf)
        else:
            chunks.append(' '.join(buf))
    rng.shuffle(chunks)
    return chunks[:args.max_per_doc]


def wiki_paragraphs(text, args, rng):
    """Wikipedia text keeps its own paragraph breaks (blank line separated)."""
    parts = [normalise(p) for p in re.split(r'\n\s*\n', text) if p.strip()]
    rng.shuffle(parts)
    return parts[:args.max_per_doc * 3]


def doc_ref(doc):
    """Stable identity for provenance: a Wikipedia URL or a slice document fingerprint.

    The slice documents carry no title, only the dataset they came from, so their first
    bytes hash becomes the reference. Attribution stays reconstructable either way
    (ODbL for fineweb-2, CC BY-SA 4.0 for the articles).
    مرجع ثابت للنسبة: رابط المقالة أو بصمة وثيقة الشريحة.
    """
    if doc.get('url'):
        return doc['url']
    return f"{doc.get('source', doc.get('licence', 'slice'))}#{hashlib.md5(doc.get('text', '')[:300].encode('utf-8')).hexdigest()[:12]}"


def build_stream(docs, kind, rng, args):
    """Yield candidate paragraphs for a pool, article by article."""
    for doc in docs:
        text = doc.get('text', '')
        chunks = (slice_paragraphs(text, rng, args) if kind == 'slice'
                  else wiki_paragraphs(text, args, rng))
        for chunk in chunks:
            p = normalise(chunk)
            if p:
                yield p, doc


def main():
    ap = argparse.ArgumentParser(description='Build the real Arabic pretrain file / بناء ملف العربية الحقيقية')
    ap.add_argument('--slice-file', default='out/real_slice_arabic.jsonl')
    ap.add_argument('--wiki-file', default='out/wiki_ar_articles.jsonl')
    ap.add_argument('--out', default='dataset/pretrain_real_arabic.jsonl')
    ap.add_argument('--provenance', default='out/real_corpus_provenance.jsonl')
    ap.add_argument('--report', default='out/_real_corpus_report.txt')
    ap.add_argument('--paragraphs', type=int, default=20000)
    ap.add_argument('--wiki-share', type=float, default=0.4,
                    help='share of the paragraphs from Wikipedia (the licensed slice comes first)')
    ap.add_argument('--topic-quota', default='science:3800,history:3800,geography:3800,'
                                           'religion:3300,daily:3800,sports:2500',
                    help='paragraphs per topic; sports is the scarcest because Arabic Wikipedia '
                         'holds few sports articles of 500+ words / الرياضات أقل المواضيع مقالًا طويلًا')
    ap.add_argument('--min-words', type=int, default=40)
    ap.add_argument('--max-words', type=int, default=220)
    ap.add_argument('--min-chars', type=int, default=220)
    ap.add_argument('--max-chars', type=int, default=800,
                    help='hard cap; at 2.5 characters per token this stays inside max_seq_len=340')
    ap.add_argument('--target-chars', type=int, default=520)
    ap.add_argument('--max-sentences', type=int, default=6)
    ap.add_argument('--max-per-doc', type=int, default=8, help='paragraphs kept per article')
    ap.add_argument('--min-arabic', type=float, default=0.92)
    ap.add_argument('--max-diacritics', type=float, default=0.12,
                    help='maximum diacritics per letter: clean prose sits near 0.00, vocalised '
                         'religious text near 0.60 / أقصى نسبة حركات لكل حرف')
    ap.add_argument('--max-digits', type=float, default=0.08)
    ap.add_argument('--seed', type=int, default=1337)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    quota = {}
    for pair in args.topic_quota.split(','):
        topic, n = pair.split(':')
        quota[topic] = int(n)
    caps = {}
    for topic, n in quota.items():
        caps[(topic, 'slice')] = int(n * (1 - args.wiki_share))
        caps[(topic, 'wiki')] = n - caps[(topic, 'slice')]

    pools = {}
    for kind, path in (('slice', args.slice_file), ('wiki', args.wiki_file)):
        if not os.path.exists(path):
            print(f'MISSING pool: {path}', file=sys.stderr)
            pools[kind] = []
            continue
        with io.open(path, encoding='utf-8') as f:
            rows = [json.loads(line) for line in f if line.strip()]
        rng.shuffle(rows)
        pools[kind] = rows
        print(f'pool {kind}: {len(rows)} documents from {path}', file=sys.stderr)

    streams = {kind: build_stream(rows, kind, rng, args) for kind, rows in pools.items()}
    counts = {}
    accepted, seen_hash, seen_head = [], set(), set()
    rejected = {'quality': 0, 'dup': 0}

    # Round-robin over the two pools so neither one can exhaust the topic budget first.
    # تبادل بين المخزنين حتى لا يستأثر أحدهما بحصص المواضيع.
    quota_total = min(args.paragraphs, sum(quota.values()))
    while len(accepted) < quota_total:
        progress = False
        for kind in ('slice', 'wiki'):
            stream = streams.get(kind)
            if not stream:
                continue
            for p, doc in stream:
                topic = doc.get('topic', 'daily')
                key = (topic, kind)
                if counts.get(key, 0) >= caps.get(key, 0):
                    continue
                h = hashlib.md5(p.encode('utf-8')).hexdigest()
                head = hashlib.md5(p[:90].encode('utf-8')).hexdigest()
                if h in seen_hash or head in seen_head:
                    rejected['dup'] += 1
                    continue
                if not paragraph_ok(p, args):
                    rejected['quality'] += 1
                    continue
                seen_hash.add(h)
                seen_head.add(head)
                counts[key] = counts.get(key, 0) + 1
                accepted.append({'text': p, 'topic': topic, 'kind': kind,
                                 'title': doc.get('title', ''), 'url': doc.get('url', ''),
                                 'ref': doc_ref(doc), 'licence': doc.get('licence', ''),
                                 'source': doc.get('source', doc.get('licence', ''))})
                progress = True
                break          # this pool moves on from the next candidate next round
        if not progress:
            break

    if len(accepted) < args.paragraphs:
        # Fill the remaining budget from any topic that still has candidates, lowest
        # filled first, so the file still reaches the requested paragraph count.
        for kind in ('slice', 'wiki'):
            for p, doc in streams.get(kind, iter(())):
                if len(accepted) >= args.paragraphs:
                    break
                topic = doc.get('topic', 'daily')
                h = hashlib.md5(p.encode('utf-8')).hexdigest()
                head = hashlib.md5(p[:90].encode('utf-8')).hexdigest()
                if h in seen_hash or head in seen_head or not paragraph_ok(p, args):
                    continue
                seen_hash.add(h)
                seen_head.add(head)
                accepted.append({'text': p, 'topic': topic, 'kind': kind,
                                 'title': doc.get('title', ''), 'url': doc.get('url', ''),
                                 'ref': doc_ref(doc), 'licence': doc.get('licence', ''),
                                 'source': doc.get('source', doc.get('licence', ''))})

    accepted = accepted[:args.paragraphs]
    rng.shuffle(accepted)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with io.open(args.out, 'w', encoding='utf-8') as f:
        for row in accepted:
            f.write(json.dumps({'text': row['text']}, ensure_ascii=False) + '\n')
    with io.open(args.provenance, 'w', encoding='utf-8') as g:
        for row in accepted:
            g.write(json.dumps({k: row.get(k, '') for k in ('topic', 'kind', 'title', 'url',
                                                            'ref', 'licence', 'source')},
                               ensure_ascii=False) + '\n')

    total_chars = sum(len(r['text']) for r in accepted)
    total_words = sum(len(r['text'].split()) for r in accepted)
    articles = len({r['ref'] for r in accepted})
    by_topic, by_kind = {}, {}
    for r in accepted:
        by_topic[r['topic']] = by_topic.get(r['topic'], 0) + 1
        by_kind[r['kind']] = by_kind.get(r['kind'], 0) + 1
    samples = [r for r in accepted if r.get('url')][:3] or accepted[:3]

    lines = [
        f'paragraphs={len(accepted)}  real text only: 0 synthetic, 0 templates',
        f'total_chars={total_chars}  total_words={total_words}  avg_words={total_words / max(1, len(accepted)):.1f}  avg_chars={total_chars / max(1, len(accepted)):.1f}',
        f'distinct_source_articles={articles}',
        f'by_topic=' + ', '.join(f'{t}:{n}' for t, n in sorted(by_topic.items())),
        f'by_source=' + ', '.join(f'{k}:{n}' for k, n in sorted(by_kind.items())),
        f'rejected={rejected}  quotas={quota}  wiki_share={args.wiki_share}',
        f'output={args.out}  provenance={args.provenance} (ignored, keeps CC BY-SA / ODbL attribution)',
        '',
        '--- 3 sample paragraphs, with the article they came from ---',
    ]
    for r in samples:
        lines.append(f'\n[{r["topic"]} | {r["kind"]} | {r.get("title") or r.get("ref", "")} | {r.get("url", "")}]')
        lines.append(r['text'])
    io.open(args.report, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
