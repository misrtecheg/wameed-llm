# -*- coding: utf-8 -*-
"""Prove that dataset/pretrain_real_arabic.jsonl is real text, not generated.

يثبت أن ملف التدريب الجديد نص عربي حقيقي لا مولّد ولا قالب.
Run from the repository root: python dataset\\verify_real_corpus.py
Optional arguments: <corpus.jsonl> <provenance.jsonl> <report.txt> [extra pool files...] /
الوسائط الاختيارية: ملف المتن ثم المصدر ثم تقرير ثم ملفات إضافية للمخازن.
Checks:
  * every line is exactly {"text": ...}
  * overlap with the synthetic file pretrain_t2t_mini.jsonl (sentences and paragraphs)
  * template leftovers: the synthetic builder's own templates must not appear
  * the test-prompt phrases, counted in both corpora
  * token lengths against the training window
  * character mix (Arabic share) and repeat rate
  * source round-trip: the paragraph must appear inside the article it is credited to
"""
import hashlib
import io
import json
import os
import random
import re
import sys

sys.path.insert(0, '.')
TARGET = 'dataset/pretrain_real_arabic.jsonl'
SYNTH = 'dataset/pretrain_t2t_mini.jsonl'
SENTS = 'dataset/wameed_tokenizer.txt'
PROV = 'out/real_corpus_provenance.jsonl'
OUT = 'out/_verify_real_corpus.txt'
# the same checks run on a trial file: _verify_real_corpus.py <jsonl> <provenance> <report>
if len(sys.argv) > 1:
    TARGET = sys.argv[1]
if len(sys.argv) > 2:
    PROV = sys.argv[2]
if len(sys.argv) > 3:
    OUT = sys.argv[3]
ARABIC = re.compile(r'[\u0600-\u06FF]')
LATIN = re.compile(r'[A-Za-z]')

# the templates of dataset/build_arabic_corpus.py, matched on their fixed words only
TEMPLATES = ['يذكر أن', 'هناك صلة بين', 'ما المقصود ب', 'عرّف', 'يعني أن',
             'من أهم ما يميز', 'يُعد من', 'نموذج عربي صغير يتعلم من الصفر']

log = io.open(OUT, 'w', encoding='utf-8')


def normalise_doc(text):
    """Byte-for-byte the builder's normalisation, so the round-trip is a fair test.
    تطبيع الباني حرفيًا حتى يكون اختبار الرجوع عادلًا.
    """
    text = text.replace('\u200f', '').replace('\u200e', '').replace('\u00a0', ' ')
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'\s+([,؛:.!؟])', r'\1', text)
    return text.strip()


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.؟!])\s+', text) if s.strip()]


rows = [json.loads(l) for l in io.open(TARGET, encoding='utf-8')]
log.write(f'paragraphs={len(rows)}\n')
bad_keys = [i for i, r in enumerate(rows) if set(r) != {'text'}]
log.write(f'lines whose keys are not exactly {{text}}: {len(bad_keys)}\n')

total_chars = sum(len(r['text']) for r in rows)
total_words = sum(len(r['text'].split()) for r in rows)
log.write(f'total_chars={total_chars} total_words={total_words} '
          f'avg_words={total_words / len(rows):.1f} avg_chars={total_chars / len(rows):.1f}\n')

# --- overlap with the synthetic corpus --------------------------------------
synth = [json.loads(l) for l in io.open(SYNTH, encoding='utf-8')]
synth_par = {hashlib.md5(r['text'].strip().encode('utf-8')).hexdigest() for r in synth}
synth_sent = {hashlib.md5(s.encode('utf-8')).hexdigest() for t in (r['text'] for r in synth) for s in sentences(t)}
seed_sent = {hashlib.md5(l.strip().encode('utf-8')).hexdigest()
             for l in io.open(SENTS, encoding='utf-8') if l.strip()}

para_hits = sent_hits = seed_hits = 0
for r in rows:
    t = r['text'].strip()
    if hashlib.md5(t.encode('utf-8')).hexdigest() in synth_par:
        para_hits += 1
    for s in sentences(t):
        h = hashlib.md5(s.encode('utf-8')).hexdigest()
        if h in synth_sent:
            sent_hits += 1
        if h in seed_sent:
            seed_hits += 1
log.write(f'\noverlap with the synthetic file: paragraphs={para_hits} sentences={sent_hits} '
          f'of {sum(len(sentences(r["text"])) for r in rows)} sentences total\n')
log.write(f'sentences also present in the seed sentence file: {seed_hits}\n')

# --- template leftovers ------------------------------------------------------
# Counted here, judged after the round-trip below: a phrase that also exists in the
# synthetic templates is only harmless when the paragraph really sits in its article.
# تُحسب هنا ويحكم عليها بعد التحقق من المقالات الأصلية.
tpl_hits = {t: [i for i, r in enumerate(rows) if t in r['text']] for t in TEMPLATES}

# --- probes: is there a sentence the model could simply memorise? --------------
# Phrases taken from the three test prompts. One that appears 0 times in the real
# corpus but literally in the synthetic file shows that the old correct answer was
# memorisation, while a new correct answer has to come from generalisation.
# عبارة غائبة عن المتن الحقيقي وحاضرة حرفيًا في المتن الصناعي: دليل على الحفظ.
PROBES = ['القاهرة هي عاصمة', 'عاصمة مصر', 'الذكاء الاصطناعي', 'وميض']
log.write('\nhow often the test-prompt phrases occur (real corpus vs synthetic file):\n')
for t in PROBES:
    real_n = sum(1 for r in rows if t in r['text'])
    synth_n = sum(1 for r in synth if t in r['text'])
    log.write(f'  {t!r}: {real_n} of {len(rows)} real paragraphs, '
              f'{synth_n} of {len(synth)} synthetic lines\n')

# --- character mix and repetition --------------------------------------------
ratios, dup_lines = [], 0
seen = set()
for r in rows:
    t = r['text']
    a, l = len(ARABIC.findall(t)), len(LATIN.findall(t))
    ratios.append(a / (a + l) if a + l else 0)
    h = hashlib.md5(t.encode('utf-8')).hexdigest()
    if h in seen:
        dup_lines += 1
    seen.add(h)
low = [i for i, x in enumerate(ratios) if x < 0.9]
log.write(f'arabic share: mean={sum(ratios) / len(ratios):.4f} '
          f'below 0.90: {len(low)}  duplicate paragraph lines: {dup_lines}\n')
DIGIT_RUN = re.compile(r'\d{5,}')
log.write(f'paragraphs with a digit run of 5+ (phone/price junk): '
          f'{sum(1 for r in rows if DIGIT_RUN.search(r["text"]))}\n')
idx = random.Random(7).sample(range(len(rows)), 3)

# --- token length against the training window ---------------------------------
try:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained('model')
    lens = [len(tk(r['text'], add_special_tokens=False).input_ids) for r in rows]
    lens.sort()
    over = sum(1 for x in lens if x > 338)
    log.write(f'\ntokens: mean={sum(lens) / len(lens):.1f} p50={lens[len(lens) // 2]} '
              f'p95={lens[int(len(lens) * 0.95)]} max={lens[-1]}\n')
    log.write(f'paragraphs longer than the 338-token window (would be truncated): {over} '
              f'({100 * over / len(rows):.2f}%)\n')
    log.write(f'vocab={len(tk)} eos_id={tk.eos_token_id} ({tk.eos_token}) '
              f'bos_id={tk.bos_token_id}\n')
except Exception as e:                                    # noqa: BLE001 - reporting only
    log.write(f'\ntokenizer check skipped: {type(e).__name__}: {e}\n')

# --- 3 samples with provenance -------------------------------------------------
prov_path = PROV
prov = [json.loads(l) for l in io.open(prov_path, encoding='utf-8')]
log.write(f'\nprovenance rows={len(prov)}\n')

# --- source round-trip: the paragraph must really sit inside its source article ---
# Every paragraph is looked up verbatim (whitespace collapsed) in the document named by
# its provenance row, so "real text" is not an assumption but a checked fact.
# كل فقرة تُبحث حرفيًا داخل مقالها الأصلي، فليست دعوى بلا دليل.
Pools = ('out/real_slice_arabic.jsonl', 'out/wiki_ar_articles.jsonl') + tuple(sys.argv[4:])
checked = sorted(set(range(len(rows))) | {i for ids in tpl_hits.values() for i in ids})
need = {prov[i].get('url') or prov[i].get('ref') for i in checked if i < len(prov)}
carry = {}
for path in Pools:
    if not os.path.exists(path):
        log.write(f'MISSING pool for the round-trip check: {path}\n')
        continue
    with io.open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            key = d.get('url') or f"{d.get('source', d.get('licence', 'slice'))}#" + \
                hashlib.md5(d.get('text', '')[:300].encode('utf-8')).hexdigest()[:12]
            if key in need:
                carry[key] = re.sub(r'\s+', ' ', normalise_doc(d.get('text', '')))
rt = {}
for i in checked:
    key = prov[i].get('url') or prov[i].get('ref') if i < len(prov) else None
    doc = carry.get(key)
    if doc is None:
        rt[i] = 'no-doc'
    elif re.sub(r'\s+', ' ', rows[i]['text']) in doc:
        rt[i] = 'ok'
    else:
        rt[i] = 'miss'
hits = sum(1 for v in rt.values() if v == 'ok')
misses = sum(1 for v in rt.values() if v == 'miss')
missing_doc = sum(1 for v in rt.values() if v == 'no-doc')
log.write(f'\nsource round-trip over all {len(checked)} paragraphs: found verbatim inside the '
          f'article credited for them={hits} not found={misses} article not readable={missing_doc}\n')
for t, ids in tpl_hits.items():
    if not ids:
        continue
    ok = sum(1 for i in ids if rt.get(i) == 'ok')
    log.write(f'template phrase {t!r}: {len(ids)} paragraphs carry it, '
              f'{ok} of them are verbatim inside their real source article\n')

log.write('\n--- 3 random paragraphs with their source article ---\n')
for i in idx:
    p = prov[i] if i < len(prov) else {}
    log.write(f'\n[line {i + 1}] topic={p.get("topic")} pool={p.get("kind")} '
              f'title={p.get("title")} licence={p.get("licence")}\nurl={p.get("url") or p.get("ref")}\n')
    log.write(rows[i]['text'] + '\n')
log.close()
print('written', OUT)
for line in io.open(OUT, encoding='utf-8'):
    print(line.rstrip())
