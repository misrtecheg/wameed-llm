# -*- coding: utf-8 -*-
"""Check corpus paragraphs against the live Wikipedia article, not the local pool.

يتحقق من فقرات المتن مقابل المقال الحي على ويكيبيديا لا مقابل النسخة المحلية.
Run from the repository root with 0-based line numbers: python dataset\\live_check_samples.py 6691 1895 8311
شغّله من جذر المستودع مع أرقام أسطر تبدأ من صفر.
A distinctive middle sentence of each paragraph is looked for in the current wikitext
after the same cleaning the fetcher applied, so the proof does not depend on my own files.
"""
import io
import json
import re
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, 'dataset')
from fetch_wikipedia_ar import clean_wikitext, UA  # the same cleaner and agent string used at fetch time
CORPUS = 'dataset/pretrain_real_arabic.jsonl'
PROV = 'out/real_corpus_provenance.jsonl'

want = [int(a) for a in sys.argv[1:]] or [6691, 1895, 8311]
rows = [json.loads(l) for l in io.open(CORPUS, encoding='utf-8')]
prov = [json.loads(l) for l in io.open(PROV, encoding='utf-8')]


def squash(s):
    return re.sub(r'\s+', '', s)


lines = []
for n in want:
    d = prov[n]
    para = rows[n]['text']
    title = d['title']
    url = ('https://ar.wikipedia.org/w/index.php?title='
           + urllib.parse.quote(title, safe='') + '&action=raw')
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    raw = urllib.request.urlopen(req, timeout=60).read().decode('utf-8', 'replace')
    live = squash(clean_wikitext(raw))
    # take the longest sentence in the middle of the paragraph: a lead sentence can be
    # paraphrased away by a later edit, a mid-paragraph one is usually untouched.
    sents = [s for s in re.split(r'(?<=[.!؟])\s+', para) if len(s) > 40]
    probe = max(sents, key=len) if sents else para
    probe_s = squash(probe)
    # a long paragraph may span a section the cleaner dropped, so also test halves
    half = squash(probe[:len(probe) // 2])
    lines.append(f'line {n + 1} | {title}')
    lines.append(f'  live fetch: {len(raw)} chars of wikitext, {len(live)} after cleaning')
    lines.append(f'  probe sentence: {probe[:90]}...')
    lines.append(f'  found verbatim in the live article: {probe_s in live} '
                 f'(first half: {half in live})')
    lines.append('')
text = '\n'.join(lines)
io.open('out/_live_check.txt', 'w', encoding='utf-8').write(text)
print(text)
