# -*- coding: utf-8 -*-
"""Download public-domain English novels for the English pronoun examples.

Wikipedia prose is written in the third person and almost never quotes anybody, so it can
supply he / she / they / it but cannot supply a single honest example for I, we or you.
Real dialogue has to come from real dialogue, and published public-domain fiction is the
cleanest licensed source: the speaker is named by the attribution verb («"I must go," said
Holmes.»), which is exactly what a pronoun example needs.
النصوص الموسوعية لا تحاور أحداً، فهي تغني he/she/they/it لكنها لا تعطي مثلاً واحداً صادقاً
لـ I/we/you، لذلك تُؤخذ الجمل الحوارية من روايات منشورة في الملك العام حيث المتحدث مذكور صراحة.

Licence: every title is in the public domain (Project Gutenberg ebook numbers below).
"""
import argparse
import io
import json
import os
import re
import sys
import time
import urllib.request

UA = ('WameedLLM/1.0 (https://github.com/misrtecheg/wameed-llm; '
      'model training research) python-urllib')
URL = 'https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt'

# id: (title, author) — the pairing is only metadata, the text itself is verified after fetch
BOOKS = {
    '1342': ('Pride and Prejudice', 'Jane Austen'),
    '1661': ('The Adventures of Sherlock Holmes', 'Arthur Conan Doyle'),
    '11': ("Alice's Adventures in Wonderland", 'Lewis Carroll'),
    '84': ('Frankenstein; or, The Modern Prometheus', 'Mary Wollstonecraft Shelley'),
    '345': ('Dracula', 'Bram Stoker'),
    '1400': ('Great Expectations', 'Charles Dickens'),
    '98': ('A Tale of Two Cities', 'Charles Dickens'),
    '14838': ('The Tale of Peter Rabbit', 'Beatrix Potter'),
    '1952': ('The Yellow Wallpaper', 'Charlotte Perkins Gilman'),
    '2703': ('The Argonauts of North Liberty', 'Bret Harte'),
}
START = re.compile(r'^\*\*\*\s*START OF THE PROJECT GUTENBERG.*$', re.M | re.I)
END = re.compile(r'^\*\*\*\s*END OF THE PROJECT GUTENBERG.*$', re.M | re.I)


def clean(raw):
    """Drop the licence banner, join hard-wrapped lines, keep paragraphs."""
    m = START.search(raw)
    if m:
        raw = raw[m.end():]
    m = END.search(raw)
    if m:
        raw = raw[:m.start()]
    paras, buf = [], []
    for line in raw.split('\n'):
        line = line.rstrip()
        line = re.sub(r'[ \t]+', ' ', line)
        if not line.strip():
            if buf:
                paras.append(' '.join(buf))
                buf = []
            continue
        if re.match(r'^(Chapter|CHAPTER|Book|BOOK)\b', line.strip()) and len(line) < 60:
            continue
        buf.append(line.strip())
    if buf:
        paras.append(' '.join(buf))
    return '\n'.join(p for p in paras if len(p) > 40)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out',
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         '..', 'out', 'gut_en_books.jsonl'))
    ap.add_argument('--ids', default=','.join(BOOKS), help='subset of ebook ids to fetch')
    args = ap.parse_args()

    rows = []
    for eid in [i.strip() for i in args.ids.split(',') if i.strip()]:
        title, author = BOOKS.get(eid, (f'gutenberg-{eid}', 'unknown'))
        url = URL.format(id=eid)
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read().decode('utf-8', 'ignore')
        except Exception as e:                                    # noqa: BLE001
            print(f'{title}: FAILED {type(e).__name__}: {e}')
            continue
        text = clean(raw)
        if len(text) < 50000:
            print(f'{title}: too short after cleaning ({len(text)} chars), skipped')
            continue
        rows.append({'title': title, 'author': author, 'ebook': eid, 'url': url,
                     'licence': 'Public domain in the USA (Project Gutenberg); check local laws elsewhere', 'text': text})
        print(f'{title}: {len(text)} chars, {text.count(chr(8220))} open quotes')
        time.sleep(1.0)

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with io.open(out_path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'wrote {len(rows)} books -> {out_path}')


if __name__ == '__main__':
    sys.exit(main())
