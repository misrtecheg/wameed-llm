# -*- coding: utf-8 -*-
"""Download real English Wikipedia articles for the English pronoun examples.

ينزّل مقالات إنجليزية حقيقية من ويكيبيديا الإنجليزية لتوليد أمثلة الضمائر الإنجليزية.

The Arabic-side switch to real text also applies here: the English pronoun examples are
mined from published Wikipedia prose, never written by hand or produced by a model.
Categories are chosen so that each English pronoun has a natural host: biographies for
he / she, groups and teams for they, systems and places for it, and quoted speech inside
those same articles for I / we / you.
اختيرت التصنيفات ليكون لكل ضمير إنجليزي موطن طبيعي: تراجم لهي/هو، وجماعات لـthey،
وأنظمة وأماكن لـit، واقتباسات منسوبة داخل المقالات نفسها لـI/we/you.

Licence: every article is CC BY-SA 4.0 and its URL is stored per document.
"""
import argparse
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

API = 'https://en.wikipedia.org/w/api.php'
UA = ('WameedLLM/1.0 (https://github.com/misrtecheg/wameed-llm; '
      'model training research) python-urllib')

# each group is mined for different pronouns, see dataset/build_sft_corpus.py
CATEGORY_GROUPS = {
    'person': ('Living people', 'American novelists', 'British scientists',
               'English footballers', 'American film actors', 'Nobel laureates in Physics',
               'American singers', 'British writers'),
    'group': ('English-language musical groups', 'Football clubs in England',
              'American hip hop groups', 'Software companies', 'Universities in the '
              'United Kingdom', 'Companies of the United States'),
    'thing': ('Operating systems', 'Free software', 'Lakes of Africa', 'Novels by genre',
              'Bridges in Turkey', 'Museums in London', 'Aircraft manufactures'),
    # 'she' needs women biographies: the mixed categories above return mostly male subjects.
    # التصنيفات المختلطة أعلاه ترجع بأعلام ذكور في الغالب، لذا أُضيفت تراجم النساء لـ she
    'woman': ('Women scientists', 'English women novelists', 'American women singers',
              'British actresses', 'Women philosophers', 'American women writers',
              'English women poets', 'Women labour activists'),
}
MIN_CHARS = 1500


def api_get(params):
    params = dict(params, action='query', format='json')
    url = API + '?' + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))


def category_titles(cat, count):
    """List page titles of one category, cmcontinue paging, capped at count."""
    titles, cont = [], None
    while len(titles) < count:
        params = {'generator': 'categorymembers', 'gcmtitle': 'Category:' + cat,
                  'gcmtype': 'page', 'gcmlimit': '20', 'prop': 'extracts',
                  'explaintext': '1', 'exlimit': '20', 'redirects': '1'}
        if cont:
            params.update(cont)
        try:
            data = api_get(params)
        except Exception as e:                                    # noqa: BLE001
            print(f'  {cat}: request failed {type(e).__name__}: {e}')
            break
        pages = data.get('query', {}).get('pages', {})
        for p in sorted(pages.values(), key=lambda x: x.get('index', 99)):
            title, text = p.get('title'), p.get('extract') or ''
            if not title or len(text) < MIN_CHARS:
                continue
            titles.append((title, text))
            if len(titles) >= count:
                break
        if 'continue' not in data:
            break
        cont = data['continue']
        time.sleep(0.5)
    return titles[:count]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--per-category', type=int, default=14,
                    help='articles fetched per category (12 categories by default)')
    ap.add_argument('--groups', default=','.join(CATEGORY_GROUPS),
                    help='comma separated subset of ' + ','.join(CATEGORY_GROUPS))
    ap.add_argument('--out',
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         '..', 'out', 'wiki_en_articles.jsonl'),
                    help='output jsonl pool (default ../out/wiki_en_articles.jsonl)')
    args = ap.parse_args()

    wanted = [g.strip() for g in args.groups.split(',') if g.strip() in CATEGORY_GROUPS]
    seen, rows = set(), []
    for group, cats in ((g, CATEGORY_GROUPS[g]) for g in wanted):
        for cat in cats:
            got = 0
            for title, text in category_titles(cat, args.per_category * 2):
                if title in seen:
                    continue
                seen.add(title)
                rows.append({'title': title, 'group': group, 'category': cat,
                             'url': 'https://en.wikipedia.org/wiki/' +
                                    urllib.parse.quote(title.replace(' ', '_')),
                             'licence': 'CC BY-SA 4.0 (en.wikipedia.org)',
                             'text': re.sub(r'\n{2,}', '\n', text).strip()})
                got += 1
                if got >= args.per_category:
                    break
            print(f'{group}/{cat}: {got} articles (total {len(rows)})')
            time.sleep(0.4)

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with io.open(out_path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'wrote {len(rows)} English articles -> {out_path}')


if __name__ == '__main__':
    sys.exit(main())
