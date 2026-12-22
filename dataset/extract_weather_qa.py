# -*- coding: utf-8 -*-
"""Vendor repo B's 155 weather [سؤال]/[جواب] pairs into dataset/sft_weather_qa.jsonl.

Read-only on B. Cleans tag markup and spaces before punctuation, retaining the
exercise qualifiers because B's numerical forecasts are fictional, not live observations.
Writes dataset/sft_weather_qa.jsonl (committed) and out/_weather_pairs.txt (report).
Run from the repository root.
"""
import io
import json
import os
import re

A = r'C:\Users\Misrtech\Sources\wameed-llm'
B_FILE = r'C:\Users\Misrtech\Sources\wameed-llm-0000\data\weather_sentences.txt'
OUT = os.path.join(A, 'dataset', 'sft_weather_qa.jsonl')
REPORT = os.path.join(A, 'out', '_weather_pairs.txt')

LINE = re.compile(r'\[سؤال\]\s*(.*?)\s*\[جواب\]\s*(.*)', re.S)
# wording that only makes sense inside the original exercise sheet
HEDGE = re.compile(r'\s*في\s+(?:المثال\s+التدريبي|هذا\s+المثال|المشهد|الأمثلة\s+التدريبية)\b'
                   r'|\s*\bالمثال\s+التدريبي\s*|\s*في\s+هذا\s+المشهد\b')
SPACE_BEFORE = re.compile(r'\s+([،؛:.!?؟])')
TATWEEL = re.compile(r'\u0640+')


def clean(text):
    text = text.replace('\u200f', '').replace('\u200e', '').replace('\u00a0', ' ')
    text = TATWEEL.sub('', text)
    text = SPACE_BEFORE.sub(r'\1', text)
    text = re.sub(r'\s{2,}', ' ', text).strip()
    text = re.sub(r'\s+$', '', text)
    if text and text[-1] not in '،؛:.!?؟':
        text += '.'
    return text


def extract(path=B_FILE):
    rows, skipped = [], []
    with io.open(path, encoding='utf-8') as source:
        for raw in source:
            m = LINE.search(raw.strip())
            if not m:
                continue
            q, a = clean(m.group(1)), clean(m.group(2))
            if not q or not a:
                skipped.append(raw.strip())
                continue
            rows.append({'instruction': q, 'response': a})
    seen, kept, dups = set(), [], 0
    for row in rows:
        key = (row['instruction'], row['response'])
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, skipped, dups


def main():
    kept, skipped, dups = extract()
    if len(kept) != 155 or skipped or dups:
        raise ValueError('Expected all 155 original weather pairs without drops or duplicates')
    with io.open(OUT, 'w', encoding='utf-8', newline='\n') as target:
        for row in kept:
            target.write(json.dumps(row, ensure_ascii=False) + '\n')
    with io.open(REPORT, 'w', encoding='utf-8') as report:
        report.write(f'kept={len(kept)} duplicates={dups} skipped={len(skipped)}\n')
        for row in kept:
            report.write(f'Q: {row["instruction"]}\nA: {row["response"]}\n\n')
    print(f'kept={len(kept)} dups={dups} -> dataset/sft_weather_qa.jsonl')


if __name__ == '__main__':
    main()
