"""Fail-closed audits for SFT and held-out understanding data; no model or training.

Run: python dataset/verify_sft_corpus.py
Local Wikipedia/Gutenberg pools are required for source round-trips.
The explicitly requested WAMEED identity and B weather examples are reported separately
from synthetic-template overlap among mined facts/pronouns: shared mandated wording is
not evidence that a Wikipedia fact was invented, and must never be silently called zero.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import random

from build_sft_corpus import FACT_CAPS, QUOTA, clean_ar, load_jsonl, norm, one_sentence, fact_questions, facts_families, unambiguous_narrative, en_split
from pronoun_scenarios import AR_SCENARIOS, EN_SCENARIOS
from understanding_data import RESERVED_NAMES, contains_reserved

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset'


def block(m):
    fam = m['fam']
    if fam in ('brand', 'weather'):
        return fam
    if fam in FACT_CAPS:
        return 'facts'
    return 'pron_en' if fam.startswith('en ') else 'pron_ar'


def canonical(text):
    return re.sub(r'\s+', ' ', clean_ar(text)).strip()


def audit():
    sft = load_jsonl(DATA / 'sft_real_arabic.jsonl')
    prov = load_jsonl(DATA / 'sft_real_arabic.provenance.jsonl')
    held = load_jsonl(DATA / 'eval_understanding.jsonl')
    hp = load_jsonl(DATA / 'eval_understanding.provenance.jsonl')
    errors, report = [], {}

    def check(condition, message):
        if not condition:
            errors.append(message)

    for label, rows, meta in [('sft', sft, prov), ('held_out', held, hp)]:
        check(len(rows) == len(meta), f'{label}: provenance count differs')
        check(bool(rows), f'{label}: empty split')
        check(all(set(r) == {'instruction', 'response'} and
                  all(isinstance(v, str) and v.strip() for v in r.values()) for r in rows),
              f'{label}: invalid schema or empty value')
        check(all(one_sentence(r['response']) for r in rows), f'{label}: answer does not stop after one sentence')
        check(len({norm(r['instruction']).casefold() for r in rows}) == len(rows), f'{label}: duplicate questions')
        check(all(r['instruction'] == m['instruction'] and r['response'] == m['response']
                  for r, m in zip(rows, meta)), f'{label}: provenance ordering differs')
        report[label + '_count'] = len(rows)
        report[label + '_sha256'] = hashlib.sha256((DATA / ('sft_real_arabic.jsonl' if label == 'sft'
                                                           else 'eval_understanding.jsonl')).read_bytes()).hexdigest()
    counts = Counter(block(m) for m in prov)
    report['sft_blocks'] = dict(counts)
    check(dict(counts) == QUOTA, 'SFT composition differs from 150/155/1000/400/400')
    categories = Counter(m['category'] for m in hp)
    report['held_out_blocks'] = dict(categories)
    check(dict(categories) == {'pronouns': 50, 'rephrased': 50, 'novel_fact': 50}, 'Held-out categories differ')
    coverage = Counter(m['pronoun'].lower() for m in prov if m.get('pronoun'))
    report['pronoun_coverage'] = dict(coverage)
    check(set(('هو', 'هي', 'هم', 'هن', 'أنت', 'أنا', 'نحن', 'هما',
               'he', 'she', 'they', 'you', 'i', 'we', 'it')).issubset(coverage), 'Missing pronoun type')
    report['held_out_name_leaks'] = sum(contains_reserved(r['instruction'] + ' ' + r['response']) for r in sft)
    check(report['held_out_name_leaks'] == 0, 'Reserved held-out name is present in SFT')
    report['reserved_names'] = list(RESERVED_NAMES)
    sq = {norm(r['instruction']).casefold() for r in sft}
    report['held_out_question_leaks'] = sum(norm(r['instruction']).casefold() in sq for r in held)
    check(report['held_out_question_leaks'] == 0, 'Held-out question is in SFT')
    sa = {canonical(r['response']) for r in sft}
    used_articles = {m['row'] for m in prov if m.get('src') == 'wiki_ar'}
    novel = [m for m in hp if m['category'] == 'novel_fact']
    check(all(m.get('src') == 'wiki_ar' and m['row'] not in used_articles
              and canonical(m['response']) not in sa for m in novel), 'Novel facts or articles overlap SFT')
    seen_facts = {canonical(m['response']) for m in prov if block(m) == 'facts'}
    rephrased = [m for m in hp if m['category'] == 'rephrased']
    check(all(canonical(m['response']) in seen_facts for m in rephrased), 'Rephrasing is not of a trained fact')
    variants = Counter(m['fact_id'] for m in rephrased)
    report['rephrasing_group_sizes'] = dict(Counter(variants.values()))
    check(Counter(variants.values()) == Counter({3: 16, 2: 1}), 'Rephrasing grouping differs from 16 triples + pair')

    paths = {'wiki_ar': ROOT / 'out' / 'wiki_ar_articles.jsonl',
             'slice_ar': ROOT / 'out' / 'real_slice_arabic.jsonl',
             'gut_en': ROOT / 'out' / 'gut_en_books.jsonl'}
    pools = {tag: load_jsonl(path) for tag, path in paths.items()}
    pools['wiki_en'] = load_jsonl(ROOT / 'out' / 'wiki_en_articles.jsonl') + load_jsonl(
        ROOT / 'out' / 'wiki_en_articles_women.jsonl')
    report['arabic_wikipedia_source_articles'] = len(pools['wiki_ar'])
    check(len(pools['wiki_ar']) == 5398, 'Arabic Wikipedia source pool differs from 5,398 articles')
    from fetch_gutenberg_en import BOOKS
    texts = {}
    round_trips = Counter()
    frames = dict(facts_families())
    for m in prov + [p for p in hp if p['category'] != 'pronouns']:
        src = m.get('src')
        if src not in pools:
            continue
        key = (src, m['row'])
        pool = pools[src]
        check(0 <= m['row'] < len(pool), f'Invalid source row {key}')
        if not 0 <= m['row'] < len(pool):
            continue
        if src == 'gut_en':
            title = BOOKS[str(pool[m['row']]['ebook'])][0]
            check(m.get('source_title') == title, f'Incorrect Gutenberg attribution {key}')
        if key not in texts:
            texts[key] = canonical(pool[m['row']]['text'])
        if m['fam'] in FACT_CAPS:
            check(src == 'wiki_ar', 'Fact is not from the downloaded Arabic Wikipedia articles')
            hit = canonical(m['response']) in texts[key]
            check(hit, f'Fact response absent from {key}')
            round_trips['fact_found' if hit else 'fact_missing'] += 1
            rebuilt = fact_questions(m['fam'], frames[m['fam']], m['response'], m['title'], random.Random(1))
            check(rebuilt is not None, f'Fact frame does not support its question: {m["instruction"]}')
            if m['fam'] == 'year' and rebuilt is not None:
                check(rebuilt[0] == m['instruction'], 'Date question differs from the source-slot replacement')
        else:
            ent = m['answer_entity']
            hit = norm(ent).casefold() in norm(texts[key]).casefold() and norm(ent).casefold() in norm(m['instruction']).casefold()
            check(hit, f'Pronoun entity absent from question or source {key}: {ent}')
            round_trips['pronoun_entity_found' if hit else 'pronoun_entity_missing'] += 1
            context = m.get('context', '')
            check(bool(context), f'Missing published pronoun context {key}')
            if m['fam'] in ('en he', 'en she', 'en they', 'en it'):
                check(unambiguous_narrative(en_split(context)[0]),
                      f'English narrative has a competing antecedent: {m["instruction"]}')
            quoted = canonical(context).rstrip('.').casefold() in texts[key].casefold()
            check(quoted, f'Pronoun context absent from credited source {key}')
            round_trips['pronoun_context_found' if quoted else 'pronoun_context_missing'] += 1
    report['source_round_trips'] = dict(round_trips)
    for m in prov:
        if m.get('src') == 'authored':
            choices = AR_SCENARIOS if m['fam'].startswith('ar ') else EN_SCENARIOS
            q, a, p = choices[m['row']]
            check((q, a, p) == (m['instruction'], m['response'], m['pronoun']), 'Authored scenario changed')
    for label in ('brand', 'weather'):
        vendor = load_jsonl(DATA / ('sft_wameed_brand.jsonl' if label == 'brand' else 'sft_weather_qa.jsonl'))
        actual = {(m['instruction'], m['response']) for m in prov if m['fam'] == label}
        check(actual == {(r['instruction'], r['response']) for r in vendor}, f'{label} examples were changed/dropped')

    from extract_weather_qa import B_FILE, extract
    original_weather, skipped_weather, weather_duplicates = extract()
    actual_weather = [{'instruction': m['instruction'], 'response': m['response']}
                      for m in prov if m['fam'] == 'weather']
    original_pairs = {(r['instruction'], r['response']) for r in original_weather}
    report['weather_original_round_trips'] = sum((r['instruction'], r['response']) in original_pairs
                                                for r in actual_weather)
    report['weather_source_sha256'] = hashlib.sha256(Path(B_FILE).read_bytes()).hexdigest()
    check(report['weather_original_round_trips'] == 155 and not skipped_weather and not weather_duplicates,
          'Weather examples differ from the original 155 B pairs')
    synth = load_jsonl(DATA / 'pretrain_t2t_mini.jsonl')
    synth_sent = {norm(s).strip() for r in synth
                  for s in re.split(r'(?<=[.؟!])\s+', r.get('text', '')) if s.strip()}
    overlap = Counter(block(m) for m in prov if norm(m['response']).strip() in synth_sent)
    report['exact_response_overlap_with_synthetic_by_block'] = dict(overlap)
    check(sum(overlap[b] for b in ('facts', 'pron_ar', 'pron_en')) == 0, 'Mined/curated samples share a synthetic answer sentence')
    # A complete Q+A template is stricter evidence of copying than a generic question prefix.
    synthetic_text = '\n\x00\n'.join(norm(r.get('text', '')) for r in synth)
    template_hits = Counter()
    for m in prov:
        qa = norm(m['instruction'] + ' ' + m['response'])
        if qa in synthetic_text:
            template_hits[block(m)] += 1
    report['complete_qa_overlap_with_synthetic_by_block'] = dict(template_hits)
    check(sum(template_hits.values()) == 0, 'Copied synthetic Q+A template')
    report['overlap_note'] = ('Requested identity wording and original B weather exercises may share synthetic strings; '
                              'these exceptions are disclosed, not silently counted as zero. Generic question prefixes '
                              'are not full templates. The 50 seen-fact holdouts intentionally share answers with SFT.')
    try:
        import datasets  # noqa: F401 - Windows DLL import ordering
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(ROOT / 'model'))
        from lm_dataset import SFTDataset
        loader = SFTDataset(str(DATA / 'sft_real_arabic.jsonl'), tokenizer, max_length=340)
        lengths, label_errors = [], 0
        for index, r in enumerate(sft):
            chat = tokenizer.apply_chat_template([{'role': 'user', 'content': r['instruction']},
                                                  {'role': 'assistant', 'content': r['response']}],
                                                 tokenize=False, add_generation_prompt=False)
            ids = tokenizer(chat).input_ids
            lengths.append(len(ids))
            _, labels = loader[index]
            expected = tokenizer(r['response'] + '<|im_end|>\n', add_special_tokens=False).input_ids
            actual = labels[labels != -100].tolist()
            label_errors += actual != expected
        report['sft_label_errors'] = label_errors
        check(label_errors == 0, 'Assistant response/EOS labels differ or include padding')
        report['sft_chat_tokens'] = {'max': max(lengths), 'mean': sum(lengths) / len(lengths),
                                    'over_340': sum(n > 340 for n in lengths)}
        check(not report['sft_chat_tokens']['over_340'], 'Some responses/EOS would be truncated by SFT window')
        held_lengths = [len(tokenizer(tokenizer.apply_chat_template(
            [{'role': 'user', 'content': r['instruction']},
             {'role': 'assistant', 'content': r['response']}],
            tokenize=False, add_generation_prompt=False)).input_ids) for r in held]
        report['held_out_chat_tokens'] = {'max': max(held_lengths),
                                         'over_340': sum(n > 340 for n in held_lengths)}
        check(not report['held_out_chat_tokens']['over_340'], 'Held-out examples exceed the model window')
    except ImportError as exc:
        check(False, f'Tokenizer audit unavailable: {exc}')
    report['pronoun_sources'] = dict(Counter(m['src'] for m in prov if block(m) in ('pron_ar', 'pron_en')))
    report['weather_note'] = '155 original B weather exercises; numerical forecasts are fictional, not live observations.'
    report['holdout_note'] = 'SFT-disjoint, not necessarily pretraining-disjoint; 16 rephrasing triples and one pair.'
    report['scores'] = {'sft_fit': None, 'held_out': None, 'reason': 'No SFT training or model evaluation was run.'}
    report['errors'] = errors
    output = DATA / 'sft_audit.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('reserved_names', 'overlap_note')}, ensure_ascii=True, indent=2))
    if errors:
        raise SystemExit(1)
    return report


if __name__ == '__main__':
    audit()
