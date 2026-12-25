"""Score SFT-fit and held-out understanding separately; this script never trains.

Generate after an authorized SFT run:
  python scripts/eval_understanding.py --checkpoint out/full_sft_384.pth
Score previously generated predictions without loading any model:
  python scripts/eval_understanding.py --score-only --sft-predictions <jsonl> --held-predictions <jsonl>
Predictions must be {"instruction": "...", "prediction": "..."}, not reference responses.
Exact match and token F1 are lexical metrics, not a proof of semantic understanding.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dataset'))
from build_sft_corpus import one_sentence


def load(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def normalise(text):
    text = re.sub(r'[\u064B-\u0652\u0670\u0640]', '', text).casefold()
    return ' '.join(re.findall(r'\w+', text))


def token_f1(prediction, reference):
    p, r = Counter(normalise(prediction).split()), Counter(normalise(reference).split())
    if not p or not r:
        return float(p == r)
    shared = sum((p & r).values())
    return 2 * shared / (sum(p.values()) + sum(r.values()))


def score(reference, predictions, metadata=None):
    pred = {}
    for row in predictions:
        if set(row) != {'instruction', 'prediction'} or not all(isinstance(v, str) for v in row.values()):
            raise ValueError('Predictions require exactly string instruction/prediction fields')
        if row['instruction'] in pred:
            raise ValueError('Duplicate prediction instruction')
        pred[row['instruction']] = row['prediction']
    if set(pred) != {r['instruction'] for r in reference}:
        raise ValueError('Prediction instructions must match the entire reference split exactly')
    metrics, categories, groups = [], defaultdict(list), defaultdict(list)
    for i, row in enumerate(reference):
        p, r = pred[row['instruction']], row['response']
        exact = normalise(p) == normalise(r)
        item = {'exact': int(exact), 'token_f1': token_f1(p, r), 'one_sentence_stop': int(one_sentence(p))}
        metrics.append(item)
        if metadata:
            m = metadata[i]
            categories[m['category']].append(item)
            if m['category'] == 'rephrased':
                groups[m['fact_id']].append(exact)

    def aggregate(items):
        return dict(count=len(items), **{k: sum(x[k] for x in items) / len(items)
                                        for k in ('exact', 'token_f1', 'one_sentence_stop')})

    result = aggregate(metrics)
    result['categories'] = {k: aggregate(v) for k, v in categories.items()}
    if groups:
        result['rephrased_all_variants_correct'] = sum(all(v) for v in groups.values()) / len(groups)
    return result


def generate(checkpoint, references, directory, max_new_tokens, hidden_size, layers,
             allow_legacy=False, expected_legacy_sha256=None, task_mode='chat'):
    # Lazy imports keep score-only mode lightweight and guarantee no optimizer/training path.
    import datasets  # noqa: F401 - Windows pyarrow/torch DLL ordering
    import torch
    sys.path.insert(0, str(ROOT))
    from trainer.runtime_resolution import (
        load_verified_native, format_chat_input, chat_stop_ids, cut_after_first_stop,
        prepare_generation_inputs, stage_for_task_mode, ResolutionError, E_DIMS)

    # Resolve the EXACT native generation named by --checkpoint through the shared runtime module:
    # dimensions come from the verified completion record when present, and an invalid record is a
    # hard error rather than a fall-through to a plain file. The explicit file is never auto-swapped
    # for another, so a missing full_sft does not silently pick an older weight. Understanding
    # prompts are chat turns, so only a certified full_sft generation may load.
    name = re.match(r'^(.+)_(\d+)(_moe)?\.pth$', checkpoint.name)
    if not name:
        raise SystemExit('--checkpoint must be a native Wameed weight, e.g. out/full_sft_384.pth')
    weight, ck_hidden, use_moe = name.group(1), int(name.group(2)), bool(name.group(3))
    expected_stage = stage_for_task_mode(task_mode, weight)
    if expected_stage != 'full_sft':
        raise ResolutionError(E_DIMS,
            'understanding evaluation is chat-only and requires a full_sft task mode, got %r'
            % (task_mode,))
    if hidden_size is not None and int(hidden_size) != ck_hidden:
        raise ResolutionError(E_DIMS,
            'explicit hidden_size %r contradicts checkpoint filename hidden %r'
            % (hidden_size, ck_hidden))
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ResolutionError(E_DIMS,
            'max_new_tokens must be a positive integer, got %r' % (max_new_tokens,))
    model, tokenizer, _info = load_verified_native(
        str(checkpoint.parent), weight, device='cpu',
        tokenizer_path=str(ROOT / 'assets' / 'tokenizers' / 'arabic'),
        hidden_size=ck_hidden, use_moe=use_moe, expected_stage=expected_stage,
        allow_legacy=bool(allow_legacy), expected_legacy_sha256=expected_legacy_sha256,
        require_full_sft_for_chat=True, num_hidden_layers=layers)
    model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    # Chat stops on either real end token; the same canonical prompt the CLI/API/tool evaluator use.
    stop = chat_stop_ids(tokenizer)
    output = []
    with torch.inference_mode():
        for label, rows in references:
            predictions = []
            path = directory / (label + '_predictions.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    prompt = format_chat_input(
                        tokenizer, [{'role': 'user', 'content': row['instruction']}], open_thinking=False)
                    inputs = prepare_generation_inputs(tokenizer, prompt, max_new_tokens,
                                                       model=model, device='cpu')
                    length = inputs.input_ids.shape[1]
                    ids = model.generate(inputs=inputs.input_ids, attention_mask=inputs.attention_mask,
                                         do_sample=False, max_new_tokens=max_new_tokens,
                                         eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
                    prediction = {'instruction': row['instruction'],
                                  'prediction': tokenizer.decode(cut_after_first_stop(ids[0, length:], stop), skip_special_tokens=True)}
                    f.write(json.dumps(prediction, ensure_ascii=False) + '\n')
                    predictions.append(prediction)
            output.append(predictions)
    return output


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--sft-predictions', type=Path)
    ap.add_argument('--held-predictions', type=Path)
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'out' / 'understanding')
    ap.add_argument('--corpus-dir', type=Path, default=ROOT / 'dataset')
    ap.add_argument('--hidden-size', type=int, default=None)
    ap.add_argument('--layers', type=int, default=None)
    ap.add_argument('--max-new-tokens', type=int, default=340)
    ap.add_argument('--task-mode', '--task_mode', dest='task_mode', default='chat',
                    choices=['chat'], type=str)
    ap.add_argument('--allow-legacy', '--allow_legacy', dest='allow_legacy', nargs='?', const=1,
                    default=0, type=int, choices=[0, 1])
    ap.add_argument('--expected-legacy-sha256', '--legacy-sha256', '--expected_legacy_sha256',
                    '--legacy_sha256', dest='expected_legacy_sha256', default='', type=str)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    corpus_dir = Path(args.corpus_dir)
    sft = load(corpus_dir / 'sft_real_arabic.jsonl')
    held = load(corpus_dir / 'eval_understanding.jsonl')
    meta = load(corpus_dir / 'eval_understanding.provenance.jsonl')
    if args.score_only:
        if not args.sft_predictions or not args.held_predictions:
            ap.error('score-only needs separate SFT and held-out prediction files')
        predictions = [load(args.sft_predictions), load(args.held_predictions)]
    else:
        if not args.checkpoint or not args.checkpoint.is_file():
            ap.error('explicit existing --checkpoint required; no training will be started')
        predictions = generate(args.checkpoint, [('sft_fit', sft), ('held_out', held)],
                               args.output_dir, args.max_new_tokens, args.hidden_size, args.layers,
                               allow_legacy=bool(args.allow_legacy),
                               expected_legacy_sha256=(args.expected_legacy_sha256 or None),
                               task_mode=args.task_mode)
    result = {'sft_fit': score(sft, predictions[0]), 'held_out': score(held, predictions[1], meta),
              'note': 'SFT-fit is not generalization; lexical metrics do not prove understanding.'}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'scores.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
