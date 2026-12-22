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


def generate(checkpoint, references, directory, max_new_tokens, hidden_size, layers):
    # Lazy imports keep score-only mode lightweight and guarantee no optimizer/training path.
    import datasets  # noqa: F401 - Windows pyarrow/torch DLL ordering
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT))
    from model.model_wameed import WameedConfig, WameedForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / 'model'))
    model = WameedForCausalLM(WameedConfig(hidden_size=hidden_size, num_hidden_layers=layers,
                                          vocab_size=len(tokenizer)))
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    output = []
    with torch.inference_mode():
        for label, rows in references:
            predictions = []
            path = directory / (label + '_predictions.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    prompt = tokenizer.apply_chat_template(
                        [{'role': 'user', 'content': row['instruction']}], tokenize=False,
                        add_generation_prompt=True, open_thinking=False)
                    prompt = prompt.replace('<think>\n\n</think>\n\n', '')
                    inputs = tokenizer(prompt, return_tensors='pt')
                    length = inputs.input_ids.shape[1]
                    ids = model.generate(inputs=inputs.input_ids, attention_mask=inputs.attention_mask,
                                         do_sample=False, max_new_tokens=max_new_tokens,
                                         eos_token_id=tokenizer.convert_tokens_to_ids('<|im_end|>'),
                                         stopping_criteria=lambda ids, _: ids[0, -1].item() == tokenizer.eos_token_id,
                                         pad_token_id=tokenizer.pad_token_id)
                    prediction = {'instruction': row['instruction'],
                                  'prediction': tokenizer.decode(ids[0, length:], skip_special_tokens=True)}
                    f.write(json.dumps(prediction, ensure_ascii=False) + '\n')
                    predictions.append(prediction)
            output.append(predictions)
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--sft-predictions', type=Path)
    ap.add_argument('--held-predictions', type=Path)
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'out' / 'understanding')
    ap.add_argument('--hidden-size', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--max-new-tokens', type=int, default=340)
    args = ap.parse_args()
    sft = load(ROOT / 'dataset' / 'sft_real_arabic.jsonl')
    held = load(ROOT / 'dataset' / 'eval_understanding.jsonl')
    meta = load(ROOT / 'dataset' / 'eval_understanding.provenance.jsonl')
    if args.score_only:
        if not args.sft_predictions or not args.held_predictions:
            ap.error('score-only needs separate SFT and held-out prediction files')
        predictions = [load(args.sft_predictions), load(args.held_predictions)]
    else:
        if not args.checkpoint or not args.checkpoint.is_file():
            ap.error('explicit existing --checkpoint required; no training will be started')
        predictions = generate(args.checkpoint, [('sft_fit', sft), ('held_out', held)],
                               args.output_dir, args.max_new_tokens, args.hidden_size, args.layers)
    result = {'sft_fit': score(sft, predictions[0]), 'held_out': score(held, predictions[1], meta),
              'note': 'SFT-fit is not generalization; lexical metrics do not prove understanding.'}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'scores.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
