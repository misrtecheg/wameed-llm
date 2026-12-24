"""Deterministic synthetic batches and labels for resume parity traces."""
import torch


def _label_row(stage, tokens):
    if stage == 'pretrain':
        # Full-token labels: positions 0..5 are targets (position 5 is a genuine EOS),
        # while padding positions 6..7 are masked. PAD == EOS == 15.
        return list(tokens[:6]) + [-100, -100]
    if stage == 'full_sft':
        # Assistant-only targets: prompt positions 0..1 masked, assistant positions 2..5
        # retained (including genuine EOS at 5), padding positions 6..7 masked.
        return [-100, -100] + list(tokens[2:6]) + [-100, -100]
    raise ValueError(stage)


def _synthetic_batches(stage, count=10):
    batches = []
    for b in range(1, count + 1):
        ids_rows = []
        label_rows = []
        for j in range(2):
            tokens = [((b * 3 + j * 5 + k * 2) % 14) + 1 for k in range(5)] + [15, 15, 15]
            ids_rows.append(tokens)
            label_rows.append(_label_row(stage, tokens))
        batches.append((torch.tensor(ids_rows, dtype=torch.long),
                        torch.tensor(label_rows, dtype=torch.long)))
    return batches


def _synthetic_validation_dataset(stage):
    items = []
    for i in range(3):
        tokens = [((5 + i * 7 + k * 3) % 13) + 1 for k in range(5)] + [15, 15, 15]
        items.append((torch.tensor(tokens, dtype=torch.long),
                      torch.tensor(_label_row(stage, tokens), dtype=torch.long)))
    return items
