"""Optional independent validation for pretrain and full SFT.

Import-safe validation helpers: deterministic preprocessing, overlap detection against
the training file / held-out understanding inputs, causal cross-entropy computed as the
sum of token losses over valid shifted targets divided by the number of valid shifted
targets, evaluation without gradients, and restoration of model mode and random state.
تحقق اختياري مستقل: معالجة حتمية، رفض التداخل، خسارة سببية إجمالية، واستعادة الوضع والعشوائية.
"""
import json
import os

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELD_OUT_PATH = os.path.join(REPO_ROOT, 'dataset', 'eval_understanding.jsonl')


def norm_text(text):
    return ' '.join(str(text).split()).casefold()


def _row_texts(row):
    texts = []
    if not isinstance(row, dict):
        return texts
    if isinstance(row.get('text'), str):
        texts.append(row['text'])
    if isinstance(row.get('instruction'), str):
        texts.append(row['instruction'])
    if isinstance(row.get('response'), str):
        texts.append(row['response'])
    for turn in row.get('conversations') or []:
        if isinstance(turn, dict) and isinstance(turn.get('content'), str):
            texts.append(turn['content'])
    return [t for t in texts if t.strip()]


def _load_jsonl_rows(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_validation_data(data_path, val_path, held_path=None):
    """Reject the training file itself, identical content, held-out inputs and overlap.

    Returns an identity dict or None when no validation file is configured. Raises
    ValueError with a concise explanation on any rejection. Overlap detection is exact
    normalized text/instruction/response/turn matching; paraphrases and cross-file
    duplicates outside the compared files are not detected.
    """
    if not val_path:
        return None
    if not os.path.isfile(val_path):
        raise ValueError('validation file does not exist: %s' % val_path)
    if os.path.exists(data_path) and os.path.samefile(data_path, val_path):
        raise ValueError('validation file must not be the training file itself')
    with open(val_path, 'rb') as fh:
        val_bytes = fh.read()
    if not val_bytes:
        raise ValueError('validation file is empty')
    if os.path.exists(data_path):
        with open(data_path, 'rb') as fh:
            if fh.read() == val_bytes:
                raise ValueError('validation file content is identical to training data')
    try:
        rows = _load_jsonl_rows(val_path)
    except (OSError, ValueError) as exc:
        raise ValueError('validation file is unreadable: %s' % exc)
    if not rows:
        raise ValueError('validation file is empty')
    held = set()
    held_file = held_path or HELD_OUT_PATH
    if os.path.isfile(held_file):
        try:
            with open(held_file, 'r', encoding='utf-8') as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        if isinstance(r, dict) and isinstance(r.get('instruction'), str):
                            held.add(norm_text(r['instruction']))
        except Exception:
            pass
    train_texts = set()
    if os.path.isfile(data_path):
        with open(data_path, 'r', encoding='utf-8') as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                for t in _row_texts(row):
                    train_texts.add(norm_text(t))
    for row in rows:
        for t in _row_texts(row):
            n = norm_text(t)
            if n in held:
                raise ValueError('validation file contains held-out evaluation inputs')
            if n in train_texts:
                raise ValueError('validation file overlaps training data (exact normalized text)')
    return {
        'path': os.path.abspath(val_path),
        'sha256': __import__('hashlib').sha256(val_bytes).hexdigest(),
        'bytes': len(val_bytes), 'rows': len(rows),
        'overlap_check': ('exact normalized text/instruction/response/turn match; '
                          'paraphrases and cross-file duplicates outside these files are not detected'),
    }


class DeterministicSFTDataset:
    """Wrap SFTDataset but with deterministic validation preprocessing (no random system
    prompt or random empty-think removal)."""
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        from dataset.lm_dataset import SFTDataset
        self._inner = SFTDataset(jsonl_path, tokenizer, max_length=max_length)
        self._chat_end_id = tokenizer('<|im_end|>\n', add_special_tokens=False).input_ids
        self.max_length = max_length

    def __len__(self):
        return len(self._inner)

    def _assistant_labels(self, ids, end_seq):
        """Label assistant targets on the unpadded prompt only.

        Boundaries come from positions in the real prompt, never from token ids, so
        padding (whose id equals the eos id) can never become a target and a genuine
        end token immediately before padding is retained. Returns a max_length list.
        """
        labels = [-100] * self.max_length
        bos = self._inner.bos_id
        elen = len(end_seq)
        i = 0
        while i < len(ids):
            if ids[i:i + len(bos)] == bos:
                start = i + len(bos)
                end = start
                while end < len(ids) and not (elen and ids[end:end + elen] == end_seq):
                    end += 1
                stop = min(end + elen, len(ids)) if end < len(ids) else len(ids)
                for j in range(start, min(stop, self.max_length)):
                    labels[j] = ids[j]
                i = stop if end < len(ids) else len(ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        inner = self._inner
        sample = inner.samples[index]
        conversations = sample['conversations']
        prompt = inner.create_chat_prompt(conversations, remove_empty_think=True)
        ids = inner.tokenizer(prompt).input_ids[:self.max_length]
        end_seq = self._chat_end_id
        if end_seq and not any(ids[j:j + len(end_seq)] == end_seq
                               for j in range(len(ids))):
            end_seq = inner.eos_id
        labels = self._assistant_labels(ids, end_seq)
        input_ids = list(ids) + [inner.tokenizer.pad_token_id] * (self.max_length - len(ids))
        return (torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long))


def build_validation_dataset(stage, val_path, tokenizer, max_length):
    if stage == 'pretrain':
        from dataset.lm_dataset import PretrainDataset
        return PretrainDataset(val_path, tokenizer, max_length=max_length)
    if stage == 'full_sft':
        return DeterministicSFTDataset(val_path, tokenizer, max_length=max_length)
    raise ValueError('unknown validation stage %r' % (stage,))


def total_causal_ce(logits, labels):
    """Total causal CE over shifted targets and the exact count of valid targets.

    labels equal -100 are excluded; genuine end tokens are retained even when their id
    equals the padding id because masking uses labels, never ids. Returns (sum, count).
    """
    if logits.dim() != 3 or labels.dim() != 2:
        raise ValueError('logits must be [batch, seq, vocab] and labels [batch, seq]')
    if labels.shape[1] < 2 or logits.shape[1] < 2:
        return 0.0, 0
    seq = min(logits.shape[1], labels.shape[1])
    shift_logits = logits[:, :seq - 1, :].float().contiguous()
    shift_labels = labels[:, 1:seq].contiguous()
    valid = shift_labels != -100
    count = int(valid.sum().item())
    if count == 0:
        return 0.0, 0
    loss_sum = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                               shift_labels.reshape(-1), ignore_index=-100, reduction='sum')
    return float(loss_sum.item()), count


def is_safe_boundary(step, iters, accumulation_steps):
    """True at accumulation-safe boundaries, including each epoch's final partial group."""
    step = int(step)
    return step == int(iters) or step % max(1, int(accumulation_steps)) == 0


def initial_validation_due(completed_step, eval_interval):
    """First epoch-local interval due point after completed_step, or None for final-only."""
    interval = int(eval_interval)
    if interval <= 0:
        return None
    return (int(completed_step) // interval + 1) * interval


def validation_due(epoch, step, epochs, iters, accumulation_steps, eval_interval, next_due):
    """Return (should_evaluate, next_due) at one batch position.

    Shared epoch-local rule for both trainers: interval multiples are due points and run
    at the first accumulation-safe boundary at or after them, coalescing every due point
    reached by that boundary. The final plan boundary always evaluates once; interval 0
    means final only. Unsafe positions leave the schedule unchanged and saves never shift
    it. next_due is reconstructed from the resumed epoch and completed batch.
    """
    final = int(epoch) == int(epochs) - 1 and int(step) == int(iters)
    if not is_safe_boundary(step, iters, accumulation_steps):
        return False, next_due
    interval = int(eval_interval)
    due = False
    if interval > 0 and next_due is not None and int(next_due) <= int(step):
        due = True
        next_due = (int(step) // interval + 1) * interval
    if final:
        due = True
    return due, next_due


def evaluate_validation(model, dataset, device, batch_size=8):
    """Evaluate deterministic validation loss; returns dict with validation_loss.

    Uses eval mode and no gradients, restores prior model mode and RNG state even on
    errors, and raises ValueError explicitly when there are zero valid target tokens.
    """
    from trainer.trainer_utils import capture_rng_state, restore_rng_state
    n = len(dataset)
    if n <= 0:
        raise ValueError('[VAL] validation dataset has zero valid shifted target tokens')
    was_training = model.training
    rng_state = capture_rng_state()
    total_sum = 0.0
    total_tokens = 0
    total_samples = 0
    try:
        model.eval()
        with torch.no_grad():
            bs = max(1, int(batch_size))
            for start in range(0, n, bs):
                items = [dataset[i] for i in range(start, min(start + bs, n))]
                input_ids = torch.stack([it[0] for it in items]).to(device)
                labels = torch.stack([it[1] for it in items]).to(device)
                out = model(input_ids)
                logits = out.logits if hasattr(out, 'logits') else out[0]
                loss_sum, count = total_causal_ce(logits.detach().cpu(), labels.detach().cpu())
                total_sum += loss_sum
                total_tokens += count
                total_samples += len(items)
    finally:
        try:
            restore_rng_state(rng_state)
        finally:
            model.train(was_training)
    if total_tokens <= 0:
        raise ValueError('[VAL] validation dataset has zero valid shifted target tokens')
    return {
        'validation_loss': total_sum / float(total_tokens),
        'loss_sum': total_sum,
        'valid_target_tokens': total_tokens,
        'samples': total_samples,
    }
