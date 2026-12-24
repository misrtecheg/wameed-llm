"""Validation loss, dataset construction and end-token unit tests."""
import json
import math
import random

import torch
import trainer.validation as tval


class _ValidationDatasetsMixin(object):
    def test_manual_unequal_length_total_causal_ce_and_zero_valid(self):
        # Batch of two sequences with unequal numbers of shifted valid targets (2 and 3).
        logits = torch.tensor([
            [[0.2, -0.4, 1.1, 0.0, 0.5],
             [-0.3, 0.7, 0.1, 0.4, -0.2],
             [1.4, 0.0, -0.5, 0.3, 0.2],
             [0.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.6, -0.1, 0.2, 0.9, -0.5],
             [0.3, 0.4, -0.2, 0.1, 0.8],
             [-0.7, 0.5, 0.6, -0.3, 0.2],
             [0.1, 0.2, 0.3, 0.4, -0.6]],
        ], dtype=torch.float32)
        labels = torch.tensor([
            [-100, 1, 2, -100],
            [-100, 0, 3, 4],
        ], dtype=torch.long)
        # Manual reference: labels[s] is the target predicted by logits[s - 1].
        manual_sum = 0.0
        manual_count = 0
        for b in range(logits.shape[0]):
            for pos in range(1, labels.shape[1]):
                target = int(labels[b, pos].item())
                if target == -100:
                    continue
                row = [float(v) for v in logits[b, pos - 1].tolist()]
                m = max(row)
                log_z = m + math.log(sum(math.exp(v - m) for v in row))
                manual_sum += log_z - row[target]
                manual_count += 1
        self.assertEqual(manual_count, 5)
        loss_sum, count = tval.total_causal_ce(logits, labels)
        self.assertEqual(count, manual_count)
        self.assertAlmostEqual(loss_sum, manual_sum, places=5)
        self.assertAlmostEqual(loss_sum / count, manual_sum / manual_count, places=6)

        # Labels equal to the pad/eos id 0 remain valid shifted targets; only -100 is masked.
        pad_labels = torch.tensor([[-100, 0, 0, -100]], dtype=torch.long)
        pad_logits = torch.zeros(1, 4, 5)
        ps, pc = tval.total_causal_ce(pad_logits, pad_labels)
        self.assertEqual(pc, 2)
        self.assertAlmostEqual(ps, 2.0 * math.log(5.0), places=5)

        # Zero valid targets and too-short sequences return (0.0, 0) explicitly.
        self.assertEqual(tval.total_causal_ce(logits, torch.full_like(labels, -100)), (0.0, 0))
        self.assertEqual(tval.total_causal_ce(logits[:, :1], labels[:, :1]), (0.0, 0))

    def test_pretrain_dataset_preserves_genuine_end_token_when_pad_equals_eos(self):
        tok = self.tokenizer
        self.assertEqual(tok.pad_token_id, tok.eos_token_id)
        self.assertEqual(tok.pad_token_id, 0)
        val_file = self._path('pre_val.jsonl')
        with open(val_file, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'text': 'short independent text a'}, ensure_ascii=False) + '\n')
            fh.write(json.dumps({'text': 'a much longer independent validation sentence with extra words'},
                                ensure_ascii=False) + '\n')
        ds = tval.build_validation_dataset('pretrain', val_file, tok, max_length=32)
        self.assertEqual(len(ds), 2)
        assigned = []
        for idx in range(len(ds)):
            input_ids, labels = ds[idx]
            self.assertEqual(tuple(input_ids.shape), (32,))
            valid_idx = (labels != -100).nonzero(as_tuple=False).flatten().tolist()
            self.assertTrue(valid_idx)
            self.assertEqual(valid_idx[0], 0)
            self.assertEqual(valid_idx, list(range(len(valid_idx))))
            last = valid_idx[-1]
            # The genuine end token shares id 0 with padding but stays in the labels.
            self.assertEqual(int(labels[last].item()), tok.eos_token_id)
            self.assertEqual(int(input_ids[-1].item()), tok.pad_token_id)
            self.assertTrue(torch.all(labels[last + 1:] == -100))
            assigned.append(len(valid_idx))
        self.assertLess(assigned[0], assigned[1])
        self.assertLess(assigned[0], 32)
        # Zero logits give CE == log(vocab_size) for every valid shifted target, including eos.
        logits = torch.zeros(1, 32, len(tok))
        _s, count = tval.total_causal_ce(logits, ds[0][1].unsqueeze(0))
        self.assertEqual(count, assigned[0] - 1)
        self.assertAlmostEqual(_s, count * math.log(float(len(tok))), delta=1e-3)

    def test_sft_validation_dataset_assistant_only_deterministic_and_end_token(self):
        tok = self.tokenizer
        self.assertEqual(tok.pad_token_id, tok.eos_token_id)
        instruct_file = self._path('instruct_val.jsonl')
        with open(instruct_file, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({
                'instruction': 'Instruct alpha unique question?',
                'response': 'Reply beta unique answer.'}, ensure_ascii=False) + '\n')
            fh.write(json.dumps({
                'instruction': 'Second gamma question?',
                'response': 'Second delta answer.'}, ensure_ascii=False) + '\n')
        ds = tval.build_validation_dataset('full_sft', instruct_file, tok, max_length=128)
        self.assertIsInstance(ds, tval.DeterministicSFTDataset)
        random.seed(1)
        a_ids, a_lab = ds[0]
        random.seed(999)
        for _ in range(7):
            random.random()
        b_ids, b_lab = ds[0]
        self.assertTrue(torch.equal(a_ids, b_ids))
        self.assertTrue(torch.equal(a_lab, b_lab))
        self.assertEqual(tuple(a_ids.shape), (128,))
        lab_ids = a_lab[a_lab != -100]
        self.assertTrue(len(lab_ids) > 0)
        decoded_labels = tok.decode(lab_ids.tolist())
        self.assertIn('Reply beta unique answer.', decoded_labels)
        self.assertIn('<|im_end|>', decoded_labels)
        self.assertNotIn('Instruct alpha', decoded_labels)
        # Every token before the assistant header target is masked; only assistant targets count.
        bos_id = tok(f'{tok.bos_token}assistant\n', add_special_tokens=False).input_ids
        ids_list = a_ids.tolist()
        header_at = next(i for i in range(len(ids_list) - len(bos_id) + 1)
                         if ids_list[i:i + len(bos_id)] == bos_id)
        header_end = header_at + len(bos_id)
        self.assertTrue(torch.all(a_lab[:header_end] == -100))
        self.assertNotEqual(int(a_lab[header_end].item()), -100)
        eos_id = tok('<|im_end|>\n', add_special_tokens=False).input_ids
        valid_idx = (a_lab != -100).nonzero(as_tuple=False).flatten().tolist()
        last = valid_idx[-1]
        self.assertEqual(a_lab[last - len(eos_id) + 1:last + 1].tolist(), eos_id)
        self.assertTrue(torch.all(a_lab[last + 1:] == -100))
        self.assertTrue(torch.all(a_ids[last + 1:] == tok.pad_token_id))

        conv_file = self._path('conv_val.jsonl')
        rows = [
            {'conversations': [
                {'role': 'system', 'content': 'System secret phrase.'},
                {'role': 'user', 'content': 'User gamma question?'},
                {'role': 'assistant', 'content': 'Assistant epsilon reply.'}]},
            {'conversations': [
                {'role': 'user', 'content': 'Second user question?'},
                {'role': 'assistant', 'content': 'Second assistant answer.'}]},
        ]
        with open(conv_file, 'w', encoding='utf-8') as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        cds = tval.build_validation_dataset('full_sft', conv_file, tok, max_length=128)
        random.seed(1)
        c1_ids, c1_lab = cds[0]
        random.seed(999)
        for _ in range(7):
            random.random()
        c2_ids, c2_lab = cds[0]
        self.assertTrue(torch.equal(c1_ids, c2_ids))
        self.assertTrue(torch.equal(c1_lab, c2_lab))
        c_lab_ids = c1_lab[c1_lab != -100]
        c_decoded = tok.decode(c_lab_ids.tolist())
        self.assertIn('Assistant epsilon reply.', c_decoded)
        self.assertNotIn('User gamma', c_decoded)
        self.assertNotIn('System secret', c_decoded)
        # Conversation schema's rendered prompt ends with the chat end sequence; labels stop
        # there and never extend into padding, even though pad id equals the eos id.
        eos_seq = tok('<|im_end|>\n', add_special_tokens=False).input_ids
        c_valid = (c1_lab != -100).nonzero(as_tuple=False).flatten().tolist()
        c_last = c_valid[-1]
        self.assertEqual(c_valid, list(range(c_valid[0], c_last + 1)))
        self.assertEqual(c1_lab[c_last - len(eos_seq) + 1:c_last + 1].tolist(), eos_seq)
        self.assertTrue(torch.all(c1_lab[c_last + 1:] == -100))
        self.assertTrue(torch.all(c1_ids[c_last + 1:] == tok.pad_token_id))
        self.assertEqual(int((c1_lab == -100).sum()), 128 - len(c_valid))
