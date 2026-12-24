"""Deterministic trace assertions for pretrain and SFT training loops."""
import torch

import trainer.train_full_sft as sft_trainer
import trainer.train_pretrain as pre_trainer
from trainer.trainer_utils import get_lr as _real_get_lr
from tests.integration._parity_data import _synthetic_batches
from tests.integration._parity_observers import _clone, _trace_differences
from tests.integration._parity_trace import collect_characterization_trace


class _CharacterizationMixin(object):
    def _event_index(self, events, name, at_fc=None, **fields):
        hits = []
        for i, (ev_fc, ev_name, payload) in enumerate(events):
            if ev_name != name:
                continue
            if at_fc is not None and ev_fc != at_fc:
                continue
            if all(payload.get(k) == v for k, v in fields.items()):
                hits.append(i)
        self.assertEqual(len(hits), 1,
                         'event %s at_fc=%r fields=%r hits=%r' % (name, at_fc, fields, hits))
        return hits[0]

    def _assert_stage_trace(self, trace, stage):
        self.assertEqual(trace['stage'], stage)
        self.assertIsNone(trace['return_value'])
        s = trace['settings']
        self.assertEqual((s['iters'], s['accumulation_steps'], s['save_interval'],
                          s['eval_interval'], s['log_interval'], s['epochs']),
                         (10, 4, 3, 3, 3, 1))
        batches = trace['inputs']['batches']
        self.assertEqual(len(batches), 10)
        expected_lrs = [_real_get_lr(step, 10, 0.01, 0.1) for step in range(1, 11)]

        # LR calculation and parameter-group assignment for every batch.
        self.assertEqual([c['current_step'] for c in trace['get_lr_calls']],
                         list(range(1, 11)))
        self.assertEqual([c['total_steps'] for c in trace['get_lr_calls']], [10] * 10)
        self.assertEqual([c['fc'] for c in trace['get_lr_calls']], list(range(0, 10)))
        self.assertEqual([c['returned'] for c in trace['get_lr_calls']], expected_lrs)
        self.assertEqual([c['warmup_ratio'] for c in trace['get_lr_calls']], [0.1] * 10)

        # Sample order, unchanged labels, per-batch LR/loss, gradient accumulation.
        train_forwards = [e for e in trace['forward_log'] if e['training']]
        eval_forwards = [e for e in trace['forward_log'] if not e['training']]
        self.assertEqual(len(train_forwards), 10)
        self.assertEqual(len(eval_forwards), 6)
        for idx, entry in enumerate(train_forwards):
            step = idx + 1
            self.assertEqual(entry['step'], step)
            self.assertTrue(entry['mode_training'])
            self.assertTrue(torch.equal(entry['input_ids'], batches[idx][0]))
            self.assertTrue(torch.equal(entry['labels'], batches[idx][1]))
            self.assertEqual(entry['param_lrs'], [expected_lrs[idx]])
            self.assertTrue(torch.isfinite(entry['loss']))
            self.assertTrue(torch.isfinite(entry['aux_loss']))
            self.assertGreater(float(entry['aux_loss']), 0.0)
            labels = entry['labels']
            if stage == 'pretrain':
                self.assertTrue(bool((labels[:, :6] != -100).all()))
                self.assertTrue(bool((labels[:, 5] == 15).all()))
                self.assertTrue(bool((labels[:, 6:] == -100).all()))
            else:
                self.assertTrue(bool((labels[:, :2] == -100).all()))
                self.assertTrue(bool((labels[:, 2:5] != -100).all()))
                self.assertTrue(bool((labels[:, 5] == 15).all()))
                self.assertTrue(bool((labels[:, 6:] == -100).all()))
            self.assertTrue(bool((entry['input_ids'][:, 6:] == 15).all()))
        self.assertEqual([bool(e['grads_present_before']) for e in train_forwards],
                         [False, True, True, True, False, True, True, True, False, True])

        # Session batch reporting, counters and boundary/attempt flags.
        batch_calls = trace['session']['batch_calls']
        self.assertEqual([c['step'] for c in batch_calls], list(range(1, 11)))
        log_steps = (3, 6, 9, 10)
        boundary_steps = (4, 8, 10)
        for c in batch_calls:
            step = c['step']
            kw = c['kwargs']
            self.assertEqual((c['epoch'], c['epochs'], c['iters']), (0, 1, 10))
            self.assertEqual(kw['lr'], expected_lrs[step - 1])
            self.assertEqual(kw['boundary'], step in boundary_steps)
            self.assertEqual(kw['log'], step in log_steps)
            self.assertEqual(kw['optimizer_attempt'], step in boundary_steps)
            if step in boundary_steps:
                self.assertIs(kw['update_applied'], True)
            else:
                self.assertIsNone(kw['update_applied'])
            raw = train_forwards[step - 1]
            if step in log_steps:
                self.assertAlmostEqual(kw['loss'], float(raw['loss'] + raw['aux_loss']),
                                       places=5)
                self.assertAlmostEqual(kw['aux_loss'], float(raw['aux_loss']), places=6)
            else:
                self.assertIsNone(kw['loss'])
                self.assertIsNone(kw['aux_loss'])
        self.assertEqual(trace['session']['counters'],
                         {'optimizer_attempts': 3, 'successful_updates': 3})
        self.assertEqual(trace['session']['fail_calls'], [])
        self.assertEqual(trace['optimizer']['step_calls'], 3)
        self.assertEqual(trace['optimizer']['zero_grad_checks'], [
            {'set_to_none': True, 'had_grads': True, 'all_none_after': True}] * 3)
        self.assertEqual(trace['optimizer']['final_param_lrs'], [expected_lrs[-1]])
        self.assertTrue(trace['final']['grads_all_none'])

        # Saves at 4, 8 and 10 (last group is short), verification and context advance.
        save_steps = [4, 8, 10]
        self.assertEqual([x['step'] for x in trace['saves']], save_steps)
        self.assertEqual([x['step'] for x in trace['payloads']], save_steps)
        self.assertEqual([x['position'] for x in trace['saves']],
                         [{'epoch': 0, 'step': st} for st in save_steps])
        self.assertEqual([x['gid'] for x in trace['saves']],
                         ['gid-0-4-1', 'gid-0-8-2', 'gid-0-10-3'])
        self.assertEqual([x['args'] for x in trace['saves']], [[], [], []])
        self.assertEqual([x['kwargs'] for x in trace['saves']], [
            {'allow_new_session': True, 'expected_prev_gid': None,
             'expected_owner_session': None},
            {'allow_new_session': False, 'expected_prev_gid': 'gid-0-4-1',
             'expected_owner_session': None},
            {'allow_new_session': False, 'expected_prev_gid': 'gid-0-8-2',
             'expected_owner_session': None},
        ])
        self.assertEqual([x['session_counters'] for x in trace['payloads']], [
            {'optimizer_attempts': 1, 'successful_updates': 1},
            {'optimizer_attempts': 2, 'successful_updates': 2},
            {'optimizer_attempts': 3, 'successful_updates': 3},
        ])
        self.assertEqual(trace['session']['verified'],
                         [(0, 4, 'gid-0-4-1'), (0, 8, 'gid-0-8-2'),
                          (0, 10, 'gid-0-10-3')])
        for i, payload in enumerate(trace['payloads']):
            step = save_steps[i]
            self.assertEqual((payload['epoch'], payload['step']), (0, step))
            self.assertEqual(payload['resume_data']['epoch'], 0)
            self.assertEqual(payload['resume_data']['step'], step)
            self.assertEqual(payload['resume_data']['wandb_id'], 'tracker-1')
            self.assertEqual(payload['resume_data']['session_counters'],
                             payload['session_counters'])
            self.assertIn('embed.weight', payload['weight_obj'])
            self.assertEqual(payload['weight_obj']['embed.weight'].dtype, torch.float16)
            self.assertIn('embed.weight', payload['resume_data']['model'])
            self.assertEqual(payload['resume_data']['model']['embed.weight'].dtype,
                             torch.float32)
        self.assertEqual(trace['sandbox_paths'], ['w.pth', 'r.pth'] * 3)
        self.assertEqual(trace['resolve_calls'][0]['fc'], 8)
        self.assertEqual(trace['resolve_calls'][0]['committed']['gid'], 'gid-0-8-2')
        self.assertEqual(trace['final']['ctx'], {
            'start_position': (0, 0),
            'committed_position': (0, 10),
            'expected_gid': 'gid-0-10-3',
            'expected_owner': None,
            'allow_new': False,
            'work_attempted': True,
        })
        self.assertEqual(trace['final']['session_counters'],
                         {'optimizer_attempts': 3, 'successful_updates': 3})

        # Validation at 4, 8 and 10 with restored mode/RNG and no stale metrics.
        val_calls = trace['validation_calls']
        self.assertEqual([c['fc'] for c in val_calls], save_steps)
        valid_targets = 15 if stage == 'pretrain' else 12
        for c in val_calls:
            self.assertEqual(c['batch_size'], 2)
            self.assertEqual(c['result']['valid_target_tokens'], valid_targets)
            self.assertEqual(c['result']['samples'], 3)
            self.assertGreater(c['result']['validation_loss'], 0.0)
            self.assertTrue(c['result']['validation_loss'] < float('inf'))
        self.assertEqual([v['status'] for v in trace['session']['validation_statuses']],
                         ['ok', 'ok', 'ok'])
        self.assertEqual([v['loss'] for v in trace['session']['validation_statuses']],
                         [c['result']['validation_loss'] for c in val_calls])
        self.assertTrue(trace['final']['model_training'])
        self.assertEqual(trace['schedule']['next_epoch_save_step_calls'], [
            {'fc': 0, 'start_step': 0, 'save_interval': 3, 'returned': 3}])
        self.assertEqual(trace['schedule']['initial_validation_due_calls'], [
            {'fc': 0, 'completed_step': 0, 'eval_interval': 3, 'returned': 3}])
        self.assertEqual([x['step'] for x in trace['schedule']['validation_due_calls']],
                         save_steps)
        self.assertEqual([x['next_due_in'] for x in trace['schedule']['validation_due_calls']],
                         [3, 6, 9])
        self.assertEqual([x['next_due_out'] for x in trace['schedule']['validation_due_calls']],
                         [6, 9, 12])
        self.assertEqual([x['due'] for x in trace['schedule']['validation_due_calls']],
                         [True, True, True])

        # Logger/tracker cadence and epoch_time normalization.
        msgs = trace['logger_messages']
        self.assertEqual(len(msgs), 7)
        for idx, step in ((0, 3), (2, 6), (4, 9), (5, 10)):
            self.assertTrue(msgs[idx].startswith('Epoch:[1/1](%d/10), loss: ' % step))
            self.assertIn('lr: %.8f' % expected_lrs[step - 1], msgs[idx])
            self.assertIn('epoch_time: <eta>min', msgs[idx])
        for idx, step in ((1, 4), (3, 8), (6, 10)):
            self.assertTrue(msgs[idx].startswith(
                '[VAL] epoch 1/1 batch %d/10: validation_loss: ' % step))
        tracker_logs = trace['tracker_logs']
        self.assertEqual(len(tracker_logs), 7)
        for idx in (0, 2, 4, 5):
            epoch_step = (3, 6, 9, 10)[(0, 2, 4, 5).index(idx)]
            entry = tracker_logs[idx]
            self.assertEqual(sorted(entry), ['aux_loss', 'epoch_time', 'learning_rate',
                                             'logits_loss', 'loss'])
            self.assertEqual(entry['epoch_time'], '<eta>')
            self.assertEqual(entry['learning_rate'], expected_lrs[epoch_step - 1])
            kw = batch_calls[epoch_step - 1]['kwargs']
            self.assertEqual(entry['loss'], kw['loss'])
            self.assertEqual(entry['aux_loss'], kw['aux_loss'])
            self.assertAlmostEqual(entry['logits_loss'] + entry['aux_loss'],
                                   entry['loss'], places=5)
        for idx, val_idx in ((1, 0), (3, 1), (6, 2)):
            self.assertEqual(tracker_logs[idx],
                             {'validation_loss': val_calls[val_idx]['result']['validation_loss']})

        # Ordered session events: polls, one on_batch, pending pause at 8, terminal save.
        events = trace['session']['events']
        poll_events = [e for e in events if e['event'] == 'poll']
        self.assertEqual([e['fc'] for e in poll_events],
                         [0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10])
        self.assertEqual([e['sets_pause'] for e in poll_events],
                         [False, False, False, False, False, False, False, False,
                          False, True, False, False, False])
        on_batch_events = [e for e in events if e['event'] == 'on_batch']
        self.assertEqual([e['step'] for e in on_batch_events], list(range(1, 11)))
        prev_batch_idx = -1
        for step in range(1, 11):
            idx = next(i for i, e in enumerate(events)
                       if e['event'] == 'on_batch' and e['step'] == step)
            polls_before = [e['fc'] for e in events[prev_batch_idx + 1:idx]
                            if e['event'] == 'poll']
            expected_polls = [step - 1] if step not in boundary_steps else [step - 1, step]
            self.assertEqual(polls_before, expected_polls, 'step %d' % step)
            prev_batch_idx = idx
        pending_events = [e for e in events if e['event'] == 'has_pending']
        self.assertEqual([e['fc'] for e in pending_events], [4, 8, 10])
        self.assertEqual([e['names'] for e in pending_events],
                         [['save', 'pause', 'stop']] * 3)
        self.assertEqual([e['result'] for e in pending_events], [[], ['pause'], []])
        verified_events = [e for e in events if e['event'] == 'has_verified_save_at']
        self.assertEqual([e['fc'] for e in verified_events], [4, 8, 10])
        self.assertEqual([e['result'] for e in verified_events], [False, False, False])
        act_events = [e for e in events if e['event'] == 'act_on_boundary_enter']
        self.assertEqual([e['step'] for e in act_events], [4, 8, 10])
        self.assertEqual([e['terminal'] for e in act_events], [False, False, True])
        self.assertEqual([e['pending'] for e in act_events], [[], ['pause'], []])
        self.assertEqual(trace['session']['verify_calls'], [{'fc': 8, 'result': True}])
        self.assertEqual([e for e in events if e['event'] == 'pause_applied'],
                         [{'event': 'pause_applied', 'fc': 8, 'epoch': 0, 'step': 8}])
        self.assertEqual(trace['session']['save_requests'], [
            {'epoch': 0, 'batch': 4, 'gid': 'gid-0-4-1'},
            {'epoch': 0, 'batch': 8, 'gid': 'gid-0-8-2'},
            {'epoch': 0, 'batch': 10},
        ])
        self.assertEqual([e['save_info'] for e in events
                          if e['event'] == 'apply_save_requests'],
                         trace['session']['save_requests'])
        # Validation and pending control action coincide with the save at step 8.
        self.assertLess(events.index(act_events[1]), events.index(next(
            e for e in events if e['event'] == 'verify_call')))
        self.assertLess(events.index(next(e for e in events if e['event'] == 'verify_call')),
                        events.index(next(e for e in events if e['event'] == 'pause_applied')))

        # Global ordered events around the save/validation/pause boundary at step 8.
        gevents = trace['events']
        self.assertLess(self._event_index(gevents, 'session_poll', at_fc=7),
                        self._event_index(gevents, 'get_lr', at_fc=7, current_step=8))
        self.assertLess(self._event_index(gevents, 'get_lr', at_fc=7, current_step=8),
                        self._event_index(gevents, 'forward_train', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'forward_train', at_fc=8, step=8),
                        self._event_index(gevents, 'scaler_scale', at_fc=8))
        self.assertLess(self._event_index(gevents, 'scaler_update', at_fc=8),
                        self._event_index(gevents, 'session_poll', at_fc=8, sets_pause=True))
        self.assertLess(self._event_index(gevents, 'session_poll', at_fc=8, sets_pause=True),
                        self._event_index(gevents, 'session_on_batch', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'session_on_batch', at_fc=8, step=8),
                        self._event_index(gevents, 'session_has_pending', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_has_pending', at_fc=8),
                        self._event_index(gevents, 'session_counters_snapshot', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_counters_snapshot', at_fc=8),
                        self._event_index(gevents, 'make_pair_payloads', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'make_pair_payloads', at_fc=8, step=8),
                        self._event_index(gevents, 'commit_generation', at_fc=8, step=8))
        self.assertLess(self._event_index(gevents, 'commit_generation', at_fc=8, step=8),
                        self._event_index(gevents, 'session_mark_verified_save', at_fc=8,
                                          step=8))
        self.assertLess(self._event_index(gevents, 'session_mark_verified_save', at_fc=8,
                                          step=8),
                        self._event_index(gevents, 'validation_start', at_fc=8))
        self.assertLess(self._event_index(gevents, 'validation_end', at_fc=8),
                        self._event_index(gevents, 'session_set_validation_status', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_set_validation_status', at_fc=8),
                        self._event_index(gevents, 'session_act_on_boundary_enter', at_fc=8,
                                          step=8))
        self.assertLess(self._event_index(gevents, 'session_act_on_boundary_enter', at_fc=8,
                                          step=8),
                        self._event_index(gevents, 'session_verify_call', at_fc=8))
        self.assertLess(self._event_index(gevents, 'session_verify_call', at_fc=8),
                        self._event_index(gevents, 'session_pause_applied', at_fc=8, step=8))

        # Final states are finite FP32/FP64-compatible tensors and deterministic scaler/RNG.
        for key, tensor in trace['final']['model_state_dict'].items():
            self.assertEqual(tensor.dtype, torch.float32, key)
            self.assertTrue(torch.isfinite(tensor).all(), key)
        self.assertTrue(trace['final']['grads_all_none'])
        self.assertEqual(trace['final']['scaler_state_dict'], {})
        self.assertFalse(trace['scaler']['enabled'])
        self.assertIn('torch_cpu', trace['final']['rng_state'])
        self.assertIsInstance(trace['final']['rng_state']['torch_cpu'], torch.Tensor)
        self.assertIn('state', trace['final']['optimizer_state_dict'])

    def test_pretrain_characterization_records_schedule_order_and_state(self):
        trace = collect_characterization_trace(pre_trainer, 'pretrain')
        self._assert_stage_trace(trace, 'pretrain')
        # Deterministic replay of the same frozen fixture.
        again = collect_characterization_trace(pre_trainer, 'pretrain')
        self.assertEqual(_trace_differences(trace, again), [])

    def test_sft_characterization_records_assistant_masks_schedule_and_state(self):
        trace = collect_characterization_trace(sft_trainer, 'full_sft')
        self._assert_stage_trace(trace, 'full_sft')
        again = collect_characterization_trace(sft_trainer, 'full_sft')
        self.assertEqual(_trace_differences(trace, again), [])

    def test_pretrain_and_sft_fixtures_use_distinct_masked_labels(self):
        pre = _synthetic_batches('pretrain')
        sft = _synthetic_batches('full_sft')
        for (p_ids, p_labels), (s_ids, s_labels) in zip(pre, sft):
            self.assertTrue(torch.equal(p_ids, s_ids))
            self.assertFalse(torch.equal(p_labels, s_labels))
            self.assertTrue(bool((p_labels[:, :6] != -100).all()))
            self.assertTrue(bool((p_labels[:, 5] == 15).all()))
            self.assertTrue(bool((p_labels[:, 6:] == -100).all()))
            self.assertTrue(bool((s_labels[:, :2] == -100).all()))
            self.assertTrue(bool((s_labels[:, 2:5] != -100).all()))
            self.assertTrue(bool((s_labels[:, 5] == 15).all()))
            self.assertTrue(bool((s_labels[:, 6:] == -100).all()))
            self.assertTrue(bool((p_ids[:, 6:] == 15).all()))

    def test_trace_comparator_detects_perturbed_scalar_tensor_and_order(self):
        trace = collect_characterization_trace(pre_trainer, 'pretrain')
        self.assertEqual(_trace_differences(trace, _clone(trace)), [])
        bad_scalar = _clone(trace)
        bad_scalar['session']['batch_calls'][2]['kwargs']['lr'] += 0.125
        diffs = _trace_differences(trace, bad_scalar)
        self.assertTrue(any('batch_calls[2].kwargs.lr' in d for d in diffs), diffs)
        bad_tensor = _clone(trace)
        key = sorted(bad_tensor['final']['model_state_dict'])[0]
        changed = bad_tensor['final']['model_state_dict'][key].clone()
        changed.reshape(-1)[0] += 0.5
        bad_tensor['final']['model_state_dict'][key] = changed
        diffs = _trace_differences(trace, bad_tensor)
        self.assertTrue(any('model_state_dict' in d for d in diffs), diffs)
        bad_order = _clone(trace)
        bad_order['forward_log'][0], bad_order['forward_log'][1] = (
            bad_order['forward_log'][1], bad_order['forward_log'][0])
        diffs = _trace_differences(trace, bad_order)
        self.assertTrue(any('forward_log' in d for d in diffs), diffs)
