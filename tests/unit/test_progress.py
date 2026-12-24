"""P4.2 focused tests: progress bars, durable vs completed counters, timing and stale markers."""
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import trainer.session_manager as sm  # noqa: E402


class _AsciiStream:
    encoding = 'ascii'

    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)

    def flush(self):
        pass


class _PlainStream:
    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)

    def flush(self):
        pass


class P4ProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_progress_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_progress_numbers_exact_spec_example(self):
        p = sm.ManagedSession.progress_numbers(3, 975, 6, 1250)
        self.assertEqual(p['epoch'], 4)
        self.assertEqual(p['epochs'], 6)
        self.assertEqual(p['batch'], 975)
        self.assertEqual(p['iters_per_epoch'], 1250)
        self.assertEqual(p['global_completed_batches'], 4725)
        self.assertEqual(p['total_batches'], 7500)
        self.assertEqual(p['remaining_batches'], 2775)
        self.assertEqual(p['overall_percent'], 63.0)
        self.assertEqual(p['epoch_percent'], 78.0)

    def test_render_progress_two_bars_and_all_required_fields(self):
        status = {
            'run_id': 'run-ui', 'stage': 'pretrain', 'state': 'running',
            'attempt_id': 'att-1', 'epoch': 4, 'epochs': 6, 'batch': 975,
            'iters_per_epoch': 1250, 'global_completed_batches': 4725,
            'total_batches': 7500, 'remaining_batches': 2775,
            'overall_percent': 63.0, 'epoch_percent': 78.0,
            'optimizer_attempts': 2400, 'successful_updates': 2397,
            'training_loss': 1.2345, 'aux_loss': 0.0123, 'lr': 0.0003,
            'validation_loss': None, 'validation_status': 'pending first evaluation',
            'last_verified_save': {'epoch': 3, 'batch': 875,
                                   'time': '2026-12-23T00:00:00Z', 'gid': 'abc123'},
            'durable_completed_batches': 4625, 'published_completion': False,
            'last_status_update': '2026-12-23T00:00:05Z', 'stale': False,
            'throughput_batches_per_sec': 12.5, 'active_elapsed_seconds': 378.0,
            'eta_text': '222s', 'pending_request': {'command': 'save', 'request_id': 'r1'},
        }
        text = sm.ManagedSession.render_progress(status)
        lines = text.splitlines()
        # Two bars: overall plan and current epoch.
        self.assertTrue(lines[1].startswith('overall ['))
        self.assertTrue(lines[2].startswith('epoch   ['))
        self.assertEqual(lines[1].count('['), 1)
        self.assertEqual(lines[2].count('['), 1)
        for expected in (
                'run run-ui', 'stage pretrain', 'state running',
                '63.0%', '4725/7500 completed', '2775 remaining',
                '78.0%', 'epoch 4/6 batch 975/1250',
                'optimizer attempts 2400', 'successful updates 2397',
                'loss 1.2345', 'aux_loss 0.0123', 'lr 0.0003',
                'pending first evaluation',
                'durable save 3/875 @ 2026-12-23T00:00:00Z',
                'durable completed 4625', 'published_completion False',
                'last status 2026-12-23T00:00:05Z', 'throughput 12.5',
                'active 378.0s', 'ETA 222s', 'pending request save (r1)'):
            self.assertIn(expected, text, expected)
        # Validation loss is shown only when a real value is available.
        numeric = sm.ManagedSession.render_progress(dict(status, validation_loss=2.5))
        self.assertIn('validation_loss 2.5', numeric)
        self.assertNotIn('validation_loss 2.5', text)
        # Bars reflect 63% and 78% filled widths.
        self.assertIn('[' + '#' * 19 + '-' * 11 + ']', lines[1])
        self.assertIn('[' + '#' * 23 + '-' * 7 + ']', lines[2])

    def test_safe_print_handles_ascii_redirect_and_non_ascii(self):
        stream = _AsciiStream()
        sm.safe_print('مرحبا run-1 [##--] 100%\n', stream)
        rendered = ''.join(stream.parts)
        self.assertIn('run-1 [##--] 100%', rendered)
        self.assertTrue(rendered.isascii())
        # A plain stream without encoding attribute still must not raise.
        fallback = _PlainStream()
        sm.safe_print('done', fallback)
        self.assertIn('done', ''.join(fallback.parts))

    def test_counters_skipped_update_pause_time_and_resume_no_double_count(self):
        rdir = os.path.join(self.tmp, 'run-prog')
        os.makedirs(rdir)
        s1 = sm.ManagedSession(rdir, 'run-prog', 'att-1', 'pretrain')
        s1.begin_training(6, 1250, 0, 0, processed_total=0)
        # Unknown ETA until enough observations/time exist.
        d0 = s1._derived()
        self.assertIsNone(d0['eta_seconds'])
        self.assertEqual(d0['eta_text'], 'unknown')
        self.assertIsNone(d0['throughput_batches_per_sec'])
        s1.on_batch(0, 1, 6, 1250, loss=2.0, aux_loss=0.1, lr=1e-4,
                    optimizer_attempt=False, update_applied=None, boundary=False)
        self.assertEqual(s1.status['processed_batches_total'], 1)
        self.assertEqual(s1.status['optimizer_attempts'], 0)
        self.assertEqual(s1.status['successful_updates'], 0)
        # An optimizer attempt whose scaler update was skipped must not count as applied.
        s1.on_batch(0, 2, 6, 1250, loss=1.9, aux_loss=0.1, lr=1e-4,
                    optimizer_attempt=True, update_applied=False, boundary=True)
        self.assertEqual(s1.status['optimizer_attempts'], 1)
        self.assertEqual(s1.status['successful_updates'], 0)
        self.assertEqual(s1.status['processed_batches_total'], 2)
        s1.on_batch(0, 3, 6, 1250, loss=1.8, aux_loss=0.1, lr=1e-4,
                    optimizer_attempt=True, update_applied=True, boundary=True)
        self.assertEqual(s1.status['optimizer_attempts'], 2)
        self.assertEqual(s1.status['successful_updates'], 1)
        self.assertEqual(s1.status['processed_batches_total'], 3)
        self.assertEqual(s1.status['global_completed_batches'], 3)
        self.assertEqual(s1.status['remaining_batches'], 7497)
        self.assertFalse(s1.status['published_completion'])
        self.assertNotEqual(s1.status['durable_completed_batches'],
                            s1.status['global_completed_batches'])
        # Monotonic timing excludes paused wall time.
        s1._active_offset = 0.0
        s1._active_started = time.monotonic() - 0.30
        s1._freeze_pause()
        e_paused = s1.active_elapsed()
        self.assertGreaterEqual(e_paused, 0.25)
        time.sleep(0.15)
        self.assertEqual(s1.active_elapsed(), e_paused)
        s1._resume_paused_clock()
        time.sleep(0.10)
        e_resumed = s1.active_elapsed()
        self.assertGreaterEqual(e_resumed, e_paused + 0.05)
        self.assertLess(e_resumed, e_paused + 0.30)
        # Throughput/ETA become available after enough observations; ETA covers remaining.
        s1._active_offset = 0.0
        s1._active_started = time.monotonic() - 1.0
        d1 = s1._derived()
        self.assertAlmostEqual(d1['throughput_batches_per_sec'], 3.0, delta=0.5)
        self.assertAlmostEqual(d1['eta_seconds'], 7497 / d1['throughput_batches_per_sec'], delta=200.0)
        self.assertTrue(d1['eta_text'].endswith('s'))

        # Fresh-process resume at the durable checkpoint: counts start from durable position,
        # never adding abandoned/old processed counters on top.
        s2 = sm.ManagedSession(rdir, 'run-prog', 'att-2', 'pretrain')
        old = dict(s1.status)
        old.update({'state': 'interrupted', 'processed_batches_total': 9999,
                    'processed_batches_this_attempt': 5000})
        s2.status = old
        s2._active_offset = 20.0
        s2.state = 'starting'
        s2.begin_training(6, 1250, 3, 975, resume_position=(3, 975), resume_gid='gidA',
                          processed_total=3 * 1250 + 975)
        self.assertEqual(s2.status['epoch'], 4)
        self.assertEqual(s2.status['batch'], 975)
        self.assertEqual(s2.status['global_completed_batches'], 4725)
        self.assertEqual(s2.status['remaining_batches'], 2775)
        self.assertEqual(s2.status['processed_batches_total'], 4725)
        self.assertEqual(s2.status['processed_batches_this_attempt'], 0)
        self.assertEqual(s2.status['last_verified_save']['epoch'], 3)
        self.assertEqual(s2.status['last_verified_save']['batch'], 975)
        self.assertEqual(s2.status['last_verified_save']['gid'], 'gidA')
        self.assertEqual(s2.status['overall_percent'], 63.0)
        self.assertEqual(s2.status['epoch_percent'], 78.0)
        s2.on_batch(3, 976, 6, 1250, loss=1.7, aux_loss=0.1, lr=1e-4,
                    optimizer_attempt=True, update_applied=True, boundary=True)
        self.assertEqual(s2.status['processed_batches_total'], 4726)
        self.assertEqual(s2.status['processed_batches_this_attempt'], 1)
        self.assertEqual(s2.status['global_completed_batches'], 4726)
        self.assertEqual(s2.status['remaining_batches'], 2774)

    def test_stale_is_informational_only(self):
        rdir = os.path.join(self.tmp, 'run-stale')
        os.makedirs(rdir)
        s = sm.ManagedSession(rdir, 'run-stale', 'att-1', 'pretrain')
        s.begin_training(6, 1250, 0, 0, processed_total=0)
        s.state = 'running'
        s.status['state'] = 'running'
        s.status['last_status_update_unix'] = time.time() - sm.ManagedSession.STALE_THRESHOLD - 5.0
        d = s._derived()
        self.assertTrue(d['stale'])
        # Derived staleness never changes the confirmed state or infers exit/crash.
        self.assertEqual(s.state, 'running')
        self.assertEqual(s.status['state'], 'running')
        text = sm.ManagedSession.render_progress(dict(s.status, **d))
        self.assertIn('stale True', text)
        self.assertIn('state running', text)


if __name__ == '__main__':
    unittest.main(verbosity=2)
