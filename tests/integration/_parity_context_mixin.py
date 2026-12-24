"""Context and compatibility tests for the explicit TrainingContext."""
import torch

from wameed.training.context import TrainingContext


class _ContextStateMixin(object):
    def test_context_has_explicit_attempt_local_state_only(self):
        import wameed.training.context as ctx_mod
        self.assertFalse(hasattr(ctx_mod, 'torch'))
        self.assertEqual(TrainingContext.STAGES, ('pretrain', 'full_sft'))
        with self.assertRaises(ValueError):
            TrainingContext('unknown')

        session = object()
        tensor = torch.zeros(1)
        meta = {'session_id': 'sessA'}
        a = TrainingContext('pretrain', session=session, val_dataset=tensor,
                            weight_path='w.pth', resume_path='r.pth', run_meta=meta)
        b = TrainingContext('full_sft')
        self.assertFalse(hasattr(a, '__dict__'))
        self.assertIs(a.session, session)
        self.assertIs(a.val_dataset, tensor)
        self.assertIs(a.run_meta, meta)
        self.assertFalse(a.work_attempted)
        self.assertIsNone(a.committed_position)
        self.assertIsNone(a.expected_gid)
        self.assertIsNone(a.expected_owner)
        self.assertFalse(a.allow_new)
        self.assertEqual(a.start_position, (0, 0))
        self.assertFalse(a.should_publish(True))

        a.initialize(start_epoch=2, start_step=7,
                     committed_position={'epoch': 2, 'step': 7},
                     expected_gid='g0', expected_owner='sessA', allow_new=True)
        self.assertEqual(a.start_position, (2, 7))
        self.assertEqual(a.committed_position, (2, 7))
        with self.assertRaises(RuntimeError):
            a.initialize()

        kwargs = a.publication_kwargs()
        self.assertEqual(kwargs, {
            'allow_new_session': True,
            'expected_prev_gid': 'g0',
            'expected_owner_session': 'sessA',
        })
        kwargs['expected_prev_gid'] = 'mutated'
        self.assertEqual(a.expected_gid, 'g0')

        with self.assertRaises(ValueError):
            a.record_commit('', epoch=0, step=0)
        with self.assertRaises(ValueError):
            a.record_commit('g1', epoch=-1, step=0)
        self.assertEqual(a.expected_gid, 'g0')
        self.assertEqual(a.committed_position, (2, 7))

        a.note_optimizer_attempt()
        self.assertTrue(a.work_attempted)
        self.assertTrue(a.should_publish(True))
        self.assertFalse(a.should_publish(False))
        a.record_commit('g1', epoch=3, step=9)
        self.assertEqual(a.expected_gid, 'g1')
        self.assertIsNone(a.expected_owner)
        self.assertFalse(a.allow_new)
        self.assertEqual(a.committed_position, (3, 9))

        self.assertEqual(b.start_position, (0, 0))
        self.assertFalse(b.work_attempted)
        self.assertEqual(b.publication_kwargs(), {
            'allow_new_session': False,
            'expected_prev_gid': None,
            'expected_owner_session': None,
        })
        with self.assertRaises(ValueError):
            b.initialize(start_epoch=True)
