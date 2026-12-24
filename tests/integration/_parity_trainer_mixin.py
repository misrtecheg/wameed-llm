"""Trainer parity tests for repeated in-process contexts and failed saves."""
from tests.integration._parity_stubs import (
    TRAINERS, _FakeSession, _make_ctx, _run_loop,
)


class _TrainerParityMixin(object):
    def test_two_independent_invocations_in_one_process(self):
        for mod in TRAINERS:
            self.assertFalse(hasattr(mod, 'DID_WORK'))
            self.assertFalse(hasattr(mod, 'COMMIT_CTX'))
            session_a = _FakeSession()
            ctx_a = _make_ctx(mod, session=session_a, allow_new=True)
            calls_a = _run_loop(mod, ctx=ctx_a, iters=1, interval=1, session=session_a)
            self.assertEqual(len(calls_a), 1)
            self.assertEqual(calls_a[0]['kwargs'], {
                'allow_new_session': True,
                'expected_prev_gid': None,
                'expected_owner_session': None,
            })
            self.assertTrue(ctx_a.work_attempted)
            self.assertEqual(ctx_a.expected_gid, 'g_0_1_1')
            self.assertIsNone(ctx_a.expected_owner)
            self.assertFalse(ctx_a.allow_new)
            self.assertEqual(ctx_a.committed_position, (0, 1))

            session_b = _FakeSession()
            ctx_b = _make_ctx(mod, start_step=1, session=session_b,
                              committed_position=(0, 1),
                              expected_gid='g_0_1_1', expected_owner=None, allow_new=False)
            calls_b = _run_loop(mod, ctx=ctx_b, start_step=1, iters=2,
                                interval=1, session=session_b)
            self.assertEqual(len(calls_b), 1)
            self.assertEqual(calls_b[0]['step'], 2)
            self.assertEqual(calls_b[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': 'g_0_1_1',
                'expected_owner_session': None,
            })
            self.assertEqual(ctx_b.expected_gid, 'g_0_2_1')
            self.assertEqual(ctx_b.committed_position, (0, 2))
            # The first invocation's context did not change with the second.
            self.assertEqual(ctx_a.expected_gid, 'g_0_1_1')
            self.assertEqual(ctx_a.committed_position, (0, 1))
            self.assertEqual(mod.session, None)
            self.assertEqual(mod.val_ds, None)
            self.assertFalse(hasattr(mod, 'DID_WORK'))
            self.assertFalse(hasattr(mod, 'COMMIT_CTX'))

    def test_failed_save_keeps_previous_expectations_then_retry_after_commit(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session, committed_position=(0, 0),
                            expected_gid='gprev', expected_owner='sessA', allow_new=False)
            calls = []
            boom = RuntimeError('simulated save failure')

            def fail_commit(record):
                raise boom

            with self.assertRaises(RuntimeError) as cm:
                _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session,
                          calls=calls, commit_impl=fail_commit)
            self.assertIs(cm.exception, boom)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': 'gprev',
                'expected_owner_session': 'sessA',
            })
            self.assertEqual(session.fail_calls, [('RuntimeError', 0, 1)])
            self.assertTrue(ctx.work_attempted)
            self.assertEqual(ctx.expected_gid, 'gprev')
            self.assertEqual(ctx.expected_owner, 'sessA')
            self.assertFalse(ctx.allow_new)
            self.assertEqual(ctx.committed_position, (0, 0))
            self.assertEqual(ctx.publication_kwargs(), {
                'allow_new_session': False,
                'expected_prev_gid': 'gprev',
                'expected_owner_session': 'sessA',
            })
            self.assertEqual(session.counters, {
                'optimizer_attempts': 1, 'successful_updates': 1})
            self.assertEqual(calls[0]['session_counters'], {
                'optimizer_attempts': 1, 'successful_updates': 1})

            session2 = _FakeSession()
            ctx2 = _make_ctx(mod, session=session2, committed_position=(0, 0),
                             expected_gid='gprev', expected_owner='sessA', allow_new=False)
            calls2 = []
            _run_loop(mod, ctx=ctx2, iters=1, interval=1, session=session2, calls=calls2)
            self.assertEqual(len(calls2), 1)
            self.assertEqual(calls2[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': 'gprev',
                'expected_owner_session': 'sessA',
            })
            new_gid = calls2[0]['gid']
            self.assertEqual(ctx2.expected_gid, new_gid)
            self.assertIsNone(ctx2.expected_owner)
            self.assertFalse(ctx2.allow_new)
            self.assertEqual(ctx2.committed_position, (0, 1))
            self.assertEqual(session2.fail_calls, [])
            self.assertEqual(session2.verified, [(0, 1, new_gid)])

    def test_each_successful_commit_advances_context(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session, allow_new=True)
            calls = []
            _run_loop(mod, ctx=ctx, iters=3, interval=1, session=session, calls=calls)
            self.assertEqual([c['step'] for c in calls], [1, 2, 3])
            self.assertEqual([c['kwargs'] for c in calls], [
                {'allow_new_session': True, 'expected_prev_gid': None,
                 'expected_owner_session': None},
                {'allow_new_session': False, 'expected_prev_gid': 'g_0_1_1',
                 'expected_owner_session': None},
                {'allow_new_session': False, 'expected_prev_gid': 'g_0_2_2',
                 'expected_owner_session': None},
            ])
            self.assertEqual([c['gid'] for c in calls],
                             ['g_0_1_1', 'g_0_2_2', 'g_0_3_3'])
            self.assertEqual(ctx.expected_gid, 'g_0_3_3')
            self.assertIsNone(ctx.expected_owner)
            self.assertFalse(ctx.allow_new)
            self.assertEqual(ctx.committed_position, (0, 3))
            self.assertTrue(ctx.work_attempted)
            self.assertTrue(ctx.should_publish(True))
            self.assertFalse(ctx.should_publish(False))
            self.assertEqual(session.verified, [
                (0, 1, 'g_0_1_1'), (0, 2, 'g_0_2_2'), (0, 3, 'g_0_3_3')])

    def test_scaler_skip_marks_attempt_without_applied_update(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session)
            calls = []
            _run_loop(mod, ctx=ctx, iters=1, interval=1, session=session,
                      calls=calls, scaler_enabled=True, scaler_skip=True)
            self.assertTrue(ctx.work_attempted)
            self.assertEqual(len(session.batch_calls), 1)
            kw = session.batch_calls[0][2]
            self.assertTrue(kw['optimizer_attempt'])
            self.assertIs(kw['update_applied'], False)
            self.assertEqual(session.counters, {
                'optimizer_attempts': 1, 'successful_updates': 0})
            self.assertEqual(calls[0]['session_counters'], {
                'optimizer_attempts': 1, 'successful_updates': 0})
            self.assertEqual(ctx.expected_gid, 'g_0_1_1')
            for attr in ('optimizer_attempts', 'successful_updates',
                         'counters', 'counters_snapshot'):
                self.assertFalse(hasattr(ctx, attr))

    def test_old_train_epoch_signature_remains_compatible(self):
        for mod in TRAINERS:
            session = _FakeSession()
            calls = []
            _run_loop(mod, pass_ctx=False, iters=1, interval=1,
                      session=session, calls=calls)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['kwargs'], {
                'allow_new_session': False,
                'expected_prev_gid': None,
                'expected_owner_session': None,
            })
            self.assertEqual(session.counters, {
                'optimizer_attempts': 1, 'successful_updates': 1})
            self.assertEqual(calls[0]['session_counters'], session.counters)
            self.assertFalse(hasattr(mod, 'DID_WORK'))
            self.assertFalse(hasattr(mod, 'COMMIT_CTX'))

    def test_terminal_resume_context_does_no_work_and_publishes_nothing(self):
        for mod in TRAINERS:
            session = _FakeSession()
            ctx = _make_ctx(mod, session=session, start_epoch=1, start_step=1,
                            committed_position=(1, 1), expected_gid='gterm',
                            expected_owner='sessA', allow_new=False)
            self.assertFalse(ctx.work_attempted)
            self.assertFalse(ctx.should_publish(True))
            self.assertEqual(ctx.publication_kwargs(), {
                'allow_new_session': False,
                'expected_prev_gid': 'gterm',
                'expected_owner_session': 'sessA',
            })
            calls = []
            # No remaining batches: the loop body never runs, no commit or publication occurs.
            _run_loop(mod, ctx=ctx, start_step=1, iters=1, epoch=1,
                      interval=1, epochs=2, session=session, calls=calls)
            self.assertEqual(calls, [])
            self.assertEqual(session.verified, [])
            self.assertEqual(session.counters, {
                'optimizer_attempts': 0, 'successful_updates': 0})
            self.assertFalse(ctx.work_attempted)
            self.assertFalse(ctx.should_publish(True))
            self.assertEqual(ctx.start_position, (1, 1))
            self.assertEqual(ctx.committed_position, (1, 1))
            self.assertEqual(ctx.expected_gid, 'gterm')
