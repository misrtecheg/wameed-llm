"""Pause, stop, acknowledgement and shutdown lifecycle tests."""
import itertools
import os
import signal
import threading
import time

import trainer.session_manager as sm  # noqa: E402


class _LifecycleMixin:
    def test_pause_blocks_at_safe_boundary_heartbeats_and_resumes_in_memory(self):
        s = self.new_session()
        s.FULL_HEARTBEAT_INTERVAL = 0.05
        s.mark_verified_save(0, 1, 'gid1')
        self.put('pause', 'req-pause')
        # Prompt acceptance is durable immediately; the pause acts only at the boundary.
        s.poll_requests()
        accepted = self.ack('req-pause')
        self.assertEqual(accepted['status'], 'accepted')
        self.assertEqual(s.state, 'running')
        self.assertEqual([p['command'] for p in s.status['pending_requests']], ['pause'])

        calls = []
        result = {}

        def boundary():
            result['r'] = s.act_on_boundary(
                0, 2, 2, 4,
                verify_fn=lambda: calls.append(1) or True)

        t = threading.Thread(target=boundary)
        t.daemon = True
        t.start()
        try:
            deadline = time.monotonic() + 5.0
            ack = None
            while time.monotonic() < deadline:
                if s.state == 'paused':
                    ack = self.ack('req-pause')
                    if isinstance(ack, dict) and ack.get('status') == 'applied':
                        break
                time.sleep(0.01)
            self.assertEqual(s.state, 'paused')
            self.assertEqual(ack['status'], 'applied')
            self.assertEqual(ack['epoch'], 0)
            self.assertEqual(ack['batch'], 2)
            self.assertEqual(calls, [1])
            self.assertEqual(s.status['last_verified_save']['gid'], 'gid1')
            self.assertEqual(s.status['batch'], 0)
            st1 = sm.read_json(os.path.join(self.rdir, 'status.json'))
            self.assertEqual(st1['state'], 'paused')
            # Heartbeat continues while paused; training progress and counters stay frozen.
            if 'paused_at' in st1:
                self.assertTrue(st1['paused_at'])
            old_update = st1['last_status_update']
            time.sleep(0.20)
            st2 = sm.read_json(os.path.join(self.rdir, 'status.json'))
            self.assertEqual(st2['state'], 'paused')
            self.assertEqual(st2['batch'], st1['batch'])
            self.assertEqual(st2['global_completed_batches'], st1['global_completed_batches'])
            self.assertEqual(st2['optimizer_attempts'], st1['optimizer_attempts'])
            self.assertNotEqual(st2['last_status_update'], old_update)
            # Resume while paused continues the same session object in memory.
            self.put('resume', 'req-resume')
        finally:
            t.join(timeout=10.0)
        self.assertFalse(t.is_alive(), 'pause did not resume in memory')
        self.assertEqual(result.get('r'), 'continue')
        self.assertEqual(s.state, 'running')
        self.assertEqual(self.ack('req-resume')['status'], 'applied')
        self.assertNotIn('paused_at', s.status)
        self.assertEqual(calls, [1])

    def test_stop_precedence_coalesces_saves_and_verifies_once(self):
        s = self.new_session()
        # A stop supersedes an unapplied pause; the coalesced save/pause/stop needs one verify.
        self.put('pause', 'req-pause')
        self.put('stop', 'req-stop')
        self.put('save', 'req-save')
        # poll_requests processes sorted request files: ensure pause is pending first.
        # Recreate with explicit ordering-independent assertion of the final semantics.
        s.poll_requests()
        pending_cmds = {r['command'] for r in s._pending.values()}
        self.assertIn('stop', pending_cmds)
        self.assertIn('save', pending_cmds)
        if self.ack('req-pause') is not None:
            self.assertEqual(self.ack('req-pause')['status'], 'rejected')
            self.assertIn('stop takes precedence', self.ack('req-pause')['reason'])
        calls = []
        with self.assertRaises(sm.StopTraining) as cm:
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: calls.append(1) or True)
        self.assertEqual(calls, [1])
        self.assertEqual(cm.exception.reason, 'stop requested')
        # Applied stop is exposed only after finish_stopped releases writer ownership.
        stop_ack = self.ack('req-stop')
        save_ack = self.ack('req-save')
        self.assertEqual(stop_ack['status'], 'accepted')
        self.assertNotEqual(stop_ack['status'], 'applied')
        self.assertEqual(save_ack['status'], 'applied')
        self.assertEqual(save_ack['save'], {'epoch': 0, 'batch': 2})
        self.assertEqual(s.state, 'stopped')
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['pending_requests'], [])
        self.assertEqual(st['last_transition']['command'], 'stop')
        self.assertEqual(st['last_transition']['attempt_id'], self.att)
        s.finish_stopped()
        stop_ack = self.ack('req-stop')
        self.assertEqual(stop_ack['status'], 'applied')
        self.assertEqual(stop_ack['batch'], 2)

    def test_last_batch_race_terminal_completion_beats_pending_pause(self):
        s = self.new_session()
        self.put('pause', 'req-pause')
        self.put('save', 'req-save')
        s.poll_requests()
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        # At the terminal boundary completion takes precedence over a pending pause.
        self.assertEqual(s.act_on_boundary(1, 4, 2, 4, verify_fn=lambda: True, terminal=True),
                         'complete')
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        self.assertEqual(self.ack('req-save')['status'], 'applied')
        s.finish_completed({'weight_path': 'w', 'published': True})
        self.assertEqual(self.ack('req-pause')['status'], 'rejected')
        self.assertIn('plan completed at terminal boundary', self.ack('req-pause')['reason'])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'completed')
        self.assertTrue(st['published_completion'])
        self.assertEqual(st['pending_requests'], [])

    def test_terminal_boundary_rejects_pending_stop_without_publication_claim(self):
        s = self.new_session()
        self.put('stop', 'req-stop')
        s.poll_requests()
        self.assertEqual(s.act_on_boundary(1, 4, 2, 4, verify_fn=lambda: True, terminal=True),
                         'complete')
        s.finish_completed({'weight_path': 'w', 'published': True})
        ack = self.ack('req-stop')
        self.assertEqual(ack['status'], 'rejected')
        self.assertIn('plan completed at terminal boundary', ack['reason'])

    def test_failed_save_preserves_prior_generation_and_exposes_error(self):
        s = self.new_session()
        s.mark_verified_save(0, 1, 'good-gid')
        self.put('save', 'req-save')
        self.put('pause', 'req-pause')
        s.poll_requests()
        # A verification failure aborts the pause and never confirms a save.
        with self.assertRaises(sm.SessionError) as cm:
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: (_ for _ in ()).throw(RuntimeError('disk full')))
        self.assertEqual(cm.exception.code, 10)
        for rid in ('req-save', 'req-pause'):
            ack = self.ack(rid)
            self.assertEqual(ack['status'], 'error', ack)
            self.assertIn('disk full', ack['reason'])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'failed')
        self.assertIn('disk full', st['error'])
        self.assertEqual(st['last_verified_save']['gid'], 'good-gid')
        self.assertEqual(st['pending_requests'], [])
        # A second wrapper error must not hide the original failure reason.
        s.record_failure(RuntimeError('wrapper'))
        st2 = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st2['state'], 'failed')
        self.assertIn('disk full', st2['error'])

    def test_verify_false_refuses_pause_confirmation(self):
        s = self.new_session()
        s.mark_verified_save(0, 1, 'older-good')
        self.put('pause', 'req-pause')
        s.poll_requests()
        with self.assertRaises(sm.SessionError) as cm:
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: False)
        self.assertEqual(cm.exception.code, 10)
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        s.record_failure(cm.exception)
        ack = self.ack('req-pause')
        self.assertNotEqual(ack['status'], 'applied')
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'failed')
        self.assertEqual(st['last_verified_save']['gid'], 'older-good')

    def test_stop_while_paused_confirms_and_exits(self):
        s = self.new_session()
        s.state = 'paused'
        s.status['state'] = 'paused'
        s.status['paused_at'] = sm.utc_now_iso()
        self.put('stop', 'req-stop', while_at='paused')
        with self.assertRaises(sm.StopTraining) as cm:
            s._wait_while_paused(0, 2, verify_fn=lambda: True)
        self.assertEqual(cm.exception.reason, 'stop while paused')
        ack = self.ack('req-stop')
        self.assertEqual(ack['status'], 'accepted')
        self.assertNotEqual(ack['status'], 'applied')
        self.assertEqual(s.state, 'stopped')
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'stopped')
        self.assertFalse(st['published_completion'])
        s.finish_stopped()
        ack = self.ack('req-stop')
        self.assertEqual(ack['status'], 'applied')
        self.assertEqual(ack.get('while'), 'paused')
        self.assertEqual(ack['batch'], 2)

    def test_pause_and_resume_acks_follow_persisted_state(self):
        s = self.new_session()
        self.put('pause', 'req-pause')
        s.poll_requests()
        # Acceptance never carries applied before the boundary transition exists.
        self.assertEqual(self.ack('req-pause')['status'], 'accepted')
        observed = []
        real_write_ack = sm.write_ack

        def spy(run_dir, request_id, command, target_attempt, status, reason='', **fields):
            if status == 'applied':
                disk = sm.read_json(os.path.join(self.rdir, 'status.json'), {}) or {}
                observed.append((request_id, command, s.state, disk.get('state'),
                                 disk.get('attempt_id'), disk.get('last_transition')))
            return real_write_ack(run_dir, request_id, command, target_attempt, status,
                                  reason, **fields)

        s._wait_while_paused = lambda *a, **k: 'resume'
        sm.write_ack = spy
        try:
            self.assertEqual(s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: True), 'continue')
        finally:
            sm.write_ack = real_write_ack
        self.assertEqual(len(observed), 1, observed)
        _rid, cmd, mem, disk_state, disk_att, trans = observed[0]
        self.assertEqual(cmd, 'pause')
        self.assertEqual(mem, 'paused')
        self.assertEqual(disk_state, 'paused')
        self.assertEqual(disk_att, self.att)
        self.assertEqual(trans['command'], 'pause')
        self.assertEqual(trans['attempt_id'], self.att)

        # Reverse in-memory transition: resume acknowledgement only after running is persisted.
        s.state = 'paused'
        s.status['state'] = 'paused'
        s.status['paused_at'] = sm.utc_now_iso()
        s._flush(force=True, derived=True)
        self.put('resume', 'req-resume')
        observed = []
        sm.write_ack = spy
        try:
            self.assertEqual(sm.ManagedSession._wait_while_paused(
                s, 0, 2, verify_fn=lambda: True), 'resume')
        finally:
            sm.write_ack = real_write_ack
        self.assertEqual(len(observed), 1, observed)
        _rid, cmd, mem, disk_state, disk_att, trans = observed[0]
        self.assertEqual(cmd, 'resume')
        self.assertEqual(mem, 'running')
        self.assertEqual(disk_state, 'running')
        self.assertEqual(trans['command'], 'resume')
        self.assertEqual(trans['attempt_id'], self.att)

    def test_stop_ack_waits_for_writer_release_and_immediate_restart_can_acquire(self):
        s = self.new_session()
        self.assertTrue(s.lock.acquire())
        try:
            self.put('stop', 'req-stop')
            s.poll_requests()
            with self.assertRaises(sm.StopTraining):
                s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: True)
            lock_path = os.path.join(self.rdir, 'writer.lock')
            self.assertEqual(self.ack('req-stop')['status'], 'accepted')
            self.assertFalse(sm.lock_probe(lock_path), 'lock must still be owned by the stopping writer')
            s.finish_stopped()
            self.assertEqual(self.ack('req-stop')['status'], 'applied')
            self.assertTrue(sm.lock_probe(lock_path))
            probe = sm.RunLock(lock_path)
            self.assertTrue(probe.acquire())
            probe.release()
            writer = sm.read_json(os.path.join(self.rdir, 'writer.json'))
            self.assertTrue(writer.get('released'))
        finally:
            s.release()

    def test_stop_survives_sixty_four_saves_and_unread_requests_not_pruned(self):
        s = self.new_session()
        s.mark_verified_save(0, 2, 'gid1')
        base = time.time() - 1000.0
        stop_path = os.path.join(self.rdir, 'control', 'requests', 'req-stop.json')
        self.put('stop', 'req-stop')
        os.utime(stop_path, (base, base))
        for i in range(64):
            rid = 'save-%02d' % i
            self.put('save', rid)
            path = os.path.join(self.rdir, 'control', 'requests', rid + '.json')
            os.utime(path, (base + i + 1, base + i + 1))
        self.assertTrue(os.path.isfile(stop_path), 'unread stop request was pruned')
        self.assertEqual(len(os.listdir(os.path.join(self.rdir, 'control', 'requests'))), 65)
        s.poll_requests()
        self.assertEqual(self.ack('req-stop')['status'], 'accepted')
        self.assertEqual(len(s.has_pending('save')), 64)
        calls = []
        with self.assertRaises(sm.StopTraining):
            s.act_on_boundary(0, 2, 2, 4, verify_fn=lambda: calls.append(1) or True)
        self.assertEqual(calls, [1])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(st['pending_requests'], [])
        self.assertEqual(st['last_transition']['command'], 'stop')
        self.assertEqual(len(st['last_transition']['save_request_ids']), 64)
        self.assertEqual(st['last_save']['gid'], 'gid1')
        self.assertEqual(st['last_verified_save']['gid'], 'gid1')
        for i in range(64):
            ack = self.ack('save-%02d' % i)
            self.assertEqual(ack['status'], 'applied')
            self.assertEqual(ack['save'], {'epoch': 0, 'batch': 2})
        self.assertEqual(self.ack('req-stop')['status'], 'accepted')
        s.finish_stopped()
        stop_ack = self.ack('req-stop')
        self.assertEqual(stop_ack['status'], 'applied')
        self.assertEqual(stop_ack['batch'], 2)

    def test_paused_save_resume_stop_before_one_poll_stop_wins_all_orderings(self):
        for idx, order in enumerate(itertools.permutations(('save', 'resume', 'stop'))):
            runs = os.path.join(self.tmp, 'perm%d' % idx)
            rid, rdir, _ = sm.create_run(runs, {'stage': 'pretrain'}, run_id='perm')
            s = sm.ManagedSession(rdir, rid, 'att-P', 'pretrain')
            s.begin_training(2, 4, 0, 0, processed_total=0)
            s.state = 'paused'
            s.status['state'] = 'paused'
            s.status['paused_at'] = sm.utc_now_iso()
            s._paused_at = time.monotonic()
            s.mark_verified_save(0, 2, 'gid-P')
            ids = {}
            for pos, cmd in enumerate(order):
                ids[cmd] = 'r%d-%s' % (pos, cmd)
                sm.create_request(rdir, rid, cmd, 'att-P', request_id=ids[cmd])
            calls = []
            with self.assertRaises(sm.StopTraining) as cm:
                s._wait_while_paused(0, 2, verify_fn=lambda: calls.append(1) or True)
            self.assertEqual(cm.exception.reason, 'stop while paused', order)
            self.assertEqual(calls, [1], order)
            save_ack = sm.read_ack(rdir, ids['save'])
            resume_ack = sm.read_ack(rdir, ids['resume'])
            stop_ack = sm.read_ack(rdir, ids['stop'])
            self.assertEqual(save_ack['status'], 'applied', (order, save_ack))
            self.assertEqual(save_ack['save'], {'epoch': 0, 'batch': 2, 'reused': True})
            self.assertEqual(resume_ack['status'], 'rejected', (order, resume_ack))
            self.assertIn('stop takes precedence over resume', resume_ack['reason'])
            self.assertEqual(stop_ack['status'], 'accepted', (order, stop_ack))
            s.finish_stopped()
            stop_ack = sm.read_ack(rdir, ids['stop'])
            self.assertEqual(stop_ack['status'], 'applied', (order, stop_ack))
            self.assertEqual(stop_ack.get('while'), 'paused')
            st = sm.read_json(os.path.join(rdir, 'status.json'))
            self.assertEqual(st['state'], 'stopped')
            self.assertEqual(st['pending_requests'], [])
            self.assertEqual(st['pending_request'], None)
            self.assertEqual(st['last_verified_save']['gid'], 'gid-P')
            self.assertEqual(st['last_save']['attempt_id'], 'att-P')
            self.assertEqual(st['last_save']['request_ids'], [ids['save']])
            self.assertEqual(st['last_save']['gid'], 'gid-P')
            tr = st['last_transition']
            self.assertEqual(tr['command'], 'stop')
            self.assertEqual(tr['attempt_id'], 'att-P')
            self.assertEqual(tr['while'], 'paused')
            self.assertEqual(tr['gid'], 'gid-P')
            self.assertIn(ids['save'], tr['save_request_ids'])
            self.assertIn(ids['resume'], tr['rejected_request_ids'])
            for cmd in ('save', 'resume', 'stop'):
                self.assertIn(sm.read_ack(rdir, ids[cmd])['status'],
                              sm.TERMINAL_ACK_STATUSES)

    def test_request_arriving_at_shutdown_is_settled_not_left_pending(self):
        # Completion shutdown settles a never-polled request explicitly.
        s = self.new_session()
        self.put('save', 'late-complete')
        s.finish_completed({'weight_path': 'w', 'published': True})
        ack = self.ack('late-complete')
        self.assertEqual(ack['status'], 'rejected')
        self.assertIn('plan completed', ack['reason'])
        st = sm.read_json(os.path.join(self.rdir, 'status.json'))
        self.assertEqual(st['state'], 'completed')
        self.assertEqual(st['pending_requests'], [])
        with self.assertRaises(sm.SessionError) as cm:
            self.put('save', 'after-complete')
        self.assertEqual(cm.exception.code, 2)

        # Stopped shutdown settles unread requests.
        r2, d2, _ = sm.create_run(os.path.join(self.tmp, 'sd-stop'), {'stage': 'pretrain'}, run_id='sd2')
        s2 = sm.ManagedSession(d2, r2, 'att-S', 'pretrain')
        s2.begin_training(2, 4, 0, 0, processed_total=0)
        sm.create_request(d2, r2, 'pause', 'att-S', request_id='late-stop')
        s2.finish_stopped()
        ack2 = sm.read_ack(d2, 'late-stop')
        self.assertEqual(ack2['status'], 'rejected')
        self.assertIn('run stopped', ack2['reason'])
        st2 = sm.read_json(os.path.join(d2, 'status.json'))
        self.assertEqual(st2['state'], 'stopped')
        self.assertEqual(st2['pending_requests'], [])

        # Failure shutdown (record_failure and fail_save) settles unread requests as error.
        r3, d3, _ = sm.create_run(os.path.join(self.tmp, 'sd-fail'), {'stage': 'pretrain'}, run_id='sd3')
        s3 = sm.ManagedSession(d3, r3, 'att-F', 'pretrain')
        s3.begin_training(2, 4, 0, 0, processed_total=0)
        sm.create_request(d3, r3, 'save', 'att-F', request_id='late-fail')
        s3.record_failure(RuntimeError('boom'))
        ack3 = sm.read_ack(d3, 'late-fail')
        self.assertEqual(ack3['status'], 'error')
        self.assertIn('boom', ack3['reason'])
        st3 = sm.read_json(os.path.join(d3, 'status.json'))
        self.assertEqual(st3['state'], 'failed')
        self.assertEqual(st3['pending_requests'], [])

        r4, d4, _ = sm.create_run(os.path.join(self.tmp, 'sd-savefail'), {'stage': 'pretrain'}, run_id='sd4')
        s4 = sm.ManagedSession(d4, r4, 'att-G', 'pretrain')
        s4.begin_training(2, 4, 0, 0, processed_total=0)
        sm.create_request(d4, r4, 'save', 'att-G', request_id='late-savefail')
        s4.fail_save(RuntimeError('disk fail'))
        ack4 = sm.read_ack(d4, 'late-savefail')
        self.assertEqual(ack4['status'], 'error')
        self.assertIn('disk fail', ack4['reason'])
        st4 = sm.read_json(os.path.join(d4, 'status.json'))
        self.assertEqual(st4['state'], 'failed')
        self.assertEqual(st4['pending_requests'], [])
