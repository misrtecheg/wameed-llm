"""Shared batch loop that drives pretraining and full SFT.

The engine owns one real batch iterator. It receives the strategy, attempt-local
context, effective plan, active collaborators and existing services explicitly,
performs no module namespace lookups, keeps no mutable global state and imports
nothing from trainer, model, dataset, scripts, runtime.sessions, evaluation,
serving or export.
"""

import time

from wameed.training.optimization import accumulate_and_step, set_learning_rate


class TrainingEngine:
    """Drive one training epoch through the shared batch loop."""

    def __init__(self, *, strategy, context, plan, model, optimizer, scaler, autocast,
                 session, validation_dataset, weight_path, resume_path, run_meta,
                 get_lr, logger, is_main_process, assert_within_sandbox,
                 make_pair_payloads, commit_generation, resolve_committed,
                 resume_error, next_epoch_save_step, initial_validation_due,
                 validation_due, evaluate_validation, is_safe_boundary, now):
        self.strategy = strategy
        self.ctx = context
        self.plan = plan
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.autocast = autocast
        self.session = session
        self.validation_dataset = validation_dataset
        self.weight_path = weight_path
        self.resume_path = resume_path
        self.run_meta = run_meta
        self.get_lr = get_lr
        self.logger = logger
        self.is_main_process = is_main_process
        self.assert_within_sandbox = assert_within_sandbox
        self.make_pair_payloads = make_pair_payloads
        self.commit_generation = commit_generation
        self.resolve_committed = resolve_committed
        self.resume_error = resume_error
        self.next_epoch_save_step = next_epoch_save_step
        self.initial_validation_due = initial_validation_due
        self.validation_due = validation_due
        self.evaluate_validation = evaluate_validation
        self.is_safe_boundary = is_safe_boundary
        self.now = now

    def run(self, epoch, loader, iters, start_step=0, wandb=None):
        args = self.plan
        ctx = self.ctx
        work_session = self.session
        val_dataset = self.validation_dataset
        start_time = self.now()
        next_save = self.next_epoch_save_step(start_step, args.save_interval)
        next_eval = self.initial_validation_due(start_step, args.eval_interval)
        for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
            if work_session is not None:
                work_session.poll_requests()
            input_ids = input_ids.to(args.device)
            labels = labels.to(args.device)
            lr = self.get_lr(epoch * iters + step, args.epochs * iters,
                             args.learning_rate, args.warmup_ratio)
            set_learning_rate(self.optimizer, lr)
            # One safe-boundary decision per batch for optimization and later dispatch.
            safe = self.is_safe_boundary(step, iters, args.accumulation_steps)

            with self.autocast:
                res = self.model(input_ids, labels=labels)
                loss = res.loss + res.aux_loss
                loss = loss / args.accumulation_steps

            optimizer_attempt, update_applied = accumulate_and_step(
                self.model, self.optimizer, self.scaler, loss, boundary=safe,
                grad_clip=args.grad_clip, ctx=ctx)

            is_log = (step % args.log_interval == 0) or (step == iters)
            current_loss = None
            current_aux_loss = None
            if is_log:
                spend_time = self.now() - start_time
                current_loss = loss.item() * args.accumulation_steps
                current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
                current_logits_loss = current_loss - current_aux_loss
                current_lr = self.optimizer.param_groups[-1]['lr']
                eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
                self.logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
                if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

            # Save only at an accumulation-safe boundary; a save REQUESTED mid-accumulation is
            # coalesced to the next such boundary, and the final partial group is always kept.
            if work_session is not None and safe:
                work_session.poll_requests()
            if work_session is not None:
                work_session.on_batch(epoch, step, args.epochs, iters,
                                      loss=current_loss, aux_loss=current_aux_loss, lr=lr,
                                      optimizer_attempt=optimizer_attempt,
                                      update_applied=update_applied, boundary=safe, log=is_log)
            save_info = {'epoch': int(epoch), 'batch': int(step)}
            if safe:
                next_save = self._handle_save(epoch, step, iters, save_info, next_save, wandb)

            if safe and val_dataset is not None:
                next_eval = self._handle_validation(epoch, step, iters, next_eval, wandb)

            if safe and work_session is not None:
                self._dispatch_boundary(epoch, step, iters, save_info)

            del input_ids, labels, res, loss

    def _handle_save(self, epoch, step, iters, save_info, next_save, wandb):
        args = self.plan
        work_session = self.session
        if work_session is not None:
            pending_before = work_session.has_pending('save', 'pause', 'stop')
            periodic_due = (step >= next_save or step == iters)
            if periodic_due or pending_before:
                try:
                    if work_session.has_verified_save_at(epoch, step):
                        save_info['reused'] = True
                    else:
                        self.model.eval()
                        self.assert_within_sandbox(self.weight_path)
                        self.assert_within_sandbox(self.resume_path)
                        weight_obj, resume_data = self.make_pair_payloads(
                            self.model, self.optimizer, self.scaler, epoch, step,
                            self.run_meta, wandb=wandb,
                            session_counters=work_session.counters_snapshot())
                        new_gid, _new_ref = self.commit_generation(
                            self.weight_path, self.resume_path, weight_obj, resume_data,
                            **self.ctx.publication_kwargs())
                        self.ctx.record_commit(new_gid, epoch=epoch, step=step)
                        self.model.train()
                        work_session.mark_verified_save(epoch, step, new_gid)
                        save_info['gid'] = new_gid
                        while next_save <= step:
                            next_save += args.save_interval
                except Exception as exc:
                    try:
                        self.model.train()
                    except Exception:
                        pass
                    work_session.fail_save(exc, epoch, step)
                    raise
        elif self.is_main_process() and (step >= next_save or step == iters):
            self.model.eval()
            self.assert_within_sandbox(self.weight_path)
            self.assert_within_sandbox(self.resume_path)
            weight_obj, resume_data = self.make_pair_payloads(
                self.model, self.optimizer, self.scaler, epoch, step,
                self.run_meta, wandb=wandb)
            new_gid, _new_ref = self.commit_generation(
                self.weight_path, self.resume_path, weight_obj, resume_data,
                **self.ctx.publication_kwargs())
            self.ctx.record_commit(new_gid, epoch=epoch, step=step)
            self.model.train()
            while next_save <= step:
                next_save += args.save_interval
        return next_save

    def _handle_validation(self, epoch, step, iters, next_eval, wandb):
        args = self.plan
        eval_due, next_eval = self.validation_due(
            epoch, step, args.epochs, iters, args.accumulation_steps,
            args.eval_interval, next_eval)
        if eval_due:
            vres = self.evaluate_validation(
                self.model, self.validation_dataset, args.device, args.batch_size)
            self.logger(f'[VAL] epoch {epoch + 1}/{args.epochs} batch {step}/{iters}: validation_loss: {vres["validation_loss"]:.6f} valid_targets: {vres["valid_target_tokens"]}')
            if self.session is not None:
                self.session.set_validation_status('ok', vres['validation_loss'])
            if wandb:
                wandb.log({'validation_loss': vres['validation_loss']})
        return next_eval

    def _verify_boundary(self, epoch, step):
        ctx = self.ctx
        _w, _r, _ref = self.resolve_committed(self.weight_path, self.resume_path)
        if not isinstance(_ref, dict) or _ref.get('gid') != ctx.expected_gid:
            raise self.resume_error(10,
                '[SESSION] committed generation does not match the verified save / الجيل لا يطابق الحفظ الموثّق')
        pos = _ref.get('position')
        if not isinstance(pos, dict) or pos.get('epoch') != int(epoch) or pos.get('step') != int(step):
            raise self.resume_error(10,
                '[SESSION] committed position does not match the safe boundary / موضع الجيل لا يطابق')
        if ctx.committed_position is not None and ctx.committed_position != (int(epoch), int(step)):
            raise self.resume_error(10,
                '[SESSION] context position does not match the safe boundary / موضع السياق لا يطابق')
        return True

    def _dispatch_boundary(self, epoch, step, iters, save_info):
        args = self.plan
        terminal = (epoch == args.epochs - 1 and step == iters)
        self.session.act_on_boundary(
            epoch, step, args.epochs, iters,
            verify_fn=lambda _e=epoch, _s=step: self._verify_boundary(_e, _s),
            terminal=terminal)
        if not terminal:
            self.session.apply_save_requests(save_info)
