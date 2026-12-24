"""Shared gradient-accumulation and optimizer-step operations for training loops.

The caller owns the model, optimizer, scaler, learning-rate schedule and the single
accumulation-safe boundary decision for each batch. No trainer, session, model or
dataset code is imported here.
"""

import torch


def set_learning_rate(optimizer, lr):
    """Apply lr to every optimizer parameter group."""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def accumulate_and_step(model, optimizer, scaler, loss, *, boundary, grad_clip, ctx):
    """Backpropagate the scaled loss and apply one optimizer attempt at a safe boundary.

    Returns (optimizer_attempt, update_applied). Non-boundary batches only accumulate
    gradients and return (False, None). A boundary batch unscales, clips, steps and
    updates the scaler in the existing order, clears gradients with set_to_none=True,
    detects a skipped scaler step and records one optimizer attempt on ctx.
    """
    scaler.scale(loss).backward()
    if not boundary:
        return False, None
    scale_before = scaler.get_scale() if scaler.is_enabled() else None
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    # A skipped scaler step (overflow) must never be counted as an applied update.
    update_applied = True if scale_before is None else (scaler.get_scale() >= scale_before)
    ctx.note_optimizer_attempt()
    return True, update_applied
