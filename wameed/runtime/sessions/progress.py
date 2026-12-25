"""Progress positions, active-time accounting, rates, ETA and rendering helpers.

Pure calculations with an explicit clock; the session coordinator owns the
mutable status fields and passes their current values in.  Terminal rendering
is returned as plain text for the CLI boundary to print.
"""
import time

from wameed.runtime.sessions import state


def progress_numbers(epoch_index, step, epochs, iters):
    epochs, iters = int(epochs), int(iters)
    total = epochs * iters
    global_completed = int(epoch_index) * iters + int(step)
    remaining = max(total - global_completed, 0)
    overall = round(100.0 * global_completed / total, 1) if total else 0.0
    epoch_pct = round(100.0 * int(step) / iters, 1) if iters else 0.0
    return {
        'epoch': int(epoch_index) + 1, 'epochs': epochs,
        'batch': int(step), 'iters_per_epoch': iters,
        'total_batches': total, 'global_completed_batches': global_completed,
        'remaining_batches': remaining,
        'overall_percent': overall, 'epoch_percent': epoch_pct,
    }


def global_position(epoch, step, iters):
    return int(epoch) * int(iters) + int(step)


def active_elapsed(active_offset, active_started, paused_at, state_name, clock=None):
    clock = clock or time
    if active_started is None:
        return active_offset
    if state_name == 'paused' and paused_at is not None:
        return active_offset + max(0.0, paused_at - active_started)
    return active_offset + max(0.0, clock.monotonic() - active_started)


def freeze_active(active_offset, active_started, paused_at, state_name, clock=None):
    clock = clock or time
    if active_started is not None:
        active_offset = active_elapsed(active_offset, active_started, paused_at,
                                       state_name, clock)
    active_started = clock.monotonic() if state_name != 'paused' else None
    return active_offset, active_started


def freeze_pause(active_offset, active_started, clock=None):
    clock = clock or time
    if active_started is not None:
        active_offset += max(0.0, clock.monotonic() - active_started)
    return active_offset, clock.monotonic()


def resume_paused_clock(clock=None):
    clock = clock or time
    return clock.monotonic()


def begin_fields(epochs, iters, start_epoch, start_step, resume_position, status,
                 counters=None, processed_total=None):
    """Compute initial progress and counter fields without double counting restarts."""
    plan_epochs, plan_iters = int(epochs), int(iters)
    total = plan_epochs * plan_iters
    start_epoch, start_step = int(start_epoch), int(start_step)
    durable_epoch, durable_step = (resume_position if resume_position
                                   else (start_epoch, start_step))
    last_save_global = global_position(durable_epoch, durable_step, plan_iters)
    initial_global = global_position(start_epoch, start_step, plan_iters)
    attempts = int(status.get('optimizer_attempts') or 0)
    updates = int(status.get('successful_updates') or 0)
    if isinstance(counters, dict):
        for key in ('optimizer_attempts', 'successful_updates'):
            val = counters.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                if key == 'optimizer_attempts':
                    attempts = val
                else:
                    updates = val
    if processed_total is None:
        processed_total = int(status.get('processed_batches_total') or 0)
    return {
        'plan_epochs': plan_epochs, 'plan_iters': plan_iters,
        'durable_position': (int(durable_epoch), int(durable_step)),
        'last_save_pos': (int(durable_epoch), int(durable_step)) if resume_position else None,
        'last_save_global': last_save_global,
        'status_fields': {
            'epochs': plan_epochs, 'iters_per_epoch': plan_iters,
            'total_batches': total, 'epoch': start_epoch + 1, 'batch': start_step,
            'global_completed_batches': initial_global,
            'durable_completed_batches': last_save_global,
            'remaining_batches': max(total - initial_global, 0),
            'optimizer_attempts': attempts,
            'successful_updates': updates,
            'processed_batches_total': processed_total,
            'processed_batches_this_attempt': 0,
        },
    }


def apply_batch_fields(status, epoch, step, epochs, iters, optimizer_attempt=None,
                       update_applied=None):
    """Return updated counters and positions for one processed batch."""
    fields = {}
    if optimizer_attempt:
        fields['optimizer_attempts'] = int(status.get('optimizer_attempts') or 0) + 1
    if update_applied is True:
        fields['successful_updates'] = int(status.get('successful_updates') or 0) + 1
    prog = progress_numbers(epoch, step, epochs, iters)
    fields.update({
        'epoch': prog['epoch'], 'epochs': prog['epochs'],
        'batch': prog['batch'], 'iters_per_epoch': prog['iters_per_epoch'],
        'total_batches': prog['total_batches'],
        'global_completed_batches': prog['global_completed_batches'],
        'remaining_batches': prog['remaining_batches'],
        'processed_batches_total': int(status.get('processed_batches_total') or 0) + 1,
        'processed_batches_this_attempt': int(status.get('processed_batches_this_attempt') or 0) + 1,
    })
    return fields


def derived_fields(status, state_name, active_offset, active_started, paused_at,
                   plan_epochs, plan_iters, stale_threshold, clock=None):
    clock = clock or time
    epochs = plan_epochs or int(status.get('epochs') or 0)
    iters = plan_iters or int(status.get('iters_per_epoch') or 0)
    epoch_idx = int(status.get('epoch') or 1) - 1
    step = int(status.get('batch') or 0)
    if epochs > 0 and iters > 0:
        prog = progress_numbers(max(epoch_idx, 0), step, epochs, iters)
    else:
        prog = {
            'total_batches': int(status.get('total_batches') or 0),
            'global_completed_batches': int(status.get('global_completed_batches') or 0),
            'remaining_batches': int(status.get('remaining_batches') or 0),
            'overall_percent': 0.0, 'epoch_percent': 0.0,
        }
    elapsed = active_elapsed(active_offset, active_started, paused_at, state_name, clock)
    processed_total = int(status.get('processed_batches_total') or 0)
    rate = None
    if processed_total >= 2 and elapsed >= 0.05:
        rate = processed_total / elapsed
    remaining = int(prog.get('remaining_batches') or 0)
    eta = (remaining / rate) if (rate and rate > 0) else None
    wall = clock.time()
    return {
        'overall_percent': prog.get('overall_percent'),
        'epoch_percent': prog.get('epoch_percent'),
        'total_batches': prog.get('total_batches'),
        'global_completed_batches': prog.get('global_completed_batches'),
        'remaining_batches': remaining,
        'active_elapsed_seconds': round(elapsed, 3),
        'throughput_batches_per_sec': round(rate, 4) if rate else None,
        'eta_seconds': round(eta, 2) if eta is not None else None,
        'eta_text': ('unknown' if eta is None else '%ds' % int(round(eta))),
        'last_status_update': status.get('last_status_update'),
        'last_status_update_unix': status.get('last_status_update_unix'),
        'last_status_age_seconds': round(wall - float(status.get('last_status_update_unix') or wall), 3),
        'stale': (state_name in state.ACTIVE_STATES and
                  wall - float(status.get('last_status_update_unix') or wall) >
                  stale_threshold),
    }


def bar(fraction, width=30):
    fraction = max(0.0, min(1.0, float(fraction)))
    filled = int(round(fraction * width))
    return '[' + ('#' * filled) + ('-' * (width - filled)) + ']'


def render_progress(status):
    """Two progress bars and confirmed state, safe for UTF-8 or redirected output."""
    def pct(v):
        return float(v or 0.0)
    prog = progress_numbers(int(status.get('epoch') or 1) - 1,
                            int(status.get('batch') or 0),
                            int(status.get('epochs') or 0),
                            int(status.get('iters_per_epoch') or 0)) \
        if status.get('epochs') and status.get('iters_per_epoch') else {}
    overall_frac = pct(prog.get('overall_percent', status.get('overall_percent'))) / 100.0
    epoch_frac = pct(prog.get('epoch_percent', status.get('epoch_percent'))) / 100.0
    save = status.get('last_verified_save') or {}
    save_pos = '%s/%s @ %s' % (save.get('epoch'), save.get('batch'), save.get('time')) \
        if save else 'none'
    val = status.get('validation_loss')
    val_text = ('%.4f' % val) if isinstance(val, (int, float)) else \
        ('unavailable' if 'unavailable' in str(status.get('validation_status', '')) else
         str(status.get('validation_status') or 'unavailable'))
    lines = [
        'run %s | stage %s | state %s' % (status.get('run_id'), status.get('stage'),
                                          status.get('state')),
        'overall %s %5.1f%%  %s/%s completed  %s remaining' % (
            bar(overall_frac), pct(prog.get('overall_percent')), prog.get('global_completed_batches'),
            prog.get('total_batches'), prog.get('remaining_batches')),
        'epoch   %s %5.1f%%  epoch %s/%s batch %s/%s' % (
            bar(epoch_frac), pct(prog.get('epoch_percent')), status.get('epoch'),
            status.get('epochs'), status.get('batch'), status.get('iters_per_epoch')),
        'attempt %s | optimizer attempts %s | successful updates %s' % (
            status.get('attempt_id'), status.get('optimizer_attempts'), status.get('successful_updates')),
        'loss %s | aux_loss %s | lr %s | validation_loss %s' % (
            status.get('training_loss'), status.get('aux_loss'), status.get('lr'), val_text),
        'durable save %s | durable completed %s | published_completion %s' % (
            save_pos, status.get('durable_completed_batches'),
            bool(status.get('published_completion'))),
        'last status %s | stale %s | throughput %s | active %ss | ETA %s' % (
            status.get('last_status_update'), bool(status.get('stale')),
            status.get('throughput_batches_per_sec'), status.get('active_elapsed_seconds'),
            status.get('eta_text', 'unknown')),
    ]
    if status.get('pending_request'):
        pr = status['pending_request']
        lines.append('pending request %s (%s)' % (pr.get('command'), pr.get('request_id')))
    if status.get('error'):
        lines.append('error %s' % status['error'])
    return '\n'.join(lines)
