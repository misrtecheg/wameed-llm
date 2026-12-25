"""Attempt-bound session metric rows and append-only metrics.jsonl writing."""
import json

from wameed.runtime.sessions import state

EVENT_VALIDATION = 'validation'
EVENT_VERIFIED_SAVE = 'verified_save'
EVENT_COMPLETED = 'completed'


class AttemptMetrics:
    """Build and append metric rows bound to one run attempt."""

    def __init__(self, path, run_id, attempt_id, stage):
        self.path = path
        self.run_id = run_id
        self.attempt_id = attempt_id
        self.stage = stage

    @staticmethod
    def validation_extra(loss, validation_status):
        return {'event': EVENT_VALIDATION, 'validation_loss': float(loss),
                'validation_status': validation_status}

    @staticmethod
    def verified_save_extra(gid):
        return {'event': EVENT_VERIFIED_SAVE, 'gid': gid}

    @staticmethod
    def completed_extra():
        return {'event': EVENT_COMPLETED}

    def build_row(self, status, losses, elapsed, extra=None):
        row = {
            'schema': state.METRIC_SCHEMA, 'run_id': self.run_id,
            'attempt_id': self.attempt_id, 'stage': self.stage,
            'time': state.utc_now_iso(),
            'epoch': status.get('epoch'), 'batch': status.get('batch'),
            'global_completed_batches': status.get('global_completed_batches'),
            'durable_completed_batches': status.get('durable_completed_batches'),
            'remaining_batches': status.get('remaining_batches'),
            'optimizer_attempts': status.get('optimizer_attempts'),
            'successful_updates': status.get('successful_updates'),
            'training_loss': losses.get('training_loss'),
            'aux_loss': losses.get('aux_loss'),
            'lr': losses.get('lr'),
            'active_elapsed_seconds': round(elapsed, 3),
        }
        if extra:
            row.update(extra)
        return row

    def append(self, status, losses, elapsed, extra=None):
        row = self.build_row(status, losses, elapsed, extra=extra)
        try:
            with open(self.path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
                fh.flush()
        except OSError:
            pass
        return row
