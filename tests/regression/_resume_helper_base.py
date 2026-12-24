"""Valid checkpoint helper shared by the P1 resume state and generation tests."""
import torch

from tests.fixtures.p1_support import _meta, tu


class _ResumeHelperBase(object):
    def _valid_ckp(self, **over):
        """A VALID terminal checkpoint for _meta(): epoch=0, step=iters=3, optimizer update
        count consistent with the saved position, matching model tensors."""
        m = over.pop('run_meta', None) or _meta()
        epoch = over.pop('epoch', 0)
        step = over.pop('step', m['iters_per_epoch'])
        attempts = tu.expected_update_attempts(epoch, m['iters_per_epoch'], m['accumulation_steps'], step)
        ckp = {'model': {'w': torch.ones(4)},
               'optimizer': {'state': {'0': {'step': torch.tensor(attempts)}},
                             'param_groups': [{'lr': m['learning_rate']}]},
               'epoch': epoch, 'step': step, 'world_size': 1, 'scaler': None, 'run_meta': m}
        ckp.update(over)
        return ckp

    def _mk_ckp(self, d, **over):
        return self._valid_ckp(**over)
