"""Focused P5.2 Item 4 parity tests for the explicit TrainingContext.

The protected trainers run with tiny CPU stubs so the real train_epoch control flow,
session callbacks and commit arguments are exercised without training a model. No real
out/, checkpoints/ or runs/ files are touched and no network is used.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import unittest

from tests.integration._parity_context_mixin import _ContextStateMixin
from tests.integration._parity_characterization_mixin import _CharacterizationMixin
from tests.integration._parity_engine_mixin import _EngineForwardingMixin, _SaveReuseMixin
from tests.integration._parity_trainer_mixin import _TrainerParityMixin


class ContextStateTests(_ContextStateMixin, unittest.TestCase):
    pass


class TrainerParityTests(_TrainerParityMixin, unittest.TestCase):
    pass


class CharacterizationTests(_CharacterizationMixin, unittest.TestCase):
    pass


class SaveReuseTests(_SaveReuseMixin, unittest.TestCase):
    pass


class EngineForwardingTests(_EngineForwardingMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
