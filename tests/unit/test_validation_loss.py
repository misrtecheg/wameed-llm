"""Unit regressions for optional independent validation arithmetic and settings."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.unit._validation_unit_base import _ValidationUnitBase
from tests.unit._validation_datasets import _ValidationDatasetsMixin
from tests.unit._validation_schedules import _ValidationSchedulesMixin
from tests.unit._validation_identity import _ValidationIdentityMixin


class P4ValidationUnitTests(
        _ValidationUnitBase, _ValidationDatasetsMixin, _ValidationSchedulesMixin,
        _ValidationIdentityMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
