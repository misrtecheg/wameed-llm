"""Compatibility wrapper for the moved P4 validation loss and integration tests."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration.test_validation import P4ValidationIntegrationTests  # noqa: E402
from tests.unit.test_validation_loss import P4ValidationUnitTests  # noqa: E402


if __name__ == '__main__':
    unittest.main(verbosity=2)
