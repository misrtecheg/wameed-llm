"""Compatibility wrapper for the moved P4 recovery and save schedule tests."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration.test_recovery import ReferenceCoherenceTests, RefusalIntegrationTests  # noqa: E402
from tests.unit.test_schedules import SaveScheduleTests  # noqa: E402


if __name__ == '__main__':
    loader = unittest.TestLoader()
    only = os.environ.get('P4_ONLY')
    if only:
        suite = loader.loadTestsFromTestCase(getattr(sys.modules[__name__], only))
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
