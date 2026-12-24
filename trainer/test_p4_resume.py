"""Compatibility wrapper for the moved managed resume and resume state tests."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration.test_managed_resume import P4ResumeIntegrationTests  # noqa: E402
from tests.unit.test_resume_state import P4ResumeUnitTests  # noqa: E402


if __name__ == '__main__':
    unittest.main(verbosity=2)
