"""Compatibility runner for managed-session lifecycle tests."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration.test_managed_sessions import P4SessionTests  # noqa: E402


if __name__ == '__main__':
    unittest.main(verbosity=2)
