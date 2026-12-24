"""Compatibility runner for managed-session control tests."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.unit.test_session_control import P4ControlTests  # noqa: E402


if __name__ == '__main__':
    unittest.main(verbosity=2)
