"""Compatibility wrapper for the moved P3 runtime resolution and client tests."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration.test_clients import ApiNoPortTests, PromptAndConsumerTests  # noqa: E402
from tests.unit.test_runtime_resolution import ResolutionTests, TerminationTests  # noqa: E402


if __name__ == '__main__':
    unittest.main(verbosity=2)
