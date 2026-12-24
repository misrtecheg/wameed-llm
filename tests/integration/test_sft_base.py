"""Strategy contract and entry-point refusal checks for the P5.2 training strategies.

Run directly:

    python tests/integration/test_sft_base.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration._sft_base_contract_mixin import _SftBaseContractMixin  # noqa: E402
from tests.integration._sft_base_entrypoint_mixin import _SftBaseEntrypointMixin  # noqa: E402


class StrategyContractTests(_SftBaseContractMixin, unittest.TestCase):
    pass


class EntrypointStrategyTests(_SftBaseEntrypointMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
