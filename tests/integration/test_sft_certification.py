"""SFT base certification and refusal tests that run the real trainer entrypoints."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration._sft_base_certification_mixin import _SftBaseCertificationMixin  # noqa: E402
from tests.integration._sft_base_integration_base import _SftIntegrationBase  # noqa: E402
from tests.integration._sft_base_refusal_mixin import _SftBaseRefusalMixin  # noqa: E402


class SftIntegration(
        _SftIntegrationBase, _SftBaseCertificationMixin, _SftBaseRefusalMixin,
        unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
