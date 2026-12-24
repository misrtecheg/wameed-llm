"""Resume state, completion certification and pretrain resume integrity tests (P1)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.regression._resume_certification_mixin import _ResumeCertificationMixin  # noqa: E402
from tests.regression._resume_generation_mixin import _ResumeGenerationMixin  # noqa: E402
from tests.regression._resume_helper_base import _ResumeHelperBase  # noqa: E402
from tests.regression._resume_pretrain_base import _ResumePretrainBase  # noqa: E402
from tests.regression._resume_pretrain_certification_mixin import (  # noqa: E402
    _ResumePretrainCertificationMixin,
)
from tests.regression._resume_pretrain_refusal_mixin import _ResumePretrainRefusalMixin  # noqa: E402
from tests.regression._resume_runner_mixin import _ResumeRunnerMixin  # noqa: E402
from tests.regression._resume_state_mixin import _ResumeStateMixin  # noqa: E402
from tests.regression._resume_tokenizer_mixin import _ResumeTokenizerMixin  # noqa: E402


class HelperUnit(
        _ResumeHelperBase, _ResumeStateMixin, _ResumeCertificationMixin,
        _ResumeGenerationMixin, _ResumeTokenizerMixin, _ResumeRunnerMixin,
        unittest.TestCase):
    pass


class PretrainIntegration(
        _ResumePretrainBase, _ResumePretrainCertificationMixin,
        _ResumePretrainRefusalMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
