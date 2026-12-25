"""Resume state, completion certification and pretrain resume integrity tests (P1, review corrections)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.fixtures.review_corrections_support import (  # noqa: E402
    finish_review_root,
    make_review_root,
    snapshot_real_dirs,
)
import tests.regression._review_item3_mixin as _review_item3_mixin  # noqa: E402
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


class Item3ResumeStateTests(_review_item3_mixin._Item3ResumeStateMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_snap = snapshot_real_dirs()
        cls._review_tmp_root = make_review_root('.corr_tmp_resume_integrity_')
        _review_item3_mixin.TMP_ROOT = cls._review_tmp_root
        try:
            super().setUpClass()
        except BaseException:
            _review_item3_mixin.TMP_ROOT = None
            finish_review_root(cls._review_tmp_root, cls._review_snap)
            raise

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            try:
                finish_review_root(cls._review_tmp_root, cls._review_snap)
            finally:
                _review_item3_mixin.TMP_ROOT = None


if __name__ == '__main__':
    unittest.main(verbosity=2)
