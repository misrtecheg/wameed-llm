"""P4.4 focused tests: fresh-process resume, crash reconciliation and counter durability.

Deterministic CPU integration runs use tiny synthetic data in an isolated temp root inside
the checkout; every spawned trainer is killed with its tree and bounded timeouts.
اختبارات الاستئناف في عملية جديدة ومصالحة الحالة بعد الانهيار على CPU صغير حتمي.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import unittest

from tests.integration._managed_resume_base import _ManagedResumeBase
from tests.integration._managed_resume_baselines import _ManagedResumeBaselinesMixin
from tests.integration._managed_resume_crash import _ManagedResumeCrashMixin
from tests.integration._managed_resume_epoch import _ManagedResumeEpochMixin
from tests.integration._managed_resume_late import _ManagedResumeLateMixin
from tests.integration._managed_resume_sft import _ManagedResumeSftMixin


class P4ResumeIntegrationTests(
        _ManagedResumeBase, _ManagedResumeBaselinesMixin, _ManagedResumeEpochMixin,
        _ManagedResumeCrashMixin, _ManagedResumeSftMixin, _ManagedResumeLateMixin,
        unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
