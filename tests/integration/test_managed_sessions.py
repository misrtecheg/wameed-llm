"""P4.1 focused tests: shared managed sessions, durable control channel, locking and CLI handoff.

Synthetic CPU fixtures only; all managed runs and artifacts stay in isolated temp roots and
are removed after each test. تشغيلات CPU صغيرة مؤقتة فقط لاختبار إدارة الجلسات.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration._managed_sessions_base import _ManagedSessionBase  # noqa: E402
from tests.integration._managed_sessions_core import _CoreMixin  # noqa: E402
from tests.integration._managed_sessions_control import _ControlMixin  # noqa: E402
from tests.integration._managed_sessions_expiry import _ExpiryMixin  # noqa: E402
from tests.integration._managed_sessions_lifecycle import _LifecycleMixin  # noqa: E402
from tests.integration._managed_sessions_restart import _RestartMixin  # noqa: E402
from tests.integration._managed_sessions_resume import _ResumeMixin  # noqa: E402


class P4SessionTests(
        _ManagedSessionBase, _CoreMixin, _ResumeMixin, _RestartMixin,
        _LifecycleMixin, _ControlMixin, _ExpiryMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
