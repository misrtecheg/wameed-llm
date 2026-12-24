"""P4.3/P4-R1 focused tests: pause, safe stop, coalesced saves, failures, stop precedence and races."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.unit._session_control_base import _ControlBase  # noqa: E402
from tests.unit._session_control_channel import _ChannelMixin  # noqa: E402
from tests.unit._session_control_deadlines import _DeadlinesMixin  # noqa: E402
from tests.unit._session_control_lifecycle import _LifecycleMixin  # noqa: E402
from tests.unit._session_control_publication import _PublicationMixin  # noqa: E402
from tests.unit._session_control_restart import _RestartMixin  # noqa: E402


class P4ControlTests(
        _ControlBase, _LifecycleMixin, _ChannelMixin, _DeadlinesMixin,
        _PublicationMixin, _RestartMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
