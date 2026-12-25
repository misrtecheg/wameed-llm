"""Checkpoint integrity and publication validation tests (review correction Item 10)."""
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
import tests.regression._review_item10_mixin as _review_item10_mixin  # noqa: E402

TMP_ROOT = None
_REVIEW_SNAP = None


def setUpModule():
    global TMP_ROOT, _REVIEW_SNAP
    TMP_ROOT = make_review_root('.corr_tmp_publication_')
    _REVIEW_SNAP = snapshot_real_dirs()
    _review_item10_mixin.TMP_ROOT = TMP_ROOT


def tearDownModule():
    global TMP_ROOT, _REVIEW_SNAP
    try:
        if TMP_ROOT is not None and _REVIEW_SNAP is not None:
            finish_review_root(TMP_ROOT, _REVIEW_SNAP)
    finally:
        _review_item10_mixin.TMP_ROOT = None
        TMP_ROOT = None
        _REVIEW_SNAP = None


class Item10CheckpointIntegrityTests(_review_item10_mixin._Item10CheckpointIntegrityMixin, unittest.TestCase):
    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
