"""Compatibility P1 protection runner forwarding to the organized test modules."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.integration.test_sft_certification import SftIntegration  # noqa: E402
from tests.regression.test_resume_integrity import HelperUnit, PretrainIntegration  # noqa: E402


CLASSES = (HelperUnit, PretrainIntegration, SftIntegration)

if __name__ == '__main__':
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    only = os.environ.get('P1_ONLY')
    classes = [c for c in CLASSES if (not only or c.__name__ == only)]
    for cls in classes:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    if os.environ.get('P1_FORCE_FAIL'):
        class _ForcedFailure(unittest.TestCase):
            """Never part of the normal suite; added only when P1_FORCE_FAIL is set, to prove the
            runner exits nonzero on a real failure in both evidence modes."""
            def test_deliberate_failure(self):
                self.fail('deliberate failure to prove runner exit codes')

        suite.addTests(loader.loadTestsFromTestCase(_ForcedFailure))
    ev = os.environ.get('P1_EVIDENCE')
    if ev:
        with open(ev, 'w', encoding='utf-8') as fh:
            res = unittest.TextTestRunner(stream=fh, verbosity=2).run(suite)
        code = 0 if res.wasSuccessful() else 1
        with open(ev, 'a', encoding='utf-8') as fh:
            fh.write('\nP1_TESTS_EXIT=%d run=%d failures=%d errors=%d\n' % (
                code, res.testsRun, len(res.failures), len(res.errors)))
        print('P1_TESTS_EXIT=%d run=%d failures=%d errors=%d' % (
            code, res.testsRun, len(res.failures), len(res.errors)))
        sys.exit(code)
    else:
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)
