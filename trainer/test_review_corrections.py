"""Compatibility runner forwarding to the organized review-correction regression suites."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests.regression.test_destination_binding import Item9DestBindingTests  # noqa: E402
from tests.regression.test_generation_selection import Item2SelectionTests  # noqa: E402
from tests.regression.test_ownership import (  # noqa: E402
    Item1OwnershipTests,
    Item8OwnershipCommitTests,
)
from tests.regression.test_prompt_parity import Item6PromptParityTests  # noqa: E402
from tests.regression.test_publication import Item10CheckpointIntegrityTests  # noqa: E402
from tests.regression.test_resume_integrity import Item3ResumeStateTests  # noqa: E402
from tests.regression.test_runtime_entrypoints import Item5EntryPointTests  # noqa: E402
from tests.regression.test_tokenizer_identity import Item4TokenizerTests  # noqa: E402
from tests.regression.test_warm_start import Item11WarmStartAndIntervalsTests  # noqa: E402


if __name__ == '__main__':
    loader = unittest.TestLoader()
    only = os.environ.get('CORR_ONLY')
    if only:
        suite = loader.loadTestsFromTestCase(getattr(sys.modules[__name__], only))
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
