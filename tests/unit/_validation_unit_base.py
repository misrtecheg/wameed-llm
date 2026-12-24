"""Shared tokenizer and temporary directory lifecycle for validation unit tests."""
import os
import shutil
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.fixtures.validation_support import TOK_PATH


class _ValidationUnitBase(object):
    tokenizer = None

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(TOK_PATH)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p4_val_unit_', dir=ROOT)

    def tearDown(self):
        for _ in range(5):
            shutil.rmtree(self.tmp, ignore_errors=True)
            if not os.path.exists(self.tmp):
                break
            time.sleep(0.2)

    def _path(self, name):
        return os.path.join(self.tmp, name)
