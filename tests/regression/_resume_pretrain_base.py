"""Shared class lifecycle for the pretrain resume integrity tests."""
import os
import shutil
import tempfile

from tests.fixtures.p1_support import (
    PRE_DEFAULTS, PRETRAIN, build_args, run_trainer, write_pretrain_data,
)


class _ResumePretrainBase(object):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix='p1pt_root_')
        cls.data = os.path.join(cls.root, 'data.jsonl')
        write_pretrain_data(cls.data, 6)
        cls.done = os.path.join(cls.root, 'done')
        os.makedirs(cls.done)
        rc, out = run_trainer(PRETRAIN, cls.done, build_args(os.path.join(cls.done, 'out'), None, os.path.join(cls.done, 'ckp'), cls.data, PRE_DEFAULTS))
        cls.setup_rc = rc
        cls.setup_out = out

    @classmethod
    def tearDownClass(cls):
        root = getattr(cls, 'root', None)
        if root:
            shutil.rmtree(root, ignore_errors=True)

    def _copy_done(self):
        d = tempfile.mkdtemp(prefix='case_', dir=self.root)
        for sub in ('out', 'ckp'):
            shutil.copytree(os.path.join(self.done, sub), os.path.join(d, sub))
        return d
