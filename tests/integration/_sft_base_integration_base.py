"""Shared class lifecycle and argument helper for real-trainer SFT base tests."""
import os
import shutil
import tempfile

from tests.fixtures.p1_support import (
    PRE_DEFAULTS, PRETRAIN, SFT_DEFAULTS, build_args, run_trainer,
    write_pretrain_data, write_sft_data, wpath,
)


class _SftIntegrationBase(object):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix='p1sft_root_')
        cls.data = os.path.join(cls.root, 'sft.jsonl')
        write_sft_data(cls.data)
        btmp = os.path.join(cls.root, 'basetrain'); os.makedirs(btmp)
        pre = os.path.join(cls.root, 'pretrain_src.jsonl'); write_pretrain_data(pre, 6)
        rc, out = run_trainer(PRETRAIN, btmp, build_args(os.path.join(btmp, 'out'), None, os.path.join(btmp, 'ckp'), pre, PRE_DEFAULTS, save_weight='pretrain_real'))
        cls.base_build_rc = rc
        cls.base_out = os.path.join(btmp, 'out')
        # a bare weight copy (no record) for legacy / no-record cases
        cls.basedir = os.path.join(cls.root, 'base'); os.makedirs(cls.basedir)
        cls.base_path = os.path.join(cls.basedir, 'pretrain_real_384.pth')
        shutil.copy(wpath(btmp, 'pretrain_real'), cls.base_path)

    @classmethod
    def tearDownClass(cls):
        root = getattr(cls, 'root', None)
        if root:
            shutil.rmtree(root, ignore_errors=True)

    def _args(self, out, base, ckp, data, **over):
        return build_args(out, base, ckp, data, SFT_DEFAULTS, **over)
