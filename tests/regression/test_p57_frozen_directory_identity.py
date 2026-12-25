"""P5.7 compatibility contract: frozen tokenizer directory fingerprints all files."""
import copy
import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wameed.runtime.sessions.registry as reg


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


class FrozenDirectoryIdentityTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='wameed_p57_frozen_')
        self.addCleanup(shutil.rmtree, self.work, True)
        self.mixed = os.path.join(self.work, 'mixed_model_dir')
        self.tokonly = os.path.join(self.work, 'tokonly_dir')
        os.makedirs(self.mixed)
        os.makedirs(self.tokonly)
        for dst in (self.mixed, self.tokonly):
            for name in ('tokenizer.json', 'tokenizer_config.json'):
                shutil.copyfile(os.path.join(ROOT, 'model', name),
                                os.path.join(dst, name))
        self.py_before = b'class WameedConfig: pass\n'
        self.py_lora_before = b'def apply_lora(model): pass\n'
        with open(os.path.join(self.mixed, 'model_wameed.py'), 'wb') as f:
            f.write(self.py_before)
        with open(os.path.join(self.mixed, 'model_lora.py'), 'wb') as f:
            f.write(self.py_lora_before)

    def _assert_rejected(self, run, args, message):
        with self.assertRaises(Exception) as ctx:
            reg.validate_frozen_identities(run, args)
        exc = ctx.exception
        self.assertEqual(type(exc).__name__, 'SessionError')
        self.assertEqual(getattr(exc, 'code', None), 5)
        self.assertEqual(str(exc), message)

    def test_mixed_directory_python_change_rejects_then_restore_accepts(self):
        json_path = os.path.join(self.mixed, 'tokenizer.json')
        json_sha_before = sha_file(json_path)
        mixed_id = reg.directory_identity(self.mixed)
        self.assertEqual([os.path.basename(f['path'])
                          for f in mixed_id['files']],
                         ['model_lora.py', 'model_wameed.py',
                          'tokenizer.json', 'tokenizer_config.json'])
        self.assertEqual(mixed_id['sha256'],
                         '553323307fc3e4deda95669459d6360b122e82504b0638d24b293c7f390b05bd')
        run = {'identities': {'tokenizer': {
            'tokenizer_json': reg.file_identity(json_path),
            'tokenizer_path': mixed_id}}}
        run_before = copy.deepcopy(run)
        args = SimpleNamespace(data_path=None, tokenizer_json=json_path,
                               tokenizer_path=self.mixed, val_data_path=None)
        self.assertTrue(reg.validate_frozen_identities(run, args))

        with open(os.path.join(self.mixed, 'model_wameed.py'), 'wb') as f:
            f.write(b'class WameedConfig:  # changed only python\n    pass\n')
        self.assertEqual(sha_file(json_path), json_sha_before)
        changed_id = reg.directory_identity(self.mixed)
        self.assertNotEqual(changed_id['sha256'], mixed_id['sha256'])
        self._assert_rejected(
            run, args,
            'tokenizer directory changed versus frozen run identity / تغيّر مجلد المجزّئ')

        with open(os.path.join(self.mixed, 'model_wameed.py'), 'wb') as f:
            f.write(self.py_before)
        restored_id = reg.directory_identity(self.mixed)
        self.assertEqual(restored_id['sha256'], mixed_id['sha256'])
        self.assertTrue(reg.validate_frozen_identities(run, args))
        self.assertEqual(run, run_before)

    def test_tokenizer_only_directory_still_rejects_content_and_extra_files(self):
        tok_json = os.path.join(self.tokonly, 'tokenizer.json')
        tok_id = reg.directory_identity(self.tokonly)
        self.assertEqual(tok_id['sha256'],
                         'cc4d450a03744ed47734f086afff3bf96871202a84ae5f63aeab0c66c0ef5a41')
        run = {'identities': {'tokenizer': {
            'tokenizer_json': reg.file_identity(tok_json),
            'tokenizer_path': tok_id}}}
        run_before = copy.deepcopy(run)
        args = SimpleNamespace(data_path=None, tokenizer_json=tok_json,
                               tokenizer_path=self.tokonly, val_data_path=None)
        self.assertTrue(reg.validate_frozen_identities(run, args))

        with open(tok_json, 'ab') as f:
            f.write(b' ')
        self._assert_rejected(
            run, args,
            'tokenizer json changed versus frozen run identity / تغيّر ملف المجزّئ')
        shutil.copyfile(os.path.join(ROOT, 'model', 'tokenizer.json'), tok_json)
        self.assertTrue(reg.validate_frozen_identities(run, args))

        extra = os.path.join(self.tokonly, 'helper.py')
        with open(extra, 'wb') as f:
            f.write(b'x = 1\n')
        self._assert_rejected(
            run, args,
            'tokenizer directory changed versus frozen run identity / تغيّر مجلد المجزّئ')
        os.remove(extra)
        self.assertTrue(reg.validate_frozen_identities(run, args))
        self.assertEqual(run, run_before)


if __name__ == '__main__':
    unittest.main()
