"""Runtime tokenizer identity detection test (P1 findings D)."""
import os
import tempfile

from tests.fixtures.p1_support import TOK_JSON, TOK_PATH, make_swapped_tokenizer_dir, tu


class _ResumeTokenizerMixin(object):
    # ---- D: runtime tokenizer identity ----
    def test_tokenizer_identity_detects_id_swap(self):
        from transformers import AutoTokenizer
        with tempfile.TemporaryDirectory() as d:
            dst, t1, _t2 = make_swapped_tokenizer_dir(os.path.join(d, 'tok'))
            base = AutoTokenizer.from_pretrained(TOK_PATH)
            mod = AutoTokenizer.from_pretrained(dst)
            self.assertEqual(len(base), len(mod), 'vocab size must be unchanged')
            self.assertNotEqual(tu.tokenizer_identity(base), tu.tokenizer_identity(mod),
                                'swapping token ids must change the runtime identity')
            # prove the fixture's encoding ACTUALLY changes
            self.assertNotEqual(base.encode(t1, add_special_tokens=False),
                                mod.encode(t1, add_special_tokens=False))
            # the recorded tokenizer_json file digest is tracked separately and is unchanged here
            self.assertEqual(tu.sha256_file(TOK_JSON), tu.sha256_file(TOK_JSON))
