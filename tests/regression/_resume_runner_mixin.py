"""Meta-runner proof that intentional child failures exit nonzero in both evidence modes."""
import os
import shutil
import subprocess
import tempfile
import unittest

from tests.fixtures.p1_support import P1_RUNNER, PY, ROOT


class _ResumeRunnerMixin(object):
    # ---- runner exit-mode proof (kept from recursing) ----
    @unittest.skipIf(os.environ.get('P1_PROOF_CHILD'), 'meta-runner proof skips itself in children')
    def test_runner_exit_codes_both_modes(self):
        evidence_root = tempfile.mkdtemp(prefix='p1_evidence_')
        try:
            for stop in ('0', '1'):  # force-fail off / on
                for evidence in (False, True):
                    env = dict(os.environ)
                    env.pop('WAMEED_P1_SANDBOX', None)
                    env.pop('P1_FORCE_FAIL', None)
                    env.pop('P1_EVIDENCE', None)
                    env['PYTHONIOENCODING'] = 'utf-8'
                    env['P1_ONLY'] = 'HelperUnit'
                    env['P1_PROOF_CHILD'] = '1'
                    if stop == '1':
                        env['P1_FORCE_FAIL'] = '1'
                    if evidence:
                        evf = os.path.join(
                            evidence_root, 'p1_ev_%s_%s.txt' % (stop, evidence))
                        env['P1_EVIDENCE'] = evf
                    p = subprocess.run([PY, '-B', P1_RUNNER], cwd=ROOT, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', timeout=600)
                    label = 'force_fail=%s evidence=%s: %s' % (stop, evidence, p.stdout[-500:])
                    if stop == '1':
                        self.assertNotEqual(p.returncode, 0, 'failing suite must exit nonzero (%s)' % label)
                    else:
                        self.assertEqual(p.returncode, 0, 'passing suite must exit zero (%s)' % label)
        finally:
            shutil.rmtree(evidence_root, ignore_errors=True)
