"""Loads the shared worker rendezvous fixture by absolute checkout path."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_RENDEZVOUS_PATH = os.path.join(ROOT, 'tests', 'fixtures', 'synthetic_runs.py')
_rv_spec = importlib.util.spec_from_file_location(
    '_wameed_test_synthetic_runs', _RENDEZVOUS_PATH)
rendezvous = importlib.util.module_from_spec(_rv_spec)
_rv_spec.loader.exec_module(rendezvous)
