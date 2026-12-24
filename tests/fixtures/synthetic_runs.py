"""Reusable test-only fixtures for managed-session integration tests.

The rendezvous below is deliberately test-only: integration tests launch a
temporary ``sitecustomize`` hook for the real trainer worker (through
``PYTHONPATH``), and that hook wraps ``ManagedSession.on_batch`` so a worker
can be paused after a real batch metric is durable and before the training loop
continues.  Production trainers never import this module and never read these
environment variables.

Signals are scoped by run, attempt, epoch and batch::

    <root>/ready/<run>/<attempt>/e<epoch>-b<batch>/<name>.json
    <root>/release/<run>/<attempt>/e<epoch>-b<batch>/<name>.json
    <root>/passed/<run>/<attempt>/e<epoch>-b<batch>/<name>.json
    <root>/timeout/<run>/<attempt>/e<epoch>-b<batch>/<name>.json

The worker writes ``ready`` after the real ``on_batch`` call returns (the
batch metric and status flush are already durable), waits for the test to
write ``release``, then writes ``passed`` and returns to the loop.  A bounded
wait emits ``timeout`` with diagnostics and raises instead of hanging.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any, Iterable

RENDEZVOUS_DIR_ENV = "WAMEED_TEST_RENDEZVOUS_DIR"
RENDEZVOUS_HELPER_ENV = "WAMEED_TEST_RENDEZVOUS_HELPER"
RENDEZVOUS_ROOT_ENV = "WAMEED_TEST_RENDEZVOUS_ROOT"
WORKER_IDENTITY_ENV = "WAMEED_MANAGED_RUN_DIR"
DEFAULT_TIMEOUT = 60.0
POLL_INTERVAL = 0.01

_SITECUSTOMIZE_SOURCE = '''import importlib.util
import os
import sys

_dir = os.environ.get("WAMEED_TEST_RENDEZVOUS_DIR")
_helper = os.environ.get("WAMEED_TEST_RENDEZVOUS_HELPER")
_root = os.environ.get("WAMEED_TEST_RENDEZVOUS_ROOT")
if (_dir and _helper and _root
        and os.environ.get("WAMEED_MANAGED_RUN_DIR")):
    if _root not in sys.path:
        sys.path.insert(0, _root)
    _spec = importlib.util.spec_from_file_location("_wameed_test_rendezvous", _helper)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _module.install_worker_rendezvous(_dir, _root)
'''

_INSTALLED = False


def _safe(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return text or "x"


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.%s.tmp" % (path, uuid.uuid4().hex)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, sort_keys=True)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def signal_path(root: str, kind: str, name: str, *, run_id: str,
                attempt_id: str, epoch: int, batch: int) -> str:
    """Return the scoped path for one rendezvous event."""
    return os.path.join(
        root, kind, _safe(run_id), _safe(attempt_id),
        "e%d-b%d" % (int(epoch), int(batch)), _safe(name) + ".json")


def prepare_rendezvous(root: str, *, holds: Iterable[dict[str, Any]],
                       repo_root: str, helper_path: str | None = None) -> dict[str, str]:
    """Create a task-owned launcher directory and return worker env extras.

    ``holds`` entries need ``name``, ``run_id``, ``epoch`` and ``batch``; an
    optional ``attempt_id`` narrows matching to one attempt (absent/``*`` matches
    any attempt, while the ready event still records the actual attempt id).
    """
    os.makedirs(root, exist_ok=True)
    site_dir = os.path.join(root, "site")
    os.makedirs(site_dir, exist_ok=True)
    sitecustomize = os.path.join(site_dir, "sitecustomize.py")
    with open(sitecustomize, "w", encoding="utf-8") as fh:
        fh.write(_SITECUSTOMIZE_SOURCE)
    configure_holds(root, holds)
    existing = os.environ.get("PYTHONPATH")
    pythonpath = site_dir + (os.pathsep + existing if existing else "")
    return {
        "PYTHONPATH": pythonpath,
        RENDEZVOUS_DIR_ENV: root,
        RENDEZVOUS_HELPER_ENV: os.path.abspath(helper_path or __file__),
        RENDEZVOUS_ROOT_ENV: os.path.abspath(repo_root),
    }


def configure_holds(root: str, holds: Iterable[dict[str, Any]]) -> None:
    """Atomically replace the hold configuration for this test-owned root."""
    configured = []
    for hold in holds:
        configured.append({
            "name": str(hold["name"]),
            "run_id": str(hold["run_id"]),
            "attempt_id": (str(hold["attempt_id"])
                           if hold.get("attempt_id") not in (None, "", "*") else None),
            "epoch": int(hold["epoch"]),
            "batch": int(hold["batch"]),
            "timeout_seconds": float(hold.get("timeout_seconds", DEFAULT_TIMEOUT)),
        })
    _write_json_atomic(os.path.join(root, "config.json"), {"holds": configured})


def release_hold(root: str, name: str, ready: dict[str, Any]) -> None:
    """Release the scoped hold identified by the worker's ready event."""
    path = signal_path(
        root, "release", name,
        run_id=ready["run_id"], attempt_id=ready["attempt_id"],
        epoch=ready["epoch"], batch=ready["batch"])
    _write_json_atomic(path, {
        "name": name, "run_id": ready["run_id"], "attempt_id": ready["attempt_id"],
        "epoch": ready["epoch"], "batch": ready["batch"],
        "token": uuid.uuid4().hex, "at": time.time(),
    })


def _wait_signal(root: str, kind: str, name: str, *, run_id: str,
                 attempt_id: str, epoch: int, batch: int,
                 timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any] | None:
    path = signal_path(root, kind, name, run_id=run_id, attempt_id=attempt_id,
                       epoch=epoch, batch=batch)
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        payload = _read_json(path)
        if payload is not None:
            return payload
        time.sleep(POLL_INTERVAL)
    return None


def wait_ready(root: str, name: str, *, run_id: str, attempt_id: str,
               epoch: int, batch: int, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Wait for the scoped worker ready event or raise with diagnostics."""
    event = _wait_signal(root, "ready", name, run_id=run_id, attempt_id=attempt_id,
                         epoch=epoch, batch=batch, timeout=timeout)
    if event is None:
        raise TimeoutError(
            "rendezvous ready event missing for %s (run=%s attempt=%s epoch=%d batch=%d); %s"
            % (name, run_id, attempt_id, epoch, batch, diagnostics(root)))
    return event


def wait_passed(root: str, name: str, ready: dict[str, Any],
                timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Wait for the worker to confirm it observed the release event."""
    event = _wait_signal(root, "passed", name, run_id=ready["run_id"],
                         attempt_id=ready["attempt_id"], epoch=ready["epoch"],
                         batch=ready["batch"], timeout=timeout)
    if event is None:
        raise TimeoutError(
            "rendezvous release was not observed for %s (attempt=%s epoch=%s batch=%s); %s"
            % (name, ready.get("attempt_id"), ready.get("epoch"),
               ready.get("batch"), diagnostics(root)))
    return event


def event_names(root: str) -> list[str]:
    """Return all rendezvous event files relative to root (diagnostics helper)."""
    rows: list[str] = []
    for kind in ("ready", "release", "passed", "timeout"):
        base = os.path.join(root, kind)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirnames, filenames in os.walk(base):
            for filename in sorted(filenames):
                rows.append(os.path.relpath(os.path.join(dirpath, filename), root))
    return sorted(rows)


def diagnostics(root: str) -> str:
    """Return a compact description of configured holds and observed events."""
    config = _read_json(os.path.join(root, "config.json")) or {}
    holds = [(h.get("name"), h.get("run_id"), h.get("attempt_id"),
              h.get("epoch"), h.get("batch")) for h in config.get("holds", [])]
    return "rendezvous=%s holds=%r events=%r" % (root, holds, event_names(root))


def _match_hold(hold: dict[str, Any], run_id: str, attempt_id: str,
                epoch: int, batch: int) -> bool:
    if hold.get("run_id") != run_id:
        return False
    configured_attempt = hold.get("attempt_id")
    if configured_attempt is not None and configured_attempt != attempt_id:
        return False
    return int(hold.get("epoch", -1)) == int(epoch) \
        and int(hold.get("batch", -1)) == int(batch)


def _wait_worker_hold(session: Any, epoch: int, batch: int) -> None:
    root = os.environ.get(RENDEZVOUS_DIR_ENV)
    if not root:
        return
    config = _read_json(os.path.join(root, "config.json")) or {}
    run_id = str(getattr(session, "run_id", ""))
    attempt_id = str(getattr(session, "attempt_id", ""))
    for raw_hold in config.get("holds", []):
        if not isinstance(raw_hold, dict):
            continue
        if not _match_hold(raw_hold, run_id, attempt_id, int(epoch), int(batch)):
            continue
        name = str(raw_hold["name"])
        payload = {
            "name": name, "run_id": run_id, "attempt_id": attempt_id,
            "epoch": int(epoch), "batch": int(batch), "pid": os.getpid(),
            "at": time.time(),
        }
        ready_path = signal_path(root, "ready", name, run_id=run_id,
                                 attempt_id=attempt_id, epoch=int(epoch),
                                 batch=int(batch))
        _write_json_atomic(ready_path, payload)
        release_path = signal_path(root, "release", name, run_id=run_id,
                                   attempt_id=attempt_id, epoch=int(epoch),
                                   batch=int(batch))
        timeout_seconds = float(raw_hold.get("timeout_seconds", DEFAULT_TIMEOUT))
        deadline = time.monotonic() + timeout_seconds
        while not os.path.exists(release_path):
            if time.monotonic() >= deadline:
                error = dict(payload, error="release timeout after %.1fs" % timeout_seconds,
                             events=event_names(root))
                timeout_path = signal_path(root, "timeout", name, run_id=run_id,
                                           attempt_id=attempt_id, epoch=int(epoch),
                                           batch=int(batch))
                _write_json_atomic(timeout_path, error)
                raise RuntimeError(
                    "test rendezvous timed out waiting for release: %s" % error)
            time.sleep(POLL_INTERVAL)
        passed_path = signal_path(root, "passed", name, run_id=run_id,
                                  attempt_id=attempt_id, epoch=int(epoch),
                                  batch=int(batch))
        _write_json_atomic(passed_path, dict(payload, released_at=time.time()))
        return


def install_worker_rendezvous(rendezvous_dir: str, repo_root: str) -> None:
    """Wrap the real ``ManagedSession.on_batch`` in this worker process once."""
    global _INSTALLED
    if _INSTALLED:
        return
    if repo_root and repo_root not in os.sys.path:
        os.sys.path.insert(0, repo_root)
    import trainer.session_manager as session_manager

    original = session_manager.ManagedSession.on_batch

    def on_batch(self, epoch, step, epochs, iters, *args, **kwargs):
        result = original(self, epoch, step, epochs, iters, *args, **kwargs)
        _wait_worker_hold(self, epoch, step)
        return result

    on_batch.__name__ = getattr(original, "__name__", "on_batch")
    on_batch.__doc__ = getattr(original, "__doc__", None)
    session_manager.ManagedSession.on_batch = on_batch
    _INSTALLED = True
