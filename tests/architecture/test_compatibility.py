"""Legacy entrypoint compatibility checks before P5 package moves.

Standard-library only. Run directly from any working directory:

    python tests/architecture/test_compatibility.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TIMEOUT = 60
LEGACY_TIMEOUT = 120
SNAPSHOT_SKIP_DIRS = {
    ".git",
    "venv",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
MANAGED_ENV_PREFIX = "WAMEED_"
CLEARED_ENV_KEYS = {
    "WORLD_SIZE",
    "RANK",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "PYTHONPATH",
}

Snapshot = tuple[tuple[str, str, int, int], ...]


def _clean_env() -> dict[str, str]:
    """Return a subprocess environment without inherited managed-session state."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.startswith(MANAGED_ENV_PREFIX) or key in CLEARED_ENV_KEYS:
            continue
        env[key] = value
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _snapshot_tree(root: Path) -> Snapshot:
    """Record names, sizes and mtimes so accidental writes become visible."""
    rows: list[tuple[str, str, int, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in SNAPSHOT_SKIP_DIRS)
        current = Path(dirpath)
        for name in dirnames:
            path = current / name
            st = path.stat()
            rows.append((path.relative_to(root).as_posix(), "dir", 0, st.st_mtime_ns))
        for name in sorted(filenames):
            path = current / name
            st = path.stat()
            rows.append((path.relative_to(root).as_posix(), "file", st.st_size, st.st_mtime_ns))
    rows.append((".", "dir", 0, root.stat().st_mtime_ns))
    rows.sort()
    return tuple(rows)


def _snapshot_diff(before: Snapshot, after: Snapshot) -> str:
    before_map = {row[0]: row for row in before}
    after_map = {row[0]: row for row in after}
    lines: list[str] = []
    for key in sorted(set(before_map) | set(after_map)):
        old = before_map.get(key)
        new = after_map.get(key)
        if old == new:
            continue
        if old is None:
            lines.append(f"created: {key}")
        elif new is None:
            lines.append(f"removed: {key}")
        else:
            lines.append(f"changed: {key} {old[1:]} -> {new[1:]}")
    return "\n".join(lines[:20])


def _run_bounded(
    args: Sequence[str],
    *,
    cwd: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(args),
            cwd=str(cwd),
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"subprocess exceeded {timeout}s bound in {cwd}: {args!r}"
        ) from exc


def _run_repo_command(
    args: Sequence[str],
    *,
    cwd: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    before = _snapshot_tree(PROJECT_ROOT)
    result = _run_bounded(args, cwd=cwd, timeout=timeout)
    after = _snapshot_tree(PROJECT_ROOT)
    if before != after:
        raise AssertionError(
            "command modified repository files or outputs:\n"
            + _snapshot_diff(before, after)
        )
    return result


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _managed_cli_command(cwd: Path, *args: str) -> list[str]:
    if cwd == PROJECT_ROOT:
        script = "scripts/training_session.py"
    elif cwd == PROJECT_ROOT / "scripts":
        script = "training_session.py"
    else:
        raise AssertionError(f"unexpected CLI working directory: {cwd}")
    return [sys.executable, "-B", script, *args]


def _entrypoint_problems(
    *,
    script: Path,
    cwd: Path,
    expected_exit: int,
    expected_stdout: str | None = None,
    args: Sequence[str] = (),
    timeout: int = DEFAULT_TIMEOUT,
) -> list[str]:
    """Return compatibility problems for an isolated entrypoint fixture."""
    result = _run_bounded(
        [sys.executable, "-B", str(script), *args],
        cwd=cwd,
        timeout=timeout,
    )
    problems: list[str] = []
    if result.returncode != expected_exit:
        output = (result.stderr or result.stdout).strip().splitlines()
        hint = f"; last output: {output[-1][:160]}" if output else ""
        problems.append(
            f"expected exit code {expected_exit}, got {result.returncode}{hint}"
        )
    if expected_stdout is not None and expected_stdout not in result.stdout:
        problems.append(f"missing expected stdout text {expected_stdout!r}")
    return problems


class EntrypointCompatibilityTests(unittest.TestCase):
    def test_managed_cli_help_from_root_and_scripts_dir(self) -> None:
        for cwd in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
            with self.subTest(cwd=str(cwd)):
                result = _run_repo_command(
                    _managed_cli_command(cwd, "--help"),
                    cwd=cwd,
                    timeout=DEFAULT_TIMEOUT,
                )
                self.assertEqual(
                    0,
                    result.returncode,
                    msg=f"stdout={result.stdout}\nstderr={result.stderr}",
                )
                self.assertIn("usage: training_session.py", result.stdout)
                for subcommand in ("start", "list", "status", "resume", "result"):
                    self.assertIn(subcommand, result.stdout)

    def test_managed_cli_list_empty_runs_root_from_root_and_scripts_dir(self) -> None:
        for cwd in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
            with self.subTest(cwd=str(cwd)), tempfile.TemporaryDirectory() as tmp:
                runs_root = Path(tmp) / "runs"
                runs_root.mkdir()
                before = _snapshot_tree(runs_root)
                result = _run_repo_command(
                    _managed_cli_command(cwd, "list", "--runs-root", str(runs_root)),
                    cwd=cwd,
                    timeout=DEFAULT_TIMEOUT,
                )
                self.assertEqual(
                    0,
                    result.returncode,
                    msg=f"stdout={result.stdout}\nstderr={result.stderr}",
                )
                self.assertEqual({"runs": []}, json.loads(result.stdout))
                self.assertEqual(before, _snapshot_tree(runs_root))

    def test_managed_cli_missing_run_behavior_from_root_and_scripts_dir(self) -> None:
        for cwd in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
            with self.subTest(cwd=str(cwd)), tempfile.TemporaryDirectory() as tmp:
                runs_root = Path(tmp) / "runs"
                runs_root.mkdir()
                result = _run_repo_command(
                    _managed_cli_command(
                        cwd, "status", "missing-run", "--runs-root", str(runs_root)
                    ),
                    cwd=cwd,
                    timeout=DEFAULT_TIMEOUT,
                )
                self.assertEqual(
                    2,
                    result.returncode,
                    msg=f"stdout={result.stdout}\nstderr={result.stderr}",
                )
                output = result.stdout + result.stderr
                self.assertIn("ERROR:", output)
                self.assertIn("no valid immutable run.json", output)
                self.assertEqual([], list(runs_root.iterdir()))

    def test_session_manager_import_stays_lightweight(self) -> None:
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
            "import trainer.session_manager as sm\n"
            "forbidden = [name for name in "
            "('torch', 'datasets', 'transformers', 'model', 'dataset') "
            "if name in sys.modules]\n"
            "assert not forbidden, 'heavy modules imported: ' + ', '.join(forbidden)\n"
            "assert sm.RUN_SCHEMA == 'wameed.run.v1'\n"
            "print('SESSION_MANAGER_LIGHTWEIGHT_OK')\n"
        )
        for cwd in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
            with self.subTest(cwd=str(cwd)):
                result = _run_repo_command(
                    [sys.executable, "-B", "-c", probe],
                    cwd=cwd,
                    timeout=DEFAULT_TIMEOUT,
                )
                self.assertEqual(
                    0,
                    result.returncode,
                    msg=f"stdout={result.stdout}\nstderr={result.stderr}",
                )
                self.assertIn("SESSION_MANAGER_LIGHTWEIGHT_OK", result.stdout)

    def test_legacy_trainer_imports_from_root_and_trainer_directory(self) -> None:
        root_probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
            "import trainer.train_pretrain as pretrain\n"
            "import trainer.train_full_sft as sft\n"
            "assert pretrain.__package__ == 'trainer' and sft.__package__ == 'trainer'\n"
            "print('LEGACY_TRAINER_IMPORT_OK')\n"
        )
        trainer_probe = (
            "import train_pretrain as pretrain\n"
            "import train_full_sft as sft\n"
            "assert pretrain.__package__ == 'trainer' and sft.__package__ == 'trainer'\n"
            "print('LEGACY_TRAINER_IMPORT_OK')\n"
        )
        probes = (
            (PROJECT_ROOT, root_probe),
            (PROJECT_ROOT / "trainer", trainer_probe),
        )
        for cwd, probe in probes:
            with self.subTest(cwd=str(cwd)):
                result = _run_repo_command(
                    [sys.executable, "-B", "-c", probe],
                    cwd=cwd,
                    timeout=LEGACY_TIMEOUT,
                )
                self.assertEqual(
                    0,
                    result.returncode,
                    msg=f"stdout={result.stdout}\nstderr={result.stderr}",
                )
                self.assertIn("LEGACY_TRAINER_IMPORT_OK", result.stdout)

    def test_isolated_valid_forwarding_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "wameed/__init__.py": "",
                    "wameed/compat_cli.py": (
                        "def main():\n"
                        "    print('forward-ok')\n"
                        "    return 0\n"
                    ),
                    "scripts/cli.py": (
                        "import os, sys\n"
                        "sys.path.insert(0, os.path.dirname(os.path.dirname("
                        "os.path.abspath(__file__))))\n"
                        "from wameed.compat_cli import main\n"
                        "sys.exit(main())\n"
                    ),
                },
            )
            problems = _entrypoint_problems(
                script=root / "scripts" / "cli.py",
                cwd=root,
                expected_exit=0,
                expected_stdout="forward-ok",
                timeout=30,
            )
            self.assertEqual([], problems)

    def test_isolated_broken_forwarding_fixture_fails_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "wameed/__init__.py": "",
                    "scripts/cli.py": (
                        "import os, sys\n"
                        "sys.path.insert(0, os.path.dirname(os.path.dirname("
                        "os.path.abspath(__file__))))\n"
                        "from wameed.missing_cli import main\n"
                        "sys.exit(main())\n"
                    ),
                },
            )
            problems = _entrypoint_problems(
                script=root / "scripts" / "cli.py",
                cwd=root,
                expected_exit=0,
                expected_stdout="forward-ok",
                timeout=30,
            )
            self.assertTrue(problems)
            self.assertTrue(
                any("expected exit code 0, got 1" in p for p in problems),
                msg=problems,
            )
            self.assertTrue(
                any("ModuleNotFoundError" in p for p in problems),
                msg=problems,
            )

    def test_isolated_wrong_exit_code_fixture_fails_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "scripts/missing_run.py": (
                        "import sys\n"
                        "print('ERROR: run missing-run has no valid immutable run.json')\n"
                        "sys.exit(0)\n"
                    ),
                },
            )
            script = root / "scripts" / "missing_run.py"
            problems = _entrypoint_problems(
                script=script,
                cwd=root,
                expected_exit=2,
                expected_stdout="no valid immutable run.json",
                timeout=30,
            )
            self.assertTrue(problems)
            self.assertTrue(
                any("expected exit code 2, got 0" in p for p in problems),
                msg=problems,
            )
            self.assertFalse(any("missing expected stdout" in p for p in problems))

    def test_checkout_owns_tests_package_with_unrelated_regular_tests_package(self) -> None:
        local_initializer = (PROJECT_ROOT / "tests" / "__init__.py").resolve()
        command_tails = (
            (
                "trainer/test_p4_progress.py",
                "P4ProgressTests.test_progress_numbers_exact_spec_example",
            ),
            (
                "dataset/test_sft_corpus.py",
                "DataTests.test_single_sentence",
            ),
            (
                "tests/unit/test_session_control.py",
                "P4ControlTests.test_pause_expiry_after_last_replace_retry",
            ),
            (
                "-m",
                "unittest",
                "-v",
                "tests.unit.test_session_control.P4ControlTests."
                "test_restart_expiry_after_last_replace_retry",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            foreign_root = Path(tmp)
            foreign_package = foreign_root / "tests"
            foreign_package.mkdir()
            (foreign_package / "__init__.py").write_text("", encoding="utf-8")
            child_env = _clean_env()
            child_env["PYTHONPATH"] = str(foreign_root)
            probe = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    "-c",
                    "import tests; print(tests.__file__)",
                ],
                cwd=str(PROJECT_ROOT),
                env=child_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=DEFAULT_TIMEOUT,
                check=False,
            )
            self.assertEqual(
                0,
                probe.returncode,
                msg=f"stdout={probe.stdout}\nstderr={probe.stderr}",
            )
            self.assertEqual(
                local_initializer,
                Path(probe.stdout.strip()).resolve(),
                msg=f"stdout={probe.stdout}\nstderr={probe.stderr}",
            )
            for tail in command_tails:
                with self.subTest(command=" ".join(tail)):
                    result = subprocess.run(
                        [sys.executable, "-B", "-S", *tail],
                        cwd=str(PROJECT_ROOT),
                        env=child_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=DEFAULT_TIMEOUT,
                        check=False,
                    )
                    output = result.stdout + result.stderr
                    self.assertEqual(0, result.returncode, msg=output)
                    ran = re.search(r"(?m)^Ran (\d+) tests? in ", output)
                    self.assertIsNotNone(ran, msg=output)
                    self.assertEqual("1", ran.group(1), msg=output)
                    self.assertRegex(output, r"(?m)^OK\r?$")

    def test_unittest_module_discovery_omits_p1_deliberate_failure(self) -> None:
        probe = (
            "import json, unittest\n"
            "import trainer.test_p1_protections as runner\n"
            "def flatten(suite):\n"
            "    for item in suite:\n"
            "        if isinstance(item, unittest.TestSuite):\n"
            "            yield from flatten(item)\n"
            "        else:\n"
            "            yield item.id()\n"
            "loader = unittest.TestLoader()\n"
            "discovered = list(flatten(loader.loadTestsFromModule(runner)))\n"
            "official = {}\n"
            "for cls in (runner.HelperUnit, runner.PretrainIntegration, "
            "runner.SftIntegration):\n"
            "    official[cls.__name__] = list(flatten("
            "loader.loadTestsFromTestCase(cls)))\n"
            "print('P1_DISCOVERY_JSON=' + json.dumps("
            "{'discovered': discovered, 'official': official}))\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(PROJECT_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=LEGACY_TIMEOUT,
            check=False,
        )
        output = f"stdout={result.stdout}\nstderr={result.stderr}"
        self.assertEqual(0, result.returncode, msg=output)
        payload = None
        for line in result.stdout.splitlines():
            if line.startswith("P1_DISCOVERY_JSON="):
                payload = json.loads(line[len("P1_DISCOVERY_JSON="):])
        self.assertIsNotNone(payload, msg=output)
        official = payload["official"]
        discovered = payload["discovered"]
        self.assertEqual(
            ["HelperUnit", "PretrainIntegration", "SftIntegration"],
            list(official.keys()),
            msg=output,
        )
        for name, expected in (
            ("HelperUnit", 30),
            ("PretrainIntegration", 11),
            ("SftIntegration", 11),
        ):
            ids = official[name]
            self.assertEqual(expected, len(ids), msg=name)
            self.assertEqual(expected, len(set(ids)), msg=name)
        official_ids = [
            case_id
            for name in ("HelperUnit", "PretrainIntegration", "SftIntegration")
            for case_id in official[name]
        ]
        self.assertEqual(sorted(official_ids), sorted(discovered), msg=output)
        self.assertEqual(52, len(discovered), msg=output)
        self.assertEqual(52, len(set(discovered)), msg=output)
        self.assertFalse(
            [
                case_id
                for case_id in discovered
                if "_ForcedFailure" in case_id
                or "deliberate_failure" in case_id
                or "_FailedTest" in case_id
                or "ModuleImportFailure" in case_id
            ],
            msg=output,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
