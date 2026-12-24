"""Executable import-boundary checks for the approved P5 package layout.

Standard-library only. Run directly from any working directory:

    python tests/architecture/test_imports.py
"""

from __future__ import annotations

import ast
import os
import sys
import tempfile
import unittest
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXCLUDED_PARTS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".local",
    "node_modules",
    "site-packages",
}
# Generated build artifacts and local outputs are excluded only at the repository root,
# so approved nested paths such as wameed/data/build and wameed/runtime/checkpoints
# remain inside the scan.
TOP_LEVEL_EXCLUDED_DIRS = {
    "out",
    "checkpoints",
    "runs",
    "pretrain-demo",
    "logs",
    "build",
    "dist",
}
STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", ())) | {
    "__future__",
    "builtins",
}
STDLIB_ONLY_COMPONENTS = {"storage", "config"}

PROJECT_TOP_LEVEL = {"wameed", "trainer", "model", "dataset", "scripts", "tests", "eval_llm"}
KNOWN_COMPONENTS = {
    "model",
    "tokenization",
    "storage",
    "config",
    "data",
    "runtime",
    "training",
    "evaluation",
    "serving",
    "export",
}
LOCAL_ALIAS_DIRS = ("dataset", "scripts", "trainer", "model")
DYNAMIC_CALL_NAMES = {
    "__import__",
    "importlib.import_module",
    "importlib.__import__",
    "builtins.__import__",
}


class EmptyScanError(RuntimeError):
    """Raised when a project scan finds no Python source files."""


@dataclass(frozen=True)
class ImportEdge:
    source: str
    target: str
    source_module: str
    target_module: str
    module_text: str
    line: int
    col: int
    statement: str
    relative: bool
    resolution: str

    @property
    def location(self) -> str:
        return f"{self.source}:{self.line}:{self.col}"

    def evidence(self) -> str:
        return (
            f"{self.location}: {self.statement!r} imports {self.module_text!r} "
            f"-> {self.target} ({self.target_module})"
        )


@dataclass(frozen=True)
class ThirdPartyImport:
    """A non-stdlib import that is neither a project nor a relative import."""

    source: str
    module: str
    top_module: str
    line: int
    col: int
    statement: str
    form: str
    alias: str | None

    @property
    def location(self) -> str:
        return f"{self.source}:{self.line}:{self.col}"

    @property
    def target(self) -> str:
        return self.module

    @property
    def target_module(self) -> str:
        return self.top_module

    def evidence(self) -> str:
        return (
            f"{self.location}: {self.statement!r} imports third-party module "
            f"{self.top_module!r}"
        )


@dataclass(frozen=True)
class Violation:
    edge: ImportEdge | ThirdPartyImport
    reason: str

    def evidence(self) -> str:
        return (
            f"{self.edge.location}: {self.edge.statement!r} -> {self.edge.target} "
            f"[{self.edge.target_module}] ({self.reason})"
        )


@dataclass(frozen=True)
class CycleEvidence:
    files: tuple[str, ...]
    edges: tuple[ImportEdge, ...]

    def evidence(self) -> str:
        parts = [
            f"{e.location}: {e.statement!r} -> {e.target}"
            for e in self.edges
        ]
        close = self.edges[0].source if self.edges else ""
        return "cycle: " + " ; ".join(parts) + f" ; back to {close}"


@dataclass(frozen=True)
class DynamicImport:
    source: str
    line: int
    col: int
    call: str
    target: str | None
    classification: str
    limitation: str | None

    def evidence(self) -> str:
        if self.limitation:
            return self.limitation
        if self.classification == "stdlib":
            return f"literal standard-library dynamic import of {self.target!r}"
        return f"dynamic import of {self.target!r} is not a project module"


@dataclass(frozen=True)
class Analysis:
    root: Path
    sources: tuple[str, ...]
    edges: tuple[ImportEdge, ...]
    package_edges: tuple[ImportEdge, ...]
    entrypoint_edges: tuple[ImportEdge, ...]
    legacy_edges: tuple[ImportEdge, ...]
    third_party_imports: tuple[ThirdPartyImport, ...]
    violations: tuple[Violation, ...]
    cycles: tuple[CycleEvidence, ...]
    dynamic_imports: tuple[DynamicImport, ...]
    stdlib_dynamic_imports: tuple[DynamicImport, ...]
    limitations: tuple[str, ...]
    unresolved_imports: tuple[str, ...]


def discover_sources(root: Path) -> list[str]:
    """Return project-relative POSIX paths, excluding local artifacts/envs.

    Local output directories such as ``out`` or ``checkpoints`` are excluded only
    at the repository root so a future ``wameed/runtime/checkpoints`` package is
    still scanned.
    """
    sources: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dir_rel = Path(dirpath).relative_to(root)
        at_root = len(dir_rel.parts) == 0
        kept: list[str] = []
        for name in dirnames:
            if name in EXCLUDED_PARTS or name.startswith("."):
                continue
            if at_root and name in TOP_LEVEL_EXCLUDED_DIRS:
                continue
            if (Path(dirpath) / name).is_symlink():
                continue
            kept.append(name)
        dirnames[:] = kept
        for fname in filenames:
            if not fname.endswith(".py") or fname.startswith("."):
                continue
            path = Path(dirpath) / fname
            if not path.is_file() or path.is_symlink():
                continue
            sources.append(path.relative_to(root).as_posix())
    sources.sort()
    if not sources:
        raise EmptyScanError(f"no Python project sources found under {root}")
    return sources


def module_name_for(rel: str) -> str:
    parts = list(Path(rel).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _lookup_module_path(module: str, index: dict[str, str]) -> str | None:
    return index.get(module)


def _resolve_bare_alias(
    root: Path,
    importer_rel: str,
    module: str,
    file_set: set[str],
) -> tuple[str, str] | None:
    if "." in module:
        return None
    importer_dir = Path(importer_rel).parent
    candidates: list[tuple[Path, str]] = []
    candidates.append((importer_dir, "sibling"))
    for alias_dir in LOCAL_ALIAS_DIRS:
        if alias_dir != importer_dir.as_posix():
            candidates.append((Path(alias_dir), "alias"))
    candidates.append((Path("."), "alias"))
    for base, kind in candidates:
        file_rel = (base / f"{module}.py").as_posix()
        if file_rel in file_set:
            return file_rel, kind
        init_rel = (base / module / "__init__.py").as_posix()
        if init_rel in file_set:
            return init_rel, kind
    return None


def _resolve_absolute_module(
    root: Path,
    importer_rel: str,
    module: str,
    index: dict[str, str],
    file_set: set[str],
) -> tuple[str, str] | None:
    target = _lookup_module_path(module, index)
    if target is not None:
        return target, "absolute"
    # Namespace package or bare local alias (e.g. ``from build_sft_corpus import ...``).
    return _resolve_bare_alias(root, importer_rel, module, file_set)


def _statement_for(node: ast.AST, source_text: str) -> str:
    segment = ast.get_source_segment(source_text, node)
    if segment:
        return " ".join(segment.split())
    try:
        return ast.unparse(node)
    except Exception:
        return node.__class__.__name__


def _package_parts(rel: str) -> list[str]:
    parts = list(Path(rel).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def _import_records(
    root: Path,
    rel: str,
    tree: ast.AST,
    source_text: str,
    index: dict[str, str],
    file_set: set[str],
) -> tuple[list[ImportEdge], list[str], list[ThirdPartyImport]]:
    source_module = module_name_for(rel)
    is_package_init = Path(rel).name == "__init__.py"
    edges: list[ImportEdge] = []
    unresolved: list[str] = []
    third_party: list[ThirdPartyImport] = []

    def add_third_party(
        node: ast.AST,
        module: str,
        *,
        form: str,
        alias: str | None,
    ) -> None:
        top = module.split(".")[0] if module else ""
        if not top or top in PROJECT_TOP_LEVEL or top in STDLIB_MODULES:
            return
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0) + 1
        third_party.append(
            ThirdPartyImport(
                source=rel,
                module=module,
                top_module=top,
                line=line,
                col=col,
                statement=_statement_for(node, source_text),
                form=form,
                alias=alias,
            )
        )

    def add_edge(
        *,
        target_rel: str,
        target_module: str,
        module_text: str,
        node: ast.AST,
        relative: bool,
        resolution: str,
    ) -> None:
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0) + 1
        edges.append(
            ImportEdge(
                source=rel,
                target=target_rel,
                source_module=source_module,
                target_module=target_module,
                module_text=module_text,
                line=line,
                col=col,
                statement=_statement_for(node, source_text),
                relative=relative,
                resolution=resolution,
            )
        )

    def note_unresolved(node: ast.AST, text: str) -> None:
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0) + 1
        unresolved.append(
            f"{rel}:{line}:{col}: unresolved project import {text!r} "
            f"({_statement_for(node, source_text)!r})"
        )

    def resolve_from_alias(
        *,
        node: ast.ImportFrom,
        base_module: str,
        module_text: str,
        relative: bool,
        base_resolution: str,
        base_target: str | None,
    ) -> None:
        aliases = [a for a in node.names if a.name != "*"]
        if base_target is not None:
            if not aliases:
                add_edge(
                    target_rel=base_target,
                    target_module=module_name_for(base_target),
                    module_text=module_text,
                    node=node,
                    relative=relative,
                    resolution=base_resolution,
                )
                return
            for alias in node.names:
                submodule = f"{base_module}.{alias.name}" if base_module else alias.name
                sub_rel = index.get(submodule)
                if sub_rel is not None:
                    add_edge(
                        target_rel=sub_rel,
                        target_module=module_name_for(sub_rel),
                        module_text=submodule,
                        node=node,
                        relative=relative,
                        resolution=base_resolution,
                    )
                else:
                    add_edge(
                        target_rel=base_target,
                        target_module=module_name_for(base_target),
                        module_text=module_text,
                        node=node,
                        relative=relative,
                        resolution=base_resolution,
                    )
            return
        # Namespace package or unresolved base: only submodule entries can be resolved.
        found_any = False
        for alias in node.names:
            if alias.name == "*":
                continue
            submodule = f"{base_module}.{alias.name}" if base_module else alias.name
            sub_rel = index.get(submodule)
            if sub_rel is not None:
                found_any = True
                add_edge(
                    target_rel=sub_rel,
                    target_module=module_name_for(sub_rel),
                    module_text=submodule,
                    node=node,
                    relative=relative,
                    resolution=base_resolution,
                )
        if not found_any:
            top = base_module.split(".")[0] if base_module else ""
            if relative or top in PROJECT_TOP_LEVEL or top in LOCAL_ALIAS_DIRS:
                note_unresolved(node, module_text)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved = _resolve_absolute_module(
                    root, rel, alias.name, index, file_set
                )
                if resolved is None:
                    top = alias.name.split(".")[0]
                    if top in PROJECT_TOP_LEVEL:
                        note_unresolved(node, alias.name)
                    else:
                        add_third_party(
                            node, alias.name, form="import", alias=alias.asname
                        )
                    continue
                target_rel, resolution = resolved
                add_edge(
                    target_rel=target_rel,
                    target_module=module_name_for(target_rel),
                    module_text=alias.name,
                    node=node,
                    relative=False,
                    resolution=resolution,
                )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # For a module file the containing package is parts[:-1]; for __init__ it is the package itself.
                file_parts = list(Path(rel).with_suffix("").parts)
                package_root = file_parts if is_package_init else file_parts[:-1]
                up = node.level - 1
                if up > len(package_root):
                    note_unresolved(node, "." * node.level + (node.module or ""))
                    continue
                base_parts = package_root[: len(package_root) - up]
                if node.module:
                    base_parts = base_parts + node.module.split(".")
                base_module = ".".join(base_parts)
                module_text = "." * node.level + (node.module or "")
                base_rel = index.get(base_module)
                resolve_from_alias(
                    node=node,
                    base_module=base_module,
                    module_text=module_text,
                    relative=True,
                    base_resolution="relative",
                    base_target=base_rel,
                )
            else:
                module = node.module or ""
                module_text = module
                resolved = _resolve_absolute_module(
                    root, rel, module, index, file_set
                ) if module else None
                base_rel = resolved[0] if resolved is not None else None
                resolution = resolved[1] if resolved is not None else "absolute"
                resolve_from_alias(
                    node=node,
                    base_module=module,
                    module_text=module_text,
                    relative=False,
                    base_resolution=resolution,
                    base_target=base_rel,
                )
                if resolved is None and module:
                    first = next((a for a in node.names if a.name != "*"), None)
                    add_third_party(
                        node, module, form="from",
                        alias=first.asname if first is not None else None,
                    )
    return edges, unresolved, third_party


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts: list[str] = []
        cur: ast.AST = func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
    return None


def _dynamic_imports(rel: str, tree: ast.AST) -> list[DynamicImport]:
    found: list[DynamicImport] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node.func)
        if name not in DYNAMIC_CALL_NAMES and not (
            isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
        ):
            continue
        target: str | None = None
        if node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                target = first.value
        limitation: str | None = None
        if target is None:
            classification = "unresolved"
            limitation = "dynamic import with non-literal target cannot be checked statically"
        else:
            top = target.split(".")[0]
            if top in PROJECT_TOP_LEVEL:
                classification = "project"
                limitation = (
                    f"dynamic project import of {target!r} is not followed by static boundary checks"
                )
            elif top in STDLIB_MODULES:
                classification = "stdlib"
            else:
                classification = "third_party"
        found.append(
            DynamicImport(
                source=rel,
                line=node.lineno,
                col=node.col_offset + 1,
                call=name or "import_module",
                target=target,
                classification=classification,
                limitation=limitation,
            )
        )
    return found


def _is_prefix(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _package_rule_reason(
    source_rel: str,
    source_module: str,
    target_rel: str,
    target_module: str,
) -> str | None:
    source_parts = _package_parts(source_rel)
    if len(source_parts) < 2 or source_parts[0] != "wameed":
        return "package source is outside the approved wameed package tree"
    source_component = source_parts[1]
    source_subpackage = source_parts[2] if len(source_parts) >= 3 else None
    if source_component not in KNOWN_COMPONENTS:
        return f"unknown package component {source_component!r} has no approved dependency rule"
    if not target_rel.startswith("wameed/"):
        return (
            "package code must not import CLI scripts, legacy wrappers, tests or other "
            f"non-package code ({target_rel})"
        )
    if not target_module.startswith("wameed."):
        return "package code must not import the bare package root module"
    target_component = target_module.split(".")[1]
    if target_component not in KNOWN_COMPONENTS:
        return f"unknown package component {target_component!r} has no approved dependency rule"
    if source_component != "runtime" and target_component == source_component:
        # Internal imports within one component are allowed; cycles are checked separately.
        return None

    if source_component in {"model", "storage", "config"}:
        if source_component == "model":
            return (
                "model must stay independent: it may not import any other project "
                "component, training control, runtime, storage or serving code"
            )
        return f"{source_component} is a lower-leaf component with no allowed project imports"

    if source_component == "tokenization":
        if target_component == "config":
            return None
        if target_component == "storage":
            if _is_prefix(target_module, "wameed.storage.atomic") or _is_prefix(
                target_module, "wameed.storage.integrity"
            ):
                return None
            return "tokenization may import only storage atomic/integrity primitives"
        return "tokenization may import only config and storage atomic/integrity primitives"

    if source_component == "data":
        if target_component in {"config", "storage", "tokenization"}:
            return None
        return "data may import only config, storage and tokenization"

    if source_component == "runtime":
        if source_subpackage == "sessions":
            if _is_prefix(target_module, "wameed.runtime.sessions"):
                return None
            if _is_prefix(target_module, "wameed.config.paths"):
                return None
            for primitive in (
                "wameed.storage.atomic",
                "wameed.storage.locks",
                "wameed.storage.integrity",
            ):
                if _is_prefix(target_module, primitive):
                    return None
            return (
                "runtime.sessions must stay lightweight: it may import only the standard "
                "library, config.paths and storage atomic/locks/integrity primitives"
            )
        if source_subpackage in {"checkpoints", "loading"}:
            if _is_prefix(target_module, "wameed.runtime.sessions"):
                return "runtime.checkpoints and runtime.loading must not import runtime.sessions"
            if source_subpackage == "checkpoints" and _is_prefix(
                target_module, "wameed.runtime.loading"
            ):
                return "runtime.checkpoints must not import runtime.loading"
            if source_subpackage == "loading" and _is_prefix(
                target_module, "wameed.runtime.checkpoints"
            ):
                return "runtime.loading must not import runtime.checkpoints"
            if target_component in {"config", "storage", "model", "tokenization", "runtime"}:
                return None
            return "runtime may import only config, storage, model, tokenization and internal runtime modules"
        if target_component in {"config", "storage", "model", "tokenization", "runtime"}:
            return None
        return "runtime may import only config, storage, model, tokenization and internal runtime modules"

    if source_component == "training":
        if target_component in {"config", "model", "tokenization", "data"}:
            return None
        if target_component == "storage":
            if _is_prefix(target_module, "wameed.storage.atomic") or _is_prefix(
                target_module, "wameed.storage.integrity"
            ):
                return None
            return "training may import only storage atomic/integrity primitives"
        if target_component == "runtime":
            if _is_prefix(target_module, "wameed.runtime.checkpoints") or _is_prefix(
                target_module, "wameed.runtime.loading"
            ):
                return None
            return (
                "training may import only runtime.checkpoints and runtime.loading, "
                "never runtime.sessions directly"
            )
        return (
            "training may import only config, storage atomic/integrity, model, "
            "tokenization, data, runtime.checkpoints and runtime.loading"
        )

    if source_component == "evaluation":
        if target_component in {"config", "model", "tokenization", "data"}:
            return None
        if target_component == "runtime":
            if _is_prefix(target_module, "wameed.runtime.loading"):
                return None
            return "evaluation may import only runtime.loading, never runtime.sessions or runtime.checkpoints"
        return "evaluation may import only config, model, tokenization, data and runtime.loading"

    if source_component == "serving":
        if target_component in {"config", "model", "tokenization"}:
            return None
        if target_component == "runtime":
            if _is_prefix(target_module, "wameed.runtime.loading"):
                return None
            return "serving may import only runtime.loading"
        return "serving may import only config, model, tokenization and runtime.loading"

    if source_component == "export":
        if target_component in {"config", "storage", "model", "tokenization"}:
            return None
        if target_component == "runtime":
            if _is_prefix(target_module, "wameed.runtime.loading"):
                return None
            return "export may import only runtime.loading"
        return "export may import only config, storage, model, tokenization and runtime.loading"

    return f"no dependency rule for component {source_component!r}"


def _stdlib_only_requirement(rel: str) -> str | None:
    """Return the stdlib-only policy label for a project source path, if any."""
    parts = _package_parts(rel)
    if not parts or parts[0] != "wameed":
        return None
    if Path(rel).name == "__init__.py":
        return "package initializer"
    if len(parts) >= 2 and parts[1] in STDLIB_ONLY_COMPONENTS:
        return parts[1]
    if len(parts) >= 3 and parts[1] == "runtime" and parts[2] == "sessions":
        return "runtime.sessions"
    return None


def _validate_third_party_imports(imports: Iterable[ThirdPartyImport]) -> list[Violation]:
    violations: list[Violation] = []
    for imp in imports:
        requirement = _stdlib_only_requirement(imp.source)
        if requirement is None:
            continue
        if requirement == "package initializer":
            reason = (
                "package initializer must stay lightweight: it may import only the standard "
                f"library, never third-party module {imp.top_module!r}"
            )
        elif requirement == "runtime.sessions":
            reason = (
                "runtime.sessions must stay lightweight: it may import only the standard "
                "library, config.paths and storage atomic/locks/integrity primitives, never "
                f"third-party module {imp.top_module!r}"
            )
        else:
            reason = (
                f"{requirement} is a standard-library-only component: it may not import "
                f"third-party module {imp.top_module!r}"
            )
        violations.append(Violation(imp, reason))
    violations.sort(key=lambda v: (v.edge.source, v.edge.line, v.edge.col, v.edge.target))
    return violations


def _validate_package_edges(edges: Iterable[ImportEdge]) -> list[Violation]:
    violations: list[Violation] = []
    for edge in edges:
        if not edge.source.startswith("wameed/"):
            continue
        if Path(edge.source).name == "__init__.py":
            violations.append(
                Violation(
                    edge,
                    "package initializer must stay lightweight and import no project modules",
                )
            )
            continue
        reason = _package_rule_reason(
            edge.source, edge.source_module, edge.target, edge.target_module
        )
        if reason is not None:
            violations.append(Violation(edge, reason))
    violations.sort(key=lambda v: (v.edge.source, v.edge.line, v.edge.col, v.edge.target))
    return violations


def _find_cycles(edges: Iterable[ImportEdge]) -> list[CycleEvidence]:
    first_edge: dict[tuple[str, str], ImportEdge] = {}
    nodes: set[str] = set()
    for edge in sorted(edges, key=lambda e: (e.source, e.target, e.line, e.col)):
        nodes.add(edge.source)
        nodes.add(edge.target)
        first_edge.setdefault((edge.source, edge.target), edge)
    adjacency: dict[str, list[str]] = defaultdict(list)
    for source, target in sorted(first_edge):
        adjacency[source].append(target)

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in adjacency.get(node, []):
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            components.append(sorted(component))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)

    cycles: list[CycleEvidence] = []
    for component in sorted(components):
        if len(component) == 1:
            only = component[0]
            if (only, only) not in first_edge:
                continue
            edge = first_edge[(only, only)]
            cycles.append(CycleEvidence(files=(only,), edges=(edge,)))
            continue
        allowed = set(component)
        start = component[0]
        work: list[tuple[str, list[str], list[ImportEdge]]] = [(start, [start], [])]
        found: list[ImportEdge] | None = None
        while work and found is None:
            node, path, path_edges = work.pop()
            for nxt in adjacency.get(node, []):
                if nxt not in allowed:
                    continue
                edge = first_edge[(node, nxt)]
                if nxt == start:
                    found = path_edges + [edge]
                    break
                if nxt not in path:
                    work.append((nxt, path + [nxt], path_edges + [edge]))
        if found is not None:
            cycles.append(CycleEvidence(files=tuple(component), edges=tuple(found)))
    return cycles


def analyze_project(root: Path | str = PROJECT_ROOT) -> Analysis:
    root_path = Path(root).resolve()
    sources = discover_sources(root_path)
    file_set = set(sources)
    index = {module_name_for(rel): rel for rel in sources}

    all_edges: list[ImportEdge] = []
    unresolved: list[str] = []
    third_party: list[ThirdPartyImport] = []
    dynamic: list[DynamicImport] = []
    for rel in sources:
        source_text = (root_path / rel).read_text(encoding="utf-8")
        tree = ast.parse(source_text, filename=rel)
        edges, missing, externals = _import_records(
            root_path, rel, tree, source_text, index, file_set
        )
        all_edges.extend(edges)
        unresolved.extend(missing)
        third_party.extend(externals)
        dynamic.extend(_dynamic_imports(rel, tree))

    all_edges.sort(key=lambda e: (e.source, e.line, e.col, e.target, e.module_text))
    unresolved.sort()
    third_party.sort(key=lambda i: (i.source, i.line, i.col, i.target, i.form))
    dynamic.sort(key=lambda d: (d.source, d.line, d.col, d.call))

    package_edges = tuple(e for e in all_edges if e.source.startswith("wameed/"))
    entrypoint_edges = tuple(
        e for e in all_edges if not e.source.startswith("wameed/") and e.target.startswith("wameed/")
    )
    legacy_edges = tuple(
        e for e in all_edges if not e.source.startswith("wameed/") and not e.target.startswith("wameed/")
    )
    violations = list(_validate_package_edges(package_edges))
    violations.extend(_validate_third_party_imports(third_party))
    violations.sort(key=lambda v: (v.edge.source, v.edge.line, v.edge.col, v.edge.target))
    cycles = tuple(_find_cycles(all_edges))
    limitations = tuple(
        f"{d.source}:{d.line}:{d.col}: {d.limitation}"
        for d in dynamic
        if d.limitation is not None
    )
    return Analysis(
        root=root_path,
        sources=tuple(sources),
        edges=tuple(all_edges),
        package_edges=package_edges,
        entrypoint_edges=entrypoint_edges,
        legacy_edges=legacy_edges,
        third_party_imports=tuple(third_party),
        violations=tuple(violations),
        cycles=cycles,
        dynamic_imports=tuple(dynamic),
        stdlib_dynamic_imports=tuple(d for d in dynamic if d.classification == "stdlib"),
        limitations=limitations,
        unresolved_imports=tuple(unresolved),
    )


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _analyze_fixture(files: dict[str, str]) -> Analysis:
    """Write an isolated temporary fixture tree and analyze it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_tree(root, files)
        return analyze_project(root)


def _valid_package_files() -> dict[str, str]:
    return {
        "wameed/__init__.py": "",
        "wameed/model/__init__.py": "",
        "wameed/model/layers.py": "import math\n\nclass Layer:\n    pass\n",
        "wameed/config/__init__.py": "",
        "wameed/config/paths.py": "from pathlib import Path\n",
        "wameed/storage/__init__.py": "",
        "wameed/storage/atomic.py": "def atomic_write(path, data):\n    return None\n",
        "wameed/storage/locks.py": "",
        "wameed/storage/integrity.py": "",
        "wameed/tokenization/__init__.py": "",
        "wameed/tokenization/prompts.py": "from wameed.config import paths\n",
        "wameed/data/__init__.py": "",
        "wameed/data/datasets.py": "from wameed.tokenization.prompts import *\n",
        "wameed/data/build/__init__.py": "",
        "wameed/data/build/pretrain.py": "from wameed.config import paths\n",
        "wameed/runtime/__init__.py": "",
        "wameed/runtime/sessions/__init__.py": "",
        "wameed/runtime/sessions/state.py": (
            "import os as operating_system\n"
            "from pathlib import Path as StdPath\n"
            "from wameed.config.paths import Path as ProjectPath\n"
            "from wameed.storage.atomic import atomic_write\n"
            "from . import registry\n"
        ),
        "wameed/runtime/sessions/registry.py": "REGISTRY = {}\n",
        "wameed/runtime/checkpoints/__init__.py": "",
        "wameed/runtime/checkpoints/writer.py": (
            "from wameed.model.layers import Layer\n"
            "from wameed.storage.atomic import atomic_write\n"
            "from wameed.config import paths\n"
        ),
        "wameed/runtime/loading/__init__.py": "",
        "wameed/runtime/loading/model_loader.py": (
            "from wameed.model.layers import Layer\n\n"
            "def load_model():\n"
            "    return Layer\n"
        ),
        "wameed/training/__init__.py": "",
        "wameed/training/engine.py": (
            "from wameed.model.layers import Layer\n"
            "from wameed.runtime.checkpoints.writer import atomic_write\n"
            "from wameed.runtime.loading.model_loader import load_model\n"
            "from wameed.data.datasets import *\n"
            "from wameed.storage.atomic import atomic_write as aw\n"
            "\n"
            "def build():\n"
            "    from wameed.runtime.loading.model_loader import load_model as inner\n"
            "    return inner\n"
        ),
        "wameed/training/strategies/__init__.py": "",
        "wameed/training/strategies/base.py": "class TrainingStrategy:\n    pass\n",
        "wameed/training/strategies/pretrain.py": (
            "from wameed.data.datasets import *\n"
            "from wameed.training.strategies.base import TrainingStrategy\n"
        ),
        "wameed/training/strategies/full_sft.py": (
            "from wameed.tokenization.prompts import *\n"
            "from wameed.training.strategies.base import TrainingStrategy\n"
        ),
        "wameed/evaluation/__init__.py": "",
        "wameed/evaluation/inference.py": "from wameed.runtime.loading.model_loader import load_model\n",
        "wameed/serving/__init__.py": "",
        "wameed/serving/api.py": (
            "from wameed.model.layers import Layer\n"
            "from wameed.runtime.loading.model_loader import load_model\n"
        ),
        "wameed/export/__init__.py": "",
        "wameed/export/transformers.py": (
            "from wameed.storage.integrity import *\n"
            "from wameed.runtime.loading.model_loader import load_model\n"
        ),
        "scripts/tool.py": "from wameed.config.paths import Path as ProjectPath\n",
        "eval_llm.py": "from wameed.evaluation.inference import *\n",
        "trainer/train_pretrain.py": (
            "from wameed.training.strategies import pretrain as pretrain_strategy\n"
        ),
    }


class ImportBoundaryTests(unittest.TestCase):
    def test_project_root_derived_and_real_scan_nonempty(self) -> None:
        self.assertEqual(PROJECT_ROOT, Path(__file__).resolve().parents[2])
        result = analyze_project(PROJECT_ROOT)
        self.assertTrue(result.sources)
        self.assertEqual(result.root, PROJECT_ROOT)
        self.assertIn("trainer/session_manager.py", result.sources)
        self.assertIn("model/model_wameed.py", result.sources)
        self.assertIn("scripts/training_session.py", result.sources)
        self.assertIn("eval_llm.py", result.sources)
        for rel in result.sources:
            parts = Path(rel).parts
            self.assertFalse(
                any(part in EXCLUDED_PARTS for part in parts),
                f"excluded local/environment path scanned: {rel}",
            )
            if len(parts) > 1:
                self.assertNotIn(parts[0], TOP_LEVEL_EXCLUDED_DIRS)

    def test_current_tree_has_no_cycles_or_package_violations(self) -> None:
        result = analyze_project(PROJECT_ROOT)
        self.assertEqual([], list(result.cycles))
        self.assertEqual([], list(result.violations))
        self.assertEqual([], list(result.limitations))
        self.assertEqual([], list(result.unresolved_imports))
        self.assertTrue(result.legacy_edges)
        self.assertTrue(result.third_party_imports)
        for item in result.third_party_imports:
            self.assertNotIn(item.top_module, STDLIB_MODULES)
            self.assertNotIn(item.top_module, PROJECT_TOP_LEVEL)
        known_legacy = [
            e
            for e in result.legacy_edges
            if e.source == "trainer/validation.py"
            and e.target == "dataset/lm_dataset.py"
            and e.line > 0
            and "from dataset.lm_dataset import" in e.statement
        ]
        self.assertTrue(known_legacy, "expected legacy trainer->dataset import edge")
        self.assertTrue(
            any(e.resolution in {"sibling", "alias"} for e in result.legacy_edges),
            "expected common local alias or sibling resolution in real sources",
        )
        for edge in result.legacy_edges:
            self.assertFalse(edge.source.startswith("wameed/"))
            self.assertFalse(edge.target.startswith("wameed/"))
        for edge in result.package_edges:
            self.assertTrue(edge.source.startswith("wameed/"))

    def test_empty_scan_cannot_silently_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EmptyScanError):
                analyze_project(Path(tmp))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "out/local.py": "x = 1\n",
                    "venv/site.py": "x = 1\n",
                    ".local/private.py": "x = 1\n",
                    "runs/child.py": "x = 1\n",
                    "__pycache__/cache.py": "x = 1\n",
                    "build/generated.py": "x = 1\n",
                    "dist/generated.py": "x = 1\n",
                },
            )
            with self.assertRaises(EmptyScanError):
                analyze_project(root)

    def test_valid_target_graph_and_allowed_cli_to_package_dependency(self) -> None:
        result = _analyze_fixture(_valid_package_files())
        self.assertEqual([], [v.evidence() for v in result.violations])
        self.assertEqual([], list(result.cycles))
        self.assertEqual([], list(result.unresolved_imports))
        self.assertEqual((), result.third_party_imports)
        self.assertTrue(result.package_edges)
        self.assertTrue(all(e.target.startswith("wameed/") for e in result.package_edges))
        # Approved nested paths remain inside the scan.
        self.assertIn("wameed/data/build/pretrain.py", result.sources)
        self.assertIn("wameed/runtime/checkpoints/writer.py", result.sources)
        cli_edges = [
            e
            for e in result.entrypoint_edges
            if e.source == "scripts/tool.py"
            and e.target == "wameed/config/paths.py"
            and e.line == 1
        ]
        self.assertTrue(cli_edges, "allowed CLI-to-package edge was not recorded")
        self.assertTrue(
            any(
                e.source == "eval_llm.py"
                and e.target == "wameed/evaluation/inference.py"
                for e in result.entrypoint_edges
            )
        )
        legacy_wrapper_edges = [
            e
            for e in result.entrypoint_edges
            if e.source == "trainer/train_pretrain.py"
            and e.target == "wameed/training/strategies/pretrain.py"
        ]
        self.assertTrue(
            legacy_wrapper_edges,
            "legacy wrapper-to-package edge was not recorded",
        )
        # Function-nested import resolved with its own line evidence.
        nested = [
            e
            for e in result.package_edges
            if e.source == "wameed/training/engine.py"
            and e.target == "wameed/runtime/loading/model_loader.py"
            and e.line == 8
        ]
        self.assertTrue(nested, "nested function import was not resolved")
        # Valid training strategies are positive coverage too.
        strategy_edges = {
            (e.source, e.target)
            for e in result.package_edges
            if e.source.startswith("wameed/training/strategies/")
        }
        self.assertIn(
            ("wameed/training/strategies/pretrain.py",
             "wameed/training/strategies/base.py"),
            strategy_edges,
        )
        self.assertIn(
            ("wameed/training/strategies/full_sft.py",
             "wameed/training/strategies/base.py"),
            strategy_edges,
        )
        # Lightweight sessions dependencies are allowed; package init files are empty.
        sessions_targets = {
            e.target for e in result.package_edges if e.source == "wameed/runtime/sessions/state.py"
        }
        self.assertIn("wameed/config/paths.py", sessions_targets)
        self.assertIn("wameed/storage/atomic.py", sessions_targets)
        self.assertIn("wameed/runtime/sessions/registry.py", sessions_targets)

    def test_scans_nested_data_build_and_reports_forbidden_legacy_import(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/config/__init__.py": "",
                "wameed/config/paths.py": "",
                "wameed/data/__init__.py": "",
                "wameed/data/build/__init__.py": "",
                "wameed/data/build/pretrain.py": (
                    "from trainer.legacy import thing\n"
                    "VALUE = thing\n"
                ),
                "wameed/runtime/__init__.py": "",
                "wameed/runtime/checkpoints/__init__.py": "",
                "wameed/runtime/checkpoints/writer.py": (
                    "from wameed.config import paths\n"
                ),
                "trainer/legacy.py": "thing = 1\n",
                "build/generated.py": "GENERATED = True\n",
                "dist/generated.py": "GENERATED = True\n",
            }
        )
        self.assertIn("wameed/data/build/pretrain.py", result.sources)
        self.assertIn("wameed/runtime/checkpoints/writer.py", result.sources)
        self.assertNotIn("build/generated.py", result.sources)
        self.assertNotIn("dist/generated.py", result.sources)
        self.assertEqual(1, len(result.violations), [v.evidence() for v in result.violations])
        violation = result.violations[0]
        self.assertEqual("wameed/data/build/pretrain.py", violation.edge.source)
        self.assertEqual("trainer/legacy.py", violation.edge.target)
        self.assertEqual("trainer.legacy", violation.edge.target_module)
        self.assertEqual(1, violation.edge.line)
        self.assertIn("must not import CLI scripts, legacy wrappers", violation.reason)
        evidence = violation.evidence()
        self.assertIn("wameed/data/build/pretrain.py:1", evidence)
        self.assertIn("trainer/legacy.py", evidence)
        self.assertEqual([], list(result.cycles))
        self.assertTrue(
            any(
                e.source == "wameed/runtime/checkpoints/writer.py"
                and e.target == "wameed/config/paths.py"
                for e in result.package_edges
            ),
            "nested runtime/checkpoints edge was not scanned",
        )

    def test_detects_direct_reverse_import_nested_in_function(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/storage/__init__.py": "",
                "wameed/storage/atomic.py": (
                    "def write():\n"
                    "    from wameed.training.engine import TrainingEngine\n"
                    "    return TrainingEngine\n"
                ),
                "wameed/training/__init__.py": "",
                "wameed/training/engine.py": "class TrainingEngine:\n    pass\n",
            }
        )
        self.assertEqual(1, len(result.violations))
        violation = result.violations[0]
        self.assertEqual("wameed/storage/atomic.py", violation.edge.source)
        self.assertEqual("wameed/training/engine.py", violation.edge.target)
        self.assertEqual("wameed.training.engine", violation.edge.target_module)
        self.assertEqual(2, violation.edge.line)
        self.assertIn("from wameed.training.engine import TrainingEngine", violation.edge.statement)
        self.assertIn("wameed/storage/atomic.py:2", violation.evidence())
        self.assertIn("wameed/training/engine.py", violation.evidence())
        self.assertIn("lower-leaf", violation.reason)
        self.assertEqual([], list(result.cycles))

    def test_detects_relative_reverse_import(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/model/__init__.py": "",
                "wameed/model/layers.py": (
                    "from ..training.engine import TrainingEngine\n"
                    "class Layer:\n    pass\n"
                ),
                "wameed/training/__init__.py": "",
                "wameed/training/engine.py": "class TrainingEngine:\n    pass\n",
            }
        )
        self.assertEqual(1, len(result.violations))
        violation = result.violations[0]
        self.assertTrue(violation.edge.relative)
        self.assertEqual("relative", violation.edge.resolution)
        self.assertEqual("wameed/model/layers.py", violation.edge.source)
        self.assertEqual("wameed/training/engine.py", violation.edge.target)
        self.assertEqual("wameed.training.engine", violation.edge.target_module)
        self.assertIn("..training.engine", violation.edge.statement)
        self.assertIn("wameed/model/layers.py:1", violation.evidence())
        self.assertIn("wameed/training/engine.py", violation.evidence())
        self.assertIn("model must stay independent", violation.reason)

    def test_detects_forbidden_model_dependency(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/model/__init__.py": "",
                "wameed/model/layers.py": (
                    "from wameed.runtime.sessions.state import SessionState\n"
                    "class Layer:\n    pass\n"
                ),
                "wameed/runtime/__init__.py": "",
                "wameed/runtime/sessions/__init__.py": "",
                "wameed/runtime/sessions/state.py": "class SessionState:\n    pass\n",
            }
        )
        self.assertEqual(1, len(result.violations))
        violation = result.violations[0]
        self.assertEqual("wameed/model/layers.py", violation.edge.source)
        self.assertEqual("wameed/runtime/sessions/state.py", violation.edge.target)
        self.assertIn("model must stay independent", violation.reason)
        self.assertIn("wameed/model/layers.py:1", violation.evidence())
        self.assertIn("wameed/runtime/sessions/state.py", violation.evidence())

    def test_detects_cycle_with_file_location_and_dependency_evidence(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/model/__init__.py": "",
                "wameed/model/cycle_a.py": (
                    "from .cycle_b import B\n"
                    "class A:\n    pass\n"
                ),
                "wameed/model/cycle_b.py": (
                    "from .cycle_a import A\n"
                    "class B:\n    pass\n"
                ),
            }
        )
        self.assertEqual([], list(result.violations))
        self.assertEqual(1, len(result.cycles))
        cycle = result.cycles[0]
        self.assertIn("wameed/model/cycle_a.py", cycle.files)
        self.assertIn("wameed/model/cycle_b.py", cycle.files)
        evidence = cycle.evidence()
        self.assertIn("wameed/model/cycle_a.py:1", evidence)
        self.assertIn("wameed/model/cycle_b.py:1", evidence)
        self.assertIn("cycle_a", evidence)
        self.assertIn("cycle_b", evidence)

    def test_detects_lightweight_session_and_initializer_violations(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/model/__init__.py": "",
                "wameed/model/layers.py": "class Layer:\n    pass\n",
                "wameed/runtime/__init__.py": "from wameed.model.layers import Layer\n",
                "wameed/runtime/sessions/__init__.py": "",
                "wameed/runtime/sessions/state.py": (
                    "from wameed.model.layers import Layer\n"
                    "import torch\n"
                    "class SessionState:\n    pass\n"
                ),
            }
        )
        self.assertEqual(
            3, len(result.violations), [v.evidence() for v in result.violations]
        )
        init_violations = [
            v
            for v in result.violations
            if v.edge.source == "wameed/runtime/__init__.py"
        ]
        self.assertEqual(1, len(init_violations))
        init_violation = init_violations[0]
        self.assertIn("initializer must stay lightweight", init_violation.reason)
        self.assertIn("wameed/runtime/__init__.py:1", init_violation.evidence())
        session_violations = [
            v
            for v in result.violations
            if v.edge.source == "wameed/runtime/sessions/state.py"
        ]
        self.assertEqual(2, len(session_violations))
        by_target = {v.edge.target: v for v in session_violations}
        self.assertEqual({"wameed/model/layers.py", "torch"}, set(by_target))
        project_violation = by_target["wameed/model/layers.py"]
        self.assertIn(
            "runtime.sessions must stay lightweight", project_violation.reason
        )
        self.assertEqual(1, project_violation.edge.line)
        self.assertIn(
            "wameed/runtime/sessions/state.py:1", project_violation.evidence()
        )
        torch_violation = by_target["torch"]
        self.assertIn("runtime.sessions must stay lightweight", torch_violation.reason)
        self.assertIn("third-party module 'torch'", torch_violation.reason)
        self.assertEqual(2, torch_violation.edge.line)
        self.assertEqual("import", torch_violation.edge.form)
        self.assertIn("wameed/runtime/sessions/state.py:2", torch_violation.evidence())

    def test_isolated_sessions_module_with_only_torch_is_rejected(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/runtime/__init__.py": "",
                "wameed/runtime/sessions/__init__.py": "",
                "wameed/runtime/sessions/state.py": "import torch\n",
            }
        )
        self.assertEqual(
            1, len(result.violations), [v.evidence() for v in result.violations]
        )
        violation = result.violations[0]
        self.assertEqual("wameed/runtime/sessions/state.py", violation.edge.source)
        self.assertEqual("torch", violation.edge.target)
        self.assertEqual("torch", violation.edge.target_module)
        self.assertEqual("import", violation.edge.form)
        self.assertIsNone(violation.edge.alias)
        self.assertEqual(1, violation.edge.line)
        self.assertIn("runtime.sessions must stay lightweight", violation.reason)
        self.assertIn("third-party module 'torch'", violation.reason)
        self.assertIn("wameed/runtime/sessions/state.py:1", violation.evidence())
        self.assertEqual([], list(result.cycles))

    def test_rejects_third_party_imports_in_stdlib_only_components(self) -> None:
        cases = (
            (
                "storage dotted import alias",
                {
                    "wameed/__init__.py": "",
                    "wameed/storage/__init__.py": "",
                    "wameed/storage/atomic.py": "import numpy.linalg as la\n",
                },
                "wameed/storage/atomic.py",
                "numpy.linalg",
                "numpy",
                "import",
                "la",
                "storage is a standard-library-only component",
            ),
            (
                "config from-import alias",
                {
                    "wameed/__init__.py": "",
                    "wameed/config/__init__.py": "",
                    "wameed/config/paths.py": "from yaml import safe_load as load\n",
                },
                "wameed/config/paths.py",
                "yaml",
                "yaml",
                "from",
                "load",
                "config is a standard-library-only component",
            ),
            (
                "package initializer from-import alias",
                {
                    "wameed/__init__.py": "",
                    "wameed/data/__init__.py": "",
                    "wameed/data/build/__init__.py": (
                        "from transformers import AutoModel as Model\n"
                    ),
                },
                "wameed/data/build/__init__.py",
                "transformers",
                "transformers",
                "from",
                "Model",
                "initializer must stay lightweight",
            ),
        )
        for (
            name,
            files,
            source,
            module,
            top_module,
            form,
            alias,
            reason_fragment,
        ) in cases:
            with self.subTest(case=name):
                result = _analyze_fixture(files)
                self.assertEqual(
                    1,
                    len(result.violations),
                    [v.evidence() for v in result.violations],
                )
                violation = result.violations[0]
                self.assertEqual(source, violation.edge.source)
                self.assertEqual(module, violation.edge.target)
                self.assertEqual(top_module, violation.edge.target_module)
                self.assertEqual(form, violation.edge.form)
                self.assertEqual(alias, violation.edge.alias)
                self.assertEqual(1, violation.edge.line)
                self.assertIn(reason_fragment, violation.reason)
                self.assertIn(f"third-party module {top_module!r}", violation.reason)
                self.assertIn(f"{source}:1", violation.evidence())
                self.assertEqual([], list(result.cycles))

    def test_valid_lightweight_module_allows_stdlib_aliases_and_permitted_edges(
        self,
    ) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/config/__init__.py": "",
                "wameed/config/paths.py": (
                    "import os as operating_system\n"
                    "from pathlib import Path as StdPath\n"
                ),
                "wameed/storage/__init__.py": "",
                "wameed/storage/atomic.py": (
                    "import json as json_module\n"
                    "from hashlib import sha256 as digest\n"
                ),
                "wameed/storage/locks.py": "",
                "wameed/storage/integrity.py": "",
                "wameed/runtime/__init__.py": "",
                "wameed/runtime/sessions/__init__.py": "",
                "wameed/runtime/sessions/state.py": (
                    "import os as operating_system\n"
                    "from pathlib import Path as StdPath\n"
                    "from hashlib import sha256 as digest\n"
                    "from wameed.config.paths import Path as ProjectPath\n"
                    "from wameed.storage.atomic import atomic_write\n"
                    "from wameed.storage.locks import Lock\n"
                    "from wameed.storage.integrity import verify\n"
                    "from . import registry\n"
                ),
                "wameed/runtime/sessions/registry.py": "REGISTRY = {}\n",
                "wameed/model/__init__.py": "",
                "wameed/model/layers.py": "import torch\n\nclass Layer:\n    pass\n",
            }
        )
        self.assertEqual([], [v.evidence() for v in result.violations])
        self.assertEqual([], list(result.cycles))
        session_targets = {
            e.target
            for e in result.package_edges
            if e.source == "wameed/runtime/sessions/state.py"
        }
        self.assertEqual(
            {
                "wameed/config/paths.py",
                "wameed/storage/atomic.py",
                "wameed/storage/locks.py",
                "wameed/storage/integrity.py",
                "wameed/runtime/sessions/registry.py",
            },
            session_targets,
        )
        # Third-party imports are tracked only where policy allows them.
        self.assertEqual(
            {"wameed/model/layers.py"},
            {item.source for item in result.third_party_imports},
        )
        model_imports = [
            item
            for item in result.third_party_imports
            if item.source == "wameed/model/layers.py"
        ]
        self.assertEqual(1, len(model_imports))
        self.assertEqual("torch", model_imports[0].top_module)

    def test_runtime_loading_and_checkpoints_cannot_import_each_other(self) -> None:
        cases = (
            ("loading_imports_checkpoints", "loading", "checkpoints"),
            ("checkpoints_imports_loading", "checkpoints", "loading"),
        )
        for name, source_subpackage, target_subpackage in cases:
            with self.subTest(case=name):
                source = f"wameed/runtime/{source_subpackage}/"
                target = f"wameed/runtime/{target_subpackage}/"
                result = _analyze_fixture(
                    {
                        "wameed/__init__.py": "",
                        "wameed/runtime/__init__.py": "",
                        f"{source}__init__.py": "",
                        f"{target}__init__.py": "",
                        f"{source}bridge.py": (
                            f"import wameed.runtime.{target_subpackage} as target\n"
                        ),
                    }
                )
                self.assertEqual(
                    1,
                    len(result.violations),
                    [v.evidence() for v in result.violations],
                )
                violation = result.violations[0]
                self.assertEqual(f"{source}bridge.py", violation.edge.source)
                self.assertEqual(f"{target}__init__.py", violation.edge.target)
                self.assertEqual(
                    f"wameed.runtime.{target_subpackage}",
                    violation.edge.target_module,
                )
                self.assertEqual(1, violation.edge.line)
                self.assertIn("must not import", violation.reason)
                self.assertIn(f"runtime.{source_subpackage}", violation.reason)
                self.assertIn(f"runtime.{target_subpackage}", violation.reason)
                self.assertEqual([], list(result.cycles))

    def test_package_cannot_import_cli_or_legacy_wrappers(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/evaluation/__init__.py": "",
                "wameed/evaluation/inference.py": (
                    "from scripts.tool import run\n"
                    "from trainer.legacy import thing\n"
                ),
                "scripts/tool.py": "def run():\n    pass\n",
                "trainer/legacy.py": "thing = 1\n",
            }
        )
        self.assertEqual(2, len(result.violations))
        targets = {v.edge.target for v in result.violations}
        self.assertEqual({"scripts/tool.py", "trainer/legacy.py"}, targets)
        for violation in result.violations:
            self.assertIn("must not import CLI scripts, legacy wrappers", violation.reason)
            self.assertIn("wameed/evaluation/inference.py:", violation.evidence())
        # Legacy code outside the package is still tracked separately, not as package edges.
        wrapper_edges = [
            e for e in result.legacy_edges if e.source == "trainer/legacy.py"
        ]
        self.assertEqual([], wrapper_edges)

    def test_reports_dynamic_import_limitations(self) -> None:
        result = _analyze_fixture(
            {
                "wameed/__init__.py": "",
                "wameed/config/__init__.py": "",
                "wameed/config/paths.py": (
                    "import importlib\n"
                    "h = __import__('hashlib')\n"
                    "p = importlib.import_module('wameed.config.paths')\n"
                    "j = importlib.import_module('json')\n"
                    "t = importlib.import_module('yaml')\n"
                ),
                "wameed/model/__init__.py": "",
                "wameed/model/layers.py": "class Layer:\n    pass\n",
                "wameed/data/__init__.py": "",
                "wameed/data/builder.py": (
                    "import importlib\n"
                    "def load(name):\n"
                    "    return importlib.import_module('wameed.model.layers')\n"
                    "def load_any(name):\n"
                    "    return __import__(name)\n"
                ),
            }
        )
        self.assertEqual([], list(result.violations))
        self.assertEqual(3, len(result.limitations), "\n".join(result.limitations))
        expected_prefixes = (
            "wameed/config/paths.py:3:",
            "wameed/data/builder.py:3:",
            "wameed/data/builder.py:5:",
        )
        for prefix, limitation in zip(expected_prefixes, result.limitations):
            self.assertTrue(
                limitation.startswith(prefix),
                f"{limitation!r} does not start with {prefix!r}",
            )
        joined = "\n".join(result.limitations)
        self.assertIn("wameed.model.layers", joined)
        self.assertIn("non-literal", joined)
        self.assertNotIn("hashlib", joined)
        self.assertNotIn("import_module('json')", joined)
        self.assertNotIn("import_module('yaml')", joined)

        self.assertEqual(
            ["hashlib", "json"],
            [item.target for item in result.stdlib_dynamic_imports],
        )
        for item in result.stdlib_dynamic_imports:
            self.assertEqual("stdlib", item.classification)
            self.assertIsNone(item.limitation)
            self.assertIn("literal standard-library dynamic import", item.evidence())

        dynamic_by_location = {
            (item.source, item.line): item for item in result.dynamic_imports
        }
        hashlib_item = dynamic_by_location[("wameed/config/paths.py", 2)]
        self.assertEqual("hashlib", hashlib_item.target)
        self.assertEqual("stdlib", hashlib_item.classification)
        self.assertIsNone(hashlib_item.limitation)
        json_item = dynamic_by_location[("wameed/config/paths.py", 4)]
        self.assertEqual("json", json_item.target)
        self.assertEqual("stdlib", json_item.classification)
        self.assertIsNone(json_item.limitation)
        yaml_item = dynamic_by_location[("wameed/config/paths.py", 5)]
        self.assertEqual("yaml", yaml_item.target)
        self.assertEqual("third_party", yaml_item.classification)
        self.assertIsNone(yaml_item.limitation)
        project_item = dynamic_by_location[("wameed/config/paths.py", 3)]
        self.assertEqual("wameed.config.paths", project_item.target)
        self.assertEqual("project", project_item.classification)
        self.assertIsNotNone(project_item.limitation)
        non_literal = dynamic_by_location[("wameed/data/builder.py", 5)]
        self.assertIsNone(non_literal.target)
        self.assertEqual("unresolved", non_literal.classification)
        self.assertIsNotNone(non_literal.limitation)
        self.assertIn("non-literal", non_literal.limitation)


if __name__ == "__main__":
    unittest.main(verbosity=2)
