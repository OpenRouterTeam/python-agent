"""Port of upstream `startup-import-closure.test.ts`.

Upstream keeps `@openrouter/sdk` out of the static import graph of its light entry points
(tool, tool types, stop conditions). The same source modules are checked here. In Python,
`import openrouter_agent.tool` still runs the package's `__init__`, which loads the SDK, so this
pins the modules' own dependencies, not the import time.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Iterator, List, Set, Tuple

import pytest

import openrouter_agent

PACKAGE = Path(openrouter_agent.__file__).parent
ALLOWED_EXTERNALS = {"jsonschema", "pydantic", "pydantic_core", "typing_extensions"}


def _load_time_nodes(body: List[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements that run on import: not function bodies, not `if TYPE_CHECKING:`."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            yield from _load_time_nodes(node.orelse)
            continue
        yield node
        for field in ("body", "orelse", "finalbody"):
            yield from _load_time_nodes(getattr(node, field, []))
        for handler in getattr(node, "handlers", []):
            yield from _load_time_nodes(handler.body)


def _imports(nodes: Iterator[ast.AST]) -> Tuple[Set[str], Set[str]]:
    """`(sibling modules, top-level external packages)` named by import statements."""
    siblings: Set[str] = set()
    externals: Set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            externals.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            externals.add(str(node.module).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            siblings.update([node.module] if node.module else [alias.name for alias in node.names])
    return siblings, externals


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("entry", ["tool", "tool_types", "stop_conditions"])
def test_light_modules_never_import_the_sdk_at_load_time(entry: str) -> None:
    seen: Set[str] = set()
    externals: Set[str] = set()
    queue = [entry]
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        siblings, found = _imports(_load_time_nodes(_parse(PACKAGE / f"{module}.py").body))
        queue.extend(siblings)
        externals |= found

    assert externals - sys.stdlib_module_names - ALLOWED_EXTERNALS == set(), f"import closure: {sorted(seen)}"
