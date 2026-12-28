"""Counterpart of upstream `package-boundaries.test.ts`.

Upstream pins a tsconfig setting that keeps its packages apart. The boundary that
applies here: `@openrouter/agent/mcp` is out of scope, so nothing may import an MCP package.
"""

from __future__ import annotations

import ast
from pathlib import Path

import openrouter_agent


def test_no_module_imports_an_mcp_package() -> None:
    offenders = []
    for path in sorted(Path(openrouter_agent.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [str(node.module)]
            offenders += [
                f"{path.name}: {name}" for name in names if name.split(".")[0] in {"mcp", "modelcontextprotocol"}
            ]
    assert offenders == []
