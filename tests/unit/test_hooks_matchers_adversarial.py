"""Port of upstream `hooks-matchers-adversarial.test.ts`.

The global/sticky `lastIndex` cases do not apply: Python patterns hold no position.
`test_hooks_matchers.py` pins repeated use of one pattern.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from openrouter_agent.hooks_matchers import matches_tool


@pytest.mark.parametrize(
    ("matcher", "tool_name", "expected"),
    [
        ("", "", True),
        ("", "Bash", False),
        ("Bash", "", False),
        # Regex characters in a string matcher are literal.
        ("Read.*File", "Read.*File", True),
        ("Read.*File", "ReadAnyFile", False),
        (re.compile("bash", re.IGNORECASE), "Bash", True),
        (re.compile("bash", re.IGNORECASE), "BASH", True),
        (re.compile("bash"), "Bash", False),
        # Patterns are unanchored.
        (re.compile("Read"), "ReadFile", True),
        (re.compile("Read"), "OnlyRead", True),
    ],
)
def test_string_and_pattern_edge_cases(matcher: Any, tool_name: str, expected: bool) -> None:
    assert matches_tool(matcher, tool_name) is expected


def test_throwing_function_matcher_propagates() -> None:
    def fail(name: str) -> bool:
        raise RuntimeError("matcher boom")

    with pytest.raises(RuntimeError, match="matcher boom"):
        matches_tool(fail, "Bash")


@pytest.mark.parametrize(("returned", "expected"), [(1, True), (0, False), (None, False)])
def test_function_matcher_result_is_coerced_to_bool(returned: Any, expected: bool) -> None:
    assert matches_tool(lambda name: returned, "Bash") is expected
