"""Port of upstream `shared-context.test.ts`."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest
from pydantic import BaseModel, ValidationError, field_validator, model_validator
from typing_extensions import Literal

from openrouter_agent import ToolContextStore, build_tool_execute_context, tool
from openrouter_agent.tool_types import SHARED_CONTEXT_KEY


class A(BaseModel):
    a: int


class B(BaseModel):
    b: int


class Flexible(BaseModel):
    existing: Optional[str] = None
    new_key: Optional[str] = None


class Counter(BaseModel):
    counter: Optional[int] = None


class Capped(BaseModel):
    level: int

    @field_validator("level")
    @classmethod
    def _cap(cls, value: int) -> int:
        return min(value, 0)


class Mode(BaseModel):
    mode: str

    @field_validator("mode")
    @classmethod
    def _normalize(cls, value: str) -> str:
        return value.strip().lower()


class Access(BaseModel):
    role: Literal["guest", "staff"]
    access: Literal["read", "write"]

    @model_validator(mode="after")
    def _only_staff_write(self) -> "Access":
        if self.access == "write" and self.role != "staff":
            raise ValueError("only staff may write")
        return self


def _context(
    store: Optional[ToolContextStore], name: str = "my_tool", schema: Any = None, shared_schema: Any = None
) -> Dict[str, Any]:
    owner = tool(name=name, input_schema=dict, context_schema=schema, execute=lambda params, ctx: {})
    return build_tool_execute_context(owner, {"number_of_turns": 1}, store, shared_schema)


def _assert_read_only(shared: Any) -> None:
    before = dict(shared)
    with pytest.raises(TypeError):
        shared["key"] = "changed"
    assert shared == before


def test_shared_is_empty_and_read_only_when_the_store_has_none() -> None:
    shared = _context(ToolContextStore({"my_tool": {"key": "value"}}))["shared"]
    assert shared == {}
    _assert_read_only(shared)


def test_shared_is_empty_and_read_only_without_a_store() -> None:
    shared = _context(None)["shared"]
    assert shared == {}
    _assert_read_only(shared)


def test_reads_seeded_shared_context() -> None:
    seeded = {"session_id": "abc-123", "user_id": "user-1"}
    assert _context(ToolContextStore({SHARED_CONTEXT_KEY: seeded}))["shared"] == seeded


def test_writes_shared_context_with_a_schema() -> None:
    store = ToolContextStore({})
    ctx = _context(store, shared_schema=Flexible)
    ctx["set_shared_context"]({"new_key": "value"})
    assert ctx["shared"] == {"new_key": "value"}
    assert store.get_tool_context(SHARED_CONTEXT_KEY) == {"new_key": "value"}


def test_merges_partial_values_into_shared_context() -> None:
    ctx = _context(ToolContextStore({SHARED_CONTEXT_KEY: {"existing": "data"}}), shared_schema=Flexible)
    ctx["set_shared_context"]({"new_key": "value"})
    assert ctx["shared"] == {"existing": "data", "new_key": "value"}


def test_shared_context_is_readable_across_tools() -> None:
    store = ToolContextStore({"tool_a": {"a": 1}, "tool_b": {"b": 2}})
    a, b = _context(store, "tool_a", A, Flexible), _context(store, "tool_b", B, Flexible)

    a["set_shared_context"]({"existing": "hello"})
    assert b["shared"] == {"existing": "hello"}

    b["set_shared_context"]({"new_key": "world"})
    assert a["shared"] == {"existing": "hello", "new_key": "world"}
    assert b["shared"] == {"existing": "hello", "new_key": "world"}


def test_set_shared_context_is_a_no_op_without_a_store() -> None:
    ctx = _context(None)
    ctx["set_shared_context"]({"key": "value"})
    assert ctx["shared"] == {}


def test_seeded_shared_context_is_read_only() -> None:
    _assert_read_only(_context(ToolContextStore({SHARED_CONTEXT_KEY: {"key": "value"}}))["shared"])


def test_set_shared_context_is_visible_immediately() -> None:
    ctx = _context(ToolContextStore({}), shared_schema=Counter)
    assert ctx["shared"] == {}
    ctx["set_shared_context"]({"counter": 1})
    assert ctx["shared"] == {"counter": 1}
    ctx["set_shared_context"]({"counter": 2})
    assert ctx["shared"] == {"counter": 2}


def test_seeds_shared_context_into_the_store() -> None:
    seeded = {"session_id": "sess-1", "mode": "sandbox"}
    assert ToolContextStore({SHARED_CONTEXT_KEY: seeded}).get_tool_context(SHARED_CONTEXT_KEY) == seeded


def test_shared_context_does_not_interfere_with_tool_context() -> None:
    ctx = _context(ToolContextStore({SHARED_CONTEXT_KEY: {"global": "data"}, "my_tool": {"a": 1}}), schema=A)
    assert ctx["shared"] == {"global": "data"}
    assert ctx["local"] == {"a": 1}


def test_shared_context_key() -> None:
    assert SHARED_CONTEXT_KEY == "shared"


def test_set_shared_context_stores_the_validated_value() -> None:
    ctx = _context(ToolContextStore({SHARED_CONTEXT_KEY: {"level": 0}}), shared_schema=Capped)
    ctx["set_shared_context"]({"level": 1})
    assert ctx["shared"] == {"level": 0}


def test_set_context_stores_the_validated_value() -> None:
    ctx = _context(ToolContextStore({"my_tool": {"mode": "read"}}), schema=Mode)
    ctx["set_context"]({"mode": "  WRITE "})
    assert ctx["local"] == {"mode": "write"}


def test_set_shared_context_rejects_an_update_that_breaks_a_model_level_rule() -> None:
    initial = {"role": "guest", "access": "read"}
    ctx = _context(ToolContextStore({SHARED_CONTEXT_KEY: initial}), shared_schema=Access)

    with pytest.raises(ValidationError):
        ctx["set_shared_context"]({"access": "write"})
    assert ctx["shared"] == initial

    ctx["set_shared_context"]({"role": "staff"})
    ctx["set_shared_context"]({"access": "write"})
    assert ctx["shared"] == {"role": "staff", "access": "write"}
