"""Port of upstream `tool-context.test.ts`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel, ValidationError

from openrouter_agent import ToolContextStore, build_tool_execute_context, tool
from openrouter_agent.cancellation import CancelSignal
from openrouter_agent.tool_context import ToolExecutionExtras, extract_tool_context, resolve_context

TURN = {"number_of_turns": 1}


class ApiKey(BaseModel):
    api_key: str


class Weather(BaseModel):
    api_key: str
    db_url: str


class Count(BaseModel):
    count: int


class Session(BaseModel):
    session_id: Optional[str] = None


class Query(BaseModel):
    query: str


class Progress(BaseModel):
    progress: int


class Result(BaseModel):
    result: str


def _context(
    store: Optional[ToolContextStore],
    name: str = "my_tool",
    schema: Any = None,
    shared_schema: Any = None,
    extras: Optional[ToolExecutionExtras] = None,
) -> Dict[str, Any]:
    owner = tool(name=name, input_schema=dict, context_schema=schema, execute=lambda params, ctx: {})
    return build_tool_execute_context(owner, TURN, store, shared_schema, extras)


# -- ToolContextStore ------------------------------------------------------------


def test_store_initializes_with_provided_values() -> None:
    initial = {"get_weather": {"api_key": "sk-123"}, "db_query": {"db_url": "postgres://..."}}
    assert ToolContextStore(initial).get_snapshot() == initial


def test_get_snapshot_returns_a_copy() -> None:
    store = ToolContextStore({"my_tool": {"key": "value"}})
    first, second = store.get_snapshot(), store.get_snapshot()
    assert first == second
    assert first is not second


def test_gets_tool_context_by_name() -> None:
    store = ToolContextStore({"get_weather": {"api_key": "sk-123"}})
    assert store.get_tool_context("get_weather") == {"api_key": "sk-123"}
    assert store.get_tool_context("nonexistent") == {}


def test_set_tool_context_notifies_listeners() -> None:
    store = ToolContextStore({"get_weather": {"api_key": "old"}})
    snapshots: List[Any] = []
    store.subscribe(snapshots.append)

    store.set_tool_context("get_weather", {"api_key": "new"})

    assert store.get_tool_context("get_weather") == {"api_key": "new"}
    assert snapshots == [{"get_weather": {"api_key": "new"}}]


def test_merge_tool_context_merges_and_notifies_once() -> None:
    store = ToolContextStore({"my_tool": {"a": 1, "b": 2}})
    snapshots: List[Any] = []
    store.subscribe(snapshots.append)

    store.merge_tool_context("my_tool", {"b": 3, "c": 4})

    assert store.get_tool_context("my_tool") == {"a": 1, "b": 3, "c": 4}
    assert len(snapshots) == 1


def test_unsubscribing_stops_notifications() -> None:
    store = ToolContextStore({})
    snapshots: List[Any] = []
    unsubscribe = store.subscribe(snapshots.append)
    store.set_tool_context("my_tool", {"key": "value1"})
    assert len(snapshots) == 1

    unsubscribe()
    store.set_tool_context("my_tool", {"key": "value2"})
    assert len(snapshots) == 1


def test_get_tool_context_returns_a_defensive_copy() -> None:
    store = ToolContextStore({"my_tool": {"key": "original"}})
    store.get_tool_context("my_tool")["key"] = "mutated"
    assert store.get_tool_context("my_tool") == {"key": "original"}


# -- build_tool_execute_context --------------------------------------------------


def test_gives_each_context_its_own_never_aborted_signal() -> None:
    """A shared signal would accumulate listeners for the lifetime of the process."""
    store = ToolContextStore({})
    first, second = _context(store)["signal"], _context(store)["signal"]
    assert isinstance(first, CancelSignal)
    assert isinstance(second, CancelSignal)
    assert first is not second
    assert first.aborted is False


def test_prefers_a_caller_supplied_signal() -> None:
    signal = CancelSignal()
    assert _context(ToolContextStore({}), extras=ToolExecutionExtras(signal=signal))["signal"] is signal


def test_returns_a_flat_context_with_local_shared_and_setters() -> None:
    ctx = _context(ToolContextStore({"get_weather": {"api_key": "sk-123"}}), "get_weather", ApiKey)
    assert ctx["number_of_turns"] == 1
    assert ctx["local"] == {"api_key": "sk-123"}
    assert ctx["shared"] == {}
    assert callable(ctx["set_context"])
    assert callable(ctx["set_shared_context"])


def test_set_context_mutates_the_store() -> None:
    store = ToolContextStore({"get_weather": {"api_key": "old"}})
    _context(store, "get_weather", ApiKey)["set_context"]({"api_key": "new"})
    assert store.get_tool_context("get_weather") == {"api_key": "new"}


def test_set_context_validates_against_the_schema() -> None:
    store = ToolContextStore({"my_tool": {"count": 0}})
    with pytest.raises(ValidationError):
        _context(store, schema=Count)["set_context"]({"count": "not a number"})
    assert store.get_tool_context("my_tool") == {"count": 0}


def test_set_context_drops_unknown_keys_and_keeps_stored_ones() -> None:
    store = ToolContextStore({"my_tool": {"api_key": "old", "extra": "extra"}})
    _context(store, schema=ApiKey)["set_context"]({"api_key": "new", "not_in_schema": "ignored"})
    assert store.get_tool_context("my_tool") == {"api_key": "new", "extra": "extra"}


def test_set_context_is_a_no_op_without_a_schema() -> None:
    store = ToolContextStore({"my_tool": {"key": "value"}})
    _context(store)["set_context"]({"key": "new"})
    assert store.get_tool_context("my_tool") == {"key": "value"}


def test_local_context_is_empty_without_a_store() -> None:
    ctx = _context(None)
    assert ctx["number_of_turns"] == 1
    assert ctx["local"] == {}


def test_set_context_notifies_store_listeners() -> None:
    store = ToolContextStore({"get_weather": {"api_key": "old"}})
    ctx = _context(store, "get_weather", ApiKey)
    snapshots: List[Any] = []
    store.subscribe(snapshots.append)

    ctx["set_context"]({"api_key": "new"})

    assert snapshots == [{"get_weather": {"api_key": "new"}}]


# -- resolve_context -------------------------------------------------------------


async def test_resolve_context_returns_empty_for_none() -> None:
    assert await resolve_context(None, TURN) == {}


async def test_resolve_context_returns_a_static_value() -> None:
    value = {"get_weather": {"api_key": "sk-123"}}
    assert await resolve_context(value, TURN) == value


async def test_resolve_context_resolves_a_sync_function() -> None:
    resolved = await resolve_context(lambda turn: {"my_tool": {"turn": turn["number_of_turns"]}}, TURN)
    assert resolved == {"my_tool": {"turn": 1}}


async def test_resolve_context_resolves_an_async_function() -> None:
    async def resolve(turn: Any) -> Dict[str, Any]:
        return {"my_tool": {"turn": turn["number_of_turns"] + 1}}

    assert await resolve_context(resolve, TURN) == {"my_tool": {"turn": 2}}


# -- extract_tool_context --------------------------------------------------------


def test_extract_tool_context_validates_one_tools_context() -> None:
    values = {"api_key": "sk-123", "db_url": "pg://"}
    store = ToolContextStore({"get_weather": values, "other_tool": {"extra": "x"}})
    assert extract_tool_context(store, "get_weather", Weather) == values


def test_extract_tool_context_is_empty_without_a_schema() -> None:
    assert extract_tool_context(ToolContextStore({"my_tool": {"key": "value"}}), "my_tool", None) == {}


def test_extract_tool_context_raises_when_validation_fails() -> None:
    with pytest.raises(ValidationError):
        extract_tool_context(ToolContextStore({"my_tool": {"api_key": 123}}), "my_tool", ApiKey)


# -- tool() with context_schema --------------------------------------------------


def test_stores_context_schema_on_regular_tools() -> None:
    created = tool(name="t", input_schema=Query, context_schema=ApiKey, execute=lambda params, ctx: "x")
    assert created["function"]["context_schema"] is ApiKey


def test_context_schema_is_absent_by_default() -> None:
    created = tool(name="t", input_schema=Query, execute=lambda params, ctx: "x")
    assert "context_schema" not in created["function"]


def test_stores_context_schema_on_generator_tools() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"progress": 50}
        yield {"result": "done"}

    created = tool(
        name="gen_tool",
        input_schema=Query,
        event_schema=Progress,
        output_schema=Result,
        context_schema=Session,
        execute=execute,
    )
    assert created["function"]["context_schema"] is Session


def test_stores_context_schema_on_manual_tools() -> None:
    created = tool(name="manual_tool", input_schema=Query, context_schema=Session, execute=False)
    assert created["function"]["context_schema"] is Session


# -- persistence, live reads, isolation ------------------------------------------


def test_mutations_persist_across_calls_through_the_store() -> None:
    store = ToolContextStore({"my_tool": {"count": 0}})
    _context(store, schema=Count)["set_context"]({"count": 1})

    second = _context(store, schema=Count)
    assert second["local"]["count"] == 1
    second["set_context"]({"count": 2})

    assert _context(store, schema=Count)["local"]["count"] == 2


def test_local_reflects_set_context_immediately() -> None:
    ctx = _context(ToolContextStore({"my_tool": {"count": 0}}), schema=Count)
    assert ctx["local"]["count"] == 0
    ctx["set_context"]({"count": 42})
    assert ctx["local"]["count"] == 42


def test_local_is_read_only() -> None:
    ctx = _context(ToolContextStore({"my_tool": {"api_key": "original"}}), schema=ApiKey)
    with pytest.raises(TypeError):
        ctx["local"]["api_key"] = "changed"
    assert ctx["local"] == {"api_key": "original"}


def test_each_tool_sees_only_its_own_local_context() -> None:
    store = ToolContextStore({"get_weather": {"api_key": "weather-key"}, "db_query": {"count": 5}})
    assert _context(store, "get_weather", ApiKey)["local"] == {"api_key": "weather-key"}
    assert _context(store, "db_query", Count)["local"] == {"count": 5}


def test_mutations_do_not_leak_between_tools() -> None:
    store = ToolContextStore({"tool_a": {"count": 0}, "tool_b": {"count": 100}})
    a, b = _context(store, "tool_a", Count), _context(store, "tool_b", Count)
    a["set_context"]({"count": 1})
    assert b["local"]["count"] == 100
    assert a["local"]["count"] == 1


# -- shared context --------------------------------------------------------------


def test_reads_shared_context_from_the_store() -> None:
    store = ToolContextStore({"my_tool": {"api_key": "sk-123"}, "shared": {"session_id": "sess-abc"}})
    ctx = _context(store, schema=ApiKey, shared_schema=Session)
    assert ctx["shared"]["session_id"] == "sess-abc"
    assert ctx["local"]["api_key"] == "sk-123"


def test_set_shared_context_mutates_the_shared_store() -> None:
    store = ToolContextStore({"shared": {"session_id": "old"}})
    ctx = _context(store, shared_schema=Session)
    ctx["set_shared_context"]({"session_id": "new"})
    assert ctx["shared"]["session_id"] == "new"
    assert store.get_tool_context("shared") == {"session_id": "new"}


def test_set_shared_context_validates_against_the_schema() -> None:
    store = ToolContextStore({"shared": {"count": 0}})
    with pytest.raises(ValidationError):
        _context(store, shared_schema=Count)["set_shared_context"]({"count": "not a number"})
    assert store.get_tool_context("shared") == {"count": 0}


def test_set_shared_context_is_a_no_op_without_a_schema() -> None:
    store = ToolContextStore({"shared": {"key": "value"}})
    _context(store)["set_shared_context"]({"key": "new"})
    assert store.get_tool_context("shared") == {"key": "value"}


def test_shares_context_across_tools() -> None:
    store = ToolContextStore({"tool_a": {"api_key": "a"}, "tool_b": {"count": 1}, "shared": {"session_id": "sess-1"}})
    a = _context(store, "tool_a", ApiKey, Session)
    b = _context(store, "tool_b", Count, Session)
    assert a["shared"]["session_id"] == b["shared"]["session_id"] == "sess-1"

    a["set_shared_context"]({"session_id": "sess-2"})
    assert b["shared"]["session_id"] == "sess-2"


def test_shared_is_read_only() -> None:
    ctx = _context(ToolContextStore({"shared": {"session_id": "s"}}), shared_schema=Session)
    with pytest.raises(TypeError):
        ctx["shared"]["session_id"] = "changed"
    assert ctx["shared"] == {"session_id": "s"}


# -- reserved name ---------------------------------------------------------------


def test_rejects_the_reserved_name_shared() -> None:
    with pytest.raises(ValueError, match='Tool name "shared" is reserved'):
        tool(name="shared", input_schema=Query, execute=lambda params, ctx: "result")


def test_accepts_other_names() -> None:
    created = tool(name="my_tool", input_schema=Query, execute=lambda params, ctx: "result")
    assert created["function"]["name"] == "my_tool"
