from __future__ import annotations

import copy
from collections.abc import Mapping as MappingABC
from typing import Any, Callable, Dict, List, Mapping, Optional

from ._utils import maybe_await, validate_schema
from .tool_types import SHARED_CONTEXT_KEY, ContextInput as ContextInput


class ToolContextStore:
    def __init__(self, initial: Optional[Mapping[str, Any]] = None) -> None:
        self._contexts: Dict[str, Any] = copy.deepcopy(dict(initial or {}))
        self._subscribers: List[Callable[[Dict[str, Any]], Any]] = []

    def subscribe(self, callback: Callable[[Dict[str, Any]], Any]) -> Callable[[], None]:
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    def _notify(self) -> None:
        snapshot = self.get_snapshot()
        for callback in list(self._subscribers):
            callback(snapshot)

    def get_snapshot(self) -> Dict[str, Any]:
        return copy.deepcopy(self._contexts)

    def get_tool_context(self, tool_name: str) -> Dict[str, Any]:
        value = self._contexts.get(tool_name, {})
        return copy.deepcopy(value if isinstance(value, dict) else {})

    def set_tool_context(self, tool_name: str, context: Mapping[str, Any]) -> None:
        self._contexts[tool_name] = copy.deepcopy(dict(context))
        self._notify()

    def merge_tool_context(self, tool_name: str, partial: Mapping[str, Any]) -> None:
        current = self.get_tool_context(tool_name)
        current.update(dict(partial))
        self.set_tool_context(tool_name, current)


def _filter_schema_keys(schema: Any, value: Mapping[str, Any]) -> Dict[str, Any]:
    if schema is None:
        return dict(value)
    fields = getattr(schema, "model_fields", None)
    if fields:
        return {key: val for key, val in value.items() if key in fields}
    return dict(value)


class LiveContext(MappingABC):
    def __init__(self, getter: Callable[[], Dict[str, Any]]) -> None:
        self._getter = getter

    def __getitem__(self, key: str) -> Any:
        return self._getter()[key]

    def __iter__(self):
        return iter(self._getter())

    def __len__(self) -> int:
        return len(self._getter())

    def __repr__(self) -> str:
        return repr(self._getter())

    def __eq__(self, other: Any) -> bool:
        return self._getter() == other


def _parse_context(schema: Any, value: Mapping[str, Any]) -> Dict[str, Any]:
    if schema is None:
        return dict(value)
    validated = validate_schema(schema, dict(value))
    if hasattr(validated, "model_dump"):
        return validated.model_dump()
    if isinstance(validated, MappingABC):
        return dict(validated)
    return dict(value)


def extract_tool_context(store: ToolContextStore, key: str, schema: Any) -> Dict[str, Any]:
    """Validate the stored context for ``key`` against ``schema`` and return the parsed values."""
    return _parse_context(schema, _filter_schema_keys(schema, store.get_tool_context(key)))


async def resolve_context(context: Any, turn_context: Mapping[str, Any]) -> Dict[str, Any]:
    if context is None:
        return {}
    if callable(context):
        resolved = await maybe_await(context(turn_context))
        return dict(resolved or {})
    return dict(context)


def build_tool_execute_context(
    tool: Mapping[str, Any],
    turn_context: Optional[Mapping[str, Any]] = None,
    store: Optional[ToolContextStore] = None,
    shared_context_schema: Any = None,
) -> Dict[str, Any]:
    fn = tool.get("function", {})
    name = str(fn.get("name", ""))
    base = dict(turn_context or {})
    if store is None:
        store = ToolContextStore({})
    context_schema = fn.get("context_schema")
    if context_schema is not None:
        extract_tool_context(store, name, context_schema)
    if shared_context_schema is not None:
        extract_tool_context(store, SHARED_CONTEXT_KEY, shared_context_schema)

    def write(key: str, schema: Any, partial: Mapping[str, Any]) -> None:
        merged = store.get_tool_context(key)
        merged.update(_filter_schema_keys(schema, partial))
        store.set_tool_context(key, _parse_context(schema, merged))

    def local() -> Dict[str, Any]:
        return store.get_tool_context(name)

    def shared() -> Dict[str, Any]:
        return store.get_tool_context(SHARED_CONTEXT_KEY)

    def set_context(partial: Mapping[str, Any]) -> None:
        write(name, context_schema, partial)

    def set_shared_context(partial: Mapping[str, Any]) -> None:
        write(SHARED_CONTEXT_KEY, shared_context_schema, partial)

    base.update(
        {
            "local": LiveContext(local),
            "shared": LiveContext(shared),
            "set_context": set_context,
            "set_shared_context": set_shared_context,
        }
    )
    return base
