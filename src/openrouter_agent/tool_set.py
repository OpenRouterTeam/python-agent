"""Declarative tool activation: static, predicate-driven, and per-situation.

Port of upstream `lib/tool-set.ts`, itself adapted from `ai-tool-set` (MIT, Chris Cook).
"""

# Adapted from ai-tool-set v1.0.0 (https://github.com/zirkelc/ai-tool-set/tree/v1.0.0):
#
# MIT License
#
# Copyright (c) 2024 Chris
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union, cast

from typing_extensions import Literal

from .tool_types import get_tool_function, is_server_tool
from .tool_set_types import (
    TOOL_SET_SNAPSHOT as TOOL_SET_SNAPSHOT,
    ActivationInput as ActivationInput,
    ActivationPredicate as ActivationPredicate,
    ConditionalMode as ConditionalMode,
    InferredTools as InferredTools,
    ResolvedToolSnapshot as ResolvedToolSnapshot,
    SituationConditionalRule as SituationConditionalRule,
    SituationConditionalRuleConfig as SituationConditionalRuleConfig,
    SituationConfig as SituationConfig,
    StatusByToolMap as StatusByToolMap,
    StatusReason as StatusReason,
    ToolDirective as ToolDirective,
    ToolSetCallModelInput as ToolSetCallModelInput,
    ToolStatusEntry as ToolStatusEntry,
)


@dataclass(frozen=True)
class _StaticEntry:
    active: bool
    source: Literal["directive", "situation"]


@dataclass(frozen=True)
class _ConditionalEntry:
    mode: ConditionalMode
    predicate: ActivationPredicate
    source: Literal["directive", "situation"]


_ActivationEntry = Union[_StaticEntry, _ConditionalEntry]
_Activation = Dict[str, _ActivationEntry]
#: A situation is stored as the entries it lays over the base activation.
_Situations = Dict[str, _Activation]


def _tool_id(tool: Mapping[str, Any]) -> str:
    if is_server_tool(tool):
        explicit = tool.get("id")
        return explicit if isinstance(explicit, str) and explicit else f"server:{tool['config']['type']}"
    return str(get_tool_function(tool)["name"])


def _index_tools(tools: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    by_id: Dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        tool_id = _tool_id(tool)
        if tool_id in by_id:
            raise ValueError(f'Duplicate tool ID: "{tool_id}"')
        by_id[tool_id] = tool
    return by_id


def _normalize_conditional_rule(situation: str, tool_id: str, rule: Any) -> _ConditionalEntry:
    if callable(rule):
        return _ConditionalEntry("activate_when", rule, "situation")
    if isinstance(rule, Mapping) and callable(rule.get("predicate")):
        mode = rule.get("mode")
        if mode is None or mode == "activate_when":
            return _ConditionalEntry("activate_when", rule["predicate"], "situation")
        if mode == "deactivate_when":
            return _ConditionalEntry("deactivate_when", rule["predicate"], "situation")
    raise ValueError(
        f'Situation "{situation}": conditional rule for tool "{tool_id}" '
        "must be a function or { mode, predicate } object"
    )


def _evaluate(entry: Optional[_ActivationEntry], activation_input: ActivationInput) -> bool:
    if entry is None:
        return True
    if isinstance(entry, _StaticEntry):
        return entry.active
    matched = entry.predicate(activation_input) is True
    return matched if entry.mode == "activate_when" else not matched


def _to_status_entry(active: bool, entry: Optional[_ActivationEntry]) -> ToolStatusEntry:
    if entry is None:
        return {"enabled": active, "reason": "default"}
    directive: ToolDirective
    if isinstance(entry, _StaticEntry):
        directive = "activate" if entry.active else "deactivate"
    else:
        directive = entry.mode
    reason: StatusReason = "situation" if entry.source == "situation" else directive
    status: ToolStatusEntry = {"enabled": active, "reason": reason, "directive": directive}
    if isinstance(entry, _ConditionalEntry):
        status["predicate"] = True
    return status


class ToolSet:
    """An ordered set of tools with per-tool activation and optional named situations.

    Immutable by default: every mutator returns a new instance. With `mutable=True`, mutators
    update the instance in place and return it. The most recent directive per tool wins.

    Tools are addressed by ID: `function.name` for client tools, and `id` (default
    `server:<config.type>`) for server tools. Construct with `create_tool_set`.
    """

    def __init__(
        self,
        tools: Sequence[Mapping[str, Any]],
        tool_by_id: Dict[str, Mapping[str, Any]],
        activation: _Activation,
        situations: _Situations,
        mutable: bool,
    ) -> None:
        """Internal. Use `create_tool_set`."""
        self._tools = tools
        self._tool_by_id = tool_by_id
        self._activation = activation
        self._situations = situations
        self._mutable = mutable

    @staticmethod
    def create(*, tools: Sequence[Mapping[str, Any]], mutable: bool = False) -> ToolSet:
        """Internal factory. Prefer `create_tool_set`."""
        return ToolSet(tools, _index_tools(tools), {}, {}, mutable)

    @property
    def tools(self) -> Sequence[Mapping[str, Any]]:
        """All tools in construction order, regardless of activation state."""
        return self._tools

    def _assert_known(self, tool_id: str) -> None:
        if tool_id not in self._tool_by_id:
            raise ValueError(f'Unknown tool: "{tool_id}"')

    def _with_entries(self, entries: _Activation) -> ToolSet:
        if self._mutable:
            self._activation.update(entries)
            return self
        return ToolSet(self._tools, self._tool_by_id, {**self._activation, **entries}, self._situations, False)

    def _with_static(self, names: Union[str, Sequence[str]], active: bool) -> ToolSet:
        ids = [names] if isinstance(names, str) else list(names)
        for tool_id in ids:
            self._assert_known(tool_id)
        return self._with_entries({tool_id: _StaticEntry(active, "directive") for tool_id in ids})

    def _with_conditional(
        self,
        name_or_map: Union[str, Mapping[str, Optional[ActivationPredicate]]],
        predicate: Optional[ActivationPredicate],
        mode: ConditionalMode,
    ) -> ToolSet:
        predicates: List[Tuple[str, ActivationPredicate]]
        if isinstance(name_or_map, str):
            if predicate is None:
                raise ValueError("activate_when/deactivate_when requires a predicate when called with a name")
            predicates = [(name_or_map, predicate)]
        elif isinstance(name_or_map, Mapping):
            # Non-callable values are skipped, as upstream.
            predicates = [(tool_id, value) for tool_id, value in name_or_map.items() if callable(value)]
        else:
            raise ValueError("activate_when/deactivate_when requires a name+predicate or predicate map")
        for tool_id, _ in predicates:
            self._assert_known(tool_id)
        return self._with_entries(
            {tool_id: _ConditionalEntry(mode, value, "directive") for tool_id, value in predicates}
        )

    def activate(self, names: Union[str, Sequence[str]]) -> ToolSet:
        """Statically enable one or more tools."""
        return self._with_static(names, True)

    def deactivate(self, names: Union[str, Sequence[str]]) -> ToolSet:
        """Statically disable one or more tools."""
        return self._with_static(names, False)

    def activate_when(
        self,
        name_or_map: Union[str, Mapping[str, Optional[ActivationPredicate]]],
        predicate: Optional[ActivationPredicate] = None,
    ) -> ToolSet:
        """Keep tools inactive unless their predicate returns `True`."""
        return self._with_conditional(name_or_map, predicate, "activate_when")

    def deactivate_when(
        self,
        name_or_map: Union[str, Mapping[str, Optional[ActivationPredicate]]],
        predicate: Optional[ActivationPredicate] = None,
    ) -> ToolSet:
        """Keep tools active unless their predicate returns `True`."""
        return self._with_conditional(name_or_map, predicate, "deactivate_when")

    def define_situations(self, situations: Mapping[str, SituationConfig]) -> ToolSet:
        """Register named overlays, replacing any previously defined situations."""
        defined: _Situations = {}
        for name, config in situations.items():
            enabled = list(config.get("enabled") or ())
            disabled = list(config.get("disabled") or ())
            conditional = {
                tool_id: rule for tool_id, rule in (config.get("conditional") or {}).items() if rule is not None
            }

            seen: Set[str] = set()
            for tool_id in (*enabled, *disabled, *conditional):
                self._assert_known(tool_id)
                if tool_id in seen:
                    raise ValueError(
                        f'Situation "{name}" lists tool "{tool_id}" more than once '
                        "(across enabled/disabled/conditional)"
                    )
                seen.add(tool_id)

            overlay: _Activation = {}
            for tool_id in enabled:
                overlay[tool_id] = _StaticEntry(True, "situation")
            for tool_id in disabled:
                overlay[tool_id] = _StaticEntry(False, "situation")
            for tool_id, rule in conditional.items():
                overlay[tool_id] = _normalize_conditional_rule(name, tool_id, rule)
            defined[name] = overlay

        if self._mutable:
            self._situations.clear()
            self._situations.update(defined)
            return self
        return ToolSet(self._tools, self._tool_by_id, dict(self._activation), defined, False)

    def resolve(self, input: Optional[ActivationInput] = None) -> ResolvedToolSnapshot:
        """Resolve activation without a situation overlay.

        Spread `snapshot["call_model"]` into a `call_model` request. Spreading the whole snapshot
        also works: `call_model` recognizes its marker and drops the metadata.
        """
        return self._resolve_with_activation(self._activation, input)

    def resolve_situation(self, name: str, input: Optional[ActivationInput] = None) -> ResolvedToolSnapshot:
        """Resolve with a named situation laid over the base activation."""
        overlay = self._situations.get(name)
        if overlay is None:
            raise ValueError(f'Unknown situation: "{name}"')
        return self._resolve_with_activation({**self._activation, **overlay}, input)

    def infer_tools(self, input: Optional[ActivationInput] = None) -> InferredTools:
        """Back-compat alias of `resolve`, without the nested `call_model` input."""
        snapshot = self.resolve(input)
        result: Dict[Any, Any] = {
            "tools": list(snapshot["tools"]),
            "active_tools": list(snapshot["active_tools"]),
            "enabled": snapshot["enabled"],
            "disabled": snapshot["disabled"],
            "status_by_tool": snapshot["status_by_tool"],
            TOOL_SET_SNAPSHOT: True,
        }
        return cast(InferredTools, result)

    def _resolve_with_activation(
        self, activation: _Activation, input: Optional[ActivationInput]
    ) -> ResolvedToolSnapshot:
        activation_input: ActivationInput = {} if input is None else input
        tools: List[Mapping[str, Any]] = []
        active_tools: List[str] = []
        enabled: List[str] = []
        disabled: List[str] = []
        status_by_tool: StatusByToolMap = {}

        for tool_id, tool in self._tool_by_id.items():
            entry = activation.get(tool_id)
            active = _evaluate(entry, activation_input)
            status_by_tool[tool_id] = _to_status_entry(active, entry)
            if not active:
                disabled.append(tool_id)
                continue
            tools.append(tool)
            enabled.append(tool_id)
            if not is_server_tool(tool):
                active_tools.append(tool_id)

        result: Dict[Any, Any] = {
            "tools": tools,
            "active_tools": active_tools,
            "call_model": {"tools": tools, "active_tools": active_tools},
            "enabled": enabled,
            "disabled": disabled,
            "status_by_tool": status_by_tool,
            TOOL_SET_SNAPSHOT: True,
        }
        return cast(ResolvedToolSnapshot, result)

    def clone(self, *, mutable: Optional[bool] = None) -> ToolSet:
        """Copy state into an independent instance, inheriting mutability unless overridden."""
        return ToolSet(
            self._tools,
            self._tool_by_id,
            dict(self._activation),
            dict(self._situations),
            self._mutable if mutable is None else mutable,
        )


def create_tool_set(*, tools: Sequence[Mapping[str, Any]], mutable: bool = False) -> ToolSet:
    """Construct a `ToolSet` with every tool active. Raises `ValueError` on duplicate tool IDs."""
    return ToolSet.create(tools=tools, mutable=mutable)
