"""Shapes and the snapshot marker shared by `tool_set`, `call_model`, and `async_params`.

Upstream's compile-time partition types (`Partition`, `InferEnabledIds`, `FilterToolsByIds`, ...)
have no Python equivalent and are intentionally not ported.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

from typing_extensions import Final, Literal, Required, TypeAlias, TypedDict

from .tool_types import ConversationState


class _ToolSetSnapshotMarker:
    """Type of the `TOOL_SET_SNAPSHOT` singleton, the counterpart of upstream's `Symbol` key.

    Not a `str`, so it can never equal an API field name. It survives `dict(x)` and `{**x}`;
    `f(**x)` rejects it, so strip it before unpacking a request into keyword arguments.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "TOOL_SET_SNAPSHOT"

    def __reduce__(self) -> str:
        # Resolve to the module global so copy, deepcopy, and pickle preserve identity.
        return "TOOL_SET_SNAPSHOT"


#: Key identifying mappings produced by `ToolSet.resolve`, `resolve_situation`, and `infer_tools`.
TOOL_SET_SNAPSHOT: Final = _ToolSetSnapshotMarker()

_TOOL_SET_SNAPSHOT_METADATA_KEYS = ("enabled", "disabled", "status_by_tool", "call_model")


def strip_tool_set_snapshot_metadata(request: Dict[Any, Any]) -> None:
    """Remove tool-set metadata, in place, only from marked snapshots or their spreads."""
    if request.get(TOOL_SET_SNAPSHOT) is not True:
        return
    for key in _TOOL_SET_SNAPSHOT_METADATA_KEYS:
        request.pop(key, None)
    del request[TOOL_SET_SNAPSHOT]


class ActivationInput(TypedDict, total=False):
    state: Optional[ConversationState]
    context: Optional[Mapping[str, Any]]


#: Synchronous, as upstream: only a result that `is True` counts as a match.
ActivationPredicate: TypeAlias = Callable[[ActivationInput], bool]

ConditionalMode: TypeAlias = Literal["activate_when", "deactivate_when"]
ToolDirective: TypeAlias = Literal["activate", "deactivate", "activate_when", "deactivate_when"]
StatusReason: TypeAlias = Literal["default", "activate", "deactivate", "activate_when", "deactivate_when", "situation"]


class SituationConditionalRuleConfig(TypedDict, total=False):
    #: Defaults to `activate_when` (inactive until the predicate is true).
    mode: Optional[ConditionalMode]
    predicate: Required[ActivationPredicate]


SituationConditionalRule: TypeAlias = Union[ActivationPredicate, SituationConditionalRuleConfig]


class SituationConfig(TypedDict, total=False):
    """Overlay for one named situation. Unlisted IDs keep the base set's activation."""

    enabled: Optional[Sequence[str]]
    disabled: Optional[Sequence[str]]
    conditional: Optional[Mapping[str, Optional[SituationConditionalRule]]]


class ToolStatusEntry(TypedDict, total=False):
    enabled: Required[bool]
    reason: Required[StatusReason]
    #: Last applicable directive. Absent when the tool is at its construction default.
    directive: ToolDirective
    #: Present (and true) when the final state depended on a runtime predicate.
    predicate: bool


StatusByToolMap: TypeAlias = Dict[str, ToolStatusEntry]


class ToolSetCallModelInput(TypedDict):
    tools: List[Mapping[str, Any]]
    active_tools: List[str]


class InferredTools(TypedDict):
    """Result of `ToolSet.infer_tools`. Also carries the `TOOL_SET_SNAPSHOT` key."""

    tools: List[Mapping[str, Any]]
    active_tools: List[str]
    enabled: List[str]
    disabled: List[str]
    status_by_tool: StatusByToolMap


class ResolvedToolSnapshot(InferredTools):
    """Result of `ToolSet.resolve` / `resolve_situation`. Also carries the `TOOL_SET_SNAPSHOT` key.

    `tools` holds the active tools in construction order. `active_tools` holds active client tool
    names only; `enabled`, `disabled`, and `status_by_tool` also cover server tools.
    """

    #: Spread-safe `call_model` input, without the snapshot metadata.
    call_model: ToolSetCallModelInput
