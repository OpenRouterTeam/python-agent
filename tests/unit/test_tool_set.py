"""Port of upstream `tests/unit/tool-set.test.ts`.

Cases that only assert TypeScript inference (`expectTypeOf` on partitions, situation names, and
`InferToolSet`) have no runtime behavior and are not ported. Mode, reason, and directive values
are snake_case (`activate_when`), matching the Python method names.
"""

from __future__ import annotations

import copy
import pickle
from typing import Any, Dict, List, Mapping

import pytest
from pydantic import BaseModel

from openrouter_agent import call_model, server_tool, tool
from openrouter_agent.tool_set import ActivationInput, create_tool_set
from openrouter_agent.tool_set_types import TOOL_SET_SNAPSHOT, strip_tool_set_snapshot_metadata
from openrouter_agent.tool_types import ConversationState
from tests._fixtures import QueuedClient, text_response

WEB_SEARCH_ID = "server:web_search_2025_08_26"


class EmptyInput(BaseModel):
    pass


def make_tool(name: str) -> Dict[str, Any]:
    return tool(
        name=name,
        description=f"{name} tool",
        input_schema=EmptyInput,
        execute=lambda params, context: {"name": name},
    )


a = make_tool("a")
b = make_tool("b")
c = make_tool("c")


def context_flag(key: str) -> Any:
    """Predicate that is true when `context[key] is True`."""
    return lambda activation_input: (activation_input.get("context") or {}).get(key) is True


# createToolSet


def test_preserves_tool_order_via_the_tools_getter() -> None:
    ts = create_tool_set(tools=[a, b, c])
    assert [t["function"]["name"] for t in ts.tools] == ["a", "b", "c"]


def test_raises_on_duplicate_tool_names_at_construction() -> None:
    with pytest.raises(ValueError, match='Duplicate tool ID: "a"'):
        create_tool_set(tools=[a, make_tool("a")])


def test_constructs_an_empty_set_without_tools() -> None:
    ts = create_tool_set(tools=[])
    assert ts.tools == []
    assert ts.resolve() == {
        "tools": [],
        "active_tools": [],
        "call_model": {"tools": [], "active_tools": []},
        "enabled": [],
        "disabled": [],
        "status_by_tool": {},
        TOOL_SET_SNAPSHOT: True,
    }


def test_defaults_all_tools_to_active_when_no_directives_are_set() -> None:
    snapshot = create_tool_set(tools=[a, b]).resolve()
    assert snapshot["tools"] == [a, b]
    assert snapshot["active_tools"] == ["a", "b"]
    assert snapshot["enabled"] == ["a", "b"]
    assert snapshot["disabled"] == []
    assert snapshot["status_by_tool"] == {
        "a": {"enabled": True, "reason": "default"},
        "b": {"enabled": True, "reason": "default"},
    }


# activate / deactivate


def test_deactivates_a_single_tool_by_name() -> None:
    ts = create_tool_set(tools=[a, b, c]).deactivate("b")
    assert ts.resolve()["active_tools"] == ["a", "c"]
    assert ts.resolve()["disabled"] == ["b"]


def test_activates_and_deactivates_lists_of_names() -> None:
    ts = create_tool_set(tools=[a, b, c]).deactivate(["a", "b"]).activate(["b"])
    assert ts.resolve()["active_tools"] == ["b", "c"]


def test_raises_on_unknown_names() -> None:
    ts = create_tool_set(tools=[a])
    with pytest.raises(ValueError, match='Unknown tool: "missing"'):
        ts.activate("missing")
    with pytest.raises(ValueError, match='Unknown tool: "missing"'):
        ts.deactivate(["a", "missing"])


def test_unknown_name_in_a_list_leaves_a_mutable_set_untouched() -> None:
    ts = create_tool_set(tools=[a], mutable=True)
    with pytest.raises(ValueError, match='Unknown tool: "missing"'):
        ts.deactivate(["a", "missing"])
    assert ts.resolve()["active_tools"] == ["a"]


# activateWhen


def test_activate_when_defaults_to_inactive_and_flips_based_on_predicate() -> None:
    ts = create_tool_set(tools=[a, b]).activate_when("a", context_flag("enabled"))
    assert ts.resolve()["active_tools"] == ["b"]
    assert ts.resolve({"context": {"enabled": True}})["active_tools"] == ["a", "b"]


def test_activate_when_accepts_a_predicate_map() -> None:
    ts = create_tool_set(tools=[a, b]).activate_when({"a": lambda _: True, "b": lambda _: False})
    assert ts.resolve()["active_tools"] == ["a"]


def test_activate_when_validates_every_name_in_the_map_before_applying() -> None:
    ts = create_tool_set(tools=[a, b])
    with pytest.raises(ValueError, match='Unknown tool: "nope"'):
        ts.activate_when({"a": lambda _: True, "nope": lambda _: True})
    assert ts.resolve()["active_tools"] == ["a", "b"]


def test_activate_when_requires_a_predicate_or_a_map() -> None:
    ts = create_tool_set(tools=[a])
    with pytest.raises(ValueError, match="requires a predicate when called with a name"):
        ts.activate_when("a")
    bad: Any = ["a"]
    with pytest.raises(ValueError, match=r"requires a name\+predicate or predicate map"):
        ts.deactivate_when(bad)


def test_predicate_results_other_than_true_do_not_match() -> None:
    truthy: Any = lambda _: 1  # noqa: E731
    ts = create_tool_set(tools=[a, b]).activate_when("a", truthy).deactivate_when("b", truthy)
    assert ts.resolve()["active_tools"] == ["b"]


# deactivateWhen


def test_deactivate_when_defaults_to_active_and_flips_inactive_when_predicate_is_true() -> None:
    ts = create_tool_set(tools=[a, b]).deactivate_when("a", lambda _: True)
    assert ts.resolve()["active_tools"] == ["b"]


def test_deactivate_when_accepts_a_predicate_map() -> None:
    ts = create_tool_set(tools=[a, b]).deactivate_when({"a": lambda _: True, "b": lambda _: False})
    assert ts.resolve()["active_tools"] == ["b"]


# last-call-wins semantics


def test_resolves_to_the_most_recent_directive_per_tool() -> None:
    ts = create_tool_set(tools=[a, b]).activate("a").deactivate_when("a", lambda _: True)
    assert ts.resolve()["active_tools"] == ["b"]

    ts2 = create_tool_set(tools=[a, b]).deactivate_when("a", lambda _: True).activate("a")
    assert ts2.resolve()["active_tools"] == ["a", "b"]


# immutability vs mutability


def test_is_immutable_by_default() -> None:
    base = create_tool_set(tools=[a, b])
    after = base.deactivate("a")
    assert after is not base
    assert base.resolve()["active_tools"] == ["a", "b"]
    assert after.resolve()["active_tools"] == ["b"]


def test_mutates_in_place_when_mutable() -> None:
    base = create_tool_set(tools=[a, b], mutable=True)
    after = base.deactivate("a")
    assert after is base
    assert base.resolve()["active_tools"] == ["b"]


def test_define_situations_follows_the_instance_mutability() -> None:
    immutable = create_tool_set(tools=[a])
    assert immutable.define_situations({"off": {"disabled": ["a"]}}) is not immutable
    with pytest.raises(ValueError, match='Unknown situation: "off"'):
        immutable.resolve_situation("off")

    mutable = create_tool_set(tools=[a], mutable=True)
    assert mutable.define_situations({"off": {"disabled": ["a"]}}) is mutable
    assert mutable.resolve_situation("off")["disabled"] == ["a"]
    # A later call replaces the registry rather than merging into it.
    mutable.define_situations({"on": {"enabled": ["a"]}})
    with pytest.raises(ValueError, match='Unknown situation: "off"'):
        mutable.resolve_situation("off")


# clone


def test_clone_copies_state_and_can_flip_mode() -> None:
    immutable = create_tool_set(tools=[a, b]).deactivate("a")
    mutable_copy = immutable.clone(mutable=True)
    mutable_copy.activate("a")
    assert mutable_copy.resolve()["active_tools"] == ["a", "b"]
    assert immutable.resolve()["active_tools"] == ["b"]


def test_clone_inherits_mode_when_not_overridden() -> None:
    cloned = create_tool_set(tools=[a], mutable=True).clone()
    assert cloned.deactivate("a") is cloned


def test_clone_can_flip_a_mutable_set_to_immutable() -> None:
    cloned = create_tool_set(tools=[a], mutable=True).clone(mutable=False)
    assert cloned.deactivate("a") is not cloned
    assert cloned.resolve()["active_tools"] == ["a"]


# mutable aliasing


def test_every_mutator_on_a_mutable_alias_returns_the_same_instance() -> None:
    base = create_tool_set(tools=[a, b, c], mutable=True)
    after_activate = base.activate("a")
    after_deactivate = base.deactivate("b")
    after_activate_when = after_activate.activate_when("c", lambda _: True)
    after_deactivate_when = after_deactivate.deactivate_when("c", lambda _: False)

    assert after_activate is base
    assert after_deactivate is base
    assert after_activate_when is base
    assert after_deactivate_when is base


def test_mutable_alias_observes_mutations_made_through_another_alias() -> None:
    mutable = create_tool_set(tools=[a, b], mutable=True)
    alias = mutable
    mutable.deactivate("a")
    assert alias.resolve()["active_tools"] == ["b"]


def test_each_immutable_step_is_a_distinct_instance() -> None:
    base = create_tool_set(tools=[a, b, c])
    after_deactivate = base.deactivate("b")
    after_activate_when = after_deactivate.activate_when("a", lambda _: True)
    assert after_deactivate is not base
    assert after_activate_when is not after_deactivate


# resolve / inferTools input shapes


def test_handles_missing_and_empty_input() -> None:
    ts = create_tool_set(tools=[a]).activate_when("a", lambda i: "state" not in i and "context" not in i)
    assert ts.resolve()["active_tools"] == ["a"]
    assert ts.resolve({})["active_tools"] == ["a"]


def test_passes_state_and_context_to_the_predicate() -> None:
    received: List[ActivationInput] = []

    def spy(activation_input: ActivationInput) -> bool:
        received.append(activation_input)
        return True

    state = ConversationState(
        id="conv_test",
        messages=[{"role": "user", "content": "hi"}],
        status="complete",
        created_at=0,
        updated_at=0,
    )
    create_tool_set(tools=[a]).activate_when("a", spy).resolve({"state": state, "context": {"foo": "bar"}})
    assert received == [{"state": state, "context": {"foo": "bar"}}]


def test_keeps_infer_tools_as_a_back_compat_alias_of_resolve() -> None:
    ts = create_tool_set(tools=[a, b]).deactivate("a")
    expected: Dict[Any, Any] = {**ts.resolve()}
    del expected["call_model"]
    assert ts.infer_tools() == expected
    assert expected["active_tools"] == ["b"]


# exhaustive statusByTool snapshot


def test_includes_every_id_with_reason_directive_and_predicate_metadata() -> None:
    snapshot = create_tool_set(tools=[a, b, c]).deactivate("b").activate_when("c", lambda _: True).resolve()
    assert snapshot["status_by_tool"] == {
        "a": {"enabled": True, "reason": "default"},
        "b": {"enabled": False, "reason": "deactivate", "directive": "deactivate"},
        "c": {"enabled": True, "reason": "activate_when", "directive": "activate_when", "predicate": True},
    }
    assert snapshot["enabled"] == ["a", "c"]
    assert snapshot["disabled"] == ["b"]


def test_keeps_prototype_sensitive_ids_in_status_by_tool() -> None:
    # Upstream also asserts a null prototype, which has no Python equivalent.
    dunder_proto = make_tool("__proto__")
    ctor = make_tool("constructor")
    proto = make_tool("prototype")
    snapshot = create_tool_set(tools=[a, dunder_proto, ctor, proto, b]).deactivate("constructor").resolve()

    default = {"enabled": True, "reason": "default"}
    assert snapshot["status_by_tool"] == {
        "a": default,
        "__proto__": default,
        "constructor": {"enabled": False, "reason": "deactivate", "directive": "deactivate"},
        "prototype": default,
        "b": default,
    }
    assert snapshot["enabled"] == ["a", "__proto__", "prototype", "b"]
    assert snapshot["disabled"] == ["constructor"]
    assert snapshot["tools"] == [a, dunder_proto, proto, b]
    assert snapshot["active_tools"] == ["a", "__proto__", "prototype", "b"]


def test_resolves_prototype_sensitive_ids_individually() -> None:
    snapshot = (
        create_tool_set(tools=[make_tool("__proto__"), make_tool("constructor"), make_tool("prototype")])
        .activate("__proto__")
        .deactivate("prototype")
        .activate_when("constructor", lambda _: False)
        .resolve()
    )
    assert snapshot["status_by_tool"] == {
        "__proto__": {"enabled": True, "reason": "activate", "directive": "activate"},
        "constructor": {
            "enabled": False,
            "reason": "activate_when",
            "directive": "activate_when",
            "predicate": True,
        },
        "prototype": {"enabled": False, "reason": "deactivate", "directive": "deactivate"},
    }
    assert snapshot["enabled"] == ["__proto__"]
    assert snapshot["disabled"] == ["constructor", "prototype"]


# runtime halves of the compile-time partition cases


def test_conditional_id_is_disabled_when_its_predicate_resolves_false() -> None:
    snapshot = create_tool_set(tools=[a, b]).deactivate("b").activate_when("a", lambda _: False).resolve()
    assert snapshot["disabled"] == ["a", "b"]


def test_returns_only_active_tools_for_static_partitions() -> None:
    assert create_tool_set(tools=[a, b, c]).deactivate("b").resolve()["tools"] == [a, c]


# server tools


def test_assigns_default_server_ids_from_config_type() -> None:
    assert server_tool({"type": "web_search_2025_08_26"})["id"] == WEB_SEARCH_ID
    assert server_tool({"type": "openrouter:datetime"})["id"] == "server:openrouter:datetime"


def test_preserves_server_tools_in_construction_order() -> None:
    web_search = server_tool({"type": "web_search_2025_08_26"})
    datetime = server_tool({"type": "openrouter:datetime"})
    ts = create_tool_set(tools=[a, web_search, b, datetime])
    assert ts.tools == [a, web_search, b, datetime]
    assert ts.resolve()["enabled"] == ["a", WEB_SEARCH_ID, "b", "server:openrouter:datetime"]


def test_active_server_tools_are_in_every_output_except_active_tools() -> None:
    web_search = server_tool({"type": "web_search_2025_08_26"})
    snapshot = create_tool_set(tools=[a, web_search, b]).deactivate("a").resolve()
    assert snapshot["tools"] == [web_search, b]
    assert snapshot["active_tools"] == ["b"]
    assert snapshot["enabled"] == [WEB_SEARCH_ID, "b"]
    assert snapshot["status_by_tool"][WEB_SEARCH_ID] == {"enabled": True, "reason": "default"}


def test_can_deactivate_server_tools_by_stable_id() -> None:
    web_search = server_tool({"type": "web_search_2025_08_26"})
    snapshot = create_tool_set(tools=[a, web_search, b]).deactivate(WEB_SEARCH_ID).resolve()
    assert snapshot["tools"] == [a, b]
    assert snapshot["enabled"] == ["a", "b"]
    assert snapshot["disabled"] == [WEB_SEARCH_ID]
    assert snapshot["status_by_tool"][WEB_SEARCH_ID] == {
        "enabled": False,
        "reason": "deactivate",
        "directive": "deactivate",
    }


def test_supports_override_server_ids() -> None:
    public_search = server_tool({"type": "web_search_2025_08_26"}, id="server:public_search")
    assert public_search["id"] == "server:public_search"
    assert create_tool_set(tools=[a, public_search]).resolve()["enabled"] == ["a", "server:public_search"]


def test_rejects_duplicate_server_ids() -> None:
    with pytest.raises(ValueError, match=f'Duplicate tool ID: "{WEB_SEARCH_ID}"'):
        create_tool_set(
            tools=[server_tool({"type": "web_search_2025_08_26"}), server_tool({"type": "web_search_2025_08_26"})]
        )


def test_rejects_raw_server_type_strings() -> None:
    ts = create_tool_set(tools=[a, server_tool({"type": "web_search_2025_08_26"})])
    with pytest.raises(ValueError, match="Unknown tool"):
        ts.activate("web_search_2025_08_26")


def test_hand_written_server_tool_without_an_id_uses_the_synthesized_id() -> None:
    hand_written = {"_brand": "server-tool", "config": {"type": "web_search_2025_08_26"}}
    snapshot = create_tool_set(tools=[a, hand_written]).deactivate(WEB_SEARCH_ID).resolve()
    assert snapshot["enabled"] == ["a"]
    assert snapshot["disabled"] == [WEB_SEARCH_ID]
    assert snapshot["status_by_tool"][WEB_SEARCH_ID] == {
        "enabled": False,
        "reason": "deactivate",
        "directive": "deactivate",
    }
    assert snapshot["tools"] == [a]


def test_custom_id_server_tool_is_addressed_by_its_real_id() -> None:
    custom = server_tool({"type": "web_search_2025_08_26"}, id="server:public_search")
    snapshot = create_tool_set(tools=[a, custom]).deactivate("server:public_search").resolve()
    assert snapshot["enabled"] == ["a"]
    assert snapshot["disabled"] == ["server:public_search"]


def test_custom_id_server_tool_rejects_the_synthesized_default_id() -> None:
    custom = server_tool({"type": "web_search_2025_08_26"}, id="server:public_search")
    with pytest.raises(ValueError, match="Unknown tool"):
        create_tool_set(tools=[a, custom]).deactivate(WEB_SEARCH_ID)


# defineSituations / resolveSituation


def test_situation_overlays_static_enabled_and_disabled() -> None:
    ts = (
        create_tool_set(tools=[a, b, c])
        .deactivate("c")
        .define_situations({"guest": {"enabled": ["a"], "disabled": ["b", "c"]}, "full": {"enabled": ["a", "b", "c"]}})
    )
    guest = ts.resolve_situation("guest")
    assert guest["tools"] == [a]
    assert guest["active_tools"] == ["a"]
    assert guest["enabled"] == ["a"]
    assert guest["disabled"] == ["b", "c"]
    assert guest["status_by_tool"] == {
        "a": {"enabled": True, "reason": "situation", "directive": "activate"},
        "b": {"enabled": False, "reason": "situation", "directive": "deactivate"},
        "c": {"enabled": False, "reason": "situation", "directive": "deactivate"},
    }
    assert ts.resolve_situation("full")["tools"] == [a, b, c]
    # Resolving a situation does not alter the base activation.
    assert ts.resolve()["enabled"] == ["a", "b"]


def test_situation_supports_conditional_rules() -> None:
    ts = create_tool_set(tools=[a, b, c]).define_situations(
        {"authed": {"enabled": ["a"], "disabled": ["b"], "conditional": {"c": context_flag("admin")}}}
    )
    denied = ts.resolve_situation("authed", {"context": {"admin": False}})
    assert denied["tools"] == [a]
    assert denied["enabled"] == ["a"]
    assert denied["disabled"] == ["b", "c"]
    assert denied["status_by_tool"]["c"] == {
        "enabled": False,
        "reason": "situation",
        "directive": "activate_when",
        "predicate": True,
    }

    allowed = ts.resolve_situation("authed", {"context": {"admin": True}})
    assert allowed["tools"] == [a, c]
    assert allowed["enabled"] == ["a", "c"]


def test_situation_supports_deactivate_when_rules() -> None:
    ts = create_tool_set(tools=[a]).define_situations(
        {"guarded": {"conditional": {"a": {"mode": "deactivate_when", "predicate": context_flag("blocked")}}}}
    )
    assert ts.resolve_situation("guarded")["enabled"] == ["a"]
    blocked = ts.resolve_situation("guarded", {"context": {"blocked": True}})
    assert blocked["disabled"] == ["a"]
    assert blocked["status_by_tool"]["a"] == {
        "enabled": False,
        "reason": "situation",
        "directive": "deactivate_when",
        "predicate": True,
    }


def test_situation_rule_mode_defaults_to_activate_when() -> None:
    ts = create_tool_set(tools=[a]).define_situations({"s": {"conditional": {"a": {"predicate": lambda _: False}}}})
    assert ts.resolve_situation("s")["status_by_tool"]["a"]["directive"] == "activate_when"
    assert ts.resolve_situation("s")["disabled"] == ["a"]


def test_situation_validates_unknown_duplicate_and_conflicting_ids() -> None:
    base = create_tool_set(tools=[a, b])
    with pytest.raises(ValueError, match='Unknown tool: "nope"'):
        base.define_situations({"bad": {"enabled": ["nope"]}})
    with pytest.raises(ValueError, match='lists tool "a" more than once'):
        base.define_situations({"bad": {"enabled": ["a"], "disabled": ["a"]}})
    with pytest.raises(ValueError, match='lists tool "a" more than once'):
        base.define_situations({"bad": {"enabled": ["a"], "conditional": {"a": lambda _: True}}})


def test_situation_ignores_none_conditional_entries() -> None:
    ts = create_tool_set(tools=[a, b]).define_situations(
        {"optional": {"conditional": {"a": None, "b": lambda _: False}}}
    )
    assert ts.resolve_situation("optional")["active_tools"] == ["a"]


@pytest.mark.parametrize(
    "rule",
    ["invalid", {"mode": "activate_when"}, {"mode": "sometimes", "predicate": lambda _: True}],
    ids=["malformed", "missing-predicate", "unknown-mode"],
)
def test_situation_rejects_invalid_conditional_rules_at_definition_time(rule: Any) -> None:
    with pytest.raises(ValueError) as error:
        create_tool_set(tools=[a]).define_situations({"checkout": {"conditional": {"a": rule}}})
    assert str(error.value) == (
        'Situation "checkout": conditional rule for tool "a" must be a function or { mode, predicate } object'
    )


def test_raises_on_unknown_situation_names_at_resolve_time() -> None:
    ts = create_tool_set(tools=[a]).define_situations({"guest": {"enabled": ["a"]}})
    with pytest.raises(ValueError, match='Unknown situation: "missing"'):
        ts.resolve_situation("missing")


def test_situation_leaves_unmentioned_ids_on_the_base_partition() -> None:
    ts = create_tool_set(tools=[a, b, c]).deactivate("c").define_situations({"only_b": {"disabled": ["b"]}})
    snapshot = ts.resolve_situation("only_b")
    assert snapshot["enabled"] == ["a"]
    assert snapshot["disabled"] == ["b", "c"]


# TShared generic (runtime half)


def test_predicate_reads_application_context() -> None:
    ts = create_tool_set(tools=[a]).activate_when("a", context_flag("is_authenticated"))
    assert ts.resolve({"context": {"is_authenticated": True, "user_id": "u1"}})["active_tools"] == ["a"]
    assert ts.resolve({"context": {"is_authenticated": False, "user_id": "u1"}})["active_tools"] == []


# callModel-oriented spread shape and snapshot marker


def test_produces_tools_and_active_tools_suitable_for_call_model_spread() -> None:
    snapshot = create_tool_set(tools=[a, b, c]).deactivate("b").resolve()
    assert snapshot["call_model"] == {"tools": [a, c], "active_tools": ["a", "c"]}


@pytest.mark.parametrize("duplicate", [dict, copy.copy, copy.deepcopy, lambda x: {**x}])
def test_marker_survives_copies_and_enables_stripping(duplicate: Any) -> None:
    ts = create_tool_set(tools=[a, b]).deactivate("b").define_situations({"s": {}})
    for snapshot in (ts.resolve(), ts.resolve_situation("s"), ts.infer_tools()):
        request = {**duplicate(snapshot), "model": "m"}
        strip_tool_set_snapshot_metadata(request)
        assert set(request) == {"tools", "active_tools", "model"}
        assert request["active_tools"] == ["a"]


def test_marker_survives_pickling() -> None:
    assert pickle.loads(pickle.dumps(TOOL_SET_SNAPSHOT)) is TOOL_SET_SNAPSHOT


@pytest.mark.parametrize("spread", ["call_model", "resolve", "infer_tools"])
async def test_snapshot_spreads_reach_the_api_without_metadata(spread: str) -> None:
    ts = create_tool_set(tools=[a, b, c]).deactivate("b")
    fields: Mapping[Any, Any] = {
        "call_model": ts.resolve()["call_model"],
        "resolve": ts.resolve(),
        "infer_tools": ts.infer_tools(),
    }[spread]
    client = QueuedClient([text_response("r1", "done")])

    assert await call_model(client, {"model": "test-model", "input": "hi", **fields}).get_text() == "done"

    assert len(client.requests) == 1
    sent = client.requests[0]
    assert [t["name"] for t in sent["tools"]] == ["a", "c"]
    assert not {"active_tools", "enabled", "disabled", "status_by_tool", "call_model"} & set(sent)
