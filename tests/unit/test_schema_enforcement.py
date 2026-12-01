"""Schema enforcement for JSON Schema dict inputs and HITL output_schema forwarding."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from jsonschema import SchemaError, ValidationError
from pydantic import BaseModel

from openrouter_agent import call_model, tool
from openrouter_agent._utils import validate_schema
from openrouter_agent.conversation_state import tool_requires_approval
from openrouter_agent.tool_executor import apply_on_response_received_hooks, execute_tool
from openrouter_agent.tool_types import ParsedToolCall
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response

TRANSFER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "to": {"type": "string", "minLength": 1},
        "amount": {"type": "integer", "minimum": 1, "maximum": 100},
        "currency": {"type": "string", "enum": ["USD", "EUR"]},
    },
    "required": ["to", "amount"],
    "additionalProperties": False,
}


class ReviewOutput(BaseModel):
    decision: str
    note: str = "none"


def test_validate_schema_enforces_json_schema_dict() -> None:
    valid = {"to": "alice", "amount": 25, "currency": "USD"}
    assert validate_schema(TRANSFER_SCHEMA, valid) == valid

    with pytest.raises(ValidationError):
        validate_schema(TRANSFER_SCHEMA, {"to": "alice"})

    with pytest.raises(ValidationError):
        validate_schema(TRANSFER_SCHEMA, {"to": "alice", "amount": "25"})

    with pytest.raises(ValidationError):
        validate_schema(TRANSFER_SCHEMA, {"to": "alice", "amount": True})

    with pytest.raises(ValidationError):
        validate_schema(TRANSFER_SCHEMA, {"to": "alice", "amount": 10, "extra": "nope"})

    with pytest.raises(ValidationError):
        validate_schema(TRANSFER_SCHEMA, {"to": "alice", "amount": 500})

    with pytest.raises(ValidationError):
        validate_schema(TRANSFER_SCHEMA, {"to": "alice", "amount": 10, "currency": "BTC"})


def test_validate_schema_sanitizes_tilde_keys_and_rejects_malformed_schema() -> None:
    schema_with_meta: Dict[str, Any] = {
        "~standard": {"version": 1},
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    assert validate_schema(schema_with_meta, {"name": "ok"}) == {"name": "ok"}
    with pytest.raises(ValidationError):
        validate_schema(schema_with_meta, {"name": 42})

    with pytest.raises(SchemaError):
        validate_schema({"type": "not-a-json-schema-type"}, {"a": 1})


async def test_regular_tool_rejects_invalid_json_schema_input_before_execute() -> None:
    executed: List[Any] = []

    def run_transfer(params: Any, ctx: Any) -> Dict[str, Any]:
        executed.append(params)
        return {"ok": True}

    transfer = tool(
        name="transfer",
        input_schema=TRANSFER_SCHEMA,
        execute=run_transfer,
    )

    bad = await execute_tool(
        transfer,
        ParsedToolCall(id="call_bad", name="transfer", arguments={"to": "alice", "amount": 999}),
    )
    assert bad is not None
    assert isinstance(bad.get("error"), ValidationError)
    assert executed == []

    good = await execute_tool(
        transfer,
        ParsedToolCall(id="call_good", name="transfer", arguments={"to": "alice", "amount": 50}),
    )
    assert good is not None
    assert "error" not in good
    assert good["result"] == {"ok": True}
    assert executed == [{"to": "alice", "amount": 50}]


async def test_generator_and_hitl_tools_reject_invalid_json_schema_input() -> None:
    gen_ran = False

    async def gen_execute(params: Any, ctx: Any) -> Any:
        nonlocal gen_ran
        gen_ran = True
        yield {"done": True}

    gen_tool = tool(
        name="gen",
        input_schema=TRANSFER_SCHEMA,
        event_schema=dict,
        output_schema=dict,
        execute=gen_execute,
    )
    gen_res = await execute_tool(gen_tool, ParsedToolCall(id="c1", name="gen", arguments={"to": "alice"}))
    assert gen_res is not None
    assert isinstance(gen_res.get("error"), ValidationError)
    assert not gen_ran

    hitl_ran = False

    def on_called(params: Any, ctx: Any) -> Any:
        nonlocal hitl_ran
        hitl_ran = True
        return None

    hitl_tool = tool(
        name="hitl",
        input_schema=TRANSFER_SCHEMA,
        output_schema=ReviewOutput,
        on_tool_called=on_called,
    )
    hitl_res = await execute_tool(
        hitl_tool,
        ParsedToolCall(id="c2", name="hitl", arguments={"to": "alice", "amount": 10, "extra": 1}),
    )
    assert hitl_res is not None
    assert isinstance(hitl_res.get("error"), ValidationError)
    assert not hitl_ran


async def test_approval_predicate_fails_closed_for_invalid_json_schema_input() -> None:
    seen: List[Any] = []

    def predicate(params: Any, ctx: Any) -> bool:
        seen.append(params)
        return params["amount"] > 50

    transfer = tool(
        name="transfer",
        input_schema=TRANSFER_SCHEMA,
        execute=lambda params, ctx: {"ok": True},
        require_approval=predicate,
    )

    invalid_call = ParsedToolCall(id="c1", name="transfer", arguments={"to": "alice", "amount": "10"})
    assert await tool_requires_approval(invalid_call, [transfer], {}) is True
    assert seen == []

    valid_call = ParsedToolCall(id="c2", name="transfer", arguments={"to": "alice", "amount": 10})
    assert await tool_requires_approval(valid_call, [transfer], {}) is False
    assert seen == [{"to": "alice", "amount": 10}]


async def test_call_model_blocks_tool_execution_when_json_schema_input_invalid() -> None:
    executed: List[Any] = []

    def run_transfer(params: Any, ctx: Any) -> Dict[str, Any]:
        executed.append(params)
        return {"ok": True}

    transfer = tool(
        name="transfer",
        input_schema=TRANSFER_SCHEMA,
        execute=run_transfer,
    )
    client = QueuedClient(
        [
            tool_call_response("resp_1", "transfer", call_id="call_1", arguments='{"to":"alice","amount":-5}'),
            text_response("resp_2", "done"),
        ]
    )

    await call_model(client, {"model": "test/model", "input": "send", "tools": [transfer]}).get_response()

    assert executed == []
    assert len(client.requests) == 2
    outputs = [item for item in client.requests[1]["input"] if item.get("type") == "function_call_output"]
    assert len(outputs) == 1
    payload = json.loads(outputs[0]["output"])
    assert "error" in payload


async def test_hitl_without_hook_strips_extra_fields_and_preserves_item_shape() -> None:
    hitl = tool(
        name="review",
        input_schema=dict,
        output_schema=ReviewOutput,
        on_tool_called=lambda params, ctx: None,
    )
    items = [
        {"type": "function_call", "id": "fc_1", "callId": "call_1", "name": "review", "arguments": "{}"},
        {
            "type": "function_call_output",
            "id": "fco_1",
            "callId": "call_1",
            "output": json.dumps({"decision": "approved", "secret": "internal-only"}),
        },
    ]

    rewritten = await apply_on_response_received_hooks(items, [hitl])

    assert rewritten is not items
    assert rewritten[0] is items[0]
    assert rewritten[1]["type"] == "function_call_output"
    assert rewritten[1]["id"] == "fco_1"
    assert rewritten[1]["callId"] == "call_1"
    assert json.loads(rewritten[1]["output"]) == {"decision": "approved", "note": "none"}
    assert "internal-only" not in rewritten[1]["output"]


async def test_hitl_without_hook_forwards_callable_schema_output_and_enforces_json_schema() -> None:
    def strip_fields(value: Any) -> Dict[str, Any]:
        return {"decision": value["decision"]}

    hitl_callable = tool(
        name="review",
        input_schema=dict,
        output_schema=strip_fields,
        on_tool_called=lambda params, ctx: None,
    )
    items = [
        {"type": "function_call", "id": "fc_1", "callId": "call_1", "name": "review", "arguments": "{}"},
        {
            "type": "function_call_output",
            "callId": "call_1",
            "output": json.dumps({"decision": "approved", "private": "do-not-leak"}),
        },
    ]

    rewritten = await apply_on_response_received_hooks(items, [hitl_callable])
    assert json.loads(rewritten[1]["output"]) == {"decision": "approved"}
    assert "do-not-leak" not in rewritten[1]["output"]

    strict_output_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {"decision": {"type": "string"}},
        "required": ["decision"],
        "additionalProperties": False,
    }
    hitl_json_schema = tool(
        name="review",
        input_schema=dict,
        output_schema=strict_output_schema,
        on_tool_called=lambda params, ctx: None,
    )
    rejected = await apply_on_response_received_hooks(items, [hitl_json_schema])
    err_payload = json.loads(rejected[1]["output"])
    assert "error" in err_payload


async def test_hitl_with_hook_strips_extra_fields_via_output_schema() -> None:
    hitl = tool(
        name="review",
        input_schema=dict,
        output_schema=ReviewOutput,
        on_tool_called=lambda params, ctx: None,
        on_response_received=lambda raw, ctx: raw,
    )
    items = [
        {"type": "function_call", "id": "fc_1", "callId": "call_1", "name": "review", "arguments": "{}"},
        {
            "type": "function_call_output",
            "callId": "call_1",
            "output": json.dumps({"decision": "approved", "secret": "internal-only"}),
        },
    ]

    rewritten = await apply_on_response_received_hooks(items, [hitl])
    assert json.loads(rewritten[1]["output"]) == {"decision": "approved", "note": "none"}
    assert "internal-only" not in rewritten[1]["output"]


async def test_hitl_without_hook_canonical_output_returns_original_list() -> None:
    hitl = tool(
        name="review",
        input_schema=dict,
        output_schema=ReviewOutput,
        on_tool_called=lambda params, ctx: None,
    )
    items = [
        {"type": "function_call", "id": "fc_1", "callId": "call_1", "name": "review", "arguments": "{}"},
        {"type": "function_call_output", "callId": "call_1", "output": '{"decision":"approved","note":"none"}'},
    ]

    rewritten = await apply_on_response_received_hooks(items, [hitl])
    assert rewritten is items


async def test_hitl_resume_without_hook_forwards_stripped_output_to_model() -> None:
    review = tool(
        name="review",
        input_schema=dict,
        output_schema=ReviewOutput,
        on_tool_called=lambda params, ctx: None,
    )
    accessor = MemoryStateAccessor()
    client = QueuedClient(
        [
            tool_call_response("resp_1", "review", call_id="call_1", arguments="{}"),
            text_response("resp_2", "done"),
        ]
    )

    await call_model(
        client, {"model": "test/model", "input": "go", "tools": [review], "state": accessor}
    ).get_response()
    assert accessor.stored is not None and accessor.stored.status == "awaiting_hitl"

    caller_output = {
        "type": "function_call_output",
        "callId": "call_1",
        "output": json.dumps({"decision": "approved", "secret": "reviewer-only-token"}),
    }
    await call_model(
        client, {"model": "test/model", "input": [caller_output], "tools": [review], "state": accessor}
    ).get_response()

    assert len(client.requests) == 2
    sent_outputs = [item for item in client.requests[1]["input"] if item.get("type") == "function_call_output"]
    assert [json.loads(item["output"]) for item in sent_outputs] == [{"decision": "approved", "note": "none"}]
    assert "reviewer-only-token" not in json.dumps(client.requests[1])
