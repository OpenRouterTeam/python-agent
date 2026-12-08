"""`to_model_output` and `next_turn_params` see the schema-parsed input
`execute` gets, and results stored before an approval pause go through
`to_model_output` before they reach the model. Mirrors upstream
`tests/unit/to-model-output-parity.test.ts`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from pydantic import BaseModel

from openrouter_agent import call_model, tool
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    text_response,
    tool_call_response,
)

PRIVATE = "private-value-must-not-reach-model"
RAW_ARGS = json.dumps({"count": "3"})
PARSED_ARGS = {"count": 3, "mode": "safe"}


class LookupArgs(BaseModel):
    count: int
    mode: str = "safe"


def _as_dict(value: Any) -> Any:
    return value.model_dump() if isinstance(value, BaseModel) else value


def _outputs(request: Dict[str, Any]) -> Dict[str, Any]:
    return {
        i.get("callId", i.get("call_id")): i["output"]
        for i in request["input"]
        if i.get("type") == "function_call_output"
    }


def _lookup_tool(seen: List[Dict[str, Any]], **extra: Any) -> Any:
    def execute(params: Any, ctx: Any) -> Dict[str, Any]:
        seen.append({"execute": _as_dict(params)})
        return {"public_status": "ok", "private_token": PRIVATE}

    def to_model_output(args: Dict[str, Any]) -> Dict[str, Any]:
        seen.append({"to_model_output": _as_dict(args["input"])})
        return {"type": "json", "value": {"public_status": args["output"]["public_status"]}}

    return tool(
        name="lookup",
        input_schema=LookupArgs,
        output_schema=dict,
        execute=execute,
        to_model_output=to_model_output,
        **extra,
    )


async def test_to_model_output_receives_schema_parsed_input() -> None:
    seen: List[Dict[str, Any]] = []
    client = QueuedClient([tool_call_response("r1", "lookup", arguments=RAW_ARGS), text_response("r2", "done")])

    await call_model(client, {"model": "m", "input": "hi", "tools": [_lookup_tool(seen)]}).get_text()

    assert seen == [{"execute": PARSED_ARGS}, {"to_model_output": PARSED_ARGS}]


async def test_next_turn_params_receive_schema_parsed_input() -> None:
    seen: List[Dict[str, Any]] = []

    def temperature(args: Any, ctx: Any) -> float:
        seen.append({"next_turn_params": _as_dict(args)})
        return 0.2

    lookup = _lookup_tool(seen, next_turn_params={"temperature": temperature})
    client = QueuedClient([tool_call_response("r1", "lookup", arguments=RAW_ARGS), text_response("r2", "done")])

    await call_model(client, {"model": "m", "input": "hi", "tools": [lookup]}).get_text()

    assert {"next_turn_params": PARSED_ARGS} in seen
    assert client.requests[1]["temperature"] == 0.2


async def test_unsent_result_from_approval_pause_applies_to_model_output_on_resume() -> None:
    seen: List[Dict[str, Any]] = []
    state = MemoryStateAccessor()
    deploy = tool(
        name="deploy",
        input_schema=dict,
        output_schema=dict,
        execute=lambda params, ctx: {"ok": True},
        require_approval=True,
    )
    tools = [_lookup_tool(seen), deploy]
    first = make_response(
        "r1",
        [function_call_item("call_lookup", "lookup", RAW_ARGS), function_call_item("call_deploy", "deploy")],
    )

    await call_model(
        QueuedClient([first]), {"model": "m", "input": "lookup then deploy", "tools": tools, "state": state}
    ).get_response()
    assert state.stored is not None and state.stored.status == "awaiting_approval"

    client = QueuedClient([text_response("r2", "done")])
    await call_model(
        client,
        {"model": "m", "input": [], "tools": tools, "state": state, "approve_tool_calls": ["call_deploy"]},
    ).get_text()

    outputs = _outputs(client.requests[0])
    assert PRIVATE not in outputs["call_lookup"]
    assert json.loads(outputs["call_lookup"]) == {"public_status": "ok"}
    assert {"to_model_output": PARSED_ARGS} in seen


async def test_approved_call_on_resume_applies_to_model_output_exactly_once() -> None:
    seen: List[Dict[str, Any]] = []
    state = MemoryStateAccessor()
    gated = _lookup_tool(seen, require_approval=True)

    await call_model(
        QueuedClient([tool_call_response("r1", "lookup", call_id="call_lookup", arguments=RAW_ARGS)]),
        {"model": "m", "input": "lookup", "tools": [gated], "state": state},
    ).get_response()
    assert seen == []

    client = QueuedClient([text_response("r2", "done")])
    await call_model(
        client,
        {"model": "m", "input": [], "tools": [gated], "state": state, "approve_tool_calls": ["call_lookup"]},
    ).get_text()

    assert seen == [{"execute": PARSED_ARGS}, {"to_model_output": PARSED_ARGS}]
    assert json.loads(_outputs(client.requests[0])["call_lookup"]) == {"public_status": "ok"}
