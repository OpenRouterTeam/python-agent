"""Port of upstream tests/unit/stop-when-before-approval.test.ts (844845f).

With `allow_final_response=False`, a `stop_when` already met on the first
response means no tool from that response runs. Pausing for an approval-gated
call must therefore not execute its auto-approved sibling; the sibling is saved
as a skipped result so the resume request still has a matching output.
"""

from __future__ import annotations

from typing import Any, List

from pydantic import BaseModel

from openrouter_agent import call_model, tool
from tests._fixtures import MemoryStateAccessor, QueuedClient, function_call_item, make_response


class VInput(BaseModel):
    v: str


class OkOutput(BaseModel):
    ok: bool


def _tools(auto_calls: List[Any], gated_calls: List[Any]) -> List[Any]:
    def auto_execute(params: Any, _ctx: Any) -> Any:
        auto_calls.append(params)
        return {"ok": True}

    def gated_execute(params: Any, _ctx: Any) -> Any:
        gated_calls.append(params)
        return {"ok": True}

    return [
        tool(name="auto", input_schema=VInput, output_schema=OkOutput, execute=auto_execute),
        tool(
            name="gated",
            input_schema=VInput,
            output_schema=OkOutput,
            execute=gated_execute,
            require_approval=True,
        ),
    ]


def _client() -> QueuedClient:
    return QueuedClient(
        [
            make_response(
                "resp_1",
                [
                    function_call_item("call_auto", "auto", '{"v":"a"}'),
                    function_call_item("call_gated", "gated", '{"v":"g"}'),
                ],
            )
        ]
    )


async def test_does_not_run_an_auto_sibling_of_an_approval_gated_call_when_stop_when_is_met() -> None:
    auto_calls: List[Any] = []
    gated_calls: List[Any] = []
    state = MemoryStateAccessor()
    client = _client()

    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "go",
            "tools": _tools(auto_calls, gated_calls),
            "state": state,
            "stop_when": lambda _options: True,
            "allow_final_response": False,
        },
    )
    await result.get_response()

    assert auto_calls == []
    assert gated_calls == []
    assert len(client.requests) == 1
    saved = state.stored
    assert saved is not None
    assert saved.status == "awaiting_approval"
    assert [call.id for call in saved.pending_tool_calls or []] == ["call_gated"]
    # The skipped sibling still gets a matching output for the resume request.
    assert [(r.call_id, r.name, r.output, r.error) for r in saved.unsent_tool_results or []] == [
        ("call_auto", "auto", None, "Tool execution skipped: stop condition met")
    ]
    assert await result.requires_approval() is True


async def test_still_runs_the_auto_sibling_when_stop_when_is_not_met() -> None:
    auto_calls: List[Any] = []
    state = MemoryStateAccessor()
    client = _client()

    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "go",
            "tools": _tools(auto_calls, []),
            "state": state,
            "stop_when": lambda _options: False,
            "allow_final_response": False,
        },
    )
    await result.get_response()

    assert len(auto_calls) == 1
    saved = state.stored
    assert saved is not None
    assert saved.status == "awaiting_approval"
    assert [call.id for call in saved.pending_tool_calls or []] == ["call_gated"]
    assert [r.call_id for r in saved.unsent_tool_results or []] == ["call_auto"]
