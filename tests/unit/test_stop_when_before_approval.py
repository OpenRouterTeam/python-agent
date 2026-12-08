"""Port of upstream `tests/unit/stop-when-before-approval.test.ts` (#143).

With `allow_final_response=False`, a `stop_when` already met on the first
response means no tool from it runs. Pausing for an approval-gated call must
then not execute its auto-approved siblings; they are saved as skipped results
so the paused turn stays well-formed for the resume.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from openrouter_agent import call_model, tool
from openrouter_agent.tool_types import UnsentToolResult
from tests._fixtures import MemoryStateAccessor, QueuedClient, function_call_item, make_response


def _tools() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    executions = {"auto": 0, "gated": 0}

    def run_auto(_params: Any, _context: Any) -> Any:
        executions["auto"] += 1
        return {"ok": True}

    def run_gated(_params: Any, _context: Any) -> Any:
        executions["gated"] += 1
        return {"ok": True}

    auto = tool(name="auto", input_schema=dict, output_schema=dict, execute=run_auto)
    gated = tool(name="gated", input_schema=dict, output_schema=dict, execute=run_gated, require_approval=True)
    return [auto, gated], executions


def _batch() -> Dict[str, Any]:
    return make_response(
        "resp_1",
        [
            function_call_item("call_auto", "auto", '{"v":"x"}'),
            function_call_item("call_gated", "gated", '{"v":"x"}'),
        ],
    )


async def test_does_not_run_an_auto_sibling_of_a_gated_call_when_stop_when_is_already_met() -> None:
    tools, executions = _tools()
    state = MemoryStateAccessor()
    client = QueuedClient([_batch()])

    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "go",
            "tools": tools,
            "state": state,
            "stop_when": lambda _steps: True,
            "allow_final_response": False,
        },
    )
    await result.get_response()

    assert executions == {"auto": 0, "gated": 0}
    assert len(client.requests) == 1
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"
    assert [call.id for call in state.stored.pending_tool_calls or []] == ["call_gated"]
    # The skipped sibling still gets a matching output for the resume request.
    assert state.stored.unsent_tool_results == [
        UnsentToolResult(
            call_id="call_auto", name="auto", output=None, error="Tool execution skipped: stop condition met"
        )
    ]
    assert await result.requires_approval() is True


async def test_still_runs_the_auto_sibling_when_stop_when_is_not_met() -> None:
    tools, executions = _tools()
    state = MemoryStateAccessor()

    await call_model(
        QueuedClient([_batch()]),
        {
            "model": "test-model",
            "input": "go",
            "tools": tools,
            "state": state,
            "stop_when": lambda _steps: False,
            "allow_final_response": False,
        },
    ).get_response()

    assert executions == {"auto": 1, "gated": 0}
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"
    assert [call.id for call in state.stored.pending_tool_calls or []] == ["call_gated"]
    assert [r.call_id for r in state.stored.unsent_tool_results or []] == ["call_auto"]
