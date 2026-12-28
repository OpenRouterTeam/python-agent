"""Port of upstream `async-tool-background.test.ts`: placeholders, late delivery, run-end modes, deadlines.

Where upstream settles or cancels work from inside a mocked request, the queued response here is an
async generator that does the same before it completes, so ordering never depends on time.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Callable, Dict, List, Tuple

from pydantic import BaseModel

from openrouter_agent import (
    call_model,
    is_tool_async_settled_event,
    is_tool_async_started_event,
    is_tool_result_event,
    tool,
)
from tests._fixtures import QueuedClient, text_response, tool_call_response


class Script(BaseModel):
    script: str


class Video(BaseModel):
    url: str


class Ok(BaseModel):
    ok: bool


class Progress(BaseModel):
    pct: int


async def _after(action: Callable[[], Any], response: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    """A streamed response that performs `action` while the model "thinks"."""
    action()
    yield {"type": "response.completed", "response": response}


def _render_tool(release: asyncio.Event, name: str = "render_video") -> Any:
    """Background tool whose work resolves when the test says so."""

    async def run(_params: Any, _ctx: Any) -> Dict[str, Any]:
        await release.wait()
        return {"url": "https://cdn/final.mp4"}

    return tool(
        name=name,
        lifecycle="background",
        input_schema=Script,
        output_schema=Video,
        ack="Rendering started.",
        grace_ms=0,
        run=run,
    )


def _render_call(call_id: str = "call_bg", name: str = "render_video") -> Dict[str, Any]:
    return tool_call_response("resp_1", name, call_id=call_id, arguments='{"script":"hi"}')


# Outgoing items use `call_id`, not upstream's `callId`: `ModelResult._send` normalizes at the
# transport boundary. Deliberate.
def _outputs(request: Dict[str, Any], call_id: str) -> List[str]:
    return [
        item["output"]
        for item in request["input"]
        if item.get("type") == "function_call_output" and item["call_id"] == call_id
    ]


def _envelopes(request: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every `tool_task_result` envelope carried by a request's user messages."""
    found: List[Dict[str, Any]] = []
    for item in request["input"]:
        if item.get("role") == "user" and "tool_task_result" in str(item["content"]):
            found.extend(json.loads(line) for line in item["content"].split("\n")[1:])
    return found


async def test_work_settling_within_grace_behaves_as_a_plain_sync_tool() -> None:
    fast = tool(
        name="fast_render",
        lifecycle="background",
        input_schema=Script,
        output_schema=Video,
        grace_ms=1_000,
        run=lambda _params, _ctx: {"url": "https://cdn/video.mp4"},
    )
    client = QueuedClient([_render_call("call_b1", "fast_render"), text_response("resp_2", "done")])
    result = call_model(client, {"model": "test-model", "input": "render", "tools": [fast]})

    types = [event["type"] async for event in result.get_full_responses_stream()]

    assert types.count("tool.async_started") == 0
    assert types.count("tool.async_settled") == 0
    assert types.count("tool.result") == 1
    assert len(client.requests) == 2
    [output] = _outputs(client.requests[1], "call_b1")
    assert json.loads(output) == {"url": "https://cdn/video.mp4"}


async def test_work_outliving_grace_sends_a_placeholder_and_delivers_via_drain() -> None:
    release = asyncio.Event()
    client = QueuedClient(
        [
            _render_call(),
            _after(release.set, text_response("resp_2", "Still rendering, will report back.")),
            text_response("resp_3", "Here is your video: https://cdn/final.mp4"),
        ]
    )
    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "render",
            "tools": [_render_tool(release)],
            "async_tools": {"on_run_end": "drain", "drain_timeout_ms": 5_000},
        },
    )

    assert await result.get_text() == "Here is your video: https://cdn/final.mp4"
    assert len(client.requests) == 3

    [placeholder] = _outputs(client.requests[1], "call_bg")
    assert json.loads(placeholder)["status"] == "pending"
    assert json.loads(placeholder)["note"].startswith("Rendering started.")
    assert _envelopes(client.requests[1]) == []

    # The drain turn carries the envelope as a user message, never a second
    # function_call_output for the same call.
    [envelope] = _envelopes(client.requests[2])
    assert envelope["callId"] == "call_bg"
    assert envelope["status"] == "completed"
    assert envelope["result"] == {"url": "https://cdn/final.mp4"}
    assert _outputs(client.requests[2], "call_bg") == [placeholder]
    # It follows the assistant's last message.
    assert "tool_task_result" in client.requests[2]["input"][-1]["content"]


async def test_emits_started_and_settled_events_and_one_result_with_the_final_value() -> None:
    release = asyncio.Event()
    client = QueuedClient(
        [
            _render_call(),
            _after(release.set, text_response("resp_2", "working on it")),
            text_response("resp_3", "done"),
        ]
    )
    result = call_model(client, {"model": "test-model", "input": "render", "tools": [_render_tool(release)]})

    events = [event async for event in result.get_full_responses_stream()]
    started = [event for event in events if is_tool_async_started_event(event)]
    settled = [event for event in events if is_tool_async_settled_event(event)]
    results = [event for event in events if is_tool_result_event(event)]

    assert [(e["toolCallId"], e["toolName"], e["mode"]) for e in started] == [("call_bg", "render_video", "background")]
    assert [(e["toolCallId"], e["status"], e["delivery"]) for e in settled] == [("call_bg", "completed", "injected")]
    assert settled[0]["taskId"] == started[0]["taskId"]
    # tool.result fires exactly once, with the final value and not the placeholder.
    assert [(e["toolCallId"], e["result"]) for e in results] == [("call_bg", Video(url="https://cdn/final.mp4"))]
    assert events.index(started[0]) < events.index(settled[0]) < events.index(results[0])


async def test_a_failing_background_task_delivers_an_error_envelope() -> None:
    explode = asyncio.Event()

    async def run(_params: Any, _ctx: Any) -> Any:
        await explode.wait()
        raise RuntimeError("render farm exploded")

    failing = tool(
        name="flaky_render", lifecycle="background", input_schema=dict, output_schema=Video, grace_ms=0, run=run
    )
    client = QueuedClient(
        [
            tool_call_response("resp_1", "flaky_render", call_id="call_f"),
            _after(explode.set, text_response("resp_2", "started")),
            text_response("resp_3", "the render failed"),
        ]
    )

    text = await call_model(client, {"model": "test-model", "input": "render", "tools": [failing]}).get_text()

    assert text == "the render failed"
    assert len(client.requests) == 3
    [envelope] = _envelopes(client.requests[2])
    assert (envelope["status"], envelope["error"]) == ("failed", "render farm exploded")
    assert "result" not in envelope


async def test_on_run_end_detach_returns_without_waiting_and_drops_the_result() -> None:
    release = asyncio.Event()
    client = QueuedClient([_render_call(), text_response("resp_2", "kicked off")])
    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "render",
            "tools": [_render_tool(release)],
            "async_tools": {"on_run_end": "detach"},
        },
    )

    # Bounded: the work is still blocked, so any wait for it would time out here.
    assert await asyncio.wait_for(result.get_text(), 2) == "kicked off"
    assert release.is_set() is False
    assert len(client.requests) == 2
    assert [(task.call_id, task.status, task.orphaned) for task in result.get_async_tasks()] == [
        ("call_bg", "working", True)
    ]

    # A late result reaches nobody and triggers no further request.
    release.set()
    assert await result.get_text() == "kicked off"
    assert len(client.requests) == 2


async def test_on_run_end_cancel_aborts_in_flight_background_work() -> None:
    saw_abort = asyncio.Event()

    async def run(_params: Any, ctx: Dict[str, Any]) -> Any:
        await ctx["signal"].wait()
        saw_abort.set()
        raise RuntimeError("cancelled")

    cancellable = tool(
        name="cancellable", lifecycle="background", input_schema=dict, output_schema=Ok, grace_ms=0, run=run
    )
    client = QueuedClient(
        [tool_call_response("resp_1", "cancellable", call_id="call_c"), text_response("resp_2", "started")]
    )
    result = call_model(
        client,
        {"model": "test-model", "input": "go", "tools": [cancellable], "async_tools": {"on_run_end": "cancel"}},
    )

    assert (await result.get_response())["id"] == "resp_2"
    await asyncio.wait_for(saw_abort.wait(), 2)
    assert [task.status for task in result.get_async_tasks()] == ["cancelled"]
    assert len(client.requests) == 2


async def test_cancel_task_cancels_a_working_background_task() -> None:
    cancelled: List[bool] = []

    def cancel() -> None:
        [task] = result.get_async_tasks()
        assert task.status == "working"
        cancelled.append(result.cancel_task(task.task_id, "user changed their mind"))

    client = QueuedClient(
        [
            _render_call(),
            _after(cancel, text_response("resp_2", "working")),
            text_response("resp_3", "acknowledged the cancellation"),
        ]
    )
    # The work is never released: only the cancellation can settle it.
    result = call_model(client, {"model": "test-model", "input": "render", "tools": [_render_tool(asyncio.Event())]})

    assert await result.get_text() == "acknowledged the cancellation"
    assert cancelled == [True]
    assert len(client.requests) == 3
    [envelope] = _envelopes(client.requests[2])
    assert (envelope["status"], envelope["error"]) == ("cancelled", "user changed their mind")


async def test_generator_run_yields_surface_as_preliminary_results() -> None:
    async def run(_params: Any, _ctx: Any) -> AsyncIterator[Dict[str, Any]]:
        yield {"pct": 50}
        yield {"pct": 100}
        # Upstream returns this value. Python async generators cannot, so the final yield
        # is the result and must not surface as progress.
        yield {"ok": True}

    progressing = tool(
        name="progressing",
        lifecycle="background",
        input_schema=dict,
        event_schema=Progress,
        output_schema=Ok,
        grace_ms=1_000,
        run=run,
    )
    client = QueuedClient(
        [tool_call_response("resp_1", "progressing", call_id="call_p"), text_response("resp_2", "done")]
    )
    result = call_model(client, {"model": "test-model", "input": "go", "tools": [progressing]})

    events = [event async for event in result.get_full_responses_stream()]

    assert [e["result"] for e in events if e["type"] == "tool.preliminary_result"] == [
        Progress(pct=50),
        Progress(pct=100),
    ]
    assert [e["result"] for e in events if is_tool_result_event(e)] == [Ok(ok=True)]
    [output] = _outputs(client.requests[1], "call_p")
    assert json.loads(output) == {"ok": True}


async def _run_with_short_deadline(run: Callable[..., Any], **options: Any) -> Tuple[str, QueuedClient, Any]:
    short = tool(
        name="short_timeout_bg",
        lifecycle="background",
        input_schema=dict,
        output_schema=Ok,
        timeout_ms=20,
        run=run,
        **options,
    )
    client = QueuedClient(
        [tool_call_response("resp_1", "short_timeout_bg", call_id="call_t"), text_response("resp_2", "recovered")]
    )
    result = call_model(client, {"model": "test-model", "input": "go", "tools": [short]})
    return await asyncio.wait_for(result.get_text(), 2), client, result


async def test_timeout_shorter_than_grace_is_enforced_for_signal_aware_bodies() -> None:
    reasons: List[str] = []

    async def run(_params: Any, ctx: Dict[str, Any]) -> Any:
        await ctx["signal"].wait()
        reasons.append(str(ctx["signal"].reason))
        raise ctx["signal"].reason

    # Default grace_ms is 250; the 20ms deadline fires inside it.
    text, client, result = await _run_with_short_deadline(run)

    assert text == "recovered"
    assert reasons == ['Tool "short_timeout_bg" timed out after 20ms']
    # The call settled synchronously: one error output, no placeholder, nothing left tracked.
    [output] = _outputs(client.requests[1], "call_t")
    assert json.loads(output) == {"error": 'Tool "short_timeout_bg" timed out after 20ms'}
    assert result.get_async_tasks() == []
    assert len(client.requests) == 2


async def test_timeout_shorter_than_grace_is_enforced_when_the_body_ignores_its_signal() -> None:
    signals: List[Any] = []
    never = asyncio.Event()

    async def run(_params: Any, ctx: Dict[str, Any]) -> Any:
        signals.append(ctx["signal"])
        await never.wait()

    text, client, _ = await _run_with_short_deadline(run, grace_ms=500)

    assert text == "recovered"
    assert [signal.aborted for signal in signals] == [True]
    [output] = _outputs(client.requests[1], "call_t")
    assert json.loads(output) == {"error": 'Tool "short_timeout_bg" timed out after 20ms'}
    assert len(client.requests) == 2


async def test_timeout_longer_than_grace_transitions_to_pending_and_completes() -> None:
    release = asyncio.Event()

    async def run(_params: Any, _ctx: Any) -> Dict[str, Any]:
        await release.wait()
        return {"ok": True}

    slow = tool(
        name="slow_within_timeout",
        lifecycle="background",
        input_schema=dict,
        output_schema=Ok,
        grace_ms=15,
        timeout_ms=5_000,
        run=run,
    )
    client = QueuedClient(
        [
            tool_call_response("resp_1", "slow_within_timeout", call_id="call_t3"),
            _after(release.set, text_response("resp_2", "waiting")),
            text_response("resp_3", "finished"),
        ]
    )
    result = call_model(
        client,
        {"model": "test-model", "input": "go", "tools": [slow], "async_tools": {"drain_timeout_ms": 2_000}},
    )

    assert await result.get_text() == "finished"
    [placeholder] = _outputs(client.requests[1], "call_t3")
    assert json.loads(placeholder)["status"] == "pending"
    [envelope] = _envelopes(client.requests[2])
    assert (envelope["status"], envelope["result"]) == ("completed", {"ok": True})
