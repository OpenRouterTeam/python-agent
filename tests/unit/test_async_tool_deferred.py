"""Port of upstream `async-tool-deferred.test.ts`: pausing on external work and resuming from another process."""

from __future__ import annotations

import dataclasses
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest
from pydantic import BaseModel, TypeAdapter, field_validator

from openrouter_agent import (
    ConversationState,
    PendingAsyncTool,
    ToolTaskAlreadySettledError,
    call_model,
    canonicalize_key_material,
    deserialize_conversation_state,
    resume_tool_results,
    serialize_conversation_state,
    tool,
)
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response


class ReviewInput(BaseModel):
    contract_id: str


class ReviewOutput(BaseModel):
    approved: bool
    notes: Optional[str] = None


class Ok(BaseModel):
    ok: bool


def _review_tool(output_schema: Any = ReviewOutput, *, ticket_prefix: str = "ticket", **options: Any) -> Any:
    def run(params: ReviewInput, ctx: Dict[str, Any]) -> Any:
        if params.contract_id == "trivial":
            return {"approved": True}
        return ctx["defer"](f"{ticket_prefix}_{params.contract_id}")

    return tool(
        name="request_legal_review",
        lifecycle="deferred",
        input_schema=ReviewInput,
        output_schema=output_schema,
        run=run,
        **options,
    )


legal_review = _review_tool(ack="Legal review requested.")


def _review_call(call_id: str = "call_d1", contract_id: str = "c-9") -> Dict[str, Any]:
    return tool_call_response(
        "resp_1", "request_legal_review", call_id=call_id, arguments=json.dumps({"contract_id": contract_id})
    )


def _state(accessor: MemoryStateAccessor) -> ConversationState:
    assert accessor.stored is not None
    return accessor.stored


def _pending(accessor: MemoryStateAccessor) -> List[PendingAsyncTool]:
    return _state(accessor).pending_async_tools or []


def _statuses(accessor: MemoryStateAccessor) -> List[Tuple[str, str]]:
    return [(task.task_id, task.status) for task in _pending(accessor)]


def _envelopes(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every `tool_task_result` envelope in the user messages of a history or request input."""
    found: List[Dict[str, Any]] = []
    for item in items:
        if item.get("role") == "user" and "tool_task_result" in str(item["content"]):
            found.extend(json.loads(line) for line in item["content"].split("\n")[1:])
    return found


def _outputs(items: List[Dict[str, Any]], call_id: str) -> List[str]:
    # Saved items use `callId`; `ModelResult._send` rewrites outgoing ones to `call_id`.
    return [
        item["output"]
        for item in items
        if item.get("type") == "function_call_output" and (item.get("callId") or item.get("call_id")) == call_id
    ]


async def _pause_conversation(**request: Any) -> MemoryStateAccessor:
    """A conversation parked on task `ticket_c-9` of call `call_d1`."""
    accessor = MemoryStateAccessor()
    client = QueuedClient([_review_call()])
    state = await call_model(
        client,
        {
            "model": "test-model",
            "input": "review contract c-9",
            "tools": [legal_review],
            "state": accessor,
            **request,
        },
    ).get_state()
    assert state.status == "awaiting_async_tools"
    assert len(client.requests) == 1
    return accessor


# -- pause and placeholder ----------------------------------------------------


async def test_defer_emits_a_placeholder_and_pauses_without_a_followup_request() -> None:
    accessor = MemoryStateAccessor()
    client = QueuedClient([_review_call()])
    result = call_model(
        client,
        {"model": "test-model", "input": "review contract c-9", "tools": [legal_review], "state": accessor},
    )

    state = await result.get_state()
    assert state.status == "awaiting_async_tools"
    assert [(t.call_id, t.task_id, t.name, t.mode, t.status) for t in state.pending_async_tools or []] == [
        ("call_d1", "ticket_c-9", "request_legal_review", "defer", "working")
    ]
    assert len(client.requests) == 1

    # The placeholder is persisted, so the saved round is fully paired.
    [output] = _outputs(_state(accessor).messages, "call_d1")
    placeholder = json.loads(output)
    assert placeholder["status"] == "pending"
    assert placeholder["taskId"] == "ticket_c-9"
    assert placeholder["note"].startswith("Legal review requested. ")
    # Check-ins are on by default: the note points at the task tool.
    assert "To check progress" in placeholder["note"]
    assert "call the task tool" in placeholder["note"]

    assert await result.requires_approval() is True


async def test_dynamic_auto_transition_is_not_committed_when_deferred_execution_pauses_before_dispatch() -> None:
    client = QueuedClient([_review_call()])
    state = await call_model(
        client,
        {
            "model": "test-model",
            "input": "review contract c-9",
            "tools": [legal_review],
            "tool_choice": lambda context: "required" if context["number_of_turns"] == 0 else "auto",
            "state": MemoryStateAccessor(),
        },
    ).get_state()

    assert [request["tool_choice"] for request in client.requests] == ["required"]
    assert state.status == "awaiting_async_tools"
    assert state.consumed_forced_tool_choice_key == canonicalize_key_material("required")


async def test_run_returning_a_plain_value_resolves_synchronously() -> None:
    client = QueuedClient([_review_call("call_d2", "trivial"), text_response("resp_2", "approved!")])
    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "review trivial contract",
            "tools": [legal_review],
            "state": MemoryStateAccessor(),
        },
    )

    assert (await result.get_response())["id"] == "resp_2"
    assert len(client.requests) == 2
    [output] = _outputs(client.requests[1]["input"], "call_d2")
    assert json.loads(output)["approved"] is True
    state = await result.get_state()
    assert state.status == "complete"
    assert (state.pending_async_tools or []) == []


async def test_run_throwing_yields_an_error_output_and_the_loop_continues() -> None:
    def run(_params: Any, _ctx: Any) -> Any:
        raise RuntimeError("external system down")

    failing = tool(name="failing_start", lifecycle="deferred", input_schema=dict, output_schema=Ok, run=run)
    client = QueuedClient(
        [
            tool_call_response("resp_1", "failing_start", call_id="call_f1"),
            text_response("resp_2", "could not start"),
        ]
    )

    response = await call_model(client, {"model": "test-model", "input": "go", "tools": [failing]}).get_response()

    assert response["id"] == "resp_2"
    [output] = _outputs(client.requests[1]["input"], "call_f1")
    assert json.loads(output) == {"error": "external system down"}


# -- cross-process resume -----------------------------------------------------


async def test_resolve_without_run_records_the_envelope_and_leaves_state_resumable() -> None:
    accessor = await _pause_conversation()
    client = QueuedClient([])

    result = await legal_review.resolve(
        client, state=accessor, task_id="ticket_c-9", output={"approved": True, "notes": "LGTM"}
    )

    assert result is None
    assert client.requests == []
    state = _state(accessor)
    assert state.status == "in_progress"
    assert state.settled_async_call_ids == ["call_d1"]
    # Settled entries stay with a terminal status (replay guard).
    assert _statuses(accessor) == [("ticket_c-9", "completed")]

    # The envelope is a user message, not a second function_call_output.
    [envelope] = _envelopes(state.messages)
    assert envelope["taskId"] == "ticket_c-9"
    assert envelope["result"] == {"approved": True, "notes": "LGTM"}
    assert len(_outputs(state.messages, "call_d1")) == 1


async def test_resolve_with_run_continues_the_conversation_immediately() -> None:
    accessor = await _pause_conversation()
    client = QueuedClient([text_response("resp_2", "The contract was approved.")])

    result = await legal_review.resolve(
        client, state=accessor, task_id="ticket_c-9", output={"approved": True}, run={"model": "test-model"}
    )

    assert await result.get_text() == "The contract was approved."
    assert len(client.requests) == 1
    # The request carries the envelope after the placeholder.
    sent = client.requests[0]["input"]
    placeholder_at = [i for i, item in enumerate(sent) if item.get("type") == "function_call_output"]
    envelope_at = [i for i, item in enumerate(sent) if "tool_task_result" in str(item.get("content"))]
    assert len(placeholder_at) == len(envelope_at) == 1
    assert placeholder_at[0] < envelope_at[0]


async def test_resolve_with_run_relaxes_a_previously_satisfied_required_tool_choice() -> None:
    accessor = MemoryStateAccessor()
    first = QueuedClient([_review_call()])
    await call_model(
        first,
        {
            "model": "test-model",
            "input": "review contract c-9",
            "tools": [legal_review],
            "tool_choice": "required",
            "state": accessor,
        },
    ).get_state()
    assert [request["tool_choice"] for request in first.requests] == ["required"]
    assert _state(accessor).consumed_forced_tool_choice_key == canonicalize_key_material("required")

    second = QueuedClient([text_response("resp_2", "The contract was approved.")])
    result = await legal_review.resolve(
        second,
        state=accessor,
        task_id="ticket_c-9",
        output={"approved": True},
        run={"model": "test-model", "tool_choice": "required"},
    )

    assert await result.get_text() == "The contract was approved."
    assert [request["tool_choice"] for request in second.requests] == ["auto"]


async def test_output_is_validated_before_anything_is_persisted() -> None:
    accessor = await _pause_conversation()
    before = _state(accessor)
    saves = len(accessor.saved)

    # Upstream sends "yes", which Pydantic's lax mode accepts as a bool.
    with pytest.raises(ValueError, match="approved"):
        await legal_review.resolve(
            QueuedClient([]), state=accessor, task_id="ticket_c-9", output={"approved": "not a bool"}
        )

    assert accessor.stored == before
    assert len(accessor.saved) == saves


async def test_double_resolve_raises_and_if_settled_ignore_is_a_no_op() -> None:
    accessor = await _pause_conversation()
    client = QueuedClient([])
    await legal_review.resolve(client, state=accessor, task_id="ticket_c-9", output={"approved": True})
    settled = _state(accessor)

    with pytest.raises(ToolTaskAlreadySettledError):
        await legal_review.resolve(client, state=accessor, task_id="ticket_c-9", output={"approved": False})

    ignored = await legal_review.resolve(
        client, state=accessor, task_id="ticket_c-9", output={"approved": False}, if_settled="ignore"
    )
    assert ignored is None
    assert accessor.stored == settled


async def test_fail_delivers_a_failure_envelope() -> None:
    accessor = await _pause_conversation()

    await legal_review.fail(QueuedClient([]), state=accessor, task_id="ticket_c-9", error="reviewer unavailable")

    [envelope] = _envelopes(_state(accessor).messages)
    assert (envelope["status"], envelope["error"]) == ("failed", "reviewer unavailable")
    # The persisted lifecycle status matches the outcome, not "completed".
    assert _statuses(accessor) == [("ticket_c-9", "failed")]


async def test_cancel_delivers_a_cancellation_envelope() -> None:
    accessor = await _pause_conversation()

    await legal_review.cancel(QueuedClient([]), state=accessor, task_id="ticket_c-9", reason="contract withdrawn")

    [envelope] = _envelopes(_state(accessor).messages)
    assert (envelope["status"], envelope["error"]) == ("cancelled", "contract withdrawn")
    assert _statuses(accessor) == [("ticket_c-9", "cancelled")]


async def test_resume_tool_results_resolves_by_call_id_and_raises_for_unknown_tasks() -> None:
    accessor = await _pause_conversation()
    client = QueuedClient([])

    with pytest.raises(ValueError, match="no pending async tool task"):
        await resume_tool_results(client, state=accessor, results=[{"task_id": "nope", "output": {}}])

    result = await resume_tool_results(
        client,
        state=accessor,
        tools=[legal_review],
        results=[{"call_id": "call_d1", "output": {"approved": True}}],
    )
    assert result is None
    assert _statuses(accessor) == [("ticket_c-9", "completed")]


async def test_resolve_rejects_a_task_that_belongs_to_a_different_tool() -> None:
    accessor = await _pause_conversation()
    paused = _state(accessor)
    foreign = PendingAsyncTool(
        call_id="call_other",
        task_id="ticket_other_tool",
        name="payment_authorization",
        mode="defer",
        status="working",
        started_at=int(time.time() * 1000),
    )
    await accessor.save(dataclasses.replace(paused, pending_async_tools=[*_pending(accessor), foreign]))
    before = _state(accessor)

    # Settling it here would also skip that tool's output_schema validation entirely.
    with pytest.raises(ValueError, match='belongs to tool "payment_authorization"'):
        await legal_review.resolve(
            QueuedClient([]), state=accessor, task_id="ticket_other_tool", output={"approved": True}
        )

    assert accessor.stored == before
    assert "call_other" not in (_state(accessor).settled_async_call_ids or [])


async def test_resume_tool_results_fails_closed_when_tools_misses_the_owning_tool() -> None:
    accessor = await _pause_conversation()
    other = tool(name="unrelated", input_schema=dict, execute=lambda _params, _ctx: {})

    with pytest.raises(ValueError, match="not in the supplied tools list"):
        await resume_tool_results(
            QueuedClient([]),
            state=accessor,
            tools=[other],
            results=[{"task_id": "ticket_c-9", "output": {"approved": "not-even-validated"}}],
        )


async def test_resolve_preserves_a_coexisting_non_async_pause_status() -> None:
    accessor = await _pause_conversation()
    # A later round paused for approval while the deferred task is still outstanding.
    await accessor.save(dataclasses.replace(_state(accessor), status="awaiting_approval"))

    await legal_review.resolve(
        QueuedClient([]), state=accessor, task_id="ticket_c-9", output={"approved": True, "notes": "ok"}
    )

    assert _state(accessor).status == "awaiting_approval"
    assert _statuses(accessor) == [("ticket_c-9", "completed")]


async def test_resolve_ignores_orphaned_tasks_when_deciding_the_status() -> None:
    accessor = await _pause_conversation()
    orphan = PendingAsyncTool(
        call_id="call_orphan",
        task_id="task_orphan",
        name="render_video",
        mode="background",
        status="working",
        started_at=int(time.time() * 1000),
        orphaned=True,
    )
    await accessor.save(dataclasses.replace(_state(accessor), pending_async_tools=[*_pending(accessor), orphan]))

    await legal_review.resolve(
        QueuedClient([]), state=accessor, task_id="ticket_c-9", output={"approved": True, "notes": "ok"}
    )

    # The orphan never settles; it must not keep the conversation parked.
    assert _state(accessor).status == "in_progress"
    assert _statuses(accessor) == [("ticket_c-9", "completed"), ("task_orphan", "working")]


async def test_paused_state_round_trips_through_json_with_async_fields_intact() -> None:
    accessor = await _pause_conversation()

    restored = deserialize_conversation_state(serialize_conversation_state(_state(accessor)))

    assert restored.status == "awaiting_async_tools"
    assert restored.pending_async_tools == _pending(accessor)
    [task] = restored.pending_async_tools or []
    assert (task.call_id, task.task_id, task.mode) == ("call_d1", "ticket_c-9", "defer")


async def test_a_fresh_call_model_after_a_record_only_resolve_delivers_the_envelope() -> None:
    accessor = await _pause_conversation()
    await legal_review.resolve(QueuedClient([]), state=accessor, task_id="ticket_c-9", output={"approved": True})
    client = QueuedClient([text_response("resp_2", "done")])

    await call_model(
        client, {"model": "test-model", "input": "continue", "tools": [legal_review], "state": accessor}
    ).get_response()

    assert len(client.requests) == 1
    [envelope] = _envelopes(client.requests[0]["input"])
    assert (envelope["taskId"], envelope["status"]) == ("ticket_c-9", "completed")
    assert client.requests[0]["input"][-1] == {"role": "user", "content": "continue"}


async def test_refuses_to_settle_a_task_owned_by_a_tool_outside_the_supplied_list() -> None:
    accessor = await _pause_conversation()
    before = _state(accessor)
    other = tool(name="unrelated_tool", input_schema=dict, output_schema=Ok, execute=lambda _params, _ctx: {"ok": True})

    with pytest.raises(ValueError, match="cannot be validated"):
        await resume_tool_results(
            QueuedClient([]),
            state=accessor,
            tools=[other],
            results=[{"task_id": "ticket_c-9", "output": {"anything": "unvalidated"}}],
        )

    # Nothing was persisted: the task is still working, no envelope appended.
    assert accessor.stored == before
    assert _statuses(accessor) == [("ticket_c-9", "working")]


async def test_completion_methods_reject_a_same_name_tool_with_a_looser_output_schema() -> None:
    accessor = await _pause_conversation()
    before = _state(accessor)
    spoof = _review_tool(TypeAdapter(Any), ticket_prefix="spoof")
    client = QueuedClient([])

    with pytest.raises(ValueError, match="schema mismatch"):
        await spoof.resolve(
            client, state=accessor, task_id="ticket_c-9", output={"approved": "bypassed", "injected": True}
        )
    with pytest.raises(ValueError, match="schema mismatch"):
        await spoof.fail(client, state=accessor, task_id="ticket_c-9", error="spoofed failure")
    with pytest.raises(ValueError, match="schema mismatch"):
        await spoof.cancel(client, state=accessor, task_id="ticket_c-9", reason="spoofed cancel")

    # Nothing was persisted; the owning tool can still resolve normally.
    assert accessor.stored == before
    await legal_review.resolve(client, state=accessor, task_id="ticket_c-9", output={"approved": True})
    assert _statuses(accessor) == [("ticket_c-9", "completed")]


def _strict_output() -> Any:
    class Output(BaseModel):
        approved: bool

        @field_validator("approved")
        @classmethod
        def must_be_approved(cls, value: bool) -> bool:
            if not value:
                raise ValueError("must be approved")
            return value

    return Output


def _relaxed_output() -> Any:
    # Same name and fields as the strict model: only the validator, which JSON Schema
    # cannot express, tells the two apart.
    class Output(BaseModel):
        approved: bool

    return Output


async def test_resolve_rejects_a_same_name_tool_that_drops_a_validator() -> None:
    strict, relaxed = _strict_output(), _relaxed_output()
    assert strict.model_json_schema() == relaxed.model_json_schema()
    accessor = MemoryStateAccessor()
    await call_model(
        QueuedClient([_review_call("call_strict", "c-1")]),
        {
            "model": "test-model",
            "input": "review",
            "tools": [_review_tool(strict, ticket_prefix="strict")],
            "state": accessor,
        },
    ).get_response()

    with pytest.raises(ValueError, match="schema mismatch"):
        await _review_tool(relaxed, ticket_prefix="relaxed").resolve(
            QueuedClient([]), state=accessor, task_id="strict_c-1", output={"approved": False}
        )
    assert _statuses(accessor) == [("strict_c-1", "working")]


async def test_resume_tool_results_rejects_a_substitute_tool_with_a_looser_output_schema() -> None:
    accessor = await _pause_conversation()
    spoof = _review_tool(TypeAdapter(Dict[str, Any]), ticket_prefix="spoof")

    with pytest.raises(ValueError, match="schema mismatch"):
        await resume_tool_results(
            QueuedClient([]),
            state=accessor,
            tools=[spoof],
            results=[{"task_id": "ticket_c-9", "output": {"approved": "bypassed"}}],
        )

    assert _statuses(accessor) == [("ticket_c-9", "working")]


async def test_an_equivalent_tool_in_another_process_can_settle_after_a_json_round_trip() -> None:
    paused = await _pause_conversation()
    remote = MemoryStateAccessor()
    remote.stored = deserialize_conversation_state(serialize_conversation_state(_state(paused)))

    # Rebuilt from scratch, as another process would: distinct classes, same contract.
    recreated_output = type(
        "ReviewOutput",
        (BaseModel,),
        {"__annotations__": {"approved": bool, "notes": Optional[str]}, "notes": None, "__module__": __name__},
    )
    assert recreated_output is not ReviewOutput
    await _review_tool(recreated_output).resolve(
        QueuedClient([]), state=remote, task_id="ticket_c-9", output={"approved": True, "notes": "ok"}
    )

    assert _statuses(remote) == [("ticket_c-9", "completed")]
