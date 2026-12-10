import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.agents.installed import hermes_session
from harbor.agents.installed.hermes import Hermes
from harbor.agents.installed.hermes_session import NativeSession
from harbor.models.agent.context import AgentContext


@pytest.fixture(autouse=True)
def preserve_worker_process_umask():
    # serve() normally runs in its own process; these unit tests run it inline.
    original = os.umask(0)
    os.umask(original)
    try:
        yield
    finally:
        os.umask(original)


@pytest.mark.parametrize(
    "peer,expected",
    [
        (("127.0.0.1", 1234), None),
        (("::1", 1234, 0, 0), None),
        (("192.0.2.1", 443), 20),
        (("localhost.example", 443), 20),
        (None, 20),
    ],
)
def test_only_verified_loopback_peers_allow_delayed_pong(peer, expected):
    websocket = SimpleNamespace(remote_address=peer, ping_timeout=20)
    hermes_session.configure_local_transport(SimpleNamespace(websocket=websocket))
    assert websocket.ping_timeout == expected


@pytest.mark.asyncio
async def test_cold_gateway_can_become_ready_after_old_startup_budget(monkeypatch):
    clock = [0.0]
    attempts = []
    closed = []
    monkeypatch.setattr(
        hermes_session, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    monkeypatch.setattr(hermes_session.asyncio, "sleep", AsyncMock())
    client = SimpleNamespace(events=asyncio.Queue(), rpc=AsyncMock())
    client.events.put_nowait({"params": {"type": "gateway.ready"}})
    client.rpc.side_effect = [
        {"session_create": {"parameters": ["model"], "sources": ["oneshot"]}},
        {"stored_session_id": "native", "execution_generation": 0},
    ]

    @asynccontextmanager
    async def connect():
        attempts.append(len(attempts))
        try:
            if len(attempts) < 3:
                clock[0] += 45
                raise TimeoutError("cold gateway")
            yield client
        finally:
            closed.append(True)

    async with AsyncExitStack() as stack:
        native = await hermes_session.initialize_session(
            stack, SimpleNamespace(connect_gateway=connect), {"model": "test"}
        )
        assert native.session_id == "native"
        assert len(closed) == 2
        calls = client.rpc.call_args_list
        assert [call.args[0] for call in calls] == [
            "runtime.describe",
            "session.create",
        ]
        assert all(30 < call.kwargs["_timeout"] <= 150 for call in calls)
    assert len(attempts) == len(closed) == 3


@pytest.mark.asyncio
async def test_session_creation_timeout_does_not_reconnect_or_replay():
    client = SimpleNamespace(events=asyncio.Queue(), rpc=AsyncMock())
    client.events.put_nowait({"params": {"type": "gateway.ready"}})
    client.rpc.side_effect = [
        {"session_create": {"parameters": [], "sources": ["oneshot"]}},
        TimeoutError("acknowledgement lost"),
    ]
    connections = []

    @asynccontextmanager
    async def connect():
        connections.append(True)
        yield client

    async with AsyncExitStack() as stack:
        with pytest.raises(TimeoutError, match="acknowledgement lost"):
            await hermes_session.initialize_session(
                stack, SimpleNamespace(connect_gateway=connect), {}
            )
    assert len(connections) == 1
    assert [call.args[0] for call in client.rpc.call_args_list] == [
        "runtime.describe",
        "session.create",
    ]


@pytest.mark.asyncio
async def test_stalled_initialization_is_bounded_and_connection_is_closed(monkeypatch):
    monkeypatch.setattr(hermes_session, "INITIALIZATION_TIMEOUT_SEC", 0.01)
    client = SimpleNamespace(events=asyncio.Queue(), rpc=AsyncMock())
    closed = asyncio.Event()

    @asynccontextmanager
    async def connect():
        try:
            yield client
        finally:
            closed.set()

    async with AsyncExitStack() as stack:
        with pytest.raises(TimeoutError):
            await hermes_session.initialize_session(
                stack, SimpleNamespace(connect_gateway=connect), {}
            )
    assert closed.is_set()
    client.rpc.assert_not_called()


class FakeGateway:
    def __init__(self, *, result=None, disconnect=False):
        self.events = asyncio.Queue()
        self.calls = []
        self.result = (
            result
            if result is not None
            else {"completed": True, "session_id": "native"}
        )
        self.disconnect = disconnect

    def event(self, session, admission, kind="message.complete", **payload):
        self.events.put_nowait(
            {
                "params": {
                    "session_id": session,
                    "admission_id": admission,
                    "type": kind,
                    "execution_generation": 3,
                    "payload": {"outcome": "completed", **payload},
                }
            }
        )

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if method == "prompt.submit":
            if self.disconnect:
                self.events.put_nowait(RuntimeError("disconnected"))
            else:
                # Completion arrives before submit returns, with unrelated events.
                self.event("other-session", "wrong")
                self.event("native", "old-admission")
                self.event("native", params["input_id"])
            return {"admission_id": params["input_id"]}
        if method == "prompt.receipt":
            return {"status": "terminal", "result": self.result}
        return {}


def session(client):
    return NativeSession(
        client, {"stored_session_id": "native", "execution_generation": 0}
    )


@pytest.mark.asyncio
async def test_multiple_inputs_share_session_and_correlate_early_completions():
    gateway = FakeGateway()
    native = session(gateway)
    for number in range(2):
        response = await native.prompt(
            {"id": str(number), "text": f"exact text {number}"}
        )
        assert response["ok"] is True
        assert response["admission_id"] == str(number)
        assert response["control_session_id"] == "native"
    submits = [params for method, params in gateway.calls if method == "prompt.submit"]
    assert [row["text"] for row in submits] == ["exact text 0", "exact text 1"]
    assert all(row["session_id"] == "native" for row in submits)
    assert not any(
        method in {"session.create", "session.resume"} for method, _ in gateway.calls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flags",
    [
        {"completed": False},
        {"completed": True, "partial": True},
        {"completed": True, "failed": True},
        {"completed": True, "interrupted": True},
    ],
)
async def test_completed_event_does_not_hide_failed_native_result(flags):
    native = session(FakeGateway(result=flags))
    assert (await native.prompt({"id": "one", "text": "input"}))["ok"] is False
    with pytest.raises(RuntimeError, match="refusing to replay"):
        await native.prompt({"id": "two", "text": "next"})


@pytest.mark.asyncio
async def test_disconnect_interrupts_and_never_replays():
    gateway = FakeGateway(disconnect=True)
    native = session(gateway)
    with pytest.raises(RuntimeError, match="disconnected"):
        await native.prompt({"id": "one", "text": "input"})
    with pytest.raises(RuntimeError, match="refusing to replay"):
        await native.prompt({"id": "one", "text": "input"})
    assert [method for method, _ in gateway.calls] == [
        "prompt.submit",
        "session.interrupt",
    ]


@pytest.mark.asyncio
async def test_cancellation_interrupts_native_execution(monkeypatch):
    gateway = FakeGateway()
    rpc = AsyncMock(return_value={"admission_id": "one"})
    monkeypatch.setattr(gateway, "rpc", rpc)
    native = session(gateway)
    running = asyncio.create_task(native.prompt({"id": "one", "text": "input"}))
    await asyncio.sleep(0)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert rpc.call_args.args == ("session.interrupt",)
    assert native.broken


@pytest.mark.asyncio
async def test_blocking_native_approval_is_not_auto_answered():
    gateway = FakeGateway()
    gateway.event("native", "one", "approval.request")
    with pytest.raises(RuntimeError, match="approval.request"):
        await session(gateway).prompt({"id": "one", "text": "input"})
    assert not any(method == "approval.respond" for method, _ in gateway.calls)


@pytest.mark.asyncio
async def test_persistent_adapter_records_deltas_without_cli_or_export(
    tmp_path, monkeypatch
):
    agent = Hermes(logs_dir=tmp_path, model_name="openai/test", persistent=True)
    agent._interaction_metadata = {"connection_id": "one", "worker_pid": 123}
    request = AsyncMock(
        side_effect=[
            {
                "id": "first",
                "ok": True,
                "admission_id": "a",
                "usage": {
                    "session_id": "native",
                    "input_tokens": 10,
                    "output_tokens": 2,
                },
            },
            {
                "id": "next",
                "ok": True,
                "admission_id": "b",
                "usage": {
                    "session_id": "native",
                    "input_tokens": 25,
                    "output_tokens": 5,
                },
            },
        ]
    )
    monkeypatch.setattr(agent, "interaction_request", request)
    environment = AsyncMock()
    first, second = AgentContext(), AgentContext()
    await agent.run("first", environment, first)
    await agent.resume("next", environment, second)
    assert (first.n_input_tokens, second.n_input_tokens) == (10, 15)
    assert (first.n_output_tokens, second.n_output_tokens) == (2, 3)
    assert second.metadata is not None
    assert second.metadata["hermes_interaction"]["connection_id"] == "one"
    environment.exec.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response,settled",
    [
        (
            {"id": "x", "ok": False, "outcome": "failed", "usage": {"failed": True}},
            True,
        ),
        ({"id": "x", "ok": False, "error": "RuntimeError: disconnected"}, False),
    ],
)
async def test_failed_turn_reports_whether_native_result_was_committed(
    tmp_path, monkeypatch, response, settled
):
    agent = Hermes(logs_dir=tmp_path, model_name="openai/test", persistent=True)
    agent._interaction_metadata = {"connection_id": "one"}
    monkeypatch.setattr(agent, "interaction_request", AsyncMock(return_value=response))
    with pytest.raises(RuntimeError, match="did not complete") as raised:
        await agent.run("input", AsyncMock(), AgentContext())
    assert raised.value.native_settled is settled


@pytest.mark.asyncio
async def test_wrong_relay_correlation_is_rejected(tmp_path):
    agent = Hermes(logs_dir=tmp_path, model_name="openai/test", persistent=True)
    agent._interaction_dir, agent._interaction_closed = "/tmp/test", False
    environment = AsyncMock()
    environment.exec.return_value = SimpleNamespace(
        return_code=0,
        stdout="HARBOR_HERMES_RESULT=" + json.dumps({"id": "stale", "ok": True}),
    )
    with pytest.raises(RuntimeError, match="different input"):
        await agent.interaction_request(environment, "prompt", text="input")


@pytest.mark.asyncio
async def test_committed_relay_result_does_not_spawn_cleanup_exec(
    tmp_path, monkeypatch
):
    agent = Hermes(logs_dir=tmp_path, model_name="openai/test", persistent=True)
    agent._interaction_dir, agent._interaction_closed = "/tmp/test", False
    monkeypatch.setattr(
        "harbor.agents.installed.hermes.uuid.uuid4",
        lambda: SimpleNamespace(hex="correlated"),
    )
    environment = AsyncMock()
    environment.exec.side_effect = [
        SimpleNamespace(
            return_code=0, stdout='HARBOR_HERMES_RESULT={"id":"correlated","ok":true}'
        ),
        RuntimeError("cleanup timed out"),
    ]
    response = await agent.interaction_request(environment, "prompt", text="input")
    assert response == {"id": "correlated", "ok": True}
    assert environment.exec.await_count == 1
    assert " relay " in environment.exec.call_args.kwargs["command"]


@pytest.mark.asyncio
async def test_relay_failure_preserves_original_error_without_replaying(tmp_path):
    agent = Hermes(logs_dir=tmp_path, model_name="openai/test", persistent=True)
    agent._interaction_dir, agent._interaction_closed = "/tmp/test", False
    environment = AsyncMock()
    environment.exec.side_effect = RuntimeError("relay delivery unknown")
    with pytest.raises(RuntimeError, match="relay delivery unknown"):
        await agent.interaction_request(environment, "prompt", text="input")
    assert environment.exec.await_count == 1
