"""Resident interaction delegation and response correlation."""

import os
import shutil
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from harbor.agents.installed.persistent_acp import PersistentACP
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.claude_code import ClaudeCode
from harbor.models.agent.context import AgentContext
from harbor.environments.base import ExecResult
from harbor.agents.installed.openclaw import OpenClaw


def artifact_environment(logs_dir):
    environment = AsyncMock()
    environment.is_path_mounted = Mock(return_value=False)
    environment.exec.return_value = ExecResult(return_code=0)

    async def download(source, target):
        original = logs_dir / "sessions"
        if original.is_dir():
            shutil.copytree(original, target, dirs_exist_ok=True)
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target / "counter-fixture.jsonl").write_text("{}\n")

    environment.download_dir.side_effect = download
    return environment


def collected(populate):
    context = AgentContext(model_usage={})
    populate(context)
    return context


@pytest.fixture(autouse=True)
def preserve_worker_process_umask():
    # serve() normally runs in its own process; these unit tests run it inline.
    original = os.umask(0)
    os.umask(original)
    try:
        yield
    finally:
        os.umask(original)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_type,model",
    [
        (Codex, "openai/model"),
        (ClaudeCode, "anthropic/model"),
        (OpenClaw, "openai/model"),
    ],
)
async def test_run_and_resume_use_same_resident_connection(
    tmp_path, monkeypatch, agent_type, model
):
    agent = agent_type(logs_dir=tmp_path, model_name=model)
    monkeypatch.setattr(PersistentACP, "start", AsyncMock())
    resident = await agent.start_interaction(AsyncMock(), mcp_servers=[])
    resident.run = AsyncMock()
    environment = AsyncMock()
    await agent.run("first input", environment, AgentContext())
    await agent.resume("second input", environment, AgentContext())
    assert [c.args[0] for c in resident.run.await_args_list] == [
        "first input",
        "second input",
    ]
    environment.exec.assert_not_called()


@pytest.mark.asyncio
async def test_public_start_fences_failed_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(
        PersistentACP, "start", AsyncMock(side_effect=RuntimeError("launch failed"))
    )
    close = AsyncMock()
    monkeypatch.setattr(PersistentACP, "close", close)
    agent = Codex(logs_dir=tmp_path, model_name="openai/model")
    with pytest.raises(RuntimeError, match="launch failed"):
        await agent.start_interaction(AsyncMock(), mcp_servers=[])
    close.assert_awaited_once_with(aborted=True)
    with pytest.raises(RuntimeError, match="only be started once"):
        await agent.start_interaction(AsyncMock(), mcp_servers=[])


def test_public_driver_environment_uses_agent_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_KEY", "host-value")
    agent = Codex(logs_dir=tmp_path, extra_env={"MODEL_KEY": "agent-value"})
    assert agent.get_environment_variable("MODEL_KEY") == "agent-value"
    assert agent.get_environment_variable("MISSING", "MODEL_KEY") == "agent-value"


@pytest.mark.asyncio
async def test_close_attempts_agent_teardown_when_worker_stop_fails():
    agent = SimpleNamespace(acp_teardown=AsyncMock())
    environment = SimpleNamespace(
        exec=AsyncMock(side_effect=RuntimeError("stop failed"))
    )
    session = PersistentACP(agent, environment)
    with pytest.raises(RuntimeError, match="stop failed"):
        await session.close(aborted=True)
    agent.acp_teardown.assert_awaited_once_with(environment)
    assert session.closed


@pytest.mark.asyncio
async def test_session_reports_current_turn_usage_from_native_cumulative_totals(
    tmp_path,
):
    snapshots = iter([(10, 2, 0.1), (25, 7, 0.3)])

    def populate(context):
        context.n_input_tokens, context.n_output_tokens, context.cost_usd = next(
            snapshots
        )

    agent = SimpleNamespace(
        logs_dir=tmp_path,
        interaction_session_logs_dir=PurePosixPath("/logs/agent/sessions"),
        collect_interaction_usage=lambda: collected(populate),
    )
    environment = artifact_environment(tmp_path)
    session = PersistentACP(agent, environment)
    session.session_id = "one-session"
    session.request = AsyncMock(
        side_effect=[
            {"id": "first", "sessionId": "one-session", "stopReason": "end_turn"},
            {"id": "second", "sessionId": "one-session", "stopReason": "end_turn"},
        ]
    )
    first, second = AgentContext(), AgentContext()
    await session.run("first input", first)
    await session.run("second input", second)
    assert first.n_input_tokens == 10 and second.n_input_tokens == 15
    assert first.n_output_tokens == 2 and second.n_output_tokens == 5
    assert first.cost_usd + second.cost_usd == pytest.approx(0.3)
    assert second.metadata["acp"]["sessionId"] == "one-session"


@pytest.mark.asyncio
async def test_failed_startup_keeps_original_error_if_cleanup_also_fails(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        PersistentACP, "start", AsyncMock(side_effect=RuntimeError("launch failed"))
    )
    monkeypatch.setattr(
        PersistentACP, "close", AsyncMock(side_effect=RuntimeError("stop failed"))
    )
    agent = Codex(logs_dir=tmp_path, model_name="openai/model")
    with pytest.raises(RuntimeError, match="launch failed") as caught:
        await agent.start_interaction(AsyncMock(), mcp_servers=[])
    assert "stop failed" in caught.value.__notes__[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"id": "wrong"},
        {"sessionId": "wrong"},
        {"ok": False, "stopReason": "max_tokens"},
    ],
)
async def test_rejects_unrelated_or_incomplete_receipt(change, tmp_path):
    environment = artifact_environment(tmp_path)
    session = PersistentACP(
        SimpleNamespace(
            logs_dir=tmp_path,
            interaction_session_logs_dir=PurePosixPath("/logs/agent/sessions"),
            collect_interaction_usage=lambda: AgentContext(model_usage={}),
        ),
        environment,
    )
    session.session_id = "session"

    async def upload(name, value):
        result = {**value, "sessionId": "session", "ok": True, **change}
        environment.exec.return_value = SimpleNamespace(
            return_code=0,
            stdout="HARBOR_ACP_RESULT=" + __import__("json").dumps(result),
        )

    session.upload = upload
    with pytest.raises(RuntimeError):
        await session.run("input", AgentContext())
    assert (
        sum(
            "/worker.py relay " in call.kwargs["command"]
            for call in environment.exec.await_args_list
        )
        == 1
    )


@pytest.mark.asyncio
async def test_worker_reuses_session_and_refuses_fresh_session_after_failure(
    tmp_path, monkeypatch
):
    import asyncio
    import json
    import sys
    from contextlib import asynccontextmanager
    from types import ModuleType
    from harbor.agents.installed.acp_session import serve

    conn = SimpleNamespace(
        initialize=AsyncMock(
            return_value=SimpleNamespace(auth_methods=[], agent_info={})
        ),
        new_session=AsyncMock(return_value=SimpleNamespace(session_id="one-session")),
        prompt=AsyncMock(
            side_effect=[
                SimpleNamespace(stop_reason="end_turn"),
                SimpleNamespace(stop_reason="max_tokens"),
            ]
        ),
    )
    process = SimpleNamespace(returncode=None, wait=AsyncMock(side_effect=lambda: None))

    async def wait_forever():
        await asyncio.Event().wait()

    process.wait = wait_forever

    @asynccontextmanager
    async def spawn(*args, **kwargs):
        yield conn, process

    acp = ModuleType("acp")
    acp.PROTOCOL_VERSION, acp.spawn_agent_process, acp.text_block = (
        1,
        spawn,
        lambda s: s,
    )
    schema = ModuleType("acp.schema")
    schema.ClientCapabilities = lambda: {}
    runner = ModuleType("acp_runner")

    class Client:
        def __init__(self, *args):
            pass

    runner.HarborAcpClient, runner._jsonable = Client, lambda value: value
    for key, module in [("acp", acp), ("acp.schema", schema), ("acp_runner", runner)]:
        monkeypatch.setitem(sys.modules, key, module)
    import tempfile
    from pathlib import Path

    temporary = tempfile.TemporaryDirectory(dir="/tmp", prefix="acp-")
    tmp_path = Path(temporary.name)
    (tmp_path / "config.json").write_text(
        json.dumps({"command": ["fake-agent"], "mcpServers": []})
    )
    task = asyncio.create_task(serve(tmp_path, tmp_path))

    async def request(action, key, text="input"):
        reader, writer = await asyncio.open_unix_connection(
            tmp_path / "connection.sock"
        )
        writer.write(
            (json.dumps({"action": action, "id": key, "text": text}) + "\n").encode()
        )
        await writer.drain()
        result = json.loads(await reader.readline())
        writer.close()
        await writer.wait_closed()
        return result

    try:
        async with asyncio.timeout(3):
            while not (tmp_path / "ready.json").exists():
                await asyncio.sleep(0.01)
        assert (await request("prompt", "first"))["ok"] is True
        assert not (tmp_path / "active.json").exists()
        assert (await request("prompt", "second"))["stopReason"] == "max_tokens"
        assert (await request("prompt", "third"))["ok"] is False
        assert conn.new_session.await_count == 1
        assert conn.prompt.await_count == 2
        assert (await request("shutdown", "close"))["ok"] is True
        await asyncio.wait_for(task, 3)
    finally:
        if not task.done():
            task.cancel()


def test_stop_includes_sanitized_mcp_children_without_signaling_other_execs(
    tmp_path, monkeypatch
):
    from pathlib import Path
    from harbor.agents.installed import acp_session

    for pid, parent, marked in [(100, 1, True), (101, 100, False), (200, 1, False)]:
        directory = tmp_path / str(pid)
        directory.mkdir()
        fields = [str(pid), "(worker)", "S", str(parent)] + ["0"] * 17 + ["123"]
        (directory / "stat").write_text(" ".join(fields))
        (directory / "environ").write_bytes(
            b"HARBOR_ACP_INTERACTION=1\0" if marked else b"PATH=/bin\0"
        )

    def proc_path(path):
        assert str(path).startswith("/proc")
        return tmp_path / str(path).removeprefix("/proc").lstrip("/")

    signaled = []

    def kill(pid, sig):
        signaled.append(pid)
        path = tmp_path / str(pid) / "stat"
        path.write_text(path.read_text().replace(" S ", " Z "))

    monkeypatch.setattr(acp_session, "Path", proc_path)
    monkeypatch.setattr(acp_session.os, "kill", kill)
    monkeypatch.setattr(acp_session.time, "sleep", lambda _: None)
    acp_session.stop_processes()
    assert set(signaled) == {100, 101}
    assert (Path(tmp_path) / "200/stat").read_text().split()[2] == "S"


@pytest.mark.parametrize(
    "installed,wrong_binary,install_expected",
    [("1.2.3", False, False), ("1.2.2", False, True), ("1.2.3", True, True)],
)
def test_exact_npm_cache_checks_version_and_resolved_binary(
    tmp_path, installed, wrong_binary, install_expected
):
    import json
    import os
    import shutil
    import subprocess
    from harbor.utils.scripts import ensure_npm_package_command

    if not shutil.which("node"):
        pytest.skip("Node is needed to verify the package entrypoint check")
    package = tmp_path / "modules/@test/agent"
    package.mkdir(parents=True)
    (package / "package.json").write_text(
        json.dumps({"version": installed, "bin": {"agent": "entry.js"}})
    )
    (package / "entry.js").write_text("#!/bin/sh\nexit 0\n")
    (package / "entry.js").chmod(0o755)
    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "agent").symlink_to(package / "entry.js")
    if wrong_binary:
        (binary / "agent").unlink()
        (binary / "agent").write_text("#!/bin/sh\nexit 0\n")
        (binary / "agent").chmod(0o755)
    marker = tmp_path / "installed"
    npm = binary / "npm"
    npm.write_text(
        f'#!/bin/sh\nif [ "$1" = root ]; then printf "%s" "{tmp_path}/modules"; else touch "{marker}"; fi\n'
    )
    npm.chmod(0o755)
    subprocess.run(
        ["bash", "-c", ensure_npm_package_command("@test/agent", "1.2.3", "agent")],
        env={**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"]},
        check=True,
    )
    assert marker.exists() is install_expected


@pytest.mark.asyncio
async def test_failed_correlated_receipt_keeps_usage_without_double_counting(tmp_path):
    from harbor.agents.installed.persistent_acp import ACPResultError

    snapshots = iter([10, 18])

    def populate(context):
        context.n_input_tokens = next(snapshots)

    session = PersistentACP(
        SimpleNamespace(
            logs_dir=tmp_path,
            interaction_session_logs_dir=PurePosixPath("/logs/agent/sessions"),
            collect_interaction_usage=lambda: collected(populate),
        ),
        artifact_environment(tmp_path),
    )
    session.request = AsyncMock(
        side_effect=[
            {"id": "first", "sessionId": "one-session", "stopReason": "end_turn"},
            ACPResultError(
                {
                    "id": "second",
                    "sessionId": "one-session",
                    "ok": False,
                    "stopReason": "max_tokens",
                }
            ),
        ]
    )
    first, failed = AgentContext(), AgentContext()
    await session.run("first", first)
    with pytest.raises(ACPResultError, match="max_tokens"):
        await session.run("second", failed)
    assert first.n_input_tokens == 10 and failed.n_input_tokens == 8
    assert failed.metadata["acp"]["id"] == "second"
