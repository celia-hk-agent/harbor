"""Real native transcript layouts must be available before resident conversion."""

import json
import shlex
import shutil
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.openclaw import OpenClaw
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import TaskOS
from tests.unit.agents.installed.test_claude_code_metrics import _assistant_event
from tests.unit.agents.installed.test_codex_trajectory import (
    _rollout_message,
    _rollout_meta,
    _rollout_tokens,
)


class ArtifactEnvironment:
    def __init__(self, sandbox, host, mounted):
        self.sandbox, self.host = sandbox, host
        self.os = TaskOS.LINUX
        self.capabilities = SimpleNamespace(mounted=True)
        self._host_mounts = (
            [{"type": "bind", "source": str(host), "target": "/logs/agent"}]
            if mounted
            else []
        )
        self.downloads, self.prepared = [], 0

    def remote(self, source):
        path = PurePosixPath(source)
        if self._host_mounts and path.is_relative_to("/logs/agent"):
            return self.host.joinpath(*path.relative_to("/logs/agent").parts)
        return self.sandbox.joinpath(*path.parts[1:])

    def is_path_mounted(self, source, target):
        return BaseEnvironment.is_path_mounted(self, source, target)

    async def prepare_logs_for_host(self):
        self.prepared += 1

    async def upload_file(self, source, destination):
        target = self.remote(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    async def exec(self, *, command, **kwargs):
        parts = shlex.split(command)
        if parts[:2] == ["test", "-d"]:
            return ExecResult(return_code=0 if self.remote(parts[2]).is_dir() else 1)
        if "/worker.py ready " in command:
            return ExecResult(
                return_code=0,
                stdout="HARBOR_ACP_RESULT="
                + json.dumps({"sessionId": "native", "workerPid": 987}),
            )
        return ExecResult(return_code=0)

    async def download_dir(self, source, target):
        self.downloads.append(source)
        # A wrong source raises just as Docker engine cp does; never invent a dir.
        original = self.remote(source)
        for path in original.rglob("*"):
            destination = Path(target) / path.relative_to(original)
            if path.is_symlink() and destination.is_symlink():
                destination.unlink()
        shutil.copytree(original, target, symlinks=True, dirs_exist_ok=True)


def native_transcript(agent_type, root):
    if agent_type is Codex:
        source = "/installed-agent/codex-acp-home/sessions"
        path = root.remote(source) / "2026/12/10/rollout.jsonl"
        rows = [
            _rollout_meta("native"),
            _rollout_message("done"),
            _rollout_tokens(10, 2, cached=3),
        ]
        expected = 10
    elif agent_type is ClaudeCode:
        source = "/logs/agent/sessions"
        path = root.remote(source) / "projects/-app/native.jsonl"
        rows = [_assistant_event(1, 2)]
        expected = 1100
    else:
        source = "/logs/agent/sessions"
        path = root.remote(source) / "openclaw.session.jsonl"
        rows = [
            {
                "type": "message",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "input"}],
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "done"}],
                    "usage": {"input": 10, "output": 2, "cacheRead": 3},
                },
            },
        ]
        expected = 13
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    return source, expected


@pytest.mark.parametrize(
    "agent_type,model",
    [
        (Codex, "openai/model"),
        (ClaudeCode, "anthropic/model"),
        (OpenClaw, "openai/model"),
    ],
)
@pytest.mark.parametrize("mounted", [False, True])
async def test_turn_syncs_live_native_layout_and_ready_metadata_before_real_conversion(
    tmp_path, monkeypatch, agent_type, model, mounted
):
    host = tmp_path / "host"
    agent = agent_type(logs_dir=host, model_name=model)
    env = ArtifactEnvironment(tmp_path / "sandbox", host, mounted)
    source, expected = native_transcript(agent_type, env)
    assert not (host / "acp-session.json").exists()
    monkeypatch.setattr(agent, "acp_install", AsyncMock())
    monkeypatch.setattr(agent, "acp_command", lambda: ["fake-native"])
    monkeypatch.setattr(agent, "acp_env", lambda: {})
    monkeypatch.setattr(
        "harbor.agents.installed.persistent_acp.private_exec",
        AsyncMock(return_value=ExecResult(return_code=0)),
    )
    session = await agent.start_interaction(env, mcp_servers=[])
    assert json.loads((host / "acp-session.json").read_text()) == {
        "sessionId": "native",
        "workerPid": 987,
    }
    session.request = AsyncMock(
        return_value={"id": "turn", "sessionId": "native", "stopReason": "end_turn"}
    )
    context = AgentContext()
    await session.run("first input", context)
    assert context.n_input_tokens == expected
    assert context.n_output_tokens == 2
    assert (
        sum(value.n_input_tokens for value in context.model_usage.values()) == expected
    )
    assert (host / "trajectory.json").is_file()
    if agent_type is Codex or not mounted:
        assert env.downloads == [source]
    else:
        assert env.downloads == []
        assert env.prepared == 1
    if agent_type is Codex:
        assert agent.remote_session_logs_dir == PurePosixPath(source)


async def test_absent_optional_transcript_is_unknown_and_preserves_committed_receipt(
    tmp_path,
):
    from harbor.agents.installed.persistent_acp import PersistentACP

    agent = Codex(logs_dir=tmp_path / "host", model_name="openai/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, False)
    session = PersistentACP(agent, env)
    session.session_id = "native"
    session.request = AsyncMock(
        return_value={
            "id": "committed",
            "sessionId": "native",
            "stopReason": "end_turn",
        }
    )
    context = AgentContext()
    await session.run("completed input", context)
    assert context.n_input_tokens is None and context.cost_usd is None
    assert context.model_usage == {}
    assert context.metadata["usage_unavailable"] == "native_session_logs_missing"
    assert context.metadata["acp"]["id"] == "committed"
    assert env.downloads == []


async def test_missing_source_does_not_convert_stale_host_usage_or_reset_baseline(
    tmp_path, monkeypatch
):
    from harbor.agents.installed.persistent_acp import PersistentACP

    agent = Codex(logs_dir=tmp_path / "host", model_name="openai/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, False)
    source, expected = native_transcript(Codex, env)
    session = PersistentACP(agent, env)
    session.session_id = "native"
    session.request = AsyncMock(
        return_value={"id": "input", "sessionId": "native", "stopReason": "end_turn"}
    )
    first = AgentContext()
    await session.run("first", first)
    shutil.rmtree(env.remote(source))
    assert (agent.logs_dir / "sessions/2026/12/10/rollout.jsonl").exists()
    missing = AgentContext()
    await session.run("missing", missing)
    assert missing.n_input_tokens is None
    assert missing.metadata["usage_unavailable"] == "native_session_logs_missing"
    native_transcript(Codex, env)
    path = env.remote(source) / "2026/12/10/rollout.jsonl"
    path.write_text(
        "\n".join(
            map(
                json.dumps,
                [
                    _rollout_meta("native"),
                    _rollout_message("second"),
                    _rollout_tokens(30, 6, cached=3),
                ],
            )
        )
        + "\n"
    )
    recovered = AgentContext()
    await session.run("recovered", recovered)
    assert first.n_input_tokens == expected == 10
    assert recovered.n_input_tokens == 20
    assert "n_input_tokens" in recovered.metadata["usage_spans_gap"]


async def test_transcript_probe_transport_error_is_not_misreported_as_missing(tmp_path):
    from harbor.agents.installed.persistent_acp import PersistentACP

    agent = Codex(logs_dir=tmp_path / "host", model_name="openai/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, False)
    env.exec = AsyncMock(
        return_value=ExecResult(
            return_code=1, stderr="Cannot connect to the Docker daemon"
        )
    )
    session = PersistentACP(agent, env)
    session.session_id = "native"
    session.request = AsyncMock(
        return_value={"id": "input", "sessionId": "native", "stopReason": "end_turn"}
    )
    with pytest.raises(RuntimeError, match="Could not inspect native ACP transcript"):
        await session.run("input", AgentContext())
    assert env.downloads == []


@pytest.mark.parametrize("mounted", [False, True])
async def test_empty_native_directory_cannot_reuse_cached_transcript(tmp_path, mounted):
    from harbor.agents.installed.persistent_acp import PersistentACP

    agent_type = OpenClaw if mounted else Codex
    agent = agent_type(logs_dir=tmp_path / "host", model_name="openai/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, mounted)
    source, expected = native_transcript(agent_type, env)
    source_dir = env.remote(source)
    inode = source_dir.stat().st_ino
    session = PersistentACP(agent, env)
    session.session_id = "native"
    session.request = AsyncMock(
        return_value={"id": "turn", "sessionId": "native", "stopReason": "end_turn"}
    )
    first = AgentContext()
    await session.run("first", first)
    for path in source_dir.rglob("*.jsonl"):
        path.unlink()
    missing = AgentContext()
    await session.run("empty", missing)
    assert missing.n_input_tokens is None
    assert missing.model_usage == {}
    assert missing.metadata["usage_unavailable"] == "native_session_logs_missing"
    assert source_dir.stat().st_ino == inode
    assert not list((agent.logs_dir / "sessions").rglob("*.jsonl"))
    native_transcript(agent_type, env)
    if agent_type is Codex:
        rows = [
            _rollout_meta("native"),
            _rollout_message("restored"),
            _rollout_tokens(30, 6, cached=3),
        ]
        path = source_dir / "2026/12/10/rollout.jsonl"
    else:
        path = source_dir / "openclaw.session.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["message"]["usage"] = {"input": 27, "cacheRead": 3, "output": 6}
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    recovered = AgentContext()
    await session.run("restored", recovered)
    assert first.n_input_tokens == expected
    assert recovered.n_input_tokens == 30 - expected
    assert "n_input_tokens" in recovered.metadata["usage_spans_gap"]
    if mounted:
        assert env.downloads == []


async def test_nonmounted_cache_removes_deleted_jsonl_when_other_transcripts_remain(
    tmp_path,
):
    from harbor.agents.installed.persistent_acp import PersistentACP

    agent = OpenClaw(logs_dir=tmp_path / "host", model_name="openai/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, False)
    source, _ = native_transcript(OpenClaw, env)
    obsolete = env.remote(source) / "obsolete.jsonl"
    obsolete.write_text("{}\n")
    session = PersistentACP(agent, env)
    session.session_id = "native"
    session.request = AsyncMock(
        return_value={"id": "turn", "sessionId": "native", "stopReason": "end_turn"}
    )
    await session.run("first", AgentContext())
    assert (agent.logs_dir / "sessions/obsolete.jsonl").exists()
    obsolete.unlink()
    current = AgentContext()
    await session.run("second", current)
    assert not (agent.logs_dir / "sessions/obsolete.jsonl").exists()
    assert (agent.logs_dir / "sessions/openclaw.session.jsonl").exists()
    assert current.n_input_tokens == 0  # current native file is unchanged, not stale
