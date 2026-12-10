"""Repeated transcript capture must not own or traverse SDK debug/config links."""

import builtins
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.persistent_acp import PersistentACP
from harbor.models.agent.context import AgentContext
from tests.unit.agents.installed.test_acp_artifact_sync import (
    ArtifactEnvironment,
    native_transcript,
)
from tests.unit.agents.installed.test_claude_code_metrics import _assistant_event
from tests.unit.agents.installed.test_codex_trajectory import (
    _rollout_meta,
    _rollout_message,
    _rollout_tokens,
)


def resident(agent, env):
    session = PersistentACP(agent, env)
    session.session_id = "native"
    session.request = AsyncMock(
        return_value={"id": "input", "sessionId": "native", "stopReason": "end_turn"}
    )
    return session


@pytest.mark.parametrize("mounted", [False, True])
async def test_claude_repeated_capture_close_and_full_logs_preserve_debug_pointer(
    tmp_path, mounted
):
    agent = ClaudeCode(logs_dir=tmp_path / "host", model_name="anthropic/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, mounted)
    source, _ = native_transcript(ClaudeCode, env)
    native = env.remote(source)
    debug = native / "debug"
    debug.mkdir()
    (debug / "events.log").write_text("synthetic SDK debug output")
    pointer = debug / "latest"
    pointer.symlink_to("/logs/agent/sessions/debug/events.log")
    inode = native.stat().st_ino
    session = resident(agent, env)
    first = AgentContext()
    await session.run("first", first)
    copied_debug = (agent.logs_dir / "sessions/debug").exists()
    if not mounted:
        # The normal role-log capture can introduce the SDK pointer between turns.
        await env.download_dir("/logs/agent", agent.logs_dir)
    rows = [_assistant_event(1, 2), _assistant_event(2, 3)]
    (native / "projects/-app/native.jsonl").write_text(
        "\n".join(map(json.dumps, rows)) + "\n"
    )
    second = AgentContext()
    await session.run("second", second)
    await session.close()
    if not mounted:
        await env.download_dir("/logs/agent", agent.logs_dir)
        assert not copied_debug
    assert [first.n_input_tokens, second.n_input_tokens] == [1100, 1100]
    assert [first.n_output_tokens, second.n_output_tokens] == [2, 3]
    assert session.closed
    assert pointer.is_symlink() and pointer.readlink() == Path(
        "/logs/agent/sessions/debug/events.log"
    )
    assert (agent.logs_dir / "sessions/debug/latest").readlink() == pointer.readlink()
    assert native.stat().st_ino == inode


async def test_remote_regular_jsonl_replaced_by_link_drops_old_cache_and_recovers(
    tmp_path,
):
    agent = Codex(logs_dir=tmp_path / "host", model_name="openai/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, False)
    source, _ = native_transcript(Codex, env)
    path = env.remote(source) / "2026/12/10/rollout.jsonl"
    relative = path.relative_to(env.remote(source))
    session = resident(agent, env)
    first = AgentContext()
    await session.run("first", first)
    outside = tmp_path / "external.jsonl"
    outside.write_text("not a native transcript")
    path.unlink()
    path.symlink_to(outside)
    missing = AgentContext()
    await session.run("linked", missing)
    assert missing.n_input_tokens is None and missing.model_usage == {}
    assert missing.metadata["usage_unavailable"] == "native_session_logs_missing"
    assert not (agent.logs_dir / "sessions" / relative).exists()
    assert outside.read_text() == "not a native transcript"
    path.unlink()
    path.write_text(
        "\n".join(
            map(
                json.dumps,
                [
                    _rollout_meta("native"),
                    _rollout_message("restored"),
                    _rollout_tokens(30, 6),
                ],
            )
        )
        + "\n"
    )
    recovered = AgentContext()
    await session.run("restored", recovered)
    assert first.n_input_tokens == 10 and recovered.n_input_tokens == 20


@pytest.mark.parametrize("mounted", [False, True])
async def test_source_transcript_and_directory_links_never_read_external_files(
    tmp_path, monkeypatch, mounted
):
    agent = ClaudeCode(logs_dir=tmp_path / "host", model_name="anthropic/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, mounted)
    source, _ = native_transcript(ClaudeCode, env)
    native = env.remote(source)
    outside = tmp_path / "private"
    outside.mkdir()
    secret = outside / "private.jsonl"
    secret.write_text("synthetic private sentinel")
    (native / "projects/-app/linked.jsonl").symlink_to(secret)
    (native / "redirected").symlink_to(outside, target_is_directory=True)
    original_open = Path.open
    original_builtin_open = builtins.open
    external_reads = []

    def check_target(path):
        if not isinstance(path, int) and Path(path).resolve() == secret.resolve():
            external_reads.append(path)
            raise AssertionError("read an external transcript target")

    def guarded_open(path, *args, **kwargs):
        check_target(path)
        return original_open(path, *args, **kwargs)

    def guarded_builtin_open(path, *args, **kwargs):
        check_target(path)
        return original_builtin_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guarded_open)
        patch.setattr(builtins, "open", guarded_builtin_open)
        session = resident(agent, env)
        result = AgentContext()
        await session.run("observe", result)
    assert external_reads == []
    if mounted:
        assert result.n_input_tokens is None and result.model_usage == {}
        assert (native / "projects/-app/linked.jsonl").is_symlink()
    else:
        assert result.n_input_tokens == 1100
        assert not (agent.logs_dir / "sessions/projects/-app/linked.jsonl").exists()
        assert not (agent.logs_dir / "sessions/redirected").exists()
    assert secret.read_text() == "synthetic private sentinel"


async def test_destination_parent_link_is_rejected_before_external_write_or_conversion(
    tmp_path,
):
    agent = ClaudeCode(logs_dir=tmp_path / "host", model_name="anthropic/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, False)
    native_transcript(ClaudeCode, env)
    outside = tmp_path / "private"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("unchanged")
    (agent.logs_dir / "sessions").mkdir(parents=True)
    (agent.logs_dir / "sessions/projects").symlink_to(outside, target_is_directory=True)
    context = AgentContext()
    with pytest.raises(ValueError, match="symlinks"):
        await resident(agent, env).run("unsafe cache", context)
    assert context.n_input_tokens is None
    assert sentinel.read_text() == "unchanged"
    assert sorted(path.name for path in outside.iterdir()) == ["sentinel"]


async def test_mounted_converter_root_link_with_decoy_is_unknown_without_external_read(
    tmp_path, monkeypatch
):
    agent = ClaudeCode(logs_dir=tmp_path / "host", model_name="anthropic/model")
    env = ArtifactEnvironment(tmp_path / "sandbox", agent.logs_dir, True)
    source, _ = native_transcript(ClaudeCode, env)
    native = env.remote(source)
    projects = native / "projects"
    outside = tmp_path / "external-projects"
    projects.rename(outside)
    projects.symlink_to(outside, target_is_directory=True)
    (native / "decoy.jsonl").write_text("{}\n")
    inode = native.stat().st_ino
    original_open = builtins.open
    external_reads = []

    def guarded_open(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path).resolve().is_relative_to(outside):
            external_reads.append(path)
            raise AssertionError("converter traversed a linked project root")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", guarded_open)
        context = AgentContext()
        await resident(agent, env).run("observe", context)
    assert external_reads == []
    assert context.n_input_tokens is None and context.model_usage == {}
    assert context.metadata["usage_unavailable"] == "native_session_logs_missing"
    assert projects.is_symlink() and projects.readlink() == outside
    assert native.stat().st_ino == inode and env.downloads == []
    assert (outside / "-app/native.jsonl").is_file()
