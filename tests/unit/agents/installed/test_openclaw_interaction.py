"""Native Gateway completion must corroborate ACP, including error cases."""

import json
from pathlib import Path
import shutil
import subprocess
from unittest.mock import AsyncMock

import pytest

from harbor.agents.installed.acp_session import native_completion
from harbor.agents.installed.openclaw import OpenClaw
from harbor.agents.installed.openclaw_interaction import configuration
from harbor.models.agent.context import AgentContext


def test_gateway_config_is_private_and_keeps_native_runtime(tmp_path):
    agent = OpenClaw(logs_dir=tmp_path, model_name="openai/test")
    cfg = configuration(agent)
    assert cfg["gateway"]["bind"] == "loopback"
    assert cfg["gateway"]["auth"]["token"] == "${HARBOR_OPENCLAW_TOKEN}"
    assert cfg["agents"]["defaults"]["model"] == {
        "primary": "openai/test",
        "fallbacks": [],
    }
    hooks = cfg["plugins"]["entries"]["harbor-observer"]["hooks"]
    assert hooks["allowConversationAccess"] is True
    assert hooks["allowPromptInjection"] is False


@pytest.mark.asyncio
async def test_resume_without_resident_session_refuses_to_restart_cli(tmp_path):
    agent = OpenClaw(logs_dir=tmp_path, model_name="openai/test")
    env = AsyncMock()
    with pytest.raises(RuntimeError, match="resident ACP"):
        await agent.resume("second input", env, AgentContext())
    env.exec.assert_not_called()


@pytest.mark.asyncio
async def test_native_completion_is_correlated_and_preserves_failure(tmp_path):
    path = tmp_path / "receipt.json"
    request = {"id": "request", "text": "input"}
    path.write_text(json.dumps({**request, "sessionId": "session", "ok": False}))
    assert (await native_completion(path, request, "session"))["ok"] is False
    for wrong in [{"id": "stale"}, {"text": "other"}, {"sessionId": "other"}]:
        path.write_text(
            json.dumps({**request, "sessionId": "session", "ok": True, **wrong})
        )
        with pytest.raises(RuntimeError, match="missing or unrelated"):
            await native_completion(path, request, "session", timeout=0)


@pytest.mark.skipif(
    not shutil.which("node"), reason="Node is needed to exercise the native plugin"
)
def test_observer_ignores_stale_runs_and_emits_real_native_failures(tmp_path):
    source = (
        Path(__file__).parents[4] / "src/harbor/agents/installed/openclaw_observer.mjs"
    )
    script = """
import { createObserver } from SOURCE;
import fs from 'node:fs';
import assert from 'node:assert/strict';
const root = ROOT;
const hooks = {};
createObserver(root, root).register({on: (name, handler) => hooks[name] = handler});
fs.writeFileSync(root + '/active.json', JSON.stringify({id:'r1',text:'hello',sessionId:'s'}));
hooks.llm_input({runId:'run1',systemPrompt:'actual prompt'}, {sessionKey:'agent:main:acp-bridge:s'});
fs.writeFileSync(root + '/active.json', JSON.stringify({id:'r2',text:'next',sessionId:'s'}));
hooks.agent_end({runId:'run1',success:true,messages:[{role:'assistant',stopReason:'stop'}]}, {});
assert.equal(JSON.parse(fs.readFileSync(root + '/native-completion.json')).id, 'r1');
hooks.llm_input({runId:'run2'}, {sessionKey:'agent:main:acp-bridge:s'});
hooks.agent_end({runId:'run2',success:false,error:'provider failed',messages:[]}, {});
let receipt = JSON.parse(fs.readFileSync(root + '/native-completion.json'));
assert.equal(receipt.id, 'r2'); assert.equal(receipt.ok, false);
hooks.agent_end({runId:'unrelated',success:true,messages:[]}, {});
assert.equal(JSON.parse(fs.readFileSync(root + '/native-completion.json')).id, 'r2');
""".replace("SOURCE", json.dumps(source.as_uri())).replace(
        "ROOT", json.dumps(str(tmp_path))
    )
    subprocess.run(["node", "--input-type=module", "-e", script], check=True)
