"""Private Gateway configuration for OpenClaw's resident ACP transport."""

import json
import secrets
import tempfile
from pathlib import Path

DIRECTORY = "/tmp/harbor-openclaw"
STATE = DIRECTORY + "/state"
PLUGIN = DIRECTORY + "/observer"


def configuration(agent):
    config = agent._build_full_openclaw_config()
    defaults = config.setdefault("agents", {}).setdefault("defaults", {})
    defaults.update(
        workspace="/app",
        model={"primary": agent.model_name, "fallbacks": []},
        skipBootstrap=True,
    )
    if agent.options.thinking:
        defaults["thinkingDefault"] = agent.options.thinking
    config["gateway"] = {
        "mode": "local",
        "port": 18789,
        "bind": "loopback",
        "auth": {"mode": "token", "token": "${HARBOR_OPENCLAW_TOKEN}"},
        "controlUi": {"enabled": False},
    }
    plugin = config.setdefault("plugins", {})
    paths = plugin.setdefault("load", {}).setdefault("paths", [])
    paths.append(PLUGIN)
    if (
        isinstance(plugin.get("allow"), list)
        and "harbor-observer" not in plugin["allow"]
    ):
        plugin["allow"].append("harbor-observer")
    plugin.setdefault("entries", {})["harbor-observer"] = {
        "enabled": True,
        "hooks": {"allowConversationAccess": True, "allowPromptInjection": False},
    }
    return config


async def install(agent, environment):
    if not agent.model_name or "/" not in agent.model_name:
        raise ValueError("OpenClaw requires provider/model")
    agent._validate_provider(agent.model_name.split("/", 1)[0])
    agent._openclaw_gateway_token = secrets.token_urlsafe(32)
    result = await environment.exec(
        command=f"mkdir -p {PLUGIN} {STATE} /logs/agent/sessions && chmod 700 {DIRECTORY} {STATE}"
    )
    if result.return_code:
        raise RuntimeError("Could not prepare OpenClaw private state")
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        files = {
            "openclaw.json": json.dumps(configuration(agent)),
            "gateway-token": agent._openclaw_gateway_token,
            "observer/package.json": json.dumps(
                {
                    "name": "harbor-observer",
                    "version": "1.0.0",
                    "type": "module",
                    "openclaw": {"extensions": ["./index.mjs"]},
                }
            ),
            "observer/openclaw.plugin.json": json.dumps(
                {
                    "id": "harbor-observer",
                    "name": "Harbor Observer",
                    "activation": {"onStartup": True},
                    "configSchema": {"type": "object", "additionalProperties": False},
                }
            ),
        }
        for name, content in files.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600)
            path.write_text(content)
            await environment.upload_file(path, f"{DIRECTORY}/{name}")
    for name, target in [
        ("openclaw_acp.py", "bridge.py"),
        ("openclaw_observer.mjs", "observer/index.mjs"),
    ]:
        await environment.upload_file(
            Path(__file__).with_name(name), f"{DIRECTORY}/{target}"
        )
    # Docker uploads retain the host UID. Native plugin trust checks require the
    # files to belong to the container's runtime user, even inside a private dir.
    result = await environment.exec(
        command=f'chown -R "$(id -u):$(id -g)" {DIRECTORY} && chmod -R go-rwx {DIRECTORY}'
    )
    if result.return_code:
        raise RuntimeError("Could not set OpenClaw runtime file ownership")


def runtime_env(agent):
    provider = agent.model_name.split("/", 1)[0]
    values = {
        key: agent._get_env(key)
        for key in agent._provider_env_keys(provider)
        if agent._get_env(key)
    }
    return {
        **values,
        "OPENCLAW_STATE_DIR": STATE,
        "OPENCLAW_CONFIG_PATH": DIRECTORY + "/openclaw.json",
        "HARBOR_OPENCLAW_TOKEN": agent._openclaw_gateway_token,
        "DO_NOT_TRACK": "1",
    }
