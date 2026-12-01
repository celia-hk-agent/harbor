"""Native Hermes tools: function calling -> MobileGym HTTP API (no MCP)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


def _load_module(name: str, path: Path):
    # Load from an explicit project path: Hermes also has a top-level scripts
    # package, so importing scripts.dev globally could select the wrong project.
    spec = importlib.util.spec_from_file_location(f"{__name__}.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MobileGym module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def register(ctx):
    root = Path(ctx.get_config("project_root", "")).expanduser().resolve()
    if not (root / "scripts/dev/agent_client.py").is_file():
        raise ValueError("Set plugins.entries.mobilegym-api.settings.project_root to the MobileGym checkout")
    client_module = _load_module("client", root / "scripts/dev/agent_client.py")
    tool_module = _load_module("phone_tools", root / "scripts/dev/mobilegym_tools.py")
    direct_replies = ctx.get_config("direct_replies", False)
    if not isinstance(direct_replies, bool):
        raise ValueError("mobilegym-api direct_replies must be a boolean")

    def handler_for(name):
        def handle(arguments, **_):
            try:
                # Read profile-scoped settings at call time, never process-global env.
                session = ctx.get_config("session", "")
                if not isinstance(session, str) or not session:
                    raise ValueError("Configure an explicit MobileGym phone session")
                client = client_module.MobileGymClient(ctx.get_config("url", "http://127.0.0.1:3000"), session)
                result = tool_module.call_phone_tool(client, name, arguments, direct_replies=direct_replies)
                return json.dumps({"ok": True, "data": result}, ensure_ascii=False)
            except Exception as error:
                return json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
        return handle

    for tool in tool_module.available_tools(direct_replies).values():
        ctx.register_tool(
            name=tool.name, toolset="mobilegym",
            schema={"name": tool.name, "description": tool.description, "parameters": tool.schema},
            handler=handler_for(tool.name), description="MobileGym phone HTTP API", emoji="📱",
        )
