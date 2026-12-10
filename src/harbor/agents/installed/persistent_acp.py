"""Resident ACP sessions for built-in agents with an ACPAgentMixin.

The interaction driver owns admission; this helper only owns transport/lifecycle.
"""

import json
import tempfile
import uuid
from pathlib import Path

from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.utils.private_exec import private_exec

DIRECTORY = "/tmp/harbor-acp"


class ACPResultError(RuntimeError):
    def __init__(self, result):
        super().__init__(
            "ACP turn failed: " + str(result.get("error") or result.get("stopReason"))
        )
        self.result = result


class PersistentACP:
    def __init__(self, agent, environment):
        self.agent, self.environment = agent, environment
        self.session_id = None
        self.closed = False
        self._usage_totals = AgentContext()

    async def upload(self, name, value):
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary) / name
            local.touch(mode=0o600)
            local.write_text(json.dumps(value))
            await self.environment.upload_file(local, f"{DIRECTORY}/{name}")

    @staticmethod
    def response(result):
        if result.return_code:
            raise RuntimeError(
                "ACP transport failed: "
                + (result.stderr or result.stdout or "")[-2000:]
            )
        for line in reversed((result.stdout or "").splitlines()):
            if line.startswith("HARBOR_ACP_RESULT="):
                return json.loads(line.split("=", 1)[1])
        raise RuntimeError("ACP transport returned no result")

    async def start(self, *, mcp_servers, env=None):
        if self.session_id:
            raise RuntimeError("ACP interaction already started")
        await self.agent.acp_install(self.environment)
        result = await self.environment.exec(
            command=f"mkdir -p {DIRECTORY} /logs/agent && chmod 700 {DIRECTORY}"
        )
        if result.return_code:
            raise RuntimeError("Could not prepare ACP directory")
        for source, target in [
            ("acp_session.py", "worker.py"),
            ("acp_runner.py", "acp_runner.py"),
        ]:
            await self.environment.upload_file(
                Path(__file__).with_name(source), f"{DIRECTORY}/{target}"
            )
        await self.upload(
            "config.json",
            {
                "command": self.agent.acp_command(),
                "mcpServers": mcp_servers,
                "completionFile": getattr(self.agent, "acp_completion_file", None),
            },
        )
        environment = {
            **self.agent.acp_env(),
            **(env or {}),
            "HARBOR_ACP_INTERACTION": "1",
        }
        launched = await private_exec(
            self.environment,
            f"nohup python {DIRECTORY}/worker.py serve {DIRECTORY} > /logs/agent/acp-worker.txt 2>&1 < /dev/null &",
            environment,
            timeout_sec=15,
        )
        if launched.return_code:
            raise RuntimeError("Could not launch ACP worker")
        startup_timeout = getattr(self.agent, "acp_startup_timeout", 120)
        ready = self.response(
            await self.environment.exec(
                command=f"python {DIRECTORY}/worker.py ready {DIRECTORY} {startup_timeout - 10}",
                timeout_sec=startup_timeout,
            )
        )
        self.session_id = ready["sessionId"]
        return ready

    async def request(self, action, **values):
        if not self.session_id or self.closed:
            raise RuntimeError(
                "ACP session unavailable; refusing to start a new conversation"
            )
        request_id = uuid.uuid4().hex
        await self.upload(
            request_id + ".json", {"id": request_id, "action": action, **values}
        )
        result = self.response(
            await self.environment.exec(
                command=f"python {DIRECTORY}/worker.py relay {DIRECTORY} {DIRECTORY}/{request_id}.json",
                timeout_sec=15 if action == "shutdown" else None,
            )
        )
        if result.get("id") != request_id or result.get("sessionId") != self.session_id:
            raise RuntimeError("ACP response belongs to a different input/session")
        if not result.get("ok"):
            raise ACPResultError(result)
        return result

    async def run(self, instruction, context):
        failure = None
        try:
            result = await self.request("prompt", text=instruction)
        except ACPResultError as exc:
            failure, result = exc, exc.result
        try:
            await self._populate_usage(context)
        except Exception as exc:
            if failure is not None:
                failure.add_note(f"Usage collection also failed: {exc}")
                raise failure from exc
            raise
        context.metadata = {
            **(context.metadata or {}),
            "acp": {key: result.get(key) for key in ("id", "sessionId", "stopReason")},
        }
        if failure is not None:
            raise failure

    async def _populate_usage(self, context):
        await self.environment.download_dir(
            "/logs/agent/sessions", self.agent.logs_dir / "sessions"
        )
        cumulative = self.agent.collect_interaction_usage()

        def delta(value, previous):
            if value is None:
                return None
            return (
                value - previous
                if previous is not None and value >= previous
                else value
            )

        for field in (
            "n_input_tokens",
            "n_cache_tokens",
            "n_output_tokens",
            "cost_usd",
        ):
            previous = getattr(self._usage_totals, field)
            value = getattr(cumulative, field)
            if (
                field == "cost_usd"
                and not self._usage_totals.is_empty()
                and (
                    previous is None
                    or (cumulative.metadata or {}).get("cost_source")
                    != (self._usage_totals.metadata or {}).get("cost_source")
                )
            ):
                value = None
            setattr(
                context,
                field,
                delta(value, previous),
            )
        if cumulative.model_usage is not None:
            context.model_usage = {}
            for name, usage in cumulative.model_usage.items():
                previous = (self._usage_totals.model_usage or {}).get(
                    name, ModelUsage(cost_usd=0.0)
                )
                context.model_usage[name] = ModelUsage.model_validate(
                    {
                        key: (
                            None
                            if key == "cost_usd" and previous.cost_usd is None
                            else delta(value, getattr(previous, key))
                        )
                        for key, value in usage.model_dump().items()
                    }
                )
        if context.cost_usd is None:
            costs = [usage.cost_usd for usage in (context.model_usage or {}).values()]
            context.cost_usd = (
                sum(costs)
                if costs and all(value is not None for value in costs)
                else None
            )
        context.metadata = {**(context.metadata or {}), **(cumulative.metadata or {})}
        self._usage_totals = cumulative

    async def close(self, aborted=False):
        if self.closed:
            return
        try:
            if self.session_id and not aborted:
                await self.request("shutdown")
        finally:
            self.closed = True
            try:
                await self.environment.exec(
                    command=f"python {DIRECTORY}/worker.py stop {DIRECTORY}",
                    timeout_sec=15,
                )
            finally:
                await self.agent.acp_teardown(self.environment)
            if self.session_id:
                await self.environment.download_dir(
                    "/logs/agent/sessions", self.agent.logs_dir / "sessions"
                )
                trajectory = self.agent.convert_trajectory(self.agent.logs_dir)
                if trajectory is not None:
                    (self.agent.logs_dir / "trajectory.json").write_text(
                        json.dumps(
                            trajectory.to_json_dict(), ensure_ascii=False, indent=2
                        )
                    )
