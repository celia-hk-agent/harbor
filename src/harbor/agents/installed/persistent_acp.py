"""Resident ACP sessions for built-in agents with an ACPAgentMixin.

The interaction driver owns admission; this helper only owns transport/lifecycle.
"""

import json
import shlex
import shutil
import tempfile
import uuid
from pathlib import Path

from harbor.models.agent.context import AgentContext
from harbor.utils.cumulative_usage import CumulativeUsageTracker
from harbor.utils.private_exec import private_exec
from harbor.utils.path_safety import validate_directory_copy, validate_output_path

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
        self._usage = CumulativeUsageTracker()
        self._session_metadata = {}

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
        self._session_metadata = {
            key: ready[key] for key in ("sessionId", "workerPid") if key in ready
        }
        self._write_session_metadata()
        return ready

    def _write_session_metadata(self):
        if self.session_id is None:
            return
        self.agent.logs_dir.mkdir(parents=True, exist_ok=True)
        metadata = {**self._session_metadata, "sessionId": self.session_id}
        with tempfile.NamedTemporaryFile(
            mode="w", dir=self.agent.logs_dir, delete=False
        ) as output:
            json.dump(metadata, output)
        Path(output.name).replace(self.agent.logs_dir / "acp-session.json")

    async def _sync_session_artifacts(self, *, source=None):
        source = source or self.agent.interaction_session_logs_dir
        target = self.agent.logs_dir / "sessions"
        self._write_session_metadata()
        validate_output_path(target, self.agent.logs_dir)
        if self.environment.is_path_mounted(source, target):
            await self.environment.prepare_logs_for_host()
            # Converters may glob directly beneath an SDK-specific root, so
            # rglob's refusal to recurse directory links is not sufficient.
            for path in target.rglob("*"):
                if path.is_symlink() and (path.is_dir() or path.suffix == ".jsonl"):
                    return False
            return any(path.is_file() for path in target.rglob("*.jsonl"))
        available = await self.environment.exec(
            command=f"test -d {shlex.quote(source.as_posix())}", timeout_sec=10
        )
        if available.return_code == 1 and not (available.stderr or available.stdout):
            return False
        if available.return_code != 0:
            raise RuntimeError("Could not inspect native ACP transcript directory")
        with tempfile.TemporaryDirectory(prefix="harbor-acp-transcripts-") as directory:
            downloaded = Path(directory) / "download"
            downloaded.mkdir()
            await self.environment.download_dir(source.as_posix(), downloaded)
            snapshot = Path(directory) / "sessions"
            snapshot.mkdir()
            # SDK state/debug links are not owned by the transcript cache.
            # Keep the same regular-JSONL input contract as live SSH streaming.
            for path in downloaded.rglob("*.jsonl"):
                if path.is_symlink() or not path.is_file():
                    continue
                validate_output_path(path, downloaded)
                destination = snapshot / path.relative_to(downloaded)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
            transcripts = {
                path.relative_to(snapshot)
                for path in snapshot.rglob("*.jsonl")
                if path.is_file()
            }
            validate_directory_copy(snapshot, target)
            for path in target.rglob("*.jsonl"):
                if not path.is_dir() and path.relative_to(target) not in transcripts:
                    path.unlink()
            shutil.copytree(snapshot, target, symlinks=True, dirs_exist_ok=True)
            return bool(transcripts)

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
        available = await self._sync_session_artifacts()
        cumulative = (
            self.agent.collect_interaction_usage()
            if available
            else AgentContext(
                model_usage={},
                metadata={"usage_unavailable": "native_session_logs_missing"},
            )
        )

        usage = self._usage.advance(cumulative, session_id=self.session_id)
        for field in (
            "n_input_tokens",
            "n_cache_tokens",
            "n_output_tokens",
            "cost_usd",
            "model_usage",
        ):
            setattr(context, field, getattr(usage, field))
        context.metadata = {**(context.metadata or {}), **(usage.metadata or {})}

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
                available = await self._sync_session_artifacts(
                    source=self.agent.environment_logs_dir / "sessions"
                )
                trajectory = (
                    self.agent.convert_trajectory(self.agent.logs_dir)
                    if available
                    else None
                )
                if trajectory is not None:
                    (self.agent.logs_dir / "trajectory.json").write_text(
                        json.dumps(
                            trajectory.to_json_dict(), ensure_ascii=False, indent=2
                        )
                    )
