"""Container resident ACP connection. Stdlib-only relay; no replay on failure."""

import asyncio
import fcntl
import json
import importlib
from typing import Any, cast, override
import os
from pathlib import Path
import signal
import socket
import sys
import time

PREFIX = "HARBOR_ACP_RESULT="
LIMIT = 8 * 1024 * 1024


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def fence(directory, active=None):
    # Tool relays may hold a shared lock; wait for in-flight calls before closing.
    with (directory / "tools.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if active is None:
            (directory / "active.json").unlink(missing_ok=True)
        else:
            write_json(directory / "active.json", active)


async def native_completion(path, request, session_id, timeout=8):
    """Some ACP adapters return end_turn on errors; require correlated native proof."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            result = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            result = {}
        if (
            result.get("id") == request["id"]
            and result.get("sessionId") == session_id
            and result.get("text") == request["text"]
        ):
            return result
        if time.monotonic() >= deadline:
            raise RuntimeError("Native agent completion evidence missing or unrelated")
        await asyncio.sleep(0.05)


async def serve(directory, logs=None):
    acp = cast(Any, importlib.import_module("acp"))
    schema = importlib.import_module("acp.schema")
    runner = importlib.import_module("acp_runner")
    HarborAcpClient, _jsonable = runner.HarborAcpClient, runner._jsonable

    os.umask(0o077)
    config = json.loads((directory / "config.json").read_text())
    logs = logs or Path("/logs/agent")

    class Client(HarborAcpClient):
        def __init__(self):
            super().__init__(logs, "allow")
            self.updates = []
            self.session_id = None

        @override
        async def session_update(self, session_id, update, **kwargs):
            if self.session_id and session_id != self.session_id:
                raise RuntimeError("Unexpected ACP session update")
            self.updates.append(_jsonable(update))
            await super().session_update(session_id, update, **kwargs)

    client = Client()
    command = config["command"]
    async with acp.spawn_agent_process(
        client,
        command[0],
        *command[1:],
        env=dict(os.environ),
        cwd="/app",
        transport_kwargs={"stderr": None},
    ) as (connection, process):
        initialized = await connection.initialize(
            protocol_version=acp.PROTOCOL_VERSION,
            client_capabilities=schema.ClientCapabilities(),
        )
        methods = {m.id for m in initialized.auth_methods or []}
        if "api-key" in methods:
            await connection.authenticate(method_id="api-key")
        session = await connection.new_session(
            cwd="/app", mcp_servers=config["mcpServers"]
        )
        client.session_id = session.session_id

        def record(kind, **values):
            with (logs / "acp-interaction.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "type": kind,
                            "time": time.time(),
                            "workerPid": os.getpid(),
                            "sessionId": session.session_id,
                            **values,
                        }
                    )
                    + "\n"
                )

        record("ready")
        write_json(
            logs / "acp-session.json",
            {"sessionId": session.session_id, "workerPid": os.getpid()},
        )
        stop = asyncio.Event()
        busy, broken = False, False

        async def handle(reader, writer):
            nonlocal busy, broken
            request = {}
            owns_turn = False
            result = {"ok": False, "sessionId": session.session_id}
            try:
                request = json.loads(await asyncio.wait_for(reader.readline(), 10))
                result["id"] = request["id"]
                if request["action"] == "shutdown":
                    if busy:
                        raise RuntimeError("Cannot close an active ACP turn")
                    result["ok"] = True
                    stop.set()
                elif request["action"] == "prompt":
                    if busy or broken or process.returncode is not None:
                        raise RuntimeError(
                            "ACP session busy or disconnected; refusing replay"
                        )
                    busy = owns_turn = True
                    client.updates = []
                    record("submitted", id=request["id"])
                    fence(directory, {**request, "sessionId": session.session_id})
                    response = await connection.prompt(
                        session_id=session.session_id,
                        prompt=[acp.text_block(request["text"])],
                    )
                    reason = response.stop_reason
                    result.update(
                        ok=reason == "end_turn",
                        stopReason=reason,
                        text=request["text"],
                        updates=client.updates,
                    )
                    if config.get("completionFile"):
                        native = await native_completion(
                            config["completionFile"], request, session.session_id
                        )
                        result["nativeCompletion"] = native
                        result["ok"] = result["ok"] and native.get("ok") is True
                        if not result["ok"]:
                            result["error"] = (
                                native.get("error")
                                or "Native agent did not complete normally"
                            )
                    broken = not result["ok"]
                else:
                    raise ValueError("Unknown action")
            except Exception as exc:
                if owns_turn:
                    broken = True
                result["ok"] = False
                result["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if owns_turn:
                    await asyncio.to_thread(fence, directory)
                    write_json(logs / "acp-result.json", result)
                    record(
                        "completed",
                        id=request["id"],
                        ok=result["ok"],
                        stopReason=result.get("stopReason"),
                    )
                    busy = False
            writer.write((json.dumps(result, ensure_ascii=False) + "\n").encode())
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_unix_server(
            handle, path=directory / "connection.sock", limit=LIMIT
        )
        async with server:
            write_json(
                directory / "ready.json",
                {
                    "sessionId": session.session_id,
                    "workerPid": os.getpid(),
                    "agent": _jsonable(initialized.agent_info),
                },
            )
            # A dead child while idle must not look ready for another input.
            closed = asyncio.create_task(process.wait())
            stopping = asyncio.create_task(stop.wait())
            try:
                await asyncio.wait(
                    [closed, stopping], return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                closed.cancel()
                stopping.cancel()


def stop_processes():
    snapshot = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in {1, os.getpid()}:
            continue
        try:
            fields = (entry / "stat").read_text().split()
            marked = b"HARBOR_ACP_INTERACTION=1" in (
                entry / "environ"
            ).read_bytes().split(b"\0")
            snapshot[int(entry.name)] = (fields[21], int(fields[3]), marked)
        except (OSError, IndexError):
            pass
    processes = {pid: row[0] for pid, row in snapshot.items() if row[2]}
    # Native MCP launchers may sanitize their environment. Include descendants
    # even when the trial marker was removed, without touching unrelated execs.
    while True:
        children = {
            pid: row[0]
            for pid, row in snapshot.items()
            if row[1] in processes and pid not in processes
        }
        if not children:
            break
        processes.update(children)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, start in processes.items():
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().split()
                if fields[21] == start and fields[2] != "Z":
                    os.kill(pid, sig)
            except (OSError, IndexError):
                pass
        time.sleep(0.3)
    for pid, start in processes.items():
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().split()
        except OSError:
            continue
        if fields[21] == start and fields[2] != "Z":
            raise RuntimeError("ACP child still active; refusing to finalize")


def main():
    action, directory = sys.argv[1], Path(sys.argv[2])
    if action == "serve":
        try:
            asyncio.run(serve(directory))
        except BaseException as exc:
            write_json(
                directory / "error.json", {"error": f"{type(exc).__name__}: {exc}"}
            )
            raise
    elif action == "ready":
        deadline = time.monotonic() + (float(sys.argv[3]) if len(sys.argv) > 3 else 110)
        while not (directory / "ready.json").exists():
            if (directory / "error.json").exists():
                raise RuntimeError((directory / "error.json").read_text())
            if time.monotonic() >= deadline:
                raise TimeoutError("ACP initialization timed out")
            time.sleep(0.1)
        print(PREFIX + (directory / "ready.json").read_text(), flush=True)
    elif action == "relay":
        request_path = Path(sys.argv[3])
        request = request_path.read_bytes()
        request_path.unlink()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.connect(str(directory / "connection.sock"))
            peer.sendall(request + b"\n")
            with peer.makefile("rb") as stream:
                response = stream.readline(LIMIT)
            if not response.endswith(b"\n"):
                raise RuntimeError("ACP disconnected; input will not be retried")
            print(PREFIX + response.decode().strip(), flush=True)
    elif action == "stop":
        stop_processes()
        fence(directory)
    else:
        raise ValueError("Unknown worker action")


if __name__ == "__main__":
    main()
