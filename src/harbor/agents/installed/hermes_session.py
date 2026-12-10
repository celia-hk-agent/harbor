"""Container-side native Hermes connection and a small stdlib-only local relay.

Uploaded by the built-in adapter; it deliberately imports no Harbor or task code.
Only the serving process imports Hermes. Per-turn relays never initialize an agent.
"""

import asyncio
import importlib
import ipaddress
import json
import os
import socket
import sys
import time
import uuid
from contextlib import AsyncExitStack, suppress
from pathlib import Path

PREFIX = "HARBOR_HERMES_RESULT="
LIMIT = 8 * 1024 * 1024
# Cold native imports/session construction can exceed Hermes's 30 s RPC default
# on small local VMs. One bounded budget covers connection and session creation.
INITIALIZATION_TIMEOUT_SEC = 240
READY_TIMEOUT_SEC = INITIALIZATION_TIMEOUT_SEC + 60
RESULT_FIELDS = (
    "session_id",
    "completed",
    "failed",
    "partial",
    "interrupted",
    "turn_exit_reason",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "estimated_cost_usd",
    "api_calls",
    "model",
    "provider",
)


def configure_local_transport(client):
    """Match Hermes server policy for a same-container loopback connection.

    Native cold-start work can block the gateway loop longer than WebSocket's
    20-second pong deadline. A local process exit still closes the socket; the
    Harbor turn deadline remains authoritative. Remote peers retain keepalive.
    """
    websocket = getattr(client, "websocket", None)
    if websocket is None:
        return
    peer = getattr(websocket, "remote_address", None)
    if not isinstance(peer, tuple) or not peer:
        return
    try:
        local = ipaddress.ip_address(peer[0]).is_loopback
    except ValueError:
        return
    if local:
        websocket.ping_timeout = None


class NativeSession:
    def __init__(self, client, snapshot):
        self.client = client
        self.session_id = snapshot["stored_session_id"]
        self.generation = snapshot["execution_generation"]
        self.broken = False

    async def checkpoint(self):
        snapshot = await self.client.rpc("session.resume", session_id=self.session_id)
        self.generation = snapshot.get("execution_generation", self.generation)
        return {
            "engine": "hermes",
            "session_id": self.session_id,
            "message_ids": [
                row["row_id"]
                for row in snapshot.get("messages", [])
                if type(row.get("row_id")) is int
            ],
        }

    async def restore(self, checkpoint):
        if (
            checkpoint.get("engine") != "hermes"
            or checkpoint.get("session_id") != self.session_id
        ):
            raise ValueError("Checkpoint belongs to a different native session")
        snapshot = await self.client.rpc("session.resume", session_id=self.session_id)
        rows = [
            row
            for row in snapshot.get("messages", [])
            if type(row.get("row_id")) is int
        ]
        kept = checkpoint["message_ids"]
        if [r["row_id"] for r in rows[: len(kept)]] != kept:
            raise RuntimeError(
                "Native history changed or was compacted; cannot restore this checkpoint safely"
            )
        extra = rows[len(kept) :]
        if extra:
            if extra[0].get("role") != "user":
                raise RuntimeError("Checkpoint is not a complete native turn boundary")
            if not hasattr(self, "_restore_mutations"):
                self._restore_mutations = importlib.import_module(
                    "hermes_cli.gateway_mutations"
                ).PreparedMutations()
            payload = {"target_message_id": extra[0]["row_id"]}
            await self._restore_mutations.apply(
                self.client, self.session_id, "rewind", payload
            )
            self._restore_mutations.acknowledge(self.session_id, "rewind", payload)
        restored = await self.checkpoint()
        if restored != checkpoint:
            raise RuntimeError("Native rewind did not reproduce the checkpoint")
        self.broken = False
        return restored

    async def prompt(self, request):
        if self.broken:
            raise RuntimeError(
                "Native connection failed; refusing to replay or start a new session"
            )
        try:
            receipt = await self.client.rpc(
                "prompt.submit",
                session_id=self.session_id,
                input_id=request["id"],
                text=request["text"],
                finite=True,
                unattended=True,
            )
            admission = receipt["admission_id"]
            # Events may already be queued before the submit receipt arrives.
            while True:
                frame = await self.client.events.get()
                if isinstance(frame, Exception):
                    raise frame
                params = frame.get("params", {})
                if params.get("session_id") != self.session_id:
                    continue
                self.generation = params.get("execution_generation", self.generation)
                kind, payload = params.get("type"), params.get("payload", {})
                if kind in {
                    "session.replay_gap",
                    "approval.request",
                    "clarify.request",
                }:
                    raise RuntimeError(f"Native session blocked: {kind}")
                if kind == "session.info" and any(
                    row.get("status") == "unknown" for row in payload.get("pending", [])
                ):
                    raise RuntimeError(
                        "Native execution outcome unknown; refusing to replay"
                    )
                if (
                    params.get("admission_id") or payload.get("admission_id")
                ) != admission:
                    continue
                if kind != "message.complete":
                    continue
                settled = await self.client.rpc(
                    "prompt.receipt",
                    session_id=self.session_id,
                    admission_id=admission,
                    include_result=True,
                )
                result = settled.get("result") or {}
                if settled.get("status") != "terminal" or not result:
                    raise RuntimeError("Native completion has no committed result")
                success = (
                    payload.get("outcome") == "completed"
                    and result.get("completed") is True
                    and not any(
                        result.get(key) for key in ("failed", "partial", "interrupted")
                    )
                )
                self.broken = not success
                return {
                    "ok": success,
                    "id": request["id"],
                    "admission_id": admission,
                    "control_session_id": self.session_id,
                    "outcome": payload.get("outcome"),
                    "usage": {
                        key: result[key] for key in RESULT_FIELDS if key in result
                    },
                }
        except BaseException:
            self.broken = True
            # No automatic re-submit, even if admission acknowledgement was lost.
            with suppress(Exception):
                await self.client.rpc(
                    "session.interrupt",
                    session_id=self.session_id,
                    execution_generation=self.generation,
                    _timeout=5,
                )
            raise


async def initialize_session(stack, gateway, policy):
    deadline = time.monotonic() + INITIALIZATION_TIMEOUT_SEC
    async with asyncio.timeout(INITIALIZATION_TIMEOUT_SEC):
        while True:
            attempt = AsyncExitStack()
            try:
                client = await attempt.enter_async_context(gateway.connect_gateway())
                configure_local_transport(client)
                frame = await asyncio.wait_for(client.events.get(), 20)
                if isinstance(frame, Exception):
                    raise frame
                if frame.get("params", {}).get("type") != "gateway.ready":
                    raise RuntimeError("Expected native gateway ready frame")
            except BaseException as exc:
                await attempt.aclose()
                if not isinstance(exc, Exception) or time.monotonic() >= deadline:
                    raise
                # Only the connection may be retried, before creating any session.
                await asyncio.sleep(0.5)
            else:
                stack.push_async_callback(attempt.aclose)
                break
        description = await client.rpc(
            "runtime.describe", _timeout=max(0.001, deadline - time.monotonic())
        )
        contract = description.get("session_create", {})
        missing = set(policy) - set(contract.get("parameters", []))
        if missing or "oneshot" not in contract.get("sources", []):
            raise RuntimeError(
                f"Hermes lacks the required native session protocol: {sorted(missing)}"
            )
        # Never replay creation if its acknowledgement is lost or times out.
        snapshot = await client.rpc(
            "session.create",
            request_id=uuid.uuid4().hex,
            source="oneshot",
            _timeout=max(0.001, deadline - time.monotonic()),
            **policy,
        )
        return NativeSession(client, snapshot)


async def serve(directory):
    os.umask(0o077)
    gateway = importlib.import_module("hermes_cli.gateway_client")
    policy = json.loads((directory / "policy.json").read_text())
    connection_id = uuid.uuid4().hex
    log = Path("/logs/agent/hermes-interaction.jsonl")

    def record(item):
        with log.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "worker_pid": os.getpid(),
                        "connection_id": connection_id,
                        **item,
                    }
                )
                + "\n"
            )

    async with AsyncExitStack() as stack:
        session = await initialize_session(stack, gateway, policy)
        stop = asyncio.Event()
        busy = False

        async def handle(reader, writer):
            nonlocal busy
            request = {}
            owns_turn = False
            try:
                request = json.loads(await asyncio.wait_for(reader.readline(), 10))
                if request["action"] == "shutdown":
                    if busy:
                        raise RuntimeError("Cannot close an active native turn")
                    stop.set()
                    response = {"ok": True, "id": request["id"]}
                elif request["action"] == "prompt":
                    if busy:
                        raise RuntimeError("A native turn is already running")
                    busy = owns_turn = True
                    record(
                        {
                            "type": "submitted",
                            "id": request["id"],
                            "session_id": session.session_id,
                        }
                    )
                    response = await session.prompt(request)
                    record({"type": "completed", **response})
                elif request["action"] in {"checkpoint", "restore"}:
                    if busy:
                        raise RuntimeError("Wait for the native turn to finish")
                    busy = owns_turn = True
                    checkpoint = (
                        await session.checkpoint()
                        if request["action"] == "checkpoint"
                        else await session.restore(request["checkpoint"])
                    )
                    response = {
                        "ok": True,
                        "id": request["id"],
                        "checkpoint": checkpoint,
                    }
                else:
                    raise ValueError("Unknown interaction action")
            except Exception as exc:
                response = {
                    "ok": False,
                    "id": request.get("id"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                record({"type": "error", **response})
            finally:
                if owns_turn:
                    busy = False
            try:
                writer.write(json.dumps(response).encode() + b"\n")
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_unix_server(
            handle, path=directory / "connection.sock", limit=LIMIT
        )
        async with server:
            ready = {
                "ok": True,
                "session_id": session.session_id,
                "connection_id": connection_id,
                "worker_pid": os.getpid(),
            }
            record({"type": "ready", **ready})
            temporary = directory / "ready.tmp"
            temporary.write_text(json.dumps(ready))
            temporary.replace(directory / "ready.json")
            await stop.wait()
        record({"type": "closed", "session_id": session.session_id})


def relay(directory, request_path):
    request = request_path.read_bytes()
    request_path.unlink()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.connect(str(directory / "connection.sock"))
        peer.sendall(request + b"\n")
        with peer.makefile("rb") as stream:
            response = stream.readline(LIMIT)
        if not response.endswith(b"\n"):
            raise RuntimeError(
                "Persistent Hermes worker disconnected; input will not be retried"
            )
        print(PREFIX + response.decode().strip(), flush=True)


def main():
    action, directory = sys.argv[1], Path(sys.argv[2])
    if action == "serve":
        try:
            asyncio.run(serve(directory))
        except BaseException as exc:
            (directory / "error.json").write_text(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            )
            raise
    elif action == "ready":
        deadline = time.monotonic() + READY_TIMEOUT_SEC
        while not (directory / "ready.json").exists():
            if (directory / "error.json").exists():
                raise RuntimeError((directory / "error.json").read_text())
            if time.monotonic() >= deadline:
                raise TimeoutError("Persistent Hermes initialization timed out")
            time.sleep(0.1)
        print(PREFIX + (directory / "ready.json").read_text(), flush=True)
    elif action == "relay":
        relay(directory, Path(sys.argv[3]))
    else:
        raise ValueError("Unknown worker action")


if __name__ == "__main__":
    main()
