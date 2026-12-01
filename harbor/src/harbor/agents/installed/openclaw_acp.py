"""Own a trial-local Gateway and its official ACP stdio connection."""

import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request


def main():
    directory = Path("/tmp/harbor-openclaw")
    log = Path("/logs/agent/openclaw-gateway.txt").open("a")
    gateway = subprocess.Popen(["openclaw", "gateway", "run"], stdout=log, stderr=log)
    client = None
    try:
        deadline = time.monotonic() + 210
        while True:
            if gateway.poll() is not None:
                raise RuntimeError(
                    "OpenClaw Gateway exited; inspect openclaw-gateway.txt"
                )
            try:
                with urllib.request.urlopen(
                    "http://127.0.0.1:18789/startupz", timeout=2
                ) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("OpenClaw Gateway did not become healthy")
            time.sleep(0.2)
        if not Path("/tmp/harbor-acp/observer-ready.json").is_file():
            raise RuntimeError(
                "OpenClaw lifecycle observer did not load; inspect openclaw-gateway.txt"
            )
        client = subprocess.Popen(
            [
                "openclaw",
                "acp",
                "--url",
                "ws://127.0.0.1:18789",
                "--token-file",
                str(directory / "gateway-token"),
                "--no-prefix-cwd",
            ]
        )
        while client.poll() is None:
            if gateway.poll() is not None:
                raise RuntimeError(
                    "OpenClaw Gateway disconnected; refusing a new session"
                )
            time.sleep(0.1)
        return client.returncode
    finally:
        for process in (client, gateway):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        log.close()


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
