"""Transfer subprocess settings without expanding secrets into Docker argv."""

import json
import logging
import shlex
import tempfile
from pathlib import Path
from uuid import uuid4

from harbor.environments.base import BaseEnvironment, ExecResult

_RUN = """import json, os, pathlib, subprocess, sys
p = pathlib.Path(sys.argv[1])
try:
    cfg = json.loads(p.read_text())
finally:
    p.unlink(missing_ok=True)
env = dict(os.environ, **cfg['env'])
child = subprocess.Popen(['bash', '-o', 'pipefail', '-c', cfg['command']], env=env, start_new_session=True)
pidfile = pathlib.Path(cfg['pidfile']) if cfg.get('pidfile') else None
if pidfile:
    pidfile.write_text(json.dumps({'pid': child.pid, 'start': pathlib.Path('/proc/%s/stat' % child.pid).read_text().split()[21]}))
try:
    code = child.wait()
finally:
    if pidfile:
        pidfile.unlink(missing_ok=True)
sys.exit(code if code >= 0 else 128 - code)
"""


async def private_exec(
    environment: BaseEnvironment,
    command: str,
    env: dict[str, str],
    *,
    timeout_sec: int | None = None,
    pidfile: str | None = None,
) -> ExecResult:
    remote = f"/tmp/harbor-private-{uuid4().hex}.json"
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / "settings.json"
        local.touch(mode=0o600)
        local.write_text(
            json.dumps({"command": command, "env": env, "pidfile": pidfile})
        )
        await environment.upload_file(local, remote)

    async def cleanup_after_failure():
        try:
            await environment.exec(
                command=f"rm -f {shlex.quote(remote)}", timeout_sec=10
            )
        except Exception:
            logging.getLogger(__name__).warning(
                "Private settings cleanup could not be confirmed; retain the original execution outcome"
            )

    try:
        result = await environment.exec(
            command=f"python -c {shlex.quote(_RUN)} {shlex.quote(remote)}",
            timeout_sec=timeout_sec,
        )
    except BaseException:
        await cleanup_after_failure()
        raise
    # _RUN deletes settings before spawning the command. A successful return
    # proves that deletion was reached; a redundant Docker exec adds latency
    # and can turn committed work into an unrelated cleanup timeout.
    if result.return_code:
        await cleanup_after_failure()
    return result
