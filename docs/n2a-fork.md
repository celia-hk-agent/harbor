# Harbor fork for dynamic scenario tasks

This fork starts at official Harbor commit `f527f8e447038fd242d08ecfa8aaa8029100da97`.
That commit remains an ancestor. The repository keeps the official root layout,
Apache-2.0 license, package metadata, and dependency lock. An upgrade to a later
official main is a separate change.

Harbor contains no N2A imports or package dependency. A task opts into a trusted,
host-installed driver through `[interaction]`. Ordinary tasks do not import that
driver. N2A policy, business state, plugins, task exporting, and deployment belong
in the N2A repositories.

## Trial and driver contracts

`Trial.create` selects these workloads:

| Task configuration | Trial | Input policy |
| --- | --- | --- |
| No `steps` or `interaction` | `SingleStepTrial` | One instruction |
| Static `[[steps]]` | `MultiStepTrial` | Declared step sequence |
| `[interaction]` | `ScenarioTrial` | Driver admits dynamic turns |

Static steps and interaction are mutually exclusive. Scenario trials require a
resumable agent. Simulated user bridges and preloaded trajectories are rejected
for this workload. Regrade continues through the existing regrade path.

`SingleEnvironmentTrial` contains the existing single-environment evidence,
verification, and cleanup lifecycle. `SingleStepTrial` and `ScenarioTrial` use that
lifecycle independently. `MultiStepTrial` is unchanged.

```toml
[interaction]
driver = "example_package.driver:Driver"

[interaction.options]
endpoint = "http://service:8080"
```

The driver extends `harbor.trial.interaction.InteractionDriver`. Its constructor
receives `agent`, `environment`, `logs_dir`, and `options`. `configure()` runs
before the agent installation phase. `async run(execute_turn)` owns input
admission and driver resources. `execute_turn(instruction, timeout_sec)` returns
an `AgentContext`. Harbor runs the first turn normally and resumes later turns.
Harbor applies per-turn and total execution deadlines and sums token/cost fields.
A driver's `finally` block must fence and close outstanding work on error or
cancellation. Missing driver modules produce an installation error only when
that driver is selected.

## Public agent session interfaces

Drivers resolve configuration with `BaseAgent.get_environment_variable(key,
*alternatives)`. Agent `extra_env` overrides the host environment. Returned
credentials must not be logged.

Hermes exposes `start_interaction(environment)`,
`interaction_request(environment, action, **values)`, and
`close_interaction(environment, aborted=False)`. Persistent mode must be enabled
before setup. Supported native actions are `prompt`, `checkpoint`, `restore`, and
`shutdown`. Checkpoints belong to the same native session and must match its
history prefix. A failed or unknown native result never silently creates a new
conversation or replays a prompt.

Codex, Claude Code, and OpenClaw expose
`start_interaction(environment, *, mcp_servers, env=None)` through
`ACPAgentMixin`. It returns a bound `PersistentACP` session. Agent `run` and
`resume` use that session. Native cumulative usage is converted to per-turn
increments, including correlated failed-turn receipts. Drivers read `session_id` and `closed`, and close the
session in `finally` with `await session.close(aborted=...)`. Failed startup
attempts cleanup and preserves the original exception. A driver does not assign
private agent fields.

These interfaces do not promise that every engine supports native rewind.
Hermes exposes checkpoint/restore. ACP here retains a conversation and rejects
unrelated or failed receipts. OpenClaw additionally requires native completion
evidence because an ACP end-turn receipt alone can conceal a native failure.

## Changes from the official baseline

Every changed source file is listed below. Agent additions came from the
previously verified N2A Harbor fork and remain opt-in unless noted.

| File under `src/harbor/` | Purpose | Verification |
| --- | --- | --- |
| `agents/base.py` | Public driver environment lookup with existing precedence | `test_persistent_acp.py` |
| `agents/protocols/acp.py` | Public resident-session binding and failed-start cleanup | `test_persistent_acp.py` |
| `agents/installed/hermes.py` | Native provider configuration, preinstalled/finite/persistent modes, correlated receipts, current-turn usage deltas | `test_hermes_cli.py`, `test_hermes_mcp.py`, `test_interaction.py`, `test_hermes_session.py` |
| `agents/installed/hermes_session.py` | Container-side single native connection, safe checkpoints, no replay after failure | `test_hermes_session.py`, `test_hermes_checkpoint.py` |
| `agents/installed/persistent_acp.py` | Resident ACP transport, response correlation, fencing, session export | `test_persistent_acp.py` |
| `agents/installed/acp_session.py` | Container-side ACP connection and serial input admission | `test_persistent_acp.py` |
| `agents/installed/codex.py` | Exact ACP installer reuse and opt-in resident run/resume | `test_persistent_acp.py`, ordinary Terminal-Bench run |
| `agents/installed/claude_code.py` | Exact ACP installer reuse and opt-in resident run/resume | `test_persistent_acp.py` |
| `agents/installed/openclaw.py` | Native resident ACP entrypoints, cached install probe, Node 24 runtime, provider-local model IDs | `test_openclaw.py`, `test_openclaw_interaction.py`, `test_persistent_acp.py` |
| `agents/installed/openclaw_acp.py` | Gateway and ACP bridge lifecycle | `test_openclaw_interaction.py` |
| `agents/installed/openclaw_interaction.py` | Private Gateway configuration and native observer installation | `test_openclaw_interaction.py` |
| `agents/installed/openclaw_observer.mjs` | Correlated native completion evidence and session transcript | `test_openclaw_interaction.py` |
| `models/task/config.py` | Optional interaction configuration and static-step exclusion | `test_interaction.py` |
| `trial/interaction.py` | Public driver interface and lazy loader | `trial/test_scenario.py` |
| `trial/scenario.py` | Dedicated dynamic workload, turn accounting, deadlines | `test_interaction.py`, `trial/test_scenario.py` |
| `trial/single_environment.py` | Existing single-environment artifact/verifier lifecycle shared by two workloads | `test_single_step_trial.py` |
| `trial/single_step.py` | Retain one-instruction behavior using shared lifecycle | `test_single_step_trial.py`, existing unit suite, Terminal-Bench Oracle/Agent |
| `trial/trial.py` | Select Scenario, MultiStep, or SingleStep at creation | `trial/test_scenario.py` |
| `utils/private_exec.py` | Transfer secrets in a private file rather than exec argv; preserve execution outcomes during cleanup | `utils/test_private_exec.py`, `test_interaction.py` |
| `utils/scripts.py` | Reuse npm package only when exact version and entrypoint match | `test_persistent_acp.py` |

Test additions are `agents/installed/test_hermes_checkpoint.py`,
`test_hermes_session.py`, `test_openclaw_interaction.py`, `test_persistent_acp.py`,
`test_interaction.py`, `trial/test_scenario.py`, and `utils/test_private_exec.py`.
`test_openclaw.py` follows the Node 24 runtime. `test_single_step_trial.py` patches
the moved verifier helper at its new owner; its assertions remain unchanged.

The old fork's template-adapter README path edits were not imported. They fixed
an intermediate nested checkout layout that no longer exists here.

## Validation environment

Validation date: 2026-12-10. Docker Desktop runs Linux aarch64 containers.
The official `.python-version` selects 3.13. This machine's default 3.13 is an
Intel Conda interpreter. The official dev dependency `tensorlake` has no Intel
macOS wheel. The validation commands therefore select the installed arm64 Python
3.12 explicitly without changing repository metadata:

```bash
export UV_PYTHON=/Users/jlyang/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12
uv sync --frozen --dev
uv run pytest tests/unit/
uv run ruff check --fix .
uv run ruff format .
uv run ty check
```

Working logs and isolated job outputs live in ignored `.audit/`. They contain
local execution evidence, not portable release artifacts.

The full-project type check reports ten unresolved optional SDK imports. A
snapshot of the unchanged official baseline reports the exact same ten:
`harbor_atif2otel.export`, `harbor_atif2otel.uploaders.mlflow_protobuf`,
`mosaic_sandbox`, `mosaic_sandbox.archive`, `mosaic_sandbox.credentials`,
`sky.server`, `smol.async_machine`, `smol.errors`, `smol.machine`, and `smol.types`.
The changed source paths pass `ty check` without diagnostics.

The full unit run reported **9693 passed, 28 failed, and 32 skipped**. All 28
failed node IDs were then run against an archived, unchanged official baseline
with the same Python environment. All 28 failed there too. The failures cover
ambient provider/effort environment variables, Docker configuration path
assumptions, an Aider snapshot case, and the absent Mosaic SDK. The exact list
and reproduction log are `.audit/baseline-failed-nodeids.txt` and
`.audit/baseline-failed-tests.log`. This fork does not change those unrelated
baseline behaviors.

After the final session-accounting changes, the focused acceptance suite passed
**226 tests**. It includes all `tests/unit/trial/`, the existing SingleStep
lifecycle tests, interaction tests, Hermes CLI/MCP/native tests, OpenClaw tests,
ACP resident tests, and private-exec tests. The native rewind tests used the
actual Hermes SDK helper from separately fetched commit
`ca069e12239a2c8d13887ac9f983557d00bdcfd2`, selected with
`HARBOR_TEST_HERMES_SOURCE`. No N2A package was installed for those tests.

`ruff check --fix .` passed. `ruff format .` left all 1503 Python files unchanged
at the final check. The final standalone wheel was reinstalled after the code
commits and imported all three Trial classes with every N2A import probe absent.

A separate `.audit/standalone-venv` was created with arm64 Python 3.12 and
`uv pip install --python .audit/standalone-venv/bin/python .`. No N2A package or
extra is installed. Import probes confirm the absence of `n2a_orchestrator`,
`n2a_service`, `n2a_protocol`, `n2a_harbor_adapter`, and `integrations`.

## Official Terminal-Bench acceptance

The task is `openssl-selfsigned-cert` from the official registry entry
`terminal-bench@2.0`. The registry pins
`https://github.com/laude-institute/terminal-bench-2.git` at
`69671fbaac6d67a7ef0dfec016cc38a64ef7a77c`, path
`openssl-selfsigned-cert`. The task uses the registry-provided image
`alexgshaw/openssl-selfsigned-cert:20251031`. Its instruction, solution, and
verifier were not replaced or edited.

The Oracle command in the N2A-free environment was:

```bash
.audit/standalone-venv/bin/harbor run \
  -d terminal-bench@2.0 --registry-path registry.json \
  -i openssl-selfsigned-cert -a oracle --n-concurrent 1 \
  --jobs-dir .audit/tb-jobs --job-name n2a-v2-tb-oracle-20261210
```

It completed one genuine task with reward `1.0` and zero exceptions. The job
record is `.audit/tb-jobs/n2a-v2-tb-oracle-20261210/result.json`.

The first real-agent job selected built-in Codex. It failed in the unmodified
agent setup command `apt-get update && apt-get install -y curl nodejs npm
ripgrep` with `AgentSetupTimeoutError` after its 360-second setup deadline.
No model call happened in that attempt. Its record remains at
`.audit/tb-jobs/n2a-v2-tb-codex-20261210/result.json`.

A second job used built-in `terminus-2` with the configured real
`openai/gpt-5.6-sol` model. It completed the same official task with reward
`1.0` and zero exceptions. The native trajectory records actual model calls and
terminal commands, with 8126 input tokens and 1309 output tokens. Its result,
trajectory, and original verifier output remain under
`.audit/tb-jobs/n2a-v2-tb-terminus-20261210/`.

The Terminus job used Harbor's ordinary `--extra-docker-compose` support for an
APT-only local environment adjustment. This overlay changed Debian package
sources to HTTPS, forced IPv4, and bounded package-network timeouts. It did not
change the official task instruction, solution, verifier, or prebuilt image.
These settings were applied together; this run does not isolate which setting
avoided the earlier setup stall.

```yaml
services:
  main:
    command:
      - sh
      - -c
      - |
        sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
        printf 'Acquire::ForceIPv4 "true";\nAcquire::http::Timeout "20";\nAcquire::https::Timeout "20";\n' > /etc/apt/apt.conf.d/99harbor-acceptance
        sleep infinity
```

With the private model environment loaded, the real-agent command was:

```bash
.audit/standalone-venv/bin/harbor run \
  -d terminal-bench@2.0 --registry-path registry.json \
  -i openssl-selfsigned-cert -a terminus-2 -m openai/gpt-5.6-sol \
  --ak reasoning_effort=low --ak record_terminal_session=false \
  --ak use_responses_api=true --ak api_base="$OPENAI_BASE_URL" \
  --extra-docker-compose .audit/tb-apt-https.yaml --n-concurrent 1 \
  --jobs-dir .audit/tb-jobs --job-name n2a-v2-tb-terminus-20261210
```

A local Python launcher read only the necessary credentials and model settings
from the previous workspace's private `.env` into the subprocess environment.
Credentials were not printed or put in shell arguments. The jobs used separate
containers and output directories. Existing Studio services were not restarted.

This is compatibility acceptance of one task, not an agent quality or
performance benchmark.
