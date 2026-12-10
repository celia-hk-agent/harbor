# Harbor fork for dynamic scenario tasks

This fork initially retained official commit
`f527f8e447038fd242d08ecfa8aaa8029100da97`. The independent 0.28 upgrade merges
`c8fa3b9484c7497b030bbde44b03721c87549c4c` as a real second parent; both remain
ancestors. The official root layout, Apache-2.0 license, package metadata and
frozen dependency lock now match that 0.28 baseline. Workspace release pins are
managed separately.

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
Harbor applies per-turn and total execution deadlines using the upstream
sleep-aware clock. It sums per-turn token/model usage; an unpriced turn keeps the
aggregate cost unknown. `Trial.create(config, trial_id=...)` retains the reserved
UUID through each concrete Trial and its result/hooks. Single and Scenario use
the upstream error policy before grading, including `override_error_policy`.
Native/ACP failure receipts are retryable and gradeable but do not count as valid
rewards. A single workspace recording spans all Scenario turns and admission
waits, so later inputs cannot truncate the earlier history.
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
increments, including correlated failed-turn receipts. Built-in installed agents
expose `collect_interaction_usage()` for cumulative native metrics without
advancing CLI resume state. PersistentACP owns the one difference operation;
CLI `populate_context_post_run` retains upstream run/resume behavior. Native
transcripts without a CLI final summary derive missing scalar totals from their
known model breakdown; unknown cost stays unknown. Claude
costs compare only within the same native pricing basis, with per-turn model
estimates used when native totals cannot be compared. Drivers read `session_id` and `closed`, and close the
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
| `agents/terminus_2/terminus_2.py` | Explicit stateless Responses option forwarded to Chat, default chaining preserved | `terminus_2/test_response_chaining.py` |
| `llms/chat.py` | Omit previous_response_id when chaining is disabled and retain full local history | `llms/test_chat.py`, `llms/test_lite_llm.py` |
| `utils/cumulative_usage.py` | Retain per-field and per-model cumulative baselines through gaps, preserve cost-basis semantics | `utils/test_cumulative_usage.py`, `test_usage_gaps.py` |
| `agents/installed/base.py` | Public cumulative native usage collection and live session-log directory without advancing CLI resume accounting | `test_interaction_usage.py` |
| `agents/protocols/acp.py` | Public resident-session binding and failed-start cleanup | `test_persistent_acp.py` |
| `agents/installed/hermes.py` | Native provider configuration, preinstalled/finite/persistent modes, correlated receipts, current-turn usage deltas | `test_hermes_cli.py`, `test_hermes_mcp.py`, `test_interaction.py`, `test_hermes_session.py` |
| `agents/installed/hermes_session.py` | Container-side single native connection, safe checkpoints, no replay after failure | `test_hermes_session.py`, `test_hermes_checkpoint.py` |
| `agents/installed/persistent_acp.py` | Resident ACP transport, response correlation, fencing, regular-JSONL snapshots and session export | `test_persistent_acp.py`, `test_acp_artifact_sync.py`, `test_acp_transcript_links.py` |
| `agents/installed/acp_session.py` | Container-side ACP connection and serial input admission | `test_persistent_acp.py` |
| `agents/installed/codex.py` | Exact ACP installer reuse, actual ACP log directory, opt-in resident run/resume | `test_persistent_acp.py`, `test_acp_artifact_sync.py`, real N2A tool smoke |
| `agents/installed/claude_code.py` | Exact ACP installer reuse and opt-in resident run/resume | `test_persistent_acp.py` |
| `agents/installed/openclaw.py` | Native resident ACP entrypoints, cached install probe, Node 24 runtime, provider-local model IDs | `test_openclaw.py`, `test_openclaw_interaction.py`, `test_persistent_acp.py` |
| `agents/installed/openclaw_acp.py` | Gateway and ACP bridge lifecycle | `test_openclaw_interaction.py` |
| `agents/installed/openclaw_interaction.py` | Private Gateway configuration and native observer installation | `test_openclaw_interaction.py` |
| `agents/installed/openclaw_observer.mjs` | Correlated native completion evidence and session transcript | `test_openclaw_interaction.py` |
| `models/trial/error_policy.py` | Classify NativeTurnError and ACPResultError as retryable failures with invalid rewards | `trial/test_scenario_upstream.py` |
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
`test_interaction_usage.py`, `test_acp_transcript_links.py`, `test_interaction.py`, `trial/test_scenario.py`,
`trial/test_scenario_upstream.py`, `test_acp_artifact_sync.py`,
`utils/test_cumulative_usage.py`, and `utils/test_private_exec.py`.
`test_single_step_trial.py` patches the moved verifier helper at its new owner;
its assertions remain unchanged. The Hermes helper source is captured by a
session fixture before upstream's per-test environment isolation removes runtime
variables. CI checks the pinned source exists before running tests. The two
in-process worker test modules save and restore the process umask; production
workers still select 077 in their own processes.

The old fork's template-adapter README path edits were not imported. They fixed
an intermediate nested checkout layout that no longer exists here.

## Harbor 0.28 upgrade validation

The upgrade used isolated uv 0.13.13 and a new Python 3.12.13 arm64 venv. Upstream
requires uv >=0.13.5. The tool lives in `.audit/uv-tool`; no global uv or running
installation was updated. Python is explicitly selected because this host's
ambient 3.13 is Intel Conda and cannot install the locked tensorlake wheel.
The official `.python-version`, pyproject and uv.lock are unchanged from c8fa.

```bash
export UV_PYTHON=/Users/jlyang/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12
export PATH="$PWD/.audit/uv-tool/bin:$PATH"
.audit/uv-tool/bin/uv sync --frozen --dev
.audit/uv-tool/bin/uv run --frozen pytest tests/unit/
.audit/uv-tool/bin/uv run --frozen ruff check .
.audit/uv-tool/bin/uv run --frozen ruff format --check .
.audit/uv-tool/bin/uv run --frozen ty check
```

Tests do not load a private `.env`. Provider/agent credentials and application
configuration are removed from the subprocess environment. The separately
checked-out public Hermes SDK is fixed to
`ca069e12239a2c8d13887ac9f983557d00bdcfd2` and selected with
`HARBOR_TEST_HERMES_SOURCE` before pytest starts.

At runtime source `19e3615c`, the exact fork CI commands passed **900 tests**,
with one Linux-only native watcher test skipped on macOS. The earlier
[GitHub CI](https://github.com/celia-hk-agent/harbor/actions/runs/48498377077)
passed 894 tests for the preceding 381 runtime source (1bbe documentation head).
Final cloud and real-model results are tracked in workspace verification.
The 69 earlier upgrade cases cover reserved UUIDs
for all three Trial classes, grading overrides, sleep-aware/zero deadlines,
two-turn recording and failure with viewer reads, mounted/non-mounted final
logs with live streaming disabled, per-turn web policy, usage deltas, pricing
basis changes and failed receipts. Real Hermes rewind helper tests ran. The
ordinary import probe finds no N2A packages and imports all three Trial classes.
The workflow also runs on PRs targeting any base branch and uses uv 0.13.13.

A separate source archive of **unchanged official c8fa** was installed with the
same uv/Python/dev lock. Its full unit run collected 18833 items: **18469 passed,
13 failed, 353 skipped** (including two collection skips). The failures are nine
Mosaic SDK/cleanup cases, one Snowflake fallback exception case, two relay cases,
and one server body-limit exception-name case. A controlled relay-only diagnostic
bypassing the macOS system proxy passed both cases, without changing upstream
source or assertions. The first full-run failure list remains the comparison
baseline. The old 0.24 failure list is not used for this upgrade.

The later full candidate run at `27fbb0c2` collected **18966 items: 18602 passed,
13 failed, 353 skipped**. Every official test remained collected, and the failed
node IDs exactly match the unchanged-official baseline, with no additional
failure. This full run includes gap accounting and stateless Responses repairs.
Its exact comparison is `.audit/final-full-baseline-comparison.json`. It predates
12 later native transcript layout/snapshot regression cases; those changes have
the final focused run and real Codex/OpenClaw tool smokes. The full run
is not relabeled as a run of the final source commit.

Both full-project type checks report the same **30 diagnostics**: 29 unresolved
optional imports (Fabric 13, harbor_atif2otel 2, Mosaic 4, Sky 1, Smol 4,
Snowflake 5), plus the upstream CLOCK_BOOTTIME platform attribute on macOS.
Changed source paths pass ty without diagnostics. Whole-tree Ruff check and
format pass. Official licenses and lock were not edited during conflict repair.

Offline probes also execute old fork code with the new actual Codex collector,
reproducing the `10,5` double delta where `10,15` is expected. The reserved-ID
regression fails against the actual auto-merged factory because it drops the
Scenario UUID. These checks and complete local logs live in ignored `.audit/`;
no provider or model was called for this upgrade's unit validation.

The initial candidate full run exposed two validation problems: inline worker
tests leaked umask 077 into later permission checks, and two Antigravity installer
tests found the host's older uv through PATH. The worker test fixtures now restore
the caller's umask and the audit runner places the isolated uv first on PATH,
matching CI and the official baseline. The two worker modules followed by all six
affected upstream cases pass together (45 tests), with final umask 022. The full
suite was rerun with these corrections; initial failure logs are retained.

## Review repairs: missing usage and stateless Responses

A cumulative receipt can temporarily omit one metric or an entire model. The
shared tracker keeps each field's last known observation instead of replacing it
with missing data. ACP, native Hermes resident and Hermes oneshot therefore
report `10, unknown, 20` for cumulative observations `10, missing, 30`.
Missing breakdowns use an empty model map with explicit missing-counter metadata;
they are not zero-cost evidence or permission to backfill cumulative trajectory
usage. Recovery metadata identifies intervals that include unobserved turns.
Per-turn allocation inside that interval remains unknown.

Native cost totals retain their own pricing basis. If model estimates were
already reported during a native-cost gap, a later native total cannot report
that estimate again. The tracker uses the added model estimate or leaves cost
unknown, then remembers the newly observed native baseline. Missing models and
model-cost fields keep their own last known baselines. If an earlier model is
missing, the remaining model costs are a partial breakdown: total cost stays
unknown unless a comparable native total is available. An explicit native
session-ID change resets all counters. Twelve tracker/wrapper regression cases
cover gaps, partial reports, model versions, cost-source changes and session
replacement. Loading the actual pre-fix classes reproduces the duplication in
all three wrapper paths; the current classes pass the same tests.

A separate real ordinary Harbor TB run exposed the new upstream Responses-chain
behavior: after its first model reply, the ZDR endpoint rejected
`previous_response_id`. `Terminus2Options.use_response_chaining` now exposes a
public bool, defaulting to upstream's `True`. Set
`--ak use_responses_api=true --ak use_response_chaining=false` for a stateless
Responses endpoint. Chat then omits the response ID and LiteLLM sends full local
history. This does not change `store`, retry failed provider requests, or replay
tools. Local tests inspect the second actual aresponses request in both modes
and verify Terminus kwargs reach the Chat constructed by run.

The independent N2A-free wheel acceptance passed Oracle and then a real
Terminus2 run of the same official `openssl-selfsigned-cert` task at
`69671fbaac6d67a7ef0dfec016cc38a64ef7a77c`, with Responses enabled and chaining
disabled. The latter completed two real model episodes, reward 1, valid reward
and no exception. The original stateful ZDR failure is retained separately.
Workspace verification owns those real-run artifacts and final installed-source
hash attribution. The earlier 0.24 records below remain historical.

## Historical 0.24 Terminal-Bench acceptance

The following runs belong to the earlier 0.24 structural release. They establish
the original task provenance and test method. Current 0.28 ordinary-agent and
N2A acceptance is recorded by the independent workspace integration run.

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


## Final native transcript boundary

Persistent ACP writes the verified ready session ID and worker PID to its host
metadata before the first turn. Codex reads the actual ACP home session tree.
For non-mounted environments, each collection downloads into a fresh snapshot,
curates regular JSONL files and removes cached transcripts absent from that
successful snapshot before conversion. SDK settings, state and debug pointers
are not owned by the per-turn transcript cache. The final role-log collection
retains the SDK's full logs, including `debug/latest`; repeated per-turn capture
and close do not copy that pointer over an existing host link. The upstream
path safety checks remain unchanged. Mounted trees are read in place and are
never deleted or copied onto themselves; linked transcript files or directories
make usage unavailable rather than being followed by an SDK converter.

An empty source means unknown usage, not a replay of the prior host transcript.
Recovery preserves cumulative baselines and marks the observation gap.
Regression tests use minimal synthetic native JSONL with real converters;
raw experiment transcripts remain ignored. Independent review of 19e passed
19 artifact/link cases and two additional repeated-close fixtures, including
unchanged mounted source entries and final full-log collection.

Final independent-wheel, official task, original N2A 7/7, dynamic scenario and
real engine results are recorded by actual commit in the
[workspace upgrade verification](https://github.com/celia-hk-agent/n2a-workspace/blob/codex/upstream-harbor-integration/verification/HARBOR_028.md).
Claude's real 0.28 acceptance remains unverified after two Sonnet timeouts; its
old 0.24 success is not substituted. Codex/OpenClaw real native and same-turn
phone-tool smokes passed at 3801, with final snapshot changes independently
verified before publication. The integration upgrade PR stays separate from the
stable structural combination.
