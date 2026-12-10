import json
import shlex
import tempfile
from dataclasses import replace
import uuid
from pathlib import Path
from typing import Annotated, Any, override

import yaml
from pydantic import Field

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import (
    BaseInstalledAgent,
    with_prompt_template,
)
from harbor.agents.installed.hermes_session import READY_TIMEOUT_SEC
from harbor.agents.options import Cli, InstalledAgentOptions
from harbor.agents.agent_auth_resolution import (
    require_model_api_key,
    ModelConnectionSpec,
    ResolvedModelConnection,
    parse_model_name,
    with_api_key_destination,
    without_inferred_base_url,
    ProviderAccess,
)
from harbor.environments.base import BaseEnvironment
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.agent.context import AgentContext
from harbor.models.agent.name import AgentName
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)

# Hermes native provider routing.
# Maps Harbor provider prefix → (hermes --provider CLI flag, env var names).
# OpenAI uses Hermes's "openai-api" provider (direct OpenAI API with
# OPENAI_API_KEY, honouring OPENAI_BASE_URL); without --provider, current Hermes
# resolves "openai/<model>" through OpenRouter instead.
_NATIVE_PROVIDERS: dict[str, tuple[str | None, list[str]]] = {
    "anthropic": ("anthropic", ["ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN"]),
    "openai": ("openai-api", ["OPENAI_API_KEY"]),
    "zai": ("zai", ["GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"]),
    "kimi": ("kimi-coding", ["KIMI_API_KEY"]),
    "minimax": ("minimax", ["MINIMAX_API_KEY"]),
    "minimax-cn": ("minimax-cn", ["MINIMAX_CN_API_KEY"]),
}


class NativeTurnError(RuntimeError):
    """Native failure whose receipt identifies a settled turn boundary."""

    def __init__(self, message: str, *, native_settled: bool):
        super().__init__(message)
        self.native_settled = native_settled


# Routes this adapter can send through its OpenAI-compatible client.
_OPENAI_COMPATIBLE_PROVIDERS = frozenset(
    {
        "meta",
        "xai",
        "vercel",
        "vercel_ai_gateway",
        "deepseek",
        "groq",
        "mistral",
        "nvidia",
        "together",
        "together_ai",
        "moonshot",
    }
)

_API_MODES = {
    ModelApiFormat.OPENAI_CHAT_COMPLETIONS: "chat_completions",
    ModelApiFormat.OPENAI_RESPONSES: "codex_responses",
    ModelApiFormat.ANTHROPIC_MESSAGES: "anthropic_messages",
}


def _hermes_provider(
    provider: str | None,
    model_api_format: ModelApiFormat | None,
) -> str:
    """Choose the native client independently of the credential selector."""
    if model_api_format is not None or (
        provider not in _NATIVE_PROVIDERS and provider != "openrouter"
    ):
        return (
            "anthropic"
            if model_api_format == ModelApiFormat.ANTHROPIC_MESSAGES
            else "openai"
        )
    return provider


class HermesOptions(InstalledAgentOptions):
    persistent: bool = Field(
        default=False,
        description="Reuse a native Hermes connection; interaction driver must own start/close lifecycle.",
    )
    runtime_python: str = Field(
        default="python",
        description="Container Python interpreter with Hermes installed (persistent mode).",
    )
    ignore_rules: bool = Field(
        default=False, description="Disable ambient workspace rules and memory loading."
    )
    preinstalled: bool = Field(
        default=False, description="Use and verify the image's existing Hermes CLI."
    )
    config_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Native Hermes configuration merged over generated defaults.",
    )
    private_env: bool = Field(
        default=False,
        description="Transfer runtime environment through a private file instead of exec argv.",
    )
    process_group_file: str | None = Field(
        default=None,
        description="Record the private execution process group for cancellation.",
    )
    oneshot: bool = Field(
        default=False,
        description="Use native finite CLI turns with a structured usage report.",
    )
    toolsets: Annotated[str | None, Cli("--toolsets")] = Field(
        default=None, description="Comma-separated Hermes toolsets."
    )
    max_turns: Annotated[int | None, Cli("--max-turns")] = Field(
        default=None,
        description=(
            "Cap on agent turns (hermes `agent.max_turns`). Unset uses Hermes's own "
            "default; other agents run uncapped too."
        ),
    )


class Hermes(BaseInstalledAgent):
    """The Hermes agent installs NousResearch's hermes-agent and runs it via CLI to solve tasks."""

    capabilities = AgentCapabilities(
        base_url=True, atif=True, resume=True, skills=True, mcp_servers=True
    )

    @classmethod
    @override
    def check_model_credentials(cls, connection, *, kwargs, env, explicit_env=None):
        require_model_api_key(connection, cls.name(), allow_empty=True)

    MODEL_CONNECTION = ModelConnectionSpec(
        # Native Kimi chooses the host and protocol from the credential type.
        base_url_overrides={("kimi", None): None},
        base_url_destination_names={
            "openai": "OPENAI_BASE_URL",
            "anthropic": None,
            "openrouter": "OPENROUTER_BASE_URL",
            "zai": "GLM_BASE_URL",
            "kimi": "KIMI_BASE_URL",
            "minimax": "MINIMAX_BASE_URL",
            "minimax-cn": "MINIMAX_CN_BASE_URL",
            "default": "OPENAI_BASE_URL",
        },
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["OPENAI_API_KEY"],
            base_url_candidate_names=["OPENAI_BASE_URL"],
        ),
        supported_api_formats=list(_API_MODES),
    )
    options_model = HermesOptions
    options: HermesOptions

    @staticmethod
    @override
    def _parse_model_name_for_connection(
        model_name: str, *, skip_model_parsing: bool = False
    ) -> tuple[str | None, str]:
        if not skip_model_parsing:
            provider, separator, model = model_name.partition("/")
            # Hermes's native routes do not depend on LiteLLM's catalog.
            if separator and (
                provider in _NATIVE_PROVIDERS or provider == "openrouter"
            ):
                return provider, model
        return parse_model_name(model_name, skip_model_parsing=skip_model_parsing)

    @classmethod
    @override
    def resolve_model_connection_config(
        cls, model_name, resolve_env, **connection_kwargs
    ):
        provider = (
            cls._parse_model_name_for_connection(
                model_name,
                skip_model_parsing=connection_kwargs.get("skip_model_parsing", False),
            )[0]
            if model_name
            else None
        )
        native = _NATIVE_PROVIDERS.get(provider or "")
        keys = list(native[1]) if native else ["OPENAI_API_KEY"]
        if connection_kwargs.get("model_api_format"):
            keys = (
                ["ANTHROPIC_API_KEY"]
                if connection_kwargs["model_api_format"]
                == ModelApiFormat.ANTHROPIC_MESSAGES
                else ["OPENAI_API_KEY"]
            )
        client = _hermes_provider(
            provider,
            connection_kwargs.get("model_api_format"),
        )
        url_destination = cls.MODEL_CONNECTION.base_url_destination_names[client]
        urls = [url_destination] if url_destination else []
        urls.extend(cls.MODEL_CONNECTION.agent_provider_access.base_url_candidate_names)
        connection_kwargs["spec"] = replace(
            cls.MODEL_CONNECTION,
            inject_default_base_url=not native and provider != "openrouter",
            default_api_format_by_provider={
                "default": ModelApiFormat.OPENAI_CHAT_COMPLETIONS
            }
            if provider
            and not connection_kwargs.get("skip_model_parsing")
            and not native
            and provider != "openrouter"
            else cls.MODEL_CONNECTION.default_api_format_by_provider,
            base_url_destination_names={
                "default": None
                if connection_kwargs.get("model_api_format")
                else url_destination
            },
            agent_provider_access=replace(
                cls.MODEL_CONNECTION.agent_provider_access,
                api_key_candidate_names=keys,
                base_url_candidate_names=urls,
            ),
        )
        access = super().resolve_model_connection_config(
            model_name, resolve_env, **connection_kwargs
        )
        if provider == "kimi" and access.user_supplied_base_url is None:
            # Keep Hermes's credential-dependent Kimi endpoint selection intact.
            access = without_inferred_base_url(access)
        if (
            provider
            and not connection_kwargs.get("skip_model_parsing")
            and not native
            and provider != "openrouter"
            and not (
                access.user_supplied_base_url
                or (
                    provider in _OPENAI_COMPATIBLE_PROVIDERS
                    and access.candidate_base_url
                )
            )
        ):
            raise ValueError(
                "Hermes unknown inference providers require --base-url for a compatible endpoint"
            )
        if (
            connection_kwargs.get("model_api_format") is not None
            and not access.candidate_base_url
        ):
            raise ValueError(
                "Hermes requires --base-url to enforce --api-format when "
                "the provider has no resolved endpoint. "
                "Run `harbor agent auth hermes` for supported formats."
            )
        native_client = _NATIVE_PROVIDERS.get(client)
        destination = native_client[1][0] if native_client else "OPENROUTER_API_KEY"
        if access.api_key is not None:
            access = with_api_key_destination(access, destination)
        return access

    def __init__(
        self,
        logs_dir: Path,
        prompt_template_path: Path | str | None = None,
        version: str | None = None,
        extra_env: dict[str, str] | None = None,
        *args: Any,
        **kwargs: Any,
    ):
        # BaseInstalledAgent.setup fills _version after installation, so _version
        # alone cannot tell us whether the user selected an older Hermes release.
        self._version_was_pinned = version is not None
        self._last_run_was_resume = False
        self._reported_session_metrics: tuple[str | None, int, int] | None = None
        super().__init__(
            logs_dir,
            prompt_template_path,
            version,
            extra_env,
            *args,
            **kwargs,
        )

    # install.sh clones the repo, resolves the Python toolchain with uv and downloads the
    # Node runtime for the TUI; measured 6-10 minutes per container on a loaded host, so
    # the trial default (360 s) aborted 8 of 21 trials in a 5-wide Terminal-Bench run.
    DEFAULT_SETUP_TIMEOUT_SEC = 1200.0

    @staticmethod
    @override
    def name() -> str:
        return AgentName.HERMES.value

    @override
    def version(self) -> str | None:
        return self._version

    @override
    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; hermes --version'

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        if self.options.preinstalled:
            await self.exec_as_agent(
                environment, command=self.get_version_command() or "hermes version"
            )
            return
        await self.ensure_system_dependencies(
            environment, ("curl", "git", "ripgrep", "xz")
        )
        branch_flag = f" --branch {self._version}" if self._version else ""
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                f"curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash -s -- --skip-setup{branch_flag} && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" && '
                'mkdir -p "$HERMES_HOME" "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                "hermes --version"
            ),
        )

    # ------------------------------------------------------------------
    # Config generation
    # ------------------------------------------------------------------

    @staticmethod
    def _build_config_yaml(
        model: str,
        max_turns: int | None = None,
        *,
        connection: ResolvedModelConnection | None = None,
    ) -> str:
        """Generate a hermes config.yaml with full capabilities enabled.

        No turn cap unless requested: the previous hard-coded ``max_turns: 90`` cut
        Hermes off mid-task on long SWE-style tasks (uncommitted work scored 0) while
        every other installed agent ran with its own default budget. Context
        compression is likewise left to Hermes's defaults (``threshold: 0.85`` used to
        override its 0.50 and pushed compaction past any real trial's context).
        """
        config: dict[str, Any] = {
            "model": model,
            "provider": "auto",
            "toolsets": ["hermes-cli"],
            **({"agent": {"max_turns": max_turns}} if max_turns is not None else {}),
            "memory": {
                "memory_enabled": False,
                "user_profile_enabled": False,
            },
            "terminal": {
                "backend": "local",
                "timeout": 180,
            },
            "delegation": {
                "max_iterations": 50,
            },
            "checkpoints": {
                "enabled": False,
            },
        }
        if connection is not None:
            if connection.model_api_format is None:
                raise ValueError(
                    "Hermes custom profile requires an explicit API format"
                )
            if connection.execution_base_url is None:
                provider = _hermes_provider(
                    connection.provider, connection.model_api_format
                )
                config["model"] = {
                    "default": model,
                    "provider": provider,
                    "api_mode": _API_MODES[connection.model_api_format],
                }
                config["provider"] = provider
                return yaml.dump(config, default_flow_style=False)
            # A named native profile honors api_mode before Hermes's URL-based
            # protocol detection. Keep the credential in its environment channel.
            profile = {
                "name": "runtime",
                "model": model,
                "base_url": connection.execution_base_url,
                "key_env": "ANTHROPIC_API_KEY"
                if connection.model_api_format == ModelApiFormat.ANTHROPIC_MESSAGES
                else "OPENAI_API_KEY",
                "api_mode": _API_MODES[connection.model_api_format],
            }
            if connection.api_key == "":
                # Hermes otherwise tries native fallback keys for an empty key_env.
                # This is its documented non-secret placeholder for keyless servers.
                profile["api_key"] = "no-key-required"
            config["custom_providers"] = [profile]
            config["provider"] = "custom:runtime"
        return yaml.dump(config, default_flow_style=False)

    # ------------------------------------------------------------------
    # MCP server support (native config.yaml)
    # ------------------------------------------------------------------

    def _build_register_mcp_servers_command(self) -> str | None:
        """Append MCP server entries to hermes's config.yaml."""
        if not self.mcp_servers:
            return None
        mcp_config: dict[str, Any] = {}
        for server in self.mcp_servers:
            entry: dict[str, Any] = {}
            if server.transport == "stdio":
                entry["command"] = server.command
                entry["args"] = server.args
            else:
                entry["url"] = server.url
            mcp_config[server.name] = entry
        yaml_str = yaml.dump({"mcp_servers": mcp_config}, default_flow_style=False)
        return f"cat >> /tmp/hermes/config.yaml << 'MCPEOF'\n{yaml_str}MCPEOF"

    # ------------------------------------------------------------------
    # Skills support (native directory)
    # ------------------------------------------------------------------

    def _build_register_skills_command(self) -> str | None:
        """Copy Harbor skill files into hermes's native skills directory."""
        if not self.skills_dir:
            return None
        return (
            f"mkdir -p /tmp/hermes/skills && "
            f"cp -r {shlex.quote(self.skills_dir)}/* /tmp/hermes/skills/ 2>/dev/null || true"
        )

    # ------------------------------------------------------------------
    # ATIF trajectory conversion
    # ------------------------------------------------------------------

    def _convert_hermes_session_to_atif(
        self, jsonl_text: str, session_id: str
    ) -> Trajectory | None:
        """Convert hermes session export to ATIF trajectory.

        Handles two formats:
        - Single JSON with a ``messages`` array (hermes sessions export)
        - JSONL where each line is a message object
        """
        messages: list[dict[str, Any]] = []
        for line in jsonl_text.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Session export format: single object with a messages array
            if isinstance(parsed, dict) and "messages" in parsed:
                messages.extend(parsed["messages"])
            else:
                messages.append(parsed)

        if not messages:
            return None

        steps: list[Step] = []
        step_id = 1
        prompt_token_values: list[int] = []
        completion_token_values: list[int] = []

        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "")

            if role == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        p.get("text", "") for p in content if p.get("type") == "text"
                    )
                if content:
                    steps.append(
                        Step(step_id=step_id, source="user", message=str(content))
                    )
                    step_id += 1

            elif role == "assistant":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        p.get("text", "") for p in content if p.get("type") == "text"
                    )
                content = str(content) if content else ""

                raw_tool_calls = msg.get("tool_calls")
                if raw_tool_calls:
                    tool_calls: list[ToolCall] = []
                    for tc in raw_tool_calls:
                        func = tc.get("function", {})
                        args = func.get("arguments", "")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = {"raw": args}
                        tool_calls.append(
                            ToolCall(
                                tool_call_id=tc.get("id", str(uuid.uuid4())[:8]),
                                function_name=func.get("name", "unknown"),
                                arguments=args,
                            )
                        )

                    # Collect subsequent tool response messages
                    obs_results: list[ObservationResult] = []
                    while (
                        i + 1 < len(messages) and messages[i + 1].get("role") == "tool"
                    ):
                        i += 1
                        tool_msg = messages[i]
                        tool_content = tool_msg.get("content", "")
                        if isinstance(tool_content, list):
                            tool_content = " ".join(
                                p.get("text", "")
                                for p in tool_content
                                if p.get("type") == "text"
                            )
                        obs_results.append(
                            ObservationResult(
                                source_call_id=tool_msg.get("tool_call_id"),
                                content=str(tool_content) if tool_content else None,
                            )
                        )

                    obs = Observation(results=obs_results) if obs_results else None
                    steps.append(
                        Step(
                            step_id=step_id,
                            source="agent",
                            message=content or "[tool call]",
                            tool_calls=tool_calls,
                            observation=obs,
                        )
                    )
                    step_id += 1
                elif content:
                    steps.append(Step(step_id=step_id, source="agent", message=content))
                    step_id += 1

                # Extract token usage if present
                usage = msg.get("usage", {})
                if usage:
                    prompt_token_values.append(usage.get("prompt_tokens", 0))
                    completion_token_values.append(usage.get("completion_tokens", 0))

            i += 1

        if not steps:
            return None

        return Trajectory(
            schema_version="ATIF-v1.2",
            session_id=session_id,
            agent=Agent(
                name="hermes",
                version=self.version() or "unknown",
                model_name=self.model_name,
            ),
            steps=steps,
            final_metrics=FinalMetrics(
                total_steps=len(steps),
                total_prompt_tokens=sum(prompt_token_values)
                if prompt_token_values
                else None,
                total_completion_tokens=sum(completion_token_values)
                if completion_token_values
                else None,
            ),
        )

    @staticmethod
    def _extract_native_session_id(export_output: str) -> str | None:
        """Extract a Hermes session ID from JSONL export output."""
        for line in export_output.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                return record["id"]
        return None

    # ------------------------------------------------------------------
    # Post-run context population
    # ------------------------------------------------------------------

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        session_path = self.logs_dir / "hermes-session.jsonl"
        if not session_path.exists():
            return

        session_id = str(uuid.uuid4())
        jsonl_text = session_path.read_text()
        native_session_id = self._extract_native_session_id(jsonl_text)

        try:
            trajectory = self._convert_hermes_session_to_atif(jsonl_text, session_id)
        except Exception as e:
            self.logger.debug(f"Error converting hermes session to ATIF: {e}")
            return

        if trajectory:
            try:
                atif_path = self.logs_dir / "trajectory.json"
                atif_path.write_text(json.dumps(trajectory.to_json_dict(), indent=2))
                if trajectory.final_metrics:
                    prompt_tokens = trajectory.final_metrics.total_prompt_tokens or 0
                    completion_tokens = (
                        trajectory.final_metrics.total_completion_tokens or 0
                    )
                    previous = self._reported_session_metrics
                    if (
                        self._last_run_was_resume
                        and previous is not None
                        and (
                            native_session_id is None
                            or previous[0] is None
                            or native_session_id == previous[0]
                        )
                        and prompt_tokens >= previous[1]
                        and completion_tokens >= previous[2]
                    ):
                        context.n_input_tokens = prompt_tokens - previous[1]
                        context.n_output_tokens = completion_tokens - previous[2]
                    else:
                        context.n_input_tokens = prompt_tokens
                        context.n_output_tokens = completion_tokens
                    self._reported_session_metrics = (
                        native_session_id,
                        prompt_tokens,
                        completion_tokens,
                    )
            except Exception as e:
                self.logger.debug(f"Error writing ATIF trajectory: {e}")

    # ------------------------------------------------------------------
    # Agent commands
    # ------------------------------------------------------------------

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:

        self._last_run_was_resume = self._resume

        if self.options.persistent:
            await self._run_persistent(instruction, environment, context)
            return

        env, cli_model, hermes_provider_flag = self._runtime_settings()
        config_yaml = self.configuration(cli_model)

        # Pass instruction via env var (safe from shell escaping issues)
        env["HERMES_INSTRUCTION"] = instruction

        if self.options.oneshot:
            await self.exec_as_agent(
                environment,
                command="rm -f /logs/agent/hermes-usage.json",
                timeout_sec=10,
            )

        # Write config.yaml
        await self.exec_as_agent(
            environment,
            command=(
                "mkdir -p /tmp/hermes && "
                f"cat > /tmp/hermes/config.yaml << 'EOF'\n{config_yaml}EOF"
            ),
            timeout_sec=10,
        )

        # Append MCP server config
        mcp_command = self._build_register_mcp_servers_command()
        if mcp_command:
            await self.exec_as_agent(environment, command=mcp_command, timeout_sec=10)

        # Copy skills
        skills_command = self._build_register_skills_command()
        if skills_command:
            await self.exec_as_agent(
                environment, command=skills_command, timeout_sec=10
            )

        # Build hermes CLI command with flags.
        # hermes uses argparse subcommands; "chat" is the agent loop.
        # --yolo bypasses interactive tool-approval prompts.
        cli_parts = [
            'export PATH="$HOME/.local/bin:$PATH"',
            'hermes --yolo -z "$HERMES_INSTRUCTION"'
            if self.options.oneshot
            else "hermes --yolo chat",
        ]
        if self._resume:
            native_session_id = getattr(self, "_native_session_id", None)
            if native_session_id is None and self._version_was_pinned:
                raise RuntimeError(
                    "Cannot resume the pinned Hermes version because the previous "
                    "run did not export a native session ID."
                )
            cli_parts.extend(["--resume", shlex.quote(native_session_id or "latest")])
        if self.options.oneshot:
            cli_parts.extend(["--usage-file", "/logs/agent/hermes-usage.json"])
        else:
            cli_parts.extend(['-q "$HERMES_INSTRUCTION"', "-Q"])
        cli_parts.append(f"--model {shlex.quote(cli_model)}")
        if hermes_provider_flag:
            cli_parts.append(f"--provider {shlex.quote(hermes_provider_flag)}")
        if (
            _hermes_provider(
                self._parse_model_name(self.model_name)[0], self._model_api_format
            )
            == "anthropic"
            and self.model_connection.execution_base_url
            and not self._model_api_format
        ):
            cli_parts.append(
                f"--base-url {shlex.quote(self.model_connection.execution_base_url)}"
            )
        if self.options.toolsets:
            cli_parts.append(f"--toolsets {shlex.quote(str(self.options.toolsets))}")
        if self.options.ignore_rules:
            cli_parts.append("--ignore-rules")

        run_cmd = (
            f"{cli_parts[0]} && "
            f"{' '.join(cli_parts[1:])} "
            "2>&1 | stdbuf -oL tee /logs/agent/hermes.txt"
        )

        try:
            if self.options.private_env:
                from harbor.utils.private_exec import private_exec

                result = await private_exec(
                    environment, run_cmd, env, pidfile=self.options.process_group_file
                )
                if result.return_code != 0:
                    from harbor.agents.installed.base import NonZeroAgentExitCodeError

                    raise NonZeroAgentExitCodeError(
                        f"Hermes exited with code {result.return_code}; inspect hermes.txt"
                    )
            else:
                await self.exec_as_agent(
                    environment, command="set -o pipefail; " + run_cmd, env=env
                )
        finally:
            try:
                if self.options.oneshot:
                    usage_result = await environment.exec(
                        command="cat /logs/agent/hermes-usage.json", timeout_sec=10
                    )
                    usage = json.loads(usage_result.stdout or "{}")
                    native_id = usage.get("session_id")
                    if isinstance(native_id, str) and native_id:
                        self._native_session_id = native_id
                    # Native session counters are cumulative across resumed turns,
                    # even though the usage file is emitted once per invocation.
                    previous = getattr(self, "_native_usage_totals", {})
                    same_session = previous.get("session_id") == native_id
                    for field, key in (
                        ("n_input_tokens", "input_tokens"),
                        ("n_output_tokens", "output_tokens"),
                        ("n_cache_tokens", "cache_read_tokens"),
                        ("cost_usd", "estimated_cost_usd"),
                    ):
                        value = usage.get(key)
                        prior = previous.get(key) if same_session else None
                        if value is not None:
                            # A restarted/compacted native session may reset counters.
                            if prior is not None and value >= prior:
                                value -= prior
                            setattr(context, field, value)
                    if native_id:
                        self._native_usage_totals = usage
                session_filter = (
                    "--session-id " + shlex.quote(self._native_session_id)
                    if self.options.oneshot
                    and getattr(self, "_native_session_id", None)
                    else "--source oneshot"
                )
                export_result = await self.exec_as_agent(
                    environment,
                    command=(
                        'export PATH="$HOME/.local/bin:$PATH" && '
                        # hermes stores `chat -q` runs under source "oneshot" since
                        # 2026-09 (older releases: "cli"); the wrong filter writes an
                        # empty file and drops the ATIF trajectory and token counts.
                        # Either filter keeps subagent sessions (source "tool") out.
                        "(hermes sessions export /logs/agent/hermes-session.jsonl "
                        f"{session_filter} 2>/dev/null; "
                        "[ -s /logs/agent/hermes-session.jsonl ] || "
                        "hermes sessions export /logs/agent/hermes-session.jsonl "
                        "--source cli 2>/dev/null) && "
                        "head -n 1 /logs/agent/hermes-session.jsonl || true"
                    ),
                    env={"HERMES_HOME": "/tmp/hermes"},
                    timeout_sec=30,
                )
                native_session_id = self._extract_native_session_id(
                    export_result.stdout
                )
                if native_session_id:
                    self._native_session_id = native_session_id
                if self.options.oneshot:
                    # Usage already populated context, so Trial will not call
                    # populate_context_post_run. Still produce the native ATIF
                    # projection, including for non-mounted environments.
                    for line in (export_result.stdout or "").splitlines():
                        try:
                            session = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(session, dict) and isinstance(
                            session.get("messages"), list
                        ):
                            self.logs_dir.mkdir(parents=True, exist_ok=True)
                            (self.logs_dir / "hermes-session.jsonl").write_text(
                                line + "\n"
                            )
                            self.populate_context_post_run(AgentContext())
                            break
            except Exception:
                pass

    def _runtime_settings(self) -> tuple[dict[str, str], str, str | None]:
        if not self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        provider, model = self._parse_model_name(self.model_name)

        access = self.model_connection
        client = _hermes_provider(provider, self._model_api_format)
        env: dict[str, str] = {
            **access.env,
            "HERMES_HOME": "/tmp/hermes",
            "TERMINAL_ENV": "local",
        }
        native = _NATIVE_PROVIDERS.get(client)
        key_names = native[1] if native else ["OPENROUTER_API_KEY"]
        if access.api_key is None:
            raise ValueError(
                f"No API key found for inference provider '{client}'; supply --api-key-name or {' or '.join(key_names)}"
            )
        hermes_provider_flag = native[0] if native else "openrouter"
        if self._model_api_format is not None and access.execution_base_url is not None:
            hermes_provider_flag = "custom:runtime"
        return env, model, hermes_provider_flag

    def configuration(self, model: str) -> str:
        """Use the same native configuration for initialization and every CLI turn."""
        config = yaml.safe_load(
            self._build_config_yaml(
                model,
                self.options.max_turns,
                connection=self.model_connection
                if self._model_api_format is not None
                else None,
            )
        )

        def merge(target: dict[str, Any], source: dict[str, Any]) -> None:
            for key, value in source.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merge(target[key], value)
                else:
                    target[key] = value

        merge(config, self.options.config_overrides)
        return yaml.safe_dump(config)

    async def start_interaction(self, environment: BaseEnvironment) -> None:
        """Open one native connection before the task driver admits any input."""
        from harbor.utils.private_exec import private_exec

        if not self.options.persistent or getattr(self, "_interaction_dir", None):
            raise RuntimeError(
                "Persistent Hermes must be enabled and started exactly once"
            )
        env, model, provider = self._runtime_settings()
        directory = f"/tmp/harbor-hermes-{uuid.uuid4().hex}"
        self._interaction_dir = directory
        self._interaction_closed = False
        await self.exec_as_agent(
            environment,
            command=f"mkdir -p {directory} /tmp/hermes /logs/agent && chmod 700 {directory}",
            timeout_sec=10,
        )
        policy: dict[str, Any] = {"model": model, "yolo": True}
        if provider:
            policy["provider"] = provider
        if self.model_connection.execution_base_url:
            policy["base_url"] = self.model_connection.execution_base_url
        if self.options.toolsets:
            policy["toolsets"] = [
                name.strip()
                for name in self.options.toolsets.split(",")
                if name.strip()
            ]
        if self.options.ignore_rules:
            policy["ignore_rules"] = True
        if self.options.max_turns is not None:
            policy["max_turns"] = self.options.max_turns
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary)
            (local / "config.yaml").write_text(self.configuration(model))
            (local / "policy.json").write_text(json.dumps(policy))
            await environment.upload_file(
                local / "config.yaml", "/tmp/hermes/config.yaml"
            )
            await environment.upload_file(
                local / "policy.json", directory + "/policy.json"
            )
        await environment.upload_file(
            Path(__file__).with_name("hermes_session.py"), directory + "/worker.py"
        )
        for command in (
            self._build_register_mcp_servers_command(),
            self._build_register_skills_command(),
        ):
            if command:
                await self.exec_as_agent(
                    environment, command=command, env=env, timeout_sec=10
                )
        # Only this one launch receives model credentials. Turn relays use stdlib
        # Python and a private Unix socket, never a CLI or a second gateway client.
        command = (
            f"nohup {shlex.quote(self.options.runtime_python)} {directory}/worker.py serve {directory} "
            "> /logs/agent/hermes.txt 2>&1 < /dev/null &"
        )
        launched = await private_exec(environment, command, env, timeout_sec=15)
        if launched.return_code:
            raise RuntimeError("Could not launch persistent Hermes worker")
        ready = await environment.exec(
            command=f"python {directory}/worker.py ready {directory}",
            timeout_sec=READY_TIMEOUT_SEC + 10,
        )
        metadata = self._interaction_response(ready)
        self._native_session_id = metadata["session_id"]
        self._interaction_metadata = metadata

    @staticmethod
    def _interaction_response(result) -> dict[str, Any]:
        if result.return_code:
            raise RuntimeError(
                "Hermes interaction failed: "
                + (result.stderr or result.stdout or "")[-2000:]
            )
        for line in reversed((result.stdout or "").splitlines()):
            if line.startswith("HARBOR_HERMES_RESULT="):
                return json.loads(line.split("=", 1)[1])
        raise RuntimeError("Hermes interaction returned no correlated response")

    async def interaction_request(
        self, environment: BaseEnvironment, action: str, **values
    ) -> dict[str, Any]:
        directory = getattr(self, "_interaction_dir", None)
        if not directory or self._interaction_closed:
            raise RuntimeError(
                "Persistent Hermes was not initialized or is already closed"
            )
        request_id = uuid.uuid4().hex
        remote = f"{directory}/{request_id}.json"
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary) / "request.json"
            local.touch(mode=0o600)
            local.write_text(json.dumps({"id": request_id, "action": action, **values}))
            await environment.upload_file(local, remote)
        # The relay unlinks its private request before connecting. A second
        # Docker exec for cleanup can time out after a committed native result
        # and incorrectly replace that result with a harness failure. If exec
        # never starts, the run-scoped private directory dies with the container.
        response = self._interaction_response(
            await environment.exec(
                command=f"python {directory}/worker.py relay {directory} {remote}",
                timeout_sec=10 if action == "shutdown" else None,
            )
        )
        if response.get("id") != request_id:
            raise RuntimeError("Hermes returned a result for a different input")
        return response

    async def _run_persistent(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        response = await self.interaction_request(
            environment, "prompt", text=instruction
        )
        usage = response.get("usage") or {}
        native_id = usage.get("session_id") or getattr(self, "_native_session_id", None)
        previous = getattr(self, "_native_usage_totals", {})
        for field, key in (
            ("n_input_tokens", "input_tokens"),
            ("n_output_tokens", "output_tokens"),
            ("n_cache_tokens", "cache_read_tokens"),
            ("cost_usd", "estimated_cost_usd"),
        ):
            value = usage.get(key)
            prior = (
                previous.get(key) if previous.get("session_id") == native_id else None
            )
            if value is not None:
                setattr(
                    context,
                    field,
                    value - prior if prior is not None and value >= prior else value,
                )
        self._native_usage_totals = {**usage, "session_id": native_id}
        if native_id:
            self._native_session_id = native_id
        context.metadata = {
            **(context.metadata or {}),
            "hermes_interaction": {
                **self._interaction_metadata,
                "request_id": response["id"],
                "admission_id": response.get("admission_id"),
                "native_session_id": native_id,
            },
        }
        if not response.get("ok"):
            raise NativeTurnError(
                "Hermes turn did not complete: "
                + str(
                    response.get("error")
                    or usage.get("turn_exit_reason")
                    or response.get("outcome")
                ),
                native_settled=bool(response.get("outcome"))
                and not response.get("error"),
            )

    async def close_interaction(
        self, environment: BaseEnvironment, *, aborted: bool = False
    ) -> None:
        """Close transport and export once. On abort, the driver must first fence execution."""
        if not getattr(self, "_interaction_dir", None) or self._interaction_closed:
            return
        try:
            if not aborted:
                response = await self.interaction_request(environment, "shutdown")
                if not response.get("ok"):
                    raise RuntimeError(str(response.get("error")))
        finally:
            self._interaction_closed = True
            native_id = getattr(self, "_native_session_id", None)
            if native_id:
                exported = await self.exec_as_agent(
                    environment,
                    command=(
                        'export PATH="$HOME/.local/bin:$PATH" && '
                        "hermes sessions export /logs/agent/hermes-session.jsonl "
                        f"--session-id {shlex.quote(native_id)}"
                    ),
                    env={"HERMES_HOME": "/tmp/hermes"},
                    timeout_sec=30,
                )
                if exported.return_code == 0:
                    self.logs_dir.mkdir(parents=True, exist_ok=True)
                    await environment.download_file(
                        "/logs/agent/hermes-session.jsonl",
                        self.logs_dir / "hermes-session.jsonl",
                    )
                    self.populate_context_post_run(AgentContext())
