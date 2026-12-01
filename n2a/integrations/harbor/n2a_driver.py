"""Host-side input scheduler, using Harbor's selected built-in agent adapter."""
import json
import shlex
import tempfile
from pathlib import Path

from n2a_orchestrator.agent_loop import AgentTurnLoop
from harbor.trial.interaction import InteractionDriver
from harbor.utils.private_exec import private_exec


# Hermes parse_reasoning_effort vocabulary (hermes_constants.VALID_REASONING_EFFORTS plus none).
HERMES_REASONING_EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra')
# Attempts per model request (Hermes `agent.api_max_retries`; 1 means no retry).
HERMES_API_ATTEMPTS = 5


class HermesConnector:
    """Native plugin/config wiring; contains no event scheduling or agent loop."""
    def __init__(self, agent, environment):
        self.agent, self.environment = agent, environment

    def configure(self):
        agent = self.agent
        if not agent.model_name or not agent.model_name.startswith('openai/'):
            raise ValueError('N2A Hermes expects --model openai/<model>')
        model = agent.model_name.split('/', 1)[1]
        self.env = {'HERMES_HOME': '/tmp/hermes'}
        for key in ('OPENAI_API_KEY', 'OPENAI_BASE_URL'):
            value = agent._get_env(key)
            if not value:
                raise ValueError(f'Configure {key}')
            self.env[key] = value
        mode = agent._get_env('N2A_API_MODE') or 'responses'
        # Hermes otherwise sends its default "medium". On demo S02 with official
        # deepseek-flash, "low" kept every proposal valid and cut median turn time;
        # "none" dropped proposals. Hermes clamps the level to each route's
        # vocabulary (or omits it where a route takes no reasoning field).
        effort = (agent._get_env('N2A_HERMES_REASONING_EFFORT') or 'low').strip().lower()
        if effort not in HERMES_REASONING_EFFORTS:
            raise ValueError('N2A_HERMES_REASONING_EFFORT must be one of ' + ', '.join(HERMES_REASONING_EFFORTS))
        overrides = {
            'model': {'default': model, 'provider': 'openai-api', 'base_url': self.env['OPENAI_BASE_URL'],
                      'api_mode': 'codex_responses' if mode == 'responses' else 'chat_completions',
                      # Full phone tool requests are accepted non-streaming by
                      # compatible relays that return 503 on the SSE variant.
                      'streaming': False},
            'toolsets': ['n2a'], 'platform_toolsets': {'cli': ['n2a']},
            'tools': {'tool_search': {'enabled': 'off'}},
            'plugins': {'enabled': ['n2a']},
            # api_max_retries counts attempts of one model request (Hermes sets the
            # OpenAI SDK's own retries to 0). A failed attempt waits Hermes's fixed
            # jittered backoff, base 2 s doubling, +0-50 %; a provider Retry-After
            # replaces it. Five attempts ride out a transient 429/5xx with waits of
            # about 2, 4, 8 and 16 s (30-45 s in total) inside the same request, so no
            # tool call is repeated. Worst case with 35 s request timeouts is about
            # 220 s, inside the usual 300 s turn. The native post-exhaustion recovery
            # ladder (15-60 s waits, five cycles) stays off: it would exceed a turn.
            'agent': {'max_turns': 16, 'environment_probe': False,
                      'api_max_retries': HERMES_API_ATTEMPTS, 'auto_recovery_cycles': 0,
                      'reasoning_effort': effort},
            'providers': {'openai-api': {'request_timeout_seconds': 35, 'stale_timeout_seconds': 45}},
            'memory': {'memory_enabled': False, 'user_profile_enabled': False},
            'auxiliary': {'background_review': {'enabled': False}, 'title_generation': {'enabled': False}},
            # Short, container-scoped trials do not need the long-lived service's
            # periodic full heap collection; it can block CLI admission for tens
            # of seconds and consume an event deadline before inference starts.
            'context': {'memory_trim': {'enabled': False}},
            'checkpoints': {'enabled': False},
        }
        agent.options = agent.options.model_copy(update={
            'preinstalled': True, 'private_env': True, 'persistent': True, 'ignore_rules': True,
            'runtime_python': '/opt/hermes/.venv/bin/python',
            'process_group_file': '/tmp/n2a/hermes-process.json',
            'toolsets': 'n2a', 'max_turns': 16, 'config_overrides': overrides})

    async def initialize(self, control):
        await control('prepare')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(self.agent.configuration(self.agent.model_name.split('/', 1)[1]))
            await self.environment.upload_file(path, '/tmp/hermes/config.yaml')
        result = await private_exec(self.environment, '/opt/hermes/.venv/bin/python -m integrations.n2a_hermes.control preflight', self.env, timeout_sec=90,
                                    pidfile='/tmp/n2a/hermes-process.json')
        if result.return_code:
            raise RuntimeError('N2A Hermes initialization failed: ' + (result.stderr or result.stdout or '')[-2500:])
        # The built-in adapter owns one native connection/session for this run.
        # Opening it does not submit input or consume an event.
        await self.agent.start_interaction(self.environment)
        await self.checkpoint(control)
        await control('ready')

    async def checkpoint(self, control):
        response = await self.agent._interaction_request(self.environment, 'checkpoint')
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'Native checkpoint failed'))
        await self._native_file(response['checkpoint'])
        await control('checkpoint')

    async def _native_file(self, native):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'native.json'
            path.write_text(json.dumps(native))
            await self.environment.upload_file(path, '/tmp/n2a/native-checkpoint.json')

    async def restore(self, command, control):
        response = await self.agent._interaction_request(self.environment, 'restore', checkpoint=command['native'])
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'Native restore failed'))
        await self._native_file(response['checkpoint'])
        return await control('restored')

    async def accept_failed_turn(self):
        """Keep the native history of a failed but committed turn and allow the next prompt.

        The worker refuses new prompts after any failed native result. Re-checkpointing and
        restoring that same checkpoint is a no-op rewind: it fails if the turn is still running
        or the history changed, otherwise it clears the refusal. No restore point is registered."""
        response = await self.agent._interaction_request(self.environment, 'checkpoint')
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'Native checkpoint failed'))
        restored = await self.agent._interaction_request(self.environment, 'restore', checkpoint=response['checkpoint'])
        if not restored.get('ok'):
            raise RuntimeError(restored.get('error', 'Native session could not continue'))

    def validate_resume(self):
        if not getattr(self.agent, '_native_session_id', None):
            raise RuntimeError('Hermes has no native session; refusing to lose conversation history')

    async def close(self, aborted):
        try:
            await self.agent.close_interaction(self.environment, aborted=aborted)
        except Exception:
            if not aborted:
                raise
            self.agent.logger.exception('Could not export the interrupted Hermes session')


class ACPConnector:
    """Reuse Harbor's native Codex/Claude ACP installers and connection settings."""
    def __init__(self, agent, environment):
        self.agent, self.environment = agent, environment

    def configure(self):
        if not self.agent.model_name:
            raise ValueError('Select a model')

    def mcp_servers(self):
        return [{'name': 'n2a', 'command': 'python', 'args': ['/app/integrations/n2a_acp/mcp.py'], 'env': []}]

    async def initialize(self, control):
        from harbor.agents.installed.persistent_acp import PersistentACP
        await control('prepare')
        self.session = PersistentACP(self.agent, self.environment)
        self.agent._persistent_acp = self.session
        await self.session.start(mcp_servers=self.mcp_servers())
        await control('ready')

    def validate_resume(self):
        if not self.session.session_id or self.session.closed:
            raise RuntimeError('ACP session unavailable; refusing to lose history')

    async def close(self, aborted):
        if hasattr(self, 'session'):
            await self.session.close(aborted=aborted)


class OpenClawConnector(ACPConnector):
    """Gateway owns the phone MCP server; official ACP owns the resident session."""
    def configure(self):
        super().configure()
        if not self.agent.model_name.startswith('openai/'):
            raise ValueError('N2A OpenClaw expects --model openai/<model>')
        model = self.agent.model_name.split('/', 1)[1]
        mode = self.agent._get_env('N2A_API_MODE') or 'responses'
        base = self.agent._get_env('OPENAI_BASE_URL') or 'https://api.openai.com/v1'
        if not self.agent._get_env('OPENAI_API_KEY'):
            raise ValueError('Configure OPENAI_API_KEY')
        config = {
            'models': {'mode': 'replace', 'catalogRefresh': {'enabled': False}, 'providers': {'openai': {
                'baseUrl': base, 'apiKey': '${OPENAI_API_KEY}',
                'api': 'openai-responses' if mode == 'responses' else 'openai-completions',
                'agentRuntime': {'id': 'openclaw'},
                'models': [{'id': model, 'name': model, 'reasoning': True, 'input': ['text'],
                            'contextWindow': 128000, 'maxTokens': 8192}],
            }}},
            'agents': {'defaults': {'heartbeat': {'every': '0m'},
                                    'skills': [], 'thinkingDefault': 'low', 'maxConcurrent': 1,
                                    'utilityModel': ''}},
            'cron': {'enabled': False},
            'memory': {'search': {'enabled': False}},
            'tools': {'allow': ['n2a__*'], 'codeMode': {'enabled': False}, 'toolSearch': False},
            'mcp': {'servers': {'n2a': {'command': 'python', 'args': ['/app/integrations/n2a_acp/mcp.py']}}},
            'plugins': {'allow': ['openai', 'harbor-observer'], 'slots': {'memory': 'none'}},
        }
        self.agent.options = self.agent.options.model_copy(update={'openclaw_config': config})

    def mcp_servers(self):
        # OpenClaw ACP rejects per-session MCP definitions; they live in Gateway config.
        return []


CONNECTORS = {'hermes': HermesConnector, 'codex': ACPConnector, 'claude-code': ACPConnector, 'openclaw': OpenClawConnector}


class N2ADriver(AgentTurnLoop, InteractionDriver):
    def configure(self):
        name = self.agent.name()
        if name not in CONNECTORS:
            raise ValueError(f'N2A has no native tool/lifecycle connector for {name}')
        self.connector = CONNECTORS[name](self.agent, self.environment)
        self.connector.configure()

    async def control(self, action, error=None):
        module = 'n2a_hermes' if self.agent.name() == 'hermes' else 'n2a_acp'
        command = f'python -m integrations.{module}.control ' + action
        if action == 'prepare':
            command = 'N2A_MODEL=' + shlex.quote(self.agent.model_name or '') + ' ' + command
        if error:
            command += ' --error ' + shlex.quote(error[:1800])
        # A control command includes session discovery plus multiple 30-second
        # RPCs (and a bounded ten-second poll). Do not kill it at 45 seconds
        # while an acknowledged lifecycle operation is still being returned.
        result = await self.environment.exec(command=command, timeout_sec=150)
        if result.return_code:
            raise RuntimeError(f'N2A {action} failed: ' + (result.stderr or result.stdout or '')[-2500:])
        for line in reversed((result.stdout or '').splitlines()):
            if line.startswith('N2A_CONTROL_RESULT='):
                return json.loads(line.split('=', 1)[1])
        raise RuntimeError(f'N2A {action} returned no result')
