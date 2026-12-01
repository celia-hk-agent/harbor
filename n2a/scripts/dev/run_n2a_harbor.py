"""Launch Harbor without putting provider credentials in argv, task files or job config."""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.dev.docker_image import ensure_local_image

AGENTS = {name: name for name in ('hermes', 'codex', 'claude-code', 'openclaw')}
SIM_USER = ('N2A_SIM_USER_PROTOCOL', 'N2A_SIM_USER_MODEL', 'N2A_SIM_USER_BASE_URL', 'N2A_SIM_USER_API_KEY')
JUDGE = ('N2A_JUDGE_PROTOCOL', 'N2A_JUDGE_MODEL', 'N2A_JUDGE_BASE_URL', 'N2A_JUDGE_API_KEY')
NPC = ('N2A_NPC_PROTOCOL', 'N2A_NPC_MODEL', 'N2A_NPC_BASE_URL', 'N2A_NPC_API_KEY')
SCHEDULER = ('N2A_SCHEDULER_PROTOCOL', 'N2A_SCHEDULER_MODEL', 'N2A_SCHEDULER_BASE_URL', 'N2A_SCHEDULER_API_KEY')
SETTINGS = {'MODEL_NAME', 'OPENAI_BASE_URL', 'OPENAI_API_KEY', 'CODEX_MODEL', 'OPENCLAW_MODEL', 'CLAUDE_MODEL', 'ANTHROPIC_BASE_URL', 'ANTHROPIC_API_KEY', 'DEEPSEEK_API_KEY', 'DEEPSEEK_BASE_URL', *SIM_USER, *JUDGE, *NPC, *SCHEDULER}

# Header names for gateways that route/prompt-cache by a stable session id (OpenCode Go: x-opencode-session).
SESSION_HEADERS = ('N2A_NPC_SESSION_HEADER', 'N2A_SCHEDULER_SESSION_HEADER')
# Claude output_config.effort for EventScheduleAgent (protocol anthropic); no fallback, unset sends nothing.
SCHEDULER_EFFORT = 'N2A_SCHEDULER_EFFORT'
# Hermes agent.reasoning_effort; unset uses the connector default (low).
HERMES_EFFORT = 'N2A_HERMES_REASONING_EFFORT'
SETTINGS.update({'N2A_CONTAINER_PROXY', HERMES_EFFORT, 'N2A_NPC_BASE_URL', 'N2A_NPC_API_KEY', 'N2A_NPC_MODEL', 'N2A_VISION_MODEL', *SESSION_HEADERS, SCHEDULER_EFFORT,
                 'N2A_SPEECH_BASE_URL', 'N2A_SPEECH_API_KEY', 'N2A_STT_MODEL', 'N2A_TTS_MODEL'})

def verify_exported_runtime(manifest):
    for image in manifest.get('cachedImages', {}).values():
        def validate_cached(details):
            if details['Id'] != image['id']:
                raise ValueError('Cached image changed after task export; export a new task')
        ensure_local_image(image['image'], validate_cached)
    if manifest.get('hermesRuntimeImage'):
        def validate(details):
            if details['Id'] != manifest['hermesRuntimeImageId']:
                raise ValueError('The Hermes runtime image changed after task export; export a new task')
        ensure_local_image(manifest['hermesRuntimeImage'], validate)


def read_settings(path, validate=True):
    # An explicit file is the provider configuration; do not mix in another app's credentials.
    values = {} if path else {key: os.environ[key] for key in SETTINGS if os.environ.get(key)}
    if path:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.removeprefix('export ').split('=', 1)
            key = key.strip()
            if key not in SETTINGS:
                continue
            value = value.strip()
            if value[:1] in {'"', "'"} and value[-1:] == value[:1]:
                value = value[1:-1]
            values.setdefault(key, value)
    if os.environ.get('N2A_CONTAINER_PROXY'):
        values.setdefault('N2A_CONTAINER_PROXY',os.environ['N2A_CONTAINER_PROXY'])
    if validate and not all(values.get(k) for k in ['MODEL_NAME', 'OPENAI_BASE_URL', 'OPENAI_API_KEY']):
        raise ValueError('Configure MODEL_NAME, OPENAI_BASE_URL and OPENAI_API_KEY')
    return values


def simulated_user_env(manifest, settings, api_mode, script_planner='service'):
    """Credentials for the private N2A sidecar; docker compose interpolates them at runtime."""
    if not any(manifest.get(key) for key in ('simulatedUser', 'judge', 'npcs', 'script')):
        return {}
    values = {'N2A_SIM_USER_PROTOCOL': settings.get('N2A_SIM_USER_PROTOCOL') or ('chat' if api_mode == 'chat_completions' else 'responses'),
              'N2A_SIM_USER_MODEL': settings.get('N2A_SIM_USER_MODEL') or settings.get('MODEL_NAME', ''),
              'N2A_SIM_USER_BASE_URL': settings.get('N2A_SIM_USER_BASE_URL') or settings.get('OPENAI_BASE_URL', ''),
              'N2A_SIM_USER_API_KEY': settings.get('N2A_SIM_USER_API_KEY') or settings.get('OPENAI_API_KEY', '')}
    if values['N2A_SIM_USER_PROTOCOL'] != 'scripted' and not all(values.values()):
        raise ValueError('This task has a simulated user, judge, NPCs or a dynamic script: configure N2A_SIM_USER_MODEL/BASE_URL/API_KEY or MODEL_NAME/OPENAI_BASE_URL/OPENAI_API_KEY')
    if manifest.get('judge'):
        # The judge uses the simulated user's model unless N2A_JUDGE_* overrides it.
        values.update({key: settings[key] for key in JUDGE if settings.get(key)})
    if manifest.get('npcs'):
        # NPCs likewise use the simulated user's model unless N2A_NPC_* overrides it.
        values.update({key: settings[key] for key in NPC if settings.get(key)})
    if manifest.get('script'):
        # Script people use the same resolved world-model chain as the planner.
        # Otherwise the ordinary phone NPC fallback below silently chooses luna,
        # even when a usable simulated-user model was explicitly configured.
        values.update({key: settings.get(key) or values[key.replace('N2A_NPC_', 'N2A_SIM_USER_')] for key in NPC})
        # EventScheduleAgent uses the resolved simulated-user model unless N2A_SCHEDULER_* overrides it.
        values.update({key: settings.get(key) or values[key.replace('N2A_SCHEDULER_', 'N2A_SIM_USER_')] for key in SCHEDULER})
        if settings.get(SCHEDULER_EFFORT):
            values[SCHEDULER_EFFORT] = settings[SCHEDULER_EFFORT]
        if script_planner == 'external':
            # A host worker claims plans over the API; N2A_PLANNER_TOKEN reaches Compose from the launcher's environment.
            values['N2A_SCHEDULER_PROTOCOL'] = 'external'
    if manifest.get('npcs') or manifest.get('script'):
        values.update({key: settings[key] for key in SESSION_HEADERS if settings.get(key)})
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--harbor', type=Path, default=Path(shutil.which('harbor') or ROOT.parent / 'harbor/.venv/bin/harbor'))
    parser.add_argument('--job-name', required=True)
    parser.add_argument('--agent', choices=AGENTS, default='hermes')
    parser.add_argument('--model', help='Override MODEL_NAME for this experiment only')
    parser.add_argument('--keep', action='store_true', help='Keep trial containers after completion for manual UI inspection')
    parser.add_argument('--jobs-dir', type=Path, default=ROOT / 'runs/harbor-jobs')
    parser.add_argument('--api-mode', choices=['responses', 'chat_completions'], default='responses')
    parser.add_argument('--script-planner', choices=['service', 'external'], default='service',
                        help='external: EventScheduleAgent runs as a host worker; needs N2A_PLANNER_TOKEN in the environment')
    args = parser.parse_args()
    if args.script_planner == 'external' and not os.environ.get('N2A_PLANNER_TOKEN'):
        raise ValueError('--script-planner external requires N2A_PLANNER_TOKEN in the environment')
    manifest = json.loads((args.task / 'export-manifest.json').read_text())
    verify_exported_runtime(manifest)
    if manifest.get('engine', args.agent) != args.agent:
        raise ValueError('Agent differs from exported engine; export a new task')
    settings = read_settings(args.env_file, validate=False)
    simulated_user = simulated_user_env(manifest, settings, args.api_mode, args.script_planner)
    default_key = {'codex': 'CODEX_MODEL', 'claude-code': 'CLAUDE_MODEL', 'openclaw': 'OPENCLAW_MODEL'}.get(args.agent, 'MODEL_NAME')
    settings['MODEL_NAME'] = settings.get(default_key) or ('claude-sonnet-4-6' if args.agent == 'claude-code' else settings.get('MODEL_NAME', 'gpt-5.6-sol'))
    if args.model is not None:
        if not args.model.strip():
            raise ValueError('Model must not be empty')
        settings['MODEL_NAME'] = args.model
    from scripts.dev.model_provider import resolve_provider
    settings = resolve_provider(settings, args.agent, settings['MODEL_NAME'])
    inherited = dict(os.environ)
    if args.env_file:
        for key in SETTINGS | {'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN', 'CLAUDE_FORCE_OAUTH', 'CLAUDE_CODE_USE_BEDROCK', 'AWS_BEARER_TOKEN_BEDROCK', 'CLAUDE_CODE_USE_VERTEX', 'ANTHROPIC_MODEL'}:
            inherited.pop(key, None)
    env = {**inherited, **settings, 'N2A_API_MODE': args.api_mode, 'PYTHONPATH': str(ROOT) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')}
    if args.agent == 'claude-code':
        env['ANTHROPIC_API_KEY'] = settings.get('ANTHROPIC_API_KEY') or settings.get('OPENAI_API_KEY', '')
        env['ANTHROPIC_BASE_URL'] = settings.get('ANTHROPIC_BASE_URL') or settings.get('OPENAI_BASE_URL', '').rstrip('/').removesuffix('/v1')
        if not env['ANTHROPIC_API_KEY']:
            raise ValueError('Configure ANTHROPIC_API_KEY or OPENAI_API_KEY')
    elif not settings.get('OPENAI_API_KEY'):
        raise ValueError('Configure OPENAI_API_KEY')
    provider = 'anthropic' if args.agent == 'claude-code' else 'openai'
    model = settings['MODEL_NAME'].removeprefix(provider + '/')
    env['N2A_MODEL'] = model
    if not manifest.get('npcs'):
        env['N2A_NPC_MODEL'] = (settings.get('N2A_NPC_MODEL') or '').strip() or 'gpt-5.6-luna'
        env['N2A_NPC_BASE_URL'] = settings.get('N2A_NPC_BASE_URL') or settings.get('OPENAI_BASE_URL', '')
        env['N2A_NPC_API_KEY'] = settings.get('N2A_NPC_API_KEY') or settings.get('OPENAI_API_KEY', '')
        if manifest.get('script') and settings.get('N2A_NPC_PROTOCOL'):
            env['N2A_NPC_PROTOCOL'] = settings['N2A_NPC_PROTOCOL']  # Script NPCs accept `chat` as well as responses.
    # The owner model is fixed by the env file, independent of the Agent under test.
    env.update(simulated_user)
    env['N2A_BRIDGE_TIMEOUT_SEC'] = str(manifest.get('agentTimeoutSec', 420))
    command = [str(args.harbor.resolve()), 'run', '--path', str(args.task.resolve()),
               '--agent', AGENTS[args.agent], '--model', model if args.agent == 'claude-code' else provider + '/' + model,
               '--jobs-dir', str(args.jobs_dir.resolve()), '--job-name', args.job_name]
    if args.keep:
        command += ['--no-delete', '--ek', 'keep_containers=true']
    print(f"Starting {args.agent} with {settings['MODEL_NAME']}; task={args.task.name}", flush=True)
    status = subprocess.call(command, env=env, cwd=ROOT)
    if status:
        return status
    result_path = args.jobs_dir.resolve() / args.job_name / 'result.json'
    result = json.loads(result_path.read_text())
    stats = result['stats']
    if stats.get('n_errored_trials') or stats.get('n_cancelled_trials') or stats.get('n_completed_trials', 0) < result['n_total_trials']:
        print(f'Harbor trial did not complete successfully; inspect {result_path}', file=sys.stderr)
        return 1
    # A legitimate evaluation score of zero is not a harness process error.
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
