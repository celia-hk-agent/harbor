"""Container-side N2A RPC relay and native Hermes initialization checks."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import time
import uuid

from n2a_protocol.client import N2AClient, N2ATransportError
from .completion import failed_completion, provider_failure, PROVIDER_LOG
from .plugin import LOGS, RUNTIME, TURN
from .prompt import notification_prompt, system_prompt
from .runner import append_trace, write_json
from .tools import native_catalog as catalog

PIDFILE = Path('/tmp/n2a/hermes-process.json')


def client():
    api = N2AClient(os.environ['N2A_URL'], token=os.environ['N2A_AGENT_TOKEN'])
    api.run_id = api.request('/api/n2a/session')['runId']
    return api


def prepare():
    api = client()
    initialization = api.call('agent.context')
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    settings = {'runId': api.run_id, 'replyMode': initialization['replyMode'],
                'prompt': system_prompt(initialization['context'], initialization['replyMode'])}
    write_json(RUNTIME, settings)
    (LOGS / 'system-context.md').write_text(settings['prompt'])
    plugin = Path('/tmp/hermes/plugins/n2a')
    plugin.mkdir(parents=True, exist_ok=True)
    # JSON is a YAML subset; the HTTP relay only needs the standard library.
    (plugin / 'plugin.yaml').write_text(json.dumps({
        'name': 'n2a', 'version': '1.0.0', 'description': 'Native N2A phone tools and turn evidence',
        'provides_tools': [t['name'] for t in catalog(settings['replyMode'])],
        'provides_hooks': ['pre_llm_call', 'post_llm_call', 'post_api_request', 'on_session_end']}))
    (plugin / '__init__.py').write_text('from integrations.n2a_hermes.plugin import register\n')
    return {'runId': api.run_id}


def preflight():
    # Same native SDK used by Hermes's finite CLI path, with the same provider
    # resolver, configuration and plugin discovery. No conversation/model call.
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent
    cfg = load_config()
    model = cfg['model']['default'] if isinstance(cfg['model'], dict) else cfg['model']
    route = resolve_runtime_provider(requested='openai-api', target_model=model)
    agent = AIAgent(model=model, provider=route['provider'], requested_provider=route.get('requested_provider'),
                    api_key=route['api_key'], base_url=route['base_url'], api_mode=route['api_mode'],
                    enabled_toolsets=['n2a'], quiet_mode=True, platform='cli', skip_context_files=True, skip_memory=True)
    try:
        settings = json.loads(RUNTIME.read_text())
        names = {t['function']['name'] for t in agent.tools}
        expected = {t['name'] for t in catalog(settings['replyMode'])}
        if names != expected:
            raise RuntimeError(f'N2A tool initialization failed: missing={expected-names}, extra={names-expected}')
        prompt = agent._build_system_prompt()
        # Sections are bounded by Hermes: reject truncation instead of silently
        # dropping task policy or background context.
        if any(settings['prompt'][offset:offset+3500] not in prompt for offset in range(0, len(settings['prompt']), 3500)):
            raise RuntimeError('Hermes did not load the complete N2A system context')
        metadata = {'agent': 'hermes', 'adapter': 'harbor.agents.installed.hermes:Hermes',
                    'model': model, 'apiMode': route['api_mode'], 'history': 'native-session',
                    'completionMode': 'runtime', 'transport': 'http',
                    'agentTransport': 'persistent-native-websocket',
                    'hermesRevision': os.environ.get('N2A_HERMES_REVISION')}
        write_json(LOGS / 'tools.json', agent.tools)
        write_json(LOGS / 'initial-context.json', {
            'version': 1, 'source': 'hermes.initialization', 'runId': settings['runId'],
            'configuration': metadata, 'hermesSystemPrompt': prompt, 'taskSystemPrompt': settings['prompt'],
            'systemPrompt': prompt, 'messages': [{'role': 'system', 'content': prompt}],
            'conversationHistory': [], 'tools': agent.tools})
        write_json(LOGS / 'run.json', {'runId': settings['runId'], **metadata})
        return metadata
    finally:
        agent.close()


def ready():
    metadata = json.loads((LOGS / 'run.json').read_text())
    client().call('agent.ready', metadata=metadata)
    return {'ready': True}


def warm():
    # The owner health endpoint can be ready before its lazily imported WebSocket
    # handler. Warm the authenticated transport without creating a session or
    # submitting input, so a first-handshake timeout cannot consume an event.
    from hermes_cli.gateway_client import connect_gateway, GatewayClientError

    async def connect():
        deadline = time.monotonic() + 60
        attempts = 0
        while True:
            attempts += 1
            try:
                async with connect_gateway() as owner:
                    frame = await asyncio.wait_for(owner.events.get(), timeout=20)
                    if isinstance(frame, Exception):
                        raise frame
                    if frame.get('params', {}).get('type') != 'gateway.ready':
                        raise GatewayClientError('Expected the native gateway ready frame')
                    return {'transportReady': True, 'attempts': attempts}
            except (GatewayClientError, OSError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(.5)

    return asyncio.run(connect())


def claim_turn(api):
    request_id = uuid.uuid4().hex
    try:
        return api.call('agent.turn.next', {'requestId': request_id})
    except (OSError, N2ATransportError) as error:
        deadline = time.monotonic() + 15
        previous_timeout = api.timeout
        api.timeout = min(previous_timeout, 5)
        try:
            while time.monotonic() < deadline:
                try:
                    recovered = api.call('agent.turn.recover', {'requestId': request_id})
                    if recovered:
                        return recovered
                except (OSError, N2ATransportError):
                    pass
                time.sleep(.5)
        finally:
            api.timeout = previous_timeout
        raise RuntimeError('Turn claim outcome could not be recovered; no claim or action was replayed') from error


def next_turn():
    api = client()
    until = time.monotonic() + 10
    while time.monotonic() < until:
        phase = api.call('run.info')['phase']
        if phase in {'completed', 'timeout', 'failed'}:
            return {'phase': phase}
        try:
            turn = claim_turn(api)
        except RuntimeError:
            # The user can end free interaction between run.info and claiming
            # an input. Re-read terminal state; never retry a write or a turn.
            phase = api.call('run.info')['phase']
            if phase in {'completed', 'timeout', 'failed'}:
                return {'phase': phase}
            raise
        if turn:
            if 'runtimeCommand' in turn:
                write_json(Path('/tmp/n2a/rollback-command.json'), turn['runtimeCommand'])
                return {'rollback': turn['runtimeCommand']}
            phone = None if turn['input']['kind'] == 'user_message' else api.call('system.info')
            turn['observation'] = notification_prompt(turn, phone)
            turn['providerLogOffset'] = PROVIDER_LOG.stat().st_size if PROVIDER_LOG.exists() else 0
            write_json(TURN, turn)
            observation = turn['observation'] if turn['input']['kind'] == 'user_message' else json.loads(turn['observation'])
            write_json(LOGS / f"{turn['eventId']}-input.json", observation)
            append_trace(LOGS, {'type': 'input', 'turnId': turn['turnId'], 'eventId': turn['eventId'], 'input': observation})
            # Never let a missing result reuse evidence from another invocation.
            (LOGS / f"{turn['eventId']}-result.json").unlink(missing_ok=True)
            Path('/logs/agent/hermes-usage.json').unlink(missing_ok=True)
            return {'turn': turn}
        time.sleep(.25)
    return {'waiting': True}


def finish(error=None):
    turn = json.loads(TURN.read_text())
    path = LOGS / f"{turn['eventId']}-result.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    if (result.get('runId'), result.get('turnId')) != (turn['runId'], turn['turnId']):
        error = error or 'Hermes exited without matching runtime completion evidence'
    if error:
        result = {'kind': 'runtime_failure', 'runId': turn['runId'], 'turnId': turn['turnId'], 'completion': failed_completion(error)}
    completion = result['completion']
    if completion['outcome'] != 'completed':
        provider = provider_failure(turn.get('providerLogOffset', 0))
        if provider:
            completion['runtime']['providerError'] = provider
            completion['summary'] = f"Model provider HTTP {provider['httpStatus']}; bounded retry budget exhausted."
    api = client()
    api.turn_id = turn['turnId']
    try:
        api.call('agent.turn.finish', completion)
    except RuntimeError as exc:
        result['rejectedCompletion'] = completion
        provider = completion.get('runtime', {}).get('providerError')
        completion = result['completion'] = failed_completion('Completion rejected: ' + str(exc))
        if provider:
            completion['runtime']['providerError'] = provider
        write_json(path, result)
        raise
    write_json(path, result)
    append_trace(LOGS, {'type': 'runtime', 'turnId': turn['turnId'], 'eventId': turn['eventId'], 'runtime': completion['runtime']})
    append_trace(LOGS, {'type': 'result', 'turnId': turn['turnId'], 'eventId': turn['eventId'], 'completion': completion,
                       **({'apiCalls': result['apiCalls']} if type(result.get('apiCalls')) is int else {})})
    TURN.unlink()
    return result


def stop():
    # Current Hermes CLI can launch a detached, profile-local session owner.
    # Stop that owner and its workers too, not just the CLI client process group.
    # This home belongs only to this trial; never inspect or signal host processes.
    processes = {}
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit() or int(directory.name) in {1, os.getpid()}:
            continue
        try:
            if b'HERMES_HOME=/tmp/hermes' in (directory/'environ').read_bytes().split(b'\0'):
                processes[int(directory.name)] = (directory/'stat').read_text().split()[21]
        except (OSError, IndexError):
            continue
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, start in processes.items():
            try:
                stat = Path(f'/proc/{pid}/stat').read_text().split()
                if stat[21] == start and stat[2] != 'Z':
                    os.kill(pid, sig)
            except (OSError, IndexError):
                pass
        if sig == signal.SIGTERM and processes:
            time.sleep(.5)
    deadline = time.monotonic() + 3
    while True:
        live = []
        for pid, start in processes.items():
            try:
                stat = Path(f'/proc/{pid}/stat').read_text().split()
                if stat[21] == start and stat[2] != 'Z':
                    live.append(pid)
            except (OSError, IndexError):
                pass
        if not live:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Hermes processes did not stop; refusing to finalize the active turn')
        time.sleep(.05)
    PIDFILE.unlink(missing_ok=True)
    return {'stopped': True}


def checkpoint():
    native = json.loads(Path('/tmp/n2a/native-checkpoint.json').read_text())
    return client().call('agent.runtime.checkpoint', {'native': native})


def restore_finished(error=None):
    import shutil
    command = json.loads(Path('/tmp/n2a/rollback-command.json').read_text())
    api = client()
    if error:
        return api.call('agent.runtime.restore_failed', {'id': command['id'], 'error': error})
    native = json.loads(Path('/tmp/n2a/native-checkpoint.json').read_text())
    archive = LOGS / 'rollback-history' / command['id']
    archive.mkdir(parents=True, exist_ok=True)
    for path in LOGS.iterdir():
        if path.is_file() and not (archive / path.name).exists():
            shutil.copy2(path, archive / path.name)
    keep = set(command['keepTurnIds'])
    trace = LOGS / 'tools.jsonl'
    if trace.exists():
        retained = [line for line in trace.read_text().splitlines()
                    if not json.loads(line).get('turnId') or json.loads(line)['turnId'] in keep]
        temporary = trace.with_suffix('.tmp')
        temporary.write_text('\n'.join(retained) + ('\n' if retained else ''))
        temporary.replace(trace)
    events = set(command['keepEventIds'])
    for suffix in ('-trajectory.json', '-result.json', '-input.json', '-system.md'):
        for path in LOGS.glob('*' + suffix):
            if path.name[:-len(suffix)] not in events:
                path.unlink()  # Original is retained in the rollback archive above.
    TURN.unlink(missing_ok=True)
    return api.call('agent.runtime.restored', {'id': command['id'], 'native': native})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'preflight', 'warm', 'ready', 'next', 'finish', 'stop', 'checkpoint', 'restored', 'restore_failed'])
    parser.add_argument('--error')
    args = parser.parse_args()
    result = finish(args.error) if args.action == 'finish' else restore_finished(args.error) if args.action in {'restored', 'restore_failed'} else {
        'prepare': prepare, 'preflight': preflight, 'warm': warm, 'ready': ready, 'next': next_turn, 'stop': stop, 'checkpoint': checkpoint}[args.action]()
    print('N2A_CONTROL_RESULT=' + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
