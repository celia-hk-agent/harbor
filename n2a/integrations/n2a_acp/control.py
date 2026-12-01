"""Shared event control; native ACP receipts supply the completion boundary."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from integrations.n2a_hermes import control as common
from integrations.n2a_hermes.plugin import LOGS, RUNTIME, TURN
from integrations.n2a_hermes.prompt import system_prompt
from integrations.n2a_hermes.runner import append_trace, write_json
from integrations.n2a_hermes.tools import native_catalog
from integrations.n2a_acp.native_context import read_native_context


def capture_native_context():
    """Save later native evidence separately from the frozen readiness snapshot."""
    try:
        engine = os.environ.get('N2A_ENGINE', '')
        live_sessions = Path('/installed-agent/codex-acp-home/sessions')
        sessions = live_sessions if engine == 'codex' and live_sessions.is_dir() else None
        evidence = read_native_context(LOGS.parent, engine, sessions)
        if evidence and not (LOGS / 'native-context.json').exists():
            temporary = LOGS / 'native-context.tmp'
            write_json(temporary, {**evidence, 'capturedAt': int(time.time()*1000)})
            temporary.replace(LOGS / 'native-context.json')
    except (OSError, ValueError):
        pass  # Optional observability must not change the turn completion boundary.


def prepare():
    api = common.client()
    initialization = api.call('agent.context')
    prompt = system_prompt(initialization['context'], initialization['replyMode'])
    settings = {'runId': api.run_id, 'replyMode': initialization['replyMode'], 'prompt': prompt,
                'agent': os.environ['N2A_ENGINE']}
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    access = RUNTIME.parent / 'mcp-access.json'
    access.touch(mode=0o600)
    access.write_text(json.dumps({'url': os.environ['N2A_URL'], 'token': os.environ['N2A_AGENT_TOKEN']}))
    write_json(RUNTIME, settings)
    (LOGS / 'system-context.md').write_text(prompt)
    # Native project instructions are loaded once when ACP creates its session.
    Path('/app/AGENTS.md').write_text(prompt)
    Path('/app/CLAUDE.md').write_text(prompt)
    tools = [{'type': 'function', 'function': {k: t[k] for k in ['name', 'description', 'parameters']}}
             for t in native_catalog(settings['replyMode'])]
    metadata = {'agent': settings['agent'], 'model': os.environ.get('N2A_MODEL'),
                'completionMode': 'runtime', 'history': 'native-session', 'agentTransport': 'openclaw-gateway-acp' if settings['agent'] == 'openclaw' else 'persistent-acp', 'transport': 'mcp-stdio'}
    write_json(LOGS / 'tools.json', tools)
    write_json(LOGS / 'run.json', {'runId': api.run_id, **metadata})
    write_json(LOGS / 'initial-context.json', {
        'version': 1, 'source': 'acp.initialization', 'capturedAt': int(time.time()*1000), 'runId': api.run_id,
        'configuration': metadata, 'taskSystemPrompt': prompt, 'systemPrompt': prompt,
        'systemPromptScope': 'Task instructions only; vendor base prompt is not exposed by ACP.',
        'messages': [], 'conversationHistory': [], 'tools': tools})
    return {'runId': api.run_id}


def result_from_acp(turn, native):
    if native.get('text') != turn['observation'] or not native.get('id') or not native.get('sessionId'):
        raise ValueError('ACP receipt does not match the admitted input')
    parts = []
    for update in native.get('updates', []):
        if update.get('sessionUpdate') == 'tool_call':
            parts = []  # Interim commentary remains in the activity timeline.
        elif update.get('sessionUpdate') == 'agent_message_chunk':
            parts.append(update.get('content', {}).get('text', ''))
    final = ''.join(parts)
    normal = native.get('ok') is True and native.get('stopReason') == 'end_turn'
    completion = {'outcome': 'completed' if normal else 'failed', 'summary': ((final or 'Agent completed this turn.') if normal else 'Agent turn did not complete normally: ' + str(native.get('stopReason') or native.get('error')))[:2000],
                  'finalResponse': final[:20000], 'runtime': {'source': 'acp.runtime',
                  'status': 'completed' if normal else 'failed', 'completed': normal,
                  'reason': native.get('stopReason') or native.get('error', 'missing_completion'),
                  'sessionId': native['sessionId'], 'requestId': native['id']}}
    return {'kind': 'result', 'runId': turn['runId'], 'turnId': turn['turnId'],
            'sessionId': native['sessionId'], 'completion': completion, 'finalResponse': final}


def finish(error=None):
    if not error:
        turn = json.loads(TURN.read_text())
        native = json.loads(Path('/logs/agent/acp-result.json').read_text())
        result = result_from_acp(turn, native)
        write_json(LOGS / f"{turn['eventId']}-result.json", result)
        write_json(LOGS / f"{turn['eventId']}-acp.json", {**native, 'n2aTurn': {k: turn[k] for k in ('runId', 'turnId', 'eventId')}})
    if error:
        turn = json.loads(TURN.read_text())
        completion = common.failed_completion(error)
        completion['runtime']['source'] = 'acp.runtime'
        write_json(LOGS / f"{turn['eventId']}-result.json", {
            'kind': 'runtime_failure', 'runId': turn['runId'], 'turnId': turn['turnId'], 'completion': completion})
    capture_native_context()
    return common.finish()


def next_turn():
    result = common.next_turn()
    if 'turn' in result:
        Path('/logs/agent/acp-result.json').unlink(missing_ok=True)
        turn = result['turn']
        append_trace(LOGS, {'type': 'runtime', 'turnId': turn['turnId'], 'eventId': turn['eventId'],
                           'runtime': {'source': 'acp.runtime', 'status': 'running'}})
    return result


def stop():
    worker = Path('/tmp/harbor-acp/worker.py')
    if worker.exists():
        subprocess.run(['python', str(worker), 'stop', str(worker.parent)], check=True, timeout=12)
    capture_native_context()
    return {'stopped': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'ready', 'next', 'finish', 'stop'])
    parser.add_argument('--error')
    args = parser.parse_args()
    result = finish(args.error) if args.action == 'finish' else {
        'prepare': prepare, 'ready': common.ready, 'next': next_turn, 'stop': stop}[args.action]()
    print('N2A_CONTROL_RESULT=' + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
