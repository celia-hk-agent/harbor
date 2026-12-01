"""Persistent notification listener. Hermes runs in a killable child with per-run history."""
from __future__ import annotations
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

from n2a_protocol.client import N2AClient, N2ATransportError
from .prompt import notification_prompt, system_prompt
from .tools import ToolBridge
from .completion import execute_turn, failed_completion


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def append_trace(logs, record):
    record = {**record, 'realAt': int(time.time()*1000)}
    with (logs / 'tools.jsonl').open('a', encoding='utf-8') as output:
        output.write(json.dumps(record, ensure_ascii=False) + '\n')


def effective_system_prompt(agent):
    # Hermes appends ephemeral context at API time, deliberately outside its cache
    # and canonical conversation history (agent/turn_context.py).
    cached = getattr(agent, '_cached_system_prompt', None) or ''
    ephemeral = getattr(agent, 'ephemeral_system_prompt', None) or ''
    return (cached + '\n\n' + ephemeral).strip() if ephemeral else cached


def capture_initial_context(agent, settings):
    """Freeze the actual Hermes prompt before ready, without starting a model turn."""
    if getattr(agent, '_cached_system_prompt', None) is None:
        agent._cached_system_prompt = agent._build_system_prompt()
    prompt = effective_system_prompt(agent)
    context = {
        'version': 1, 'source': 'hermes.initialization', 'capturedAt': int(time.time()*1000),
        'runId': settings['runId'],
        'configuration': {k: settings[k] for k in ['model', 'baseUrl', 'apiMode', 'maxIterations', 'maxTokens', 'replyMode']},
        'hermesSystemPrompt': agent._cached_system_prompt,
        'taskSystemPrompt': agent.ephemeral_system_prompt,
        'systemPrompt': prompt, 'messages': [{'role': 'system', 'content': prompt}],
        'conversationHistory': [], 'tools': agent.tools,
    }
    path = Path(settings['logs']) / 'initial-context.json'
    temporary = path.with_suffix('.tmp')
    write_json(temporary, context)
    temporary.replace(path)
    return context


def child_main(pipe, settings):
    """Only this process imports Hermes and contacts the model provider."""
    agent = None
    try:
        from run_agent import AIAgent
        logs = Path(settings['logs'])
        def trace(record):
            append_trace(logs, record)
        client = N2AClient(settings['url'], settings['runId'], os.environ['N2A_AGENT_TOKEN'])
        bridge = ToolBridge(client, settings['replyMode'], trace)
        bridge.register()
        agent = AIAgent(model=settings['model'], base_url=settings['baseUrl'], api_key=os.environ['OPENAI_API_KEY'],
                        provider='openai-api', api_mode=settings['apiMode'], enabled_toolsets=['n2a'],
                        max_iterations=settings['maxIterations'], max_tokens=settings['maxTokens'],
                        ephemeral_system_prompt=settings['prompt'], quiet_mode=True,
                        skip_context_files=True, skip_memory=True, skip_background_review=True,
                        load_soul_identity=False, checkpoints_enabled=False,
                        session_id=settings['runId'], cwd=settings['contextDir'])
        visible = {t['function']['name'] for t in agent.tools}
        expected = set(bridge.tools)
        if visible != expected:
            raise RuntimeError(f'Hermes tool surface differs: missing={expected-visible}, extra={visible-expected}')
        write_json(logs / 'tools.json', agent.tools)
        capture_initial_context(agent, settings)
        pipe.send({'kind': 'ready', 'tools': sorted(visible)})
        history = []
        while True:
            request = pipe.recv()
            if request is None:
                break
            turn = request['turn']
            bridge.bind(turn['turnId'], (turn.get('input') or {}).get('id'))
            observation = notification_prompt(turn, request['phone'])
            model_input = observation if (turn.get('input') or {}).get('kind') == 'user_message' else json.loads(observation)
            trace({'type': 'input', 'turnId': turn['turnId'], 'eventId': turn['eventId'], 'input': model_input})
            write_json(logs / f"{turn['eventId']}-input.json", model_input)
            trace({'type': 'runtime', 'turnId': turn['turnId'], 'eventId': turn['eventId'],
                   'runtime': {'source': 'hermes.runtime', 'status': 'running'}})
            result, completion = execute_turn(agent, bridge, observation, history)
            full_prompt = effective_system_prompt(agent)
            if full_prompt:
                (logs / f"{turn['eventId']}-system.md").write_text(full_prompt, encoding='utf-8')
            history = result.get('messages', [])
            # Use the SDK's boundary against its final (possibly compacted) history.
            # Matching text alone could select an identical request from an old turn.
            index = result.get('current_turn_user_idx')
            if (type(index) is not int or not 0 <= index < len(history)
                    or not isinstance(history[index], dict) or history[index].get('role') != 'user'
                    or history[index].get('content') != observation):
                index = None
            result['n2aTurn'] = {'runId': turn['runId'], 'turnId': turn['turnId'], 'eventId': turn['eventId'],
                                 'userMessageIndex': index}
            write_json(logs / f"{turn['eventId']}-trajectory.json", result)
            pipe.send({'kind': 'result', 'runId': turn['runId'], 'turnId': turn['turnId'], 'completion': completion,
                       'apiCalls': result.get('api_calls', 0), 'finalResponse': result.get('final_response', '')})
    except BaseException as error:
        pipe.send({'kind': 'error', 'error': f'{type(error).__name__}: {error}'[:2000]})
    finally:
        if agent is not None:
            agent.close()
        pipe.close()


class HermesProcess:
    def __init__(self, settings):
        ctx = multiprocessing.get_context('spawn')
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=child_main, args=(child, settings))
        self.process.start()
        child.close()

    def receive(self, timeout):
        if not self.pipe.poll(max(0, timeout)):
            raise TimeoutError('Hermes process exceeded its time budget')
        try:
            result = self.pipe.recv()
        except EOFError as error:
            raise RuntimeError('Hermes process exited without a result') from error
        if result['kind'] == 'error':
            raise RuntimeError(result['error'])
        return result

    def stop(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(5)
        self.pipe.close()


def claim_turn_or_terminal(client):
    """Confirm a run closed between status read and claim; never retry a claim."""
    try:
        return client.call('agent.turn.next'), None
    except RuntimeError as error:
        if isinstance(error, N2ATransportError) or str(error) != 'Run is closed; create a new run to replay':
            raise
        # agent.turn.next ticks the service before checking run state. A final
        # silent event or actor completion can therefore close an idle run after
        # the preceding run.info. Confirm that exact terminal state independently.
        phase = client.call('run.info')['phase']
        if phase not in {'completed', 'timeout', 'failed'}:
            raise
        return None, phase


def run(args):
    if not os.environ.get('OPENAI_API_KEY') or not os.environ.get('N2A_AGENT_TOKEN'):
        raise ValueError('OPENAI_API_KEY and N2A_AGENT_TOKEN must be configured at runtime')
    model = args.model or os.environ.get('MODEL_NAME')
    base_url = args.base_url or os.environ.get('OPENAI_BASE_URL')
    if not model or not base_url:
        raise ValueError('Configure MODEL_NAME and OPENAI_BASE_URL')
    client = N2AClient(args.url, args.run, os.environ['N2A_AGENT_TOKEN'])
    if not client.run_id:
        client.run_id = client.request('/api/n2a/session')['runId']
    initialization = client.call('agent.context')
    context_dir, logs = args.context.resolve(), args.logs.resolve()
    context_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    for key, filename in [('user', 'USER.md'), ('memory', 'MEMORY.md')]:
        (context_dir / filename).write_text(initialization['context'][key], encoding='utf-8')
    prompt = system_prompt(initialization['context'], initialization['replyMode'])
    (logs / 'system-context.md').write_text(prompt, encoding='utf-8')
    # Fresh trial home: no host profile, learned memory, plugins or provider fallbacks.
    home = context_dir.parent / 'hermes-home'
    home.mkdir(exist_ok=True)
    os.environ['HERMES_HOME'] = str(home)
    (home / 'config.yaml').write_text('toolsets: [n2a]\ntools:\n  tool_search:\n    enabled: "off"\nmemory:\n  memory_enabled: false\n  user_profile_enabled: false\ncheckpoints:\n  enabled: false\n', encoding='utf-8')
    settings = {'url': args.url, 'runId': client.run_id, 'model': model, 'baseUrl': base_url,
                'replyMode': initialization['replyMode'], 'prompt': prompt, 'logs': str(logs),
                'contextDir': str(context_dir), 'maxIterations': args.max_iterations, 'maxTokens': args.max_tokens,
                'apiMode': 'codex_responses' if args.api_mode == 'responses' else 'chat_completions'}
    metadata = {k: settings[k] for k in ['model', 'baseUrl', 'apiMode', 'maxIterations', 'maxTokens']}
    metadata.update(agent='hermes', transport='http', history='per-run', completionMode='runtime',
                    hermesRevision=os.environ.get('N2A_HERMES_REVISION', 'unknown'))
    write_json(logs / 'run.json', {'runId': client.run_id, **metadata})
    worker = HermesProcess(settings)
    try:
        ready = worker.receive(90)
        if ready['kind'] != 'ready':
            raise RuntimeError('Expected Hermes readiness acknowledgement')
        if initialization['waitForAgent']:
            client.call('agent.ready', metadata=metadata)
        print(json.dumps({'kind': 'ready', 'runId': client.run_id, **metadata}), flush=True)
        while True:
            phase = client.call('run.info')['phase']
            if phase in {'completed', 'timeout', 'failed'}:
                print(json.dumps({'kind': 'run_finished', 'phase': phase}), flush=True)
                return 0 if phase == 'completed' else 1
            turn, terminal = claim_turn_or_terminal(client)
            if terminal:
                print(json.dumps({'kind': 'run_finished', 'phase': terminal}), flush=True)
                return 0 if terminal == 'completed' else 1
            if not turn:
                time.sleep(.25)
                continue
            try:
                phone = None if (turn.get('input') or {}).get('kind') == 'user_message' else client.call('system.info')
                worker.pipe.send({'turn': turn, 'phone': phone})
                budget = (turn['deadlineAt'] - time.time()*1000)/1000
                result = worker.receive(budget)
                if result.get('kind') != 'result' or result.get('runId') != turn['runId'] or result.get('turnId') != turn['turnId']:
                    raise RuntimeError('Hermes returned a result for an unexpected turn')
                completion = result['completion']
            except (TimeoutError, RuntimeError, OSError) as error:
                worker.stop()  # Stop model/tool writes before letting another event proceed.
                completion = failed_completion(error, 'timeout' if isinstance(error, TimeoutError) else 'failed')
                result = {'kind': 'worker_failure', 'completion': completion}
                worker = None
            write_json(logs / f"{turn['eventId']}-result.json", result)
            try:
                client.call('agent.turn.finish', completion)
            except RuntimeError as error:
                # Never display a successful terminal result that the service rejected.
                # A deadline may have closed this turn while the SDK was returning.
                if worker is not None:
                    worker.stop()
                    worker = None
                result['rejectedCompletion'] = completion
                if completion['outcome'] != 'failed':
                    completion = failed_completion('Completion rejected: ' + str(error))
                result['completion'] = completion
                try:
                    client.call('agent.turn.finish', completion)
                except RuntimeError as final_error:
                    result['finalizationError'] = str(final_error)[:1800]
                write_json(logs / f"{turn['eventId']}-result.json", result)
            append_trace(logs, {'type': 'runtime', 'turnId': turn['turnId'], 'eventId': turn['eventId'], 'runtime': completion['runtime']})
            append_trace(logs, {'type': 'result', 'turnId': turn['turnId'], 'eventId': turn['eventId'],
                                'completion': completion, 'apiCalls': result.get('apiCalls', 0)})
            print(json.dumps({'eventId': turn['eventId'], 'outcome': completion['outcome']}), flush=True)
            if worker is None:
                # A killed model loses in-process history; the failure is explicit, not a fresh success.
                return 1
    finally:
        if worker is not None:
            worker.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=os.environ.get('N2A_URL', 'http://127.0.0.1:3100'))
    parser.add_argument('--run', default=os.environ.get('N2A_RUN_ID'))
    parser.add_argument('--model')
    parser.add_argument('--base-url')
    parser.add_argument('--api-mode', choices=['responses', 'chat_completions'], default=os.environ.get('N2A_API_MODE', 'responses'))
    parser.add_argument('--context', type=Path, default=Path('/app/context'))
    parser.add_argument('--logs', type=Path, default=Path('/logs/agent/n2a'))
    parser.add_argument('--max-iterations', type=int, default=16)
    parser.add_argument('--max-tokens', type=int, default=4096)
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as error:
        print(f'N2A Hermes bridge failed: {type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
