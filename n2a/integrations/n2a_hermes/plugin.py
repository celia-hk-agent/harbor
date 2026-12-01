"""Native Hermes plugin: tools and lifecycle evidence, never scenario scheduling."""
import json
import os
from pathlib import Path

from n2a_protocol.client import N2AClient
from .completion import completion_from_result
from .runner import append_trace, write_json
from .tools import ToolBridge

RUNTIME = Path('/tmp/n2a/runtime.json')
TURN = Path('/tmp/n2a/turn.json')
LOGS = Path('/logs/agent/n2a')


def register(ctx):
    from .responses_compat import install
    install()
    settings = json.loads(RUNTIME.read_text())
    client = N2AClient(os.environ['N2A_URL'], settings['runId'], os.environ['N2A_AGENT_TOKEN'])
    bridge = ToolBridge(client, settings['replyMode'], lambda item: append_trace(LOGS, item))
    bridge.register(ctx)
    for index, offset in enumerate(range(0, len(settings['prompt']), 3500)):
        ctx.register_system_prompt_section(f'n2a.protocol.{index}', settings['prompt'][offset:offset+3500], max_chars=4000)
    state = {}

    def begin(user_message, session_id=None, **kwargs):
        turn = json.loads(TURN.read_text())
        if user_message != turn['observation']:
            raise RuntimeError('Hermes input differs from the claimed N2A turn')
        state.clear()
        state.update(turn=turn, sessionId=session_id, apiCalls=0)
        bridge.bind(turn['turnId'], turn['input']['id'])
        append_trace(LOGS, {'type': 'runtime', 'turnId': turn['turnId'], 'eventId': turn['eventId'],
                           'runtime': {'source': 'hermes.runtime', 'status': 'running'}})

    def response(assistant_response, conversation_history, **kwargs):
        if 'turn' in state:
            state.update(final=assistant_response, messages=conversation_history)

    def api_response(**kwargs):
        if 'turn' in state:
            state['apiCalls'] += 1

    def end(completed=None, failed=False, interrupted=False, turn_exit_reason=None, **kwargs):
        # CLI teardown also emits on_session_end without a runtime outcome.
        if completed is None or 'turn' not in state or state.get('ended'):
            return
        state['ended'] = True
        turn = state['turn']
        proposals = bridge.end_turn()
        messages = state.get('messages', [])
        boundary = next((i for i in range(len(messages)-1, -1, -1)
                         if messages[i].get('role') == 'user' and messages[i].get('content') == turn['observation']), None)
        result = {'completed': completed, 'failed': failed, 'interrupted': interrupted,
                  'partial': str(turn_exit_reason).startswith('partial'), 'turn_exit_reason': turn_exit_reason,
                  'final_response': state.get('final', ''), 'messages': messages, 'api_calls': state['apiCalls'],
                  'n2aTurn': {k: turn[k] for k in ('runId', 'turnId', 'eventId')}}
        result['n2aTurn']['userMessageIndex'] = boundary
        write_json(LOGS / f"{turn['eventId']}-trajectory.json", result)
        write_json(LOGS / f"{turn['eventId']}-result.json", {
            'kind': 'result', 'runId': turn['runId'], 'turnId': turn['turnId'],
            'sessionId': state['sessionId'], 'completion': completion_from_result(result, proposals),
            'apiCalls': state['apiCalls'], 'finalResponse': state.get('final', '')})

    ctx.register_hook('pre_llm_call', begin)
    ctx.register_hook('post_llm_call', response)
    ctx.register_hook('post_api_request', api_response)
    ctx.register_hook('on_session_end', end)
