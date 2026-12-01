"""Minimal stdio MCP server exposing only the N2A tool allowlist."""
import fcntl
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from n2a_protocol.client import N2AClient
from integrations.n2a_hermes.plugin import LOGS, RUNTIME, TURN
from integrations.n2a_hermes.runner import append_trace
from integrations.n2a_hermes.tools import ToolBridge, native_catalog

DIRECTORY = Path('/tmp/harbor-acp')


def call_tool(name, arguments):
    # The worker closes this gate only after in-flight HTTP calls have drained.
    with (DIRECTORY / 'tools.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        active = json.loads((DIRECTORY / 'active.json').read_text())
        turn = json.loads(TURN.read_text())
        if active.get('text') != turn['observation']:
            raise ValueError('No matching active N2A input')
        settings = json.loads(RUNTIME.read_text())
        access = json.loads((RUNTIME.parent / 'mcp-access.json').read_text())
        api = N2AClient(access['url'], settings['runId'], access['token'])
        bridge = ToolBridge(api, settings['replyMode'], lambda item: append_trace(LOGS, {**item, 'eventId': turn['eventId']}))
        bridge.bind(turn['turnId'], turn['input']['id'])
        try:
            return bridge.call(name, arguments)
        finally:
            bridge.end_turn()


def dispatch(request):
    method, params = request.get('method'), request.get('params') or {}
    if method == 'initialize':
        return {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}},
                'serverInfo': {'name': 'n2a', 'version': '1.0.0'}}
    if method == 'ping':
        return {}
    if method == 'tools/list':
        settings = json.loads(RUNTIME.read_text())
        return {'tools': [{'name': t['name'], 'description': t['description'], 'inputSchema': t['parameters']}
                          for t in native_catalog(settings['replyMode'])]}
    if method == 'tools/call':
        try:
            text = call_tool(params.get('name'), params.get('arguments', {}))
            return {'content': [{'type': 'text', 'text': text}], 'isError': not json.loads(text)['ok']}
        except Exception as exc:
            return {'content': [{'type': 'text', 'text': str(exc)}], 'isError': True}
    raise ValueError('Unsupported MCP method')


def main():
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            if 'id' not in request:
                continue
            response = {'jsonrpc': '2.0', 'id': request['id'], 'result': dispatch(request)}
        except Exception as exc:
            response = {'jsonrpc': '2.0', 'id': request.get('id'), 'error': {'code': -32602, 'message': str(exc)}}
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
