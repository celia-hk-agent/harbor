"""Project recorded native instructions, never reconstruct them from source code."""
from __future__ import annotations

import json
from pathlib import Path
import re


def read_object(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def records(path):
    try:
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue  # A live log may end with an incomplete record.
                if isinstance(value, dict):
                    yield value
    except (OSError, UnicodeError):
        return


def text_blocks(content):
    if isinstance(content, str):
        return [content] if content else []
    if not isinstance(content, list):
        return []
    return [block['text'] for block in content if isinstance(block, dict)
            and block.get('type') in ('text', 'input_text')
            and isinstance(block.get('text'), str) and block['text']]


def codex_context(path, session_id):
    metadata, sections = None, []
    for record in records(path):
        payload = record.get('payload')
        if not isinstance(payload, dict):
            continue
        if record.get('type') == 'session_meta':
            if (payload.get('session_id') or payload.get('id')) != session_id:
                return None
            base = payload.get('base_instructions')
            if not isinstance(base, dict) or not isinstance(base.get('text'), str) or not base['text']:
                return None
            metadata = {'source': 'codex.session_meta', 'recordedAt': record.get('timestamp'),
                        'agentVersion': payload.get('cli_version')}
            sections = [{'kind': 'base', 'text': base['text']}]
        elif metadata and record.get('type') == 'response_item' and payload.get('type') == 'message':
            if payload.get('role') == 'user':
                # Only freeze once the initial developer messages have all been written.
                return {**metadata, 'sections': sections}
            if payload.get('role') == 'developer':
                sections.extend({'kind': 'developer', 'text': text} for text in text_blocks(payload.get('content')))
    return None


def claude_context(path, session_id):
    shapes = {}
    first_request = None
    for record in records(path):
        if record.get('sessionId') != session_id:
            continue
        kind, shape_hash = record.get('type'), record.get('shapeHash')
        if not isinstance(shape_hash, str):
            continue
        if kind == 'api-request-shape' and isinstance(record.get('shape'), dict):
            shapes[shape_hash] = text_blocks(record['shape'].get('system'))
        elif kind == 'api-request' and first_request is None:
            first_request = record
        if first_request and first_request['shapeHash'] in shapes:
            blocks = shapes[first_request['shapeHash']]
            if not blocks:
                return None
            return {'source': 'claude-code.api-request', 'recordedAt': first_request.get('timestamp'),
                    'requestId': first_request.get('id'), 'shapeHash': first_request['shapeHash'],
                    'sections': [{'kind': 'system', 'text': text} for text in blocks]}
    return None


def read_native_context(agent_logs: Path, engine: str, sessions: Path | None = None):
    """Read one correlated ACP session; return only prompt text and source metadata."""
    if engine not in {'codex', 'claude-code', 'openclaw'}:
        return None
    session_id = read_object(agent_logs / 'acp-session.json').get('sessionId')
    if not isinstance(session_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', session_id):
        return None
    saved = read_object(agent_logs / 'n2a/native-context.json')
    sections = saved.get('sections')
    if (saved.get('version') == 1 and saved.get('agent') == engine
            and saved.get('sessionId') == session_id and isinstance(sections, list) and sections
            and all(isinstance(s, dict) and s.get('kind') in ('base', 'developer', 'system')
                    and isinstance(s.get('text'), str) for s in sections)
            and isinstance(saved.get('source'), str) and isinstance(saved.get('sourceFile'), str)):
        return {**{key: saved[key] for key in ('version', 'agent', 'sessionId', 'source', 'sourceFile')},
                **{key: saved[key] for key in ('recordedAt', 'requestId', 'shapeHash') if isinstance(saved.get(key), str)},
                **{key: saved[key] for key in ('capturedAt',) if isinstance(saved.get(key), (int, float))},
                'sections': [{'kind': s['kind'], 'text': s['text']} for s in sections]}
    if engine == 'openclaw':
        for record in records(agent_logs / 'openclaw-hooks.jsonl'):
            if record.get('type') != 'input' or record.get('sessionId') != session_id:
                continue
            prompt = record.get('systemPrompt')
            if isinstance(prompt, str) and prompt:
                return {'version': 1, 'agent': engine, 'sessionId': session_id,
                        'source': 'openclaw.llm_input', 'sourceFile': 'agent/openclaw-hooks.jsonl',
                        'recordedAt': record.get('recordedAt'), 'requestId': record.get('id'),
                        'sections': [{'kind': 'system', 'text': prompt}]}
        return None
    root = sessions if sessions is not None else agent_logs / 'sessions'
    pattern = f'**/rollout-*-{session_id}.jsonl' if engine == 'codex' else f'projects/*/{session_id}.jsonl'
    parser = codex_context if engine == 'codex' else claude_context
    for path in sorted(root.glob(pattern)):
        evidence = parser(path, session_id)
        if evidence:
            source_file = str(path) if sessions is not None else 'agent/sessions/' + path.relative_to(root).as_posix()
            return {'version': 1, 'agent': engine, 'sessionId': session_id,
                    'sourceFile': source_file, **evidence}
    return None
