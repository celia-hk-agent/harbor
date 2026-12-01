"""Translate Hermes execution results, never model words, into a turn boundary."""
from pathlib import Path
import re

PROVIDER_LOG = Path('/tmp/hermes/logs/errors.log')


def provider_failure(offset=0, path=PROVIDER_LOG):
    """Return a bounded status code from this turn's native log, never raw error text."""
    try:
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(offset if 0 <= offset <= size else 0, size - 65536))
            text = stream.read(65536).decode('utf-8', errors='replace')
    except OSError:
        return None
    codes = re.findall(r'(?:HTTP |Error code: )(401|402|403|429|500|502|503|504)\b', text)
    return {'source': 'hermes.provider-log', 'httpStatus': int(codes[-1])} if codes else None



def completion_from_result(result, proposal_ids=()):
    if not isinstance(result, dict):
        return failed_completion('Hermes returned an invalid result')
    normal = (result.get('completed') is True
              and not any(result.get(key) for key in ('failed', 'interrupted', 'partial')))
    status = 'completed' if normal else 'interrupted' if result.get('interrupted') else 'failed'
    reason = str(result.get('turn_exit_reason') or ('normal_return' if normal else 'incomplete_return'))[:1000]
    final = result.get('final_response')
    final = final if isinstance(final, str) else ''
    summary = (final.strip() or 'Hermes completed this turn.') if normal else 'Hermes turn did not complete normally: ' + reason
    # completed describes runtime termination, not business success or abstention.
    return {'outcome': 'completed' if normal else 'failed', 'summary': summary[:2000],
            'proposalIds': sorted(set(proposal_ids)), 'finalResponse': final[:20000],
            'runtime': {'source': 'hermes.runtime', 'status': status, 'reason': reason,
                        'completed': result.get('completed') is True,
                        'failed': bool(result.get('failed')), 'interrupted': bool(result.get('interrupted')),
                        'partial': bool(result.get('partial'))}}


def failed_completion(reason, status='failed'):
    return {'outcome': 'failed', 'summary': str(reason)[:1800], 'finalResponse': '',
            'runtime': {'source': 'hermes.runtime', 'status': status, 'reason': str(reason)[:1000]}}


def execute_turn(agent, bridge, observation, history):
    """One SDK call can contain many model/tool rounds; fence only at its boundary."""
    try:
        result = agent.run_conversation(user_message=observation, conversation_history=history or None)
    finally:
        proposal_ids = bridge.end_turn()
    if not isinstance(result, dict):
        raise RuntimeError('Hermes returned an invalid result')
    return result, completion_from_result(result, proposal_ids)
