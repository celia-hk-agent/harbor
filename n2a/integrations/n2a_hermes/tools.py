"""Native phone tools. Scenario control and approval decisions remain harness-only."""
from copy import deepcopy
import json
import threading
import uuid
from n2a_service.phone_catalog import METHODS as PHONE_METHODS
from n2a_service.api_catalog import ACTION_PARAMS, ACTION_REQUEST, LEGACY_ACTIONS, LEGACY_METHODS, SPECS, STRING, obj, catalog


def native_catalog(reply_mode='approval'):
    """All Apps are visible in every task, without exceeding provider tool limits.

    Keep existing native tool names stable. New App tools carry a typed request
    union. In approval mode a write creates a normal versioned proposal; it never
    executes behind the approval gate. Flat HTTP contracts remain in catalog().
    """
    legacy = [{'name': 'n2a_' + m.replace('.', '_'), 'method': m, 'description': desc, 'parameters': deepcopy(schema)}
              for m, (desc, schema) in SPECS.items() if m not in LEGACY_METHODS]
    if reply_mode == 'direct':
        legacy += [{'name': 'n2a_' + m.replace('.', '_'), 'method': m,
                    'description': 'Perform this authorized simulated phone action immediately.', 'parameters': deepcopy(schema)}
                   for m, schema in LEGACY_ACTIONS.items()]
    groups = {}
    for method, spec in PHONE_METHODS.items():
        groups.setdefault(method.split('.')[0], {})[method] = spec
    for app, specs in groups.items():
        choices = []
        for method, spec in specs.items():
            request = obj({'method': {'type': 'string', 'enum': [method]}, 'params': deepcopy(spec['parameters'])}, ['method', 'params'])
            request['description'] = ('WRITE: ' if spec['write'] else 'READ: ') + spec['description']
            choices.append(request)
        legacy.append({'name': 'n2a_app_' + app, 'method': '@app.' + app, 'operations': list(specs),
            'description': f'All supported {app} APIs. Choose a typed request. Reads return App data. '
                + ('For WRITE requests supply summary and recommendation: this submits a suggestion for user approval; it does not execute the action. Use agent.proposals.update for later changes.'
                   if reply_mode != 'direct' else 'WRITE requests execute immediately inside the simulated phone.'),
            'parameters': obj({'request': {'oneOf': choices}, 'summary': STRING, 'recommendation': STRING,
                               'actionRequest': ACTION_REQUEST}, ['request'])})
    return legacy


class ToolBridge:
    def __init__(self, client, reply_mode, trace):
        self.client, self.trace = client, trace
        self.reply_mode = reply_mode
        self.tools = {t['name']: t for t in native_catalog(reply_mode)}
        self.lock = threading.Lock()
        self.proposal_ids = set()
        self.active = False

    def bind(self, turn_id, input_id=None):
        with self.lock:
            if self.active:
                raise RuntimeError('The previous tool turn is still active')
            self.client.turn_id = turn_id
            self.input_id = input_id
            self.proposal_ids, self.active = set(), True

    def end_turn(self):
        # Wait for any in-flight HTTP handler, then fence all later calls.
        with self.lock:
            self.active = False
            return sorted(self.proposal_ids)

    def call(self, name, arguments, **kwargs):
        # Hermes may parallelize a batch; drain/fence under the same lock.
        with self.lock:
            operation_id = uuid.uuid4().hex
            try:
                if not self.active:
                    raise ValueError('This tool turn is no longer active.')
                if name not in self.tools or not isinstance(arguments, dict):
                    raise ValueError('Unknown tool or invalid arguments')
                spec = self.tools[name]
                schema = spec['parameters']
                if set(arguments) - set(schema['properties']) or not set(schema['required']) <= set(arguments):
                    raise ValueError('Missing required or unexpected parameters')
                params = dict(arguments)
                method = spec['method']
                if method.startswith('@app.'):
                    request = params.get('request')
                    if not isinstance(request, dict) or set(request) != {'method', 'params'} or request.get('method') not in spec['operations'] or not isinstance(request.get('params'), dict):
                        raise ValueError('Select a listed App method and provide its exact params')
                    method = request['method']
                    if PHONE_METHODS[method]['write'] and self.reply_mode != 'direct':
                        if not all(isinstance(params.get(k), str) and params[k].strip() for k in ['summary', 'recommendation']):
                            raise ValueError('A WRITE request in approval mode requires summary and recommendation')
                        params = {'summary': params['summary'], 'recommendation': params['recommendation'], 'actions': [request],
                                  **({'actionRequest': params['actionRequest']} if 'actionRequest' in params else {})}
                        method = 'agent.proposals.submit'
                    else:
                        params = dict(request['params'])
                if method == 'agent.proposals.submit' and not (params.get('inputId') or params.get('notificationId')) and self.input_id:
                    params['inputId'] = self.input_id
                self.trace({'type': 'tool_start', 'turnId': self.client.turn_id, 'operationId': operation_id,
                            'name': name, 'arguments': arguments})
                result = self.client.call(method, params)
                if method in {'agent.proposals.submit', 'agent.proposals.update', 'agent.proposals.cancel'}:
                    self.proposal_ids.add(result['id'])
                response = {'ok': True, 'data': result}
            except Exception as error:
                response = {'ok': False, 'error': str(error)[:2000]}
            self.trace({'type': 'tool', 'turnId': self.client.turn_id, 'operationId': operation_id,
                        'name': name, 'arguments': arguments, 'response': response})
            return json.dumps(response, ensure_ascii=False)

    def register(self, plugin_context=None):
        if plugin_context is None:
            from tools.registry import registry
            register = registry.register
        else:
            register = plugin_context.register_tool
        for name, spec in self.tools.items():
            def handler(arguments, _name=name, **kwargs):
                return self.call(_name, arguments, **kwargs)
            register(name=name, toolset='n2a', schema={k: spec[k] for k in ['name', 'description', 'parameters']},
                              handler=handler, description='N2A simulated phone API', emoji='📱')
