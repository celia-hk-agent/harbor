// Observe OpenClaw's native lifecycle; never change its prompt or agent loop.
import fs from 'node:fs';

export function createObserver(root = '/logs/agent', directory = '/tmp/harbor-acp') {
const admissions = new Map();
const write = (path, value) => {
  fs.writeFileSync(path + '.tmp', JSON.stringify(value), { mode: 0o600 });
  fs.renameSync(path + '.tmp', path);
};
const record = (value) => fs.appendFileSync(root + '/openclaw-hooks.jsonl', JSON.stringify(value) + '\n', { mode: 0o600 });

return {
  id: 'harbor-observer',
  register(api) {
    write(directory + '/observer-ready.json', { ready: true });
    api.on('llm_input', (event, context) => {
      let active;
      try { active = JSON.parse(fs.readFileSync(directory + '/active.json', 'utf8')); }
      catch { return; }
      if (!context.sessionKey?.endsWith('acp-bridge:' + active.sessionId)) return;
      admissions.set(event.runId, { id: active.id, text: active.text, sessionId: active.sessionId });
      record({ type: 'input', ...admissions.get(event.runId), nativeSessionId: event.sessionId,
        runId: event.runId, sessionKey: context.sessionKey, systemPrompt: event.systemPrompt,
        model: event.model, provider: event.provider, tools: event.tools, recordedAt: new Date().toISOString() });
    });
    api.on('agent_end', (event, context) => {
      const runId = event.runId || context.runId;
      const admission = admissions.get(runId);
      if (!admission) return;
      admissions.delete(runId);
      const messages = event.messages || [];
      const last = [...messages].reverse().find(message => message.role === 'assistant');
      // ACP maps some Gateway failures to end_turn. Require native success too.
      const ok = event.success === true && !event.error && last &&
        ['stop', 'end_turn'].includes(last.stopReason) && !last.errorMessage;
      const receipt = { type: 'end', ...admission, runId, nativeSessionId: context.sessionId,
        ok: Boolean(ok), error: event.error || last?.errorMessage,
        stopReason: last?.stopReason, recordedAt: new Date().toISOString() };
      record(receipt);
      fs.mkdirSync(root + '/sessions', { recursive: true });
      fs.writeFileSync(root + '/sessions/openclaw.session.jsonl', messages.map(message =>
        JSON.stringify({ type: 'message', message })).join('\n') + '\n', { mode: 0o600 });
      write(directory + '/native-completion.json', receipt);
    });
  },
};

}

export default createObserver();
