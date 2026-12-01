"""Harbor owns the trial; the main container's bridge owns notification processing."""
from harbor.agents.base import BaseAgent
import json
from pathlib import Path
import tempfile
import uuid


class N2AHermesAgent(BaseAgent):
    @staticmethod
    def name():
        return 'n2a-hermes'

    def version(self):
        return '3'

    def inference_env(self):
        values = {key: self._get_env(key) for key in ['MODEL_NAME', 'OPENAI_BASE_URL', 'OPENAI_API_KEY']}
        if self.model_name:
            values['MODEL_NAME'] = self.model_name
        if not all(values.values()):
            raise ValueError('Configure MODEL_NAME, OPENAI_BASE_URL and OPENAI_API_KEY before launching Harbor')
        values['N2A_API_MODE'] = self._get_env('N2A_API_MODE') or 'responses'
        return values

    async def setup(self, environment):
        self.inference_env()
        result = await environment.exec("python -c 'from run_agent import AIAgent; from integrations.n2a_hermes.runner import main'", timeout_sec=90)
        if result.return_code != 0:
            raise RuntimeError('Hermes image preflight failed: ' + (result.stderr or '')[-1500:])

    async def run(self, instruction, environment, context):
        budget = min(86580, max(120, float(self._get_env('N2A_BRIDGE_TIMEOUT_SEC') or 420)))
        # Harbor's Docker exec(env=...) expands values into CLI arguments. Transfer
        # a private one-use file instead; its contents never enter argv or artifacts.
        remote = '/tmp/n2a-inference-' + uuid.uuid4().hex + '.json'
        with tempfile.TemporaryDirectory(prefix='n2a-inference-') as directory:
            path = Path(directory) / 'settings.json'
            path.touch(mode=0o600)
            path.write_text(json.dumps(self.inference_env()))
            await environment.upload_file(path, remote)
        try:
            result = await environment.exec('python -m integrations.n2a_hermes.secure_launch ' + remote, timeout_sec=budget)
        finally:
            await environment.exec('rm -f ' + remote, timeout_sec=10)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / 'n2a-bridge.log').write_text((result.stdout or '') + (result.stderr or ''), encoding='utf-8')
        if result.return_code != 0:
            raise RuntimeError(f'N2A Hermes bridge exited with {result.return_code}; inspect agent/n2a logs')
