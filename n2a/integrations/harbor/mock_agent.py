"""Harbor adapter whose lifetime covers the whole N2A scenario, not one event."""
from harbor.agents.base import BaseAgent


class N2AMockAgent(BaseAgent):
    @staticmethod
    def name():
        return 'n2a-mock'

    def version(self):
        return '2'

    async def setup(self, environment):
        pass  # The generated task's main image includes only the HTTP client/worker.

    async def run(self, instruction, environment, context):
        result = await environment.exec('python -m n2a_service.worker', timeout_sec=330)
        (self.logs_dir / 'n2a-worker.log').write_text((result.stdout or '') + (result.stderr or ''))
        if result.return_code != 0:
            raise RuntimeError(f'N2A worker exited with {result.return_code}')
