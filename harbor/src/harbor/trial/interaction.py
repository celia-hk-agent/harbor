"""Task-owned input loops that reuse the selected installed agent."""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from importlib import import_module
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

ExecuteTurn = Callable[[str, float], Awaitable[AgentContext]]


class InteractionDriver(ABC):
    def __init__(
        self,
        agent: BaseAgent,
        environment: BaseEnvironment,
        logs_dir: Path,
        options: dict[str, Any],
    ):
        self.agent = agent
        self.environment = environment
        self.logs_dir = logs_dir
        self.options = options

    def configure(self) -> None:
        """Configure the agent before its ordinary setup/install phase."""

    @abstractmethod
    async def run(self, execute_turn: ExecuteTurn) -> None:
        """Await inputs and execute them serially until the task is terminal.

        The callback owns run/resume, phase policy, timeouts, logs and accounting.
        Drivers must stop outstanding agent/tool work before reporting failure.
        """


def load_interaction_driver(import_path: str) -> type[InteractionDriver]:
    module, name = import_path.split(":", 1)
    driver = getattr(import_module(module), name)
    if not isinstance(driver, type) or not issubclass(driver, InteractionDriver):
        raise TypeError("Interaction driver must extend InteractionDriver")
    return driver
