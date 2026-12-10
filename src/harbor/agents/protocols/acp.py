from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from harbor.environments.base import BaseEnvironment

if TYPE_CHECKING:
    from harbor.agents.installed.persistent_acp import PersistentACP


class ACPAgentMixin(ABC):
    """Target-agent capabilities required by the ACP bridge."""

    _persistent_acp: "PersistentACP | None" = None

    async def start_interaction(
        self,
        environment: BaseEnvironment,
        *,
        mcp_servers: list[dict[str, Any]],
        env: dict[str, str] | None = None,
    ) -> "PersistentACP":
        """Bind one resident session used by subsequent agent run/resume calls.

        The driver owns admission and must close the returned session in a
        finally block. Failed startup also fences any partially started worker.
        """
        from harbor.agents.installed.persistent_acp import PersistentACP

        if self._persistent_acp is not None:
            raise RuntimeError("ACP interaction can only be started once")
        session = PersistentACP(self, environment)
        self._persistent_acp = session
        try:
            await session.start(mcp_servers=mcp_servers, env=env)
        except BaseException as exc:
            try:
                await session.close(aborted=True)
            except Exception as cleanup_error:
                exc.add_note(f"ACP startup cleanup also failed: {cleanup_error}")
            raise
        return session

    @abstractmethod
    def acp_command(self) -> list[str]:
        """Return the command that launches this agent as an ACP server."""

    def acp_env(self) -> dict[str, str]:
        """Return host-derived environment needed by the ACP server."""
        return {}

    async def acp_install(self, environment: BaseEnvironment) -> None:
        """Prepare the already-installed agent for ACP operation."""

    async def acp_teardown(self, environment: BaseEnvironment) -> None:
        """Remove protocol-specific resources after the session."""
