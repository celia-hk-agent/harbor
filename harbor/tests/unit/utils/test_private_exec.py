from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.utils.private_exec import private_exec


@pytest.mark.asyncio
async def test_success_does_not_launch_redundant_cleanup():
    env = AsyncMock()
    result = SimpleNamespace(return_code=0, stdout="completed")
    env.exec.side_effect = [result, RuntimeError("cleanup timeout")]
    assert await private_exec(env, "true", {"KEY": "test"}) is result
    assert env.exec.await_count == 1
    assert "test" not in env.exec.call_args.kwargs["command"]


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_mask_unknown_delivery():
    env = AsyncMock()
    env.exec.side_effect = [
        RuntimeError("execution timeout"),
        RuntimeError("cleanup timeout"),
    ]
    with pytest.raises(RuntimeError, match="execution timeout"):
        await private_exec(env, "true", {})
    assert env.exec.await_count == 2


@pytest.mark.asyncio
async def test_nonzero_result_is_preserved_and_cleanup_is_attempted():
    env = AsyncMock()
    result = SimpleNamespace(return_code=1, stderr="original failure")
    env.exec.side_effect = [result, RuntimeError("cleanup timeout")]
    assert await private_exec(env, "false", {}) is result
    assert "rm -f" in env.exec.call_args.kwargs["command"]
