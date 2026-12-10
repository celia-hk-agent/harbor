from copy import deepcopy
import os
from pathlib import Path

import pytest

from harbor.agents.installed.hermes_session import NativeSession


class Gateway:
    def __init__(self):
        self.rows = [
            {"row_id": 1, "role": "user", "content": "remember pine"},
            {"row_id": 2, "role": "assistant", "content": "remembered"},
        ]
        self.revision, self.generation = 1, 0
        self.mutations = []

    async def rpc(self, method, **params):
        if method == "session.resume":
            return {
                "messages": deepcopy(self.rows),
                "revision": self.revision,
                "execution_generation": self.generation,
            }
        assert method == "session.mutate"
        assert params["operation"] == "rewind"
        assert params["expected_revision"] == self.revision
        assert params["expected_generation"] == self.generation
        self.mutations.append(params)
        index = next(
            i
            for i, r in enumerate(self.rows)
            if r["row_id"] == params["payload"]["target_message_id"]
        )
        assert self.rows[index]["role"] == "user"
        self.rows = self.rows[:index]
        self.revision += 1
        self.generation += 1
        return {"status": "applied"}


@pytest.fixture(scope="session")
def native_helper_source():
    # Exercise the pinned SDK's actual CAS/idempotency helper, not a replacement
    # implementation. The SDK is a separately fetched source in this repository.
    return Path(
        os.environ.get(
            "HARBOR_TEST_HERMES_SOURCE",
            Path(__file__).resolve().parents[5] / "hermes-agent",
        )
    )


@pytest.fixture
def native_helper(monkeypatch, native_helper_source):
    if not native_helper_source.is_dir():
        pytest.skip("Pinned Hermes source not present")
    monkeypatch.syspath_prepend(str(native_helper_source))


@pytest.mark.asyncio
async def test_native_checkpoint_restores_history_without_replaying_turns(
    native_helper,
):
    gateway = Gateway()
    native = NativeSession(
        gateway, {"stored_session_id": "native", "execution_generation": 0}
    )
    checkpoint = await native.checkpoint()
    gateway.rows += [
        {"row_id": 3, "role": "user", "content": "change pine to fir"},
        {"row_id": 4, "role": "assistant", "content": "changed"},
    ]
    restored = await native.restore(checkpoint)
    assert restored == checkpoint
    assert [r["row_id"] for r in gateway.rows] == [1, 2]
    assert len(gateway.mutations) == 1
    assert native.generation == 1
    # Retry after a lost acknowledgment is a no-op, never a second rewind.
    assert await native.restore(checkpoint) == checkpoint
    assert len(gateway.mutations) == 1


@pytest.mark.asyncio
async def test_native_restore_refuses_changed_prefix_and_foreign_session():
    gateway = Gateway()
    native = NativeSession(
        gateway, {"stored_session_id": "native", "execution_generation": 0}
    )
    checkpoint = await native.checkpoint()
    with pytest.raises(ValueError, match="different"):
        await native.restore({**checkpoint, "session_id": "foreign"})
    gateway.rows[0]["row_id"] = 10
    with pytest.raises(RuntimeError, match="compacted"):
        await native.restore(checkpoint)
    assert not gateway.mutations
