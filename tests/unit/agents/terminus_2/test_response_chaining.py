"""Terminus exposes the stateless Responses switch through ordinary kwargs."""

from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from tests.unit.llms.test_chat import FakeLLM


@pytest.mark.parametrize("chaining", [True, False])
async def test_terminus_option_controls_the_chat_created_by_run(
    tmp_path, monkeypatch, chaining
):
    model = FakeLLM()
    calls = []

    async def call(prompt, **kwargs):
        calls.append(deepcopy(kwargs))
        return LLMResponse(content="answer", response_id="resp_first")

    model.call = call
    monkeypatch.setattr(Terminus2, "_init_llm", lambda self, **kwargs: model)
    agent = Terminus2(
        logs_dir=tmp_path,
        model_name="openai/test",
        use_responses_api=True,
        use_response_chaining=chaining,
    )
    assert agent.options.use_response_chaining is chaining
    with pytest.raises(RuntimeError, match="Session is not set"):
        await agent.run("task", AsyncMock(), AgentContext())
    await agent._chat.chat("first")
    await agent._chat.chat("second")
    assert calls[1].get("previous_response_id") == ("resp_first" if chaining else None)
    assert calls[1]["message_history"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
    ]
