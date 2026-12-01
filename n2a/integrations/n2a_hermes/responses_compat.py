"""Honor non-streaming API-key Responses in the pinned Hermes runtime.

Hermes's non-stream dispatcher still forces Responses through its SSE collector.
Keep its request client, abort/timeout ownership and response normalizer; only the
HTTP call differs. OAuth Codex routes that require SSE retain their native path.
"""


def install():
    from agent import chat_completion_helpers as native
    original = native._dispatch_nonstreaming_api_request
    if getattr(original, '_n2a_responses_compat', False):
        return

    def dispatch(agent, api_kwargs, *, make_client):
        if (agent.api_mode == 'codex_responses' and getattr(agent, '_disable_streaming', False)
                and not agent._is_codex_backend()):
            return make_client('n2a_responses_request').responses.create(**{**api_kwargs, 'stream': False})
        return original(agent, api_kwargs, make_client=make_client)

    dispatch._n2a_responses_compat = True
    native._dispatch_nonstreaming_api_request = dispatch
