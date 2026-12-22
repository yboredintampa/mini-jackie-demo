"""Venice LLM service.

Venice exposes an OpenAI-compatible API, so this subclasses Pipecat's
``OpenAILLMService`` and encodes the three places Venice diverges from
OpenAI. It follows the same pattern Pipecat itself uses for Nebius, Ollama,
DeepSeek and the other OpenAI-compatible providers.

All three divergences were found by calling the live API, not from docs:

1. No "developer" message role. Venice rejects a request whose only
   non-system message is a developer message with
   ``400 {"error": "No user query found in messages."}``. Setting
   ``supports_developer_role = False`` makes Pipecat rewrite developer
   messages to the user role before sending — which matters because an
   inbound call has the bot speak first, with no real user turn yet.

2. Venice prepends its own assistant persona unless asked not to. Left on,
   it argues with ours.

3. Several Venice models are reasoning models. With thinking enabled they
   spend the entire token budget reasoning and return an empty message —
   a dead phone line. The latency would be unaffordable regardless.

(2) and (3) are Venice extensions rather than OpenAI parameters, so they
travel in ``extra_body``; the OpenAI client rejects unknown top-level
keyword arguments but merges ``extra_body`` into the request JSON as-is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService


@dataclass
class VeniceLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for VeniceLLMService."""

    pass


class VeniceLLMService(OpenAILLMService):
    """OpenAI-compatible client for the Venice API."""

    # See (1) above. Consumed by BaseOpenAILLMService when it calls the adapter.
    supports_developer_role = False

    Settings = VeniceLLMSettings
    _settings: Settings
    _requires_api_key = True

    #: Venice-specific request fields, merged into every request's extra_body.
    VENICE_PARAMETERS: dict[str, Any] = {
        "include_venice_system_prompt": False,  # see (2)
        "disable_thinking": True,  # see (3)
    }

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.venice.ai/api/v1",
        settings: Settings | None = None,
        **kwargs,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, settings=settings, **kwargs)

    def build_chat_completion_params(self, params_from_context: Any) -> dict:
        params = super().build_chat_completion_params(params_from_context)
        # _merge_extra_body lets anything explicitly set in Settings.extra win
        # key by key, so a caller can still override these per deployment.
        self._merge_extra_body(params, {"venice_parameters": self.VENICE_PARAMETERS})
        return params
