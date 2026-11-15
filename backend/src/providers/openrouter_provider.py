"""OpenRouter configuration for the shared Responses API transport."""

from .responses_provider import ResponsesProvider


class OpenRouterProvider(ResponsesProvider):
    """Select OpenRouter credentials and endpoint for the shared transport."""

    service_name = "OpenRouter"
    env_prefix = "OPENROUTER"
    base_url = "https://openrouter.ai/api/v1"
