"""OpenAI configuration for the shared Responses API transport."""

from .responses_provider import ResponsesProvider


class OpenAIProvider(ResponsesProvider):
    """Select OpenAI credentials and endpoint for the shared transport."""

    service_name = "OpenAI"
    env_prefix = "OPENAI"
    base_url = "https://api.openai.com/v1"
