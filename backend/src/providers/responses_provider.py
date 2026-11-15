"""Shared Responses API transport for compatible LLM services."""

import logging
import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.responses import Response

from config import (
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_SECONDS,
    LLM_VERIFY_MAX_OUTPUT_TOKENS,
)
from llm_provider import LLMProvider
from model import Entry

logger = logging.getLogger("src.providers.responses")


class ResponsesProvider(LLMProvider):
    """Translate shared prompts and request limits into Responses API calls."""

    service_name: str
    env_prefix: str
    base_url: str

    def __init__(self):
        load_dotenv()
        key_setting = f"{self.env_prefix}_API_KEY"
        model_setting = f"{self.env_prefix}_MODEL"
        api_key = os.environ.get(key_setting, "").strip()
        if not api_key:
            raise ValueError(f"{key_setting} environment variable is not set")
        self.model_name = os.environ.get(model_setting, "").strip()
        if not self.model_name:
            raise ValueError(f"{model_setting} environment variable is not set")
        self.client = OpenAI(
            api_key=api_key, base_url=self.base_url,
            timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_MAX_RETRIES
        )
        logger.debug("Initialized %s provider: model=%s", self.service_name, self.model_name)

    def _request_text(self, prompt: str, max_output_tokens: int) -> tuple[str, Response]:
        """Accept only completed, non-refusal text; never parse partial answers."""
        response = self.client.responses.create(
            model=self.model_name,
            input=prompt,
            max_output_tokens=max_output_tokens,
        )
        if response.error is not None:
            raise ValueError(f"{self.service_name} returned an API error")
        if response.status != "completed":
            raise ValueError(f"{self.service_name} response did not complete (status={response.status})")
        for item in response.output:
            if item.type == "message":
                if item.status != "completed":
                    raise ValueError(f"{self.service_name} response contained an incomplete message")
                if any(content.type == "refusal" for content in item.content):
                    raise ValueError(f"{self.service_name} refused the request")
        if not response.output_text.strip():
            raise ValueError(f"{self.service_name} returned no text")
        return response.output_text, response

    def _request_generation(self, prompt: str, search_level: int, entry: Entry) -> tuple[str, Response]:
        """Generate candidates using the shared prompt and output budget."""
        return self._request_text(prompt, LLM_MAX_OUTPUT_TOKENS)

    def _request_scoring(self, prompt: str, search_level: int, entry: Entry) -> str:
        """Score candidates using the shared prompt and output budget."""
        text, _ = self._request_text(prompt, LLM_MAX_OUTPUT_TOKENS)
        return text

    def _request_verify(self, prompt: str, entry: Entry) -> str:
        """Verify an answer using the shared verification output budget."""
        text, _ = self._request_text(prompt, LLM_VERIFY_MAX_OUTPUT_TOKENS)
        return text
