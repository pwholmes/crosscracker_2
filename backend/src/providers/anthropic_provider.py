"""
Anthropic LLM provider implementation for Claude models.

Handles communication with Claude models through the Anthropic SDK.
Since Claude doesn't expose logprobs like Ollama, we rely on LLM-scored confidence only.
"""

import logging
import os
from typing import Any
from dotenv import load_dotenv
from config import (
    LLM_MAX_OUTPUT_TOKENS,
    LLM_VERIFY_MAX_OUTPUT_TOKENS,
    LLM_TIMEOUT_SECONDS,
    LLM_MAX_RETRIES,
)
from llm_provider import LLMProvider
from model import Entry
from anthropic import Anthropic


logger = logging.getLogger("src.providers.anthropic")


def _extract_text_from_response(response: Any) -> str:
    """Extract text content from Anthropic API response message.
    
    Handles the various content block types that the API may return.
    """
    if not response.content or len(response.content) == 0:
        return ""
    
    content_block = response.content[0]
    
    # Check if it's a TextBlock with text attribute
    if hasattr(content_block, 'text'):
        text_attr = getattr(content_block, 'text', None)
        if isinstance(text_attr, str):
            return text_attr
    
    # Check if it's a dict-like object  
    if isinstance(content_block, dict):
        # Type-safe extraction from dict
        text_value = content_block.get("text")  # type: ignore
        if isinstance(text_value, str):
            return text_value
    
    return ""


class AnthropicProvider(LLMProvider):
    """
    LLM provider implementation for Anthropic Claude models.
    """

    def __init__(self):
        """Initialize Anthropic provider from environment variables."""
        load_dotenv()
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is not set")

        self.model_name: str = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5")
        self.client = Anthropic(
            api_key=api_key, timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_MAX_RETRIES
        )
        logger.debug(f"Initialized Anthropic provider: model={self.model_name}")


    def _request_generation(self, prompt: str, search_level: int, entry: Entry) -> tuple[str, Any]:
        """Issue a generation request to Claude and return response text plus raw payload."""
        logger.debug(f"[LLM GENERATE] Entry: {entry.entry_id} | Clue: '{entry.clue}' | Length: {entry.length} | Pattern: {entry.pattern} | Search level {search_level}")
        if entry.hints:
            hints_str = ", ".join(f"'{clue}'->{answer}" for clue, answer, _ in entry.hints)
            logger.debug(f"[LLM GENERATE HINTS] {hints_str}")

        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=LLM_MAX_OUTPUT_TOKENS,
            cache_control={"type": "ephemeral"},
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        response_text = _extract_text_from_response(response)
        return response_text, response

    def _request_scoring(self, prompt: str, search_level: int, entry: Entry) -> str:
        """Issue a scoring request to Claude and return raw text output."""
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=LLM_MAX_OUTPUT_TOKENS,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return _extract_text_from_response(response)

    def _request_verify(self, prompt: str, entry: Entry) -> str:
        """Issue a verification request to Claude and return raw text output."""
        logger.debug(f"[LLM VERIFY] Clue: '{entry.clue}' | Length: {entry.length}")
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=LLM_VERIFY_MAX_OUTPUT_TOKENS,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return _extract_text_from_response(response)

