"""Keep unit tests independent of credentials, provider state, and live services."""

import httpx
import pytest
import requests

import llm
from providers import anthropic_provider, ollama_provider, responses_provider


@pytest.fixture(autouse=True)
def isolate_llm_unit_tests(request, monkeypatch):
    if request.node.get_closest_marker("integration"):
        yield
        return

    def deny_network(*args, **kwargs):
        raise AssertionError("Unit tests must mock all HTTP requests")

    monkeypatch.setattr(requests.sessions.Session, "request", deny_network)
    monkeypatch.setattr(httpx.Client, "send", deny_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny_network)
    monkeypatch.setattr(llm, "LLM_PROVIDER_NAME", "ollama")
    monkeypatch.setattr(llm.LLM, "_provider", None)
    monkeypatch.setattr(llm, "_generate_candidates_hook", None)
    for provider_module in (anthropic_provider, ollama_provider, responses_provider):
        monkeypatch.setattr(provider_module, "load_dotenv", lambda: None)
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-anthropic-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-openai-model")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test-vendor/test-model")
    yield
