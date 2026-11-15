"""Provider contracts, shared controls, and OpenAI SDK integration without network."""

import json
from unittest.mock import Mock

import httpx
import pytest
from openai.types.responses import Response

import llm
from config import (
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_SECONDS,
    LLM_VERIFY_MAX_OUTPUT_TOKENS,
)
from model import Candidate, Cell, Entry
from providers import AnthropicProvider, OllamaProvider, OpenAIProvider, OpenRouterProvider
from providers import anthropic_provider, responses_provider


@pytest.fixture
def entry(monkeypatch):
    cells = [[Cell(0, i) for i in range(5)]]
    result = Entry("1A", "Old-fashioned butter maker", "CHURN", cells, (0, 0), 5)
    monkeypatch.setattr(result, "get_candidates", lambda: [])
    return result


def response_data(text="CHURN", status="completed", content=None, message_status="completed"):
    return {
        "id": "resp_test",
        "created_at": 0,
        "model": "test-openai-model",
        "object": "response",
        "status": status,
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "output": [{
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "status": message_status,
            "content": content if content is not None else [
                {"type": "output_text", "text": text, "annotations": []}
            ],
        }],
    }


@pytest.fixture(params=[OpenAIProvider, OpenRouterProvider])
def responses_provider_type(request):
    return request.param


@pytest.fixture
def responses_client(monkeypatch):
    client = Mock()
    monkeypatch.setattr(responses_provider, "OpenAI", Mock(return_value=client))
    return client


@pytest.mark.parametrize("name,provider_type", [
    ("ollama", OllamaProvider), ("anthropic", AnthropicProvider), ("openai", OpenAIProvider),
    ("openrouter", OpenRouterProvider),
])
def test_factory_selects_provider(name, provider_type, monkeypatch):
    monkeypatch.setattr(llm, "LLM_PROVIDER_NAME", name)
    if name != "openai":
        monkeypatch.delenv("OPENAI_API_KEY")
        monkeypatch.delenv("OPENAI_MODEL")
    if name != "openrouter":
        monkeypatch.delenv("OPENROUTER_API_KEY")
        monkeypatch.delenv("OPENROUTER_MODEL")
    llm.LLM.initialize()
    assert isinstance(llm.LLM._provider, provider_type)
    if name != "ollama":
        llm.LLM._provider.client.close()


def test_unknown_provider_lists_supported_choices(monkeypatch):
    monkeypatch.setattr(llm, "LLM_PROVIDER_NAME", "unknown")
    with pytest.raises(ValueError, match="'ollama', 'anthropic', 'openai', or 'openrouter'"):
        llm.LLM.initialize()


@pytest.mark.parametrize("suffix", ["API_KEY", "MODEL"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_responses_requires_configuration(suffix, value, monkeypatch, responses_client, responses_provider_type):
    setting = f"{responses_provider_type.env_prefix}_{suffix}"
    if value is None:
        monkeypatch.delenv(setting)
    else:
        monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=setting):
        responses_provider_type()
    responses_provider.OpenAI.assert_not_called()


@pytest.mark.parametrize("name,endpoint,model,key", [
    ("openai", "https://api.openai.com/v1/responses", "test-openai-model", "test-openai-key"),
    ("openrouter", "https://openrouter.ai/api/v1/responses", "test-vendor/test-model", "test-openrouter-key"),
])
def test_responses_workflow_uses_real_sdk_with_mock_http(name, endpoint, model, key, entry, monkeypatch):
    # Provider endpoints must not inherit an SDK environment override for another service.
    monkeypatch.setenv("OPENAI_BASE_URL", "https://incorrect.example/v1")
    requests = []
    responses = iter([
        response_data("CHURN\nMIXER\nTOOLONG\n12ABC"),
        response_data("CHURN | 95\nMIXER | 60\nCREAM | 70"),
        response_data("Yes"),
    ])

    def send(client, request, **kwargs):
        requests.append(request)
        return httpx.Response(200, json=next(responses), request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(llm, "LLM_PROVIDER_NAME", name)
    entry.hints = [("Dairy product", "CREAM", 0.5)]
    candidates = llm.LLM.generate_candidates(entry, "C....", 0)
    assert [(c.answer, c.confidence) for c in candidates] == [
        ("CHURN", 95), ("CREAM", 70), ("MIXER", 60),
    ]
    assert all(c.logprob_confidence == float("-inf") for c in candidates)
    assert llm.LLM.verify_answer(entry, "CHURN") is True
    payloads = [json.loads(request.content) for request in requests]
    assert len(payloads) == 3
    assert all(str(request.url) == endpoint for request in requests)
    assert all(request.headers["Authorization"] == f"Bearer {key}" for request in requests)
    for payload, budget in zip(payloads, [
        LLM_MAX_OUTPUT_TOKENS, LLM_MAX_OUTPUT_TOKENS, LLM_VERIFY_MAX_OUTPUT_TOKENS,
    ]):
        assert set(payload) == {"model", "input", "max_output_tokens"}
        assert payload["model"] == model
        assert payload["max_output_tokens"] == budget
    assert "PATTERN: C...." in payloads[0]["input"]
    assert "CREAM" in payloads[1]["input"]
    assert all(request.extensions["timeout"]["read"] == LLM_TIMEOUT_SECONDS for request in requests)
    assert llm.LLM._provider.client.max_retries == LLM_MAX_RETRIES == 0
    llm.LLM._provider.client.close()


@pytest.mark.parametrize("payload,reason", [
    (response_data(status="incomplete"), "did not complete"),
    (response_data(status="failed"), "did not complete"),
    (response_data(message_status="incomplete"), "incomplete message"),
    (response_data(content=[{"type": "refusal", "refusal": "Declined"}]), "refused"),
    (response_data(content=[
        {"type": "output_text", "text": "CHURN", "annotations": []},
        {"type": "refusal", "refusal": "Declined"},
    ]), "refused"),
    (response_data("  "), "no text"),
    (response_data(content=[]), "no text"),
])
def test_responses_rejects_unsuccessful_outputs(payload, reason, entry, responses_client, caplog, responses_provider_type):
    responses_client.responses.create.return_value = Response.model_validate(payload)
    provider = responses_provider_type()
    with pytest.raises(ValueError, match=reason):
        provider.provider_generate_candidates(entry, ".....", 0)
    assert provider.provider_verify_answer(entry, "CHURN") is False
    assert "LLM verification failed for entry 1A (ValueError)" in caplog.text


def test_responses_malformed_candidate_and_score_text(entry, responses_client, responses_provider_type):
    responses_client.responses.create.side_effect = [
        Response.model_validate(response_data("1. CHURN\nCHURN\nX\n12345")),
        Response.model_validate(response_data("CHURN | invalid\nMIXER | 100\nno separator")),
    ]
    llm.LLM._provider = responses_provider_type()
    candidates = llm.LLM.generate_candidates(entry, ".....", 0)
    assert [(c.answer, c.confidence) for c in candidates] == [("CHURN", llm.LLM.DEFAULT_CONFIDENCE)]


@pytest.mark.parametrize("error", [TimeoutError("timeout"), RuntimeError("service unavailable")])
def test_responses_errors_preserve_contract(error, entry, responses_client, caplog, responses_provider_type):
    responses_client.responses.create.side_effect = error
    provider = responses_provider_type()
    with pytest.raises(type(error)):
        provider.provider_generate_candidates(entry, ".....", 0)
    with pytest.raises(type(error)):
        provider.provider_score_candidates(entry, {"CHURN": Candidate("1A", "CHURN")}, 0)
    assert provider.provider_verify_answer(entry, "CHURN") is False
    assert "LLM verification failed" in caplog.text


@pytest.mark.parametrize("text,expected", [("Yes", True), ("No", False), ("Maybe", False)])
def test_responses_verification(text, expected, entry, responses_client, responses_provider_type):
    responses_client.responses.create.return_value = Response.model_validate(response_data(text))
    assert responses_provider_type().provider_verify_answer(entry, "CHURN") is expected


def test_verification_candidate_shortcut(entry, responses_client, monkeypatch, responses_provider_type):
    monkeypatch.setattr(entry, "get_candidates", lambda: [Candidate("1A", "CHURN")])
    assert responses_provider_type().provider_verify_answer(entry, "CHURN") is True
    responses_client.responses.create.assert_not_called()


@pytest.mark.parametrize("status,payload", [
    (200, {"error": {"code": "server_error", "message": "Upstream failed"}}),
    (200, {**response_data(), "error": {"code": "server_error", "message": "Upstream failed"}}),
    (401, {"error": {"code": 401, "message": "Invalid key"}}),
    (402, {"error": {"code": 402, "message": "Insufficient credits"}}),
    (429, {"error": {"code": 429, "message": "Rate limited"}}),
    (503, {"error": {"code": 503, "message": "No providers available"}}),
])
def test_responses_sdk_rejects_service_errors_without_retrying(
    status, payload, entry, monkeypatch, responses_provider_type,
):
    requests = []

    def send(client, request, **kwargs):
        requests.append(request)
        return httpx.Response(status, json=payload, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    provider = responses_provider_type()
    if status == 200:
        with pytest.raises(ValueError, match=f"{provider.service_name} returned an API error"):
            provider.provider_generate_candidates(entry, ".....", 0)
    else:
        from openai import APIStatusError

        with pytest.raises(APIStatusError) as exc:
            provider.provider_generate_candidates(entry, ".....", 0)
        assert exc.value.status_code == status
    assert len(requests) == 1
    assert provider.provider_verify_answer(entry, "CHURN") is False
    assert len(requests) == 2
    provider.client.close()


@pytest.mark.parametrize("provider_type", [OllamaProvider, AnthropicProvider, OpenAIProvider, OpenRouterProvider])
def test_shared_prompts_and_request_limits(provider_type, entry, monkeypatch):
    client = Mock()
    if provider_type is OllamaProvider:
        client.return_value.json.return_value = {"response": "CHURN"}
        monkeypatch.setattr("providers.ollama_provider.requests.post", client)
        request_mock = client
    elif provider_type is AnthropicProvider:
        monkeypatch.setattr(anthropic_provider, "Anthropic", Mock(return_value=client))
        client.messages.create.return_value = Mock(content=[Mock(text="CHURN")])
        request_mock = client.messages.create
    else:
        monkeypatch.setattr(responses_provider, "OpenAI", Mock(return_value=client))
        client.responses.create.return_value = Response.model_validate(response_data())
        request_mock = client.responses.create
    provider = provider_type()
    for level in (0, 1, 2):
        provider.provider_generate_candidates(entry, "C....", level)
    provider.provider_score_candidates(entry, {"CHURN": Candidate("1A", "CHURN")}, 0)
    provider.provider_verify_answer(entry, "CHURN")
    calls = [call.kwargs for call in request_mock.call_args_list]
    prompts = []
    for index, kwargs in enumerate(calls):
        budget = LLM_VERIFY_MAX_OUTPUT_TOKENS if index == 4 else LLM_MAX_OUTPUT_TOKENS
        if provider_type is OllamaProvider:
            assert kwargs["timeout"] == LLM_TIMEOUT_SECONDS
            assert kwargs["json"]["options"] == {"num_predict": budget}
            prompt = kwargs["json"]["prompt"]
        elif provider_type is AnthropicProvider:
            assert kwargs["max_tokens"] == budget
            assert "output_config" not in kwargs
            prompt = kwargs["messages"][0]["content"]
        else:
            assert kwargs["max_output_tokens"] == budget
            prompt = kwargs["input"]
        assert not {"temperature", "top_p", "top_k", "reasoning"}.intersection(kwargs)
        prompts.append(prompt)
    for level in (0, 1, 2):
        assert prompts[level] == provider._create_generation_prompt(entry, "C....", level)
        assert f"up to {llm.LLM.MAX_CANDIDATES[level]} CANDIDATES" in prompts[level]
        assert ("creative and diverse" in prompts[level]) == (level > 0)
    assert prompts[3] == provider._create_scoring_prompt(entry, {"CHURN": Candidate("1A", "CHURN")})
    if provider_type is not OllamaProvider:
        constructor = anthropic_provider.Anthropic if provider_type is AnthropicProvider else responses_provider.OpenAI
        assert constructor.call_args.kwargs["timeout"] == LLM_TIMEOUT_SECONDS
        assert constructor.call_args.kwargs["max_retries"] == LLM_MAX_RETRIES == 0


def test_ollama_logprob_augmentation_remains_available(entry):
    provider = OllamaProvider()
    candidates = {}
    provider._add_provider_candidates(entry, candidates, {
        "logprobs": [{"token": "CHURN", "logprob": -0.1}]
    }, 0)
    assert candidates["CHURN"].logprob_confidence == pytest.approx(90.5)
