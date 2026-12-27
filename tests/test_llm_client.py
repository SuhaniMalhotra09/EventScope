import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import src.llm.client as llm_client
from src.models import Article, ArticleAnalysis


def make_service(monkeypatch, content=None):
    fake_client = MagicMock()
    if content is not None:
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
    constructor = MagicMock(return_value=fake_client)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "OpenAI", constructor)
    service = llm_client.LLMService()
    return service, fake_client, constructor


def test_initializes_openai_sdk_for_groq(monkeypatch):
    _, _, constructor = make_service(monkeypatch)
    constructor.assert_called_once_with(
        api_key="test-groq-key",
        base_url="https://api.groq.com/openai/v1",
        max_retries=0,
    )


def test_model_name_can_be_configured(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "account-model-id")
    monkeypatch.setattr(llm_client, "OpenAI", MagicMock(return_value=MagicMock()))
    assert llm_client.LLMService().model == "account-model-id"


def test_missing_groq_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm_client.LLMServiceError, match="GROQ_API_KEY"):
        llm_client.LLMService()


def test_article_analysis_uses_mocked_json_response(monkeypatch):
    service, fake_client, _ = make_service(
        monkeypatch,
        json.dumps({"summary": "A summary", "event_name": "A meeting", "entities": ["City"],
                    "claims": ["The meeting occurred"], "developments": ["A vote followed"]}),
    )
    article = Article(id="a1", title="Meeting", text="The article text")
    result = service.analyse(article)
    assert isinstance(result, ArticleAnalysis)
    assert result.event_name == "A meeting"
    request = fake_client.chat.completions.create.call_args.kwargs
    assert request["model"] == "openai/gpt-oss-20b"
    assert request["response_format"] == {"type": "json_object"}


def test_answer_preserves_passage_citation_validation(monkeypatch):
    service, _, _ = make_service(
        monkeypatch,
        json.dumps({"answer": "The report says so.", "evidence_sufficient": True,
                    "citations": ["a:0", "not-retrieved"]}),
    )
    passages = [{"id": "a:0", "text": "Evidence", "metadata": {"article_id": "a", "title": "News"}}]
    result = service.answer("What does the report state?", passages)
    assert result.citations == ["a:0"]
    assert result.evidence_sufficient is True


def test_briefing_filters_unknown_article_ids(monkeypatch):
    service, _, _ = make_service(
        monkeypatch,
        json.dumps({"title": "Briefing", "summary": "Summary", "developments": [],
                    "article_ids": ["a1", "unknown"]}),
    )
    article = Article(id="a1", title="Report", text="Text")
    analysis = ArticleAnalysis(summary="Summary")
    result = service.generate_briefing([article], [analysis])
    assert result.article_ids == ["a1"]


@pytest.mark.parametrize(
    ("exception_name", "status_code", "expected"),
    [
        ("AuthenticationError", None, "authentication failed"),
        ("RateLimitError", None, "rate limit reached"),
        ("APIStatusError", 404, "unavailable or unsupported"),
    ],
)
def test_provider_errors_are_reported_without_leaking_details(monkeypatch, exception_name, status_code, expected):
    service, fake_client, _ = make_service(monkeypatch)
    error_type = type(f"Fake{exception_name}", (Exception,), {"status_code": status_code})
    monkeypatch.setattr(llm_client, exception_name, error_type)
    fake_client.chat.completions.create.side_effect = error_type("model missing or provider rejected request")
    with pytest.raises(llm_client.LLMServiceError, match=expected):
        service._json("system", "prompt")


def test_malformed_json_response_is_reported(monkeypatch):
    service, _, _ = make_service(monkeypatch, "not JSON")
    with pytest.raises(llm_client.LLMServiceError, match="malformed response"):
        service._json("system", "prompt")


def test_non_object_json_response_is_reported(monkeypatch):
    service, _, _ = make_service(monkeypatch, "[1, 2]")
    with pytest.raises(llm_client.LLMServiceError, match="unexpected format"):
        service._json("system", "prompt")


def test_invalid_model_output_fails_validation_gracefully(monkeypatch):
    service, _, _ = make_service(monkeypatch, json.dumps({"summary": "Malformed fields", "entities": "not a list"}))
    article = Article(id="a1", title="Meeting", text="Text")
    with pytest.raises(llm_client.LLMServiceError, match="expected response format"):
        service.analyse(article)
