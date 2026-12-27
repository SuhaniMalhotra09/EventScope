from src.models import Answer
from src.retrieval.evidence import enforce_source_attribution


def test_answer_citations_are_limited_to_retrieved_sources():
    answer = Answer(answer="Supported.", evidence_sufficient=True, citations=["a:0", "unknown", "a:0"])
    passages = [{"id": "a:0", "metadata": {"article_id": "a"}}]
    result = enforce_source_attribution(answer, passages)
    assert result.citations == ["a:0"]
    assert result.evidence_sufficient is True


def test_no_valid_citation_marks_evidence_insufficient():
    answer = Answer(answer="Maybe.", evidence_sufficient=True, citations=["unknown"])
    result = enforce_source_attribution(answer, [{"id": "a:0", "metadata": {"article_id": "a"}}])
    assert result.citations == []
    assert result.evidence_sufficient is False
