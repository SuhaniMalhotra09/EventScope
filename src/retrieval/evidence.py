"""Rules that keep answer citations tied to retrieved source records."""

from src.models import Answer


def enforce_source_attribution(answer: Answer, passages: list[dict]) -> Answer:
    """Keep citations limited to passage IDs present in retrieval results."""
    allowed = {hit["id"] for hit in passages}
    answer.citations = list(dict.fromkeys(citation for citation in answer.citations if citation in allowed))
    if not passages or not answer.citations:
        answer.evidence_sufficient = False
    return answer
