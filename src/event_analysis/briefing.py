"""Consolidate analyses into an evidence-aware event briefing."""

from src.models import Article, ArticleAnalysis, EventBriefing


def build_briefing(articles: list[Article], analyses: list[ArticleAnalysis], llm) -> EventBriefing:
    """Delegate briefing generation to the LLM service's public interface."""
    return llm.generate_briefing(articles, analyses)
