"""Small validated data objects shared by the EventScope modules."""

from pydantic import BaseModel, Field


class Article(BaseModel):
    id: str
    title: str
    text: str
    url: str = ""
    published_date: str = ""
    source_type: str = "pasted text"


class ArticleAnalysis(BaseModel):
    summary: str
    event_name: str = "Unspecified event"
    entities: list[str] = Field(default_factory=list)
    claims: list[str] = Field(default_factory=list)
    developments: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    answer: str
    evidence_sufficient: bool
    citations: list[str] = Field(default_factory=list)


class EventBriefing(BaseModel):
    title: str
    summary: str
    developments: list[str] = Field(default_factory=list)
    article_ids: list[str] = Field(default_factory=list)
