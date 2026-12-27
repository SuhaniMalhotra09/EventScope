"""Atomic JSON persistence for article records and their LLM analyses."""

import json
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from src.models import Article, ArticleAnalysis


class AnalysisRepository:
    """Store analysis results separately from Chroma's article chunks."""

    def __init__(self, path: str | Path = "data/processed/article_analyses.json"):
        self.path = Path(path)

    def load(self) -> dict[str, tuple[Article, ArticleAnalysis]]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Persisted article analysis data must be a JSON object.")
            if payload.get("version") != 1 or not isinstance(payload.get("records"), dict):
                raise ValueError("Unsupported article analysis file format.")
            records = {}
            for article_id, row in payload["records"].items():
                article = Article.model_validate(row["article"])
                analysis = ArticleAnalysis.model_validate(row["analysis"])
                if article.id != article_id:
                    raise ValueError(f"Article ID mismatch for persisted record {article_id}.")
                records[article_id] = (article, analysis)
            return records
        except (json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
            raise ValueError(f"Could not read persisted article analyses at {self.path}: {exc}") from exc

    def save(self, article: Article, analysis: ArticleAnalysis) -> None:
        records = self.load()
        records[article.id] = (article, analysis)
        payload = {
            "version": 1,
            "records": {
                article_id: {"article": saved_article.model_dump(), "analysis": saved_analysis.model_dump()}
                for article_id, (saved_article, saved_analysis) in records.items()
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(payload, temporary, ensure_ascii=False, indent=2)
                temporary.write("\n")
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
