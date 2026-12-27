"""Chroma-backed article chunk storage with source metadata."""

import os
from pathlib import Path

from src.embeddings.encoder import Encoder
from src.models import Article
from src.preprocessing.text import chunk_text


def join_article_chunks(chunks: list[tuple[int, str]], overlap: int = 120) -> str:
    """Rebuild normalized article text from ordered overlapping word chunks."""
    ordered = [text.split() for _, text in sorted(chunks, key=lambda item: item[0])]
    if not ordered:
        return ""
    words = ordered[0]
    for chunk_words in ordered[1:]:
        words.extend(chunk_words[min(overlap, len(chunk_words)):])
    return " ".join(words)


def format_query_results(result: dict) -> list[dict]:
    """Convert Chroma's nested response into stable passage records."""
    if not result.get("ids") or not result["ids"]:
        return []
    return [
        {"text": document, "metadata": metadata, "distance": float(distance), "id": chunk_id}
        for document, metadata, distance, chunk_id in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], result["ids"][0]
        )
    ]


class ArticleStore:
    def __init__(self, path: str | None = None, encoder: Encoder | None = None):
        import chromadb

        store_path = path or os.getenv("EVENTSCOPE_DATA_DIR", "data/chroma")
        Path(store_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=store_path)
        self.collection = self.client.get_or_create_collection("eventscope_articles")
        self.encoder = encoder or Encoder()

    def has_article(self, article: Article) -> bool:
        return bool(self.collection.get(where={"article_id": article.id}, limit=1).get("ids"))

    def add_article(self, article: Article, chunk_size: int = 900, overlap: int = 120) -> bool:
        if self.has_article(article):
            return False
        chunks = chunk_text(article.text, chunk_size, overlap)
        if not chunks:
            raise ValueError("Cannot store an article with no text.")
        ids = [f"{article.id}:{index}" for index in range(len(chunks))]
        metadata = [{"article_id": article.id, "title": article.title, "url": article.url,
                     "published_date": article.published_date, "source_type": article.source_type,
                     "chunk_index": index} for index in range(len(chunks))]
        self.collection.add(ids=ids, documents=chunks, metadatas=metadata,
                            embeddings=self.encoder.encode(chunks))
        return True

    def search(self, query: str, limit: int = 5) -> list[dict]:
        if not query.strip() or self.collection.count() == 0:
            return []
        result = self.collection.query(query_embeddings=self.encoder.encode([query]), n_results=min(limit, self.collection.count()))
        return format_query_results(result)

    def articles(self) -> list[dict]:
        result = self.collection.get(include=["metadatas"])
        unique = {}
        for metadata in result.get("metadatas", []):
            if metadata:
                unique[metadata["article_id"]] = {"id": metadata["article_id"], **metadata}
        return list(unique.values())

    def articles_with_text(self, overlap: int = 120) -> list[Article]:
        """Reconstruct article records from existing chunks without writing to Chroma."""
        result = self.collection.get(include=["documents", "metadatas"])
        grouped: dict[str, dict] = {}
        for document, metadata in zip(result.get("documents", []), result.get("metadatas", [])):
            if not document or not metadata or not metadata.get("article_id"):
                continue
            article_id = metadata["article_id"]
            record = grouped.setdefault(article_id, {"metadata": metadata, "chunks": []})
            record["chunks"].append((int(metadata.get("chunk_index", 0)), document))

        articles = []
        for article_id, record in grouped.items():
            metadata = record["metadata"]
            text = join_article_chunks(record["chunks"], overlap=overlap)
            if not text:
                continue
            articles.append(Article(
                id=article_id,
                title=metadata.get("title") or "Untitled article",
                text=text,
                url=metadata.get("url") or "",
                published_date=metadata.get("published_date") or "",
                source_type=metadata.get("source_type") or "pasted text",
            ))
        return articles
