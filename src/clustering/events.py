"""Simple greedy grouping by embedding cosine similarity."""

from src.embeddings.encoder import Encoder
from src.models import Article


def cluster_articles(articles: list[Article], encoder: Encoder, threshold: float = 0.72) -> list[list[Article]]:
    """Group articles by normalized embedding similarity (greedy MVP)."""
    if not articles:
        return []
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    vectors = encoder.encode([f"{article.title}\n{article.text[:1800]}" for article in articles])
    groups: list[list[int]] = []
    for index, vector in enumerate(vectors):
        best_group, best_score = None, -1.0
        for group_index, group in enumerate(groups):
            representative = vectors[group[0]]
            score = sum(a * b for a, b in zip(vector, representative))
            if score > best_score:
                best_group, best_score = group_index, score
        if best_group is not None and best_score >= threshold:
            groups[best_group].append(index)
        else:
            groups.append([index])
    return [[articles[index] for index in group] for group in groups]
