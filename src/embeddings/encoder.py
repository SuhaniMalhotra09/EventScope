"""Lazy local sentence embedding model."""

import os


class Encoder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("EVENTSCOPE_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self._model = None

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
