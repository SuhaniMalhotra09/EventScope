"""Lazy local sentence embedding model."""

import os


class Encoder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("EVENTSCOPE_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        # Sentence Transformers otherwise prefers an available MPS device on Apple Silicon.
        self.device = "cpu"
        self._model = None

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            device=self.device,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
