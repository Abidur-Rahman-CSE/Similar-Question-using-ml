from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


class SentenceEmbedder:
    def __init__(
        self,
        model_name: str,
        fallback_model: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
    ) -> None:
        self.batch_size = batch_size
        self.model_name = model_name
        self.fallback_model = fallback_model
        self.model = self._load_model(model_name, fallback_model)
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        logger.info("Embedding model loaded: %s (dim=%d)", self.model_name, self.dimension)

    def _load_model(self, primary: str, fallback: str) -> SentenceTransformer:
        try:
            self.model_name = primary
            return SentenceTransformer(primary, device="cpu")
        except Exception:
            logger.exception("Failed to load embedding model '%s'; falling back to '%s'", primary, fallback)
            self.model_name = fallback
            return SentenceTransformer(fallback, device="cpu")

    def encode(self, texts: Iterable[str], batch_size: int | None = None) -> np.ndarray:
        values = list(texts)
        if not values:
            return np.empty((0, self.dimension), dtype=np.float32)
        emb = self.model.encode(
            values,
            batch_size=batch_size or self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

