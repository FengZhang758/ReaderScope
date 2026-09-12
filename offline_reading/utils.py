import time
from functools import lru_cache, wraps

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer, util

from online_writing.config.config import Config


class SemanticSimilarity:
    _instance = None

    def __new__(
        cls,
        model_name=Config.embedding_model_name,
        device=Config.embedding_model_device,
    ):
        if cls._instance is None:
            cls._instance = super(SemanticSimilarity, cls).__new__(cls)
            cls._instance._model = None
            cls._instance._model_name = model_name
            cls._instance._device = device
        return cls._instance

    @property
    def model(self):
        if self._model is None:
            self._model = SentenceTransformer(self._model_name, device=self._device)
        return self._model

    def _normalize(self, x):
        x = x.astype(np.float32)
        return x / (np.linalg.norm(x) + 1e-12)

    @lru_cache(maxsize=5000)
    def encode(self, text: str):
        emb = self.model.encode([text])[0]
        return self._normalize(emb)

    def batch_encode(self, texts):
        embeddings = self.model.encode(texts)
        normalized_embeddings = []
        for emb in embeddings:
            normalized_embeddings.append(self._normalize(emb))
        return np.array(normalized_embeddings)

    def similarity(self, text1: str, text2: str):
        emb1 = self.encode(text1)
        emb2 = self.encode(text2)
        return float(util.cos_sim(emb1, emb2).item())

    def similarity_emb(self, emb1, emb2):
        return float(util.cos_sim(emb1, emb2).item())


semantic_sim = SemanticSimilarity()


def async_timer(func):
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.perf_counter()

        try:
            result = await func(*args, **kwargs)
            return result
        finally:
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            logger.debug(
                "Function '{}' completed in {:.4f} seconds",
                func.__name__,
                elapsed_time,
            )

    return wrapper
