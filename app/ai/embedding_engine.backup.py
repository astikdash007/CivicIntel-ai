from functools import lru_cache

import numpy as np
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_text(text: str) -> np.ndarray:
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True,
    )

    return np.asarray(embedding, dtype=np.float32)


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        raise ValueError("Texts cannot be empty.")

    if any(not text or not text.strip() for text in texts):
        raise ValueError("Texts cannot contain empty values.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
    )

    return np.asarray(embeddings, dtype=np.float32)


def cosine_similarity(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
) -> float:
    return float(np.dot(embedding_a, embedding_b))