"""
CivicIntel AI Engine - Production Semantic Embedding Service

Provides transformer-based vector embeddings for civic issue complaints, city profiles,
and policy documents. Uses Qwen3-Embedding-0.6B for 1024-dimensional normalized representations.
"""

from functools import lru_cache
from typing import Any, Sequence

import numpy as np
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer

# Model configuration constants
MODEL_NAME: str = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_DIMENSION: int = 1024
DEFAULT_BATCH_SIZE: int = 16
NORMALIZATION_TOLERANCE: float = 1e-5


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the Hugging Face SentenceTransformer model instance."""
    model = SentenceTransformer(MODEL_NAME)
    model.eval()
    return model


def _validate_text(text: str) -> None:
    """Ensure input is a valid non-empty string."""
    if not isinstance(text, str):
        raise TypeError(f"Expected input string, received {type(text).__name__}.")
    if not text.strip():
        raise ValueError("Input text cannot be empty or whitespace-only.")


def _validate_texts(texts: Sequence[str]) -> None:
    """Ensure sequence of input texts is valid and non-empty."""
    if not isinstance(texts, (list, tuple)):
        raise TypeError("Texts must be provided as a list or tuple of strings.")
    if len(texts) == 0:
        raise ValueError("Input texts sequence cannot be empty.")
    for idx, text in enumerate(texts):
        try:
            _validate_text(text)
        except (TypeError, ValueError) as err:
            raise type(err)(f"Invalid text at index {idx}: {err}") from err


def _validate_embedding(embedding: np.ndarray) -> np.ndarray:
    """Validate 1D embedding shape, finiteness, and L2 unit-norm standard."""
    arr = np.asarray(embedding, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D embedding array, got shape {arr.shape}.")
    if arr.shape[0] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIMENSION}, got {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding array contains NaN or infinite values.")

    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Embedding array has zero magnitude.")

    arr = arr / norm
    final_norm = float(np.linalg.norm(arr))
    if not np.isclose(final_norm, 1.0, atol=NORMALIZATION_TOLERANCE):
        raise ValueError(f"Unit normalization failure. Norm: {final_norm:.8f}")

    return arr.astype(np.float32, copy=False)


def _validate_embedding_matrix(embeddings: np.ndarray, expected_count: int) -> np.ndarray:
    """Validate 2D embedding matrix shape, finiteness, and L2 unit-norm standard."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {matrix.shape}.")
    if matrix.shape[0] != expected_count:
        raise ValueError(
            f"Matrix row count mismatch: expected {expected_count}, got {matrix.shape[0]}."
        )
    if matrix.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIMENSION}, got {matrix.shape[1]}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Embedding matrix contains NaN or infinite values.")

    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("One or more embeddings in batch have zero magnitude.")

    matrix = matrix / norms[:, np.newaxis]
    final_norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(final_norms, 1.0, atol=NORMALIZATION_TOLERANCE):
        raise ValueError("Unit normalization failure in batch embedding matrix.")

    return matrix.astype(np.float32, copy=False)


_EMBEDDING_CACHE: dict[str, np.ndarray] = {}


def embed_text(text: str) -> np.ndarray:
    """
    Generate normalized float32 semantic vector for a single text input.

    Args:
        text: Input string (complaint, issue, policy text).

    Returns:
        np.ndarray: Normalized vector of shape (1024,).
    """
    _validate_text(text)
    if text in _EMBEDDING_CACHE:
        return _EMBEDDING_CACHE[text]

    model = get_embedding_model()
    raw_vector = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    validated = _validate_embedding(raw_vector)
    _EMBEDDING_CACHE[text] = validated
    return validated


def embed_texts(texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
    """
    Generate normalized float32 semantic vector matrix for a sequence of text inputs.

    Args:
        texts: Sequence of input strings.
        batch_size: Batch size for model inference.

    Returns:
        np.ndarray: Normalized matrix of shape (N, 1024).
    """
    _validate_texts(texts)
    if not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    missing_texts = [t for t in texts if t not in _EMBEDDING_CACHE]

    if missing_texts:
        model = get_embedding_model()
        raw_matrix = model.encode(
            missing_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        validated_matrix = _validate_embedding_matrix(raw_matrix, expected_count=len(missing_texts))
        for text, vec in zip(missing_texts, validated_matrix):
            _EMBEDDING_CACHE[text] = vec

    result_matrix = np.vstack([_EMBEDDING_CACHE[t] for t in texts]).astype(np.float32, copy=False)
    return result_matrix



def cosine_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1D vector embeddings.

    Returns score in [-1.0, 1.0].
    """
    vec_a = np.asarray(embedding_a, dtype=np.float32)
    vec_b = np.asarray(embedding_b, dtype=np.float32)

    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError("Both input embeddings must be 1D vectors.")
    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Embedding shape mismatch: {vec_a.shape} vs {vec_b.shape}.")
    if vec_a.shape[0] != EMBEDDING_DIMENSION:
        raise ValueError(f"Expected dimension {EMBEDDING_DIMENSION}, got {vec_a.shape[0]}.")

    if not np.all(np.isfinite(vec_a)) or not np.all(np.isfinite(vec_b)):
        raise ValueError("Input embeddings contain non-finite numbers.")

    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        raise ValueError("Cannot calculate similarity with zero-magnitude vectors.")

    sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


def embedding_health_check() -> dict[str, Any]:
    """Perform quick functional verification of the embedding model."""
    sample_text = "Street light broken near main market intersection."
    vector = embed_text(sample_text)
    norm = float(np.linalg.norm(vector))
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "dimension": int(vector.shape[0]),
        "dtype": str(vector.dtype),
        "normalized": bool(np.isclose(norm, 1.0, atol=NORMALIZATION_TOLERANCE)),
        "norm": round(norm, 8),
    }


if __name__ == "__main__":
    print("=== CivicIntel Embedding Engine Health Check ===")
    health_info = embedding_health_check()
    for key, val in health_info.items():
        print(f"{key:15}: {val}")

