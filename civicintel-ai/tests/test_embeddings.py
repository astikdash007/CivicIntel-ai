import numpy as np
import pytest

from app.ai.embedding_engine import (
    cosine_similarity,
    embed_text,
    embed_texts,
)


def test_embedding_shape():
    embedding = embed_text(
        "No doctor is available at the village health centre."
    )

    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (1024,)


def test_batch_embeddings():
    embeddings = embed_texts(
        [
            "No doctor is available.",
            "The village road is damaged.",
        ]
    )

    assert embeddings.shape == (2, 1024)


def test_semantic_similarity():
    a = embed_text(
        "There is no doctor available at the village health centre."
    )

    b = embed_text(
        "The local healthcare facility has no medical staff."
    )

    c = embed_text(
        "Street lights in Ward 8 are not working."
    )

    similar_score = cosine_similarity(a, b)
    different_score = cosine_similarity(a, c)

    assert similar_score > different_score
    assert similar_score > 0.7


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        embed_text("")