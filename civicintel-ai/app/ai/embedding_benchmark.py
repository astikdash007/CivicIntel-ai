import time

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.dot(a, b)
        / (np.linalg.norm(a) * np.linalg.norm(b))
    )


def main() -> None:
    print("=" * 70)
    print("CIVICINTEL EMBEDDING ENGINE BENCHMARK")
    print("=" * 70)

    print(f"\nLoading model: {MODEL_NAME}")

    start = time.perf_counter()

    model = SentenceTransformer(MODEL_NAME)

    load_time = time.perf_counter() - start

    print(f"Model loaded in: {load_time:.2f}s")
    print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")

    pairs = [
        (
            "There is no doctor available at the village health centre.",
            "The local healthcare facility has no medical staff.",
            True,
        ),
        (
            "The village road becomes unusable during the monsoon.",
            "Heavy rain causes the rural road to flood every year.",
            True,
        ),
        (
            "There is no doctor available at the village health centre.",
            "Street lights in Ward 8 are not working.",
            False,
        ),
        (
            "Farmers do not have access to irrigation water.",
            "The agricultural fields lack reliable irrigation facilities.",
            True,
        ),
        (
            "The government school has no functional toilets.",
            "The village school lacks usable sanitation facilities.",
            True,
        ),
    ]

    texts = []

    for a, b, _ in pairs:
        texts.extend([a, b])

    print("\nGenerating embeddings...")

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    inference_time = time.perf_counter() - start

    print(f"\nTotal inference time: {inference_time:.2f}s")
    print(f"Texts embedded: {len(texts)}")

    print("\nSemantic similarity results")
    print("-" * 70)

    for i, (a, b, expected_similar) in enumerate(pairs):
        emb_a = embeddings[i * 2]
        emb_b = embeddings[i * 2 + 1]

        score = cosine_similarity(emb_a, emb_b)

        expected = "SIMILAR" if expected_similar else "DIFFERENT"

        print(f"\nPair {i + 1}")
        print(f"A: {a}")
        print(f"B: {b}")
        print(f"Similarity: {score:.4f}")
        print(f"Expected: {expected}")

    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()