from app.ai.embedding_engine import (
    cosine_similarity,
    embed_texts,
)
from app.ai.evaluation_dataset import EVALUATION_PAIRS


def main() -> None:
    texts = []

    for pair in EVALUATION_PAIRS:
        texts.append(pair["a"])
        texts.append(pair["b"])

    embeddings = embed_texts(texts)

    correct = 0

    results = []

    for i, pair in enumerate(EVALUATION_PAIRS):
        a = embeddings[i * 2]
        b = embeddings[i * 2 + 1]

        score = cosine_similarity(a, b)

        results.append(
            {
                "score": score,
                "expected": pair["expected_similar"],
                "category": pair["category"],
            }
        )

    similar_scores = [
        r["score"]
        for r in results
        if r["expected"] is True
    ]

    different_scores = [
        r["score"]
        for r in results
        if r["expected"] is False
    ]

    # Initial threshold.
    # We deliberately do NOT call this the production threshold yet.
    threshold = 0.70

    for result in results:
        predicted = result["score"] >= threshold

        if predicted == result["expected"]:
            correct += 1

    accuracy = correct / len(results)

    print("=" * 70)
    print("CIVICINTEL EMBEDDING EVALUATION")
    print("=" * 70)

    print(f"\nPairs evaluated: {len(results)}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.3f}")

    print(
        f"\nAverage similar score: "
        f"{sum(similar_scores) / len(similar_scores):.4f}"
    )

    print(
        f"Average different score: "
        f"{sum(different_scores) / len(different_scores):.4f}"
    )

    print("\nDetailed results")
    print("-" * 70)

    for i, result in enumerate(results, start=1):
        print(
            f"Pair {i:02d} | "
            f"{result['category']:<18} | "
            f"score={result['score']:.4f} | "
            f"expected={result['expected']}"
        )

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()