from app.ai.embedding_engine import cosine_similarity, embed_texts
from app.ai.evaluation_dataset import EVALUATION_PAIRS


THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]


def main():
    texts = []

    for pair in EVALUATION_PAIRS:
        texts.extend([pair["a"], pair["b"]])

    embeddings = embed_texts(texts)

    results = []

    for i, pair in enumerate(EVALUATION_PAIRS):
        score = cosine_similarity(
            embeddings[i * 2],
            embeddings[i * 2 + 1],
        )

        results.append({
            "index": i + 1,
            "a": pair["a"],
            "b": pair["b"],
            "score": score,
            "expected": pair["expected_similar"],
            "category": pair["category"],
        })

    print("=" * 80)
    print("CIVICINTEL ERROR ANALYSIS")
    print("=" * 80)

    for threshold in THRESHOLDS:
        false_positives = [
            r for r in results
            if r["score"] >= threshold
            and r["expected"] is False
        ]

        false_negatives = [
            r for r in results
            if r["score"] < threshold
            and r["expected"] is True
        ]

        print(f"\n{'=' * 80}")
        print(f"THRESHOLD: {threshold:.2f}")
        print(f"{'=' * 80}")

        print(f"\nFALSE POSITIVES: {len(false_positives)}")

        for r in false_positives:
            print(f"\nPair {r['index']} | {r['category']}")
            print(f"A: {r['a']}")
            print(f"B: {r['b']}")
            print(f"Similarity: {r['score']:.4f}")
            print("Expected: DIFFERENT")
            print("Predicted: SIMILAR")

        print(f"\nFALSE NEGATIVES: {len(false_negatives)}")

        for r in false_negatives:
            print(f"\nPair {r['index']} | {r['category']}")
            print(f"A: {r['a']}")
            print(f"B: {r['b']}")
            print(f"Similarity: {r['score']:.4f}")
            print("Expected: SIMILAR")
            print("Predicted: DIFFERENT")


if __name__ == "__main__":
    main()