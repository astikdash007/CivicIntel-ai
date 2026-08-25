import json
from pathlib import Path

import numpy as np

from app.ai.embedding_engine import (
    embed_texts,
    cosine_similarity,
)


BENCHMARK_FILE = Path(
    "data/evaluation/civicintel_real_world_benchmark_v2.json"
)

BATCH_SIZE = 16


def load_benchmark() -> list[dict]:
    with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_embeddings_batched(texts: list[str]) -> dict[str, np.ndarray]:
    """
    Generate embeddings in small CPU-friendly batches.

    Each unique text is embedded only once.
    """

    unique_texts = list(dict.fromkeys(texts))

    print(f"Total texts       : {len(texts)}")
    print(f"Unique texts      : {len(unique_texts)}")
    print(f"Batch size        : {BATCH_SIZE}")
    print()

    embeddings = {}

    total_batches = (
        len(unique_texts) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for start in range(0, len(unique_texts), BATCH_SIZE):

        batch = unique_texts[
            start:start + BATCH_SIZE
        ]

        batch_number = start // BATCH_SIZE + 1

        print(
            f"Embedding batch "
            f"{batch_number}/{total_batches} "
            f"({len(batch)} texts)..."
        )

        batch_embeddings = embed_texts(batch)

        for text, embedding in zip(
            batch,
            batch_embeddings,
        ):
            embeddings[text] = embedding

    return embeddings


def calculate_scores(
    pairs: list[dict],
) -> list[dict]:

    texts = []

    for pair in pairs:
        texts.append(pair["a"])
        texts.append(pair["b"])

    print("Generating embeddings...")
    print("Small CPU batches are being used.")

    embeddings = generate_embeddings_batched(texts)

    results = []

    for pair in pairs:

        embedding_a = embeddings[pair["a"]]
        embedding_b = embeddings[pair["b"]]

        score = cosine_similarity(
            embedding_a,
            embedding_b,
        )

        results.append(
            {
                "score": score,
                "expected": pair["expected_similar"],
                "category": pair.get("category"),
            }
        )

    return results


def evaluate_threshold(
    scores: list[dict],
    threshold: float,
) -> dict:

    tp = tn = fp = fn = 0

    similar_scores = []
    different_scores = []

    for item in scores:

        score = item["score"]
        expected = item["expected"]

        predicted = score >= threshold

        if expected:
            similar_scores.append(score)
        else:
            different_scores.append(score)

        if predicted and expected:
            tp += 1
        elif not predicted and not expected:
            tn += 1
        elif predicted and not expected:
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "avg_similar": float(
            np.mean(similar_scores)
        ),
        "avg_different": float(
            np.mean(different_scores)
        ),
    }


def main():

    print("=" * 78)
    print("CIVICINTEL REAL-WORLD SEMANTIC EVALUATION")
    print("=" * 78)

    print("\nLoading benchmark...")

    pairs = load_benchmark()

    print(f"Pairs evaluated: {len(pairs)}")
    print()

    # ---------------------------------------------------------
    # STEP 1 — Generate embeddings once
    # ---------------------------------------------------------

    scores = calculate_scores(pairs)

    print("\nEmbeddings generated successfully.")

    # ---------------------------------------------------------
    # STEP 2 — Test thresholds
    # ---------------------------------------------------------

    thresholds = [
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
    ]

    results = []

    for threshold in thresholds:

        results.append(
            evaluate_threshold(
                scores,
                threshold,
            )
        )

    # ---------------------------------------------------------
    # STEP 3 — Display results
    # ---------------------------------------------------------

    print("\n" + "=" * 78)
    print("REAL-WORLD THRESHOLD PERFORMANCE")
    print("=" * 78)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'TP':<7}"
        f"{'TN':<7}"
        f"{'FP':<7}"
        f"{'FN':<7}"
    )

    print("-" * 78)

    for result in results:

        print(
            f"{result['threshold']:<12.2f}"
            f"{result['accuracy']:<12.3f}"
            f"{result['precision']:<12.3f}"
            f"{result['recall']:<12.3f}"
            f"{result['f1']:<12.3f}"
            f"{result['tp']:<7}"
            f"{result['tn']:<7}"
            f"{result['fp']:<7}"
            f"{result['fn']:<7}"
        )

    # ---------------------------------------------------------
    # STEP 4 — Best threshold
    # ---------------------------------------------------------

    best = max(
        results,
        key=lambda result: result["f1"],
    )

    print("\n" + "=" * 78)
    print("BEST REAL-WORLD THRESHOLD")
    print("=" * 78)

    print(f"Threshold : {best['threshold']:.2f}")
    print(f"Accuracy  : {best['accuracy']:.3f}")
    print(f"Precision : {best['precision']:.3f}")
    print(f"Recall    : {best['recall']:.3f}")
    print(f"F1        : {best['f1']:.3f}")

    print("\nConfusion Matrix")
    print("-" * 30)

    print(f"True Positives : {best['tp']}")
    print(f"True Negatives : {best['tn']}")
    print(f"False Positives: {best['fp']}")
    print(f"False Negatives: {best['fn']}")

    print("\nSimilarity Statistics")
    print("-" * 30)

    print(
        f"Average similar score  : "
        f"{best['avg_similar']:.4f}"
    )

    print(
        f"Average different score: "
        f"{best['avg_different']:.4f}"
    )

    print("\n" + "=" * 78)
    print("REAL-WORLD EVALUATION COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()