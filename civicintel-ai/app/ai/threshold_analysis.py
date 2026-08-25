from app.ai.embedding_engine import cosine_similarity, embed_texts
from app.ai.evaluation_dataset import EVALUATION_PAIRS


THRESHOLDS = [
    0.40,
    0.41,
    0.42,
    0.43,
    0.44,
    0.45,
    0.46,
    0.47,
    0.48,
    0.49,
    0.50,
    0.51,
    0.52,
    0.53,
    0.54,
    0.55,
]

def calculate_metrics(scores, expected, threshold):
    predictions = [
        score >= threshold
        for score in scores
    ]

    tp = sum(
        predicted and actual
        for predicted, actual in zip(predictions, expected)
    )

    tn = sum(
        not predicted and not actual
        for predicted, actual in zip(predictions, expected)
    )

    fp = sum(
        predicted and not actual
        for predicted, actual in zip(predictions, expected)
    )

    fn = sum(
        not predicted and actual
        for predicted, actual in zip(predictions, expected)
    )

    accuracy = (tp + tn) / len(expected)

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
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
    }


def main():
    texts = []

    for pair in EVALUATION_PAIRS:
        texts.extend([pair["a"], pair["b"]])

    embeddings = embed_texts(texts)

    scores = []
    expected = []

    for i, pair in enumerate(EVALUATION_PAIRS):
        a = embeddings[i * 2]
        b = embeddings[i * 2 + 1]

        scores.append(cosine_similarity(a, b))
        expected.append(pair["expected_similar"])

    results = [
        calculate_metrics(scores, expected, threshold)
        for threshold in THRESHOLDS
    ]

    print("=" * 85)
    print("CIVICINTEL THRESHOLD CALIBRATION")
    print("=" * 85)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'TP':<6}"
        f"{'TN':<6}"
        f"{'FP':<6}"
        f"{'FN':<6}"
    )

    print("-" * 85)

    for result in results:
        print(
            f"{result['threshold']:<12.2f}"
            f"{result['accuracy']:<12.3f}"
            f"{result['precision']:<12.3f}"
            f"{result['recall']:<12.3f}"
            f"{result['f1']:<12.3f}"
            f"{result['tp']:<6}"
            f"{result['tn']:<6}"
            f"{result['fp']:<6}"
            f"{result['fn']:<6}"
        )

    best = max(results, key=lambda x: x["f1"])

    print("\n" + "=" * 85)
    print("BEST INITIAL THRESHOLD")
    print("=" * 85)

    print(f"Threshold : {best['threshold']:.2f}")
    print(f"Accuracy  : {best['accuracy']:.3f}")
    print(f"Precision : {best['precision']:.3f}")
    print(f"Recall    : {best['recall']:.3f}")
    print(f"F1        : {best['f1']:.3f}")

    print("\nNOTE:")
    print(
        "This threshold is only an initial calibration result "
        "from our small evaluation dataset."
    )
    print(
        "It is NOT yet the final production threshold."
    )


if __name__ == "__main__":
    main()