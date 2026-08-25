import json
import re
from collections import Counter


INPUT_FILE = (
    "data/evaluation/"
    "civicintel_real_world_benchmark_v2.json"
)


def words(text):
    return re.findall(
        r"[a-zA-Z]+",
        text.lower(),
    )


def vocabulary_ratio(text):
    w = words(text)

    if not w:
        return 0.0

    return len(set(w)) / len(w)


def repetition_ratio(text):
    w = words(text)

    if not w:
        return 0.0

    counts = Counter(w)

    repeated = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )

    return repeated / len(w)


def word_jaccard(a, b):
    set_a = set(words(a))
    set_b = set(words(b))

    if not set_a or not set_b:
        return 0.0

    intersection = len(
        set_a.intersection(set_b)
    )

    union = len(
        set_a.union(set_b)
    )

    return intersection / union


def inspect_text(text):

    w = words(text)

    return {
        "chars": len(text),
        "words": len(w),
        "vocab_ratio": vocabulary_ratio(text),
        "repetition_ratio": repetition_ratio(text),
    }


def inspect_pair(pair):

    a = pair["a"]
    b = pair["b"]

    stats_a = inspect_text(a)
    stats_b = inspect_text(b)

    similarity = word_jaccard(a, b)

    return {
        "a": stats_a,
        "b": stats_b,
        "jaccard": similarity,
    }


def main():

    with open(
        INPUT_FILE,
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    print("=" * 80)
    print("CIVICINTEL BENCHMARK QUALITY AUDIT V2")
    print("=" * 80)

    print(
        f"\nTotal pairs: {len(data)}"
    )

    # ==================================================
    # TEXT-LEVEL ANALYSIS
    # ==================================================

    texts = []

    for pair in data:

        texts.append(
            (
                pair["a"],
                pair["source"],
                pair["expected_similar"],
            )
        )

        texts.append(
            (
                pair["b"],
                pair["source"],
                pair["expected_similar"],
            )
        )

    print(
        f"Total texts: {len(texts)}"
    )

    stats = [
        inspect_text(text)
        for text, _, _ in texts
    ]

    print("\nTEXT STATISTICS")
    print("-" * 80)

    print(
        "Average characters:",
        round(
            sum(x["chars"] for x in stats)
            / len(stats),
            1,
        ),
    )

    print(
        "Average words:",
        round(
            sum(x["words"] for x in stats)
            / len(stats),
            1,
        ),
    )

    print(
        "Average vocabulary ratio:",
        round(
            sum(x["vocab_ratio"] for x in stats)
            / len(stats),
            3,
        ),
    )

    print(
        "Average repetition ratio:",
        round(
            sum(x["repetition_ratio"] for x in stats)
            / len(stats),
            3,
        ),
    )

    # ==================================================
    # LOW-INFORMATION TEXTS
    # ==================================================

    suspicious_texts = []

    for text, source, label in texts:

        s = inspect_text(text)

        if (
            s["words"] <= 8
            or s["vocab_ratio"] < 0.45
            or s["repetition_ratio"] > 0.35
        ):
            suspicious_texts.append(
                (
                    text,
                    source,
                    label,
                    s,
                )
            )

    print("\nSUSPICIOUS TEXTS")
    print("-" * 80)

    print(
        "Suspicious texts:",
        len(suspicious_texts),
        "/",
        len(texts),
    )

    for i, (
        text,
        source,
        label,
        s,
    ) in enumerate(
        suspicious_texts[:20],
        1,
    ):

        print(
            f"\n#{i}"
        )

        print(
            "Source:",
            source,
        )

        print(
            "Label:",
            label,
        )

        print(
            "Chars:",
            s["chars"],
            "Words:",
            s["words"],
            "Vocab:",
            round(
                s["vocab_ratio"],
                3,
            ),
            "Repeat:",
            round(
                s["repetition_ratio"],
                3,
            ),
        )

        print(
            "Text:",
            text[:300],
        )

    # ==================================================
    # PAIR-LEVEL ANALYSIS
    # ==================================================

    print("\nPAIR QUALITY ANALYSIS")
    print("-" * 80)

    suspicious_pairs = []

    positive_pairs = []
    hard_negative_pairs = []
    cross_category_pairs = []

    for pair in data:

        result = inspect_pair(pair)

        similarity = result["jaccard"]

        label = pair["expected_similar"]

        source = pair["source"]

        if source == "real_world_positive_v2":
            positive_pairs.append(pair)

        elif source == "real_world_hard_negative_v2":
            hard_negative_pairs.append(pair)

        elif source == "real_world_cross_category_v2":
            cross_category_pairs.append(pair)

        # ----------------------------------------------
        # Suspicious positive pair
        # ----------------------------------------------

        if (
            label is True
            and similarity >= 0.85
        ):
            suspicious_pairs.append(
                (
                    pair,
                    result,
                    "positive_near_duplicate",
                )
            )

        # ----------------------------------------------
        # Suspicious negative pair
        # ----------------------------------------------

        elif (
            label is False
            and similarity >= 0.70
        ):
            suspicious_pairs.append(
                (
                    pair,
                    result,
                    "negative_high_overlap",
                )
            )

    print(
        "Positive pairs:",
        len(positive_pairs),
    )

    print(
        "Hard-negative pairs:",
        len(hard_negative_pairs),
    )

    print(
        "Cross-category pairs:",
        len(cross_category_pairs),
    )

    print(
        "Suspicious pairs:",
        len(suspicious_pairs),
    )

    # ==================================================
    # SUSPICIOUS PAIRS BY TYPE
    # ==================================================

    pair_types = Counter(
        reason
        for _, _, reason in suspicious_pairs
    )

    print(
        "\nSuspicious pairs by type:"
    )

    print(pair_types)

    # ==================================================
    # SHOW SUSPICIOUS PAIRS
    # ==================================================

    print(
        "\nTOP SUSPICIOUS PAIRS"
    )

    print("-" * 80)

    suspicious_pairs.sort(
        key=lambda x: x[1]["jaccard"],
        reverse=True,
    )

    for i, (
        pair,
        result,
        reason,
    ) in enumerate(
        suspicious_pairs[:20],
        1,
    ):

        print(
            f"\n#{i} [{reason}]"
        )

        print(
            "Source:",
            pair["source"],
        )

        print(
            "Expected similar:",
            pair["expected_similar"],
        )

        print(
            "Jaccard:",
            round(
                result["jaccard"],
                3,
            ),
        )

        print(
            "\nA:",
            pair["a"][:400],
        )

        print(
            "\nB:",
            pair["b"][:400],
        )

    # ==================================================
    # PAIR SIMILARITY DISTRIBUTION
    # ==================================================

    print(
        "\nPAIR SIMILARITY DISTRIBUTION"
    )

    print("-" * 80)

    positive_similarities = [
        word_jaccard(
            pair["a"],
            pair["b"],
        )
        for pair in positive_pairs
    ]

    negative_similarities = [
        word_jaccard(
            pair["a"],
            pair["b"],
        )
        for pair in (
            hard_negative_pairs
            + cross_category_pairs
        )
    ]

    if positive_similarities:

        print(
            "Positive average Jaccard:",
            round(
                sum(positive_similarities)
                / len(positive_similarities),
                3,
            ),
        )

        print(
            "Positive maximum Jaccard:",
            round(
                max(positive_similarities),
                3,
            ),
        )

    if negative_similarities:

        print(
            "Negative average Jaccard:",
            round(
                sum(negative_similarities)
                / len(negative_similarities),
                3,
            ),
        )

        print(
            "Negative maximum Jaccard:",
            round(
                max(negative_similarities),
                3,
            ),
        )

    # ==================================================
    # SOURCE QUALITY
    # ==================================================

    print(
        "\nSUSPICIOUS PAIRS BY SOURCE"
    )

    print("-" * 80)

    print(
        Counter(
            pair["source"]
            for pair, _, _ in suspicious_pairs
        )
    )

    # ==================================================
    # FINAL VERDICT
    # ==================================================

    print(
        "\n" + "=" * 80
    )

    suspicious_ratio = (
        len(suspicious_pairs)
        / len(data)
        if data
        else 0
    )

    print(
        "SUSPICIOUS PAIR RATIO:",
        round(
            suspicious_ratio * 100,
            2,
        ),
        "%",
    )

    if suspicious_ratio <= 0.05:

        print(
            "VERDICT: GOOD"
        )

    elif suspicious_ratio <= 0.15:

        print(
            "VERDICT: NEEDS IMPROVEMENT"
        )

    else:

        print(
            "VERDICT: NOT READY"
        )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()