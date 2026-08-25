from pathlib import Path
import json
import time
import pickle

import numpy as np

from app.ai.embedding_engine import (
    embed_texts,
    cosine_similarity,
    EMBEDDING_DIMENSION,
)


# ============================================================
# CONFIGURATION
# ============================================================

BENCHMARK_PATH = Path(
    "data/evaluation/civicintel_real_world_benchmark_v2.json"
)

CACHE_PATH = Path(
    "data/evaluation/real_world_embedding_cache.pkl"
)

RESULTS_PATH = Path(
    "data/evaluation/real_world_error_analysis.json"
)

# Current threshold for detailed error analysis.
# We will also perform a full threshold sweep below.
THRESHOLD = 0.50

# Threshold sweep configuration.
THRESHOLD_START = 0.30
THRESHOLD_END = 0.80
THRESHOLD_STEP = 0.01

BATCH_SIZE = 16


# ============================================================
# BENCHMARK LOADING
# ============================================================

def load_benchmark():

    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark file not found: {BENCHMARK_PATH}"
        )

    with open(
        BENCHMARK_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            "Benchmark must contain a JSON list of pairs."
        )

    if not data:
        raise ValueError(
            "Benchmark is empty."
        )

    required_fields = {
        "a",
        "b",
        "expected_similar",
    }

    for index, pair in enumerate(data, 1):

        if not isinstance(pair, dict):
            raise ValueError(
                f"Benchmark pair #{index} is not an object."
            )

        missing = required_fields - pair.keys()

        if missing:
            raise ValueError(
                f"Benchmark pair #{index} is missing fields: "
                f"{sorted(missing)}"
            )

        if not isinstance(pair["a"], str):
            raise TypeError(
                f"Benchmark pair #{index} field 'a' "
                f"must be a string."
            )

        if not isinstance(pair["b"], str):
            raise TypeError(
                f"Benchmark pair #{index} field 'b' "
                f"must be a string."
            )

        if not pair["a"].strip():
            raise ValueError(
                f"Benchmark pair #{index} field 'a' is empty."
            )

        if not pair["b"].strip():
            raise ValueError(
                f"Benchmark pair #{index} field 'b' is empty."
            )

        if not isinstance(
            pair["expected_similar"],
            bool,
        ):
            raise TypeError(
                f"Benchmark pair #{index} field "
                f"'expected_similar' must be boolean."
            )

    return data


# ============================================================
# EMBEDDING CACHE VALIDATION
# ============================================================

def is_valid_cached_embedding(
    embedding,
) -> bool:

    """
    Validate one cached embedding.

    Requirements:
    - numpy-compatible
    - one-dimensional
    - exactly EMBEDDING_DIMENSION dimensions
    - finite values
    - non-zero
    - approximately normalized
    """

    try:

        array = np.asarray(
            embedding,
            dtype=np.float32,
        )

    except Exception:

        return False

    if array.ndim != 1:
        return False

    if array.shape[0] != EMBEDDING_DIMENSION:
        return False

    if not np.all(np.isfinite(array)):
        return False

    norm = np.linalg.norm(array)

    if norm <= 0:
        return False

    if not np.isclose(
        norm,
        1.0,
        atol=1e-4,
    ):
        return False

    return True


# ============================================================
# EMBEDDING CACHE
# ============================================================

def load_embedding_cache():

    """
    Load previously generated embeddings.

    Invalid or corrupted entries are discarded.
    """

    if not CACHE_PATH.exists():

        print("\nNo embedding cache found.")
        print(
            "A new cache will be created during this run."
        )

        return {}

    print("\nEmbedding cache found.")
    print(
        f"Cache file: {CACHE_PATH}"
    )

    try:

        with open(
            CACHE_PATH,
            "rb",
        ) as f:

            cache = pickle.load(f)

    except Exception as e:

        print(
            "\nWARNING: Could not load embedding cache."
        )

        print(
            f"Reason: {e}"
        )

        print(
            "Starting with an empty cache."
        )

        return {}

    if not isinstance(cache, dict):

        print(
            "\nWARNING: Embedding cache is not a dictionary."
        )

        print(
            "Starting with an empty cache."
        )

        return {}

    valid_cache = {}
    invalid_count = 0

    for text, embedding in cache.items():

        if not isinstance(text, str):

            invalid_count += 1
            continue

        if not is_valid_cached_embedding(
            embedding
        ):

            invalid_count += 1
            continue

        valid_cache[text] = np.asarray(
            embedding,
            dtype=np.float32,
        )

    print(
        f"Cached embeddings loaded: "
        f"{len(valid_cache)}"
    )

    if invalid_count:

        print(
            f"Invalid cache entries discarded: "
            f"{invalid_count}"
        )

    return valid_cache


def save_embedding_cache(
    embeddings,
):

    """
    Atomically save embedding cache.
    """

    CACHE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = CACHE_PATH.with_suffix(
        ".tmp"
    )

    with open(
        temporary_path,
        "wb",
    ) as f:

        pickle.dump(
            embeddings,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    temporary_path.replace(
        CACHE_PATH
    )


# ============================================================
# EMBEDDING GENERATION
# ============================================================

def generate_embeddings_batched(
    texts: list[str],
) -> dict[str, np.ndarray]:

    unique_texts = list(
        dict.fromkeys(texts)
    )

    benchmark_text_set = set(
        unique_texts
    )

    total = len(unique_texts)

    embeddings = load_embedding_cache()

    # Keep only embeddings relevant to this benchmark.
    embeddings = {
        text: embedding
        for text, embedding in embeddings.items()
        if text in benchmark_text_set
    }

    missing_texts = [
        text
        for text in unique_texts
        if text not in embeddings
    ]

    already_cached = len(embeddings)
    remaining = len(missing_texts)

    print()
    print("=" * 80)
    print("EMBEDDING CACHE STATUS")
    print("=" * 80)

    print(
        f"Total unique texts : {total}"
    )

    print(
        f"Already cached     : {already_cached}"
    )

    print(
        f"Remaining          : {remaining}"
    )

    if remaining == 0:

        print(
            "\n✓ All embeddings already cached."
        )

        return embeddings

    total_batches = (
        remaining + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print()
    print("=" * 80)
    print("EMBEDDING PROGRESS")
    print("=" * 80)

    print(
        f"Texts already cached : {already_cached}"
    )

    print(
        f"Texts remaining      : {remaining}"
    )

    print(
        f"Batch size           : {BATCH_SIZE}"
    )

    print(
        f"Remaining batches    : {total_batches}"
    )

    print()

    start_time = time.time()

    for start in range(
        0,
        remaining,
        BATCH_SIZE,
    ):

        batch = missing_texts[
            start:start + BATCH_SIZE
        ]

        batch_number = (
            start // BATCH_SIZE
        ) + 1

        progress = (
            (start + len(batch))
            / remaining
        ) * 100

        elapsed = (
            time.time()
            - start_time
        )

        print(
            f"[{progress:6.2f}%] "
            f"Batch {batch_number:3d}/"
            f"{total_batches} "
            f"| {len(batch):2d} texts "
            f"| elapsed: "
            f"{elapsed / 60:.1f} min"
        )

        try:

            batch_embeddings = embed_texts(
                batch
            )

        except Exception as e:

            print()

            print(
                f"ERROR: Batch {batch_number} failed."
            )

            print(
                f"Reason: {type(e).__name__}: {e}"
            )

            print(
                "Previously completed batches "
                "remain safely cached."
            )

            raise

        if len(batch_embeddings) != len(batch):

            raise RuntimeError(
                "Embedding count does not match "
                "batch size."
            )

        for text, embedding in zip(
            batch,
            batch_embeddings,
        ):

            if not is_valid_cached_embedding(
                embedding
            ):

                raise ValueError(
                    "Embedding validation failed "
                    f"for text: {text[:100]!r}"
                )

            embeddings[text] = np.asarray(
                embedding,
                dtype=np.float32,
            )

        save_embedding_cache(
            embeddings
        )

        print(
            f"          ✓ Batch "
            f"{batch_number} completed"
        )

        print(
            f"          ✓ Cache saved "
            f"({len(embeddings)}/{total})"
        )

    total_time = (
        time.time()
        - start_time
    )

    print()
    print("=" * 80)
    print("EMBEDDING GENERATION COMPLETE")
    print("=" * 80)

    print(
        f"Generated/available embeddings : "
        f"{len(embeddings)}"
    )

    print(
        f"Time taken this run            : "
        f"{total_time / 60:.2f} minutes"
    )

    print(
        f"Cache saved to                 : "
        f"{CACHE_PATH}"
    )

    return embeddings


# ============================================================
# CATEGORY NORMALIZATION
# ============================================================

def normalize_category(
    value,
):

    if value is None:
        return "unknown"

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return "unknown"

        return value

    return str(value)


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    results,
    threshold,
):

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for result in results:

        expected = result["expected"]

        predicted = (
            result["similarity"]
            >= threshold
        )

        if expected and predicted:
            tp += 1

        elif not expected and not predicted:
            tn += 1

        elif not expected and predicted:
            fp += 1

        elif expected and not predicted:
            fn += 1

    total = len(results)

    accuracy = (
        (tp + tn) / total
        if total
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# THRESHOLD SWEEP
# ============================================================

def generate_thresholds():

    thresholds = np.arange(
        THRESHOLD_START,
        THRESHOLD_END + (
            THRESHOLD_STEP / 2
        ),
        THRESHOLD_STEP,
    )

    return [
        round(float(value), 4)
        for value in thresholds
    ]


def find_best_threshold(
    results,
):

    print()
    print("=" * 80)
    print("THRESHOLD SWEEP")
    print("=" * 80)

    thresholds = generate_thresholds()

    threshold_results = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            results,
            threshold,
        )

        threshold_results.append(
            metrics
        )

    # Highest F1 is the primary selection criterion.
    best = max(
        threshold_results,
        key=lambda x: (
            x["f1"],
            x["recall"],
            x["precision"],
        ),
    )

    print()

    print(
        f"Threshold range : "
        f"{THRESHOLD_START:.2f} "
        f"to "
        f"{THRESHOLD_END:.2f}"
    )

    print(
        f"Step size       : "
        f"{THRESHOLD_STEP:.2f}"
    )

    print()

    print(
        f"{'Threshold':>10} "
        f"{'Accuracy':>10} "
        f"{'Precision':>10} "
        f"{'Recall':>10} "
        f"{'F1':>10}"
    )

    print("-" * 60)

    for metrics in threshold_results:

        # Print every 0.05 plus the best threshold.
        threshold = metrics["threshold"]

        should_print = (
            abs(
                (threshold * 100) % 5
            ) < 1e-6
            or threshold
            == best["threshold"]
        )

        if should_print:

            print(
                f"{threshold:10.2f} "
                f"{metrics['accuracy']:10.4f} "
                f"{metrics['precision']:10.4f} "
                f"{metrics['recall']:10.4f} "
                f"{metrics['f1']:10.4f}"
            )

    print()
    print("=" * 80)
    print("BEST THRESHOLD")
    print("=" * 80)

    print(
        f"Threshold : {best['threshold']:.4f}"
    )

    print(
        f"Accuracy  : {best['accuracy']:.4f}"
    )

    print(
        f"Precision : {best['precision']:.4f}"
    )

    print(
        f"Recall    : {best['recall']:.4f}"
    )

    print(
        f"F1 score  : {best['f1']:.4f}"
    )

    return threshold_results, best


# ============================================================
# DETAILED ERROR GROUPS
# ============================================================

def build_error_groups(
    results,
    threshold,
):

    detailed_results = []

    for result in results:

        predicted = (
            result["similarity"]
            >= threshold
        )

        detailed = dict(result)

        detailed["predicted"] = predicted

        detailed_results.append(
            detailed
        )

    true_positives = [
        r
        for r in detailed_results
        if r["expected"]
        and r["predicted"]
    ]

    true_negatives = [
        r
        for r in detailed_results
        if not r["expected"]
        and not r["predicted"]
    ]

    false_positives = [
        r
        for r in detailed_results
        if not r["expected"]
        and r["predicted"]
    ]

    false_negatives = [
        r
        for r in detailed_results
        if r["expected"]
        and not r["predicted"]
    ]

    return (
        detailed_results,
        true_positives,
        true_negatives,
        false_positives,
        false_negatives,
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results,
    false_positives,
    false_negatives,
    true_positives,
    true_negatives,
    threshold_metrics,
    best_threshold,
):

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = len(results)

    tp = len(true_positives)
    tn = len(true_negatives)
    fp = len(false_positives)
    fn = len(false_negatives)

    accuracy = (
        (tp + tn) / total
        if total
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    output = {

        "benchmark": str(
            BENCHMARK_PATH
        ),

        "threshold_used_for_error_analysis":
            THRESHOLD,

        "best_threshold_by_f1":
            best_threshold,

        "total_pairs":
            total,

        "true_positive_count":
            tp,

        "true_negative_count":
            tn,

        "false_positive_count":
            fp,

        "false_negative_count":
            fn,

        "metrics": {

            "accuracy":
                accuracy,

            "precision":
                precision,

            "recall":
                recall,

            "f1":
                f1,
        },

        "threshold_sweep":
            threshold_metrics,

        "results":
            results,

        "false_positives":
            false_positives,

        "false_negatives":
            false_negatives,

        "true_positives":
            true_positives,

        "true_negatives":
            true_negatives,
    }

    temporary_path = RESULTS_PATH.with_suffix(
        ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    temporary_path.replace(
        RESULTS_PATH
    )

    print(
        f"\n✓ Analysis results saved to:"
        f"\n  {RESULTS_PATH}"
    )


# ============================================================
# PRINT ERROR EXAMPLES
# ============================================================

def print_error_examples(
    title,
    records,
    limit=20,
):

    print()
    print("-" * 80)
    print(title)
    print("-" * 80)

    for i, r in enumerate(
        records[:limit],
        1,
    ):

        print(
            f"\n#{i}"
        )

        print(
            f"Similarity : "
            f"{r['similarity']:.4f}"
        )

        print(
            f"Category   : "
            f"{r['category']}"
        )

        print(
            f"A          : "
            f"{r['a']}"
        )

        print(
            f"B          : "
            f"{r['b']}"
        )


# ============================================================
# CATEGORY SUMMARY
# ============================================================

def print_category_summary(
    results,
):

    print()
    print("=" * 80)
    print("CATEGORY ERROR SUMMARY")
    print("=" * 80)

    categories = sorted(
        set(
            r["category"]
            for r in results
        )
    )

    for category in categories:

        category_results = [
            r
            for r in results
            if r["category"]
            == category
        ]

        category_tp = sum(
            r["expected"]
            and r["predicted"]
            for r in category_results
        )

        category_tn = sum(
            not r["expected"]
            and not r["predicted"]
            for r in category_results
        )

        category_fp = sum(
            not r["expected"]
            and r["predicted"]
            for r in category_results
        )

        category_fn = sum(
            r["expected"]
            and not r["predicted"]
            for r in category_results
        )

        print(
            f"{str(category):35} "
            f"pairs={len(category_results):4} "
            f"TP={category_tp:4} "
            f"TN={category_tn:4} "
            f"FP={category_fp:4} "
            f"FN={category_fn:4}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("CIVICINTEL REAL-WORLD ERROR ANALYSIS")
    print("=" * 80)

    # --------------------------------------------------------
    # LOAD BENCHMARK
    # --------------------------------------------------------

    print("\nLoading benchmark...")

    pairs = load_benchmark()

    print(
        f"Benchmark pairs: {len(pairs)}"
    )

    # --------------------------------------------------------
    # COLLECT TEXTS
    # --------------------------------------------------------

    texts = []

    for pair in pairs:

        texts.append(
            pair["a"]
        )

        texts.append(
            pair["b"]
        )

    unique_texts = list(
        dict.fromkeys(texts)
    )

    print(
        f"Total texts : {len(texts)}"
    )

    print(
        f"Unique texts: {len(unique_texts)}"
    )

    # --------------------------------------------------------
    # GENERATE / LOAD EMBEDDINGS
    # --------------------------------------------------------

    print(
        "\nPreparing embeddings..."
    )

    embedding_map = (
        generate_embeddings_batched(
            texts
        )
    )

    # Final completeness check.

    missing_embeddings = [
        text
        for text in unique_texts
        if text not in embedding_map
    ]

    if missing_embeddings:

        raise RuntimeError(
            f"Missing embeddings for "
            f"{len(missing_embeddings)} texts."
        )

    # --------------------------------------------------------
    # CALCULATE SIMILARITY
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("CALCULATING SIMILARITY SCORES")
    print("=" * 80)

    results = []

    total_pairs = len(pairs)

    for index, pair in enumerate(
        pairs,
        1,
    ):

        a = embedding_map[
            pair["a"]
        ]

        b = embedding_map[
            pair["b"]
        ]

        similarity = float(
            cosine_similarity(
                a,
                b,
            )
        )

        expected = pair[
            "expected_similar"
        ]

        category = normalize_category(
            pair.get(
                "category",
                "unknown",
            )
        )

        results.append(
            {
                "a": pair["a"],
                "b": pair["b"],

                "category": category,

                "subcategory": pair.get(
                    "subcategory"
                ),

                "subcategory_a": pair.get(
                    "subcategory_a"
                ),

                "subcategory_b": pair.get(
                    "subcategory_b"
                ),

                "category_a": pair.get(
                    "category_a"
                ),

                "category_b": pair.get(
                    "category_b"
                ),

                "source": pair.get(
                    "source"
                ),

                "similarity": similarity,

                "expected": expected,
            }
        )

        if (
            index % 100 == 0
            or index == total_pairs
        ):

            progress = (
                index
                / total_pairs
            ) * 100

            print(
                f"[{progress:6.2f}%] "
                f"Pairs processed: "
                f"{index}/{total_pairs}"
            )

    # --------------------------------------------------------
    # THRESHOLD SWEEP
    # --------------------------------------------------------

    threshold_metrics, best_threshold = (
        find_best_threshold(
            results
        )
    )

    # --------------------------------------------------------
    # DETAILED ANALYSIS AT CURRENT THRESHOLD
    # --------------------------------------------------------

    (
        detailed_results,
        true_positives,
        true_negatives,
        false_positives,
        false_negatives,
    ) = build_error_groups(
        results,
        THRESHOLD,
    )

    # --------------------------------------------------------
    # CURRENT THRESHOLD METRICS
    # --------------------------------------------------------

    current_metrics = calculate_metrics(
        results,
        THRESHOLD,
    )

    tp = current_metrics[
        "true_positives"
    ]

    tn = current_metrics[
        "true_negatives"
    ]

    fp = current_metrics[
        "false_positives"
    ]

    fn = current_metrics[
        "false_negatives"
    ]

    accuracy = current_metrics[
        "accuracy"
    ]

    precision = current_metrics[
        "precision"
    ]

    recall = current_metrics[
        "recall"
    ]

    f1 = current_metrics[
        "f1"
    ]

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print(
        f"CURRENT THRESHOLD: "
        f"{THRESHOLD:.2f}"
    )
    print("=" * 80)

    print(
        f"\nTrue positives : {tp}"
    )

    print(
        f"True negatives : {tn}"
    )

    print(
        f"False positives: {fp}"
    )

    print(
        f"False negatives: {fn}"
    )

    print(
        f"\nAccuracy       : "
        f"{accuracy:.4f}"
    )

    print(
        f"Precision      : "
        f"{precision:.4f}"
    )

    print(
        f"Recall         : "
        f"{recall:.4f}"
    )

    print(
        f"F1 score       : "
        f"{f1:.4f}"
    )

    # --------------------------------------------------------
    # FALSE POSITIVES
    # --------------------------------------------------------

    sorted_false_positives = sorted(
        false_positives,
        key=lambda x: x[
            "similarity"
        ],
        reverse=True,
    )

    print_error_examples(
        "TOP FALSE POSITIVES",
        sorted_false_positives,
    )

    # --------------------------------------------------------
    # FALSE NEGATIVES
    # --------------------------------------------------------

    sorted_false_negatives = sorted(
        false_negatives,
        key=lambda x: x[
            "similarity"
        ],
        reverse=True,
    )

    print_error_examples(
        "TOP FALSE NEGATIVES",
        sorted_false_negatives,
    )

    # --------------------------------------------------------
    # HARDEST TRUE POSITIVES
    # --------------------------------------------------------

    hardest_true_positives = sorted(
        true_positives,
        key=lambda x: x[
            "similarity"
        ],
    )

    print_error_examples(
        "HARDEST TRUE POSITIVES",
        hardest_true_positives,
    )

    # --------------------------------------------------------
    # CATEGORY SUMMARY
    # --------------------------------------------------------

    print_category_summary(
        detailed_results
    )

    # --------------------------------------------------------
    # SAVE EVERYTHING
    # --------------------------------------------------------

    save_results(
        detailed_results,
        false_positives,
        false_negatives,
        true_positives,
        true_negatives,
        threshold_metrics,
        best_threshold,
    )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("ERROR ANALYSIS COMPLETE")
    print("=" * 80)

    print(
        "\nEmbedding cache has been preserved."
    )

    print(
        "Future runs should reuse cached embeddings."
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        f"Current threshold = "
        f"{THRESHOLD:.2f}"
    )

    print(
        f"Best benchmark F1 threshold = "
        f"{best_threshold['threshold']:.4f}"
    )

    print(
        "\nDo NOT blindly change THRESHOLD yet."
    )

    print(
        "We will inspect the threshold results "
        "and error patterns before locking "
        "the production threshold."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()