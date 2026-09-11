"""
CivicIntel Engine 1 - Scalability & Stress Test

Measures:
- Embedding throughput
- Processing time
- Memory usage
- Different dataset sizes
- Different batch sizes

This test does NOT change the embedding model.
"""

import gc
import time
import tracemalloc

from app.ai.embedding_engine import embed_texts


# ============================================================
# TEST CONFIGURATION
# ============================================================

DATASET_SIZES = [
    100,
    500,
    1000,
    5000,
]

BATCH_SIZES = [
    8,
    16,
    32,
]


TEST_COMPLAINT = (
    "There is no street light on the main road and the area "
    "becomes unsafe for residents at night."
)


# ============================================================
# GENERATE TEST DATA
# ============================================================

def create_dataset(size: int) -> list[str]:
    """
    Create synthetic civic complaints for scalability testing.

    We intentionally generate repeated realistic complaint text
    because this test measures embedding throughput and resource
    usage, not semantic accuracy.
    """

    return [
        f"{TEST_COMPLAINT} Complaint number {i}."
        for i in range(size)
    ]


# ============================================================
# RUN ONE TEST
# ============================================================

def run_test(
    texts: list[str],
    batch_size: int,
) -> dict:

    gc.collect()

    tracemalloc.start()

    start_time = time.perf_counter()

    embeddings = embed_texts(
        texts,
        batch_size=batch_size,
    )

    elapsed = time.perf_counter() - start_time

    current_memory, peak_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    count = len(texts)

    throughput = count / elapsed if elapsed > 0 else 0

    return {
        "count": count,
        "batch_size": batch_size,
        "time_seconds": elapsed,
        "throughput_per_second": throughput,
        "peak_memory_mb": peak_memory / (1024 * 1024),
        "embedding_shape": tuple(embeddings.shape),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("CIVICINTEL ENGINE 1 - SCALABILITY & STRESS TEST")
    print("=" * 90)

    print()
    print("Model:")
    print("Qwen/Qwen3-Embedding-0.6B")

    print()
    print("Testing dataset sizes:")
    print(DATASET_SIZES)

    print()
    print("Testing batch sizes:")
    print(BATCH_SIZES)

    print()
    print("NOTE:")
    print("This measures embedding throughput and resource usage.")
    print("It does NOT measure semantic accuracy.")
    print()

    results = []

    for size in DATASET_SIZES:

        print("-" * 90)
        print(f"DATASET SIZE: {size:,}")
        print("-" * 90)

        texts = create_dataset(size)

        for batch_size in BATCH_SIZES:

            print(
                f"Running {size:,} texts "
                f"with batch_size={batch_size}..."
            )

            result = run_test(
                texts,
                batch_size,
            )

            results.append(result)

            print(
                f"Time       : "
                f"{result['time_seconds']:.2f} sec"
            )

            print(
                f"Throughput : "
                f"{result['throughput_per_second']:.2f} texts/sec"
            )

            print(
                f"Peak RAM   : "
                f"{result['peak_memory_mb']:.2f} MB"
            )

            print(
                f"Shape      : "
                f"{result['embedding_shape']}"
            )

            print()

        del texts
        gc.collect()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("=" * 90)
    print("FINAL SCALABILITY RESULTS")
    print("=" * 90)

    print(
        f"{'Texts':>10} "
        f"{'Batch':>8} "
        f"{'Time(s)':>12} "
        f"{'Texts/s':>14} "
        f"{'Peak RAM(MB)':>16}"
    )

    print("-" * 90)

    for result in results:

        print(
            f"{result['count']:>10,} "
            f"{result['batch_size']:>8} "
            f"{result['time_seconds']:>12.2f} "
            f"{result['throughput_per_second']:>14.2f} "
            f"{result['peak_memory_mb']:>16.2f}"
        )

    print("=" * 90)
    print("ENGINE 1 SCALABILITY TEST COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()