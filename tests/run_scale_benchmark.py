import time
import sys
from pathlib import Path
import numpy as np

# Ensure project root is in path
sys.path.append(str(Path(__file__).parent.parent))

from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.city_profile_engine import (
    vectorize_city_profiles,
    extract_structured_features,
    structured_feature_availability,
    FEATURE_REGISTRY,
    STRUCTURED_FEATURE_NAMES,
)
from app.ai.city_matching_engine import match_city


def run_benchmark():
    print("=" * 80)
    print("CIVICINTEL AI — ENGINE 3 & ENGINE 4 SCALE AND COVERAGE BENCHMARK")
    print("=" * 80)

    # 1. Repository Loading
    start_load = time.perf_counter()
    repo = DistrictProfileRepository()
    load_time = time.perf_counter() - start_load
    print(f"\n[1] Repository Loaded:")
    print(f"    - Total District Count: {repo.count}")
    print(f"    - Loading Time: {load_time:.4f} seconds")

    # 2. Data Coverage Audit
    profiles = repo.all_profiles()
    print(f"\n[2] Data Feature Coverage Audit:")
    
    coverage_counts = {name: 0 for name in STRUCTURED_FEATURE_NAMES}
    for p in profiles:
        avail = structured_feature_availability(p)
        for name in STRUCTURED_FEATURE_NAMES:
            if avail[name]:
                coverage_counts[name] += 1

    for name in STRUCTURED_FEATURE_NAMES:
        pct = (coverage_counts[name] / repo.count) * 100
        print(f"    - {name:20}: {coverage_counts[name]:3d} / {repo.count:3d} ({pct:.2f}%)")

    # 3. Embedding Pipeline Speed & Cache Reuse Audit
    print(f"\n[3] Embedding & Cache Performance:")

    # Cold Cache Check
    # We load cache and temporarily clear it to measure cold generation
    from app.ai.city_profile_engine import get_global_cache
    cache = get_global_cache()
    original_cache = dict(cache._cache)
    cache._cache.clear() # Temporarily empty
    
    print("    - Running cold batch embedding generation for all profiles (CPU)...")
    start_cold = time.perf_counter()
    embeddings = vectorize_city_profiles(profiles, batch_size=128, cache=cache)
    cold_time = time.perf_counter() - start_cold
    cold_throughput = repo.count / cold_time
    print(f"      • Cold Time      : {cold_time:.2f} seconds")
    print(f"      • Throughput     : {cold_throughput:.2f} profiles/sec")
    print(f"      • Embedding Shape: {embeddings.shape}")
    
    # Hot Cache Check
    print("    - Running hot batch embedding generation (cache reuse)...")
    start_hot = time.perf_counter()
    embeddings_cached = vectorize_city_profiles(profiles, batch_size=128, cache=cache)
    hot_time = time.perf_counter() - start_hot
    hot_throughput = repo.count / hot_time
    print(f"      • Hot Time       : {hot_time:.4f} seconds")
    print(f"      • Throughput     : {hot_throughput:.2f} profiles/sec")
    
    # Restore original cache entries if any was deleted
    cache._cache.update(original_cache)
    cache.save()

    # 4. Engine 4 Scale Query Latency
    print(f"\n[4] Matching Engine Scale Latency (Engine 4):")
    # Select Koraput (enriched) as target, match against all 780 other districts
    target_profile = None
    for p in profiles:
        if p.city.name == "Koraput":
            target_profile = p
            break

    if target_profile is None:
        target_profile = profiles[0]

    # Perform matching benchmark
    start_match = time.perf_counter()
    results = match_city(target_profile, profiles, top_k=5, alpha=0.5)
    match_time = time.perf_counter() - start_match
    print(f"    - Query Target: {target_profile.city.name} ({target_profile.city.city_id})")
    print(f"    - Candidates Evaluated: {len(profiles) - 1}")
    print(f"    - Matching Latency    : {match_time:.4f} seconds")
    print(f"    - Match Throughput    : {(len(profiles) - 1)/match_time:.2f} queries/sec")

    print(f"\n[5] Top 5 Benchmark Matches for {target_profile.city.name}:")
    for idx, cand in enumerate(results, 1):
        print(f"    {idx}. District ID: {cand.benchmark_city_id}")
        print(f"       Combined Score: {cand.combined_score:.4f} (Sem: {cand.semantic_similarity:.4f}, Struct: {cand.structured_similarity:.4f})")
        print(f"       Coverage      : {cand.data_coverage:.2f} (Quality: {cand.evidence_quality})")
        print(f"       Confidence    : {cand.confidence:.4f}")
        print(f"       Similarities  : {cand.similarities[:2]}")
        print(f"       Differences   : {cand.differences[:2]}")

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
