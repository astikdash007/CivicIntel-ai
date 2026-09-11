"""
CivicIntel Tests — City Profile Engine & City Matching Engine
Uses real Census 2011 data from app/data/seed_cities.py
"""

import numpy as np
import pytest

from app.ai.city_profile_engine import (
    build_city_text_representation,
    extract_structured_features,
    structured_feature_vector,
    vectorize_city_profile,
)
from app.ai.city_matching_engine import match_city
from app.data.seed_cities import BENCHMARK_CITY_IDS, DEVELOPING_CITY_IDS, get_city_profile


# ============================================================================
# CITY PROFILE ENGINE TESTS
# ============================================================================

def test_city_text_representation_is_non_empty():
    """City profile must produce a non-empty descriptive text."""
    profile = get_city_profile("koraput")
    text = build_city_text_representation(profile)
    assert isinstance(text, str)
    assert len(text) > 100  # Should be a rich, multi-sentence description


def test_city_text_contains_district_name():
    """Generated city text must reference the city name."""
    profile = get_city_profile("koraput")
    text = build_city_text_representation(profile)
    assert "Koraput" in text


def test_city_text_contains_state():
    """Generated city text must reference the state."""
    profile = get_city_profile("kodagu")
    text = build_city_text_representation(profile)
    assert "Karnataka" in text


def test_city_semantic_embedding_shape():
    """Semantic city embedding must be a 1024-dim normalized float32 array."""
    profile = get_city_profile("koraput")
    embedding = vectorize_city_profile(profile)
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (1024,)
    assert embedding.dtype == np.float32


def test_city_semantic_embedding_normalized():
    """Semantic city embedding must be L2 unit-normalized."""
    profile = get_city_profile("kodagu")
    embedding = vectorize_city_profile(profile)
    norm = float(np.linalg.norm(embedding))
    assert np.isclose(norm, 1.0, atol=1e-5)


def test_structured_features_keys():
    """Structured feature extraction must return the expected feature keys."""
    profile = get_city_profile("kalahandi")
    features = extract_structured_features(profile)

    expected_keys = {
        "population_log",
        "rural_pct",
        "urban_pct",
        "literacy_rate",
        "area_log",
        "density_log",
        "age_0_6_pct",
        "male_pct",
        "female_pct",
        "sc_pct",
        "st_pct",
    }

    assert set(features.keys()) == expected_keys

    
def test_structured_features_in_unit_range():
    """All structured feature values must be normalized to [0, 1]."""
    for city_id in list(DEVELOPING_CITY_IDS) + list(BENCHMARK_CITY_IDS):
        profile = get_city_profile(city_id)
        features = extract_structured_features(profile)
        for key, value in features.items():
            assert 0.0 <= value <= 1.0, f"{city_id}.{key} = {value} is out of [0, 1]"


def test_structured_feature_vector_shape():
    """Structured feature vector must be a numpy array."""
    profile = get_city_profile("bastar")
    vec = structured_feature_vector(profile)
    assert isinstance(vec, np.ndarray)
    assert vec.ndim == 1
    assert vec.dtype == np.float32


# ============================================================================
# CITY MATCHING ENGINE TESTS
# ============================================================================

def test_koraput_matches_benchmark_cities():
    """Koraput must return benchmark candidates when matched against benchmark cities."""
    target = get_city_profile("koraput")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=3)
    assert len(results) > 0


def test_match_returns_benchmark_candidate_schema():
    """City matching results must conform to the BenchmarkCandidate schema."""
    from app.models.city import BenchmarkCandidate
    target = get_city_profile("koraput")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=1)
    assert isinstance(results[0], BenchmarkCandidate)


def test_match_scores_are_in_valid_range():
    """All similarity scores must be in [0, 1]."""
    target = get_city_profile("koraput")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=3)
    for candidate in results:
        assert 0.0 <= candidate.semantic_similarity <= 1.0
        assert 0.0 <= candidate.structured_similarity <= 1.0
        assert 0.0 <= candidate.combined_score <= 1.0


def test_koraput_top_match_is_not_self():
    """The top benchmark match for Koraput must not be Koraput itself."""
    target = get_city_profile("koraput")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=1)
    assert results[0].benchmark_city_id != "koraput"


def test_match_results_sorted_descending():
    """Benchmark candidates must be returned sorted by combined_score descending."""
    target = get_city_profile("kalahandi")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=3)
    scores = [c.combined_score for c in results]
    assert scores == sorted(scores, reverse=True)


def test_match_similarities_non_empty():
    """Every benchmark candidate must contain at least one identified similarity."""
    target = get_city_profile("bastar")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=3)
    for candidate in results:
        assert len(candidate.similarities) > 0


def test_match_transferability_text_present():
    """Every benchmark candidate must have a transferability rating string."""
    target = get_city_profile("koraput")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=1)
    assert isinstance(results[0].transferability, str)
    assert len(results[0].transferability) > 10


def test_top_k_limit_respected():
    """match_city must never return more than top_k results."""
    target = get_city_profile("koraput")
    benchmarks = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target, benchmarks, top_k=2)
    assert len(results) <= 2
