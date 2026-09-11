import time

import numpy as np
import pytest

from app.models.city import City, CityProfile
from app.ai.city_profile_engine import (
    vectorize_city_profile,
    vectorize_city_profiles,
    extract_structured_features,
    structured_feature_availability,
    structured_feature_vector,
    structured_feature_mask,
    FEATURE_REGISTRY,
    DistrictEmbeddingCache,
)
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.city_matching_engine import (
    match_city,
    _compute_structured_similarity,
)


def test_production_repository_loads_and_merges():
    """
    Verify that the production repository loads all 781 current districts
    and correctly exposes the validated historical data layers.
    """

    repo = DistrictProfileRepository()

    assert repo.count == 781

    # ------------------------------------------------------------------
    # Anantnag now has a validated Census 2011 historical match.
    # ------------------------------------------------------------------

    anantnag_profile = repo.get_profile("01-0001")

    assert anantnag_profile.city.name == "Anantnag"

    assert anantnag_profile.population is not None
    assert anantnag_profile.population > 0

    assert anantnag_profile.literacy_rate is not None
    assert 0.0 <= anantnag_profile.literacy_rate <= 100.0

    assert (
        anantnag_profile.source_metadata.get(
            "Census_2011_Match_Status"
        )
        == "Matched historical district"
    )

    assert (
        anantnag_profile.source_metadata.get(
            "Census_2011_Source"
        )
        == "Census of India 2011 PCA"
    )

    # ------------------------------------------------------------------
    # Census Rural / Urban layer should also be present.
    # ------------------------------------------------------------------

    assert (
        anantnag_profile.development_indicators.get(
            "rural_population_pct"
        )
        is not None
    )

    assert (
        anantnag_profile.development_indicators.get(
            "urban_population_pct"
        )
        is not None
    )

    assert (
        anantnag_profile.source_metadata.get(
            "Rural_Urban_2011_Status"
        )
        == "Matched historical district"
    )

    # ------------------------------------------------------------------
    # Nuh is a useful current-registry identity test.
    #
    # It is acceptable for Nuh to have unavailable historical values
    # if no validated historical layer exists for that identity.
    # ------------------------------------------------------------------

    nuh_id = None

    for district_id in repo.district_ids():

        profile = repo.get_profile(
            district_id
        )

        if profile.city.name == "Nuh":

            nuh_id = district_id
            break

    assert nuh_id is not None

    nuh_profile = repo.get_profile(
        nuh_id
    )

    assert nuh_profile.city.name == "Nuh"

    # ------------------------------------------------------------------
    # Every repository profile must preserve current identity.
    # ------------------------------------------------------------------

    for district_id in repo.district_ids():

        profile = repo.get_profile(
            district_id
        )

        assert profile.city.city_id == district_id
        assert profile.city.name
        assert profile.city.state


def test_missing_data_aware_structured_similarity():
    """
    Verify that structured similarity does not invent values for missing
    dimensions.

    The test constructs an explicitly sparse profile rather than relying
    on a district whose historical coverage may later improve.
    """

    rich = CityProfile(
        city=City(
            city_id="rich-001",
            name="Rich District",
            state="Test State",
        ),
        population=100000,
        literacy_rate=70.0,
        development_indicators={
            "rural_population_pct": 80.0,
            "urban_population_pct": 20.0,
        },
    )

    sparse = CityProfile(
        city=City(
            city_id="sparse-001",
            name="Sparse District",
            state="Test State",
        ),
    )

    # There is no overlapping structured information.
    sim = _compute_structured_similarity(
        rich,
        sparse,
    )

    assert sim == 0.0


def test_embedding_cache_hit_performance(tmp_path):
    """
    Verify that a cache hit returns the exact same embedding and is
    substantially faster than the first model execution.
    """

    cache_file = (
        tmp_path / "test_cache.pkl"
    )

    cache = DistrictEmbeddingCache(
        cache_file
    )

    city = City(
        city_id="test-001",
        name="Test District",
        state="Test State",
    )

    profile = CityProfile(
        city=city,
        population=100000,
        literacy_rate=75.0,
    )

    start_miss = time.perf_counter()

    emb1 = vectorize_city_profile(
        profile,
        cache=cache,
    )

    miss_duration = (
        time.perf_counter()
        - start_miss
    )

    start_hit = time.perf_counter()

    emb2 = vectorize_city_profile(
        profile,
        cache=cache,
    )

    hit_duration = (
        time.perf_counter()
        - start_hit
    )

    assert np.allclose(
        emb1,
        emb2,
    )

    assert hit_duration < miss_duration

    assert hit_duration < 0.05


def test_no_self_match():
    """
    Verify that Engine 4 excludes the target district from
    recommendation results.
    """

    repo = DistrictProfileRepository()

    koraput_profile = None

    for district_id in repo.district_ids():

        profile = repo.get_profile(
            district_id
        )

        if profile.city.name == "Koraput":

            koraput_profile = profile
            break

    assert koraput_profile is not None

    benchmarks = [
        repo.get_profile(
            district_id
        )
        for district_id in repo.district_ids()[
            :5
        ]
    ]

    benchmarks.append(
        koraput_profile
    )

    results = match_city(
        koraput_profile,
        benchmarks,
        top_k=5,
    )

    for candidate in results:

        assert (
            candidate.benchmark_city_id
            != koraput_profile.city.city_id
        )