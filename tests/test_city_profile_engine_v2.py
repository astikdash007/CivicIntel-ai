import numpy as np

from app.ai.city_profile_engine import (
    build_city_text_representation,
    extract_structured_features,
    structured_feature_availability,
    structured_feature_mask,
    structured_feature_vector,
)
from app.ai.district_profile_repository import DistrictProfileRepository


def test_repository_loads_expected_district_count():
    repo = DistrictProfileRepository()
    assert repo.count == 781
    assert len(repo.district_ids()) == 781


def test_any_district_can_be_loaded():
    repo = DistrictProfileRepository()
    profile = repo.get_profile(repo.district_ids()[0])
    assert profile.city.name
    assert profile.city.state


def test_missing_values_are_not_treated_as_average():
    repo = DistrictProfileRepository()
    profile = repo.get_profile(repo.district_ids()[0])
    features = extract_structured_features(profile)
    availability = structured_feature_availability(profile)
    for name in features:
        if not availability[name]:
            assert features[name] == 0.0


def test_structured_vector_shape_and_mask():
    repo = DistrictProfileRepository()
    profile = repo.get_profile(repo.district_ids()[0])

    vector = structured_feature_vector(profile)
    mask = structured_feature_mask(profile)

    assert vector.shape == (11,)
    assert mask.shape == (11,)
    assert vector.dtype == np.float32
    assert mask.dtype == np.float32

    assert np.all(np.isfinite(vector))
    assert np.all((mask == 0.0) | (mask == 1.0))

def test_text_representation_is_deterministic():
    repo = DistrictProfileRepository()
    profile = repo.get_profile(repo.district_ids()[0])
    first = build_city_text_representation(profile)
    second = build_city_text_representation(profile)
    assert first == second
    assert "District:" in first
    assert "State or Union Territory:" in first
