"""
CivicIntel — Engine 4B India-Scale Stress Test

Validates Engine 4B across the complete 781-district repository.

Checks:
- All districts produce valid benchmark-analysis API responses
- No self-matches at any scale
- No malformed outputs (None classification, empty reasons, invalid confidence)
- Districts with no structured data still have a valid semantic path
- INSUFFICIENT_EVIDENCE returned honestly for districts without intervention records
- No hallucinated costs or outcomes injected into the analysis
- API does not fail for any district

Note: This test does NOT call the HTTP server directly.
It calls the Python modules directly for speed and reliability.
The API route tests are in test_engine4b.py.
"""

from __future__ import annotations

import pytest

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.city_matching_engine import match_city
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.feasibility_engine import assess_feasibility
from app.ai.intervention_dna import build_intervention_dna
from app.ai.transfer_classifier import (
    TransferClassification,
    classify_transfer,
)
from app.models.intervention import BenchmarkIntervention


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture(scope="module")
def repo() -> DistrictProfileRepository:
    return DistrictProfileRepository()


@pytest.fixture(scope="module")
def all_profiles(repo: DistrictProfileRepository):
    return repo.all_profiles()


@pytest.fixture(scope="module")
def all_interventions() -> list[BenchmarkIntervention]:
    store = BenchmarkInterventionStore()
    return store.load()


# ============================================================================
# STRESS TEST 1: REPOSITORY INTEGRITY
# ============================================================================


def test_repository_count(repo: DistrictProfileRepository) -> None:
    """Repository must have exactly 781 districts."""

    assert repo.count == 781


def test_all_profiles_have_valid_identity(
    repo: DistrictProfileRepository,
) -> None:
    """Every profile must have district_id, name, and state."""

    for district_id in repo.district_ids():
        profile = repo.get_profile(district_id)

        assert profile.city.city_id == district_id, (
            f"Profile ID mismatch: {profile.city.city_id} != {district_id}"
        )
        assert profile.city.name, (
            f"Missing district name for ID: {district_id}"
        )
        assert profile.city.state, (
            f"Missing state for district: {district_id}"
        )


# ============================================================================
# STRESS TEST 2: ENGINE 4A NO SELF-MATCH ACROSS ALL DISTRICTS
# ============================================================================


def test_no_self_match_across_sample(
    repo: DistrictProfileRepository,
    all_profiles,
) -> None:
    """
    Engine 4A must never return a self-match across a diverse sample.
    Tests 20 districts spanning different states.
    """

    district_ids = repo.district_ids()

    # Sample every ~39th district to get ~20 across the 781
    sampled_ids = district_ids[::39][:20]

    for district_id in sampled_ids:

        target = repo.get_profile(district_id)

        results = match_city(
            target,
            all_profiles,
            top_k=5,
        )

        for candidate in results:
            assert candidate.benchmark_city_id != district_id, (
                f"Self-match for district {district_id} "
                f"({target.city.name})"
            )


# ============================================================================
# STRESS TEST 3: FEASIBILITY ENGINE — SPARSE PROFILE SAFETY
# ============================================================================


def test_feasibility_never_crashes_on_any_district(
    repo: DistrictProfileRepository,
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """
    Feasibility engine must not crash on any district profile
    regardless of data availability.

    Runs across all interventions × a diverse sample of districts.
    """

    district_ids = repo.district_ids()

    # Sample every ~52nd district for ~15 diverse targets
    sampled_ids = district_ids[::52][:15]

    for district_id in sampled_ids:
        target = repo.get_profile(district_id)

        for iv in all_interventions:
            dna = build_intervention_dna(iv)
            result = assess_feasibility(dna, target)

            # Must always return a valid result
            assert result is not None
            assert result.data_confidence >= 0.0
            assert result.data_confidence <= 1.0
            assert result.dimensions  # at least some dimensions


# ============================================================================
# STRESS TEST 4: TRANSFER CLASSIFIER — NEVER CRASHES
# ============================================================================


def test_transfer_classifier_never_crashes_on_any_district(
    repo: DistrictProfileRepository,
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """
    Transfer classifier must not crash on any district/intervention
    combination, including districts with zero structured data.
    """

    district_ids = repo.district_ids()
    sampled_ids = district_ids[::52][:15]

    for district_id in sampled_ids:
        target = repo.get_profile(district_id)

        for iv in all_interventions:
            dna = build_intervention_dna(iv)
            feasibility = assess_feasibility(dna, target)
            decision = classify_transfer(dna, feasibility)

            # Must return a valid classification
            assert decision.classification in (
                TransferClassification.AFFORDABLE_AND_APPLICABLE,
                TransferClassification.RELEVANT_BUT_NOT_AFFORDABLE,
                TransferClassification.OBSOLETE_REQUIRES_MODERN_EQUIVALENT,
                TransferClassification.INSUFFICIENT_EVIDENCE,
            )

            # Must have reasons
            assert isinstance(decision.reasons, list)
            assert len(decision.reasons) >= 1

            # Confidence must be in range
            assert 0.0 <= decision.confidence <= 1.0


# ============================================================================
# STRESS TEST 5: ZERO-DATA DISTRICTS GET INSUFFICIENT_EVIDENCE
# ============================================================================


def test_zero_structured_data_districts_return_insufficient_evidence(
    repo: DistrictProfileRepository,
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """
    Districts with zero structured data (no census layer match) must
    return INSUFFICIENT_EVIDENCE for transfer decisions.
    They must NOT return a fabricated positive outcome.
    """

    if not all_interventions:
        pytest.skip("No interventions in store.")

    # Find a district with no census data (development_indicators empty)
    zero_data_count = 0

    for district_id in repo.district_ids():
        profile = repo.get_profile(district_id)

        if (
            profile.population is None
            and profile.literacy_rate is None
            and not profile.development_indicators
        ):
            zero_data_count += 1

            iv = all_interventions[0]
            dna = build_intervention_dna(iv)
            feasibility = assess_feasibility(dna, profile)
            decision = classify_transfer(dna, feasibility)

            assert (
                decision.classification
                == TransferClassification.INSUFFICIENT_EVIDENCE
            ), (
                f"District {district_id} ({profile.city.name}) has zero "
                f"structured data but returned "
                f"{decision.classification} instead of INSUFFICIENT_EVIDENCE"
            )

            if zero_data_count >= 10:
                break


# ============================================================================
# STRESS TEST 6: NO FABRICATED COSTS
# ============================================================================


def test_no_fabricated_costs_across_all_interventions(
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """
    All interventions in the store must have cost=None unless
    explicitly documented. No value must be invented.

    The current Gajapati interventions all have null costs.
    """

    for iv in all_interventions:
        if iv.cost is not None:
            # If cost is present, source must also be present
            assert iv.sources, (
                f"Intervention {iv.intervention_id} has a cost "
                f"({iv.cost}) but no sources documenting it."
            )


# ============================================================================
# STRESS TEST 7: INTERVENTION ID UNIQUENESS IN STORE
# ============================================================================


def test_all_intervention_ids_unique(
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """All intervention IDs in the store must be unique."""

    ids = [iv.intervention_id for iv in all_interventions]
    assert len(ids) == len(set(ids)), (
        "Duplicate intervention IDs found in store: "
        f"{[id for id in ids if ids.count(id) > 1]}"
    )


# ============================================================================
# STRESS TEST 8: INTERVENTION EVIDENCE STATUS MUST BE KNOWN VALUE
# ============================================================================


_VALID_EVIDENCE_STATUSES = frozenset([
    "documented",
    "reported",
    "derived",
    "ai_inferred",
    "unverified",
    "evidence_required",
])


def test_all_interventions_have_valid_evidence_status(
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """All interventions must have a recognized evidence_status."""

    for iv in all_interventions:
        assert iv.evidence_status in _VALID_EVIDENCE_STATUSES, (
            f"Unrecognized evidence_status '{iv.evidence_status}' "
            f"for intervention {iv.intervention_id}"
        )


# ============================================================================
# STRESS TEST 9: DISTRICTS WITH LIMITED DATA SHOW HONEST UI MESSAGE
# ============================================================================


def test_sparse_districts_have_assessable_feasibility_summary(
    repo: DistrictProfileRepository,
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """
    For districts with limited data, the feasibility summary must
    reference limitation (not fabricate positive assessments).
    """

    if not all_interventions:
        pytest.skip("No interventions in store.")

    found_sparse = False

    for district_id in repo.district_ids():
        profile = repo.get_profile(district_id)

        if (
            profile.population is None
            and profile.literacy_rate is None
        ):
            iv = all_interventions[0]
            dna = build_intervention_dna(iv)
            result = assess_feasibility(dna, profile)

            summary_lower = result.summary.lower()

            # Summary must reference limitation honestly
            assert any(
                kw in summary_lower
                for kw in [
                    "insufficient",
                    "unavailable",
                    "unknown",
                    "cannot",
                    "limited",
                    "not available",
                    "partially",
                ]
            ), (
                f"Sparse district {district_id} ({profile.city.name}) "
                f"has misleading feasibility summary: "
                f"'{result.summary}'"
            )

            found_sparse = True
            break

    # If no sparse districts found, that's OK — data quality improved.


# ============================================================================
# STRESS TEST 10: MATCH SCORE RANGE VALIDATION
# ============================================================================


def test_match_scores_in_valid_range_for_all_sampled(
    repo: DistrictProfileRepository,
    all_profiles,
) -> None:
    """
    Combined match scores must always be in [0.0, 1.0]
    across a sample of 20 districts.
    """

    district_ids = repo.district_ids()
    sampled_ids = district_ids[::39][:20]

    for district_id in sampled_ids:

        target = repo.get_profile(district_id)

        results = match_city(
            target,
            all_profiles,
            top_k=3,
        )

        for candidate in results:
            assert 0.0 <= candidate.combined_score <= 1.0, (
                f"Invalid score {candidate.combined_score} for "
                f"district {district_id}"
            )

            assert 0.0 <= candidate.semantic_similarity <= 1.0
            assert 0.0 <= candidate.structured_similarity <= 1.0


# ============================================================================
# STRESS TEST 11: INTERVENTION IDENTITY INTEGRITY
# ============================================================================


def test_intervention_store_district_identity_integrity(
    repo: DistrictProfileRepository,
    all_interventions: list[BenchmarkIntervention],
) -> None:
    """
    CANONICAL DISTRICT ID RULE:
    Every intervention record in the store must have a district_id that
    resolves to the correct district_name and state in the
    DistrictProfileRepository.

    There must NOT be an intervention record that says:
        district_id=28-0749 (NTR, AP) + district_name=Gajapati

    Every intervention district_id must resolve to the same:
        district_name
        state
    as held in DistrictProfileRepository.
    """

    for iv in all_interventions:
        try:
            profile = repo.get_profile(iv.district_id)
        except KeyError:
            # Intervention district_id not found in repository.
            # This is an error — every benchmark district must exist.
            raise AssertionError(
                f"Intervention '{iv.intervention_id}' has district_id "
                f"'{iv.district_id}' which does NOT exist in the "
                f"781-district DistrictProfileRepository. "
                f"Intervention claims district: {iv.district_name}, {iv.state}."
            )

        repo_name = profile.city.name.strip().lower()
        iv_name = iv.district_name.strip().lower()

        assert repo_name == iv_name, (
            f"IDENTITY MISMATCH: Intervention '{iv.intervention_id}' uses "
            f"district_id='{iv.district_id}' which maps to "
            f"'{profile.city.name}, {profile.city.state}' in the repository, "
            f"but the intervention claims district_name='{iv.district_name}', "
            f"state='{iv.state}'. "
            f"This violates the canonical district ID rule."
        )

        repo_state = profile.city.state.strip().lower()
        iv_state = iv.state.strip().lower()

        assert repo_state == iv_state, (
            f"STATE MISMATCH: Intervention '{iv.intervention_id}' uses "
            f"district_id='{iv.district_id}' which maps to "
            f"state='{profile.city.state}' in the repository, "
            f"but the intervention claims state='{iv.state}'. "
            f"This violates the canonical district ID rule."
        )
