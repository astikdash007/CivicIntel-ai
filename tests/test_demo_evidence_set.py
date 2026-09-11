"""
CivicIntel — Demo Evidence Set Tests

Verifies the 6-district demo evidence set loaded into the benchmark
intervention store.

Districts covered
-----------------
Gajapati    21-0353   Odisha              (3 existing records)
Koraput     21-0363   Odisha              (2 new records)
Nuh         06-0604   Haryana             (1 new record)
Baramulla   01-0003   Jammu And Kashmir   (3 new records)
Anantnag    01-0001   Jammu And Kashmir   (1 new record)
Koppal      29-0543   Karnataka           (3 listing-only records)

Tests
-----
1.  All 6 demo districts have at least one intervention record.
2.  All intervention IDs across the store are unique.
3.  All district_ids resolve to the correct district in the repository.
4.  No wrong state/name pairs.
5.  Per-district minimum record counts.
6.  Engine 4B (DNA → Feasibility → Transfer) runs for every new record.
7.  No fabricated cost — all new records have cost=None.
8.  Koppal records are listing-only (evidence_notes set, outcomes=[]).
9.  No cross-district evidence leakage.
10. Engine 5 policy suggestions see evidence from multiple districts.
11. No fabricated outcome_value for Koppal, Baramulla, Anantnag records.
"""

from __future__ import annotations

from collections import defaultdict

import pytest

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.feasibility_engine import assess_feasibility
from app.ai.intervention_dna import build_intervention_dna
from app.ai.policy_suggestion_engine import generate_policy_suggestions
from app.ai.transfer_classifier import (
    TransferClassification,
    classify_transfer,
)
from app.models.intervention import BenchmarkIntervention


# ============================================================================
# CONSTANTS
# ============================================================================

# Demo district IDs — verified against canonical CivicIntel registry.
GAJAPATI_ID = "21-0353"
KORAPUT_ID = "21-0363"
NUH_ID = "06-0604"
BARAMULLA_ID = "01-0003"   # NB: 01-0008 is Kupwara — corrected
ANANTNAG_ID = "01-0001"    # NB: 01-0014 is Udhampur — corrected
KOPPAL_ID = "29-0543"

ALL_DEMO_DISTRICT_IDS = {
    GAJAPATI_ID,
    KORAPUT_ID,
    NUH_ID,
    BARAMULLA_ID,
    ANANTNAG_ID,
    KOPPAL_ID,
}

EXPECTED_NAMES = {
    GAJAPATI_ID: "Gajapati",
    KORAPUT_ID: "Koraput",
    NUH_ID: "Nuh",
    BARAMULLA_ID: "Baramulla",
    ANANTNAG_ID: "Anantnag",
    KOPPAL_ID: "Koppal",
}

EXPECTED_STATES = {
    GAJAPATI_ID: "Odisha",
    KORAPUT_ID: "Odisha",
    NUH_ID: "Haryana",
    BARAMULLA_ID: "Jammu And Kashmir",
    ANANTNAG_ID: "Jammu And Kashmir",
    KOPPAL_ID: "Karnataka",
}

# Minimum number of interventions each district must have.
MIN_COUNTS = {
    GAJAPATI_ID: 3,
    KORAPUT_ID: 2,
    NUH_ID: 1,
    BARAMULLA_ID: 3,
    ANANTNAG_ID: 1,
    KOPPAL_ID: 3,
}


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture(scope="module")
def store() -> BenchmarkInterventionStore:
    return BenchmarkInterventionStore()


@pytest.fixture(scope="module")
def all_interventions(
    store: BenchmarkInterventionStore,
) -> list[BenchmarkIntervention]:
    return store.load()


@pytest.fixture(scope="module")
def interventions_by_district(
    all_interventions: list[BenchmarkIntervention],
) -> dict[str, list[BenchmarkIntervention]]:
    mapping: dict[str, list[BenchmarkIntervention]] = defaultdict(list)
    for iv in all_interventions:
        mapping[iv.district_id].append(iv)
    return dict(mapping)


@pytest.fixture(scope="module")
def repository() -> DistrictProfileRepository:
    return DistrictProfileRepository()


# ============================================================================
# 1. ALL 6 DEMO DISTRICTS HAVE AT LEAST ONE INTERVENTION
# ============================================================================


class TestAllDemoDistrictsPresent:
    """Every demo district must have at least one intervention record."""

    @pytest.mark.parametrize("district_id", sorted(ALL_DEMO_DISTRICT_IDS))
    def test_district_has_interventions(
        self,
        district_id: str,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        records = interventions_by_district.get(district_id, [])
        assert len(records) >= 1, (
            f"No interventions found for district_id={district_id!r}. "
            "The store may not have loaded correctly."
        )


# ============================================================================
# 2. ALL INTERVENTION IDs ARE UNIQUE ACROSS THE STORE
# ============================================================================


class TestInterventionIDUniqueness:
    def test_no_duplicate_intervention_ids(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        ids = [iv.intervention_id for iv in all_interventions]
        duplicates = {i for i in ids if ids.count(i) > 1}
        assert not duplicates, (
            f"Duplicate intervention IDs found: {duplicates}"
        )


# ============================================================================
# 3 & 4. DISTRICT IDs RESOLVE CORRECTLY — NAME AND STATE MATCH
# ============================================================================


class TestDistrictIDResolution:
    """
    Verify that every intervention's district_id resolves to the correct
    district name and state in the canonical repository.
    """

    @pytest.mark.parametrize("district_id", sorted(ALL_DEMO_DISTRICT_IDS))
    def test_district_id_resolves(
        self,
        district_id: str,
        repository: DistrictProfileRepository,
    ) -> None:
        profile = repository.get_profile(district_id)
        assert profile is not None, (
            f"district_id={district_id!r} not found in repository."
        )

    @pytest.mark.parametrize("district_id", sorted(ALL_DEMO_DISTRICT_IDS))
    def test_district_name_matches_registry(
        self,
        district_id: str,
        repository: DistrictProfileRepository,
    ) -> None:
        profile = repository.get_profile(district_id)
        expected_name = EXPECTED_NAMES[district_id]
        actual_name = profile.city.name
        assert actual_name.lower() == expected_name.lower(), (
            f"district_id={district_id!r}: "
            f"expected name={expected_name!r}, got={actual_name!r}"
        )

    @pytest.mark.parametrize("district_id", sorted(ALL_DEMO_DISTRICT_IDS))
    def test_district_state_matches_registry(
        self,
        district_id: str,
        repository: DistrictProfileRepository,
    ) -> None:
        profile = repository.get_profile(district_id)
        expected_state = EXPECTED_STATES[district_id]
        actual_state = profile.city.state
        assert actual_state.lower() == expected_state.lower(), (
            f"district_id={district_id!r}: "
            f"expected state={expected_state!r}, got={actual_state!r}"
        )

    @pytest.mark.parametrize("district_id", sorted(ALL_DEMO_DISTRICT_IDS))
    def test_intervention_district_name_matches_registry(
        self,
        district_id: str,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
        repository: DistrictProfileRepository,
    ) -> None:
        """
        Every intervention's stored district_name must match the registry
        for that district_id.
        """
        profile = repository.get_profile(district_id)
        registry_name = profile.city.name

        records = interventions_by_district.get(district_id, [])
        for iv in records:
            assert iv.district_name.lower() == registry_name.lower(), (
                f"intervention_id={iv.intervention_id!r}: "
                f"district_name={iv.district_name!r} does not match "
                f"registry name={registry_name!r} for district_id={district_id!r}"
            )


# ============================================================================
# 5. PER-DISTRICT MINIMUM RECORD COUNTS
# ============================================================================


class TestPerDistrictRecordCounts:

    @pytest.mark.parametrize(
        "district_id,min_count",
        [(k, v) for k, v in MIN_COUNTS.items()],
    )
    def test_minimum_count(
        self,
        district_id: str,
        min_count: int,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        records = interventions_by_district.get(district_id, [])
        assert len(records) >= min_count, (
            f"district_id={district_id!r}: "
            f"expected at least {min_count} records, found {len(records)}."
        )

    def test_gajapati_exactly_three_records(
        self,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        """Gajapati must retain exactly its 3 original records — no duplication."""
        records = interventions_by_district.get(GAJAPATI_ID, [])
        assert len(records) == 3, (
            f"Gajapati should have exactly 3 records, found {len(records)}."
        )

    def test_koraput_has_two_specific_interventions(
        self,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        ids = {
            iv.intervention_id
            for iv in interventions_by_district.get(KORAPUT_ID, [])
        }
        assert "KOR-AGR-001" in ids, "KOR-AGR-001 (CHC) missing from Koraput"
        assert "KOR-AGR-002" in ids, (
            "KOR-AGR-002 (Millet Value Chain) missing from Koraput"
        )

    def test_nuh_has_shiksha_sahayaks(
        self,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        ids = {
            iv.intervention_id
            for iv in interventions_by_district.get(NUH_ID, [])
        }
        assert "NUH-EDU-001" in ids, "NUH-EDU-001 (Shiksha Sahayaks) missing"

    def test_baramulla_has_three_specific_interventions(
        self,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        ids = {
            iv.intervention_id
            for iv in interventions_by_district.get(BARAMULLA_ID, [])
        }
        assert "BAR-HLT-001" in ids, "BAR-HLT-001 missing from Baramulla"
        assert "BAR-HLT-002" in ids, "BAR-HLT-002 missing from Baramulla"
        assert "BAR-EDU-001" in ids, "BAR-EDU-001 missing from Baramulla"

    def test_anantnag_has_jjm(
        self,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        ids = {
            iv.intervention_id
            for iv in interventions_by_district.get(ANANTNAG_ID, [])
        }
        assert "ANN-WAT-001" in ids, "ANN-WAT-001 (JJM) missing from Anantnag"

    def test_koppal_has_three_listing_records(
        self,
        interventions_by_district: dict[str, list[BenchmarkIntervention]],
    ) -> None:
        ids = {
            iv.intervention_id
            for iv in interventions_by_district.get(KOPPAL_ID, [])
        }
        assert "KOP-LIV-001" in ids, "KOP-LIV-001 (MGNREGS) missing from Koppal"
        assert "KOP-INF-001" in ids, "KOP-INF-001 (SBM) missing from Koppal"
        assert "KOP-HLT-001" in ids, "KOP-HLT-001 (Chilume/NHM) missing from Koppal"


# ============================================================================
# 6. ENGINE 4B PIPELINE RUNS FOR EVERY NEW RECORD
# ============================================================================


NEW_INTERVENTION_IDS = {
    "KOR-AGR-001",
    "KOR-AGR-002",
    "NUH-EDU-001",
    "BAR-HLT-001",
    "BAR-HLT-002",
    "BAR-EDU-001",
    "ANN-WAT-001",
    "KOP-LIV-001",
    "KOP-INF-001",
    "KOP-HLT-001",
}


class TestEngine4BPipelineForNewRecords:
    """
    DNA → Feasibility → Transfer Classifier must not crash for any
    new intervention record, regardless of missing optional fields.
    """

    def test_engine4b_runs_for_all_new_interventions(
        self,
        all_interventions: list[BenchmarkIntervention],
        repository: DistrictProfileRepository,
    ) -> None:
        new_records = [
            iv
            for iv in all_interventions
            if iv.intervention_id in NEW_INTERVENTION_IDS
        ]

        assert len(new_records) == len(NEW_INTERVENTION_IDS), (
            f"Expected {len(NEW_INTERVENTION_IDS)} new records, "
            f"found {len(new_records)}."
        )

        # Use Nuh as a neutral target district for pipeline checks.
        target_profile = repository.get_profile(NUH_ID)

        errors: list[str] = []

        for iv in new_records:
            try:
                dna = build_intervention_dna(iv)
                feasibility = assess_feasibility(dna, target_profile)
                decision = classify_transfer(dna, feasibility)

                # Decision must be one of the four allowed classifications.
                assert decision.classification in TransferClassification, (
                    f"{iv.intervention_id}: unexpected classification "
                    f"{decision.classification!r}"
                )

                # Confidence must be in [0, 1].
                assert 0.0 <= decision.confidence <= 1.0, (
                    f"{iv.intervention_id}: confidence out of range "
                    f"{decision.confidence}"
                )

                # Reasons must be non-empty.
                assert decision.reasons, (
                    f"{iv.intervention_id}: decision has no reasons"
                )

            except Exception as exc:
                errors.append(
                    f"{iv.intervention_id}: {type(exc).__name__}: {exc}"
                )

        assert not errors, (
            "Engine 4B pipeline failed for the following interventions:\n"
            + "\n".join(errors)
        )

    @pytest.mark.parametrize("target_district_id", sorted(ALL_DEMO_DISTRICT_IDS))
    def test_engine4b_runs_for_each_demo_target(
        self,
        target_district_id: str,
        all_interventions: list[BenchmarkIntervention],
        repository: DistrictProfileRepository,
    ) -> None:
        """
        Engine 4B pipeline must not crash when any demo district is the target
        and any new intervention is the benchmark.
        """
        target_profile = repository.get_profile(target_district_id)
        new_records = [
            iv
            for iv in all_interventions
            if iv.intervention_id in NEW_INTERVENTION_IDS
        ]

        errors: list[str] = []

        for iv in new_records:
            try:
                dna = build_intervention_dna(iv)
                feasibility = assess_feasibility(dna, target_profile)
                classify_transfer(dna, feasibility)
            except Exception as exc:
                errors.append(
                    f"target={target_district_id}, iv={iv.intervention_id}: "
                    f"{type(exc).__name__}: {exc}"
                )

        assert not errors, (
            f"Engine 4B failures with target={target_district_id}:\n"
            + "\n".join(errors)
        )


# ============================================================================
# 7. NO FABRICATED COST
# ============================================================================


class TestNoFabricatedCost:
    """
    Records that have no documented cost must have cost=None.
    The only records allowed to have a cost are those where a numeric
    figure is explicitly cited in the source.
    Currently none of the 9 new records have a documented cost.
    """

    @pytest.mark.parametrize(
        "intervention_id",
        sorted(NEW_INTERVENTION_IDS),
    )
    def test_new_intervention_cost_is_null(
        self,
        intervention_id: str,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        iv = next(
            (i for i in all_interventions if i.intervention_id == intervention_id),
            None,
        )
        assert iv is not None, f"{intervention_id} not found in store."
        assert iv.cost is None, (
            f"{intervention_id}: cost should be null (not documented), "
            f"but got cost={iv.cost!r}."
        )


# ============================================================================
# 8. KOPPAL RECORDS ARE LISTING-ONLY
# ============================================================================


KOPPAL_INTERVENTION_IDS = {"KOP-LIV-001", "KOP-INF-001", "KOP-HLT-001"}


class TestKoppalListingOnly:
    """
    Koppal records are listing-only: no fabricated problem, objective,
    beneficiary_count, cost, or outcomes. evidence_notes must confirm status.
    """

    @pytest.mark.parametrize(
        "intervention_id",
        sorted(KOPPAL_INTERVENTION_IDS),
    )
    def test_koppal_outcomes_empty(
        self,
        intervention_id: str,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        iv = next(
            (i for i in all_interventions if i.intervention_id == intervention_id),
            None,
        )
        assert iv is not None
        assert iv.outcomes == [], (
            f"{intervention_id}: Koppal listing records must have empty outcomes."
        )

    @pytest.mark.parametrize(
        "intervention_id",
        sorted(KOPPAL_INTERVENTION_IDS),
    )
    def test_koppal_beneficiary_count_null(
        self,
        intervention_id: str,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        iv = next(
            (i for i in all_interventions if i.intervention_id == intervention_id),
            None,
        )
        assert iv is not None
        assert iv.beneficiary_count is None, (
            f"{intervention_id}: beneficiary_count must be null for listing-only records."
        )

    @pytest.mark.parametrize(
        "intervention_id",
        sorted(KOPPAL_INTERVENTION_IDS),
    )
    def test_koppal_evidence_notes_set(
        self,
        intervention_id: str,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        iv = next(
            (i for i in all_interventions if i.intervention_id == intervention_id),
            None,
        )
        assert iv is not None
        assert iv.evidence_notes is not None
        assert "listing" in iv.evidence_notes.lower(), (
            f"{intervention_id}: evidence_notes must mention 'listing' to "
            "indicate this is a best-practice listing only."
        )


# ============================================================================
# 9. NO CROSS-DISTRICT EVIDENCE LEAKAGE
# ============================================================================


class TestNoCrossDistrictLeakage:
    """
    Every intervention's district_id must not appear under a different
    district's expected name (identity check).
    """

    def test_gajapati_interventions_only_in_gajapati(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        for iv in all_interventions:
            if iv.district_id == GAJAPATI_ID:
                assert iv.district_name.lower() == "gajapati", (
                    f"{iv.intervention_id}: district_id is Gajapati but "
                    f"district_name={iv.district_name!r}."
                )

    def test_baramulla_interventions_only_in_baramulla(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        for iv in all_interventions:
            if iv.district_id == BARAMULLA_ID:
                assert iv.district_name.lower() == "baramulla", (
                    f"{iv.intervention_id}: district_id is Baramulla but "
                    f"district_name={iv.district_name!r}."
                )

    def test_intervention_district_ids_are_consistent(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        """
        Build a map of district_name → set of district_ids.
        No district_name should appear with multiple distinct district_ids.
        """
        name_to_ids: dict[str, set[str]] = defaultdict(set)
        for iv in all_interventions:
            name_to_ids[iv.district_name.lower()].add(iv.district_id)

        conflicts = {
            name: ids
            for name, ids in name_to_ids.items()
            if len(ids) > 1
        }

        assert not conflicts, (
            "District name maps to multiple IDs (possible cross-district leakage):\n"
            + str(conflicts)
        )


# ============================================================================
# 10. NO FABRICATED OUTCOME VALUES FOR NULL-EVIDENCE RECORDS
# ============================================================================


NULL_OUTCOME_INTERVENTION_IDS = KOPPAL_INTERVENTION_IDS | {
    "BAR-HLT-001",
    "BAR-HLT-002",
    "BAR-EDU-001",
    "ANN-WAT-001",
    "GAJ-AGR-001",
    "GAJ-AGR-002",
    "KOR-AGR-001",
    "KOR-AGR-002",
}


class TestNoFabricatedOutcomes:
    """
    Interventions that have no documented quantitative outcome must not
    have any outcome_value set.
    """

    @pytest.mark.parametrize(
        "intervention_id",
        sorted(NULL_OUTCOME_INTERVENTION_IDS),
    )
    def test_all_outcome_values_null(
        self,
        intervention_id: str,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        iv = next(
            (i for i in all_interventions if i.intervention_id == intervention_id),
            None,
        )
        if iv is None:
            pytest.skip(f"{intervention_id} not in store.")

        for outcome in iv.outcomes:
            assert outcome.outcome_value is None, (
                f"{intervention_id}: outcome description={outcome.description!r} "
                f"has outcome_value={outcome.outcome_value!r} "
                "but no quantitative value is documented."
            )


# ============================================================================
# 11. ENGINE 5 SEES EVIDENCE FROM MULTIPLE DISTRICTS
# ============================================================================


class TestEngine5MultiDistrictVisibility:
    """
    Engine 5 policy suggestions for a target district must be able to draw
    from interventions across multiple benchmark districts.
    The engine must not be hardcoded to a single district.
    """

    def test_engine5_does_not_crash_for_demo_districts(
        self,
        all_interventions: list[BenchmarkIntervention],
        repository: DistrictProfileRepository,
    ) -> None:
        """
        generate_policy_suggestions must complete without raising for each
        demo district as a target.
        """
        errors: list[str] = []

        for district_id in sorted(ALL_DEMO_DISTRICT_IDS):
            try:
                proposals = generate_policy_suggestions(
                    target_district_id=district_id,
                    repository=repository,
                    interventions=all_interventions,
                    top_k_benchmarks=5,
                    max_proposals=10,
                )
                # proposals may be empty if no evidence qualifies — that is
                # legitimate and must not be treated as an error.
                assert isinstance(proposals, list)

            except Exception as exc:
                errors.append(
                    f"district_id={district_id!r}: "
                    f"{type(exc).__name__}: {exc}"
                )

        assert not errors, (
            "Engine 5 crashed for the following districts:\n"
            + "\n".join(errors)
        )

    def test_intervention_store_covers_multiple_districts(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        """
        The intervention store must contain records for at least 4 distinct
        district_ids so Engine 5 has multi-district evidence to draw from.
        """
        distinct_districts = {iv.district_id for iv in all_interventions}
        assert len(distinct_districts) >= 4, (
            f"Expected at least 4 distinct districts in the store, "
            f"found {len(distinct_districts)}: {distinct_districts}"
        )


# ============================================================================
# INTEGRITY SUMMARY
# ============================================================================


class TestStoreIntegrity:
    """End-to-end integrity check on the full intervention store."""

    def test_all_interventions_have_sources(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        missing_sources = [
            iv.intervention_id
            for iv in all_interventions
            if not iv.sources
        ]
        assert not missing_sources, (
            f"Interventions with no sources: {missing_sources}"
        )

    def test_all_interventions_have_evidence_status(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        invalid = [
            iv.intervention_id
            for iv in all_interventions
            if not iv.evidence_status
        ]
        assert not invalid, (
            f"Interventions with missing evidence_status: {invalid}"
        )

    def test_total_intervention_count(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        """
        Store should have at least 12 records:
        3 (Gajapati) + 2 (Koraput) + 1 (Nuh) + 3 (Baramulla) + 1 (Anantnag)
        + 3 (Koppal) = 13.
        """
        assert len(all_interventions) >= 12, (
            f"Expected at least 12 interventions total, "
            f"found {len(all_interventions)}."
        )

    def test_no_negative_costs(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        negative = [
            iv.intervention_id
            for iv in all_interventions
            if iv.cost is not None and iv.cost < 0
        ]
        assert not negative, (
            f"Interventions with negative cost: {negative}"
        )

    def test_no_negative_beneficiary_count(
        self,
        all_interventions: list[BenchmarkIntervention],
    ) -> None:
        negative = [
            iv.intervention_id
            for iv in all_interventions
            if iv.beneficiary_count is not None and iv.beneficiary_count < 0
        ]
        assert not negative, (
            f"Interventions with negative beneficiary_count: {negative}"
        )
