"""
CivicIntel — Engine 4B Test Suite

Tests:
- Intervention schema validation
- Duplicate intervention ID prevention
- Invalid source tier handling
- ClaimStatus validation
- Evidence filtering by tier
- Missing evidence handling
- Feasibility with missing target features → UNKNOWN (not imputed)
- Transfer classification: INSUFFICIENT_EVIDENCE when evidence missing
- Transfer classification: agriculture context → valid outcome for Koraput
- Technology catalogue: modernization hints for agriculture
- API: /interventions returns structure
- API: /benchmark-analysis returns structure with feasibility
- No hallucinated values (cost, outcome)
- Self-match regression (existing behavior preserved)
- 781-district repository not affected
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.benchmark_source_registry import (
    ClaimStatus,
    SourceTier,
    claim_status_allowed_for_public_fact,
    claim_status_requires_disclaimer,
    get_source_classification,
    is_authoritative_intervention_source,
)
from app.ai.feasibility_engine import (
    DimensionStatus,
    FeasibilityOverall,
    assess_feasibility,
)
from app.ai.intervention_dna import build_intervention_dna
from app.ai.technology_catalogue import get_sector_modernization_hints
from app.ai.transfer_classifier import (
    TransferClassification,
    classify_transfer,
)
from app.models.city import City, CityProfile
from app.models.intervention import BenchmarkIntervention, InterventionSource


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture()
def sample_intervention() -> BenchmarkIntervention:
    """A minimal valid intervention for testing."""

    return BenchmarkIntervention(
        intervention_id="TEST-AGR-001",
        district_id="21-0353",
        district_name="Gajapati",
        state="Odisha",
        intervention_name="Test Rice Intervention",
        sector="Agriculture",
        problem_addressed="Under-utilization of fallow land.",
        resources_required=["Seeds", "Agricultural extension support"],
        infrastructure_required=["Irrigation"],
        technology_used=["ADAPT Portal", "Digital Crop Survey"],
        workforce_requirements=["Agricultural extension staff"],
        sources=[
            InterventionSource(
                source_id="TEST-SRC-001",
                title="Test Agricultural Report",
                organization="Government of Odisha",
                source_type="PRIMARY_OFFICIAL",
                publication_year=2025,
                evidence_quality="high",
                verified=True,
            )
        ],
        evidence_status="documented",
        extraction_confidence=0.95,
    )


@pytest.fixture()
def sparse_target_profile() -> CityProfile:
    """A district profile with minimal data (most fields missing)."""

    return CityProfile(
        city=City(
            city_id="test-sparse-001",
            name="Sparse Test District",
            state="Test State",
        )
    )


@pytest.fixture()
def rich_agricultural_profile() -> CityProfile:
    """A district profile with strong agricultural context data."""

    return CityProfile(
        city=City(
            city_id="test-agr-001",
            name="Agricultural Test District",
            state="Odisha",
        ),
        population=1200000,
        literacy_rate=58.0,
        terrain="hilly",
        primary_occupations=["agriculture", "farming", "forest"],
        economy_profile="Predominantly agricultural economy",
        natural_resources=["forest", "minerals", "water"],
        infrastructure_index=32.0,
        development_indicators={
            "rural_population_pct": 87.5,
            "urban_population_pct": 12.5,
            "st_pct": 48.2,
            "sc_pct": 16.8,
        },
    )


# ============================================================================
# PHASE 1-2: INTERVENTION SCHEMA VALIDATION
# ============================================================================


class TestInterventionSchema:
    """Verify the BenchmarkIntervention model validates correctly."""

    def test_valid_intervention_validates(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """A correctly formed intervention must validate without error."""

        assert sample_intervention.intervention_id == "TEST-AGR-001"
        assert sample_intervention.sector == "Agriculture"
        assert sample_intervention.evidence_status == "documented"

    def test_intervention_cost_none_is_valid(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Missing cost is valid — never fabricated."""

        assert sample_intervention.cost is None
        assert sample_intervention.cost_unit is None

    def test_intervention_outcomes_empty_is_valid(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Empty outcomes list is valid — outcomes not fabricated."""

        assert isinstance(sample_intervention.outcomes, list)

    def test_intervention_negative_cost_rejected(self) -> None:
        """Cost must be non-negative."""

        with pytest.raises(ValidationError):
            BenchmarkIntervention(
                intervention_id="BAD-001",
                district_id="test",
                district_name="Test",
                state="Test",
                intervention_name="Bad",
                sector="Agriculture",
                cost=-100.0,
            )

    def test_intervention_year_out_of_range_rejected(self) -> None:
        """Implementation year must be in [1900, 2100]."""

        with pytest.raises(ValidationError):
            BenchmarkIntervention(
                intervention_id="BAD-002",
                district_id="test",
                district_name="Test",
                state="Test",
                intervention_name="Bad",
                sector="Agriculture",
                implementation_start=1800,
            )


# ============================================================================
# PHASE 2: DUPLICATE INTERVENTION ID PREVENTION
# ============================================================================


class TestDuplicateInterventionIDPrevention:
    """Verify the store rejects duplicate intervention IDs."""

    def test_duplicate_id_rejected(
        self,
        tmp_path,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Adding the same ID twice must raise ValueError."""

        store = BenchmarkInterventionStore(
            tmp_path / "test_interventions.json"
        )

        store.add(sample_intervention)

        with pytest.raises(ValueError, match="Duplicate"):
            store.add(sample_intervention)

    def test_different_ids_accepted(
        self,
        tmp_path,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Adding different IDs must succeed."""

        store = BenchmarkInterventionStore(
            tmp_path / "test_interventions.json"
        )

        store.add(sample_intervention)

        iv2 = sample_intervention.model_copy(
            update={"intervention_id": "TEST-AGR-002"}
        )
        store.add(iv2)

        assert store.count() == 2


# ============================================================================
# PHASE 2: SOURCE TIER AND CLAIM STATUS
# ============================================================================


class TestSourceHierarchy:
    """Verify source tier and claim status helpers."""

    def test_tier1_is_authoritative(self) -> None:
        """Tier 1 must be authoritative for interventions."""

        assert is_authoritative_intervention_source(
            SourceTier.PRIMARY_OFFICIAL
        )

    def test_tier2_is_authoritative(self) -> None:
        """Tier 2 must also be authoritative."""

        assert is_authoritative_intervention_source(
            SourceTier.OFFICIAL_INSTITUTIONAL
        )

    def test_tier3_is_not_authoritative(self) -> None:
        """Tier 3 (academic) must NOT be independently authoritative."""

        assert not is_authoritative_intervention_source(
            SourceTier.ACADEMIC_RESEARCH
        )

    def test_tier5_is_not_authoritative(self) -> None:
        """Tier 5 must NOT be authoritative."""

        assert not is_authoritative_intervention_source(
            SourceTier.DISCOVERY_ONLY
        )

    def test_invalid_source_tier_raises(self) -> None:
        """An invalid tier value must raise ValueError."""

        with pytest.raises((ValueError, KeyError)):
            get_source_classification(99)  # type: ignore

    def test_claim_status_documented_is_public_fact(self) -> None:
        """DOCUMENTED status must be allowed as a public fact."""

        assert claim_status_allowed_for_public_fact(
            ClaimStatus.DOCUMENTED
        )

    def test_claim_status_ai_inferred_not_public_fact(self) -> None:
        """AI_INFERRED must NOT be allowed as a public fact."""

        assert not claim_status_allowed_for_public_fact(
            ClaimStatus.AI_INFERRED
        )

    def test_claim_status_ai_inferred_requires_disclaimer(self) -> None:
        """AI_INFERRED must require a disclaimer."""

        assert claim_status_requires_disclaimer(
            ClaimStatus.AI_INFERRED
        )

    def test_claim_status_documented_no_disclaimer(self) -> None:
        """DOCUMENTED must NOT require a disclaimer."""

        assert not claim_status_requires_disclaimer(
            ClaimStatus.DOCUMENTED
        )

    def test_claim_status_unverified_requires_disclaimer(self) -> None:
        """UNVERIFIED must require a disclaimer."""

        assert claim_status_requires_disclaimer(
            ClaimStatus.UNVERIFIED
        )


# ============================================================================
# PHASE 4: INTERVENTION DNA
# ============================================================================


class TestInterventionDNA:
    """Verify DNA derivation from intervention records."""

    def test_dna_builds_from_intervention(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """DNA must be buildable from a valid intervention."""

        dna = build_intervention_dna(sample_intervention)

        assert dna.intervention_id == "TEST-AGR-001"
        assert dna.sector == "Agriculture"

    def test_dna_derived_fields_tagged_derived(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Derived DNA fields must be tagged DERIVED."""

        dna = build_intervention_dna(sample_intervention)

        assert dna.normalized_sector_claim_status == ClaimStatus.DERIVED.value

    def test_dna_technology_modernity_classified(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Technology with portals/digital → classified as digital."""

        dna = build_intervention_dna(sample_intervention)

        assert dna.technology_modernity == "digital"

    def test_dna_missing_cost_remains_none(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Missing cost must remain None — not substituted."""

        dna = build_intervention_dna(sample_intervention)

        assert dna.cost is None
        assert dna.cost_unit is None

    def test_dna_evidence_quality_extracted(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Evidence quality must be extracted from sources."""

        dna = build_intervention_dna(sample_intervention)

        assert dna.evidence_quality == "high"


# ============================================================================
# PHASE 5: FEASIBILITY ENGINE
# ============================================================================


class TestFeasibilityEngine:
    """Verify feasibility assessment behaviour."""

    def test_feasibility_sparse_profile_gives_unknown_dimensions(
        self,
        sample_intervention: BenchmarkIntervention,
        sparse_target_profile: CityProfile,
    ) -> None:
        """
        Sparse profile must produce UNKNOWN dimensions —
        never substitute averages.
        """

        dna = build_intervention_dna(sample_intervention)
        result = assess_feasibility(dna, sparse_target_profile)

        unknown_count = sum(
            1
            for d in result.dimensions
            if d.status == DimensionStatus.UNKNOWN
        )

        # Sparse profile should have many unknowns
        assert unknown_count >= 3

    def test_feasibility_sparse_profile_overall_insufficient(
        self,
        sample_intervention: BenchmarkIntervention,
        sparse_target_profile: CityProfile,
    ) -> None:
        """Sparse profile → INSUFFICIENT_DATA or PARTIALLY_ASSESSABLE overall."""

        dna = build_intervention_dna(sample_intervention)
        result = assess_feasibility(dna, sparse_target_profile)

        assert result.overall_status in (
            FeasibilityOverall.INSUFFICIENT_DATA,
            FeasibilityOverall.PARTIALLY_ASSESSABLE,
        )

    def test_feasibility_missing_infrastructure_gives_unknown(
        self,
        sample_intervention: BenchmarkIntervention,
    ) -> None:
        """Missing infrastructure_index → UNKNOWN for infrastructure_fit."""

        profile = CityProfile(
            city=City(
                city_id="no-infra",
                name="No Infra District",
                state="Test",
            ),
            population=500000,
            literacy_rate=65.0,
            primary_occupations=["agriculture"],
            # infrastructure_index intentionally omitted
        )

        dna = build_intervention_dna(sample_intervention)
        result = assess_feasibility(dna, profile)

        infra_dim = next(
            (d for d in result.dimensions if d.dimension == "infrastructure_fit"),
            None,
        )

        assert infra_dim is not None
        assert infra_dim.status == DimensionStatus.UNKNOWN

    def test_feasibility_rich_profile_has_higher_confidence(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
        sparse_target_profile: CityProfile,
    ) -> None:
        """Rich profile must have higher data_confidence than sparse profile."""

        dna = build_intervention_dna(sample_intervention)

        rich_result = assess_feasibility(dna, rich_agricultural_profile)
        sparse_result = assess_feasibility(dna, sparse_target_profile)

        assert rich_result.data_confidence > sparse_result.data_confidence

    def test_feasibility_result_is_dict_serializable(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """to_dict() must return a valid dict without errors."""

        dna = build_intervention_dna(sample_intervention)
        result = assess_feasibility(dna, rich_agricultural_profile)
        d = result.to_dict()

        assert isinstance(d, dict)
        assert "dimensions" in d
        assert "overall_status" in d
        assert "data_confidence" in d

    def test_feasibility_confidence_in_range(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """data_confidence must always be in [0.0, 1.0]."""

        dna = build_intervention_dna(sample_intervention)
        result = assess_feasibility(dna, rich_agricultural_profile)

        assert 0.0 <= result.data_confidence <= 1.0


# ============================================================================
# PHASE 6: TRANSFER CLASSIFIER
# ============================================================================


class TestTransferClassifier:
    """Verify transfer decision classification behaviour."""

    def test_sparse_profile_gives_insufficient_evidence(
        self,
        sample_intervention: BenchmarkIntervention,
        sparse_target_profile: CityProfile,
    ) -> None:
        """Sparse profile must result in INSUFFICIENT_EVIDENCE."""

        dna = build_intervention_dna(sample_intervention)
        feasibility = assess_feasibility(dna, sparse_target_profile)
        decision = classify_transfer(dna, feasibility)

        assert (
            decision.classification
            == TransferClassification.INSUFFICIENT_EVIDENCE
        )

    def test_agricultural_context_match_gives_positive_outcome(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """
        Agricultural intervention + agricultural target profile must
        produce AFFORDABLE_AND_APPLICABLE or valid non-negative outcome.
        Not INSUFFICIENT_EVIDENCE when data is available.
        """

        dna = build_intervention_dna(sample_intervention)
        feasibility = assess_feasibility(dna, rich_agricultural_profile)
        decision = classify_transfer(dna, feasibility)

        # With a rich agricultural profile matching an agriculture intervention,
        # the result must not be INSUFFICIENT_EVIDENCE.
        assert (
            decision.classification
            != TransferClassification.INSUFFICIENT_EVIDENCE
        )

    def test_decision_has_reasons(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """Every decision must have at least one reason."""

        dna = build_intervention_dna(sample_intervention)
        feasibility = assess_feasibility(dna, rich_agricultural_profile)
        decision = classify_transfer(dna, feasibility)

        assert len(decision.reasons) >= 1

    def test_decision_confidence_in_range(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """Confidence must be in [0.0, 1.0]."""

        dna = build_intervention_dna(sample_intervention)
        feasibility = assess_feasibility(dna, rich_agricultural_profile)
        decision = classify_transfer(dna, feasibility)

        assert 0.0 <= decision.confidence <= 1.0

    def test_decision_has_evidence_used(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """Decision must document what evidence was used."""

        dna = build_intervention_dna(sample_intervention)
        feasibility = assess_feasibility(dna, rich_agricultural_profile)
        decision = classify_transfer(dna, feasibility)

        # At least sufficient_evidence outcome populates evidence_used
        # or INSUFFICIENT_EVIDENCE is returned honestly.
        assert isinstance(decision.evidence_used, list)

    def test_decision_to_dict_serializable(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """to_dict() must produce a valid dict."""

        dna = build_intervention_dna(sample_intervention)
        feasibility = assess_feasibility(dna, rich_agricultural_profile)
        decision = classify_transfer(dna, feasibility)
        d = decision.to_dict()

        assert isinstance(d, dict)
        assert "classification" in d
        assert "reasons" in d
        assert "confidence" in d

    def test_no_fabricated_cost_in_decision(
        self,
        sample_intervention: BenchmarkIntervention,
        rich_agricultural_profile: CityProfile,
    ) -> None:
        """No cost must be fabricated if not in source record."""

        dna = build_intervention_dna(sample_intervention)

        # cost is None in the sample fixture
        assert dna.cost is None

        feasibility = assess_feasibility(dna, rich_agricultural_profile)
        decision = classify_transfer(dna, feasibility)

        # The reasons must NOT contain a fabricated cost figure.
        reasons_text = " ".join(decision.reasons)
        assert "₹" not in reasons_text
        assert "crore" not in reasons_text.lower() or "crore" not in sample_intervention.evidence_status

    def test_ai_inferred_modernization_tagged_correctly(self) -> None:
        """Modernization results must be tagged AI_INFERRED."""

        hints = get_sector_modernization_hints(
            "Agriculture",
            [],  # no technology used
        )

        for hint in hints:
            assert hint.claim_status == ClaimStatus.AI_INFERRED.value

    def test_all_four_transfer_outcomes_controlled(
        self,
        rich_agricultural_profile: CityProfile,
        sparse_target_profile: CityProfile,
    ) -> None:
        """Controlled test verifying all 4 outcomes can be produced deterministically."""

        # 1. AFFORDABLE_AND_APPLICABLE: agriculture context match + explicit funding source
        iv_affordable = BenchmarkIntervention(
            intervention_id="CTRL-001",
            district_id="21-0353",
            district_name="Gajapati",
            state="Odisha",
            intervention_name="Funded Agri Initiative",
            sector="Agriculture",
            funding_source="Department of Agriculture",
            technology_used=["ADAPT Portal"],
            sources=[
                InterventionSource(
                    source_id="S-01",
                    title="Doc",
                    organization="Gov",
                    source_type="PRIMARY_OFFICIAL",
                )
            ],
        )
        dna1 = build_intervention_dna(iv_affordable)
        feas1 = assess_feasibility(dna1, rich_agricultural_profile)
        dec1 = classify_transfer(dna1, feas1)
        assert dec1.classification == TransferClassification.AFFORDABLE_AND_APPLICABLE

        # 2. RELEVANT_BUT_NOT_AFFORDABLE: context matches but no funding source / cost unknown
        iv_unfunded = BenchmarkIntervention(
            intervention_id="CTRL-002",
            district_id="21-0353",
            district_name="Gajapati",
            state="Odisha",
            intervention_name="Unfunded Agri Initiative",
            sector="Agriculture",
            cost=None,
            funding_source=None,  # No funding source basis
            technology_used=["ADAPT Portal"],
            sources=[
                InterventionSource(
                    source_id="S-02",
                    title="Doc",
                    organization="Gov",
                    source_type="PRIMARY_OFFICIAL",
                )
            ],
        )
        dna2 = build_intervention_dna(iv_unfunded)
        feas2 = assess_feasibility(dna2, rich_agricultural_profile)
        dec2 = classify_transfer(dna2, feas2)
        assert dec2.classification == TransferClassification.RELEVANT_BUT_NOT_AFFORDABLE

        # 3. OBSOLETE_REQUIRES_MODERN_EQUIVALENT: legacy technology (paper register) + agriculture context
        iv_obsolete = BenchmarkIntervention(
            intervention_id="CTRL-003",
            district_id="21-0353",
            district_name="Gajapati",
            state="Odisha",
            intervention_name="Paper Register System",
            sector="Agriculture",
            geographic_scope="District",
            resources_required=["paper ledgers", "Agricultural extension support"],
            workforce_requirements=["Agricultural extension staff"],
            technology_used=["paper-based agricultural record keeping"],
            sources=[
                InterventionSource(
                    source_id="S-03",
                    title="Doc",
                    organization="Gov",
                    source_type="PRIMARY_OFFICIAL",
                )
            ],
        )
        dna3 = build_intervention_dna(iv_obsolete)
        feas3 = assess_feasibility(dna3, rich_agricultural_profile)
        dec3 = classify_transfer(dna3, feas3)
        assert dec3.classification == TransferClassification.OBSOLETE_REQUIRES_MODERN_EQUIVALENT

        # 4. INSUFFICIENT_EVIDENCE: sparse profile data
        dna4 = build_intervention_dna(iv_affordable)
        feas4 = assess_feasibility(dna4, sparse_target_profile)
        dec4 = classify_transfer(dna4, feas4)
        assert dec4.classification == TransferClassification.INSUFFICIENT_EVIDENCE


# ============================================================================
# PHASE 7: TECHNOLOGY CATALOGUE
# ============================================================================


class TestTechnologyCatalogue:
    """Verify technology catalogue and modernization hints."""

    def test_agriculture_sector_returns_hints(self) -> None:
        """Agriculture sector with no technology should return hints."""

        hints = get_sector_modernization_hints(
            "Agriculture",
            [],
        )

        assert isinstance(hints, list)
        # May be empty if no legacy mechanisms — that is valid.

    def test_digital_intervention_filters_paper_records(self) -> None:
        """
        An intervention already using digital technology should only
        return paper-based mechanisms as candidates (not extension visit
        mechanisms which assume digital is absent).
        """

        hints = get_sector_modernization_hints(
            "Agriculture",
            ["ADAPT Portal", "e-Samrudhi Portal"],
        )

        for hint in hints:
            assert (
                "paper" in hint.mechanism_name.lower()
                or "physical" in hint.mechanism_name.lower()
            )

    def test_all_hints_tagged_ai_inferred(self) -> None:
        """All returned modernization hints must be AI_INFERRED."""

        hints = get_sector_modernization_hints("Agriculture", [])

        for hint in hints:
            assert hint.claim_status == ClaimStatus.AI_INFERRED.value


# ============================================================================
# PHASE 8: API ROUTES (via TestClient)
# ============================================================================


class TestEngine4BAPI:
    """Verify new Engine 4B API routes."""

    @pytest.fixture(autouse=True)
    def _client(self):
        from fastapi.testclient import TestClient
        from app.main import app

        self.client = TestClient(app)

    def _get_koraput_id(self) -> str:
        """Resolve Koraput's district ID via the API."""

        resp = self.client.get("/api/districts?search=Koraput")
        assert resp.status_code == 200
        districts = resp.json()["districts"]
        koraput = next(
            (d for d in districts if d["name"] == "Koraput"),
            None,
        )
        assert koraput is not None, "Koraput not found in registry"
        return koraput["district_id"]

    def test_interventions_route_returns_200(self) -> None:
        """GET /api/district/{id}/interventions must return 200."""

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/interventions"
        )
        assert resp.status_code == 200

    def test_interventions_response_has_required_fields(self) -> None:
        """Interventions response must have engine, target, candidates."""

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/interventions"
        )
        data = resp.json()

        assert data["engine"] == "Engine 4B"
        assert "target" in data
        assert "benchmark_candidates" in data
        assert isinstance(data["benchmark_candidates"], list)

    def test_benchmark_analysis_route_returns_200(self) -> None:
        """GET /api/district/{id}/benchmark-analysis must return 200."""

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/benchmark-analysis"
        )
        assert resp.status_code == 200

    def test_benchmark_analysis_response_structure(self) -> None:
        """benchmark-analysis must return correct top-level structure."""

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/benchmark-analysis"
        )
        data = resp.json()

        assert data["engine"] == "Engine 4B"
        assert "target" in data
        assert "benchmark_candidates" in data
        assert "total_interventions_available" in data
        assert isinstance(
            data["total_interventions_available"], int
        )

    def test_gajapati_interventions_present_in_analysis(self) -> None:
        """
        Gajapati must appear in Koraput's benchmark analysis
        with documented interventions.
        """

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/benchmark-analysis?top_k=5"
        )
        data = resp.json()

        candidates = data["benchmark_candidates"]
        district_names = [c["district_name"] for c in candidates]

        assert "Gajapati" in district_names, (
            f"Gajapati not found in top-5 matches for Koraput. "
            f"Found: {district_names}"
        )

        gajapati = next(
            c for c in candidates if c["district_name"] == "Gajapati"
        )

        assert gajapati["evidence_available"] is True
        assert gajapati["intervention_count"] == 3

    def test_interventions_have_feasibility_and_decision(self) -> None:
        """
        Each Gajapati intervention in the analysis must have
        feasibility and transfer_decision fields.
        """

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/benchmark-analysis?top_k=5"
        )
        data = resp.json()

        candidates = data["benchmark_candidates"]
        gajapati = next(
            (c for c in candidates if c["district_name"] == "Gajapati"),
            None,
        )

        assert gajapati is not None

        for iv in gajapati["interventions"]:
            assert "feasibility" in iv
            assert "transfer_decision" in iv
            td = iv["transfer_decision"]
            assert "classification" in td
            assert "reasons" in td
            assert isinstance(td["reasons"], list)

    def test_no_fabricated_cost_in_api_response(self) -> None:
        """API response must not contain fabricated cost values."""

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/benchmark-analysis?top_k=5"
        )
        data = resp.json()

        candidates = data["benchmark_candidates"]
        gajapati = next(
            (c for c in candidates if c["district_name"] == "Gajapati"),
            None,
        )

        if gajapati:
            for iv in gajapati["interventions"]:
                # All 3 Gajapati interventions have null cost
                assert iv["cost"] is None, (
                    f"Fabricated cost found for {iv['intervention_name']}"
                )

    def test_existing_match_route_still_works(self) -> None:
        """Existing /match route must still return 200 — no regression."""

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/match"
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["engine"] == "Engine 4"

    def test_existing_profile_route_still_works(self) -> None:
        """Existing /api/district/{id} route must still return 200."""

        district_id = self._get_koraput_id()
        resp = self.client.get(f"/api/district/{district_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["engine"] == "Engine 3"

    def test_districts_without_evidence_show_false(self) -> None:
        """
        Benchmark districts without documented interventions must
        show evidence_available: false, not fabricated content.
        """

        district_id = self._get_koraput_id()
        resp = self.client.get(
            f"/api/district/{district_id}/interventions"
        )
        data = resp.json()

        candidates = data["benchmark_candidates"]

        for candidate in candidates:
            if candidate["district_name"] != "Gajapati":
                # Non-Gajapati districts have no interventions yet
                if not candidate["evidence_available"]:
                    assert candidate["intervention_count"] == 0
                    assert candidate["interventions"] == []


# ============================================================================
# REGRESSION: EXISTING ENGINE BEHAVIOR
# ============================================================================


class TestExistingEngineRegression:
    """Confirm Engine 3 and Engine 4A behavior is unchanged."""

    def test_repository_still_has_781_districts(self) -> None:
        """District repository must still load 781 districts."""

        from app.ai.district_profile_repository import (
            DistrictProfileRepository,
        )

        repo = DistrictProfileRepository()
        assert repo.count == 781

    def test_no_self_match_regression(self) -> None:
        """Engine 4 must never match a district to itself."""

        from app.ai.city_matching_engine import match_city
        from app.ai.district_profile_repository import (
            DistrictProfileRepository,
        )

        repo = DistrictProfileRepository()

        # Find Koraput
        koraput_profile = None
        for district_id in repo.district_ids():
            profile = repo.get_profile(district_id)
            if profile.city.name == "Koraput":
                koraput_profile = profile
                break

        assert koraput_profile is not None

        benchmarks = repo.all_profiles()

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
