"""
CivicIntel — Target Feasibility Engine (Engine 4D)

Purpose
-------
Deterministically compare a benchmark intervention's requirements
against the target district's available Engine 3 evidence.

This module answers:

    "How well does the target district appear to support
     the requirements of this intervention?"

It does NOT make the final transfer decision.

That belongs to transfer_classifier.py.

Design principles
-----------------
1. Missing data remains UNKNOWN.
2. No average imputation.
3. No fabricated costs.
4. No unsupported claims of affordability.
5. Requirement-specific checks are preferred over generic keywords.
6. Derived assessments are explicitly labelled DERIVED.
7. Historical Census values retain their baseline wording.
8. Unknown evidence lowers confidence.
9. Feasibility is distinct from transferability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Iterable

from app.ai.benchmark_source_registry import ClaimStatus
from app.ai.intervention_dna import InterventionDNA
from app.models.city import CityProfile


# ============================================================================
# ENUMS
# ============================================================================


class DimensionStatus(StrEnum):
    """Result of one feasibility dimension."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class FeasibilityOverall(StrEnum):
    """Overall evidence completeness."""

    FULLY_ASSESSABLE = "fully_assessable"
    PARTIALLY_ASSESSABLE = "partially_assessable"
    INSUFFICIENT_DATA = "insufficient_data"


# ============================================================================
# DIMENSION RESULT
# ============================================================================


@dataclass(frozen=True)
class DimensionResult:
    """
    Result for one feasibility dimension.

    status:
        HIGH / MEDIUM / LOW / UNKNOWN

    claim_status:
        Indicates that the result is a CivicIntel-derived assessment.
    """

    dimension: str

    status: DimensionStatus

    reason: str

    claim_status: str

    evidence_basis: list[str] = field(
        default_factory=list
    )

    assessed: bool = True

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "status": self.status.value,
            "reason": self.reason,
            "claim_status": self.claim_status,
            "evidence_basis": self.evidence_basis,
            "assessed": self.assessed,
        }


# ============================================================================
# COMPLETE ASSESSMENT
# ============================================================================


@dataclass(frozen=True)
class FeasibilityAssessment:
    """
    Complete feasibility assessment for one intervention and
    one target district.
    """

    intervention_id: str

    intervention_name: str

    target_district_id: str

    target_district_name: str

    dimensions: list[DimensionResult] = field(
        default_factory=list
    )

    overall_status: FeasibilityOverall = (
        FeasibilityOverall.INSUFFICIENT_DATA
    )

    data_confidence: float = 0.0

    summary: str = "Assessment not computed."

    def dimension(
        self,
        name: str,
    ) -> DimensionResult | None:
        """
        Retrieve a dimension result by name.
        """

        for item in self.dimensions:
            if item.dimension == name:
                return item

        return None

    def to_dict(self) -> dict:
        return {
            "intervention_id": self.intervention_id,
            "intervention_name": self.intervention_name,
            "target_district_id": self.target_district_id,
            "target_district_name": self.target_district_name,
            "overall_status": self.overall_status.value,
            "data_confidence": round(
                self.data_confidence,
                3,
            ),
            "summary": self.summary,
            "dimensions": [
                item.to_dict()
                for item in self.dimensions
            ],
        }


# ============================================================================
# HELPERS
# ============================================================================


def _normalised_text(
    values: Iterable[str],
) -> str:
    """
    Safely combine string values into lowercase searchable text.
    """

    return " ".join(
        str(value).strip().lower()
        for value in values
        if value is not None
        and str(value).strip()
    )


def _target_context_text(
    profile: CityProfile,
) -> str:
    """
    Build context evidence from explicitly available Engine 3
    profile fields.

    This is a search/context representation only.
    It does not claim that a keyword proves resource availability.
    """

    occupations = _normalised_text(
        profile.primary_occupations
    )

    resources = _normalised_text(
        profile.natural_resources
    )

    indicators = _normalised_text(
        profile.development_indicators.keys()
    )

    terrain = (
        str(profile.terrain).strip().lower()
        if profile.terrain
        else ""
    )

    climate = (
        str(profile.climate).strip().lower()
        if profile.climate
        else ""
    )

    economy = (
        str(profile.economy_profile).strip().lower()
        if profile.economy_profile
        else ""
    )

    return " ".join(
        part
        for part in (
            occupations,
            resources,
            indicators,
            terrain,
            climate,
            economy,
        )
        if part
    )


def _has_any(
    text: str,
    keywords: Iterable[str],
) -> bool:
    return any(
        keyword.lower() in text
        for keyword in keywords
    )


# ============================================================================
# CONTEXT FIT
# ============================================================================


SECTOR_SIGNALS: dict[str, tuple[str, ...]] = {
    "agriculture": (
        "agricultur",
        "farm",
        "farming",
        "crop",
        "horticulture",
        "soil",
        "rural_population_pct",
    ),

    "education": (
        "education",
        "school",
        "literacy",
        "literate",
        "student",
        "rural_population_pct",
    ),

    "health": (
        "health",
        "hospital",
        "clinic",
        "medical",
        "rural_population_pct",
    ),

    "infrastructure": (
        "infrastructure",
        "road",
        "transport",
        "connectivity",
        "rural_population_pct",
    ),

    "livelihood": (
        "employment",
        "livelihood",
        "income",
        "agricultur",
        "rural_population_pct",
        "st_population_2011",
    ),

    "water": (
        "water",
        "irrigation",
        "sanitation",
        "rural_population_pct",
    ),

    "forest": (
        "forest",
        "biodiversity",
        "tribal",
        "st_population_2011",
    ),

    "tourism": (
        "tourism",
        "terrain",
        "climate",
        "forest",
        "biodiversity",
    ),

    "digital": (
        "digital",
        "internet",
        "mobile",
        "technology",
    ),

    "governance": (
        "government",
        "governance",
        "digital",
        "administration",
    ),
}


def _assess_context_fit(
    dna: InterventionDNA,
    profile: CityProfile,
) -> DimensionResult:

    sector = dna.normalized_sector

    signals = SECTOR_SIGNALS.get(
        sector,
    )

    target_text = _target_context_text(
        profile
    )

    if not signals:
        return DimensionResult(
            dimension="context_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                f"No deterministic context rules exist for "
                f"sector '{dna.sector}'."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    if not target_text:
        return DimensionResult(
            dimension="context_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "No usable Engine 3 contextual evidence is "
                "available for this target district."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    matched = [
        signal
        for signal in signals
        if signal in target_text
    ]

    ratio = len(matched) / len(signals)

    evidence = [
        "Engine 3 district profile context"
    ]

    if (
        profile.primary_occupations
        or profile.natural_resources
    ):
        evidence.append(
            "Engine 3 occupations/resources"
        )

    if ratio >= 0.50:
        status = DimensionStatus.HIGH

        reason = (
            f"Available target-district context shows "
            f"strong alignment with the {dna.sector} sector "
            f"({len(matched)}/{len(signals)} contextual signals matched). "
            f"This is a derived context assessment, not proof of "
            f"intervention success."
        )

    elif ratio > 0:
        status = DimensionStatus.MEDIUM

        reason = (
            f"Available target-district context shows partial "
            f"alignment with the {dna.sector} sector "
            f"({len(matched)}/{len(signals)} contextual signals matched)."
        )

    else:
        status = DimensionStatus.LOW

        reason = (
            f"Available target-district context does not show "
            f"a clear alignment with the {dna.sector} sector."
        )

    return DimensionResult(
        dimension="context_fit",
        status=status,
        reason=reason,
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=evidence,
    )


# ============================================================================
# RESOURCE FIT
# ============================================================================
#
# Important:
# We do NOT treat the existence of the word "agriculture" as proof
# that a particular physical resource exists.
#
# Instead we assess "resource context compatibility".
#


RESOURCE_CONTEXT_SIGNALS: dict[str, tuple[str, ...]] = {
    "agricultural_inputs": (
        "agricultur",
        "farming",
        "crop",
        "horticulture",
    ),

    "soil_testing": (
        "soil",
        "agricultur",
        "crop",
        "farming",
    ),

    "irrigation": (
        "irrigation",
        "water",
        "agricultur",
        "farming",
    ),

    "community_mobilization": (
        "rural",
        "community",
        "village",
        "gram",
        "st_population_2011",
    ),

    "education_infrastructure": (
        "school",
        "education",
        "literacy",
    ),

    "extension_workforce": (
        "agricultur",
        "rural",
        "employment",
        "government",
    ),

    "digital_technology": (
        "digital",
        "mobile",
        "internet",
        "urban_population_pct",
        "rural_population_pct",
    ),

    "digital_connectivity": (
        "digital",
        "internet",
        "mobile",
        "urban_population_pct",
        "rural_population_pct",
    ),

    "energy_infrastructure": (
        "electricity",
        "power",
        "energy",
        "solar",
    ),

    "logistics_infrastructure": (
        "transport",
        "road",
        "logistics",
        "rural",
        "urban",
    ),

    "health_infrastructure": (
        "health",
        "hospital",
        "clinic",
    ),
}


def _assess_resource_fit(
    dna: InterventionDNA,
    profile: CityProfile,
) -> DimensionResult:

    required = list(
        dict.fromkeys(
            dna.resource_categories
        )
    )

    if not required:
        return DimensionResult(
            dimension="resource_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "No normalized resource requirements were "
                "documented for this intervention."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    target_text = _target_context_text(
        profile
    )

    if not target_text:
        return DimensionResult(
            dimension="resource_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Target district contains insufficient contextual "
                "data to assess resource compatibility."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    known_results: dict[
        str,
        bool | None
    ] = {}

    for category in required:

        signals = RESOURCE_CONTEXT_SIGNALS.get(
            category
        )

        if not signals:
            known_results[category] = None
            continue

        known_results[category] = _has_any(
            target_text,
            signals,
        )

    assessable = {
        key: value
        for key, value in known_results.items()
        if value is not None
    }

    if not assessable:
        return DimensionResult(
            dimension="resource_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Required resource categories could not be mapped "
                "to available target-district evidence."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    matched = [
        key
        for key, value in assessable.items()
        if value
    ]

    unmatched = [
        key
        for key, value in assessable.items()
        if not value
    ]

    unknown_count = (
        len(required)
        - len(assessable)
    )

    ratio = (
        len(matched) / len(assessable)
        if assessable
        else 0.0
    )

    evidence = [
        "Engine 3 district profile context"
    ]

    if ratio >= 0.75 and unknown_count == 0:

        return DimensionResult(
            dimension="resource_fit",
            status=DimensionStatus.HIGH,
            reason=(
                f"Strong resource-context compatibility for "
                f"{', '.join(matched)}."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=evidence,
        )

    if ratio > 0.0:

        return DimensionResult(
            dimension="resource_fit",
            status=DimensionStatus.MEDIUM,
            reason=(
                f"Partial resource-context compatibility. "
                f"Compatible: {', '.join(matched) or 'none'}. "
                f"Not established: {', '.join(unmatched) or 'none'}. "
                f"Unknown categories: {unknown_count}."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=evidence,
        )

    if unknown_count > 0:

        return DimensionResult(
            dimension="resource_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Available evidence does not establish the "
                "required resource context for this intervention."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=evidence,
        )

    return DimensionResult(
        dimension="resource_fit",
        status=DimensionStatus.LOW,
        reason=(
            f"Available context does not support the required "
            f"resource categories: {', '.join(unmatched)}."
        ),
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=evidence,
    )


# ============================================================================
# INFRASTRUCTURE FIT
# ============================================================================


def _assess_infrastructure_fit(
    dna: InterventionDNA,
    profile: CityProfile,
) -> DimensionResult:

    infrastructure_index = (
        profile.infrastructure_index
    )

    if infrastructure_index is None:

        return DimensionResult(
            dimension="infrastructure_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Target district infrastructure index is "
                "unavailable. Infrastructure fit cannot be "
                "quantified from Engine 3."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    required = (
        dna.infrastructure_categories
    )

    if not required:

        return DimensionResult(
            dimension="infrastructure_fit",
            status=DimensionStatus.HIGH,
            reason=(
                "No specialized infrastructure requirement "
                "was documented for this intervention."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[
                "Benchmark Intervention DNA"
            ],
        )

    # The index itself is only a broad infrastructure signal.
    # It is not interpreted as infrastructure availability for
    # a specific asset.
    if infrastructure_index >= 70:
        status = DimensionStatus.HIGH

    elif infrastructure_index >= 40:
        status = DimensionStatus.MEDIUM

    else:
        status = DimensionStatus.LOW

    return DimensionResult(
        dimension="infrastructure_fit",
        status=status,
        reason=(
            f"Target district infrastructure index is "
            f"{infrastructure_index:.1f}/100. "
            f"This provides a broad infrastructure readiness signal "
            f"for required categories: {', '.join(required)}. "
            f"It does not prove that every required asset exists."
        ),
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=[
            "Engine 3 infrastructure_index"
        ],
    )


# ============================================================================
# TECHNOLOGY FIT
# ============================================================================


def _assess_technology_fit(
    dna: InterventionDNA,
    profile: CityProfile,
) -> DimensionResult:

    technologies = (
        dna.technology_categories
    )

    # No explicit technology requirement documented.
    if not technologies:

        return DimensionResult(
            dimension="technology_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "No explicit technology requirement was documented "
                "for this intervention, so technology compatibility "
                "cannot be positively established."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    rural_pct = profile.development_indicators.get(
        "rural_population_pct"
    )

    urban_pct = profile.development_indicators.get(
        "urban_population_pct"
    )

    if (
        rural_pct is None
        and urban_pct is None
    ):

        return DimensionResult(
            dimension="technology_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Technology is required, but target rural/urban "
                "context is unavailable."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    if rural_pct is None:

        return DimensionResult(
            dimension="technology_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Technology fit cannot be evaluated reliably "
                "because target rural population data is unavailable."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    if rural_pct > 80:

        status = DimensionStatus.MEDIUM

        reason = (
            f"Target district is predominantly rural "
            f"({rural_pct:.2f}% rural, Census 2011 baseline). "
            f"Digital deployment may require mobile-first, "
            f"offline-capable, or assisted access."
        )

    elif rural_pct > 60:

        status = DimensionStatus.MEDIUM

        reason = (
            f"Target district has a majority rural population "
            f"({rural_pct:.2f}% rural, Census 2011 baseline). "
            f"Digital implementation may require additional "
            f"access support."
        )

    else:

        status = DimensionStatus.MEDIUM

        reason = (
            f"Target district has {rural_pct:.2f}% rural population "
            f"(Census 2011 baseline). Specific technology infrastructure "
            f"is not directly measured in Engine 3, so technology fit "
            f"is assessed at context-level MEDIUM."
        )

    return DimensionResult(
        dimension="technology_fit",
        status=status,
        reason=reason,
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=[
            "Engine 3 rural_population_pct "
            "(Census 2011 baseline)"
        ],
    )


# ============================================================================
# WORKFORCE FIT
# ============================================================================


def _assess_workforce_fit(
    dna: InterventionDNA,
    profile: CityProfile,
) -> DimensionResult:

    requirements = dna.raw_workforce

    if not requirements:

        return DimensionResult(
            dimension="workforce_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "No workforce requirement was documented, "
                "so workforce fit cannot be positively established."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    literacy = profile.literacy_rate

    if literacy is None:

        return DimensionResult(
            dimension="workforce_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Workforce requirements are documented but "
                "target literacy data is unavailable."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    workforce_text = _normalised_text(
        requirements
    )

    professional = _has_any(
        workforce_text,
        (
            "professional",
            "specialist",
            "expert",
            "engineer",
            "technical",
            "technician",
        ),
    )

    community = _has_any(
        workforce_text,
        (
            "volunteer",
            "community",
            "mobilization",
            "worker",
        ),
    )

    if professional:

        if literacy >= 70:

            status = DimensionStatus.MEDIUM

            reason = (
                f"Target literacy is {literacy:.2f}% "
                f"(Census 2011 baseline), providing some workforce "
                f"capacity signal, but specialized workforce "
                f"availability is not directly measured."
            )

        else:

            status = DimensionStatus.LOW

            reason = (
                f"Target literacy is {literacy:.2f}% "
                f"(Census 2011 baseline), while the intervention "
                f"requires specialized workforce. Local availability "
                f"is not established by current data."
            )

    elif community:

        status = DimensionStatus.MEDIUM

        reason = (
            "The intervention relies partly on community or "
            "worker participation. Engine 3 does not directly "
            "measure the required workforce pool, so only a "
            "context-level assessment is possible."
        )

    else:

        status = DimensionStatus.UNKNOWN

        reason = (
            "Specific workforce requirements are present, but "
            "available Engine 3 data cannot establish whether "
            "the required workforce is available."
        )

    return DimensionResult(
        dimension="workforce_fit",
        status=status,
        reason=reason,
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=[
            "Engine 3 literacy_rate "
            "(Census 2011 baseline)"
        ],
    )


# ============================================================================
# SCALE FIT
# ============================================================================


def _assess_scale_fit(
    dna: InterventionDNA,
    profile: CityProfile,
) -> DimensionResult:

    population = profile.population

    if population is None:

        return DimensionResult(
            dimension="scale_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Target district population is unavailable, "
                "so scale compatibility cannot be assessed."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    scale = dna.scale_class

    if scale == "unknown":

        return DimensionResult(
            dimension="scale_fit",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Intervention implementation scale is not sufficiently "
                "documented to compare with target district scale."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[
                "Benchmark Intervention DNA"
            ],
        )

    if scale == "district":

        return DimensionResult(
            dimension="scale_fit",
            status=DimensionStatus.HIGH,
            reason=(
                f"Intervention is documented at district scale, "
                f"which is structurally compatible with the target "
                f"district (population baseline: {population:,})."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[
                "Benchmark intervention geographic scope",
                "Engine 3 population "
                "(Census 2011 baseline)",
            ],
        )

    if scale == "block":

        return DimensionResult(
            dimension="scale_fit",
            status=DimensionStatus.MEDIUM,
            reason=(
                f"Intervention is documented at block-level scale. "
                f"It can potentially be replicated within the target "
                f"district, but block-level capacity is not directly "
                f"measured in Engine 3. Target population baseline: "
                f"{population:,}."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[
                "Benchmark intervention geographic scope",
                "Engine 3 population "
                "(Census 2011 baseline)",
            ],
        )

    if scale == "village":

        return DimensionResult(
            dimension="scale_fit",
            status=DimensionStatus.MEDIUM,
            reason=(
                "Intervention is documented at village level. "
                "Target district population is known, but village-level "
                "implementation capacity is not directly measured."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[
                "Benchmark intervention geographic scope",
                "Engine 3 population "
                "(Census 2011 baseline)",
            ],
        )

    if scale in {
        "small",
        "medium",
        "large",
    }:

        return DimensionResult(
            dimension="scale_fit",
            status=DimensionStatus.MEDIUM,
            reason=(
                f"Intervention scale is classified as '{scale}', "
                f"but target-side beneficiary capacity is not directly "
                f"available for a quantitative comparison."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[
                "Benchmark intervention scale",
                "Engine 3 population "
                "(Census 2011 baseline)",
            ],
        )

    return DimensionResult(
        dimension="scale_fit",
        status=DimensionStatus.UNKNOWN,
        reason=(
            f"Unsupported intervention scale classification: {scale}."
        ),
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=[],
    )


# ============================================================================
# COST FEASIBILITY
# ============================================================================


def _assess_cost_feasibility(
    dna: InterventionDNA,
) -> DimensionResult:

    if dna.cost is None:

        return DimensionResult(
            dimension="cost_feasibility",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "No documented intervention cost is available. "
                "Affordability cannot be determined."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    if dna.cost <= 0:

        return DimensionResult(
            dimension="cost_feasibility",
            status=DimensionStatus.UNKNOWN,
            reason=(
                "Recorded intervention cost is not a valid positive "
                "cost value."
            ),
            claim_status=ClaimStatus.DERIVED.value,
            evidence_basis=[],
        )

    cost_string = (
        f"{dna.cost:,.2f} "
        f"{dna.cost_unit or 'units'}"
        + (
            f" ({dna.cost_year})"
            if dna.cost_year
            else ""
        )
    )

    return DimensionResult(
        dimension="cost_feasibility",
        status=DimensionStatus.UNKNOWN,
        reason=(
            f"Documented benchmark cost: {cost_string}. "
            f"Target-side fiscal capacity is not available, so "
            f"affordability remains UNKNOWN."
        ),
        claim_status=ClaimStatus.DERIVED.value,
        evidence_basis=[
            f"Benchmark intervention record: "
            f"{dna.intervention_id}"
        ],
    )


# ============================================================================
# DATA CONFIDENCE
# ============================================================================


def _compute_data_confidence(
    dimensions: list[DimensionResult],
) -> float:

    if not dimensions:
        return 0.0

    assessable = sum(
        1
        for item in dimensions
        if item.status != DimensionStatus.UNKNOWN
    )

    return (
        assessable / len(dimensions)
    )


def _compute_overall_status(
    confidence: float,
) -> FeasibilityOverall:

    if confidence >= 0.75:
        return FeasibilityOverall.FULLY_ASSESSABLE

    if confidence >= 0.35:
        return FeasibilityOverall.PARTIALLY_ASSESSABLE

    return FeasibilityOverall.INSUFFICIENT_DATA


# ============================================================================
# SUMMARY
# ============================================================================


def _build_summary(
    intervention_name: str,
    target_name: str,
    dimensions: list[DimensionResult],
    overall: FeasibilityOverall,
    confidence: float,
) -> str:

    unknown = sum(
        1
        for item in dimensions
        if item.status == DimensionStatus.UNKNOWN
    )

    low = sum(
        1
        for item in dimensions
        if item.status == DimensionStatus.LOW
    )

    high = sum(
        1
        for item in dimensions
        if item.status == DimensionStatus.HIGH
    )

    if overall == FeasibilityOverall.INSUFFICIENT_DATA:

        return (
            f"Insufficient evidence to assess '{intervention_name}' "
            f"for {target_name}. "
            f"{unknown} of {len(dimensions)} feasibility dimensions "
            f"remain unknown."
        )

    if low >= 2:

        return (
            f"'{intervention_name}' has material feasibility "
            f"constraints for {target_name}. "
            f"{low} dimensions are LOW and "
            f"{unknown} remain UNKNOWN."
        )

    if overall == FeasibilityOverall.PARTIALLY_ASSESSABLE:

        return (
            f"'{intervention_name}' is partially assessable for "
            f"{target_name}. "
            f"{unknown} of {len(dimensions)} dimensions remain UNKNOWN. "
            f"Data confidence: {confidence * 100:.0f}%."
        )

    return (
        f"'{intervention_name}' is broadly assessable for "
        f"{target_name}. "
        f"{high} dimensions are HIGH and "
        f"{unknown} remain UNKNOWN. "
        f"Data confidence: {confidence * 100:.0f}%."
    )


# ============================================================================
# MAIN
# ============================================================================


def assess_feasibility(
    dna: InterventionDNA,
    target_profile: CityProfile,
) -> FeasibilityAssessment:
    """
    Assess benchmark intervention feasibility against one target district.
    """

    if not isinstance(
        dna,
        InterventionDNA,
    ):
        raise TypeError(
            "dna must be an InterventionDNA instance."
        )

    if not isinstance(
        target_profile,
        CityProfile,
    ):
        raise TypeError(
            "target_profile must be a CityProfile instance."
        )

    dimensions = [
        _assess_context_fit(
            dna,
            target_profile,
        ),

        _assess_resource_fit(
            dna,
            target_profile,
        ),

        _assess_infrastructure_fit(
            dna,
            target_profile,
        ),

        _assess_technology_fit(
            dna,
            target_profile,
        ),

        _assess_workforce_fit(
            dna,
            target_profile,
        ),

        _assess_scale_fit(
            dna,
            target_profile,
        ),

        _assess_cost_feasibility(
            dna,
        ),
    ]

    confidence = round(
        _compute_data_confidence(
            dimensions
        ),
        3,
    )

    overall = _compute_overall_status(
        confidence
    )

    summary = _build_summary(
        intervention_name=dna.intervention_name,
        target_name=target_profile.city.name,
        dimensions=dimensions,
        overall=overall,
        confidence=confidence,
    )

    return FeasibilityAssessment(
        intervention_id=dna.intervention_id,
        intervention_name=dna.intervention_name,
        target_district_id=(
            target_profile.city.city_id
        ),
        target_district_name=(
            target_profile.city.name
        ),
        dimensions=dimensions,
        overall_status=overall,
        data_confidence=confidence,
        summary=summary,
    )


# ============================================================================
# DIRECT TEST
# ============================================================================


if __name__ == "__main__":

    from app.ai.benchmark_intervention_store import (
        BenchmarkInterventionStore,
    )
    from app.ai.intervention_dna import (
        build_intervention_dna,
    )
    from app.ai.district_profile_repository import (
        DistrictProfileRepository,
    )

    repository = (
        DistrictProfileRepository()
    )

    interventions = (
        BenchmarkInterventionStore()
        .load()
    )

    target = repository.get_profile(
        "21-0363"
    )

    print("=" * 80)
    print(
        "CIVICINTEL — ENGINE 4D FEASIBILITY TEST"
    )
    print("=" * 80)

    print(
        f"\nTarget: {target.city.name}, "
        f"{target.city.state}"
    )

    for intervention in interventions:

        dna = build_intervention_dna(
            intervention
        )

        result = assess_feasibility(
            dna,
            target,
        )

        print(
            f"\n{intervention.intervention_name}"
        )

        print(
            f"Overall: "
            f"{result.overall_status.value}"
        )

        print(
            f"Confidence: "
            f"{result.data_confidence:.3f}"
        )

        for dimension in result.dimensions:

            print(
                f"  {dimension.dimension:22} "
                f"{dimension.status.value:8} "
                f"| {dimension.reason}"
            )

    print(
        "\nSTATUS: FEASIBILITY ENGINE TEST COMPLETE"
    )
    print("=" * 80)