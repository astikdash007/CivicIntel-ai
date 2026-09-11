"""
CivicIntel — Intervention DNA (Engine 4B.4)

Purpose
-------
Convert an evidence-backed BenchmarkIntervention into a normalized
Intervention DNA representation.

Intervention DNA is an intermediate representation used by later
Engine 4 stages:

    Evidence
        ↓
    Intervention DNA
        ↓
    Feasibility
        ↓
    Transfer Decision
        ↓
    Modern Adaptation

Design principles
-----------------
- Source facts are preserved.
- Derived attributes are explicitly labelled as DERIVED.
- Missing source information remains UNKNOWN / absent.
- No averages or fabricated values are introduced.
- Technology modernity is descriptive, not itself a transfer decision.
- DNA does not decide whether an intervention is feasible.
"""


from __future__ import annotations


from dataclasses import dataclass, field

from app.ai.benchmark_source_registry import (
    ClaimStatus,
)
from app.models.intervention import (
    BenchmarkIntervention,
)


# ============================================================================
# CONSTANTS
# ============================================================================


DERIVED_STATUS = ClaimStatus.DERIVED.value


UNKNOWN = "unknown"


# ============================================================================
# SECTOR NORMALIZATION
# ============================================================================


SECTOR_ALIASES: dict[str, str] = {
    "agriculture": "agriculture",
    "farming": "agriculture",
    "agri": "agriculture",

    "education": "education",
    "school": "education",
    "schooling": "education",

    "health": "health",
    "healthcare": "health",

    "infrastructure": "infrastructure",
    "roads": "infrastructure",
    "transport": "infrastructure",

    "livelihood": "livelihood",
    "employment": "livelihood",
    "skills": "livelihood",

    "water": "water",
    "sanitation": "water",

    "forest": "forest",
    "forestry": "forest",

    "tourism": "tourism",
    "eco-tourism": "tourism",
    "ecotourism": "tourism",

    "digital": "digital",
    "technology": "digital",

    "governance": "governance",
}


def normalize_sector(
    sector: str | None,
) -> str:
    """
    Normalize an intervention sector to a canonical category.

    Missing or unrecognized sectors become 'unknown'.
    """

    if sector is None:
        return UNKNOWN

    normalized = (
        str(sector)
        .strip()
        .lower()
    )

    if not normalized:
        return UNKNOWN

    return SECTOR_ALIASES.get(
        normalized,
        normalized,
    )


# ============================================================================
# PROBLEM CATEGORIES
# ============================================================================


PROBLEM_CATEGORY_RULES: tuple[
    tuple[tuple[str, ...], str],
    ...
] = (
    (
        (
            "teacher",
            "school",
            "literacy",
            "education",
            "learning",
        ),
        "education_access_or_quality",
    ),
    (
        (
            "health",
            "hospital",
            "clinic",
            "medicine",
            "healthcare",
        ),
        "health_access_or_quality",
    ),
    (
        (
            "water",
            "drinking water",
            "sanitation",
            "toilet",
        ),
        "water_or_sanitation",
    ),
    (
        (
            "road",
            "connectivity",
            "transport",
            "bridge",
        ),
        "physical_connectivity",
    ),
    (
        (
            "crop",
            "farm",
            "farming",
            "agriculture",
            "fallow",
            "soil",
        ),
        "agricultural_productivity",
    ),
    (
        (
            "employment",
            "livelihood",
            "income",
            "skill",
            "jobs",
        ),
        "livelihood_or_employment",
    ),
    (
        (
            "digital",
            "internet",
            "online",
            "technology",
            "portal",
        ),
        "digital_access_or_services",
    ),
)


def classify_problem(
    intervention: BenchmarkIntervention,
) -> str:
    """
    Derive a broad problem category from documented intervention
    problem/objective text.

    This is a derived classification, NOT a source fact.
    """

    text_parts = [
        intervention.problem_addressed,
        intervention.objective,
        intervention.intervention_name,
    ]

    text = " ".join(
        str(part)
        for part in text_parts
        if part
    ).lower()

    if not text:
        return UNKNOWN

    for keywords, category in PROBLEM_CATEGORY_RULES:

        if any(
            keyword in text
            for keyword in keywords
        ):
            return category

    return UNKNOWN


# ============================================================================
# RESOURCE / INFRASTRUCTURE / TECHNOLOGY CATEGORIES
# ============================================================================


CATEGORY_RULES: tuple[
    tuple[tuple[str, ...], str],
    ...
] = (
    (
        (
            "seed",
            "crop",
            "agriculture",
            "fertilizer",
            "input",
        ),
        "agricultural_inputs",
    ),
    (
        (
            "volunteer",
            "community",
            "participation",
            "mobilization",
            "self help group",
            "shg",
        ),
        "community_mobilization",
    ),
    (
        (
            "school",
            "classroom",
            "teacher",
            "education",
        ),
        "education_infrastructure",
    ),
    (
        (
            "soil",
            "testing",
            "laboratory",
            "sample",
        ),
        "soil_testing",
    ),
    (
        (
            "irrigation",
            "water",
            "canal",
        ),
        "irrigation",
    ),
    (
        (
            "extension",
            "staff",
            "worker",
            "officer",
            "personnel",
        ),
        "extension_workforce",
    ),
    (
        (
            "road",
            "transport",
            "logistics",
            "warehouse",
            "storage",
            "cold chain",
        ),
        "logistics_infrastructure",
    ),
    (
        (
            "electricity",
            "power",
            "grid",
            "solar",
        ),
        "energy_infrastructure",
    ),
    (
        (
            "digital",
            "portal",
            "app",
            "survey",
            "ict",
            "online",
        ),
        "digital_technology",
    ),
    (
        (
            "internet",
            "mobile",
            "connectivity",
        ),
        "digital_connectivity",
    ),
    (
        (
            "hospital",
            "clinic",
            "health centre",
            "health center",
        ),
        "health_infrastructure",
    ),
)


def _categorize_items(
    items: list[str],
) -> list[str]:
    """
    Deterministically map free-text requirements to canonical
    categories.

    No category is invented when no keyword matches.
    """

    categories: set[str] = set()

    for raw_item in items:

        text = (
            str(raw_item)
            .strip()
            .lower()
        )

        if not text:
            continue

        for keywords, category in CATEGORY_RULES:

            if any(
                keyword in text
                for keyword in keywords
            ):
                categories.add(
                    category
                )

    return sorted(categories)


# ============================================================================
# TECHNOLOGY MODERNITY
# ============================================================================


LEGACY_TECHNOLOGY_SIGNALS: tuple[str, ...] = (
    "paper",
    "manual",
    "offline",
    "print",
    "notice board",
    "physical register",
    "landline",
)


DIGITAL_TECHNOLOGY_SIGNALS: tuple[str, ...] = (
    "portal",
    "digital",
    "app",
    "mobile",
    "online",
    "ict",
    "gis",
    "satellite",
    "remote",
    "e-",
)


def assess_technology_modernity(
    technology_used: list[str],
) -> str:
    """
    Derive a descriptive technology maturity label.

    This does NOT decide whether an intervention is obsolete.
    That decision belongs to the modernization stage.
    """

    if not technology_used:
        return UNKNOWN

    text = " ".join(
        technology_used
    ).lower()

    has_legacy = any(
        signal in text
        for signal in LEGACY_TECHNOLOGY_SIGNALS
    )

    has_digital = any(
        signal in text
        for signal in DIGITAL_TECHNOLOGY_SIGNALS
    )

    if has_legacy and has_digital:
        return "mixed"

    if has_legacy:
        return "legacy"

    if has_digital:
        return "digital"

    return UNKNOWN


# ============================================================================
# SCALE CLASSIFICATION
# ============================================================================


def derive_scale_class(
    intervention: BenchmarkIntervention,
) -> str:
    """
    Derive a coarse implementation scale.

    This intentionally does not invent a numeric threshold from
    missing beneficiary counts.
    """

    if intervention.geographic_scope:

        scope = (
            intervention.geographic_scope
            .strip()
            .lower()
        )

        if "district" in scope:
            return "district"

        if "block" in scope:
            return "block"

        if "village" in scope:
            return "village"

        if "state" in scope:
            return "state"

    if intervention.beneficiary_count is not None:

        if intervention.beneficiary_count >= 100000:
            return "large"

        if intervention.beneficiary_count >= 10000:
            return "medium"

        return "small"

    return UNKNOWN


# ============================================================================
# INTERVENTION DNA
# ============================================================================


@dataclass(frozen=True)
class InterventionDNA:
    """
    Normalized intervention characteristics.

    Source fields
    -------------
    Values copied from BenchmarkIntervention.

    Derived fields
    --------------
    Values calculated deterministically by CivicIntel.

    Every derived field has DERIVED claim status.
    """

    # ----------------------------------------------------------------------
    # Identity
    # ----------------------------------------------------------------------

    intervention_id: str

    intervention_name: str

    district_name: str

    state: str

    # ----------------------------------------------------------------------
    # Source facts
    # ----------------------------------------------------------------------

    sector: str

    problem_addressed: str | None

    objective: str | None

    description: str | None

    # ----------------------------------------------------------------------
    # Derived classifications
    # ----------------------------------------------------------------------

    normalized_sector: str

    problem_category: str

    resource_categories: list[str] = field(
        default_factory=list
    )

    infrastructure_categories: list[str] = field(
        default_factory=list
    )

    technology_categories: list[str] = field(
        default_factory=list
    )

    technology_modernity: str = UNKNOWN

    workforce_categories: list[str] = field(
        default_factory=list
    )

    scale_class: str = UNKNOWN

    # ----------------------------------------------------------------------
    # Source financial information
    # ----------------------------------------------------------------------

    cost: float | None = None

    cost_unit: str | None = None

    cost_year: int | None = None

    funding_source: str | None = None

    # ----------------------------------------------------------------------
    # Source implementation requirements
    # ----------------------------------------------------------------------

    raw_resources: list[str] = field(
        default_factory=list
    )

    raw_infrastructure: list[str] = field(
        default_factory=list
    )

    raw_technology: list[str] = field(
        default_factory=list
    )

    raw_workforce: list[str] = field(
        default_factory=list
    )

    # ----------------------------------------------------------------------
    # Evidence
    # ----------------------------------------------------------------------

    evidence_quality: str = UNKNOWN

    source_claim_status: str = (
        ClaimStatus.DOCUMENTED.value
    )

    # ----------------------------------------------------------------------
    # Explicit status metadata
    # ----------------------------------------------------------------------
    #
    # These make downstream auditability much easier.
    #

    normalized_sector_claim_status: str = (
        DERIVED_STATUS
    )

    problem_category_claim_status: str = (
        DERIVED_STATUS
    )

    resource_categories_claim_status: str = (
        DERIVED_STATUS
    )

    infrastructure_categories_claim_status: str = (
        DERIVED_STATUS
    )

    technology_categories_claim_status: str = (
        DERIVED_STATUS
    )

    technology_modernity_claim_status: str = (
        DERIVED_STATUS
    )

    workforce_categories_claim_status: str = (
        DERIVED_STATUS
    )

    scale_class_claim_status: str = (
        DERIVED_STATUS
    )


# ============================================================================
# BUILD DNA
# ============================================================================


def build_intervention_dna(
    intervention: BenchmarkIntervention,
) -> InterventionDNA:
    """
    Build deterministic Intervention DNA.

    No external model call is made.
    """

    if not isinstance(
        intervention,
        BenchmarkIntervention,
    ):
        raise TypeError(
            "intervention must be BenchmarkIntervention"
        )

    normalized_sector = (
        normalize_sector(
            intervention.sector
        )
    )

    problem_category = (
        classify_problem(
            intervention
        )
    )

    raw_resources = [
        str(item).strip()
        for item
        in intervention.resources_required
        if str(item).strip()
    ]

    raw_infrastructure = [
        str(item).strip()
        for item
        in intervention.infrastructure_required
        if str(item).strip()
    ]

    raw_technology = [
        str(item).strip()
        for item
        in intervention.technology_used
        if str(item).strip()
    ]

    raw_workforce = [
        str(item).strip()
        for item
        in intervention.workforce_requirements
        if str(item).strip()
    ]

    resource_categories = (
        _categorize_items(
            raw_resources
        )
    )

    infrastructure_categories = (
        _categorize_items(
            raw_infrastructure
        )
    )

    technology_categories = (
        _categorize_items(
            raw_technology
        )
    )

    workforce_categories = (
        _categorize_items(
            raw_workforce
        )
    )

    technology_modernity = (
        assess_technology_modernity(
            raw_technology
        )
    )

    scale_class = (
        derive_scale_class(
            intervention
        )
    )

    # ---------------------------------------------------------------
    # Determine best available evidence quality.
    # ---------------------------------------------------------------

    quality_priority = {
        "high": 0,
        "medium_high": 1,
        "medium": 2,
        "low": 3,
        "unknown": 4,
    }

    best_quality = UNKNOWN

    for source in intervention.sources:

        quality = str(
            source.evidence_quality
        ).strip().lower()

        if (
            quality_priority.get(
                quality,
                99,
            )
            <
            quality_priority.get(
                best_quality,
                99,
            )
        ):
            best_quality = quality

    return InterventionDNA(
        intervention_id=(
            intervention.intervention_id
        ),

        intervention_name=(
            intervention.intervention_name
        ),

        district_name=(
            intervention.district_name
        ),

        state=(
            intervention.state
        ),

        sector=(
            intervention.sector
        ),

        problem_addressed=(
            intervention.problem_addressed
        ),

        objective=(
            intervention.objective
        ),

        description=(
            intervention.description
        ),

        normalized_sector=(
            normalized_sector
        ),

        problem_category=(
            problem_category
        ),

        resource_categories=(
            resource_categories
        ),

        infrastructure_categories=(
            infrastructure_categories
        ),

        technology_categories=(
            technology_categories
        ),

        technology_modernity=(
            technology_modernity
        ),

        workforce_categories=(
            workforce_categories
        ),

        scale_class=(
            scale_class
        ),

        cost=(
            intervention.cost
        ),

        cost_unit=(
            intervention.cost_unit
        ),

        cost_year=(
            intervention.cost_year
        ),

        funding_source=(
            intervention.funding_source
        ),

        raw_resources=(
            raw_resources
        ),

        raw_infrastructure=(
            raw_infrastructure
        ),

        raw_technology=(
            raw_technology
        ),

        raw_workforce=(
            raw_workforce
        ),

        evidence_quality=(
            best_quality
        ),

        source_claim_status=(
            intervention.evidence_status
        ),
    )


# ============================================================================
# SIMPLE SERIALIZATION
# ============================================================================


def intervention_dna_to_dict(
    dna: InterventionDNA,
) -> dict:
    """
    Convert InterventionDNA into a JSON-safe dictionary.
    """

    return {
        "intervention_id":
            dna.intervention_id,

        "intervention_name":
            dna.intervention_name,

        "district_name":
            dna.district_name,

        "state":
            dna.state,

        "sector":
            dna.sector,

        "problem_addressed":
            dna.problem_addressed,

        "objective":
            dna.objective,

        "description":
            dna.description,

        "normalized_sector": {
            "value":
                dna.normalized_sector,
            "claim_status":
                dna.normalized_sector_claim_status,
        },

        "problem_category": {
            "value":
                dna.problem_category,
            "claim_status":
                dna.problem_category_claim_status,
        },

        "resource_categories": {
            "value":
                dna.resource_categories,
            "claim_status":
                dna.resource_categories_claim_status,
        },

        "infrastructure_categories": {
            "value":
                dna.infrastructure_categories,
            "claim_status":
                dna.infrastructure_categories_claim_status,
        },

        "technology_categories": {
            "value":
                dna.technology_categories,
            "claim_status":
                dna.technology_categories_claim_status,
        },

        "technology_modernity": {
            "value":
                dna.technology_modernity,
            "claim_status":
                dna.technology_modernity_claim_status,
        },

        "workforce_categories": {
            "value":
                dna.workforce_categories,
            "claim_status":
                dna.workforce_categories_claim_status,
        },

        "scale_class": {
            "value":
                dna.scale_class,
            "claim_status":
                dna.scale_class_claim_status,
        },

        "cost": dna.cost,

        "cost_unit":
            dna.cost_unit,

        "cost_year":
            dna.cost_year,

        "funding_source":
            dna.funding_source,

        "raw_resources":
            dna.raw_resources,

        "raw_infrastructure":
            dna.raw_infrastructure,

        "raw_technology":
            dna.raw_technology,

        "raw_workforce":
            dna.raw_workforce,

        "evidence_quality":
            dna.evidence_quality,

        "source_claim_status":
            dna.source_claim_status,
    }


# ============================================================================
# DIRECT TEST
# ============================================================================


if __name__ == "__main__":

    from app.ai.benchmark_intervention_store import (
        BenchmarkInterventionStore,
    )

    store = BenchmarkInterventionStore()

    interventions = store.load()

    print("=" * 80)
    print(
        "CIVICINTEL — ENGINE 4B.4 INTERVENTION DNA"
    )
    print("=" * 80)

    for intervention in interventions:

        dna = build_intervention_dna(
            intervention
        )

        print(
            "\nIntervention:",
            dna.intervention_name,
        )

        print(
            "Sector:",
            dna.normalized_sector,
        )

        print(
            "Problem category:",
            dna.problem_category,
        )

        print(
            "Resource categories:",
            dna.resource_categories,
        )

        print(
            "Infrastructure categories:",
            dna.infrastructure_categories,
        )

        print(
            "Technology categories:",
            dna.technology_categories,
        )

        print(
            "Technology modernity:",
            dna.technology_modernity,
        )

        print(
            "Workforce categories:",
            dna.workforce_categories,
        )

        print(
            "Scale:",
            dna.scale_class,
        )

        print(
            "Evidence quality:",
            dna.evidence_quality,
        )

    print("\nSTATUS: INTERVENTION DNA TEST COMPLETE")
    print("=" * 80)