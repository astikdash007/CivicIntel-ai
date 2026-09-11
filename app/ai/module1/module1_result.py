"""
CivicIntel — Module 1 Result Schema

Data contracts for the Module 1 Ideal City Matching Engine output.

All fields are explicitly typed and documented.
This schema is the handoff contract between Module 1 and Module 2.

Provenance rules
----------------
OBSERVED   — value read directly from a named published source
DERIVED    — value computed from observed values using a documented formula
MISSING    — value not available; confidence is reduced accordingly
INFERRED   — value estimated by AI reasoning; must not be presented as fact

Missing fields must never be zeroed. They reduce confidence/coverage only.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# EVIDENCE CLAIM
# ---------------------------------------------------------------------------


class EvidenceClaim(BaseModel):
    """One atomic evidence statement with full provenance."""

    claim: str = Field(
        description="The factual statement being supported."
    )
    source: str = Field(
        description="Named source (e.g. 'Census of India 2011', 'NITI Aayog ADP')."
    )
    year: str | None = Field(
        default=None,
        description="Reference year of the data.",
    )
    unit: str | None = Field(
        default=None,
        description="Unit of measure (e.g. 'percentage', 'persons/sq km').",
    )
    status: Literal["OBSERVED", "DERIVED", "INFERRED"] = Field(
        description=(
            "OBSERVED = directly read from source. "
            "DERIVED = computed from observed values. "
            "INFERRED = AI reasoning estimate."
        )
    )


# ---------------------------------------------------------------------------
# DIMENSION SCORE
# ---------------------------------------------------------------------------


class DimensionScore(BaseModel):
    """Score for one of the 8 civic comparison dimensions."""

    name: str = Field(
        description="Dimension identifier (e.g. 'terrain', 'economic_character')."
    )
    label: str = Field(
        description="Human-readable dimension label."
    )
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Similarity score in [0, 1] between target and benchmark.",
    )
    weight: float = Field(
        ge=0.0,
        description="Weight used in composite scoring (implementation decision).",
    )
    status: Literal["OBSERVED", "DERIVED", "MISSING"] = Field(
        description=(
            "OBSERVED = both profiles had data for this dimension. "
            "DERIVED = score estimated from related fields. "
            "MISSING = neither or one profile lacked data; confidence reduced."
        )
    )
    target_value: str | None = Field(
        default=None,
        description="Human-readable representation of target's dimension value.",
    )
    benchmark_value: str | None = Field(
        default=None,
        description="Human-readable representation of benchmark's dimension value.",
    )
    match_detail: str = Field(
        description="Specific explanation of why this dimension scored as it did.",
    )
    evidence: list[EvidenceClaim] = Field(
        default_factory=list,
        description="Evidence claims supporting this dimension score.",
    )


# ---------------------------------------------------------------------------
# DEVELOPMENT STAGE INFO
# ---------------------------------------------------------------------------


class DevelopmentStageInfo(BaseModel):
    """Development stage classification for one district."""

    district_id: str
    district_name: str
    state: str

    stage: Literal[
        "ASPIRATIONAL",
        "DEVELOPING",
        "TRANSITIONAL",
        "DEVELOPED",
        "UNKNOWN",
    ] = Field(
        description=(
            "ASPIRATIONAL: heavily underdeveloped (NITI Aayog ADP markers). "
            "DEVELOPING: below national average. "
            "TRANSITIONAL: near average, improving. "
            "DEVELOPED: above average, established sectors. "
            "UNKNOWN: insufficient data to classify."
        )
    )

    composite_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description=(
            "Composite development score [0–100]. "
            "Higher = more developed. "
            "None when data is insufficient."
        ),
    )

    literacy_rate: float | None = Field(
        default=None,
        description="Literacy rate used in classification (% observed or derived).",
    )

    rural_pct: float | None = Field(
        default=None,
        description="Rural population % used in classification.",
    )

    index_based: bool = Field(
        default=False,
        description=(
            "True when infrastructure/health/education indices were available "
            "(seed-city level data). False when stage derived from census proxies."
        ),
    )

    status: Literal["OBSERVED", "DERIVED", "MISSING"] = Field(
        description="Data provenance for stage classification."
    )

    evidence: list[EvidenceClaim] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# RANKED BENCHMARK CANDIDATE
# ---------------------------------------------------------------------------


class RankedBenchmarkCandidate(BaseModel):
    """One evaluated benchmark candidate with full explanation."""

    rank: int = Field(ge=0, description="Rank among candidates (1 = best; 0 = placeholder before ranking).")

    benchmark_name: str = Field(description="Official district name of benchmark.")
    benchmark_state: str = Field(description="State or Union Territory of benchmark.")
    benchmark_district_id: str = Field(
        description="CivicIntel_District_ID of benchmark (e.g. '29-0549')."
    )

    # -----------------------------------------------------------------------
    # COMPOSITE SCORES
    # -----------------------------------------------------------------------

    overall_suitability_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Weighted composite suitability score [0–1].",
    )
    semantic_similarity: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Cosine similarity of profile embeddings, normalised to [0,1]. "
            "0.5 when embeddings unavailable (missing sentence_transformers)."
        ),
    )
    structured_similarity: float = Field(
        ge=0.0,
        le=1.0,
        description="Numeric-feature similarity from existing Engine 4 logic.",
    )
    development_stage_compatibility: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How well the development gap satisfies the requirement "
            "that benchmark > target in development trajectory."
        ),
    )
    development_gap_score: float = Field(
        ge=0.0,
        le=100.0,
        description=(
            "Absolute development gap (benchmark composite − target composite). "
            "Positive = benchmark more developed. Negative = benchmark less developed (penalised)."
        ),
    )

    # -----------------------------------------------------------------------
    # DIMENSION SCORES
    # -----------------------------------------------------------------------

    dimension_scores: list[DimensionScore] = Field(
        description="Per-dimension scores for all 8 civic dimensions."
    )

    # -----------------------------------------------------------------------
    # COVERAGE AND CONFIDENCE
    # -----------------------------------------------------------------------

    data_coverage: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of 8 dimensions that have OBSERVED or DERIVED status "
            "(not MISSING) for both target and benchmark."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Confidence in this match. Reduced by missing dimensions, "
            "semantic-only fallback, or insufficient development gap data."
        ),
    )
    evidence_quality: Literal["high", "medium", "low"] = Field(
        description="Qualitative rating of data coverage."
    )

    # -----------------------------------------------------------------------
    # EXPLANATION
    # -----------------------------------------------------------------------

    similarities: list[str] = Field(
        description="WHY: list of specific matched characteristics (per-dimension rationale)."
    )
    differences: list[str] = Field(
        description="HOW DIFFERENT: development and structural gaps identified."
    )
    transferable_characteristics: list[str] = Field(
        description="Which benchmark characteristics can realistically transfer to target."
    )
    non_transferable_characteristics: list[str] = Field(
        description="Which benchmark characteristics cannot transfer without major investment."
    )
    transferability_assessment: str = Field(
        description="Qualitative transferability rating with explanation."
    )

    evidence: list[EvidenceClaim] = Field(
        description="Evidence claims supporting this match result."
    )


# ---------------------------------------------------------------------------
# MODULE 1 RESULT
# ---------------------------------------------------------------------------


class Module1Result(BaseModel):
    """
    Complete Module 1 output.

    Fully self-contained input for Module 2 — Historical Step Analysis.

    Implementation notes
    --------------------
    - run_id is deterministic: SHA-256 of (target_district_id + algorithm_version + weights_json)
    - ranked_candidates is sorted descending by overall_suitability_score
    - selected_benchmark is ranked_candidates[0]
    - All None fields represent genuinely missing data (not zero)
    """

    # -----------------------------------------------------------------------
    # TARGET
    # -----------------------------------------------------------------------

    target_city: str = Field(description="Official target district name.")
    target_state: str = Field(description="Target state or Union Territory.")
    target_district_id: str = Field(description="CivicIntel_District_ID of target.")
    target_development_stage: DevelopmentStageInfo = Field(
        description="Development stage classification of target district."
    )

    # Census / development data fields for target — for M2 reference
    target_population: int | None = Field(default=None)
    target_literacy_rate: float | None = Field(default=None)
    target_rural_pct: float | None = Field(default=None)
    target_st_pct: float | None = Field(default=None)

    # Qualitative civic dimensions of target (OBSERVED/DERIVED/MISSING per field)
    target_terrain: str | None = Field(default=None)
    target_climate: str | None = Field(default=None)
    target_primary_occupations: list[str] = Field(default_factory=list)
    target_natural_resources: list[str] = Field(default_factory=list)
    target_cultural_profile: str | None = Field(default=None)

    # -----------------------------------------------------------------------
    # CANDIDATES
    # -----------------------------------------------------------------------

    ranked_candidates: list[RankedBenchmarkCandidate] = Field(
        description="All evaluated candidates, sorted best-first."
    )

    selected_benchmark: RankedBenchmarkCandidate = Field(
        description="Best benchmark (ranked_candidates[0])."
    )

    # -----------------------------------------------------------------------
    # ALGORITHM METADATA
    # -----------------------------------------------------------------------

    algorithm_version: str = Field(
        default="module1-v1.0",
        description="Algorithm version for reproducibility.",
    )
    weights_used: dict[str, float] = Field(
        description="Exact dimension weights used in this run (implementation decisions)."
    )
    run_timestamp: str = Field(
        description="ISO-8601 UTC timestamp of this run."
    )
    run_id: str = Field(
        description=(
            "Deterministic SHA-256 run identifier. "
            "Same inputs + version always produce same run_id."
        )
    )

    # -----------------------------------------------------------------------
    # LIMITATIONS
    # -----------------------------------------------------------------------

    limitations: list[str] = Field(
        description=(
            "Documented limitations of this result, e.g. missing terrain data, "
            "semantic similarity unavailable, sparse benchmark pool."
        )
    )
