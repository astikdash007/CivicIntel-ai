"""
CivicIntel AI Service - Main FastAPI Server

Responsibilities
----------------
- Expose service health endpoints.
- Preserve legacy city endpoints.
- Expose India-scale district endpoints.
- Serve the CivicIntel frontend.
- Connect the frontend to the real Engine 3 + Engine 4.
- Never fabricate missing district data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.city_matching_engine import match_city
from app.ai.city_profile_engine import (
    build_city_text_representation,
    extract_structured_features,
    structured_feature_availability,
)
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.embedding_engine import embedding_health_check
from app.ai.feasibility_engine import assess_feasibility
from app.ai.intervention_dna import build_intervention_dna
from app.ai.transfer_classifier import classify_transfer
from app.config import settings
from app.models.intervention import BenchmarkIntervention

# Legacy seed-city support
from app.data.seed_cities import (
    ALL_CITY_PROFILES,
    BENCHMARK_CITY_IDS,
    get_city_profile,
)
from app.ai.policy_suggestion_engine import generate_policy_suggestions
from app.ai.portfolio_optimizer import optimize_portfolio
from app.ai.civic_pipeline import run_civic_intelligence
from app.ai.thematic_hotspot_engine import load_ichangemycity_complaints

# ============================================================================
# PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FRONTEND_DIR = PROJECT_ROOT / "frontend"


# ============================================================================
# APPLICATION
# ============================================================================

app = FastAPI(
    title="CivicIntel AI Engine",
    version=settings.app_version,
    description=(
        "Flagship AI decision-intelligence backend service for "
        "India-wide district intelligence and development planning."
    ),
)


# ============================================================================
# FRONTEND
# ============================================================================
#
# Browser:
#     http://127.0.0.1:8000/
#
# Static assets:
#     /frontend/css/style.css
#     /frontend/js/app.js
#
# ============================================================================

if FRONTEND_DIR.exists():
    app.mount(
        "/frontend",
        StaticFiles(
            directory=str(FRONTEND_DIR),
            html=True,
        ),
        name="frontend",
    )


@app.get(
    "/",
    include_in_schema=False,
)
def root():
    """
    Serve the CivicIntel frontend.
    """

    index_file = FRONTEND_DIR / "index.html"

    if not index_file.exists():
        return {
            "service": "CivicIntel AI Engine",
            "status": "healthy",
            "message": (
                "Frontend not found. "
                "Create frontend/index.html."
            ),
        }

    from fastapi.responses import FileResponse

    return FileResponse(
        index_file
    )


# ============================================================================
# INDIA-SCALE DISTRICT REPOSITORY
# ============================================================================
#
# Loaded once when the application process starts.
#
# ============================================================================

district_repository = DistrictProfileRepository()


# ============================================================================
# ENGINE 4B â€” INTERVENTION STORE
# ============================================================================
#
# Loaded once at startup. Small dataset â€” in-memory is appropriate.
# Any read from this store returns the cached list.
#
# ============================================================================

_intervention_store = BenchmarkInterventionStore()

try:
    _INTERVENTIONS: list[BenchmarkIntervention] = (
        _intervention_store.load()
    )
except Exception:
    _INTERVENTIONS = []


def _interventions_for_district(
    district_id: str,
) -> list[BenchmarkIntervention]:
    """
    Return all documented interventions for a specific benchmark district.

    Uses the in-memory cached list.
    """

    return [
        iv
        for iv in _INTERVENTIONS
        if iv.district_id == district_id
    ]


def _serialize_intervention(
    iv: BenchmarkIntervention,
) -> dict[str, Any]:
    """
    Convert a BenchmarkIntervention to a frontend-friendly dict.

    Preserves all provenance and claim status fields.
    """

    return {
        "intervention_id": iv.intervention_id,
        "intervention_name": iv.intervention_name,
        "sector": iv.sector,
        "problem_addressed": iv.problem_addressed,
        "objective": iv.objective,
        "description": iv.description,
        "implementation_start": iv.implementation_start,
        "implementation_end": iv.implementation_end,
        "target_population": iv.target_population,
        "geographic_scope": iv.geographic_scope,
        "beneficiary_count": iv.beneficiary_count,
        # Financial â€” only present if documented
        "cost": iv.cost,
        "cost_unit": iv.cost_unit,
        "cost_year": iv.cost_year,
        "funding_source": iv.funding_source,
        # Requirements
        "resources_required": iv.resources_required,
        "infrastructure_required": iv.infrastructure_required,
        "technology_used": iv.technology_used,
        "workforce_requirements": iv.workforce_requirements,
        # Outcomes
        "outcomes": [
            {
                "description": o.description,
                "outcome_value": o.outcome_value,
                "outcome_unit": o.outcome_unit,
                "outcome_year": o.outcome_year,
                "measurement_status": o.measurement_status,
                "source_id": o.source_id,
            }
            for o in iv.outcomes
        ],
        # Evidence
        "sources": [
            {
                "source_id": s.source_id,
                "title": s.title,
                "organization": s.organization,
                "source_type": s.source_type,
                "publication_year": s.publication_year,
                "url": s.url,
                "reference": s.reference,
                "evidence_quality": s.evidence_quality,
                "verified": s.verified,
            }
            for s in iv.sources
        ],
        "evidence_status": iv.evidence_status,
        "extraction_method": iv.extraction_method,
        "extraction_confidence": iv.extraction_confidence,
        "evidence_excerpt": iv.evidence_excerpt,
        "evidence_notes": iv.evidence_notes,
    }


# ============================================================================
# HELPERS
# ============================================================================


def _district_profile_payload(
    profile,
) -> dict[str, Any]:
    """
    Convert a CityProfile into frontend-friendly JSON.

    Missing information remains None.
    No values are fabricated.
    """

    availability = (
        structured_feature_availability(
            profile
        )
    )

    structured_features = (
        extract_structured_features(
            profile
        )
    )

    data_available = sum(
        1
        for value in availability.values()
        if value
    )

    total_features = len(
        availability
    )

    return {
        # --------------------------------------------------------------
        # Identity
        # --------------------------------------------------------------

        "district_id": profile.city.city_id,
        "name": profile.city.name,
        "state": profile.city.state,
        "country": profile.city.country,

        # --------------------------------------------------------------
        # Main profile
        # --------------------------------------------------------------

        "population": profile.population,
        "literacy_rate": profile.literacy_rate,
        "terrain": profile.terrain,
        "climate": profile.climate,
        "primary_occupations": (
            profile.primary_occupations
        ),
        "economy_profile": (
            profile.economy_profile
        ),
        "natural_resources": (
            profile.natural_resources
        ),
        "cultural_profile": (
            profile.cultural_profile
        ),

        # --------------------------------------------------------------
        # Explicit indices
        # --------------------------------------------------------------

        "infrastructure_index": (
            profile.infrastructure_index
        ),
        "health_index": (
            profile.health_index
        ),
        "education_index": (
            profile.education_index
        ),

        # --------------------------------------------------------------
        # Structured intelligence
        # --------------------------------------------------------------

        "development_indicators": (
            profile.development_indicators
        ),

        "structured_features": (
            structured_features
        ),

        "structured_feature_availability": (
            availability
        ),

        "data_availability": {
            "available_features": (
                data_available
            ),
            "total_features": (
                total_features
            ),
            "coverage_fraction": (
                data_available / total_features
                if total_features > 0
                else 0.0
            ),
        },

        # --------------------------------------------------------------
        # Narrative
        # --------------------------------------------------------------

        "narrative": (
            build_city_text_representation(
                profile
            )
        ),

        # --------------------------------------------------------------
        # Provenance
        # --------------------------------------------------------------

        "source_metadata": (
            profile.source_metadata
        ),
    }


def _find_district(
    district_id: str,
):
    """
    Retrieve a district profile or raise a clean 404.
    """

    try:
        return district_repository.get_profile(
            district_id
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail=(
                f"District '{district_id}' not found."
            ),
        )


# ============================================================================
# SYSTEM HEALTH
# ============================================================================


@app.get(
    "/health",
    tags=["System"],
)
def health_check() -> dict[str, str]:
    """
    Basic service health check.
    """

    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }


@app.get(
    "/ai/health",
    tags=["AI Engine"],
)
def ai_health_check() -> dict[str, Any]:
    """
    Diagnostic health check for underlying ML models.
    """

    return embedding_health_check()


# ============================================================================
# INDIA-SCALE DISTRICT API
# ============================================================================


@app.get(
    "/api/districts",
    tags=["India-Scale District Intelligence"],
)
def list_districts(
    search: str | None = Query(
        default=None,
        description=(
            "Optional district or state search string."
        ),
    ),
) -> dict[str, Any]:
    """
    Return current CivicIntel districts for frontend search.

    Uses the complete India-wide district repository.
    """

    districts: list[
        dict[str, str]
    ] = []

    search_text = (
        search.strip().lower()
        if search
        else None
    )

    for district_id in (
        district_repository.district_ids()
    ):

        row = (
            district_repository.get_row(
                district_id
            )
        )

        name = str(
            row["District"]
        ).strip()

        state = str(
            row["State"]
        ).strip()

        if search_text:

            searchable = (
                f"{name} "
                f"{state} "
                f"{district_id}"
            ).lower()

            if search_text not in searchable:
                continue

        districts.append(
            {
                "district_id": (
                    district_id
                ),
                "name": name,
                "state": state,
            }
        )

    return {
        "count": len(districts),
        "total_repository_districts": (
            district_repository.count
        ),
        "districts": districts,
    }


@app.get(
    "/api/district/{district_id}",
    tags=["India-Scale District Intelligence"],
)
def get_district_api(
    district_id: str,
) -> dict[str, Any]:
    """
    Engine 3 API.

    Retrieve one India-scale district intelligence profile.
    """

    profile = _find_district(
        district_id
    )

    return {
        "engine": "Engine 3",
        "engine_name": (
            "District Intelligence Profile"
        ),
        "profile": (
            _district_profile_payload(
                profile
            )
        ),
    }


@app.get(
    "/api/district/{district_id}/match",
    tags=["India-Scale District Intelligence"],
)
def match_district_api(
    district_id: str,
    top_k: int = Query(
        default=5,
        ge=1,
        le=10,
        description=(
            "Number of comparable districts to return."
        ),
    ),
    alpha: float = Query(
        default=0.50,
        ge=0.0,
        le=1.0,
        description=(
            "Semantic similarity weight."
        ),
    ),
) -> dict[str, Any]:
    """
    Engine 4 API.

    Compare the target district against the complete
    current India-wide district repository.

    The existing Engine 4 matching logic is used unchanged.
    """

    target_profile = _find_district(
        district_id
    )

    benchmark_profiles = (
        district_repository.all_profiles()
    )

    results = match_city(
        target_profile,
        benchmark_profiles,
        top_k=top_k,
        alpha=alpha,
    )

    candidates: list[
        dict[str, Any]
    ] = []

    for rank, candidate in enumerate(
        results,
        start=1,
    ):

        benchmark_profile = _find_district(
            candidate.benchmark_city_id
        )

        candidates.append(
            {
                # ------------------------------------------------------
                # Human-readable identity
                # ------------------------------------------------------

                "rank": rank,

                "district_id": (
                    benchmark_profile.city.city_id
                ),

                "district_name": (
                    benchmark_profile.city.name
                ),

                "state": (
                    benchmark_profile.city.state
                ),

                # ------------------------------------------------------
                # Matching results
                # ------------------------------------------------------

                "match_score": (
                    candidate.combined_score
                ),

                "semantic_similarity": (
                    candidate.semantic_similarity
                ),

                "structured_similarity": (
                    candidate.structured_similarity
                ),

                "confidence": (
                    candidate.confidence
                ),

                "data_coverage": (
                    candidate.data_coverage
                ),

                "evidence_quality": (
                    candidate.evidence_quality
                ),

                # ------------------------------------------------------
                # Explanations
                # ------------------------------------------------------

                "similarities": (
                    candidate.similarities
                ),

                "differences": (
                    candidate.differences
                ),

                "transferability": (
                    candidate.transferability
                ),
            }
        )

    return {
        "engine": "Engine 4",
        "engine_name": (
            "AI District Matching"
        ),

        "target": {
            "district_id": (
                target_profile.city.city_id
            ),
            "district_name": (
                target_profile.city.name
            ),
            "state": (
                target_profile.city.state
            ),
        },

        "matching_configuration": {
            "top_k": top_k,
            "semantic_weight": alpha,
            "structured_weight": (
                1.0 - alpha
            ),
        },

        "candidate_count": (
            len(candidates)
        ),

        "benchmark_universe": (
            district_repository.count
        ),

        "benchmark_candidates": (
            candidates
        ),
    }


# ============================================================================
# ENGINE 4B â€” INTERVENTIONS API
# ============================================================================


@app.get(
    "/api/district/{district_id}/interventions",
    tags=["India-Scale District Intelligence"],
)
def get_district_interventions_api(
    district_id: str,
) -> dict[str, Any]:
    """
    Engine 4B API â€” documented interventions.

    Return all benchmark interventions documented for districts
    that are current Engine 4 matches for the target district.

    Only returns interventions with actual evidence.
    Does NOT invent interventions for districts without records.
    """

    target_profile = _find_district(district_id)

    benchmark_profiles = district_repository.all_profiles()

    results = match_city(
        target_profile,
        benchmark_profiles,
        top_k=5,
    )

    candidates_with_interventions: list[dict[str, Any]] = []

    for rank, candidate in enumerate(results, start=1):

        benchmark_profile = _find_district(
            candidate.benchmark_city_id
        )

        ivs = _interventions_for_district(
            candidate.benchmark_city_id
        )

        candidates_with_interventions.append(
            {
                "rank": rank,
                "district_id": benchmark_profile.city.city_id,
                "district_name": benchmark_profile.city.name,
                "state": benchmark_profile.city.state,
                "match_score": candidate.combined_score,
                "confidence": candidate.confidence,
                "intervention_count": len(ivs),
                "evidence_available": len(ivs) > 0,
                "interventions": [
                    _serialize_intervention(iv)
                    for iv in ivs
                ],
            }
        )

    return {
        "engine": "Engine 4B",
        "engine_name": "Development Evidence",
        "target": {
            "district_id": target_profile.city.city_id,
            "district_name": target_profile.city.name,
            "state": target_profile.city.state,
        },
        "total_interventions_available": sum(
            c["intervention_count"]
            for c in candidates_with_interventions
        ),
        "benchmark_candidates": candidates_with_interventions,
    }


# ============================================================================
# ENGINE 4B â€” BENCHMARK ANALYSIS API
# ============================================================================


@app.get(
    "/api/district/{district_id}/benchmark-analysis",
    tags=["India-Scale District Intelligence"],
)
def benchmark_analysis_api(
    district_id: str,
    top_k: int = Query(
        default=5,
        ge=1,
        le=10,
        description="Number of comparable districts to analyze.",
    ),
) -> dict[str, Any]:
    """
    Engine 4B API â€” full benchmark analysis.

    For each top comparable district:
    - Returns match identity + score
    - Returns documented interventions with evidence
    - Computes feasibility against target district profile
    - Produces transfer decision with reasons
    - Identifies modernization opportunities where applicable

    Only returns analysis for interventions with documented evidence.
    Districts without evidence are shown as evidence_available: false.
    """

    target_profile = _find_district(district_id)

    benchmark_profiles = district_repository.all_profiles()

    results = match_city(
        target_profile,
        benchmark_profiles,
        top_k=top_k,
    )

    analyzed_candidates: list[dict[str, Any]] = []

    for rank, candidate in enumerate(results, start=1):

        benchmark_profile = _find_district(
            candidate.benchmark_city_id
        )

        ivs = _interventions_for_district(
            candidate.benchmark_city_id
        )

        analyzed_interventions: list[dict[str, Any]] = []

        for iv in ivs:

            try:
                dna = build_intervention_dna(iv)
                feasibility = assess_feasibility(
                    dna, target_profile
                )
                decision = classify_transfer(dna, feasibility)

            except Exception as exc:
                # Never fail the API because one intervention errors.
                analyzed_interventions.append(
                    {
                        **_serialize_intervention(iv),
                        "feasibility": None,
                        "transfer_decision": {
                            "classification": "INSUFFICIENT_EVIDENCE",
                            "classification_label": (
                                "Insufficient evidence for transfer decision"
                            ),
                            "reasons": [
                                f"Feasibility assessment error: {str(exc)}"
                            ],
                            "confidence": 0.0,
                            "evidence_used": [],
                            "claim_status": "derived",
                            "modernization": [],
                        },
                    }
                )
                continue

            analyzed_interventions.append(
                {
                    **_serialize_intervention(iv),
                    "feasibility": feasibility.to_dict(),
                    "transfer_decision": decision.to_dict(),
                }
            )

        analyzed_candidates.append(
            {
                "rank": rank,
                "district_id": benchmark_profile.city.city_id,
                "district_name": benchmark_profile.city.name,
                "state": benchmark_profile.city.state,
                "match_score": candidate.combined_score,
                "semantic_similarity": candidate.semantic_similarity,
                "structured_similarity": (
                    candidate.structured_similarity
                ),
                "confidence": candidate.confidence,
                "data_coverage": candidate.data_coverage,
                "evidence_quality": candidate.evidence_quality,
                "intervention_count": len(ivs),
                "evidence_available": len(ivs) > 0,
                "interventions": analyzed_interventions,
            }
        )

    total_interventions = sum(
        c["intervention_count"] for c in analyzed_candidates
    )

    return {
        "engine": "Engine 4B",
        "engine_name": "Benchmark Analysis",
        "target": {
            "district_id": target_profile.city.city_id,
            "district_name": target_profile.city.name,
            "state": target_profile.city.state,
        },
        "matching_configuration": {
            "top_k": top_k,
        },
        "total_interventions_available": total_interventions,
        "benchmark_universe": district_repository.count,
        "benchmark_candidates": analyzed_candidates,
    }


# ============================================================================
# LEGACY CITY API
# ============================================================================
#
# Preserved for backward compatibility.
#
# ============================================================================


@app.get(
    "/ai/city/{city_id}",
    tags=["City Intelligence - Legacy"],
)
def get_city_profile_api(
    city_id: str,
) -> dict[str, Any]:
    """
    Legacy city profile endpoint.
    """

    try:

        profile = get_city_profile(
            city_id
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail=(
                f"City '{city_id}' not found. "
                f"Available: "
                f"{list(ALL_CITY_PROFILES.keys())}"
            ),
        )

    return {
        "city_id": city_id,
        "name": profile.city.name,
        "state": profile.city.state,
        "population": profile.population,
        "literacy_rate": profile.literacy_rate,
        "terrain": profile.terrain,
        "climate": profile.climate,
        "primary_occupations": (
            profile.primary_occupations
        ),
        "natural_resources": (
            profile.natural_resources
        ),
        "infrastructure_index": (
            profile.infrastructure_index
        ),
        "health_index": (
            profile.health_index
        ),
        "education_index": (
            profile.education_index
        ),
        "narrative": (
            build_city_text_representation(
                profile
            )
        ),
        "structured_features": (
            extract_structured_features(
                profile
            )
        ),
        "source_metadata": (
            profile.source_metadata
        ),
    }


@app.get(
    "/ai/city/{city_id}/match",
    tags=["City Intelligence - Legacy"],
)
def match_city_api(
    city_id: str,
    top_k: int = Query(
        default=3,
        ge=1,
        le=10,
        description=(
            "Number of benchmark matches."
        ),
    ),
    alpha: float = Query(
        default=0.50,
        ge=0.0,
        le=1.0,
        description=(
            "Semantic similarity weight."
        ),
    ),
) -> dict[str, Any]:
    """
    Legacy Engine 4 city matching endpoint.
    """

    try:

        target_profile = get_city_profile(
            city_id
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail=(
                f"City '{city_id}' not found. "
                f"Available: "
                f"{list(ALL_CITY_PROFILES.keys())}"
            ),
        )

    benchmark_profiles = [
        get_city_profile(
            benchmark_id
        )
        for benchmark_id in BENCHMARK_CITY_IDS
    ]

    results = match_city(
        target_profile,
        benchmark_profiles,
        top_k=top_k,
        alpha=alpha,
    )

    return {
        "target_city": city_id,
        "alpha_semantic_weight": alpha,
        "benchmark_candidates": [
            candidate.model_dump()
            for candidate in results
        ],
    }


# ============================================================================
# DIRECT SERVER TEST
# ============================================================================


# ============================================================================
# ENGINE 5 — AI POLICY SUGGESTION + PORTFOLIO API
# ============================================================================

@app.get(
    "/api/district/{district_id}/policy-suggestions",
    tags=["Engine 5 - Policy Suggestions"],
)
def get_policy_suggestions(
    district_id: str,
    top_k_benchmarks: int = Query(
        default=5,
        ge=1,
        le=20,
        description="Number of benchmark districts to consider.",
    ),
    max_proposals: int = Query(
        default=10,
        ge=1,
        le=10,
        description="Maximum number of policy proposals to return.",
    ),
) -> dict[str, Any]:
    """
    Engine 5 — generate evidence-backed policy suggestions.

    The engine reuses:
        Engine 4A benchmark matching
        Engine 4B feasibility
        Engine 4B transfer classification

    No proposal is fabricated when supporting evidence is unavailable.
    """

    target_profile = _find_district(district_id)

    proposals = generate_policy_suggestions(
        target_profile.city.city_id,
        district_repository,
        _INTERVENTIONS,
        top_k_benchmarks=top_k_benchmarks,
        max_proposals=max_proposals,
    )

    return {
        "engine": "Engine 5",
        "engine_name": "AI Policy Suggestion Engine",
        "target_district_id": target_profile.city.city_id,
        "target_district_name": target_profile.city.name,
        "proposal_count": len(proposals),
        "ranking_basis": (
            "benchmark relevance + transfer confidence; "
            "not a validated impact forecast"
        ),
        "proposals": [
            p.model_dump()
            for p in proposals
        ],
    }


@app.get(
    "/api/district/{district_id}/portfolio",
    tags=["Engine 5 - Policy Suggestions"],
)
def get_district_portfolio(
    district_id: str,
    budget: float = Query(
        ...,
        gt=0,
        description="Budget in crore Rs.",
    ),
    top_k_benchmarks: int = Query(
        default=5,
        ge=1,
        le=20,
        description="Number of benchmark districts to consider.",
    ),
) -> dict[str, Any]:
    """
    Engine 5 — budget-constrained policy portfolio.

    Only proposals with documented costs can enter numerical
    optimization. Uncosted proposals remain visible as constraints.
    """

    target_profile = _find_district(district_id)

    proposals = generate_policy_suggestions(
        target_profile.city.city_id,
        district_repository,
        _INTERVENTIONS,
        top_k_benchmarks=top_k_benchmarks,
    )

    portfolio = optimize_portfolio(
        proposals,
        budget,
    )

    return {
        "engine": "Engine 5",
        "engine_name": "Portfolio Optimization",
        "target_district_id": target_profile.city.city_id,
        "target_district_name": target_profile.city.name,
        "portfolio": portfolio.model_dump(),
        "proposals_considered": [
            p.model_dump()
            for p in proposals
        ],
    }


# ============================================================================
# CIVICINTEL UNIFIED PIPELINE API
# ============================================================================

_REAL_COMPLAINTS_CACHE = None


def _get_real_complaints():
    global _REAL_COMPLAINTS_CACHE
    if _REAL_COMPLAINTS_CACHE is None:
        csv_path = (
            PROJECT_ROOT
            / "data"
            / "real_world"
            / "ichangemycity_complaints_2019_2022.csv"
        )
        if csv_path.exists():
            try:
                _REAL_COMPLAINTS_CACHE = load_ichangemycity_complaints(
                    str(csv_path), max_rows=500
                )
            except Exception:
                _REAL_COMPLAINTS_CACHE = []
        else:
            _REAL_COMPLAINTS_CACHE = []
    return _REAL_COMPLAINTS_CACHE


@app.get(
    "/api/pipeline/{district_id}",
    tags=["CivicIntel Unified Pipeline"],
)
def run_pipeline_api(
    district_id: str,
    budget: float = Query(
        default=500.0,
        gt=0,
        description="Budget in crore Rs.",
    ),
    include_complaints: bool = Query(
        default=True,
        description="Whether to include available real citizen complaint demand data.",
    ),
    max_interventions: int = Query(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of portfolio interventions.",
    ),
) -> dict[str, Any]:
    """
    Run the complete CivicIntel Unified Production Pipeline end-to-end.

    Executes real engines in sequence:
        Intake / Complaint Adapter
        → Thematic & Hotspot Engine
        → District Profile Data Fusion
        → Module 1 Ideal City Matching
        → Priority / Ranking Layer
        → Policy Proposal Engine
        → Portfolio Optimizer
    """
    complaints = _get_real_complaints() if include_complaints else None

    result = run_civic_intelligence(
        complaints=complaints,
        target_district_id=district_id,
        budget_limit=budget,
        max_interventions=max_interventions,
        repository=district_repository,
    )

    return result.model_dump()


if __name__ == "__main__":

    print("=" * 80)
    print("CIVICINTEL AI ENGINE")
    print("=" * 80)

    print(
        "India-scale districts:",
        district_repository.count,
    )

    print(
        "Frontend:",
        (
            "AVAILABLE"
            if (FRONTEND_DIR / "index.html").exists()
            else "NOT FOUND"
        ),
    )

    print(
        "Status: READY"
    )

    print("=" * 80)


