"""
CivicIntel AI Service - Main FastAPI Server Instance
"""

from typing import Any
from fastapi import FastAPI, HTTPException, Query

from app.ai.city_matching_engine import match_city
from app.ai.city_profile_engine import build_city_text_representation, extract_structured_features
from app.ai.embedding_engine import embedding_health_check
from app.config import settings
from app.data.seed_cities import ALL_CITY_PROFILES, BENCHMARK_CITY_IDS, get_city_profile

app = FastAPI(
    title="CivicIntel AI Engine",
    version=settings.app_version,
    description="Flagship AI decision-intelligence backend service for constituency and city development planning.",
)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Basic service health check endpoint."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }


@app.get("/ai/health", tags=["AI Engine"])
def ai_health_check() -> dict[str, Any]:
    """Diagnostic health check for underlying ML models (Embedding Engine)."""
    return embedding_health_check()


@app.get("/ai/city/{city_id}", tags=["City Intelligence"])
def get_city_profile_api(city_id: str) -> dict[str, Any]:
    """
    Retrieve the full city profile, narrative text representation,
    and normalized structured feature vector for a given city_id.
    """
    try:
        profile = get_city_profile(city_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"City '{city_id}' not found. Available: {list(ALL_CITY_PROFILES.keys())}",
        )
    return {
        "city_id": city_id,
        "name": profile.city.name,
        "state": profile.city.state,
        "population": profile.population,
        "literacy_rate": profile.literacy_rate,
        "terrain": profile.terrain,
        "climate": profile.climate,
        "primary_occupations": profile.primary_occupations,
        "natural_resources": profile.natural_resources,
        "infrastructure_index": profile.infrastructure_index,
        "health_index": profile.health_index,
        "education_index": profile.education_index,
        "narrative": build_city_text_representation(profile),
        "structured_features": extract_structured_features(profile),
        "source_metadata": profile.source_metadata,
    }


@app.get("/ai/city/{city_id}/match", tags=["City Intelligence"])
def match_city_api(
    city_id: str,
    top_k: int = Query(default=3, ge=1, le=10, description="Number of benchmark matches to return"),
    alpha: float = Query(default=0.50, ge=0.0, le=1.0, description="Semantic similarity weight (0.0–1.0)"),
) -> dict[str, Any]:
    """
    Engine 4 — Hybrid City Matching.
    Identify the most similar developed benchmark cities for a target developing city.

    Uses a hybrid scoring formula:
        combined_score = α × semantic_similarity + (1 − α) × structured_similarity
    """
    try:
        target_profile = get_city_profile(city_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"City '{city_id}' not found. Available: {list(ALL_CITY_PROFILES.keys())}",
        )

    benchmark_profiles = [get_city_profile(cid) for cid in BENCHMARK_CITY_IDS]
    results = match_city(target_profile, benchmark_profiles, top_k=top_k, alpha=alpha)

    return {
        "target_city": city_id,
        "alpha_semantic_weight": alpha,
        "benchmark_candidates": [c.model_dump() for c in results],
    }
