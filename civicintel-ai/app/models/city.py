"""
CivicIntel Data Models - City Intelligence & Benchmarking Schemas
"""

from typing import Any
from pydantic import BaseModel, Field


class City(BaseModel):
    """Basic administrative city/constituency identifier."""

    city_id: str = Field(description="Unique city identifier slug.")
    name: str = Field(description="Official name of the city or district.")
    state: str = Field(description="State or Union Territory.")
    country: str = Field(default="India", description="Country name.")


class CityProfile(BaseModel):
    """Detailed demographic, economic, and infrastructure profile of a city."""

    city: City
    population: int | None = Field(default=None, ge=0, description="Total city population.")
    literacy_rate: float | None = Field(default=None, ge=0.0, le=100.0, description="Literacy percentage.")
    terrain: str | None = Field(default=None, description="Geographical terrain (e.g. hilly, coastal).")
    climate: str | None = Field(default=None, description="Climatic zone.")
    primary_occupations: list[str] = Field(default_factory=list, description="Dominant employment sectors.")
    economy_profile: str | None = Field(default=None, description="Economic overview.")
    infrastructure_index: float | None = Field(default=None, ge=0.0, le=100.0, description="Infrastructure score (0-100).")
    health_index: float | None = Field(default=None, ge=0.0, le=100.0, description="Healthcare score (0-100).")
    education_index: float | None = Field(default=None, ge=0.0, le=100.0, description="Education score (0-100).")
    natural_resources: list[str] = Field(default_factory=list, description="Available natural resources.")
    cultural_profile: str | None = Field(default=None, description="Cultural assets and heritage.")
    development_indicators: dict[str, float | None] = Field(default_factory=dict, description="Key metric dictionary.")
    source_metadata: dict[str, str] = Field(default_factory=dict, description="Data provenance metadata.")


class BenchmarkCandidate(BaseModel):
    """Evaluated benchmark comparison candidate between target city and historical benchmark city."""

    target_city_id: str
    benchmark_city_id: str
    semantic_similarity: float = Field(ge=0.0, le=1.0, description="Vector embedding similarity.")
    structured_similarity: float = Field(ge=0.0, le=1.0, description="Feature distance score.")
    combined_score: float = Field(ge=0.0, le=1.0, description="Weighted composite suitability score.")
    similarities: list[str] = Field(default_factory=list, description="Shared structural characteristics.")
    differences: list[str] = Field(default_factory=list, description="Key developmental differences.")
    transferability: str | None = Field(default=None, description="Qualitative policy transferability score.")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Model confidence score.")