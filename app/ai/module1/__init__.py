"""
CivicIntel — Module 1: Ideal City Matching Engine

Public API for Module 1.

Usage
-----
from app.ai.module1 import run_module1

result = run_module1("Koraput", "Odisha")
print(result.selected_benchmark.benchmark_name)
print(result.selected_benchmark.overall_suitability_score)

Full seed-data usage (when rich qualitative data is available):
--------------------------------------------------------------
result = run_module1(
    "Koraput", "Odisha",
    override_population=1_379_647,
    override_literacy_rate=49.2,
    override_rural_pct=83.6,
    override_terrain="hilly",
    override_climate="tropical_wet",
    override_primary_occupations=["agriculture", "forestry", "non_timber_forest_products", "coffee_cultivation"],
    override_natural_resources=["dense forests", "minerals (bauxite, chromite, manganese)", "agro-biodiversity (GIAHS site)", "coffee (specialty Arabica)"],
    override_cultural_profile="Predominantly tribal (~50.6% ST). Kondh, Gadaba, Bonda tribes.",
    override_infrastructure_index=28.0,
    override_health_index=31.0,
    override_education_index=30.0,
    override_st_pct=50.6,
)
"""

from app.ai.module1.matching_engine import run_module1
from app.ai.module1.module1_result import (
    DevelopmentStageInfo,
    DimensionScore,
    EvidenceClaim,
    Module1Result,
    RankedBenchmarkCandidate,
)

__all__ = [
    "run_module1",
    "Module1Result",
    "RankedBenchmarkCandidate",
    "DimensionScore",
    "EvidenceClaim",
    "DevelopmentStageInfo",
]
