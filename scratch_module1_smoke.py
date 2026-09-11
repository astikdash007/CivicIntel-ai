"""Smoke test for Module 1 end-to-end."""
from app.ai.module1 import run_module1

result = run_module1(
    "Koraput", "Odisha",
    override_population=1_379_647,
    override_literacy_rate=49.2,
    override_rural_pct=83.6,
    override_terrain="hilly",
    override_climate="tropical_wet",
    override_primary_occupations=[
        "agriculture", "forestry",
        "non_timber_forest_products", "coffee_cultivation",
    ],
    override_natural_resources=[
        "dense forests",
        "minerals (bauxite, chromite, manganese)",
        "agro-biodiversity (GIAHS site)",
        "coffee (specialty Arabica)",
    ],
    override_cultural_profile=(
        "Predominantly tribal (~50.6% ST). Kondh, Gadaba, Bonda tribes."
    ),
    override_infrastructure_index=28.0,
    override_health_index=31.0,
    override_education_index=30.0,
    override_st_pct=50.6,
    top_k=5,
)

print("=== MODULE 1 SMOKE TEST ===")
print(f"Target: {result.target_city}, {result.target_state}")
print(
    f"Target stage: {result.target_development_stage.stage} "
    f"({result.target_development_stage.composite_score:.1f}/100)"
)
print(f"Candidates returned: {len(result.ranked_candidates)}")
print()

for c in result.ranked_candidates:
    dim_summary = " ".join(
        f"{d.name[:5]}={d.score:.2f}({d.status[0]})"
        for d in c.dimension_scores
    )
    print(
        f"  #{c.rank}: {c.benchmark_name}, {c.benchmark_state} | "
        f"score={c.overall_suitability_score:.4f} | "
        f"gap={c.development_gap_score:+.1f} | "
        f"conf={c.confidence:.2f}"
    )
    print(f"         {dim_summary}")

print()
print(
    f"Selected: {result.selected_benchmark.benchmark_name}, "
    f"{result.selected_benchmark.benchmark_state}"
)
print(f"WHY #1: {result.selected_benchmark.similarities[0] if result.selected_benchmark.similarities else 'none'}")
print(f"RUN ID: {result.run_id[:16]}...")
print(f"Limitations: {len(result.limitations)}")
for lim in result.limitations:
    print(f"  - {lim[:80]}")

print()
print("DONE.")
