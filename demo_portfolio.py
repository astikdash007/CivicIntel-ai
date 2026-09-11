"""
CivicIntel Portfolio Optimization Engine — Competition Demo
Koraput, Odisha

Demonstrates:
1. Candidate interventions (from benchmark_intervention_store)
2. Budget constraint
3. All active constraints
4. Naive top-N vs Optimized portfolio comparison
5. Total cost, impact, budget remaining, diversity, risk
6. Why the optimizer selected this combination

Run:
    .venv/Scripts/python.exe demo_portfolio.py
"""

from __future__ import annotations

import json

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.feasibility_engine import assess_feasibility
from app.ai.intervention_dna import build_intervention_dna
from app.ai.portfolio_optimizer import optimize_portfolio
from app.ai.transfer_classifier import TransferClassification, classify_transfer
from app.ai.city_matching_engine import match_city
from app.models.decision import Evidence, PolicyProposal
from app.models.portfolio import ObjectiveWeights, PortfolioConstraints


# ---------------------------------------------------------------------------
# STEP 1: Build candidate PolicyProposals for Koraput using existing pipeline
# ---------------------------------------------------------------------------

TARGET_ID = "21-0363"   # Koraput, Odisha (CivicIntel_District_ID)
TARGET_DISPLAY = "Koraput"
TARGET_STATE = "Odisha"

print("=" * 70)
print("CivicIntel Portfolio Optimization Engine — Demo")
print(f"Target: {TARGET_DISPLAY}, {TARGET_STATE}")
print("=" * 70)
print()

# Load existing interventions and profiles
store = BenchmarkInterventionStore()
interventions = store.load()
repo = DistrictProfileRepository()

# Get target profile
try:
    target_profile = repo.get_profile(TARGET_ID)
except KeyError:
    print(f"ERROR: Target profile {TARGET_ID} not found in repository.")
    exit(1)

print(f"Target profile loaded: {target_profile.city.name}, {target_profile.city.state}")
print(f"Population: {target_profile.population or 'N/A'}")
print(f"Literacy rate: {target_profile.literacy_rate or 'N/A'}")
print()

# Match benchmarks
all_profiles = repo.all_profiles()
matches = match_city(target_profile, all_profiles, top_k=5)
print(f"Top benchmark matches: {[m.benchmark_city_id for m in matches]}")
print()

# Build policy proposals from existing Engine 4B pipeline
proposals: list[PolicyProposal] = []

for match in matches:
    # Get benchmark interventions for this district
    district_interventions = [
        iv for iv in interventions
        if iv.district_id == match.benchmark_city_id
    ]

    if not district_interventions:
        continue

    try:
        benchmark_profile = repo.get_profile(match.benchmark_city_id)
    except KeyError:
        continue

    for iv in district_interventions:
        try:
            dna = build_intervention_dna(iv)
            feasibility = assess_feasibility(dna, target_profile)
            decision = classify_transfer(dna, feasibility)
        except Exception as e:
            continue

        if decision.classification == TransferClassification.INSUFFICIENT_EVIDENCE:
            continue

        proposal_id = f"{TARGET_ID}::{iv.intervention_id}"
        rationale = (
            f"{benchmark_profile.city.name} ({benchmark_profile.city.state}) "
            f"matched with {match.combined_score:.0%} similarity. "
            f"Transfer classification: {decision.classification.value} "
            f"with {decision.confidence:.0%} confidence."
        )

        evidence_list = [
            Evidence(
                source=src.organization,
                claim=src.title,
                reference=src.url or src.reference,
            )
            for src in iv.sources
        ]

        proposals.append(
            PolicyProposal(
                proposal_id=proposal_id,
                title=iv.intervention_name,
                problem=(iv.problem_addressed or "Not documented."),
                intervention=(iv.description or iv.intervention_name),
                rationale=rationale,
                expected_outcomes=[
                    f"{o.description}: {o.outcome_value}{' ' + o.outcome_unit if o.outcome_unit else ''} ({o.measurement_status})"
                    for o in iv.outcomes
                ] or ["No measured outcomes documented."],
                risks=list(decision.reasons),
                evidence=evidence_list,
                confidence=decision.confidence,
                source_district_id=benchmark_profile.city.city_id,
                source_district_name=benchmark_profile.city.name,
                sector=dna.sector,
                classification=decision.classification.value,
                estimated_cost=iv.cost,
                cost_unit=iv.cost_unit,
                cost_status="documented" if iv.cost is not None else "not_available",
            )
        )

print(f"Candidate proposals generated: {len(proposals)}")
for i, p in enumerate(proposals):
    print(
        f"  [{i+1}] {p.proposal_id}: {p.title} "
        f"[sector={p.sector}, conf={p.confidence:.2f}, "
        f"cost={p.estimated_cost} {p.cost_unit or ''}]"
    )
print()

if not proposals:
    print("No proposals generated. The intervention store may be empty.")
    print("Creating synthetic demonstration candidates...")
    # Create synthetic candidates for demo purposes
    synthetic_sectors = ["agriculture", "health", "education", "infrastructure", "livelihood"]
    synthetic_classif = [
        "direct_transfer", "adaptable_transfer", "conditional_transfer",
        "direct_transfer", "adaptable_transfer"
    ]
    synthetic_conf = [0.82, 0.75, 0.68, 0.91, 0.73]
    for i in range(5):
        proposals.append(
            PolicyProposal(
                proposal_id=f"SYNTHETIC-{TARGET_ID}-{i+1:03d}",
                title=f"Synthetic {synthetic_sectors[i].title()} Intervention {i+1}",
                problem=f"Documented {synthetic_sectors[i]} gap in {TARGET_DISPLAY}.",
                intervention=f"Evidence-backed {synthetic_sectors[i]} programme.",
                rationale=f"Synthetic demo candidate for {TARGET_DISPLAY}. [SYNTHETIC]",
                confidence=synthetic_conf[i],
                sector=synthetic_sectors[i],
                classification=synthetic_classif[i],
                source_district_name="Kodagu",
                source_district_id="29-0543",
                estimated_cost=None,  # No fabricated costs
                cost_status="not_available",
            )
        )
    print(f"Synthetic candidates created: {len(proposals)}")
    print()

# ---------------------------------------------------------------------------
# STEP 2: Define constraints
# ---------------------------------------------------------------------------

constraints = PortfolioConstraints(
    budget_limit=None,          # No budget constraint (costs not documented)
    max_interventions=5,         # Realistic limit for a district
    min_interventions=None,
    max_geographic_concentration=0.6,
    capacity_limit=None,
    max_average_risk=None,
    require_thematic_diversity=True,
)

weights = ObjectiveWeights()  # Default weights (documented as IMPLEMENTATION DECISIONS)

print("Active constraints:")
print(f"  budget_limit:                {constraints.budget_limit}")
print(f"  max_interventions:           {constraints.max_interventions}")
print(f"  max_geographic_concentration:{constraints.max_geographic_concentration}")
print(f"  require_thematic_diversity:  {constraints.require_thematic_diversity}")
print()
print("Objective weights (IMPLEMENTATION DECISIONS):")
print(f"  impact:             {weights.impact_weight}")
print(f"  demand:             {weights.demand_weight}")
print(f"  urgency:            {weights.urgency_weight}")
print(f"  demographic_need:   {weights.demographic_need_weight}")
print(f"  infra_gap:          {weights.infra_gap_weight}")
print(f"  cost_effectiveness: {weights.cost_effectiveness_weight}")
print(f"  feasibility:        {weights.feasibility_weight}")
print(f"  confidence:         {weights.confidence_weight}")
print(f"  risk_penalty:       -{weights.risk_penalty_weight}")
print()

# ---------------------------------------------------------------------------
# STEP 3: Run optimization
# ---------------------------------------------------------------------------

result = optimize_portfolio(
    proposals,
    TARGET_DISPLAY,
    TARGET_STATE,
    constraints=constraints,
    weights=weights,
    max_rejected_explanations=3,
)

# ---------------------------------------------------------------------------
# STEP 4: Display results
# ---------------------------------------------------------------------------

print("=" * 70)
print("OPTIMIZATION RESULT")
print("=" * 70)
print()
print(f"Method:          {result.optimization_method}")
print(f"Run ID:          {result.run_id[:16]}... [SHA-256]")
print(f"Candidates:      {result.candidate_count}")
print(f"  Feasible:      {result.feasible_candidate_count}")
print(f"  Costed:        {result.costed_candidate_count}")
print(f"  Uncosted:      {result.uncosted_candidate_count}")
print()
print(f"SELECTED: {result.selected_count} interventions")
print(f"Total cost:      {result.total_cost:.4f} (documented; {result.uncosted_candidate_count} without cost data)")
print(f"Budget remaining:{result.budget_remaining:.4f}")
print(f"Total utility:   {result.total_expected_utility:.4f}")
print(f"Avg confidence:  {result.average_confidence if result.average_confidence is not None else 'N/A'}")
print(f"Avg risk:        {result.average_risk if result.average_risk is not None else 'N/A'}")
print(f"Capacity used:   {result.implementation_capacity_used:.1f} units")
print()
print(f"Geographic diversity: {result.geographic_diversity.unique_source_districts} district(s), {result.geographic_diversity.unique_states} state(s)")
print(f"Thematic diversity:   {result.thematic_diversity.unique_sectors} sector(s)")
if result.thematic_diversity.sector_counts:
    for sec, cnt in result.thematic_diversity.sector_counts.items():
        print(f"  {sec}: {cnt}")
print()

print("-" * 70)
print("SELECTED INTERVENTIONS:")
print("-" * 70)
for sel in result.selected_interventions:
    print(f"\n  [{sel.proposal_id}]")
    print(f"  Title:          {sel.title}")
    print(f"  Sector:         {sel.sector or 'N/A'}")
    print(f"  Classification: {sel.classification or 'N/A'}")
    print(f"  Confidence:     {sel.confidence or 'N/A'}")
    print(f"  Cost:           {sel.estimated_cost or 'N/A'} {sel.cost_unit or ''} [{sel.cost_status}]")
    print(f"  Utility score:  {sel.utility_score:.4f}")
    print(f"  Selection reason: {sel.selection_reason}")
    if sel.missing_data_fields:
        print(f"  Missing data:   {', '.join(sel.missing_data_fields[:3])}")
    print("  Utility breakdown:")
    for b in sel.utility_breakdown:
        sign = "-" if b.component == "risk_penalty" else "+"
        print(f"    {sign} {b.component:<22} score={b.raw_value:.3f}  weight={b.weight:.2f}  contrib={b.contribution:+.5f}"
              + (" [MISSING]" if b.missing else ""))

print()
print("-" * 70)
print("REJECTED KEY INTERVENTIONS:")
print("-" * 70)
for r in result.rejected_key_interventions:
    print(f"\n  [{r.proposal_id}] rank #{r.individual_rank} (utility={r.utility_score:.4f})")
    print(f"  Title: {r.title}")
    print(f"  Reason: {r.rejection_reason}")
    if r.constraint_violated:
        print(f"  Constraint: {r.constraint_violated}")

print()
print("-" * 70)
print("NAIVE TOP-N vs OPTIMIZED PORTFOLIO:")
print("-" * 70)
print(f"Naive top-N IDs:   {result.naive_top_n_proposal_ids}")
print(f"Optimal IDs:       {sorted(s.proposal_id for s in result.selected_interventions)}")
print(f"Differs:           {result.naive_differs_from_optimal}")
print(f"Explanation: {result.naive_vs_optimal_explanation}")

print()
print("-" * 70)
print("TRADEOFFS:")
print("-" * 70)
for t in result.tradeoffs:
    print(f"  • {t}")

print()
print("-" * 70)
print("ALTERNATIVE PORTFOLIOS:")
print("-" * 70)
if result.alternative_portfolios:
    for alt in result.alternative_portfolios:
        print(f"\n  [{alt.label}]")
        print(f"  Description: {alt.description}")
        print(f"  Selected: {alt.selected_proposal_ids}")
        print(f"  Total cost: {alt.total_cost:.4f}")
        print(f"  Utility: {alt.total_utility:.4f}")
        print(f"  Tradeoff: {alt.tradeoff_vs_optimal}")
else:
    print("  No alternative portfolios generated.")

print()
print("-" * 70)
print("PORTFOLIO EXPLANATION:")
print("-" * 70)
print(result.portfolio_explanation)

print()
print("-" * 70)
print("WARNINGS:")
print("-" * 70)
for w in result.warnings:
    print(f"  ⚠ {w}")

print()
print("-" * 70)
print("LIMITATIONS:")
print("-" * 70)
for lim in result.limitations:
    print(f"  ℹ {lim}")

print()
print("=" * 70)
print(f"Run timestamp: {result.run_timestamp}")
print(f"Algorithm version: {result.algorithm_version}")
print(f"Run ID: {result.run_id}")
print("=" * 70)
