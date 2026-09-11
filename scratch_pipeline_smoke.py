"""
Smoke test for the /api/pipeline/{district_id} endpoint and civic_pipeline.py
"""

from app.ai.civic_pipeline import run_civic_intelligence
from app.models.complaint import ComplaintRecord

print("=" * 70)
print("CivicIntel End-to-End Pipeline Smoke Test")
print("=" * 70)

# Test 1: Koraput (Demand-free mode)
print("\n--- Running Pipeline for Koraput (Demand-free mode) ---")
res1 = run_civic_intelligence(complaints=None, target_district_id="Koraput", budget_limit=500.0)
print(f"Run ID:                 {res1.run_id}")
print(f"Target:                 {res1.target_district_name}, {res1.target_state}")
print(f"Demographic Pop:        {res1.district_profile.get('population') if res1.district_profile else 'N/A'}")
print(f"Selected Benchmark:     {res1.benchmark_result.get('selected_benchmark', {}).get('benchmark_name') if res1.benchmark_result else 'N/A'}")
print(f"Policy Proposals Count: {len(res1.policy_proposals)}")
print(f"Priority Ranking Top:   {res1.priority_ranking[0].title if res1.priority_ranking else 'N/A'}")
print(f"Portfolio Cost:         INR {res1.portfolio.get('total_cost', 0) if res1.portfolio else 0} Cr")
print(f"Provenance Records:     {len(res1.provenance)}")

# Test 2: Koraput (With synthetic complaints)
print("\n--- Running Pipeline for Koraput (With Citizen Complaints) ---")
sample_complaints = [
    ComplaintRecord(
        complaint_id="c1",
        raw_text="Severe waterlogging near market.",
        state="Odisha",
        district="Koraput",
        ward="Ward 4",
        latitude=18.8135,
        longitude=82.7123,
        urgency=0.8,
        category="waterlogging",
    )
]
res2 = run_civic_intelligence(complaints=sample_complaints, target_district_id="Koraput", budget_limit=300.0)
print(f"Intake Total:           {res2.intake_summary['total_complaints']}")
print(f"Demand Strength Score:  {res2.demand_summary['demand_strength_score']}")
print(f"Portfolio Selected:     {len(res2.portfolio.get('selected_interventions', [])) if res2.portfolio else 0}")

print("\nSmoke test completed successfully!")
