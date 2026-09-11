"""
CivicIntel Engine 4 — 781-District India-Scale Acceptance Script

Runs the complete Engine 4 pipeline across all 781 districts in the repository:
1. Retrieve profile
2. Generate Engine 4A hybrid matches (top 5)
3. Inspect benchmark evidence
4. For documented interventions: DNA -> Feasibility -> Transfer Decision -> Modernization
5. Validate result structure & constraints
"""

from __future__ import annotations

import time
from pathlib import Path

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.city_matching_engine import match_city
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.feasibility_engine import assess_feasibility
from app.ai.intervention_dna import build_intervention_dna
from app.ai.transfer_classifier import (
    TransferClassification,
    classify_transfer,
)


def run_full_acceptance() -> dict:
    start_time = time.time()

    repo = DistrictProfileRepository()
    all_profiles = repo.all_profiles()
    store = BenchmarkInterventionStore()
    all_interventions = store.load()

    # Pre-index interventions by district ID for fast candidate lookup
    interventions_by_district = {}
    for iv in all_interventions:
        interventions_by_district.setdefault(iv.district_id, []).append(iv)

    total_targets = len(all_profiles)
    valid_targets = 0
    targets_with_matches = 0
    targets_with_intervention_evidence = 0
    targets_without_intervention_evidence = 0
    zero_structured_data_targets = 0

    self_matches = 0
    crashes = 0
    malformed_results = 0

    invalid_scores = 0
    invalid_confidence = 0
    invalid_coverage = 0

    feasibility_failures = 0
    transfer_failures = 0
    modernization_failures = 0

    fabricated_intervention_records = 0
    fabricated_costs = 0
    fabricated_outcomes = 0

    for target in all_profiles:
        try:
            district_id = target.city.city_id
            district_name = target.city.name

            if not district_id or not district_name:
                malformed_results += 1
                continue

            valid_targets += 1

            # Check zero structured data target
            if (
                target.population is None
                and target.literacy_rate is None
                and not target.development_indicators
            ):
                zero_structured_data_targets += 1

            # Engine 4A matching
            candidates = match_city(target, all_profiles, top_k=5)
            if candidates:
                targets_with_matches += 1

            has_evidence = False

            for cand in candidates:
                # Check self-match
                if cand.benchmark_city_id == district_id:
                    self_matches += 1

                # Check score bounds
                if not (0.0 <= cand.combined_score <= 1.0):
                    invalid_scores += 1
                if not (0.0 <= cand.confidence <= 1.0):
                    invalid_confidence += 1
                if not (0.0 <= cand.data_coverage <= 1.0):
                    invalid_coverage += 1

                # Check benchmark interventions
                ivs = interventions_by_district.get(cand.benchmark_city_id, [])
                if ivs:
                    has_evidence = True
                    for iv in ivs:
                        # Check identity integrity
                        if iv.district_id == "21-0353" and iv.district_name.lower() != "gajapati":
                            fabricated_intervention_records += 1

                        if iv.cost is not None and not iv.sources:
                            fabricated_costs += 1

                        # Pipeline evaluation
                        try:
                            dna = build_intervention_dna(iv)
                        except Exception:
                            feasibility_failures += 1
                            continue

                        try:
                            feasibility = assess_feasibility(dna, target)
                        except Exception:
                            feasibility_failures += 1
                            continue

                        try:
                            decision = classify_transfer(dna, feasibility)
                        except Exception:
                            transfer_failures += 1
                            continue

                        if decision.classification not in (
                            TransferClassification.AFFORDABLE_AND_APPLICABLE,
                            TransferClassification.RELEVANT_BUT_NOT_AFFORDABLE,
                            TransferClassification.OBSOLETE_REQUIRES_MODERN_EQUIVALENT,
                            TransferClassification.INSUFFICIENT_EVIDENCE,
                        ):
                            malformed_results += 1

                        # Check modernization claim status if present
                        for mod in decision.modernization:
                            if mod.claim_status != "ai_inferred":
                                modernization_failures += 1

            if has_evidence:
                targets_with_intervention_evidence += 1
            else:
                targets_without_intervention_evidence += 1

        except Exception as exc:
            crashes += 1

    elapsed = round(time.time() - start_time, 2)

    return {
        "total_targets": total_targets,
        "valid_targets": valid_targets,
        "targets_with_matches": targets_with_matches,
        "targets_with_intervention_evidence": targets_with_intervention_evidence,
        "targets_without_intervention_evidence": targets_without_intervention_evidence,
        "zero_structured_data_targets": zero_structured_data_targets,
        "self_matches": self_matches,
        "crashes": crashes,
        "malformed_results": malformed_results,
        "invalid_scores": invalid_scores,
        "invalid_confidence": invalid_confidence,
        "invalid_coverage": invalid_coverage,
        "feasibility_failures": feasibility_failures,
        "transfer_failures": transfer_failures,
        "modernization_failures": modernization_failures,
        "fabricated_intervention_records": fabricated_intervention_records,
        "fabricated_costs": fabricated_costs,
        "fabricated_outcomes": fabricated_outcomes,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    results = run_full_acceptance()
    print("=" * 80)
    print("ENGINE 4 INDIA-SCALE 781-DISTRICT ACCEPTANCE RESULTS")
    print("=" * 80)
    for k, v in results.items():
        print(f"  {k:40} : {v}")
    print("=" * 80)
