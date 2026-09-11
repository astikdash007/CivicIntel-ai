"""
CivicIntel — AI Policy Suggestion Engine (Engine 5)

Purpose
-------
Convert evidence-backed Engine 4 benchmark interventions into
ranked policy proposals for a target district.

Pipeline
--------
Target district
    ↓
Engine 4A benchmark matching
    ↓
Documented benchmark interventions
    ↓
Intervention DNA
    ↓
Feasibility
    ↓
Transfer decision
    ↓
Policy proposal

Important
---------
This engine does not fabricate:
- costs
- beneficiaries
- outcomes
- intervention evidence

A proposal is generated only when Engine 4 provides enough evidence
to support a transfer classification.
"""

from __future__ import annotations

from app.ai.city_matching_engine import match_city
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.feasibility_engine import assess_feasibility
from app.ai.intervention_dna import build_intervention_dna
from app.ai.transfer_classifier import (
    TransferClassification,
    classify_transfer,
)
from app.models.city import BenchmarkCandidate, CityProfile
from app.models.decision import Evidence, PolicyProposal
from app.models.intervention import BenchmarkIntervention


DEFAULT_TOP_K_BENCHMARKS = 5
DEFAULT_MAX_PROPOSALS = 10


def generate_policy_suggestions(
    target_district_id: str,
    repository: DistrictProfileRepository,
    interventions: list[BenchmarkIntervention],
    *,
    top_k_benchmarks: int = DEFAULT_TOP_K_BENCHMARKS,
    max_proposals: int = DEFAULT_MAX_PROPOSALS,
) -> list[PolicyProposal]:
    """
    Generate ranked, evidence-backed policy proposals.

    Rules:
    - no documented benchmark intervention → no proposal
    - INSUFFICIENT_EVIDENCE transfer → no proposal
    - no fabricated costs/outcomes
    - maximum proposal count is a ceiling, not a guaranteed minimum
    """

    if top_k_benchmarks < 1:
        raise ValueError(
            "top_k_benchmarks must be at least 1."
        )

    if max_proposals < 1:
        raise ValueError(
            "max_proposals must be at least 1."
        )

    target_profile = repository.get_profile(
        target_district_id
    )

    benchmark_profiles = repository.all_profiles()

    matches = match_city(
        target_profile,
        benchmark_profiles,
        top_k=top_k_benchmarks,
    )

    ranked_candidates: list[
        tuple[float, PolicyProposal]
    ] = []

    for match in matches:

        district_interventions = [
            intervention
            for intervention in interventions
            if intervention.district_id
            == match.benchmark_city_id
        ]

        if not district_interventions:
            # Honest evidence boundary.
            continue

        try:
            benchmark_profile = repository.get_profile(
                match.benchmark_city_id
            )
        except KeyError:
            continue

        for intervention in district_interventions:

            try:
                dna = build_intervention_dna(
                    intervention
                )

                feasibility = assess_feasibility(
                    dna,
                    target_profile,
                )

                decision = classify_transfer(
                    dna,
                    feasibility,
                )

            except Exception:
                # One broken intervention must not destroy
                # the whole target district analysis.
                continue

            if (
                decision.classification
                == TransferClassification.INSUFFICIENT_EVIDENCE
            ):
                continue

            proposal = _build_proposal(
                intervention=intervention,
                dna=dna,
                decision=decision,
                match=match,
                benchmark_profile=benchmark_profile,
                target_profile=target_profile,
            )

            ranking_score = (
                float(decision.confidence or 0.0)
                * float(match.confidence or 0.0)
            )

            ranked_candidates.append(
                (
                    ranking_score,
                    proposal,
                )
            )

    ranked_candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    deduplicated = _deduplicate_by_sector(
        ranked_candidates
    )

    return [
        proposal
        for _, proposal in deduplicated[:max_proposals]
    ]


def _build_proposal(
    *,
    intervention: BenchmarkIntervention,
    dna,
    decision,
    match: BenchmarkCandidate,
    benchmark_profile: CityProfile,
    target_profile: CityProfile,
) -> PolicyProposal:
    """
    Convert one accepted Engine 4 intervention into a PolicyProposal.
    """

    title = intervention.intervention_name

    if (
        decision.classification
        == TransferClassification.OBSOLETE_REQUIRES_MODERN_EQUIVALENT
    ):
        title = (
            f"{intervention.intervention_name} "
            "— modernized equivalent"
        )

    rationale = (
        f"{benchmark_profile.city.name} "
        f"({benchmark_profile.city.state}) was identified as a "
        f"{match.evidence_quality}-quality benchmark with "
        f"{match.combined_score:.0%} combined similarity and "
        f"{match.data_coverage:.0%} structured-data coverage. "
        f"The intervention's Engine 4 transfer classification is "
        f"{decision.classification.value} with "
        f"{decision.confidence:.0%} confidence."
    )

    expected_outcomes: list[str] = []

    for outcome in intervention.outcomes:
        value_text = (
            str(outcome.outcome_value)
            if outcome.outcome_value is not None
            else "value not documented"
        )

        unit_text = (
            f" {outcome.outcome_unit}"
            if outcome.outcome_unit
            else ""
        )

        year_text = (
            str(outcome.outcome_year)
            if outcome.outcome_year
            else "year undocumented"
        )

        expected_outcomes.append(
            f"{outcome.description}: "
            f"{value_text}{unit_text} "
            f"({outcome.measurement_status}, "
            f"benchmark={benchmark_profile.city.name}, "
            f"year={year_text})"
        )

    if not expected_outcomes:
        expected_outcomes.append(
            "No measured outcome is documented for this intervention. "
            "CivicIntel does not project a numerical impact value from "
            "missing outcome evidence."
        )

    risks = list(decision.reasons)

    evidence = [
        Evidence(
            source=source.organization,
            claim=source.title,
            reference=(
                source.url
                or source.reference
            ),
        )
        for source in intervention.sources
    ]

    proposal_id = (
        f"{target_profile.city.city_id}"
        f"::{intervention.intervention_id}"
    )

    return PolicyProposal(
        proposal_id=proposal_id,
        title=title,
        problem=(
            intervention.problem_addressed
            or "Not documented in source evidence."
        ),
        intervention=(
            intervention.description
            or intervention.intervention_name
        ),
        rationale=rationale,
        expected_outcomes=expected_outcomes,
        risks=risks,
        evidence=evidence,
        confidence=decision.confidence,
        source_district_id=benchmark_profile.city.city_id,
        source_district_name=benchmark_profile.city.name,
        sector=dna.sector,
        classification=decision.classification.value,
        estimated_cost=intervention.cost,
        cost_unit=intervention.cost_unit,
        cost_status=(
            "documented"
            if intervention.cost is not None
            else "not_available"
        ),
    )


def _deduplicate_by_sector(
    candidates: list[
        tuple[float, PolicyProposal]
    ],
) -> list[
    tuple[float, PolicyProposal]
]:
    """
    Keep the highest-ranked proposal for each sector.

    This prevents several very similar interventions from
    consuming the entire proposal list.
    """

    best_by_sector: dict[
        str,
        tuple[float, PolicyProposal],
    ] = {}

    for score, proposal in candidates:

        key = (
            proposal.sector
            or proposal.title
        )

        existing = best_by_sector.get(key)

        if existing is None or score > existing[0]:
            best_by_sector[key] = (
                score,
                proposal,
            )

    return sorted(
        best_by_sector.values(),
        key=lambda item: item[0],
        reverse=True,
    )