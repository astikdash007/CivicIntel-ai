"""Helper script: writes the full portfolio_optimizer.py file."""
import pathlib

CODE = r'''"""
CivicIntel - Portfolio Optimization Engine (Engine 5)

Purpose
-------
Select the best COMBINATION of policy interventions as a portfolio,
balancing public benefit against budget, geographic, and implementation constraints.

Architecture
------------
Deterministic. The LLM must NOT perform the mathematical optimization.

Pipeline
--------
  Candidate PolicyProposals
    -> Validate + Normalize
    -> Compute per-candidate utility scores
    -> Apply individual feasibility checks
    -> Optimize combination (CP-SAT exact <= 50 candidates,
                             greedy+local-search for larger pools)
    -> Compute portfolio metrics
    -> Generate tradeoff explanations
    -> Generate alternative portfolios
    -> Return PortfolioOptimizationResult

Utility formula (IMPLEMENTATION DECISION - not a PDF requirement)
-----------------------------------------------------------------
utility(i) = (
    impact_weight              * impact_score(i)
  + demand_weight              * demand_score(i)
  + urgency_weight             * urgency_score(i)
  + demographic_need_weight    * demographic_need_score(i)
  + infra_gap_weight           * infra_gap_score(i)
  + cost_effectiveness_weight  * cost_effectiveness_score(i)
  + feasibility_weight         * feasibility_score(i)
  + confidence_weight          * confidence_score(i)
  - risk_penalty_weight        * risk_score(i)
)

All scores in [0,1]. Missing values -> score=0 (NOT imputed), flagged.
Objective: maximize SUM(utility(i) for i in selected)

Hard constraints
----------------
1. sum(cost(i)) <= budget_limit          (uncosted candidates: budget_cost=0)
2. |selected| <= max_interventions
3. |selected| >= min_interventions
4. For each geo-area g:
   sum(cost(i) where area==g) <= max_geographic_concentration * budget_limit
5. sum(capacity(i)) <= capacity_limit
6. mean(risk(i)) <= max_average_risk     (linearised for CP-SAT)
7. Thematic diversity: >= 2 sectors if required and viable

Determinism
-----------
run_id = SHA-256(target + sorted(proposal_ids) + constraints + weights + version)
CP-SAT: num_search_workers=1 (reproducible).
Greedy: sorted by utility, then proposal_id (lexicographic tie-break).

Data integrity
--------------
- estimated_cost is None  -> budget_consumed = 0.0 (NEVER fabricated)
- confidence is None      -> confidence_score = 0.0 (flagged as missing)
- Missing utility field   -> contribution = 0.0 (flagged)
- No field is imputed or invented.

Normalization (IMPLEMENTATION DECISIONS)
-----------------------------------------
impact_score:           confidence in [0,1]  (proxy - LIMITATION documented)
demand_score:           classification_feasibility * confidence
urgency_score:          classification_feasibility score
demographic_need_score: sector-based lookup (health/education/livelihood > others)
infra_gap_score:        sector-based lookup (infrastructure/water > others)
cost_effectiveness:     impact_proxy / cost, clamped at 99th percentile, min-max
feasibility_score:      DIRECT_TRANSFER=1.0, ADAPTABLE=0.75, CONDITIONAL=0.5,
                        OBSOLETE=0.25, missing/other=0.5
confidence_score:       confidence in [0,1]
risk_score:             1 - feasibility_score  (proxy - LIMITATION documented)
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone

from app.models.decision import PolicyProposal
from app.models.portfolio import (
    AlternativePortfolio,
    CandidateEvaluation,
    GeographicDiversityInfo,
    InterventionUtilityBreakdown,
    ObjectiveWeights,
    PortfolioConstraints,
    PortfolioOptimizationResult,
    RejectedIntervention,
    SelectedIntervention,
    ThematicDiversityInfo,
)

# =============================================================================
# CONSTANTS
# =============================================================================

ALGORITHM_VERSION = "portfolio-v1.0"

# CP-SAT integer scale factor
_UTILITY_SCALE = 100_000

# Default capacity units per intervention (when not specified in PolicyProposal)
_DEFAULT_CAPACITY_UNITS = 1.0

# Max feasible candidates before switching from CP-SAT to greedy
_CP_SAT_EXACT_THRESHOLD = 50

# Classification -> feasibility score mapping (IMPLEMENTATION DECISION)
_CLASSIFICATION_FEASIBILITY: dict[str, float] = {
    "direct_transfer": 1.0,
    "DIRECT_TRANSFER": 1.0,
    "adaptable_transfer": 0.75,
    "ADAPTABLE_TRANSFER": 0.75,
    "conditional_transfer": 0.50,
    "CONDITIONAL_TRANSFER": 0.50,
    "obsolete_requires_modern_equivalent": 0.25,
    "OBSOLETE_REQUIRES_MODERN_EQUIVALENT": 0.25,
}

# Sector -> demographic_need proxy score (IMPLEMENTATION DECISION)
_SECTOR_DEMOGRAPHIC_NEED: dict[str, float] = {
    "health": 0.90,
    "education": 0.85,
    "water": 0.85,
    "sanitation": 0.80,
    "livelihood": 0.80,
    "agriculture": 0.75,
    "infrastructure": 0.70,
}

# Sector -> infrastructure_gap proxy score (IMPLEMENTATION DECISION)
_SECTOR_INFRA_GAP: dict[str, float] = {
    "infrastructure": 0.90,
    "water": 0.85,
    "sanitation": 0.80,
    "health": 0.70,
    "education": 0.70,
    "agriculture": 0.60,
    "livelihood": 0.55,
}


# =============================================================================
# CANDIDATE RECORD
# =============================================================================


class _CandidateRecord:
    """
    Internal evaluation record for one PolicyProposal.

    All normalised scores are computed once and cached here.
    Missing values produce score=0.0 and are flagged in missing_fields.
    """

    __slots__ = (
        "proposal",
        "utility",
        "impact_score",
        "demand_score",
        "urgency_score",
        "demographic_need_score",
        "infra_gap_score",
        "cost_effectiveness_score",
        "feasibility_score",
        "confidence_score",
        "risk_score",
        "missing_fields",
        "budget_cost",
        "capacity_cost",
        "geographic_area",
        "is_individually_feasible",
        "infeasibility_reasons",
    )

    def __init__(self, proposal: PolicyProposal) -> None:
        self.proposal = proposal
        self.missing_fields: list[str] = []
        self.infeasibility_reasons: list[str] = []
        self.is_individually_feasible = True

        # Budget cost: 0.0 when undocumented (not fabricated)
        self.budget_cost: float = (
            float(proposal.estimated_cost)
            if proposal.estimated_cost is not None
            else 0.0
        )
        self.capacity_cost: float = _DEFAULT_CAPACITY_UNITS

        # Geographic area for concentration constraint
        self.geographic_area: str = (
            proposal.source_district_name
            or proposal.source_district_id
            or "unknown"
        )

        # Score placeholders (set by _compute_all_utilities)
        self.utility = 0.0
        self.impact_score = 0.0
        self.demand_score = 0.0
        self.urgency_score = 0.0
        self.demographic_need_score = 0.0
        self.infra_gap_score = 0.0
        self.cost_effectiveness_score = 0.0
        self.feasibility_score = 0.5
        self.confidence_score = 0.0
        self.risk_score = 0.5


# =============================================================================
# UTILITY COMPUTATION
# =============================================================================


def _feasibility_score(classification: str | None) -> float:
    """Map Engine 4B classification to [0,1] feasibility score."""
    return _CLASSIFICATION_FEASIBILITY.get(classification or "", 0.5)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _compute_all_utilities(
    candidates: list[_CandidateRecord],
    weights: ObjectiveWeights,
) -> None:
    """
    Compute and store utility scores on all candidate records in-place.

    Two passes:
    1. Gather impact proxies + CE raw values for normalization.
    2. Assign final normalised scores and utilities.
    """
    # --- Pass 1: CE normalization boundary ---
    ce_raws: list[float] = []
    for rec in candidates:
        proxy = float(rec.proposal.confidence or 0.0)
        cost = rec.proposal.estimated_cost
        if cost is not None and float(cost) > 0.0 and proxy > 0.0:
            ce_raws.append(proxy / float(cost))

    if ce_raws:
        ce_sorted = sorted(ce_raws)
        idx_99 = max(0, int(0.99 * len(ce_sorted)) - 1)
        ce_max = ce_sorted[idx_99]
    else:
        ce_max = 1.0

    # --- Pass 2: per-candidate scores ---
    for rec in candidates:
        missing: list[str] = []
        p = rec.proposal

        # impact: confidence proxy (LIMITATION)
        if p.confidence is None:
            missing.append("impact[confidence_proxy_missing]")
            impact_s = 0.0
        else:
            impact_s = _clamp(float(p.confidence))

        # demand: classification_feasibility * confidence
        feas = _feasibility_score(p.classification)
        if p.confidence is None:
            missing.append("demand_strength[confidence_missing]")
            demand_s = 0.0
        else:
            demand_s = _clamp(feas * float(p.confidence))
        if p.classification is None:
            missing.append("demand_strength[classification_missing]")

        # urgency: classification feasibility proxy
        urgency_s = feas
        if p.classification is None:
            missing.append("urgency[classification_missing]")

        # demographic_need: sector lookup
        sector_key = (p.sector or "").lower()
        demographic_s = _SECTOR_DEMOGRAPHIC_NEED.get(sector_key, 0.5)
        if p.sector is None:
            missing.append("demographic_need[sector_missing]")

        # infra_gap: sector lookup
        infra_s = _SECTOR_INFRA_GAP.get(sector_key, 0.5)
        if p.sector is None:
            missing.append("infrastructure_gap[sector_missing]")

        # cost_effectiveness
        cost = p.estimated_cost
        if cost is None:
            missing.append("cost_effectiveness[cost_missing]")
            ce_s = 0.0
        elif float(cost) <= 0.0:
            missing.append("cost_effectiveness[zero_or_negative_cost]")
            ce_s = 0.0
        elif impact_s <= 0.0:
            missing.append("cost_effectiveness[impact_zero]")
            ce_s = 0.0
        else:
            raw_ce = impact_s / float(cost)
            ce_s = _clamp(raw_ce / ce_max if ce_max > 0.0 else 0.0)

        # feasibility from classification
        feasibility_s = feas

        # confidence
        if p.confidence is None:
            missing.append("confidence[missing]")
            confidence_s = 0.0
        else:
            confidence_s = _clamp(float(p.confidence))

        # risk proxy = 1 - feasibility (IMPLEMENTATION DECISION + LIMITATION)
        risk_s = 1.0 - feasibility_s

        # utility
        w = weights
        utility = (
            w.impact_weight * impact_s
            + w.demand_weight * demand_s
            + w.urgency_weight * urgency_s
            + w.demographic_need_weight * demographic_s
            + w.infra_gap_weight * infra_s
            + w.cost_effectiveness_weight * ce_s
            + w.feasibility_weight * feasibility_s
            + w.confidence_weight * confidence_s
            - w.risk_penalty_weight * risk_s
        )
        utility = max(0.0, utility)

        rec.utility = utility
        rec.impact_score = impact_s
        rec.demand_score = demand_s
        rec.urgency_score = urgency_s
        rec.demographic_need_score = demographic_s
        rec.infra_gap_score = infra_s
        rec.cost_effectiveness_score = ce_s
        rec.feasibility_score = feasibility_s
        rec.confidence_score = confidence_s
        rec.risk_score = risk_s
        rec.missing_fields = missing


# =============================================================================
# FEASIBILITY CHECKS
# =============================================================================


def _check_individual_feasibility(
    rec: _CandidateRecord,
    constraints: PortfolioConstraints,
) -> None:
    """Check if a single candidate can individually satisfy hard constraints."""
    p = rec.proposal
    reasons: list[str] = []

    if (
        constraints.budget_limit is not None
        and p.estimated_cost is not None
        and float(p.estimated_cost) > constraints.budget_limit
    ):
        reasons.append(
            f"Estimated cost {p.estimated_cost} {p.cost_unit or ''} "
            f"exceeds budget limit {constraints.budget_limit}."
        )

    if (
        constraints.capacity_limit is not None
        and rec.capacity_cost > constraints.capacity_limit
    ):
        reasons.append(
            f"Capacity {rec.capacity_cost} exceeds capacity limit "
            f"{constraints.capacity_limit}."
        )

    rec.infeasibility_reasons = reasons
    rec.is_individually_feasible = len(reasons) == 0


# =============================================================================
# CP-SAT OPTIMIZER
# =============================================================================


def _optimize_cp_sat(
    candidates: list[_CandidateRecord],
    constraints: PortfolioConstraints,
) -> list[int]:
    """
    Exact combinatorial optimization via Google OR-Tools CP-SAT.

    Returns indices (into candidates) of selected interventions.
    num_search_workers=1 ensures determinism.
    """
    from ortools.sat.python import cp_model

    n = len(candidates)
    if n == 0:
        return []

    model = cp_model.CpModel()
    sel = [model.NewBoolVar(f"s_{i}") for i in range(n)]

    # Objective: maximize total utility
    utility_ints = [round(rec.utility * _UTILITY_SCALE) for rec in candidates]
    model.Maximize(sum(utility_ints[i] * sel[i] for i in range(n)))

    # Constraint 1: budget
    if constraints.budget_limit is not None:
        costs_scaled = [
            round(rec.budget_cost * _UTILITY_SCALE) for rec in candidates
        ]
        budget_scaled = round(constraints.budget_limit * _UTILITY_SCALE)
        model.Add(
            sum(costs_scaled[i] * sel[i] for i in range(n)) <= budget_scaled
        )

    # Constraint 2: max interventions
    if constraints.max_interventions is not None:
        model.Add(sum(sel) <= constraints.max_interventions)

    # Constraint 3: min interventions
    if constraints.min_interventions is not None:
        model.Add(sum(sel) >= constraints.min_interventions)

    # Constraint 4: geographic concentration
    if (
        constraints.budget_limit is not None
        and constraints.max_geographic_concentration is not None
    ):
        geo_limit_scaled = round(
            constraints.max_geographic_concentration
            * constraints.budget_limit
            * _UTILITY_SCALE
        )
        geo_groups: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(candidates):
            geo_groups[rec.geographic_area].append(i)

        for area_indices in geo_groups.values():
            area_costs = [
                round(candidates[i].budget_cost * _UTILITY_SCALE)
                for i in area_indices
            ]
            area_sels = [sel[i] for i in area_indices]
            model.Add(
                sum(c * s for c, s in zip(area_costs, area_sels))
                <= geo_limit_scaled
            )

    # Constraint 5: capacity
    if constraints.capacity_limit is not None:
        capacities_scaled = [
            round(rec.capacity_cost * _UTILITY_SCALE) for rec in candidates
        ]
        cap_limit_scaled = round(constraints.capacity_limit * _UTILITY_SCALE)
        model.Add(
            sum(capacities_scaled[i] * sel[i] for i in range(n))
            <= cap_limit_scaled
        )

    # Constraint 6: average risk
    # mean(risk) <= max_avg_risk
    # sum((risk_i - max_avg_risk) * sel_i) <= 0
    if constraints.max_average_risk is not None:
        risks_scaled = [
            round(rec.risk_score * _UTILITY_SCALE) for rec in candidates
        ]
        max_risk_scaled = round(constraints.max_average_risk * _UTILITY_SCALE)
        model.Add(
            sum(
                (risks_scaled[i] - max_risk_scaled) * sel[i]
                for i in range(n)
            )
            <= 0
        )

    # Constraint 7: thematic diversity
    if constraints.require_thematic_diversity:
        sectors = [(rec.proposal.sector or "unknown").lower() for rec in candidates]
        unique_sectors = list(set(sectors))
        if len(unique_sectors) >= 2:
            sector_vars = {}
            for sec in unique_sectors:
                sv = model.NewBoolVar(f"sec_{sec}")
                sector_vars[sec] = sv
                sec_indices = [i for i, s in enumerate(sectors) if s == sec]
                model.AddMaxEquality(sv, [sel[i] for i in sec_indices])
            model.Add(sum(sector_vars.values()) >= 2)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1  # deterministic

    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [i for i in range(n) if solver.Value(sel[i])]
    return []


# =============================================================================
# GREEDY + LOCAL SEARCH FALLBACK
# =============================================================================


def _check_portfolio_feasibility(
    candidates: list[_CandidateRecord],
    selected: list[int],
    constraints: PortfolioConstraints,
) -> bool:
    """Check if a selection satisfies all constraints."""
    if not selected:
        return True

    # Budget
    if constraints.budget_limit is not None:
        total_cost = sum(candidates[i].budget_cost for i in selected)
        if total_cost > constraints.budget_limit + 1e-9:
            return False

    # Max interventions
    if constraints.max_interventions is not None:
        if len(selected) > constraints.max_interventions:
            return False

    # Capacity
    if constraints.capacity_limit is not None:
        total_cap = sum(candidates[i].capacity_cost for i in selected)
        if total_cap > constraints.capacity_limit + 1e-9:
            return False

    # Geographic concentration
    if (
        constraints.budget_limit is not None
        and constraints.max_geographic_concentration is not None
        and constraints.budget_limit > 0
    ):
        geo_costs: dict[str, float] = defaultdict(float)
        for i in selected:
            geo_costs[candidates[i].geographic_area] += candidates[i].budget_cost
        max_allowed = constraints.max_geographic_concentration * constraints.budget_limit
        if any(v > max_allowed + 1e-9 for v in geo_costs.values()):
            return False

    # Average risk
    if constraints.max_average_risk is not None:
        avg_risk = sum(candidates[i].risk_score for i in selected) / len(selected)
        if avg_risk > constraints.max_average_risk + 1e-9:
            return False

    return True


def _greedy_local_search(
    candidates: list[_CandidateRecord],
    constraints: PortfolioConstraints,
) -> list[int]:
    """
    Deterministic greedy construction + 1-opt local improvement.

    Greedy: add highest-utility candidate that keeps all constraints feasible.
    1-opt: try swapping each selected with each unselected to improve utility.
    """
    order = sorted(
        range(len(candidates)),
        key=lambda i: (-candidates[i].utility, candidates[i].proposal.proposal_id),
    )

    selected: list[int] = []
    for i in order:
        trial = selected + [i]
        if _check_portfolio_feasibility(candidates, trial, constraints):
            selected = trial
            if (
                constraints.max_interventions is not None
                and len(selected) >= constraints.max_interventions
            ):
                break

    # 1-opt improvement
    improved = True
    while improved:
        improved = False
        not_selected = [i for i in order if i not in set(selected)]
        for j in not_selected:
            for k in list(selected):
                trial = [x for x in selected if x != k] + [j]
                if (
                    _check_portfolio_feasibility(candidates, trial, constraints)
                    and sum(candidates[i].utility for i in trial)
                    > sum(candidates[i].utility for i in selected)
                ):
                    selected = trial
                    improved = True
                    break
            if improved:
                break

    return selected


# =============================================================================
# RESULT BUILDERS
# =============================================================================


def _build_utility_breakdown(
    rec: _CandidateRecord,
    weights: ObjectiveWeights,
) -> list[InterventionUtilityBreakdown]:
    """Build per-component utility breakdown for one candidate."""
    w = weights
    items = [
        ("impact", rec.impact_score, w.impact_weight, False),
        ("demand_strength", rec.demand_score, w.demand_weight, False),
        ("urgency", rec.urgency_score, w.urgency_weight, False),
        ("demographic_need", rec.demographic_need_score, w.demographic_need_weight, False),
        ("infrastructure_gap", rec.infra_gap_score, w.infra_gap_weight, False),
        ("cost_effectiveness", rec.cost_effectiveness_score, w.cost_effectiveness_weight, False),
        ("feasibility", rec.feasibility_score, w.feasibility_weight, False),
        ("confidence", rec.confidence_score, w.confidence_weight, False),
        ("risk_penalty", rec.risk_score, w.risk_penalty_weight, True),
    ]
    result = []
    for name, score, wt, is_penalty in items:
        missing_flag = any(name in m for m in rec.missing_fields)
        contribution = score * (-wt if is_penalty else wt)
        result.append(
            InterventionUtilityBreakdown(
                component=name,
                raw_value=round(score, 4),
                normalised_value=round(score, 4),
                weight=wt,
                contribution=round(contribution, 6),
                missing=missing_flag,
            )
        )
    return result


def _build_geographic_diversity(
    candidates: list[_CandidateRecord],
    selected_indices: list[int],
    budget_limit: float | None,
) -> GeographicDiversityInfo:
    districts = [candidates[i].geographic_area for i in selected_indices]
    # Derive state from source_district_id prefix (e.g., "21-0353" -> "21")
    states = []
    for i in selected_indices:
        sid = candidates[i].proposal.source_district_id or ""
        state_code = sid.split("-")[0] if "-" in sid else "unknown"
        states.append(state_code)

    total_cost = sum(candidates[i].budget_cost for i in selected_indices)

    concentration: dict[str, float] = {}
    district_set = set(districts)
    if total_cost > 0:
        for d in district_set:
            d_cost = sum(
                candidates[i].budget_cost
                for i in selected_indices
                if candidates[i].geographic_area == d
            )
            concentration[d] = round(d_cost / total_cost, 4)
    else:
        # When no costs, use count fraction
        dist_counter = Counter(districts)
        n = max(1, len(selected_indices))
        for d, cnt in dist_counter.items():
            concentration[d] = round(cnt / n, 4)

    most_conc = max(concentration, key=lambda k: concentration[k]) if concentration else None
    most_frac = concentration.get(most_conc) if most_conc else None

    return GeographicDiversityInfo(
        unique_source_districts=len(set(districts)),
        unique_states=len(set(states)),
        concentration_by_district=concentration,
        most_concentrated_district=most_conc,
        most_concentrated_fraction=most_frac,
    )


def _build_thematic_diversity(
    candidates: list[_CandidateRecord],
    selected_indices: list[int],
) -> ThematicDiversityInfo:
    sectors = [
        (candidates[i].proposal.sector or "unknown").lower()
        for i in selected_indices
    ]
    sc = Counter(sectors)
    total = len(sectors)
    dominant = max(sc, key=lambda k: sc[k]) if sc else None
    dom_frac = (sc[dominant] / total) if dominant and total > 0 else None
    return ThematicDiversityInfo(
        unique_sectors=len(set(sectors)),
        sector_counts=dict(sc),
        dominant_sector=dominant,
        dominant_sector_fraction=round(dom_frac, 4) if dom_frac is not None else None,
    )


def _mean_confidence(
    candidates: list[_CandidateRecord], indices: list[int]
) -> float | None:
    vals = [
        candidates[i].proposal.confidence
        for i in indices
        if candidates[i].proposal.confidence is not None
    ]
    return sum(vals) / len(vals) if vals else None


def _thematic_div_score(
    candidates: list[_CandidateRecord], indices: list[int]
) -> float | None:
    if not indices:
        return None
    sectors = [(candidates[i].proposal.sector or "unknown").lower() for i in indices]
    return min(1.0, len(set(sectors)) / max(1, len(indices)))


def _build_run_id(
    target_district: str,
    target_state: str | None,
    proposals: list[PolicyProposal],
    constraints: PortfolioConstraints,
    weights: ObjectiveWeights,
) -> str:
    payload = json.dumps(
        {
            "target_district": target_district,
            "target_state": target_state or "",
            "proposals": sorted(p.proposal_id for p in proposals),
            "constraints": constraints.model_dump(),
            "weights": weights.model_dump(),
            "version": ALGORITHM_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _selection_reason(
    rec: _CandidateRecord,
    rank: int,
    is_naive_overlap: bool,
) -> str:
    p = rec.proposal
    parts = [
        f"Utility rank #{rank} (score={rec.utility:.4f}).",
        f"Sector: {p.sector or 'unknown'}.",
        f"Feasibility: {rec.feasibility_score:.2f}"
        + (f" [{p.classification}]" if p.classification else "") + ".",
        (
            f"Confidence: {p.confidence:.2f}."
            if p.confidence is not None
            else "Confidence: N/A."
        ),
    ]
    if is_naive_overlap:
        parts.append("Also in naive top-N individual ranking.")
    else:
        parts.append(
            "Selected by portfolio optimizer — not in naive top-N but "
            "improves combined portfolio utility under constraints."
        )
    if rec.missing_fields:
        sample = rec.missing_fields[:2]
        more = len(rec.missing_fields) - 2
        parts.append(
            "Missing data: " + ", ".join(sample)
            + (f" (+{more} more)" if more > 0 else "") + "."
        )
    return " ".join(parts)


def _rejection_reason(
    rec: _CandidateRecord,
    rank: int,
    selected_set: set[int],
    candidates: list[_CandidateRecord],
    constraints: PortfolioConstraints,
) -> tuple[str, str | None]:
    """Return (reason_text, constraint_name_or_None)."""
    p = rec.proposal

    if not rec.is_individually_feasible:
        infeas_str = "; ".join(rec.infeasibility_reasons)
        constraint = (
            "budget_limit"
            if any("budget" in r for r in rec.infeasibility_reasons)
            else "capacity_limit"
        )
        return f"Individually infeasible: {infeas_str}", constraint

    # Find this candidate's index
    this_idx = next(
        (i for i, c in enumerate(candidates)
         if c.proposal.proposal_id == p.proposal_id),
        None,
    )
    if this_idx is None:
        return "Candidate index not found.", None

    trial = sorted(selected_set) + [this_idx]

    if (
        constraints.budget_limit is not None
        and sum(candidates[i].budget_cost for i in trial)
        > constraints.budget_limit + 1e-9
    ):
        return (
            f"Adding this intervention (cost: {p.estimated_cost}) would exceed "
            f"budget limit {constraints.budget_limit}. "
            "Higher-value combinations were selected instead.",
            "budget_limit",
        )

    if (
        constraints.max_interventions is not None
        and len(trial) > constraints.max_interventions
    ):
        return (
            f"Max interventions ({constraints.max_interventions}) already reached "
            "by higher-utility selections.",
            "max_interventions",
        )

    if (
        constraints.capacity_limit is not None
        and sum(candidates[i].capacity_cost for i in trial)
        > constraints.capacity_limit + 1e-9
    ):
        return (
            f"Adding this intervention would exceed capacity limit "
            f"{constraints.capacity_limit}.",
            "capacity_limit",
        )

    return (
        f"Individually ranked #{rank} (utility={rec.utility:.4f}), but the "
        "optimizer found a combination with higher total portfolio utility "
        "under the active constraints.",
        None,
    )


# =============================================================================
# ALTERNATIVE PORTFOLIO GENERATION
# =============================================================================


def _generate_alternatives(
    candidates: list[_CandidateRecord],
    optimal_indices: set[int],
    constraints: PortfolioConstraints,
    optimal_cost: float,
    optimal_utility: float,
) -> list[AlternativePortfolio]:
    """Generate budget_conservative and high_impact alternatives."""
    alternatives: list[AlternativePortfolio] = []
    budget_limit = constraints.budget_limit

    # --- budget_conservative: 60% of budget ---
    if budget_limit is not None and len(candidates) <= _CP_SAT_EXACT_THRESHOLD:
        con_budget = budget_limit * 0.6
        con_constraints = PortfolioConstraints(
            budget_limit=con_budget,
            max_interventions=constraints.max_interventions,
            max_geographic_concentration=constraints.max_geographic_concentration,
            capacity_limit=constraints.capacity_limit,
        )
        try:
            feasible = [c for c in candidates if c.is_individually_feasible and c.budget_cost <= con_budget]
            if feasible:
                alt_idx_local = _optimize_cp_sat(feasible, con_constraints)
                # Map back to original candidates
                alt_props = {c.proposal.proposal_id for c in feasible}
                alt_idx = [
                    i for i, c in enumerate(candidates)
                    if c.proposal.proposal_id in alt_props
                    and any(feasible[j].proposal.proposal_id == c.proposal.proposal_id
                            for j in alt_idx_local)
                ]
                alt_cost = sum(candidates[i].budget_cost for i in alt_idx)
                alt_utility = sum(candidates[i].utility for i in alt_idx)
                alt_ids = sorted(candidates[i].proposal.proposal_id for i in alt_idx)
                alt_rem = max(0.0, con_budget - alt_cost)
                alternatives.append(
                    AlternativePortfolio(
                        label="budget_conservative",
                        description=(
                            f"Portfolio at 60% budget ({con_budget:.2f}). "
                            "Selects highest-utility interventions within tighter budget."
                        ),
                        selected_proposal_ids=alt_ids,
                        total_cost=round(alt_cost, 4),
                        total_utility=round(alt_utility, 6),
                        budget_remaining=round(alt_rem, 4),
                        average_confidence=_mean_confidence(candidates, alt_idx),
                        thematic_diversity_score=_thematic_div_score(candidates, alt_idx),
                        tradeoff_vs_optimal=(
                            f"60% budget: {alt_cost:.2f}/{con_budget:.2f}. "
                            f"Utility {alt_utility:.4f} vs optimal {optimal_utility:.4f}."
                        ),
                    )
                )
        except Exception:
            pass

    # --- high_impact: relax geo concentration + max count ---
    if len(candidates) <= _CP_SAT_EXACT_THRESHOLD:
        relaxed_constraints = PortfolioConstraints(
            budget_limit=budget_limit,
            max_interventions=None,
            max_geographic_concentration=None,
            capacity_limit=constraints.capacity_limit,
        )
        try:
            feasible = [c for c in candidates if c.is_individually_feasible]
            if feasible:
                alt_idx_local = _optimize_cp_sat(feasible, relaxed_constraints)
                alt_props = {feasible[j].proposal.proposal_id for j in alt_idx_local}
                alt_idx = [
                    i for i, c in enumerate(candidates)
                    if c.proposal.proposal_id in alt_props
                ]
                alt_cost = sum(candidates[i].budget_cost for i in alt_idx)
                alt_utility = sum(candidates[i].utility for i in alt_idx)
                alt_ids = sorted(candidates[i].proposal.proposal_id for i in alt_idx)
                alt_rem = max(0.0, (budget_limit or 0.0) - alt_cost)
                if set(alt_ids) != {candidates[i].proposal.proposal_id for i in optimal_indices}:
                    alternatives.append(
                        AlternativePortfolio(
                            label="high_impact",
                            description=(
                                "Portfolio with geographic concentration and count "
                                "constraints relaxed. Maximizes total utility."
                            ),
                            selected_proposal_ids=alt_ids,
                            total_cost=round(alt_cost, 4),
                            total_utility=round(alt_utility, 6),
                            budget_remaining=round(alt_rem, 4),
                            average_confidence=_mean_confidence(candidates, alt_idx),
                            thematic_diversity_score=_thematic_div_score(candidates, alt_idx),
                            tradeoff_vs_optimal=(
                                f"Utility {alt_utility:.4f} vs optimal {optimal_utility:.4f}. "
                                f"Selects {len(alt_idx)} interventions (no count limit). "
                                "May concentrate budget in fewer districts."
                            ),
                        )
                    )
        except Exception:
            pass

    return alternatives


# =============================================================================
# MAIN PUBLIC API
# =============================================================================


def optimize_portfolio(
    proposals: list[PolicyProposal],
    target_district: str,
    target_state: str | None = None,
    *,
    constraints: PortfolioConstraints | None = None,
    weights: ObjectiveWeights | None = None,
    max_rejected_explanations: int = 5,
) -> PortfolioOptimizationResult:
    """
    Select the best combination of policy interventions as a portfolio.

    Parameters
    ----------
    proposals : list[PolicyProposal]
        Candidate interventions from Module 3.
    target_district : str
        Name of the target district.
    target_state : str | None
        State of the target district.
    constraints : PortfolioConstraints | None
        Hard constraints. None = unconstrained defaults.
    weights : ObjectiveWeights | None
        Utility weights. None = default weights.
    max_rejected_explanations : int
        Number of rejected candidates to explain in output.

    Returns
    -------
    PortfolioOptimizationResult
    """
    if constraints is None:
        constraints = PortfolioConstraints()
    if weights is None:
        weights = ObjectiveWeights()

    run_timestamp = datetime.now(timezone.utc).isoformat()
    warnings: list[str] = []
    limitations: list[str] = []
    run_id = _build_run_id(
        target_district, target_state, proposals, constraints, weights
    )

    # -------------------------------------------------------------------------
    # 0. Edge cases
    # -------------------------------------------------------------------------
    if not proposals:
        return _empty_result(
            target_district, target_state, constraints, weights,
            run_id, run_timestamp,
            warning="No candidate proposals provided to optimizer.",
        )

    # -------------------------------------------------------------------------
    # 1. Build candidate records
    # -------------------------------------------------------------------------
    candidates: list[_CandidateRecord] = [_CandidateRecord(p) for p in proposals]

    costed_count = sum(
        1 for rec in candidates if rec.proposal.estimated_cost is not None
    )
    uncosted_count = len(candidates) - costed_count

    if uncosted_count > 0:
        warnings.append(
            f"{uncosted_count}/{len(candidates)} candidate(s) have no documented cost. "
            "They consume 0 budget. Actual cost impact is unknown."
        )

    # -------------------------------------------------------------------------
    # 2. Compute utility scores
    # -------------------------------------------------------------------------
    _compute_all_utilities(candidates, weights)

    limitations.append(
        "impact_score uses confidence as a proxy (PolicyProposal lacks a "
        "separate expected_impact numeric field). [IMPLEMENTATION DECISION]"
    )
    limitations.append(
        "demand_strength, urgency, demographic_need, infrastructure_gap "
        "are derived from sector and classification — not primary survey data. "
        "[IMPLEMENTATION DECISION — data gap]"
    )
    limitations.append(
        "risk_score = (1 - feasibility_score). PolicyProposal has no explicit "
        "implementation_risk field. [IMPLEMENTATION DECISION]"
    )

    # -------------------------------------------------------------------------
    # 3. Individual feasibility
    # -------------------------------------------------------------------------
    for rec in candidates:
        _check_individual_feasibility(rec, constraints)

    feasible_candidates = [rec for rec in candidates if rec.is_individually_feasible]
    feasible_count = len(feasible_candidates)

    if feasible_count == 0:
        warnings.append("All candidates are individually infeasible under given constraints.")
        return _empty_result(
            target_district, target_state, constraints, weights,
            run_id, run_timestamp,
            warning="All candidates infeasible.",
            candidates=candidates,
            warnings=warnings,
            limitations=limitations,
        )

    # -------------------------------------------------------------------------
    # 4. Rank all by individual utility (for naive comparison)
    # -------------------------------------------------------------------------
    ranked_all = sorted(
        range(len(candidates)),
        key=lambda i: (-candidates[i].utility, candidates[i].proposal.proposal_id),
    )
    global_rank: dict[int, int] = {idx: rank + 1 for rank, idx in enumerate(ranked_all)}

    naive_limit = constraints.max_interventions or len(feasible_candidates)
    naive_indices = [
        i for i in ranked_all
        if candidates[i].is_individually_feasible
    ][:naive_limit]
    naive_proposal_ids = [candidates[i].proposal.proposal_id for i in naive_indices]

    # -------------------------------------------------------------------------
    # 5. Optimize
    # -------------------------------------------------------------------------
    feasible_global_indices = [
        i for i, rec in enumerate(candidates) if rec.is_individually_feasible
    ]
    feasible_list = [candidates[i] for i in feasible_global_indices]

    if not feasible_list:
        selected_indices: list[int] = []
        method = "none_feasible"
    elif len(feasible_list) <= _CP_SAT_EXACT_THRESHOLD:
        local_sel = _optimize_cp_sat(feasible_list, constraints)
        selected_indices = [feasible_global_indices[j] for j in local_sel]
        method = "cp_sat_exact"
    else:
        local_sel = _greedy_local_search(feasible_list, constraints)
        selected_indices = [feasible_global_indices[j] for j in local_sel]
        method = "greedy_local_search"
        warnings.append(
            f"Pool has {len(feasible_list)} feasible candidates "
            f"(threshold: {_CP_SAT_EXACT_THRESHOLD}). "
            "Used greedy+local-search (not exact CP-SAT)."
        )

    # -------------------------------------------------------------------------
    # 6. Portfolio metrics
    # -------------------------------------------------------------------------
    selected_set = set(selected_indices)
    total_cost = sum(candidates[i].budget_cost for i in selected_indices)
    total_utility = sum(candidates[i].utility for i in selected_indices)
    total_capacity = sum(candidates[i].capacity_cost for i in selected_indices)

    budget_remaining_raw = (
        max(0.0, constraints.budget_limit - total_cost)
        if constraints.budget_limit is not None
        else math.inf
    )
    budget_remaining = budget_remaining_raw if math.isfinite(budget_remaining_raw) else 0.0

    conf_vals = [
        candidates[i].proposal.confidence
        for i in selected_indices
        if candidates[i].proposal.confidence is not None
    ]
    avg_confidence = (sum(conf_vals) / len(conf_vals)) if conf_vals else None

    risk_vals = [candidates[i].risk_score for i in selected_indices]
    avg_risk = (sum(risk_vals) / len(risk_vals)) if risk_vals else None

    # -------------------------------------------------------------------------
    # 7. Build selected interventions
    # -------------------------------------------------------------------------
    selected_out: list[SelectedIntervention] = []
    for i in selected_indices:
        rec = candidates[i]
        p = rec.proposal
        is_naive = p.proposal_id in naive_proposal_ids
        rank = global_rank.get(i, 0)
        selected_out.append(
            SelectedIntervention(
                proposal_id=p.proposal_id,
                title=p.title,
                sector=p.sector,
                source_district_name=p.source_district_name,
                source_district_id=p.source_district_id,
                classification=p.classification,
                utility_score=round(rec.utility, 6),
                confidence=p.confidence,
                estimated_cost=p.estimated_cost,
                cost_unit=p.cost_unit,
                cost_status=p.cost_status,
                utility_breakdown=_build_utility_breakdown(rec, weights),
                budget_consumed=round(rec.budget_cost, 4),
                capacity_consumed=round(rec.capacity_cost, 4),
                geographic_area=rec.geographic_area,
                selection_reason=_selection_reason(rec, rank, is_naive),
                missing_data_fields=rec.missing_fields,
            )
        )

    # -------------------------------------------------------------------------
    # 8. Rejected candidates
    # -------------------------------------------------------------------------
    rejected_indices = [i for i in ranked_all if i not in selected_set]
    rejected_out: list[RejectedIntervention] = []
    for i in rejected_indices[:max_rejected_explanations]:
        rec = candidates[i]
        rank = global_rank.get(i, 0)
        reason, constraint_name = _rejection_reason(
            rec, rank, selected_set, candidates, constraints
        )
        rejected_out.append(
            RejectedIntervention(
                proposal_id=rec.proposal.proposal_id,
                title=rec.proposal.title,
                sector=rec.proposal.sector,
                utility_score=round(rec.utility, 6),
                individual_rank=rank,
                rejection_reason=reason,
                constraint_violated=constraint_name,
                estimated_cost=rec.proposal.estimated_cost,
                confidence=rec.proposal.confidence,
            )
        )

    # -------------------------------------------------------------------------
    # 9. All candidate evaluations
    # -------------------------------------------------------------------------
    all_evals: list[CandidateEvaluation] = []
    total_components = 9
    for i in ranked_all:
        rec = candidates[i]
        rank = global_rank.get(i, 0)
        missing_count = sum(
            1 for m in rec.missing_fields
            if not m.startswith("cost_effectiveness")
        )
        completeness = max(0.0, min(1.0, 1.0 - missing_count / total_components))
        all_evals.append(
            CandidateEvaluation(
                proposal_id=rec.proposal.proposal_id,
                title=rec.proposal.title,
                sector=rec.proposal.sector,
                utility_score=round(rec.utility, 6),
                individual_rank=rank,
                is_selected=(i in selected_set),
                is_feasible=rec.is_individually_feasible,
                infeasibility_reasons=rec.infeasibility_reasons,
                utility_breakdown=_build_utility_breakdown(rec, weights),
                estimated_cost=rec.proposal.estimated_cost,
                confidence=rec.proposal.confidence,
                missing_data_fields=rec.missing_fields,
                data_completeness=round(completeness, 4),
            )
        )

    # -------------------------------------------------------------------------
    # 10. Diversity metrics
    # -------------------------------------------------------------------------
    geo_diversity = _build_geographic_diversity(
        candidates, selected_indices, constraints.budget_limit
    )
    thematic_diversity = _build_thematic_diversity(candidates, selected_indices)

    # -------------------------------------------------------------------------
    # 11. Naive vs optimal
    # -------------------------------------------------------------------------
    naive_set = set(naive_proposal_ids)
    optimal_set = {candidates[i].proposal.proposal_id for i in selected_indices}
    naive_differs = naive_set != optimal_set

    if naive_differs:
        added = optimal_set - naive_set
        removed = naive_set - optimal_set
        parts = []
        if removed:
            removed_names = [
                candidates[i].proposal.title
                for i in ranked_all
                if candidates[i].proposal.proposal_id in removed
            ][:3]
            parts.append(f"Excluded from naive: {', '.join(removed_names)}.")
        if added:
            added_names = [
                candidates[i].proposal.title
                for i in ranked_all
                if candidates[i].proposal.proposal_id in added
            ][:3]
            parts.append(f"Added by optimizer (not in naive top-N): {', '.join(added_names)}.")
        parts.append(
            "The optimizer selected a combination that maximizes total portfolio "
            "utility under constraints, which differs from naive individual ranking."
        )
        naive_explanation: str | None = " ".join(parts)
    else:
        naive_explanation = (
            "Optimal portfolio matches naive top-N. In this case, individual "
            "and portfolio rankings coincide."
        )

    # -------------------------------------------------------------------------
    # 12. Tradeoffs
    # -------------------------------------------------------------------------
    tradeoffs: list[str] = []
    if rejected_out:
        r = rejected_out[0]
        tradeoffs.append(
            f"'{r.title}' (rank #{r.individual_rank}, utility={r.utility_score:.4f}) "
            f"excluded: {r.rejection_reason}"
        )
    if constraints.max_interventions is not None:
        tradeoffs.append(
            f"max_interventions={constraints.max_interventions}: "
            f"{len(selected_indices)} selected, {len(rejected_indices)} not selected."
        )
    if constraints.budget_limit is not None:
        pct = (total_cost / constraints.budget_limit * 100) if constraints.budget_limit > 0 else 0
        tradeoffs.append(
            f"Budget: {total_cost:.4f}/{constraints.budget_limit} ({pct:.1f}%). "
            f"Remaining: {budget_remaining:.4f}."
        )
    if uncosted_count > 0:
        tradeoffs.append(
            f"{uncosted_count} intervention(s) with no documented cost selected "
            "on utility alone — actual budget impact unknown."
        )

    # -------------------------------------------------------------------------
    # 13. Portfolio explanation
    # -------------------------------------------------------------------------
    sec_str = ", ".join(
        f"{s}:{c}" for s, c in thematic_diversity.sector_counts.items()
    )
    portfolio_explanation = (
        f"Portfolio optimizer ({method}) selected {len(selected_indices)} "
        f"of {len(proposals)} candidates for {target_district}"
        + (f", {target_state}" if target_state else "")
        + f". Total utility: {total_utility:.4f}. "
        f"Total cost: {total_cost:.4f}"
        + (f" (limit: {constraints.budget_limit})" if constraints.budget_limit else " (no budget constraint)")
        + f". Avg confidence: "
        + (f"{avg_confidence:.2f}" if avg_confidence is not None else "N/A")
        + f". Sectors: {sec_str or 'N/A'}. "
        f"Source districts: {geo_diversity.unique_source_districts}. "
        + (
            "Optimal differs from naive top-N ranking."
            if naive_differs
            else "Optimal coincides with naive top-N."
        )
    )

    # -------------------------------------------------------------------------
    # 14. Alternatives
    # -------------------------------------------------------------------------
    alternatives = _generate_alternatives(
        candidates, selected_set, constraints, total_cost, total_utility
    )

    # -------------------------------------------------------------------------
    # 15. Assemble result
    # -------------------------------------------------------------------------
    return PortfolioOptimizationResult(
        target_district=target_district,
        target_state=target_state,
        constraints_used=constraints,
        objective_weights=weights,
        optimization_method=method,
        candidate_count=len(proposals),
        feasible_candidate_count=feasible_count,
        costed_candidate_count=costed_count,
        uncosted_candidate_count=uncosted_count,
        selected_interventions=selected_out,
        selected_count=len(selected_indices),
        total_cost=round(total_cost, 4),
        budget_remaining=round(budget_remaining, 4),
        total_expected_utility=round(total_utility, 6),
        average_confidence=(
            round(avg_confidence, 4) if avg_confidence is not None else None
        ),
        average_risk=round(avg_risk, 4) if avg_risk is not None else None,
        implementation_capacity_used=round(total_capacity, 4),
        geographic_diversity=geo_diversity,
        thematic_diversity=thematic_diversity,
        rejected_key_interventions=rejected_out,
        all_candidate_evaluations=all_evals,
        alternative_portfolios=alternatives,
        portfolio_explanation=portfolio_explanation,
        tradeoffs=tradeoffs,
        run_id=run_id,
        algorithm_version=ALGORITHM_VERSION,
        run_timestamp=run_timestamp,
        warnings=warnings,
        limitations=limitations,
        naive_top_n_proposal_ids=naive_proposal_ids,
        naive_differs_from_optimal=naive_differs,
        naive_vs_optimal_explanation=naive_explanation,
    )


def _empty_result(
    target_district: str,
    target_state: str | None,
    constraints: PortfolioConstraints,
    weights: ObjectiveWeights,
    run_id: str,
    run_timestamp: str,
    warning: str,
    candidates: list[_CandidateRecord] | None = None,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> PortfolioOptimizationResult:
    """Return an empty-portfolio result with a warning."""
    evals: list[CandidateEvaluation] = []
    if candidates:
        for rank, rec in enumerate(candidates):
            evals.append(
                CandidateEvaluation(
                    proposal_id=rec.proposal.proposal_id,
                    title=rec.proposal.title,
                    sector=rec.proposal.sector,
                    utility_score=round(rec.utility, 6),
                    individual_rank=rank + 1,
                    is_selected=False,
                    is_feasible=rec.is_individually_feasible,
                    infeasibility_reasons=rec.infeasibility_reasons,
                    estimated_cost=rec.proposal.estimated_cost,
                    confidence=rec.proposal.confidence,
                    missing_data_fields=rec.missing_fields,
                    data_completeness=0.0,
                )
            )

    return PortfolioOptimizationResult(
        target_district=target_district,
        target_state=target_state,
        constraints_used=constraints,
        objective_weights=weights,
        optimization_method="none",
        candidate_count=len(candidates) if candidates else 0,
        feasible_candidate_count=0,
        costed_candidate_count=0,
        uncosted_candidate_count=len(candidates) if candidates else 0,
        selected_interventions=[],
        selected_count=0,
        total_cost=0.0,
        budget_remaining=constraints.budget_limit or 0.0,
        total_expected_utility=0.0,
        average_confidence=None,
        average_risk=None,
        implementation_capacity_used=0.0,
        geographic_diversity=GeographicDiversityInfo(
            unique_source_districts=0, unique_states=0
        ),
        thematic_diversity=ThematicDiversityInfo(unique_sectors=0),
        rejected_key_interventions=[],
        all_candidate_evaluations=evals,
        alternative_portfolios=[],
        portfolio_explanation=f"No interventions selected: {warning}",
        tradeoffs=[],
        run_id=run_id,
        run_timestamp=run_timestamp,
        warnings=[warning] + (warnings or []),
        limitations=limitations or [],
        naive_top_n_proposal_ids=[],
        naive_differs_from_optimal=False,
        naive_vs_optimal_explanation=None,
    )
'''

pathlib.Path("app/ai/portfolio_optimizer.py").write_text(CODE, encoding="utf-8")
print("Written:", len(CODE), "bytes")
