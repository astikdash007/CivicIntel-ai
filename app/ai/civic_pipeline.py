"""
CivicIntel — Unified Production Pipeline Orchestrator

Connects all CivicIntel AI decision-intelligence engines into one end-to-end flow:
    Citizen Complaints / Intake Adapter
    ↓
    Thematic & Hotspot Engine
    ↓
    District Data Fusion Layer (DistrictProfileRepository)
    ↓
    Module 1 Benchmark Discovery (Ideal City Matching Engine)
    ↓
    Unified Priority / Ranking Layer
    ↓
    Policy Proposal Generation (Module 3 / Engine 5)
    ↓
    Portfolio Optimization Engine (Engine 5 CP-SAT)
    ↓
    CivicIntelPipelineResult
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from app.ai.benchmark_intervention_store import BenchmarkInterventionStore
from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.module1 import run_module1
from app.ai.policy_suggestion_engine import generate_policy_suggestions
from app.ai.portfolio_optimizer import (
    ObjectiveWeights,
    PortfolioConstraints,
    optimize_portfolio,
)
from app.ai.thematic_hotspot_engine import extract_themes_and_hotspots
from app.models.complaint import ComplaintRecord
from app.models.pipeline import (
    CivicIntelPipelineResult,
    DataProvenanceRecord,
    PriorityScoreBreakdown,
)

# Sector -> demographic need lookup (IMPLEMENTATION DECISION)
_DEMOGRAPHIC_NEED_BY_SECTOR: dict[str, float] = {
    "health": 1.0,
    "education": 1.0,
    "livelihood": 1.0,
    "agriculture": 0.9,
    "water": 0.85,
    "infrastructure": 0.8,
    "sanitation": 0.8,
    "transport": 0.7,
    "housing": 0.7,
    "environment": 0.65,
}

# Transfer classification -> feasibility score mapping (IMPLEMENTATION DECISION)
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


def _build_pipeline_run_id(district_id: str, timestamp: str) -> str:
    seed = f"{district_id}:{timestamp}:civic_intel_pipeline_v1"
    return f"run-{hashlib.sha256(seed.encode()).hexdigest()[:12]}"


def run_civic_intelligence(
    complaints: list[ComplaintRecord] | None = None,
    target_district_id: str = "Koraput",
    *,
    target_state: str | None = None,
    budget_limit: float | None = 500.0,
    top_k_themes: int = 10,
    top_k_hotspots: int = 10,
    top_k_policies: int = 10,
    max_interventions: int = 5,
    embedding_batch_size: int = 32,
    constraints: PortfolioConstraints | None = None,
    weights: ObjectiveWeights | None = None,
    repository: DistrictProfileRepository | None = None,
) -> CivicIntelPipelineResult:
    """
    Run the unified CivicIntel AI pipeline end-to-end.

    Parameters
    ----------
    complaints : list[ComplaintRecord] | None
        Citizen complaints from Intake layer. If None, demand analysis is skipped.
    target_district_id : str
        District ID (e.g. 'Koraput', '21-0363', 'Nuh') or name.
    target_state : str | None
        State name if applicable.
    budget_limit : float | None
        Budget limit in crore Rs for portfolio optimization.
    top_k_themes : int
        Max thematic clusters to extract.
    top_k_hotspots : int
        Max geographic hotspots to extract.
    top_k_policies : int
        Max policy candidates to generate.
    max_interventions : int
        Max interventions in portfolio.
    embedding_batch_size : int
        Batch size for vector embedding generation.
    constraints : PortfolioConstraints | None
        Portfolio constraints override.
    weights : ObjectiveWeights | None
        Utility weights override.
    repository : DistrictProfileRepository | None
        District repository instance (creates default if None).

    Returns
    -------
    CivicIntelPipelineResult
        Typed end-to-end intelligence result.
    """
    run_timestamp = datetime.now(timezone.utc).isoformat()
    if repository is None:
        repository = DistrictProfileRepository()

    warnings: list[str] = []
    limitations: list[str] = []
    data_coverage_notes: list[str] = []
    provenance_records: list[DataProvenanceRecord] = []

    # -------------------------------------------------------------------------
    # 1. District Profile Lookup & Identity Resolution
    # -------------------------------------------------------------------------
    resolved_profile = None
    district_name: str | None = None
    state_name: str | None = target_state
    district_id_canonical = target_district_id

    # Try resolving via repository by ID
    try:
        resolved_profile = repository.get_profile(target_district_id)
        district_name = resolved_profile.city.name
        state_name = resolved_profile.city.state
        district_id_canonical = resolved_profile.city.city_id
    except KeyError:
        # Try searching by district name in repository
        matched_id = None
        target_norm = target_district_id.strip().lower()
        for d_id in repository.district_ids():
            row = repository.get_row(d_id)
            d_name = str(row.get("District", "")).strip().lower()
            if d_name == target_norm or target_norm in d_name or d_name in target_norm:
                matched_id = d_id
                break

        if matched_id:
            resolved_profile = repository.get_profile(matched_id)
            district_name = resolved_profile.city.name
            state_name = resolved_profile.city.state
            district_id_canonical = resolved_profile.city.city_id
        else:
            district_name = None
            state_name = target_state

    run_id = _build_pipeline_run_id(district_id_canonical, run_timestamp)

    # -------------------------------------------------------------------------
    # 2. Intake Summary & Data Adapter
    # -------------------------------------------------------------------------
    intake_summary: dict[str, Any] = {
        "complaints_supplied": complaints is not None and len(complaints) > 0,
        "total_complaints": len(complaints) if complaints else 0,
        "adapter_status": "connected" if complaints is not None else "no_input",
    }

    thematic_dict: dict[str, Any] | None = None
    demand_strength = 0.0
    urgency_avg = 0.5  # Neutral default

    if complaints and len(complaints) > 0:
        with_coords = sum(
            1 for c in complaints if c.latitude is not None and c.longitude is not None
        )
        with_urgency = sum(1 for c in complaints if c.urgency is not None)
        states_rep = list(set(c.state for c in complaints if c.state))

        intake_summary.update(
            {
                "records_with_coordinates": with_coords,
                "records_with_urgency": with_urgency,
                "states_represented": states_rep,
            }
        )

        try:
            # FIX 2: Invoke extract_themes_and_hotspots with its exact signature
            thematic_res = extract_themes_and_hotspots(
                complaints,
                embedding_batch_size=embedding_batch_size,
            )
            thematic_dict = thematic_res.model_dump()

            if thematic_dict.get("themes"):
                thematic_dict["themes"] = thematic_dict["themes"][:top_k_themes]
            if thematic_dict.get("hotspots"):
                thematic_dict["hotspots"] = thematic_dict["hotspots"][:top_k_hotspots]

            if thematic_res.themes:
                demand_strength = min(1.0, max(0.1, len(complaints) / 10.0))

            if with_urgency > 0:
                urgencies = [c.urgency for c in complaints if c.urgency is not None]
                urgency_avg = sum(urgencies) / len(urgencies)

        except Exception as exc:
            warnings.append(f"Thematic & Hotspot Engine error: {exc}")
    else:
        data_coverage_notes.append(
            f"No citizen complaint demand data available for '{district_name or target_district_id}'. Showing district profile, benchmark discovery, and policy analysis."
        )

    # -------------------------------------------------------------------------
    # Graceful handling for Unknown / Unresolved District (FIX 3 & FIX 4)
    # -------------------------------------------------------------------------
    if resolved_profile is None:
        warnings.append(
            f"Target district '{target_district_id}' not found in 781-district Census repository."
        )
        limitations.append(
            "Skipping downstream benchmark discovery, policy suggestion, and portfolio optimization because target district profile is not available."
        )

        demand_summary_unknown: dict[str, Any] = {
            "district_id": target_district_id,
            "district_name": None,
            "state": target_state,
            "total_complaints": len(complaints) if complaints else 0,
            "demand_strength_score": round(demand_strength, 4),
            "average_urgency": round(urgency_avg, 4),
            "population_adjusted_demand_per_100k": None,
            "demand_data_status": (
                "observed_complaints"
                if complaints and len(complaints) > 0
                else "no_complaints_available"
            ),
        }

        return CivicIntelPipelineResult(
            run_id=run_id,
            run_timestamp=run_timestamp,
            target_district_id=target_district_id,
            target_district_name=None,
            target_state=target_state,
            intake_summary=intake_summary,
            thematic_result=thematic_dict,
            demand_summary=demand_summary_unknown,
            district_profile=None,
            benchmark_result=None,
            priority_ranking=[],
            policy_proposals=[],
            portfolio=None,
            provenance=provenance_records,
            data_coverage_notes=data_coverage_notes,
            warnings=warnings,
            limitations=limitations,
        )

    # -------------------------------------------------------------------------
    # 3. Data Fusion Layer (District Profile + Demand Metrics)
    # -------------------------------------------------------------------------
    pop_val = resolved_profile.population
    lit_val = resolved_profile.literacy_rate
    terrain_val = resolved_profile.terrain
    climate_val = resolved_profile.climate

    district_profile_payload: dict[str, Any] = {
        "district_id": resolved_profile.city.city_id,
        "name": resolved_profile.city.name,
        "state": resolved_profile.city.state,
        "population": pop_val,
        "literacy_rate": lit_val,
        "terrain": terrain_val,
        "climate": climate_val,
        "primary_occupations": resolved_profile.primary_occupations,
        "natural_resources": resolved_profile.natural_resources,
        "cultural_profile": resolved_profile.cultural_profile,
        "infrastructure_index": resolved_profile.infrastructure_index,
        "health_index": resolved_profile.health_index,
        "education_index": resolved_profile.education_index,
        "development_indicators": resolved_profile.development_indicators,
        "source_metadata": resolved_profile.source_metadata,
    }

    # Record provenance for key demographic indicators
    provenance_records.extend(
        [
            DataProvenanceRecord(
                field_name="population",
                value=pop_val,
                source="Census 2011 Reconciled",
                year=2011,
                unit="persons",
                status="observed" if pop_val is not None else "missing",
            ),
            DataProvenanceRecord(
                field_name="literacy_rate",
                value=lit_val,
                source="Census 2011 Reconciled",
                year=2011,
                unit="percent",
                status="observed" if lit_val is not None else "missing",
            ),
            DataProvenanceRecord(
                field_name="terrain",
                value=terrain_val,
                source="District Geography Master",
                status="observed" if terrain_val is not None else "missing",
            ),
            DataProvenanceRecord(
                field_name="climate",
                value=climate_val,
                source="District Geography Master",
                status="observed" if climate_val is not None else "missing",
            ),
        ]
    )

    # Demand summary
    pop_adj_demand = None
    if pop_val and complaints:
        pop_adj_demand = round((len(complaints) / pop_val) * 100_000, 2)

    demand_summary: dict[str, Any] = {
        "district_id": district_id_canonical,
        "district_name": district_name,
        "state": state_name,
        "total_complaints": len(complaints) if complaints else 0,
        "demand_strength_score": round(demand_strength, 4),
        "average_urgency": round(urgency_avg, 4),
        "population_adjusted_demand_per_100k": pop_adj_demand,
        "demand_data_status": (
            "observed_complaints"
            if complaints and len(complaints) > 0
            else "no_complaints_available"
        ),
    }

    # -------------------------------------------------------------------------
    # 4. Module 1 Benchmark Discovery Integration
    # -------------------------------------------------------------------------
    benchmark_payload: dict[str, Any] | None = None
    try:
        m1_res = run_module1(district_name, state_name)
        benchmark_payload = m1_res.model_dump()

        # Add benchmark provenance record
        if m1_res.selected_benchmark:
            provenance_records.append(
                DataProvenanceRecord(
                    field_name="ideal_city_benchmark",
                    value=m1_res.selected_benchmark.benchmark_name,
                    source="Module 1 Ideal City Matching Engine",
                    unit="benchmark_district",
                    status="derived",
                )
            )
    except Exception as exc:
        warnings.append(f"Module 1 Benchmark Discovery error: {exc}")

    # -------------------------------------------------------------------------
    # 5. Policy Candidates Integration (Module 3 / Engine 5)
    # -------------------------------------------------------------------------
    intervention_store = BenchmarkInterventionStore()
    try:
        interventions = intervention_store.load()
    except Exception:
        interventions = []

    proposals = generate_policy_suggestions(
        district_id_canonical,
        repository,
        interventions,
        top_k_benchmarks=5,
        max_proposals=top_k_policies,
    )

    # -------------------------------------------------------------------------
    # 6. Unified Priority / Ranking Layer
    # -------------------------------------------------------------------------
    priority_breakdowns: list[PriorityScoreBreakdown] = []
    ranked_proposals: list[dict[str, Any]] = []

    for prop in proposals:
        dem_need = _DEMOGRAPHIC_NEED_BY_SECTOR.get((prop.sector or "").lower(), 0.5)
        feas = _CLASSIFICATION_FEASIBILITY.get(
            (prop.classification or "").lower(), 0.5
        )
        conf = prop.confidence if prop.confidence is not None else 0.5

        # Formula (IMPLEMENTATION DECISION documented)
        p_score = (
            0.30 * demand_strength
            + 0.20 * urgency_avg
            + 0.15 * dem_need
            + 0.15 * conf
            + 0.20 * feas
        )
        p_score = max(0.0, min(1.0, round(p_score, 4)))

        breakdown = PriorityScoreBreakdown(
            proposal_id=prop.proposal_id,
            title=prop.title,
            sector=prop.sector,
            priority_score=p_score,
            demand_strength=round(demand_strength, 4),
            urgency_score=round(urgency_avg, 4),
            demographic_need=dem_need,
            confidence=conf,
            feasibility_score=feas,
            score_components={
                "demand_weight_0.30": round(0.30 * demand_strength, 4),
                "urgency_weight_0.20": round(0.20 * urgency_avg, 4),
                "demographic_need_weight_0.15": round(0.15 * dem_need, 4),
                "confidence_weight_0.15": round(0.15 * conf, 4),
                "feasibility_weight_0.20": round(0.20 * feas, 4),
            },
        )
        priority_breakdowns.append(breakdown)

        prop_dict = prop.model_dump()
        prop_dict["priority_score"] = p_score
        ranked_proposals.append(prop_dict)

    # Sort by priority score descending
    sorted_pairs = sorted(
        zip(priority_breakdowns, ranked_proposals),
        key=lambda x: x[0].priority_score,
        reverse=True,
    )
    priority_breakdowns = [p for p, _ in sorted_pairs]
    ranked_proposals = [r for _, r in sorted_pairs]

    # -------------------------------------------------------------------------
    # 7. Portfolio Optimization Integration (Engine 5)
    # -------------------------------------------------------------------------
    portfolio_payload: dict[str, Any] | None = None
    if proposals:
        if constraints is None:
            constraints = PortfolioConstraints(
                budget_limit=budget_limit,
                max_interventions=max_interventions,
            )
        else:
            if budget_limit is not None and constraints.budget_limit is None:
                constraints.budget_limit = budget_limit
            if max_interventions is not None and constraints.max_interventions is None:
                constraints.max_interventions = max_interventions

        try:
            opt_res = optimize_portfolio(
                proposals,
                district_name,
                state_name,
                constraints=constraints,
                weights=weights,
            )
            portfolio_payload = opt_res.model_dump()
        except Exception as exc:
            warnings.append(f"Portfolio Optimization error: {exc}")

    # Limitations & Coverage
    limitations.extend(
        [
            "Demographic indicators are based on Census 2011 reconciled dataset.",
            "Real citizen complaint dataset (iChangeMyCity) is currently Bangalore/ward-focused.",
            "Policy proposal costs and impact models use documented benchmark evidence where available.",
        ]
    )

    return CivicIntelPipelineResult(
        run_id=run_id,
        run_timestamp=run_timestamp,
        target_district_id=district_id_canonical,
        target_district_name=district_name,
        target_state=state_name,
        intake_summary=intake_summary,
        thematic_result=thematic_dict,
        demand_summary=demand_summary,
        district_profile=district_profile_payload,
        benchmark_result=benchmark_payload,
        priority_ranking=priority_breakdowns,
        policy_proposals=ranked_proposals,
        portfolio=portfolio_payload,
        provenance=provenance_records,
        data_coverage_notes=data_coverage_notes,
        warnings=warnings,
        limitations=limitations,
    )
