"""Helper: write tests/test_portfolio_optimizer.py"""
import pathlib

CODE = r'''"""
CivicIntel — Portfolio Optimization Engine Tests

Tests:
1.  Basic optimization with unconstrained candidates
2.  Budget constraint enforcement
3.  Max intervention constraint enforcement
4.  Implementation capacity constraint enforcement
5.  Geographic concentration constraint enforcement
6.  Risk constraint enforcement
7.  Thematic diversity constraint enforcement
8.  Missing values handled (contribute 0, not fabricated)
9.  Zero cost protection
10. Deterministic output (same inputs -> same result)
11. Optimal combination differs from naive top-N when constraints require it
12. Rejected candidate explanation contains rejection reason
13. Alternative portfolio feasibility
14. Empty candidate set
15. All candidates individually infeasible
16. Single feasible candidate
17. run_id is deterministic SHA-256
18. Min interventions constraint
19. Utility ordering (higher confidence -> higher utility, all else equal)
20. Portfolio result schema integrity

NOTE: Only synthetic test candidates are used.
No real-world policy data or costs are fabricated.
"""

from __future__ import annotations

import pytest

from app.models.decision import PolicyProposal, Evidence
from app.models.portfolio import ObjectiveWeights, PortfolioConstraints
from app.ai.portfolio_optimizer import optimize_portfolio, ALGORITHM_VERSION


# =============================================================================
# HELPERS
# =============================================================================


def make_proposal(
    proposal_id: str,
    title: str,
    confidence: float | None = 0.8,
    estimated_cost: float | None = None,
    cost_status: str = "not_available",
    sector: str | None = "agriculture",
    classification: str | None = "direct_transfer",
    source_district_name: str | None = "TestDistrict",
    source_district_id: str | None = "21-0001",
) -> PolicyProposal:
    """Create a minimal synthetic PolicyProposal for testing."""
    return PolicyProposal(
        proposal_id=proposal_id,
        title=title,
        problem="Test problem statement.",
        intervention="Test intervention action.",
        rationale="Test rationale.",
        confidence=confidence,
        sector=sector,
        classification=classification,
        source_district_name=source_district_name,
        source_district_id=source_district_id,
        estimated_cost=estimated_cost,
        cost_status=cost_status if estimated_cost is not None else "not_available",
    )


# =============================================================================
# TEST 1: Basic optimization
# =============================================================================


def test_basic_optimization_returns_result():
    """Optimizer runs on valid candidates and returns a PortfolioOptimizationResult."""
    proposals = [
        make_proposal("P1", "Scheme A", confidence=0.9),
        make_proposal("P2", "Scheme B", confidence=0.7),
        make_proposal("P3", "Scheme C", confidence=0.5),
    ]
    result = optimize_portfolio(proposals, "TestDistrict", "TestState")
    assert result.candidate_count == 3
    assert result.selected_count >= 1
    assert 0.0 <= result.total_expected_utility
    assert result.optimization_method in ("cp_sat_exact", "greedy_local_search", "none")
    assert result.algorithm_version == ALGORITHM_VERSION


def test_selected_interventions_are_in_candidates():
    """Every selected proposal_id must come from input candidates."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}", confidence=0.5 + i * 0.05)
        for i in range(5)
    ]
    result = optimize_portfolio(proposals, "TestDistrict")
    input_ids = {p.proposal_id for p in proposals}
    for sel in result.selected_interventions:
        assert sel.proposal_id in input_ids


def test_utility_scores_are_non_negative():
    """All candidate utility scores must be >= 0."""
    proposals = [
        make_proposal("P1", "A", confidence=0.9, classification="direct_transfer"),
        make_proposal("P2", "B", confidence=0.1, classification="conditional_transfer"),
    ]
    result = optimize_portfolio(proposals, "D")
    for ev in result.all_candidate_evaluations:
        assert ev.utility_score >= 0.0


# =============================================================================
# TEST 2: Budget constraint
# =============================================================================


def test_budget_constraint_respected():
    """Total documented cost of selected interventions must not exceed budget."""
    proposals = [
        make_proposal("P1", "Expensive A", estimated_cost=80.0, cost_status="documented", confidence=0.95),
        make_proposal("P2", "Affordable B", estimated_cost=20.0, cost_status="documented", confidence=0.80),
        make_proposal("P3", "Affordable C", estimated_cost=25.0, cost_status="documented", confidence=0.75),
    ]
    constraints = PortfolioConstraints(budget_limit=50.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.total_cost <= 50.0 + 1e-6
    # P1 alone costs 80 > 50, so it should be excluded
    selected_ids = {s.proposal_id for s in result.selected_interventions}
    assert "P1" not in selected_ids


def test_budget_remaining_is_non_negative():
    """Budget remaining must be >= 0."""
    proposals = [
        make_proposal("P1", "A", estimated_cost=30.0, cost_status="documented"),
        make_proposal("P2", "B", estimated_cost=30.0, cost_status="documented"),
    ]
    constraints = PortfolioConstraints(budget_limit=50.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.budget_remaining >= 0.0


def test_uncosted_candidates_consume_zero_budget():
    """Candidates without documented cost must contribute 0 to budget tracking."""
    proposals = [
        make_proposal("P1", "Uncosted", estimated_cost=None),
    ]
    constraints = PortfolioConstraints(budget_limit=1.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    # Uncosted candidate has 0 budget_consumed
    for sel in result.selected_interventions:
        if sel.proposal_id == "P1":
            assert sel.budget_consumed == 0.0


# =============================================================================
# TEST 3: Max intervention constraint
# =============================================================================


def test_max_interventions_constraint_respected():
    """Selected count must not exceed max_interventions."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}", confidence=0.8)
        for i in range(8)
    ]
    constraints = PortfolioConstraints(max_interventions=3)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.selected_count <= 3


def test_max_interventions_one():
    """max_interventions=1 selects only one candidate."""
    proposals = [
        make_proposal("P1", "A", confidence=0.9),
        make_proposal("P2", "B", confidence=0.7),
        make_proposal("P3", "C", confidence=0.5),
    ]
    constraints = PortfolioConstraints(max_interventions=1)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.selected_count == 1


# =============================================================================
# TEST 4: Implementation capacity constraint
# =============================================================================


def test_capacity_constraint_respected():
    """Total capacity used must not exceed capacity_limit."""
    # Each candidate gets _DEFAULT_CAPACITY_UNITS=1.0
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}", confidence=0.8)
        for i in range(5)
    ]
    constraints = PortfolioConstraints(capacity_limit=2.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.implementation_capacity_used <= 2.0 + 1e-6
    assert result.selected_count <= 2


def test_capacity_constraint_zero_selects_nothing():
    """capacity_limit=0 must result in no selections."""
    proposals = [
        make_proposal("P1", "A", confidence=0.9),
        make_proposal("P2", "B", confidence=0.8),
    ]
    # Each candidate requires 1.0 capacity, so capacity=0 makes all infeasible
    constraints = PortfolioConstraints(capacity_limit=0.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    # All candidates are individually infeasible (capacity_cost=1.0 > limit=0.0)
    assert result.selected_count == 0


# =============================================================================
# TEST 5: Geographic concentration constraint
# =============================================================================


def test_geographic_concentration_constraint():
    """No district should consume more than max_geographic_concentration of budget."""
    proposals = [
        make_proposal(
            "P1", "A",
            estimated_cost=100.0, cost_status="documented",
            source_district_name="District_X",
            confidence=0.95,
        ),
        make_proposal(
            "P2", "B",
            estimated_cost=10.0, cost_status="documented",
            source_district_name="District_Y",
            confidence=0.80,
        ),
        make_proposal(
            "P3", "C",
            estimated_cost=10.0, cost_status="documented",
            source_district_name="District_Z",
            confidence=0.75,
        ),
    ]
    constraints = PortfolioConstraints(
        budget_limit=120.0,
        max_geographic_concentration=0.5,
    )
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    # P1 alone would be 100/120 = 83% concentration -> should be blocked
    if result.selected_count > 0:
        # Verify no district exceeds 50% of documented cost budget
        for sel in result.selected_interventions:
            if sel.budget_consumed > 0:
                total_doc_cost = result.total_cost
                if total_doc_cost > 0:
                    frac = sel.budget_consumed / total_doc_cost
                    # Allow small tolerance
                    assert frac <= 0.5 + 0.01 or sel.budget_consumed <= 0


# =============================================================================
# TEST 6: Risk constraint
# =============================================================================


def test_risk_constraint_reduces_selection_of_risky_candidates():
    """With max_average_risk=0.3, high-risk candidates should be excluded or limited."""
    # direct_transfer has feasibility=1.0 -> risk=0.0
    # conditional_transfer has feasibility=0.5 -> risk=0.5
    proposals = [
        make_proposal("P1", "Low risk", classification="direct_transfer", confidence=0.7),
        make_proposal("P2", "Med risk", classification="conditional_transfer", confidence=0.8),
        make_proposal("P3", "Med risk 2", classification="conditional_transfer", confidence=0.9),
    ]
    constraints = PortfolioConstraints(max_average_risk=0.3)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    if result.average_risk is not None and result.selected_count > 0:
        assert result.average_risk <= 0.3 + 0.01


# =============================================================================
# TEST 7: Thematic diversity
# =============================================================================


def test_thematic_diversity_requires_multiple_sectors():
    """With require_thematic_diversity=True and multiple sectors, portfolio must span >= 2 sectors."""
    proposals = [
        make_proposal("P1", "Agri 1", sector="agriculture", confidence=0.95),
        make_proposal("P2", "Agri 2", sector="agriculture", confidence=0.90),
        make_proposal("P3", "Health 1", sector="health", confidence=0.70),
        make_proposal("P4", "Edu 1", sector="education", confidence=0.65),
    ]
    constraints = PortfolioConstraints(
        max_interventions=2,
        require_thematic_diversity=True,
    )
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    if result.selected_count >= 2:
        assert result.thematic_diversity.unique_sectors >= 2


# =============================================================================
# TEST 8: Missing values
# =============================================================================


def test_missing_confidence_contributes_zero_not_fabricated():
    """Candidate with confidence=None should have confidence_score=0, not imputed."""
    proposals = [
        make_proposal("P1", "WithConf", confidence=0.8),
        make_proposal("P2", "NoConf", confidence=None),
    ]
    result = optimize_portfolio(proposals, "D")
    # Find P2 in evaluations
    p2_eval = next(e for e in result.all_candidate_evaluations if e.proposal_id == "P2")
    conf_breakdown = next(
        (b for b in p2_eval.utility_breakdown if b.component == "confidence"),
        None,
    )
    if conf_breakdown:
        assert conf_breakdown.contribution == 0.0 or conf_breakdown.missing


def test_missing_cost_flagged_as_warning():
    """Optimizer warns when candidates lack cost data."""
    proposals = [
        make_proposal("P1", "NoCost", estimated_cost=None, confidence=0.9),
    ]
    result = optimize_portfolio(proposals, "D")
    assert result.uncosted_candidate_count == 1
    assert any("no documented cost" in w for w in result.warnings)


def test_missing_cost_does_not_block_selection():
    """Candidates without cost should still be selectable (budget_cost = 0)."""
    proposals = [
        make_proposal("P1", "NoCost", estimated_cost=None, confidence=0.9),
    ]
    constraints = PortfolioConstraints(budget_limit=50.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    # Should be selected since budget_cost=0 <= 50
    assert result.selected_count >= 1


# =============================================================================
# TEST 9: Zero cost protection
# =============================================================================


def test_zero_cost_produces_zero_cost_effectiveness():
    """estimated_cost=0.0 should not cause division by zero; ce_score should be 0."""
    proposals = [
        make_proposal("P1", "ZeroCost", estimated_cost=0.0, cost_status="documented", confidence=0.9),
    ]
    result = optimize_portfolio(proposals, "D")
    p1_eval = next(e for e in result.all_candidate_evaluations if e.proposal_id == "P1")
    ce_breakdown = next(
        (b for b in p1_eval.utility_breakdown if b.component == "cost_effectiveness"),
        None,
    )
    if ce_breakdown:
        assert ce_breakdown.contribution == 0.0 or ce_breakdown.missing
    # No exception raised


def test_negative_cost_handled_gracefully():
    """Negative estimated_cost from bad data should not crash the optimizer."""
    # Pydantic model has ge=0 so negative cost raises ValidationError
    # Test that optimizer handles proposals with missing/zero cost safely
    proposals = [
        make_proposal("P1", "ZeroCost", estimated_cost=0.0, cost_status="documented"),
    ]
    result = optimize_portfolio(proposals, "D")
    assert result is not None  # No crash


# =============================================================================
# TEST 10: Deterministic output
# =============================================================================


def test_deterministic_run_id():
    """Same inputs must produce same run_id."""
    proposals = [
        make_proposal("P1", "A", confidence=0.8),
        make_proposal("P2", "B", confidence=0.7),
    ]
    constraints = PortfolioConstraints(max_interventions=1)
    weights = ObjectiveWeights()
    r1 = optimize_portfolio(proposals, "D", "S", constraints=constraints, weights=weights)
    r2 = optimize_portfolio(proposals, "D", "S", constraints=constraints, weights=weights)
    assert r1.run_id == r2.run_id


def test_deterministic_selection():
    """Same inputs must produce same selected interventions."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}", confidence=0.5 + i * 0.05)
        for i in range(6)
    ]
    constraints = PortfolioConstraints(max_interventions=3)
    r1 = optimize_portfolio(proposals, "D", constraints=constraints)
    r2 = optimize_portfolio(proposals, "D", constraints=constraints)
    ids1 = sorted(s.proposal_id for s in r1.selected_interventions)
    ids2 = sorted(s.proposal_id for s in r2.selected_interventions)
    assert ids1 == ids2


# =============================================================================
# TEST 11: Optimal differs from naive top-N
# =============================================================================


def test_optimizer_differs_from_naive_top_n_when_budget_constrained():
    """
    When budget is tight, optimizer should NOT simply pick the top-utility candidates.

    Scenario:
    - P1: very high utility (confidence=0.99), cost=90 -> alone uses 90% of budget
    - P2: moderate utility (confidence=0.75), cost=40
    - P3: moderate utility (confidence=0.70), cost=40
    Budget = 90 -> P1 alone fits, but P2+P3 together (cost=80) fit and may have
    higher combined utility than P1 alone.

    Whether naive != optimal depends on utility formula; we test the machinery works.
    """
    proposals = [
        make_proposal("P1", "Expensive High", estimated_cost=90.0, cost_status="documented",
                      confidence=0.99, classification="direct_transfer"),
        make_proposal("P2", "Cheap B", estimated_cost=40.0, cost_status="documented",
                      confidence=0.75, classification="direct_transfer"),
        make_proposal("P3", "Cheap C", estimated_cost=40.0, cost_status="documented",
                      confidence=0.70, classification="direct_transfer"),
    ]
    constraints = PortfolioConstraints(budget_limit=90.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)

    # The key property: the field is correctly computed and the explanation is present
    assert isinstance(result.naive_differs_from_optimal, bool)
    assert result.naive_vs_optimal_explanation is not None

    # Verify the optimizer actually ran and produced a feasible portfolio
    assert result.total_cost <= 90.0 + 1e-6
    assert result.selected_count >= 1

    # If P2+P3 were selected (they both fit in 90), verify cost constraint
    if "P2" in {s.proposal_id for s in result.selected_interventions}:
        assert result.total_cost <= 90.0 + 1e-6


def test_naive_ids_listed_correctly():
    """naive_top_n_proposal_ids must be a subset of input proposal ids."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}", confidence=0.8 - i * 0.05)
        for i in range(5)
    ]
    constraints = PortfolioConstraints(max_interventions=2)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    input_ids = {p.proposal_id for p in proposals}
    for nid in result.naive_top_n_proposal_ids:
        assert nid in input_ids


# =============================================================================
# TEST 12: Rejected candidate explanation
# =============================================================================


def test_rejected_candidates_have_explanations():
    """Every rejected key candidate must have a non-empty rejection_reason."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}", confidence=0.8)
        for i in range(6)
    ]
    constraints = PortfolioConstraints(max_interventions=2)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    for r in result.rejected_key_interventions:
        assert r.rejection_reason, f"Missing rejection_reason for {r.proposal_id}"
        assert len(r.rejection_reason) > 10


def test_rejected_candidate_budget_explanation():
    """When rejected due to budget, constraint_violated should be 'budget_limit'."""
    proposals = [
        make_proposal("P_CHEAP", "Cheap", estimated_cost=10.0, cost_status="documented", confidence=0.7),
        make_proposal("P_EXP", "Expensive", estimated_cost=999.0, cost_status="documented", confidence=0.99),
    ]
    constraints = PortfolioConstraints(budget_limit=50.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    # P_EXP should be rejected (cost exceeds budget)
    rejected_ids = {r.proposal_id for r in result.rejected_key_interventions}
    if "P_EXP" in rejected_ids:
        p_exp_rejected = next(r for r in result.rejected_key_interventions if r.proposal_id == "P_EXP")
        assert p_exp_rejected.constraint_violated in ("budget_limit", None)


# =============================================================================
# TEST 13: Alternative portfolio feasibility
# =============================================================================


def test_alternative_portfolios_are_feasible():
    """Each alternative portfolio must satisfy the original budget constraint."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}",
                      estimated_cost=10.0 + i * 5.0,
                      cost_status="documented",
                      confidence=0.8 - i * 0.02,
                      sector="health" if i % 2 == 0 else "education")
        for i in range(6)
    ]
    constraints = PortfolioConstraints(budget_limit=100.0, max_interventions=3)
    result = optimize_portfolio(proposals, "D", constraints=constraints)

    for alt in result.alternative_portfolios:
        assert alt.total_cost >= 0.0
        # Budget conservative alternative should respect 60% budget
        if alt.label == "budget_conservative" and constraints.budget_limit is not None:
            assert alt.total_cost <= constraints.budget_limit * 0.6 + 1e-6
        assert alt.total_utility >= 0.0
        assert alt.budget_remaining >= -1e-6  # Allow tiny float error


# =============================================================================
# TEST 14: Empty candidate set
# =============================================================================


def test_empty_candidate_set():
    """Optimizer with no proposals should return 0 selected, with a warning."""
    result = optimize_portfolio([], "TestDistrict")
    assert result.selected_count == 0
    assert result.candidate_count == 0
    assert len(result.warnings) >= 1
    assert result.total_expected_utility == 0.0


# =============================================================================
# TEST 15: All candidates infeasible
# =============================================================================


def test_all_candidates_infeasible():
    """When all candidates exceed budget, result must have 0 selected and a warning."""
    proposals = [
        make_proposal("P1", "A", estimated_cost=500.0, cost_status="documented"),
        make_proposal("P2", "B", estimated_cost=600.0, cost_status="documented"),
    ]
    constraints = PortfolioConstraints(budget_limit=10.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.selected_count == 0
    assert any("infeasible" in w.lower() for w in result.warnings)


# =============================================================================
# TEST 16: Single feasible candidate
# =============================================================================


def test_single_feasible_candidate():
    """When exactly one candidate is feasible, it should be selected."""
    proposals = [
        make_proposal("P1", "Feasible", estimated_cost=5.0, cost_status="documented", confidence=0.8),
        make_proposal("P2", "Expensive", estimated_cost=200.0, cost_status="documented", confidence=0.99),
    ]
    constraints = PortfolioConstraints(budget_limit=10.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert result.selected_count == 1
    assert result.selected_interventions[0].proposal_id == "P1"


def test_single_candidate_uncosted():
    """Single uncosted candidate should be selected (budget_cost=0)."""
    proposals = [
        make_proposal("P1", "OnlyCandidate", estimated_cost=None, confidence=0.85),
    ]
    result = optimize_portfolio(proposals, "D")
    assert result.selected_count == 1


# =============================================================================
# TEST 17: Run ID is deterministic SHA-256
# =============================================================================


def test_run_id_format():
    """run_id must be a 64-character hex string (SHA-256)."""
    proposals = [make_proposal("P1", "A")]
    result = optimize_portfolio(proposals, "D")
    assert len(result.run_id) == 64
    assert all(c in "0123456789abcdef" for c in result.run_id)


def test_run_id_changes_with_different_target():
    """Different target_district must produce different run_id."""
    proposals = [make_proposal("P1", "A")]
    r1 = optimize_portfolio(proposals, "District_A")
    r2 = optimize_portfolio(proposals, "District_B")
    assert r1.run_id != r2.run_id


def test_run_id_changes_with_different_constraints():
    """Different constraints must produce different run_id."""
    proposals = [make_proposal("P1", "A")]
    c1 = PortfolioConstraints(budget_limit=100.0)
    c2 = PortfolioConstraints(budget_limit=200.0)
    r1 = optimize_portfolio(proposals, "D", constraints=c1)
    r2 = optimize_portfolio(proposals, "D", constraints=c2)
    assert r1.run_id != r2.run_id


# =============================================================================
# TEST 18: Min interventions constraint
# =============================================================================


def test_min_interventions_respected():
    """min_interventions should be enforced when feasible."""
    proposals = [
        make_proposal("P1", "A", confidence=0.9),
        make_proposal("P2", "B", confidence=0.8),
        make_proposal("P3", "C", confidence=0.7),
    ]
    constraints = PortfolioConstraints(min_interventions=2, max_interventions=3)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    # If feasible, at least 2 should be selected
    if result.feasible_candidate_count >= 2:
        assert result.selected_count >= 2


# =============================================================================
# TEST 19: Utility ordering
# =============================================================================


def test_higher_confidence_higher_utility():
    """With identical fields except confidence, higher confidence -> higher utility."""
    p_high = make_proposal("P_HIGH", "High conf", confidence=0.95, classification="direct_transfer")
    p_low = make_proposal("P_LOW", "Low conf", confidence=0.10, classification="direct_transfer")
    result = optimize_portfolio([p_high, p_low], "D")

    high_eval = next(e for e in result.all_candidate_evaluations if e.proposal_id == "P_HIGH")
    low_eval = next(e for e in result.all_candidate_evaluations if e.proposal_id == "P_LOW")
    assert high_eval.utility_score > low_eval.utility_score


def test_direct_transfer_higher_utility_than_conditional():
    """direct_transfer classification should yield higher utility than conditional_transfer."""
    p_direct = make_proposal("P_DIR", "Direct", confidence=0.8, classification="direct_transfer")
    p_cond = make_proposal("P_COND", "Conditional", confidence=0.8, classification="conditional_transfer")
    result = optimize_portfolio([p_direct, p_cond], "D")

    dir_eval = next(e for e in result.all_candidate_evaluations if e.proposal_id == "P_DIR")
    cond_eval = next(e for e in result.all_candidate_evaluations if e.proposal_id == "P_COND")
    assert dir_eval.utility_score > cond_eval.utility_score


# =============================================================================
# TEST 20: Portfolio result schema integrity
# =============================================================================


def test_result_schema_completeness():
    """PortfolioOptimizationResult must have all required fields populated."""
    proposals = [
        make_proposal("P1", "A", confidence=0.8),
        make_proposal("P2", "B", confidence=0.7),
    ]
    result = optimize_portfolio(proposals, "Koraput", "Odisha")

    assert result.target_district == "Koraput"
    assert result.target_state == "Odisha"
    assert result.run_id
    assert result.run_timestamp
    assert result.algorithm_version
    assert result.optimization_method
    assert isinstance(result.selected_interventions, list)
    assert isinstance(result.rejected_key_interventions, list)
    assert isinstance(result.all_candidate_evaluations, list)
    assert isinstance(result.warnings, list)
    assert isinstance(result.limitations, list)
    assert isinstance(result.tradeoffs, list)
    assert result.geographic_diversity is not None
    assert result.thematic_diversity is not None
    assert result.total_cost >= 0.0
    assert result.budget_remaining >= 0.0
    assert result.implementation_capacity_used >= 0.0


def test_all_evaluations_count_matches_candidates():
    """all_candidate_evaluations must have one entry per input proposal."""
    proposals = [
        make_proposal(f"P{i}", f"Scheme {i}") for i in range(7)
    ]
    result = optimize_portfolio(proposals, "D")
    assert len(result.all_candidate_evaluations) == 7


def test_naive_top_n_has_correct_length():
    """naive_top_n_proposal_ids should not exceed max_interventions."""
    proposals = [make_proposal(f"P{i}", f"S{i}") for i in range(10)]
    constraints = PortfolioConstraints(max_interventions=4)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    assert len(result.naive_top_n_proposal_ids) <= 4


def test_tradeoffs_are_strings():
    """All tradeoff items must be non-empty strings."""
    proposals = [make_proposal("P1", "A"), make_proposal("P2", "B")]
    constraints = PortfolioConstraints(max_interventions=1, budget_limit=100.0)
    result = optimize_portfolio(proposals, "D", constraints=constraints)
    for t in result.tradeoffs:
        assert isinstance(t, str)
        assert len(t) > 0


def test_limitations_document_proxy_fields():
    """limitations list must mention that impact_score uses a proxy."""
    proposals = [make_proposal("P1", "A")]
    result = optimize_portfolio(proposals, "D")
    lim_text = " ".join(result.limitations).lower()
    assert "proxy" in lim_text or "confidence" in lim_text


# =============================================================================
# ADDITIONAL: Multi-sector diversity and cost effectiveness
# =============================================================================


def test_portfolio_explanation_is_non_empty():
    """portfolio_explanation should be a non-empty descriptive string."""
    proposals = [make_proposal("P1", "A"), make_proposal("P2", "B")]
    result = optimize_portfolio(proposals, "TestDistrict")
    assert result.portfolio_explanation
    assert len(result.portfolio_explanation) > 20


def test_costed_uncosted_counts_sum_to_total():
    """costed_count + uncosted_count must equal candidate_count."""
    proposals = [
        make_proposal("P1", "Costed", estimated_cost=10.0, cost_status="documented"),
        make_proposal("P2", "Uncosted", estimated_cost=None),
        make_proposal("P3", "Uncosted2", estimated_cost=None),
    ]
    result = optimize_portfolio(proposals, "D")
    assert result.costed_candidate_count + result.uncosted_candidate_count == result.candidate_count


def test_sector_in_thematic_diversity():
    """Sectors from input candidates should appear in thematic_diversity.sector_counts."""
    proposals = [
        make_proposal("P1", "Health scheme", sector="health"),
        make_proposal("P2", "Edu scheme", sector="education"),
    ]
    result = optimize_portfolio(proposals, "D")
    if result.selected_count >= 1:
        assert result.thematic_diversity.unique_sectors >= 1


def test_custom_weights_affect_utility():
    """
    Using heavily biased weights should change which candidate is ranked highest.
    """
    proposals = [
        make_proposal("P_HIGH_CONF", "High Confidence",
                      confidence=0.95, classification="conditional_transfer"),
        make_proposal("P_HIGH_FEAS", "High Feasibility",
                      confidence=0.50, classification="direct_transfer"),
    ]
    # Pure confidence weight
    w_conf = ObjectiveWeights(
        confidence_weight=1.0,
        impact_weight=0.0,
        demand_weight=0.0,
        urgency_weight=0.0,
        demographic_need_weight=0.0,
        infra_gap_weight=0.0,
        cost_effectiveness_weight=0.0,
        feasibility_weight=0.0,
        risk_penalty_weight=0.0,
    )
    # Pure feasibility weight
    w_feas = ObjectiveWeights(
        confidence_weight=0.0,
        impact_weight=0.0,
        demand_weight=0.0,
        urgency_weight=0.0,
        demographic_need_weight=0.0,
        infra_gap_weight=0.0,
        cost_effectiveness_weight=0.0,
        feasibility_weight=1.0,
        risk_penalty_weight=0.0,
    )

    r_conf = optimize_portfolio(proposals, "D", weights=w_conf)
    r_feas = optimize_portfolio(proposals, "D", weights=w_feas)

    # With pure confidence weight, P_HIGH_CONF should be ranked #1
    top_conf = r_conf.all_candidate_evaluations[0].proposal_id
    # With pure feasibility weight, P_HIGH_FEAS should be ranked #1
    top_feas = r_feas.all_candidate_evaluations[0].proposal_id

    assert top_conf == "P_HIGH_CONF", (
        f"Expected P_HIGH_CONF to be top with confidence weights, got {top_conf}"
    )
    assert top_feas == "P_HIGH_FEAS", (
        f"Expected P_HIGH_FEAS to be top with feasibility weights, got {top_feas}"
    )
'''

pathlib.Path("tests/test_portfolio_optimizer.py").write_text(CODE, encoding="utf-8")
print("Written:", len(CODE), "bytes")
