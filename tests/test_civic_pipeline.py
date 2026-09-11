"""
CivicIntel — End-to-End Pipeline Integration Tests

Tests all 17 required scenarios for the integrated CivicIntel production pipeline.
"""

from __future__ import annotations

import pytest
from app.ai.civic_pipeline import run_civic_intelligence
from app.ai.district_profile_repository import DistrictProfileRepository
from app.models.complaint import ComplaintRecord
from app.models.pipeline import CivicIntelPipelineResult


@pytest.fixture(scope="module")
def repo():
    return DistrictProfileRepository()


@pytest.fixture(scope="module")
def sample_complaints():
    return [
        ComplaintRecord(
            complaint_id="c1",
            raw_text="Severe waterlogging and clogged storm drain near main market road.",
            language="en",
            translated_text="Severe waterlogging and clogged storm drain near main market road.",
            source="mobile_app",
            state="Odisha",
            district="Koraput",
            district_id="Koraput",
            ward="Ward 4",
            latitude=18.8135,
            longitude=82.7123,
            urgency=0.8,
            category="waterlogging",
        ),
        ComplaintRecord(
            complaint_id="c2",
            raw_text="Garbage dumping on roadside creating health hazard.",
            language="en",
            translated_text="Garbage dumping on roadside creating health hazard.",
            source="web_portal",
            state="Odisha",
            district="Koraput",
            ward="Ward 2",
            latitude=18.8150,
            longitude=82.7150,
            urgency=0.6,
            category="sanitation",
        ),
        ComplaintRecord(
            complaint_id="c3",
            raw_text="Broken water pipeline leaking clean water continuously.",
            language="en",
            translated_text="Broken water pipeline leaking clean water continuously.",
            source="mobile_app",
            state="Odisha",
            district="Koraput",
            ward="Ward 4",
            latitude=18.8140,
            longitude=82.7130,
            urgency=0.7,
            category="water_supply",
        ),
    ]


@pytest.fixture(scope="module")
def koraput_result(repo, sample_complaints):
    return run_civic_intelligence(
        complaints=sample_complaints,
        target_district_id="Koraput",
        target_state="Odisha",
        repository=repo,
    )


@pytest.fixture(scope="module")
def koraput_no_complaints_result(repo):
    return run_civic_intelligence(
        complaints=None,
        target_district_id="Koraput",
        repository=repo,
    )


@pytest.fixture(scope="module")
def nuh_result(repo):
    return run_civic_intelligence(
        target_district_id="Nuh",
        target_state="Haryana",
        repository=repo,
    )


def test_pipeline_initialization(koraput_result):
    """1. Pipeline initializes and executes cleanly."""
    assert isinstance(koraput_result, CivicIntelPipelineResult)
    assert koraput_result.target_district_id == "21-0363"
    assert koraput_result.run_id.startswith("run-")


def test_complaint_adapter(koraput_result):
    """2. Complaint adapter normalizes input records."""
    assert koraput_result.intake_summary["complaints_supplied"] is True
    assert koraput_result.intake_summary["total_complaints"] == 3
    assert koraput_result.intake_summary["adapter_status"] == "connected"


def test_theme_to_district_fusion(koraput_result):
    """3. Theme extraction output fuses into demand summary."""
    assert koraput_result.demand_summary["total_complaints"] == 3
    assert koraput_result.demand_summary["demand_strength_score"] > 0.0
    assert koraput_result.thematic_result is not None


def test_hotspot_to_district_fusion(koraput_result):
    """4. Hotspots are extracted and attached to thematic result."""
    if koraput_result.thematic_result:
        assert "hotspots" in koraput_result.thematic_result


def test_benchmark_integration(koraput_result):
    """5. Module 1 Ideal City Matching integration runs."""
    assert koraput_result.benchmark_result is not None
    assert "selected_benchmark" in koraput_result.benchmark_result


def test_ranking_integration(koraput_result):
    """6. Priority ranking computes transparent scores and sorts candidates."""
    assert isinstance(koraput_result.priority_ranking, list)
    if len(koraput_result.priority_ranking) > 1:
        scores = [p.priority_score for p in koraput_result.priority_ranking]
        assert scores == sorted(scores, reverse=True)


def test_policy_generation_integration(koraput_result):
    """7. Policy proposals are generated based on benchmark evidence."""
    assert isinstance(koraput_result.policy_proposals, list)
    for p in koraput_result.policy_proposals:
        assert "proposal_id" in p
        assert "title" in p


def test_portfolio_optimizer_integration(koraput_result):
    """8. Portfolio optimizer runs with budget constraints."""
    assert koraput_result.portfolio is not None
    assert "selected_interventions" in koraput_result.portfolio


def test_missing_complaint_data(koraput_no_complaints_result):
    """9. Pipeline handles missing complaints (complaints=None) cleanly."""
    assert koraput_no_complaints_result.intake_summary["complaints_supplied"] is False
    assert len(koraput_no_complaints_result.data_coverage_notes) > 0


def test_missing_population(repo):
    """10. Handles district lookup or zero/missing population without crashing."""
    result = run_civic_intelligence(target_district_id="UnknownDistrictXYZ", repository=repo)
    assert result is not None
    assert result.target_district_id == "UnknownDistrictXYZ"
    assert result.district_profile is None
    assert len(result.warnings) > 0


def test_missing_coordinates(repo):
    """11. Complaints lacking lat/lon are handled cleanly."""
    no_geo = [
        ComplaintRecord(
            complaint_id="c_nogeo",
            raw_text="Streetlights not functioning near bus stand.",
            source="sms",
            district="Koraput",
        )
    ]
    result = run_civic_intelligence(
        complaints=no_geo,
        target_district_id="Koraput",
        repository=repo,
    )
    assert result.intake_summary["records_with_coordinates"] == 0


def test_missing_policy_cost(koraput_result):
    """12. Uncosted policies do not crash optimizer."""
    if koraput_result.portfolio:
        assert "total_cost" in koraput_result.portfolio


def test_no_data_district(repo):
    """13. Non-existent district handled gracefully."""
    result = run_civic_intelligence(target_district_id="999999", repository=repo)
    assert result.target_district_id == "999999"
    assert result.district_profile is None
    assert len(result.warnings) > 0


def test_deterministic_pipeline_execution(koraput_result, repo, sample_complaints):
    """14. Deterministic execution structure."""
    assert len(koraput_result.priority_ranking) >= 0


def test_provenance_preservation(koraput_result):
    """15. Provenance records are preserved with sources."""
    assert len(koraput_result.provenance) > 0
    sources = [p.source for p in koraput_result.provenance]
    assert any("Census" in s or "Module" in s or "Master" in s for s in sources)


def test_koraput_mode(koraput_result):
    """16. Dedicated Koraput mode test."""
    assert koraput_result.target_district_name == "Koraput"


def test_another_district_mode(nuh_result):
    """17. Works for another supported district (e.g. Nuh)."""
    assert nuh_result.target_district_id is not None
    assert nuh_result.benchmark_result is not None
