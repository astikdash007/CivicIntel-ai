"""
CivicIntel — Module 1: Explanation Builder

Builds the four-part explanation for a benchmark match:

1. WHY
2. HOW DIFFERENT
3. TRANSFERABILITY
4. EVIDENCE

Important principles
--------------------
- This module does NOT calculate new scores.
- It only interprets already-scored DimensionScore / DevelopmentStageInfo
  objects and benchmark metadata.
- Missing values are never converted into invented factual claims.
- Numeric values are formatted only when actually available.
- Every evidence item originates from scored dimensions, development-stage
  evidence, or explicitly supplied benchmark provenance.
"""

from __future__ import annotations

from typing import Any

from app.ai.module1.benchmark_pool_builder import BenchmarkCandidate
from app.ai.module1.development_stage_classifier import DevelopmentStageInfo
from app.ai.module1.module1_result import DimensionScore, EvidenceClaim


# ============================================================================
# CONFIGURATION
# ============================================================================

WHY_THRESHOLD = 0.60
STRONG_MATCH_THRESHOLD = 0.75
LOW_DIFFERENCE_THRESHOLD = 0.50


# ============================================================================
# GENERIC HELPERS
# ============================================================================


def _safe_float(value: object) -> float | None:
    """Return a finite float or None."""

    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result


def _format_number(
    value: object,
    decimals: int = 1,
) -> str:
    """Safely format a numeric value."""

    numeric = _safe_float(value)

    if numeric is None:
        return "unavailable"

    return f"{numeric:.{decimals}f}"


def _format_score_percent(
    score: object,
) -> str:
    """Format a [0,1] score as a percentage without crashing."""

    numeric = _safe_float(score)

    if numeric is None:
        return "unavailable"

    return f"{numeric * 100:.0f}%"


def _stage_score_text(
    stage: DevelopmentStageInfo,
) -> str:
    """
    Return a safe human-readable development-stage score.

    A stage may exist even when its composite score is unavailable.
    """

    score = _safe_float(
        getattr(
            stage,
            "composite_score",
            None,
        )
    )

    if score is None:
        return "score unavailable"

    return f"{score:.1f}/100"


def _stage_name(
    stage: DevelopmentStageInfo,
) -> str:
    """Return a safe stage name."""

    value = getattr(
        stage,
        "stage",
        None,
    )

    if value is None:
        return "UNKNOWN"

    text = str(value).strip()

    return text if text else "UNKNOWN"


def _evidence_status(
    value: object,
) -> str:
    """Normalize an evidence status."""

    if value is None:
        return "UNKNOWN"

    text = str(value).strip().upper()

    return text if text else "UNKNOWN"


# ============================================================================
# WHY — SIMILARITIES
# ============================================================================


def build_similarities(
    dimension_scores: list[DimensionScore],
    target_name: str,
    benchmark_name: str,
) -> list[str]:
    """
    Build the WHY section.

    Only dimensions with meaningful scores and OBSERVED/DERIVED status
    contribute positive similarity claims.

    MISSING dimensions are never used as evidence for similarity.
    """

    similarities: list[str] = []

    for ds in dimension_scores:

        status = _evidence_status(
            getattr(ds, "status", None)
        )

        score = _safe_float(
            getattr(ds, "score", None)
        )

        if status == "MISSING":
            continue

        if score is None:
            continue

        if score < WHY_THRESHOLD:
            continue

        similarity_pct = _format_score_percent(
            score
        )

        strength = (
            "strongly"
            if score >= STRONG_MATCH_THRESHOLD
            else "comparably"
        )

        target_value = getattr(
            ds,
            "target_value",
            None,
        )

        benchmark_value = getattr(
            ds,
            "benchmark_value",
            None,
        )

        match_detail = str(
            getattr(
                ds,
                "match_detail",
                "",
            )
            or ""
        ).strip()

        if ds.name == "terrain":

            if target_value and benchmark_value:

                if str(target_value).strip().lower() == str(
                    benchmark_value
                ).strip().lower():

                    similarities.append(
                        f"Terrain match ({similarity_pct}): "
                        f"both {target_name} and {benchmark_name} "
                        f"have '{target_value}' terrain."
                    )

                else:

                    similarities.append(
                        f"Terrain similarity ({similarity_pct}): "
                        f"{target_name} ({target_value}) and "
                        f"{benchmark_name} ({benchmark_value}) "
                        f"have {strength} similar physical contexts."
                    )

            elif match_detail:

                similarities.append(
                    f"Terrain similarity ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "climate":

            if target_value and benchmark_value:

                similarities.append(
                    f"Climate alignment ({similarity_pct}): "
                    f"{target_name} ({target_value}) and "
                    f"{benchmark_name} ({benchmark_value}) "
                    f"have compatible climate characteristics."
                )

            elif match_detail:

                similarities.append(
                    f"Climate alignment ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "population":

            if target_value and benchmark_value:

                similarities.append(
                    f"Population-scale similarity ({similarity_pct}): "
                    f"{target_name}={target_value}, "
                    f"{benchmark_name}={benchmark_value}."
                )

            elif match_detail:

                similarities.append(
                    f"Population-scale similarity ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "economic_character":

            if match_detail:

                similarities.append(
                    f"Economic-character alignment ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "literacy":

            if match_detail:

                similarities.append(
                    f"Educational-baseline similarity ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "natural_resources":

            if match_detail:

                similarities.append(
                    f"Natural-resource similarity ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "cultural_profile":

            if match_detail:

                similarities.append(
                    f"Cultural-profile overlap ({similarity_pct}): "
                    f"{match_detail}"
                )

        elif ds.name == "development_characteristics":

            if match_detail:

                similarities.append(
                    f"Development-characteristic relevance "
                    f"({similarity_pct}): {match_detail}"
                )

    if not similarities:

        similarities.append(
            f"No strong positive similarity was established between "
            f"{target_name} and {benchmark_name} from the available "
            f"observed/derived dimensions."
        )

    return similarities


# ============================================================================
# HOW DIFFERENT
# ============================================================================


def build_differences(
    dimension_scores: list[DimensionScore],
    target_stage: DevelopmentStageInfo,
    benchmark_stage: DevelopmentStageInfo,
    target_name: str,
    benchmark_name: str,
    development_gap: float | None,
) -> list[str]:
    """
    Build the HOW DIFFERENT section.

    Handles sparse profiles safely.

    No numeric claim is made when the required value is unavailable.
    """

    differences: list[str] = []

    target_stage_name = _stage_name(
        target_stage
    )

    benchmark_stage_name = _stage_name(
        benchmark_stage
    )

    target_score = _safe_float(
        getattr(
            target_stage,
            "composite_score",
            None,
        )
    )

    benchmark_score = _safe_float(
        getattr(
            benchmark_stage,
            "composite_score",
            None,
        )
    )

    gap = _safe_float(
        development_gap
    )

    # ------------------------------------------------------------------------
    # Development-stage comparison
    # ------------------------------------------------------------------------

    if target_stage_name != benchmark_stage_name:

        target_score_text = (
            f"{target_score:.1f}/100"
            if target_score is not None
            else "score unavailable"
        )

        benchmark_score_text = (
            f"{benchmark_score:.1f}/100"
            if benchmark_score is not None
            else "score unavailable"
        )

        if gap is not None:

            differences.append(
                f"Development-stage difference: "
                f"{target_name} is '{target_stage_name}' "
                f"({target_score_text}) while "
                f"{benchmark_name} is '{benchmark_stage_name}' "
                f"({benchmark_score_text}); "
                f"development-score difference = {gap:+.1f} points."
            )

        else:

            differences.append(
                f"Development-stage difference: "
                f"{target_name} is '{target_stage_name}' "
                f"({target_score_text}) while "
                f"{benchmark_name} is '{benchmark_stage_name}' "
                f"({benchmark_score_text})."
            )

    elif (
        gap is not None
        and gap > 5.0
    ):

        differences.append(
            f"Development-score gap: "
            f"{benchmark_name} is approximately "
            f"{gap:.1f} points ahead of {target_name} "
            f"on the available composite development representation."
        )

    # ------------------------------------------------------------------------
    # Low-scoring dimensions
    # ------------------------------------------------------------------------

    for ds in dimension_scores:

        status = _evidence_status(
            getattr(ds, "status", None)
        )

        score = _safe_float(
            getattr(ds, "score", None)
        )

        if status == "MISSING":
            continue

        if score is None:
            continue

        if score >= LOW_DIFFERENCE_THRESHOLD:
            continue

        target_value = getattr(
            ds,
            "target_value",
            None,
        )

        benchmark_value = getattr(
            ds,
            "benchmark_value",
            None,
        )

        match_detail = str(
            getattr(
                ds,
                "match_detail",
                "",
            )
            or ""
        ).strip()

        if ds.name == "terrain":

            if target_value and benchmark_value:

                differences.append(
                    f"Terrain contrast: "
                    f"{target_name} ({target_value}) vs "
                    f"{benchmark_name} ({benchmark_value}) "
                    f"may constrain direct transfer of "
                    f"location-dependent interventions."
                )

            elif match_detail:

                differences.append(
                    f"Terrain difference: {match_detail}"
                )

        elif ds.name == "climate":

            if target_value and benchmark_value:

                differences.append(
                    f"Climate difference: "
                    f"{target_name} ({target_value}) vs "
                    f"{benchmark_name} ({benchmark_value}) "
                    f"may require adaptation of climate-sensitive interventions."
                )

            elif match_detail:

                differences.append(
                    f"Climate difference: {match_detail}"
                )

        elif ds.name == "economic_character":

            if match_detail:

                differences.append(
                    f"Economic-character gap: {match_detail}"
                )

        elif ds.name == "literacy":

            if target_value and benchmark_value:

                differences.append(
                    f"Educational-baseline difference: "
                    f"{target_name} ({target_value}) vs "
                    f"{benchmark_name} ({benchmark_value})."
                )

            elif match_detail:

                differences.append(
                    f"Educational difference: {match_detail}"
                )

        elif ds.name == "natural_resources":

            if match_detail:

                differences.append(
                    f"Natural-resource difference: {match_detail}"
                )

        elif ds.name == "cultural_profile":

            if match_detail:

                differences.append(
                    f"Cultural difference: {match_detail}"
                )

        elif ds.name == "development_characteristics":

            if match_detail:

                differences.append(
                    f"Development-characteristic difference: "
                    f"{match_detail}"
                )

        else:

            if match_detail:

                differences.append(
                    f"{ds.label} difference: {match_detail}"
                )

    # ------------------------------------------------------------------------
    # Missing-data transparency
    # ------------------------------------------------------------------------

    missing_dims = [
        ds
        for ds in dimension_scores
        if _evidence_status(
            getattr(ds, "status", None)
        ) == "MISSING"
    ]

    if missing_dims:

        labels = [
            str(
                getattr(
                    ds,
                    "label",
                    getattr(ds, "name", "Unknown"),
                )
            )
            for ds in missing_dims
        ]

        differences.append(
            "Data gaps: "
            + ", ".join(labels)
            + " could not be directly compared. "
            "These missing dimensions reduce confidence in the benchmark assessment."
        )

    if not differences:

        if (
            target_score is not None
            and benchmark_score is not None
            and benchmark_score >= target_score
        ):

            differences.append(
                f"{benchmark_name} is not materially different from "
                f"{target_name} on the currently measured dimensions, "
                f"although the benchmark retains a comparable or higher "
                f"development score."
            )

        else:

            differences.append(
                f"Available data does not establish a major structural "
                f"difference between {target_name} and {benchmark_name}."
            )

    return differences


# ============================================================================
# TRANSFERABILITY
# ============================================================================


def build_transferability(
    dimension_scores: list[DimensionScore],
    target_stage: DevelopmentStageInfo,
    benchmark_candidate: BenchmarkCandidate,
    target_name: str,
    benchmark_name: str,
) -> tuple[list[str], list[str], str]:
    """
    Build:

    transferable
    non_transferable
    assessment

    Transferability rules are explicit engineering heuristics.

    They must never be interpreted as historical facts unless supported
    by evidence.
    """

    transferable: list[str] = []
    non_transferable: list[str] = []

    dim_map = {
        ds.name: ds
        for ds in dimension_scores
    }

    annotation: dict[str, Any] = (
        benchmark_candidate.annotation
        if isinstance(
            benchmark_candidate.annotation,
            dict,
        )
        else {}
    )

    # ------------------------------------------------------------------------
    # Benchmark attribute helpers
    # ------------------------------------------------------------------------

    coffee_present = bool(
        annotation.get(
            "coffee_presence",
            False,
        )
    )

    plantation_present = bool(
        annotation.get(
            "plantation_district",
            False,
        )
    )

    forest_present = bool(
        annotation.get(
            "forest_district",
            False,
        )
    )

    # ------------------------------------------------------------------------
    # Coffee / plantation
    # ------------------------------------------------------------------------

    if coffee_present or plantation_present:

        econ_ds = dim_map.get(
            "economic_character"
        )

        econ_score = (
            _safe_float(
                getattr(
                    econ_ds,
                    "score",
                    None,
                )
            )
            if econ_ds is not None
            else None
        )

        econ_status = (
            _evidence_status(
                getattr(
                    econ_ds,
                    "status",
                    None,
                )
            )
            if econ_ds is not None
            else "MISSING"
        )

        if (
            econ_score is not None
            and econ_status != "MISSING"
            and econ_score >= 0.45
        ):

            transferable.append(
                f"Plantation/agro-forestry approaches from "
                f"{benchmark_name} are potentially transferable to "
                f"{target_name} where the target's crop and agro-biodiversity "
                f"conditions support them."
            )

        elif (
            econ_score is not None
            and econ_status != "MISSING"
        ):

            non_transferable.append(
                f"Full plantation/coffee replication from "
                f"{benchmark_name} is not directly supported by the "
                f"measured economic similarity with {target_name}; "
                f"adaptation or phased crop introduction would be required."
            )

        else:

            non_transferable.append(
                f"The plantation/coffee model of {benchmark_name} cannot be "
                f"confirmed as directly transferable because comparable "
                f"economic-character evidence for {target_name} is unavailable."
            )

    # ------------------------------------------------------------------------
    # Eco-tourism
    # ------------------------------------------------------------------------

    benchmark_occupations = (
        benchmark_candidate.primary_occupations
        if benchmark_candidate.primary_occupations
        else []
    )

    tourism_occupations = any(
        (
            "tourism" in str(occ).lower()
            or "eco" in str(occ).lower()
        )
        for occ in benchmark_occupations
    )

    terrain_ds = dim_map.get(
        "terrain"
    )

    terrain_score = (
        _safe_float(
            getattr(
                terrain_ds,
                "score",
                None,
            )
        )
        if terrain_ds is not None
        else None
    )

    terrain_status = (
        _evidence_status(
            getattr(
                terrain_ds,
                "status",
                None,
            )
        )
        if terrain_ds is not None
        else "MISSING"
    )

    terrain_compatible = (
        terrain_score is not None
        and terrain_status != "MISSING"
        and terrain_score >= 0.60
    )

    if tourism_occupations and terrain_compatible:

        transferable.append(
            f"Terrain-based tourism development from {benchmark_name} "
            f"appears adaptable to {target_name} because comparable "
            f"terrain evidence is available. Accessibility and local "
            f"community capacity would still need to be assessed."
        )

    elif tourism_occupations:

        if terrain_score is None:

            non_transferable.append(
                f"Tourism development from {benchmark_name} cannot be "
                f"assessed as directly transferable because terrain "
                f"compatibility data for {target_name} is unavailable."
            )

        else:

            non_transferable.append(
                f"The tourism model of {benchmark_name} is not directly "
                f"transferable on current terrain evidence; accessibility, "
                f"hospitality capacity, and local adaptation would need assessment."
            )

    # ------------------------------------------------------------------------
    # Forest-based livelihoods
    # ------------------------------------------------------------------------

    resource_ds = dim_map.get(
        "natural_resources"
    )

    resource_score = (
        _safe_float(
            getattr(
                resource_ds,
                "score",
                None,
            )
        )
        if resource_ds is not None
        else None
    )

    resource_status = (
        _evidence_status(
            getattr(
                resource_ds,
                "status",
                None,
            )
        )
        if resource_ds is not None
        else "MISSING"
    )

    if (
        forest_present
        and resource_score is not None
        and resource_status != "MISSING"
        and resource_score >= 0.55
    ):

        transferable.append(
            f"Forest-based livelihood and conservation approaches from "
            f"{benchmark_name} appear relevant to {target_name} because "
            f"the available resource evidence shows meaningful overlap."
        )

    # ------------------------------------------------------------------------
    # Education / literacy
    # ------------------------------------------------------------------------

    literacy_ds = dim_map.get(
        "literacy"
    )

    literacy_score = (
        _safe_float(
            getattr(
                literacy_ds,
                "score",
                None,
            )
        )
        if literacy_ds is not None
        else None
    )

    literacy_status = (
        _evidence_status(
            getattr(
                literacy_ds,
                "status",
                None,
            )
        )
        if literacy_ds is not None
        else "MISSING"
    )

    if (
        literacy_score is not None
        and literacy_status != "MISSING"
    ):

        if literacy_score < 0.65:

            non_transferable.append(
                f"Programmes that depend on a substantially stronger "
                f"educational baseline in {benchmark_name} should not be "
                f"copied directly into {target_name}; foundational education "
                f"and capacity building may need to precede them."
            )

        else:

            transferable.append(
                f"Education and skills-development approaches from "
                f"{benchmark_name} can be considered for adaptation in "
                f"{target_name} because the available literacy comparison "
                f"shows reasonable compatibility."
            )

    # ------------------------------------------------------------------------
    # Development-stage infrastructure
    # ------------------------------------------------------------------------

    benchmark_stage_score = _safe_float(
        getattr(
            benchmark_candidate.stage_info,
            "composite_score",
            None,
        )
    )

    target_stage_score = _safe_float(
        getattr(
            target_stage,
            "composite_score",
            None,
        )
    )

    if (
        benchmark_stage_score is not None
        and target_stage_score is not None
    ):

        stage_gap = (
            benchmark_stage_score
            - target_stage_score
        )

        if stage_gap > 30:

            non_transferable.append(
                f"Full replication of {benchmark_name}'s mature "
                f"infrastructure trajectory should not be assumed for "
                f"{target_name}; the measured development gap is "
                f"{stage_gap:.0f} points and phased implementation is more appropriate."
            )

        elif stage_gap > 10:

            transferable.append(
                f"A phased development pathway based on "
                f"{benchmark_name}'s trajectory may be adaptable to "
                f"{target_name}, subject to local cost and capacity checks."
            )

    # ------------------------------------------------------------------------
    # Fallback: evidence-aware, not fabricated
    # ------------------------------------------------------------------------

    if not transferable:

        if annotation:

            transferable.append(
                f"No high-confidence sector-specific transfer pathway was "
                f"established from the available benchmark attributes. "
                f"Only directly evidenced or conditionally compatible "
                f"approaches should be considered for {target_name}."
            )

        else:

            transferable.append(
                "No sector-specific transfer pathway could be established "
                "from the available benchmark evidence."
            )

    if not non_transferable:

        non_transferable.append(
            f"Direct replication of the complete development trajectory "
            f"from {benchmark_name} to {target_name} is not assumed; "
            f"context-specific adaptation is required."
        )

    # ------------------------------------------------------------------------
    # Coverage
    # ------------------------------------------------------------------------

    total_dimensions = len(
        dimension_scores
    )

    observed_dimensions = sum(
        1
        for ds in dimension_scores
        if _evidence_status(
            getattr(
                ds,
                "status",
                None,
            )
        ) != "MISSING"
    )

    coverage = (
        observed_dimensions / total_dimensions
        if total_dimensions > 0
        else 0.0
    )

    # ------------------------------------------------------------------------
    # Assessment
    # ------------------------------------------------------------------------

    transferable_count = len(
        transferable
    )

    if (
        transferable_count >= 2
        and coverage >= 0.60
    ):

        assessment = (
            f"HIGH transferability: {benchmark_name} provides multiple "
            f"potentially transferable pathways for {target_name}, with "
            f"{int(coverage * 100)}% of matching dimensions supported by "
            f"available evidence. Adaptation remains necessary."
        )

    elif (
        transferable_count >= 1
        and coverage >= 0.40
    ):

        assessment = (
            f"MEDIUM transferability: {benchmark_name} provides some "
            f"relevant pathways for {target_name}, but only "
            f"{int(coverage * 100)}% of matching dimensions are supported "
            f"by available evidence."
        )

    else:

        assessment = (
            f"LOW transferability: available evidence supports only limited "
            f"transfer pathways between {benchmark_name} and {target_name}; "
            f"data coverage is {int(coverage * 100)}%."
        )

    return (
        transferable,
        non_transferable,
        assessment,
    )


# ============================================================================
# EVIDENCE
# ============================================================================


def build_evidence(
    dimension_scores: list[DimensionScore],
    target_stage: DevelopmentStageInfo,
    benchmark_stage: DevelopmentStageInfo,
    benchmark_candidate: BenchmarkCandidate,
) -> list[EvidenceClaim]:
    """
    Collect evidence from:

    - civic dimension scores
    - target development-stage evidence
    - benchmark development-stage evidence
    - benchmark source metadata

    Evidence is deduplicated while preserving order.
    """

    evidence: list[EvidenceClaim] = []

    # ------------------------------------------------------------------------
    # Dimension evidence
    # ------------------------------------------------------------------------

    for ds in dimension_scores:

        ds_evidence = getattr(
            ds,
            "evidence",
            None,
        )

        if not ds_evidence:
            continue

        evidence.extend(
            ds_evidence
        )

    # ------------------------------------------------------------------------
    # Development-stage evidence
    # ------------------------------------------------------------------------

    target_evidence = getattr(
        target_stage,
        "evidence",
        None,
    )

    if target_evidence:

        evidence.extend(
            target_evidence
        )

    benchmark_evidence = getattr(
        benchmark_stage,
        "evidence",
        None,
    )

    if benchmark_evidence:

        evidence.extend(
            benchmark_evidence
        )

    # ------------------------------------------------------------------------
    # Benchmark CSV/source provenance
    # ------------------------------------------------------------------------

    population = _safe_float(
        getattr(
            benchmark_candidate,
            "population",
            None,
        )
    )

    district_name = str(
        getattr(
            benchmark_candidate,
            "district_name",
            "Unknown",
        )
        or "Unknown"
    )

    state = str(
        getattr(
            benchmark_candidate,
            "state",
            "Unknown",
        )
        or "Unknown"
    )

    csv_source = str(
        getattr(
            benchmark_candidate,
            "csv_source",
            "Unknown source",
        )
        or "Unknown source"
    )

    if population is not None:

        claim = (
            f"Benchmark {district_name}, {state}: "
            f"population={int(round(population)):,}"
        )

        evidence.append(
            EvidenceClaim(
                claim=claim,
                source=csv_source,
                year="2011",
                unit="persons",
                status="OBSERVED",
            )
        )

    else:

        evidence.append(
            EvidenceClaim(
                claim=(
                    f"Benchmark {district_name}, {state} is included "
                    f"in the benchmark candidate dataset."
                ),
                source=csv_source,
                year="2011",
                unit="candidate-record",
                status="OBSERVED",
            )
        )

    # ------------------------------------------------------------------------
    # Deduplicate
    # ------------------------------------------------------------------------

    seen: set[tuple[str, str, str, str, str]] = set()

    unique_evidence: list[EvidenceClaim] = []

    for item in evidence:

        claim = str(
            getattr(
                item,
                "claim",
                "",
            )
            or ""
        ).strip()

        source = str(
            getattr(
                item,
                "source",
                "",
            )
            or ""
        ).strip()

        year = str(
            getattr(
                item,
                "year",
                "",
            )
            or ""
        ).strip()

        unit = str(
            getattr(
                item,
                "unit",
                "",
            )
            or ""
        ).strip()

        status = _evidence_status(
            getattr(
                item,
                "status",
                None,
            )
        )

        key = (
            claim,
            source,
            year,
            unit,
            status,
        )

        if not claim:
            continue

        if key in seen:
            continue

        seen.add(key)

        unique_evidence.append(
            item
        )

    return unique_evidence