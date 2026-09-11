"""
CivicIntel — Module 1: Matching Engine

Orchestrates the full Module 1 pipeline:

1. Resolve target profile (from development CSV + civic enrichment)
2. Classify target development stage
3. Build benchmark candidate pool
4. Score each candidate on 8 civic dimensions + structured similarity
5. Compute weighted composite score with confidence penalty
6. Rerank: penalise invalid benchmarks (less developed than target)
7. Build explanations
8. Return Module1Result

Dimension weights (implementation decisions — NOT from Research Paper)
-----------------------------------------------------------------------
The Research Paper requires these 8 dimensions but does not specify weights.
The weights below are documented engineering choices and can be overridden.

    terrain              0.15
    climate              0.10
    population           0.05
    economic_character   0.20
    literacy             0.08
    natural_resources    0.12
    cultural_profile     0.10
    development_chara.   0.10
    semantic             0.07  (always 0.5 when embeddings unavailable)
    structured           0.03

Total = 1.00

Semantic similarity note
------------------------
The Qwen3 embedding engine requires sentence_transformers which may not
be available in all environments. When unavailable, semantic_similarity
is set to 0.5 (neutral) and recorded in limitations.

Deterministic tie-breaking
---------------------------
Candidates with identical overall_suitability_score are broken by:
1. data_coverage (descending)
2. development_gap_score (descending)
3. benchmark_district_id (ascending, lexicographic)

This guarantees reproducibility across runs with identical inputs.

Run ID
------
SHA-256 of: target_district_id + algorithm_version + JSON(sorted weights).
Same inputs + version always produce the same run_id.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from app.ai.module1.benchmark_pool_builder import (
    BenchmarkCandidate,
    build_candidate_pool,
    pool_summary,
)
from app.ai.module1.civic_dimension_scorer import score_all_dimensions
from app.ai.module1.development_stage_classifier import (
    classify_stage,
    development_gap,
    is_valid_benchmark,
)
from app.ai.module1.explanation_builder import (
    build_differences,
    build_evidence,
    build_similarities,
    build_transferability,
)
from app.ai.module1.module1_result import (
    DevelopmentStageInfo,
    DimensionScore,
    EvidenceClaim,
    Module1Result,
    RankedBenchmarkCandidate,
)
from app.data.civic_enrichment.civic_enrichment_catalogue import get_civic_annotation

# ============================================================================
# ALGORITHM VERSION
# ============================================================================

ALGORITHM_VERSION = "module1-v1.0"

# ============================================================================
# DEFAULT WEIGHTS (implementation decisions)
# ============================================================================

DEFAULT_WEIGHTS: dict[str, float] = {
    "terrain":                  0.15,
    "climate":                  0.10,
    "population":               0.05,
    "economic_character":       0.20,
    "literacy":                 0.08,
    "natural_resources":        0.12,
    "cultural_profile":         0.10,
    "development_characteristics": 0.10,
    "semantic":                 0.07,
    "structured":               0.03,
}

assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-6, (
    "DEFAULT_WEIGHTS must sum to 1.0"
)

# Minimum candidates to return even if pool is sparse
MIN_CANDIDATES_TO_RETURN = 1

# Maximum candidates to return
MAX_CANDIDATES_TO_RETURN = 20


# ============================================================================
# STRUCTURED SIMILARITY (from census numeric features)
# ============================================================================

def _compute_structured_similarity(
    target: "TargetProfile",
    benchmark: BenchmarkCandidate,
) -> float:
    """
    Compute numeric feature similarity between target and benchmark.

    Uses the same features as Engine 4's structured similarity but without
    requiring the full profile engine.

    Features used (all normalized 0–1):
    - literacy_rate / 100
    - rural_pct / 100
    - population log-scale (clamped to [0,1])

    Returns score in [0, 1]. Returns 0.5 if data is insufficient.
    """
    import math

    features_t: list[float] = []
    features_b: list[float] = []

    # Literacy
    if target.literacy_rate is not None and benchmark.literacy_rate is not None:
        features_t.append(target.literacy_rate / 100.0)
        features_b.append(benchmark.literacy_rate / 100.0)

    # Rural pct
    if target.rural_pct is not None and benchmark.rural_pct is not None:
        features_t.append(target.rural_pct / 100.0)
        features_b.append(benchmark.rural_pct / 100.0)

    # Population log-scale
    if target.population is not None and benchmark.population is not None:
        if target.population > 0 and benchmark.population > 0:
            MAX_LOG = 8.0  # log10(100_000_000) ≈ 8
            log_t = math.log10(target.population) / MAX_LOG
            log_b = math.log10(benchmark.population) / MAX_LOG
            features_t.append(min(1.0, max(0.0, log_t)))
            features_b.append(min(1.0, max(0.0, log_b)))

    if not features_t:
        return 0.5  # neutral

    # Cosine-like: use 1 - normalized Euclidean distance
    import math as _math
    diff_sq = sum((a - b) ** 2 for a, b in zip(features_t, features_b))
    dist = _math.sqrt(diff_sq / len(features_t))  # normalized by dim count
    return float(max(0.0, 1.0 - dist))


# ============================================================================
# TARGET PROFILE
# ============================================================================

class TargetProfile:
    """
    Lightweight target district representation for the matching engine.

    Merges:
    - Development CSV data
    - Civic enrichment annotation
    - Caller-supplied seed data (e.g. from seed_cities.py)
    """
    __slots__ = (
        "district_id",
        "district_name",
        "state",
        "population",
        "literacy_rate",
        "rural_pct",
        "urban_pct",
        "terrain",
        "climate",
        "primary_occupations",
        "natural_resources",
        "cultural_profile",
        "infrastructure_index",
        "health_index",
        "education_index",
        "st_pct",
        "annotation",
        "stage_info",
    )

    def __init__(
        self,
        district_id: str,
        district_name: str,
        state: str,
        population: int | None = None,
        literacy_rate: float | None = None,
        rural_pct: float | None = None,
        urban_pct: float | None = None,
        terrain: str | None = None,
        climate: str | None = None,
        primary_occupations: list[str] | None = None,
        natural_resources: list[str] | None = None,
        cultural_profile: str | None = None,
        infrastructure_index: float | None = None,
        health_index: float | None = None,
        education_index: float | None = None,
        st_pct: float | None = None,
        annotation=None,
        stage_info: DevelopmentStageInfo | None = None,
    ) -> None:
        self.district_id = district_id
        self.district_name = district_name
        self.state = state
        self.population = population
        self.literacy_rate = literacy_rate
        self.rural_pct = rural_pct
        self.urban_pct = urban_pct
        self.terrain = terrain
        self.climate = climate
        self.primary_occupations = primary_occupations or []
        self.natural_resources = natural_resources or []
        self.cultural_profile = cultural_profile
        self.infrastructure_index = infrastructure_index
        self.health_index = health_index
        self.education_index = education_index
        self.st_pct = st_pct
        self.annotation = annotation
        self.stage_info = stage_info


def _resolve_target(
    target_name: str,
    target_state: str,
    override_population: int | None = None,
    override_literacy_rate: float | None = None,
    override_rural_pct: float | None = None,
    override_terrain: str | None = None,
    override_climate: str | None = None,
    override_primary_occupations: list[str] | None = None,
    override_natural_resources: list[str] | None = None,
    override_cultural_profile: str | None = None,
    override_infrastructure_index: float | None = None,
    override_health_index: float | None = None,
    override_education_index: float | None = None,
    override_st_pct: float | None = None,
) -> TargetProfile:
    """
    Resolve target district data.

    Priority order:
    1. Caller-supplied overrides
    2. Seed cities registry (app/data/seed_cities.py)
    3. District profile repository (Census 2011 + registry)
    4. Civic enrichment catalogue
    5. Development CSV
    6. MISSING
    """
    import csv
    from pathlib import Path

    annotation = get_civic_annotation(target_state, target_name)

    # Resolve district ID
    from app.ai.module1.benchmark_pool_builder import _resolve_district_id
    district_id = _resolve_district_id(target_state, target_name)

    population = override_population
    literacy_rate = override_literacy_rate
    rural_pct = override_rural_pct
    urban_pct = None

    name_n = target_name.strip().lower()
    state_n = target_state.strip().lower()

    # Check Seed Cities Registry
    from app.data.seed_cities import ALL_CITY_PROFILES
    for s_id, s_prof in ALL_CITY_PROFILES.items():
        s_st = s_prof.city.state.strip().lower()
        s_nm = s_prof.city.name.strip().lower()
        if s_st == state_n and (s_nm == name_n or name_n in s_nm or s_nm in name_n):
            if population is None:
                population = s_prof.population
            if literacy_rate is None:
                literacy_rate = s_prof.literacy_rate
            if rural_pct is None and "rural_population_pct" in s_prof.development_indicators:
                rural_pct = s_prof.development_indicators["rural_population_pct"]
            if override_terrain is None and annotation and "terrain" not in annotation:
                override_terrain = s_prof.terrain
            if override_climate is None and annotation and "climate" not in annotation:
                override_climate = s_prof.climate
            if not override_primary_occupations and s_prof.primary_occupations:
                override_primary_occupations = list(s_prof.primary_occupations)
            if not override_natural_resources and s_prof.natural_resources:
                override_natural_resources = list(s_prof.natural_resources)
            if override_cultural_profile is None and s_prof.cultural_profile:
                override_cultural_profile = s_prof.cultural_profile
            if override_infrastructure_index is None and s_prof.infrastructure_index is not None:
                override_infrastructure_index = s_prof.infrastructure_index
            if override_health_index is None and s_prof.health_index is not None:
                override_health_index = s_prof.health_index
            if override_education_index is None and s_prof.education_index is not None:
                override_education_index = s_prof.education_index
            break

    # Check District Profile Repository (India-wide Census 2011 data)
    try:
        from app.ai.district_profile_repository import DistrictProfileRepository
        repo = DistrictProfileRepository()
        for d_id in repo.district_ids():
            row = repo.get_row(d_id)
            p_st = str(row.get("State", "")).strip().lower()
            p_nm = str(row.get("District", "")).strip().lower()
            if p_st == state_n and (p_nm == name_n or name_n in p_nm or p_nm in name_n):
                p = repo.get_profile(d_id)
                if population is None:
                    population = p.population
                if literacy_rate is None:
                    literacy_rate = p.literacy_rate
                if rural_pct is None and p.development_indicators:
                    rural_pct = p.development_indicators.get("rural_population_pct")
                if override_st_pct is None and p.development_indicators:
                    override_st_pct = p.development_indicators.get("st_pct")
                break
    except Exception:
        pass

    # Check development CSV
    dev_csv = (
        Path(__file__).parent.parent.parent.parent
        / "app" / "data" / "all_india_districts_development.csv"
    )

    if dev_csv.exists():
        with open(dev_csv, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if (
                    row.get("State", "").strip().lower() == state_n
                    and row.get("District", "").strip().lower() == name_n
                ):
                    if population is None:
                        try:
                            population = int(round(float(row["Population"])))
                        except (ValueError, TypeError, KeyError):
                            pass
                    if literacy_rate is None:
                        try:
                            literacy_rate = float(row["Literacy_Pct"])
                        except (ValueError, TypeError, KeyError):
                            pass
                    if rural_pct is None:
                        try:
                            rural_pct = float(row["Rural_Pct"])
                        except (ValueError, TypeError, KeyError):
                            pass
                    try:
                        urban_pct = float(row["Urban_Pct"])
                    except (ValueError, TypeError, KeyError):
                        pass
                    break

    if rural_pct is not None and urban_pct is None:
        urban_pct = max(0.0, 100.0 - rural_pct)

    # Merge annotation into qualitative fields
    terrain = override_terrain or (annotation.get("terrain") if annotation else None)
    climate = override_climate or (annotation.get("climate") if annotation else None)
    primary_occupations = (
        override_primary_occupations
        or (list(annotation.get("primary_occupations", [])) if annotation else [])
    )
    natural_resources = (
        override_natural_resources
        or (list(annotation.get("natural_resources", [])) if annotation else [])
    )
    cultural_profile = override_cultural_profile or (
        annotation.get("cultural_profile") if annotation else None
    )
    infrastructure_index = override_infrastructure_index or (
        annotation.get("infrastructure_index") if annotation else None
    )
    health_index = override_health_index or (
        annotation.get("health_index") if annotation else None
    )
    education_index = override_education_index or (
        annotation.get("education_index") if annotation else None
    )

    # Classify development stage
    stage_info = classify_stage(
        district_id=district_id,
        district_name=target_name,
        state=target_state,
        literacy_rate=literacy_rate,
        rural_pct=rural_pct,
        annotation=annotation,
    )

    return TargetProfile(
        district_id=district_id,
        district_name=target_name,
        state=target_state,
        population=population,
        literacy_rate=literacy_rate,
        rural_pct=rural_pct,
        urban_pct=urban_pct,
        terrain=terrain,
        climate=climate,
        primary_occupations=primary_occupations,
        natural_resources=natural_resources,
        cultural_profile=cultural_profile,
        infrastructure_index=infrastructure_index,
        health_index=health_index,
        education_index=education_index,
        st_pct=override_st_pct,
        annotation=annotation,
        stage_info=stage_info,
    )


# ============================================================================
# COMPUTE RUN ID
# ============================================================================

def _compute_run_id(
    target_district_id: str,
    algorithm_version: str,
    weights: dict[str, float],
) -> str:
    """Deterministic SHA-256 run ID."""
    payload = json.dumps({
        "target": target_district_id,
        "version": algorithm_version,
        "weights": {k: weights[k] for k in sorted(weights)},
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# ============================================================================
# SCORE ONE CANDIDATE
# ============================================================================

def _score_candidate(
    target: TargetProfile,
    benchmark: BenchmarkCandidate,
    weights: dict[str, float],
    semantic_available: bool,
    semantic_sim: float = 0.5,
) -> RankedBenchmarkCandidate:
    """
    Score one benchmark candidate and build the RankedBenchmarkCandidate object.
    """
    # --- 8 civic dimension scores ---
    dim_scores = score_all_dimensions(
        # Target
        t_terrain=target.terrain,
        t_climate=target.climate,
        t_population=target.population,
        t_occupations=target.primary_occupations or None,
        t_literacy=target.literacy_rate,
        t_resources=target.natural_resources or None,
        t_cultural=target.cultural_profile,
        t_st_pct=target.st_pct,
        t_infra=target.infrastructure_index,
        t_health=target.health_index,
        t_edu=target.education_index,
        t_composite=target.stage_info.composite_score if target.stage_info else None,
        t_annotation=target.annotation,
        # Benchmark
        b_terrain=benchmark.terrain,
        b_climate=benchmark.climate,
        b_population=benchmark.population,
        b_occupations=benchmark.primary_occupations or None,
        b_literacy=benchmark.literacy_rate,
        b_resources=benchmark.natural_resources or None,
        b_cultural=benchmark.cultural_profile,
        b_st_pct=benchmark.st_pct,
        b_infra=benchmark.infrastructure_index,
        b_health=benchmark.health_index,
        b_edu=benchmark.education_index,
        b_composite=benchmark.stage_info.composite_score,
        b_annotation=benchmark.annotation,
    )

    # Assign weights to dimension score objects
    dim_weight_map = {
        "terrain":                  weights["terrain"],
        "climate":                  weights["climate"],
        "population":               weights["population"],
        "economic_character":       weights["economic_character"],
        "literacy":                 weights["literacy"],
        "natural_resources":        weights["natural_resources"],
        "cultural_profile":         weights["cultural_profile"],
        "development_characteristics": weights["development_characteristics"],
    }
    for ds in dim_scores:
        ds.weight = dim_weight_map.get(ds.name, 0.0)

    # --- Data coverage and confidence ---
    observed_count = sum(
        1 for ds in dim_scores if ds.status != "MISSING"
    )
    total_dims = len(dim_scores)
    data_coverage = observed_count / total_dims if total_dims > 0 else 0.0

    # Confidence: based on data coverage, with additional penalty for
    # semantic being unavailable
    base_confidence = data_coverage
    if not semantic_available:
        base_confidence *= 0.90  # 10% penalty for missing semantic
    confidence = round(float(base_confidence), 4)

    # --- Weighted civic dimension score ---
    total_civic_weight = sum(
        ds.weight for ds in dim_scores
    )

    if total_civic_weight > 0:
        civic_score = sum(
            ds.score * ds.weight for ds in dim_scores
        ) / total_civic_weight
    else:
        civic_score = 0.5

    # --- Structured similarity ---
    structured_sim = _compute_structured_similarity(target, benchmark)

    # --- Development gap ---
    target_stage = target.stage_info
    benchmark_stage = benchmark.stage_info
    dev_gap = development_gap(target_stage, benchmark_stage)

    # --- Development stage compatibility score ---
    dev_ds = next(
        (ds for ds in dim_scores if ds.name == "development_characteristics"),
        None,
    )
    stage_compatibility = dev_ds.score if dev_ds else 0.5

    # --- Composite score ---
    composite = (
        civic_score * total_civic_weight
        + semantic_sim * weights["semantic"]
        + structured_sim * weights["structured"]
    )

    # Apply coverage penalty: missing data reduces overall score
    coverage_penalty = data_coverage ** 1.5
    composite = composite * (0.5 + 0.5 * coverage_penalty)
    composite = float(max(0.0, min(1.0, composite)))

    # --- Validity rerank penalty ---
    if not is_valid_benchmark(target_stage, benchmark_stage):
        composite *= 0.3  # severe penalty

    # --- Explanation ---
    similarities = build_similarities(dim_scores, target.district_name, benchmark.district_name)
    differences = build_differences(
        dim_scores, target_stage, benchmark_stage,
        target.district_name, benchmark.district_name, dev_gap,
    )
    transferable, non_transferable, transferability_assessment = build_transferability(
        dim_scores, target_stage, benchmark, target.district_name, benchmark.district_name
    )
    evidence = build_evidence(dim_scores, target_stage, benchmark_stage, benchmark)

    # Evidence quality
    if confidence >= 0.75:
        ev_quality = "high"
    elif confidence >= 0.45:
        ev_quality = "medium"
    else:
        ev_quality = "low"

    return RankedBenchmarkCandidate(
        rank=0,  # set after sorting
        benchmark_name=benchmark.district_name,
        benchmark_state=benchmark.state,
        benchmark_district_id=benchmark.district_id,
        overall_suitability_score=round(composite, 4),
        semantic_similarity=round(semantic_sim, 4),
        structured_similarity=round(structured_sim, 4),
        development_stage_compatibility=round(stage_compatibility, 4),
        development_gap_score=round(dev_gap, 2),
        dimension_scores=dim_scores,
        data_coverage=round(data_coverage, 4),
        confidence=round(confidence, 4),
        evidence_quality=ev_quality,
        similarities=similarities,
        differences=differences,
        transferable_characteristics=transferable,
        non_transferable_characteristics=non_transferable,
        transferability_assessment=transferability_assessment,
        evidence=evidence,
    )


# ============================================================================
# PUBLIC API — run_module1
# ============================================================================

def run_module1(
    target_name: str,
    target_state: str,
    *,
    top_k: int = 5,
    weights: dict[str, float] | None = None,
    # Optional overrides for seed-level data
    override_population: int | None = None,
    override_literacy_rate: float | None = None,
    override_rural_pct: float | None = None,
    override_terrain: str | None = None,
    override_climate: str | None = None,
    override_primary_occupations: list[str] | None = None,
    override_natural_resources: list[str] | None = None,
    override_cultural_profile: str | None = None,
    override_infrastructure_index: float | None = None,
    override_health_index: float | None = None,
    override_education_index: float | None = None,
    override_st_pct: float | None = None,
) -> Module1Result:
    """
    Run Module 1: Ideal City Matching Engine.

    Parameters
    ----------
    target_name : Official district name
    target_state : State or Union Territory
    top_k : Number of ranked candidates to return (default 5)
    weights : Optional weight override dict (must sum to 1.0)
    override_* : Optional field overrides from rich seed data

    Returns
    -------
    Module1Result — fully structured output for Module 2 handoff.
    """
    if weights is None:
        weights = dict(DEFAULT_WEIGHTS)

    if abs(sum(weights.values()) - 1.0) > 1e-4:
        raise ValueError(
            f"Weights must sum to 1.0, got {sum(weights.values()):.6f}"
        )

    top_k = max(1, min(top_k, MAX_CANDIDATES_TO_RETURN))
    limitations: list[str] = []

    # -------------------------------------------------------------------
    # STEP 1: Resolve target profile
    # -------------------------------------------------------------------
    target = _resolve_target(
        target_name=target_name,
        target_state=target_state,
        override_population=override_population,
        override_literacy_rate=override_literacy_rate,
        override_rural_pct=override_rural_pct,
        override_terrain=override_terrain,
        override_climate=override_climate,
        override_primary_occupations=override_primary_occupations,
        override_natural_resources=override_natural_resources,
        override_cultural_profile=override_cultural_profile,
        override_infrastructure_index=override_infrastructure_index,
        override_health_index=override_health_index,
        override_education_index=override_education_index,
        override_st_pct=override_st_pct,
    )

    if target.terrain is None:
        limitations.append(
            f"Terrain data not available for {target_name}. "
            "Terrain dimension will receive MISSING status."
        )
    if not target.primary_occupations:
        limitations.append(
            f"Primary occupation data not available for {target_name}. "
            "Economic character dimension will receive MISSING status."
        )
    if not target.natural_resources:
        limitations.append(
            f"Natural resource data not available for {target_name}. "
            "Natural resources dimension will receive MISSING status."
        )

    # -------------------------------------------------------------------
    # STEP 2: Build candidate pool
    # -------------------------------------------------------------------
    candidates = build_candidate_pool(
        target_district_name=target_name,
        target_state=target_state,
        target_stage=target.stage_info,
        exclude_district_id=target.district_id,
    )

    if not candidates:
        limitations.append(
            f"No benchmark candidates found for target '{target_name}, {target_state}' "
            f"(stage={target.stage_info.stage}). Returning empty result."
        )
        return Module1Result(
            target_city=target_name,
            target_state=target_state,
            target_district_id=target.district_id,
            target_development_stage=target.stage_info,
            target_population=target.population,
            target_literacy_rate=target.literacy_rate,
            target_rural_pct=target.rural_pct,
            target_st_pct=target.st_pct,
            target_terrain=target.terrain,
            target_climate=target.climate,
            target_primary_occupations=target.primary_occupations,
            target_natural_resources=target.natural_resources,
            target_cultural_profile=target.cultural_profile,
            ranked_candidates=[],
            selected_benchmark=_empty_benchmark(),
            algorithm_version=ALGORITHM_VERSION,
            weights_used=weights,
            run_timestamp=datetime.now(timezone.utc).isoformat(),
            run_id=_compute_run_id(target.district_id, ALGORITHM_VERSION, weights),
            limitations=limitations,
        )

    summary = pool_summary(candidates)
    if summary["total_candidates"] < 3:
        limitations.append(
            f"Small benchmark pool ({summary['total_candidates']} candidates)."
        )

    # -------------------------------------------------------------------
    # STEP 3: Real Qwen Semantic Embedding Similarity
    # -------------------------------------------------------------------
    semantic_available = False
    candidate_semantic_scores: dict[str, float] = {}

    try:
        from app.ai.embedding_engine import embed_texts
        import numpy as np

        t_text = (
            f"{target.district_name} {target.state}: "
            f"terrain {target.terrain or ''}, climate {target.climate or ''}, "
            f"cultural profile {target.cultural_profile or ''}, "
            f"occupations {' '.join(target.primary_occupations)}, "
            f"natural resources {' '.join(target.natural_resources)}"
        )

        cand_texts = [
            f"{c.district_name} {c.state}: "
            f"terrain {c.terrain or ''}, climate {c.climate or ''}, "
            f"cultural profile {c.cultural_profile or ''}, "
            f"occupations {' '.join(c.primary_occupations)}, "
            f"natural resources {' '.join(c.natural_resources)}"
            for c in candidates
        ]

        all_embs = embed_texts([t_text] + cand_texts)
        t_emb = all_embs[0]
        norm_t = np.linalg.norm(t_emb)

        if norm_t > 0:
            for idx, c in enumerate(candidates):
                c_emb = all_embs[idx + 1]
                norm_c = np.linalg.norm(c_emb)
                if norm_c > 0:
                    sim = float(np.dot(t_emb, c_emb) / (norm_t * norm_c))
                    sim = max(0.0, min(1.0, sim))
                    candidate_semantic_scores[c.district_id] = round(sim, 4)
                else:
                    candidate_semantic_scores[c.district_id] = 0.5
            semantic_available = True
        else:
            limitations.append("Target embedding vector was zero. Neutral semantic score applied.")

    except Exception as err:
        semantic_available = False
        limitations.append(
            f"Semantic similarity (Qwen3-Embedding) unavailable: {err}. "
            "Semantic score set to 0.5 (neutral)."
        )

    # -------------------------------------------------------------------
    # STEP 4: Score all candidates
    # -------------------------------------------------------------------
    scored: list[RankedBenchmarkCandidate] = []

    for benchmark in candidates:
        sem_sim = candidate_semantic_scores.get(benchmark.district_id, 0.5)
        candidate_result = _score_candidate(
            target=target,
            benchmark=benchmark,
            weights=weights,
            semantic_available=semantic_available,
            semantic_sim=sem_sim,
        )
        scored.append(candidate_result)

    # -------------------------------------------------------------------
    # STEP 5: Sort and rank (deterministic tie-breaking)
    # -------------------------------------------------------------------
    scored.sort(
        key=lambda c: (
            -c.overall_suitability_score,  # primary: highest score first
            -c.data_coverage,              # secondary: most data coverage first
            -c.development_gap_score,      # tertiary: larger dev gap first
            c.benchmark_district_id,       # quaternary: lexicographic, deterministic
        )
    )

    # Assign ranks
    for i, c in enumerate(scored):
        object.__setattr__(c, "rank", i + 1)

    top_candidates = scored[:top_k]

    # -------------------------------------------------------------------
    # STEP 6: Build result
    # -------------------------------------------------------------------
    run_timestamp = datetime.now(timezone.utc).isoformat()
    run_id = _compute_run_id(target.district_id, ALGORITHM_VERSION, weights)

    selected = top_candidates[0] if top_candidates else _empty_benchmark()

    return Module1Result(
        target_city=target_name,
        target_state=target_state,
        target_district_id=target.district_id,
        target_development_stage=target.stage_info,
        target_population=target.population,
        target_literacy_rate=target.literacy_rate,
        target_rural_pct=target.rural_pct,
        target_st_pct=target.st_pct,
        target_terrain=target.terrain,
        target_climate=target.climate,
        target_primary_occupations=target.primary_occupations,
        target_natural_resources=target.natural_resources,
        target_cultural_profile=target.cultural_profile,
        ranked_candidates=top_candidates,
        selected_benchmark=selected,
        algorithm_version=ALGORITHM_VERSION,
        weights_used=weights,
        run_timestamp=run_timestamp,
        run_id=run_id,
        limitations=limitations,
    )


def _empty_benchmark() -> RankedBenchmarkCandidate:
    """Return a placeholder RankedBenchmarkCandidate when no candidates exist."""
    return RankedBenchmarkCandidate(
        rank=0,
        benchmark_name="",
        benchmark_state="",
        benchmark_district_id="",
        overall_suitability_score=0.0,
        semantic_similarity=0.5,
        structured_similarity=0.0,
        development_stage_compatibility=0.0,
        development_gap_score=0.0,
        dimension_scores=[],
        data_coverage=0.0,
        confidence=0.0,
        evidence_quality="low",
        similarities=["No benchmark candidates available."],
        differences=["No benchmark candidates available."],
        transferable_characteristics=[],
        non_transferable_characteristics=[],
        transferability_assessment="No benchmark available.",
        evidence=[],
    )
