"""
CivicIntel — Module 1: Benchmark Pool Builder

Constructs the candidate benchmark pool from the development dataset
(all_india_districts_development.csv — 85 districts).

Why 85 districts instead of all 781?
--------------------------------------
The 781-district repository has strong Census demographic coverage but
lacks qualitative civic data (terrain, occupations, resources, culture).
The 85 development-data districts have at least population, literacy,
rural%, area, and density — the minimum needed for meaningful comparison.

For districts with civic enrichment catalogue entries, qualitative
dimensions are available. For others, those dimensions will be MISSING.

Filtering rules (implementation decisions)
------------------------------------------
1. Exclude the target district itself (no self-match)
2. Exclude districts classified ASPIRATIONAL (they cannot serve as benchmarks)
3. Include DEVELOPING, TRANSITIONAL, and DEVELOPED districts
4. Validity check: benchmark composite score must be ≥ MIN_DEVELOPMENT_GAP
   higher than target (from development_stage_classifier)

Additional pre-screen option (reduces comparison overhead)
----------------------------------------------------------
terrain_compatible_only: if True, exclude terrain codes with similarity < 0.2
to the target terrain. This is a pre-screen, not a hard cutoff.
"""

from __future__ import annotations

import csv
from pathlib import Path

from app.ai.module1.development_stage_classifier import (
    DevelopmentStageInfo,
    classify_stage,
    is_valid_benchmark,
)
from app.ai.module1.module1_result import EvidenceClaim
from app.data.civic_enrichment.civic_enrichment_catalogue import (
    CivicAnnotation,
    get_civic_annotation,
)

# ============================================================================
# CONSTANTS
# ============================================================================

DEVELOPMENT_CSV = (
    Path(__file__).parent.parent.parent.parent  # project root
    / "app" / "data" / "all_india_districts_development.csv"
)

# Sentinel value — only districts with this "Value_Status" are baseline-quality
VALID_VALUE_STATUSES = {"Official Baseline", "Estimated Baseline"}


# ============================================================================
# CANDIDATE RECORD
# ============================================================================

class BenchmarkCandidate:
    """
    Lightweight holder for one candidate from the benchmark pool.
    Carries all data needed by the scoring engine.
    """
    __slots__ = (
        "district_id",
        "district_name",
        "state",
        "population",
        "literacy_rate",
        "rural_pct",
        "urban_pct",
        "area_sq_km",
        "density",
        "annotation",
        "stage_info",
        "csv_source",
    )

    def __init__(
        self,
        district_id: str,
        district_name: str,
        state: str,
        population: int | None,
        literacy_rate: float | None,
        rural_pct: float | None,
        urban_pct: float | None,
        area_sq_km: float | None,
        density: float | None,
        annotation: CivicAnnotation | None,
        stage_info: DevelopmentStageInfo,
        csv_source: str,
    ) -> None:
        self.district_id = district_id
        self.district_name = district_name
        self.state = state
        self.population = population
        self.literacy_rate = literacy_rate
        self.rural_pct = rural_pct
        self.urban_pct = urban_pct
        self.area_sq_km = area_sq_km
        self.density = density
        self.annotation = annotation
        self.stage_info = stage_info
        self.csv_source = csv_source

    @property
    def terrain(self) -> str | None:
        if self.annotation:
            return self.annotation.get("terrain")  # type: ignore[return-value]
        return None

    @property
    def climate(self) -> str | None:
        if self.annotation:
            return self.annotation.get("climate")  # type: ignore[return-value]
        return None

    @property
    def primary_occupations(self) -> list[str]:
        if self.annotation:
            return list(self.annotation.get("primary_occupations", []))  # type: ignore[call-overload]
        return []

    @property
    def natural_resources(self) -> list[str]:
        if self.annotation:
            return list(self.annotation.get("natural_resources", []))  # type: ignore[call-overload]
        return []

    @property
    def cultural_profile(self) -> str | None:
        if self.annotation:
            return self.annotation.get("cultural_profile")  # type: ignore[return-value]
        return None

    @property
    def infrastructure_index(self) -> float | None:
        if self.annotation:
            return self.annotation.get("infrastructure_index")  # type: ignore[return-value]
        return None

    @property
    def health_index(self) -> float | None:
        if self.annotation:
            return self.annotation.get("health_index")  # type: ignore[return-value]
        return None

    @property
    def education_index(self) -> float | None:
        if self.annotation:
            return self.annotation.get("education_index")  # type: ignore[return-value]
        return None

    @property
    def st_pct(self) -> float | None:
        # ST% is derived from Census data in the development CSV (not available there)
        # Only available via annotation or seed data
        return None

    def __repr__(self) -> str:
        return (
            f"BenchmarkCandidate({self.state}/{self.district_name}, "
            f"stage={self.stage_info.stage}, "
            f"score={self.stage_info.composite_score})"
        )


# ============================================================================
# CSV LOADER
# ============================================================================

def _safe_float(value: Any) -> float | None:
    """Convert CSV value to float, returning None on failure."""
    if value is None:
        return None
    try:
        f = float(str(value).strip())
        if not (f == f):  # NaN check
            return None
        return f
    except (ValueError, TypeError):
        return None


def _safe_int(value: Any) -> int | None:
    f = _safe_float(value)
    if f is None:
        return None
    return int(round(f))


def _load_development_csv(path: Path) -> list[dict]:
    """Load all_india_districts_development.csv rows."""
    if not path.exists():
        raise FileNotFoundError(
            f"Development dataset not found: {path}. "
            "Expected: app/data/all_india_districts_development.csv"
        )
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))
    return rows


# ============================================================================
# REGISTRY LOOKUP (for CivicIntel_District_ID)
# ============================================================================

_REGISTRY_CACHE: dict[tuple[str, str], str] | None = None


def _load_registry() -> dict[tuple[str, str], str]:
    """
    Load the district registry to map (state, district) → CivicIntel_District_ID.
    Returns {} if the registry file is missing (graceful degradation).
    """
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is not None:
        return _REGISTRY_CACHE

    registry_path = (
        Path(__file__).parent.parent.parent.parent
        / "data" / "evaluation" / "civicintel_india_district_registry.csv"
    )
    if not registry_path.exists():
        _REGISTRY_CACHE = {}
        return _REGISTRY_CACHE

    mapping: dict[tuple[str, str], str] = {}
    with open(registry_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            state = str(row.get("State_Name", "")).strip().lower()
            district = str(row.get("District_Name", "")).strip().lower()
            district_id = str(row.get("CivicIntel_District_ID", "")).strip()
            if state and district and district_id:
                mapping[(state, district)] = district_id

    _REGISTRY_CACHE = mapping
    return mapping


def _resolve_district_id(state: str, district: str) -> str:
    """
    Resolve (state, district) to CivicIntel_District_ID.
    Returns a synthetic ID if not found in registry.
    """
    registry = _load_registry()
    state_n = state.strip().lower()
    district_n = district.strip().lower()

    if (state_n, district_n) in registry:
        return registry[(state_n, district_n)]

    # Fallback: synthetic ID based on state+district hash
    import hashlib
    h = hashlib.md5(f"{state_n}|{district_n}".encode()).hexdigest()[:8]
    return f"SYNTHETIC-{h}"


# ============================================================================
# POOL BUILDER — PUBLIC API
# ============================================================================

def build_candidate_pool(
    target_district_name: str,
    target_state: str,
    target_stage: DevelopmentStageInfo,
    exclude_district_id: str | None = None,
    require_terrain_family: str | None = None,
) -> list[BenchmarkCandidate]:
    """
    Build the benchmark candidate pool across all supported Indian districts.

    Data sources:
    - DistrictProfileRepository (India-wide Census 2011 + district registry)
    - Civic Enrichment Catalogue (qualitative civic annotations)
    - Seed Cities Registry (app/data/seed_cities.py)
    - Development dataset (app/data/all_india_districts_development.csv)

    Parameters
    ----------
    target_district_name : Name of the target district (for exclusion)
    target_state : State of the target district (for exclusion)
    target_stage : DevelopmentStageInfo of the target (for validity filtering)
    exclude_district_id : CivicIntel_District_ID to exclude (self-exclusion)
    require_terrain_family : Optional terrain family code for pre-screen

    Returns
    -------
    List of BenchmarkCandidate objects that pass all filters.
    """
    from app.ai.district_profile_repository import DistrictProfileRepository
    from app.data.seed_cities import ALL_CITY_PROFILES

    repo = DistrictProfileRepository()
    profiles = repo.all_profiles()

    candidates: list[BenchmarkCandidate] = []
    seen_ids: set[str] = set()

    target_name_n = target_district_name.strip().lower()
    target_state_n = target_state.strip().lower()

    for p in profiles:
        state = p.city.state
        district = p.city.name
        district_id = p.city.city_id
        key = (state.strip().lower(), district.strip().lower())

        if not state or not district:
            continue

        # --- Self-exclusion by name/state ---
        if (state.lower() == target_state_n
                and district.lower() == target_name_n):
            continue

        # --- Self-exclusion by district ID ---
        if exclude_district_id and district_id == exclude_district_id:
            continue

        if district_id in seen_ids:
            continue
        seen_ids.add(district_id)

        # --- Civic annotation lookup ---
        annotation = get_civic_annotation(state, district)

        # --- Check seed city profile if available ---
        seed = None
        for s_id, s_prof in ALL_CITY_PROFILES.items():
            s_st = s_prof.city.state.strip().lower()
            s_nm = s_prof.city.name.strip().lower()
            if s_st == key[0] and (s_nm == key[1] or key[1] in s_nm or s_nm in key[1]):
                seed = s_prof
                break

        # Extract numeric fields with fallback to seed data
        population = p.population if p.population is not None else (seed.population if seed else None)
        literacy_rate = p.literacy_rate if p.literacy_rate is not None else (seed.literacy_rate if seed else None)
        
        dev_ind = p.development_indicators or {}
        rural_pct = dev_ind.get("rural_population_pct")
        if rural_pct is None and seed and "rural_population_pct" in seed.development_indicators:
            rural_pct = seed.development_indicators["rural_population_pct"]

        urban_pct = dev_ind.get("urban_population_pct")
        if urban_pct is None and rural_pct is not None:
            urban_pct = max(0.0, 100.0 - rural_pct)

        area_sq_km = dev_ind.get("area_sq_km")
        density = dev_ind.get("density_per_sq_km")
        if density is None and seed and "population_density_per_sqkm" in seed.development_indicators:
            density = seed.development_indicators["population_density_per_sqkm"]

        # Merge seed qualitative data into annotation if annotation not present or sparse
        if seed:
            if annotation is None:
                annotation = CivicAnnotation(
                    terrain=seed.terrain,
                    terrain_status="OBSERVED",
                    terrain_source=seed.source_metadata.get("economy_profile", "Seed cities profile"),
                    climate=seed.climate,
                    climate_status="OBSERVED",
                    climate_source=seed.source_metadata.get("economy_profile", "Seed cities profile"),
                    primary_occupations=seed.primary_occupations,
                    occupations_status="OBSERVED",
                    occupations_source=seed.source_metadata.get("economy_profile", "Seed cities profile"),
                    natural_resources=seed.natural_resources,
                    resources_status="OBSERVED",
                    resources_source=seed.source_metadata.get("natural_resources", "Seed cities profile"),
                    cultural_profile=seed.cultural_profile,
                    cultural_status="OBSERVED",
                    cultural_source=seed.source_metadata.get("cultural_profile", "Seed cities profile"),
                    infrastructure_index=seed.infrastructure_index,
                    health_index=seed.health_index,
                    education_index=seed.education_index,
                    index_status="OBSERVED",
                    index_source=seed.source_metadata.get("infrastructure_index", "NITI Aayog ADP estimate"),
                )

        # Source provenance string
        csv_source = "DistrictProfileRepository (Census 2011)"
        if p.source_metadata and "Development_Source" in p.source_metadata:
            csv_source = p.source_metadata["Development_Source"]
        if annotation:
            csv_source += " + Civic Enrichment Catalogue"

        # --- Classify development stage ---
        stage_info = classify_stage(
            district_id=district_id,
            district_name=district,
            state=state,
            literacy_rate=literacy_rate,
            rural_pct=rural_pct,
            annotation=annotation,
        )

        # --- Benchmark stage validity filter ---
        # Benchmarks must be at least TRANSITIONAL or DEVELOPED stage
        # when target is DEVELOPING or ASPIRATIONAL
        if target_stage.stage in ("ASPIRATIONAL", "DEVELOPING") and stage_info.stage in ("ASPIRATIONAL", "DEVELOPING"):
            continue

        # --- General validity check: benchmark must be more developed than target ---
        if not is_valid_benchmark(target_stage, stage_info):
            continue

        candidate = BenchmarkCandidate(
            district_id=district_id,
            district_name=district,
            state=state,
            population=population,
            literacy_rate=literacy_rate,
            rural_pct=rural_pct,
            urban_pct=urban_pct,
            area_sq_km=area_sq_km,
            density=density,
            annotation=annotation,
            stage_info=stage_info,
            csv_source=csv_source,
        )

        candidates.append(candidate)

    return candidates


def pool_summary(candidates: list[BenchmarkCandidate]) -> dict:
    """Return summary statistics about the candidate pool."""
    stages = {}
    for c in candidates:
        stage = c.stage_info.stage
        stages[stage] = stages.get(stage, 0) + 1

    with_annotation = sum(1 for c in candidates if c.annotation is not None)
    with_terrain = sum(1 for c in candidates if c.terrain is not None)
    with_occupations = sum(1 for c in candidates if c.primary_occupations)
    with_resources = sum(1 for c in candidates if c.natural_resources)

    return {
        "total_candidates": len(candidates),
        "by_stage": stages,
        "with_civic_annotation": with_annotation,
        "with_terrain_data": with_terrain,
        "with_occupation_data": with_occupations,
        "with_resource_data": with_resources,
    }
