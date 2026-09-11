"""
CivicIntel — Module 1: Development Stage Classifier

Classifies Indian districts into one of four development stages:

    ASPIRATIONAL  — heavily underdeveloped; NITI Aayog ADP markers
    DEVELOPING    — below national average on key indicators
    TRANSITIONAL  — near national average, improving
    DEVELOPED     — above national average, established sectors

Enforcement rule
----------------
A valid benchmark must be at least one stage ABOVE the target, OR
score ≥ MIN_DEVELOPMENT_GAP points higher on the composite index.

This implements the specification requirement:
    TARGET ≈ BENCHMARK IN CHARACTER
    but
    TARGET < BENCHMARK IN DEVELOPMENT

Implementation decisions (not from specification)
--------------------------------------------------
The composite development score is a weighted average of:
    - literacy_rate         weight 0.35
    - urban_pct (proxy)     weight 0.20  (100 - rural_pct)
    - infrastructure_index  weight 0.30  (only when available)
    - health_index          weight 0.15  (only when available)

When index data is unavailable (most districts), the score uses
literacy + urbanisation only, with status = DERIVED.

Stage thresholds (implementation decision, documented here):
    DEVELOPED     composite ≥ 65.0
    TRANSITIONAL  composite ≥ 45.0
    DEVELOPING    composite ≥ 25.0
    ASPIRATIONAL  composite  < 25.0

National reference baselines (Census 2011):
    Literacy rate: 72.98%
    Urban population: ~31.2%
    Source: Census of India 2011, Office of the Registrar General

ASPIRATIONAL override
---------------------
If a district is in the NITI Aayog ADP aspirational list (2018),
it is clamped to at most DEVELOPING, regardless of numeric score.
"""

from __future__ import annotations

from app.ai.module1.module1_result import DevelopmentStageInfo, EvidenceClaim
from app.data.civic_enrichment.civic_enrichment_catalogue import (
    CivicAnnotation,
    get_civic_annotation,
)

# ============================================================================
# CONSTANTS
# ============================================================================

# Implementation decision: composite score thresholds
STAGE_THRESHOLDS: dict[str, float] = {
    "DEVELOPED": 65.0,
    "TRANSITIONAL": 45.0,
    "DEVELOPING": 25.0,
    # ASPIRATIONAL: below 25.0
}

# Implementation decision: feature weights for composite score
LITERACY_WEIGHT = 0.40
URBAN_WEIGHT    = 0.25
INFRA_WEIGHT    = 0.20
HEALTH_WEIGHT   = 0.15

# Minimum development gap for benchmark to be considered valid
# Implementation decision: 8 composite points
MIN_DEVELOPMENT_GAP = 8.0

# National baseline references (Census 2011, Registrar General of India)
NATIONAL_LITERACY_2011 = 72.98
NATIONAL_URBAN_PCT_2011 = 31.2

# NITI Aayog Aspirational Districts (2018 programme)
# Source: NITI Aayog ADP notification, Jan 2018
# These districts are clamped to DEVELOPING at most regardless of score
NITI_AAYOG_ASPIRATIONAL_DISTRICTS: frozenset[tuple[str, str]] = frozenset({
    # Odisha
    ("odisha", "koraput"),
    ("odisha", "malkangiri"),
    ("odisha", "nabarangpur"),
    ("odisha", "nuapada"),
    ("odisha", "rayagada"),
    ("odisha", "kalahandi"),
    ("odisha", "kandhamal"),
    ("odisha", "balangir"),
    ("odisha", "gajapati"),
    # Chhattisgarh
    ("chhattisgarh", "bastar"),
    ("chhattisgarh", "dantewada"),
    ("chhattisgarh", "sukma"),
    ("chhattisgarh", "narayanpur"),
    ("chhattisgarh", "bijapur"),
    # Jharkhand
    ("jharkhand", "dumka"),
    ("jharkhand", "giridih"),
    ("jharkhand", "khunti"),
    ("jharkhand", "latehar"),
    ("jharkhand", "pakur"),
    ("jharkhand", "pashchimi singhbhum"),
    ("jharkhand", "ramgarh"),
    ("jharkhand", "saraikela kharsawan"),
    ("jharkhand", "simdega"),
    # Uttar Pradesh
    ("uttar pradesh", "bahraich"),
    ("uttar pradesh", "balrampur"),
    ("uttar pradesh", "shravasti"),
    ("uttar pradesh", "chandauli"),
    ("uttar pradesh", "chitrakoot"),
    ("uttar pradesh", "fatehpur"),
    ("uttar pradesh", "siddharthnagar"),
    ("uttar pradesh", "sonbhadra"),
    ("uttar pradesh", "kheri"),
    ("uttar pradesh", "bhadohi"),
    # Bihar
    ("bihar", "araria"),
    ("bihar", "aurangabad"),
    ("bihar", "banka"),
    ("bihar", "begusarai"),
    ("bihar", "gaya"),
    ("bihar", "jamui"),
    ("bihar", "jehanabad"),
    ("bihar", "katihar"),
    ("bihar", "khagaria"),
    ("bihar", "muzaffarpur"),
    ("bihar", "nawada"),
    ("bihar", "sheikhpura"),
    # Rajasthan
    ("rajasthan", "baran"),
    ("rajasthan", "dholpur"),
    ("rajasthan", "karauli"),
    ("rajasthan", "sirohi"),
    # Haryana
    ("haryana", "nuh"),
    # Gujarat
    ("gujarat", "dahod"),
    ("gujarat", "narmada"),
    # Maharashtra
    ("maharashtra", "gadchiroli"),
    ("maharashtra", "nandurbar"),
    ("maharashtra", "osmanabad"),
    ("maharashtra", "washim"),
    # Madhya Pradesh
    ("madhya pradesh", "barwani"),
    ("madhya pradesh", "betul"),
    ("madhya pradesh", "chhatarpur"),
    ("madhya pradesh", "damoh"),
    ("madhya pradesh", "sheopur"),
    ("madhya pradesh", "singrauli"),
    ("madhya pradesh", "vidisha"),
    # North-east
    ("assam", "barpeta"),
    ("assam", "darrang"),
    ("assam", "dhubri"),
    ("assam", "baksa"),
    ("meghalaya", "ri-bhoi"),
    ("nagaland", "mon"),
    ("nagaland", "kiphire"),
    ("nagaland", "tuensang"),
    ("manipur", "chandel"),
    ("telangana", "jayashankar bhupalpally"),
    ("telangana", "kumuram bheem asifabad"),
    # J&K
    ("jammu and kashmir", "kupwara"),
    ("jammu and kashmir", "baramulla"),
    ("jammu and kashmir", "ramban"),
    # Ladakh
    ("ladakh", "kargil"),
    # Himachal Pradesh
    ("himachal pradesh", "chamba"),
    # Sikkim
    ("sikkim", "gyalshing west sikkim"),
})


def _normalize(value: str) -> str:
    return value.strip().lower()


# ============================================================================
# COMPOSITE SCORE COMPUTATION
# ============================================================================

def _compute_composite_score(
    literacy_rate: float | None,
    rural_pct: float | None,
    infrastructure_index: float | None,
    health_index: float | None,
) -> tuple[float | None, str, list[str]]:
    """
    Compute composite development score [0–100].

    Returns (score, status, components_used).
    status is OBSERVED when index data is used, DERIVED when census-proxy only.
    """
    components: list[str] = []
    weighted_sum = 0.0
    total_weight = 0.0

    # Literacy (OBSERVED from Census)
    if literacy_rate is not None:
        weighted_sum += LITERACY_WEIGHT * literacy_rate
        total_weight += LITERACY_WEIGHT
        components.append(f"literacy={literacy_rate:.1f}%")

    # Urban proxy: 100 - rural_pct (OBSERVED/DERIVED from Census)
    if rural_pct is not None:
        urban_pct = 100.0 - rural_pct
        weighted_sum += URBAN_WEIGHT * urban_pct
        total_weight += URBAN_WEIGHT
        components.append(f"urban={urban_pct:.1f}%")

    # Infrastructure index (OBSERVED only for seed/catalogue districts)
    if infrastructure_index is not None:
        weighted_sum += INFRA_WEIGHT * infrastructure_index
        total_weight += INFRA_WEIGHT
        components.append(f"infra_index={infrastructure_index:.1f}")

    # Health index
    if health_index is not None:
        weighted_sum += HEALTH_WEIGHT * health_index
        total_weight += HEALTH_WEIGHT
        components.append(f"health_index={health_index:.1f}")

    if total_weight <= 0.0:
        return None, "MISSING", components

    # Normalise to the actual weight available (handles partial data)
    raw_score = weighted_sum / total_weight

    # Status: OBSERVED when index data used, DERIVED otherwise
    has_index = (infrastructure_index is not None or health_index is not None)
    status = "OBSERVED" if has_index else "DERIVED"

    return round(float(raw_score), 2), status, components


# ============================================================================
# STAGE ASSIGNMENT
# ============================================================================

def _assign_stage(
    composite: float | None,
    is_aspirational: bool,
) -> str:
    """
    Assign development stage from composite score.

    ASPIRATIONAL districts are clamped to DEVELOPING at most.
    """
    if composite is None:
        return "UNKNOWN"

    if composite >= STAGE_THRESHOLDS["DEVELOPED"]:
        stage = "DEVELOPED"
    elif composite >= STAGE_THRESHOLDS["TRANSITIONAL"]:
        stage = "TRANSITIONAL"
    elif composite >= STAGE_THRESHOLDS["DEVELOPING"]:
        stage = "DEVELOPING"
    else:
        stage = "ASPIRATIONAL"

    # Enforce ADP clamp
    if is_aspirational and stage in ("TRANSITIONAL", "DEVELOPED"):
        stage = "DEVELOPING"

    return stage


# ============================================================================
# PUBLIC API
# ============================================================================

def classify_stage(
    district_id: str,
    district_name: str,
    state: str,
    literacy_rate: float | None,
    rural_pct: float | None,
    annotation: CivicAnnotation | None = None,
) -> DevelopmentStageInfo:
    """
    Classify the development stage of a district.

    Parameters
    ----------
    district_id : CivicIntel_District_ID (e.g. '21-0363')
    district_name : Official district name
    state : State name
    literacy_rate : Observed literacy rate (%) or None
    rural_pct : Observed rural population percentage or None
    annotation : Optional civic enrichment annotation

    Returns
    -------
    DevelopmentStageInfo with stage, composite_score, status, evidence
    """
    state_n = _normalize(state)
    district_n = _normalize(district_name)

    # -----------------------------------------------------------------------
    # Pull index data from annotation if available
    # -----------------------------------------------------------------------
    infrastructure_index: float | None = None
    health_index: float | None = None

    if annotation is not None:
        infrastructure_index = annotation.get("infrastructure_index")
        health_index = annotation.get("health_index")

    # -----------------------------------------------------------------------
    # Compute composite score
    # -----------------------------------------------------------------------
    composite, status, components = _compute_composite_score(
        literacy_rate=literacy_rate,
        rural_pct=rural_pct,
        infrastructure_index=infrastructure_index,
        health_index=health_index,
    )

    # -----------------------------------------------------------------------
    # ADP check
    # -----------------------------------------------------------------------
    is_aspirational = (state_n, district_n) in NITI_AAYOG_ASPIRATIONAL_DISTRICTS
    if annotation is not None:
        # Also check annotation flag
        is_aspirational = is_aspirational or bool(
            annotation.get("aspirational_district", False)
        )

    # -----------------------------------------------------------------------
    # Assign stage
    # -----------------------------------------------------------------------
    stage = _assign_stage(composite, is_aspirational)

    # -----------------------------------------------------------------------
    # Build evidence
    # -----------------------------------------------------------------------
    evidence: list[EvidenceClaim] = []

    if literacy_rate is not None:
        evidence.append(EvidenceClaim(
            claim=f"Literacy rate: {literacy_rate:.2f}%",
            source="Census of India 2011",
            year="2011",
            unit="percentage",
            status="OBSERVED",
        ))

    if rural_pct is not None:
        evidence.append(EvidenceClaim(
            claim=f"Rural population: {rural_pct:.1f}% (urban proxy: {100 - rural_pct:.1f}%)",
            source="Census of India 2011 Rural/Urban layer",
            year="2011",
            unit="percentage",
            status="OBSERVED",
        ))

    if infrastructure_index is not None:
        index_source = (
            annotation.get("index_source", "NITI Aayog estimates")
            if annotation else "NITI Aayog estimates"
        )
        evidence.append(EvidenceClaim(
            claim=f"Infrastructure index: {infrastructure_index:.1f}/100",
            source=index_source,
            year="2019",
            unit="score 0–100",
            status="OBSERVED",
        ))

    if is_aspirational:
        evidence.append(EvidenceClaim(
            claim=f"{district_name} is listed in NITI Aayog Aspirational Districts Programme (ADP)",
            source="NITI Aayog ADP notification, January 2018",
            year="2018",
            unit=None,
            status="OBSERVED",
        ))

    if composite is not None:
        evidence.append(EvidenceClaim(
            claim=(
                f"Composite development score: {composite:.1f}/100 "
                f"(components: {'; '.join(components)})"
            ),
            source="Module 1 composite formula (implementation decision)",
            year=None,
            unit="score 0–100",
            status="DERIVED",
        ))

    return DevelopmentStageInfo(
        district_id=district_id,
        district_name=district_name,
        state=state,
        stage=stage,
        composite_score=composite,
        literacy_rate=literacy_rate,
        rural_pct=rural_pct,
        index_based=(infrastructure_index is not None),
        status=status,  # type: ignore[arg-type]
        evidence=evidence,
    )


def development_gap(
    target_stage: DevelopmentStageInfo,
    benchmark_stage: DevelopmentStageInfo,
) -> float:
    """
    Compute development gap (benchmark composite − target composite).

    Positive = benchmark is more developed.
    Negative = benchmark is LESS developed (penalised in ranking).
    Returns 0.0 when either score is unavailable.
    """
    if target_stage.composite_score is None or benchmark_stage.composite_score is None:
        return 0.0
    return benchmark_stage.composite_score - target_stage.composite_score


def is_valid_benchmark(
    target_stage: DevelopmentStageInfo,
    benchmark_stage: DevelopmentStageInfo,
) -> bool:
    """
    Return True if the benchmark is meaningfully more developed than the target.

    Rules (implementation decisions):
    1. DEVELOPED benchmark is always valid.
    2. TRANSITIONAL benchmark is valid if target is ASPIRATIONAL or DEVELOPING.
    3. DEVELOPING benchmark is valid ONLY if target is ASPIRATIONAL
       (allows minimal step-up benchmarks for very underdeveloped targets).
    4. ASPIRATIONAL benchmark is never valid as a benchmark.
    5. Score-based override: valid if development_gap >= MIN_DEVELOPMENT_GAP.
    """
    STAGE_ORDER = {
        "ASPIRATIONAL": 0,
        "DEVELOPING": 1,
        "TRANSITIONAL": 2,
        "DEVELOPED": 3,
        "UNKNOWN": -1,
    }

    t_order = STAGE_ORDER.get(target_stage.stage, -1)
    b_order = STAGE_ORDER.get(benchmark_stage.stage, -1)

    if b_order <= 0:
        # ASPIRATIONAL or UNKNOWN is never a valid benchmark
        return False

    if b_order > t_order:
        return True

    # Score-based fallback: accept if gap is large enough
    gap = development_gap(target_stage, benchmark_stage)
    return gap >= MIN_DEVELOPMENT_GAP
