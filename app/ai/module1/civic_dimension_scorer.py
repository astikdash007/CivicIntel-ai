"""
CivicIntel — Module 1: Civic Dimension Scorer

Scores the 8 civic comparison dimensions between a target district
and a benchmark district.

Each dimension returns a DimensionScore containing:
- score [0, 1]
- status: OBSERVED | DERIVED | MISSING
- match_detail: specific explanation
- evidence: per-claim provenance

Missing data policy
-------------------
If EITHER profile lacks data for a dimension, the dimension receives
status=MISSING and the score is neutral (0.5) so it does not bias the
composite, but data_coverage is reduced and confidence is penalised.

Score of 0.5 for MISSING dimensions is an implementation decision.
It prevents missing data from either inflating or deflating the total.
The coverage penalty in matching_engine.py handles the actual penalisation.

Terrain taxonomy similarity matrix
------------------------------------
Implementation decision: defined by ecological/physical adjacency.
The matrix is symmetric and values range from 0.0 to 1.0.
A district with MISSING terrain gets score=0.5, status=MISSING.
"""

from __future__ import annotations

import math
from typing import Any

from app.ai.module1.module1_result import DimensionScore, EvidenceClaim
from app.data.civic_enrichment.civic_enrichment_catalogue import CivicAnnotation

# ============================================================================
# CONSTANTS — IMPLEMENTATION DECISIONS (documented here)
# ============================================================================

# Neutral score for MISSING dimensions — does not bias composite
MISSING_NEUTRAL_SCORE = 0.5

# Literacy range tolerance: differences within this band = near-perfect match
# Implementation decision: 15pp = high similarity, 40pp = acceptable
LITERACY_HIGH_SIMILARITY_BAND = 15.0
LITERACY_ACCEPTABLE_BAND = 40.0

# Population log-scale: within 1 order of magnitude = similar scale
# Implementation decision
POPULATION_LOG_CLOSE_BAND = 1.0   # within 10x
POPULATION_LOG_FAR_BAND   = 3.0   # beyond 1000x = very different

# Minimum Jaccard overlap for occupation match to contribute positively
MIN_JACCARD_OVERLAP = 0.0  # any overlap contributes

# ============================================================================
# TERRAIN TAXONOMY
# ============================================================================

# Terrain codes used in seed data and catalogue
# Implementation decision: codes below, similarity defined by adjacency

TERRAIN_SIMILARITY_MATRIX: dict[tuple[str, str], float] = {
    # Identical = 1.0 (handled automatically below)

    # Hilly variants
    ("hilly", "hilly_forested"):          0.85,
    ("hilly", "hilly_western_ghats"):     0.80,
    ("hilly", "hilly_himalayan"):         0.75,
    ("hilly", "mixed_hilly_plains"):      0.70,
    ("hilly", "plateau_western_ghats"):   0.65,
    ("hilly", "plateau_chotanagpur"):     0.65,
    ("hilly", "hilly_northeast"):         0.75,
    ("hilly", "hilly_eastern_gujarat"):   0.70,
    ("hilly", "hilly_vindhya"):           0.72,
    ("hilly", "plains_aravalli"):         0.30,
    ("hilly", "plains"):                  0.20,
    ("hilly", "plains_terai"):            0.15,
    ("hilly", "plains_alluvial"):         0.10,
    ("hilly", "plains_brahmaputra"):      0.10,
    ("hilly", "plains_deccan"):           0.25,
    ("hilly", "coastal_western_ghats"):   0.60,
    ("hilly", "desert"):                  0.05,
    ("hilly", "plains_semi_arid"):        0.15,
    ("hilly", "plains_himalayan_foothills"): 0.40,
    ("hilly", "sub_alpine_temperate"):    0.65,

    # Hilly-forested vs others
    ("hilly_forested", "hilly_western_ghats"):  0.80,
    ("hilly_forested", "hilly_himalayan"):      0.70,
    ("hilly_forested", "mixed_hilly_plains"):   0.65,
    ("hilly_forested", "plateau_western_ghats"):0.60,
    ("hilly_forested", "hilly_northeast"):      0.80,
    ("hilly_forested", "plateau_chotanagpur"):  0.65,
    ("hilly_forested", "coastal_western_ghats"):0.55,
    ("hilly_forested", "plains"):               0.10,
    ("hilly_forested", "desert"):               0.05,
    ("hilly_forested", "hilly_eastern_gujarat"):0.70,
    ("hilly_forested", "hilly_vindhya"):        0.75,

    # Hilly-western_ghats vs others
    ("hilly_western_ghats", "plateau_western_ghats"): 0.85,
    ("hilly_western_ghats", "coastal_western_ghats"):  0.75,
    ("hilly_western_ghats", "hilly_himalayan"):        0.70,
    ("hilly_western_ghats", "hilly_northeast"):        0.65,
    ("hilly_western_ghats", "mixed_hilly_plains"):     0.65,
    ("hilly_western_ghats", "plateau_chotanagpur"):    0.60,
    ("hilly_western_ghats", "plains"):                 0.10,
    ("hilly_western_ghats", "desert"):                 0.05,

    # Plateau variants
    ("plateau_western_ghats", "coastal_western_ghats"): 0.80,
    ("plateau_western_ghats", "plateau_chotanagpur"):    0.65,
    ("plateau_western_ghats", "mixed_hilly_plains"):     0.60,
    ("plateau_western_ghats", "hilly_himalayan"):        0.55,
    ("plateau_western_ghats", "plains"):                 0.15,

    ("plateau_chotanagpur", "hilly_northeast"):  0.60,
    ("plateau_chotanagpur", "hilly_vindhya"):    0.65,
    ("plateau_chotanagpur", "plains_deccan"):    0.45,
    ("plateau_chotanagpur", "plains"):           0.20,

    # Coastal
    ("coastal_western_ghats", "plains"):         0.25,
    ("coastal_western_ghats", "hilly_himalayan"):0.40,
    ("coastal_western_ghats", "mixed_hilly_plains"):0.50,

    # Plains variants
    ("plains", "plains_terai"):          0.80,
    ("plains", "plains_alluvial"):       0.85,
    ("plains", "plains_brahmaputra"):    0.75,
    ("plains", "plains_deccan"):         0.70,
    ("plains", "plains_semi_arid"):      0.60,
    ("plains", "plains_aravalli"):       0.55,
    ("plains", "plains_himalayan_foothills"): 0.60,
    ("plains", "desert"):                0.20,

    ("plains_terai", "plains_alluvial"):   0.85,
    ("plains_terai", "plains_brahmaputra"):0.80,
    ("plains_terai", "plains_himalayan_foothills"): 0.70,

    # Desert
    ("desert", "plains_semi_arid"):  0.45,
    ("desert", "plains"):            0.20,

    # Northeast hilly
    ("hilly_northeast", "hilly_himalayan"):   0.75,
    ("hilly_northeast", "sub_alpine_temperate"): 0.60,

    # Himalayan
    ("hilly_himalayan", "sub_alpine_temperate"): 0.85,
    ("hilly_himalayan", "plateau_chotanagpur"):  0.40,
}


def _terrain_similarity(terrain_a: str | None, terrain_b: str | None) -> float:
    """
    Return terrain similarity in [0, 1].

    Returns MISSING_NEUTRAL_SCORE if either is None.
    Returns 1.0 for identical terrains.
    Looks up TERRAIN_SIMILARITY_MATRIX (symmetric).
    Returns 0.15 for any pair not explicitly defined (distant terrains).
    """
    if terrain_a is None or terrain_b is None:
        return MISSING_NEUTRAL_SCORE

    a = terrain_a.strip().lower()
    b = terrain_b.strip().lower()

    if a == b:
        return 1.0

    pair = (a, b)
    rev  = (b, a)
    if pair in TERRAIN_SIMILARITY_MATRIX:
        return TERRAIN_SIMILARITY_MATRIX[pair]
    if rev in TERRAIN_SIMILARITY_MATRIX:
        return TERRAIN_SIMILARITY_MATRIX[rev]

    # Default for undefined terrain pairs — assume distant
    return 0.15


# ============================================================================
# CLIMATE CODES & SIMILARITY
# ============================================================================

# Climate family groupings
# Implementation decision: defined by Köppen-like proximity
CLIMATE_FAMILIES: dict[str, str] = {
    "tropical_wet":           "tropical",
    "tropical_humid":         "tropical",
    "tropical_coastal":       "tropical",
    "cool_heavy_rainfall":    "tropical_montane",
    "salubrious_heavy_rainfall": "tropical_montane",
    "extreme_tropical":       "tropical",
    "hot_semi_arid":          "semi_arid",
    "semi_arid":              "semi_arid",
    "arid_desert":            "arid",
    "subtropical_humid":      "subtropical",
    "subtropical_continental":"subtropical",
    "subtropical_montane":    "subtropical_montane",
    "temperate_montane":      "temperate",
    "sub_alpine_temperate":   "alpine",
    "tropical_continental":   "subtropical",
}

FAMILY_SIMILARITY: dict[tuple[str, str], float] = {
    ("tropical", "tropical"):           1.0,
    ("tropical", "tropical_montane"):   0.75,
    ("tropical", "subtropical"):        0.55,
    ("tropical", "semi_arid"):          0.30,
    ("tropical", "arid"):               0.10,
    ("tropical", "temperate"):          0.20,
    ("tropical", "alpine"):             0.10,
    ("tropical_montane", "tropical_montane"): 1.0,
    ("tropical_montane", "subtropical"): 0.60,
    ("tropical_montane", "temperate"):  0.45,
    ("tropical_montane", "semi_arid"):  0.25,
    ("subtropical", "subtropical"):     1.0,
    ("subtropical", "semi_arid"):       0.55,
    ("subtropical", "temperate"):       0.50,
    ("subtropical", "subtropical_montane"): 0.70,
    ("subtropical", "arid"):            0.20,
    ("subtropical_montane", "subtropical_montane"): 1.0,
    ("subtropical_montane", "temperate"): 0.65,
    ("semi_arid", "semi_arid"):         1.0,
    ("semi_arid", "arid"):              0.60,
    ("semi_arid", "temperate"):         0.30,
    ("arid", "arid"):                   1.0,
    ("temperate", "temperate"):         1.0,
    ("temperate", "alpine"):            0.60,
    ("alpine", "alpine"):               1.0,
}


def _climate_similarity(climate_a: str | None, climate_b: str | None) -> float:
    if climate_a is None or climate_b is None:
        return MISSING_NEUTRAL_SCORE

    a = climate_a.strip().lower()
    b = climate_b.strip().lower()

    if a == b:
        return 1.0

    fam_a = CLIMATE_FAMILIES.get(a, "unknown")
    fam_b = CLIMATE_FAMILIES.get(b, "unknown")

    if fam_a == fam_b:
        return 0.85  # same family, different code

    pair = (fam_a, fam_b)
    rev  = (fam_b, fam_a)
    if pair in FAMILY_SIMILARITY:
        return FAMILY_SIMILARITY[pair]
    if rev in FAMILY_SIMILARITY:
        return FAMILY_SIMILARITY[rev]
    return 0.15


# ============================================================================
# OCCUPATION DOMAIN GROUPING
# ============================================================================

# Implementation decision: occupation keyword → domain mapping
OCCUPATION_DOMAIN_MAP: dict[str, str] = {
    "agriculture":              "agriculture",
    "paddy_cultivation":        "agriculture",
    "cotton_farming":           "agriculture",
    "mango_cultivation":        "horticulture",
    "apple_cultivation":        "horticulture",
    "horticulture":             "horticulture",
    "sugar_cane_cultivation":   "agriculture",
    "turmeric_cultivation":     "agriculture",
    "jute_cultivation":         "agriculture",
    "coffee_cultivation":       "plantation",
    "rubber_plantation":        "plantation",
    "tea_and_spice_farming":    "plantation",
    "spice_farming":            "plantation",
    "agro_forestry":            "forestry",
    "forestry":                 "forestry",
    "forest_product_collection":"forestry",
    "non_timber_forest_products":"forestry",
    "tendu_leaf_collection":    "forestry",
    "fishing":                  "fishing",
    "mining":                   "mining",
    "iron_ore_mining":          "mining",
    "bauxite_mining":           "mining",
    "coal_mining":              "mining",
    "stone_quarrying":          "mining",
    "eco_tourism":              "tourism",
    "tourism":                  "tourism",
    "pilgrimage_tourism":       "tourism",
    "border_trade":             "trade",
    "steel_manufacturing":      "manufacturing",
    "manufacturing":            "manufacturing",
    "services":                 "services",
    "government_administration":"services",
    "tribal_handicraft":        "artisan",
    "tribal_artisan":           "artisan",
    "weaving":                  "artisan",
    "animal_husbandry":         "agriculture",
    "dairy":                    "agriculture",
    "camel_herding":            "agriculture",
    "mulberry_silk_cultivation":"plantation",
    "cross_border_trade":       "trade",
}

# Domain weights for economic character scoring
# Implementation decision: plantation and forestry most relevant for
# tribal/hilly districts; tourism signals development
OCCUPATION_DOMAIN_WEIGHTS: dict[str, float] = {
    "plantation":    1.5,
    "forestry":      1.3,
    "agriculture":   1.0,
    "mining":        1.0,
    "tourism":       1.2,
    "horticulture":  1.1,
    "fishing":       1.0,
    "manufacturing": 1.0,
    "services":      0.8,
    "artisan":       1.0,
    "trade":         0.7,
}


def _normalise_occupation(occ: str) -> str:
    return occ.strip().lower().replace(" ", "_").replace("-", "_")


def _occ_to_domain(occ: str) -> str:
    return OCCUPATION_DOMAIN_MAP.get(_normalise_occupation(occ), "other")


def _occupation_similarity(
    occs_a: list[str] | None,
    occs_b: list[str] | None,
) -> float:
    """
    Weighted Jaccard similarity over occupation domains.
    Returns MISSING_NEUTRAL_SCORE if either list is empty/None.
    """
    if not occs_a or not occs_b:
        return MISSING_NEUTRAL_SCORE

    domains_a = {_occ_to_domain(o) for o in occs_a}
    domains_b = {_occ_to_domain(o) for o in occs_b}

    intersection = domains_a & domains_b
    union        = domains_a | domains_b

    if not union:
        return MISSING_NEUTRAL_SCORE

    # Weighted Jaccard with soft sub-domain affinity
    intersect_weight = sum(
        OCCUPATION_DOMAIN_WEIGHTS.get(d, 1.0) for d in intersection
    )

    # Soft affinity credit for related agricultural & forestry sectors
    if "plantation" in (domains_a ^ domains_b):
        other_domains = domains_b if "plantation" in domains_a else domains_a
        if "agriculture" in other_domains or "horticulture" in other_domains:
            intersect_weight += OCCUPATION_DOMAIN_WEIGHTS.get("plantation", 1.5) * 0.75
        elif "forestry" in other_domains:
            intersect_weight += OCCUPATION_DOMAIN_WEIGHTS.get("plantation", 1.5) * 0.60

    union_weight = sum(
        OCCUPATION_DOMAIN_WEIGHTS.get(d, 1.0) for d in union
    )

    if union_weight <= 0:
        return 0.0

    return float(min(1.0, intersect_weight / union_weight))


# ============================================================================
# RESOURCE SIMILARITY
# ============================================================================

RESOURCE_THEMES: dict[str, str] = {
    "forest":       "forest",
    "forests":      "forest",
    "dense forests":"forest",
    "sal forest":   "forest",
    "bamboo":       "forest",
    "teak":         "forest",
    "timber":       "forest",
    "rosewood":     "forest",
    "coffee":       "plantation",
    "coffee plantation":"plantation",
    "rubber":       "plantation",
    "tea":          "plantation",
    "pepper":       "plantation",
    "cardamom":     "plantation",
    "spices":       "plantation",
    "plantation":   "plantation",
    "biodiversity": "biodiversity",
    "biosphere":    "biodiversity",
    "wildlife":     "biodiversity",
    "national park":"biodiversity",
    "hotspot":      "biodiversity",
    "reserve":      "biodiversity",
    "sanctuary":    "biodiversity",
    "giahs":        "biodiversity",
    "agro-biodiversity": "biodiversity",
    "minerals":     "minerals",
    "mining":       "minerals",
    "bauxite":      "minerals",
    "coal":         "minerals",
    "iron ore":     "minerals",
    "limestone":    "minerals",
    "river":        "water",
    "rivers":       "water",
    "dam":          "water",
    "watershed":    "water",
    "irrigation":   "water",
    "waterfall":    "water",
    "waterfalls":   "water",
    "stream":       "water",
    "streams":      "water",
    "kaveri":       "water",
    "indravati":    "water",
    "hydroelectric":"water",
    "alluvial":     "agriculture_land",
    "fertile":      "agriculture_land",
    "orchard":      "plantation",
    "mango":        "plantation",
    "apple":        "plantation",
    "tourism":      "tourism_asset",
    "heritage":     "tourism_asset",
    "temple":       "tourism_asset",
    "fort":         "tourism_asset",
}

RESOURCE_THEME_WEIGHTS: dict[str, float] = {
    "plantation":      1.5,
    "forest":          1.3,
    "biodiversity":    1.2,
    "minerals":        1.0,
    "water":           1.0,
    "agriculture_land":0.9,
    "tourism_asset":   1.0,
}


def _resource_theme(resource: str) -> str:
    r = resource.strip().lower()
    for keyword, theme in RESOURCE_THEMES.items():
        if keyword in r:
            return theme
    return "other"


def _resource_similarity(
    res_a: list[str] | None,
    res_b: list[str] | None,
) -> float:
    """
    Weighted Jaccard similarity over resource themes.
    Returns MISSING_NEUTRAL_SCORE if either list is empty/None.
    """
    if not res_a or not res_b:
        return MISSING_NEUTRAL_SCORE

    themes_a = {_resource_theme(r) for r in res_a}
    themes_b = {_resource_theme(r) for r in res_b}

    intersection = themes_a & themes_b
    union        = themes_a | themes_b

    if not union:
        return MISSING_NEUTRAL_SCORE

    intersect_weight = sum(
        RESOURCE_THEME_WEIGHTS.get(t, 1.0) for t in intersection
    )
    union_weight = sum(
        RESOURCE_THEME_WEIGHTS.get(t, 1.0) for t in union
    )

    if union_weight <= 0:
        return 0.0

    return float(intersect_weight / union_weight)


# ============================================================================
# CULTURAL SIMILARITY
# ============================================================================

# Cultural keyword groups
CULTURAL_KEYWORDS: dict[str, str] = {
    "tribal":        "tribal",
    "tribe":         "tribal",
    "st population": "tribal",
    "scheduled tribe":"tribal",
    "gond":          "tribal_gond",
    "kondh":         "tribal_kondh",
    "bhil":          "tribal_bhil",
    "munda":         "tribal_munda",
    "khasi":         "tribal_northeast",
    "naga":          "tribal_northeast",
    "bodo":          "tribal_northeast",
    "coffee":        "plantation_culture",
    "kodava":        "plantation_culture",
    "plantation":    "plantation_culture",
    "pastoral":      "pastoral",
    "pilgrimage":    "pilgrimage",
    "heritage":      "heritage",
    "craft":         "craft",
    "handicraft":    "craft",
    "weaving":       "craft",
    "fishing":       "fishing_community",
    "coastal":       "fishing_community",
}


def _extract_cultural_keywords(text: str | None) -> set[str]:
    if not text:
        return set()
    text_l = text.lower()
    found: set[str] = set()
    for keyword, group in CULTURAL_KEYWORDS.items():
        if keyword in text_l:
            found.add(group)
    return found


def _cultural_similarity(
    st_pct_a: float | None,
    st_pct_b: float | None,
    cultural_text_a: str | None,
    cultural_text_b: str | None,
    annotation_a: CivicAnnotation | None,
    annotation_b: CivicAnnotation | None,
) -> tuple[float, str]:
    """
    Cultural similarity combining:
    1. Tribal population overlap (0.6 weight) — OBSERVED/DERIVED from Census
    2. Cultural keyword set overlap (0.4 weight)

    Returns (score, status).
    """
    components = []
    scores = []
    weights = []

    # --- Tribal population component ---
    has_st_a = st_pct_a is not None
    has_st_b = st_pct_b is not None

    # Also check annotation for tribal_district flag
    tribal_a = (
        (annotation_a.get("tribal_district", False) if annotation_a else False)
        or (has_st_a and st_pct_a > 15.0)  # type: ignore[operator]
    )
    tribal_b = (
        (annotation_b.get("tribal_district", False) if annotation_b else False)
        or (has_st_b and st_pct_b > 15.0)  # type: ignore[operator]
    )

    if has_st_a and has_st_b:
        # Both have Census ST%
        pct_a = float(st_pct_a)  # type: ignore[arg-type]
        pct_b = float(st_pct_b)  # type: ignore[arg-type]
        diff = abs(pct_a - pct_b)
        # Score inversely proportional to difference (max 100pp)
        st_score = max(0.0, 1.0 - diff / 60.0)
        scores.append(st_score)
        weights.append(0.6)
        components.append(f"ST%: {pct_a:.1f} vs {pct_b:.1f}")
        status = "OBSERVED"
    elif tribal_a and tribal_b:
        # Both annotated as tribal districts (flag-based)
        scores.append(0.75)
        weights.append(0.4)
        components.append("both marked as tribal districts")
        status = "DERIVED"
    elif tribal_a != tribal_b:
        # One tribal, one not
        scores.append(0.25)
        weights.append(0.3)
        components.append("one tribal, one non-tribal district")
        status = "DERIVED"
    else:
        status = "MISSING"

    # --- Cultural keyword component ---
    kw_a = _extract_cultural_keywords(cultural_text_a)
    kw_b = _extract_cultural_keywords(cultural_text_b)

    if kw_a and kw_b:
        intersection = kw_a & kw_b
        union        = kw_a | kw_b
        kw_score = len(intersection) / len(union)
        scores.append(kw_score)
        weights.append(0.4)
        components.append(f"cultural keywords: {intersection}")

    if not scores:
        return MISSING_NEUTRAL_SCORE, "MISSING"

    total_weight = sum(weights)
    composite = sum(s * w for s, w in zip(scores, weights)) / total_weight

    return float(composite), status


# ============================================================================
# POPULATION SIMILARITY
# ============================================================================

def _population_similarity(pop_a: int | None, pop_b: int | None) -> float:
    """
    Log-scale population similarity.
    Within 1 order of magnitude → close; beyond 3 orders → distant.
    Returns MISSING_NEUTRAL_SCORE if either is None.
    """
    if pop_a is None or pop_b is None:
        return MISSING_NEUTRAL_SCORE
    if pop_a <= 0 or pop_b <= 0:
        return MISSING_NEUTRAL_SCORE

    log_diff = abs(math.log10(pop_a) - math.log10(pop_b))

    if log_diff <= POPULATION_LOG_CLOSE_BAND:
        # Within 10x: linear interpolation 1.0 → 0.70
        return round(1.0 - 0.30 * (log_diff / POPULATION_LOG_CLOSE_BAND), 4)
    elif log_diff <= POPULATION_LOG_FAR_BAND:
        # 10x to 1000x: linear interpolation 0.70 → 0.10
        return round(
            0.70 - 0.60 * ((log_diff - POPULATION_LOG_CLOSE_BAND) / (POPULATION_LOG_FAR_BAND - POPULATION_LOG_CLOSE_BAND)),
            4,
        )
    else:
        return 0.10


# ============================================================================
# LITERACY SIMILARITY
# ============================================================================

def _literacy_similarity(lit_a: float | None, lit_b: float | None) -> float:
    """
    Literacy similarity with explicit banding.
    Returns MISSING_NEUTRAL_SCORE if either is None.
    """
    if lit_a is None or lit_b is None:
        return MISSING_NEUTRAL_SCORE

    diff = abs(lit_a - lit_b)

    if diff <= LITERACY_HIGH_SIMILARITY_BAND:
        return round(1.0 - 0.20 * (diff / LITERACY_HIGH_SIMILARITY_BAND), 4)
    elif diff <= LITERACY_ACCEPTABLE_BAND:
        return round(0.80 - 0.50 * ((diff - LITERACY_HIGH_SIMILARITY_BAND) / (LITERACY_ACCEPTABLE_BAND - LITERACY_HIGH_SIMILARITY_BAND)), 4)
    else:
        return max(0.05, round(0.30 - 0.25 * min(1.0, (diff - LITERACY_ACCEPTABLE_BAND) / 30.0), 4))


# ============================================================================
# MAIN SCORER — PUBLIC API
# ============================================================================

def _make_evidence(
    claim: str,
    source: str,
    year: str | None,
    unit: str | None,
    status: str,
) -> EvidenceClaim:
    return EvidenceClaim(
        claim=claim,
        source=source,
        year=year,
        unit=unit,
        status=status,  # type: ignore[arg-type]
    )


def score_terrain(
    target_terrain: str | None,
    benchmark_terrain: str | None,
    target_annotation: CivicAnnotation | None,
    benchmark_annotation: CivicAnnotation | None,
) -> DimensionScore:
    """Score terrain dimension."""
    t_terrain = target_terrain or (
        target_annotation.get("terrain") if target_annotation else None
    )
    b_terrain = benchmark_terrain or (
        benchmark_annotation.get("terrain") if benchmark_annotation else None
    )

    score = _terrain_similarity(t_terrain, b_terrain)
    status: str
    evidence: list[EvidenceClaim] = []

    if t_terrain is None and b_terrain is None:
        status = "MISSING"
        detail = "Terrain data not available for either district. Neutral score applied."
    elif t_terrain is None or b_terrain is None:
        status = "MISSING"
        missing = "target" if t_terrain is None else "benchmark"
        detail = f"Terrain data missing for {missing} district. Neutral score applied."
    else:
        t_src = (
            target_annotation.get("terrain_source", "Civic enrichment catalogue")
            if target_annotation else "District profile"
        )
        b_src = (
            benchmark_annotation.get("terrain_source", "Civic enrichment catalogue")
            if benchmark_annotation else "District profile"
        )
        if t_terrain == b_terrain:
            status = "OBSERVED"
            detail = f"Identical terrain: {t_terrain}."
        else:
            status = "OBSERVED"
            detail = f"Target terrain '{t_terrain}' vs benchmark terrain '{b_terrain}' (score={score:.2f})."
        evidence = [
            _make_evidence(
                f"Target terrain: {t_terrain}", t_src, None, None, "OBSERVED"
            ),
            _make_evidence(
                f"Benchmark terrain: {b_terrain}", b_src, None, None, "OBSERVED"
            ),
        ]

    return DimensionScore(
        name="terrain",
        label="Geographical Terrain",
        score=round(score, 4),
        weight=0.0,  # set by matching_engine
        status=status,  # type: ignore[arg-type]
        target_value=t_terrain,
        benchmark_value=b_terrain,
        match_detail=detail,
        evidence=evidence,
    )


def score_climate(
    target_climate: str | None,
    benchmark_climate: str | None,
    target_annotation: CivicAnnotation | None,
    benchmark_annotation: CivicAnnotation | None,
) -> DimensionScore:
    """Score climate dimension."""
    t_climate = target_climate or (
        target_annotation.get("climate") if target_annotation else None
    )
    b_climate = benchmark_climate or (
        benchmark_annotation.get("climate") if benchmark_annotation else None
    )

    score = _climate_similarity(t_climate, b_climate)

    if t_climate is None and b_climate is None:
        status = "MISSING"
        detail = "Climate data not available for either district. Neutral score applied."
    elif t_climate is None or b_climate is None:
        status = "MISSING"
        missing = "target" if t_climate is None else "benchmark"
        detail = f"Climate data missing for {missing}. Neutral score applied."
    else:
        t_fam = CLIMATE_FAMILIES.get(t_climate.lower(), "unknown")
        b_fam = CLIMATE_FAMILIES.get(b_climate.lower(), "unknown")
        status = "OBSERVED"
        if t_fam == b_fam:
            detail = f"Same climate family ({t_fam}): '{t_climate}' vs '{b_climate}' (score={score:.2f})."
        else:
            detail = f"Climate family '{t_fam}' vs '{b_fam}' (score={score:.2f})."

    return DimensionScore(
        name="climate",
        label="Climate",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=t_climate,
        benchmark_value=b_climate,
        match_detail=detail,
        evidence=[],
    )


def score_population(
    target_pop: int | None,
    benchmark_pop: int | None,
) -> DimensionScore:
    """Score population size dimension (log-scale)."""
    score = _population_similarity(target_pop, benchmark_pop)

    if target_pop is None and benchmark_pop is None:
        status = "MISSING"
        detail = "Population data unavailable for both. Neutral score applied."
    elif target_pop is None or benchmark_pop is None:
        status = "MISSING"
        missing = "target" if target_pop is None else "benchmark"
        detail = f"Population data missing for {missing}. Neutral score applied."
    else:
        log_diff = abs(math.log10(target_pop) - math.log10(benchmark_pop))
        status = "OBSERVED"
        detail = (
            f"Target: {target_pop:,} | Benchmark: {benchmark_pop:,}. "
            f"Log-scale difference: {log_diff:.2f} orders of magnitude."
        )

    return DimensionScore(
        name="population",
        label="Population Size",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=f"{target_pop:,}" if target_pop else None,
        benchmark_value=f"{benchmark_pop:,}" if benchmark_pop else None,
        match_detail=detail,
        evidence=[
            _make_evidence(
                f"Target population: {target_pop:,}",
                "Census of India 2011", "2011", "persons", "OBSERVED",
            )
        ] if target_pop else [],
    )


def score_economic_character(
    target_occs: list[str] | None,
    benchmark_occs: list[str] | None,
    target_annotation: CivicAnnotation | None,
    benchmark_annotation: CivicAnnotation | None,
) -> DimensionScore:
    """Score economic character / primary occupation dimension."""
    t_occs = target_occs or (
        list(target_annotation.get("primary_occupations", []))  # type: ignore[call-overload]
        if target_annotation else []
    )
    b_occs = benchmark_occs or (
        list(benchmark_annotation.get("primary_occupations", []))  # type: ignore[call-overload]
        if benchmark_annotation else []
    )

    score = _occupation_similarity(t_occs or None, b_occs or None)

    if not t_occs and not b_occs:
        status = "MISSING"
        detail = "Occupation data unavailable for both districts. Neutral score applied."
    elif not t_occs or not b_occs:
        status = "MISSING"
        missing = "target" if not t_occs else "benchmark"
        detail = f"Occupation data missing for {missing}. Neutral score applied."
    else:
        t_domains = {_occ_to_domain(o) for o in t_occs}
        b_domains = {_occ_to_domain(o) for o in b_occs}
        shared = t_domains & b_domains
        status = "OBSERVED"
        t_src = (
            target_annotation.get("occupations_source", "Civic enrichment catalogue")
            if target_annotation else "District profile"
        )
        b_src = (
            benchmark_annotation.get("occupations_source", "Civic enrichment catalogue")
            if benchmark_annotation else "District profile"
        )
        detail = (
            f"Shared economic domains: {sorted(shared) if shared else 'none'}. "
            f"Target: {sorted(t_domains)} | Benchmark: {sorted(b_domains)}."
        )
        return DimensionScore(
            name="economic_character",
            label="Primary Occupation / Economic Character",
            score=round(score, 4),
            weight=0.0,
            status="OBSERVED",
            target_value=", ".join(sorted(t_domains)),
            benchmark_value=", ".join(sorted(b_domains)),
            match_detail=detail,
            evidence=[
                _make_evidence(
                    f"Target occupations: {t_occs}",
                    t_src, None, None, "OBSERVED",
                ),
                _make_evidence(
                    f"Benchmark occupations: {b_occs}",
                    b_src, None, None, "OBSERVED",
                ),
            ],
        )

    return DimensionScore(
        name="economic_character",
        label="Primary Occupation / Economic Character",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=", ".join(t_occs) if t_occs else None,
        benchmark_value=", ".join(b_occs) if b_occs else None,
        match_detail=detail,
        evidence=[],
    )


def score_literacy(
    target_literacy: float | None,
    benchmark_literacy: float | None,
) -> DimensionScore:
    """Score literacy/education dimension."""
    score = _literacy_similarity(target_literacy, benchmark_literacy)

    if target_literacy is None and benchmark_literacy is None:
        status = "MISSING"
        detail = "Literacy data unavailable for both. Neutral score applied."
    elif target_literacy is None or benchmark_literacy is None:
        status = "MISSING"
        missing = "target" if target_literacy is None else "benchmark"
        detail = f"Literacy data missing for {missing}. Neutral score applied."
    else:
        diff = abs(target_literacy - benchmark_literacy)
        status = "OBSERVED"
        detail = (
            f"Target literacy: {target_literacy:.1f}% | Benchmark: {benchmark_literacy:.1f}%. "
            f"Gap: {diff:.1f} percentage points."
        )

    return DimensionScore(
        name="literacy",
        label="Literacy / Educational Development",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=f"{target_literacy:.1f}%" if target_literacy else None,
        benchmark_value=f"{benchmark_literacy:.1f}%" if benchmark_literacy else None,
        match_detail=detail,
        evidence=[
            _make_evidence(
                f"Target literacy rate: {target_literacy:.2f}%",
                "Census of India 2011", "2011", "percentage", "OBSERVED",
            )
        ] if target_literacy else [],
    )


def score_natural_resources(
    target_resources: list[str] | None,
    benchmark_resources: list[str] | None,
    target_annotation: CivicAnnotation | None,
    benchmark_annotation: CivicAnnotation | None,
) -> DimensionScore:
    """Score natural resources dimension."""
    t_res = target_resources or (
        list(target_annotation.get("natural_resources", []))  # type: ignore[call-overload]
        if target_annotation else []
    )
    b_res = benchmark_resources or (
        list(benchmark_annotation.get("natural_resources", []))  # type: ignore[call-overload]
        if benchmark_annotation else []
    )

    score = _resource_similarity(t_res or None, b_res or None)

    if not t_res and not b_res:
        status = "MISSING"
        detail = "Resource data unavailable for both. Neutral score applied."
    elif not t_res or not b_res:
        status = "MISSING"
        missing = "target" if not t_res else "benchmark"
        detail = f"Resource data missing for {missing}. Neutral score applied."
    else:
        t_themes = {_resource_theme(r) for r in t_res}
        b_themes = {_resource_theme(r) for r in b_res}
        shared = t_themes & b_themes
        status = "OBSERVED"
        detail = (
            f"Shared resource themes: {sorted(shared) if shared else 'none'}. "
            f"Target themes: {sorted(t_themes)} | Benchmark themes: {sorted(b_themes)}."
        )

    return DimensionScore(
        name="natural_resources",
        label="Natural Resources",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=", ".join(t_res[:4]) if t_res else None,
        benchmark_value=", ".join(b_res[:4]) if b_res else None,
        match_detail=detail,
        evidence=[],
    )


def score_cultural_profile(
    target_st_pct: float | None,
    benchmark_st_pct: float | None,
    target_cultural: str | None,
    benchmark_cultural: str | None,
    target_annotation: CivicAnnotation | None,
    benchmark_annotation: CivicAnnotation | None,
) -> DimensionScore:
    """Score cultural profile dimension."""
    # Gather ST% from annotation if not in profile
    t_st = target_st_pct
    b_st = benchmark_st_pct

    t_cultural = target_cultural or (
        target_annotation.get("cultural_profile") if target_annotation else None
    )
    b_cultural = benchmark_cultural or (
        benchmark_annotation.get("cultural_profile") if benchmark_annotation else None
    )

    score, status = _cultural_similarity(
        t_st, b_st, t_cultural, b_cultural, target_annotation, benchmark_annotation
    )

    # Build detail
    parts = []
    if t_st is not None:
        parts.append(f"Target ST%: {t_st:.1f}%")
    if b_st is not None:
        parts.append(f"Benchmark ST%: {b_st:.1f}%")
    kw_a = _extract_cultural_keywords(t_cultural)
    kw_b = _extract_cultural_keywords(b_cultural)
    if kw_a & kw_b:
        parts.append(f"Shared cultural themes: {sorted(kw_a & kw_b)}")

    detail = "; ".join(parts) if parts else "Cultural data insufficient for comparison."

    evidence: list[EvidenceClaim] = []
    if t_st is not None:
        evidence.append(_make_evidence(
            f"Target Scheduled Tribe population: {t_st:.1f}%",
            "Census of India 2011", "2011", "percentage", "OBSERVED",
        ))
    if b_st is not None:
        evidence.append(_make_evidence(
            f"Benchmark Scheduled Tribe population: {b_st:.1f}%",
            "Census of India 2011", "2011", "percentage", "OBSERVED",
        ))

    return DimensionScore(
        name="cultural_profile",
        label="Cultural Profile",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=f"ST%={t_st:.1f}%" if t_st is not None else (
            "tribal" if (target_annotation or {}).get("tribal_district") else None
        ),
        benchmark_value=f"ST%={b_st:.1f}%" if b_st is not None else (
            "tribal" if (benchmark_annotation or {}).get("tribal_district") else None
        ),
        match_detail=detail,
        evidence=evidence,
    )


def score_development_characteristics(
    target_infra: float | None,
    target_health: float | None,
    target_edu: float | None,
    target_composite: float | None,
    benchmark_infra: float | None,
    benchmark_health: float | None,
    benchmark_edu: float | None,
    benchmark_composite: float | None,
) -> DimensionScore:
    """
    Score development characteristics dimension.

    This dimension specifically rewards SIMILARITY in character
    (not necessarily in level).

    Two districts are similar in development character if they share
    the same development challenges or sector composition, even though
    the benchmark is further ahead.

    Score is based on whether both are in the same development context:
    hilly/rural/tribal vs coastal/urban/industrial.

    We use the composite scores for a rough similarity-in-context measure:
    - If gap is 10–40 points: ideal benchmark (similar character, ahead)
    - Gap < 10: benchmark not developed enough (score penalised)
    - Gap > 50: benchmark too different (score penalised)
    """
    # Use the composite scores from DevelopmentStageInfo if available
    if target_composite is None or benchmark_composite is None:
        # Fall back to individual indices
        scores_t = [x for x in [target_infra, target_health, target_edu] if x is not None]
        scores_b = [x for x in [benchmark_infra, benchmark_health, benchmark_edu] if x is not None]
        if not scores_t or not scores_b:
            return DimensionScore(
                name="development_characteristics",
                label="Development Characteristics",
                score=MISSING_NEUTRAL_SCORE,
                weight=0.0,
                status="MISSING",
                target_value=None,
                benchmark_value=None,
                match_detail="Development index data unavailable. Neutral score applied.",
                evidence=[],
            )
        target_composite = sum(scores_t) / len(scores_t)
        benchmark_composite = sum(scores_b) / len(scores_b)

    gap = benchmark_composite - target_composite

    # Score the development stage compatibility:
    # Ideal gap: 10–40 composite points (benchmark clearly ahead but not unreachable)
    if gap < 0:
        # Benchmark is LESS developed — penalise heavily
        score = max(0.0, 0.2 + gap / 100.0)  # approaches 0 for large negative gap
    elif gap < 8:
        # Barely more developed — low score
        score = 0.3 + 0.2 * (gap / 8.0)
    elif gap <= 40:
        # Ideal range: linearly interpolate 0.65 → 1.0 at center (20) → 0.65
        # Peak at gap=20
        score = 0.65 + 0.35 * (1.0 - abs(gap - 20.0) / 20.0)
        score = max(0.65, score)
    elif gap <= 60:
        # Getting far apart: 0.65 → 0.40
        score = 0.65 - 0.25 * ((gap - 40.0) / 20.0)
    else:
        # Very large gap
        score = max(0.15, 0.40 - 0.25 * ((gap - 60.0) / 40.0))

    score = float(max(0.0, min(1.0, score)))

    detail = (
        f"Target composite development: {target_composite:.1f}/100 | "
        f"Benchmark: {benchmark_composite:.1f}/100 | "
        f"Gap: {gap:+.1f} points."
    )

    status = "OBSERVED" if (
        target_infra is not None or target_health is not None or target_edu is not None
    ) else "DERIVED"

    return DimensionScore(
        name="development_characteristics",
        label="Development Characteristics",
        score=round(score, 4),
        weight=0.0,
        status=status,  # type: ignore[arg-type]
        target_value=f"{target_composite:.1f}/100",
        benchmark_value=f"{benchmark_composite:.1f}/100",
        match_detail=detail,
        evidence=[],
    )


# ============================================================================
# COMPOSITE DIMENSION PROFILE
# ============================================================================

def score_all_dimensions(
    # Target data
    t_terrain: str | None,
    t_climate: str | None,
    t_population: int | None,
    t_occupations: list[str] | None,
    t_literacy: float | None,
    t_resources: list[str] | None,
    t_cultural: str | None,
    t_st_pct: float | None,
    t_infra: float | None,
    t_health: float | None,
    t_edu: float | None,
    t_composite: float | None,
    t_annotation: CivicAnnotation | None,
    # Benchmark data
    b_terrain: str | None,
    b_climate: str | None,
    b_population: int | None,
    b_occupations: list[str] | None,
    b_literacy: float | None,
    b_resources: list[str] | None,
    b_cultural: str | None,
    b_st_pct: float | None,
    b_infra: float | None,
    b_health: float | None,
    b_edu: float | None,
    b_composite: float | None,
    b_annotation: CivicAnnotation | None,
) -> list[DimensionScore]:
    """
    Score all 8 civic dimensions and return them in the standard order.
    Weights are set to 0.0 here — the matching_engine assigns final weights.
    """
    return [
        score_terrain(t_terrain, b_terrain, t_annotation, b_annotation),
        score_climate(t_climate, b_climate, t_annotation, b_annotation),
        score_population(t_population, b_population),
        score_economic_character(t_occupations, b_occupations, t_annotation, b_annotation),
        score_literacy(t_literacy, b_literacy),
        score_natural_resources(t_resources, b_resources, t_annotation, b_annotation),
        score_cultural_profile(t_st_pct, b_st_pct, t_cultural, b_cultural, t_annotation, b_annotation),
        score_development_characteristics(
            t_infra, t_health, t_edu, t_composite,
            b_infra, b_health, b_edu, b_composite,
        ),
    ]
