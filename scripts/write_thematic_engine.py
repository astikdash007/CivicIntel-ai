"""Helper: write app/ai/thematic_hotspot_engine.py"""
import pathlib

CODE = r'''"""
CivicIntel - Thematic Extraction and Hotspot Detection Engine (Criterion 2)

Purpose
-------
Transform raw citizen complaint records into:
1. Semantic embeddings (using existing Qwen/Sentence-Transformers engine)
2. Thematically clustered civic issues
3. Evidence-grounded cluster labels
4. Geographic demand aggregation
5. Deterministic hotspot scoring
6. Structured output for Data Fusion / Ranking downstream

Architecture
------------
Pipeline:
    ComplaintRecord list
        -> Embedding (Qwen3 via embed_texts)
        -> Semantic Clustering (DBSCAN primary / KMeans fallback)
        -> Cluster Labeling (keyword extraction + representative selection)
        -> Geographic Aggregation (ward/district level)
        -> Hotspot Scoring (demand * concentration * urgency)
        -> ThematicHotspotResult

This engine does NOT:
- Fabricate complaint data
- Guess missing district IDs
- Invent population figures
- Generate labels unsupported by actual complaint texts
- Force every complaint into a cluster (noise is explicitly tracked)

Clustering method
-----------------
Primary: DBSCAN (sklearn) — density-based, allows noise points, no fixed k.
Note: HDBSCAN would be preferred per the specification but is not installed.
      Install with: pip install hdbscan
Fallback: KMeans — used only when DBSCAN produces < 2 clusters.

IMPLEMENTATION DECISION: DBSCAN parameters (eps, min_samples) documented below.
IMPLEMENTATION DECISION: Hotspot score formula documented below.

Hotspot score formula (IMPLEMENTATION DECISION)
-------------------------------------------------
hotspot_score = (
    DEMAND_WEIGHT    * normalized_complaint_volume
  + URGENCY_WEIGHT   * urgency_score              (0.5 neutral if missing)
  + CONCENTRATION_WEIGHT * concentration_score
)

Weights:
    DEMAND_WEIGHT       = 0.50  [IMPLEMENTATION DECISION]
    URGENCY_WEIGHT      = 0.25  [IMPLEMENTATION DECISION]
    CONCENTRATION_WEIGHT = 0.25  [IMPLEMENTATION DECISION]

Determinism
-----------
- DBSCAN is deterministic.
- KMeans uses random_state=42 for reproducibility.
- run_id = SHA-256 of sorted complaint IDs + algorithm version.
- Theme IDs are assigned in descending complaint-count order.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import warnings as _warnings
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.models.complaint import ComplaintRecord, EmbeddedComplaint
from app.models.thematic import (
    DataFusionRecord,
    DistrictThemeDemand,
    HotspotRecord,
    NoiseStats,
    ThematicHotspotResult,
    ThemeRecord,
)

# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================

ALGORITHM_VERSION = "thematic-v1.0"

# Clustering
DBSCAN_EPS = 0.30          # cosine distance threshold [IMPLEMENTATION DECISION]
DBSCAN_MIN_SAMPLES = 3     # minimum cluster size [IMPLEMENTATION DECISION]
KMEANS_N_CLUSTERS_DEFAULT = 10  # fallback k [IMPLEMENTATION DECISION]
MIN_COMPLAINTS_FOR_EMBEDDING = 1
NOISE_LABEL = -1

# Theme labeling
MAX_KEYWORDS = 8
MAX_REPRESENTATIVE = 3
MIN_KEYWORD_LENGTH = 3

# Hotspot scoring weights [IMPLEMENTATION DECISION]
DEMAND_WEIGHT = 0.50
URGENCY_WEIGHT = 0.25
CONCENTRATION_WEIGHT = 0.25

NEUTRAL_URGENCY = 0.5  # used when urgency is missing

# Minimum complaints for a valid hotspot
MIN_HOTSPOT_COMPLAINTS = 1

# Stop words for keyword extraction
STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "of", "in", "on", "at",
    "to", "for", "with", "by", "from", "up", "about", "into", "through",
    "during", "before", "after", "above", "below", "between", "each",
    "there", "here", "where", "when", "why", "how", "all", "both", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "also", "it",
    "its", "this", "that", "these", "those", "and", "but", "or", "if",
    "as", "our", "we", "i", "my", "your", "their", "his", "her", "they",
    "you", "he", "she", "who", "which", "what", "has", "near", "area",
    "road", "street", "public", "please", "government", "get",
})


# =============================================================================
# STEP 1: EMBEDDING
# =============================================================================


def embed_complaints(
    complaints: list[ComplaintRecord],
    batch_size: int = 16,
) -> list[EmbeddedComplaint]:
    """
    Generate normalized embeddings for a list of complaint records.

    Uses translated_text if available; falls back to raw_text.
    Preserves complaint provenance.

    Parameters
    ----------
    complaints : list[ComplaintRecord]
    batch_size : int

    Returns
    -------
    list[EmbeddedComplaint]
        One per input complaint, in same order.

    Raises
    ------
    ImportError if sentence_transformers is unavailable.
    ValueError if any complaint has no embeddable text.
    """
    from app.ai.embedding_engine import embed_texts

    if not complaints:
        return []

    texts: list[str] = []
    source_texts: list[str] = []
    for c in complaints:
        text = c.translated_text or c.raw_text
        if not text or not text.strip():
            raise ValueError(
                f"Complaint {c.complaint_id} has no embeddable text."
            )
        texts.append(text.strip())
        source_texts.append(text.strip())

    # embed_texts returns (N, 1024) normalized float32 matrix
    matrix = embed_texts(texts, batch_size=batch_size)

    result: list[EmbeddedComplaint] = []
    for i, complaint in enumerate(complaints):
        result.append(
            EmbeddedComplaint(
                complaint=complaint,
                embedding=matrix[i].tolist(),
                embedding_source_text=source_texts[i],
            )
        )
    return result


# =============================================================================
# STEP 2: CLUSTERING
# =============================================================================


def _dbscan_cluster(
    matrix: np.ndarray,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> np.ndarray:
    """
    Run DBSCAN on the embedding matrix using cosine distance.

    Returns array of cluster labels (NOISE_LABEL=-1 for noise).
    """
    from sklearn.cluster import DBSCAN

    # DBSCAN with metric='cosine' requires precomputed distances
    # or we use metric='cosine' directly (sklearn >=0.20)
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=1)
    labels = db.fit_predict(matrix)
    return labels


def _kmeans_cluster(
    matrix: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    KMeans fallback. All points assigned to a cluster (no noise).
    random_state=42 ensures determinism.
    """
    from sklearn.cluster import KMeans

    n_clusters = min(n_clusters, len(matrix))
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(matrix)
    return labels


def cluster_embeddings(
    embedded: list[EmbeddedComplaint],
    dbscan_eps: float = DBSCAN_EPS,
    dbscan_min_samples: int = DBSCAN_MIN_SAMPLES,
    kmeans_fallback_k: int = KMEANS_N_CLUSTERS_DEFAULT,
) -> tuple[np.ndarray, str]:
    """
    Cluster embedded complaints into civic themes.

    Primary: DBSCAN (density-based, allows noise, no fixed k).
    Fallback: KMeans when DBSCAN produces < 2 valid clusters.

    Note: HDBSCAN (preferred per specification) is not installed.
    Install with: pip install hdbscan

    Returns
    -------
    (labels, method) where:
        labels : np.ndarray of shape (N,), dtype int
                 NOISE_LABEL (-1) marks noise/outlier points.
        method : str description of clustering method used.
    """
    if len(embedded) == 0:
        return np.array([], dtype=int), "none"

    if len(embedded) == 1:
        return np.array([0], dtype=int), "single_point"

    matrix = np.array([e.embedding for e in embedded], dtype=np.float32)

    # Renormalize for safety
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    matrix = matrix / norms

    # Primary: DBSCAN
    labels = _dbscan_cluster(matrix, eps=dbscan_eps, min_samples=dbscan_min_samples)
    unique_valid = set(l for l in labels if l != NOISE_LABEL)
    method = f"dbscan(eps={dbscan_eps},min_samples={dbscan_min_samples})"

    if len(unique_valid) < 2:
        # Fallback to KMeans
        k = min(kmeans_fallback_k, max(2, len(embedded) // 3))
        if k < 2:
            k = 2
        labels = _kmeans_cluster(matrix, n_clusters=k)
        method = f"kmeans_fallback(k={k},random_state=42)"

    return labels.astype(int), method


# =============================================================================
# STEP 3: THEME LABELING
# =============================================================================


def _extract_keywords(texts: list[str], max_kw: int = MAX_KEYWORDS) -> list[str]:
    """
    Extract top keywords from a list of complaint texts.

    Uses simple TF-based word frequency (no external dependency).
    Filters stop words and short tokens.
    """
    word_counts: dict[str, int] = collections.Counter()
    for text in texts:
        # Tokenize: lowercase, strip punctuation
        tokens = re.findall(r"[a-z][a-z]+", text.lower())
        for tok in tokens:
            if len(tok) >= MIN_KEYWORD_LENGTH and tok not in STOP_WORDS:
                word_counts[tok] += 1

    # Sort by frequency, return top N
    sorted_words = sorted(word_counts.items(), key=lambda x: -x[1])
    return [w for w, _ in sorted_words[:max_kw]]


_CATEGORY_LABEL_MAP: dict[str, str] = {
    "mobility": "Road & Mobility Infrastructure",
    "road": "Road & Mobility Infrastructure",
    "footpath": "Road & Mobility Infrastructure",
    "garbage": "Waste Management & Sanitation",
    "sanitation": "Waste Management & Sanitation",
    "waste": "Waste Management & Sanitation",
    "water": "Water Supply & Services",
    "drainage": "Drainage & Flooding",
    "flood": "Drainage & Flooding",
    "light": "Street Lighting",
    "lighting": "Street Lighting",
    "streetlight": "Street Lighting",
    "traffic": "Traffic & Road Safety",
    "safety": "Traffic & Road Safety",
    "park": "Parks & Public Spaces",
    "encroach": "Encroachment & Land Issues",
    "encroachment": "Encroachment & Land Issues",
    "animal": "Animal Husbandry & Stray Animals",
    "stray": "Animal Husbandry & Stray Animals",
    "pollution": "Air & Noise Pollution",
    "noise": "Air & Noise Pollution",
    "health": "Public Health",
    "hospital": "Healthcare Access",
    "building": "Building & Construction Issues",
    "tree": "Tree & Green Cover",
    "sewer": "Sewerage & Drainage",
    "electric": "Power & Electricity",
    "power": "Power & Electricity",
}


def _label_from_keywords(keywords: list[str], source_categories: dict[str, int]) -> str:
    """
    Generate a human-readable label grounded in keywords and categories.

    Does NOT generate a label unsupported by the texts.
    """
    # First try category-based labeling (most reliable)
    if source_categories:
        dominant_cat = max(source_categories, key=lambda k: source_categories[k])
        for keyword, label in _CATEGORY_LABEL_MAP.items():
            if keyword in dominant_cat.lower():
                return label

    # Then try keyword-based
    for kw in keywords:
        for keyword, label in _CATEGORY_LABEL_MAP.items():
            if keyword in kw:
                return label

    # If nothing matches, compose from top keywords
    if keywords:
        main_kw = keywords[0].title()
        if len(keywords) > 1:
            return f"{main_kw} & Related Issues"
        return f"{main_kw} Issues"

    return "Mixed Civic Issues"


def _compute_intra_cluster_similarity(
    matrix: np.ndarray, indices: list[int]
) -> float | None:
    """
    Mean pairwise cosine similarity within a cluster.
    Matrix is already L2-normalized, so cosine sim = dot product.
    Returns None if < 2 members.
    """
    if len(indices) < 2:
        return None
    sub = matrix[indices]
    # For normalized vectors, sim_matrix = sub @ sub.T
    sim_matrix = sub @ sub.T
    n = len(indices)
    # Extract upper triangle (excluding diagonal)
    upper = [sim_matrix[i, j] for i in range(n) for j in range(i + 1, n)]
    if not upper:
        return None
    return float(np.mean(upper))


def _find_representative_complaints(
    matrix: np.ndarray, indices: list[int], n: int = MAX_REPRESENTATIVE
) -> list[int]:
    """
    Find complaints closest to the cluster centroid.
    Returns indices into the ORIGINAL matrix (not cluster-local).
    """
    if not indices:
        return []
    sub = matrix[indices]
    centroid = sub.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm
    sims = sub @ centroid  # cosine similarity to centroid
    top_local = np.argsort(-sims)[:n]
    return [indices[i] for i in top_local]


def label_clusters(
    embedded: list[EmbeddedComplaint],
    labels: np.ndarray,
) -> list[ThemeRecord]:
    """
    Generate ThemeRecord for each valid cluster.

    Parameters
    ----------
    embedded : list[EmbeddedComplaint]
    labels : np.ndarray of shape (N,)

    Returns
    -------
    list[ThemeRecord] sorted by complaint_count descending.
    """
    if len(embedded) == 0:
        return []

    matrix = np.array([e.embedding for e in embedded], dtype=np.float32)
    # Renormalize
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    matrix = matrix / norms

    total_non_noise = sum(1 for l in labels if l != NOISE_LABEL)

    cluster_ids = sorted(set(l for l in labels if l != NOISE_LABEL))
    themes: list[tuple[int, ThemeRecord]] = []

    for cluster_id in cluster_ids:
        indices = [i for i, l in enumerate(labels) if l == cluster_id]
        cluster_complaints = [embedded[i].complaint for i in indices]
        cluster_texts = [
            embedded[i].embedding_source_text for i in indices
        ]

        keywords = _extract_keywords(cluster_texts)

        source_cats: dict[str, int] = collections.Counter(
            c.category for c in cluster_complaints if c.category
        )

        label = _label_from_keywords(keywords, source_cats)
        description = (
            f"Cluster of {len(indices)} complaints related to: "
            + (", ".join(keywords[:4]) if keywords else "various civic issues")
            + f". Primary category: {max(source_cats, key=source_cats.get) if source_cats else 'N/A'}."
        )

        intra_sim = _compute_intra_cluster_similarity(matrix, indices)
        rep_indices = _find_representative_complaints(matrix, indices)
        rep_ids = [embedded[i].complaint.complaint_id for i in rep_indices]
        rep_texts = [cluster_texts[indices.index(i)] if i in indices else "" for i in rep_indices]

        # label_confidence: based on intra_sim and keyword coverage
        if intra_sim is not None:
            kw_bonus = min(0.2, len(keywords) * 0.025)
            confidence = round(min(1.0, intra_sim + kw_bonus), 4)
        else:
            confidence = 0.4

        pct = (len(indices) / total_non_noise * 100) if total_non_noise > 0 else 0.0

        themes.append(
            (
                len(indices),
                ThemeRecord(
                    theme_id="",  # assigned after sorting
                    theme_label=label,
                    description=description,
                    complaint_count=len(indices),
                    percentage_of_total=round(pct, 2),
                    intra_cluster_similarity=(
                        round(float(intra_sim), 4) if intra_sim is not None else None
                    ),
                    label_confidence=confidence,
                    keywords=keywords,
                    representative_complaint_ids=rep_ids,
                    representative_texts=[
                        embedded[i].embedding_source_text[:200] for i in rep_indices
                    ],
                    source_categories=dict(source_cats),
                    cluster_id=cluster_id,
                ),
            )
        )

    # Sort by count descending, assign IDs
    themes.sort(key=lambda x: -x[0])
    result = []
    for rank, (_, theme) in enumerate(themes):
        result.append(
            theme.model_copy(update={"theme_id": f"T-{rank + 1:03d}"})
        )
    return result


# =============================================================================
# STEP 4: GEOGRAPHIC AGGREGATION
# =============================================================================


def _resolve_geo_id(complaint: ComplaintRecord) -> tuple[str, str, str]:
    """
    Resolve the best geographic identifier for a complaint.

    Priority: district_id > district > ward > 'unknown'.
    Returns (geo_id, geo_name, geo_type).
    """
    if complaint.district_id:
        name = complaint.district or complaint.district_id
        return complaint.district_id, name, "district"
    if complaint.district:
        return complaint.district, complaint.district, "district"
    if complaint.ward:
        return complaint.ward, complaint.ward, "ward"
    return "unknown", "unknown", "unknown"


def aggregate_geographically(
    embedded: list[EmbeddedComplaint],
    labels: np.ndarray,
    themes: list[ThemeRecord],
    population_lookup: dict[str, int] | None = None,
) -> list[DistrictThemeDemand]:
    """
    Aggregate complaint themes by geographic unit.

    Parameters
    ----------
    embedded : list[EmbeddedComplaint]
    labels : np.ndarray
    themes : list[ThemeRecord]
    population_lookup : dict[str, int] | None
        geo_id -> population. None means no population data available.

    Returns
    -------
    list[DistrictThemeDemand]
    """
    theme_id_by_cluster: dict[int, str] = {
        t.cluster_id: t.theme_id for t in themes
    }
    theme_label_by_cluster: dict[int, str] = {
        t.cluster_id: t.theme_label for t in themes
    }

    # Build per-(geo_id, theme_id) complaint lists
    geo_theme_complaints: dict[
        tuple[str, str], list[ComplaintRecord]
    ] = collections.defaultdict(list)
    geo_meta: dict[str, tuple[str, str, str]] = {}  # geo_id -> (name, type, state)
    geo_total: dict[str, int] = collections.defaultdict(int)

    for i, ec in enumerate(embedded):
        cluster = int(labels[i])
        if cluster == NOISE_LABEL:
            continue
        theme_id = theme_id_by_cluster.get(cluster)
        if not theme_id:
            continue

        geo_id, geo_name, geo_type = _resolve_geo_id(ec.complaint)
        geo_meta[geo_id] = (geo_name, geo_type, ec.complaint.state or "")
        geo_total[geo_id] += 1
        geo_theme_complaints[(geo_id, theme_id)].append(ec.complaint)

    # Theme total complaint counts (for area_share_of_theme)
    theme_totals: dict[str, int] = {t.theme_id: t.complaint_count for t in themes}

    results: list[DistrictThemeDemand] = []
    for (geo_id, theme_id), complaints in geo_theme_complaints.items():
        geo_name, geo_type, state = geo_meta[geo_id]
        total_in_area = geo_total[geo_id]
        count = len(complaints)
        theme_total = theme_totals.get(theme_id, 1)

        urgency_vals = [c.urgency for c in complaints if c.urgency is not None]
        mean_urgency = float(np.mean(urgency_vals)) if urgency_vals else None
        urgency_weighted = sum(urgency_vals) if urgency_vals else None

        pop = population_lookup.get(geo_id) if population_lookup else None
        cpp100k = (count / pop * 100_000) if pop else None

        results.append(
            DistrictThemeDemand(
                geographic_id=geo_id,
                geographic_name=geo_name,
                geographic_type=geo_type,
                state=state or None,
                theme_id=theme_id,
                theme_label=next(
                    (t.theme_label for t in themes if t.theme_id == theme_id), ""
                ),
                complaint_count=count,
                theme_share_in_area=(
                    round(count / total_in_area, 4) if total_in_area > 0 else 0.0
                ),
                area_share_of_theme=(
                    round(count / theme_total, 4) if theme_total > 0 else 0.0
                ),
                total_complaints_in_area=total_in_area,
                urgency_weighted_demand=urgency_weighted,
                mean_urgency=(
                    round(float(mean_urgency), 4) if mean_urgency is not None else None
                ),
                population=pop,
                complaints_per_100k=(
                    round(cpp100k, 2) if cpp100k is not None else None
                ),
            )
        )

    return results


# =============================================================================
# STEP 5: HOTSPOT DETECTION
# =============================================================================


def score_hotspots(
    demands: list[DistrictThemeDemand],
    embedded: list[EmbeddedComplaint],
    labels: np.ndarray,
    themes: list[ThemeRecord],
) -> list[HotspotRecord]:
    """
    Compute hotspot scores for every (geo, theme) demand pair.

    hotspot_score formula (IMPLEMENTATION DECISION):
        hotspot_score = (
            DEMAND_WEIGHT        * normalized_demand
          + URGENCY_WEIGHT       * effective_urgency
          + CONCENTRATION_WEIGHT * concentration_score
        )

    Where:
        normalized_demand = complaint_count / max(complaint_count across all hotspots)
        effective_urgency = mean_urgency if available else NEUTRAL_URGENCY (0.5)
        concentration_score = area_share_of_theme (how concentrated theme is here)

    Returns list[HotspotRecord] sorted by hotspot_score descending.
    """
    if not demands:
        return []

    max_count = max(d.complaint_count for d in demands)
    theme_quality: dict[str, float] = {
        t.theme_id: t.label_confidence for t in themes
    }
    theme_label: dict[str, str] = {t.theme_id: t.theme_label for t in themes}

    # Index complaints by (geo_id, theme_id) for supporting IDs
    theme_id_by_cluster: dict[int, str] = {
        t.cluster_id: t.theme_id for t in themes
    }
    geo_theme_ids: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for i, ec in enumerate(embedded):
        cluster = int(labels[i])
        if cluster == NOISE_LABEL:
            continue
        theme_id = theme_id_by_cluster.get(cluster)
        if not theme_id:
            continue
        geo_id, _, _ = _resolve_geo_id(ec.complaint)
        geo_theme_ids[(geo_id, theme_id)].append(ec.complaint.complaint_id)

    hotspot_records: list[tuple[float, HotspotRecord]] = []

    for i, d in enumerate(demands):
        normalized_demand = d.complaint_count / max_count if max_count > 0 else 0.0
        effective_urgency = (
            float(d.mean_urgency) if d.mean_urgency is not None else NEUTRAL_URGENCY
        )
        concentration = float(d.area_share_of_theme)

        score = (
            DEMAND_WEIGHT * normalized_demand
            + URGENCY_WEIGHT * effective_urgency
            + CONCENTRATION_WEIGHT * concentration
        )
        score = min(1.0, max(0.0, score))

        # Confidence: modulated by cluster quality and complaint count
        quality = theme_quality.get(d.theme_id, 0.5)
        count_factor = min(1.0, math.log(d.complaint_count + 1) / math.log(100))
        confidence = round(quality * 0.6 + count_factor * 0.4, 4)

        support_ids = geo_theme_ids.get((d.geographic_id, d.theme_id), [])

        hotspot_records.append(
            (
                score,
                HotspotRecord(
                    hotspot_id=f"H-{d.geographic_id}-{d.theme_id}",
                    geographic_id=d.geographic_id,
                    geographic_name=d.geographic_name,
                    geographic_type=d.geographic_type,
                    state=d.state,
                    theme_id=d.theme_id,
                    theme_label=theme_label.get(d.theme_id, ""),
                    complaint_count=d.complaint_count,
                    complaint_share=d.theme_share_in_area,
                    urgency_score=(
                        round(float(d.mean_urgency), 4)
                        if d.mean_urgency is not None
                        else None
                    ),
                    concentration_score=round(concentration, 4),
                    population=d.population,
                    population_adjusted_demand=d.complaints_per_100k,
                    hotspot_score=round(score, 6),
                    hotspot_rank=0,  # assigned after sorting
                    confidence=confidence,
                    supporting_complaint_ids=support_ids[:20],
                    provenance=(
                        f"Source: {d.complaint_count} complaints aggregated at "
                        f"{d.geographic_type} level. "
                        f"Clustering: DBSCAN/KMeans. "
                        f"Theme: {theme_label.get(d.theme_id, '')}. "
                        f"Algorithm: {ALGORITHM_VERSION}."
                    ),
                ),
            )
        )

    # Sort by score descending
    hotspot_records.sort(key=lambda x: -x[0])
    ranked: list[HotspotRecord] = []
    for rank, (_, h) in enumerate(hotspot_records):
        ranked.append(h.model_copy(update={"hotspot_rank": rank + 1}))

    return ranked


# =============================================================================
# STEP 6: DATA FUSION HANDOFF
# =============================================================================


def build_data_fusion_records(
    hotspots: list[HotspotRecord],
    demands: list[DistrictThemeDemand],
) -> list[DataFusionRecord]:
    """
    Build structured handoff records for Data Fusion / Ranking engines.

    demand_strength is normalized to [0, 1] using min-max over all hotspot scores.
    """
    if not hotspots:
        return []

    max_score = max(h.hotspot_score for h in hotspots)
    min_score = min(h.hotspot_score for h in hotspots)
    score_range = max_score - min_score if max_score > min_score else 1.0

    # Index demands for population data
    demand_index: dict[tuple[str, str], DistrictThemeDemand] = {
        (d.geographic_id, d.theme_id): d for d in demands
    }

    records: list[DataFusionRecord] = []
    for h in hotspots:
        demand_norm = (h.hotspot_score - min_score) / score_range

        # district_id: use geographic_id only if it looks like a CivicIntel district ID
        district_id: str | None = None
        if h.geographic_type == "district" and "-" in h.geographic_id:
            district_id = h.geographic_id

        records.append(
            DataFusionRecord(
                district_id=district_id,
                geographic_id=h.geographic_id,
                geographic_name=h.geographic_name,
                geographic_type=h.geographic_type,
                state=h.state,
                theme_id=h.theme_id,
                theme_label=h.theme_label,
                complaint_count=h.complaint_count,
                demand_strength=round(float(demand_norm), 6),
                urgency=h.urgency_score,
                concentration=h.concentration_score,
                population_adjusted_demand=h.population_adjusted_demand,
                hotspot_score=h.hotspot_score,
                hotspot_rank=h.hotspot_rank,
                confidence=h.confidence,
                provenance=h.provenance,
            )
        )
    return records


# =============================================================================
# STEP 7: RUN ID
# =============================================================================


def _build_run_id(complaints: list[ComplaintRecord]) -> str:
    payload = json.dumps(
        {
            "complaint_ids": sorted(c.complaint_id for c in complaints),
            "version": ALGORITHM_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


# =============================================================================
# MAIN PUBLIC API
# =============================================================================


def extract_themes_and_hotspots(
    complaints: list[ComplaintRecord],
    *,
    population_lookup: dict[str, int] | None = None,
    dbscan_eps: float = DBSCAN_EPS,
    dbscan_min_samples: int = DBSCAN_MIN_SAMPLES,
    kmeans_fallback_k: int = KMEANS_N_CLUSTERS_DEFAULT,
    embedding_batch_size: int = 16,
) -> ThematicHotspotResult:
    """
    Run the full Thematic Extraction and Hotspot Detection pipeline.

    Parameters
    ----------
    complaints : list[ComplaintRecord]
        Canonical complaint records from any intake channel.
    population_lookup : dict[str, int] | None
        Optional mapping of geographic_id -> population.
        None means population-adjusted metrics will be None (not fabricated).
    dbscan_eps : float
        DBSCAN cosine distance threshold. [IMPLEMENTATION DECISION]
    dbscan_min_samples : int
        DBSCAN minimum cluster size. [IMPLEMENTATION DECISION]
    kmeans_fallback_k : int
        KMeans cluster count for fallback. [IMPLEMENTATION DECISION]
    embedding_batch_size : int
        Batch size for embedding generation.

    Returns
    -------
    ThematicHotspotResult
    """
    run_timestamp = datetime.now(timezone.utc).isoformat()
    run_id = _build_run_id(complaints)
    warnings: list[str] = []
    limitations: list[str] = []

    # -------------------------------------------------------------------------
    # 0. Edge cases
    # -------------------------------------------------------------------------
    if not complaints:
        return _empty_result(run_id, run_timestamp, warnings=["No complaints provided."])

    # -------------------------------------------------------------------------
    # 1. Embed
    # -------------------------------------------------------------------------
    try:
        embedded = embed_complaints(complaints, batch_size=embedding_batch_size)
    except ImportError as e:
        return _empty_result(
            run_id, run_timestamp,
            warnings=[f"Embedding engine unavailable: {e}. Cannot run thematic analysis."],
        )

    # -------------------------------------------------------------------------
    # 2. Cluster
    # -------------------------------------------------------------------------
    labels, cluster_method = cluster_embeddings(
        embedded,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        kmeans_fallback_k=kmeans_fallback_k,
    )

    limitations.append(
        "Primary clustering uses DBSCAN (sklearn). "
        "HDBSCAN (preferred per specification) is not installed. "
        "Install with: pip install hdbscan"
    )
    limitations.append(
        f"DBSCAN parameters: eps={dbscan_eps}, min_samples={dbscan_min_samples}. "
        "[IMPLEMENTATION DECISION — not PDF-mandated values]"
    )
    limitations.append(
        f"Hotspot score weights: demand={DEMAND_WEIGHT}, urgency={URGENCY_WEIGHT}, "
        f"concentration={CONCENTRATION_WEIGHT}. [IMPLEMENTATION DECISION]"
    )

    # Noise stats
    noise_count = int(np.sum(labels == NOISE_LABEL))
    noise_pct = round(noise_count / len(labels) * 100, 2) if labels.size > 0 else 0.0
    noise_ids = [
        embedded[i].complaint.complaint_id
        for i in range(len(labels))
        if labels[i] == NOISE_LABEL
    ]
    noise_stats = NoiseStats(
        noise_count=noise_count,
        noise_percentage=noise_pct,
        noise_complaint_ids=noise_ids[:100],  # cap for output size
    )

    if noise_count == len(complaints):
        warnings.append(
            "All complaints classified as noise. "
            "Consider reducing dbscan_min_samples or eps."
        )

    # -------------------------------------------------------------------------
    # 3. Label clusters
    # -------------------------------------------------------------------------
    themes = label_clusters(embedded, labels)

    if not themes:
        warnings.append("No valid clusters found. Try different clustering parameters.")

    # -------------------------------------------------------------------------
    # 4. Geographic aggregation
    # -------------------------------------------------------------------------
    demands = aggregate_geographically(embedded, labels, themes, population_lookup)

    # Stats
    complaints_with_coords = sum(
        1 for c in complaints
        if c.latitude is not None and c.longitude is not None
    )
    complaints_with_district = sum(
        1 for c in complaints
        if c.district is not None or c.district_id is not None
    )
    geo_units = len(set(
        d.geographic_id for d in demands
    ))

    # -------------------------------------------------------------------------
    # 5. Hotspot scoring
    # -------------------------------------------------------------------------
    hotspots = score_hotspots(demands, embedded, labels, themes)

    # -------------------------------------------------------------------------
    # 6. Data fusion handoff
    # -------------------------------------------------------------------------
    fusion_records = build_data_fusion_records(hotspots, demands)

    # -------------------------------------------------------------------------
    # 7. National/global views
    # -------------------------------------------------------------------------
    top_themes = [t.theme_id for t in sorted(themes, key=lambda x: -x.complaint_count)]
    top_hotspots = [h.hotspot_id for h in hotspots[:20]]

    # Missing data notes
    no_district = sum(1 for c in complaints if not c.district and not c.district_id)
    if no_district > 0:
        warnings.append(
            f"{no_district}/{len(complaints)} complaints have no district information. "
            "Geographic aggregation uses ward or 'unknown' for these."
        )
    if population_lookup is None:
        warnings.append(
            "No population lookup provided. "
            "population_adjusted_demand is None for all hotspots."
        )

    return ThematicHotspotResult(
        run_id=run_id,
        run_timestamp=run_timestamp,
        algorithm_version=ALGORITHM_VERSION,
        total_complaints=len(complaints),
        complaints_with_coordinates=complaints_with_coords,
        complaints_with_district=complaints_with_district,
        geographic_units_represented=geo_units,
        clustering_method=cluster_method,
        n_themes=len(themes),
        noise_stats=noise_stats,
        themes=themes,
        district_theme_demands=demands,
        hotspots=hotspots,
        data_fusion_records=fusion_records,
        top_themes_national=top_themes,
        top_hotspots_national=top_hotspots,
        warnings=warnings,
        limitations=limitations,
    )


def _empty_result(
    run_id: str,
    run_timestamp: str,
    warnings: list[str] | None = None,
) -> ThematicHotspotResult:
    return ThematicHotspotResult(
        run_id=run_id,
        run_timestamp=run_timestamp,
        total_complaints=0,
        complaints_with_coordinates=0,
        complaints_with_district=0,
        geographic_units_represented=0,
        clustering_method="none",
        n_themes=0,
        noise_stats=NoiseStats(noise_count=0, noise_percentage=0.0),
        themes=[],
        hotspots=[],
        warnings=warnings or [],
        limitations=[],
    )


# =============================================================================
# HELPER: Load complaints from the real iChangeMyCity CSV
# =============================================================================


def load_ichangemycity_complaints(
    csv_path: str,
    max_rows: int | None = None,
) -> list[ComplaintRecord]:
    """
    Load complaints from the iChangeMyCity CSV dataset.

    Maps CSV columns to ComplaintRecord fields.
    Does NOT fabricate district or state from coordinates.
    Latitude/longitude are preserved as-is.

    Parameters
    ----------
    csv_path : str
        Path to the ichangemycity_complaints_2019_2022.csv file.
    max_rows : int | None
        Limit rows for testing. None = load all.

    Returns
    -------
    list[ComplaintRecord]
    """
    import csv
    from pathlib import Path
    from datetime import datetime

    records: list[ComplaintRecord] = []
    path = Path(csv_path)

    with open(path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break

            # Parse timestamp
            ts_str = row.get("created_at", "").strip()
            ts: datetime | None = None
            for fmt in ("%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M", "%m/%d/%Y %H:%M"):
                try:
                    ts = datetime.strptime(ts_str, fmt)
                    break
                except ValueError:
                    pass

            # Parse lat/lon
            lat_str = row.get("latitude", "").strip()
            lon_str = row.get("longitude", "").strip()
            lat: float | None = None
            lon: float | None = None
            try:
                lat_v = float(lat_str)
                lon_v = float(lon_str)
                if lat_v != 0.0 or lon_v != 0.0:  # 0,0 treated as missing
                    lat = lat_v
                    lon = lon_v
            except (ValueError, TypeError):
                pass

            # Combine title + description as raw_text
            title = row.get("title", "").strip()
            desc = row.get("description", "").strip()
            raw = (title + ". " + desc).strip(" .") if desc else title

            if not raw:
                continue  # skip blank records

            # complaint_id
            cid = f"ICM-{i+1:06d}"

            records.append(
                ComplaintRecord(
                    complaint_id=cid,
                    raw_text=raw,
                    language="en",
                    source="ichangemycity",
                    timestamp=ts,
                    # iChangeMyCity data is Bangalore-ward-level, not district
                    # DO NOT fabricate district_id from lat/lon
                    state="Karnataka",
                    district="Bengaluru Urban",
                    district_id=None,   # Not resolved to CivicIntel_District_ID
                    ward=row.get("ward_title", "").strip() or None,
                    address=row.get("address", "").strip() or None,
                    latitude=lat,
                    longitude=lon,
                    category=row.get("category_title", "").strip() or None,
                    sub_category=row.get("sub_category_title", "").strip() or None,
                    urgency=None,  # Not available in this dataset
                    metadata={
                        "civic_agency": row.get("civic_agency_title", ""),
                        "status": row.get("complaint_status_title", ""),
                        "ward_id": row.get("ward_id", ""),
                        "category_id": row.get("category_id", ""),
                        "sub_category_id": row.get("sub_category_id", ""),
                    },
                )
            )

    return records


# =============================================================================
# HELPER ANALYSIS FUNCTIONS
# =============================================================================


def get_district_hotspots(
    result: ThematicHotspotResult,
    geographic_id: str,
) -> list[HotspotRecord]:
    """Return all hotspots for a specific geographic area, sorted by score."""
    return sorted(
        [h for h in result.hotspots if h.geographic_id == geographic_id],
        key=lambda h: -h.hotspot_score,
    )


def get_theme_geography(
    result: ThematicHotspotResult,
    theme_id: str,
) -> list[HotspotRecord]:
    """Return all hotspots for a specific theme, sorted by score."""
    return sorted(
        [h for h in result.hotspots if h.theme_id == theme_id],
        key=lambda h: -h.hotspot_score,
    )


def get_state_summary(
    result: ThematicHotspotResult,
    state: str,
) -> dict:
    """Return theme summary for a specific state."""
    state_hotspots = [
        h for h in result.hotspots
        if h.state and h.state.lower() == state.lower()
    ]
    state_demands = [
        d for d in result.district_theme_demands
        if d.state and d.state.lower() == state.lower()
    ]
    return {
        "state": state,
        "total_hotspots": len(state_hotspots),
        "top_hotspots": state_hotspots[:5],
        "total_demand_records": len(state_demands),
    }
'''

pathlib.Path("app/ai/thematic_hotspot_engine.py").write_text(CODE, encoding="utf-8")
print("Written:", len(CODE), "bytes")
