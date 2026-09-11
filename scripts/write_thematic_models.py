"""Helper: write the thematic hotspot engine files."""
import pathlib

# ============================================================
# FILE 1: app/models/complaint.py
# ============================================================

COMPLAINT_MODEL = r'''"""
CivicIntel - Canonical Complaint Schema

Represents a normalized civic complaint record as received from
any intake channel (web form, mobile, IVR, field collection, etc.).

Design rules
------------
- missing language != English
- missing latitude/longitude != (0, 0)
- missing urgency != low urgency
- missing district != guessed district
- All None fields represent genuinely absent data.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ComplaintRecord(BaseModel):
    """
    Canonical complaint record consumed by the Thematic Hotspot Engine.

    Fields marked (OPTIONAL) may be None; the engine handles absence
    without fabrication.
    """

    # --- Identity ---
    complaint_id: str = Field(description="Unique complaint identifier.")

    # --- Text ---
    raw_text: str = Field(description="Original complaint text (any language).")
    translated_text: str | None = Field(
        default=None,
        description="Translated/normalized text for embedding. None if not yet translated.",
    )
    language: str | None = Field(
        default=None,
        description="Detected or declared language code (e.g. 'en', 'hi'). None if unknown.",
    )

    # --- Source ---
    source: str | None = Field(
        default=None,
        description="Intake channel (e.g. 'web', 'mobile', 'field', 'ichangemycity').",
    )
    timestamp: datetime | None = Field(
        default=None,
        description="When the complaint was filed. None if unknown.",
    )

    # --- Geography ---
    state: str | None = Field(default=None, description="State name. None if unknown.")
    district: str | None = Field(
        default=None,
        description="District name. None if unknown. NOT guessed.",
    )
    district_id: str | None = Field(
        default=None,
        description="CivicIntel_District_ID. None if not resolved.",
    )
    ward: str | None = Field(
        default=None,
        description="Ward or sub-district area. None if unknown.",
    )
    address: str | None = Field(
        default=None,
        description="Free-text address string. None if unknown.",
    )
    latitude: float | None = Field(
        default=None,
        description="WGS-84 latitude. None if unknown — NOT set to 0.0.",
    )
    longitude: float | None = Field(
        default=None,
        description="WGS-84 longitude. None if unknown — NOT set to 0.0.",
    )

    # --- Categorization ---
    category: str | None = Field(
        default=None,
        description="Coarse complaint category if already classified by intake system.",
    )
    sub_category: str | None = Field(
        default=None,
        description="Fine-grained sub-category if available.",
    )

    # --- Priority signals ---
    urgency: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Urgency score in [0, 1]. None if not assessed. "
            "None != low urgency."
        ),
    )

    # --- Provenance ---
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional source-specific metadata fields.",
    )


class EmbeddedComplaint(BaseModel):
    """
    A ComplaintRecord augmented with its normalized embedding.

    embedding is stored as a list[float] for Pydantic compatibility.
    Callers should convert to numpy arrays for computation.
    """

    complaint: ComplaintRecord
    embedding: list[float] = Field(
        description="Normalized L2 embedding vector (dim=1024).",
    )
    embedding_source_text: str = Field(
        description="The text that was actually embedded (raw or translated).",
    )
'''

# ============================================================
# FILE 2: app/models/thematic.py
# ============================================================

THEMATIC_MODEL = r'''"""
CivicIntel - Thematic Hotspot Engine Result Schema

Data contracts for Criterion 2: Thematic Extraction and Hotspot Accuracy.

Design rules
------------
- None means genuinely missing, not zero.
- Provenance is preserved at every level.
- Missing population -> population_adjusted_demand is None (not fabricated).
- Cluster noise is explicitly reported.
- All weights are labelled as IMPLEMENTATION DECISIONS.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# THEME / CLUSTER
# ---------------------------------------------------------------------------


class ThemeRecord(BaseModel):
    """One identified civic theme from semantic clustering."""

    theme_id: str = Field(description="Unique theme identifier (e.g. 'T-001').")
    theme_label: str = Field(
        description="Human-readable grounded label (e.g. 'Road Infrastructure').",
    )
    description: str = Field(
        description="Evidence-grounded description of what this theme represents.",
    )

    # --- Size ---
    complaint_count: int = Field(ge=0, description="Number of complaints in this theme.")
    percentage_of_total: float = Field(
        ge=0.0, le=100.0,
        description="Percentage of all non-noise complaints in this theme.",
    )

    # --- Quality ---
    intra_cluster_similarity: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Mean pairwise cosine similarity within cluster. None if < 2 members.",
    )
    label_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Confidence in the theme label, based on cluster coherence "
            "and keyword evidence. [IMPLEMENTATION DECISION]"
        ),
    )

    # --- Evidence ---
    keywords: list[str] = Field(
        default_factory=list,
        description="Top keywords extracted from cluster complaint texts.",
    )
    representative_complaint_ids: list[str] = Field(
        default_factory=list,
        description="IDs of complaints closest to cluster centroid.",
    )
    representative_texts: list[str] = Field(
        default_factory=list,
        description="Sample texts from representative complaints.",
    )

    # --- Source categories ---
    source_categories: dict[str, int] = Field(
        default_factory=dict,
        description="Intake category -> count within this theme.",
    )

    cluster_id: int = Field(
        description="Internal cluster ID from the clustering algorithm.",
    )


class NoiseStats(BaseModel):
    """Statistics about complaints that could not be clustered."""

    noise_count: int = Field(ge=0)
    noise_percentage: float = Field(ge=0.0, le=100.0)
    noise_complaint_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# GEOGRAPHIC AGGREGATION
# ---------------------------------------------------------------------------


class DistrictThemeDemand(BaseModel):
    """
    Demand for a specific theme within a geographic unit.
    Used by Data Fusion downstream.
    """

    # --- Geography ---
    geographic_id: str = Field(
        description="Geographic identifier (district_id, ward, or area label).",
    )
    geographic_name: str = Field(description="Human-readable geographic name.")
    geographic_type: str = Field(
        description="Type of geographic unit ('district', 'ward', 'city', 'state').",
    )
    state: str | None = None

    # --- Theme ---
    theme_id: str
    theme_label: str

    # --- Demand ---
    complaint_count: int = Field(ge=0)
    theme_share_in_area: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of this area's complaints belonging to this theme.",
    )
    area_share_of_theme: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of all theme complaints located in this area.",
    )
    total_complaints_in_area: int = Field(ge=0)

    # --- Urgency ---
    urgency_weighted_demand: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Sum of urgency scores for this theme in this area. "
            "None if no urgency data available."
        ),
    )
    mean_urgency: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Mean urgency across complaints in this theme+area. None if missing.",
    )

    # --- Population adjustment ---
    population: int | None = Field(
        default=None,
        description="Population of this geographic area. None if unknown — NOT fabricated.",
    )
    complaints_per_100k: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "complaint_count / population * 100000. "
            "None if population unavailable."
        ),
    )


# ---------------------------------------------------------------------------
# HOTSPOT
# ---------------------------------------------------------------------------


class HotspotRecord(BaseModel):
    """
    A detected civic demand hotspot for a theme in a geographic area.

    hotspot_score formula (IMPLEMENTATION DECISION):
        hotspot_score = (
            demand_weight    * normalized_complaint_count
          + urgency_weight   * urgency_score
          + concentration_weight * concentration_score
        )

    All weights are implementation choices, documented and configurable.
    """

    hotspot_id: str
    geographic_id: str
    geographic_name: str
    geographic_type: str
    state: str | None = None

    theme_id: str
    theme_label: str

    # --- Raw demand ---
    complaint_count: int = Field(ge=0)
    complaint_share: float = Field(
        ge=0.0, le=1.0,
        description="Fraction of area complaints that belong to this theme.",
    )

    # --- Urgency ---
    urgency_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Mean urgency of complaints in this hotspot. None if missing.",
    )

    # --- Concentration ---
    concentration_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How concentrated this theme is in this area relative to all areas. "
            "[IMPLEMENTATION DECISION]"
        ),
    )

    # --- Population normalization ---
    population: int | None = None
    population_adjusted_demand: float | None = Field(
        default=None,
        ge=0.0,
        description="Complaints per 100,000 population. None if population unknown.",
    )

    # --- Hotspot score ---
    hotspot_score: float = Field(
        ge=0.0,
        description="Composite hotspot score (IMPLEMENTATION DECISION formula).",
    )
    hotspot_rank: int = Field(ge=1, description="Rank among all hotspots (1=highest).")

    # --- Confidence ---
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in this hotspot, reduced by low complaint count or low cluster quality.",
    )

    # --- Evidence ---
    supporting_complaint_ids: list[str] = Field(default_factory=list)
    provenance: str = Field(
        description="Description of data sources and processing steps.",
    )


# ---------------------------------------------------------------------------
# DATA FUSION HANDOFF
# ---------------------------------------------------------------------------


class DataFusionRecord(BaseModel):
    """
    Structured record for handoff to Data Fusion / Ranking engines.

    Designed to be consumed by the downstream pipeline:
    Thematic/Hotspot Engine -> Data Fusion -> Ranking -> Policy candidates
    -> Portfolio Optimization.

    This record does NOT couple directly to Portfolio Optimization.
    """

    district_id: str | None = Field(
        default=None,
        description="CivicIntel_District_ID if resolved. None if ward-level only.",
    )
    geographic_id: str
    geographic_name: str
    geographic_type: str
    state: str | None = None

    theme_id: str
    theme_label: str

    complaint_count: int
    demand_strength: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized demand (0-1). [IMPLEMENTATION DECISION]",
    )
    urgency: float | None = None
    concentration: float
    population_adjusted_demand: float | None = None
    hotspot_score: float
    hotspot_rank: int
    confidence: float

    provenance: str


# ---------------------------------------------------------------------------
# MAIN RESULT
# ---------------------------------------------------------------------------


class ThematicHotspotResult(BaseModel):
    """
    Complete output of the Thematic Hotspot Engine.

    Contains themes, hotspots, geographic aggregations,
    data fusion handoffs, and full transparency metadata.
    """

    # --- Run metadata ---
    run_id: str
    run_timestamp: str
    algorithm_version: str = Field(default="thematic-v1.0")

    # --- Input summary ---
    total_complaints: int = Field(ge=0)
    complaints_with_coordinates: int = Field(ge=0)
    complaints_with_district: int = Field(ge=0)
    geographic_units_represented: int = Field(ge=0)

    # --- Clustering summary ---
    clustering_method: str
    n_themes: int = Field(ge=0)
    noise_stats: NoiseStats

    # --- Themes ---
    themes: list[ThemeRecord]

    # --- Geographic aggregations ---
    district_theme_demands: list[DistrictThemeDemand] = Field(default_factory=list)

    # --- Hotspots ---
    hotspots: list[HotspotRecord]

    # --- Data fusion handoff ---
    data_fusion_records: list[DataFusionRecord] = Field(default_factory=list)

    # --- National / global view ---
    top_themes_national: list[str] = Field(
        default_factory=list,
        description="Theme IDs ranked by total complaint count (national/all-data view).",
    )
    top_hotspots_national: list[str] = Field(
        default_factory=list,
        description="Hotspot IDs ranked by hotspot_score.",
    )

    # --- Data quality ---
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
'''

pathlib.Path("app/models/complaint.py").write_text(COMPLAINT_MODEL, encoding="utf-8")
pathlib.Path("app/models/thematic.py").write_text(THEMATIC_MODEL, encoding="utf-8")
print("Models written:", len(COMPLAINT_MODEL), "bytes complaint,", len(THEMATIC_MODEL), "bytes thematic")
