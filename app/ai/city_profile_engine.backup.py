"""
CivicIntel — India-Scale City/District Profile Engine (Engine 3)

Goals:
- Work with any district in the CivicIntel district master dataset.
- Never treat unknown data as an average value.
- Preserve source/provenance.
- Produce deterministic factual text for Engine 2.
- Produce a fixed structured feature schema with an availability mask.
- Support batch embedding for large profile sets.
- Keep the public functions used by Engine 4 compatible.
"""

from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.ai.embedding_engine import embed_text, embed_texts
from app.models.city import City, CityProfile


DEFAULT_DISTRICT_MASTER_PATH = Path(
    "data/evaluation/civicintel_india_district_master_v1.csv"
)

DEFAULT_CACHE_PATH = Path(
    "data/evaluation/district_embeddings_cache.pkl"
)


class FeatureDefinition:
    """Metadata schema definition for a structured city/district feature."""

    def __init__(
        self,
        name: str,
        profile_attr: str,
        min_val: float,
        max_val: float,
        unit: str,
        definition: str,
        transform: str = "linear",
        is_indicator: bool = False,
        weight: float = 1.0,
    ) -> None:
        self.name = name
        self.profile_attr = profile_attr
        self.min_val = min_val
        self.max_val = max_val
        self.unit = unit
        self.definition = definition
        self.transform = transform
        self.is_indicator = is_indicator
        self.weight = weight

    def extract_value(self, profile: CityProfile) -> float | None:
        """Safely extract the raw value from the CityProfile."""
        if self.is_indicator:
            val = profile.development_indicators.get(self.profile_attr)
        else:
            val = getattr(profile, self.profile_attr, None)
        return _finite_or_none(val)

    def normalize(self, val: float | None) -> float:
        """Normalize value to [0, 1]. Missing values return 0.0 in vector representation."""
        if val is None:
            return 0.0
        if self.transform == "log1p":
            if val < 0:
                return 0.0
            val = float(np.log1p(val))

        if self.max_val <= self.min_val:
            raise ValueError(f"Invalid range for feature: {self.name}")

        return float(np.clip((val - self.min_val) / (self.max_val - self.min_val), 0.0, 1.0))

    def is_available(self, profile: CityProfile) -> bool:
        """Check if feature value is available/observed."""
        val = self.extract_value(profile)
        if val is None:
            return False
        if self.transform == "log1p" and val < 0:
            return False
        return True


# Extensible Feature Registry containing metadata definitions for indicators
FEATURE_REGISTRY: list[FeatureDefinition] = [
    FeatureDefinition(
        name="population_log",
        profile_attr="population",
        min_val=8.0,
        max_val=17.0,
        unit="log(people)",
        definition="Logarithm of total population from demographic baseline.",
        transform="log1p",
    ),
    FeatureDefinition(
        name="rural_pct",
        profile_attr="rural_population_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition="Percentage of population residing in rural areas.",
        is_indicator=True,
    ),
    FeatureDefinition(
        name="urban_pct",
        profile_attr="urban_population_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition="Percentage of population residing in urban areas.",
        is_indicator=True,
    ),
    FeatureDefinition(
        name="literacy_rate",
        profile_attr="literacy_rate",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition="Overall literacy rate of the population.",
    ),
    FeatureDefinition(
        name="area_log",
        profile_attr="area_sq_km",
        min_val=2.0,
        max_val=12.0,
        unit="log(sq km)",
        definition="Logarithm of total land area in square kilometers.",
        transform="log1p",
        is_indicator=True,
    ),
    FeatureDefinition(
        name="density_log",
        profile_attr="population_density_per_sqkm",
        min_val=0.0,
        max_val=10.0,
        unit="log(people/sq km)",
        definition="Logarithm of population density per square kilometer.",
        transform="log1p",
        is_indicator=True,
    ),
    # Extensible indicators (can be enabled via STRUCTURED_FEATURE_NAMES)
    FeatureDefinition(
        name="infrastructure_index",
        profile_attr="infrastructure_index",
        min_val=0.0,
        max_val=100.0,
        unit="score",
        definition="Composite index representing physical and digital infrastructure quality.",
    ),
    FeatureDefinition(
        name="health_index",
        profile_attr="health_index",
        min_val=0.0,
        max_val=100.0,
        unit="score",
        definition="Composite health indicator index.",
    ),
    FeatureDefinition(
        name="education_index",
        profile_attr="education_index",
        min_val=0.0,
        max_val=100.0,
        unit="score",
        definition="Composite education index.",
    ),
]

# Legacy compatibility list of active features
STRUCTURED_FEATURE_NAMES: tuple[str, ...] = (
    "population_log",
    "rural_pct",
    "urban_pct",
    "literacy_rate",
    "area_log",
    "density_log",
)

FEATURE_RANGES: dict[str, tuple[float, float]] = {
    f.name: (f.min_val, f.max_val) for f in FEATURE_REGISTRY
}


class DistrictEmbeddingCache:
    """Thread-safe persistent district embedding cache keyed by district ID."""

    def __init__(self, cache_path: Path | str) -> None:
        self.cache_path = Path(cache_path)
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.load()

    def load(self) -> None:
        """Load persistent cache from disk."""
        if not self.cache_path.exists():
            return
        try:
            with open(self.cache_path, "rb") as f:
                data = pickle.load(f)
                if isinstance(data, dict):
                    self._cache = data
        except Exception:
            self._cache = {}

    def save(self) -> None:
        """Atomically save the cache to disk."""
        with self._lock:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = self.cache_path.with_suffix(".tmp")
                with open(temp_path, "wb") as f:
                    pickle.dump(self._cache, f)
                temp_path.replace(self.cache_path)
            except Exception:
                pass

    def get_embedding(self, district_id: str, text: str) -> np.ndarray | None:
        """Retrieve cached embedding if stable ID and text representation match."""
        with self._lock:
            entry = self._cache.get(district_id)
            if entry and isinstance(entry, dict):
                # Text check prevents stale cache entries if template changes
                if entry.get("text") == text:
                    emb = entry.get("embedding")
                    if isinstance(emb, np.ndarray) and emb.shape == (1024,):
                        return emb.astype(np.float32)
            return None

    def set_embedding(self, district_id: str, text: str, embedding: np.ndarray) -> None:
        """Cache embedding for a district ID and its exact text representation."""
        with self._lock:
            self._cache[district_id] = {
                "text": text,
                "embedding": np.asarray(embedding, dtype=np.float32),
            }


_global_cache_lock = threading.Lock()
_global_cache: DistrictEmbeddingCache | None = None


def get_global_cache() -> DistrictEmbeddingCache:
    """Thread-safe access to the global embedding cache instance."""
    global _global_cache
    if _global_cache is None:
        with _global_cache_lock:
            if _global_cache is None:
                _global_cache = DistrictEmbeddingCache(DEFAULT_CACHE_PATH)
    return _global_cache


def _finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _normalize(value: float | None, minimum: float, maximum: float) -> float:
    if value is None:
        return 0.0
    if maximum <= minimum:
        raise ValueError("Invalid feature normalization range.")
    return float(np.clip((value - minimum) / (maximum - minimum), 0.0, 1.0))


def _require_profile(profile: CityProfile) -> None:
    if not isinstance(profile, CityProfile):
        raise TypeError(
            f"profile must be CityProfile, got {type(profile).__name__}"
        )


def build_city_text_representation(profile: CityProfile) -> str:
    """Build deterministic factual text for Engine 2 embedding."""
    _require_profile(profile)

    city = profile.city
    lines: list[str] = [
        f"District: {city.name}.",
        f"State or Union Territory: {city.state}.",
        f"Country: {city.country}.",
    ]

    if profile.population is not None:
        lines.append(f"Population baseline: {profile.population:,}.")
    if profile.literacy_rate is not None:
        lines.append(f"Literacy rate baseline: {profile.literacy_rate:.2f}%.")
    if profile.terrain:
        lines.append(f"Terrain: {profile.terrain}.")
    if profile.climate:
        lines.append(f"Climate: {profile.climate}.")
    if profile.primary_occupations:
        occupations = ", ".join(sorted(set(profile.primary_occupations)))
        lines.append(f"Primary occupations: {occupations}.")
    if profile.economy_profile:
        lines.append(f"Economic profile: {profile.economy_profile}")
    if profile.natural_resources:
        resources = ", ".join(sorted(set(profile.natural_resources)))
        lines.append(f"Natural resources: {resources}.")
    if profile.cultural_profile:
        lines.append(f"Cultural profile: {profile.cultural_profile}")
    if profile.infrastructure_index is not None:
        lines.append(
            f"Infrastructure index: {profile.infrastructure_index:.2f}/100."
        )
    if profile.health_index is not None:
        lines.append(f"Health index: {profile.health_index:.2f}/100.")
    if profile.education_index is not None:
        lines.append(f"Education index: {profile.education_index:.2f}/100.")

    if profile.development_indicators:
        items: list[str] = []
        for key in sorted(profile.development_indicators):
            value = profile.development_indicators[key]
            if value is None:
                continue
            if isinstance(value, (int, float, np.integer, np.floating)):
                items.append(f"{key}={float(value):.4f}")
            else:
                items.append(f"{key}={value}")
        if items:
            lines.append(
                "Additional development indicators: "
                + "; ".join(items)
                + "."
            )

    return " ".join(lines)


def vectorize_city_profile(
    profile: CityProfile,
    cache: DistrictEmbeddingCache | None = None,
) -> np.ndarray:
    """Generate one normalized 1024-dimensional semantic embedding (uses cache)."""
    _require_profile(profile)
    text = build_city_text_representation(profile)
    district_id = profile.city.city_id

    active_cache = cache or get_global_cache()
    if district_id and active_cache:
        cached = active_cache.get_embedding(district_id, text)
        if cached is not None:
            return cached

    embedding = embed_text(text)
    if district_id and active_cache:
        active_cache.set_embedding(district_id, text, embedding)
        active_cache.save()

    return embedding


def vectorize_city_profiles(
    profiles: Sequence[CityProfile],
    batch_size: int = 16,
    cache: DistrictEmbeddingCache | None = None,
) -> np.ndarray:
    """Generate embeddings for many profiles in one Engine 2 batch (uses cache)."""
    if not profiles:
        raise ValueError("profiles cannot be empty.")
    for profile in profiles:
        _require_profile(profile)

    active_cache = cache or get_global_cache()
    results = [None] * len(profiles)
    to_embed_indices = []
    to_embed_texts = []

    for idx, profile in enumerate(profiles):
        text = build_city_text_representation(profile)
        district_id = profile.city.city_id

        cached = None
        if district_id and active_cache:
            cached = active_cache.get_embedding(district_id, text)

        if cached is not None:
            results[idx] = cached
        else:
            to_embed_indices.append(idx)
            to_embed_texts.append(text)

    if to_embed_indices:
        embeddings = embed_texts(to_embed_texts, batch_size=batch_size)
        for sub_idx, embedding in enumerate(embeddings):
            parent_idx = to_embed_indices[sub_idx]
            results[parent_idx] = embedding

            profile = profiles[parent_idx]
            district_id = profile.city.city_id
            text = to_embed_texts[sub_idx]
            if district_id and active_cache:
                active_cache.set_embedding(district_id, text, embedding)

        if active_cache:
            active_cache.save()

    return np.vstack(results)


def _get_feature_def(name: str) -> FeatureDefinition:
    for f in FEATURE_REGISTRY:
        if f.name == name:
            return f
    raise KeyError(f"Feature '{name}' not found in registry.")


def extract_structured_features(profile: CityProfile) -> dict[str, float]:
    """Return a fixed normalized feature schema driven by FEATURE_REGISTRY.

    Missing values become 0.0 in the numerical vector. Callers should use
    structured_feature_availability() or structured_feature_mask() to determine
    whether a value was actually observed.
    """
    _require_profile(profile)

    features = {}
    for name in STRUCTURED_FEATURE_NAMES:
        f_def = _get_feature_def(name)
        val = f_def.extract_value(profile)
        features[name] = f_def.normalize(val)
    return features


def structured_feature_availability(profile: CityProfile) -> dict[str, bool]:
    """Return whether each structured feature is actually observed."""
    _require_profile(profile)

    availability = {}
    for name in STRUCTURED_FEATURE_NAMES:
        f_def = _get_feature_def(name)
        availability[name] = f_def.is_available(profile)
    return availability


def structured_feature_vector(profile: CityProfile) -> np.ndarray:
    """Return fixed-order float32 normalized structured features."""
    features = extract_structured_features(profile)
    return np.asarray(
        [features[name] for name in STRUCTURED_FEATURE_NAMES],
        dtype=np.float32,
    )


def structured_feature_mask(profile: CityProfile) -> np.ndarray:
    """Return a 0/1 float32 availability mask aligned to the feature vector."""
    availability = structured_feature_availability(profile)
    return np.asarray(
        [1.0 if availability[name] else 0.0 for name in STRUCTURED_FEATURE_NAMES],
        dtype=np.float32,
    )


def build_profile_from_row(row: dict) -> CityProfile:
    """Build a CityProfile from one CivicIntel district-master CSV row."""
    for key in ("CivicIntel_District_ID", "State", "District"):
        if key not in row:
            raise ValueError(f"District master row missing required field: {key}")

    population = _finite_or_none(row.get("Population_2011"))
    literacy = _finite_or_none(row.get("Literacy_Pct_2011"))
    rural = _finite_or_none(row.get("Rural_Pct_2011"))
    urban = _finite_or_none(row.get("Urban_Pct_2011"))
    area = _finite_or_none(row.get("Area_Sq_Km_2011"))
    density = _finite_or_none(row.get("Density_Per_Sq_Km_2011"))

    indicators: dict[str, float | None] = {}
    if rural is not None:
        indicators["rural_population_pct"] = rural
    if urban is not None:
        indicators["urban_population_pct"] = urban
    if area is not None:
        indicators["area_sq_km"] = area
    if density is not None:
        indicators["population_density_per_sqkm"] = density

    source_metadata: dict[str, str] = {}
    for key in (
        "Current_Administrative_Source",
        "Current_Administrative_Source_Date",
        "Historical_Source",
        "Demographic_Baseline",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            source_metadata[key] = str(value)

    return CityProfile(
        city=City(
            city_id=str(row["CivicIntel_District_ID"]).strip(),
            name=str(row["District"]).strip(),
            state=str(row["State"]).strip(),
        ),
        population=int(round(population)) if population is not None else None,
        literacy_rate=literacy,
        development_indicators=indicators,
        source_metadata=source_metadata,
    )


if __name__ == "__main__":
    from app.data.seed_cities import get_city_profile

    profile = get_city_profile("koraput")

    print("=" * 80)
    print("CIVICINTEL ENGINE 3 — CITY PROFILE")
    print("=" * 80)
    print("\nFACTUAL REPRESENTATION:")
    print(build_city_text_representation(profile))

    print("\nSTRUCTURED FEATURES:")
    for key, value in extract_structured_features(profile).items():
        print(f"{key:20} = {value:.4f}")

    print("\nAVAILABILITY:")
    for key, value in structured_feature_availability(profile).items():
        print(f"{key:20} = {value}")

    vector = structured_feature_vector(profile)
    mask = structured_feature_mask(profile)
    print("\nSTRUCTURED VECTOR:")
    print(f"shape = {vector.shape}")
    print(f"dtype = {vector.dtype}")
    print(f"mask  = {mask}")

    embedding = vectorize_city_profile(profile)
    print("\nSEMANTIC EMBEDDING:")
    print(f"shape = {embedding.shape}")
    print(f"dtype = {embedding.dtype}")
    print(f"norm  = {float(np.linalg.norm(embedding)):.8f}")
