"""
CivicIntel — India-Scale City/District Profile Engine

Responsibilities
----------------
- Build deterministic factual district representations.
- Preserve source provenance.
- Integrate development and Census 2011 information.
- Integrate Census 2011 Rural/Urban information.
- Derive canonical population density from population / area.
- Preserve reported source density separately.
- Derive validated demographic percentage features.
- Never fabricate missing values.
- Maintain an explicit structured-feature availability mask.
- Generate 1024-dimensional embeddings through Engine 2.
- Support single and batch embeddings.
- Persist embeddings with stale-text protection.
- Preserve Engine 4 compatibility.
"""

from __future__ import annotations

import hashlib
import pickle
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.ai.embedding_engine import embed_text, embed_texts
from app.models.city import City, CityProfile


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CACHE_PATH = Path(
    "data/evaluation/district_embeddings_cache.pkl"
)

EMBEDDING_DIMENSION = 1024

NORMALIZATION_TOLERANCE = 1e-4


# ============================================================================
# GENERIC HELPERS
# ============================================================================

def _finite_or_none(
    value: object,
) -> float | None:
    """Convert a value to a finite float, otherwise None."""

    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return None

        if value.lower() in {"nan", "none", "null"}:
            return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(result):
        return None

    return result


def _normalize(
    value: float | None,
    minimum: float,
    maximum: float,
) -> float:
    """Normalize an observed value to [0, 1]."""

    if value is None:
        return 0.0

    if maximum <= minimum:
        raise ValueError(
            "Invalid feature normalization range."
        )

    return float(
        np.clip(
            (value - minimum) / (maximum - minimum),
            0.0,
            1.0,
        )
    )


def _require_profile(
    profile: CityProfile,
) -> None:
    """Validate that input is a CityProfile."""

    if not isinstance(profile, CityProfile):
        raise TypeError(
            "profile must be CityProfile, "
            f"got {type(profile).__name__}"
        )


def _safe_text(
    value: object,
) -> str | None:
    """Convert arbitrary value to a non-empty string."""

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    return text


# ============================================================================
# FEATURE DEFINITION
# ============================================================================

class FeatureDefinition:
    """Definition and normalization rules for one structured feature."""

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

    def extract_value(
        self,
        profile: CityProfile,
    ) -> float | None:
        """Extract a finite raw value from the profile."""

        if self.is_indicator:
            value = profile.development_indicators.get(
                self.profile_attr
            )
        else:
            value = getattr(
                profile,
                self.profile_attr,
                None,
            )

        return _finite_or_none(value)

    def normalize(
        self,
        value: float | None,
    ) -> float:
        """Normalize a feature to [0, 1]."""

        if value is None:
            return 0.0

        if self.transform == "log1p":
            if value < 0:
                return 0.0

            value = float(
                np.log1p(value)
            )

        return _normalize(
            value,
            self.min_val,
            self.max_val,
        )

    def is_available(
        self,
        profile: CityProfile,
    ) -> bool:
        """Return whether the feature has an observed value."""

        value = self.extract_value(
            profile
        )

        if value is None:
            return False

        if (
            self.transform == "log1p"
            and value < 0
        ):
            return False

        return True


# ============================================================================
# FEATURE REGISTRY
# ============================================================================

FEATURE_REGISTRY: list[FeatureDefinition] = [

    FeatureDefinition(
        name="population_log",
        profile_attr="population",
        min_val=8.0,
        max_val=17.0,
        unit="log(people)",
        definition="Logarithm of district population.",
        transform="log1p",
        weight=1.0,
    ),

    FeatureDefinition(
        name="rural_pct",
        profile_attr="rural_population_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of population residing in rural areas."
        ),
        is_indicator=True,
        weight=1.0,
    ),

    FeatureDefinition(
        name="urban_pct",
        profile_attr="urban_population_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of population residing in urban areas."
        ),
        is_indicator=True,
        weight=1.0,
    ),

    FeatureDefinition(
        name="literacy_rate",
        profile_attr="literacy_rate",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition="District literacy rate.",
        weight=1.0,
    ),

    FeatureDefinition(
        name="area_log",
        profile_attr="area_sq_km",
        min_val=2.0,
        max_val=12.0,
        unit="log(square km)",
        definition="Logarithm of district area.",
        transform="log1p",
        is_indicator=True,
        weight=0.75,
    ),

    FeatureDefinition(
        name="density_log",
        profile_attr="population_density_per_sqkm",
        min_val=0.0,
        max_val=10.0,
        unit="log(people/square km)",
        definition=(
            "Logarithm of canonical population density "
            "derived from population divided by area."
        ),
        transform="log1p",
        is_indicator=True,
        weight=1.0,
    ),

    FeatureDefinition(
        name="age_0_6_pct",
        profile_attr="age_0_6_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of total population aged 0 to 6 years."
        ),
        is_indicator=True,
        weight=0.75,
    ),

    FeatureDefinition(
        name="male_pct",
        profile_attr="male_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of total population that is male."
        ),
        is_indicator=True,
        weight=0.5,
    ),

    FeatureDefinition(
        name="female_pct",
        profile_attr="female_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of total population that is female."
        ),
        is_indicator=True,
        weight=0.5,
    ),

    FeatureDefinition(
        name="sc_pct",
        profile_attr="sc_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of total population "
            "belonging to Scheduled Castes."
        ),
        is_indicator=True,
        weight=0.75,
    ),

    FeatureDefinition(
        name="st_pct",
        profile_attr="st_pct",
        min_val=0.0,
        max_val=100.0,
        unit="percentage",
        definition=(
            "Percentage of total population "
            "belonging to Scheduled Tribes."
        ),
        is_indicator=True,
        weight=0.75,
    ),

    FeatureDefinition(
        name="infrastructure_index",
        profile_attr="infrastructure_index",
        min_val=0.0,
        max_val=100.0,
        unit="score",
        definition="Infrastructure development index.",
        weight=1.0,
    ),

    FeatureDefinition(
        name="health_index",
        profile_attr="health_index",
        min_val=0.0,
        max_val=100.0,
        unit="score",
        definition="Healthcare development index.",
        weight=1.0,
    ),

    FeatureDefinition(
        name="education_index",
        profile_attr="education_index",
        min_val=0.0,
        max_val=100.0,
        unit="score",
        definition="Education development index.",
        weight=1.0,
    ),
]


# ============================================================================
# ACTIVE STRUCTURED FEATURE SCHEMA
# ============================================================================

STRUCTURED_FEATURE_NAMES: tuple[str, ...] = (
    "population_log",
    "rural_pct",
    "urban_pct",
    "literacy_rate",
    "area_log",
    "density_log",
    "age_0_6_pct",
    "male_pct",
    "female_pct",
    "sc_pct",
    "st_pct",
)


FEATURE_RANGES: dict[
    str,
    tuple[float, float],
] = {
    feature.name: (
        feature.min_val,
        feature.max_val,
    )
    for feature in FEATURE_REGISTRY
}


def _get_feature_definition(
    name: str,
) -> FeatureDefinition:
    """Return one feature definition by name."""

    for feature in FEATURE_REGISTRY:
        if feature.name == name:
            return feature

    raise KeyError(
        f"Feature '{name}' not found in registry."
    )


# ============================================================================
# EMBEDDING CACHE
# ============================================================================

class DistrictEmbeddingCache:
    """Persistent embedding cache with stale-text protection."""

    def __init__(
        self,
        cache_path: Path | str,
    ) -> None:
        self.cache_path = Path(
            cache_path
        )

        self._cache: dict[
            str,
            dict[str, Any],
        ] = {}

        self._lock = threading.Lock()

        self.load()

    @staticmethod
    def _hash_text(
        text: str,
    ) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    def load(self) -> None:

        if not self.cache_path.exists():
            return

        try:
            with self.cache_path.open(
                "rb"
            ) as file:
                data = pickle.load(
                    file
                )

            if isinstance(
                data,
                dict,
            ):
                self._cache = data

        except Exception:
            self._cache = {}

    def save(self) -> None:

        with self._lock:
            try:
                self.cache_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                temp_path = (
                    self.cache_path.with_suffix(
                        ".tmp"
                    )
                )

                with temp_path.open(
                    "wb"
                ) as file:
                    pickle.dump(
                        self._cache,
                        file,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )

                temp_path.replace(
                    self.cache_path
                )

            except Exception:
                # Cache persistence must never break the engine.
                pass

    def get_embedding(
        self,
        district_id: str,
        text: str,
    ) -> np.ndarray | None:

        if not district_id:
            return None

        expected_hash = (
            self._hash_text(text)
        )

        with self._lock:

            entry = self._cache.get(
                district_id
            )

            if not isinstance(
                entry,
                dict,
            ):
                return None

            if entry.get(
                "text_hash"
            ) != expected_hash:
                return None

            embedding = entry.get(
                "embedding"
            )

            if embedding is None:
                return None

            embedding = np.asarray(
                embedding,
                dtype=np.float32,
            )

            if embedding.shape != (
                EMBEDDING_DIMENSION,
            ):
                return None

            if not np.all(
                np.isfinite(
                    embedding
                )
            ):
                return None

            norm = float(
                np.linalg.norm(
                    embedding
                )
            )

            if not np.isclose(
                norm,
                1.0,
                atol=NORMALIZATION_TOLERANCE,
            ):
                return None

            return embedding

    def set_embedding(
        self,
        district_id: str,
        text: str,
        embedding: np.ndarray,
    ) -> None:

        if not district_id:
            return

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.shape != (
            EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                "Invalid embedding shape: "
                f"{embedding.shape}"
            )

        if not np.all(
            np.isfinite(
                embedding
            )
        ):
            raise ValueError(
                "Cannot cache non-finite embedding."
            )

        self._cache[
            district_id
        ] = {
            "text": text,
            "text_hash": self._hash_text(
                text
            ),
            "embedding": embedding.copy(),
        }


_global_cache_lock = threading.Lock()

_global_cache: DistrictEmbeddingCache | None = None


def get_global_cache() -> DistrictEmbeddingCache:

    global _global_cache

    if _global_cache is None:

        with _global_cache_lock:

            if _global_cache is None:

                _global_cache = (
                    DistrictEmbeddingCache(
                        DEFAULT_CACHE_PATH
                    )
                )

    return _global_cache


# ============================================================================
# FACTUAL TEXT REPRESENTATION
# ============================================================================

def build_city_text_representation(
    profile: CityProfile,
) -> str:
    """
    Build deterministic factual text.

    Only observed information is included.
    """

    _require_profile(
        profile
    )

    city = profile.city

    lines: list[str] = [
        f"District: {city.name}.",
        f"State or Union Territory: {city.state}.",
        f"Country: {city.country}.",
    ]

    if profile.population is not None:
        lines.append(
            "Population baseline: "
            f"{profile.population:,}."
        )

    if profile.literacy_rate is not None:
        lines.append(
            "Literacy rate baseline: "
            f"{profile.literacy_rate:.2f}%."
        )

    if profile.terrain:
        lines.append(
            f"Terrain: {profile.terrain}."
        )

    if profile.climate:
        lines.append(
            f"Climate: {profile.climate}."
        )

    if profile.primary_occupations:
        occupations = ", ".join(
            sorted(
                set(
                    profile.primary_occupations
                )
            )
        )

        lines.append(
            f"Primary occupations: {occupations}."
        )

    if profile.economy_profile:
        lines.append(
            "Economic profile: "
            f"{profile.economy_profile}."
        )

    if profile.natural_resources:
        resources = ", ".join(
            sorted(
                set(
                    profile.natural_resources
                )
            )
        )

        lines.append(
            f"Natural resources: {resources}."
        )

    if profile.cultural_profile:
        lines.append(
            "Cultural profile: "
            f"{profile.cultural_profile}."
        )

    if profile.infrastructure_index is not None:
        lines.append(
            "Infrastructure index: "
            f"{profile.infrastructure_index:.2f}/100."
        )

    if profile.health_index is not None:
        lines.append(
            "Health index: "
            f"{profile.health_index:.2f}/100."
        )

    if profile.education_index is not None:
        lines.append(
            "Education index: "
            f"{profile.education_index:.2f}/100."
        )

    if profile.development_indicators:

        items: list[str] = []

        for key in sorted(
            profile.development_indicators
        ):

            value = profile.development_indicators[
                key
            ]

            if value is None:
                continue

            if isinstance(
                value,
                (
                    int,
                    float,
                    np.integer,
                    np.floating,
                ),
            ):
                items.append(
                    f"{key}={float(value):.4f}"
                )
            else:
                items.append(
                    f"{key}={value}"
                )

        if items:
            lines.append(
                "Additional development indicators: "
                + "; ".join(items)
                + "."
            )

    return " ".join(
        lines
    )


# ============================================================================
# EMBEDDING
# ============================================================================

def vectorize_city_profile(
    profile: CityProfile,
    cache: DistrictEmbeddingCache | None = None,
) -> np.ndarray:

    _require_profile(
        profile
    )

    text = build_city_text_representation(
        profile
    )

    district_id = (
        profile.city.city_id.strip()
        if profile.city.city_id
        else ""
    )

    active_cache = (
        cache
        if cache is not None
        else get_global_cache()
    )

    if district_id:

        cached = (
            active_cache.get_embedding(
                district_id,
                text,
            )
        )

        if cached is not None:
            return cached

    embedding = embed_text(
        text
    )

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if embedding.shape != (
        EMBEDDING_DIMENSION,
    ):
        raise ValueError(
            "Embedding engine returned unexpected "
            f"shape: {embedding.shape}"
        )

    if not np.all(
        np.isfinite(
            embedding
        )
    ):
        raise ValueError(
            "Embedding engine returned non-finite values."
        )

    norm = float(
        np.linalg.norm(
            embedding
        )
    )

    if not np.isclose(
        norm,
        1.0,
        atol=NORMALIZATION_TOLERANCE,
    ):
        raise ValueError(
            f"Embedding is not normalized. "
            f"Norm={norm:.8f}"
        )

    if district_id:

        active_cache.set_embedding(
            district_id,
            text,
            embedding,
        )

        active_cache.save()

    return embedding


def vectorize_city_profiles(
    profiles: Sequence[CityProfile],
    batch_size: int = 16,
    cache: DistrictEmbeddingCache | None = None,
) -> np.ndarray:

    if not profiles:
        raise ValueError(
            "profiles cannot be empty."
        )

    if not isinstance(
        batch_size,
        int,
    ):
        raise TypeError(
            "batch_size must be an integer."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    for profile in profiles:
        _require_profile(
            profile
        )

    active_cache = (
        cache
        if cache is not None
        else get_global_cache()
    )

    results: list[
        np.ndarray | None
    ] = [None] * len(
        profiles
    )

    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for index, profile in enumerate(
        profiles
    ):

        text = build_city_text_representation(
            profile
        )

        district_id = (
            profile.city.city_id.strip()
            if profile.city.city_id
            else ""
        )

        cached = None

        if district_id:
            cached = (
                active_cache.get_embedding(
                    district_id,
                    text,
                )
            )

        if cached is not None:

            results[index] = cached

        else:

            missing_indices.append(
                index
            )

            missing_texts.append(
                text
            )

    if missing_texts:

        embeddings = embed_texts(
            missing_texts,
            batch_size=batch_size,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.shape != (
            len(missing_texts),
            EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                "Embedding engine returned unexpected "
                f"batch shape: {embeddings.shape}"
            )

        for sub_index, embedding in enumerate(
            embeddings
        ):

            parent_index = (
                missing_indices[
                    sub_index
                ]
            )

            embedding = np.asarray(
                embedding,
                dtype=np.float32,
            )

            if not np.all(
                np.isfinite(
                    embedding
                )
            ):
                raise ValueError(
                    "Batch embedding contains "
                    "non-finite values."
                )

            norm = float(
                np.linalg.norm(
                    embedding
                )
            )

            if not np.isclose(
                norm,
                1.0,
                atol=NORMALIZATION_TOLERANCE,
            ):
                raise ValueError(
                    "Batch embedding is not normalized. "
                    f"Norm={norm:.8f}"
                )

            results[parent_index] = embedding

            profile = profiles[
                parent_index
            ]

            district_id = (
                profile.city.city_id.strip()
                if profile.city.city_id
                else ""
            )

            if district_id:

                active_cache.set_embedding(
                    district_id,
                    missing_texts[
                        sub_index
                    ],
                    embedding,
                )

        active_cache.save()

    if any(
        result is None
        for result in results
    ):
        raise RuntimeError(
            "Failed to generate embeddings "
            "for one or more profiles."
        )

    matrix = np.vstack(
        results
    ).astype(
        np.float32,
        copy=False,
    )

    norms = np.linalg.norm(
        matrix,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=NORMALIZATION_TOLERANCE,
    ):
        raise ValueError(
            "One or more batch embeddings "
            "are not normalized."
        )

    return matrix


# ============================================================================
# STRUCTURED FEATURE EXTRACTION
# ============================================================================

def extract_structured_features(
    profile: CityProfile,
) -> dict[str, float]:

    _require_profile(
        profile
    )

    result: dict[
        str,
        float,
    ] = {}

    for name in STRUCTURED_FEATURE_NAMES:

        definition = (
            _get_feature_definition(
                name
            )
        )

        raw_value = (
            definition.extract_value(
                profile
            )
        )

        result[name] = (
            definition.normalize(
                raw_value
            )
        )

    return result


def structured_feature_availability(
    profile: CityProfile,
) -> dict[str, bool]:

    _require_profile(
        profile
    )

    result: dict[
        str,
        bool,
    ] = {}

    for name in STRUCTURED_FEATURE_NAMES:

        definition = (
            _get_feature_definition(
                name
            )
        )

        result[name] = (
            definition.is_available(
                profile
            )
        )

    return result


def structured_feature_vector(
    profile: CityProfile,
) -> np.ndarray:

    features = (
        extract_structured_features(
            profile
        )
    )

    return np.asarray(
        [
            features[name]
            for name in STRUCTURED_FEATURE_NAMES
        ],
        dtype=np.float32,
    )


def structured_feature_mask(
    profile: CityProfile,
) -> np.ndarray:

    availability = (
        structured_feature_availability(
            profile
        )
    )

    return np.asarray(
        [
            1.0
            if availability[name]
            else 0.0
            for name in STRUCTURED_FEATURE_NAMES
        ],
        dtype=np.float32,
    )


# ============================================================================
# PROFILE CONSTRUCTION
# ============================================================================

def build_profile_from_row(
    row: dict,
) -> CityProfile:
    """
    Build CityProfile from a normalized repository row.

    Source precedence
    -----------------
    Population:
        validated/reconstructed Census population
        >
        development population

    Literacy:
        Census-derived literacy
        >
        development literacy

    Rural / Urban:
        validated Census Rural/Urban
        >
        development Rural/Urban

    Area:
        development area

    Density:
        canonical population / area

    Important:
    Missing values remain missing.
    """

    required_fields = (
        "CivicIntel_District_ID",
        "State",
        "District",
    )

    for key in required_fields:

        if key not in row:
            raise ValueError(
                "District row missing required "
                f"field: {key}"
            )

    # ========================================================================
    # DEVELOPMENT VALUES
    # ========================================================================

    development_population = _finite_or_none(
        row.get(
            "Development_Population_2011"
        )
    )

    development_literacy = _finite_or_none(
        row.get(
            "Development_Literacy_Pct_2011"
        )
    )

    development_rural = _finite_or_none(
        row.get(
            "Development_Rural_Pct_2011"
        )
    )

    development_urban = _finite_or_none(
        row.get(
            "Development_Urban_Pct_2011"
        )
    )

    development_area = _finite_or_none(
        row.get(
            "Development_Area_Sq_Km_2011"
        )
    )

    development_density_reported = (
        _finite_or_none(
            row.get(
                "Development_Density_Per_Sq_Km_2011"
            )
        )
    )

    # ========================================================================
    # CENSUS VALUES
    # ========================================================================

    census_population = _finite_or_none(
        row.get(
            "Census_Population_2011"
        )
    )

    census_male_population = _finite_or_none(
        row.get(
            "Census_Male_Population_2011"
        )
    )

    census_female_population = _finite_or_none(
        row.get(
            "Census_Female_Population_2011"
        )
    )

    census_age_0_6 = _finite_or_none(
        row.get(
            "Census_Age_0_6_Population_2011"
        )
    )

    census_sc_population = _finite_or_none(
        row.get(
            "Census_SC_Population_2011"
        )
    )

    census_st_population = _finite_or_none(
        row.get(
            "Census_ST_Population_2011"
        )
    )

    census_literate_population = _finite_or_none(
        row.get(
            "Census_Literate_Population_2011"
        )
    )

    census_illiterate_population = _finite_or_none(
        row.get(
            "Census_Illiterate_Population_2011"
        )
    )

    # ========================================================================
    # CANONICAL POPULATION
    # ========================================================================

    population = (
        census_population
        if census_population is not None
        else development_population
    )

    # ========================================================================
    # CANONICAL LITERACY
    # ========================================================================

    census_literacy = None

    if (
        census_population is not None
        and census_age_0_6 is not None
        and census_literate_population is not None
    ):

        population_age_7_plus = (
            census_population
            - census_age_0_6
        )

        if population_age_7_plus > 0:

            census_literacy = (
                census_literate_population
                / population_age_7_plus
                * 100.0
            )

    literacy = (
        census_literacy
        if census_literacy is not None
        else development_literacy
    )

    # ========================================================================
    # CANONICAL RURAL / URBAN
    # ========================================================================

    census_rural = _finite_or_none(
        row.get(
            "Census_Rural_Pct_2011"
        )
    )

    census_urban = _finite_or_none(
        row.get(
            "Census_Urban_Pct_2011"
        )
    )

    rural = (
        census_rural
        if census_rural is not None
        else development_rural
    )

    urban = (
        census_urban
        if census_urban is not None
        else development_urban
    )

    # ========================================================================
    # CANONICAL AREA + DENSITY
    # ========================================================================

    canonical_density = None

    if (
        population is not None
        and development_area is not None
        and development_area > 0
    ):

        canonical_density = (
            population
            / development_area
        )

    # ========================================================================
    # DEMOGRAPHIC PERCENTAGES
    # ========================================================================

    age_0_6_pct = None

    if (
        population is not None
        and population > 0
        and census_age_0_6 is not None
    ):

        age_0_6_pct = (
            census_age_0_6
            / population
            * 100.0
        )

    male_pct = None

    if (
        population is not None
        and population > 0
        and census_male_population is not None
    ):

        male_pct = (
            census_male_population
            / population
            * 100.0
        )

    female_pct = None

    if (
        population is not None
        and population > 0
        and census_female_population is not None
    ):

        female_pct = (
            census_female_population
            / population
            * 100.0
        )

    sc_pct = None

    if (
        population is not None
        and population > 0
        and census_sc_population is not None
    ):

        sc_pct = (
            census_sc_population
            / population
            * 100.0
        )

    st_pct = None

    if (
        population is not None
        and population > 0
        and census_st_population is not None
    ):

        st_pct = (
            census_st_population
            / population
            * 100.0
        )

    # ========================================================================
    # DEVELOPMENT INDICATORS
    # ========================================================================

    indicators: dict[
        str,
        float | None,
    ] = {}

    if rural is not None:
        indicators[
            "rural_population_pct"
        ] = rural

    if urban is not None:
        indicators[
            "urban_population_pct"
        ] = urban

    if development_area is not None:
        indicators[
            "area_sq_km"
        ] = development_area

    if canonical_density is not None:

        indicators[
            "population_density_per_sqkm"
        ] = canonical_density

        indicators[
            "derived_population_density_per_sqkm"
        ] = canonical_density

    if development_density_reported is not None:

        indicators[
            "reported_density_per_sqkm"
        ] = development_density_reported

    # ========================================================================
    # CENSUS COUNTS
    # ========================================================================

    census_values = {
        "population_2011":
            census_population,

        "male_population_2011":
            census_male_population,

        "female_population_2011":
            census_female_population,

        "age_0_6_population_2011":
            census_age_0_6,

        "sc_population_2011":
            census_sc_population,

        "st_population_2011":
            census_st_population,

        "literate_population_2011":
            census_literate_population,

        "illiterate_population_2011":
            census_illiterate_population,

        "literacy_rate_2011":
            census_literacy,
    }

    for key, value in census_values.items():

        if value is not None:
            indicators[key] = value

    # ========================================================================
    # DERIVED DEMOGRAPHIC PERCENTAGES
    # ========================================================================

    derived_percentages = {
        "age_0_6_pct":
            age_0_6_pct,

        "male_pct":
            male_pct,

        "female_pct":
            female_pct,

        "sc_pct":
            sc_pct,

        "st_pct":
            st_pct,
    }

    for key, value in derived_percentages.items():

        if value is not None:
            indicators[key] = value

    # ========================================================================
    # PROVENANCE
    # ========================================================================

    source_metadata: dict[
        str,
        str,
    ] = {}

    metadata_fields = (
        "Current_Administrative_Source",
        "Current_Administrative_Source_Date",
        "Historical_Source",
        "Demographic_Baseline",
        "Census_2011_Source",
        "Census_2011_Reference_Year",
        "Rural_Urban_2011_Source",
    )

    for key in metadata_fields:

        value = _safe_text(
            row.get(key)
        )

        if value is not None:
            source_metadata[key] = value

    # ------------------------------------------------------------------------
    # Historical Census status
    #
    # Keep legacy external status vocabulary for compatibility:
    #
    #   Matched historical district
    #   No Census 2011 direct match
    #
    # Preserve the richer internal lineage metadata separately.
    # ------------------------------------------------------------------------

    census_match_status = _safe_text(
        row.get(
            "Census_2011_Match_Status"
        )
    )

    if census_match_status in {
        "DIRECT_HISTORICAL_MATCH",
        "RECONSTRUCTED_HISTORICAL",
        "Matched historical district",
    }:

        source_metadata[
            "Census_2011_Match_Status"
        ] = "Matched historical district"

    elif census_match_status in {
        "NO_HISTORICAL_MATCH",
        "No Census 2011 direct match",
    }:

        source_metadata[
            "Census_2011_Match_Status"
        ] = "No Census 2011 direct match"

    else:

        source_metadata[
            "Census_2011_Match_Status"
        ] = (
            "Matched historical district"
            if census_population is not None
            else "No Census 2011 direct match"
        )

    source_metadata.setdefault(
        "Census_2011_Source",
        "Census of India 2011 PCA",
    )

    source_metadata.setdefault(
        "Census_2011_Reference_Year",
        "2011",
    )

    # ------------------------------------------------------------------------
    # Detailed historical lineage metadata
    # ------------------------------------------------------------------------

    historical_method = _safe_text(
        row.get(
            "Census_Historical_Match_Method"
        )
    )

    historical_district = _safe_text(
        row.get(
            "Census_Historical_District_Name"
        )
    )

    historical_state = _safe_text(
        row.get(
            "Census_Historical_State_Name"
        )
    )

    historical_code = _safe_text(
        row.get(
            "Census_Historical_District_Code"
        )
    )

    if historical_method is not None:
        source_metadata[
            "Census_Historical_Match_Method"
        ] = historical_method

    if historical_district is not None:
        source_metadata[
            "Census_Historical_District_Name"
        ] = historical_district

    if historical_state is not None:
        source_metadata[
            "Census_Historical_State_Name"
        ] = historical_state

    if historical_code is not None:
        source_metadata[
            "Census_Historical_District_Code"
        ] = historical_code

    # ------------------------------------------------------------------------
    # Rural / Urban provenance
    # ------------------------------------------------------------------------

    rural_urban_status = _safe_text(
        row.get(
            "Rural_Urban_2011_Status"
        )
    )

    if rural_urban_status in {
        "DIRECT_HISTORICAL_MATCH",
        "Matched historical district",
    }:

        source_metadata[
            "Rural_Urban_2011_Status"
        ] = "Matched historical district"

    elif rural_urban_status in {
        "RECONSTRUCTED_HISTORICAL",
    }:

        source_metadata[
            "Rural_Urban_2011_Status"
        ] = "Matched historical district"

        source_metadata[
            "Rural_Urban_Historical_Method"
        ] = "RECONSTRUCTED_HISTORICAL"

    elif rural_urban_status in {
        "NO_HISTORICAL_MATCH",
        "No Census 2011 direct match",
    }:

        source_metadata[
            "Rural_Urban_2011_Status"
        ] = "No Census 2011 direct match"

    else:

        source_metadata[
            "Rural_Urban_2011_Status"
        ] = (
            "Matched historical district"
            if (
                census_rural is not None
                or census_urban is not None
            )
            else "No Census 2011 direct match"
        )

    source_metadata.setdefault(
        "Rural_Urban_2011_Source",
        "Census of India 2011 PCA",
    )

    # ========================================================================
    # DENSITY PROVENANCE
    # ========================================================================

    if canonical_density is not None:

        source_metadata[
            "Density_Source"
        ] = (
            "Derived from canonical population and "
            "district area"
        )

        source_metadata[
            "Density_Method"
        ] = "population / area"

        if development_density_reported is not None:

            source_metadata[
                "Reported_Density_Preserved"
            ] = str(
                development_density_reported
            )

    elif development_density_reported is not None:

        source_metadata[
            "Density_Source"
        ] = (
            "Development dataset reported density; "
            "canonical derivation unavailable"
        )

        source_metadata[
            "Density_Method"
        ] = "reported source value"

    else:

        source_metadata[
            "Density_Source"
        ] = "Unavailable"

        source_metadata[
            "Density_Method"
        ] = "not derivable"

    # ========================================================================
    # DEVELOPMENT PROVENANCE
    # ========================================================================

    development_match_method = _safe_text(
        row.get(
            "Development_Match_Method"
        )
    )

    if development_match_method is not None:

        source_metadata[
            "Development_Match_Method"
        ] = development_match_method

    value_status = _safe_text(
        row.get(
            "Value_Status"
        )
    )

    if value_status is not None:

        source_metadata[
            "Value_Status"
        ] = value_status

    demographic_baseline = _safe_text(
        row.get(
            "Demographic_Baseline"
        )
    )

    if demographic_baseline is not None:

        source_metadata[
            "Demographic_Baseline"
        ] = demographic_baseline

    historical_source = _safe_text(
        row.get(
            "Historical_Source"
        )
    )

    if historical_source is not None:

        source_metadata[
            "Historical_Source"
        ] = historical_source

    # ========================================================================
    # BUILD CITY PROFILE
    # ========================================================================

    return CityProfile(
        city=City(
            city_id=str(
                row[
                    "CivicIntel_District_ID"
                ]
            ).strip(),

            name=str(
                row[
                    "District"
                ]
            ).strip(),

            state=str(
                row[
                    "State"
                ]
            ).strip(),
        ),

        population=(
            int(
                round(
                    population
                )
            )
            if population is not None
            else None
        ),

        literacy_rate=(
            float(
                literacy
            )
            if literacy is not None
            else None
        ),

        development_indicators=indicators,

        source_metadata=source_metadata,
    )


# ============================================================================
# DIRECT TEST
# ============================================================================

if __name__ == "__main__":

    from app.ai.district_profile_repository import (
        DistrictProfileRepository,
    )

    repository = (
        DistrictProfileRepository()
    )

    profile = repository.get_profile(
        repository.district_ids()[0]
    )

    print("=" * 80)
    print(
        "CIVICINTEL ENGINE 3 — CITY PROFILE"
    )
    print("=" * 80)

    print("\nDISTRICT")

    print(
        "ID:",
        profile.city.city_id,
    )

    print(
        "Name:",
        profile.city.name,
    )

    print(
        "State:",
        profile.city.state,
    )

    print("\nPROFILE")

    print(
        "Population:",
        profile.population,
    )

    print(
        "Literacy:",
        profile.literacy_rate,
    )

    print(
        "\nFACTUAL REPRESENTATION"
    )

    print(
        build_city_text_representation(
            profile
        )
    )

    print(
        "\nSTRUCTURED FEATURES"
    )

    for key, value in (
        extract_structured_features(
            profile
        ).items()
    ):

        print(
            f"{key:20} = {value:.4f}"
        )

    print(
        "\nAVAILABILITY"
    )

    for key, value in (
        structured_feature_availability(
            profile
        ).items()
    ):

        print(
            f"{key:20} = {value}"
        )

    vector = (
        structured_feature_vector(
            profile
        )
    )

    mask = (
        structured_feature_mask(
            profile
        )
    )

    print(
        "\nSTRUCTURED VECTOR"
    )

    print(
        "shape =",
        vector.shape,
    )

    print(
        "dtype =",
        vector.dtype,
    )

    print(
        "mask  =",
        mask,
    )

    print(
        "\nSOURCE METADATA"
    )

    for key, value in sorted(
        profile.source_metadata.items()
    ):

        print(
            f"{key:40} = {value}"
        )

    print("=" * 80)
    print(
        "ENGINE 3 TEST COMPLETE"
    )
    print("=" * 80)
