"""
CivicIntel AI Engine — City Profile Engine (Engine 3)

Responsibilities:
- Convert a CityProfile into a rich natural-language narrative text.
- Generate a 1024-dimensional normalized semantic embedding for that narrative.
- Extract a normalized numeric structured feature vector for quantitative comparison.
"""

from typing import Any

import numpy as np

from app.ai.embedding_engine import embed_text
from app.models.city import CityProfile


# ============================================================================
# TEXT REPRESENTATION
# ============================================================================

def build_city_text_representation(profile: CityProfile) -> str:
    """
    Convert a CityProfile into a rich, descriptive natural-language narrative.

    This text is designed for semantic embedding — it captures the full
    character of a city's terrain, climate, culture, and development stage
    in a form the Qwen3 embedding model can encode into meaningful vector space.

    Args:
        profile: A validated CityProfile instance.

    Returns:
        str: Natural language city description for embedding.
    """
    city = profile.city
    lines: list[str] = []

    lines.append(
        f"{city.name} is a district located in {city.state}, {city.country}."
    )

    if profile.population is not None:
        lines.append(f"It has a population of {profile.population:,} people.")

    if profile.literacy_rate is not None:
        lines.append(
            f"The literacy rate is {profile.literacy_rate:.1f}%, "
            + ("indicating significant educational challenges."
               if profile.literacy_rate < 60
               else "reflecting a moderately literate population."
               if profile.literacy_rate < 80
               else "reflecting a well-educated population.")
        )

    if profile.terrain:
        terrain_desc = {
            "hilly": "hilly terrain within the Eastern Ghats mountain range",
            "hilly_western_ghats": "hilly terrain in the Eastern slopes of the Western Ghats",
            "hilly_forested": "densely forested hilly landscape",
            "mixed_hilly_plains": "mixed terrain with rolling hills, plateaus, and plains",
            "plateau_western_ghats": "elevated plateau terrain forming part of the Western Ghats",
            "coastal_western_ghats": "coastal plains meeting the Western Ghats",
        }.get(profile.terrain, profile.terrain.replace("_", " "))
        lines.append(f"The district features {terrain_desc}.")

    if profile.climate:
        climate_desc = {
            "tropical_wet": "a tropical wet climate with heavy monsoon rainfall and cool winters",
            "tropical_humid": "a tropical humid climate with dense forest cover",
            "extreme_tropical": "an extreme tropical climate with very hot summers and cool winters",
            "cool_heavy_rainfall": "a cool highland climate receiving exceptionally heavy annual rainfall",
            "salubrious_heavy_rainfall": "a salubrious, pleasant high-altitude climate with heavy monsoon rainfall",
            "tropical_coastal": "a tropical coastal climate with heavy southwest monsoon influence",
        }.get(profile.climate, profile.climate.replace("_", " "))
        lines.append(f"It experiences {climate_desc}.")

    if profile.primary_occupations:
        occupations = ", ".join(profile.primary_occupations)
        lines.append(
            f"The primary occupations of the population include {occupations}."
        )

    if profile.natural_resources:
        resources = ", ".join(profile.natural_resources)
        lines.append(f"Key natural resources include {resources}.")

    if profile.economy_profile:
        lines.append(profile.economy_profile)

    if profile.cultural_profile:
        lines.append(profile.cultural_profile)

    # Append index context for semantic enrichment
    indices: list[str] = []
    if profile.infrastructure_index is not None:
        level = "underdeveloped" if profile.infrastructure_index < 40 else \
                "developing" if profile.infrastructure_index < 65 else "developed"
        indices.append(f"{level} infrastructure (score {profile.infrastructure_index:.0f}/100)")
    if profile.health_index is not None:
        level = "underdeveloped" if profile.health_index < 40 else \
                "developing" if profile.health_index < 65 else "well-developed"
        indices.append(f"{level} healthcare systems (score {profile.health_index:.0f}/100)")
    if profile.education_index is not None:
        level = "low" if profile.education_index < 40 else \
                "moderate" if profile.education_index < 65 else "high"
        indices.append(f"{level} education infrastructure (score {profile.education_index:.0f}/100)")

    if indices:
        lines.append(
            f"The district has {'; '.join(indices)}."
        )

    return " ".join(lines)


# ============================================================================
# SEMANTIC EMBEDDING
# ============================================================================

def vectorize_city_profile(profile: CityProfile) -> np.ndarray:
    """
    Generate a 1024-dimensional normalized semantic embedding for a city profile.

    This embedding captures the semantic meaning of the city's terrain,
    culture, economy, and development stage.

    Args:
        profile: A validated CityProfile instance.

    Returns:
        np.ndarray: Normalized float32 vector of shape (1024,).
    """
    text_representation = build_city_text_representation(profile)
    return embed_text(text_representation)


# ============================================================================
# STRUCTURED FEATURE EXTRACTION
# ============================================================================

def extract_structured_features(profile: CityProfile) -> dict[str, float]:
    """
    Extract normalized numeric development indicator features from a CityProfile.

    Used alongside semantic similarity for hybrid city matching.
    All values are normalized to [0, 1] range.

    Args:
        profile: A validated CityProfile instance.

    Returns:
        dict[str, float]: Normalized feature dictionary.
    """

    def _safe_normalize(value: float | None, min_val: float, max_val: float) -> float:
        """Safely normalize a value to [0, 1]. Returns 0.5 if value is unknown."""
        if value is None:
            return 0.5  # Neutral imputation for unknown values
        return float(np.clip((value - min_val) / (max_val - min_val + 1e-9), 0.0, 1.0))

    return {
        "literacy_rate":        _safe_normalize(profile.literacy_rate, 0, 100),
        "infrastructure_index": _safe_normalize(profile.infrastructure_index, 0, 100),
        "health_index":         _safe_normalize(profile.health_index, 0, 100),
        "education_index":      _safe_normalize(profile.education_index, 0, 100),
        "population_log":       _safe_normalize(
            float(np.log1p(profile.population)) if profile.population else None,
            min_val=10.0,
            max_val=16.0,
        ),
    }


def structured_feature_vector(profile: CityProfile) -> np.ndarray:
    """
    Convert extracted structured features to a numpy array for distance computation.

    Returns:
        np.ndarray: Float32 vector of normalized structured features.
    """
    features = extract_structured_features(profile)
    return np.array(list(features.values()), dtype=np.float32)


# ============================================================================
# DIRECT MODULE TEST
# ============================================================================

if __name__ == "__main__":
    from app.data.seed_cities import get_city_profile

    profile = get_city_profile("koraput")
    print("=== City Text Representation ===")
    print(build_city_text_representation(profile))
    print()

    print("=== Structured Features ===")
    for k, v in extract_structured_features(profile).items():
        print(f"  {k:25}: {v:.4f}")
    print()

    print("=== Semantic Embedding ===")
    embedding = vectorize_city_profile(profile)
    print(f"  Shape : {embedding.shape}")
    print(f"  Dtype : {embedding.dtype}")
    print(f"  Norm  : {float(np.linalg.norm(embedding)):.8f}")
