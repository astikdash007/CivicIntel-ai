"""
CivicIntel — India-Scale District Profile Repository

Responsibilities
----------------
- Load the current India-wide district registry.
- Build deterministic CivicIntel district IDs.
- Merge the existing 85-district development dataset.
- Merge validated Census 2011 demographic data.
- Recover legitimate historical Census matches from the raw 2011
  district dataset using explicit name/lineage mappings.
- Merge validated Census 2011 Rural/Urban data.
- Apply explicit source precedence.
- Preserve missing data instead of fabricating values.
- Preserve source/provenance metadata.
- Distinguish direct and reconstructed historical matches.
- Provide deterministic district lookup.
- Remain independent from seed-city fixtures.
- Preserve compatibility with Engine 3 and Engine 4.
"""

from __future__ import annotations

import csv
from pathlib import Path

from app.ai.census_matching import (
    historical_district_name,
    normalize_name,
    normalized_state,
)
from app.ai.city_profile_engine import build_profile_from_row
from app.models.city import CityProfile


# ============================================================================
# DATASET PATHS
# ============================================================================

DEFAULT_DATASET_PATH = Path(
    "data/evaluation/civicintel_india_district_registry.csv"
)

DEFAULT_DEVELOPMENT_PATH = Path(
    "app/data/all_india_districts_development.csv"
)

DEFAULT_CENSUS_PATH = Path(
    "data/evaluation/civicintel_india_district_census_layer_v1.csv"
)

DEFAULT_RURAL_URBAN_PATH = Path(
    "data/evaluation/civicintel_india_district_rural_urban_layer_v1.csv"
)

DEFAULT_RAW_CENSUS_TOTAL_PATH = Path(
    "data/external/census2011/census2011_district_total_named.csv"
)


# ============================================================================
# EXPLICIT DEVELOPMENT NAME ALIASES
# ============================================================================
#
# These reconcile CURRENT registry names with the 85-row development dataset.
#
# They are name-equivalence mappings only.
# They do NOT imply historical geographic equivalence.
# ============================================================================

DEVELOPMENT_DISTRICT_ALIASES: dict[tuple[str, str], str] = {
    (
        "andaman and nicobar islands",
        "south andaman",
    ): "south andamans",

    (
        "chhattisgarh",
        "dantewada",
    ): "dantewada",

    (
        "west bengal",
        "maldah",
    ): "maldah",

    (
        "sikkim",
        "gyalshing west sikkim",
    ): "gyalshing west sikkim",

    (
        "telangana",
        "jayashankar bhupalpally",
    ): "jayashankar bhupalpally",

    (
        "delhi",
        "central delhi",
    ): "central delhi",

    (
        "haryana",
        "nuh",
    ): "nuh mewat",

    (
        "lakshadweep",
        "lakshadweep",
    ): "lakshadweep",

    (
        "the dadra and nagar haveli and daman and diu",
        "daman",
    ): "daman",
}


# ============================================================================
# STATE ALIASES
# ============================================================================

STATE_NAME_ALIASES: dict[str, str] = {
    "nct of delhi": "delhi",
    "nct delhi": "delhi",
}


# ============================================================================
# REPOSITORY
# ============================================================================


class DistrictProfileRepository:
    """
    India-wide district data repository.

    Source precedence
    -----------------

    Population:
        validated Census 2011
        >
        reconstructed raw Census 2011
        >
        development baseline

    Literacy:
        validated Census-derived literacy
        >
        reconstructed raw Census-derived literacy
        >
        development baseline

    Rural/Urban:
        validated Census Rural/Urban
        >
        development baseline

    Area:
        development baseline

    Density:
        derived population / area
        >
        reported development density

    Historical identity:
        direct validated Census match
        >
        explicit raw-Census historical alias
        >
        unresolved
    """

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        development_path: str | Path = DEFAULT_DEVELOPMENT_PATH,
        census_path: str | Path = DEFAULT_CENSUS_PATH,
        rural_urban_path: str | Path = DEFAULT_RURAL_URBAN_PATH,
        raw_census_total_path: str | Path = DEFAULT_RAW_CENSUS_TOTAL_PATH,
    ) -> None:

        self.dataset_path = Path(dataset_path)
        self.development_path = Path(development_path)
        self.census_path = Path(census_path)
        self.rural_urban_path = Path(rural_urban_path)
        self.raw_census_total_path = Path(
            raw_census_total_path
        )

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                "District registry not found: "
                f"{self.dataset_path}"
            )

        self._rows: dict[str, dict] = {}

        self._load()

    # ========================================================================
    # NORMALIZATION
    # ========================================================================

    @staticmethod
    def _normalize_name(
        value: str | None,
    ) -> str:
        return normalize_name(value)

    @classmethod
    def _normalized_state(
        cls,
        value: str | None,
    ) -> str:

        normalized = normalized_state(
            value
        )

        return STATE_NAME_ALIASES.get(
            normalized,
            normalized,
        )

    # ========================================================================
    # CSV HELPERS
    # ========================================================================

    @staticmethod
    def _clean_value(
        value: object,
    ) -> str | None:

        if value is None:
            return None

        text = str(value).strip()

        if not text:
            return None

        # Avoid treating common CSV null spellings as real values.
        if text.lower() in {
            "nan",
            "none",
            "null",
        }:
            return None

        return text

    @staticmethod
    def _float(
        value: object,
    ) -> float | None:

        cleaned = DistrictProfileRepository._clean_value(
            value
        )

        if cleaned is None:
            return None

        try:
            return float(cleaned)
        except (TypeError, ValueError):
            return None

    # ========================================================================
    # DEVELOPMENT DATA
    # ========================================================================

    def _load_development_data(
        self,
    ) -> dict[tuple[str, str], dict]:

        result: dict[
            tuple[str, str],
            dict,
        ] = {}

        if not self.development_path.exists():
            return result

        with self.development_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    "Development dataset has no header."
                )

            required = {
                "State",
                "District",
                "Baseline",
                "Population",
                "Rural_Pct",
                "Urban_Pct",
                "Literacy_Pct",
                "Area_sq_km",
                "Density_per_sq_km",
                "Development_Source",
                "Value_Status",
            }

            missing = (
                required
                - set(reader.fieldnames)
            )

            if missing:
                raise ValueError(
                    "Development dataset is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                state = self._normalized_state(
                    row.get("State")
                )

                district = self._normalize_name(
                    row.get("District")
                )

                if not state or not district:
                    continue

                key = (
                    state,
                    district,
                )

                if key in result:
                    raise ValueError(
                        "Duplicate development identity: "
                        f"{key}"
                    )

                result[key] = dict(row)

        return result

    # ========================================================================
    # VALIDATED CENSUS LAYER
    # ========================================================================

    def _load_census_data(
        self,
    ) -> dict[str, dict]:

        result: dict[
            str,
            dict,
        ] = {}

        if not self.census_path.exists():
            return result

        with self.census_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    "Census layer has no header."
                )

            required = {
                "CivicIntel_District_ID",
                "Population_2011",
                "Male_Population_2011",
                "Female_Population_2011",
                "Age_0_6_Population_2011",
                "SC_Population_2011",
                "ST_Population_2011",
                "Literate_Population_2011",
                "Illiterate_Population_2011",
                "Census_2011_Match_Status",
                "Census_2011_Source",
            }

            missing = (
                required
                - set(reader.fieldnames)
            )

            if missing:
                raise ValueError(
                    "Census layer is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                district_id = self._clean_value(
                    row.get(
                        "CivicIntel_District_ID"
                    )
                )

                if not district_id:
                    raise ValueError(
                        "Census row contains empty "
                        "CivicIntel_District_ID."
                    )

                if district_id in result:
                    raise ValueError(
                        "Duplicate Census district ID: "
                        f"{district_id}"
                    )

                result[district_id] = dict(row)

        return result

    # ========================================================================
    # VALIDATED RURAL / URBAN LAYER
    # ========================================================================

    def _load_rural_urban_data(
        self,
    ) -> dict[str, dict]:

        result: dict[
            str,
            dict,
        ] = {}

        if not self.rural_urban_path.exists():
            return result

        with self.rural_urban_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    "Rural/Urban layer has no header."
                )

            required = {
                "CivicIntel_District_ID",
                "Rural_Population_2011",
                "Urban_Population_2011",
                "Rural_Pct_2011",
                "Urban_Pct_2011",
                "Rural_Urban_2011_Status",
                "Rural_Urban_2011_Source",
            }

            missing = (
                required
                - set(reader.fieldnames)
            )

            if missing:
                raise ValueError(
                    "Rural/Urban layer is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                district_id = self._clean_value(
                    row.get(
                        "CivicIntel_District_ID"
                    )
                )

                if not district_id:
                    raise ValueError(
                        "Rural/Urban row contains empty "
                        "CivicIntel_District_ID."
                    )

                if district_id in result:
                    raise ValueError(
                        "Duplicate Rural/Urban district ID: "
                        f"{district_id}"
                    )

                result[district_id] = dict(row)

        return result

    # ========================================================================
    # RAW 2011 CENSUS TOTAL DATA
    # ========================================================================
    #
    # This is the historical recovery source.
    #
    # Current district codes are NOT used for identity matching.
    # Matching is:
    #
    #   current state + current district name
    #       -> explicit historical alias where necessary
    #       -> historical Census district name
    #
    # ========================================================================

    def _load_raw_census_total(
        self,
    ) -> dict[tuple[str, str], dict]:

        result: dict[
            tuple[str, str],
            dict,
        ] = {}

        if not self.raw_census_total_path.exists():
            return result

        with self.raw_census_total_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    "Raw Census 2011 total file has no header."
                )

            required = {
                "State_Name_2011",
                "Name",
                "Population_2011",
                "Male_Population_2011",
                "Female_Population_2011",
                "Age_0_6_Population_2011",
                "SC_Population_2011",
                "ST_Population_2011",
                "Literate_Population_2011",
                "Illiterate_Population_2011",
                "State_Code",
                "District",
            }

            missing = (
                required
                - set(reader.fieldnames)
            )

            if missing:
                raise ValueError(
                    "Raw Census 2011 total file is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                state = self._normalized_state(
                    row.get(
                        "State_Name_2011"
                    )
                )

                district = self._normalize_name(
                    row.get(
                        "Name"
                    )
                )

                if not state or not district:
                    continue

                key = (
                    state,
                    district,
                )

                if key in result:
                    raise ValueError(
                        "Duplicate raw Census historical identity: "
                        f"{key}"
                    )

                result[key] = dict(row)

        return result

    # ========================================================================
    # RAW CENSUS MATCH RESOLUTION
    # ========================================================================

    def _resolve_raw_census_row(
        self,
        state: str,
        current_district: str,
        raw_census: dict[tuple[str, str], dict],
    ) -> tuple[dict | None, str, str]:

        state_key = self._normalized_state(
            state
        )

        current_key = self._normalize_name(
            current_district
        )

        # ------------------------------------------------------------
        # 1. Direct normalized-name match
        # ------------------------------------------------------------

        direct_key = (
            state_key,
            current_key,
        )

        direct_row = raw_census.get(
            direct_key
        )

        if direct_row is not None:

            return (
                direct_row,
                current_key,
                "DIRECT_HISTORICAL_MATCH",
            )

        # ------------------------------------------------------------
        # 2. Explicit historical alias
        # ------------------------------------------------------------

        historical_key = historical_district_name(
            state_key,
            current_key,
        )

        if historical_key:

            historical_row = raw_census.get(
                (
                    state_key,
                    historical_key,
                )
            )

            if historical_row is not None:

                return (
                    historical_row,
                    historical_key,
                    "RECONSTRUCTED_HISTORICAL",
                )

        # ------------------------------------------------------------
        # 3. No safe historical match
        # ------------------------------------------------------------

        return (
            None,
            "",
            "NO_HISTORICAL_MATCH",
        )

    # ========================================================================
    # DEVELOPMENT RESOLUTION
    # ========================================================================

    def _resolve_development_row(
        self,
        state: str,
        district: str,
        development_data: dict[tuple[str, str], dict],
    ) -> tuple[dict | None, str]:

        state_key = self._normalized_state(
            state
        )

        district_key = self._normalize_name(
            district
        )

        # Direct match
        direct = development_data.get(
            (
                state_key,
                district_key,
            )
        )

        if direct is not None:
            return direct, "DIRECT_DEVELOPMENT_MATCH"

        # Explicit development alias
        alias = DEVELOPMENT_DISTRICT_ALIASES.get(
            (
                state_key,
                district_key,
            )
        )

        if alias is not None:

            aliased = development_data.get(
                (
                    state_key,
                    self._normalize_name(alias),
                )
            )

            if aliased is not None:
                return (
                    aliased,
                    "DEVELOPMENT_NAME_ALIAS",
                )

        # General normalized matching through the historical alias.
        historical_key = historical_district_name(
            state_key,
            district_key,
        )

        if historical_key:

            historical_development = (
                development_data.get(
                    (
                        state_key,
                        historical_key,
                    )
                )
            )

            if historical_development is not None:

                return (
                    historical_development,
                    "HISTORICAL_NAME_ALIAS",
                )

        return None, "NO_DEVELOPMENT_MATCH"

    # ========================================================================
    # MAIN LOAD
    # ========================================================================

    def _load(self) -> None:

        development_data = (
            self._load_development_data()
        )

        census_data = (
            self._load_census_data()
        )

        rural_urban_data = (
            self._load_rural_urban_data()
        )

        raw_census_data = (
            self._load_raw_census_total()
        )

        with self.dataset_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    "District registry has no header."
                )

            required = {
                "state_code",
                "state_name",
                "district_code",
                "district_name",
            }

            missing = (
                required
                - set(reader.fieldnames)
            )

            if missing:
                raise ValueError(
                    "District registry is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                # =============================================================
                # CURRENT IDENTITY
                # =============================================================

                state_code = self._clean_value(
                    row.get("state_code")
                )

                district_code = self._clean_value(
                    row.get("district_code")
                )

                state_name = self._clean_value(
                    row.get("state_name")
                )

                district_name = self._clean_value(
                    row.get("district_name")
                )

                if not state_code:
                    raise ValueError(
                        "Empty state_code in district registry."
                    )

                if not district_code:
                    raise ValueError(
                        "Empty district_code in district registry."
                    )

                if not state_name:
                    raise ValueError(
                        "Empty state_name in district registry."
                    )

                if not district_name:
                    raise ValueError(
                        "Empty district_name in district registry."
                    )

                try:

                    district_id = (
                        f"{int(state_code):02d}-"
                        f"{int(district_code):04d}"
                    )

                except ValueError as exc:

                    raise ValueError(
                        "Invalid district code pair: "
                        f"{state_code}-{district_code}"
                    ) from exc

                if district_id in self._rows:
                    raise ValueError(
                        "Duplicate CivicIntel district ID: "
                        f"{district_id}"
                    )

                normalized_row = dict(row)

                normalized_row[
                    "CivicIntel_District_ID"
                ] = district_id

                normalized_row[
                    "State"
                ] = state_name

                normalized_row[
                    "District"
                ] = district_name

                # =============================================================
                # DEVELOPMENT DATA
                # =============================================================

                development_row, development_match_method = (
                    self._resolve_development_row(
                        state_name,
                        district_name,
                        development_data,
                    )
                )

                if development_row is not None:

                    development_population = (
                        self._clean_value(
                            development_row.get(
                                "Population"
                            )
                        )
                    )

                    development_literacy = (
                        self._clean_value(
                            development_row.get(
                                "Literacy_Pct"
                            )
                        )
                    )

                    development_rural = (
                        self._clean_value(
                            development_row.get(
                                "Rural_Pct"
                            )
                        )
                    )

                    development_urban = (
                        self._clean_value(
                            development_row.get(
                                "Urban_Pct"
                            )
                        )
                    )

                    development_area = (
                        self._clean_value(
                            development_row.get(
                                "Area_sq_km"
                            )
                        )
                    )

                    development_density = (
                        self._clean_value(
                            development_row.get(
                                "Density_per_sq_km"
                            )
                        )
                    )

                    normalized_row[
                        "Development_Population_2011"
                    ] = development_population

                    normalized_row[
                        "Development_Literacy_Pct_2011"
                    ] = development_literacy

                    normalized_row[
                        "Development_Rural_Pct_2011"
                    ] = development_rural

                    normalized_row[
                        "Development_Urban_Pct_2011"
                    ] = development_urban

                    normalized_row[
                        "Development_Area_Sq_Km_2011"
                    ] = development_area

                    normalized_row[
                        "Development_Density_Per_Sq_Km_2011"
                    ] = development_density

                    normalized_row[
                        "Population_2011"
                    ] = development_population

                    normalized_row[
                        "Literacy_Pct_2011"
                    ] = development_literacy

                    normalized_row[
                        "Rural_Pct_2011"
                    ] = development_rural

                    normalized_row[
                        "Urban_Pct_2011"
                    ] = development_urban

                    normalized_row[
                        "Area_Sq_Km_2011"
                    ] = development_area

                    normalized_row[
                        "Density_Per_Sq_Km_2011"
                    ] = development_density

                    normalized_row[
                        "Demographic_Baseline"
                    ] = (
                        self._clean_value(
                            development_row.get(
                                "Baseline"
                            )
                        )
                        or "2011 Census baseline"
                    )

                    normalized_row[
                        "Historical_Source"
                    ] = self._clean_value(
                        development_row.get(
                            "Development_Source"
                        )
                    )

                    normalized_row[
                        "Value_Status"
                    ] = (
                        self._clean_value(
                            development_row.get(
                                "Value_Status"
                            )
                        )
                        or "Official Baseline"
                    )

                    normalized_row[
                        "Development_Match_Method"
                    ] = development_match_method

                else:

                    for key in (
                        "Development_Population_2011",
                        "Development_Literacy_Pct_2011",
                        "Development_Rural_Pct_2011",
                        "Development_Urban_Pct_2011",
                        "Development_Area_Sq_Km_2011",
                        "Development_Density_Per_Sq_Km_2011",
                        "Population_2011",
                        "Literacy_Pct_2011",
                        "Rural_Pct_2011",
                        "Urban_Pct_2011",
                        "Area_Sq_Km_2011",
                        "Density_Per_Sq_Km_2011",
                        "Demographic_Baseline",
                        "Historical_Source",
                    ):
                        normalized_row[key] = None

                    normalized_row[
                        "Value_Status"
                    ] = "Identity Only"

                    normalized_row[
                        "Development_Match_Method"
                    ] = "NO_DEVELOPMENT_MATCH"

                # =============================================================
                # VALIDATED CENSUS LAYER
                # =============================================================

                census_row = census_data.get(
                    district_id
                )

                census_direct_match = False

                if census_row is not None:

                    census_status = self._clean_value(
                        census_row.get(
                            "Census_2011_Match_Status"
                        )
                    )

                    census_population = (
                        self._clean_value(
                            census_row.get(
                                "Population_2011"
                            )
                        )
                    )

                    normalized_row[
                        "Census_Population_2011"
                    ] = census_population

                    normalized_row[
                        "Census_Male_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "Male_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Female_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "Female_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Age_0_6_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "Age_0_6_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_SC_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "SC_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_ST_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "ST_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Literate_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "Literate_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Illiterate_Population_2011"
                    ] = self._clean_value(
                        census_row.get(
                            "Illiterate_Population_2011"
                        )
                    )

                    if (
                        census_status
                        == "Matched historical district"
                        and census_population is not None
                    ):
                        census_direct_match = True

                        normalized_row[
                            "Census_2011_Match_Status"
                        ] = "DIRECT_HISTORICAL_MATCH"

                        normalized_row[
                            "Census_Historical_Match_Method"
                        ] = "VALIDATED_CENSUS_LAYER"

                    else:

                        normalized_row[
                            "Census_2011_Match_Status"
                        ] = (
                            census_status
                            or "NO_HISTORICAL_MATCH"
                        )

                        normalized_row[
                            "Census_Historical_Match_Method"
                        ] = (
                            "VALIDATED_LAYER_UNMATCHED"
                        )

                    normalized_row[
                        "Census_2011_Source"
                    ] = (
                        self._clean_value(
                            census_row.get(
                                "Census_2011_Source"
                            )
                        )
                        or "Census of India 2011 PCA"
                    )

                    normalized_row[
                        "Census_2011_Reference_Year"
                    ] = "2011"

                else:

                    normalized_row[
                        "Census_Population_2011"
                    ] = None

                    for key in (
                        "Census_Male_Population_2011",
                        "Census_Female_Population_2011",
                        "Census_Age_0_6_Population_2011",
                        "Census_SC_Population_2011",
                        "Census_ST_Population_2011",
                        "Census_Literate_Population_2011",
                        "Census_Illiterate_Population_2011",
                    ):
                        normalized_row[key] = None

                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = "NO_HISTORICAL_MATCH"

                    normalized_row[
                        "Census_Historical_Match_Method"
                    ] = "VALIDATED_LAYER_UNAVAILABLE"

                    normalized_row[
                        "Census_2011_Source"
                    ] = "Census of India 2011 PCA"

                    normalized_row[
                        "Census_2011_Reference_Year"
                    ] = "2011"

                # =============================================================
                # RAW CENSUS HISTORICAL RECOVERY
                # =============================================================

                raw_row, historical_name, raw_status = (
                    self._resolve_raw_census_row(
                        state_name,
                        district_name,
                        raw_census_data,
                    )
                )

                # Only use raw recovery when validated current-ID data
                # did not already provide a direct match.
                if (
                    raw_row is not None
                    and not census_direct_match
                ):

                    raw_population = (
                        self._clean_value(
                            raw_row.get(
                                "Population_2011"
                            )
                        )
                    )

                    normalized_row[
                        "Census_Population_2011"
                    ] = raw_population

                    normalized_row[
                        "Census_Male_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "Male_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Female_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "Female_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Age_0_6_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "Age_0_6_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_SC_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "SC_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_ST_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "ST_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Literate_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "Literate_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Illiterate_Population_2011"
                    ] = self._clean_value(
                        raw_row.get(
                            "Illiterate_Population_2011"
                        )
                    )

                    normalized_row[
                        "Population_2011"
                    ] = (
                        raw_population
                        or normalized_row.get(
                            "Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = raw_status

                    normalized_row[
                        "Census_Historical_Match_Method"
                    ] = (
                        "RAW_CENSUS_NORMALIZED_NAME"
                        if raw_status
                        == "DIRECT_HISTORICAL_MATCH"
                        else "RAW_CENSUS_EXPLICIT_ALIAS"
                    )

                    normalized_row[
                        "Census_Historical_District_Name"
                    ] = historical_name

                    normalized_row[
                        "Census_Historical_State_Name"
                    ] = self._normalized_state(
                        raw_row.get(
                            "State_Name_2011"
                        )
                    )

                    normalized_row[
                        "Census_Historical_District_Code"
                    ] = self._clean_value(
                        raw_row.get(
                            "District"
                        )
                    )

                    normalized_row[
                        "Census_2011_Source"
                    ] = (
                        "Census of India 2011 PCA "
                        "(raw district-total recovery)"
                    )

                    normalized_row[
                        "Census_2011_Reference_Year"
                    ] = "2011"

                elif (
                    raw_row is None
                    and not census_direct_match
                ):

                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = "NO_HISTORICAL_MATCH"

                    normalized_row[
                        "Census_Historical_Match_Method"
                    ] = "UNRESOLVED"

                else:

                    # Direct validated match already exists.
                    normalized_row.setdefault(
                        "Census_Historical_District_Name",
                        district_name,
                    )

                # =============================================================
                # RURAL / URBAN
                # =============================================================

                rural_urban_row = (
                    rural_urban_data.get(
                        district_id
                    )
                )

                if rural_urban_row is not None:

                    normalized_row[
                        "Census_Rural_Population_2011"
                    ] = self._clean_value(
                        rural_urban_row.get(
                            "Rural_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Urban_Population_2011"
                    ] = self._clean_value(
                        rural_urban_row.get(
                            "Urban_Population_2011"
                        )
                    )

                    normalized_row[
                        "Census_Rural_Pct_2011"
                    ] = self._clean_value(
                        rural_urban_row.get(
                            "Rural_Pct_2011"
                        )
                    )

                    normalized_row[
                        "Census_Urban_Pct_2011"
                    ] = self._clean_value(
                        rural_urban_row.get(
                            "Urban_Pct_2011"
                        )
                    )

                    rural_status = self._clean_value(
                        rural_urban_row.get(
                            "Rural_Urban_2011_Status"
                        )
                    )

                    normalized_row[
                        "Rural_Urban_2011_Status"
                    ] = (
                        "DIRECT_HISTORICAL_MATCH"
                        if rural_status
                        == "Matched historical district"
                        else (
                            rural_status
                            or "NO_HISTORICAL_MATCH"
                        )
                    )

                    normalized_row[
                        "Rural_Urban_2011_Source"
                    ] = (
                        self._clean_value(
                            rural_urban_row.get(
                                "Rural_Urban_2011_Source"
                            )
                        )
                        or "Census of India 2011 PCA"
                    )

                else:

                    normalized_row[
                        "Census_Rural_Population_2011"
                    ] = None

                    normalized_row[
                        "Census_Urban_Population_2011"
                    ] = None

                    normalized_row[
                        "Census_Rural_Pct_2011"
                    ] = None

                    normalized_row[
                        "Census_Urban_Pct_2011"
                    ] = None

                    normalized_row[
                        "Rural_Urban_2011_Status"
                    ] = "NO_HISTORICAL_MATCH"

                    normalized_row[
                        "Rural_Urban_2011_Source"
                    ] = (
                        "Census of India 2011 PCA"
                    )

                # Development fallback for rural/urban when validated
                # Census Rural/Urban is unavailable.
                if (
                    normalized_row.get(
                        "Census_Rural_Pct_2011"
                    )
                    is None
                    and normalized_row.get(
                        "Development_Rural_Pct_2011"
                    )
                    is not None
                ):
                    normalized_row[
                        "Rural_Pct_2011"
                    ] = normalized_row[
                        "Development_Rural_Pct_2011"
                    ]

                if (
                    normalized_row.get(
                        "Census_Urban_Pct_2011"
                    )
                    is None
                    and normalized_row.get(
                        "Development_Urban_Pct_2011"
                    )
                    is not None
                ):
                    normalized_row[
                        "Urban_Pct_2011"
                    ] = normalized_row[
                        "Development_Urban_Pct_2011"
                    ]

                # =============================================================
                # FINAL STORE
                # =============================================================

                self._rows[
                    district_id
                ] = normalized_row

        if not self._rows:
            raise ValueError(
                "District registry is empty."
            )

    # ========================================================================
    # PUBLIC API
    # ========================================================================

    @property
    def count(
        self,
    ) -> int:
        return len(
            self._rows
        )

    def district_ids(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            sorted(
                self._rows
            )
        )

    def get_row(
        self,
        district_id: str,
    ) -> dict:

        key = str(
            district_id
        ).strip()

        row = self._rows.get(
            key
        )

        if row is None:
            raise KeyError(
                f"District '{district_id}' not found. "
                f"Available districts: {self.count}"
            )

        return dict(
            row
        )

    def get_profile(
        self,
        district_id: str,
    ) -> CityProfile:

        return build_profile_from_row(
            self.get_row(
                district_id
            )
        )

    def all_profiles(
        self,
    ) -> list[CityProfile]:

        return [
            build_profile_from_row(
                self._rows[district_id]
            )
            for district_id in self.district_ids()
        ]

    # ========================================================================
    # COVERAGE / DIAGNOSTICS
    # ========================================================================

    def development_match_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Historical_Source"
            )
            is not None
            for row in self._rows.values()
        )

    def census_match_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Census_2011_Match_Status"
            )
            == "DIRECT_HISTORICAL_MATCH"
            for row in self._rows.values()
        )

    def census_reconstructed_match_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Census_2011_Match_Status"
            )
            == "RECONSTRUCTED_HISTORICAL"
            for row in self._rows.values()
        )

    def census_unmatched_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Census_2011_Match_Status"
            )
            == "NO_HISTORICAL_MATCH"
            for row in self._rows.values()
        )

    def rural_urban_match_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Rural_Urban_2011_Status"
            )
            == "DIRECT_HISTORICAL_MATCH"
            for row in self._rows.values()
        )

    def population_available_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Population_2011"
            ) is not None
            for row in self._rows.values()
        )

    def literacy_available_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Literacy_Pct_2011"
            ) is not None
            for row in self._rows.values()
        )

    def rural_available_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Rural_Pct_2011"
            ) is not None
            for row in self._rows.values()
        )

    def urban_available_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Urban_Pct_2011"
            ) is not None
            for row in self._rows.values()
        )

    def census_population_match_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Census_Population_2011"
            ) is not None
            for row in self._rows.values()
        )

    def census_literate_match_count(
        self,
    ) -> int:

        return sum(
            row.get(
                "Census_Literate_Population_2011"
            ) is not None
            for row in self._rows.values()
        )

    def coverage_summary(
        self,
    ) -> dict[str, int]:

        return {
            "districts":
                self.count,

            "development_matched":
                self.development_match_count(),

            "census_2011_direct":
                self.census_match_count(),

            "census_2011_reconstructed":
                self.census_reconstructed_match_count(),

            "census_2011_unmatched":
                self.census_unmatched_count(),

            "rural_urban_2011_direct":
                self.rural_urban_match_count(),

            "population_available":
                self.population_available_count(),

            "literacy_available":
                self.literacy_available_count(),

            "rural_pct_available":
                self.rural_available_count(),

            "urban_pct_available":
                self.urban_available_count(),

            "census_population_available":
                self.census_population_match_count(),

            "census_literate_available":
                self.census_literate_match_count(),
        }


# ============================================================================
# DIRECT TEST
# ============================================================================

if __name__ == "__main__":

    repository = (
        DistrictProfileRepository()
    )

    print("=" * 80)
    print(
        "CIVICINTEL — DISTRICT PROFILE REPOSITORY"
    )
    print("=" * 80)

    print("\nCOVERAGE")

    for key, value in (
        repository.coverage_summary().items()
    ):
        print(
            f"{key:35}: {value}"
        )

    # ------------------------------------------------------------
    # Explicit checks for known important districts.
    # ------------------------------------------------------------

    print("\nKNOWN DISTRICT CHECKS")

    for district_id in (
        "21-0363",   # Koraput
        "21-0353",   # Gajapati
        "06-0604",   # Nuh
        "01-0003",   # Baramulla
    ):

        row = repository.get_row(
            district_id
        )

        print(
            "\n"
            f"{district_id} | "
            f"{row['State']} | "
            f"{row['District']}"
        )

        print(
            "  Population 2011:",
            row.get(
                "Population_2011"
            ),
        )

        print(
            "  Census status:",
            row.get(
                "Census_2011_Match_Status"
            ),
        )

        print(
            "  Historical district:",
            row.get(
                "Census_Historical_District_Name"
            ),
        )

        print(
            "  Historical method:",
            row.get(
                "Census_Historical_Match_Method"
            ),
        )

        print(
            "  Development match:",
            row.get(
                "Development_Match_Method"
            ),
        )

        print(
            "  Rural %:",
            row.get(
                "Rural_Pct_2011"
            ),
        )

        print(
            "  Urban %:",
            row.get(
                "Urban_Pct_2011"
            ),
        )

        print(
            "  Area:",
            row.get(
                "Area_Sq_Km_2011"
            ),
        )

        print(
            "  Density:",
            row.get(
                "Density_Per_Sq_Km_2011"
            ),
        )

    print("\n" + "=" * 80)
    print(
        "REPOSITORY TEST COMPLETE"
    )
    print("=" * 80)