"""
CivicIntel — India-Scale District Profile Repository (Engine 3)

Responsibilities
----------------
- Load the current India-wide district registry.
- Build deterministic CivicIntel district IDs.
- Merge the existing development dataset.
- Merge validated Census 2011 demographic data.
- Merge validated Census 2011 Rural/Urban data.
- Apply explicit source precedence.
- Preserve missing data instead of fabricating values.
- Preserve source/provenance metadata.
- Provide deterministic district lookup.
- Remain independent from seed-city fixtures.
- Preserve compatibility with Engine 3 and Engine 4.
"""

from __future__ import annotations

import csv
from pathlib import Path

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


# ============================================================================
# EXPLICIT ALIASES
# ============================================================================
#
# Used only for the older development dataset.
# Validated Census layers are joined by CivicIntel_District_ID.
# ============================================================================

DISTRICT_NAME_ALIASES: dict[tuple[str, str], str] = {
    (
        "andaman and nicobar islands",
        "south andaman",
    ): "south andamans",

    (
        "chhattisgarh",
        "dantewada",
    ): "dakshin bastar dantewada",

    (
        "west bengal",
        "maldah",
    ): "malda",

    (
        "meghalaya",
        "ri bhoi",
    ): "ri bhoi",

    (
        "sikkim",
        "gyalshing west sikkim",
    ): "gyalshing",

    (
        "telangana",
        "jayashankar bhupalpally",
    ): "jayashankar bhupalapally",

    (
        "delhi",
        "central delhi",
    ): "central",

    (
        "lakshadweep",
        "lakshadweep",
    ): "lakshadweep district",
}


STATE_NAME_ALIASES: dict[str, str] = {
    "nct of delhi": "delhi",
}


# ============================================================================
# REPOSITORY
# ============================================================================

class DistrictProfileRepository:
    """
    India-wide district data repository.

    Data layers
    -----------

    1. Current district registry
       -> current administrative identity

    2. Existing development dataset
       -> fallback historical baseline

    3. Validated Census 2011 demographic layer
       -> canonical demographic source where matched

    4. Validated Census 2011 Rural/Urban layer
       -> canonical rural/urban source where matched

    No fuzzy geographic matching is performed.
    """

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        development_path: str | Path = DEFAULT_DEVELOPMENT_PATH,
        census_path: str | Path = DEFAULT_CENSUS_PATH,
        rural_urban_path: str | Path = DEFAULT_RURAL_URBAN_PATH,
    ) -> None:

        self.dataset_path = Path(dataset_path)
        self.development_path = Path(development_path)
        self.census_path = Path(census_path)
        self.rural_urban_path = Path(rural_urban_path)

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
        """Conservative name normalization."""

        if value is None:
            return ""

        text = str(value).strip().lower()

        if not text:
            return ""

        text = text.replace("&", " and ")
        text = text.replace("-", " ")
        text = text.replace("_", " ")
        text = text.replace("/", " ")

        for character in (
            "(",
            ")",
            ",",
            ".",
            "'",
            "’",
        ):
            text = text.replace(
                character,
                " ",
            )

        return " ".join(text.split())

    @classmethod
    def _normalized_state(
        cls,
        value: str | None,
    ) -> str:

        normalized = cls._normalize_name(
            value
        )

        return STATE_NAME_ALIASES.get(
            normalized,
            normalized,
        )

    @classmethod
    def _normalized_district(
        cls,
        state: str | None,
        district: str | None,
    ) -> str:

        normalized_state = (
            cls._normalized_state(state)
        )

        normalized_district = (
            cls._normalize_name(district)
        )

        alias = DISTRICT_NAME_ALIASES.get(
            (
                normalized_state,
                normalized_district,
            )
        )

        if alias is not None:
            return alias

        return normalized_district

    # ========================================================================
    # CSV HELPERS
    # ========================================================================

    @staticmethod
    def _clean_value(
        value: object,
    ) -> str | None:
        """Convert None/blank values to None."""

        if value is None:
            return None

        text = str(value).strip()

        return text if text else None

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
    # CENSUS DEMOGRAPHIC DATA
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
                    "Census enrichment file has no header."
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
                    "Census enrichment file is missing "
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

                result[
                    district_id
                ] = dict(row)

        return result

    # ========================================================================
    # CENSUS RURAL / URBAN DATA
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
                    "Census Rural/Urban file has no header."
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
                    "Census Rural/Urban file is missing "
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

                result[
                    district_id
                ] = dict(row)

        return result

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

                # ============================================================
                # CURRENT IDENTITY
                # ============================================================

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

                # ============================================================
                # DEVELOPMENT FALLBACK LAYER
                # ============================================================

                normalized_state = (
                    self._normalized_state(
                        state_name
                    )
                )

                normalized_district = (
                    self._normalize_name(
                        district_name
                    )
                )

                direct_key = (
                    normalized_state,
                    normalized_district,
                )

                alias_target = (
                    DISTRICT_NAME_ALIASES.get(
                        direct_key
                    )
                )

                alias_key = (
                    (
                        normalized_state,
                        alias_target,
                    )
                    if alias_target is not None
                    else direct_key
                )

                development_row = (
                    development_data.get(
                        direct_key
                    )
                    or development_data.get(
                        alias_key
                    )
                )

                if development_row is not None:

                    # Keep development values explicitly separate.
                    normalized_row[
                        "Development_Population_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Population"
                        )
                    )

                    normalized_row[
                        "Development_Literacy_Pct_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Literacy_Pct"
                        )
                    )

                    normalized_row[
                        "Development_Rural_Pct_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Rural_Pct"
                        )
                    )

                    normalized_row[
                        "Development_Urban_Pct_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Urban_Pct"
                        )
                    )

                    normalized_row[
                        "Development_Area_Sq_Km_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Area_sq_km"
                        )
                    )

                    normalized_row[
                        "Development_Density_Per_Sq_Km_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Density_per_sq_km"
                        )
                    )

                    # Backward-compatible canonical fallback fields.
                    normalized_row[
                        "Population_2011"
                    ] = normalized_row[
                        "Development_Population_2011"
                    ]

                    normalized_row[
                        "Literacy_Pct_2011"
                    ] = normalized_row[
                        "Development_Literacy_Pct_2011"
                    ]

                    normalized_row[
                        "Rural_Pct_2011"
                    ] = normalized_row[
                        "Development_Rural_Pct_2011"
                    ]

                    normalized_row[
                        "Urban_Pct_2011"
                    ] = normalized_row[
                        "Development_Urban_Pct_2011"
                    ]

                    normalized_row[
                        "Area_Sq_Km_2011"
                    ] = normalized_row[
                        "Development_Area_Sq_Km_2011"
                    ]

                    normalized_row[
                        "Density_Per_Sq_Km_2011"
                    ] = normalized_row[
                        "Development_Density_Per_Sq_Km_2011"
                    ]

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

                # ============================================================
                # CENSUS DEMOGRAPHIC LAYER
                # ============================================================

                census_row = census_data.get(
                    district_id
                )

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

                    # Keep Census values explicitly separated from
                    # development fallback values.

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

                    # Canonical demographic values use Census when matched.
                    if census_population is not None:

                        normalized_row[
                            "Population_2011"
                        ] = census_population

                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = (
                        census_status
                        or "Matched historical district"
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
                    ] = "No Census 2011 direct match"

                    normalized_row[
                        "Census_2011_Source"
                    ] = "Census of India 2011 PCA"

                    normalized_row[
                        "Census_2011_Reference_Year"
                    ] = "2011"

                # ============================================================
                # CENSUS RURAL / URBAN LAYER
                # ============================================================

                rural_urban_row = (
                    rural_urban_data.get(
                        district_id
                    )
                )

                if rural_urban_row is not None:

                    # Census Rural/Urban is canonical where matched.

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

                    # Canonical profile values.
                    if normalized_row[
                        "Census_Rural_Pct_2011"
                    ] is not None:

                        normalized_row[
                            "Rural_Pct_2011"
                        ] = normalized_row[
                            "Census_Rural_Pct_2011"
                        ]

                    if normalized_row[
                        "Census_Urban_Pct_2011"
                    ] is not None:

                        normalized_row[
                            "Urban_Pct_2011"
                        ] = normalized_row[
                            "Census_Urban_Pct_2011"
                        ]

                    normalized_row[
                        "Rural_Urban_2011_Status"
                    ] = (
                        self._clean_value(
                            rural_urban_row.get(
                                "Rural_Urban_2011_Status"
                            )
                        )
                        or "Matched historical district"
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

                    for key in (
                        "Census_Rural_Population_2011",
                        "Census_Urban_Population_2011",
                        "Census_Rural_Pct_2011",
                        "Census_Urban_Pct_2011",
                    ):
                        normalized_row[key] = None

                    normalized_row[
                        "Rural_Urban_2011_Status"
                    ] = "No Census 2011 direct match"

                    normalized_row[
                        "Rural_Urban_2011_Source"
                    ] = "Census of India 2011 PCA"

                # ============================================================
                # FINAL STORE
                # ============================================================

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
        """Return current district count."""

        return len(
            self._rows
        )

    def district_ids(
        self,
    ) -> tuple[str, ...]:
        """Return sorted CivicIntel district IDs."""

        return tuple(
            sorted(
                self._rows
            )
        )

    def get_row(
        self,
        district_id: str,
    ) -> dict:
        """Return a normalized repository row."""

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

        return dict(row)

    def get_profile(
        self,
        district_id: str,
    ) -> CityProfile:
        """Build a validated CityProfile."""

        return build_profile_from_row(
            self.get_row(
                district_id
            )
        )

    def all_profiles(
        self,
    ) -> list[CityProfile]:
        """Build CityProfiles for all current districts."""

        return [
            build_profile_from_row(
                self._rows[district_id]
            )
            for district_id in self.district_ids()
        ]

    # ========================================================================
    # COVERAGE
    # ========================================================================

    def development_match_count(
        self,
    ) -> int:
        """Return districts with development data."""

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
        """Return validated Census demographic matches."""

        return sum(
            row.get(
                "Census_2011_Match_Status"
            )
            == "Matched historical district"
            for row in self._rows.values()
        )

    def rural_urban_match_count(
        self,
    ) -> int:
        """Return validated Census Rural/Urban matches."""

        return sum(
            row.get(
                "Rural_Urban_2011_Status"
            )
            == "Matched historical district"
            for row in self._rows.values()
        )

    def population_available_count(
        self,
    ) -> int:
        """Return districts with canonical population."""

        return sum(
            row.get(
                "Population_2011"
            ) is not None
            for row in self._rows.values()
        )

    def literacy_available_count(
        self,
    ) -> int:
        """Return districts with canonical literacy."""

        return sum(
            row.get(
                "Literacy_Pct_2011"
            ) is not None
            for row in self._rows.values()
        )

    def rural_available_count(
        self,
    ) -> int:
        """Return districts with canonical rural percentage."""

        return sum(
            row.get(
                "Rural_Pct_2011"
            ) is not None
            for row in self._rows.values()
        )

    def urban_available_count(
        self,
    ) -> int:
        """Return districts with canonical urban percentage."""

        return sum(
            row.get(
                "Urban_Pct_2011"
            ) is not None
            for row in self._rows.values()
        )

    def census_population_match_count(
        self,
    ) -> int:
        """Return districts containing direct Census population."""

        return sum(
            row.get(
                "Census_Population_2011"
            ) is not None
            for row in self._rows.values()
        )

    def census_literate_match_count(
        self,
    ) -> int:
        """Return districts containing direct Census literate population."""

        return sum(
            row.get(
                "Census_Literate_Population_2011"
            ) is not None
            for row in self._rows.values()
        )

    def coverage_summary(
        self,
    ) -> dict[str, int]:
        """Return repository data coverage."""

        return {
            "districts":
                self.count,

            "development_matched":
                self.development_match_count(),

            "census_2011_matched":
                self.census_match_count(),

            "rural_urban_2011_matched":
                self.rural_urban_match_count(),

            "population_available":
                self.population_available_count(),

            "literacy_available":
                self.literacy_available_count(),

            "rural_pct_available":
                self.rural_available_count(),

            "urban_pct_available":
                self.urban_available_count(),

            "census_population_matched":
                self.census_population_match_count(),

            "census_literate_matched":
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

    for key, value in (
        repository.coverage_summary().items()
    ):

        print(
            f"{key:35}: {value}"
        )

    print()

    first_id = (
        repository.district_ids()[0]
    )

    row = repository.get_row(
        first_id
    )

    print(
        "FIRST DISTRICT"
    )

    print(
        "ID:",
        row[
            "CivicIntel_District_ID"
        ],
    )

    print(
        "State:",
        row["State"],
    )

    print(
        "District:",
        row["District"],
    )

    print(
        "Canonical Population:",
        row.get(
            "Population_2011"
        ),
    )

    print(
        "Development Population:",
        row.get(
            "Development_Population_2011"
        ),
    )

    print(
        "Census Population:",
        row.get(
            "Census_Population_2011"
        ),
    )

    print(
        "Canonical Rural %:",
        row.get(
            "Rural_Pct_2011"
        ),
    )

    print(
        "Canonical Urban %:",
        row.get(
            "Urban_Pct_2011"
        ),
    )

    print(
        "Census status:",
        row.get(
            "Census_2011_Match_Status"
        ),
    )

    print(
        "Rural/Urban status:",
        row.get(
            "Rural_Urban_2011_Status"
        ),
    )

    print("=" * 80)
    print(
        "REPOSITORY TEST COMPLETE"
    )
    print("=" * 80)