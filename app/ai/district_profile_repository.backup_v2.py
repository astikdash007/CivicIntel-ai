"""
CivicIntel — India District Profile Repository (Engine 3)

Responsibilities
----------------
- Load the current India-wide LGD district registry.
- Produce one deterministic profile identity per current district.
- Merge the existing development dataset where available.
- Merge the validated Census 2011 demographic layer.
- Merge the validated Census 2011 rural/urban layer.
- Apply explicit source precedence.
- Preserve missing data instead of fabricating values.
- Preserve provenance.
- Support deterministic district lookup.
- Keep the repository independent from small seed-city fixtures.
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
# EXPLICIT NAME ALIASES
# ============================================================================
#
# These aliases are used ONLY for the older development dataset.
#
# The validated Census layers are already mapped to CivicIntel district IDs,
# so Census data is joined by stable CivicIntel_District_ID.
#
# ============================================================================

DISTRICT_NAME_ALIASES = {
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


STATE_NAME_ALIASES = {
    "nct of delhi": "delhi",

    "the dadra and nagar haveli and daman and diu":
        "dadra and nagar haveli and daman and diu",
}


# ============================================================================
# REPOSITORY
# ============================================================================


class DistrictProfileRepository:
    """
    Read, validate, and merge India-wide district data.

    Source precedence
    ------------------

    Census 2011 demographic layer:
        authoritative historical demographic layer
        for districts with a validated direct match.

    Census 2011 rural/urban layer:
        authoritative historical rural/urban layer
        for districts with a validated direct match.

    Existing development dataset:
        fallback for fields not supplied by a matched Census layer.

    Missing values:
        preserved as None.

    No fuzzy matching is performed.
    """

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        development_path: str | Path = DEFAULT_DEVELOPMENT_PATH,
        census_path: str | Path = DEFAULT_CENSUS_PATH,
        rural_urban_path: str | Path = DEFAULT_RURAL_URBAN_PATH,
    ) -> None:

        self.dataset_path = Path(
            dataset_path
        )

        self.development_path = Path(
            development_path
        )

        self.census_path = Path(
            census_path
        )

        self.rural_urban_path = Path(
            rural_urban_path
        )

        if not self.dataset_path.exists():

            raise FileNotFoundError(
                "District registry not found: "
                f"{self.dataset_path}"
            )

        self._rows: dict[
            str,
            dict,
        ] = {}

        self._load()

    # ========================================================================
    # NAME NORMALIZATION
    # ========================================================================

    @staticmethod
    def _normalize_name(
        value: str | None,
    ) -> str:
        """
        Normalize a name conservatively.

        This function does not perform fuzzy matching.
        """

        if value is None:
            return ""

        value = str(
            value
        ).strip().lower()

        if not value:
            return ""

        value = value.replace(
            "&",
            " and ",
        )

        value = value.replace(
            "-",
            " ",
        )

        value = value.replace(
            "_",
            " ",
        )

        value = value.replace(
            "/",
            " ",
        )

        for character in (
            "(",
            ")",
            ",",
            ".",
            "'",
            "’",
        ):

            value = value.replace(
                character,
                " ",
            )

        return " ".join(
            value.split()
        )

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
            cls._normalized_state(
                state
            )
        )

        normalized_district = (
            cls._normalize_name(
                district
            )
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
        value: str | None,
    ) -> str | None:
        """
        Convert blank CSV values to None.
        """

        if value is None:
            return None

        value = str(
            value
        ).strip()

        return (
            value
            if value
            else None
        )

    @staticmethod
    def _merge_if_missing(
        target: dict,
        source: dict,
        target_key: str,
        source_key: str,
    ) -> None:
        """
        Copy source value only when target is missing.
        """

        current = target.get(
            target_key
        )

        if (
            current is not None
            and str(current).strip()
        ):
            return

        incoming = (
            DistrictProfileRepository._clean_value(
                source.get(
                    source_key
                )
            )
        )

        if incoming is not None:

            target[
                target_key
            ] = incoming

    # ========================================================================
    # EXISTING DEVELOPMENT DATA
    # ========================================================================

    def _load_development_data(
        self,
    ) -> dict[
        tuple[str, str],
        dict,
    ]:
        """
        Load the older development dataset.

        Used as a fallback layer.

        Returns:
            {
                (
                    normalized_state,
                    normalized_district
                ): row
            }
        """

        development_data: dict[
            tuple[str, str],
            dict,
        ] = {}

        if not self.development_path.exists():
            return development_data

        with self.development_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as development_file:

            reader = csv.DictReader(
                development_file
            )

            if reader.fieldnames is None:

                raise ValueError(
                    "Development dataset has no header."
                )

            required_columns = {
                "State",
                "District",
            }

            missing = (
                required_columns
                - set(reader.fieldnames)
            )

            if missing:

                raise ValueError(
                    "Development dataset is missing "
                    f"required columns: {sorted(missing)}"
                )

            for row in reader:

                state = (
                    self._normalized_state(
                        row.get("State")
                    )
                )

                district = (
                    self._normalize_name(
                        row.get("District")
                    )
                )

                if (
                    not state
                    or not district
                ):
                    continue

                key = (
                    state,
                    district,
                )

                if key in development_data:

                    raise ValueError(
                        "Duplicate development dataset identity: "
                        f"{key}"
                    )

                development_data[
                    key
                ] = dict(
                    row
                )

        return development_data

    # ========================================================================
    # CENSUS DEMOGRAPHIC DATA
    # ========================================================================

    def _load_census_data(
        self,
    ) -> dict[str, dict]:
        """
        Load validated Census 2011 demographic data.

        Join key:
            CivicIntel_District_ID
        """

        census_data: dict[
            str,
            dict,
        ] = {}

        if not self.census_path.exists():
            return census_data

        with self.census_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as census_file:

            reader = csv.DictReader(
                census_file
            )

            if reader.fieldnames is None:

                raise ValueError(
                    "Census enrichment file has no header."
                )

            required_columns = {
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
                required_columns
                - set(reader.fieldnames)
            )

            if missing:

                raise ValueError(
                    "Census enrichment file is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                district_id = (
                    self._clean_value(
                        row.get(
                            "CivicIntel_District_ID"
                        )
                    )
                )

                if not district_id:

                    raise ValueError(
                        "Census enrichment row contains "
                        "an empty CivicIntel_District_ID."
                    )

                if district_id in census_data:

                    raise ValueError(
                        "Duplicate Census district ID: "
                        f"{district_id}"
                    )

                census_data[
                    district_id
                ] = dict(
                    row
                )

        return census_data

    # ========================================================================
    # CENSUS RURAL / URBAN DATA
    # ========================================================================

    def _load_rural_urban_data(
        self,
    ) -> dict[str, dict]:
        """
        Load validated Census 2011 Rural/Urban data.

        Join key:
            CivicIntel_District_ID

        These values take precedence over the older development
        dataset because the raw Census Total/Rural/Urban arithmetic
        was independently validated.
        """

        rural_urban_data: dict[
            str,
            dict,
        ] = {}

        if not self.rural_urban_path.exists():
            return rural_urban_data

        with self.rural_urban_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as rural_urban_file:

            reader = csv.DictReader(
                rural_urban_file
            )

            if reader.fieldnames is None:

                raise ValueError(
                    "Census Rural/Urban file has no header."
                )

            required_columns = {
                "CivicIntel_District_ID",
                "Rural_Population_2011",
                "Urban_Population_2011",
                "Rural_Pct_2011",
                "Urban_Pct_2011",
                "Rural_Urban_2011_Status",
                "Rural_Urban_2011_Source",
            }

            missing = (
                required_columns
                - set(reader.fieldnames)
            )

            if missing:

                raise ValueError(
                    "Census Rural/Urban file is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                district_id = (
                    self._clean_value(
                        row.get(
                            "CivicIntel_District_ID"
                        )
                    )
                )

                if not district_id:

                    raise ValueError(
                        "Census Rural/Urban row contains "
                        "an empty CivicIntel_District_ID."
                    )

                if district_id in rural_urban_data:

                    raise ValueError(
                        "Duplicate Rural/Urban district ID: "
                        f"{district_id}"
                    )

                rural_urban_data[
                    district_id
                ] = dict(
                    row
                )

        return rural_urban_data

    # ========================================================================
    # MAIN LOAD
    # ========================================================================

    def _load(self) -> None:
        """
        Load and merge all district data layers.
        """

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

            reader = csv.DictReader(
                file
            )

            if reader.fieldnames is None:

                raise ValueError(
                    "District registry has no header."
                )

            required_columns = {
                "state_code",
                "state_name",
                "district_code",
                "district_name",
            }

            missing = (
                required_columns
                - set(reader.fieldnames)
            )

            if missing:

                raise ValueError(
                    "District registry is missing "
                    f"columns: {sorted(missing)}"
                )

            for row in reader:

                # ============================================================
                # CURRENT DISTRICT IDENTITY
                # ============================================================

                state_code = (
                    self._clean_value(
                        row.get("state_code")
                    )
                )

                district_code = (
                    self._clean_value(
                        row.get("district_code")
                    )
                )

                state_name = (
                    self._clean_value(
                        row.get("state_name")
                    )
                )

                district_name = (
                    self._clean_value(
                        row.get("district_name")
                    )
                )

                if not state_code:

                    raise ValueError(
                        "District registry contains "
                        "an empty state code."
                    )

                if not district_code:

                    raise ValueError(
                        "District registry contains "
                        "an empty district code."
                    )

                if not state_name:

                    raise ValueError(
                        "District registry contains "
                        "an empty state name."
                    )

                if not district_name:

                    raise ValueError(
                        "District registry contains "
                        "an empty district name."
                    )

                try:

                    district_id = (
                        f"{int(state_code):02d}-"
                        f"{int(district_code):04d}"
                    )

                except ValueError as exc:

                    raise ValueError(
                        "Malformed district identity: "
                        f"state_code={state_code}, "
                        f"district_code={district_code}"
                    ) from exc

                if district_id in self._rows:

                    raise ValueError(
                        "Duplicate CivicIntel district ID: "
                        f"{district_id}"
                    )

                normalized_row = dict(
                    row
                )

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
                # EXISTING DEVELOPMENT DATA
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

                    normalized_row[
                        "Population_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Population"
                        )
                    )

                    normalized_row[
                        "Literacy_Pct_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Literacy_Pct"
                        )
                    )

                    normalized_row[
                        "Rural_Pct_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Rural_Pct"
                        )
                    )

                    normalized_row[
                        "Urban_Pct_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Urban_Pct"
                        )
                    )

                    normalized_row[
                        "Area_Sq_Km_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Area_sq_km"
                        )
                    )

                    normalized_row[
                        "Density_Per_Sq_Km_2011"
                    ] = self._clean_value(
                        development_row.get(
                            "Density_per_sq_km"
                        )
                    )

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
                    ] = self._clean_value(
                        development_row.get(
                            "Value_Status"
                        )
                    )

                else:

                    for key in (
                        "Population_2011",
                        "Literacy_Pct_2011",
                        "Rural_Pct_2011",
                        "Urban_Pct_2011",
                        "Area_Sq_Km_2011",
                        "Density_Per_Sq_Km_2011",
                        "Demographic_Baseline",
                        "Historical_Source",
                    ):

                        normalized_row[
                            key
                        ] = None

                    normalized_row[
                        "Value_Status"
                    ] = "Identity Only"

                # ============================================================
                # CENSUS DEMOGRAPHIC LAYER
                # ============================================================

                census_row = (
                    census_data.get(
                        district_id
                    )
                )

                if census_row is not None:

                    census_population = (
                        self._clean_value(
                            census_row.get(
                                "Population_2011"
                            )
                        )
                    )

                    census_literate = (
                        self._clean_value(
                            census_row.get(
                                "Literate_Population_2011"
                            )
                        )
                    )

                    census_age_0_6 = (
                        self._clean_value(
                            census_row.get(
                                "Age_0_6_Population_2011"
                            )
                        )
                    )

                    # --------------------------------------------------------
                    # Census demographic values become canonical where matched
                    # --------------------------------------------------------

                    if census_population is not None:

                        normalized_row[
                            "Population_2011"
                        ] = census_population

                    for key in (
                        "Male_Population_2011",
                        "Female_Population_2011",
                        "Age_0_6_Population_2011",
                        "SC_Population_2011",
                        "ST_Population_2011",
                        "Literate_Population_2011",
                        "Illiterate_Population_2011",
                    ):

                        normalized_row[
                            key
                        ] = self._clean_value(
                            census_row.get(
                                key
                            )
                        )

                    # --------------------------------------------------------
                    # Calculate literacy using Census age 7+ denominator
                    # --------------------------------------------------------

                    census_literacy = None

                    if (
                        census_population is not None
                        and census_age_0_6 is not None
                        and census_literate is not None
                    ):

                        try:

                            total_population = float(
                                census_population
                            )

                            age_0_6_population = float(
                                census_age_0_6
                            )

                            literate_population = float(
                                census_literate
                            )

                            working_population = (
                                total_population
                                - age_0_6_population
                            )

                            if working_population > 0:

                                census_literacy = (
                                    literate_population
                                    / working_population
                                    * 100.0
                                )

                        except (
                            TypeError,
                            ValueError,
                            ZeroDivisionError,
                        ):

                            census_literacy = None

                    if census_literacy is not None:

                        normalized_row[
                            "Literacy_Pct_2011"
                        ] = (
                            f"{census_literacy:.12f}"
                        )

                    # --------------------------------------------------------
                    # Explicit Census provenance
                    # --------------------------------------------------------

                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = self._clean_value(
                        census_row.get(
                            "Census_2011_Match_Status"
                        )
                    ) or "Matched historical district"

                    normalized_row[
                        "Census_2011_Source"
                    ] = self._clean_value(
                        census_row.get(
                            "Census_2011_Source"
                        )
                    ) or "Census of India 2011 PCA"

                    normalized_row[
                        "Census_2011_Reference_Year"
                    ] = "2011"

                else:

                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = "No Census 2011 direct match"

                    normalized_row[
                        "Census_2011_Source"
                    ] = "Census of India 2011 PCA"

                    normalized_row[
                        "Census_2011_Reference_Year"
                    ] = "2011"

                    for key in (
                        "Male_Population_2011",
                        "Female_Population_2011",
                        "Age_0_6_Population_2011",
                        "SC_Population_2011",
                        "ST_Population_2011",
                        "Literate_Population_2011",
                        "Illiterate_Population_2011",
                    ):

                        normalized_row[
                            key
                        ] = None

                # ============================================================
                # CENSUS RURAL / URBAN LAYER
                # ============================================================

                rural_urban_row = (
                    rural_urban_data.get(
                        district_id
                    )
                )

                if rural_urban_row is not None:

                    rural_pct = self._clean_value(
                        rural_urban_row.get(
                            "Rural_Pct_2011"
                        )
                    )

                    urban_pct = self._clean_value(
                        rural_urban_row.get(
                            "Urban_Pct_2011"
                        )
                    )

                    rural_population = (
                        self._clean_value(
                            rural_urban_row.get(
                                "Rural_Population_2011"
                            )
                        )
                    )

                    urban_population = (
                        self._clean_value(
                            rural_urban_row.get(
                                "Urban_Population_2011"
                            )
                        )
                    )

                    # --------------------------------------------------------
                    # CENSUS VALUES TAKE PRECEDENCE
                    # --------------------------------------------------------

                    if rural_pct is not None:

                        normalized_row[
                            "Rural_Pct_2011"
                        ] = rural_pct

                    if urban_pct is not None:

                        normalized_row[
                            "Urban_Pct_2011"
                        ] = urban_pct

                    normalized_row[
                        "Rural_Population_2011"
                    ] = rural_population

                    normalized_row[
                        "Urban_Population_2011"
                    ] = urban_population

                    normalized_row[
                        "Rural_Urban_2011_Status"
                    ] = self._clean_value(
                        rural_urban_row.get(
                            "Rural_Urban_2011_Status"
                        )
                    ) or "Matched historical district"

                    normalized_row[
                        "Rural_Urban_2011_Source"
                    ] = self._clean_value(
                        rural_urban_row.get(
                            "Rural_Urban_2011_Source"
                        )
                    ) or "Census of India 2011 PCA"

                else:

                    normalized_row[
                        "Rural_Urban_2011_Status"
                    ] = "No Census 2011 direct match"

                    normalized_row[
                        "Rural_Urban_2011_Source"
                    ] = "Census of India 2011 PCA"

                    normalized_row[
                        "Rural_Population_2011"
                    ] = None

                    normalized_row[
                        "Urban_Population_2011"
                    ] = None

                # ============================================================
                # STORE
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
        """Return the number of current districts."""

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
        """Return one normalized repository row."""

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
        """Build a validated CityProfile."""

        row = self.get_row(
            district_id
        )

        return build_profile_from_row(
            row
        )

    def all_profiles(
        self,
    ) -> list[CityProfile]:
        """Build profiles for every current district."""

        return [
            build_profile_from_row(
                self._rows[district_id]
            )
            for district_id in self.district_ids()
        ]

    # ========================================================================
    # COVERAGE UTILITIES
    # ========================================================================

    def census_match_count(
        self,
    ) -> int:
        """Return number of direct Census historical matches."""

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
        """Return number of direct Census Rural/Urban matches."""

        return sum(
            row.get(
                "Rural_Urban_2011_Status"
            )
            == "Matched historical district"
            for row in self._rows.values()
        )

    def development_match_count(
        self,
    ) -> int:
        """
        Return the number of current districts having
        the older development dataset attached.
        """

        return sum(
            row.get(
                "Historical_Source"
            ) is not None
            for row in self._rows.values()
        )

    def coverage_summary(
        self,
    ) -> dict[str, int]:
        """Return repository coverage summary."""

        return {
            "districts": self.count,
            "development_matched":
                self.development_match_count(),
            "census_2011_matched":
                self.census_match_count(),
            "rural_urban_2011_matched":
                self.rural_urban_match_count(),
        }


# ============================================================================
# DIRECT MODULE TEST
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

    summary = (
        repository.coverage_summary()
    )

    for key, value in summary.items():

        print(
            f"{key:30}: {value}"
        )

    print()

    first_id = (
        repository.district_ids()[0]
    )

    row = (
        repository.get_row(
            first_id
        )
    )

    print(
        "FIRST DISTRICT"
    )

    print(
        "  ID:",
        row[
            "CivicIntel_District_ID"
        ],
    )

    print(
        "  State:",
        row["State"],
    )

    print(
        "  District:",
        row["District"],
    )

    print(
        "  Population 2011:",
        row.get(
            "Population_2011"
        ),
    )

    print(
        "  Literacy 2011:",
        row.get(
            "Literacy_Pct_2011"
        ),
    )

    print(
        "  Rural % 2011:",
        row.get(
            "Rural_Pct_2011"
        ),
    )

    print(
        "  Urban % 2011:",
        row.get(
            "Urban_Pct_2011"
        ),
    )

    print(
        "  Census status:",
        row.get(
            "Census_2011_Match_Status"
        ),
    )

    print(
        "  Rural/Urban status:",
        row.get(
            "Rural_Urban_2011_Status"
        ),
    )

    print(
        "  Census source:",
        row.get(
            "Census_2011_Source"
        ),
    )

    print("=" * 80)
    print(
        "REPOSITORY TEST COMPLETE"
    )
    print("=" * 80)