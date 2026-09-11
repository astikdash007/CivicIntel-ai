"""
CivicIntel — India District Profile Repository (Engine 3)

Responsibilities:
- Load the current India-wide LGD district registry.
- Produce one deterministic profile identity per current district.
- Merge the existing development dataset where available.
- Merge the validated Census 2011 layer by CivicIntel district ID.
- Preserve missing data instead of fabricating values.
- Support deterministic district lookup.
- Keep the repository independent from the small seed-city fixtures.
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


# ============================================================================
# EXPLICIT NAME ALIASES
# ============================================================================
#
# These aliases are intentionally explicit.
# We do NOT use fuzzy matching for production identity resolution.
#
# Key:
#     normalized_state | normalized_district
#
# Value:
#     normalized historical-development dataset district name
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

    "dadra and nagar haveli and daman and diu":
        "dadra and nagar haveli and daman and diu",
}


# ============================================================================
# REPOSITORY
# ============================================================================


class DistrictProfileRepository:
    """
    Read, validate, and merge India-wide district data.

    Data layers:

        Current LGD registry
                +
        Existing development dataset
                +
        Census 2011 historical layer
                ↓
            CityProfile

    Missing information is preserved as unavailable.
    """

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        development_path: str | Path = DEFAULT_DEVELOPMENT_PATH,
        census_path: str | Path = DEFAULT_CENSUS_PATH,
    ) -> None:

        self.dataset_path = Path(dataset_path)
        self.development_path = Path(development_path)
        self.census_path = Path(census_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"District registry not found: "
                f"{self.dataset_path}"
            )

        self._rows: dict[str, dict] = {}

        self._load()

    # ========================================================================
    # NAME NORMALIZATION
    # ========================================================================

    @staticmethod
    def _normalize_name(value: str | None) -> str:
        """
        Normalize a state/district name for deterministic comparison.

        This intentionally performs conservative normalization only.
        It does not perform fuzzy matching.
        """

        if value is None:
            return ""

        value = str(value).strip().lower()

        if not value:
            return ""

        value = value.replace("&", " and ")
        value = value.replace("-", " ")
        value = value.replace("_", " ")
        value = value.replace("/", " ")

        for character in (
            "(",
            ")",
            ",",
            ".",
            "'",
            "’",
        ):
            value = value.replace(character, " ")

        return " ".join(value.split())

    @classmethod
    def _normalized_state(
        cls,
        value: str | None,
    ) -> str:
        """
        Normalize state names and apply explicit state aliases.
        """

        normalized = cls._normalize_name(value)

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
        """
        Normalize a district name and apply explicit aliases.
        """

        normalized_state = cls._normalized_state(state)
        normalized_district = cls._normalize_name(district)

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
        Convert blank CSV strings into None.
        """

        if value is None:
            return None

        value = str(value).strip()

        return value if value else None

    @staticmethod
    def _merge_if_missing(
        target: dict,
        source: dict,
        target_key: str,
        source_key: str,
    ) -> None:
        """
        Copy a source field only when the target field is missing/blank.

        This prevents one data source from silently overwriting another.
        """

        current = target.get(target_key)

        if current is not None and str(current).strip():
            return

        incoming = DistrictProfileRepository._clean_value(
            source.get(source_key)
        )

        if incoming is not None:
            target[target_key] = incoming

    # ========================================================================
    # DEVELOPMENT DATA
    # ========================================================================

    def _load_development_data(
        self,
    ) -> dict[tuple[str, str], dict]:
        """
        Load the existing all-India development dataset.

        Returns:
            {
                (normalized_state, normalized_district): row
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

                if key in development_data:
                    raise ValueError(
                        "Duplicate development dataset identity: "
                        f"{key}"
                    )

                development_data[key] = dict(row)

        return development_data

    # ========================================================================
    # CENSUS 2011 DATA
    # ========================================================================

    def _load_census_data(
        self,
    ) -> dict[str, dict]:
        """
        Load the validated current-district Census 2011 layer.

        IMPORTANT:
        This file is already mapped to CivicIntel district IDs.
        Therefore we do not perform another name-based geographic join here.
        """

        census_data: dict[str, dict] = {}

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
                    f"required columns: {sorted(missing)}"
                )

            for row in reader:

                district_id = self._clean_value(
                    row.get(
                        "CivicIntel_District_ID"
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
                ] = dict(row)

        return census_data

    # ========================================================================
    # MAIN LOAD
    # ========================================================================

    def _load(self) -> None:
        """
        Load the current 781-district registry and merge
        development + Census information.
        """

        development_data = (
            self._load_development_data()
        )

        census_data = (
            self._load_census_data()
        )

        with self.dataset_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            required_columns = {
                "state_code",
                "state_name",
                "district_code",
                "district_name",
            }

            if reader.fieldnames is None:
                raise ValueError(
                    "District registry has no header."
                )

            missing = (
                required_columns
                - set(reader.fieldnames)
            )

            if missing:
                raise ValueError(
                    "District registry is missing "
                    f"required columns: {sorted(missing)}"
                )

            for row in reader:

                # ------------------------------------------------------------
                # Identity fields
                # ------------------------------------------------------------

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
                        "Malformed numeric district identity: "
                        f"state_code={state_code}, "
                        f"district_code={district_code}"
                    ) from exc

                if district_id in self._rows:
                    raise ValueError(
                        "Duplicate CivicIntel district ID: "
                        f"{district_id}"
                    )

                # ------------------------------------------------------------
                # Start with current administrative identity
                # ------------------------------------------------------------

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

                # ------------------------------------------------------------
                # Existing development dataset
                # ------------------------------------------------------------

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

                alias_key = direct_key

                alias_target = DISTRICT_NAME_ALIASES.get(
                    direct_key
                )

                if alias_target is not None:
                    alias_key = (
                        normalized_state,
                        alias_target,
                    )

                dev_row = (
                    development_data.get(
                        direct_key
                    )
                    or development_data.get(
                        alias_key
                    )
                )

                if dev_row is not None:

                    # Existing 2011 development layer
                    normalized_row[
                        "Population_2011"
                    ] = self._clean_value(
                        dev_row.get("Population")
                    )

                    normalized_row[
                        "Literacy_Pct_2011"
                    ] = self._clean_value(
                        dev_row.get("Literacy_Pct")
                    )

                    normalized_row[
                        "Rural_Pct_2011"
                    ] = self._clean_value(
                        dev_row.get("Rural_Pct")
                    )

                    normalized_row[
                        "Urban_Pct_2011"
                    ] = self._clean_value(
                        dev_row.get("Urban_Pct")
                    )

                    normalized_row[
                        "Area_Sq_Km_2011"
                    ] = self._clean_value(
                        dev_row.get("Area_sq_km")
                    )

                    normalized_row[
                        "Density_Per_Sq_Km_2011"
                    ] = self._clean_value(
                        dev_row.get("Density_per_sq_km")
                    )

                    normalized_row[
                        "Demographic_Baseline"
                    ] = self._clean_value(
                        dev_row.get("Baseline")
                    ) or "2011 Census baseline"

                    normalized_row[
                        "Historical_Source"
                    ] = self._clean_value(
                        dev_row.get(
                            "Development_Source"
                        )
                    )

                    normalized_row[
                        "Value_Status"
                    ] = self._clean_value(
                        dev_row.get("Value_Status")
                    )

                else:

                    normalized_row[
                        "Population_2011"
                    ] = None

                    normalized_row[
                        "Literacy_Pct_2011"
                    ] = None

                    normalized_row[
                        "Rural_Pct_2011"
                    ] = None

                    normalized_row[
                        "Urban_Pct_2011"
                    ] = None

                    normalized_row[
                        "Area_Sq_Km_2011"
                    ] = None

                    normalized_row[
                        "Density_Per_Sq_Km_2011"
                    ] = None

                    normalized_row[
                        "Demographic_Baseline"
                    ] = None

                    normalized_row[
                        "Historical_Source"
                    ] = None

                    normalized_row[
                        "Value_Status"
                    ] = "Identity Only"

                # ------------------------------------------------------------
                # Census 2011 layer
                #
                # The Census layer is joined by stable CivicIntel ID.
                # We fill missing fields but never overwrite existing
                # development values silently.
                # ------------------------------------------------------------

                census_row = census_data.get(
                    district_id
                )

                if census_row is not None:

                    census_fields = {
                        "Population_2011":
                            "Population_2011",

                        "Male_Population_2011":
                            "Male_Population_2011",

                        "Female_Population_2011":
                            "Female_Population_2011",

                        "Age_0_6_Population_2011":
                            "Age_0_6_Population_2011",

                        "SC_Population_2011":
                            "SC_Population_2011",

                        "ST_Population_2011":
                            "ST_Population_2011",

                        "Literate_Population_2011":
                            "Literate_Population_2011",

                        "Illiterate_Population_2011":
                            "Illiterate_Population_2011",

                        "Census_2011_Match_Status":
                            "Census_2011_Match_Status",

                        "Census_2011_Source":
                            "Census_2011_Source",
                    }

                    for target_key, source_key in census_fields.items():

                        incoming = self._clean_value(
                            census_row.get(source_key)
                        )

                        if incoming is None:
                            continue

                        # Census population can fill an otherwise missing
                        # development population value.
                        if target_key == "Population_2011":
                            self._merge_if_missing(
                                normalized_row,
                                census_row,
                                target_key,
                                source_key,
                            )
                            continue

                        normalized_row[target_key] = incoming

                    # Preserve explicit Census provenance.
                    normalized_row[
                        "Census_2011_Match_Status"
                    ] = self._clean_value(
                        census_row.get(
                            "Census_2011_Match_Status"
                        )
                    )

                    normalized_row[
                        "Census_2011_Source"
                    ] = self._clean_value(
                        census_row.get(
                            "Census_2011_Source"
                        )
                    )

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

                    normalized_row[
                        "Male_Population_2011"
                    ] = None

                    normalized_row[
                        "Female_Population_2011"
                    ] = None

                    normalized_row[
                        "Age_0_6_Population_2011"
                    ] = None

                    normalized_row[
                        "SC_Population_2011"
                    ] = None

                    normalized_row[
                        "ST_Population_2011"
                    ] = None

                    normalized_row[
                        "Literate_Population_2011"
                    ] = None

                    normalized_row[
                        "Illiterate_Population_2011"
                    ] = None

                # ------------------------------------------------------------
                # Store
                # ------------------------------------------------------------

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
    def count(self) -> int:
        """Return the number of current districts."""
        return len(self._rows)

    def district_ids(self) -> tuple[str, ...]:
        """Return sorted CivicIntel district IDs."""
        return tuple(
            sorted(self._rows)
        )

    def get_row(
        self,
        district_id: str,
    ) -> dict:
        """
        Return the normalized raw repository row.
        """

        key = str(
            district_id
        ).strip()

        row = self._rows.get(key)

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
        """
        Build a validated CityProfile from a district ID.
        """

        row = self.get_row(
            district_id
        )

        return build_profile_from_row(
            row
        )

    def all_profiles(
        self,
    ) -> list[CityProfile]:
        """
        Build profiles for every current district.
        """

        return [
            build_profile_from_row(
                self._rows[district_id]
            )
            for district_id in self.district_ids()
        ]

    # ========================================================================
    # DATA COVERAGE UTILITIES
    # ========================================================================

    def census_match_count(self) -> int:
        """
        Return the number of districts with a direct Census 2011 match.
        """

        return sum(
            row.get(
                "Census_2011_Match_Status"
            )
            == "Matched historical district"
            for row in self._rows.values()
        )

    def development_match_count(self) -> int:
        """
        Return the number of districts with the existing
        development dataset attached.
        """

        return sum(
            row.get(
                "Historical_Source"
            ) is not None
            for row in self._rows.values()
        )

    def coverage_summary(self) -> dict[str, int]:
        """
        Return a compact repository coverage summary.
        """

        return {
            "districts": self.count,
            "development_matched":
                self.development_match_count(),
            "census_2011_matched":
                self.census_match_count(),
        }


# ============================================================================
# DIRECT MODULE TEST
# ============================================================================

if __name__ == "__main__":

    repository = (
        DistrictProfileRepository()
    )

    print("=" * 80)
    print("CIVICINTEL — DISTRICT PROFILE REPOSITORY")
    print("=" * 80)

    print(
        "Districts:",
        repository.count,
    )

    print(
        "Development matched:",
        repository.development_match_count(),
    )

    print(
        "Census 2011 matched:",
        repository.census_match_count(),
    )

    print()

    first_id = (
        repository.district_ids()[0]
    )

    row = repository.get_row(
        first_id
    )

    print(
        "First district:"
    )

    print(
        "  ID:",
        row["CivicIntel_District_ID"],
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
        row.get("Population_2011"),
    )

    print(
        "  Census status:",
        row.get(
            "Census_2011_Match_Status"
        ),
    )

    print("=" * 80)
    print("REPOSITORY TEST COMPLETE")
    print("=" * 80)