from app.ai.district_profile_repository import DistrictProfileRepository


def get_indicator(profile, key):
    """
    Safely retrieve a value from the nested development_indicators dictionary.
    """
    indicators = profile.development_indicators or {}
    return indicators.get(key)


def main():
    print("=" * 70)
    print("CIVICINTEL — ENGINE 2 DISTRICT PROFILE DIAGNOSTIC")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load all districts
    # ---------------------------------------------------------
    repo = DistrictProfileRepository()

    # Repository exposes all_profiles as a method
    profiles = repo.all_profiles()

    print(f"\nTotal profiles: {len(profiles)}")

    if not profiles:
        print("ERROR: No profiles found.")
        return

    # ---------------------------------------------------------
    # 2. Inspect one profile
    # ---------------------------------------------------------
    sample = profiles[0]

    print("\n" + "-" * 70)
    print("SAMPLE PROFILE")
    print("-" * 70)

    print(sample)

    # ---------------------------------------------------------
    # 3. Define the actual Engine 2 features
    # ---------------------------------------------------------
    #
    # IMPORTANT:
    # CityProfile is a Pydantic model.
    # Some values are direct fields.
    # Some values are stored inside development_indicators.
    #
    # We therefore explicitly map every feature to its
    # correct location.
    # ---------------------------------------------------------

    feature_extractors = {
        "population": lambda p: p.population,

        "rural_pct": lambda p: get_indicator(
            p, "rural_population_pct"
        ),

        "urban_pct": lambda p: get_indicator(
            p, "urban_population_pct"
        ),

        "literacy_rate": lambda p: p.literacy_rate,

        "age_0_6_pct": lambda p: get_indicator(
            p, "age_0_6_pct"
        ),

        "male_pct": lambda p: get_indicator(
            p, "male_pct"
        ),

        "female_pct": lambda p: get_indicator(
            p, "female_pct"
        ),

        "sc_pct": lambda p: get_indicator(
            p, "sc_pct"
        ),

        "st_pct": lambda p: get_indicator(
            p, "st_pct"
        ),
    }

    # ---------------------------------------------------------
    # 4. Feature coverage
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("FEATURE COVERAGE")
    print("-" * 70)

    feature_counts = {}

    for feature, extractor in feature_extractors.items():

        count = 0

        for profile in profiles:

            try:
                value = extractor(profile)
            except Exception:
                value = None

            if value is not None:
                count += 1

        feature_counts[feature] = count

        percentage = (count / len(profiles)) * 100

        print(
            f"{feature:20s} "
            f"{count:4d}/{len(profiles)} "
            f"({percentage:6.2f}%)"
        )

    # ---------------------------------------------------------
    # 5. District-level completeness
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("DISTRICT-LEVEL COMPLETENESS")
    print("-" * 70)

    completeness = []

    for profile in profiles:

        available = 0

        for feature, extractor in feature_extractors.items():

            try:
                value = extractor(profile)
            except Exception:
                value = None

            if value is not None:
                available += 1

        # CityProfile -> city -> name / city_id
        name = profile.city.name
        code = profile.city.city_id

        completeness.append(
            (
                name,
                code,
                available,
            )
        )

    # Least complete first
    completeness.sort(key=lambda x: x[2])

    print("\nLeast complete districts:\n")

    for name, code, count in completeness[:20]:

        print(
            f"{code:10s} "
            f"{name:30s} "
            f"{count}/{len(feature_extractors)} features"
        )

    # ---------------------------------------------------------
    # 6. Completely empty structured profiles
    # ---------------------------------------------------------
    zero_feature_profiles = [
        item
        for item in completeness
        if item[2] == 0
    ]

    print(
        f"\nProfiles with ZERO structured features: "
        f"{len(zero_feature_profiles)}"
    )

    # ---------------------------------------------------------
    # 7. Fully populated profiles
    # ---------------------------------------------------------
    full_profiles = [
        item
        for item in completeness
        if item[2] == len(feature_extractors)
    ]

    print(
        f"Profiles with ALL {len(feature_extractors)} "
        f"features: {len(full_profiles)}"
    )

    # ---------------------------------------------------------
    # 8. Distribution of completeness
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("COMPLETENESS DISTRIBUTION")
    print("-" * 70)

    distribution = {}

    for _, _, count in completeness:
        distribution[count] = distribution.get(count, 0) + 1

    for count in sorted(distribution):

        number = distribution[count]
        percentage = (number / len(profiles)) * 100

        print(
            f"{count:2d}/{len(feature_extractors)} features: "
            f"{number:4d} districts "
            f"({percentage:6.2f}%)"
        )

    # ---------------------------------------------------------
    # 9. Basic value sanity checks
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("VALUE SANITY CHECKS")
    print("-" * 70)

    problems = []

    for profile in profiles:

        name = profile.city.name

        rural = get_indicator(
            profile,
            "rural_population_pct"
        )

        urban = get_indicator(
            profile,
            "urban_population_pct"
        )

        literacy = profile.literacy_rate

        male = get_indicator(
            profile,
            "male_pct"
        )

        female = get_indicator(
            profile,
            "female_pct"
        )

        sc = get_indicator(
            profile,
            "sc_pct"
        )

        st = get_indicator(
            profile,
            "st_pct"
        )

        age_0_6 = get_indicator(
            profile,
            "age_0_6_pct"
        )

        # -----------------------------------------------------
        # Rural + Urban should approximately equal 100
        # -----------------------------------------------------
        if rural is not None and urban is not None:

            total = rural + urban

            if abs(total - 100) > 1.0:

                problems.append(
                    (
                        name,
                        (
                            f"rural_pct + urban_pct "
                            f"= {total:.2f}"
                        ),
                    )
                )

        # -----------------------------------------------------
        # Male + Female should approximately equal 100
        # -----------------------------------------------------
        if male is not None and female is not None:

            total = male + female

            if abs(total - 100) > 1.0:

                problems.append(
                    (
                        name,
                        (
                            f"male_pct + female_pct "
                            f"= {total:.2f}"
                        ),
                    )
                )

        # -----------------------------------------------------
        # Percentage fields should be 0–100
        # -----------------------------------------------------
        percentage_fields = {
            "rural_pct": rural,
            "urban_pct": urban,
            "literacy_rate": literacy,
            "male_pct": male,
            "female_pct": female,
            "sc_pct": sc,
            "st_pct": st,
            "age_0_6_pct": age_0_6,
        }

        for field, value in percentage_fields.items():

            if value is None:
                continue

            if value < 0 or value > 100:

                problems.append(
                    (
                        name,
                        f"{field}={value} outside 0-100",
                    )
                )

    print(f"Sanity problems found: {len(problems)}")

    if problems:

        print("\nFirst 30 problems:\n")

        for name, problem in problems[:30]:
            print(
                f"{name}: {problem}"
            )

    else:

        print("No basic percentage consistency problems found.")

    # ---------------------------------------------------------
    # 10. Source metadata audit
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("SOURCE / PROVENANCE AUDIT")
    print("-" * 70)

    source_checks = {
        "profiles_with_source_metadata": 0,
        "profiles_with_census_source": 0,
        "profiles_with_reference_year": 0,
    }

    for profile in profiles:

        metadata = profile.source_metadata or {}

        if metadata:
            source_checks[
                "profiles_with_source_metadata"
            ] += 1

        if metadata.get("Census_2011_Source"):
            source_checks[
                "profiles_with_census_source"
            ] += 1

        if metadata.get("Census_2011_Reference_Year"):
            source_checks[
                "profiles_with_reference_year"
            ] += 1

    for key, count in source_checks.items():

        percentage = (count / len(profiles)) * 100

        print(
            f"{key:35s} "
            f"{count:4d}/{len(profiles)} "
            f"({percentage:6.2f}%)"
        )

    # ---------------------------------------------------------
    # 11. Rich profile fields audit
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("RICH PROFILE FIELD COVERAGE")
    print("-" * 70)

    rich_fields = {
        "terrain": lambda p: p.terrain,
        "climate": lambda p: p.climate,
        "primary_occupations": lambda p: p.primary_occupations,
        "economy_profile": lambda p: p.economy_profile,
        "infrastructure_index": lambda p: p.infrastructure_index,
        "health_index": lambda p: p.health_index,
        "education_index": lambda p: p.education_index,
        "natural_resources": lambda p: p.natural_resources,
        "cultural_profile": lambda p: p.cultural_profile,
        "development_indicators": lambda p: p.development_indicators,
    }

    for field, extractor in rich_fields.items():

        count = 0

        for profile in profiles:

            try:
                value = extractor(profile)
            except Exception:
                value = None

            # Empty lists/dicts count as missing for this audit
            if value is not None and value != [] and value != {}:
                count += 1

        percentage = (count / len(profiles)) * 100

        print(
            f"{field:25s} "
            f"{count:4d}/{len(profiles)} "
            f"({percentage:6.2f}%)"
        )

    # ---------------------------------------------------------
    # 12. State coverage
    # ---------------------------------------------------------
    print("\n" + "-" * 70)
    print("STATE COVERAGE")
    print("-" * 70)

    states = {}

    for profile in profiles:

        state = profile.city.state

        if state not in states:
            states[state] = 0

        states[state] += 1

    print(f"States / UTs represented: {len(states)}")

    for state in sorted(states):

        print(
            f"{state:35s} "
            f"{states[state]:4d} districts"
        )

    # ---------------------------------------------------------
    # 13. Summary
    # ---------------------------------------------------------
    print("\n" + "=" * 70)
    print("ENGINE 2 DIAGNOSTIC SUMMARY")
    print("=" * 70)

    print(
        f"Total profiles: "
        f"{len(profiles)}"
    )

    print(
        f"States / UTs represented: "
        f"{len(states)}"
    )

    print(
        f"Fully populated profiles: "
        f"{len(full_profiles)}"
    )

    print(
        f"Zero-feature profiles: "
        f"{len(zero_feature_profiles)}"
    )

    print(
        f"Sanity problems: "
        f"{len(problems)}"
    )

    print(
        f"Profiles with source metadata: "
        f"{source_checks['profiles_with_source_metadata']}"
    )

    print("\nDiagnostic complete.")

    print(
        "\nIMPORTANT: "
        "This test diagnoses the current Engine 2. "
        "It does NOT modify Engine 2."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
