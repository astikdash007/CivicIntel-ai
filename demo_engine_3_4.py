from app.ai.district_profile_repository import DistrictProfileRepository
from app.ai.city_matching_engine import match_city
from app.ai.city_profile_engine import structured_feature_availability


def main():
    repository = DistrictProfileRepository()

    target = repository.get_profile("21-0363")

    features = structured_feature_availability(target)

    all_profiles = repository.all_profiles()

    results = match_city(
        target,
        all_profiles,
        top_k=5,
    )

    print("=" * 85)
    print("CIVICINTEL — ENGINE 3 + ENGINE 4 LIVE DEMO")
    print("=" * 85)

    print()
    print("ENGINE 3 — DISTRICT PROFILE")
    print("-" * 85)

    print(f"District        : {target.city.name}")
    print(f"State           : {target.city.state}")

    if target.population is not None:
        print(f"Population      : {target.population:,}")
    else:
        print("Population      : Not available")

    if target.literacy_rate is not None:
        print(f"Literacy        : {target.literacy_rate:.2f}%")
    else:
        print("Literacy        : Not available")

    rural = target.development_indicators.get(
        "rural_population_pct"
    )

    urban = target.development_indicators.get(
        "urban_population_pct"
    )

    st = target.development_indicators.get(
        "st_pct"
    )

    sc = target.development_indicators.get(
        "sc_pct"
    )

    print(
        f"Rural           : {rural:.2f}%"
        if rural is not None
        else "Rural           : Not available"
    )

    print(
        f"Urban           : {urban:.2f}%"
        if urban is not None
        else "Urban           : Not available"
    )

    print(
        f"ST              : {st:.2f}%"
        if st is not None
        else "ST              : Not available"
    )

    print(
        f"SC              : {sc:.2f}%"
        if sc is not None
        else "SC              : Not available"
    )

    print(
        f"Available features: {sum(features.values())}/11"
    )

    print(
        "Census source   : "
        + target.source_metadata.get(
            "Census_2011_Source",
            "Not available",
        )
    )

    print()
    print("ENGINE 4 — TOP COMPARABLE DISTRICTS")
    print("-" * 85)

    for rank, candidate in enumerate(
        results,
        start=1,
    ):
        benchmark = repository.get_profile(
            candidate.benchmark_city_id
        )

        print(
            f"#{rank} "
            f"{benchmark.city.name}, "
            f"{benchmark.city.state}"
        )

        print(
            f"    Match       : "
            f"{candidate.combined_score * 100:.2f}%"
        )

        print(
            f"    Confidence  : "
            f"{candidate.confidence * 100:.2f}%"
        )

        print(
            f"    Coverage    : "
            f"{candidate.data_coverage * 100:.2f}%"
        )

        print(
            f"    Evidence    : "
            f"{candidate.evidence_quality.upper()}"
        )

        print()

    print("=" * 85)
    print("ENGINE 3 + ENGINE 4 DEMO COMPLETE")
    print("=" * 85)


if __name__ == "__main__":
    main()