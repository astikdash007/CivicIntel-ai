@app.get(
    "/api/district/{district_id}/benchmark-analysis",
    tags=["India-Scale District Intelligence"],
)
def benchmark_analysis_api(
    district_id: str,
    top_k: int = Query(
        default=5,
        ge=1,
        le=10,
        description="Number of comparable districts to analyze.",
    ),
) -> dict[str, Any]:
    """
    Engine 4B — candidate-specific benchmark intelligence.

    Every candidate gets its own benchmark brief.
    Intervention evidence is restricted to that candidate's
    canonical district_id.
    """

    target_profile = _find_district(
        district_id
    )

    benchmark_profiles = (
        district_repository.all_profiles()
    )

    results = match_city(
        target_profile,
        benchmark_profiles,
        top_k=top_k,
    )

    candidates: list[dict[str, Any]] = []

    for rank, candidate in enumerate(
        results,
        start=1,
    ):
        benchmark_profile = _find_district(
            candidate.benchmark_city_id
        )

        benchmark_interventions = (
            _interventions_for_district(
                candidate.benchmark_city_id
            )
        )

        brief = generate_benchmark_brief(
            target_profile=target_profile,
            benchmark_profile=benchmark_profile,
            match_result=candidate,
            interventions=benchmark_interventions,
        )

        interventions_payload = []

        for intervention in benchmark_interventions:

            dna = build_intervention_dna(
                intervention
            )

            feasibility = assess_feasibility(
                dna,
                target_profile,
            )

            decision = classify_transfer(
                dna,
                feasibility,
            )

            intervention_payload = (
                _serialize_intervention(
                    intervention
                )
            )

            intervention_payload[
                "feasibility"
            ] = feasibility.to_dict()

            intervention_payload[
                "transfer_decision"
            ] = decision.to_dict()

            interventions_payload.append(
                intervention_payload
            )

        candidates.append(
            {
                "rank": rank,

                "district_id": (
                    benchmark_profile.city.city_id
                ),

                "district_name": (
                    benchmark_profile.city.name
                ),

                "state": (
                    benchmark_profile.city.state
                ),

                "match_score": (
                    candidate.combined_score
                ),

                "semantic_similarity": (
                    candidate.semantic_similarity
                ),

                "structured_similarity": (
                    candidate.structured_similarity
                ),

                "confidence": (
                    candidate.confidence
                ),

                "data_coverage": (
                    candidate.data_coverage
                ),

                "evidence_quality": (
                    candidate.evidence_quality
                ),

                "intervention_count": (
                    len(benchmark_interventions)
                ),

                "evidence_available": (
                    len(benchmark_interventions) > 0
                ),

                "interventions": (
                    interventions_payload
                ),

                "benchmark_brief": brief,
            }
        )

    return {
        "engine": "Engine 4B",
        "engine_name": "Benchmark & Transfer Intelligence",

        "target": {
            "district_id": (
                target_profile.city.city_id
            ),
            "district_name": (
                target_profile.city.name
            ),
            "state": (
                target_profile.city.state
            ),
        },

        "matching_configuration": {
            "top_k": top_k,
        },

        "benchmark_universe": (
            district_repository.count
        ),

        "benchmark_candidates": candidates,
    }