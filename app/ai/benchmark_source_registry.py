"""
CivicIntel — Benchmark Evidence Source Registry (Engine 4B.2)

Purpose
-------
Provide a deterministic and auditable source hierarchy for
benchmark intervention evidence.

Design principles
-----------------
1. Source strength must be explicit.
2. Discovery sources may help locate evidence but cannot become
   authoritative facts by themselves.
3. Evidence quality and authority are separate concepts.
4. The registry does not claim to verify truth automatically.
5. Later Engine 4 stages can use this module consistently for
   evidence filtering, ranking, validation, and UI audit trails.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum


# ============================================================================
# SOURCE TIER
# ============================================================================


class SourceTier(IntEnum):
    """
    Evidence source hierarchy.

    Lower numeric value = stronger source.

    Tier 1
        Primary official evidence.

    Tier 2
        Official / institutional evidence.

    Tier 3
        Academic / research evidence.

    Tier 4
        Reputable secondary evidence.

    Tier 5
        Discovery-only evidence.
    """

    PRIMARY_OFFICIAL = 1
    OFFICIAL_INSTITUTIONAL = 2
    ACADEMIC_RESEARCH = 3
    REPUTABLE_SECONDARY = 4
    DISCOVERY_ONLY = 5


# ============================================================================
# CLAIM STATUS
# ============================================================================


class ClaimStatus(StrEnum):
    """
    Status of a claim derived from benchmark evidence.

    These statuses prevent factual source material from being
    confused with AI-generated interpretation.
    """

    DOCUMENTED = "documented"
    REPORTED = "reported"
    DERIVED = "derived"
    AI_INFERRED = "ai_inferred"
    UNVERIFIED = "unverified"


# ============================================================================
# EVIDENCE QUALITY
# ============================================================================


class EvidenceQuality(StrEnum):
    """
    Human-readable evidence quality classification.
    """

    HIGH = "high"
    MEDIUM_HIGH = "medium_high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


# ============================================================================
# SOURCE CLASSIFICATION
# ============================================================================


@dataclass(frozen=True)
class SourceClassification:
    """
    Metadata describing how CivicIntel should treat a source.
    """

    tier: SourceTier

    label: str

    evidence_quality: EvidenceQuality

    authoritative_for_intervention: bool

    allowed_as_primary_evidence: bool

    allowed_as_discovery_evidence: bool

    description: str


SOURCE_CLASSIFICATIONS: dict[
    SourceTier,
    SourceClassification,
] = {
    SourceTier.PRIMARY_OFFICIAL: SourceClassification(
        tier=SourceTier.PRIMARY_OFFICIAL,
        label="Primary Official",
        evidence_quality=EvidenceQuality.HIGH,
        authoritative_for_intervention=True,
        allowed_as_primary_evidence=True,
        allowed_as_discovery_evidence=True,
        description=(
            "Official government or district-level source "
            "directly documenting the intervention, project, "
            "scheme, implementation activity, cost, or outcome."
        ),
    ),

    SourceTier.OFFICIAL_INSTITUTIONAL: SourceClassification(
        tier=SourceTier.OFFICIAL_INSTITUTIONAL,
        label="Official / Institutional",
        evidence_quality=EvidenceQuality.HIGH,
        authoritative_for_intervention=True,
        allowed_as_primary_evidence=True,
        allowed_as_discovery_evidence=True,
        description=(
            "Recognized public, statutory, institutional, or "
            "government-affiliated source with strong provenance."
        ),
    ),

    SourceTier.ACADEMIC_RESEARCH: SourceClassification(
        tier=SourceTier.ACADEMIC_RESEARCH,
        label="Academic / Research",
        evidence_quality=EvidenceQuality.MEDIUM_HIGH,
        authoritative_for_intervention=False,
        allowed_as_primary_evidence=False,
        allowed_as_discovery_evidence=True,
        description=(
            "Peer-reviewed research or institutionally produced "
            "research that evaluates, studies, or documents an "
            "intervention."
        ),
    ),

    SourceTier.REPUTABLE_SECONDARY: SourceClassification(
        tier=SourceTier.REPUTABLE_SECONDARY,
        label="Reputable Secondary",
        evidence_quality=EvidenceQuality.MEDIUM,
        authoritative_for_intervention=False,
        allowed_as_primary_evidence=False,
        allowed_as_discovery_evidence=True,
        description=(
            "Established reporting or secondary research that "
            "may provide useful context or lead to stronger "
            "primary evidence."
        ),
    ),

    SourceTier.DISCOVERY_ONLY: SourceClassification(
        tier=SourceTier.DISCOVERY_ONLY,
        label="Discovery Only",
        evidence_quality=EvidenceQuality.LOW,
        authoritative_for_intervention=False,
        allowed_as_primary_evidence=False,
        allowed_as_discovery_evidence=True,
        description=(
            "Useful for discovering potential evidence, but "
            "insufficient by itself to establish an authoritative "
            "intervention fact."
        ),
    ),
}


# ============================================================================
# DOMAIN HINTS
# ============================================================================
#
# Domain hints assist discovery/classification workflows.
#
# IMPORTANT:
# A domain suffix is NOT proof that a particular document is
# authentic, accurate, or authoritative.
#
# Final source classification must remain explicit.
# ============================================================================


PRIMARY_OFFICIAL_DOMAIN_HINTS: tuple[str, ...] = (
    ".gov.in",
    ".nic.in",
)

OFFICIAL_INSTITUTIONAL_DOMAIN_HINTS: tuple[str, ...] = (
    ".ac.in",
    ".edu.in",
)

DISCOVERY_ONLY_DOMAIN_HINTS: tuple[str, ...] = (
    "blogspot.",
    "wordpress.",
)


# ============================================================================
# CLAIM STATUS HELPERS
# ============================================================================


def claim_status_label(
    status: ClaimStatus,
) -> str:
    """
    Return a UI-friendly label for a claim status.
    """

    labels = {
        ClaimStatus.DOCUMENTED: "Documented",
        ClaimStatus.REPORTED: "Reported",
        ClaimStatus.DERIVED: "Derived",
        ClaimStatus.AI_INFERRED: "AI inference",
        ClaimStatus.UNVERIFIED: "Unverified",
    }

    return labels[status]


def claim_status_allowed_for_public_fact(
    status: ClaimStatus,
) -> bool:
    """
    Determine whether a claim may be presented as a factual
    public-facing statement.

    AI-inferred and unverified claims must not be presented
    as established facts.
    """

    return status in {
        ClaimStatus.DOCUMENTED,
        ClaimStatus.REPORTED,
        ClaimStatus.DERIVED,
    }


def claim_status_requires_disclaimer(
    status: ClaimStatus,
) -> bool:
    """
    Return whether the UI should clearly indicate that the
    statement is an inference or lacks verification.
    """

    return status in {
        ClaimStatus.AI_INFERRED,
        ClaimStatus.UNVERIFIED,
    }


# ============================================================================
# SOURCE CLASSIFICATION HELPERS
# ============================================================================


def get_source_classification(
    tier: SourceTier,
) -> SourceClassification:
    """
    Return the configured classification for a source tier.
    """

    try:
        return SOURCE_CLASSIFICATIONS[tier]

    except KeyError as exc:
        raise ValueError(
            f"Unsupported source tier: {tier}"
        ) from exc


def classify_source_tier(
    *,
    source_tier: SourceTier,
) -> SourceClassification:
    """
    Return the explicit classification for a known source tier.

    This function intentionally does not infer authority from a
    URL alone.
    """

    return get_source_classification(
        source_tier
    )


def is_authoritative_intervention_source(
    tier: SourceTier,
) -> bool:
    """
    Return whether this source tier may independently support
    an authoritative intervention record.
    """

    classification = get_source_classification(
        tier
    )

    return classification.authoritative_for_intervention


def is_allowed_as_primary_evidence(
    tier: SourceTier,
) -> bool:
    """
    Return whether a source tier may be used as primary evidence.
    """

    classification = get_source_classification(
        tier
    )

    return classification.allowed_as_primary_evidence


def is_allowed_as_discovery_source(
    tier: SourceTier,
) -> bool:
    """
    Return whether a source tier may be used to discover or
    locate stronger evidence.
    """

    classification = get_source_classification(
        tier
    )

    return classification.allowed_as_discovery_evidence


def source_quality_rank(
    tier: SourceTier,
) -> int:
    """
    Return deterministic source ranking.

    Lower numeric value = stronger evidence source.
    """

    return int(tier)


def compare_source_strength(
    first: SourceTier,
    second: SourceTier,
) -> SourceTier:
    """
    Return the stronger source tier.
    """

    return (
        first
        if source_quality_rank(first)
        <= source_quality_rank(second)
        else second
    )


def minimum_authoritative_tier() -> SourceTier:
    """
    Return the weakest source tier that can independently
    support an authoritative intervention record.
    """

    return SourceTier.OFFICIAL_INSTITUTIONAL


def discovery_sources_allowed() -> bool:
    """
    Discovery sources are allowed to help locate stronger evidence.

    They are not authoritative by themselves.
    """

    return True


# ============================================================================
# DOMAIN HINT HELPERS
# ============================================================================


def has_primary_official_domain_hint(
    domain_or_url: str,
) -> bool:
    """
    Return whether a URL/domain contains a primary-official hint.

    This is only a discovery hint, not an authenticity guarantee.
    """

    value = (
        str(domain_or_url)
        .strip()
        .lower()
    )

    return any(
        hint in value
        for hint in PRIMARY_OFFICIAL_DOMAIN_HINTS
    )


def has_official_institutional_domain_hint(
    domain_or_url: str,
) -> bool:
    """
    Return whether a URL/domain contains an institutional hint.
    """

    value = (
        str(domain_or_url)
        .strip()
        .lower()
    )

    return any(
        hint in value
        for hint in OFFICIAL_INSTITUTIONAL_DOMAIN_HINTS
    )


def has_discovery_only_domain_hint(
    domain_or_url: str,
) -> bool:
    """
    Return whether a URL/domain contains a known discovery-only hint.
    """

    value = (
        str(domain_or_url)
        .strip()
        .lower()
    )

    return any(
        hint in value
        for hint in DISCOVERY_ONLY_DOMAIN_HINTS
    )


# ============================================================================
# VALIDATION HELPERS
# ============================================================================


def validate_source_tier(
    tier: SourceTier,
) -> None:
    """
    Validate that a source tier is configured.
    """

    if tier not in SOURCE_CLASSIFICATIONS:
        raise ValueError(
            f"Source tier is not configured: {tier}"
        )


def validate_claim_status(
    status: ClaimStatus,
) -> None:
    """
    Validate that a claim status is supported.
    """

    if not isinstance(
        status,
        ClaimStatus,
    ):
        raise ValueError(
            f"Unsupported claim status: {status}"
        )


# ============================================================================
# DIRECT MODULE TEST
# ============================================================================


if __name__ == "__main__":

    print("=" * 76)
    print(
        "CIVICINTEL — ENGINE 4B.2 SOURCE HIERARCHY"
    )
    print("=" * 76)

    print(
        "\nSOURCE TIERS"
    )

    for tier in SourceTier:

        info = get_source_classification(
            tier
        )

        print(
            f"\nTier {tier.value}: {info.label}"
        )

        print(
            f"  Evidence quality: "
            f"{info.evidence_quality.value}"
        )

        print(
            f"  Authoritative: "
            f"{info.authoritative_for_intervention}"
        )

        print(
            f"  Primary evidence: "
            f"{info.allowed_as_primary_evidence}"
        )

        print(
            f"  Discovery allowed: "
            f"{info.allowed_as_discovery_evidence}"
        )

    print(
        "\nCLAIM STATUSES"
    )

    for status in ClaimStatus:

        print(
            f"  {status.value:12} -> "
            f"{claim_status_label(status)} | "
            f"public_fact="
            f"{claim_status_allowed_for_public_fact(status)}"
        )

    print(
        "\nMinimum authoritative tier:",
        minimum_authoritative_tier().name,
    )

    print(
        "Discovery sources allowed:",
        discovery_sources_allowed(),
    )

    print(
        "Primary official domain hint:",
        has_primary_official_domain_hint(
            "https://example.gov.in/report"
        ),
    )

    print(
        "Institutional domain hint:",
        has_official_institutional_domain_hint(
            "https://example.ac.in/research"
        ),
    )

    print(
        "Discovery domain hint:",
        has_discovery_only_domain_hint(
            "https://example.blogspot.com"
        ),
    )

    print(
        "\nSOURCE HIERARCHY TEST COMPLETE"
    )

    print("=" * 76)