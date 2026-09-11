"""
CivicIntel — Local Technology Catalogue (Engine 4B.7)

Purpose
-------
A small, locally stored catalogue of modern technology categories
used to assess whether historical intervention mechanisms are
obsolete and what modern equivalent would be more appropriate.

Design rules
------------
1. Only technologies represented by existing project knowledge.
2. No fabricated technology recommendations.
3. All modernization claims are tagged AI_INFERRED.
4. Historical → modern mappings are deterministic and documented here.
5. The system must explain WHY a mechanism is considered obsolete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.ai.benchmark_source_registry import ClaimStatus


# ============================================================================
# TECHNOLOGY CATEGORIES
# ============================================================================


class TechnologyCategory(StrEnum):
    """Canonical modern technology categories in the CivicIntel catalogue."""

    MOBILE_INTERNET = "mobile_internet"
    DIGITAL_PAYMENTS = "digital_payments"
    SOLAR_ENERGY = "solar_energy"
    DIGITAL_RECORDS = "digital_records"
    REMOTE_SERVICES = "remote_services"
    GIS = "gis"
    DIGITAL_MARKETPLACES = "digital_marketplaces"
    COMMUNITY_RADIO = "community_radio"
    AADHAAR_LINKED_SERVICES = "aadhaar_linked_services"
    MOBILE_HEALTH = "mobile_health"


# ============================================================================
# TECHNOLOGY DESCRIPTIONS
# ============================================================================


TECHNOLOGY_DESCRIPTIONS: dict[TechnologyCategory, str] = {
    TechnologyCategory.MOBILE_INTERNET: (
        "Mobile internet access via smartphone or feature phone, "
        "increasingly available across rural India through Jio and "
        "BSNL rural coverage."
    ),
    TechnologyCategory.DIGITAL_PAYMENTS: (
        "UPI, Jan Dhan banking, and digital wallet platforms enabling "
        "direct benefit transfer and cashless transactions."
    ),
    TechnologyCategory.SOLAR_ENERGY: (
        "Solar panels and microgrids providing off-grid electricity "
        "to villages and agricultural facilities."
    ),
    TechnologyCategory.DIGITAL_RECORDS: (
        "Digitized government records, agricultural databases, "
        "health records, and beneficiary registries."
    ),
    TechnologyCategory.REMOTE_SERVICES: (
        "Video-based consultation, telemedicine, and remote "
        "agricultural extension advisory services."
    ),
    TechnologyCategory.GIS: (
        "Geographic Information Systems for mapping, crop survey, "
        "land records, and infrastructure planning."
    ),
    TechnologyCategory.DIGITAL_MARKETPLACES: (
        "e-NAM (National Agriculture Market) and similar platforms "
        "connecting farmers directly to buyers."
    ),
    TechnologyCategory.COMMUNITY_RADIO: (
        "Local FM radio for government information dissemination, "
        "agricultural advisories, and community announcements."
    ),
    TechnologyCategory.AADHAAR_LINKED_SERVICES: (
        "Aadhaar-based beneficiary identification for scheme delivery, "
        "subsidy disbursal, and service access."
    ),
    TechnologyCategory.MOBILE_HEALTH: (
        "Mobile-based health surveys, vaccination tracking, "
        "and ASHA worker digital reporting platforms."
    ),
}


# ============================================================================
# HISTORICAL MECHANISM
# ============================================================================


@dataclass
class HistoricalMechanism:
    """
    Describes a historical intervention mechanism that may now be obsolete
    and identifies a modern equivalent.
    """

    mechanism_name: str

    description: str

    obsolescence_reason: str

    modern_equivalents: list[TechnologyCategory]

    modern_explanation: str

    # AI inference — not a documented fact
    claim_status: str = ClaimStatus.AI_INFERRED.value


# ============================================================================
# HISTORICAL → MODERN CATALOGUE
# ============================================================================
#
# This catalogue is deterministic and locally stored.
# Claims are AI_INFERRED — they represent plausible modernization
# directions, not documented policy outcomes.
# ============================================================================


HISTORICAL_MECHANISM_CATALOGUE: list[HistoricalMechanism] = [
    HistoricalMechanism(
        mechanism_name="Physical information center",
        description=(
            "Fixed government or panchayat office where beneficiaries "
            "physically visit to register, receive information, or collect benefits."
        ),
        obsolescence_reason=(
            "Physical centers require transport, operating hours compliance, "
            "and literacy. In remote tribal and hilly districts, travel to "
            "a fixed center creates significant access barriers."
        ),
        modern_equivalents=[
            TechnologyCategory.MOBILE_INTERNET,
            TechnologyCategory.DIGITAL_PAYMENTS,
            TechnologyCategory.AADHAAR_LINKED_SERVICES,
        ],
        modern_explanation=(
            "Mobile-first service delivery combined with Aadhaar-linked "
            "direct benefit transfer and USSD/IVR for feature-phone users "
            "can reach beneficiaries at village level without requiring "
            "physical travel."
        ),
    ),
    HistoricalMechanism(
        mechanism_name="Paper-based agricultural record keeping",
        description=(
            "Manual ledgers and paper registers for crop area, "
            "yield, input use, and farmer registration."
        ),
        obsolescence_reason=(
            "Paper records are difficult to aggregate, prone to loss, "
            "and cannot support real-time decision making or targeted "
            "scheme delivery."
        ),
        modern_equivalents=[
            TechnologyCategory.DIGITAL_RECORDS,
            TechnologyCategory.GIS,
        ],
        modern_explanation=(
            "Digital crop survey platforms (like Digital Crop Survey "
            "and e-Samrudhi) enable geo-tagged, real-time agricultural "
            "data collection accessible to state and district administration."
        ),
    ),
    HistoricalMechanism(
        mechanism_name="Physical agricultural extension visit",
        description=(
            "Block-level agricultural officers conducting periodic "
            "in-person farm visits to advise farmers on inputs and practices."
        ),
        obsolescence_reason=(
            "Physical visit frequency is limited by officer availability "
            "and travel constraints, especially in geographically dispersed districts."
        ),
        modern_equivalents=[
            TechnologyCategory.REMOTE_SERVICES,
            TechnologyCategory.MOBILE_INTERNET,
        ],
        modern_explanation=(
            "Remote video-based advisory services combined with mobile "
            "apps (Kisan Call Centre, digital platforms) can extend "
            "advisory reach to more farmers at lower cost per beneficiary."
        ),
    ),
    HistoricalMechanism(
        mechanism_name="Diesel-powered irrigation pump",
        description=(
            "Diesel pumps for agricultural irrigation, particularly "
            "for rabi season crop support."
        ),
        obsolescence_reason=(
            "Diesel pumps incur recurring fuel costs, create dependency "
            "on supply chains, and produce emissions. Solar pump costs "
            "have dropped significantly and PM-KUSUM scheme provides "
            "government subsidy."
        ),
        modern_equivalents=[
            TechnologyCategory.SOLAR_ENERGY,
        ],
        modern_explanation=(
            "PM-KUSUM scheme subsidizes solar-powered irrigation pumps. "
            "Solar pumps eliminate recurring fuel costs and are "
            "particularly suited to sunny, water-scarce districts."
        ),
    ),
    HistoricalMechanism(
        mechanism_name="Physical mandi / agricultural market",
        description=(
            "Traditional physical marketplace where farmers transport "
            "produce and sell through commission agents."
        ),
        obsolescence_reason=(
            "Physical mandis involve transport costs, commission "
            "agent intermediaries, and limited price discovery. "
            "Farmers in remote districts face significant disadvantage."
        ),
        modern_equivalents=[
            TechnologyCategory.DIGITAL_MARKETPLACES,
        ],
        modern_explanation=(
            "e-NAM (National Agriculture Market) enables online price "
            "discovery and reduce intermediary costs. Requires logistics "
            "infrastructure and internet connectivity to function effectively."
        ),
    ),
]


# ============================================================================
# LOOKUP FUNCTIONS
# ============================================================================


def get_sector_modernization_hints(
    sector: str,
    technology_used: list[str],
) -> list[HistoricalMechanism]:
    """
    Return applicable historical mechanism records for a given sector
    and technology context.

    Returns an empty list if no applicable mechanisms are found.
    Does not fabricate mechanisms.

    All returned records are tagged AI_INFERRED.
    """

    sector_lower = sector.lower()
    tech_lower = " ".join(technology_used).lower()

    applicable: list[HistoricalMechanism] = []

    for mechanism in HISTORICAL_MECHANISM_CATALOGUE:

        # Check sector relevance
        mechanism_name_lower = mechanism.mechanism_name.lower()

        if sector_lower == "agriculture":
            if any(
                kw in mechanism_name_lower
                for kw in [
                    "agricultural",
                    "irrigation",
                    "mandi",
                    "extension",
                ]
            ):
                applicable.append(mechanism)

        elif sector_lower == "education":
            if "information center" in mechanism_name_lower:
                applicable.append(mechanism)

        elif sector_lower in ("health", "livelihood"):
            if "information center" in mechanism_name_lower:
                applicable.append(mechanism)

    # Check if intervention already uses modern equivalent —
    # if so, do not flag historical mechanisms.
    if (
        "digital" in tech_lower
        or "portal" in tech_lower
        or "app" in tech_lower
        or "e-" in tech_lower
    ):
        # Intervention already modernized — filter to
        # paper-based / physical records only
        applicable = [
            m
            for m in applicable
            if "paper" in m.mechanism_name.lower()
            or "physical" in m.mechanism_name.lower()
        ]

    return applicable


def technology_description(
    category: TechnologyCategory,
) -> str:
    """Return description for a technology category."""

    return TECHNOLOGY_DESCRIPTIONS.get(
        category,
        "No description available.",
    )
