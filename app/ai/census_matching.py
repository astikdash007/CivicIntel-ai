from __future__ import annotations

import re
from dataclasses import dataclass


def normalize_name(value: str | None) -> str:
    """Conservative normalization for state/district names."""

    if value is None:
        return ""

    text = str(value).lower().strip()

    if not text:
        return ""

    text = text.replace("&", " and ")
    text = text.replace("’", "'")

    # Normalize common separators.
    text = re.sub(r"[-_/]", " ", text)

    # Remove punctuation.
    text = re.sub(r"[().,'\"]", " ", text)

    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# State aliases
# ---------------------------------------------------------------------------

STATE_ALIASES: dict[str, str] = {
    "nct of delhi": "delhi",
    "nct delhi": "delhi",
}


def normalized_state(value: str | None) -> str:
    value = normalize_name(value)

    return STATE_ALIASES.get(
        value,
        value,
    )


# ---------------------------------------------------------------------------
# Current/development-name aliases
#
# These aliases are used to reconcile known naming variants.
# They DO NOT imply geographic equivalence beyond the documented naming
# relationship.
# ---------------------------------------------------------------------------

DISTRICT_ALIASES: dict[tuple[str, str], str] = {
    # Jammu & Kashmir
    ("jammu and kashmir", "baramula"): "baramulla",
    ("jammu and kashmir", "badgam"): "budgam",
    ("jammu and kashmir", "shupiyan"): "shopian",
    ("jammu and kashmir", "punch"): "poonch",
    ("jammu and kashmir", "bandipore"): "bandipora",

    # Andaman & Nicobar
    ("andaman and nicobar islands", "south andaman"): "south andamans",

    # Chhattisgarh
    ("chhattisgarh", "dantewada"): "dakshin bastar dantewada",

    # West Bengal
    ("west bengal", "maldah"): "malda",

    # Sikkim
    ("sikkim", "gyalshing west sikkim"): "gyalshing",

    # Telangana
    (
        "telangana",
        "jayashankar bhupalpally",
    ): "jayashankar bhupalapally",

    # Delhi
    ("delhi", "central delhi"): "central",

    # Lakshadweep
    (
        "lakshadweep",
        "lakshadweep district",
    ): "lakshadweep district",
}


def normalized_district(
    state: str | None,
    district: str | None,
) -> str:
    """Return canonical normalized district name."""

    state_key = normalized_state(state)
    district_key = normalize_name(district)

    return DISTRICT_ALIASES.get(
        (state_key, district_key),
        district_key,
    )


# ---------------------------------------------------------------------------
# Historical Census aliases
#
# These are ONLY explicit name relationships supported by the available
# source files. Numeric district codes are deliberately NOT used because
# current district codes and 2011 Census district codes do not form a safe
# identity key.
# ---------------------------------------------------------------------------

HISTORICAL_DISTRICT_ALIASES: dict[
    tuple[str, str],
    str,
] = {
    # Haryana:
    # Current Nuh was historically represented as Mewat in Census 2011.
    (
        "haryana",
        "nuh",
    ): "mewat",

    (
        "haryana",
        "nuh mewat",
    ): "mewat",

    # Jammu & Kashmir
    (
        "jammu and kashmir",
        "bandipora",
    ): "bandipore",

    (
        "jammu and kashmir",
        "baramulla",
    ): "baramula",

    (
        "jammu and kashmir",
        "budgam",
    ): "badgam",

    (
        "jammu and kashmir",
        "poonch",
    ): "punch",

    (
        "jammu and kashmir",
        "shopian",
    ): "shupiyan",

    # West Bengal
    (
        "west bengal",
        "maldah",
    ): "malda",

    # Andaman & Nicobar
    (
        "andaman and nicobar islands",
        "south andaman",
    ): "south andamans",

    # Chhattisgarh
    (
        "chhattisgarh",
        "dantewada",
    ): "dakshin bastar dantewada",

    # Sikkim
    (
        "sikkim",
        "gyalshing",
    ): "gyalshing",

    # Lakshadweep
    (
        "lakshadweep",
        "lakshadweep",
    ): "lakshadweep district",
}


def historical_district_name(
    state: str | None,
    district: str | None,
) -> str:
    """
    Return the explicit historical 2011 Census name where known.

    If no explicit historical alias exists, return the normalized current
    district name.
    """

    state_key = normalized_state(state)
    district_key = normalize_name(district)

    return HISTORICAL_DISTRICT_ALIASES.get(
        (state_key, district_key),
        district_key,
    )


# ---------------------------------------------------------------------------
# Match result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HistoricalMatch:
    """Explain how a current district was linked to historical data."""

    state: str
    current_district: str
    historical_district: str
    status: str
    method: str


def resolve_historical_match(
    state: str | None,
    district: str | None,
    available_historical_names: set[str],
) -> HistoricalMatch:
    """
    Resolve a current district against normalized historical names.

    Matching order:

    1. Exact normalized current name.
    2. Explicit historical alias.
    3. Unresolved.

    Numeric district codes are deliberately excluded.
    """

    state_key = normalized_state(state)
    current_key = normalize_name(district)

    if not state_key or not current_key:
        return HistoricalMatch(
            state=state_key,
            current_district=current_key,
            historical_district="",
            status="NO_HISTORICAL_MATCH",
            method="INVALID_IDENTITY",
        )

    # Exact current normalized name.
    if current_key in available_historical_names:
        return HistoricalMatch(
            state=state_key,
            current_district=current_key,
            historical_district=current_key,
            status="DIRECT_HISTORICAL_MATCH",
            method="NORMALIZED_NAME",
        )

    # Explicit historical lineage/name relationship.
    historical_key = historical_district_name(
        state_key,
        current_key,
    )

    if historical_key in available_historical_names:
        return HistoricalMatch(
            state=state_key,
            current_district=current_key,
            historical_district=historical_key,
            status="RECONSTRUCTED_HISTORICAL",
            method="EXPLICIT_HISTORICAL_ALIAS",
        )

    return HistoricalMatch(
        state=state_key,
        current_district=current_key,
        historical_district="",
        status="NO_HISTORICAL_MATCH",
        method="UNRESOLVED",
    )