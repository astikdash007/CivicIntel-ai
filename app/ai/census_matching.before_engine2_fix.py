from __future__ import annotations

import re


def normalize_name(value: str) -> str:
    if value is None:
        return ""

    value = str(value).lower().strip()

    value = value.replace("&", " and ")

    value = re.sub(r"[().,'’]", " ", value)

    value = re.sub(r"[-_/]", " ", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


STATE_ALIASES = {
    "nct of delhi": "delhi",
}


DISTRICT_ALIASES = {
    ("jammu and kashmir", "baramula"): "baramulla",
    ("jammu and kashmir", "badgam"): "budgam",
    ("jammu and kashmir", "shupiyan"): "shopian",
    ("jammu and kashmir", "punch"): "poonch",
    ("andaman and nicobar islands", "south andamans"):
        "south andaman",
    ("west bengal", "maldah"): "malda",
    ("chhattisgarh", "dantewada"):
        "dakshin bastar dantewada",
    ("lakshadweep", "lakshadweep district"):
        "lakshadweep",
    ("ladakh", "leh"): "leh ladakh",
}


def normalized_state(value: str) -> str:
    value = normalize_name(value)

    return STATE_ALIASES.get(
        value,
        value,
    )


def normalized_district(
    state: str,
    district: str,
) -> str:

    state = normalized_state(state)

    district = normalize_name(district)

    return DISTRICT_ALIASES.get(
        (state, district),
        district,
    )