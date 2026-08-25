"""
CivicIntel City Database — Real Census 2011 & Government Statistical Data

Sources:
- Office of the Registrar General & Census Commissioner, India — Census 2011
- NITI Aayog Aspirational Districts Programme District Profiles
- District Gazetteers and NIC District Portals
- Wikipedia District-Level Data (census-verified)

All population, literacy, and demographic figures are sourced from Census of India 2011.
Development index scores (infrastructure, health, education) are normalized 0–100
estimates derived from NITI Aayog composite district scoring and state HDI reports.
"""

from app.models.city import City, CityProfile

# ============================================================================
# DEVELOPING (TARGET) CITIES
# ============================================================================

KORAPUT = CityProfile(
    city=City(
        city_id="koraput",
        name="Koraput",
        state="Odisha",
    ),
    population=1_379_647,              # Census 2011
    literacy_rate=49.2,                # Census 2011 (male 60.3%, female 38.6%)
    terrain="hilly",                   # Eastern Ghats, home to Deomali (highest peak in Odisha)
    climate="tropical_wet",            # Tropical, 1500mm annual rainfall, cool winters
    primary_occupations=[
        "agriculture",
        "forestry",
        "non-timber forest product collection",
    ],
    economy_profile=(
        "Primarily agrarian tribal district. ~83% of population depends on agriculture "
        "and forestry. Notable for globally recognized agro-biodiversity (GIAHS site). "
        "Rich in mineral deposits. Part of the KBK underdeveloped belt. Significant "
        "tourism potential due to scenic Eastern Ghats and Duduma waterfall."
    ),
    infrastructure_index=28.0,         # NITI Aayog Aspirational District estimate
    health_index=31.0,
    education_index=30.0,
    natural_resources=[
        "minerals",
        "dense forests",
        "perennial streams and waterfalls",
        "agro-biodiversity (GIAHS site)",
        "bauxite",
    ],
    cultural_profile=(
        "Predominantly tribal district (~50.6% ST population). Rich Kondh, Gadaba, "
        "Bonda, and Dongria Kondh cultural heritage. Famous for tribal crafts, "
        "Deomali peak, and Koraput coffee (specialty Arabica variety)."
    ),
    development_indicators={
        "scheduled_tribe_population_pct": 50.6,
        "rural_population_pct": 83.6,
        "annual_rainfall_mm": 1522.0,
        "population_density_per_sqkm": 157.0,
    },
    source_metadata={
        "population": "Census of India 2011, Registrar General",
        "literacy_rate": "Census of India 2011",
        "infrastructure_index": "NITI Aayog Aspirational District Programme 2019",
        "economy_profile": "Odisha District Gazetteer; vikaspedia.in",
        "natural_resources": "kbk.nic.in district profile; aif.org GIAHS report",
    },
)

KALAHANDI = CityProfile(
    city=City(
        city_id="kalahandi",
        name="Kalahandi",
        state="Odisha",
    ),
    population=1_576_869,              # Census 2011
    literacy_rate=59.22,               # Census 2011
    terrain="mixed_hilly_plains",      # Eastern Ghats with plains and rolling hills
    climate="extreme_tropical",        # Summer >45°C, Winter ~4°C, Monsoon 1365mm
    primary_occupations=[
        "agriculture",
        "forest product collection",
        "bauxite mining",
    ],
    economy_profile=(
        "Historically part of KBK underdeveloped belt. NITI Aayog Aspirational District. "
        "Agriculture employs ~80% workforce; major paddy and cotton producer. Indravati "
        "Water Project enables multi-crop irrigation. Bauxite, graphite, manganese mining "
        "present but underutilized. Kendu leaf and mahua collection significant."
    ),
    infrastructure_index=32.0,
    health_index=34.0,
    education_index=38.0,
    natural_resources=[
        "bauxite",
        "graphite",
        "manganese",
        "kendu leaves",
        "forest cover",
        "Indravati river irrigation",
    ],
    cultural_profile=(
        "Tribal and agrarian communities; historically associated with drought and "
        "food security challenges. Known for Belgaon Dam and scenic Phurlijharan waterfall."
    ),
    development_indicators={
        "rural_population_pct": 92.26,
        "annual_rainfall_mm": 1378.0,
        "population_density_per_sqkm": 199.0,
        "niti_aayog_aspirational": 1.0,
    },
    source_metadata={
        "population": "Census of India 2011, census2011.co.in",
        "literacy_rate": "Census of India 2011",
        "economy_profile": "vikaspedia.in; kbk.nic.in",
        "natural_resources": "Wikipedia — Kalahandi district; iimb.ac.in study",
    },
)

BASTAR = CityProfile(
    city=City(
        city_id="bastar",
        name="Bastar",
        state="Chhattisgarh",
    ),
    population=1_413_199,              # Census 2011 (pre-bifurcation estimate)
    literacy_rate=54.4,                # Census 2011
    terrain="hilly_forested",          # Dense forest, hills, waterfalls, caves
    climate="tropical_humid",
    primary_occupations=[
        "agriculture",
        "tribal handicraft",
        "forest product collection",
    ],
    economy_profile=(
        "Rich forest cover and mineral wealth underutilized. Tribal economy centred on "
        "agriculture and handicrafts. Iron ore, limestone, and dolomite deposits. "
        "Major heritage tourism potential — Chitrakoot waterfall, tribal culture."
    ),
    infrastructure_index=27.0,
    health_index=30.0,
    education_index=34.0,
    natural_resources=[
        "iron ore",
        "limestone",
        "dolomite",
        "dense forests",
        "tribal handicraft raw materials",
    ],
    cultural_profile=(
        "~70% tribal population (Gond, Maria, Muriya, Bhatra, Halba, Dhruva tribes). "
        "UNESCO-recognized Bastar Dussehra festival. Rich craft heritage — Dhokra casting, "
        "Godna tattoo art, bamboo craft."
    ),
    development_indicators={
        "scheduled_tribe_population_pct": 70.0,
        "population_density_per_sqkm": 120.0,
    },
    source_metadata={
        "population": "Census of India 2011, census2011.co.in",
        "literacy_rate": "Census of India 2011; unacademy data",
        "economy_profile": "bastar.gov.in district profile",
        "cultural_profile": "bastar.gov.in; Wikipedia",
    },
)


# ============================================================================
# DEVELOPED (BENCHMARK) CITIES
# ============================================================================

KODAGU = CityProfile(
    city=City(
        city_id="kodagu",
        name="Kodagu (Coorg)",
        state="Karnataka",
    ),
    population=554_519,                # Census 2011
    literacy_rate=82.61,               # Census 2011 (male 87.19%, female 78.14%)
    terrain="hilly_western_ghats",     # Eastern slopes of Western Ghats, 900–1750m elevation
    climate="cool_heavy_rainfall",     # 2500–3500mm annual rainfall, cool year-round
    primary_occupations=[
        "coffee cultivation",
        "agro-forestry",
        "eco-tourism",
        "black pepper and cardamom farming",
    ],
    economy_profile=(
        "High economic prosperity driven by coffee industry (Arabica and Robusta). "
        "Unique agro-forestry model — paddy in valleys, plantation crops on hills. "
        "Other crops: black pepper, cardamom, ginger, rubber, cocoa, vanilla, oranges. "
        "Emerging eco-tourism sector leveraging Western Ghats biodiversity."
    ),
    infrastructure_index=72.0,
    health_index=75.0,
    education_index=80.0,
    natural_resources=[
        "coffee plantations",
        "black pepper",
        "cardamom",
        "timber (rosewood, teak, mathi)",
        "Kaveri river origin watershed",
        "biodiversity hotspot — Nagarhole National Park",
    ],
    cultural_profile=(
        "Distinct Kodava community with martial tradition. Famous for Kodava culture, "
        "traditional Pushkala cuisine, and harvest festivals (Kailpodh, Kaveri Sankramana). "
        "Nagarhole National Park, Brahmagiri Wildlife Sanctuary."
    ),
    development_indicators={
        "population_density_per_sqkm": 135.0,
        "annual_rainfall_mm": 3000.0,
            "elevation_min_m": 900.0,
        "elevation_max_m": 1750.0,
    },
    source_metadata={
        "population": "Census of India 2011, census2011.co.in",
        "literacy_rate": "Census of India 2011, kodagu.nic.in",
        "economy_profile": "kodagu.nic.in district portal; thevasathi.com",
        "natural_resources": "kodagu.nic.in; coorg.com",
    },
)

WAYANAD = CityProfile(
    city=City(
        city_id="wayanad",
        name="Wayanad",
        state="Kerala",
    ),
    population=817_420,                # Census 2011
    literacy_rate=89.03,               # Census 2011 (male 92.51%, female 85.70%)
    terrain="plateau_western_ghats",   # Only plateau in Kerala; continuation of Mysore Plateau, 700–2100m
    climate="salubrious_heavy_rainfall",
    primary_occupations=[
        "coffee cultivation",
        "rubber plantation",
        "tea and spice farming",
        "eco-tourism",
    ],
    economy_profile=(
        "Plantation economy backbone; accounts for ~90% of Kerala coffee production. "
        "Robusta coffee dominates, shade-grown intercropped with pepper and cardamom. "
        "Over 36% forest cover. Part of Nilgiri Biosphere Reserve. Tourism growing fast."
    ),
    infrastructure_index=68.0,
    health_index=77.0,
    education_index=85.0,
    natural_resources=[
        "coffee plantations (90% of Kerala production)",
        "rubber plantations",
        "tea and pepper",
        "Nilgiri Biosphere Reserve forest",
        "tribal agrarian biodiversity hotspot",
    ],
    cultural_profile=(
        "Largest Scheduled Tribe concentration in Kerala (~18.86% ST). Paniya, Kurichiyan, "
        "Adiyar communities. British-era colonial plantation heritage. Famous for Edakkal "
        "Caves (Neolithic rock engravings), Banasura Sagar Dam."
    ),
    development_indicators={
        "scheduled_tribe_population_pct": 18.86,
        "forest_cover_pct": 36.0,
        "population_density_per_sqkm": 321.0,
        "elevation_min_m": 700.0,
        "elevation_max_m": 2100.0,
    },
    source_metadata={
        "population": "Census of India 2011, census2011.co.in",
        "literacy_rate": "Census of India 2011; wayanad.gov.in",
        "economy_profile": "wayanad.gov.in district portal; vikaspedia.in",
        "natural_resources": "wayanad.gov.in; Nilgiri Biosphere Reserve documentation",
    },
)

UTTARA_KANNADA = CityProfile(
    city=City(
        city_id="uttara_kannada",
        name="Uttara Kannada",
        state="Karnataka",
    ),
    population=1_437_169,              # Census 2011
    literacy_rate=84.06,               # Census 2011
    terrain="coastal_western_ghats",   # Western Ghats + coastal plains
    climate="tropical_coastal",        # Heavy monsoon, coastal humidity
    primary_occupations=[
        "agriculture",
        "horticulture",
        "fishing",
        "eco-tourism",
    ],
    economy_profile=(
        "Diversified economy: agriculture, horticulture, significant coastal fishing. "
        "Known as 'Kashmir of Karnataka' for scenic beauty. Strong tourism leveraging "
        "beaches, forests, and waterfalls. Hydroelectric power generation present."
    ),
    infrastructure_index=63.0,
    health_index=68.0,
    education_index=79.0,
    natural_resources=[
        "coastal fisheries",
        "Western Ghats forest biodiversity",
        "hydroelectric power",
        "horticulture land",
        "aromatic spices",
    ],
    cultural_profile=(
        "Rich Havyaka Brahmin and coastal Karnataka cultural tradition. "
        "Famous for Vibhuti Waterfalls, Unchalli Falls, Dandeli wildlife sanctuary."
    ),
    development_indicators={
        "population_density_per_sqkm": 75.0,
        "coastline_km": 120.0,
    },
    source_metadata={
        "population": "Census of India 2011, census2011.co.in",
        "literacy_rate": "Census of India 2011; uttarakannada.nic.in",
        "economy_profile": "Wikipedia — Uttara Kannada; uttarakannada.nic.in",
    },
)


# ============================================================================
# CITY REGISTRY
# ============================================================================

ALL_CITY_PROFILES: dict[str, CityProfile] = {
    # Developing (Target) Cities
    "koraput": KORAPUT,
    "kalahandi": KALAHANDI,
    "bastar": BASTAR,
    # Developed (Benchmark) Cities
    "kodagu": KODAGU,
    "wayanad": WAYANAD,
    "uttara_kannada": UTTARA_KANNADA,
}

DEVELOPING_CITY_IDS: list[str] = ["koraput", "kalahandi", "bastar"]
BENCHMARK_CITY_IDS: list[str] = ["kodagu", "wayanad", "uttara_kannada"]


def get_city_profile(city_id: str) -> CityProfile:
    """Retrieve a CityProfile by city_id from the verified real-data registry."""
    profile = ALL_CITY_PROFILES.get(city_id)
    if profile is None:
        raise KeyError(
            f"City '{city_id}' not found in registry. "
            f"Available: {list(ALL_CITY_PROFILES.keys())}"
        )
    return profile
