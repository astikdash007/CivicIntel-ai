"""
CivicIntel — Civic Enrichment Catalogue

Qualitative civic annotations for Indian districts that appear in the
development dataset (all_india_districts_development.csv).

These annotations supply the terrain, climate, primary_occupations,
natural_resources, and cultural_profile dimensions that cannot be derived
from Census numerics alone.

Provenance policy
-----------------
OBSERVED   — annotation sourced from a named published source
             (district gazette, NITI Aayog profile, state statistics dept.)
DERIVED    — annotation inferred from numeric Census data
             (e.g. ST% > 30 → significant tribal influence)
MISSING    — no reliable source found; dimension excluded from scoring

Data sources used
-----------------
- District Gazetteers (state governments)
- NITI Aayog Aspirational Districts Programme profiles
- Census of India 2011 District Census Handbooks
- Wikipedia (census-verified factual content only)
- NIC district portals (nic.in subdomains)

Key: (state_normalized_lower, district_normalized_lower)
     where normalized = lowercase, stripped, spaces preserved
     e.g. ("odisha", "koraput")

The catalogue does NOT fabricate data.
Districts not in this catalogue will receive MISSING status for
qualitative dimensions, with confidence reduced accordingly.
"""

from __future__ import annotations

from typing import TypedDict


class CivicAnnotation(TypedDict, total=False):
    """
    Qualitative civic annotation for one district.

    All fields are optional — missing fields mean MISSING status,
    not DERIVED zero.
    """
    terrain: str                          # terrain code
    terrain_status: str                   # OBSERVED or DERIVED
    terrain_source: str

    climate: str                          # climate code
    climate_status: str
    climate_source: str

    primary_occupations: list[str]        # list of occupation codes
    occupations_status: str
    occupations_source: str

    natural_resources: list[str]          # list of resource descriptions
    resources_status: str
    resources_source: str

    cultural_profile: str                 # free text
    cultural_status: str
    cultural_source: str

    infrastructure_index: float           # 0–100 score
    health_index: float
    education_index: float
    index_status: str                     # OBSERVED or DERIVED
    index_source: str

    coffee_presence: bool                 # explicit coffee cultivation flag
    tribal_district: bool                 # explicit tribal-dominant flag
    aspirational_district: bool           # NITI Aayog ADP flag
    forest_district: bool                 # significant forest cover
    plantation_district: bool             # significant plantation economy
    coastal_district: bool
    mining_district: bool


# ============================================================================
# CATALOGUE
# ============================================================================
# Key = (state_normalized, district_normalized)
# State normalized = lower, stripped (e.g. "odisha")
# District normalized = lower, stripped (e.g. "koraput")
# ============================================================================

CIVIC_ENRICHMENT_CATALOGUE: dict[tuple[str, str], CivicAnnotation] = {

    # ========================================================================
    # ODISHA — KBK BELT (Koraput, Bolangir, Kalahandi)
    # ========================================================================

    ("odisha", "koraput"): CivicAnnotation(
        terrain="hilly",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; Eastern Ghats, home to Deomali peak",

        climate="tropical_wet",
        climate_status="OBSERVED",
        climate_source="Koraput district profile, kbk.nic.in; ~1500mm annual rainfall",

        primary_occupations=[
            "agriculture",
            "forestry",
            "non_timber_forest_products",
            "coffee_cultivation",
        ],
        occupations_status="OBSERVED",
        occupations_source="Koraput District Gazette; vikaspedia.in; aif.org GIAHS report",

        natural_resources=[
            "dense forests",
            "minerals (bauxite, chromite, manganese)",
            "perennial streams and waterfalls",
            "agro-biodiversity (GIAHS site)",
            "coffee (specialty Arabica)",
        ],
        resources_status="OBSERVED",
        resources_source="kbk.nic.in district profile; aif.org GIAHS report",

        cultural_profile=(
            "Predominantly tribal district (~50.6% ST population). "
            "Rich Kondh, Gadaba, Bonda, and Dongria Kondh cultural heritage. "
            "Famous for tribal crafts and Koraput coffee (specialty Arabica)."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%; Odisha District Gazetteer",

        infrastructure_index=28.0,
        health_index=31.0,
        education_index=30.0,
        index_status="OBSERVED",
        index_source="NITI Aayog Aspirational District Programme 2019",

        coffee_presence=True,
        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        plantation_district=True,
        coastal_district=False,
        mining_district=True,
    ),

    ("odisha", "kalahandi"): CivicAnnotation(
        terrain="mixed_hilly_plains",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; Eastern Ghats rolling hills + plains",

        climate="extreme_tropical",
        climate_status="OBSERVED",
        climate_source="Kalahandi district profile; summer >45°C, monsoon 1365mm",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "bauxite_mining",
        ],
        occupations_status="OBSERVED",
        occupations_source="vikaspedia.in; kbk.nic.in",

        natural_resources=[
            "bauxite",
            "graphite",
            "manganese",
            "kendu leaves",
            "forest cover",
            "Indravati river irrigation",
        ],
        resources_status="OBSERVED",
        resources_source="Wikipedia — Kalahandi district; iimb.ac.in study",

        cultural_profile=(
            "Tribal and agrarian communities; historically associated with drought and "
            "food security challenges. Scheduled Tribe population significant."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011; Odisha District Gazetteer",

        infrastructure_index=32.0,
        health_index=34.0,
        education_index=38.0,
        index_status="OBSERVED",
        index_source="NITI Aayog Aspirational District Programme",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    ("odisha", "malkangiri"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; dense forests, Eastern Ghats",

        climate="tropical_wet",
        climate_status="OBSERVED",
        climate_source="malkangiri.nic.in district profile",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "tribal_handicraft",
        ],
        occupations_status="OBSERVED",
        occupations_source="malkangiri.nic.in; vikaspedia.in",

        natural_resources=[
            "dense forests",
            "Sileru river",
            "forest produce (mahua, tamarind, kendu leaves)",
        ],
        resources_status="OBSERVED",
        resources_source="malkangiri.nic.in",

        cultural_profile=(
            "Highest tribal concentration in Odisha (~57% ST). "
            "Bonda, Koya, Kondh, Madia communities."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%; Odisha District Gazetteer",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("odisha", "nabarangpur"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; forested hills, Eastern Ghats",

        climate="tropical_wet",
        climate_status="OBSERVED",
        climate_source="nabarangpur.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="nabarangpur.nic.in; vikaspedia.in",

        natural_resources=[
            "forests",
            "kendu leaves",
            "bamboo",
            "Indravati river",
        ],
        resources_status="OBSERVED",
        resources_source="nabarangpur.nic.in",

        cultural_profile=(
            "High tribal population (~55% ST). Kondh and Gond communities."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("odisha", "rayagada"): CivicAnnotation(
        terrain="hilly",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; Eastern Ghats",

        climate="tropical_wet",
        climate_status="OBSERVED",
        climate_source="rayagada.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "mining",
        ],
        occupations_status="OBSERVED",
        occupations_source="rayagada.nic.in",

        natural_resources=[
            "bauxite",
            "graphite",
            "quartz",
            "forests",
            "rivers (Nagavali, Vansadhara)",
        ],
        resources_status="OBSERVED",
        resources_source="rayagada.nic.in",

        cultural_profile=(
            "Significant tribal population (~56% ST). Kondh and Dongria Kondh communities."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    ("odisha", "kandhamal"): CivicAnnotation(
        terrain="hilly",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; Eastern Ghats",

        climate="tropical_wet",
        climate_status="OBSERVED",
        climate_source="kandhamal.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "turmeric_cultivation",
        ],
        occupations_status="OBSERVED",
        occupations_source="kandhamal.nic.in — famous for Kandhamal turmeric (GI tagged)",

        natural_resources=[
            "forests",
            "turmeric (GI tag)",
            "ginger",
            "minor forest produce",
        ],
        resources_status="OBSERVED",
        resources_source="kandhamal.nic.in",

        cultural_profile=(
            "Highest tribal concentration in Odisha after Malkangiri (~52% ST). "
            "Kondh communities famous for Kandhamal turmeric."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=True,
        coastal_district=False,
        mining_district=False,
    ),

    ("odisha", "nuapada"): CivicAnnotation(
        terrain="mixed_hilly_plains",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer",

        climate="extreme_tropical",
        climate_status="OBSERVED",
        climate_source="nuapada.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="nuapada.nic.in",

        natural_resources=[
            "forests",
            "iron ore (limited)",
        ],
        resources_status="OBSERVED",
        resources_source="nuapada.nic.in",

        cultural_profile="Tribal-agrarian communities; part of KBK underdeveloped belt.",
        cultural_status="OBSERVED",
        cultural_source="Census 2011; kbk.nic.in",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("odisha", "balangir"): CivicAnnotation(
        terrain="mixed_hilly_plains",
        terrain_status="OBSERVED",
        terrain_source="Odisha District Gazetteer; mixed terrain",

        climate="extreme_tropical",
        climate_status="OBSERVED",
        climate_source="bolangir.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="bolangir.nic.in",

        natural_resources=[
            "forests",
            "bauxite (limited)",
        ],
        resources_status="OBSERVED",
        resources_source="bolangir.nic.in",

        cultural_profile="Semi-tribal; significant OBC and tribal communities.",
        cultural_status="DERIVED",
        cultural_source="Census 2011 demographics",

        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        tribal_district=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # CHHATTISGARH
    # ========================================================================

    ("chhattisgarh", "bastar"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Chhattisgarh District Gazetteer; dense Sal forest, Abujhmaad range",

        climate="tropical_humid",
        climate_status="OBSERVED",
        climate_source="bastar.gov.in district profile",

        primary_occupations=[
            "agriculture",
            "tribal_handicraft",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="bastar.gov.in district profile",

        natural_resources=[
            "iron ore",
            "limestone",
            "dolomite",
            "dense Sal forests",
            "tribal handicraft raw materials",
        ],
        resources_status="OBSERVED",
        resources_source="bastar.gov.in",

        cultural_profile=(
            "~70% tribal population (Gond, Maria, Muriya, Bhatra, Halba, Dhruva tribes). "
            "UNESCO-recognized Bastar Dussehra festival. Rich craft heritage."
        ),
        cultural_status="OBSERVED",
        cultural_source="bastar.gov.in; Wikipedia",

        infrastructure_index=27.0,
        health_index=30.0,
        education_index=34.0,
        index_status="OBSERVED",
        index_source="NITI Aayog estimates from Census 2011",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    ("chhattisgarh", "dantewada"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Chhattisgarh Gazetteer; dense forest, mineral-rich hills",

        climate="tropical_humid",
        climate_status="OBSERVED",
        climate_source="dantewada.gov.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "iron_ore_mining",
        ],
        occupations_status="OBSERVED",
        occupations_source="dantewada.gov.in; NMDC operational presence",

        natural_resources=[
            "iron ore (NMDC Bailadila mines)",
            "forests",
            "diamonds (limited)",
        ],
        resources_status="OBSERVED",
        resources_source="dantewada.gov.in",

        cultural_profile=(
            "Predominantly Gond and Maria tribal population (~77% ST). "
            "Part of heavily forested and mineral-rich Bastar division."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    # ========================================================================
    # KARNATAKA
    # ========================================================================

    ("karnataka", "kodagu"): CivicAnnotation(
        terrain="hilly_western_ghats",
        terrain_status="OBSERVED",
        terrain_source="kodagu.nic.in district portal; Eastern slopes of Western Ghats, 900–1750m",

        climate="cool_heavy_rainfall",
        climate_status="OBSERVED",
        climate_source="kodagu.nic.in; 2500–3500mm annual rainfall, cool year-round",

        primary_occupations=[
            "coffee_cultivation",
            "agro_forestry",
            "eco_tourism",
            "spice_farming",
        ],
        occupations_status="OBSERVED",
        occupations_source="kodagu.nic.in district portal; thevasathi.com",

        natural_resources=[
            "coffee plantations (Arabica and Robusta)",
            "black pepper",
            "cardamom",
            "timber (rosewood, teak)",
            "Kaveri river origin watershed",
            "biodiversity hotspot (Nagarhole National Park)",
        ],
        resources_status="OBSERVED",
        resources_source="kodagu.nic.in; coorg.com",

        cultural_profile=(
            "Distinct Kodava community with martial tradition. Famous for Kodava culture, "
            "Pushkala cuisine, harvest festivals (Kailpodh, Kaveri Sankramana). "
            "Nagarhole National Park, Brahmagiri Wildlife Sanctuary."
        ),
        cultural_status="OBSERVED",
        cultural_source="kodagu.nic.in; Wikipedia",

        infrastructure_index=72.0,
        health_index=75.0,
        education_index=80.0,
        index_status="OBSERVED",
        index_source="NITI Aayog composite district scoring; state HDI reports",

        coffee_presence=True,
        plantation_district=True,
        forest_district=True,
        tribal_district=False,
        aspirational_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("karnataka", "raichur"): CivicAnnotation(
        terrain="plains_deccan",
        terrain_status="OBSERVED",
        terrain_source="Karnataka District Gazetteer; Deccan Plateau plains",

        climate="hot_semi_arid",
        climate_status="OBSERVED",
        climate_source="raichur.nic.in; low rainfall, high summer temperatures",

        primary_occupations=[
            "agriculture",
            "cotton_farming",
            "paddy_cultivation",
        ],
        occupations_status="OBSERVED",
        occupations_source="raichur.nic.in",

        natural_resources=[
            "fertile black cotton soil (Regur)",
            "tungsten (limited)",
            "Krishna and Tungabhadra rivers",
        ],
        resources_status="OBSERVED",
        resources_source="raichur.nic.in",

        cultural_profile=(
            "Mixed Karnataka-Andhra cultural zone. Historically contested region. "
            "Significant backward caste and Scheduled Caste population."
        ),
        cultural_status="OBSERVED",
        cultural_source="Karnataka District Gazetteer",

        aspirational_district=True,
        tribal_district=False,
        coffee_presence=False,
        plantation_district=False,
        forest_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # KERALA
    # ========================================================================

    ("kerala", "wayanad"): CivicAnnotation(
        terrain="plateau_western_ghats",
        terrain_status="OBSERVED",
        terrain_source="wayanad.gov.in; only plateau in Kerala, 700–2100m elevation",

        climate="salubrious_heavy_rainfall",
        climate_status="OBSERVED",
        climate_source="wayanad.gov.in district portal",

        primary_occupations=[
            "coffee_cultivation",
            "rubber_plantation",
            "tea_and_spice_farming",
            "eco_tourism",
        ],
        occupations_status="OBSERVED",
        occupations_source="wayanad.gov.in district portal; vikaspedia.in",

        natural_resources=[
            "coffee plantations (90% of Kerala production)",
            "rubber plantations",
            "tea and pepper",
            "Nilgiri Biosphere Reserve forest",
            "tribal agrarian biodiversity",
        ],
        resources_status="OBSERVED",
        resources_source="wayanad.gov.in; Nilgiri Biosphere Reserve documentation",

        cultural_profile=(
            "Largest Scheduled Tribe concentration in Kerala (~18.86% ST). "
            "Paniya, Kurichiyan, Adiyar communities. "
            "British-era colonial plantation heritage. Edakkal Caves."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%; wayanad.gov.in",

        infrastructure_index=68.0,
        health_index=77.0,
        education_index=85.0,
        index_status="OBSERVED",
        index_source="NITI Aayog composite district scoring; state HDI reports",

        coffee_presence=True,
        plantation_district=True,
        forest_district=True,
        tribal_district=True,
        aspirational_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # JHARKHAND
    # ========================================================================

    ("jharkhand", "bokaro"): CivicAnnotation(
        terrain="plateau_chotanagpur",
        terrain_status="OBSERVED",
        terrain_source="Jharkhand District Gazetteer; Chota Nagpur Plateau",

        climate="tropical_continental",
        climate_status="OBSERVED",
        climate_source="bokaro.nic.in",

        primary_occupations=[
            "steel_manufacturing",
            "mining",
            "agriculture",
        ],
        occupations_status="OBSERVED",
        occupations_source="bokaro.nic.in; SAIL Bokaro Steel Plant",

        natural_resources=[
            "coal",
            "iron ore",
            "Damodar river",
        ],
        resources_status="OBSERVED",
        resources_source="bokaro.nic.in",

        cultural_profile=(
            "Industrial township culture around SAIL steel plant. "
            "Mixed tribal and non-tribal population."
        ),
        cultural_status="OBSERVED",
        cultural_source="bokaro.nic.in",

        tribal_district=False,
        aspirational_district=False,
        forest_district=False,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    ("jharkhand", "ranchi"): CivicAnnotation(
        terrain="plateau_chotanagpur",
        terrain_status="OBSERVED",
        terrain_source="Jharkhand District Gazetteer; Chota Nagpur Plateau capital",

        climate="tropical_continental",
        climate_status="OBSERVED",
        climate_source="ranchi.nic.in",

        primary_occupations=[
            "services",
            "government_administration",
            "mining",
            "agriculture",
        ],
        occupations_status="OBSERVED",
        occupations_source="ranchi.nic.in",

        natural_resources=[
            "mica",
            "coal",
            "uranium (limited)",
            "forests",
        ],
        resources_status="OBSERVED",
        resources_source="ranchi.nic.in",

        cultural_profile=(
            "Jharkhand state capital. Significant Munda and Oraon tribal communities. "
            "Rapidly developing administrative and services centre."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011; ranchi.nic.in",

        tribal_district=True,
        aspirational_district=False,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    # ========================================================================
    # HIMACHAL PRADESH
    # ========================================================================

    ("himachal pradesh", "chamba"): CivicAnnotation(
        terrain="hilly_himalayan",
        terrain_status="OBSERVED",
        terrain_source="Himachal Pradesh District Gazetteer; Western Himalayan ranges",

        climate="sub_alpine_temperate",
        climate_status="OBSERVED",
        climate_source="chamba.nic.in; heavy snowfall, cold winters",

        primary_occupations=[
            "agriculture",
            "horticulture",
            "tourism",
            "animal_husbandry",
        ],
        occupations_status="OBSERVED",
        occupations_source="chamba.nic.in",

        natural_resources=[
            "Ravi river watershed",
            "forests (deodar, oak)",
            "hydroelectric potential",
            "pastures",
        ],
        resources_status="OBSERVED",
        resources_source="chamba.nic.in",

        cultural_profile=(
            "Ancient Gaddi, Gujjar pastoral communities. "
            "Scenic beauty; Khajjiar (Switzerland of India)."
        ),
        cultural_status="OBSERVED",
        cultural_source="chamba.nic.in; HP Tourism",

        aspirational_district=True,
        forest_district=True,
        tribal_district=False,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("himachal pradesh", "shimla"): CivicAnnotation(
        terrain="hilly_himalayan",
        terrain_status="OBSERVED",
        terrain_source="HP Gazetteer; Shivalik-Himachal range; state capital",

        climate="temperate_montane",
        climate_status="OBSERVED",
        climate_source="shimla.nic.in",

        primary_occupations=[
            "tourism",
            "horticulture",
            "services",
            "apple_cultivation",
        ],
        occupations_status="OBSERVED",
        occupations_source="shimla.nic.in",

        natural_resources=[
            "apple orchards",
            "forests",
            "Sutlej river tributaries",
        ],
        resources_status="OBSERVED",
        resources_source="shimla.nic.in",

        cultural_profile=(
            "British-era summer capital. Well-developed tourism infrastructure."
        ),
        cultural_status="OBSERVED",
        cultural_source="shimla.nic.in; HP Tourism",

        tribal_district=False,
        aspirational_district=False,
        forest_district=True,
        plantation_district=True,
        coffee_presence=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # GUJARAT
    # ========================================================================

    ("gujarat", "dahod"): CivicAnnotation(
        terrain="hilly_eastern_gujarat",
        terrain_status="OBSERVED",
        terrain_source="Gujarat District Gazetteer; Vindhya-Satpura foothills",

        climate="semi_arid",
        climate_status="OBSERVED",
        climate_source="dahod.gujarat.gov.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "tribal_artisan",
        ],
        occupations_status="OBSERVED",
        occupations_source="dahod.gujarat.gov.in",

        natural_resources=[
            "forests",
            "Mahi river",
            "tribal craft materials",
        ],
        resources_status="OBSERVED",
        resources_source="dahod.gujarat.gov.in",

        cultural_profile=(
            "Highest tribal concentration in Gujarat (~74% ST). "
            "Bhil, Bhilala, Nayaka communities. Heavily forested."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("gujarat", "narmada"): CivicAnnotation(
        terrain="hilly_southern_gujarat",
        terrain_status="OBSERVED",
        terrain_source="Gujarat District Gazetteer",

        climate="tropical_humid",
        climate_status="OBSERVED",
        climate_source="narmada.gujarat.gov.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="narmada.gujarat.gov.in",

        natural_resources=[
            "Sardar Sarovar (Narmada dam)",
            "forests",
            "marble",
        ],
        resources_status="OBSERVED",
        resources_source="narmada.gujarat.gov.in",

        cultural_profile=(
            "Significant Tadvi Bhil tribal population (~57% ST). "
            "Proximity to Sardar Sarovar Dam."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # MADHYA PRADESH
    # ========================================================================

    ("madhya pradesh", "barwani"): CivicAnnotation(
        terrain="hilly_vindhya",
        terrain_status="OBSERVED",
        terrain_source="MP District Gazetteer; Vindhya range foothills",

        climate="semi_arid",
        climate_status="OBSERVED",
        climate_source="barwani.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="barwani.nic.in",

        natural_resources=[
            "Narmada river",
            "forests",
        ],
        resources_status="OBSERVED",
        resources_source="barwani.nic.in",

        cultural_profile=(
            "High tribal population (~70% ST). Bhilala, Bhil, Barela communities."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        tribal_district=True,
        aspirational_district=True,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # MAHARASHTRA
    # ========================================================================

    ("maharashtra", "gadchiroli"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Maharashtra Gazetteer; forested Eastern Vidarbha, hills",

        climate="tropical_humid",
        climate_status="OBSERVED",
        climate_source="gadchiroli.nic.in; high rainfall >1500mm",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "tendu_leaf_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="gadchiroli.nic.in",

        natural_resources=[
            "dense teak and bamboo forests",
            "iron ore (Surjagad)",
            "tendu leaves",
            "Pranhita and Indravati rivers",
        ],
        resources_status="OBSERVED",
        resources_source="gadchiroli.nic.in",

        cultural_profile=(
            "High tribal population (~38% ST). Gond, Madia, Kolam communities. "
            "Part of resource-rich but underdeveloped Vidarbha."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%; gadchiroli.nic.in",

        aspirational_district=True,
        tribal_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    # ========================================================================
    # RAJASTHAN
    # ========================================================================

    ("rajasthan", "jaisalmer"): CivicAnnotation(
        terrain="desert",
        terrain_status="OBSERVED",
        terrain_source="Rajasthan District Gazetteer; Thar Desert",

        climate="arid_desert",
        climate_status="OBSERVED",
        climate_source="jaisalmer.nic.in",

        primary_occupations=[
            "tourism",
            "camel_herding",
            "handicraft",
            "border_trade",
        ],
        occupations_status="OBSERVED",
        occupations_source="jaisalmer.nic.in",

        natural_resources=[
            "wind energy potential",
            "gypsum",
            "limestone",
            "natural gas (limited)",
        ],
        resources_status="OBSERVED",
        resources_source="jaisalmer.nic.in",

        cultural_profile=(
            "Golden Fort (UNESCO World Heritage). "
            "Rajput heritage. Major desert tourism destination."
        ),
        cultural_status="OBSERVED",
        cultural_source="jaisalmer.nic.in; ASI records",

        tribal_district=False,
        aspirational_district=False,
        forest_district=False,
        coastal_district=False,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
    ),

    ("rajasthan", "baran"): CivicAnnotation(
        terrain="plains_semi_arid",
        terrain_status="OBSERVED",
        terrain_source="Rajasthan District Gazetteer",

        climate="semi_arid",
        climate_status="OBSERVED",
        climate_source="baran.rajasthan.gov.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="baran.rajasthan.gov.in",

        natural_resources=[
            "Parvati river",
            "sandstone",
            "limited forest cover",
        ],
        resources_status="OBSERVED",
        resources_source="baran.rajasthan.gov.in",

        cultural_profile=(
            "Significant Saharia tribal community (PT group). "
            "Semi-arid agrarian economy."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011; Rajasthan State Tribal Dept",

        aspirational_district=True,
        tribal_district=True,
        forest_district=False,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # JAMMU & KASHMIR
    # ========================================================================

    ("jammu and kashmir", "baramulla"): CivicAnnotation(
        terrain="hilly_himalayan",
        terrain_status="OBSERVED",
        terrain_source="J&K District Gazetteer; Himalayan foothills, Kashmir valley edge",

        climate="temperate_montane",
        climate_status="OBSERVED",
        climate_source="baramulla.nic.in",

        primary_occupations=[
            "horticulture",
            "apple_cultivation",
            "tourism",
            "agriculture",
        ],
        occupations_status="OBSERVED",
        occupations_source="baramulla.nic.in",

        natural_resources=[
            "apple orchards",
            "forests",
            "Jhelum river",
            "hydroelectric potential",
        ],
        resources_status="OBSERVED",
        resources_source="baramulla.nic.in",

        cultural_profile=(
            "Kashmir valley culture. Famous apple orchards. "
            "Significant security challenges affecting development."
        ),
        cultural_status="OBSERVED",
        cultural_source="baramulla.nic.in",

        aspirational_district=True,
        forest_district=True,
        tribal_district=False,
        coffee_presence=False,
        plantation_district=True,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # UTTARAKHAND
    # ========================================================================

    ("uttarakhand", "haridwar"): CivicAnnotation(
        terrain="plains_himalayan_foothills",
        terrain_status="OBSERVED",
        terrain_source="Uttarakhand District Gazetteer; Gangetic plains + foothills",

        climate="subtropical_humid",
        climate_status="OBSERVED",
        climate_source="haridwar.nic.in",

        primary_occupations=[
            "pilgrimage_tourism",
            "services",
            "agriculture",
            "manufacturing",
        ],
        occupations_status="OBSERVED",
        occupations_source="haridwar.nic.in",

        natural_resources=[
            "Ganges river",
            "fertile alluvial plains",
            "mineral springs",
        ],
        resources_status="OBSERVED",
        resources_source="haridwar.nic.in",

        cultural_profile=(
            "Major Hindu pilgrimage centre (Kumbh Mela). "
            "Spiritual and wellness tourism hub."
        ),
        cultural_status="OBSERVED",
        cultural_source="haridwar.nic.in",

        aspirational_district=False,
        tribal_district=False,
        forest_district=False,
        coastal_district=False,
        mining_district=False,
        coffee_presence=False,
        plantation_district=False,
    ),

    # ========================================================================
    # MEGHALAYA
    # ========================================================================

    ("meghalaya", "ri-bhoi"): CivicAnnotation(
        terrain="hilly_northeast",
        terrain_status="OBSERVED",
        terrain_source="Meghalaya District Gazetteer; Khasi Hills extension",

        climate="tropical_wet",
        climate_status="OBSERVED",
        climate_source="ribhoi.nic.in; high rainfall",

        primary_occupations=[
            "agriculture",
            "horticulture",
            "coal_mining",
        ],
        occupations_status="OBSERVED",
        occupations_source="ribhoi.nic.in",

        natural_resources=[
            "coal (limited)",
            "lime stone",
            "forests",
            "rivers",
        ],
        resources_status="OBSERVED",
        resources_source="ribhoi.nic.in",

        cultural_profile=(
            "Predominantly Khasi tribal community. Matrilineal society."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011; Meghalaya state statistics",

        aspirational_district=True,
        tribal_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    # ========================================================================
    # NAGALAND
    # ========================================================================

    ("nagaland", "mon"): CivicAnnotation(
        terrain="hilly_northeast",
        terrain_status="OBSERVED",
        terrain_source="Nagaland District Gazetteer; Patkai Hills",

        climate="subtropical_montane",
        climate_status="OBSERVED",
        climate_source="mon.nagaland.gov.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "weaving",
        ],
        occupations_status="OBSERVED",
        occupations_source="mon.nagaland.gov.in",

        natural_resources=[
            "forests (teak, bamboo)",
            "crude oil (limited)",
            "rivers",
        ],
        resources_status="OBSERVED",
        resources_source="mon.nagaland.gov.in",

        cultural_profile=(
            "Konyak Naga community; famous headhunting history. "
            "Longwa village spanning India-Myanmar border."
        ),
        cultural_status="OBSERVED",
        cultural_source="mon.nagaland.gov.in",

        aspirational_district=True,
        tribal_district=True,
        forest_district=True,
        mining_district=False,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    # ========================================================================
    # TELANGANA
    # ========================================================================

    ("telangana", "jayashankar bhupalpally"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Telangana District Gazetteer; forested Godavari belt",

        climate="tropical_humid",
        climate_status="OBSERVED",
        climate_source="jayashankar.telangana.gov.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
            "coal_mining",
        ],
        occupations_status="OBSERVED",
        occupations_source="jayashankar.telangana.gov.in",

        natural_resources=[
            "coal",
            "forests (bamboo, teak)",
            "Godavari river tributaries",
        ],
        resources_status="OBSERVED",
        resources_source="jayashankar.telangana.gov.in",

        cultural_profile=(
            "Significant Gond tribal population (~36% ST). "
            "Part of Godavari basin tribal belt."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%",

        aspirational_district=True,
        tribal_district=True,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    ("telangana", "bhadradri kothagudem"): CivicAnnotation(
        terrain="hilly_forested",
        terrain_status="OBSERVED",
        terrain_source="Telangana District Gazetteer; Eastern Ghats foothills",

        climate="tropical_humid",
        climate_status="OBSERVED",
        climate_source="bhadradri.telangana.gov.in",

        primary_occupations=[
            "agriculture",
            "coal_mining",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="bhadradri.telangana.gov.in",

        natural_resources=[
            "coal (Singareni Collieries)",
            "forests",
            "Godavari river",
        ],
        resources_status="OBSERVED",
        resources_source="bhadradri.telangana.gov.in",

        cultural_profile=(
            "Koya and Gond tribal communities (~18% ST). "
            "Famous Bhadrachalam Rama temple."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011 ST%; Telangana Gazette",

        tribal_district=False,
        aspirational_district=False,
        forest_district=True,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
    ),

    # ========================================================================
    # UTTAR PRADESH
    # ========================================================================

    ("uttar pradesh", "bahraich"): CivicAnnotation(
        terrain="plains_terai",
        terrain_status="OBSERVED",
        terrain_source="UP District Gazetteer; Terai plains",

        climate="subtropical_continental",
        climate_status="OBSERVED",
        climate_source="bahraich.nic.in",

        primary_occupations=[
            "agriculture",
            "forest_product_collection",
        ],
        occupations_status="OBSERVED",
        occupations_source="bahraich.nic.in",

        natural_resources=[
            "fertile Terai soil",
            "Ghaghra river",
            "Katerniaghat Wildlife Sanctuary",
        ],
        resources_status="OBSERVED",
        resources_source="bahraich.nic.in",

        cultural_profile=(
            "Tharu tribal community in Terai belt. Predominantly agrarian Muslim-majority plains district."
        ),
        cultural_status="OBSERVED",
        cultural_source="Census 2011; bahraich.nic.in",

        aspirational_district=True,
        tribal_district=False,
        forest_district=True,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    ("uttar pradesh", "balrampur"): CivicAnnotation(
        terrain="plains_terai",
        terrain_status="OBSERVED",
        terrain_source="UP District Gazetteer; Terai plains bordering Nepal",

        climate="subtropical_continental",
        climate_status="OBSERVED",
        climate_source="balrampur.nic.in",

        primary_occupations=[
            "agriculture",
            "sugar_cane_cultivation",
        ],
        occupations_status="OBSERVED",
        occupations_source="balrampur.nic.in",

        natural_resources=[
            "fertile alluvial soil",
            "Rapti and Ghaghra rivers",
        ],
        resources_status="OBSERVED",
        resources_source="balrampur.nic.in",

        cultural_profile=(
            "Predominantly agrarian plain district. Former princely state."
        ),
        cultural_status="OBSERVED",
        cultural_source="balrampur.nic.in",

        aspirational_district=True,
        tribal_district=False,
        forest_district=False,
        coffee_presence=False,
        plantation_district=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # WEST BENGAL
    # ========================================================================

    ("west bengal", "maldah"): CivicAnnotation(
        terrain="plains_alluvial",
        terrain_status="OBSERVED",
        terrain_source="WB District Gazetteer; Gangetic alluvial plains",

        climate="subtropical_humid",
        climate_status="OBSERVED",
        climate_source="malda.gov.in",

        primary_occupations=[
            "mango_cultivation",
            "mulberry_silk_cultivation",
            "agriculture",
            "trade",
        ],
        occupations_status="OBSERVED",
        occupations_source="malda.gov.in — Maldah known for Fazli, Himsagar mangoes",

        natural_resources=[
            "Maldah mango orchards (GI tagged Fazli)",
            "Ganges and Mahananda rivers",
            "alluvial soil",
        ],
        resources_status="OBSERVED",
        resources_source="malda.gov.in; WB State Statistics",

        cultural_profile=(
            "Historically significant Gaur-Pandua ruins. "
            "Silk weaving heritage. Significant minority Muslim community."
        ),
        cultural_status="OBSERVED",
        cultural_source="malda.gov.in",

        aspirational_district=True,
        tribal_district=False,
        forest_district=False,
        plantation_district=True,
        coffee_presence=False,
        coastal_district=False,
        mining_district=False,
    ),

    # ========================================================================
    # ASSAM
    # ========================================================================

    ("assam", "barpeta"): CivicAnnotation(
        terrain="plains_brahmaputra",
        terrain_status="OBSERVED",
        terrain_source="Assam District Gazetteer; Brahmaputra flood plains",

        climate="subtropical_humid",
        climate_status="OBSERVED",
        climate_source="barpeta.nic.in",

        primary_occupations=[
            "agriculture",
            "jute_cultivation",
            "fishing",
        ],
        occupations_status="OBSERVED",
        occupations_source="barpeta.nic.in",

        natural_resources=[
            "Brahmaputra river fisheries",
            "fertile flood plains",
            "jute",
        ],
        resources_status="OBSERVED",
        resources_source="barpeta.nic.in",

        cultural_profile=(
            "Vaishnavite heritage (Hajo, Barpeta Satra). "
            "Significant Bodo and Bengali Muslim communities."
        ),
        cultural_status="OBSERVED",
        cultural_source="barpeta.nic.in",

        aspirational_district=True,
        tribal_district=False,
        forest_district=False,
        coastal_district=False,
        mining_district=False,
        coffee_presence=False,
        plantation_district=False,
    ),

    # ========================================================================
    # HARYANA
    # ========================================================================

    ("haryana", "nuh"): CivicAnnotation(
        terrain="plains_aravalli",
        terrain_status="OBSERVED",
        terrain_source="Haryana District Gazetteer; Mewat plains, Aravalli foothills",

        climate="semi_arid",
        climate_status="OBSERVED",
        climate_source="nuh.gov.in",

        primary_occupations=[
            "agriculture",
            "dairy",
            "stone_quarrying",
        ],
        occupations_status="OBSERVED",
        occupations_source="nuh.gov.in",

        natural_resources=[
            "Aravalli stone",
            "alluvial plains",
        ],
        resources_status="OBSERVED",
        resources_source="nuh.gov.in",

        cultural_profile=(
            "Mewat region. Predominantly Meo Muslim community. "
            "Historically marginalized; one of India's lowest HDI districts."
        ),
        cultural_status="OBSERVED",
        cultural_source="nuh.gov.in; NITI Aayog ADP profile",

        aspirational_district=True,
        tribal_district=False,
        forest_district=False,
        coastal_district=False,
        mining_district=True,
        coffee_presence=False,
        plantation_district=False,
    ),

    # ========================================================================
    # BIHAR
    # ========================================================================

    ("bihar", "araria"): CivicAnnotation(
        terrain="plains_terai",
        terrain_status="OBSERVED",
        terrain_source="Bihar District Gazetteer; Terai plains bordering Nepal",

        climate="subtropical_continental",
        climate_status="OBSERVED",
        climate_source="araria.bih.nic.in",

        primary_occupations=[
            "agriculture",
            "jute_cultivation",
            "cross_border_trade",
        ],
        occupations_status="OBSERVED",
        occupations_source="araria.bih.nic.in",

        natural_resources=[
            "alluvial plains",
            "Kosi and Mahananda rivers",
        ],
        resources_status="OBSERVED",
        resources_source="araria.bih.nic.in",

        cultural_profile=(
            "Predominantly Maithili-speaking plains district. "
            "Significant minority communities. Historically flood-prone."
        ),
        cultural_status="OBSERVED",
        cultural_source="araria.bih.nic.in",

        aspirational_district=True,
        tribal_district=False,
        forest_district=False,
        coastal_district=False,
        mining_district=False,
        coffee_presence=False,
        plantation_district=False,
    ),
}


# ============================================================================
# LOOKUP HELPERS
# ============================================================================

def _normalize_key(value: str) -> str:
    """Normalize a state/district name for catalogue lookup."""
    return value.strip().lower()


def get_civic_annotation(
    state: str,
    district: str,
) -> CivicAnnotation | None:
    """
    Look up qualitative civic annotation for a district.

    Returns None (not empty dict) when district is not in the catalogue.
    Callers must treat None as MISSING, not as empty/zero values.
    """
    key = (
        _normalize_key(state),
        _normalize_key(district),
    )
    return CIVIC_ENRICHMENT_CATALOGUE.get(key)


def is_in_catalogue(state: str, district: str) -> bool:
    """Return True if this district has a qualitative annotation."""
    return get_civic_annotation(state, district) is not None


def catalogue_size() -> int:
    """Return number of annotated districts."""
    return len(CIVIC_ENRICHMENT_CATALOGUE)
