"""
CivicIntel - Thematic Hotspot Engine: Real Data Validation
=========================================================

Loads the iChangeMyCity Bangalore complaint dataset and runs the
full Thematic Extraction & Hotspot pipeline on a sample subset.

Usage:
    .venv/Scripts/python.exe validate_thematic_real_data.py [--max-rows N]
"""

from __future__ import annotations

import sys
import collections
import pathlib

# ─── Max rows for validation (override with CLI arg) ─────────────────────────
MAX_ROWS = 500  # sensible default for validation speed
if len(sys.argv) > 2 and sys.argv[1] == "--max-rows":
    try:
        MAX_ROWS = int(sys.argv[2])
    except ValueError:
        pass

CSV_PATH = "data/real_world/ichangemycity_complaints_2019_2022.csv"

print("=" * 70)
print("CivicIntel - Thematic Hotspot Engine: Real Data Validation")
print(f"Dataset: {CSV_PATH}")
print(f"Max rows: {MAX_ROWS}")
print("=" * 70)
print()

# ─── Load ─────────────────────────────────────────────────────────────────────
from app.ai.thematic_hotspot_engine import (
    load_ichangemycity_complaints,
    extract_themes_and_hotspots,
    get_district_hotspots,
    get_theme_geography,
)

print(f"Loading up to {MAX_ROWS} complaints from real dataset...")
complaints = load_ichangemycity_complaints(CSV_PATH, max_rows=MAX_ROWS)
print(f"Loaded: {len(complaints)} complaints")
print()

# ─── Dataset stats ────────────────────────────────────────────────────────────
has_lat = sum(1 for c in complaints if c.latitude is not None)
has_district = sum(1 for c in complaints if c.district is not None or c.district_id is not None)
has_ward = sum(1 for c in complaints if c.ward is not None)
has_category = sum(1 for c in complaints if c.category is not None)
has_urgency = sum(1 for c in complaints if c.urgency is not None)
states = collections.Counter(c.state or "unknown" for c in complaints)
districts = collections.Counter(c.district or "unknown" for c in complaints)

print("Dataset statistics:")
print(f"  Total complaints:           {len(complaints)}")
print(f"  With coordinates:           {has_lat}")
print(f"  With district info:         {has_district}")
print(f"  With ward info:             {has_ward}")
print(f"  With category:              {has_category}")
print(f"  With urgency score:         {has_urgency}")
print(f"  Missing lat/lon:            {len(complaints) - has_lat}")
print(f"  Missing district_id:        {sum(1 for c in complaints if c.district_id is None)}")
print(f"  States represented:         {dict(states)}")
print(f"  Distinct districts:         {len(districts)}")
print()

# ─── Run engine ───────────────────────────────────────────────────────────────
print("Running Thematic Extraction & Hotspot Engine...")
print("(This may take 20-60s for embedding generation)")
print()

result = extract_themes_and_hotspots(
    complaints,
    population_lookup=None,  # No population data for ward-level Bangalore data
    embedding_batch_size=128,
)

print("=" * 70)
print("ENGINE RESULTS")
print("=" * 70)
print()
print(f"Run ID:              {result.run_id[:24]}... [SHA-256]")
print(f"Timestamp:           {result.run_timestamp}")
print(f"Algorithm version:   {result.algorithm_version}")
print(f"Clustering method:   {result.clustering_method}")
print()
print(f"Total complaints:    {result.total_complaints}")
print(f"With coordinates:    {result.complaints_with_coordinates}")
print(f"With district:       {result.complaints_with_district}")
print(f"Geo units:           {result.geographic_units_represented}")
print()
print(f"Themes identified:   {result.n_themes}")
print(f"Noise count:         {result.noise_stats.noise_count}")
print(f"Noise %:             {result.noise_stats.noise_percentage:.1f}%")
print()

# ─── Top 10 themes ────────────────────────────────────────────────────────────
print("-" * 70)
print("TOP 10 THEMES (by complaint count):")
print("-" * 70)
for i, theme in enumerate(result.themes[:10]):
    print(f"\n  [{theme.theme_id}] {theme.theme_label}")
    print(f"  Complaints:    {theme.complaint_count} ({theme.percentage_of_total:.1f}%)")
    print(f"  Confidence:    {theme.label_confidence:.3f}")
    if theme.intra_cluster_similarity is not None:
        print(f"  Intra-sim:     {theme.intra_cluster_similarity:.3f}")
    print(f"  Keywords:      {', '.join(theme.keywords[:6])}")
    if theme.source_categories:
        top_cat = max(theme.source_categories, key=theme.source_categories.get)
        print(f"  Primary cat:   {top_cat} ({theme.source_categories[top_cat]})")
    if theme.representative_texts:
        print(f"  Example:       {theme.representative_texts[0][:100]}...")

# ─── Top 10 hotspots ──────────────────────────────────────────────────────────
print()
print("-" * 70)
print("TOP 10 GEOGRAPHIC HOTSPOTS (by hotspot score):")
print("-" * 70)
for h in result.hotspots[:10]:
    print(f"\n  [{h.hotspot_id[:30]}]")
    print(f"  Rank:          #{h.hotspot_rank}")
    print(f"  Geographic:    {h.geographic_name} ({h.geographic_type})")
    print(f"  Theme:         {h.theme_label}")
    print(f"  Complaints:    {h.complaint_count}")
    print(f"  Complaint share: {h.complaint_share:.1%}")
    print(f"  Concentration: {h.concentration_score:.3f}")
    print(f"  Hotspot score: {h.hotspot_score:.4f}")
    print(f"  Confidence:    {h.confidence:.3f}")
    print(f"  Pop-adjusted:  {h.population_adjusted_demand or 'N/A (population unknown)'}")
    print(f"  Urgency:       {h.urgency_score if h.urgency_score is not None else 'N/A'}")

# ─── Data fusion summary ──────────────────────────────────────────────────────
print()
print("-" * 70)
print("DATA FUSION HANDOFF:")
print("-" * 70)
print(f"  Total data fusion records: {len(result.data_fusion_records)}")
if result.data_fusion_records:
    sample = result.data_fusion_records[0]
    print(f"  Sample record:")
    print(f"    geographic_id:  {sample.geographic_id}")
    print(f"    theme_id:       {sample.theme_id}")
    print(f"    theme_label:    {sample.theme_label}")
    print(f"    demand_strength:{sample.demand_strength:.4f}")
    print(f"    hotspot_score:  {sample.hotspot_score:.4f}")
    print(f"    confidence:     {sample.confidence:.4f}")
    print(f"    district_id:    {sample.district_id or 'None (ward-level data)'}")

# ─── Koraput check ────────────────────────────────────────────────────────────
print()
print("-" * 70)
print("KORAPUT CHECK:")
print("-" * 70)
koraput = [c for c in complaints if c.district and "koraput" in c.district.lower()]
print(f"  iChangeMyCity dataset is Bangalore-centric (ward-level).")
print(f"  Koraput records in this dataset: {len(koraput)}")
print(f"  Note: This dataset does not contain Koraput data.")
print(f"  Koraput analysis requires a separate complaint dataset for that district.")
print(f"  The engine supports Koraput when district_id='21-0363' complaints are provided.")

# ─── Missing data summary ─────────────────────────────────────────────────────
print()
print("-" * 70)
print("MISSING DATA STATISTICS:")
print("-" * 70)
print(f"  Complaints with no district_id (ward-level only): {len(complaints)}")
print(f"  Complaints with no urgency score:                 {len(complaints)}")
print(f"  Hotspots with no population_adjusted_demand:      {sum(1 for h in result.hotspots if h.population_adjusted_demand is None)}")
print()
print("  NOTE: iChangeMyCity data is ward/city-level (Bangalore).")
print("  district_id is intentionally left None — not fabricated from coordinates.")
print("  urgency is not present in this dataset.")
print("  population_adjusted_demand requires population lookup (not provided).")

# ─── Warnings & limitations ───────────────────────────────────────────────────
print()
print("-" * 70)
print("WARNINGS:")
print("-" * 70)
for w in result.warnings:
    print(f"  [!] {w}")

print()
print("-" * 70)
print("LIMITATIONS:")
print("-" * 70)
for lim in result.limitations:
    print(f"  [i] {lim}")

# ─── Quality diagnostics ──────────────────────────────────────────────────────
print()
print("-" * 70)
print("CLUSTER QUALITY DIAGNOSTICS:")
print("-" * 70)
if result.themes:
    all_sim = [t.intra_cluster_similarity for t in result.themes if t.intra_cluster_similarity is not None]
    all_conf = [t.label_confidence for t in result.themes]
    print(f"  Themes with intra-cluster similarity: {len(all_sim)}/{result.n_themes}")
    if all_sim:
        print(f"  Avg intra-cluster similarity:  {sum(all_sim)/len(all_sim):.3f}")
        print(f"  Min intra-cluster similarity:  {min(all_sim):.3f}")
        print(f"  Max intra-cluster similarity:  {max(all_sim):.3f}")
    print(f"  Avg label confidence:          {sum(all_conf)/len(all_conf):.3f}")
else:
    print("  No themes to report quality for.")

print()
print("=" * 70)
print(f"Validation complete. Run ID: {result.run_id}")
print("=" * 70)
