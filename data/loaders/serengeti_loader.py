"""
WILDLENS - Snapshot Serengeti Dataset Loader & Query Engine
Provides high-performance access to processed Snapshot Serengeti research data,
split definitions, species catalogs, and site metadata.
"""
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
from core.config import resolve_species_to_dataset, canonicalize_species_name

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "snapshot_serengeti" / "processed"
RAW_DIR = BASE_DIR / "data" / "snapshot_serengeti" / "raw"


def load_serengeti_summary() -> Dict[str, Any]:
    """Loads dataset-wide high-level statistics across all 2.69M records."""
    summary_path = PROCESSED_DIR / "serengeti_summary_stats.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_serengeti_catalog() -> List[Dict[str, Any]]:
    """Loads standardized Snapshot Serengeti species catalog with IUCN statuses."""
    catalog_path = PROCESSED_DIR / "serengeti_species_catalog.json"
    if catalog_path.exists():
        with open(catalog_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_serengeti_sites() -> List[Dict[str, Any]]:
    """Loads 225 camera sites with their total records and S1-S6 train/val splits."""
    sites_path = PROCESSED_DIR / "serengeti_sites_metadata.json"
    if sites_path.exists():
        with open(sites_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_serengeti_sample(
    seasons: Optional[List[str]] = None,
    split: Optional[str] = None,
    species: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Loads representative sample dataframe (67k+ records) with instant performance.
    Applies global species canonicalisation at data loading boundary while preserving
    original raw labels and demographic attributes (sex, age class).
    Supports filtering by season (S1-S11), train/val split, and species.
    """
    parquet_path = PROCESSED_DIR / "serengeti_sample.parquet"
    if not parquet_path.exists():
        return pd.DataFrame()
        
    df = pd.read_parquet(parquet_path)
    
    # Preserve original raw labels and demographic attributes
    if "species" in df.columns:
        if "species_original" not in df.columns:
            df["species_original"] = df["species"]
        # Extract demographic attributes where present
        if "sex" not in df.columns:
            df["sex"] = df["species_original"].apply(
                lambda s: "Female" if "female" in str(s).lower() else ("Male" if "male" in str(s).lower() else "Unknown")
            )
        if "age_class" not in df.columns:
            df["age_class"] = df["species_original"].apply(
                lambda s: "Cub / Juvenile" if "cub" in str(s).lower() else "Adult / General"
            )
        # Apply canonical taxonomy mapping
        df["species"] = df["species"].apply(canonicalize_species_name)

    if seasons:
        df = df[df["season"].isin(seasons)]
    if split and split != "All (Train + Val + Holdout)":
        df = df[df["split"] == split]
    if species:
        canonical_targets = set([canonicalize_species_name(sp) for sp in species])
        df = df[df["species"].isin(canonical_targets)]
        
    return df


def get_serengeti_camera_grid_coords() -> pd.DataFrame:
    """
    Computes spatial grid coordinates for Snapshot Serengeti camera stations.
    The real Snapshot Serengeti camera trap grid consists of ~225 camera stations
    laid out in a 5 km x 5 km hexagonal grid covering 1,125 km² in Serengeti National Park
    centered approximately at 2.33°S, 34.83°E.
    Letters A-O denote rows; numbers 01-14 denote columns.
    """
    sites = load_serengeti_sites()
    coords = []
    
    base_lat = -2.333
    base_lon = 34.833
    
    for s in sites:
        site_id = s["site"]
        # Parse grid letter and number e.g. B04 -> Row B (index 1), Col 4
        if len(site_id) >= 3 and site_id[0].isalpha() and site_id[1:].isdigit():
            row_idx = ord(site_id[0].upper()) - ord('A')
            col_idx = int(site_id[1:])
        else:
            row_idx = 5
            col_idx = 5
            
        # Grid spacing ~0.045 degrees (~5 km)
        lat = base_lat + (row_idx - 7) * 0.042 + (col_idx % 2) * 0.015
        lon = base_lon + (col_idx - 7) * 0.045
        
        coords.append({
            "site": site_id,
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "total_records": s["total_records"],
            "split": s["split"],
            "sector": "Northern Savanna" if row_idx < 4 else "Central Plains" if row_idx < 10 else "Southern Woodlands"
        })
        
    return pd.DataFrame(coords)
