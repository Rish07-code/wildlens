"""
WILDLENS - Snapshot Serengeti Data Preprocessor
Extracts, validates, and indexes Snapshot Serengeti S1-S11 annotations,
seasons, camera sites, and train/val splits into high-performance cached formats.
"""
import zipfile
import json
import io
from pathlib import Path
import pandas as pd
import numpy as np

# Canonical mapping for species in Snapshot Serengeti
SPECIES_CANONICAL_MAP = {
    "blank": "Empty / Blank",
    "wildebeest": "Blue Wildebeest",
    "zebra": "Plains Zebra",
    "gazellethomsons": "Thomson's Gazelle",
    "gazelleThomsons": "Thomson's Gazelle",
    "buffalo": "African Buffalo",
    "elephant": "African Elephant",
    "hartebeest": "Hartebeest (Kongoni)",
    "human": "Human Presence",
    "impala": "Impala",
    "giraffe": "Maasai Giraffe",
    "gazellegrants": "Grant's Gazelle",
    "gazelleGrants": "Grant's Gazelle",
    "warthog": "Common Warthog",
    "guineafowl": "Helmeted Guineafowl",
    "guineaFowl": "Helmeted Guineafowl",
    "otherbird": "Other Bird",
    "otherBird": "Other Bird",
    "hyenaspotted": "Spotted Hyena",
    "hyenaSpotted": "Spotted Hyena",
    "lionfemale": "Lion (Female)",
    "lionFemale": "Lion (Female)",
    "eland": "Common Eland",
    "hippopotamus": "Hippopotamus",
    "reedbuck": "Bohor Reedbuck",
    "topi": "Topi",
    "baboon": "Olive Baboon",
    "dikdik": "Kirk's Dik-Dik",
    "dikDik": "Kirk's Dik-Dik",
    "cheetah": "Cheetah",
    "lionmale": "Lion (Male)",
    "lionMale": "Lion (Male)",
    "secretarybird": "Secretary Bird",
    "secretaryBird": "Secretary Bird",
    "jackal": "Black-backed Jackal",
    "ostrich": "Common Ostrich",
    "serval": "Serval",
    "koribustard": "Kori Bustard",
    "koriBustard": "Kori Bustard",
    "hare": "African Savanna Hare",
    "aardvark": "Aardvark",
    "insectspider": "Insect / Spider",
    "insectSpider": "Insect / Spider",
    "mongoose": "Banded Mongoose",
    "birdother": "Other Bird",
    "porcupine": "Crested Porcupine",
    "batearedfox": "Bat-eared Fox",
    "batEaredFox": "Bat-eared Fox",
    "vervetmonkey": "Vervet Monkey",
    "vervetMonkey": "Vervet Monkey",
    "monkeyvervet": "Vervet Monkey",
    "waterbuck": "Defassa Waterbuck",
    "aardwolf": "Aardwolf",
    "leopard": "African Leopard",
    "bushbuck": "Bushbuck",
    "fire": "Savanna Fire Trigger",
    "hyenastriped": "Striped Hyena",
    "hyenaStriped": "Striped Hyena",
    "reptiles": "Reptile",
    "caracal": "Caracal",
    "vulture": "White-backed Vulture",
    "rodents": "Rodents",
    "wildcat": "African Wildcat",
    "duiker": "Common Duiker",
    "honeybadger": "Honey Badger",
    "honeyBadger": "Honey Badger",
    "civet": "African Civet",
    "genet": "Common Genet",
    "rhinoceros": "Black Rhinoceros",
    "zorilla": "Zorilla (Striped Polecat)",
    "cattle": "Domestic Cattle (Incursion)",
    "lioncub": "Lion (Cub)",
    "steenbok": "Steenbok",
    "hyenabrown": "Brown Hyena",
    "bat": "Bat",
    "pangolin": "Ground Pangolin",
    "wilddog": "African Wild Dog",
    "kudu": "Lesser Kudu"
}

# Scientific names and IUCN Red List statuses for major African species
AFRICAN_SPECIES_TAXONOMY = {
    "Lion (Female)": {"scientific_name": "Panthera leo", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Apex Predator", "activity": "Nocturnal / Crepuscular"},
    "Lion (Male)": {"scientific_name": "Panthera leo", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Apex Predator", "activity": "Nocturnal / Crepuscular"},
    "Lion (Cub)": {"scientific_name": "Panthera leo", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Apex Predator", "activity": "Nocturnal / Crepuscular"},
    "African Leopard": {"scientific_name": "Panthera pardus pardus", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Apex Predator", "activity": "Nocturnal"},
    "Cheetah": {"scientific_name": "Acinonyx jubatus", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Carnivore", "activity": "Diurnal"},
    "Spotted Hyena": {"scientific_name": "Crocuta crocuta", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Carnivore / Scavenger", "activity": "Nocturnal"},
    "African Elephant": {"scientific_name": "Loxodonta africana", "iucn_code": "EN", "iucn_status": "Endangered", "trophic": "Megaherbivore", "activity": "Diurnal / Crepuscular"},
    "Black Rhinoceros": {"scientific_name": "Diceros bicornis", "iucn_code": "CR", "iucn_status": "Critically Endangered", "trophic": "Megaherbivore", "activity": "Nocturnal / Crepuscular"},
    "Plains Zebra": {"scientific_name": "Equus quagga", "iucn_code": "NT", "iucn_status": "Near Threatened", "trophic": "Herbivore (Grazer)", "activity": "Diurnal"},
    "Blue Wildebeest": {"scientific_name": "Connochaetes taurinus", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Herbivore (Grazer)", "activity": "Diurnal / Crepuscular"},
    "African Buffalo": {"scientific_name": "Syncerus caffer", "iucn_code": "NT", "iucn_status": "Near Threatened", "trophic": "Large Herbivore", "activity": "Diurnal / Crepuscular"},
    "Maasai Giraffe": {"scientific_name": "Giraffa camelopardalis tippelskirchi", "iucn_code": "EN", "iucn_status": "Endangered", "trophic": "Large Browser", "activity": "Diurnal"},
    "Thomson's Gazelle": {"scientific_name": "Eudorcas thomsonii", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Small Herbivore", "activity": "Diurnal"},
    "Grant's Gazelle": {"scientific_name": "Nanger granti", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Small Herbivore", "activity": "Diurnal"},
    "Impala": {"scientific_name": "Aepyceros melampus", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Herbivore", "activity": "Diurnal / Crepuscular"},
    "Common Warthog": {"scientific_name": "Phacochoerus africanus", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Omnivore", "activity": "Diurnal"},
    "Hippopotamus": {"scientific_name": "Hippopotamus amphibius", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Semi-aquatic Herbivore", "activity": "Nocturnal"},
    "Common Eland": {"scientific_name": "Taurotragus oryx", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Large Herbivore", "activity": "Diurnal / Crepuscular"},
    "Hartebeest (Kongoni)": {"scientific_name": "Alcelaphus buselaphus", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Herbivore", "activity": "Diurnal"},
    "Topi": {"scientific_name": "Damaliscus lunatus jimela", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Herbivore", "activity": "Diurnal"},
    "Olive Baboon": {"scientific_name": "Papio anubis", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Omnivore", "activity": "Diurnal"},
    "African Wild Dog": {"scientific_name": "Lycaon pictus", "iucn_code": "EN", "iucn_status": "Endangered", "trophic": "Pack Carnivore", "activity": "Crepuscular"},
    "Ground Pangolin": {"scientific_name": "Smutsia temminckii", "iucn_code": "VU", "iucn_status": "Vulnerable", "trophic": "Myrmecophage", "activity": "Strictly Nocturnal"},
    "Human Presence": {"scientific_name": "Homo sapiens", "iucn_code": "LC", "iucn_status": "Least Concern", "trophic": "Anthropogenic", "activity": "Anthropogenic"},
    "Domestic Cattle (Incursion)": {"scientific_name": "Bos taurus", "iucn_code": "LC", "iucn_status": "Domestic", "trophic": "Livestock Incursion", "activity": "Diurnal"},
}


def parse_animal_count(val):
    if pd.isnull(val):
        return 1.0
    val_str = str(val).strip()
    if val_str in ["51+", ">50"]:
        return 55.0
    if "-" in val_str:
        try:
            parts = val_str.split("-")
            return (float(parts[0]) + float(parts[1])) / 2.0
        except Exception:
            return 1.0
    try:
        return float(val_str)
    except Exception:
        return 1.0


def run_preprocessing():
    base_dir = Path(__file__).resolve().parent.parent.parent
    raw_dir = base_dir / "data" / "snapshot_serengeti" / "raw"
    processed_dir = base_dir / "data" / "snapshot_serengeti" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(">>> Step 1: Loading Train/Val Splits...")
    splits_file = raw_dir / "SnapshotSerengetiSplits_v0.json"
    with open(splits_file, "r", encoding="utf-8") as f:
        splits_json = json.load(f)
    train_sites = set(splits_json.get("splits", {}).get("train", []))
    val_sites = set(splits_json.get("splits", {}).get("val", []))
    print(f"  Loaded {len(train_sites)} train sites and {len(val_sites)} validation sites.")

    print(">>> Step 2: Processing S1-S11 CSV Annotations...")
    csv_zip = list(raw_dir.glob("*.csv*.zip"))[0]
    
    species_totals = {}
    season_totals = {}
    site_stats = {}
    behavior_totals = {
        "standing": 0, "resting": 0, "moving": 0, "eating": 0,
        "interacting": 0, "young_present": 0
    }
    
    sample_records = []
    total_processed = 0

    with zipfile.ZipFile(csv_zip, 'r') as z:
        with z.open("SnapshotSerengeti_v2_1_annotations.csv") as f:
            for chunk in pd.read_csv(
                f, 
                chunksize=120000,
                low_memory=False
            ):
                total_processed += len(chunk)
                
                # Standardize species name
                chunk["canonical_species"] = chunk["question__species"].map(SPECIES_CANONICAL_MAP).fillna(chunk["question__species"])
                
                # Update species counts
                for sp, count in chunk["canonical_species"].value_counts().items():
                    species_totals[sp] = species_totals.get(sp, 0) + int(count)
                    
                # Update season counts
                for sn, count in chunk["season"].value_counts().items():
                    season_totals[sn] = season_totals.get(sn, 0) + int(count)
                    
                # Update site stats
                for site, count in chunk["site"].value_counts().items():
                    if site not in site_stats:
                        site_stats[site] = {"total_records": 0, "species": set(), "seasons": set()}
                    site_stats[site]["total_records"] += int(count)

                # Accumulate behaviors for fauna records
                fauna_chunk = chunk[chunk["canonical_species"] != "Empty / Blank"]
                for b_col in ["standing", "resting", "moving", "eating", "interacting", "young_present"]:
                    q_col = f"question__{b_col}"
                    if q_col in fauna_chunk.columns:
                        behavior_totals[b_col] += int((pd.to_numeric(fauna_chunk[q_col], errors='coerce') > 0.5).sum())

                # Collect a balanced sample of records (~65,000 records) across all seasons for interactive exploration
                # Sample 1 out of every 40 records
                sub = chunk.sample(frac=0.025, random_state=42)
                for _, row in sub.iterrows():
                    sample_records.append({
                        "capture_id": str(row.get("capture_id", "")),
                        "season": str(row.get("season", "")),
                        "site": str(row.get("site", "")),
                        "date": str(row.get("capture_date_local", "")),
                        "time": str(row.get("capture_time_local", "")),
                        "species": str(row.get("canonical_species", "")),
                        "count_median": parse_animal_count(row.get("question__count_median")),
                        "split": "Val" if row.get("site", "") in val_sites else "Train" if row.get("site", "") in train_sites else "S7-11 Holdout",
                        "standing": float(row.get("question__standing", 0.0)) if pd.notnull(row.get("question__standing")) else 0.0,
                        "moving": float(row.get("question__moving", 0.0)) if pd.notnull(row.get("question__moving")) else 0.0,
                        "eating": float(row.get("question__eating", 0.0)) if pd.notnull(row.get("question__eating")) else 0.0,
                        "resting": float(row.get("question__resting", 0.0)) if pd.notnull(row.get("question__resting")) else 0.0,
                    })

                print(f"  Processed {total_processed:,} records... Sample size: {len(sample_records):,}")

    print(">>> Step 3: Generating Processed Parquet and JSON files...")
    
    # 1. Save sample dataframe as parquet
    sample_df = pd.DataFrame(sample_records)
    # Parse hour and month for temporal analytics
    sample_df["datetime"] = pd.to_datetime(sample_df["date"] + " " + sample_df["time"], errors="coerce")
    sample_df["hour"] = sample_df["datetime"].dt.hour.fillna(12).astype(int)
    sample_df["month"] = sample_df["datetime"].dt.month.fillna(7).astype(int)
    sample_df["month_name"] = sample_df["datetime"].dt.strftime("%b").fillna("Jul")
    sample_df["is_empty"] = sample_df["species"] == "Empty / Blank"
    
    parquet_path = processed_dir / "serengeti_sample.parquet"
    sample_df.to_parquet(parquet_path, index=False)
    print(f"  Saved {len(sample_df):,} sample records to {parquet_path.name} ({parquet_path.stat().st_size:,} bytes).")

    # 2. Save complete species catalog
    catalog = []
    for sp_name, total_count in sorted(species_totals.items(), key=lambda x: x[1], reverse=True):
        tax = AFRICAN_SPECIES_TAXONOMY.get(sp_name, {
            "scientific_name": "N/A", "iucn_code": "LC", "iucn_status": "Least Concern",
            "trophic": "Fauna", "activity": "Cathemeral"
        })
        catalog.append({
            "species": sp_name,
            "total_count": int(total_count),
            "scientific_name": tax["scientific_name"],
            "iucn_code": tax["iucn_code"],
            "iucn_status": tax["iucn_status"],
            "trophic_level": tax["trophic"],
            "activity_pattern": tax["activity"]
        })

    with open(processed_dir / "serengeti_species_catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    # 3. Save sites summary
    sites_list = []
    for site, info in sorted(site_stats.items()):
        sites_list.append({
            "site": site,
            "total_records": info["total_records"],
            "split": "Val" if site in val_sites else "Train" if site in train_sites else "S7-11 Holdout"
        })
    with open(processed_dir / "serengeti_sites_metadata.json", "w", encoding="utf-8") as f:
        json.dump(sites_list, f, indent=2)

    # 4. Save dataset summary metadata
    empty_records = species_totals.get("Empty / Blank", 0)
    fauna_records = total_processed - empty_records - species_totals.get("Human Presence", 0)
    summary_meta = {
        "dataset_name": "Snapshot Serengeti",
        "version": "2.1",
        "geographic_scope": "Serengeti National Park, Tanzania",
        "habitat": "Tropical and Subtropical Grasslands, Savannas, and Shrublands",
        "seasons_covered": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"],
        "total_records": total_processed,
        "empty_records": empty_records,
        "empty_percentage": round((empty_records / total_processed) * 100, 2),
        "fauna_records": fauna_records,
        "total_camera_sites": len(site_stats),
        "train_sites_s1_6": len(train_sites),
        "val_sites_s1_6": len(val_sites),
        "species_count": len([s for s in species_totals if s not in ["Empty / Blank", "Human Presence", "Savanna Fire Trigger"]]),
        "seasons_distribution": season_totals,
        "behavior_totals": behavior_totals
    }
    with open(processed_dir / "serengeti_summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2)

    print("\n>>> PREPROCESSING COMPLETE! <<<")
    print(f"Total records indexed: {total_processed:,}")
    print(f"Empty frames: {empty_records:,} ({summary_meta['empty_percentage']}%)")
    print(f"Camera sites: {len(site_stats)}")
    print(f"Saved artifacts to: {processed_dir}")

if __name__ == "__main__":
    run_preprocessing()
