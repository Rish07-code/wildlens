"""
Deep inspect columns, splits, species, and counts in Snapshot Serengeti
"""
import zipfile
import json
import pandas as pd
from pathlib import Path

raw_dir = Path("data/snapshot_serengeti/raw")

print("--- Splits file detailed inspection ---")
with open(raw_dir / "SnapshotSerengetiSplits_v0.json", "r", encoding="utf-8") as f:
    splits_data = json.load(f)

print("Info:", splits_data.get("info"))
train_sites = splits_data.get("splits", {}).get("train", [])
val_sites = splits_data.get("splits", {}).get("val", [])
print(f"Train sites count: {len(train_sites)}, sample: {train_sites[:10]}")
print(f"Val sites count: {len(val_sites)}, sample: {val_sites[:10]}")

csv_zip = list(raw_dir.glob("*.csv*.zip"))[0]
with zipfile.ZipFile(csv_zip, 'r') as z:
    with z.open("SnapshotSerengeti_v2_1_annotations.csv") as f:
        df_head = pd.read_csv(f, nrows=100)
        print("\nAnnotations columns (total", len(df_head.columns), "):")
        for col in df_head.columns:
            print(" ", col)

    with z.open("SnapshotSerengeti_v2_1_images.csv") as f:
        df_img_head = pd.read_csv(f, nrows=10)
        print("\nImages columns:")
        for col in df_img_head.columns:
            print(" ", col)

    # Let's count total rows and inspect species distribution by reading chunks of annotations
    print("\nReading chunk of annotations to check species and seasons...")
    species_counter = {}
    seasons = set()
    total_rows = 0
    with z.open("SnapshotSerengeti_v2_1_annotations.csv") as f:
        for chunk in pd.read_csv(f, usecols=["season", "site", "question__species"], chunksize=100000):
            total_rows += len(chunk)
            for sp in chunk["question__species"].dropna().unique():
                species_counter[sp] = species_counter.get(sp, 0) + int((chunk["question__species"] == sp).sum())
            seasons.update(chunk["season"].dropna().unique())
            if total_rows >= 500000: # sample 500k to be fast
                break

    print(f"Total rows inspected in sample: {total_rows}")
    print("Seasons observed in sample:", sorted(list(seasons)))
    print("Top 25 species in sample:")
    for sp, cnt in sorted(species_counter.items(), key=lambda x: x[1], reverse=True)[:25]:
        print(f"  {sp}: {cnt:,}")
