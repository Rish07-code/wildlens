"""
Extract full species list and basic stats from SnapshotSerengeti_v2_1_annotations.csv
"""
import zipfile
import pandas as pd
from pathlib import Path

csv_zip = list(Path("data/snapshot_serengeti/raw").glob("*.csv*.zip"))[0]
species_counts = {}
seasons_counts = {}
sites = set()

print(f"Reading full CSV from {csv_zip.name} in chunks...")
with zipfile.ZipFile(csv_zip, 'r') as z:
    with z.open("SnapshotSerengeti_v2_1_annotations.csv") as f:
        chunk_idx = 0
        for chunk in pd.read_csv(f, usecols=["season", "site", "question__species"], chunksize=150000):
            chunk_idx += 1
            sp_vc = chunk["question__species"].value_counts()
            for sp, cnt in sp_vc.items():
                species_counts[sp] = species_counts.get(sp, 0) + cnt
            sn_vc = chunk["season"].value_counts()
            for sn, cnt in sn_vc.items():
                seasons_counts[sn] = seasons_counts.get(sn, 0) + cnt
            sites.update(chunk["site"].dropna().unique())
            print(f"  Processed chunk {chunk_idx} (rows: {chunk_idx * 150000:,})...")

print("\n--- ALL SEASONS AND ROW COUNTS ---")
for sn, cnt in sorted(seasons_counts.items()):
    print(f"  Season {sn}: {cnt:,} annotations")

print(f"\nTotal unique camera sites: {len(sites)}")

print(f"\n--- ALL UNIQUE SPECIES ({len(species_counts)}) ---")
for sp, cnt in sorted(species_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {sp}: {cnt:,}")
