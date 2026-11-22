"""
Inspection script for Snapshot Serengeti research archives
"""
import zipfile
import json
import io
import pandas as pd
from pathlib import Path

raw_dir = Path("data/snapshot_serengeti/raw")

print("=== 1. Inspecting SnapshotSerengetiSplits_v0.json ===")
splits_path = raw_dir / "SnapshotSerengetiSplits_v0.json"
if splits_path.exists():
    with open(splits_path, "r", encoding="utf-8") as f:
        splits_data = json.load(f)
    print("Splits keys:", list(splits_data.keys()))
    for k, v in splits_data.items():
        if isinstance(v, list):
            print(f"  {k}: list of length {len(v)}, sample: {v[:5]}")
        elif isinstance(v, dict):
            print(f"  {k}: dict with keys {list(v.keys())[:5]}")
        else:
            print(f"  {k}: {v}")

print("\n=== 2. Inspecting SnapshotSerengeti_S1-11_v2_1.csv (2).zip ===")
csv_zip = list(raw_dir.glob("*.csv*.zip"))[0]
print("Found CSV zip:", csv_zip.name)
with zipfile.ZipFile(csv_zip, 'r') as z:
    infolist = z.infolist()
    for info in infolist:
        print(f"  File in zip: {info.filename}, uncompressed size: {info.file_size:,} bytes")
        
    # Read the first few lines of each CSV without full decompression
    for info in infolist:
        if info.filename.endswith(".csv"):
            print(f"\n--- Sample from {info.filename} ---")
            with z.open(info.filename) as f:
                # Read first 5 lines
                for i in range(5):
                    line = f.readline().decode('utf-8', errors='ignore')
                    print(f"  L{i+1}: {line.strip()[:140]}")

print("\n=== 3. Inspecting SnapshotSerengeti_S1-11_v2_1.json (1).zip ===")
json_zip = list(raw_dir.glob("*.json*.zip"))[0]
print("Found JSON zip:", json_zip.name)
with zipfile.ZipFile(json_zip, 'r') as z:
    for info in z.infolist():
        print(f"  File in zip: {info.filename}, uncompressed size: {info.file_size:,} bytes")
