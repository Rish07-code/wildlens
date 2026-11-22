"""
Extract full categories list from SnapshotSerengeti_S1-11_v2.1.json
"""
import zipfile
import json
import re
from pathlib import Path

json_zip = list(Path("data/snapshot_serengeti/raw").glob("*.json*.zip"))[0]
with zipfile.ZipFile(json_zip, 'r') as z:
    with z.open("SnapshotSerengeti_S1-11_v2.1.json") as f:
        # Read first 128KB to parse info and categories
        header = f.read(128 * 1024).decode('utf-8', errors='ignore')
        # Find categories list
        cat_match = re.search(r'"categories":\s*(\[.*?\])\s*,\s*"', header, re.DOTALL)
        if cat_match:
            cats = json.loads(cat_match.group(1))
            print(f"Total categories found: {len(cats)}")
            for c in cats:
                print(f"  ID {c['id']}: {c['name']}")
        else:
            print("Categories block not matched in first 128KB")
