"""
Quick peek at SnapshotSerengeti_S1-11_v2.1.json structure
"""
import zipfile
from pathlib import Path

json_zip = list(Path("data/snapshot_serengeti/raw").glob("*.json*.zip"))[0]
with zipfile.ZipFile(json_zip, 'r') as z:
    with z.open("SnapshotSerengeti_S1-11_v2.1.json") as f:
        # Read first 2048 bytes
        header = f.read(2048).decode('utf-8', errors='ignore')
        print("JSON Header Preview:")
        print(header[:1000])
