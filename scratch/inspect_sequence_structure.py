"""
Inspect images CSV and annotations CSV structure
"""
import zipfile
import pandas as pd
from pathlib import Path

csv_zip = Path("data/snapshot_serengeti/raw/SnapshotSerengeti_S1-11_v2_1.csv (2).zip")
with zipfile.ZipFile(csv_zip, 'r') as z:
    with z.open("SnapshotSerengeti_v2_1_images.csv") as f:
        df_img = pd.read_csv(f, nrows=20)
        print("Images sample (first 20 rows):")
        print(df_img)

    with z.open("SnapshotSerengeti_v2_1_annotations.csv") as f:
        df_ann = pd.read_csv(f, nrows=20)
        print("\nAnnotations sample (first 20 rows):")
        print(df_ann[["capture_id", "season", "site", "roll", "capture", "capture_date_local", "capture_time_local", "question__species"]])
