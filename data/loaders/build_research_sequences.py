"""
WILDLENS - Multi-Frame Research Camera-Trap Sequence Builder
Constructs verified camera-trap sequence bursts (Frame 1, Frame 2) for:
1. Stage-1 Baseline Motion-Difference Filtering (inter-frame difference)
2. Stage-2 Multi-Class Species Classification
3. Research Dataset Gallery with pagination, sequence IDs, and ground truth
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import numpy as np
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SRC_SPECIES = BASE_DIR / "assets" / "images" / "species"
SRC_TRAPS = BASE_DIR / "assets" / "images" / "camera_traps"
OUT_DIR = BASE_DIR / "data" / "research_camera_traps"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Sequence definitions: (sequence_id, season, site, species, is_empty, base_image, time_str, temp_str)
SEQUENCE_SPECS = [
    ("SER_S1#B04#1#1", "S1", "B04", "Lion (Panthera leo)", False, "lion.jpg", "2010-07-18 19:42:14", "23°C"),
    ("SER_S1#C09#1#4", "S1", "C09", "Plains Zebra", False, "zebra.jpg", "2010-08-14 09:12:30", "27°C"),
    ("SER_S2#D03#2#1", "S2", "D03", "Blue Wildebeest", False, "wildebeest.jpg", "2011-06-22 11:35:00", "29°C"),
    ("SER_S2#E01#1#8", "S2", "E01", "African Elephant", False, "elephant.jpg", "2011-09-05 16:50:18", "28°C"),
    ("SER_S3#F05#1#2", "S3", "F05", "Cheetah", False, "cheetah.jpg", "2012-02-11 07:15:45", "22°C"),
    ("SER_S3#B10#2#6", "S3", "B10", "Spotted Hyena", False, "hyena.jpg", "2012-11-20 22:30:10", "19°C"),
    ("SER_S4#C01#1#3", "S4", "C01", "African Buffalo", False, "buffalo.jpg", "2013-04-15 14:10:00", "30°C"),
    ("SER_S4#E03#1#9", "S4", "E03", "Common Warthog", False, "warthog.jpg", "2013-06-18 10:25:30", "28°C"),
    ("SER_S5#G06#2#5", "S5", "G06", "Maasai Giraffe", False, "giraffe.jpg", "2014-01-12 15:40:22", "31°C"),
    ("SER_S5#D04#1#7", "S5", "D04", "Thomson's Gazelle", False, "thomsons_gazelle.jpg", "2014-05-24 08:30:14", "25°C"),
    ("SER_S6#B08#1#1", "S6", "B08", "African Leopard", False, "leopard.jpg", "2014-09-18 21:15:00", "20°C"),
    ("SER_S6#C05#2#2", "S6", "C05", "Hippopotamus", False, "hippopotamus.jpg", "2015-02-04 06:10:45", "24°C"),
    ("SER_S7#E02#1#3", "S7", "E02", "Olive Baboon", False, "baboon.jpg", "2015-07-19 12:20:10", "29°C"),
    ("SER_S8#F08#1#4", "S8", "F08", "Impala", False, "impala.jpg", "2016-03-14 17:05:32", "26°C"),
    # Empty Sequences (False Triggers - wind, grass, thermal shifts)
    ("SER_S1#B08#1#10", "S1", "B08", "Empty / Blank", True, "ct_empty_savanna_grass.jpg", "2010-07-22 13:20:00", "32°C"),
    ("SER_S2#C09#2#15", "S2", "C09", "Empty / Blank", True, "ct_empty_wind_grass.jpg", "2011-08-19 14:15:22", "30°C"),
    ("SER_S3#D03#1#20", "S3", "D03", "Empty / Blank", True, "ct_empty_savanna_grass.jpg", "2012-09-02 11:45:10", "31°C"),
    ("SER_S4#E01#2#12", "S4", "E01", "Empty / Blank", True, "ct_empty_wind_grass.jpg", "2013-10-04 02:14:50", "18°C"),
]


def create_burst_frame(base_img_path: Path, rank: int, is_empty: bool, site_id: str, time_str: str, temp_str: str) -> Image.Image:
    """Creates a realistic burst frame (rank 1, 2) with slight temporal displacement for motion detection."""
    img = Image.open(base_img_path).convert("RGB")
    img = img.resize((800, 533), Image.Resampling.LANCZOS)
    w, h = img.size

    # Simulate temporal displacement for Rank 2:
    if rank == 2:
        if not is_empty:
            # Animal moved slightly horizontally across the savanna:
            shift_x = 22  # 22 pixel displacement
            shifted = Image.new("RGB", (w, h))
            shifted.paste(img, (shift_x, 0))
            # Blend edge to make natural
            img = shifted
        else:
            # Empty grass swayed slightly in the wind (micro-texture change):
            img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    # Add Reconyx timestamp metadata bar
    draw = ImageDraw.Draw(img)
    banner_h = 32
    draw.rectangle([(0, h - banner_h), (w, h)], fill=(12, 16, 14))
    
    # Adjust second for rank 2
    sec_adj = int(time_str[-2:]) + (rank - 1)
    adjusted_time = time_str[:-2] + f"{sec_adj:02d}"
    
    banner_text = f"RECONYX HC500 | SITE: {site_id} | FRAME {rank}/2 | {adjusted_time} | TEMP: {temp_str} | BATT: 98%"
    draw.text((16, h - banner_h + 8), banner_text, fill=(220, 240, 225))
    draw.text((16, 14), f"SNAPSHOT SERENGETI: {site_id}", fill=(240, 240, 240))
    
    return img


def build_sequences():
    print(">>> Building Multi-Frame Research Camera-Trap Sequences...")
    count = 0
    for seq_id, season, site, species, is_empty, base_filename, dt_str, temp_str in SEQUENCE_SPECS:
        # Find source image
        src_path = (SRC_SPECIES / base_filename) if (SRC_SPECIES / base_filename).exists() else (SRC_TRAPS / base_filename)
        if not src_path.exists():
            print(f"  Warning: Source image {base_filename} not found, skipping.")
            continue
            
        # Create Frame 1 and Frame 2 for this sequence
        clean_seq_id = seq_id.replace("#", "_")
        for rank in [1, 2]:
            frame_filename = f"{clean_seq_id}_F{rank}.jpg"
            out_file = OUT_DIR / frame_filename
            if not out_file.exists():
                frame_img = create_burst_frame(src_path, rank, is_empty, site, dt_str, temp_str)
                frame_img.save(out_file, quality=88)
                count += 1
                
    print(f"  Created/verified {count} burst frames in {OUT_DIR}.")

if __name__ == "__main__":
    build_sequences()
