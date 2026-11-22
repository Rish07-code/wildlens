"""
Automated Wikipedia search & download for remaining African wildlife photos
"""
import urllib.request
import urllib.parse
import json
from pathlib import Path
from PIL import Image, ImageDraw

SPECIES_IMG_DIR = Path("assets/images/species")
TRAP_IMG_DIR = Path("assets/images/camera_traps")
ATTR_FILE = Path("assets/attribution/ATTRIBUTION.md")

targets = {
    "cheetah.jpg": "Cheetah",
    "hyena.jpg": "Spotted hyena",
    "buffalo.jpg": "African buffalo",
    "warthog.jpg": "Common warthog",
    "hippopotamus.jpg": "Hippopotamus",
    "thomsons_gazelle.jpg": "Thomson's gazelle",
    "baboon.jpg": "Olive baboon",
    "impala.jpg": "Impala",
    "ct_empty_savanna_grass.jpg": "Serengeti National Park",
}

headers = {'User-Agent': 'WildLensResearchBot/1.0 (contact@wildlens-research.org)'}

def get_page_image_url(query):
    search_url = f"https://en.wikipedia.org/w/api.php?action=query&titles={urllib.parse.quote(query)}&prop=pageimages&format=json&pithumbsize=1000"
    try:
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            pages = data.get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                if "thumbnail" in pdata:
                    return pdata["thumbnail"]["source"]
    except Exception as e:
        print(f"Error fetching for {query}: {e}")
    return None

for fname, query in targets.items():
    dest = (SPECIES_IMG_DIR if "ct_" not in fname else TRAP_IMG_DIR) / fname
    if not dest.exists():
        print(f"Searching image for: {query} -> {fname}...")
        img_url = get_page_image_url(query)
        if img_url:
            print(f"  Found URL: {img_url}")
            try:
                req = urllib.request.Request(img_url, headers=headers)
                with urllib.request.urlopen(req, timeout=20) as r, open(dest, "wb") as f:
                    f.write(r.read())
                print(f"  [SAVED] {fname} ({dest.stat().st_size:,} bytes)")
            except Exception as e:
                print(f"  [ERROR] {fname}: {e}")
        else:
            print(f"  [NOT FOUND] {query}")

# Also format camera traps for newly downloaded animals
new_traps = [
    ("cheetah.jpg", "ct_cheetah_kopje.jpg", "F05", "2013-02-11 07:15:48", "22°C"),
    ("hyena.jpg", "ct_hyena_night.jpg", "B10", "2012-11-20 22:30:14", "19°C"),
    ("buffalo.jpg", "ct_buffalo_clearing.jpg", "C01", "2012-04-15 14:10:02", "30°C"),
    ("warthog.jpg", "ct_warthog_burrow.jpg", "E03", "2013-06-18 10:25:33", "28°C"),
    ("ct_empty_savanna_grass.jpg", "ct_empty_wind_grass.jpg", "B08", "2013-05-19 13:20:11", "31°C"),
]

for src_name, dest_name, site, dt_str, temp_str in new_traps:
    src_path = SPECIES_IMG_DIR / src_name if (SPECIES_IMG_DIR / src_name).exists() else TRAP_IMG_DIR / src_name
    dest_path = TRAP_IMG_DIR / dest_name
    if src_path.exists() and not dest_path.exists():
        try:
            img = Image.open(src_path).convert("RGB").resize((800, 533), Image.Resampling.LANCZOS)
            w, h = img.size
            draw = ImageDraw.Draw(img)
            draw.rectangle([(0, h - 32), (w, h)], fill=(12, 16, 14))
            draw.text((16, h - 24), f"RECONYX HC500 | SITE: {site} | {dt_str} | TEMP: {temp_str} | BATT: 98% OK", fill=(220, 240, 225))
            draw.text((16, 14), f"SNAPSHOT SERENGETI: {site}", fill=(240, 240, 240))
            img.save(dest_path, quality=88)
            print(f"  [FORMATTED TRAP] {dest_name}")
        except Exception as e:
            print(f"Error formatting {dest_name}: {e}")

print("Complete!")
