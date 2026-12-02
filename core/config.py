"""
WILDLENS - Core Configuration and Domain Registry
Focused on Snapshot Serengeti (Seasons 1-11) Conservation Research
with support for regional comparative datasets.
"""
from pathlib import Path
from typing import Dict, Any, List

# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
CSS_DIR = ASSETS_DIR / "css"
IMAGES_DIR = ASSETS_DIR / "images"
SPECIES_IMG_DIR = IMAGES_DIR / "species"
CAMERA_TRAPS_DIR = IMAGES_DIR / "camera_traps"
DATA_DIR = BASE_DIR / "data"
SERENGETI_DIR = DATA_DIR / "snapshot_serengeti"
PROCESSED_SERENGETI_DIR = SERENGETI_DIR / "processed"
RAW_SERENGETI_DIR = SERENGETI_DIR / "raw"

# Scientific Visual Palettes - Natural Forest & Savanna Conservation
DARK_THEME_COLORS = {
    "mode": "dark",
    "bg_main": "#0A110D",          # Deep charcoal green
    "bg_sidebar": "#0E1612",       # Sidebar surface
    "bg_card": "#121A15",          # Elevated card background
    "bg_card_hover": "#17241C",    # Subtle card hover
    "bg_elevated": "#1C2B22",      # Highlight elements
    "bg_inset": "rgba(14, 22, 18, 0.72)",
    "border_subtle": "rgba(82, 183, 136, 0.18)",
    "border_accent": "rgba(46, 204, 113, 0.40)",
    "emerald": "#2ECC71",          # Natural vibrant emerald
    "sage": "#52B788",             # Muted sage
    "mint": "#74C69D",             # Soft mint
    "savanna_gold": "#E9C46A",     # Serengeti dry savanna gold
    "acacia_amber": "#F4A261",     # Warm amber
    "alert_coral": "#E76F51",      # Non-invasive alert
    "alert_crimson": "#E63946",    # Critical alert
    "text_primary": "#F4F7F5",     # Crisp warm off-white
    "text_secondary": "#A3B8AC",   # Readable secondary text
    "text_muted": "#6C8275",       # Metadata text
    "chart_grid": "rgba(82, 183, 136, 0.10)",
    "chart_zero": "rgba(82, 183, 136, 0.15)",
    "hover_bg": "#1A2821",
    "hover_text": "#F4F7F5",
    "marker_line": "#0A110D",
    "scale_low": "#1B4D36",
    "scale_mid": "#162B1F",
    "scale_high": "#2ECC71",
    "cm_scale": ["#0A110D", "#162B1F", "#2ECC71"],
    "cm_text": "#F4F7F5",
}

LIGHT_THEME_COLORS = {
    "mode": "light",
    "bg_main": "#F4F7F5",          # Soft botanical off-white
    "bg_sidebar": "#EAF0EC",       # Subtle sage-tinted sidebar
    "bg_card": "#FFFFFF",          # Crisp white elevated card
    "bg_card_hover": "#F8FBF9",    # Soft hover tint
    "bg_elevated": "#E1EDE6",      # Active pill / elevated fill
    "bg_inset": "#EEF4F0",         # Inset telemetry blocks
    "border_subtle": "rgba(27, 94, 58, 0.16)",
    "border_accent": "rgba(25, 135, 84, 0.38)",
    "emerald": "#198754",          # High-contrast conservation emerald
    "sage": "#2D6A4F",             # Deep forest sage
    "mint": "#1E7A52",             # Accessible botanical green
    "savanna_gold": "#9A6700",     # Rich savanna ochre (readable on light bg)
    "acacia_amber": "#C26A1B",     # Warm ochre amber
    "alert_coral": "#D95D39",      # Crisp coral
    "alert_crimson": "#C92A2A",    # Crisp crimson
    "text_primary": "#112118",     # Deep forest ink
    "text_secondary": "#3D5748",   # Slate forest green
    "text_muted": "#5C7566",       # Muted metadata slate
    "chart_grid": "rgba(27, 94, 58, 0.10)",
    "chart_zero": "rgba(27, 94, 58, 0.18)",
    "hover_bg": "#FFFFFF",
    "hover_text": "#112118",
    "marker_line": "#FFFFFF",
    "scale_low": "#B7E4C7",
    "scale_mid": "#74C69D",
    "scale_high": "#198754",
    "cm_scale": ["#EBF5EF", "#A7DEC0", "#52B788"],
    "cm_text": "#112118",
}

# Preserve THEME_COLORS symbol for backward compatibility
THEME_COLORS = DARK_THEME_COLORS

# Standardized Plotly Conservation Colorway
PLOTLY_THEME_COLORWAY = [
    "#2ECC71",  # Emerald Green
    "#52B788",  # Sage
    "#E9C46A",  # Savanna Gold
    "#74C69D",  # Mint
    "#E76F51",  # Terra Cotta
    "#83C5BE",  # Soft Teal
    "#2A9D8F",  # Deep Teal
    "#F4A261",  # Amber
    "#457B9D",  # Steel Blue
    "#B7E4C7",  # Pale Green
]

PLOTLY_THEME_COLORWAY_LIGHT = [
    "#198754",  # Conservation Emerald
    "#2D6A4F",  # Deep Sage
    "#D49A2A",  # Savanna Gold
    "#40916C",  # Forest Mint
    "#D95D39",  # Terra Cotta
    "#2A9D8F",  # Deep Teal
    "#457B9D",  # Steel Blue
    "#C26A1B",  # Amber
    "#52B788",  # Soft Sage
    "#1B4332",  # Pine Green
]


def get_theme_mode() -> str:
    """Returns active UI theme ('dark' or 'light') from Streamlit session state."""
    try:
        import streamlit as st
        return "light" if st.session_state.get("theme_mode", "dark") == "light" else "dark"
    except Exception:
        return "dark"


def get_active_theme_colors() -> Dict[str, Any]:
    """Returns active color palette dict based on current session theme."""
    return LIGHT_THEME_COLORS if get_theme_mode() == "light" else DARK_THEME_COLORS


def get_plotly_layout(title: str = "", height: int = 400) -> Dict[str, Any]:
    """
    Standardized Plotly conservation layout synchronized with active theme.
    Safely initializes coloraxis to prevent KeyError exceptions.
    """
    palette = get_active_theme_colors()
    is_light = palette["mode"] == "light"
    colorway = PLOTLY_THEME_COLORWAY_LIGHT if is_light else PLOTLY_THEME_COLORWAY
    return {
        "template": "plotly_white" if is_light else "plotly_dark",
        "title": {
            "text": f"<b>{title}</b>" if title else "",
            "font": {"family": "Plus Jakarta Sans, -apple-system, sans-serif", "size": 14, "color": palette["text_primary"]},
            "x": 0.02,
            "xanchor": "left"
        },
        "paper_bgcolor": palette["bg_card"],
        "plot_bgcolor": palette["bg_card"],
        "font": {"family": "Plus Jakarta Sans, -apple-system, sans-serif", "color": palette["text_secondary"], "size": 12},
        "colorway": colorway,
        "height": height,
        "margin": {"l": 55, "r": 28, "t": 64, "b": 48},
        "xaxis": {
            "automargin": True,
            "gridcolor": palette["chart_grid"],
            "zerolinecolor": palette["chart_zero"],
            "tickfont": {"color": palette["text_muted"], "size": 11},
            "title": {"font": {"color": palette["text_secondary"], "size": 12}},
        },
        "yaxis": {
            "automargin": True,
            "gridcolor": palette["chart_grid"],
            "zerolinecolor": palette["chart_zero"],
            "tickfont": {"color": palette["text_muted"], "size": 11},
            "title": {"font": {"color": palette["text_secondary"], "size": 12}},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1,
            "title": {"text": ""},
            "font": {"color": palette["text_secondary"], "size": 11}
        },
        "hoverlabel": {
            "bgcolor": palette["hover_bg"],
            "bordercolor": palette["emerald"],
            "font": {"family": "Plus Jakarta Sans, sans-serif", "color": palette["hover_text"]}
        },
        # Safe default coloraxis configuration prevents KeyError: 'coloraxis'
        "coloraxis": {
            "showscale": False,
            "colorbar": {"tickfont": {"color": palette["text_secondary"]}}
        }
    }


# ==============================================================================
# SNAPSHOT SERENGETI OFFICIAL SPECIES REGISTRY
# ==============================================================================
# Maps canonical species names to all dataset annotation variations in Snapshot Serengeti
SPECIES_ALIASES: Dict[str, List[str]] = {
    "Lion (Panthera leo)": ["Lion (Female)", "Lion (Male)", "Lion (Cub)", "Lion", "Lion (Panthera leo)"],
    "Lion": ["Lion (Female)", "Lion (Male)", "Lion (Cub)", "Lion", "Lion (Panthera leo)"],
}

SPECIES_CANONICAL_MAP: Dict[str, str] = {
    "lion": "Lion (Panthera leo)",
    "lion (female)": "Lion (Panthera leo)",
    "lion (male)": "Lion (Panthera leo)",
    "lion (cub)": "Lion (Panthera leo)",
    "lion female": "Lion (Panthera leo)",
    "lion male": "Lion (Panthera leo)",
    "lion cub": "Lion (Panthera leo)",
    "lionfemale": "Lion (Panthera leo)",
    "lionmale": "Lion (Panthera leo)",
    "panthera leo": "Lion (Panthera leo)",
    "wildebeest": "Blue Wildebeest",
    "blue wildebeest": "Blue Wildebeest",
    "zebra": "Plains Zebra",
    "plains zebra": "Plains Zebra",
    "gazellethomsons": "Thomson's Gazelle",
    "thomsons_gazelle": "Thomson's Gazelle",
    "thomsons gazelle": "Thomson's Gazelle",
    "thomson's gazelle": "Thomson's Gazelle",
    "gazellegrants": "Grant's Gazelle",
    "grants_gazelle": "Grant's Gazelle",
    "grants gazelle": "Grant's Gazelle",
    "grant's gazelle": "Grant's Gazelle",
    "buffalo": "African Buffalo",
    "african buffalo": "African Buffalo",
    "elephant": "African Elephant",
    "african elephant": "African Elephant",
    "giraffe": "Maasai Giraffe",
    "maasai giraffe": "Maasai Giraffe",
    "hartebeest": "Hartebeest (Kongoni)",
    "hartebeest (kongoni)": "Hartebeest (Kongoni)",
    "guineafowl": "Helmeted Guineafowl",
    "guineafowl": "Helmeted Guineafowl",
    "helmeted guineafowl": "Helmeted Guineafowl",
    "hyenaspotted": "Spotted Hyena",
    "spotted hyena": "Spotted Hyena",
    "hyenastriped": "Striped Hyena",
    "striped hyena": "Striped Hyena",
    "hyenabrown": "Brown Hyena",
    "brown hyena": "Brown Hyena",
    "leopard": "African Leopard",
    "african leopard": "African Leopard",
    "warthog": "Common Warthog",
    "common warthog": "Common Warthog",
    "baboon": "Olive Baboon",
    "olive baboon": "Olive Baboon",
    "hippopotamus": "Hippopotamus",
    "cheetah": "Cheetah",
    "dikdik": "Kirk's Dik-dik",
    "kirk's dik-dik": "Kirk's Dik-dik",
}

def resolve_species_to_dataset(species_name: str) -> List[str]:
    """Returns all matching raw species labels in the Snapshot Serengeti dataset."""
    return SPECIES_ALIASES.get(species_name, [species_name])

def canonicalize_species_name(raw_name: str) -> str:
    """Maps dataset sub-labels and aliases to canonical registry names."""
    if not raw_name or not isinstance(raw_name, str):
        return "Unknown Wildlife"
    s = raw_name.strip()
    if s in ["Lion (Female)", "Lion (Male)", "Lion (Cub)", "Lion"]:
        return "Lion (Panthera leo)"
    if s in SPECIES_REGISTRY:
        return s
    cleaned = s.lower().replace("-", "").replace("_", " ").strip()
    for k, v in SPECIES_CANONICAL_MAP.items():
        if cleaned == k.lower().replace("-", "").replace("_", " ").strip():
            return v
    return s

SPECIES_REGISTRY: Dict[str, Dict[str, Any]] = {
    "Blue Wildebeest": {
        "scientific_name": "Connochaetes taurinus",
        "iucn_status": "Least Concern",
        "iucn_code": "LC",
        "trophic_level": "Herbivore (Grazer)",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_priority": "High (Keystone Migrant)",
        "typical_weight_kg": "140 - 250",
        "home_range_km2": "Seasonal Migration (>1000 km)",
        "photo": "wildebeest.jpg",
        "description": "The keystone species of the Serengeti-Mara ecosystem. 1.5 million individuals undergo the Great Annual Migration following rainfall patterns."
    },
    "Plains Zebra": {
        "scientific_name": "Equus quagga",
        "iucn_status": "Near Threatened",
        "iucn_code": "NT",
        "trophic_level": "Herbivore (Bulk Grazer)",
        "activity_pattern": "Diurnal",
        "conservation_priority": "Monitoring",
        "typical_weight_kg": "220 - 320",
        "home_range_km2": "200 - 800",
        "photo": "zebra.jpg",
        "description": "Pioneering bulk grazer that digests coarser grasses, facilitating selective feeding by wildebeest and gazelles in the grazing succession."
    },
    "Thomson's Gazelle": {
        "scientific_name": "Eudorcas thomsonii",
        "iucn_status": "Least Concern",
        "iucn_code": "LC",
        "trophic_level": "Small Herbivore",
        "activity_pattern": "Diurnal",
        "conservation_priority": "Monitoring",
        "typical_weight_kg": "15 - 28",
        "home_range_km2": "10 - 40",
        "photo": "thomsons_gazelle.jpg",
        "description": "Abundant small gazelle feeding on short nutritious grasses. The primary prey item supporting Serengeti cheetah and jackal populations."
    },
    "African Elephant": {
        "scientific_name": "Loxodonta africana",
        "iucn_status": "Endangered",
        "iucn_code": "EN",
        "trophic_level": "Megaherbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_priority": "Critical",
        "typical_weight_kg": "3000 - 6000",
        "home_range_km2": "200 - 1500",
        "photo": "elephant.jpg",
        "description": "Landscape architect whose browsing converts woodlands into open savanna. Heavily monitored for anti-poaching and corridor connectivity."
    },
    "Lion (Panthera leo)": {
        "scientific_name": "Panthera leo",
        "iucn_status": "Vulnerable",
        "iucn_code": "VU",
        "trophic_level": "Apex Predator",
        "activity_pattern": "Nocturnal / Crepuscular",
        "conservation_priority": "Critical",
        "typical_weight_kg": "130 - 225",
        "home_range_km2": "50 - 400",
        "photo": "lion.jpg",
        "description": "Dominant social apex felid in the Serengeti, living in territorial prides. Key indicator of prey biomass density and ecosystem integrity."
    },
    "Cheetah": {
        "scientific_name": "Acinonyx jubatus",
        "iucn_status": "Vulnerable",
        "iucn_code": "VU",
        "trophic_level": "Carnivore",
        "activity_pattern": "Diurnal",
        "conservation_priority": "High",
        "typical_weight_kg": "35 - 65",
        "home_range_km2": "50 - 150",
        "photo": "cheetah.jpg",
        "description": "Specialized open-plains courser adapted for high-speed diurnal hunting, avoiding interference competition from nocturnal lions and hyenas."
    },
    "African Leopard": {
        "scientific_name": "Panthera pardus pardus",
        "iucn_status": "Vulnerable",
        "iucn_code": "VU",
        "trophic_level": "Apex Predator",
        "activity_pattern": "Nocturnal",
        "conservation_priority": "High",
        "typical_weight_kg": "35 - 70",
        "home_range_km2": "15 - 50",
        "photo": "leopard.jpg",
        "description": "Solitary, arboreal ambush predator frequenting rocky kopjes and riverine acacia woodlands along the Seronera valley."
    },
    "Spotted Hyena": {
        "scientific_name": "Crocuta crocuta",
        "iucn_status": "Least Concern",
        "iucn_code": "LC",
        "trophic_level": "Carnivore / Scavenger",
        "activity_pattern": "Nocturnal",
        "conservation_priority": "Stable",
        "typical_weight_kg": "45 - 80",
        "home_range_km2": "40 - 250",
        "photo": "hyena.jpg",
        "description": "Highly social clan carnivore and bone-crushing scavenger possessing exceptional intelligence and endurance hunting capabilities."
    },
    "African Buffalo": {
        "scientific_name": "Syncerus caffer",
        "iucn_status": "Near Threatened",
        "iucn_code": "NT",
        "trophic_level": "Large Herbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_priority": "Medium",
        "typical_weight_kg": "500 - 900",
        "home_range_km2": "50 - 200",
        "photo": "buffalo.jpg",
        "description": "Formidable bovine dependent on daily surface water, frequenting woodlands and river corridors in tight defensive herds."
    },
    "Maasai Giraffe": {
        "scientific_name": "Giraffa camelopardalis tippelskirchi",
        "iucn_status": "Endangered",
        "iucn_code": "EN",
        "trophic_level": "Large Browser",
        "activity_pattern": "Diurnal",
        "conservation_priority": "High",
        "typical_weight_kg": "800 - 1400",
        "home_range_km2": "40 - 120",
        "photo": "giraffe.jpg",
        "description": "The world's tallest mammal, specialized for high canopy browsing on prickly acacia trees across open woodlands."
    },
    "Common Warthog": {
        "scientific_name": "Phacochoerus africanus",
        "iucn_status": "Least Concern",
        "iucn_code": "LC",
        "trophic_level": "Omnivore",
        "activity_pattern": "Diurnal",
        "conservation_priority": "Monitoring",
        "typical_weight_kg": "50 - 100",
        "home_range_km2": "2 - 10",
        "photo": "warthog.jpg",
        "description": "Diurnal suid that kneels on padded forelegs to feed on short grasses and roots; retreats into aardvark burrows at night."
    },
    "Hippopotamus": {
        "scientific_name": "Hippopotamus amphibius",
        "iucn_status": "Vulnerable",
        "iucn_code": "VU",
        "trophic_level": "Semi-aquatic Herbivore",
        "activity_pattern": "Nocturnal",
        "conservation_priority": "High",
        "typical_weight_kg": "1300 - 2500",
        "home_range_km2": "5 - 15",
        "photo": "hippopotamus.jpg",
        "description": "Spends daylight submerged in river pools (Retima Hippo Pool) and emerges at night to graze up to 40 kg of savanna grasses."
    }
}

# Representative Snapshot Serengeti Camera Trap Grid Sites (225 total in dataset)
# Includes all local research camera-trap stations plus inactive/empty reference stations
SERENGETI_CORE_SITES: List[Dict[str, Any]] = [
    {"site": "B04", "name": "B04 - Seronera North Ridge", "sector": "Central Plains", "split": "Train", "status": "Active", "lat": -2.355, "lon": 34.825},
    {"site": "B08", "name": "B08 - Gol Kopjes Open Plain", "sector": "Central Plains", "split": "Train", "status": "Active", "lat": -2.410, "lon": 34.960},
    {"site": "B10", "name": "B10 - Eastern Plains Boundary", "sector": "Central Plains", "split": "Train", "status": "Active", "lat": -2.430, "lon": 34.980},
    {"site": "C01", "name": "C01 - Moru Kopjes Rhino Sector", "sector": "Southern Woodlands", "split": "Val", "status": "Active", "lat": -2.520, "lon": 34.805},
    {"site": "C05", "name": "C05 - Seronera River Confluence", "sector": "Central Plains", "split": "Train", "status": "Active", "lat": -2.380, "lon": 34.850},
    {"site": "C09", "name": "C09 - Maasai Kopjes Pass", "sector": "Central Plains", "split": "Val", "status": "Active", "lat": -2.398, "lon": 34.910},
    {"site": "D03", "name": "D03 - Mara River Crossing Approach", "sector": "Northern Savanna", "split": "Val", "status": "Active", "lat": -2.180, "lon": 34.845},
    {"site": "D04", "name": "D04 - Lobo Hills Ridge", "sector": "Northern Savanna", "split": "Train", "status": "Active", "lat": -2.200, "lon": 34.870},
    {"site": "E01", "name": "E01 - Acacia Woodland Fringe", "sector": "Southern Woodlands", "split": "Val", "status": "Active", "lat": -2.485, "lon": 34.780},
    {"site": "E02", "name": "E02 - Kusini Short Grass Plains", "sector": "Southern Woodlands", "split": "Train", "status": "Active", "lat": -2.510, "lon": 34.750},
    {"site": "E03", "name": "E03 - Lake Ndutu Drainage Basin", "sector": "Southern Woodlands", "split": "Train", "status": "Active", "lat": -2.530, "lon": 34.730},
    {"site": "F05", "name": "F05 - Simba Kopje Outcrop", "sector": "Central Plains", "split": "Val", "status": "Active", "lat": -2.340, "lon": 34.890},
    {"site": "F08", "name": "F08 - Naabi Hill Gate Sector", "sector": "Southern Plains", "split": "Train", "status": "Active", "lat": -2.550, "lon": 34.900},
    {"site": "G06", "name": "G06 - Grumeti Riverine Thicket", "sector": "Western Corridor", "split": "Val", "status": "Active", "lat": -2.290, "lon": 34.720},
    {"site": "A04", "name": "A04 - Northern Frontier Border (Inactive)", "sector": "Northern Savanna", "split": "Train", "status": "Inactive", "lat": -2.120, "lon": 34.800},
]
