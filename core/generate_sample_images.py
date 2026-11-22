"""
WILDLENS - Curated Camera Trap Image Generator
Generates realistic sample camera-trap images with infrared noise,
timestamp banners, and wildlife silhouettes for demonstration and testing.
"""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from core.config import SAMPLE_IMG_DIR


def ensure_sample_images():
    """Generates realistic camera-trap test images if they do not exist."""
    SAMPLE_IMG_DIR.mkdir(parents=True, exist_ok=True)
    
    samples = [
        ("tiger_trail_ir.jpg", "Bengal Tiger", True, "2024-11-14 23:42:18", "21°C", "CT-Z1-01"),
        ("elephant_dawn.jpg", "Asian Elephant", True, "2024-11-20 05:48:02", "18°C", "CT-Z1-02"),
        ("leopard_rocky.jpg", "Indian Leopard", True, "2024-12-02 19:15:40", "22°C", "CT-Z1-03"),
        ("chital_herd.jpg", "Spotted Deer (Chital)", True, "2024-12-10 08:30:11", "26°C", "CT-Z2-02"),
        ("empty_wind_branches.jpg", "Empty / Blank", False, "2024-12-14 14:10:05", "29°C", "CT-Z2-01"),
        ("empty_night_fog.jpg", "Empty / Blank", False, "2024-12-18 02:22:50", "15°C", "CT-Z3-01"),
    ]
    
    for filename, species, has_animal, timestamp_str, temp_str, station_id in samples:
        filepath = SAMPLE_IMG_DIR / filename
        if filepath.exists():
            continue
            
        w, h = 800, 520
        # Create base realistic background
        is_night = ("23:" in timestamp_str or "02:" in timestamp_str or "19:" in timestamp_str)
        
        if is_night:
            # Monochromatic IR camera trap background (grays and deep shadows)
            base = np.random.normal(55, 12, (h, w)).astype(np.uint8)
            # Add ground foliage gradients
            for y in range(h):
                factor = (y / h) ** 1.5
                base[y, :] = np.clip(base[y, :] * (0.6 + factor * 0.8), 20, 160).astype(np.uint8)
            img = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
        else:
            # Day / Dusk color background (earthy greens and browns)
            base_g = np.random.normal(70, 15, (h, w)).astype(np.uint8)
            base_r = np.random.normal(55, 12, (h, w)).astype(np.uint8)
            base_b = np.random.normal(40, 10, (h, w)).astype(np.uint8)
            img = cv2.merge([base_b, base_g, base_r])
            
        # Draw environmental vegetation textures
        for _ in range(35):
            x1 = np.random.randint(0, w)
            y1 = np.random.randint(h // 3, h)
            x2 = x1 + np.random.randint(-40, 40)
            y2 = y1 + np.random.randint(30, 120)
            color = (30, 45, 30) if not is_night else (40, 40, 40)
            cv2.line(img, (x1, y1), (x2, y2), color, thickness=np.random.randint(2, 6))

        # If animal present, draw distinct animal contour/silhouette
        if has_animal:
            cx, cy = int(w * 0.52), int(h * 0.58)
            if "Tiger" in species:
                # Orange/gold body with black stripes
                cv2.ellipse(img, (cx, cy), (160, 90), 0, 0, 360, (25, 120, 210), -1)
                cv2.circle(img, (cx + 140, cy - 40), 55, (25, 120, 210), -1)
                # Stripes
                for sx in range(cx - 120, cx + 120, 22):
                    cv2.line(img, (sx, cy - 80), (sx + 10, cy + 80), (15, 20, 25), 6)
            elif "Elephant" in species:
                # Large gray mass with trunk
                cv2.ellipse(img, (cx, cy), (210, 140), 0, 0, 360, (110, 110, 110), -1)
                cv2.circle(img, (cx - 180, cy - 20), 85, (100, 100, 100), -1)
                cv2.ellipse(img, (cx - 240, cy + 60), (30, 90), 20, 0, 360, (95, 95, 95), -1)
            elif "Leopard" in species:
                # Sleek feline with rosettes
                cv2.ellipse(img, (cx, cy), (130, 65), -10, 0, 360, (60, 140, 180), -1)
                cv2.circle(img, (cx + 110, cy - 30), 42, (60, 140, 180), -1)
                for _ in range(25):
                    rx = np.random.randint(cx - 100, cx + 100)
                    ry = np.random.randint(cy - 40, cy + 40)
                    cv2.circle(img, (rx, ry), 5, (20, 30, 40), 2)
            elif "Deer" in species or "Chital" in species:
                # Graceful cervid with white spots
                cv2.ellipse(img, (cx, cy), (110, 60), 0, 0, 360, (40, 110, 170), -1)
                cv2.circle(img, (cx - 80, cy - 50), 35, (40, 110, 170), -1)
                for _ in range(18):
                    sx = np.random.randint(cx - 80, cx + 80)
                    sy = np.random.randint(cy - 35, cy + 35)
                    cv2.circle(img, (sx, sy), 3, (240, 240, 240), -1)
        else:
            # Empty frame: emphasize moving branches or foggy thermal artifact
            cv2.ellipse(img, (int(w * 0.4), int(h * 0.3)), (80, 25), 35, 0, 360, (45, 60, 45), -1)

        # Convert to PIL to draw professional Reconyx/Bushnell camera-trap bottom bar
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        # Camera trap black banner at bottom
        banner_h = 32
        draw.rectangle([(0, h - banner_h), (w, h)], fill=(10, 15, 12))
        
        banner_text = f"WILDLENS SENSOR | STN: {station_id} | {timestamp_str} | TEMP: {temp_str} | BAT: 94%"
        draw.text((16, h - banner_h + 8), banner_text, fill=(210, 230, 215))
        
        # Top-left camera stamp
        draw.text((16, 12), f"CAMERA-TRAP ID: {station_id}", fill=(240, 240, 240))
        
        pil_img.save(filepath, quality=90)


if __name__ == "__main__":
    ensure_sample_images()
    print("Sample camera-trap images verified.")
