"""
Test CV saliency detection on camera traps
"""
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

lion_path = Path("assets/images/camera_traps/ct_lion_savanna.jpg")
img = Image.open(lion_path).convert("RGB")
img_np = np.array(img)
h, w, _ = img_np.shape
gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

# Check edges
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 40, 120)

# Dilate edges to connect animal body contours
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
dilated = cv2.dilate(edges, kernel, iterations=2)
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

boxes = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    if (bw * bh) > (w * h * 0.02) and by + bh < h - 30: # exclude bottom banner
        boxes.append((bx, by, bw, bh, area))

print(f"Dilated edge boxes found: {len(boxes)}")
for b in boxes[:5]:
    print(f"  Box: {b}")

empty_path = Path("assets/images/camera_traps/ct_empty_wind_grass.jpg")
img_e = Image.open(empty_path).convert("RGB")
gray_e = cv2.cvtColor(np.array(img_e), cv2.COLOR_RGB2GRAY)
blur_e = cv2.GaussianBlur(gray_e, (5, 5), 0)
edges_e = cv2.Canny(blur_e, 40, 120)
dilated_e = cv2.dilate(edges_e, kernel, iterations=2)
contours_e, _ = cv2.findContours(dilated_e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boxes_e = []
for cnt in contours_e:
    bx, by, bw, bh = cv2.boundingRect(cnt)
    if (bw * bh) > (w * h * 0.05) and by + bh < h - 30:
        boxes_e.append((bx, by, bw, bh))
print(f"Empty grass boxes found: {len(boxes_e)}")
