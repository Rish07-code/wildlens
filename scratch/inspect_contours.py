import cv2
import numpy as np
from PIL import Image
from pathlib import Path

lion_path = Path("assets/images/camera_traps/ct_lion_savanna.jpg")
img = Image.open(lion_path).convert("RGB")
img_np = np.array(img)
h, w, _ = img_np.shape
gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
print("Image shape:", img_np.shape)

# Static Saliency / Sobel / Variance
blur = cv2.GaussianBlur(gray, (7, 7), 0)
edges = cv2.Canny(blur, 30, 100)
kernel = np.ones((25, 25), np.uint8)
dilated = cv2.dilate(edges, kernel, iterations=3)
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("Contours found:", len(contours))
for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
    bx, by, bw, bh = cv2.boundingRect(cnt)
    print("Contour area:", cv2.contourArea(cnt), "bbox:", (bx, by, bw, bh), "bbox area %:", (bw*bh)/(w*h))
