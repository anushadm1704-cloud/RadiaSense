"""Create a small SYNTHETIC dataset so the whole pipeline runs without downloads.
Each pathology = a bright blob in a fixed region. Not medical data."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

N, S = 400, 224
rng = np.random.default_rng(0)
config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
centers = [(0.2 + 0.3 * (i % 3), 0.2 + 0.3 * ((i // 3) % 3)) for i in range(len(config.PATHOLOGIES))]
yy, xx = np.mgrid[0:S, 0:S]

rows = []
for n in range(N):
    img = rng.normal(0.3, 0.08, (S, S))
    y = (rng.random(len(config.PATHOLOGIES)) < 0.25).astype(int)
    for k, on in enumerate(y):
        if on:
            cx, cy = centers[k][0] * S, centers[k][1] * S
            img += 0.5 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 14 ** 2)))
    name = f"demo_{n:04d}.png"
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(config.IMAGE_DIR / name)
    rows.append([name] + list(y))

with open(config.LABELS_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image"] + config.PATHOLOGIES)
    w.writerows(rows)
print(f"Wrote {N} synthetic images to {config.IMAGE_DIR} and {config.LABELS_CSV}")
