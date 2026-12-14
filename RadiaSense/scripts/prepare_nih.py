"""Convert NIH ChestX-ray14 'Data_Entry_2017.csv' into data/labels.csv.

    python scripts/prepare_nih.py --entry Data_Entry_2017.csv --images /path/to/images
Images are expected inside --images (flat folder). Only existing files are kept.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

ap = argparse.ArgumentParser()
ap.add_argument("--entry", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--limit", type=int, default=0, help="optional max rows (for quick tests)")
a = ap.parse_args()

df = pd.read_csv(a.entry)
df = df[df["Image Index"].map(lambda f: (Path(a.images) / f).exists())]
if a.limit:
    df = df.head(a.limit)
out = pd.DataFrame({"image": df["Image Index"]})
for p in config.PATHOLOGIES:
    out[p] = df["Finding Labels"].str.contains(p).astype(int)
out.to_csv(config.LABELS_CSV, index=False)
print(f"Saved {len(out)} rows to {config.LABELS_CSV}. Train with:\n"
      f"  python train.py --images \"{a.images}\"")
