"""CLI inference:  python predict.py path/to/xray.png"""
import sys
from pathlib import Path

import config
from src.predict import Analyzer
from src.utils import load_image

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python predict.py <image.png|.jpg|.dcm>")
    an = Analyzer()
    res = an.analyze(load_image(sys.argv[1]))
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    out = config.OUTPUT_DIR / (Path(sys.argv[1]).stem + "_gradcam.png")
    res["heatmap"].save(out)
    for k, v in sorted(res["probabilities"].items(), key=lambda t: -t[1]):
        print(f"{k:14s} {v:.3f}")
    print("\n" + res["report"])
    print("\nHeatmap saved to", out)
