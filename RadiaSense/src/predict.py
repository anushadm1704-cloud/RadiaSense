import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image

import config
from .gradcam import GradCAM, overlay_heatmap
from .model import build_model, get_target_layer
from .report import generate_report
from .segmentation import cam_to_mask, describe_location, mask_bbox
from .utils import eval_transform, load_image


class Analyzer:
    def __init__(self, ckpt_path=config.CKPT_PATH):
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No trained model at {ckpt_path}. Train first, e.g.:\n"
                "  python scripts/make_demo_data.py\n  python train.py --demo")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.labels = ckpt["labels"]
        self.backbone = ckpt["backbone"]
        self.model = build_model(self.backbone, len(self.labels), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.cam = GradCAM(self.model, get_target_layer(self.model, self.backbone))
        self.tf = eval_transform(config.IMG_SIZE)

    def analyze(self, img: Image.Image, threshold=config.THRESHOLD, max_regions=3):
        img = img.convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        cam, logits = self.cam.generate(x, class_idx=None)
        probs_t = torch.sigmoid(logits).cpu()
        probs = {l: float(p) for l, p in zip(self.labels, probs_t)}

        ranked = sorted(probs, key=probs.get, reverse=True)
        flagged = [l for l in ranked if probs[l] >= threshold][:max_regions] or ranked[:1]
        regions, boxes, top_cam = {}, {}, None
        for l in flagged:
            c, _ = self.cam.generate(x, class_idx=self.labels.index(l))
            mask = cam_to_mask(c)
            regions[l] = describe_location(mask)
            boxes[l] = mask_bbox(mask)
            if top_cam is None:
                top_cam = c
        overlay = overlay_heatmap(img.resize((config.IMG_SIZE, config.IMG_SIZE)), top_cam)
        return {
            "probabilities": probs,
            "regions": regions,
            "boxes": boxes,
            "heatmap": overlay,
            "report": generate_report(probs, regions, threshold),
        }


def audit_log(filename: str, data: bytes, result: dict):
    """Append-only audit trail (no image content / patient data stored)."""
    config.LOG_DIR.mkdir(exist_ok=True)
    top = max(result["probabilities"], key=result["probabilities"].get)
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "file": filename,
             "sha256": hashlib.sha256(data).hexdigest(), "top_finding": top,
             "confidence": round(result["probabilities"][top], 4)}
    with open(config.LOG_DIR / "audit.log", "a") as f:
        f.write(json.dumps(entry) + "\n")
