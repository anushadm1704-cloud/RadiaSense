"""Lightweight localization from Grad-CAM (weakly-supervised segmentation).

For true instance segmentation, fine-tune torchvision's Mask R-CNN
(torchvision.models.detection.maskrcnn_resnet50_fpn) on annotated data and
swap it in here. This module also provides the Dice metric used for evaluation.
"""
import numpy as np


def cam_to_mask(cam: np.ndarray, thr: float = 0.6) -> np.ndarray:
    return cam >= thr


def mask_bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def dice_score(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    return float((2 * inter + eps) / (pred.sum() + gt.sum() + eps))


def describe_location(mask: np.ndarray) -> str:
    """Rough position description. 'image-left' = patient's right (radiographic convention)."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return "no focal region"
    h, w = mask.shape
    cy, cx = ys.mean() / h, xs.mean() / w
    v = "upper" if cy < 0.33 else "mid" if cy < 0.66 else "lower"
    s = "image-left" if cx < 0.4 else "image-right" if cx > 0.6 else "central"
    return f"{v} {s} region"
