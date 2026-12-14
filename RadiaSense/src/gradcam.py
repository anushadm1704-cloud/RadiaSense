import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from matplotlib import cm


class GradCAM:
    """Gradient-weighted Class Activation Mapping."""

    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        self.grads = None
        target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def generate(self, x, class_idx=None):
        """x: (1,3,H,W). Returns (cam HxW in [0,1] numpy, logits (C,) tensor)."""
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits[0].argmax())
            logits[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, logits.detach()[0]


def overlay_heatmap(img: Image.Image, cam: np.ndarray, alpha=0.45) -> Image.Image:
    """Blend a jet heatmap on top of the original image."""
    img = img.convert("RGB")
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    heat = (cm.jet(np.asarray(cam_img) / 255.0)[..., :3] * 255).astype(np.uint8)
    blended = (1 - alpha) * np.asarray(img, dtype=np.float32) + alpha * heat.astype(np.float32)
    return Image.fromarray(blended.astype(np.uint8))
