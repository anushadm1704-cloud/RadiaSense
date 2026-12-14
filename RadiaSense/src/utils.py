from pathlib import Path
import numpy as np
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_image(path) -> Image.Image:
    """Load PNG/JPG or DICOM (.dcm) as an RGB PIL image."""
    path = Path(path)
    if path.suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:  # multi-frame / color: take first frame
            arr = arr[0] if arr.shape[-1] not in (3, 4) else arr.mean(-1)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255.0
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = 255.0 - arr
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return Image.open(path).convert("RGB")


def eval_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(7),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
