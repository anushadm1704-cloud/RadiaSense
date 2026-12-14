from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"
MODEL_DIR = ROOT / "models"
CKPT_PATH = MODEL_DIR / "radiasense.pt"
OUTPUT_DIR = ROOT / "outputs"
LOG_DIR = ROOT / "logs"

# Multi-label chest X-ray pathologies (subset of NIH ChestX-ray14)
PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
]

IMG_SIZE = 224
THRESHOLD = 0.5
