"""Train the multi-label chest X-ray classifier.

Demo (synthetic data, runs on CPU in ~minutes):
    python scripts/make_demo_data.py
    python train.py --demo
Real data (NIH ChestX-ray14): see README.
"""
import argparse
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from src.dataset import ChestDataset
from src.model import build_model
from src.utils import eval_transform, train_transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="resnet50", choices=["resnet18", "resnet50", "vgg16"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--csv", default=str(config.LABELS_CSV))
    ap.add_argument("--images", default=str(config.IMAGE_DIR))
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--demo", action="store_true", help="resnet18 + 3 epochs for a quick test")
    a = ap.parse_args()
    if a.demo:
        a.backbone, a.epochs = "resnet18", 3

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    df = pd.read_csv(a.csv)
    labels = [l for l in config.PATHOLOGIES if l in df.columns]
    idx = np.random.permutation(len(df))
    cut = int(0.8 * len(df))
    tr, va = df.iloc[idx[:cut]], df.iloc[idx[cut:]]
    tl = DataLoader(ChestDataset(tr, a.images, labels, train_transform(config.IMG_SIZE)),
                    batch_size=a.batch, shuffle=True, num_workers=0)
    vl = DataLoader(ChestDataset(va, a.images, labels, eval_transform(config.IMG_SIZE)),
                    batch_size=a.batch, num_workers=0)

    model = build_model(a.backbone, len(labels), pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    crit = torch.nn.BCEWithLogitsLoss()
    best = -1.0
    config.MODEL_DIR.mkdir(exist_ok=True)

    for ep in range(1, a.epochs + 1):
        model.train(); run = 0.0
        for x, y in tqdm(tl, desc=f"epoch {ep}/{a.epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
            run += loss.item() * len(x)

        model.eval(); P, Y = [], []
        with torch.no_grad():
            for x, y in vl:
                P.append(torch.sigmoid(model(x.to(device))).cpu().numpy()); Y.append(y.numpy())
        P, Y = np.vstack(P), np.vstack(Y)
        aucs = [roc_auc_score(Y[:, i], P[:, i]) for i in range(len(labels)) if 0 < Y[:, i].sum() < len(Y)]
        mauc = float(np.mean(aucs)) if aucs else 0.0
        acc = float(((P >= 0.5) == (Y >= 0.5)).mean())
        print(f"epoch {ep}: loss={run/len(tr):.4f} val_acc={acc:.3f} val_mean_AUC={mauc:.3f}")
        if mauc >= best:
            best = mauc
            torch.save({"state_dict": model.state_dict(), "labels": labels, "backbone": a.backbone},
                       config.CKPT_PATH)
            print("  saved ->", config.CKPT_PATH)


if __name__ == "__main__":
    main()
