from pathlib import Path
import torch
from torch.utils.data import Dataset
from .utils import load_image


class ChestDataset(Dataset):
    """Reads a dataframe with column 'image' + one 0/1 column per label."""

    def __init__(self, df, image_dir, labels, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(self.image_dir / row["image"])
        if self.transform:
            img = self.transform(img)
        y = torch.tensor(row[self.labels].values.astype("float32"))
        return img, y
