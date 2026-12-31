import csv
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset


class CoffeeDefectDataset(Dataset):
    def __init__(self, manifest_path: str | Path, split: str, transform=None, label_to_idx: dict[str, int] | None = None):
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform

        with self.manifest_path.open("r", newline="", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))

        if label_to_idx is None:
            classes = sorted({r["canonical_label"] for r in all_rows})
            self.label_to_idx = {label: i for i, label in enumerate(classes)}
        else:
            self.label_to_idx = dict(label_to_idx)

        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        self.rows = [r for r in all_rows if r["split"] == split]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img_path = Path(row["image_path"])
        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        target = self.label_to_idx[row["canonical_label"]]
        return image, target
