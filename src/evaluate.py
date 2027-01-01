import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.dataset import CoffeeDefectDataset
from src.models.classifier import build_classifier
from src.train import get_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/dataset_manifest.csv")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_model.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    label_to_idx = ckpt["label_to_idx"]
    idx_to_label = {i: label for label, i in label_to_idx.items()}
    num_classes = len(label_to_idx)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    ds = CoffeeDefectDataset(args.manifest, args.split, transform=eval_tfm, label_to_idx=label_to_idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_classifier(num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images).argmax(dim=1)

            correct += (preds == targets).sum().item()
            total += targets.size(0)
            for t, p in zip(targets.cpu(), preds.cpu()):
                confusion[t, p] += 1

    acc = correct / max(total, 1)
    print(f"Checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch')}, val_acc={ckpt.get('val_acc', 0):.3f})")
    print(f"Split: {args.split} | samples={total} | acc={acc:.3f}\n")

    print(f"{'Class':<16} {'Support':>7} {'Correct':>7} {'Recall':>8} {'Precision':>9}")
    print("-" * 52)
    for i in range(num_classes):
        support = confusion[i].sum().item()
        tp = confusion[i, i].item()
        pred_total = confusion[:, i].sum().item()
        recall = tp / support if support else 0.0
        precision = tp / pred_total if pred_total else 0.0
        print(f"{idx_to_label[i]:<16} {support:>7} {tp:>7} {recall:>8.3f} {precision:>9.3f}")

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(confusion)


if __name__ == "__main__":
    main()
