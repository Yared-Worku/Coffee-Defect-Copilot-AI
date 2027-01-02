import argparse
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.models.classifier import build_classifier
from src.train import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict coffee defect class from an image.")
    parser.add_argument("image", help="Path to a coffee bean image")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_model_weighted.pt")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    label_to_idx = ckpt["label_to_idx"]
    idx_to_label = {i: label for label, i in label_to_idx.items()}

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    img = Image.open(Path(args.image)).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    model = build_classifier(num_classes=len(label_to_idx), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
        top_probs, top_indices = torch.topk(probs, k=min(args.top_k, len(idx_to_label)))

    print(f"Image: {args.image}")
    print(f"Checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch')}, val_acc={ckpt.get('val_acc', 0):.3f})")
    for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), start=1):
        print(f"  {rank}. {idx_to_label[idx]:<16} {prob:.3f}")


if __name__ == "__main__":
    main()
