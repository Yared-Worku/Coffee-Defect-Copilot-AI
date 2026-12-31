import csv
import hashlib
import json
import random
from pathlib import Path
from PIL import Image

RAW_DIR = Path("data/raw/kaggle_17_defects")
MAP_PATH = Path("data/manifests/label_map.json")
OUT_CSV = Path("data/manifests/dataset_manifest.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_splits(items: list[dict], seed: int = 42) -> None:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {}
    for row in items:
        by_label.setdefault(row["canonical_label"], []).append(row)

    for rows in by_label.values():
        rng.shuffle(rows)
        n = len(rows)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        for i, row in enumerate(rows):
            if i < n_train:
                row["split"] = "train"
            elif i < n_train + n_val:
                row["split"] = "val"
            else:
                row["split"] = "test"


def main() -> None:
    label_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    mappings = label_map["mappings"]

    seen_hashes: dict[str, dict] = {}
    rows: list[dict] = []
    dropped_dups = 0

    for folder in sorted([p for p in RAW_DIR.iterdir() if p.is_dir()]):
        raw_label = folder.name
        canonical = mappings[raw_label]
        for path in sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]):
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    width, height = img.size
            except Exception:
                continue

            digest = sha256_file(path)
            if digest in seen_hashes:
                dropped_dups += 1
                first = seen_hashes[digest]
                if first["canonical_label"] != canonical:
                    print(
                        f"WARNING cross-label dup: {path.as_posix()} ({canonical}) "
                        f"matches {first['image_path']} ({first['canonical_label']})"
                    )
                continue

            row = {
                "image_path": path.as_posix(),
                "raw_label": raw_label,
                "canonical_label": canonical,
                "width": width,
                "height": height,
                "sha256": digest,
                "split": "",
            }
            seen_hashes[digest] = row
            rows.append(row)

    assign_splits(rows, seed=42)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "raw_label", "canonical_label", "width", "height", "sha256", "split"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    split_counts: dict[str, int] = {}
    for r in rows:
        split_counts[r["split"]] = split_counts.get(r["split"], 0) + 1

    print(f"Wrote {len(rows)} unique rows to {OUT_CSV} (dropped {dropped_dups} exact duplicates)")
    print("Splits:", dict(sorted(split_counts.items())))


if __name__ == "__main__":
    main()
