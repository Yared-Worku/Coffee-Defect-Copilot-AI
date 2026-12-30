import json
from pathlib import Path
from PIL import Image

RAW_DIR = Path("data/raw/kaggle_17_defects")
MAP_PATH = Path("data/manifests/label_map.json")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def main() -> None:
    label_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    mappings = label_map["mappings"]

    folders = sorted([p for p in RAW_DIR.iterdir() if p.is_dir()])
    unmapped_folders = [p.name for p in folders if p.name not in mappings]

    total = 0
    corrupt = []
    sizes = set()
    canonical_counts = {}

    for folder in folders:
        canonical = mappings.get(folder.name, "UNMAPPED")
        files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        valid_count = 0

        for f in files:
            try:
                with Image.open(f) as img:
                    img.verify()
                with Image.open(f) as img:
                    sizes.add(img.size)
                valid_count += 1
                total += 1
            except Exception as exc:
                corrupt.append((str(f), str(exc)))

        canonical_counts[canonical] = canonical_counts.get(canonical, 0) + valid_count
        print(f"{folder.name:24s} -> {canonical:15s} : {valid_count}")

    print("\n--- Summary ---")
    print(f"Total valid images: {total}")
    print(f"Unique image sizes (sample count): {len(sizes)}")
    print(f"Unmapped folders: {unmapped_folders}")
    print(f"Corrupt files: {len(corrupt)}")
    for path, err in corrupt[:10]:
        print(f"  CORRUPT: {path} ({err})")

    print("\n--- Canonical Counts ---")
    for k, v in sorted(canonical_counts.items()):
        print(f"  {k:15s}: {v}")

if __name__ == "__main__":
    main()
