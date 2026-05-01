from pathlib import Path
from config import UCSD_PROCESSED_DIR


def count_images(folder: Path):
    if not folder.exists():
        return 0

    total = 0
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        total += len(list(folder.glob(ext)))
    return total


if __name__ == "__main__":
    for split in ["train", "val", "test", "test_gt"]:
        folder = UCSD_PROCESSED_DIR / split
        print(f"{split}: {count_images(folder)} images")