import cv2
import shutil
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np

from config import UCSD_RAW_DIR, UCSD_PROCESSED_DIR, IMG_SIZE, VAL_RATIO, FRAME_EXT


def make_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def read_image(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File không tồn tại: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Không đọc được ảnh, file có thể bị hỏng: {path}")

    return img


def write_image(path, img):
    path = Path(path)

    ext = path.suffix
    success, encoded_img = cv2.imencode(ext, img)

    if not success:
        raise ValueError(f"Không encode được ảnh: {path}")

    encoded_img.tofile(str(path))

    if not path.exists():
        raise ValueError(f"Lưu ảnh thất bại: {path}")


def preprocess_frame(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def collect_images(folder: Path):
    """
    Dùng cho train folder bình thường.
    """
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    files = []
    for ext in exts:
        files.extend(folder.rglob(ext))
    return sorted(files)


def collect_test_frames_only(test_dir: Path):
    """
    Chỉ lấy frame test thật trong Test001, Test002,...
    Không lấy các thư mục ground truth dạng Test001_gt.
    """
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    files = []

    for sub_dir in sorted(test_dir.iterdir()):
        if not sub_dir.is_dir():
            continue

        # Bỏ qua thư mục ground truth
        if sub_dir.name.endswith("_gt"):
            continue

        # Chỉ lấy các folder Test001, Test002,...
        if not sub_dir.name.startswith("Test"):
            continue

        for ext in exts:
            files.extend(sub_dir.glob(ext))

    return sorted(files)


def collect_test_gt_masks(test_dir: Path):
    """
    Lấy ground truth mask trong Test001_gt, Test002_gt,...
    """
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    files = []

    for sub_dir in sorted(test_dir.iterdir()):
        if not sub_dir.is_dir():
            continue

        if not sub_dir.name.endswith("_gt"):
            continue

        for ext in exts:
            files.extend(sub_dir.glob(ext))

    return sorted(files)


def split_train_val(image_paths, val_ratio=0.2):
    random.seed(42)
    image_paths = list(image_paths)
    random.shuffle(image_paths)

    val_size = int(len(image_paths) * val_ratio)
    val_paths = image_paths[:val_size]
    train_paths = image_paths[val_size:]

    return train_paths, val_paths


def build_output_name(img_path: Path, prefix: str):
    """
    Giữ thông tin video gốc trong tên file để sau này dễ đối chiếu.
    Ví dụ:
    data/raw/UCSDped2/Test/Test001/001.tif
    -> test_Test001_001.jpg
    """
    parent_name = img_path.parent.name
    stem = img_path.stem
    return f"{prefix}_{parent_name}_{stem}{FRAME_EXT}"


def save_images(image_paths, output_dir: Path, prefix: str):
    make_dir(output_dir)

    for img_path in tqdm(image_paths, desc=f"Processing {prefix}"):
        img = read_image(img_path)
        img = preprocess_frame(img)

        out_name = build_output_name(img_path, prefix)
        out_path = output_dir / out_name

        write_image(out_path, img)

    saved_files = list(output_dir.glob(f"*{FRAME_EXT}"))
    print(f"Đã lưu {len(saved_files)} ảnh vào: {output_dir}")


def save_gt_masks(mask_paths, output_dir: Path, prefix: str = "gt"):
    """
    Lưu ground truth mask riêng.
    Mask được resize về IMG_SIZE x IMG_SIZE và nhị phân hóa 0/255.
    """
    make_dir(output_dir)

    for mask_path in tqdm(mask_paths, desc="Processing ground truth masks"):
        mask = read_image(mask_path)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # Nhị phân hóa mask: pixel > 0 là bất thường
        mask = (mask > 0).astype(np.uint8) * 255

        out_name = build_output_name(mask_path, prefix)
        out_path = output_dir / out_name

        write_image(out_path, mask)

    saved_files = list(output_dir.glob(f"*{FRAME_EXT}"))
    print(f"Đã lưu {len(saved_files)} ground truth mask vào: {output_dir}")


def preprocess_ucsd_ped2():
    train_dir = UCSD_RAW_DIR / "Train"
    test_dir = UCSD_RAW_DIR / "Test"

    if not train_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_dir}")

    if not test_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục test: {test_dir}")

    # Train chỉ lấy ảnh bình thường trong Train
    train_images = collect_images(train_dir)

    # Test tách riêng frame thật và ground truth mask
    test_images = collect_test_frames_only(test_dir)
    test_gt_masks = collect_test_gt_masks(test_dir)

    print(f"Số frame train ban đầu: {len(train_images)}")
    print(f"Số frame test thật: {len(test_images)}")
    print(f"Số ground truth mask: {len(test_gt_masks)}")

    train_paths, val_paths = split_train_val(train_images, VAL_RATIO)

    if UCSD_PROCESSED_DIR.exists():
        shutil.rmtree(UCSD_PROCESSED_DIR)

    save_images(train_paths, UCSD_PROCESSED_DIR / "train", "train")
    save_images(val_paths, UCSD_PROCESSED_DIR / "val", "val")
    save_images(test_images, UCSD_PROCESSED_DIR / "test", "test")

    if len(test_gt_masks) > 0:
        save_gt_masks(test_gt_masks, UCSD_PROCESSED_DIR / "test_gt", "gt")
    else:
        print("Không tìm thấy ground truth mask.")

    print("Hoàn tất tiền xử lý UCSD Ped2.")


if __name__ == "__main__":
    preprocess_ucsd_ped2()