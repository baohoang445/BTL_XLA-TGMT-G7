import cv2
import time
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

from config import (
    UCSD_PROCESSED_DIR,
    VIDEO_OUTPUT_DIR,
    METRIC_OUTPUT_DIR,
    YOLO_MODEL_DIR,
    YOLO_MODEL_NAME,
    YOLO_CONF_THRES,
    YOLO_IOU_THRES,
    YOLO_PERSON_CLASS_ID,
)


def make_dirs():
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_MODEL_DIR.mkdir(parents=True, exist_ok=True)


def get_test_frames():
    test_dir = UCSD_PROCESSED_DIR / "test"

    if not test_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục test đã xử lý: {test_dir}. "
            f"Hãy chạy preprocess_ucsd.py trước."
        )

    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    image_paths = []

    for ext in exts:
        image_paths.extend(test_dir.glob(ext))

    image_paths = sorted(image_paths)

    if len(image_paths) == 0:
        raise ValueError(
            f"Không tìm thấy ảnh trong {test_dir}. "
            f"Hãy kiểm tra lại bước preprocessing."
        )

    return image_paths


def draw_detection(frame, detections):
    """
    detections: list dict gồm bbox, conf, cls_name
    """
    person_count = 0

    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        conf = det["confidence"]
        cls_name = det["class_name"]

        person_count += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 0), 2)

        label = f"{cls_name} {conf:.2f}"
        cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + 130, y1), (0, 180, 0), -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"Persons: {person_count}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    return frame

def read_image_color(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File không tồn tại: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")

    return img


def run_yolo_detection():
    make_dirs()

    image_paths = get_test_frames()

    print(f"Tổng số frame test: {len(image_paths)}")
    print("Đang tải YOLOv8n pretrained...")

    model = YOLO(YOLO_MODEL_NAME)

    first_frame = read_image_color(image_paths[0])
    if first_frame is None:
        raise ValueError(f"Không đọc được frame đầu tiên: {image_paths[0]}")

    height, width = first_frame.shape[:2]

    video_path = VIDEO_OUTPUT_DIR / "yolo_detection_ucsd_ped2.mp4"
    csv_path = METRIC_OUTPUT_DIR / "yolo_detection_results.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 10
    video_writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    all_results = []

    start_time = time.time()

    for frame_idx, img_path in enumerate(tqdm(image_paths, desc="YOLO Detection")):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        results = model.predict(
            source=frame,
            conf=YOLO_CONF_THRES,
            iou=YOLO_IOU_THRES,
            classes=[YOLO_PERSON_CLASS_ID],
            verbose=False,
            device=0,
        )

        detections = []

        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes

            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())

                x1, y1, x2, y2 = xyxy.astype(int)

                det = {
                    "frame_idx": frame_idx,
                    "image_name": img_path.name,
                    "class_id": cls_id,
                    "class_name": model.names[cls_id],
                    "confidence": conf,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "bbox_width": x2 - x1,
                    "bbox_height": y2 - y1,
                }

                detections.append(det)
                all_results.append(det)

        annotated_frame = draw_detection(frame.copy(), detections)
        video_writer.write(annotated_frame)

    video_writer.release()

    total_time = time.time() - start_time
    avg_fps = len(image_paths) / total_time if total_time > 0 else 0

    df = pd.DataFrame(all_results)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\nHoàn tất YOLO Detection.")
    print(f"Video output: {video_path}")
    print(f"CSV output: {csv_path}")
    print(f"Tổng thời gian xử lý: {total_time:.2f} giây")
    print(f"FPS trung bình: {avg_fps:.2f}")

    if len(df) > 0:
        print("\nThống kê nhanh:")
        print(f"Tổng số bbox phát hiện: {len(df)}")
        print(f"Confidence trung bình: {df['confidence'].mean():.4f}")
        print(f"Confidence cao nhất: {df['confidence'].max():.4f}")
        print(f"Confidence thấp nhất: {df['confidence'].min():.4f}")
    else:
        print("Không phát hiện được người trong tập test. Cần kiểm tra lại frame hoặc giảm YOLO_CONF_THRES.")


if __name__ == "__main__":
    run_yolo_detection()