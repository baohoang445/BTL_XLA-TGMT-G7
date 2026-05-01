import cv2
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

from config import (
    UCSD_PROCESSED_DIR,
    VIDEO_OUTPUT_DIR,
    METRIC_OUTPUT_DIR,
    AE_MODEL_DIR,
    AE_MODEL_NAME,
    IMG_SIZE,
    YOLO_MODEL_NAME,
    YOLO_CONF_THRES,
    YOLO_IOU_THRES,
    YOLO_PERSON_CLASS_ID,
)

from train_autoencoder import ConvAutoEncoder, create_pixel_mask


def make_dirs():
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_gray_image(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return img


def read_color_image(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return img


def get_test_frames():
    test_dir = UCSD_PROCESSED_DIR / "test"
    image_paths = sorted(list(test_dir.glob("*.jpg")))

    if len(image_paths) == 0:
        raise ValueError(f"Không tìm thấy ảnh test trong: {test_dir}")

    return image_paths


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Đang dùng GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Đang dùng CPU")
    return device


def load_ae_model(device):
    model_path = AE_MODEL_DIR / AE_MODEL_NAME

    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy AutoEncoder model: {model_path}")

    model = ConvAutoEncoder().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model


def load_best_thresholds():
    frame_metric_path = METRIC_OUTPUT_DIR / "autoencoder_frame_metrics.csv"
    seg_metric_path = METRIC_OUTPUT_DIR / "autoencoder_segmentation_metrics.csv"

    if not frame_metric_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {frame_metric_path}. Hãy chạy train_autoencoder.py trước."
        )

    if not seg_metric_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {seg_metric_path}. Hãy chạy train_autoencoder.py trước."
        )

    frame_df = pd.read_csv(frame_metric_path)
    seg_df = pd.read_csv(seg_metric_path)

    frame_threshold = float(frame_df["Best_Threshold"].iloc[0])

    if "Best_Segmentation_Percentile" in seg_df.columns:
        seg_percentile = float(seg_df["Best_Segmentation_Percentile"].iloc[0])
    else:
        seg_percentile = 99.0

    return frame_threshold, seg_percentile


def compute_ae_anomaly(ae_model, device, frame_gray, frame_threshold, seg_percentile):
    resized = cv2.resize(frame_gray, (IMG_SIZE, IMG_SIZE))
    img_float = resized.astype(np.float32) / 255.0

    input_tensor = torch.from_numpy(img_float).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        recon = ae_model(input_tensor)

    recon_img = recon.squeeze().cpu().numpy()

    error_map = np.abs(img_float - recon_img)

    top_k_threshold = np.percentile(error_map, 99)
    top_error_pixels = error_map[error_map >= top_k_threshold]
    anomaly_score = float(np.mean(top_error_pixels))

    is_anomaly = int(anomaly_score > frame_threshold)

    mask = create_pixel_mask(error_map, percentile=seg_percentile)

    return anomaly_score, is_anomaly, mask, error_map


def resize_mask_to_frame(mask, frame_shape):
    h, w = frame_shape[:2]
    mask_resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return mask_resized


def draw_anomaly_overlay(frame, mask):
    overlay = frame.copy()

    mask_resized = resize_mask_to_frame(mask, frame.shape)

    overlay[mask_resized > 0] = [0, 0, 255]

    output = cv2.addWeighted(frame, 0.70, overlay, 0.30, 0)

    return output


def draw_tracking_results(frame, results):
    unique_ids = []

    if len(results) == 0:
        return frame, unique_ids

    result = results[0]

    if result.boxes is None:
        return frame, unique_ids

    boxes = result.boxes

    for box in boxes:
        cls_id = int(box.cls[0].cpu().numpy())

        if cls_id != YOLO_PERSON_CLASS_ID:
            continue

        conf = float(box.conf[0].cpu().numpy())
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

        if box.id is not None:
            track_id = int(box.id[0].cpu().numpy())
            unique_ids.append(track_id)
            label = f"ID {track_id} person {conf:.2f}"
        else:
            track_id = -1
            label = f"person {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 0), 2)

        cv2.rectangle(
            frame,
            (x1, max(0, y1 - 24)),
            (min(frame.shape[1], x1 + 160), y1),
            (0, 180, 0),
            -1,
        )

        cv2.putText(
            frame,
            label,
            (x1 + 4, y1 - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return frame, unique_ids


def run_full_pipeline():
    make_dirs()

    device = get_device()

    image_paths = get_test_frames()
    print(f"Tổng số frame test: {len(image_paths)}")

    frame_threshold, seg_percentile = load_best_thresholds()

    print(f"Frame anomaly threshold: {frame_threshold:.8f}")
    print(f"Segmentation percentile: {seg_percentile}")

    print("Đang tải YOLOv8 + AutoEncoder...")

    yolo_model = YOLO(YOLO_MODEL_NAME)
    ae_model = load_ae_model(device)

    first_frame = read_color_image(image_paths[0])
    h, w = first_frame.shape[:2]

    video_path = VIDEO_OUTPUT_DIR / "full_pipeline_ucsd_ped2.mp4"
    csv_path = METRIC_OUTPUT_DIR / "full_pipeline_results.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 10
    video_writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))

    logs = []
    all_track_ids = set()

    start_time = time.time()

    print("Đang chạy full pipeline YOLO + Tracking + AutoEncoder...")

    for frame_idx, img_path in enumerate(tqdm(image_paths, desc="Full Pipeline")):
        frame_color = read_color_image(img_path)
        frame_gray = cv2.cvtColor(frame_color, cv2.COLOR_BGR2GRAY)

        anomaly_score, is_anomaly, mask, _ = compute_ae_anomaly(
            ae_model=ae_model,
            device=device,
            frame_gray=frame_gray,
            frame_threshold=frame_threshold,
            seg_percentile=seg_percentile,
        )

        # Overlay vùng bất thường
        output_frame = draw_anomaly_overlay(frame_color.copy(), mask)

        # YOLO tracking
        results = yolo_model.track(
            source=frame_color,
            conf=YOLO_CONF_THRES,
            iou=YOLO_IOU_THRES,
            classes=[YOLO_PERSON_CLASS_ID],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            device=0 if torch.cuda.is_available() else "cpu",
        )

        output_frame, track_ids = draw_tracking_results(output_frame, results)

        for tid in track_ids:
            all_track_ids.add(tid)

        person_count = len(track_ids)

        if is_anomaly == 1:
            cv2.rectangle(output_frame, (0, 0), (w, 42), (0, 0, 180), -1)
            cv2.putText(
                output_frame,
                f"ALERT: ABNORMAL BEHAVIOR | Score: {anomaly_score:.6f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.rectangle(output_frame, (0, 0), (w, 42), (0, 120, 0), -1)
            cv2.putText(
                output_frame,
                f"NORMAL | Score: {anomaly_score:.6f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            output_frame,
            f"Frame: {frame_idx} | Persons: {person_count} | Tracks: {len(all_track_ids)}",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        video_writer.write(output_frame)

        logs.append({
            "frame_idx": frame_idx,
            "image_name": img_path.name,
            "anomaly_score": anomaly_score,
            "is_anomaly": is_anomaly,
            "person_count": person_count,
            "track_ids": ",".join([str(x) for x in track_ids]),
            "num_total_tracks_so_far": len(all_track_ids),
        })

    video_writer.release()

    total_time = time.time() - start_time
    avg_fps = len(image_paths) / total_time if total_time > 0 else 0

    df = pd.DataFrame(logs)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    abnormal_count = int(df["is_anomaly"].sum())
    normal_count = len(df) - abnormal_count

    summary_path = METRIC_OUTPUT_DIR / "full_pipeline_summary.csv"

    summary = {
        "total_frames": len(df),
        "abnormal_frames": abnormal_count,
        "normal_frames": normal_count,
        "abnormal_ratio": abnormal_count / len(df),
        "total_unique_tracks": len(all_track_ids),
        "avg_persons_per_frame": float(df["person_count"].mean()),
        "avg_fps": avg_fps,
        "frame_threshold": frame_threshold,
        "segmentation_percentile": seg_percentile,
    }

    pd.DataFrame([summary]).to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\nHoàn tất full pipeline.")
    print(f"Video output: {video_path}")
    print(f"CSV output: {csv_path}")
    print(f"Summary output: {summary_path}")
    print(f"Tổng số frame: {len(df)}")
    print(f"Frame bất thường: {abnormal_count}")
    print(f"Frame bình thường: {normal_count}")
    print(f"Tổng số track ID duy nhất: {len(all_track_ids)}")
    print(f"Số người trung bình/frame: {df['person_count'].mean():.2f}")
    print(f"FPS trung bình full pipeline: {avg_fps:.2f}")


if __name__ == "__main__":
    run_full_pipeline()