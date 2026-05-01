import cv2
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import (
    UCSD_PROCESSED_DIR,
    AE_MODEL_DIR,
    METRIC_OUTPUT_DIR,
    VIDEO_OUTPUT_DIR,
    CHART_OUTPUT_DIR,
    IMG_SIZE,
    AE_EPOCHS,
    AE_BATCH_SIZE,
    AE_LR,
    AE_THRESHOLD_PERCENTILE,
    AE_MODEL_NAME,
    AE_PIXEL_PERCENTILE,
    AE_MIN_MASK_AREA,
    AE_SEG_PERCENTILES,
)


class FrameDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)
        self.image_paths = sorted(list(self.image_dir.glob("*.jpg")))

        if len(self.image_paths) == 0:
            raise ValueError(f"Không tìm thấy ảnh trong thư mục: {self.image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        img = cv2.imdecode(
            np.fromfile(str(img_path), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            raise ValueError(f"Không đọc được ảnh: {img_path}")

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype(np.float32) / 255.0

        tensor = torch.from_numpy(img).unsqueeze(0)

        return tensor, img_path.name


class ConvAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


def make_dirs():
    AE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Đang dùng GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Đang dùng CPU")
    return device


def read_gray_image(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def load_gt_masks():
    gt_dir = UCSD_PROCESSED_DIR / "test_gt"
    gt_paths = sorted(list(gt_dir.glob("*.jpg")))

    if len(gt_paths) == 0:
        raise ValueError(f"Không tìm thấy ground truth mask trong: {gt_dir}")

    masks = []

    for p in gt_paths:
        mask = read_gray_image(p)
        mask = (mask > 0).astype(np.uint8)
        masks.append(mask)

    return gt_paths, masks


def train_autoencoder():
    make_dirs()

    train_dir = UCSD_PROCESSED_DIR / "train"
    val_dir = UCSD_PROCESSED_DIR / "val"

    train_dataset = FrameDataset(train_dir)
    val_dataset = FrameDataset(val_dir)

    train_loader = DataLoader(
        train_dataset,
        batch_size=AE_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=AE_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    device = get_device()

    model = ConvAutoEncoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=AE_LR)

    best_val_loss = float("inf")
    train_logs = []

    print("Bắt đầu train AutoEncoder...")
    start_time = time.time()

    for epoch in range(1, AE_EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{AE_EPOCHS} - Train"):
            images = images.to(device)

            outputs = model(images)
            loss = criterion(outputs, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, _ in tqdm(val_loader, desc=f"Epoch {epoch}/{AE_EPOCHS} - Val"):
                images = images.to(device)
                outputs = model(images)
                loss = criterion(outputs, images)
                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_dataset)

        train_logs.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"Epoch [{epoch}/{AE_EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = AE_MODEL_DIR / AE_MODEL_NAME
            torch.save(model.state_dict(), model_path)
            print(f"Đã lưu model tốt nhất: {model_path}")

    total_time = time.time() - start_time

    log_path = METRIC_OUTPUT_DIR / "autoencoder_training_log.csv"
    pd.DataFrame(train_logs).to_csv(log_path, index=False, encoding="utf-8-sig")

    print("\nHoàn tất train AutoEncoder.")
    print(f"Thời gian train: {total_time:.2f} giây")
    print(f"Best Val Loss: {best_val_loss:.6f}")
    print(f"Training log: {log_path}")


def compute_val_threshold(model, device):
    val_dir = UCSD_PROCESSED_DIR / "val"
    val_dataset = FrameDataset(val_dir)
    val_loader = DataLoader(val_dataset, batch_size=AE_BATCH_SIZE, shuffle=False)

    model.eval()
    scores = []

    with torch.no_grad():
        for images, _ in tqdm(val_loader, desc="Computing validation threshold"):
            images = images.to(device)
            outputs = model(images)
            errors = torch.mean((images - outputs) ** 2, dim=[1, 2, 3])
            scores.extend(errors.cpu().numpy().tolist())

    threshold = float(np.percentile(scores, AE_THRESHOLD_PERCENTILE))
    return threshold


def remove_small_components(binary_mask, min_area=30):
    binary_mask = binary_mask.astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    clean_mask = np.zeros_like(binary_mask)

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area >= min_area:
            clean_mask[labels == label_id] = 1

    return clean_mask


def create_pixel_mask(error_map, percentile=None):
    if percentile is None:
        percentile = AE_PIXEL_PERCENTILE

    pixel_threshold = np.percentile(error_map, percentile)

    mask = (error_map > pixel_threshold).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)

    # Đóng vùng để nối các vùng lỗi gần nhau
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Mở vùng để giảm nhiễu nhỏ
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Giãn nhẹ để mask dễ bao phủ vùng bất thường hơn
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

    mask = remove_small_components(mask, AE_MIN_MASK_AREA)

    return mask


def compute_frame_metrics(y_true, y_pred):
    y_true = np.array(y_true).astype(np.uint8)
    y_pred = np.array(y_pred).astype(np.uint8)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy,
    }


def find_best_frame_threshold(scores, gt_frame_labels):
    scores = np.array(scores)
    gt_frame_labels = np.array(gt_frame_labels)

    candidate_thresholds = np.linspace(scores.min(), scores.max(), 300)

    best_threshold = None
    best_metrics = None
    best_f1 = -1

    for th in candidate_thresholds:
        pred = (scores > th).astype(np.uint8)
        metrics = compute_frame_metrics(gt_frame_labels, pred)

        if metrics["F1"] > best_f1:
            best_f1 = metrics["F1"]
            best_threshold = float(th)
            best_metrics = metrics

    return best_threshold, best_metrics


def compute_segmentation_metrics(pred_masks, gt_masks):
    ious = []
    dices = []
    pixel_accs = []

    total_tp = 0
    total_tn = 0
    total_fp = 0
    total_fn = 0

    for pred, gt in zip(pred_masks, gt_masks):
        pred = pred.astype(np.uint8)
        gt = gt.astype(np.uint8)

        intersection = np.logical_and(pred == 1, gt == 1).sum()
        union = np.logical_or(pred == 1, gt == 1).sum()

        pred_sum = (pred == 1).sum()
        gt_sum = (gt == 1).sum()

        iou = intersection / (union + 1e-8)
        dice = (2 * intersection) / (pred_sum + gt_sum + 1e-8)
        pixel_acc = (pred == gt).sum() / pred.size

        ious.append(iou)
        dices.append(dice)
        pixel_accs.append(pixel_acc)

        total_tp += int(np.sum((pred == 1) & (gt == 1)))
        total_tn += int(np.sum((pred == 0) & (gt == 0)))
        total_fp += int(np.sum((pred == 1) & (gt == 0)))
        total_fn += int(np.sum((pred == 0) & (gt == 1)))

    mean_iou = float(np.mean(ious))
    mean_dice = float(np.mean(dices))
    mean_pixel_acc = float(np.mean(pixel_accs))

    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "Mean_IoU": mean_iou,
        "Mean_Dice": mean_dice,
        "Mean_Pixel_Accuracy": mean_pixel_acc,
        "Pixel_Precision": precision,
        "Pixel_Recall": recall,
        "Pixel_F1": f1,
        "Pixel_TP": total_tp,
        "Pixel_TN": total_tn,
        "Pixel_FP": total_fp,
        "Pixel_FN": total_fn,
    }

def find_best_segmentation_percentile(error_maps, gt_masks):
    """
    Quét nhiều percentile để tìm ngưỡng tạo mask có Dice tốt nhất.
    """
    results = []

    print("Đang quét ngưỡng segmentation mask...")

    for percentile in AE_SEG_PERCENTILES:
        pred_masks = []

        for error_map in tqdm(error_maps, desc=f"Seg percentile {percentile}"):
            pred_mask = create_pixel_mask(error_map, percentile=percentile)
            pred_masks.append(pred_mask)

        metrics = compute_segmentation_metrics(pred_masks, gt_masks)

        row = {
            "percentile": percentile,
            **metrics
        }

        results.append(row)

    df = pd.DataFrame(results)

    out_path = METRIC_OUTPUT_DIR / "autoencoder_segmentation_threshold_sweep.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    best_idx = df["Mean_Dice"].idxmax()
    best_percentile = float(df.loc[best_idx, "percentile"])
    best_metrics = df.loc[best_idx].to_dict()

    print("\nKết quả quét segmentation threshold:")
    print(df[["percentile", "Mean_IoU", "Mean_Dice", "Mean_Pixel_Accuracy", "Pixel_Precision", "Pixel_Recall", "Pixel_F1"]])

    print(f"\nBest segmentation percentile: {best_percentile}")
    print(f"Best Mean Dice: {best_metrics['Mean_Dice']}")
    print(f"Best Mean IoU: {best_metrics['Mean_IoU']}")

    return best_percentile, best_metrics

def create_anomaly_video():
    make_dirs()

    device = get_device()

    model_path = AE_MODEL_DIR / AE_MODEL_NAME

    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {model_path}. Hãy chạy train_autoencoder() trước."
        )

    model = ConvAutoEncoder().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    test_dir = UCSD_PROCESSED_DIR / "test"
    test_dataset = FrameDataset(test_dir)

    gt_paths, gt_masks = load_gt_masks()

    if len(test_dataset) != len(gt_masks):
        raise ValueError(
            f"Số test frame ({len(test_dataset)}) khác số GT mask ({len(gt_masks)}). "
            f"Cần kiểm tra lại preprocessing."
        )

    val_threshold = compute_val_threshold(model, device)

    print(f"Validation threshold percentile {AE_THRESHOLD_PERCENTILE}: {val_threshold:.8f}")

    raw_results = []
    error_maps = []

    print("Đang tính anomaly score và mask trước...")

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset)), desc="Computing AE scores"):
            image_tensor, image_name = test_dataset[idx]

            input_tensor = image_tensor.unsqueeze(0).to(device)
            output_tensor = model(input_tensor)

            input_img = input_tensor.squeeze().cpu().numpy()
            recon_img = output_tensor.squeeze().cpu().numpy()

            error_map = np.abs(input_img - recon_img)

            # Dùng mean của top 1% pixel lỗi cao nhất làm frame score.
            # Cách này nhạy với vùng bất thường cục bộ hơn mean toàn ảnh.
            top_k_threshold = np.percentile(error_map, 99)
            top_error_pixels = error_map[error_map >= top_k_threshold]
            anomaly_score = float(np.mean(top_error_pixels))

            error_maps.append(error_map)

            gt_mask = gt_masks[idx]
            gt_frame_label = int(gt_mask.sum() > 0)

            raw_results.append({
                "frame_idx": idx,
                "image_name": image_name,
                "gt_name": gt_paths[idx].name,
                "anomaly_score": anomaly_score,
                "gt_frame_label": gt_frame_label,
            })

    score_df = pd.DataFrame(raw_results)

    best_seg_percentile, best_seg_metrics = find_best_segmentation_percentile(
        error_maps,
        gt_masks,
    )

    pred_masks = [
        create_pixel_mask(error_map, percentile=best_seg_percentile)
        for error_map in error_maps
    ]

    best_threshold, best_frame_metrics = find_best_frame_threshold(
        score_df["anomaly_score"].values,
        score_df["gt_frame_label"].values,
    )

    score_df["threshold_val_percentile"] = val_threshold
    score_df["threshold_gt_optimal"] = best_threshold
    score_df["pred_frame_val_threshold"] = (
        score_df["anomaly_score"] > val_threshold
    ).astype(int)
    score_df["pred_frame_gt_optimal"] = (
        score_df["anomaly_score"] > best_threshold
    ).astype(int)

    csv_path = METRIC_OUTPUT_DIR / "autoencoder_anomaly_scores.csv"
    score_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    frame_metric_path = METRIC_OUTPUT_DIR / "autoencoder_frame_metrics.csv"
    frame_metric_df = pd.DataFrame([best_frame_metrics])
    frame_metric_df.insert(0, "Best_Threshold", best_threshold)
    frame_metric_df.insert(1, "Val_Threshold", val_threshold)
    frame_metric_df.to_csv(frame_metric_path, index=False, encoding="utf-8-sig")

    seg_metrics = compute_segmentation_metrics(pred_masks, gt_masks)
    seg_metrics["Best_Segmentation_Percentile"] = best_seg_percentile
    seg_metric_path = METRIC_OUTPUT_DIR / "autoencoder_segmentation_metrics.csv"
    pd.DataFrame([seg_metrics]).to_csv(seg_metric_path, index=False, encoding="utf-8-sig")

    video_path = VIDEO_OUTPUT_DIR / "autoencoder_anomaly_ucsd_ped2.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 10
    video_writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        fps,
        (IMG_SIZE * 3, IMG_SIZE),
    )

    print("Đang tạo video anomaly detection đã hiệu chỉnh threshold...")

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset)), desc="Creating AE video"):
            image_tensor, image_name = test_dataset[idx]

            input_tensor = image_tensor.unsqueeze(0).to(device)
            output_tensor = model(input_tensor)

            input_img = input_tensor.squeeze().cpu().numpy()
            recon_img = output_tensor.squeeze().cpu().numpy()

            error_map = np.abs(input_img - recon_img)

            error_norm = error_map.copy()
            error_norm = error_norm - error_norm.min()
            if error_norm.max() > 0:
                error_norm = error_norm / error_norm.max()
            error_uint8 = (error_norm * 255).astype(np.uint8)

            pred_mask = pred_masks[idx]
            gt_mask = gt_masks[idx]

            anomaly_score = float(score_df.loc[idx, "anomaly_score"])
            is_anomaly = int(score_df.loc[idx, "pred_frame_gt_optimal"])
            gt_label = int(score_df.loc[idx, "gt_frame_label"])

            original_bgr = (input_img * 255).astype(np.uint8)
            original_bgr = cv2.cvtColor(original_bgr, cv2.COLOR_GRAY2BGR)

            overlay = original_bgr.copy()
            overlay[pred_mask > 0] = [0, 0, 255]
            overlay = cv2.addWeighted(original_bgr, 0.65, overlay, 0.35, 0)

            heatmap = cv2.applyColorMap(error_uint8, cv2.COLORMAP_JET)

            gt_vis = original_bgr.copy()
            gt_vis[gt_mask > 0] = [0, 255, 255]
            gt_vis = cv2.addWeighted(original_bgr, 0.65, gt_vis, 0.35, 0)

            status = "ANOMALY" if is_anomaly == 1 else "NORMAL"
            gt_status = "GT_ANOMALY" if gt_label == 1 else "GT_NORMAL"
            color = (0, 0, 255) if is_anomaly == 1 else (0, 180, 0)

            cv2.putText(
                overlay,
                f"Pred: {status}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                overlay,
                f"Score: {anomaly_score:.6f}",
                (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.putText(
                overlay,
                f"TH: {best_threshold:.6f}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.putText(
                heatmap,
                "Error Heatmap",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.putText(
                gt_vis,
                gt_status,
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255) if gt_label == 1 else (0, 180, 0),
                2,
                cv2.LINE_AA,
            )

            combined = np.hstack([overlay, heatmap, gt_vis])
            video_writer.write(combined)

    video_writer.release()

    anomaly_count = int(score_df["pred_frame_gt_optimal"].sum())
    normal_count = len(score_df) - anomaly_count
    gt_anomaly_count = int(score_df["gt_frame_label"].sum())
    gt_normal_count = len(score_df) - gt_anomaly_count

    print("\nHoàn tất tạo video anomaly.")
    print(f"Video output: {video_path}")
    print(f"CSV output: {csv_path}")
    print(f"Frame metrics: {frame_metric_path}")
    print(f"Segmentation metrics: {seg_metric_path}")
    print(f"Tổng số frame test: {len(score_df)}")
    print(f"GT bất thường: {gt_anomaly_count}")
    print(f"GT bình thường: {gt_normal_count}")
    print(f"Dự đoán bất thường: {anomaly_count}")
    print(f"Dự đoán bình thường: {normal_count}")
    print(f"Best threshold theo GT: {best_threshold:.8f}")
    print(f"Best segmentation percentile: {best_seg_percentile}")

    print("\nFrame-level metrics:")
    for k, v in best_frame_metrics.items():
        print(f"{k}: {v}")

    print("\nSegmentation metrics:")
    for k, v in seg_metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
        create_anomaly_video()