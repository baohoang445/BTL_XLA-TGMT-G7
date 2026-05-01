import pandas as pd
import matplotlib.pyplot as plt

from config import METRIC_OUTPUT_DIR, CHART_OUTPUT_DIR


def make_dirs():
    CHART_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_yolo_detection_results():
    csv_path = METRIC_OUTPUT_DIR / "yolo_detection_results.csv"

    if not csv_path.exists():
        print(f"Không tìm thấy file: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    if len(df) == 0:
        print("CSV YOLO rỗng, không có detection để vẽ biểu đồ.")
        return

    count_per_frame = df.groupby("frame_idx").size()

    plt.figure(figsize=(10, 5))
    plt.plot(count_per_frame.index, count_per_frame.values)
    plt.xlabel("Frame index")
    plt.ylabel("Number of detected persons")
    plt.title("Number of detected persons per frame - UCSD Ped2")
    plt.tight_layout()

    out_path_1 = CHART_OUTPUT_DIR / "yolo_person_count_per_frame.png"
    plt.savefig(out_path_1, dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(df["confidence"], bins=20)
    plt.xlabel("Confidence")
    plt.ylabel("Frequency")
    plt.title("YOLOv8 confidence distribution - UCSD Ped2")
    plt.tight_layout()

    out_path_2 = CHART_OUTPUT_DIR / "yolo_confidence_distribution.png"
    plt.savefig(out_path_2, dpi=300)
    plt.close()

    print("Đã lưu biểu đồ YOLO:")
    print(out_path_1)
    print(out_path_2)


def plot_autoencoder_training_loss():
    csv_path = METRIC_OUTPUT_DIR / "autoencoder_training_log.csv"

    if not csv_path.exists():
        print(f"Không tìm thấy file: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    plt.figure(figsize=(9, 5))
    plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
    plt.plot(df["epoch"], df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("AutoEncoder Training and Validation Loss")
    plt.legend()
    plt.tight_layout()

    out_path = CHART_OUTPUT_DIR / "autoencoder_loss_curve.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Đã lưu biểu đồ loss AutoEncoder:")
    print(out_path)


def plot_autoencoder_anomaly_score():
    csv_path = METRIC_OUTPUT_DIR / "autoencoder_anomaly_scores.csv"

    if not csv_path.exists():
        print(f"Không tìm thấy file: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    if "threshold_gt_optimal" in df.columns:
        threshold = df["threshold_gt_optimal"].iloc[0]
        threshold_label = "GT optimal threshold"
    elif "threshold" in df.columns:
        threshold = df["threshold"].iloc[0]
        threshold_label = "Threshold"
    else:
        threshold = None
        threshold_label = None

    plt.figure(figsize=(11, 5))
    plt.plot(df["frame_idx"], df["anomaly_score"], label="Anomaly Score")

    if threshold is not None:
        plt.axhline(y=threshold, linestyle="--", label=threshold_label)

    if "gt_frame_label" in df.columns:
        gt_frames = df[df["gt_frame_label"] == 1]
        if len(gt_frames) > 0:
            plt.scatter(
                gt_frames["frame_idx"],
                gt_frames["anomaly_score"],
                s=8,
                label="GT abnormal frame"
            )

    plt.xlabel("Frame index")
    plt.ylabel("Anomaly Score")
    plt.title("AutoEncoder Anomaly Score per Frame - UCSD Ped2")
    plt.legend()
    plt.tight_layout()

    out_path = CHART_OUTPUT_DIR / "autoencoder_anomaly_score.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Đã lưu biểu đồ anomaly score:")
    print(out_path)


def plot_frame_metrics_bar():
    csv_path = METRIC_OUTPUT_DIR / "autoencoder_frame_metrics.csv"

    if not csv_path.exists():
        print(f"Không tìm thấy file: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    metrics = ["Precision", "Recall", "F1", "Accuracy"]
    values = [df[m].iloc[0] for m in metrics]

    plt.figure(figsize=(8, 5))
    plt.bar(metrics, values)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Frame-level Evaluation Metrics - AutoEncoder")
    plt.tight_layout()

    out_path = CHART_OUTPUT_DIR / "autoencoder_frame_metrics_bar.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Đã lưu biểu đồ frame metrics:")
    print(out_path)


def plot_segmentation_metrics_bar():
    csv_path = METRIC_OUTPUT_DIR / "autoencoder_segmentation_metrics.csv"

    if not csv_path.exists():
        print(f"Không tìm thấy file: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    metrics = ["Mean_IoU", "Mean_Dice", "Mean_Pixel_Accuracy"]
    values = [df[m].iloc[0] for m in metrics]

    plt.figure(figsize=(8, 5))
    plt.bar(metrics, values)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Segmentation Evaluation Metrics - AutoEncoder")
    plt.tight_layout()

    out_path = CHART_OUTPUT_DIR / "autoencoder_segmentation_metrics_bar.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Đã lưu biểu đồ segmentation metrics:")
    print(out_path)


if __name__ == "__main__":
    make_dirs()
    plot_yolo_detection_results()
    plot_autoencoder_training_loss()
    plot_autoencoder_anomaly_score()
    plot_frame_metrics_bar()
    plot_segmentation_metrics_bar()