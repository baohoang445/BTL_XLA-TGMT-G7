Dự án bài tập lớn môn **Xử lý ảnh và Thị giác máy tính**.

Đề tài xây dựng hệ thống phát hiện và phân vùng hành vi bất thường trong video giám sát. Pipeline chính gồm:

```text
Video / Frame
→ YOLOv8n Detection
→ ByteTrack Tracking
→ AutoEncoder Anomaly Detection
→ Anomaly Mask
→ Alert + Output Video

1. Công nghệ sử dụng
Python
OpenCV
PyTorch
Ultralytics YOLOv8
ByteTrack
NumPy, Pandas, Matplotlib
2. Dataset

Dataset sử dụng: UCSD Ped2

Do dung lượng lớn, dataset không được đưa lên GitHub.
Sau khi tải dataset, đặt vào thư mục:

data/raw/UCSDped2/

Cấu trúc mong muốn:

data/raw/UCSDped2/
├── Train/
└── Test/
    ├── Test001/
    ├── Test001_gt/
    ├── Test002/
    ├── Test002_gt/
    └── ...
3. Cài đặt môi trường

Tạo môi trường ảo:

python -m venv venv

Kích hoạt môi trường trên Windows:

venv\Scripts\activate

Cài thư viện:

pip install -r requirements.txt

Kiểm tra GPU:

python -c "import torch; print(torch.cuda.is_available())"
4. Hướng dẫn chạy
Bước 1. Tiền xử lý dữ liệu
python src/preprocess_ucsd.py

Kiểm tra dataset sau tiền xử lý:

python src/check_dataset.py
Bước 2. Chạy YOLOv8 Detection
python src/train_yolo.py

Output:

outputs/videos/yolo_detection_ucsd_ped2.mp4
outputs/metrics/yolo_detection_results.csv
Bước 3. Train AutoEncoder và phát hiện bất thường
python src/train_autoencoder.py

Output:

models/autoencoder/autoencoder_ucsd_ped2.pth
outputs/videos/autoencoder_anomaly_ucsd_ped2.mp4
outputs/metrics/autoencoder_frame_metrics.csv
outputs/metrics/autoencoder_segmentation_metrics.csv
Bước 4. Vẽ biểu đồ kết quả
python src/visualize_results.py

Output:

outputs/charts/
Bước 5. Chạy full pipeline
python src/tracking_pipeline.py

Output:

outputs/videos/full_pipeline_ucsd_ped2.mp4
outputs/metrics/full_pipeline_summary.csv

Video cuối hiển thị:

Bounding box người
Track ID
Anomaly mask
Cảnh báo NORMAL / ALERT
5. Cấu trúc thư mục chính
abnormal_behavior_detection/
├── data/
├── models/
├── outputs/
├── src/
│   ├── preprocess_ucsd.py
│   ├── train_yolo.py
│   ├── train_autoencoder.py
│   ├── tracking_pipeline.py
│   └── visualize_results.py
├── requirements.txt
├── README.md
└── .gitignore
6. Lưu ý

Các thư mục sau không được push lên GitHub vì dung lượng lớn:

data/
models/
outputs/
venv/

Người dùng cần tự tải dataset, đặt đúng thư mục và chạy lại các bước theo hướng dẫn trên.


Sau khi dán vào `README.md`, chạy:

```bash
git add README.md .gitignore src requirements.txt
git commit -m "Add project README and source code"