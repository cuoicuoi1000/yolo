# Các thư viện cần thiết cho dự án YOLO

Dưới đây là giải thích chi tiết tác dụng của từng thư viện trong dự án YOLO.

## **Deep Learning Framework**

### **torch (PyTorch) >=2.5.0**

- **Tác dụng:** Framework deep learning chính để xây dựng và huấn luyện mô hình neural network.
- **Chức năng:** Cung cấp các phép tính tensor, automatic differentiation, và GPU acceleration.
- **Vai trò:** Là nền tảng cho YOLO model.

### **torchvision >=0.20.0**

- **Tác dụng:** Thư viện computer vision của PyTorch.
- **Chức năng:** Cung cấp các dataset, model architectures, và image transformations.
- **Vai trò:** Hỗ trợ data augmentation và preprocessing cho ảnh.

## **YOLO**

### **ultralytics >=8.3.0**

- **Tác dụng:** Thư viện chính thức cho YOLOv8/YOLOv11.
- **Chức năng:** Cung cấp sẵn pretrained models và API dễ sử dụng.
- **Vai trò:** Hỗ trợ training, validation, prediction và export model. Tích hợp tracking, segmentation, classification.

## **Computer Vision**

### **opencv-python >=4.10.0**

- **Tác dụng:** Thư viện xử lý ảnh và video mạnh mẽ.
- **Chức năng:** Đọc/ghi ảnh, video từ webcam hoặc file. Vẽ bounding boxes, text lên ảnh. Resize, crop, color conversion.
- **Vai trò:** Xử lý ảnh đầu vào và hiển thị kết quả.

### **Pillow >=11.0.0**

- **Tác dụng:** Thư viện xử lý ảnh Python (PIL fork).
- **Chức năng:** Mở, chỉnh sửa, lưu nhiều định dạng ảnh.
- **Vai trò:** Thường dùng cho data loading và preprocessing. Nhẹ hơn OpenCV cho các tác vụ đơn giản.

## **Data Processing**

### **numpy >=1.26.0, <2.0.0**

- **Tác dụng:** Thư viện tính toán số học với arrays và matrices.
- **Chức năng:** Xử lý dữ liệu ảnh dưới dạng arrays. Các phép toán toán học nhanh và hiệu quả.
- **Vai trò:** Nền tảng cho các phép tính và xử lý dữ liệu.

### **pandas >=2.2.0**

- **Tác dụng:** Xử lý và phân tích dữ liệu dạng bảng (DataFrame).
- **Chức năng:** Quản lý annotations, labels của dataset. Đọc/ghi CSV, Excel cho training logs. Thống kê và phân tích kết quả.
- **Vai trò:** Quản lý và phân tích dữ liệu metadata.

### **scikit-learn >=1.5.0**

- **Tác dụng:** Thư viện machine learning.
- **Chức năng:** Split dataset (train/val/test). Tính các metrics: precision, recall, F1-score. Data preprocessing và normalization.
- **Vai trò:** Đánh giá hiệu suất mô hình và chuẩn bị dữ liệu.

## **Visualization**

### **matplotlib >=3.9.0**

- **Tác dụng:** Thư viện vẽ đồ thị và biểu đồ.
- **Chức năng:** Visualize training curves (loss, accuracy). Hiển thị ảnh với bounding boxes. Plot confusion matrix, PR curves.
- **Vai trò:** Trực quan hóa quá trình training và kết quả.

### **seaborn >=0.13.0**

- **Tác dụng:** Thư viện visualization cao cấp hơn matplotlib.
- **Chức năng:** Vẽ biểu đồ thống kê đẹp và chuyên nghiệp. Heatmaps, distribution plots.
- **Vai trò:** Phân tích performance của model.

## **Utilities**

### **tqdm >=4.66.0**

- **Tác dụng:** Hiển thị progress bar cho vòng lặp.
- **Chức năng:** Theo dõi tiến trình training, validation. Ước tính thời gian còn lại.
- **Vai trò:** Cải thiện user experience.

### **PyYAML >=6.0.2**

- **Tác dụng:** Đọc/ghi file YAML.
- **Chức năng:** Quản lý config files cho YOLO (data.yaml, model.yaml). Lưu hyperparameters và settings.
- **Vai trò:** Quản lý cấu hình dự án.
