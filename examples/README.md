# OpenCV & YOLO Examples

Bộ examples thực tế về OpenCV và YOLO cho computer vision.

## 📁 Cấu trúc Files

### OpenCV Basics
- **01_basic_image_operations.py** - Đọc, resize, crop, chuyển đổi màu, lưu ảnh
- **02_image_preprocessing.py** - Blur, tăng contrast, edge detection, thresholding
- **03_drawing_annotations.py** - Vẽ bounding boxes, text, shapes lên ảnh

### YOLO Detection
- **04_yolo_basic_detection.py** - Object detection cơ bản, xử lý results, batch processing
- **05_yolo_video_processing.py** - Xử lý video, webcam, tracking
- **06_yolo_advanced_features.py** - Segmentation, pose estimation, custom training

### Practical Applications
- **07_practical_applications.py** - Đếm objects, zone detection, alert system
- **08_performance_optimization.py** - Tối ưu tốc độ, memory, batch processing

### Advanced OpenCV
- **09_color_detection.py** - Phát hiện màu, dominant colors, color tracking
- **10_contour_detection.py** - Phát hiện contours, shape detection, centroids
- **11_yolo_classification_full_flow.py** - Full flow phân loại ảnh: prepare, train, val, predict, export

## 🚀 Cách sử dụng

### Chạy từng file
```bash
# Activate virtual environment
source venv/bin/activate

# Chạy example
python examples/01_basic_image_operations.py
```

### Import functions
```python
from examples.yolo_basic_detection import draw_detections
from examples.color_detection import detect_color_range
```

## 📝 Use Cases Thực Tế

### 1. Object Detection trong ảnh
```python
from ultralytics import YOLO
model = YOLO('models/yolov8n.pt')
results = model('photos/dog.png')
annotated = results[0].plot()
```

### 2. Đếm số lượng objects
```python
from examples.practical_applications import count_objects_by_class
counts = count_objects_by_class('photos/dog.png')
```

### 3. Phát hiện màu
```python
from examples.color_detection import detect_color_range
import numpy as np
red_lower = np.array([0, 100, 100])
red_upper = np.array([10, 255, 255])
detect_color_range('photos/dog.png', red_lower, red_upper, 'red')
```

### 4. Zone detection
```python
from examples.practical_applications import ZoneDetector
zone = [(100, 100), (500, 100), (500, 400), (100, 400)]
detector = ZoneDetector(zone)
```

## 💡 Tips

- Bắt đầu với **01_basic_image_operations.py** để hiểu cơ bản
- **04_yolo_basic_detection.py** là nền tảng cho YOLO
- Đọc comments trong code để hiểu từng function
- Uncomment phần `if __name__ == "__main__"` để test

## 📊 Performance

| Model | Size | Speed (FPS) | Accuracy |
|-------|------|-------------|----------|
| YOLOv8n | 6MB | ~100 | Good |
| YOLOv8s | 22MB | ~80 | Better |
| YOLOv8m | 52MB | ~50 | Great |
| YOLO11l | 100MB+ | ~30 | Best |

## 🔧 Requirements

Tất cả dependencies đã có trong `requirements.txt`:
- opencv-python >= 4.10.0
- ultralytics >= 8.3.0
- numpy >= 1.26.0
- torch >= 2.5.0

## 📚 Tài liệu tham khảo

- [OpenCV Documentation](https://docs.opencv.org/)
- [Ultralytics YOLO Docs](https://docs.ultralytics.com/)
- [YOLO GitHub](https://github.com/ultralytics/ultralytics)
