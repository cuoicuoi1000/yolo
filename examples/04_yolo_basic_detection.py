"""
USE CASE: Object detection cơ bản với YOLO
Sử dụng khi: Cần detect objects trong ảnh tĩnh, lấy bounding boxes và labels
"""

from ultralytics import YOLO
import cv2
import numpy as np

# ===== LOAD MODEL =====
# YOLOv8n - nhỏ nhất, nhanh nhất (nano)
model_nano = YOLO('models/yolov8n.pt')

# YOLO11l - lớn hơn, chính xác hơn (large)
model_large = YOLO('models/yolo11l.pt')

# Chọn model để sử dụng
model = model_nano


# ===== INFERENCE CƠ BẢN =====
# Đọc ảnh
image_path = 'photos/dog.png'
image = cv2.imread(image_path)

# Chạy inference
results = model(image_path)

# Hoặc chạy với nhiều tham số
results = model(
    image_path,
    conf=0.25,      # Confidence threshold
    iou=0.45,       # IoU threshold cho NMS
    imgsz=640,      # Kích thước ảnh input
    verbose=False   # Tắt log
)


# ===== XỬ LÝ KẾT QUẢ =====
# results là list, lấy kết quả đầu tiên
result = results[0]

# Lấy boxes
boxes = result.boxes  # Boxes object

# Thông tin chi tiết
for box in boxes:
    # Bounding box coordinates (xyxy format)
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
    
    # Confidence score
    confidence = box.conf[0].cpu().numpy()
    
    # Class ID và tên class
    class_id = int(box.cls[0].cpu().numpy())
    class_name = model.names[class_id]
    
    print(f"Detected: {class_name} ({confidence:.2f}) at [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")


# ===== VẼ KẾT QUẢ LÊN ẢNH =====
# Cách 1: Sử dụng built-in plot (đơn giản nhất)
annotated_image = result.plot()  # Trả về numpy array (BGR)
cv2.imwrite('output/yolo_detection_builtin.jpg', annotated_image)

# Cách 2: Vẽ thủ công (custom hơn)
def draw_detections(image, boxes, model):
    """Vẽ detection results lên ảnh"""
    img = image.copy()
    
    for box in boxes:
        # Lấy thông tin
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        confidence = float(box.conf[0].cpu().numpy())
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names[class_id]
        
        # Tạo màu cho mỗi class (consistent)
        np.random.seed(class_id)
        color = tuple(map(int, np.random.randint(0, 255, 3)))
        
        # Vẽ bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Vẽ label với background
        label = f"{class_name} {confidence:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        
        cv2.rectangle(
            img,
            (x1, y1 - label_height - 10),
            (x1 + label_width, y1),
            color,
            -1
        )
        
        cv2.putText(
            img,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    return img

custom_annotated = draw_detections(image, result.boxes, model)
cv2.imwrite('output/yolo_detection_custom.jpg', custom_annotated)


# ===== LỌC KẾT QUẢ THEO CLASS =====
def filter_by_class(boxes, model, target_classes):
    """Lọc chỉ lấy các class cụ thể"""
    filtered = []
    for box in boxes:
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names[class_id]
        if class_name in target_classes:
            filtered.append(box)
    return filtered

# Chỉ lấy người và chó
target_classes = ['person', 'dog', 'cat']
filtered_boxes = filter_by_class(result.boxes, model, target_classes)
print(f"Tìm thấy {len(filtered_boxes)} objects thuộc classes: {target_classes}")


# ===== LẤY THÔNG TIN TỔNG HỢP =====
def get_detection_summary(result, model):
    """Lấy thông tin tổng hợp về detections"""
    summary = {
        'total_objects': len(result.boxes),
        'classes': {},
        'avg_confidence': 0
    }
    
    if len(result.boxes) > 0:
        confidences = []
        for box in result.boxes:
            class_id = int(box.cls[0].cpu().numpy())
            class_name = model.names[class_id]
            confidence = float(box.conf[0].cpu().numpy())
            
            confidences.append(confidence)
            
            if class_name not in summary['classes']:
                summary['classes'][class_name] = 0
            summary['classes'][class_name] += 1
        
        summary['avg_confidence'] = np.mean(confidences)
    
    return summary

summary = get_detection_summary(result, model)
print(f"\nTổng kết:")
print(f"- Tổng số objects: {summary['total_objects']}")
print(f"- Confidence trung bình: {summary['avg_confidence']:.2f}")
print(f"- Phân bố classes: {summary['classes']}")


# ===== BATCH PROCESSING =====
# Xử lý nhiều ảnh cùng lúc
image_paths = ['photos/dog.png', 'photos/cat.png', 'photos/person.png']
batch_results = model(image_paths, conf=0.3)

for i, result in enumerate(batch_results):
    annotated = result.plot()
    cv2.imwrite(f'output/batch_result_{i}.jpg', annotated)

print("\n✓ Hoàn thành YOLO detection cơ bản")
