"""
USE CASE: Các tính năng nâng cao của YOLO - segmentation, pose, custom training
Sử dụng khi: Cần segmentation masks, pose estimation, hoặc train model riêng
"""

from ultralytics import YOLO
import cv2
import numpy as np


# ===== INSTANCE SEGMENTATION =====
def run_segmentation(image_path):
    """Chạy instance segmentation để lấy masks"""
    # Load segmentation model (phải là model -seg)
    model = YOLO('yolov8n-seg.pt')  # Tải tự động nếu chưa có
    
    image = cv2.imread(image_path)
    results = model(image_path)
    result = results[0]
    
    # Lấy masks
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()  # (N, H, W)
        
        # Vẽ từng mask với màu khác nhau
        overlay = image.copy()
        for i, mask in enumerate(masks):
            # Resize mask về kích thước ảnh gốc
            mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
            
            # Tạo màu ngẫu nhiên
            color = np.random.randint(0, 255, 3).tolist()
            
            # Áp dụng mask
            overlay[mask_resized > 0.5] = color
        
        # Blend với ảnh gốc
        result_img = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        cv2.imwrite('output/segmentation_result.jpg', result_img)
        
        print(f"✓ Tìm thấy {len(masks)} objects với masks")
    
    return result


# ===== POSE ESTIMATION =====
def run_pose_estimation(image_path):
    """Chạy pose estimation để detect keypoints người"""
    # Load pose model
    model = YOLO('yolov8n-pose.pt')
    
    results = model(image_path)
    result = results[0]
    
    # Lấy keypoints
    if result.keypoints is not None:
        keypoints = result.keypoints.data.cpu().numpy()  # (N, 17, 3) - 17 keypoints
        
        # Vẽ skeleton
        annotated = result.plot()
        cv2.imwrite('output/pose_estimation.jpg', annotated)
        
        print(f"✓ Detect {len(keypoints)} người với pose keypoints")
    
    return result


# ===== CUSTOM CONFIDENCE VÀ IOU THRESHOLDS =====
def tune_detection_parameters(image_path):
    """Thử nghiệm với các tham số khác nhau"""
    model = YOLO('models/yolov8n.pt')
    image = cv2.imread(image_path)
    
    # Test với confidence thresholds khác nhau
    conf_values = [0.1, 0.25, 0.5, 0.75]
    
    for conf in conf_values:
        results = model(image_path, conf=conf, verbose=False)
        num_detections = len(results[0].boxes)
        print(f"Confidence {conf}: {num_detections} detections")
        
        annotated = results[0].plot()
        cv2.imwrite(f'output/conf_{conf}.jpg', annotated)


# ===== FILTER BY SPECIFIC CLASSES =====
def detect_specific_classes(image_path, target_classes):
    """Chỉ detect các classes cụ thể"""
    model = YOLO('models/yolov8n.pt')
    
    # Lấy class IDs từ tên
    class_ids = [k for k, v in model.names.items() if v in target_classes]
    
    # Chạy inference chỉ với classes này
    results = model(image_path, classes=class_ids, verbose=False)
    
    annotated = results[0].plot()
    cv2.imwrite('output/specific_classes.jpg', annotated)
    
    print(f"✓ Detect chỉ classes: {target_classes}")
    return results[0]


# ===== CROP DETECTED OBJECTS =====
def crop_detected_objects(image_path, output_dir='output/crops'):
    """Crop và lưu từng object được detect"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    model = YOLO('models/yolov8n.pt')
    image = cv2.imread(image_path)
    results = model(image_path)
    
    boxes = results[0].boxes
    
    for i, box in enumerate(boxes):
        # Lấy coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        
        # Crop object
        cropped = image[y1:y2, x1:x2]
        
        # Lấy class name
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names[class_id]
        confidence = float(box.conf[0].cpu().numpy())
        
        # Lưu crop
        filename = f"{output_dir}/{class_name}_{i}_{confidence:.2f}.jpg"
        cv2.imwrite(filename, cropped)
    
    print(f"✓ Đã crop {len(boxes)} objects vào {output_dir}")


# ===== EXPORT MODEL =====
def export_model_formats():
    """Export model sang các format khác nhau"""
    model = YOLO('models/yolov8n.pt')
    
    # Export sang ONNX (dùng cho deployment)
    model.export(format='onnx')
    
    # Export sang TensorRT (nhanh hơn trên GPU NVIDIA)
    # model.export(format='engine')
    
    # Export sang CoreML (cho iOS)
    # model.export(format='coreml')
    
    print("✓ Đã export model")


# ===== TRAIN CUSTOM MODEL =====
def train_custom_model():
    """Train model với custom dataset"""
    model = YOLO('yolov8n.pt')
    
    # Train với dataset YAML file
    results = model.train(
        data='path/to/dataset.yaml',  # Dataset config
        epochs=100,                    # Số epochs
        imgsz=640,                     # Image size
        batch=16,                      # Batch size
        name='custom_model',           # Tên experiment
        patience=50,                   # Early stopping
        save=True,                     # Lưu checkpoints
        device=0,                      # GPU device (0, 1, 2... hoặc 'cpu')
        workers=8,                     # Số workers
        project='runs/train',          # Thư mục output
    )
    
    print("✓ Hoàn thành training")
    return results


# ===== VALIDATE MODEL =====
def validate_model():
    """Validate model trên test set"""
    model = YOLO('models/yolov8n.pt')
    
    # Validate
    metrics = model.val(
        data='coco128.yaml',  # Dataset
        imgsz=640,
        batch=16,
        conf=0.25,
        iou=0.6,
        device=0
    )
    
    print(f"mAP50: {metrics.box.map50}")
    print(f"mAP50-95: {metrics.box.map}")
    
    return metrics


# Example usage
if __name__ == "__main__":
    # Uncomment để chạy
    run_segmentation('photos/dog.png')
    run_pose_estimation('photos/person.png')
    tune_detection_parameters('photos/dog.png')
    detect_specific_classes('photos/dog.png', ['dog', 'cat', 'person'])
    crop_detected_objects('photos/dog.png')
    
    print("✓ Module advanced features sẵn sàng")
