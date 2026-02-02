"""
USE CASE: Các ứng dụng thực tế - counting, zone detection, alert system
Sử dụng khi: Cần đếm objects, phát hiện xâm nhập vùng, tạo cảnh báo
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict


# ===== ĐẾM SỐ LƯỢNG OBJECTS =====
def count_objects_by_class(image_path):
    """Đếm số lượng từng loại object"""
    model = YOLO('models/yolov8n.pt')
    results = model(image_path)
    
    # Đếm theo class
    class_counts = defaultdict(int)
    for box in results[0].boxes:
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names[class_id]
        class_counts[class_name] += 1
    
    # Vẽ kết quả
    image = cv2.imread(image_path)
    annotated = results[0].plot()
    
    # Vẽ bảng thống kê
    y_offset = 30
    for class_name, count in class_counts.items():
        text = f"{class_name}: {count}"
        cv2.putText(
            annotated, text, (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        y_offset += 30
    
    cv2.imwrite('output/object_counting.jpg', annotated)
    print(f"✓ Thống kê: {dict(class_counts)}")
    
    return class_counts


# ===== ZONE DETECTION - Phát hiện object trong vùng =====
class ZoneDetector:
    """Phát hiện objects trong vùng được định nghĩa"""
    
    def __init__(self, zone_polygon):
        """
        zone_polygon: list of points [(x1,y1), (x2,y2), ...]
        """
        self.zone = np.array(zone_polygon, dtype=np.int32)
    
    def is_in_zone(self, box_center):
        """Kiểm tra điểm có trong zone không"""
        result = cv2.pointPolygonTest(self.zone, box_center, False)
        return result >= 0
    
    def process_frame(self, image, model):
        """Xử lý frame và detect objects trong zone"""
        results = model(image)
        annotated = image.copy()
        
        # Vẽ zone
        cv2.polylines(annotated, [self.zone], True, (0, 255, 255), 2)
        cv2.fillPoly(annotated, [self.zone], (0, 255, 255), lineType=cv2.LINE_AA)
        annotated = cv2.addWeighted(image, 0.7, annotated, 0.3, 0)
        
        objects_in_zone = []
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            
            # Tính center của box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Kiểm tra có trong zone không
            in_zone = self.is_in_zone((center_x, center_y))
            
            # Vẽ box với màu khác nhau
            color = (0, 255, 0) if in_zone else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Vẽ center point
            cv2.circle(annotated, (center_x, center_y), 5, color, -1)
            
            if in_zone:
                class_id = int(box.cls[0].cpu().numpy())
                class_name = model.names[class_id]
                objects_in_zone.append(class_name)
        
        # Hiển thị số lượng
        text = f"Objects in zone: {len(objects_in_zone)}"
        cv2.putText(annotated, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return annotated, objects_in_zone


# ===== LINE CROSSING COUNTER =====
class LineCrossingCounter:
    """Đếm objects vượt qua đường kẻ"""
    
    def __init__(self, line_start, line_end):
        self.line_start = line_start
        self.line_end = line_end
        self.tracked_objects = {}  # {track_id: last_position}
        self.crossing_count = 0
    
    def check_crossing(self, track_id, current_pos):
        """Kiểm tra object có vượt qua line không"""
        if track_id not in self.tracked_objects:
            self.tracked_objects[track_id] = current_pos
            return False
        
        prev_pos = self.tracked_objects[track_id]
        
        # Kiểm tra có cross line không (đơn giản hóa: chỉ check Y coordinate)
        line_y = self.line_start[1]
        
        if prev_pos[1] < line_y <= current_pos[1]:
            self.crossing_count += 1
            self.tracked_objects[track_id] = current_pos
            return True
        
        self.tracked_objects[track_id] = current_pos
        return False
    
    def draw_line(self, image):
        """Vẽ counting line"""
        cv2.line(image, self.line_start, self.line_end, (0, 255, 255), 3)
        cv2.putText(
            image, f"Count: {self.crossing_count}",
            (self.line_start[0], self.line_start[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
        )


# ===== ALERT SYSTEM =====
class AlertSystem:
    """Hệ thống cảnh báo khi phát hiện điều kiện"""
    
    def __init__(self):
        self.alerts = []
    
    def check_conditions(self, results, model):
        """Kiểm tra các điều kiện cảnh báo"""
        self.alerts = []
        
        # Điều kiện 1: Quá nhiều người
        person_count = sum(
            1 for box in results.boxes
            if model.names[int(box.cls[0])] == 'person'
        )
        if person_count > 5:
            self.alerts.append(f"⚠️ Cảnh báo: {person_count} người (>5)")
        
        # Điều kiện 2: Phát hiện object nguy hiểm
        dangerous_objects = ['knife', 'scissors']
        for box in results.boxes:
            class_name = model.names[int(box.cls[0])]
            if class_name in dangerous_objects:
                self.alerts.append(f"🚨 Phát hiện: {class_name}")
        
        # Điều kiện 3: Confidence thấp
        low_conf_count = sum(
            1 for box in results.boxes
            if float(box.conf[0]) < 0.5
        )
        if low_conf_count > 3:
            self.alerts.append(f"⚠️ {low_conf_count} detections có confidence thấp")
        
        return self.alerts
    
    def draw_alerts(self, image):
        """Vẽ alerts lên ảnh"""
        if not self.alerts:
            return image
        
        # Vẽ background cho alerts
        alert_height = len(self.alerts) * 40 + 20
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (image.shape[1], alert_height),
                     (0, 0, 255), -1)
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        
        # Vẽ từng alert
        for i, alert in enumerate(self.alerts):
            cv2.putText(
                image, alert, (10, 30 + i * 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
        
        return image


# ===== SIZE FILTERING =====
def filter_by_size(results, model, min_area=1000):
    """Lọc objects theo kích thước (loại bỏ detections quá nhỏ)"""
    filtered_boxes = []
    
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        area = (x2 - x1) * (y2 - y1)
        
        if area >= min_area:
            filtered_boxes.append(box)
    
    print(f"Filtered: {len(results.boxes)} -> {len(filtered_boxes)} boxes")
    return filtered_boxes


# ===== EXAMPLE USAGE =====
if __name__ == "__main__":
    model = YOLO('models/yolov8n.pt')
    
    # 1. Đếm objects
    count_objects_by_class('photos/dog.png')
    
    # 2. Zone detection
    zone_polygon = [(100, 100), (500, 100), (500, 400), (100, 400)]
    zone_detector = ZoneDetector(zone_polygon)
    
    image = cv2.imread('photos/dog.png')
    annotated, objects = zone_detector.process_frame(image, model)
    cv2.imwrite('output/zone_detection.jpg', annotated)
    print(f"Objects in zone: {objects}")
    
    # 3. Alert system
    alert_system = AlertSystem()
    results = model('photos/person.png')[0]
    alerts = alert_system.check_conditions(results, model)
    
    if alerts:
        print("Alerts:", alerts)
    
    print("\n✓ Hoàn thành practical applications")
