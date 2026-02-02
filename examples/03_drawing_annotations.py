"""
USE CASE: Vẽ bounding boxes, text, shapes lên ảnh
Sử dụng khi: Hiển thị kết quả detection, annotation, visualization
"""

import cv2
import numpy as np

# Tạo ảnh mới hoặc đọc ảnh có sẵn
image = cv2.imread('photos/dog.png')
# Tạo bản copy để không làm thay đổi ảnh gốc
annotated = image.copy()


# ===== VẼ BOUNDING BOX =====
# Định nghĩa bounding box (x, y, width, height)
x, y, w, h = 100, 100, 300, 250

# Vẽ rectangle
cv2.rectangle(
    annotated, 
    (x, y),           # Top-left corner
    (x + w, y + h),   # Bottom-right corner
    (0, 255, 0),      # Màu BGR (xanh lá)
    2                 # Độ dày
)

# Vẽ rectangle với góc bo tròn (custom function)
def draw_rounded_rectangle(img, pt1, pt2, color, thickness, radius):
    """Vẽ rectangle với góc bo tròn"""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Vẽ các cạnh
    cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
    
    # Vẽ các góc
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)


# ===== VẼ TEXT =====
label = "Dog"
confidence = 0.95

# Text đơn giản
cv2.putText(
    annotated,
    f"{label} {confidence:.2f}",
    (x, y - 10),                    # Vị trí (phía trên bbox)
    cv2.FONT_HERSHEY_SIMPLEX,       # Font
    0.6,                            # Font scale
    (0, 255, 0),                    # Màu
    2                               # Độ dày
)

# Vẽ text với background (dễ đọc hơn)
def draw_text_with_background(img, text, position, font_scale=0.6, thickness=2):
    """Vẽ text với background box"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Lấy kích thước text
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    
    x, y = position
    
    # Vẽ background rectangle
    cv2.rectangle(
        img,
        (x, y - text_height - baseline - 5),
        (x + text_width + 5, y + 5),
        (0, 255, 0),
        -1  # Fill
    )
    
    # Vẽ text
    cv2.putText(
        img,
        text,
        (x, y),
        font,
        font_scale,
        (0, 0, 0),  # Màu đen
        thickness
    )

draw_text_with_background(annotated, "Dog 0.95", (x + w + 10, y + 30))


# ===== VẼ CÁC HÌNH KHÁC =====
# Vẽ đường thẳng
cv2.line(annotated, (50, 50), (200, 50), (255, 0, 0), 3)

# Vẽ circle
cv2.circle(annotated, (150, 150), 30, (0, 0, 255), 2)  # Rỗng
cv2.circle(annotated, (250, 150), 30, (0, 0, 255), -1)  # Đặc

# Vẽ ellipse
cv2.ellipse(annotated, (350, 150), (50, 30), 45, 0, 360, (255, 255, 0), 2)

# Vẽ polygon
pts = np.array([[450, 100], [500, 150], [480, 200], [420, 180]], np.int32)
pts = pts.reshape((-1, 1, 2))
cv2.polylines(annotated, [pts], True, (255, 0, 255), 2)


# ===== VẼ NHIỀU BOUNDING BOXES (YOLO RESULTS) =====
def draw_yolo_boxes(img, boxes, labels, confidences, colors=None):
    """
    Vẽ nhiều bounding boxes từ kết quả YOLO
    boxes: list of [x, y, w, h]
    labels: list of class names
    confidences: list of confidence scores
    """
    if colors is None:
        # Tạo màu ngẫu nhiên cho mỗi class
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(len(set(labels)), 3), dtype=np.uint8)
    
    for box, label, conf in zip(boxes, labels, confidences):
        x, y, w, h = box
        
        # Lấy màu cho class này
        color = tuple(map(int, colors[hash(label) % len(colors)]))
        
        # Vẽ box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        
        # Vẽ label với background
        text = f"{label} {conf:.2f}"
        draw_text_with_background(img, text, (x, y - 5))
    
    return img

# Example usage
boxes = [[100, 100, 200, 150], [350, 200, 180, 200]]
labels = ["dog", "cat"]
confidences = [0.95, 0.87]
result = draw_yolo_boxes(image.copy(), boxes, labels, confidences)


# ===== VẼ KEYPOINTS =====
def draw_keypoints(img, keypoints, radius=5, color=(0, 255, 255)):
    """Vẽ các điểm keypoints"""
    for kp in keypoints:
        x, y = int(kp[0]), int(kp[1])
        cv2.circle(img, (x, y), radius, color, -1)
        # Vẽ viền
        cv2.circle(img, (x, y), radius + 2, (0, 0, 0), 2)

keypoints = [[150, 150], [200, 180], [250, 160]]
draw_keypoints(annotated, keypoints)


# ===== OVERLAY SEMI-TRANSPARENT =====
def overlay_transparent(img, overlay_color, alpha=0.3):
    """Tạo overlay màu semi-transparent"""
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 100), overlay_color, -1)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

# Lưu kết quả
cv2.imwrite('output/annotated_image.jpg', annotated)
cv2.imwrite('output/yolo_boxes.jpg', result)

print("✓ Hoàn thành vẽ annotations")
