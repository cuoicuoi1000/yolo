"""
USE CASE: Các thao tác cơ bản với ảnh - đọc, hiển thị, lưu, resize, crop
Sử dụng khi: Cần xử lý ảnh đầu vào trước khi đưa vào model, hoặc xử lý kết quả đầu ra
"""

import cv2
import numpy as np

# ===== ĐỌC ẢNH =====
# Đọc ảnh màu (BGR format - OpenCV mặc định)
image = cv2.imread('photos/dog.png')

# Đọc ảnh grayscale
gray_image = cv2.imread('photos/dog.png', cv2.IMREAD_GRAYSCALE)

# Đọc ảnh với alpha channel (nếu có)
image_with_alpha = cv2.imread('photos/dog.png', cv2.IMREAD_UNCHANGED)

print(f"Kích thước ảnh: {image.shape}")  # (height, width, channels)
print(f"Kiểu dữ liệu: {image.dtype}")    # uint8 (0-255)


# ===== RESIZE ẢNH =====
# Resize theo kích thước cụ thể
resized = cv2.resize(image, (640, 480))  # (width, height)

# Resize theo tỷ lệ phần trăm
scale_percent = 50  # 50% của kích thước gốc
width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
resized_scale = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

# Giữ nguyên aspect ratio khi resize
def resize_with_aspect_ratio(img, width=None, height=None, inter=cv2.INTER_AREA):
    """Resize ảnh giữ nguyên tỷ lệ khung hình"""
    dim = None
    (h, w) = img.shape[:2]
    
    if width is None and height is None:
        return img
    
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    
    return cv2.resize(img, dim, interpolation=inter)

resized_aspect = resize_with_aspect_ratio(image, width=800)


# ===== CROP ẢNH =====
# Crop bằng cách slice array (y1:y2, x1:x2)
x, y, w, h = 100, 100, 300, 300  # x, y, width, height
cropped = image[y:y+h, x:x+w]


# ===== CHUYỂN ĐỔI MÀU SẮC =====
# BGR sang RGB (quan trọng khi dùng với matplotlib hoặc PIL)
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# BGR sang Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# BGR sang HSV (hữu ích cho color detection)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


# ===== LƯU ẢNH =====
cv2.imwrite('output/resized_image.jpg', resized)

# Lưu với chất lượng cụ thể (JPEG: 0-100, PNG: 0-9 compression)
cv2.imwrite('output/high_quality.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite('output/compressed.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 9])


# ===== HIỂN THỊ ẢNH =====
# Chú ý: cv2.imshow() không hoạt động tốt trong môi trường server/headless
# cv2.imshow('Original Image', image)
# cv2.waitKey(0)  # Đợi phím bất kỳ
# cv2.destroyAllWindows()

print("✓ Hoàn thành các thao tác cơ bản với ảnh")
