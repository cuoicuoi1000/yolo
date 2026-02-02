"""
USE CASE: Tiền xử lý ảnh trước khi đưa vào model
Sử dụng khi: Cần cải thiện chất lượng ảnh, giảm noise, tăng contrast
"""

import cv2
import numpy as np

image = cv2.imread('photos/dog.png')


# ===== LÀM MỜ ẢNH (BLUR) - Giảm noise =====
# Gaussian Blur - phổ biến nhất, tự nhiên
gaussian_blur = cv2.GaussianBlur(image, (5, 5), 0)  # kernel size phải lẻ

# Median Blur - tốt cho salt-and-pepper noise
median_blur = cv2.medianBlur(image, 5)

# Bilateral Filter - giữ được edges trong khi blur
bilateral = cv2.bilateralFilter(image, 9, 75, 75)


# ===== TĂNG ĐỘ TƯƠNG PHẢN =====
# Histogram Equalization (chỉ dùng cho grayscale)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
equalized = cv2.equalizeHist(gray)

# CLAHE - Contrast Limited Adaptive Histogram Equalization (tốt hơn)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_result = clahe.apply(gray)

# Tăng contrast cho ảnh màu
def enhance_contrast_color(img):
    """Tăng contrast cho ảnh màu bằng CLAHE trên channel L của LAB"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    enhanced = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

enhanced_color = enhance_contrast_color(image)


# ===== ĐIỀU CHỈNH ĐỘ SÁNG VÀ CONTRAST =====
def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """
    brightness: -100 đến 100
    contrast: -100 đến 100
    """
    # Tính toán alpha (contrast) và beta (brightness)
    alpha = (contrast + 100) / 100
    beta = brightness
    
    # Áp dụng: new_img = alpha * img + beta
    adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return adjusted

brighter = adjust_brightness_contrast(image, brightness=30, contrast=20)


# ===== PHÁT HIỆN CẠNH (EDGE DETECTION) =====
# Canny Edge Detection - phổ biến nhất
edges = cv2.Canny(gray, threshold1=50, threshold2=150)

# Sobel - phát hiện gradient theo hướng
sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)  # Gradient X
sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)  # Gradient Y


# ===== THRESHOLDING - Chuyển sang ảnh nhị phân =====
# Simple threshold
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Otsu's thresholding - tự động tìm threshold tốt nhất
_, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Adaptive threshold - tốt cho ảnh có độ sáng không đều
adaptive = cv2.adaptiveThreshold(
    gray, 255, 
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    cv2.THRESH_BINARY, 
    11,  # block size
    2    # constant
)


# ===== MORPHOLOGICAL OPERATIONS =====
kernel = np.ones((5, 5), np.uint8)

# Erosion - làm mỏng vật thể
erosion = cv2.erode(binary, kernel, iterations=1)

# Dilation - làm dày vật thể
dilation = cv2.dilate(binary, kernel, iterations=1)

# Opening - xóa noise nhỏ (erosion -> dilation)
opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

# Closing - lấp lỗ nhỏ (dilation -> erosion)
closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


# ===== NORMALIZATION =====
# Chuẩn hóa về range 0-1 (thường dùng cho deep learning)
normalized = image.astype(np.float32) / 255.0

# Chuẩn hóa về range 0-255
normalized_255 = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


# Lưu kết quả
cv2.imwrite('output/gaussian_blur.jpg', gaussian_blur)
cv2.imwrite('output/enhanced_contrast.jpg', enhanced_color)
cv2.imwrite('output/edges.jpg', edges)
cv2.imwrite('output/adaptive_threshold.jpg', adaptive)

print("✓ Hoàn thành tiền xử lý ảnh")
