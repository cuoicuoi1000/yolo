"""
USE CASE: Phát hiện màu sắc trong ảnh - color filtering, color tracking
Sử dụng khi: Cần detect objects theo màu, tách background, hoặc color-based segmentation
"""

import cv2
import numpy as np


# ===== DETECT MÀU CỤ THỂ (HSV COLOR SPACE) =====
def detect_color_range(image_path, lower_hsv, upper_hsv, color_name):
    """
    Detect màu trong range HSV
    HSV ranges:
    - Hue: 0-179 (màu sắc)
    - Saturation: 0-255 (độ bão hòa)
    - Value: 0-255 (độ sáng)
    """
    image = cv2.imread(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Tạo mask cho màu
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    
    # Áp dụng morphological operations để làm sạch mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Lấy phần ảnh có màu đó
    result = cv2.bitwise_and(image, image, mask=mask)
    
    # Tìm contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Vẽ bounding boxes
    output = image.copy()
    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Lọc contours nhỏ
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(output, color_name, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Hiển thị kết quả
    combined = np.hstack([image, result, output])
    cv2.imwrite(f'output/color_detect_{color_name}.jpg', combined)
    
    print(f"✓ Tìm thấy {len(contours)} vùng màu {color_name}")
    return mask, contours


# ===== COMMON COLOR RANGES =====
COLOR_RANGES = {
    'red': [
        (np.array([0, 100, 100]), np.array([10, 255, 255])),
        (np.array([160, 100, 100]), np.array([179, 255, 255]))  # Red wraps around
    ],
    'green': [(np.array([40, 40, 40]), np.array([80, 255, 255]))],
    'blue': [(np.array([100, 100, 100]), np.array([130, 255, 255]))],
    'yellow': [(np.array([20, 100, 100]), np.array([30, 255, 255]))],
    'orange': [(np.array([10, 100, 100]), np.array([20, 255, 255]))],
    'white': [(np.array([0, 0, 200]), np.array([179, 30, 255]))],
    'black': [(np.array([0, 0, 0]), np.array([179, 255, 30]))],
}


def detect_multiple_colors(image_path):
    """Detect nhiều màu cùng lúc"""
    image = cv2.imread(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    output = image.copy()
    
    color_stats = {}
    
    for color_name, ranges in COLOR_RANGES.items():
        combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        
        # Combine multiple ranges (for red)
        for lower, upper in ranges:
            mask = cv2.inRange(hsv, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # Find contours
        contours, _ = cv2.findContours(
            combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter và vẽ
        valid_contours = [c for c in contours if cv2.contourArea(c) > 500]
        color_stats[color_name] = len(valid_contours)
        
        for contour in valid_contours:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(output, color_name, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imwrite('output/multi_color_detection.jpg', output)
    print(f"Color statistics: {color_stats}")
    return color_stats


# ===== DOMINANT COLOR EXTRACTION =====
def get_dominant_colors(image_path, k=5):
    """Lấy K màu chủ đạo trong ảnh bằng K-means clustering"""
    from sklearn.cluster import KMeans
    
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Reshape ảnh thành list of pixels
    pixels = image_rgb.reshape(-1, 3)
    
    # K-means clustering
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    # Lấy màu chủ đạo
    colors = kmeans.cluster_centers_.astype(int)
    
    # Đếm số pixel của mỗi màu
    labels = kmeans.labels_
    counts = np.bincount(labels)
    percentages = counts / len(labels) * 100
    
    # Sắp xếp theo tỷ lệ
    sorted_indices = np.argsort(counts)[::-1]
    
    # Tạo ảnh hiển thị màu chủ đạo
    bar_height = 100
    bar_width = image.shape[1] // k
    color_bar = np.zeros((bar_height, image.shape[1], 3), dtype=np.uint8)
    
    x_offset = 0
    for idx in sorted_indices:
        color = colors[idx]
        width = int(percentages[idx] / 100 * image.shape[1])
        color_bar[:, x_offset:x_offset+width] = color[::-1]  # RGB to BGR
        
        # Vẽ text
        cv2.putText(
            color_bar, f"{percentages[idx]:.1f}%",
            (x_offset + 10, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
        )
        x_offset += width
    
    # Combine với ảnh gốc
    result = np.vstack([image, color_bar])
    cv2.imwrite('output/dominant_colors.jpg', result)
    
    print(f"✓ Dominant colors:")
    for idx in sorted_indices:
        print(f"  Color {idx}: RGB{tuple(colors[idx])} - {percentages[idx]:.1f}%")
    
    return colors, percentages


# ===== COLOR HISTOGRAM =====
def plot_color_histogram(image_path):
    """Vẽ histogram màu sắc"""
    import matplotlib.pyplot as plt
    
    image = cv2.imread(image_path)
    
    # Tính histogram cho mỗi channel
    colors = ('b', 'g', 'r')
    plt.figure(figsize=(10, 6))
    
    for i, color in enumerate(colors):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        plt.plot(hist, color=color, label=f'{color.upper()} channel')
    
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.title('Color Histogram')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('output/color_histogram.png')
    plt.close()
    
    print("✓ Đã tạo color histogram")


# ===== BACKGROUND REMOVAL BY COLOR =====
def remove_background_by_color(image_path, bg_color_range):
    """Xóa background theo màu"""
    image = cv2.imread(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    lower, upper = bg_color_range
    
    # Tạo mask cho background
    bg_mask = cv2.inRange(hsv, lower, upper)
    
    # Invert mask để lấy foreground
    fg_mask = cv2.bitwise_not(bg_mask)
    
    # Làm sạch mask
    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    
    # Tạo ảnh với background trong suốt
    result = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    result[:, :, 3] = fg_mask
    
    cv2.imwrite('output/background_removed.png', result)
    print("✓ Đã xóa background")
    
    return result


# ===== COLOR TRACKING (VIDEO) =====
def track_color_in_video(video_path, color_range, color_name):
    """Track object theo màu trong video"""
    cap = cv2.VideoCapture(video_path)
    
    # Lấy thông tin video
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        f'output/color_tracking_{color_name}.mp4',
        fourcc, fps, (width, height)
    )
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Tạo mask
        lower, upper = color_range
        mask = cv2.inRange(hsv, lower, upper)
        
        # Tìm contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Vẽ bounding box cho contour lớn nhất
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 500:
                x, y, w, h = cv2.boundingRect(largest_contour)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"Tracking {color_name}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )
        
        out.write(frame)
    
    cap.release()
    out.release()
    print(f"✓ Hoàn thành color tracking: {color_name}")


# Example usage
if __name__ == "__main__":
    # Detect màu đỏ
    # red_lower = np.array([0, 100, 100])
    # red_upper = np.array([10, 255, 255])
    # detect_color_range('photos/dog.png', red_lower, red_upper, 'red')
    
    # Detect nhiều màu
    # detect_multiple_colors('photos/dog.png')
    
    # Dominant colors
    # get_dominant_colors('photos/dog.png', k=5)
    
    print("\n✓ Module color detection sẵn sàng")
