"""
USE CASE: Phát hiện và xử lý contours - shape detection, object extraction
Sử dụng khi: Cần detect hình dạng, đếm objects, hoặc phân tích cấu trúc
"""

import cv2
import numpy as np


# ===== TÌM VÀ VẼ CONTOURS =====
def find_and_draw_contours(image_path):
    """Tìm tất cả contours trong ảnh"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Áp dụng threshold
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Tìm contours
    contours, hierarchy = cv2.findContours(
        binary, 
        cv2.RETR_TREE,           # Lấy tất cả contours với hierarchy
        cv2.CHAIN_APPROX_SIMPLE  # Nén contours
    )
    
    # Vẽ tất cả contours
    output = image.copy()
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2)
    
    cv2.imwrite('output/all_contours.jpg', output)
    print(f"✓ Tìm thấy {len(contours)} contours")
    
    return contours


# ===== LỌC CONTOURS THEO DIỆN TÍCH =====
def filter_contours_by_area(contours, min_area=1000, max_area=50000):
    """Lọc contours theo diện tích"""
    filtered = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            filtered.append(contour)
    
    print(f"Filtered: {len(contours)} -> {len(filtered)} contours")
    return filtered


# ===== PHÁT HIỆN HÌNH DẠNG =====
def detect_shapes(image_path):
    """Phát hiện các hình dạng cơ bản"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output = image.copy()
    
    for contour in contours:
        # Bỏ qua contours quá nhỏ
        if cv2.contourArea(contour) < 500:
            continue
        
        # Approximate contour
        epsilon = 0.04 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Lấy bounding box
        x, y, w, h = cv2.boundingRect(approx)
        
        # Xác định hình dạng dựa trên số vertices
        vertices = len(approx)
        shape = "unknown"
        
        if vertices == 3:
            shape = "triangle"
        elif vertices == 4:
            # Kiểm tra hình vuông hay chữ nhật
            aspect_ratio = float(w) / h
            shape = "square" if 0.95 <= aspect_ratio <= 1.05 else "rectangle"
        elif vertices == 5:
            shape = "pentagon"
        elif vertices > 5:
            # Kiểm tra hình tròn
            area = cv2.contourArea(contour)
            circularity = 4 * np.pi * area / (cv2.arcLength(contour, True) ** 2)
            shape = "circle" if circularity > 0.8 else "polygon"
        
        # Vẽ contour và label
        cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
        cv2.putText(output, shape, (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imwrite('output/shape_detection.jpg', output)
    print("✓ Hoàn thành shape detection")


# ===== TÍNH TOÁN THUỘC TÍNH CONTOUR =====
def analyze_contour_properties(contour):
    """Phân tích các thuộc tính của contour"""
    # Diện tích
    area = cv2.contourArea(contour)
    
    # Chu vi
    perimeter = cv2.arcLength(contour, True)
    
    # Bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)
    
    # Aspect ratio
    aspect_ratio = float(w) / h if h != 0 else 0
    
    # Extent = area / bounding_box_area
    rect_area = w * h
    extent = float(area) / rect_area if rect_area != 0 else 0
    
    # Solidity = area / convex_hull_area
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area != 0 else 0
    
    # Circularity
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter != 0 else 0
    
    return {
        'area': area,
        'perimeter': perimeter,
        'aspect_ratio': aspect_ratio,
        'extent': extent,
        'solidity': solidity,
        'circularity': circularity
    }


# ===== CONVEX HULL =====
def draw_convex_hull(image_path):
    """Vẽ convex hull của contours"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output = image.copy()
    
    for contour in contours:
        if cv2.contourArea(contour) < 500:
            continue
        
        # Tính convex hull
        hull = cv2.convexHull(contour)
        
        # Vẽ contour gốc (xanh lá)
        cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
        
        # Vẽ convex hull (đỏ)
        cv2.drawContours(output, [hull], -1, (0, 0, 255), 2)
    
    cv2.imwrite('output/convex_hull.jpg', output)
    print("✓ Đã vẽ convex hulls")


# ===== BOUNDING BOXES =====
def draw_bounding_boxes(image_path):
    """Vẽ các loại bounding boxes khác nhau"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output = image.copy()
    
    for contour in contours:
        if cv2.contourArea(contour) < 500:
            continue
        
        # 1. Straight bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # 2. Rotated rectangle (minimum area)
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        cv2.drawContours(output, [box], 0, (0, 0, 255), 2)
        
        # 3. Minimum enclosing circle
        (x, y), radius = cv2.minEnclosingCircle(contour)
        center = (int(x), int(y))
        radius = int(radius)
        cv2.circle(output, center, radius, (255, 0, 0), 2)
    
    cv2.imwrite('output/bounding_boxes.jpg', output)
    print("✓ Đã vẽ các loại bounding boxes")


# ===== CONTOUR APPROXIMATION =====
def approximate_contours(image_path):
    """Approximate contours với ít điểm hơn"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output = image.copy()
    
    for contour in contours:
        if cv2.contourArea(contour) < 500:
            continue
        
        # Approximate với epsilon khác nhau
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Vẽ contour gốc
        cv2.drawContours(output, [contour], -1, (0, 255, 0), 1)
        
        # Vẽ approximated contour
        cv2.drawContours(output, [approx], -1, (0, 0, 255), 2)
        
        # Vẽ vertices
        for point in approx:
            cv2.circle(output, tuple(point[0]), 5, (255, 0, 0), -1)
        
        print(f"Original: {len(contour)} points -> Approx: {len(approx)} points")
    
    cv2.imwrite('output/contour_approximation.jpg', output)


# ===== MOMENTS VÀ CENTROID =====
def calculate_moments_and_centroid(contour):
    """Tính moments và centroid của contour"""
    # Tính moments
    M = cv2.moments(contour)
    
    # Tính centroid
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
    else:
        cx, cy = 0, 0
    
    return M, (cx, cy)


def draw_centroids(image_path):
    """Vẽ centroids của các contours"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output = image.copy()
    
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) < 500:
            continue
        
        # Vẽ contour
        cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
        
        # Tính và vẽ centroid
        M, (cx, cy) = calculate_moments_and_centroid(contour)
        cv2.circle(output, (cx, cy), 7, (0, 0, 255), -1)
        cv2.putText(output, f"#{i}", (cx+10, cy),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    cv2.imwrite('output/centroids.jpg', output)
    print("✓ Đã vẽ centroids")


# ===== CONTOUR HIERARCHY =====
def analyze_contour_hierarchy(image_path):
    """Phân tích hierarchy của contours (parent-child relationships)"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # RETR_TREE để lấy full hierarchy
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    
    # hierarchy format: [Next, Previous, First_Child, Parent]
    print(f"Total contours: {len(contours)}")
    print(f"Hierarchy shape: {hierarchy.shape}")
    
    # Vẽ với màu khác nhau theo level
    output = image.copy()
    
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) < 100:
            continue
        
        # Lấy parent index
        parent_idx = hierarchy[0][i][3]
        
        # Màu theo level (parent = -1 là root)
        if parent_idx == -1:
            color = (0, 255, 0)  # Green for root
        else:
            color = (0, 0, 255)  # Red for children
        
        cv2.drawContours(output, [contour], -1, color, 2)
    
    cv2.imwrite('output/contour_hierarchy.jpg', output)
    print("✓ Đã phân tích hierarchy")


# Example usage
if __name__ == "__main__":
    # Uncomment để chạy
    # find_and_draw_contours('photos/dog.png')
    # detect_shapes('photos/dog.png')
    # draw_convex_hull('photos/dog.png')
    # draw_bounding_boxes('photos/dog.png')
    # draw_centroids('photos/dog.png')
    
    print("\n✓ Module contour detection sẵn sàng")
