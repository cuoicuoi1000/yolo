"""
USE CASE: Tối ưu hiệu suất - tăng tốc inference, giảm memory
Sử dụng khi: Cần xử lý real-time, deploy trên edge devices, hoặc xử lý batch lớn
"""

from ultralytics import YOLO
import cv2
import numpy as np
import time
from pathlib import Path


# ===== CHỌN MODEL SIZE PHÙ HỢP =====
def compare_model_speeds():
    """So sánh tốc độ các model sizes"""
    models = {
        'nano': 'yolov8n.pt',
        'small': 'yolov8s.pt',
        'medium': 'yolov8m.pt',
        # 'large': 'yolov8l.pt',
        # 'xlarge': 'yolov8x.pt',
    }
    
    image_path = 'photos/dog.png'
    
    print("Model Size Comparison:")
    print("-" * 50)
    
    for name, model_path in models.items():
        model = YOLO(model_path)
        
        # Warmup
        for _ in range(3):
            model(image_path, verbose=False)
        
        # Benchmark
        start = time.time()
        iterations = 10
        for _ in range(iterations):
            results = model(image_path, verbose=False)
        
        avg_time = (time.time() - start) / iterations
        fps = 1 / avg_time
        
        print(f"{name:10s}: {avg_time*1000:.1f}ms/frame ({fps:.1f} FPS)")


# ===== GIẢM IMAGE SIZE =====
def optimize_image_size(image_path, target_sizes=[640, 480, 320]):
    """Test với các image sizes khác nhau"""
    model = YOLO('models/yolov8n.pt')
    
    print("\nImage Size Impact:")
    print("-" * 50)
    
    for size in target_sizes:
        # Warmup
        model(image_path, imgsz=size, verbose=False)
        
        # Benchmark
        start = time.time()
        iterations = 10
        for _ in range(iterations):
            results = model(image_path, imgsz=size, verbose=False)
        
        avg_time = (time.time() - start) / iterations
        fps = 1 / avg_time
        num_detections = len(results[0].boxes)
        
        print(f"Size {size:4d}: {avg_time*1000:.1f}ms ({fps:.1f} FPS) - {num_detections} detections")


# ===== BATCH PROCESSING =====
def batch_inference(image_paths, batch_size=8):
    """Xử lý nhiều ảnh cùng lúc (nhanh hơn xử lý từng ảnh)"""
    model = YOLO('models/yolov8n.pt')
    
    # Chia thành batches
    batches = [
        image_paths[i:i + batch_size]
        for i in range(0, len(image_paths), batch_size)
    ]
    
    start = time.time()
    all_results = []
    
    for batch in batches:
        # Inference cả batch cùng lúc
        results = model(batch, verbose=False)
        all_results.extend(results)
    
    total_time = time.time() - start
    avg_time = total_time / len(image_paths)
    
    print(f"\nBatch Processing:")
    print(f"Processed {len(image_paths)} images in {total_time:.2f}s")
    print(f"Average: {avg_time*1000:.1f}ms/image ({1/avg_time:.1f} FPS)")
    
    return all_results


# ===== HALF PRECISION (FP16) =====
def use_half_precision():
    """Sử dụng FP16 để tăng tốc trên GPU"""
    model = YOLO('models/yolov8n.pt')
    
    image_path = 'photos/dog.png'
    
    # FP32 (default)
    start = time.time()
    for _ in range(10):
        model(image_path, verbose=False, half=False)
    fp32_time = (time.time() - start) / 10
    
    # FP16
    start = time.time()
    for _ in range(10):
        model(image_path, verbose=False, half=True)
    fp16_time = (time.time() - start) / 10
    
    print(f"\nPrecision Comparison:")
    print(f"FP32: {fp32_time*1000:.1f}ms")
    print(f"FP16: {fp16_time*1000:.1f}ms")
    print(f"Speedup: {fp32_time/fp16_time:.2f}x")


# ===== REDUCE CONFIDENCE THRESHOLD =====
def optimize_confidence_threshold():
    """Tăng confidence threshold để giảm số detections cần xử lý"""
    model = YOLO('models/yolov8n.pt')
    image_path = 'photos/dog.png'
    
    thresholds = [0.25, 0.5, 0.75]
    
    print("\nConfidence Threshold Impact:")
    print("-" * 50)
    
    for conf in thresholds:
        start = time.time()
        results = model(image_path, conf=conf, verbose=False)
        inference_time = (time.time() - start) * 1000
        
        num_boxes = len(results[0].boxes)
        print(f"Conf {conf}: {inference_time:.1f}ms, {num_boxes} detections")


# ===== MULTI-THREADING CHO BATCH =====
def parallel_batch_processing(image_paths):
    """Xử lý nhiều ảnh song song"""
    from concurrent.futures import ThreadPoolExecutor
    
    model = YOLO('models/yolov8n.pt')
    
    def process_single(img_path):
        return model(img_path, verbose=False)
    
    start = time.time()
    
    # Xử lý song song
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_single, image_paths))
    
    total_time = time.time() - start
    print(f"\nParallel Processing:")
    print(f"{len(image_paths)} images in {total_time:.2f}s")
    print(f"Average: {total_time/len(image_paths)*1000:.1f}ms/image")
    
    return results


# ===== MEMORY OPTIMIZATION =====
def optimize_memory():
    """Tips để giảm memory usage"""
    model = YOLO('models/yolov8n.pt')
    
    # 1. Sử dụng model nhỏ hơn
    # yolov8n.pt thay vì yolov8l.pt
    
    # 2. Giảm image size
    results = model('photos/dog.png', imgsz=320, verbose=False)
    
    # 3. Không lưu intermediate results
    # Xử lý và discard ngay
    
    # 4. Clear cache sau mỗi batch
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print("✓ Memory optimization tips applied")


# ===== BENCHMARK FULL PIPELINE =====
def benchmark_full_pipeline():
    """Benchmark toàn bộ pipeline"""
    model = YOLO('models/yolov8n.pt')
    image_path = 'photos/dog.png'
    
    # Warmup
    for _ in range(5):
        model(image_path, verbose=False)
    
    # Benchmark từng bước
    iterations = 20
    
    # 1. Load image
    start = time.time()
    for _ in range(iterations):
        image = cv2.imread(image_path)
    load_time = (time.time() - start) / iterations
    
    # 2. Inference
    start = time.time()
    for _ in range(iterations):
        results = model(image_path, verbose=False)
    inference_time = (time.time() - start) / iterations
    
    # 3. Post-processing (plot)
    results = model(image_path, verbose=False)
    start = time.time()
    for _ in range(iterations):
        annotated = results[0].plot()
    plot_time = (time.time() - start) / iterations
    
    # 4. Save image
    start = time.time()
    for _ in range(iterations):
        cv2.imwrite('output/temp.jpg', annotated)
    save_time = (time.time() - start) / iterations
    
    print("\nPipeline Breakdown:")
    print("-" * 50)
    print(f"Load image:    {load_time*1000:6.1f}ms ({load_time/inference_time*100:5.1f}%)")
    print(f"Inference:     {inference_time*1000:6.1f}ms (100.0%)")
    print(f"Plot results:  {plot_time*1000:6.1f}ms ({plot_time/inference_time*100:5.1f}%)")
    print(f"Save image:    {save_time*1000:6.1f}ms ({save_time/inference_time*100:5.1f}%)")
    print(f"Total:         {(load_time+inference_time+plot_time+save_time)*1000:6.1f}ms")


# Example usage
if __name__ == "__main__":
    print("=== YOLO Performance Optimization ===\n")
    
    # Uncomment để chạy
    # compare_model_speeds()
    # optimize_image_size('photos/dog.png')
    
    # Test batch processing
    # image_paths = ['photos/dog.png', 'photos/cat.png', 'photos/person.png'] * 3
    # batch_inference(image_paths, batch_size=4)
    
    # benchmark_full_pipeline()
    
    print("\n✓ Module performance optimization sẵn sàng")
