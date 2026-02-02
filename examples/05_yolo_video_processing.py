"""
USE CASE: Xử lý video với YOLO - detect objects trong video/webcam
Sử dụng khi: Cần real-time detection, xử lý video file, hoặc stream từ camera
"""

from ultralytics import YOLO
import cv2
import time

# ===== LOAD MODEL =====
model = YOLO('models/yolov8n.pt')


# ===== XỬ LÝ VIDEO FILE =====
def process_video_file(video_path, output_path, conf_threshold=0.25):
    """Xử lý video file và lưu kết quả"""
    # Mở video
    cap = cv2.VideoCapture(video_path)
    
    # Lấy thông tin video
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
    
    # Tạo VideoWriter để lưu output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    start_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Chạy YOLO inference
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # Vẽ kết quả lên frame
        annotated_frame = results[0].plot()
        
        # Ghi frame vào output video
        out.write(annotated_frame)
        
        frame_count += 1
        if frame_count % 30 == 0:  # Log mỗi 30 frames
            elapsed = time.time() - start_time
            fps_actual = frame_count / elapsed
            print(f"Processed {frame_count}/{total_frames} frames ({fps_actual:.1f} fps)")
    
    # Cleanup
    cap.release()
    out.release()
    
    total_time = time.time() - start_time
    print(f"✓ Hoàn thành trong {total_time:.1f}s ({frame_count/total_time:.1f} fps)")


# ===== XỬ LÝ WEBCAM REAL-TIME =====
def process_webcam(camera_id=0, conf_threshold=0.25):
    """Xử lý real-time từ webcam"""
    cap = cv2.VideoCapture(camera_id)
    
    # Set resolution (optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("Nhấn 'q' để thoát")
    
    # FPS counter
    fps_start_time = time.time()
    fps_frame_count = 0
    fps_display = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Chạy inference
        results = model(frame, conf=conf_threshold, verbose=False)
        annotated_frame = results[0].plot()
        
        # Tính FPS
        fps_frame_count += 1
        if fps_frame_count >= 10:
            fps_display = fps_frame_count / (time.time() - fps_start_time)
            fps_start_time = time.time()
            fps_frame_count = 0
        
        # Hiển thị FPS
        cv2.putText(
            annotated_frame,
            f"FPS: {fps_display:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        # Hiển thị frame
        cv2.imshow('YOLO Webcam', annotated_frame)
        
        # Nhấn 'q' để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


# ===== XỬ LÝ VIDEO VỚI TRACKING =====
def process_video_with_tracking(video_path, output_path):
    """Xử lý video với object tracking"""
    cap = cv2.VideoCapture(video_path)
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Sử dụng track() thay vì predict() để có tracking
        results = model.track(frame, persist=True, verbose=False)
        
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
    
    cap.release()
    out.release()
    print("✓ Hoàn thành video tracking")


# ===== SKIP FRAMES ĐỂ XỬ LÝ NHANH HƠN =====
def process_video_skip_frames(video_path, output_path, skip_frames=2):
    """Xử lý video nhưng skip một số frames để nhanh hơn"""
    cap = cv2.VideoCapture(video_path)
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Output FPS thấp hơn
    output_fps = fps // (skip_frames + 1)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
    
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Chỉ xử lý mỗi N frames
        if frame_count % (skip_frames + 1) == 0:
            results = model(frame, verbose=False)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)
        
        frame_count += 1
    
    cap.release()
    out.release()
    print(f"✓ Xử lý {frame_count} frames, output {frame_count//(skip_frames+1)} frames")


# Example usage (comment out khi không dùng)
# process_video_file('input_video.mp4', 'output/detected_video.mp4')
# process_webcam(camera_id=0)

print("✓ Module video processing sẵn sàng")
