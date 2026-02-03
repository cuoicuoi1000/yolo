# YOLO v5 vs v8 vs v11 by Use Case

## Scope
This guide compares Ultralytics YOLOv5, YOLOv8, and YOLO11 for common vision use cases using the official model/task docs. citeturn1search3turn1search5turn1search0

## Use Case Fit Matrix
| Use case | YOLOv5 | YOLOv8 | YOLO11 | Notes |
|---|---|---|---|---|
| Object detection | Yes | Yes | Yes | All three support detection. citeturn1search3turn1search5turn1search0 |
| Instance segmentation | Available in YOLOv5 repo releases | Yes | Yes | YOLO11 segment models use the `-seg` suffix. citeturn2search0turn1search5turn1search2 |
| Image classification | Available in YOLOv5 repo releases | Yes | Yes | YOLOv8/YOLO11 include classification as a supported task. citeturn2search2turn1search5turn1search0 |
| Pose estimation | No | Yes | Yes | YOLOv8 supports pose; YOLO11 supports pose/keypoints. citeturn1search5turn1search0 |
| Oriented bounding boxes (OBB) | No | Yes | Yes | YOLO11 explicitly lists OBB; YOLOv8 lists OBB as a supported task. citeturn1search0turn1search5 |

## Practical Recommendations
- Choose **YOLOv5** when you need a stable detection baseline in the Ultralytics library. If you require segmentation or classification, note these are provided in the YOLOv5 repo releases. citeturn1search3turn2search0turn2search2
- Choose **YOLOv8** for a modern, general-purpose model family that supports detection, segmentation, classification, pose, and OBB in a unified API. citeturn1search5
- Choose **YOLO11** when you want the latest Ultralytics architecture and improved efficiency. Ultralytics reports YOLO11m achieves higher mAP than YOLOv8m with 22% fewer parameters. citeturn1search0

## Example Model Names
- YOLOv5 detection: `yolov5n.pt` citeturn1search3
- YOLOv8 detection: `yolov8n.pt` citeturn1search5
- YOLO11 detection/seg/pose/obb/cls: `yolo11n.pt`, `yolo11n-seg.pt`, `yolo11n-pose.pt`, `yolo11n-obb.pt`, `yolo11n-cls.pt` citeturn1search0

If you want a version pinned to your current Ultralytics package or want benchmarks on your hardware, I can extend this with exact model sizes, params, and latency numbers.
