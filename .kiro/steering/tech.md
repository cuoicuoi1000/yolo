# Technology Stack

## Python Environment

- **Python Version:** 3.10.19
- **Environment Management:** venv (virtual environment)

## Core Libraries

### Deep Learning
- **PyTorch** (>=2.5.0) - Deep learning framework
- **torchvision** (>=0.20.0) - Computer vision utilities

### Object Detection
- **ultralytics** (>=8.3.0) - YOLOv8/YOLO11 implementation

### Computer Vision
- **opencv-python** (>=4.10.0) - Image/video processing
- **Pillow** (>=11.0.0) - Image manipulation

### Data Processing
- **numpy** (>=1.26.0, <2.0.0) - Numerical computing
- **pandas** (>=2.2.0) - Data analysis
- **scikit-learn** (>=1.5.0) - ML utilities and metrics

### Visualization
- **matplotlib** (>=3.9.0) - Plotting and visualization
- **seaborn** (>=0.13.0) - Statistical visualization

### Utilities
- **tqdm** (>=4.66.0) - Progress bars
- **PyYAML** (>=6.0.2) - Configuration management

## Common Commands

### Environment Setup
```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
TMPDIR=/home/dungdv/tmp pip install --no-cache-dir -r requirements.txt
```

### Running the Application
```bash
python index.py
```

## Build System

- **Package Manager:** pip
- **Dependencies:** Defined in `requirements.txt`
- **Temp Directory:** Custom TMPDIR used during installation to manage disk space
