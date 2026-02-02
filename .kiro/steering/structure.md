# Project Structure

## Directory Organization

```
.
├── .kiro/              # Kiro configuration and steering rules
│   └── steering/       # AI assistant guidance documents
├── data/               # Dataset storage (empty, excluded from git)
├── models/             # Pre-trained YOLO models
│   ├── yolo11l.pt     # YOLO11 large model
│   └── yolov8n.pt     # YOLOv8 nano model
├── output/             # Processed images and results
├── photos/             # Sample input images
│   ├── cat.png
│   ├── dog.png
│   ├── dog2.png
│   └── person.png
├── venv/               # Python virtual environment
├── index.py            # Main application entry point
├── requirements.txt    # Python dependencies
├── .python-version     # Python version specification
├── .gitignore          # Git ignore rules
├── EXPLAIN_LIB.md      # Library documentation (Vietnamese)
└── cmd.txt             # Common commands reference
```

## Key Files

- **index.py** - Main script containing image processing and YOLO inference logic
- **requirements.txt** - All project dependencies with version constraints
- **models/** - Contains pre-trained YOLO model weights (.pt files)
- **photos/** - Sample images for testing
- **output/** - Generated results from image processing

## Code Organization

### Main Module (index.py)

Functions are organized by responsibility:
- `read_image()` - Image loading
- `convert_to_grayscale()` - Image preprocessing
- `save_image()` - Image output
- Main execution block - Pipeline orchestration and YOLO inference

## Conventions

- Model files use `.pt` extension (PyTorch format)
- Output images saved to `output/` directory
- Hardcoded paths in main block should be updated for different use cases
- Vietnamese documentation in `EXPLAIN_LIB.md`
