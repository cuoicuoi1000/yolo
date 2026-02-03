# Repository Guidelines

## Project Structure & Module Organization
- `index.py` is the main entry point showing a simple preprocessing + YOLO inference flow.
- `examples/` contains focused scripts for OpenCV basics, YOLO detection, and practical utilities (see `examples/README.md`).
- `models/` and top-level `*.pt` files store local YOLO weights.
- `photos/` holds sample input images; `output/` stores generated results.
- `data/` is reserved for datasets and related assets.

## Build, Test, and Development Commands
- `python3 -m venv venv` creates a local virtual environment.
- `source venv/bin/activate` activates the environment.
- `pip install -r requirements.txt` installs pinned dependencies.
- `python index.py` runs the grayscale + YOLO demo.
- `python examples/04_yolo_basic_detection.py` runs a baseline detection example.
- Useful one-liners are collected in `cmd.txt` (model validation, export, CUDA checks).

## Coding Style & Naming Conventions
- Use 4-space indentation and standard Python formatting.
- Prefer `snake_case` for functions/variables (e.g., `read_image`, `convert_to_grayscale`).
- Keep scripts small and task-focused; new examples should follow the numbering pattern in `examples/` (e.g., `11_new_feature.py`).
- If you add formatters/linters (none configured yet), note them here and in `requirements.txt`.

## Testing Guidelines
- No formal automated test suite is currently configured.
- Validate changes by running the relevant example scripts and checking outputs in `output/`.
- If you add tests, document the framework and naming convention (e.g., `tests/test_*.py`).

## Commit & Pull Request Guidelines
- Commit messages follow a Conventional Commits style (e.g., `feat: add yolo demo`).
- PRs should include the following items.
1. A short summary of behavior changes.
2. Sample output references (e.g., files in `output/` or screenshots).
3. Any new dependencies or model weights added.

## Security & Configuration Tips
- Do not commit large datasets or sensitive images; keep them in `data/` or external storage.
- Model files (`*.pt`) are large; only commit weights required for examples to run.
