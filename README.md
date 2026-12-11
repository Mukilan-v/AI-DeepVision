# Deep Vision Crowd Monitor

AI-enabled crowd density estimation and overcrowd detection built with **ONNX Runtime (`yolov8n.onnx`)**, **OpenCV**, and a clean **Flask** web dashboard (no PWA required).

## Features
- **Ultra-Lightweight CPU Inference:** Runs a 3-model ONNX ensemble (`yolov8n.onnx`, `yolov8n_crowdhuman.onnx`, `yolo-head-nano.onnx`, ~35.6 MB total) via `onnxruntime` without requiring PyTorch or CUDA.
- **Dense & Aerial Crowd Detection:** Combines COCO full-body, CrowdHuman, and SCUT-HEAD top-down head detection with `2x2` / `3x3` / `4x4` overlapping tiled inference to detect large, dense, and aerial crowds.
- **Blurry & Low-Light Restoration:** Automatically detects blurry/hazy/dark frames and applies unsharp masking + LAB CLAHE contrast enhancement.
- **Orientation-Aware Upload:** Applies EXIF auto-rotation, includes a **Rotate 90°** button, and runs automatic 90°/270° fallback when people appear sideways.
- **Head-Anchored Gaussian Density Heatmap:** Places compact, smoothly feathered density markers on each person's head with 3×3 spatial zone monitoring.
- **Overcrowd Detection & Alert Log:** Configurable warning, total overcrowd, and per-zone limits with live `NORMAL` / `WARNING` / `OVERCROWDED` status and timestamped alerts.
- **Multiple Input Sources:** Analyze uploaded images, uploaded video clips, live webcam streams, or the built-in sample image.

## Quick Start

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install --no-cache-dir -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```
   *(On Windows, you can also double-click `run.bat`.)*

4. **Open in browser:**
   Navigate to `http://127.0.0.1:5050`.
