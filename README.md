# Deep Vision Crowd Monitor

**AI-Enabled Crowd Density Estimation and Overcrowd Detection** — an ultra-lightweight CPU application built with **ONNX Runtime**, **OpenCV**, and a **Flask** web dashboard (no PWA or GPU/PyTorch installation required).

---

## Screenshots & Results

### 1. Web Dashboard
![Deep Vision Crowd Monitor Dashboard](assets/dashboard-home.png)

### 2. Dense Bleacher Crowd Detection (`135` people detected — `OVERCROWDED`)
![Dense Stadium Crowd Detection](assets/crowd-stadium-result.jpg)

### 3. Aerial Plaza Crowd Detection (`254` people detected — `OVERCROWDED`)
![Aerial Crowd Detection](assets/crowd-aerial-result.jpg)

---

## Certificate of Completion

![Infosys Springboard Certificate of Completion](assets/certificate-of-completion.png)

---

## How It Works

1. **Image / Video / Webcam Input (`app.py`):**
   - Uploaded images are decoded with automatic EXIF orientation correction (`ImageOps.exif_transpose`) and capped at `1600 px` on the longest side.
   - Uploaded video clips and live webcam feeds run in a background `StreamManager` thread and stream live MJPEG frames to `/video_feed`.
2. **Clarity & Low-Light Preprocessing (`CrowdAnalyzer._enhance_if_needed`):**
   - Uses patch-wise Laplacian sharpness (`85th` percentile over a `6×6` grid) to detect genuinely blurry frames without being tricked by flat backgrounds.
   - Applies unsharp masking for blurry images and LAB CLAHE contrast enhancement for dark or hazy frames.
3. **3-Model ONNX Ensemble + Multi-Scale Tiling (`CrowdAnalyzer._detect_people`):**
   - **`models/yolov8n.onnx` (COCO full-body):** Primary detector for close, medium, and portrait people (`Full + 2×2` and `3×3` tiles in non-dense scenes).
   - **`models/yolov8n_crowdhuman.onnx` (CrowdHuman):** Automatically engaged alongside **`models/yolo-head-nano.onnx` (SCUT-HEAD)** when a scene has `>= 6` post-NMS detections, scanning `Full + 2×2 + 3×3 + 4×4` overlapping tiles to detect packed and top-down aerial crowds.
   - Merges boxes using OpenCV NMS (`cv2.dnn.NMSBoxes`), filters tile-seam fragments, suppresses inner sub-part duplicates (`IoS >= 0.55`), and checks `90°` / `270°` rotation fallback if an image appears sideways.
4. **Head-Anchored Density Estimation (`CrowdAnalyzer._build_density_map`):**
   - Locates each person's head center (`_estimate_head_anchor`) — including scanning the top `28%` strip for wide sitting/profile poses.
   - Builds a scale-proportional 2D Gaussian density heatmap (`COLORMAP_JET`) with smooth feathered alpha blending.
5. **3×3 Spatial Zone Monitoring & Overcrowd Alerts (`CrowdAnalyzer._evaluate_zones_and_status`):**
   - Counts people across a configurable `3×3` grid (`Z1-1` through `Z3-3`) and evaluates `NORMAL`, `WARNING`, and `OVERCROWDED` status against total count and per-zone thresholds.

---

## Project Structure & File Guide

| File / Folder | Purpose |
| --- | --- |
| [app.py](app.py) | Flask web server, `StreamManager` background thread, EXIF image decoding, MJPEG `/video_feed`, and REST API endpoints (`/api/analyze-image`, `/api/rotate-image`, `/api/upload-video`, `/api/stream/start`, `/api/stream/stop`, `/api/live-metrics`, `/api/config`, `/api/health`). |
| [crowd_engine.py](crowd_engine.py) | Core AI pipeline (`MonitorConfig`, `AnalysisResult`, `CrowdAnalyzer`): ONNX session loading, image preprocessing, multi-scale tiled inference, orientation fallback, head anchor estimation, Gaussian density heatmap, and zone/overcrowd evaluation. |
| [templates/index.html](templates/index.html) | Main web dashboard layout (live monitor viewport, metrics cards, 3×3 zone grid, threshold/mode controls, and alert log). |
| [static/style.css](static/style.css) | Professional light-theme stylesheet for the dashboard, status pills, zone heatmap grid, and alert log. |
| [static/app.js](static/app.js) | Frontend controller handling image/video uploads, webcam start/stop, 90° rotation, live metrics polling, and threshold/mode updates. |
| [static/sample_crowd.jpg](static/sample_crowd.jpg) | Built-in sample image used by the **Test Sample** button. |
| `models/yolov8n.onnx` | YOLOv8n COCO ONNX model (~12.2 MB) for general person detection. |
| `models/yolov8n_crowdhuman.onnx` | YOLOv8n CrowdHuman ONNX model (~11.7 MB) for dense crowd detection. |
| `models/yolo-head-nano.onnx` | YOLOv8n SCUT-HEAD ONNX model (~11.7 MB) for top-down/aerial head detection. |
| [requirements.txt](requirements.txt) | Pinned Python dependencies (`flask`, `numpy`, `pillow`, `opencv-python-headless`, `onnxruntime`). |
| [run.bat](run.bat) | Windows one-click launcher that runs `.venv\Scripts\python.exe app.py`. |
| `assets/` | Dashboard and crowd detection screenshots displayed in this README. |

---

## Quick Start

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

2. **Install lightweight dependencies:**
   ```bash
   pip install --no-cache-dir -r requirements.txt
   ```

3. **Run the server:**
   ```bash
   python app.py
   ```
   *(On Windows, you can also double-click `run.bat`.)*

4. **Open in browser:**
   Go to `http://127.0.0.1:5050`.

---

## Detection Modes & Controls

- **Dense Crowd (Full + 2x2 + 3x3 Multi-Scale):** Default mode for uploaded images and videos; automatically activates the 3-model ensemble and `4×4` tiling on crowded scenes.
- **High Accuracy (Full + 2x2 Tiled):** Faster multi-scale mode suited for higher-FPS video analysis.
- **Fast (Single Pass):** Single full-frame pass used for smooth real-time webcam feeds.
- **Configurable Thresholds:** Adjust **Warning Count** (default `8`), **Overcrowd Count** (default `15`), **Zone Limit** (default `5`), and **Confidence** (`0.10`–`0.85`, default `0.22`) live from the sidebar.
