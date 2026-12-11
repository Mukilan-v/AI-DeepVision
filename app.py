"""Flask web server for Deep Vision Crowd Monitor (no PWA)."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict
from datetime import datetime
import io
from pathlib import Path
import threading
import time
from typing import Any

import cv2
from flask import Flask, Response, jsonify, render_template, request
import numpy as np
from PIL import Image, ImageOps

from crowd_engine import AnalysisResult, CrowdAnalyzer, MonitorConfig

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "yolov8n.onnx"
CROWD_MODEL_PATH = BASE_DIR / "models" / "yolov8n_crowdhuman.onnx"
HEAD_MODEL_PATH = BASE_DIR / "models" / "yolo-head-nano.onnx"
UPLOAD_DIR = BASE_DIR / "uploads"
SAMPLE_PATH = BASE_DIR / "static" / "sample_crowd.jpg"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024  # 150 MB max upload

analyzer = CrowdAnalyzer(
    MODEL_PATH,
    crowd_model_path=CROWD_MODEL_PATH,
    head_model_path=HEAD_MODEL_PATH,
)
config_lock = threading.Lock()
current_config = MonitorConfig()
last_image_lock = threading.Lock()
last_image_state: dict[str, Any] = {"frame": None, "name": "Uploaded Image"}


class StreamManager:
    """Manages webcam or uploaded video processing in a background thread."""

    def __init__(self, engine: CrowdAnalyzer) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._source: int | str | None = None
        self._source_label: str = "Idle"
        self._latest_jpeg: bytes | None = None
        self._latest_metrics: dict[str, Any] | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=60)
        self._alerts: deque[dict[str, Any]] = deque(maxlen=40)
        self._last_alert_time = 0.0
        self._last_status = "NORMAL"
        self._error: str | None = None

    def record_result(self, result: AnalysisResult, source_name: str) -> None:
        """Store count history and deduplicated overcrowd/warning alerts."""
        now_str = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._latest_metrics = result.to_dict()
            self._history.append(
                {
                    "time": now_str,
                    "count": result.count,
                    "density": result.density_score,
                    "status": result.status,
                }
            )
            now = time.time()
            should_log = (
                result.status in ("WARNING", "OVERCROWDED")
                and (
                    result.status != self._last_status
                    or (now - self._last_alert_time) >= 5.0
                )
            )
            if should_log:
                self._alerts.appendleft(
                    {
                        "time": now_str,
                        "source": source_name,
                        "status": result.status,
                        "count": result.count,
                        "reason": result.alert_reason,
                    }
                )
                self._last_alert_time = now
            self._last_status = result.status

    def start(self, source: int | str, label: str) -> tuple[bool, str]:
        self.stop()
        with self._lock:
            self._source = source
            self._source_label = label
            self._error = None
            self._running = True
            self._latest_jpeg = None

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True, f"Started {label}"

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._source_label = "Idle"

    def _run_loop(self) -> None:
        src = self._source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            with self._lock:
                self._error = f"Unable to open video source: {self._source_label}"
                self._running = False
            return

        is_file = isinstance(src, str)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_delay = (1.0 / fps) if (is_file and fps and 1 <= fps <= 60) else 0.01

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    label = self._source_label

                t_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    with self._lock:
                        self._error = "Camera stream interrupted"
                        self._running = False
                    break

                # Resize only very large frames to preserve small-person detail.
                h, w = frame.shape[:2]
                if w > 1280:
                    scale = 1280.0 / w
                    frame = cv2.resize(frame, (1280, int(h * scale)))

                with config_lock:
                    cfg = MonitorConfig(**asdict(current_config))

                annotated, result = self.engine.analyze_frame(
                    frame,
                    cfg,
                    mode_override=(cfg.detection_mode if is_file else "fast"),
                )
                ok_enc, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok_enc:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()

                self.record_result(result, label)

                elapsed = time.perf_counter() - t_start
                sleep_time = max(0.0, frame_delay - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            cap.release()

    def get_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "source": self._source_label,
                "error": self._error,
                "metrics": self._latest_metrics,
                "history": list(self._history),
                "alerts": list(self._alerts),
            }

    def clear_alerts(self) -> None:
        with self._lock:
            self._alerts.clear()


stream_manager = StreamManager(analyzer)


def _cleanup_uploads(keep_path: Path | None = None) -> None:
    """Keep disk usage minimal by removing old temporary uploaded videos."""
    for item in UPLOAD_DIR.iterdir():
        if item.is_file() and item != keep_path:
            try:
                item.unlink()
            except OSError:
                pass


def _encode_image_data_url(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode output image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.route("/")
def index() -> str:
    return render_template("index.html", has_sample=SAMPLE_PATH.exists())


@app.route("/api/health")
def health() -> Response:
    with config_lock:
        cfg_dict = asdict(current_config)
    return jsonify(
        {
            "status": "ok",
            "model": MODEL_PATH.name,
            "pwa": False,
            "config": cfg_dict,
        }
    )


@app.route("/api/config", methods=["POST"])
def update_config() -> Response:
    data = request.get_json(silent=True) or {}
    with config_lock:
        if "conf_threshold" in data:
            current_config.conf_threshold = float(np.clip(float(data["conf_threshold"]), 0.1, 0.9))
        if "warn_count" in data:
            current_config.warn_count = max(1, int(data["warn_count"]))
        if "overcrowd_count" in data:
            current_config.overcrowd_count = max(1, int(data["overcrowd_count"]))
        if "zone_overcrowd_count" in data:
            current_config.zone_overcrowd_count = max(1, int(data["zone_overcrowd_count"]))
        if "show_boxes" in data:
            current_config.show_boxes = bool(data["show_boxes"])
        if "show_heatmap" in data:
            current_config.show_heatmap = bool(data["show_heatmap"])
        if "show_grid" in data:
            current_config.show_grid = bool(data["show_grid"])
        if "high_accuracy" in data:
            current_config.high_accuracy = bool(data["high_accuracy"])
        if "detection_mode" in data and data["detection_mode"] in ("fast", "tiled_2x2", "dense_crowd"):
            current_config.detection_mode = str(data["detection_mode"])
            current_config.high_accuracy = current_config.detection_mode != "fast"
        if "heatmap_alpha" in data:
            current_config.heatmap_alpha = float(np.clip(float(data["heatmap_alpha"]), 0.1, 0.85))
        cfg_dict = asdict(current_config)
    return jsonify({"ok": True, "config": cfg_dict})


def _decode_and_orient_image(raw_bytes: bytes) -> np.ndarray | None:
    """Decode uploaded image bytes, apply EXIF orientation, and cap oversized dims."""
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        rgb = np.array(pil_img.convert("RGB"))
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if frame is None:
        return None

    h, w = frame.shape[:2]
    max_side = max(h, w)
    if max_side > 1600:
        scale = 1600.0 / float(max_side)
        frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))))
    return frame


@app.route("/api/analyze-image", methods=["POST"])
def analyze_image() -> tuple[Response, int] | Response:
    if "file" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files["file"]
    frame = _decode_and_orient_image(file.read())
    if frame is None:
        return jsonify({"error": "Unsupported or corrupt image file"}), 400

    name = file.filename or "Uploaded Image"
    with last_image_lock:
        last_image_state["frame"] = frame.copy()
        last_image_state["name"] = name

    with config_lock:
        cfg = MonitorConfig(**asdict(current_config))

    annotated, result = analyzer.analyze_frame(frame, cfg)
    stream_manager.record_result(result, name)
    return jsonify(
        {
            "image_data_url": _encode_image_data_url(annotated),
            "metrics": result.to_dict(),
            "snapshot": stream_manager.get_snapshot(),
        }
    )


@app.route("/api/rotate-image", methods=["POST"])
def rotate_image() -> tuple[Response, int] | Response:
    with last_image_lock:
        frame = last_image_state.get("frame")
        name = last_image_state.get("name", "Uploaded Image")
        if frame is None:
            return jsonify({"error": "No image loaded to rotate"}), 400
        rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        last_image_state["frame"] = rotated

    with config_lock:
        cfg = MonitorConfig(**asdict(current_config))

    annotated, result = analyzer.analyze_frame(rotated, cfg)
    stream_manager.record_result(result, name)
    return jsonify(
        {
            "image_data_url": _encode_image_data_url(annotated),
            "metrics": result.to_dict(),
            "snapshot": stream_manager.get_snapshot(),
        }
    )


@app.route("/api/analyze-sample", methods=["POST"])
def analyze_sample() -> tuple[Response, int] | Response:
    if not SAMPLE_PATH.exists():
        return jsonify({"error": "Sample image not found"}), 404
    frame = cv2.imread(str(SAMPLE_PATH))
    if frame is None:
        return jsonify({"error": "Failed to read sample image"}), 500

    with last_image_lock:
        last_image_state["frame"] = frame.copy()
        last_image_state["name"] = "Sample Crowd Image"

    with config_lock:
        cfg = MonitorConfig(**asdict(current_config))

    annotated, result = analyzer.analyze_frame(frame, cfg)
    stream_manager.record_result(result, "Sample Crowd Image")
    return jsonify(
        {
            "image_data_url": _encode_image_data_url(annotated),
            "metrics": result.to_dict(),
            "snapshot": stream_manager.get_snapshot(),
        }
    )


@app.route("/api/upload-video", methods=["POST"])
def upload_video() -> tuple[Response, int] | Response:
    if "file" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    file = request.files["file"]
    filename = Path(file.filename or "video.mp4").name
    dest = UPLOAD_DIR / filename
    stream_manager.stop()
    _cleanup_uploads()
    file.save(dest)

    ok, msg = stream_manager.start(str(dest), f"Video: {filename}")
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stream/start", methods=["POST"])
def start_webcam() -> Response:
    data = request.get_json(silent=True) or {}
    cam_index = int(data.get("camera_index", 0))
    ok, msg = stream_manager.start(cam_index, f"Webcam #{cam_index}")
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stream/stop", methods=["POST"])
def stop_stream() -> Response:
    stream_manager.stop()
    return jsonify({"ok": True, "message": "Stream stopped"})


@app.route("/video_feed")
def video_feed() -> Response:
    def generate():
        while True:
            snap = stream_manager.get_snapshot()
            frame_bytes = stream_manager.get_frame()
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            elif not snap["running"]:
                break
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/live-metrics")
def live_metrics() -> Response:
    return jsonify(stream_manager.get_snapshot())


@app.route("/api/alerts/clear", methods=["POST"])
def clear_alerts() -> Response:
    stream_manager.clear_alerts()
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False, threaded=True)
