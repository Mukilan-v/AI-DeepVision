"""Core AI person detection, crowd density estimation, and overcrowd detection engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class MonitorConfig:
    """Runtime thresholds and visualization options."""

    conf_threshold: float = 0.22
    iou_threshold: float = 0.58
    warn_count: int = 8
    overcrowd_count: int = 15
    zone_overcrowd_count: int = 5
    grid_rows: int = 3
    grid_cols: int = 3
    show_boxes: bool = True
    show_heatmap: bool = True
    show_grid: bool = True
    high_accuracy: bool = True
    detection_mode: str = "dense_crowd"  # "fast", "tiled_2x2", "dense_crowd"
    heatmap_alpha: float = 0.48


@dataclass
class AnalysisResult:
    """Structured metrics returned for each analyzed frame."""

    count: int
    status: str
    alert_reason: str
    density_score: float
    peak_zone_count: int
    overcrowded_zones: list[str]
    zone_counts: list[list[int]]
    inference_ms: float
    boxes: list[dict[str, Any]]
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CrowdAnalyzer:
    """Lightweight CPU ONNX crowd detector with Gaussian density estimation."""

    INPUT_SIZE = 640
    PERSON_CLASS_ID = 0

    @staticmethod
    def _load_session(
        path: str | Path, opts: ort.SessionOptions
    ) -> tuple[ort.InferenceSession, str, str]:
        sess = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        return sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name

    def __init__(
        self,
        model_path: str | Path,
        crowd_model_path: str | Path | None = None,
        head_model_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sessions: dict[str, tuple[ort.InferenceSession, str, str]] = {
            "coco": self._load_session(self.model_path, opts)
        }
        for key, opt_path in (("crowd", crowd_model_path), ("head", head_model_path)):
            if opt_path is not None and Path(opt_path).exists():
                self.sessions[key] = self._load_session(opt_path, opts)

        self._lock = threading.Lock()

    def _letterbox(self, image: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Resize image to 640x640 with aspect-ratio-preserving padding."""
        h, w = image.shape[:2]
        scale = min(self.INPUT_SIZE / w, self.INPUT_SIZE / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = (self.INPUT_SIZE - new_w) // 2
        pad_h = (self.INPUT_SIZE - new_h) // 2
        canvas = np.full((self.INPUT_SIZE, self.INPUT_SIZE, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
        return canvas, scale, (pad_w, pad_h)

    @staticmethod
    def _enhance_if_needed(frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Restore clarity on genuinely blurry, dark, hazy, or low-contrast frames.

        Uses patch-wise max/p90 Laplacian variance so smooth backgrounds (walls, roads,
        sky) do not falsely trigger blur mode on a sharp foreground subject.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        # Downsample into a 6x6 grid of local sharpness scores to ignore flat background.
        grid_sharp = cv2.resize(lap * lap, (6, 6), interpolation=cv2.INTER_AREA)
        sharp_p90 = float(np.percentile(grid_sharp, 85))
        mean_val = float(gray.mean())
        std_val = float(gray.std())

        is_blurry = sharp_p90 < 95.0
        is_unclear_contrast = mean_val < 95.0 or mean_val > 200.0 or std_val < 36.0

        out = frame
        if is_unclear_contrast:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_chan)
            enhanced = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
            out = cv2.addWeighted(enhanced, 0.70, out, 0.30, 0)

        if is_blurry:
            sigma = 2.0 if sharp_p90 < 40.0 else 1.5
            weight = 1.85 if sharp_p90 < 40.0 else 1.55
            soft = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
            out = cv2.addWeighted(out, weight, soft, -(weight - 1.0), 0)

        return out, is_blurry

    def _infer_raw(
        self,
        crop: np.ndarray,
        conf_threshold: float,
        model_key: str = "coco",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run single YOLOv8n ONNX pass on a crop and return (boxes_xyxy, scores)."""
        h, w = crop.shape[:2]
        padded, scale, (pad_w, pad_h) = self._letterbox(crop)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

        key = model_key if model_key in self.sessions else "coco"
        sess, in_name, out_name = self.sessions[key]

        with self._lock:
            preds = sess.run([out_name], {in_name: blob})[0]

        # Output shape: [1, 84, 8400] (COCO) or [1, 5, 8400] (CrowdHuman/Head) -> [8400, C]
        rows = np.squeeze(preds, axis=0).T
        person_scores = rows[:, 4 + self.PERSON_CLASS_ID]
        mask = person_scores >= conf_threshold
        if not np.any(mask):
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        filtered_rows = rows[mask]
        filtered_scores = person_scores[mask]

        coords = filtered_rows[:, :4].copy()
        if np.max(coords) <= 2.0:
            coords *= float(self.INPUT_SIZE)

        cx = (coords[:, 0] - pad_w) / scale
        cy = (coords[:, 1] - pad_h) / scale
        bw = coords[:, 2] / scale
        bh = coords[:, 3] / scale

        x1 = np.clip(cx - bw / 2.0, 0, w - 1)
        y1 = np.clip(cy - bh / 2.0, 0, h - 1)
        x2 = np.clip(cx + bw / 2.0, 0, w - 1)
        y2 = np.clip(cy + bh / 2.0, 0, h - 1)

        boxes = np.column_stack([x1, y1, x2, y2]).astype(np.float32)
        min_w = 5.0 if key != "coco" else 8.0
        min_h = 5.0 if key != "coco" else 12.0
        valid = ((boxes[:, 2] - boxes[:, 0]) >= min_w) & ((boxes[:, 3] - boxes[:, 1]) >= min_h)
        return boxes[valid], filtered_scores[valid]

    @staticmethod
    def _ios(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """Intersection over Smaller box area to suppress split tile fragments."""
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return float(inter / min(area_a, area_b))

    def _run_tile_grid(
        self,
        proc_frame: np.ndarray,
        grid_n: int,
        overlap_frac: float,
        conf_threshold: float,
        all_boxes: list[np.ndarray],
        all_scores: list[float],
        model_key: str = "coco",
        is_crowd_flags: list[bool] | None = None,
    ) -> None:
        """Run overlapping grid_n x grid_n crops and append mapped detections."""
        h, w = proc_frame.shape[:2]
        if grid_n <= 1 or min(h, w) < 200:
            return

        # Compute tile size so adjacent tiles overlap by overlap_frac.
        tile_w = min(w, max(120, int(w / (grid_n - (grid_n - 1) * overlap_frac))))
        tile_h = min(h, max(120, int(h / (grid_n - (grid_n - 1) * overlap_frac))))
        xs = [int(round(i * (w - tile_w) / (grid_n - 1))) for i in range(grid_n)]
        ys = [int(round(j * (h - tile_h) / (grid_n - 1))) for j in range(grid_n)]
        margin = 6.0

        for ty in ys:
            for tx in xs:
                crop = proc_frame[ty : ty + tile_h, tx : tx + tile_w]
                t_boxes, t_scores = self._infer_raw(
                    crop, conf_threshold, model_key=model_key
                )
                for box, score in zip(t_boxes, t_scores):
                    touches_internal_seam = (
                        (tx > 0 and box[0] <= margin)
                        or (ty > 0 and box[1] <= margin)
                        or (tx + tile_w < w and box[2] >= tile_w - margin)
                        or (ty + tile_h < h and box[3] >= tile_h - margin)
                    )
                    if touches_internal_seam:
                        continue
                    # Ignore cropped parts of giant foreground people inside small tiles.
                    if (box[2] - box[0]) > tile_w * 0.88 or (box[3] - box[1]) > tile_h * 0.88:
                        continue
                    mapped = np.array(
                        [box[0] + tx, box[1] + ty, box[2] + tx, box[3] + ty],
                        dtype=np.float32,
                    )
                    all_boxes.append(mapped)
                    all_scores.append(float(score))
                    if is_crowd_flags is not None:
                        is_crowd_flags.append(model_key != "coco")

    @staticmethod
    def _estimate_head_anchor(
        frame: np.ndarray,
        bx1: int,
        by1: int,
        bx2: int,
        by2: int,
        is_head_box: bool = False,
    ) -> tuple[int, int]:
        """Locate the person's head center inside their bounding box."""
        bw_i = bx2 - bx1
        bh_i = by2 - by1
        if is_head_box or bw_i > bh_i * 1.15 or bh_i <= bw_i * 1.35:
            # Head-only box, square box, or horizontal person: center of box is the head.
            return int((bx1 + bx2) / 2), int((by1 + by2) / 2)

        head_y = int(by1 + 0.14 * bh_i)
        center_x = int((bx1 + bx2) / 2)

        # If wide box (e.g. sitting in profile with legs stretched), find head in top strip.
        if bw_i > bh_i * 0.58 and bw_i >= 24 and bh_i >= 24:
            strip_h = max(10, int(0.28 * bh_i))
            strip = frame[by1 : min(frame.shape[0], by1 + strip_h), bx1:bx2]
            if strip.size > 0 and strip.shape[1] >= 12:
                gray_s = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                gx = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3))
                gy = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3))
                col_edge = (gx + gy).mean(axis=0)

                edge_w = max(3, int(bw_i * 0.08))
                bg_left = np.median(strip[:, :edge_w].astype(np.float32), axis=(0, 1))
                bg_right = np.median(strip[:, -edge_w:].astype(np.float32), axis=(0, 1))
                bg_ref = (bg_left + bg_right) * 0.5
                col_diff = np.linalg.norm(
                    strip.astype(np.float32) - bg_ref[None, None, :], axis=2
                ).mean(axis=0)

                def _norm1d(arr: np.ndarray) -> np.ndarray:
                    mx = float(arr.max())
                    return arr / mx if mx > 1e-5 else arr

                score_1d = 0.55 * _norm1d(col_edge) + 0.45 * _norm1d(col_diff)
                win = max(5, bw_i // 5)
                kernel = np.ones(win, dtype=np.float32) / float(win)
                smoothed = np.convolve(score_1d, kernel, mode="same")
                margin_x = max(1, int(0.10 * bw_i))
                if bw_i > margin_x * 2 + 2:
                    peak_local = int(np.argmax(smoothed[margin_x : bw_i - margin_x])) + margin_x
                else:
                    peak_local = int(np.argmax(smoothed))
                return bx1 + peak_local, head_y

        return center_x, head_y

    def _detect_people(
        self,
        frame: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
        detection_mode: str = "dense_crowd",
    ) -> list[dict[str, Any]]:
        """Detect people using COCO + specialized CrowdHuman multi-scale tiling."""
        proc_frame, is_blurry = self._enhance_if_needed(frame)
        eff_conf = max(0.14, conf_threshold - 0.05) if is_blurry else conf_threshold

        all_boxes: list[np.ndarray] = []
        all_scores: list[float] = []
        is_crowd_flags: list[bool] = []

        # Pass 0: full frame COCO
        full_boxes, full_scores = self._infer_raw(proc_frame, eff_conf, model_key="coco")
        for box, score in zip(full_boxes, full_scores):
            all_boxes.append(box)
            all_scores.append(float(score))
            is_crowd_flags.append(False)

        if detection_mode in ("tiled_2x2", "dense_crowd"):
            self._run_tile_grid(
                proc_frame,
                2,
                0.25,
                eff_conf,
                all_boxes,
                all_scores,
                model_key="coco",
                is_crowd_flags=is_crowd_flags,
            )

        if detection_mode == "dense_crowd":
            # Check post-NMS full-frame count so a single person's raw anchors don't trigger dense mode.
            def _nms_count(boxes_xyxy: np.ndarray, scores_arr: np.ndarray, min_s: float) -> int:
                if len(boxes_xyxy) == 0:
                    return 0
                keep_m = scores_arr >= min_s
                if not np.any(keep_m):
                    return 0
                b = boxes_xyxy[keep_m]
                s = scores_arr[keep_m]
                xywh = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]).tolist()
                return len(cv2.dnn.NMSBoxes(xywh, s.tolist(), min_s, iou_threshold))

            is_dense_scene = _nms_count(full_boxes, full_scores, eff_conf) >= 6
            if "crowd" in self.sessions:
                ch_probe_conf = max(0.16, eff_conf - 0.04)
                ch_full_boxes, ch_full_scores = self._infer_raw(
                    proc_frame, ch_probe_conf, model_key="crowd"
                )
                is_dense_scene = is_dense_scene or (_nms_count(ch_full_boxes, ch_full_scores, 0.24) >= 6)
                if is_dense_scene:
                    for box, score in zip(ch_full_boxes, ch_full_scores):
                        all_boxes.append(box)
                        all_scores.append(float(score))
                        is_crowd_flags.append(True)
                    for grid_n, ov in ((2, 0.25), (3, 0.28), (4, 0.30)):
                        self._run_tile_grid(
                            proc_frame,
                            grid_n,
                            ov,
                            ch_probe_conf,
                            all_boxes,
                            all_scores,
                            model_key="crowd",
                            is_crowd_flags=is_crowd_flags,
                        )
                else:
                    for box, score in zip(ch_full_boxes, ch_full_scores):
                        if float(score) >= max(0.35, eff_conf):
                            all_boxes.append(box)
                            all_scores.append(float(score))
                            is_crowd_flags.append(True)

            # In dense scenes, also run SCUT-HEAD detector for top-down aerial heads.
            if is_dense_scene and "head" in self.sessions:
                head_conf = max(0.24, eff_conf)
                h_full_boxes, h_full_scores = self._infer_raw(
                    proc_frame, head_conf, model_key="head"
                )
                for box, score in zip(h_full_boxes, h_full_scores):
                    all_boxes.append(box)
                    all_scores.append(float(score))
                    is_crowd_flags.append(True)
                for grid_n, ov in ((2, 0.25), (3, 0.28), (4, 0.30)):
                    self._run_tile_grid(
                        proc_frame,
                        grid_n,
                        ov,
                        head_conf,
                        all_boxes,
                        all_scores,
                        model_key="head",
                        is_crowd_flags=is_crowd_flags,
                    )

            if not is_dense_scene:
                self._run_tile_grid(
                    proc_frame,
                    3,
                    0.28,
                    eff_conf,
                    all_boxes,
                    all_scores,
                    model_key="coco",
                    is_crowd_flags=is_crowd_flags,
                )

        if not all_boxes:
            return []

        boxes_arr = np.vstack(all_boxes)
        nms_boxes = np.column_stack(
            [
                boxes_arr[:, 0],
                boxes_arr[:, 1],
                boxes_arr[:, 2] - boxes_arr[:, 0],
                boxes_arr[:, 3] - boxes_arr[:, 1],
            ]
        ).tolist()

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            all_scores,
            score_threshold=min(eff_conf, 0.16),
            nms_threshold=iou_threshold,
        )
        if len(indices) == 0:
            return []

        # Prioritize COCO full-body detections over head-only boxes when they overlap,
        # so full-body boxes suppress redundant head sub-boxes inside them.
        kept = sorted(
            np.array(indices).flatten().tolist(),
            key=lambda i: (not is_crowd_flags[i], all_scores[i]),
            reverse=True,
        )

        final_boxes: list[np.ndarray] = []
        detections: list[dict[str, Any]] = []
        for idx in kept:
            cand = boxes_arr[idx]
            # Suppress sub-part duplicates (e.g. head-only/torso-only inside full person box).
            if any(self._ios(cand, prev) >= 0.55 for prev in final_boxes):
                continue
            final_boxes.append(cand)
            bx1, by1, bx2, by2 = int(cand[0]), int(cand[1]), int(cand[2]), int(cand[3])
            ax, ay = self._estimate_head_anchor(
                frame, bx1, by1, bx2, by2, is_head_box=is_crowd_flags[idx]
            )
            detections.append(
                {
                    "x1": bx1,
                    "y1": by1,
                    "x2": bx2,
                    "y2": by2,
                    "anchor_x": ax,
                    "anchor_y": ay,
                    "confidence": round(all_scores[idx], 3),
                }
            )
        return detections

    def _detect_with_orientation_fallback(
        self,
        frame: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
        detection_mode: str,
    ) -> list[dict[str, Any]]:
        """Run detection and check 90/270 deg rotations if image appears sideways."""
        dets = self._detect_people(frame, conf_threshold, iou_threshold, detection_mode)
        if detection_mode == "fast":
            return dets

        wide_count = sum(
            1 for d in dets if (d["x2"] - d["x1"]) > (d["y2"] - d["y1"]) * 1.08
        )
        looks_sideways = len(dets) <= 2 or (len(dets) > 0 and wide_count >= len(dets) * 0.45)
        if not looks_sideways:
            return dets

        h, w = frame.shape[:2]
        best_dets = dets
        upright_0 = len(dets) - wide_count
        best_score = (
            (sum(d["confidence"] for d in dets) / max(1, len(dets)))
            + 0.40 * upright_0
            - 0.30 * wide_count
        )

        rot_specs = [
            (cv2.ROTATE_90_CLOCKWISE, "cw"),
            (cv2.ROTATE_90_COUNTERCLOCKWISE, "ccw"),
        ]
        for rot_code, direction in rot_specs:
            rot_frame = cv2.rotate(frame, rot_code)
            rot_dets = self._detect_people(
                rot_frame, conf_threshold, iou_threshold, "tiled_2x2"
            )
            if not rot_dets:
                continue
            upright_cnt = sum(
                1 for d in rot_dets if (d["y2"] - d["y1"]) >= (d["x2"] - d["x1"]) * 0.92
            )
            rot_wide = len(rot_dets) - upright_cnt
            rot_score = (
                (sum(d["confidence"] for d in rot_dets) / max(1, len(rot_dets)))
                + 0.40 * upright_cnt
                - 0.30 * rot_wide
            )
            if rot_score > best_score + 0.15 and upright_cnt >= 1:
                mapped_dets: list[dict[str, Any]] = []
                for d in rot_dets:
                    rx1, ry1, rx2, ry2 = d["x1"], d["y1"], d["x2"], d["y2"]
                    if direction == "cw":
                        ox1, ox2 = ry1, ry2
                        oy1, oy2 = h - 1 - rx2, h - 1 - rx1
                        ax = max(0, min(w - 1, d["anchor_y"]))
                        ay = max(0, min(h - 1, h - 1 - d["anchor_x"]))
                    else:
                        ox1, ox2 = w - 1 - ry2, w - 1 - ry1
                        oy1, oy2 = rx1, rx2
                        ax = max(0, min(w - 1, w - 1 - d["anchor_y"]))
                        ay = max(0, min(h - 1, d["anchor_x"]))
                    ox1, ox2 = max(0, min(w - 1, ox1)), max(0, min(w - 1, ox2))
                    oy1, oy2 = max(0, min(h - 1, oy1)), max(0, min(h - 1, oy2))
                    mapped_dets.append(
                        {
                            "x1": ox1,
                            "y1": oy1,
                            "x2": ox2,
                            "y2": oy2,
                            "anchor_x": ax,
                            "anchor_y": ay,
                            "confidence": d["confidence"],
                        }
                    )
                best_dets = mapped_dets
                best_score = rot_score

        return best_dets

    @staticmethod
    def _build_density_map(
        frame_shape: tuple[int, int, int], detections: list[dict[str, Any]]
    ) -> np.ndarray:
        """Generate a compact, scale-proportional 2D Gaussian crowd density heatmap."""
        h, w = frame_shape[:2]
        if not detections:
            return np.zeros((h, w), dtype=np.float32)

        sh, sw = max(80, h // 2), max(80, w // 2)
        sx_ratio = sw / float(w)
        sy_ratio = sh / float(h)

        density_small = np.zeros((sh, sw), dtype=np.float32)
        max_sigma_allowed = max(14.0, min(sh, sw) * 0.075)
        is_many = len(detections) > 25
        min_sigma_allowed = 4.5 if is_many else 9.0
        sigma_mult = 0.48 if is_many else 0.24

        for det in detections:
            ax = min(sw - 1, max(0, int(det["anchor_x"] * sx_ratio)))
            ay = min(sh - 1, max(0, int(det["anchor_y"] * sy_ratio)))
            bw = (det["x2"] - det["x1"]) * sx_ratio
            bh = (det["y2"] - det["y1"]) * sy_ratio
            sigma = float(np.clip(min(bw, bh) * sigma_mult, min_sigma_allowed, max_sigma_allowed))
            radius = int(np.ceil(sigma * 2.5))

            x0 = max(0, ax - radius)
            x1 = min(sw, ax + radius + 1)
            y0 = max(0, ay - radius)
            y1 = min(sh, ay + radius + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            xs = np.arange(x0, x1, dtype=np.float32) - float(ax)
            ys = np.arange(y0, y1, dtype=np.float32)[:, None] - float(ay)
            patch = np.exp(-((xs * xs + ys * ys) / (2.0 * sigma * sigma)))
            density_small[y0:y1, x0:x1] += patch

        max_val = float(density_small.max())
        if max_val > 1e-6:
            # Keep single isolated person cool cyan/green; 3+ overlapping people reach red.
            norm_scale = max(2.1, max_val)
            density_small = np.clip(density_small / norm_scale, 0.0, 1.0)

        return cv2.resize(density_small, (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _evaluate_zones_and_status(
        frame_shape: tuple[int, int, int],
        detections: list[dict[str, Any]],
        cfg: MonitorConfig,
    ) -> tuple[list[list[int]], list[str], int, str, str]:
        """Compute spatial zone counts and determine overcrowd status."""
        h, w = frame_shape[:2]
        rows = max(1, cfg.grid_rows)
        cols = max(1, cfg.grid_cols)
        zone_counts = [[0 for _ in range(cols)] for _ in range(rows)]

        for det in detections:
            r = min(rows - 1, max(0, int((det["anchor_y"] / max(1, h)) * rows)))
            c = min(cols - 1, max(0, int((det["anchor_x"] / max(1, w)) * cols)))
            zone_counts[r][c] += 1

        overcrowded_zones: list[str] = []
        peak_zone_count = 0
        for r in range(rows):
            for c in range(cols):
                cnt = zone_counts[r][c]
                if cnt > peak_zone_count:
                    peak_zone_count = cnt
                if cnt >= cfg.zone_overcrowd_count:
                    overcrowded_zones.append(f"Z{r + 1}-{c + 1} ({cnt})")

        total = len(detections)
        if total >= cfg.overcrowd_count:
            status = "OVERCROWDED"
            reason = f"Total crowd ({total}) reached overcrowd limit ({cfg.overcrowd_count})"
        elif overcrowded_zones:
            status = "OVERCROWDED"
            reason = f"Localized crowding in {', '.join(overcrowded_zones)}"
        elif total >= cfg.warn_count:
            status = "WARNING"
            reason = f"Elevated crowd ({total}) >= warning threshold ({cfg.warn_count})"
        else:
            status = "NORMAL"
            reason = "Crowd density within safe limits"

        return zone_counts, overcrowded_zones, peak_zone_count, status, reason

    def analyze_frame(
        self,
        frame: np.ndarray,
        cfg: MonitorConfig | None = None,
        mode_override: str | None = None,
    ) -> tuple[np.ndarray, AnalysisResult]:
        """Analyze a BGR frame and return (annotated_frame, AnalysisResult)."""
        cfg = cfg or MonitorConfig()
        t0 = time.perf_counter()

        mode = mode_override or (cfg.detection_mode if cfg.high_accuracy else "fast")
        detections = self._detect_with_orientation_fallback(
            frame, cfg.conf_threshold, cfg.iou_threshold, detection_mode=mode
        )
        density_map = self._build_density_map(frame.shape, detections) if cfg.show_heatmap else None
        zone_counts, overcrowded_zones, peak_zone_count, status, reason = (
            self._evaluate_zones_and_status(frame.shape, detections, cfg)
        )

        annotated = frame.copy()

        # Overlay Gaussian density heatmap with smooth feathered edges (no hard circle ring).
        if cfg.show_heatmap and density_map is not None and detections:
            heat_u8 = np.uint8(np.clip(density_map * 255.0, 0, 255))
            colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET).astype(np.float32)
            soft_alpha = (
                np.clip((density_map - 0.04) / 0.42, 0.0, 1.0) * cfg.heatmap_alpha
            )[..., None]
            base_f = annotated.astype(np.float32)
            annotated = np.uint8(
                np.clip(base_f * (1.0 - soft_alpha) + colored * soft_alpha, 0, 255)
            )

        h, w = annotated.shape[:2]
        ui_scale = float(np.clip(min(w, h) / 680.0, 0.85, 2.2))

        # Overlay spatial grid zones.
        if cfg.show_grid:
            rows = max(1, cfg.grid_rows)
            cols = max(1, cfg.grid_cols)
            grid_font = 0.52 * ui_scale
            for r in range(rows):
                for c in range(cols):
                    zx1 = int(c * w / cols)
                    zy1 = int(r * h / rows)
                    zx2 = int((c + 1) * w / cols)
                    zy2 = int((r + 1) * h / rows)
                    cnt = zone_counts[r][c]
                    is_hot = cnt >= cfg.zone_overcrowd_count
                    grid_color = (48, 59, 255) if is_hot else (180, 190, 200)
                    thickness = max(1, int(round((2 if is_hot else 1) * ui_scale)))
                    cv2.rectangle(annotated, (zx1, zy1), (zx2, zy2), grid_color, thickness)
                    cv2.putText(
                        annotated,
                        f"Z{r + 1}-{c + 1}: {cnt}",
                        (zx1 + int(10 * ui_scale), zy1 + int(24 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        grid_font,
                        grid_color,
                        max(1, int(round((2 if is_hot else 1.2) * ui_scale))),
                        cv2.LINE_AA,
                    )

        # Draw person bounding boxes (keep lines crisp and thin in dense crowds).
        if cfg.show_boxes:
            box_color = (48, 59, 255) if status == "OVERCROWDED" else (34, 197, 94)
            if len(detections) > 35:
                box_thickness = 1
                dot_radius = 2
            else:
                box_thickness = max(1, int(round(2 * ui_scale)))
                dot_radius = max(2, int(round(3 * ui_scale)))
            for det in detections:
                cv2.rectangle(
                    annotated,
                    (det["x1"], det["y1"]),
                    (det["x2"], det["y2"]),
                    box_color,
                    box_thickness,
                )
                cv2.circle(
                    annotated, (det["anchor_x"], det["anchor_y"]), dot_radius, (0, 255, 255), -1
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Normalized density per megapixel (people per 1,000,000 pixels, scaled for readability).
        area_mp = max(0.01, (h * w) / 1_000_000.0)
        density_score = round(len(detections) / area_mp, 2)

        # Status badge in top-left corner.
        badge_colors = {
            "NORMAL": (34, 150, 68),
            "WARNING": (0, 152, 245),
            "OVERCROWDED": (40, 40, 225),
        }
        badge_color = badge_colors.get(status, (80, 80, 80))
        bw_hud = int(370 * ui_scale)
        bh_hud = int(46 * ui_scale)
        pad = int(12 * ui_scale)
        cv2.rectangle(annotated, (pad, pad), (pad + bw_hud, pad + bh_hud), (18, 22, 30), -1)
        cv2.rectangle(annotated, (pad, pad), (pad + bw_hud, pad + bh_hud), badge_color, max(2, int(2 * ui_scale)))
        cv2.putText(
            annotated,
            f"COUNT: {len(detections)} | {status} | {elapsed_ms:.0f}ms",
            (pad + int(12 * ui_scale), pad + int(30 * ui_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58 * ui_scale,
            (245, 248, 255),
            max(1, int(round(1.8 * ui_scale))),
            cv2.LINE_AA,
        )

        result = AnalysisResult(
            count=len(detections),
            status=status,
            alert_reason=reason,
            density_score=density_score,
            peak_zone_count=peak_zone_count,
            overcrowded_zones=overcrowded_zones,
            zone_counts=zone_counts,
            inference_ms=round(elapsed_ms, 1),
            boxes=detections,
            timestamp=time.time(),
        )
        return annotated, result
