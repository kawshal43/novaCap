"""Interactive Click/Text Person Tracker for Nova Cap v3.11:
1. Optional Meta SAM 3.1 Multiplex FP16 Video Tracker (Windows-native Triton/CC patches,
   FP16 vision backbone, CPU Mask/State Offload via `_CpuMasks`/`_CpuMaskCache`, 1x OOM retry)
2. Built-In Zero-Download Interactive Click-to-Track + Occlusion-Resistant Appearance ReID
   (uses installed YOLO11m-pose + 3-zone HSV/Lab torso appearance signatures + bidirectional
    propagation + velocity prediction + gap interpolation — works 100% offline TODAY!)

Produces a compact `tracking.npz` consumed directly by `save_mhr_data.py --tracking-npz`
and visualized live on Nova Cap Studio's 2D video canvas!
"""
from __future__ import annotations

from collections import UserDict
from contextlib import contextmanager
import functools
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
from types import ModuleType
from typing import Any, Callable

import cv2
import numpy as np

from .gpu_memory import apply_vram_budget, run_with_oom_fallback
from .model_registry import CHECKPOINTS_DIR, SPECS_BY_KEY, inspect_model

_YOLO_LOCK = threading.Lock()
_YOLO_MODEL = None


# ---------------------------------------------------------------------------
# 1. SAM 3.1 FP16 Windows Patches & CPU Mask / State Offload
# ---------------------------------------------------------------------------
class CpuMasks(UserDict):
    """Keep SAM 3.1 frame masks in host RAM and stream single masks to GPU on demand."""

    def __init__(self, masks: dict, device):
        self.device = device
        super().__init__()
        for k, v in (masks or {}).items():
            self[k] = v

    def __setitem__(self, key, mask):
        val = mask.detach().cpu() if hasattr(mask, "cpu") else mask
        super().__setitem__(key, val)

    def __getitem__(self, key):
        val = super().__getitem__(key)
        return val.to(self.device) if hasattr(val, "to") else val

    def copy(self):
        return dict(self.items())


class CpuMaskCache(dict):
    """Frame-indexed dict wrapping every cached mask dict in `CpuMasks` to save GBs of VRAM."""

    def __init__(self, device):
        super().__init__()
        self.device = device

    def __setitem__(self, frame, masks):
        super().__setitem__(frame, CpuMasks(masks, self.device))


def sam31_ready(checkpoints_dir: Path | None = None) -> tuple[bool, str]:
    """Check whether SAM 3.1 FP16 safetensors & `sam3` Python package are available."""
    info = inspect_model(SPECS_BY_KEY["sam31_people"], checkpoints_dir)
    if not info["installed"]:
        return False, f"SAM 3.1 FP16 weights not installed ({info['path']}). Download in Models tab."
    if importlib.util.find_spec("sam3") is None:
        return False, "SAM 3.1 weights found, but upstream `sam3` Python package is not installed in venv."
    return True, "SAM 3.1 Multiplex FP16 ready (CPU mask offload enabled)"


def patch_sam31_windows_ops():
    """Patch Linux-only Triton EDT / CUDA CC / FA3 calls in `sam3` with exact Windows/OpenCV equivalents."""
    import torch

    edt = ModuleType("sam3.model.edt")
    edt.edt_triton = lambda data: torch.from_numpy(
        np.stack([
            cv2.distanceTransform(im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            for im in data.detach().cpu().numpy().astype(np.uint8)
        ])
    ).to(data.device)
    sys.modules[edt.__name__] = edt

    from sam3 import model_builder
    from sam3.model import decoder
    from sam3.perflib import connected_components, nms
    from torch.nn.attention import SDPBackend

    def _components_cv(data):
        labels, sizes = [], []
        for image in data.detach().cpu().numpy().reshape(-1, *data.shape[-2:]):
            _, label, stats, _ = cv2.connectedComponentsWithStats(image.astype(np.uint8), connectivity=8)
            counts = stats[:, cv2.CC_STAT_AREA].copy()
            counts[0] = 0
            labels.append(label)
            sizes.append(counts[label])
        return tuple(
            torch.from_numpy(np.stack(vals)).reshape(data.shape).to(data.device)
            for vals in (labels, sizes)
        )

    orig_sdpa = decoder.sdpa_kernel
    decoder.sdpa_kernel = lambda _backends: orig_sdpa(
        [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    )
    nms.generic_nms = nms.generic_nms_cpu
    connected_components.connected_components_cpu = _components_cv
    connected_components.HAS_CC_TORCH = True
    connected_components.get_connected_components = _components_cv
    return model_builder


@contextmanager
def offload_sam31_tracking(predictor):
    """Context manager enabling CPU mask cache + CPU tracker state offload for 8 GB GPUs."""
    model = predictor.model
    tracker = getattr(model, "tracker", None)
    tracker_model = getattr(tracker, "model", None) if tracker is not None else None
    init_video = model.init_state
    reset_video = model.reset_state
    init_tracker = getattr(tracker_model, "init_state", None)
    device = next(model.parameters()).device

    @functools.wraps(init_video)
    def _init_cpu(*args, **kwargs):
        st = init_video(*args, **kwargs)
        if isinstance(st, dict):
            st["cached_frame_outputs"] = CpuMaskCache(device)
        return st

    @functools.wraps(reset_video)
    def _reset_cpu(st, *args, **kwargs):
        res = reset_video(st, *args, **kwargs)
        if isinstance(st, dict):
            st["cached_frame_outputs"] = CpuMaskCache(device)
        return res

    model.init_state = _init_cpu
    model.reset_state = _reset_cpu
    if tracker_model is not None and init_tracker is not None:
        @functools.wraps(init_tracker)
        def _init_tracker_cpu(*args, **kwargs):
            kwargs["offload_state_to_cpu"] = True
            return init_tracker(*args, **kwargs)

        tracker_model.init_state = _init_tracker_cpu
    try:
        yield predictor
    finally:
        model.init_state = init_video
        model.reset_state = reset_video
        if tracker_model is not None and init_tracker is not None:
            tracker_model.init_state = init_tracker


# ---------------------------------------------------------------------------
# 2. Geometry, Appearance ReID & Built-In YOLO11 Click-to-Track Engine
# ---------------------------------------------------------------------------
def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, float(a[2] - a[0]) * float(a[3] - a[1]))
    area_b = max(1e-6, float(b[2] - b[0]) * float(b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _bbox_center(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5], dtype=np.float64)


def _bbox_area(b: np.ndarray) -> float:
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


def extract_appearance_signature(bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Compute a normalized 3-zone (upper/mid/lower torso) HSV+Lab appearance descriptor."""
    h, w = bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(float(box[0])))))
    y1 = max(0, min(h - 1, int(round(float(box[1])))))
    x2 = max(x1 + 2, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 2, min(h, int(round(float(box[3])))))

    # Inset slightly horizontally to avoid background bleed near bbox edges
    bw = x2 - x1
    bh = y2 - y1
    ix1 = min(x2 - 1, x1 + int(bw * 0.15))
    ix2 = max(ix1 + 1, x2 - int(bw * 0.15))
    crop = bgr[y1:y2, ix1:ix2]
    if crop.size == 0:
        return np.zeros(72, dtype=np.float32)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch = hsv.shape[0]
    zones = [
        hsv[int(ch * 0.05) : max(1, int(ch * 0.38))],   # head/shoulders
        hsv[int(ch * 0.32) : max(2, int(ch * 0.68))],   # torso/shirt
        hsv[int(ch * 0.62) : max(3, int(ch * 0.95))],   # legs/pants
    ]
    feats = []
    for z in zones:
        if z.size == 0:
            feats.append(np.zeros(24, dtype=np.float32))
            continue
        # 16 hue bins + 8 saturation bins (illumination-robust identity signature)
        h_hist = cv2.calcHist([z], [0], None, [16], [0, 180]).ravel().astype(np.float32)
        s_hist = cv2.calcHist([z], [1], None, [8], [0, 256]).ravel().astype(np.float32)
        h_hist /= max(float(h_hist.sum()), 1e-6)
        s_hist /= max(float(s_hist.sum()), 1e-6)
        feats.append(np.concatenate([h_hist * 0.7, s_hist * 0.3]))
    vec = np.concatenate(feats).astype(np.float32)
    vec /= max(float(vec.sum()), 1e-6)
    return vec


def appearance_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Bhattacharyya coefficient in [0, 1] between two normalized appearance histograms."""
    if sig_a is None or sig_b is None or sig_a.shape != sig_b.shape:
        return 0.5
    prod = np.maximum(0.0, sig_a.astype(np.float64) * sig_b.astype(np.float64))
    return float(np.clip(np.sum(np.sqrt(prod)), 0.0, 1.0))


def _get_yolo_detector():
    """Lazily load Nova Cap's bundled YOLO11m-pose detector offline (cached singleton)."""
    global _YOLO_MODEL
    with _YOLO_LOCK:
        if _YOLO_MODEL is not None:
            return _YOLO_MODEL
        os.environ.setdefault("YOLO_OFFLINE", "true")
        yolo_pt = CHECKPOINTS_DIR / "yolo" / "yolo11m-pose.pt"
        if not yolo_pt.is_file():
            raise FileNotFoundError(f"YOLO11 weights not found: {yolo_pt}")
        from ultralytics import YOLO
        _YOLO_MODEL = YOLO(str(yolo_pt))
        return _YOLO_MODEL


def detect_people_yolo_frame(
    bgr: np.ndarray,
    conf: float = 0.25,
    yolo_detector: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect all person bounding boxes `(N, 4)` [x1,y1,x2,y2] & confidence scores `(N,)` in a frame."""
    if yolo_detector is not None:
        return yolo_detector(bgr)
    model = _get_yolo_detector()
    # Always run Studio click-preview YOLO on CPU so Nova Cap Studio itself uses 0 MB GPU VRAM!
    res = model.predict(bgr, conf=conf, classes=[0], device="cpu", verbose=False)
    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    xyxy = res[0].boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    scores = res[0].boxes.conf.detach().cpu().numpy().astype(np.float32)
    return xyxy, scores


def select_box_from_clicks(
    boxes: np.ndarray,
    clicks: list[dict[str, Any]],
    width: int,
    height: int,
) -> int:
    """Choose the target person index matching positive/negative normalized clicks `[0..1]`."""
    if boxes is None or len(boxes) == 0:
        return -1
    pos_pts = []
    neg_pts = []
    for c in (clicks or []):
        x = float(c.get("x", 0.5)) * width
        y = float(c.get("y", 0.5)) * height
        lbl = int(c.get("label", 1))
        if lbl >= 0:
            pos_pts.append((x, y))
        else:
            neg_pts.append((x, y))

    if not pos_pts:
        # No positive clicks -> largest non-excluded person
        best_i = -1
        best_a = -1.0
        for i, b in enumerate(boxes):
            if any(b[0] <= nx <= b[2] and b[1] <= ny <= b[3] for nx, ny in neg_pts):
                continue
            a = _bbox_area(b)
            if a > best_a:
                best_a = a
                best_i = i
        return best_i if best_i >= 0 else int(np.argmax([_bbox_area(b) for b in boxes]))

    # Score every box: +100 per enclosed positive click, -200 per enclosed negative click,
    # tie-break by smaller area (tightest enclosing box) and closest center distance!
    best_i = -1
    best_score = -1e18
    diag = max(1.0, math.hypot(width, height))
    for i, b in enumerate(boxes):
        cx, cy = _bbox_center(b)
        enclosed_pos = sum(1 for px, py in pos_pts if b[0] <= px <= b[2] and b[1] <= py <= b[3])
        enclosed_neg = sum(1 for nx, ny in neg_pts if b[0] <= nx <= b[2] and b[1] <= ny <= b[3])
        mean_dist = float(np.mean([math.hypot(cx - px, cy - py) for px, py in pos_pts])) / diag
        area_frac = _bbox_area(b) / float(max(1, width * height))
        score = enclosed_pos * 100.0 - enclosed_neg * 200.0 - mean_dist * 25.0 - area_frac * 3.0
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def preview_click_target(
    video_path: str | Path,
    frame_idx: int,
    clicks: list[dict[str, Any]] | None = None,
    text_prompt: str = "person",
    yolo_detector: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run instant single-frame person lock preview for Nova Cap Studio's Click-to-Track UI."""
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video not found: {vpath}")
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        target_f = max(0, min(int(frame_idx), max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {target_f}")
        h, w = bgr.shape[:2]
    finally:
        cap.release()

    boxes, scores = detect_people_yolo_frame(bgr, conf=0.22, yolo_detector=yolo_detector)
    sel_idx = select_box_from_clicks(boxes, clicks or [], w, h)
    sel_box = boxes[sel_idx].tolist() if 0 <= sel_idx < len(boxes) else None
    return {
        "ok": True,
        "frame": target_f,
        "width": w,
        "height": h,
        "text_prompt": text_prompt or "person",
        "selected_index": sel_idx,
        "selected_box": [round(float(x), 1) for x in sel_box] if sel_box is not None else None,
        "all_boxes": [[round(float(x), 1) for x in b] for b in boxes],
        "all_scores": [round(float(s), 3) for s in scores],
    }


def _save_tracking_npz(path: str | Path, payload: dict[str, Any]) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial.npz")
    try:
        np.savez_compressed(str(tmp), **payload)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def track_person_yolo_reid(
    video_path: str | Path,
    clicks: list[dict[str, Any]] | None = None,
    output_npz: str | Path | None = None,
    text_prompt: str = "person",
    start_frame: int = 0,
    max_frames: int = 0,
    max_gap_fill: int = 12,
    yolo_detector: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Bidirectional Click-to-Track + Occlusion-Resistant 3-Zone Appearance ReID tracker."""
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")
    try:
        total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        s0 = max(0, int(start_frame))
        n_frames = max(1, (total_v - s0) if max_frames <= 0 else min(int(max_frames), max(1, total_v - s0)))

        # Read clip frames & run YOLO detections once per frame (fast sequential decode!)
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        per_frame_boxes: list[np.ndarray] = []
        per_frame_scores: list[np.ndarray] = []
        per_frame_sigs: list[list[np.ndarray]] = []

        for f_rel in range(n_frames):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                per_frame_boxes.append(np.zeros((0, 4), dtype=np.float32))
                per_frame_scores.append(np.zeros((0,), dtype=np.float32))
                per_frame_sigs.append([])
                continue
            bxs, scs = detect_people_yolo_frame(bgr, conf=0.22, yolo_detector=yolo_detector)
            sigs = [extract_appearance_signature(bgr, b) for b in bxs]
            per_frame_boxes.append(bxs)
            per_frame_scores.append(scs)
            per_frame_sigs.append(sigs)
            if progress_cb is not None and (f_rel % 10 == 0 or f_rel == n_frames - 1):
                progress_cb(f_rel + 1, n_frames, f"Scanning actors {f_rel + 1}/{n_frames}")
    finally:
        cap.release()

    # Determine anchor frame from positive clicks (relative to s0), else first frame with detections
    clean_clicks = list(clicks or [])
    pos_clicks = [c for c in clean_clicks if int(c.get("label", 1)) >= 0]
    if pos_clicks:
        anchor_abs = int(pos_clicks[0].get("frame", s0))
        anchor_rel = max(0, min(n_frames - 1, anchor_abs - s0))
    else:
        anchor_rel = next((i for i, b in enumerate(per_frame_boxes) if len(b) > 0), 0)

    # Group clicks by relative frame so multi-frame corrective clicks work cleanly too!
    clicks_by_frame: dict[int, list[dict[str, Any]]] = {}
    for c in clean_clicks:
        rf = max(0, min(n_frames - 1, int(c.get("frame", s0)) - s0))
        clicks_by_frame.setdefault(rf, []).append(c)

    boxes_out = np.zeros((n_frames, 4), dtype=np.float32)
    valid_out = np.zeros(n_frames, dtype=bool)
    scores_out = np.zeros(n_frames, dtype=np.float32)

    anchor_boxes = per_frame_boxes[anchor_rel]
    if len(anchor_boxes) == 0:
        # Search nearest frame with a person
        for delta in range(1, n_frames):
            for cand_f in (anchor_rel + delta, anchor_rel - delta):
                if 0 <= cand_f < n_frames and len(per_frame_boxes[cand_f]) > 0:
                    anchor_rel = cand_f
                    anchor_boxes = per_frame_boxes[cand_f]
                    break
            if len(anchor_boxes) > 0:
                break

    if len(anchor_boxes) > 0:
        anchor_idx = select_box_from_clicks(anchor_boxes, clicks_by_frame.get(anchor_rel, clean_clicks), w, h)
        if anchor_idx < 0:
            anchor_idx = 0
        boxes_out[anchor_rel] = anchor_boxes[anchor_idx]
        valid_out[anchor_rel] = True
        scores_out[anchor_rel] = float(per_frame_scores[anchor_rel][anchor_idx])
        anchor_sig = per_frame_sigs[anchor_rel][anchor_idx].copy()
        anchor_h = max(10.0, float(boxes_out[anchor_rel][3] - boxes_out[anchor_rel][1]))

        diag = max(1.0, math.hypot(w, h))

        def _propagate(frame_seq: list[int]):
            last_box = boxes_out[anchor_rel].copy()
            prev_box = boxes_out[anchor_rel].copy()
            ref_sig = anchor_sig.copy()
            ref_h = anchor_h
            missed_streak = 0

            for rf in frame_seq:
                cands = per_frame_boxes[rf]
                sigs = per_frame_sigs[rf]
                scs = per_frame_scores[rf]
                if len(cands) == 0:
                    missed_streak += 1
                    continue

                # Explicit user click override on this frame?
                if rf in clicks_by_frame and any(int(c.get("label", 1)) >= 0 for c in clicks_by_frame[rf]):
                    pick = select_box_from_clicks(cands, clicks_by_frame[rf], w, h)
                    if pick >= 0:
                        prev_box = last_box.copy()
                        last_box = cands[pick].copy()
                        boxes_out[rf] = last_box
                        valid_out[rf] = True
                        scores_out[rf] = float(scs[pick])
                        ref_sig = 0.5 * ref_sig + 0.5 * sigs[pick]
                        ref_sig /= max(float(ref_sig.sum()), 1e-6)
                        missed_streak = 0
                        continue

                # Constant-velocity predicted box center
                vel = _bbox_center(last_box) - _bbox_center(prev_box) if missed_streak == 0 else np.zeros(2)
                pred_center = _bbox_center(last_box) + np.clip(vel, -diag * 0.08, diag * 0.08)

                neg_pts = [
                    (float(c.get("x", 0.5)) * w, float(c.get("y", 0.5)) * h)
                    for c in clicks_by_frame.get(rf, [])
                    if int(c.get("label", 1)) < 0
                ]

                best_j = -1
                best_tot = -1e9
                best_app = 0.0
                for j, cb in enumerate(cands):
                    if any(cb[0] <= nx <= cb[2] and cb[1] <= ny <= cb[3] for nx, ny in neg_pts):
                        continue
                    iou = _bbox_iou(cb, last_box)
                    c_dist = float(np.linalg.norm(_bbox_center(cb) - pred_center)) / diag
                    # Appearance ReID gets higher weight after occlusion gaps!
                    app = appearance_similarity(ref_sig, sigs[j])
                    ch = max(10.0, float(cb[3] - cb[1]))
                    size_sim = min(ch, ref_h) / max(ch, ref_h)

                    # Hard appearance imposter rejection: if another person walks directly in
                    # front of our target (high IoU, totally different outfit!), reject them so
                    # the tracker treats the crossing as an occlusion and bridges smoothly!
                    if app < 0.35:
                        continue

                    if missed_streak == 0:
                        tot = 0.36 * iou + 0.46 * app + 0.13 * max(0.0, 1.0 - c_dist * 2.5) + 0.05 * size_sim
                    else:
                        # Re-acquisition after occlusion: rely strongly on ReID appearance + size!
                        tot = 0.65 * app + 0.20 * size_sim + 0.10 * max(0.0, 1.0 - c_dist * 1.5) + 0.05 * iou

                    if tot > best_tot:
                        best_tot = tot
                        best_j = j
                        best_app = app

                # Minimum acceptance gate so we don't jump onto a completely different person during full occlusion
                min_gate = 0.35 if missed_streak == 0 else 0.50
                if best_j >= 0 and best_tot >= min_gate and best_app >= 0.35:
                    prev_box = last_box.copy()
                    last_box = cands[best_j].copy()
                    boxes_out[rf] = last_box
                    valid_out[rf] = True
                    scores_out[rf] = float(scs[best_j])
                    # Gentle appearance EMA update only on confident unoccluded frames
                    if best_tot > 0.65 and best_app > 0.60:
                        ref_sig = 0.88 * ref_sig + 0.12 * sigs[best_j]
                        ref_sig /= max(float(ref_sig.sum()), 1e-6)
                        ref_h = 0.90 * ref_h + 0.10 * max(10.0, float(last_box[3] - last_box[1]))
                    missed_streak = 0
                else:
                    missed_streak += 1

        _propagate(list(range(anchor_rel + 1, n_frames)))
        _propagate(list(range(anchor_rel - 1, -1, -1)))

    # Smoothly interpolate short occlusion gaps (<= max_gap_fill frames)
    valid_idx = np.flatnonzero(valid_out)
    interpolated_count = 0
    if len(valid_idx) >= 2:
        for k in range(len(valid_idx) - 1):
            a, b = int(valid_idx[k]), int(valid_idx[k + 1])
            gap = b - a - 1
            if 0 < gap <= max_gap_fill:
                for g in range(a + 1, b):
                    t = (g - a) / float(b - a)
                    boxes_out[g] = (1.0 - t) * boxes_out[a] + t * boxes_out[b]
                    valid_out[g] = True
                    scores_out[g] = 0.5 * (scores_out[a] + scores_out[b])
                    interpolated_count += 1

    payload = {
        "boxes": boxes_out.astype(np.float32),
        "valid": valid_out.astype(bool),
        "scores": scores_out.astype(np.float32),
        "start_frame": np.int32(s0),
        "fps": np.float32(fps),
        "frame_size": np.array([w, h], dtype=np.int32),
        "anchor_frame": np.int32(s0 + anchor_rel),
        "engine": np.array("click_reid"),
        "text_prompt": np.array(text_prompt or "person"),
        "clicks_json": np.array(json.dumps(clean_clicks)),
        "interpolated_frames": np.int32(interpolated_count),
    }
    if output_npz is not None:
        _save_tracking_npz(output_npz, payload)
    return payload


def track_person_sam31(
    video_path: str | Path,
    clicks: list[dict[str, Any]] | None = None,
    output_npz: str | Path | None = None,
    text_prompt: str = "person",
    start_frame: int = 0,
    max_frames: int = 0,
    strict: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run Meta SAM 3.1 Multiplex FP16 with CPU Mask/State Offload + 1x OOM retry.

    Falls back gracefully to `track_person_yolo_reid` when SAM 3.1 weights/package aren't installed
    unless `strict=True`.
    """
    ok_ready, reason = sam31_ready()
    if not ok_ready:
        if strict:
            raise RuntimeError(reason)
        if progress_cb is not None:
            progress_cb(0, 1, f"SAM 3.1 unavailable ({reason}); using Click-to-Track YOLO11+ReID.")
        res = track_person_yolo_reid(
            video_path,
            clicks=clicks,
            output_npz=output_npz,
            text_prompt=text_prompt,
            start_frame=start_frame,
            max_frames=max_frames,
            progress_cb=progress_cb,
        )
        res["fallback_reason"] = np.array(reason)
        return res

    import torch
    from safetensors.torch import load_file
    from unittest.mock import patch

    weights = SPECS_BY_KEY["sam31_people"].resolve_path()
    apply_vram_budget()

    def _run_sam31(offload_cpu: bool):
        model_builder = patch_sam31_windows_ops()
        with patch.object(model_builder, "download_ckpt_from_hf", return_value=None):
            pred = model_builder.build_sam3_multiplex_video_predictor(
                use_fa3=False, compile=False, warm_up=False, async_loading_frames=False
            )
        ckpt = load_file(str(weights), device="cpu")
        pred.model.load_state_dict(ckpt, strict=False)
        for layer in pred.model.detector.backbone.vision_backbone.modules():
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                layer.half()
        pred.model.batched_grounding_batch_size = 4
        pred.model.postprocess_batch_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pred.model.to(device)

        ctx = offload_sam31_tracking(pred) if offload_cpu else contextmanager(lambda: (yield pred))()
        with ctx, torch.inference_mode():
            session = pred.handle_request({"type": "start_session", "resource_path": str(video_path)})
            sid = session["session_id"]
            try:
                if clicks:
                    f0 = int(clicks[0].get("frame", start_frame))
                    pts = [[float(c["x"]), float(c["y"])] for c in clicks]
                    lbls = [1 if int(c.get("label", 1)) >= 0 else 0 for c in clicks]
                    pred.handle_request({
                        "type": "add_prompt",
                        "session_id": sid,
                        "frame_index": f0,
                        "points": pts,
                        "point_labels": lbls,
                        "obj_id": 1,
                    })
                else:
                    pred.handle_request({
                        "type": "add_prompt",
                        "session_id": sid,
                        "frame_index": int(start_frame),
                        "text": text_prompt or "person",
                    })
                out_boxes = {}
                for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid}):
                    fi = int(resp.get("frame_index", 0))
                    outputs = resp.get("outputs") or {}
                    masks = outputs.get("out_binary_masks")
                    if masks is not None and len(masks) > 0:
                        ys, xs = np.nonzero(masks[0])
                        if len(xs) > 0:
                            out_boxes[fi] = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
            finally:
                pred.handle_request({"type": "close_session", "session_id": sid})
                del pred
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return out_boxes

    # Always run with CPU mask/state offload on 8 GB GPUs (with automatic OOM retry)
    raw_boxes = run_with_oom_fallback(fast_fn=lambda: _run_sam31(True), low_mem_fn=lambda: _run_sam31(True))
    cap = cv2.VideoCapture(str(video_path))
    total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    cap.release()
    s0 = max(0, int(start_frame))
    n_frames = max(1, (total_v - s0) if max_frames <= 0 else min(int(max_frames), max(1, total_v - s0)))

    boxes_out = np.zeros((n_frames, 4), dtype=np.float32)
    valid_out = np.zeros(n_frames, dtype=bool)
    scores_out = np.zeros(n_frames, dtype=np.float32)
    for fi, bx in raw_boxes.items():
        rf = fi - s0
        if 0 <= rf < n_frames:
            boxes_out[rf] = bx
            valid_out[rf] = True
            scores_out[rf] = 1.0

    payload = {
        "boxes": boxes_out,
        "valid": valid_out,
        "scores": scores_out,
        "start_frame": np.int32(s0),
        "fps": np.float32(fps),
        "frame_size": np.array([w, h], dtype=np.int32),
        "anchor_frame": np.int32(s0),
        "engine": np.array("sam31_fp16"),
        "text_prompt": np.array(text_prompt or "person"),
        "clicks_json": np.array(json.dumps(clicks or [])),
        "interpolated_frames": np.int32(0),
    }
    if output_npz is not None:
        _save_tracking_npz(output_npz, payload)
    return payload


def track_person(
    video_path: str | Path,
    engine: str = "auto",
    clicks: list[dict[str, Any]] | None = None,
    output_npz: str | Path | None = None,
    text_prompt: str = "person",
    start_frame: int = 0,
    max_frames: int = 0,
    yolo_detector: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Unified person tracker entry point (`sam31` | `click_reid` | `auto`)."""
    eng = (engine or "auto").strip().lower()
    if eng == "auto":
        ok_s, _ = sam31_ready()
        eng = "sam31" if ok_s else "click_reid"
    if eng == "sam31":
        return track_person_sam31(
            video_path,
            clicks=clicks,
            output_npz=output_npz,
            text_prompt=text_prompt,
            start_frame=start_frame,
            max_frames=max_frames,
            strict=False,
            progress_cb=progress_cb,
        )
    return track_person_yolo_reid(
        video_path,
        clicks=clicks,
        output_npz=output_npz,
        text_prompt=text_prompt,
        start_frame=start_frame,
        max_frames=max_frames,
        yolo_detector=yolo_detector,
        progress_cb=progress_cb,
    )


def load_tracking_summary(tracking_npz: str | Path) -> dict[str, Any]:
    """Load saved `tracking.npz` into a compact JSON-serializable summary for Nova Cap Studio UI."""
    p = Path(tracking_npz)
    if not p.is_file():
        return {"available": False, "frames": 0, "valid_frames": 0, "boxes": [], "valid": []}
    with np.load(str(p), allow_pickle=False) as d:
        boxes = np.asarray(d["boxes"], dtype=np.float32)
        valid = np.asarray(d["valid"], dtype=bool)
        start_f = int(d["start_frame"]) if "start_frame" in d else 0
        fsize = [int(x) for x in d["frame_size"]] if "frame_size" in d else [0, 0]
        engine = str(d["engine"]) if "engine" in d else "click_reid"
        prompt = str(d["text_prompt"]) if "text_prompt" in d else "person"
        clicks_raw = str(d["clicks_json"]) if "clicks_json" in d else "[]"
        try:
            clicks = json.loads(clicks_raw)
        except Exception:
            clicks = []
    n_f = int(len(boxes))
    n_v = int(valid.sum())
    return {
        "available": True,
        "path": str(p),
        "engine": engine,
        "text_prompt": prompt,
        "clicks": clicks,
        "start_frame": start_f,
        "frame_size": fsize,
        "frames": n_f,
        "valid_frames": n_v,
        "valid_pct": round(n_v / float(max(1, n_f)) * 100.0, 1),
        "boxes": [[round(float(x), 1) for x in b] for b in boxes],
        "valid": [bool(v) for v in valid],
    }
