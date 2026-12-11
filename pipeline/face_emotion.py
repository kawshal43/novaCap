"""AI Facial Emotion & Valence/Arousal Engine for Nova Cap (EmotiEffLib ONNX).

Predicts 8 authentic human emotion probabilities (Anger, Contempt, Disgust, Fear,
Happiness, Neutral, Sadness, Surprise) plus continuous Valence [-1, +1] and
Arousal [-1, +1] directly from per-frame face crops using EmotiEffLib's
AffectNet-trained EfficientNet-B0 multi-task ONNX model (`enet_b0_8_va_mtl`).

Why this transforms facial mocap quality:
  - Landmark-only trackers cannot reliably tell an angry teeth-baring snarl, a
    disgusted pucker, a terrified scream, and a warm Duchenne smile apart — nor
    do they activate upper-cheek/eye warmth (`cheekSquint`, `eyeSquint`) on
    genuine happiness.
  - Fusing real visual emotion + valence/arousal with 3D landmarks and pixel
    mouth statistics inside `pipeline/face_refine.py` produces genuinely alive,
    emotionally faithful ARKit 52 performances.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import numpy as np

EMOTION_LABELS = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
]

_CACHED_REC = None


def _get_recognizer():
    global _CACHED_REC
    if _CACHED_REC is not None:
        return _CACHED_REC
    try:
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer
        _CACHED_REC = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_va_mtl")
        return _CACHED_REC
    except Exception as exc:
        print(f"       AI Emotion Engine unavailable ({exc}) — continuing without emotion prior")
        return None


def _smooth_emotions(probs: np.ndarray, va: np.ndarray, detected: np.ndarray, fps: float = 24.0):
    """Light zero-lag median + bidirectional EMA smoothing on detected emotion frames."""
    n = len(probs)
    if n < 3:
        return probs, va
    det = np.asarray(detected, dtype=bool)
    p_out = probs.copy()
    v_out = va.copy()

    # 3-tap median removes isolated single-frame visual glitches
    idx = np.flatnonzero(det)
    if len(idx) >= 3:
        for arr in (p_out, v_out):
            sub = arr[idx]
            prev = np.vstack([sub[0:1], sub[:-1]])
            nxt = np.vstack([sub[1:], sub[-1:]])
            arr[idx] = np.median(np.stack([prev, sub, nxt], axis=0), axis=0)

        # Gentle bidirectional EMA (~0.09s time constant) for organic emotional flow
        tau = 0.09
        dt = 1.0 / max(float(fps), 5.0)
        alpha = float(np.clip(dt / (tau + dt), 0.15, 0.70))
        for arr in (p_out, v_out):
            sub = arr[idx].copy()
            fwd = sub.copy()
            for i in range(1, len(sub)):
                fwd[i] = alpha * sub[i] + (1.0 - alpha) * fwd[i - 1]
            bwd = fwd.copy()
            for i in range(len(sub) - 2, -1, -1):
                bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
            arr[idx] = bwd

        # Re-normalize probabilities cleanly
        sums = np.maximum(p_out[idx].sum(axis=1, keepdims=True), 1e-6)
        p_out[idx] = np.clip(p_out[idx] / sums, 0.0, 1.0)
    return p_out, v_out


def extract_video_emotions(
    video_path: str,
    landmarks: np.ndarray,
    detected: np.ndarray,
    frame_indices: Optional[np.ndarray] = None,
    fps: float = 24.0,
    batch_size: int = 32,
) -> Optional[dict]:
    """Run EmotiEffLib ONNX over all detected face frames in `video_path`.

    Returns dict with:
      - `emotion_probs`: float32 (N, 8)
      - `emotion_va`:    float32 (N, 2)  [valence, arousal]
      - `emotion_labels`: list[str]
    or None if unavailable / video missing.
    """
    if not video_path or not os.path.isfile(str(video_path)):
        return None
    rec = _get_recognizer()
    if rec is None:
        return None

    det = np.asarray(detected, dtype=bool)
    n_frames = len(landmarks)
    if n_frames == 0 or not det.any():
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    t0 = time.time()
    probs = np.zeros((n_frames, 8), dtype=np.float32)
    probs[:, EMOTION_LABELS.index("Neutral")] = 1.0
    va = np.zeros((n_frames, 2), dtype=np.float32)

    # Map model output class ordering -> canonical EMOTION_LABELS ordering
    cls_map = {name: i for i, name in rec.idx_to_emotion_class.items()}
    order = [cls_map.get(lbl, i) for i, lbl in enumerate(EMOTION_LABELS)]

    if frame_indices is None:
        vid_indices = np.arange(n_frames, dtype=int)
    else:
        vid_indices = np.asarray(frame_indices, dtype=int)

    batch_imgs = []
    batch_slots = []
    last_vid_idx = -1

    def _flush():
        if not batch_imgs:
            return
        try:
            _emos, scores = rec.predict_emotions(batch_imgs, logits=False)
            scores = np.asarray(scores, dtype=np.float32)
            if scores.ndim == 1:
                scores = scores[None, :]
            for k, slot in enumerate(batch_slots):
                row = scores[k]
                if len(row) >= 8:
                    probs[slot] = row[order]
                if len(row) >= 10:
                    va[slot, 0] = float(np.clip(row[8], -1.5, 1.5))
                    va[slot, 1] = float(np.clip(row[9], -1.5, 1.5))
        except Exception as exc:
            print(f"       AI Emotion batch warning: {exc}")
        batch_imgs.clear()
        batch_slots.clear()

    try:
        for i in range(n_frames):
            if not det[i]:
                continue
            vidx = int(vid_indices[i])
            if vidx == last_vid_idx + 1:
                ok, bgr = cap.read()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, vidx)
                ok, bgr = cap.read()
            last_vid_idx = vidx
            if not ok or bgr is None:
                continue

            h, w = bgr.shape[:2]
            pts = landmarks[i, :, :2]
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            if (x1 - x0) < 12 or (y1 - y0) < 12:
                continue
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            side = max(x1 - x0, y1 - y0) * 1.15
            ix0 = max(0, int(cx - side * 0.5))
            iy0 = max(0, int(cy - side * 0.5))
            ix1 = min(w, int(cx + side * 0.5))
            iy1 = min(h, int(cy + side * 0.5))
            if (ix1 - ix0) < 12 or (iy1 - iy0) < 12:
                continue

            rgb = cv2.cvtColor(bgr[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2RGB)
            batch_imgs.append(rgb)
            batch_slots.append(i)
            if len(batch_imgs) >= batch_size:
                _flush()
        _flush()
    finally:
        cap.release()

    probs, va = _smooth_emotions(probs, va, det, fps=fps)
    dt = time.time() - t0
    dom_idx = np.argmax(probs[det], axis=1)
    top_counts = sorted(
        [(EMOTION_LABELS[k], int((dom_idx == k).sum())) for k in range(8)],
        key=lambda x: -x[1],
    )
    summary = ", ".join(f"{nm}:{cnt}" for nm, cnt in top_counts[:4] if cnt > 0)
    print(f"       AI Emotion Engine (EmotiEffLib): {int(det.sum())} frames in {dt:.1f}s ({summary})")
    return {
        "emotion_probs": probs.astype(np.float32),
        "emotion_va": va.astype(np.float32),
        "emotion_labels": list(EMOTION_LABELS),
    }
