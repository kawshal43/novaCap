"""Phase 9: Phase 4 Upgrades Test Suite (SAM 3.1 FP16 CPU Mask Offload + Interactive Click-to-Track ReID).

Covers:
  1. SAM 3.1 CPU Mask & State Offload (`CpuMasks`, `CpuMaskCache`, `offload_sam31_tracking`, `sam31_ready`).
  2. Positive/Negative click box selection (`select_box_from_clicks`) + 3-zone HSV appearance ReID discrimination.
  3. Bidirectional Click-to-Track across a full 2-actor crossing & 4-frame full occlusion gap (verifies zero ID swap!).
  4. Real bundled YOLO11m-pose preview + Studio FastAPI `/api/takes/*/tracking`, `/track-preview`, `/track-person`,
     `DELETE /tracking` round-trip, and `save_mhr_data.py --tracking-npz` CLI flag check.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FACE_VID = ROOT / "studio_takes" / "VID_20261202_011345_face"


def _make_crossing_actors_video(dst: Path, n_frames: int = 30, w: int = 320, h: int = 240):
    """Create a 2-actor crossing video with distinct outfits & a 4-frame full occlusion (f=13..16).

    Returns (video_path, gt_a_boxes, gt_b_boxes, detector_fn).
    """
    gt_a = []
    gt_b = []
    per_frame_dets = []

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(dst), fourcc, 30.0, (w, h))
    try:
        for f in range(n_frames):
            t = f / float(max(1, n_frames - 1))
            frame = np.full((h, w, 3), 22, dtype=np.uint8)

            ax = int(round(45 + t * 225))
            bx = int(round(270 - t * 225))
            box_a = np.array([ax - 22, 40, ax + 22, 200], dtype=np.float32)
            box_b = np.array([bx - 22, 42, bx + 22, 202], dtype=np.float32)
            gt_a.append(box_a)
            gt_b.append(box_b)

            occluded = 13 <= f <= 16
            if not occluded:
                # Actor A: vivid RED upper torso (BGR 20,20,235) + bright GREEN pants (BGR 30,220,30)
                cv2.rectangle(frame, (ax - 18, 45), (ax + 18, 120), (20, 20, 235), -1)
                cv2.rectangle(frame, (ax - 16, 120), (ax + 16, 198), (30, 220, 30), -1)

            # Actor B (in foreground during crossing): vivid BLUE upper torso (235,30,20) + YELLOW pants (20,225,235)
            cv2.rectangle(frame, (bx - 18, 47), (bx + 18, 122), (235, 30, 20), -1)
            cv2.rectangle(frame, (bx - 16, 122), (bx + 16, 200), (20, 225, 235), -1)

            # Tag frame index unobtrusively in top-left corner so mock detector matches exact frame
            frame[0, 0, 0] = f
            vw.write(frame)

            if occluded:
                per_frame_dets.append((np.stack([box_b]), np.array([0.92], dtype=np.float32)))
            else:
                # Intentionally put Actor B first in detector order so naive largest/first pick would fail!
                per_frame_dets.append((np.stack([box_b, box_a]), np.array([0.92, 0.90], dtype=np.float32)))
    finally:
        vw.release()

    cursor = {"i": 0}

    def _mock_det(_bgr):
        idx = min(cursor["i"], len(per_frame_dets) - 1)
        cursor["i"] += 1
        return per_frame_dets[idx]

    return dst, np.stack(gt_a), np.stack(gt_b), _mock_det


class TestPhase4Sam31ClickTracker(unittest.TestCase):
    def test_01_cpu_mask_offload_and_sam31_context(self):
        """Verify CpuMasks/CpuMaskCache host offload and offload_sam31_tracking state wrapping."""
        import torch
        from pipeline.sam31_tracker import CpuMaskCache, CpuMasks, offload_sam31_tracking, sam31_ready

        ok_s, msg_s = sam31_ready()
        self.assertIsInstance(ok_s, bool)
        self.assertIsInstance(msg_s, str)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cache = CpuMaskCache(dev)
        t_gpu = torch.ones((2, 16, 16), device=dev)
        cache[0] = {1: t_gpu}
        self.assertIsInstance(cache[0], CpuMasks)
        # Underlying stored tensor MUST live in CPU RAM!
        self.assertEqual(cache[0].data[1].device.type, "cpu")
        # Accessing cache[0][1] transparently brings it back to target device!
        restored = cache[0][1]
        self.assertEqual(restored.device.type, dev.type)

        # Verify offload_sam31_tracking wraps & cleanly restores predictor hooks
        class _DummyTrackerModel:
            def __init__(self):
                self.last_offload = None

            def init_state(self, *args, offload_state_to_cpu=False, **kwargs):
                self.last_offload = offload_state_to_cpu
                return {"offloaded": offload_state_to_cpu}

        class _DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1, device=dev))
                self.tracker = type("T", (), {"model": _DummyTrackerModel()})()

            def init_state(self):
                return {}

            def reset_state(self, st):
                return st

        pred = type("P", (), {"model": _DummyModel()})()
        orig_init = pred.model.init_state
        with offload_sam31_tracking(pred):
            st = pred.model.init_state()
            self.assertIsInstance(st["cached_frame_outputs"], CpuMaskCache)
            pred.model.tracker.model.init_state()
            self.assertTrue(pred.model.tracker.model.last_offload)
        self.assertEqual(pred.model.init_state, orig_init)

    def test_02_click_selection_and_appearance_reid(self):
        """Verify positive/negative click selection and 3-zone HSV appearance discrimination."""
        from pipeline.sam31_tracker import (
            appearance_similarity,
            extract_appearance_signature,
            select_box_from_clicks,
        )

        boxes = np.array([
            [10, 20, 90, 220],     # Left actor
            [110, 20, 190, 220],   # Middle actor
            [210, 20, 290, 220],   # Right actor
        ], dtype=np.float32)

        # Positive click inside middle actor
        idx = select_box_from_clicks(boxes, [{"x": 150 / 320.0, "y": 120 / 240.0, "label": 1}], 320, 240)
        self.assertEqual(idx, 1)

        # Negative click on left & middle -> chooses right actor
        idx2 = select_box_from_clicks(
            boxes,
            [
                {"x": 50 / 320.0, "y": 100 / 240.0, "label": -1},
                {"x": 150 / 320.0, "y": 100 / 240.0, "label": -1},
            ],
            320,
            240,
        )
        self.assertEqual(idx2, 2)

        # Appearance similarity: red actor vs red actor >> red actor vs blue actor
        img = np.full((240, 320, 3), 20, dtype=np.uint8)
        cv2.rectangle(img, (20, 40), (80, 120), (15, 15, 235), -1)   # Red shirt
        cv2.rectangle(img, (20, 120), (80, 200), (20, 220, 20), -1)  # Green pants
        cv2.rectangle(img, (220, 40), (280, 120), (235, 25, 15), -1) # Blue shirt
        cv2.rectangle(img, (220, 120), (280, 200), (20, 230, 235), -1) # Yellow pants

        sig_red1 = extract_appearance_signature(img, np.array([15, 35, 85, 205]))
        sig_red2 = extract_appearance_signature(img, np.array([18, 38, 82, 202]))
        sig_blue = extract_appearance_signature(img, np.array([215, 35, 285, 205]))
        self.assertGreater(appearance_similarity(sig_red1, sig_red2), 0.90)
        self.assertLess(appearance_similarity(sig_red1, sig_blue), 0.35)

    def test_03_bidirectional_crossing_and_occlusion_reid(self):
        """Track Actor A bidirectionally across a 2-actor crossing & 4-frame full occlusion with zero ID swap."""
        from pipeline.sam31_tracker import load_tracking_summary, track_person_yolo_reid

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid, gt_a, _gt_b, det_fn = _make_crossing_actors_video(td_p / "crossing.mp4", n_frames=30)

            # User clicks Actor A on frame 20 (AFTER the crossing!)
            ax20 = float((gt_a[20][0] + gt_a[20][2]) * 0.5) / 320.0
            ay20 = float((gt_a[20][1] + gt_a[20][3]) * 0.5) / 240.0
            out_npz = td_p / "tracking.npz"

            res = track_person_yolo_reid(
                vid,
                clicks=[{"frame": 20, "x": ax20, "y": ay20, "label": 1}],
                output_npz=out_npz,
                yolo_detector=det_fn,
            )
            self.assertTrue(out_npz.is_file())
            self.assertEqual(int(res["valid"].sum()), 30, "All 30 frames (incl. 4-frame occlusion gap) must be valid")
            self.assertGreaterEqual(int(res["interpolated_frames"]), 4)

            # Verify tracked box centers stay locked onto Actor A on ALL 30 frames (both before & after crossing!)
            centers_pred = (res["boxes"][:, :2] + res["boxes"][:, 2:4]) * 0.5
            centers_gt = (gt_a[:, :2] + gt_a[:, 2:4]) * 0.5
            mean_err = float(np.mean(np.linalg.norm(centers_pred - centers_gt, axis=1)))
            self.assertLess(mean_err, 10.0, f"ID swap or drift detected: mean error = {mean_err:.2f}px")

            summ = load_tracking_summary(out_npz)
            self.assertTrue(summ["available"])
            self.assertEqual(summ["valid_frames"], 30)
            self.assertEqual(summ["valid_pct"], 100.0)

    def test_04_studio_tracking_api_and_cli_flag(self):
        """Test FastAPI /tracking, /track-preview, /track-person, DELETE /tracking & save_mhr_data --tracking-npz."""
        from fastapi.testclient import TestClient
        from studio.server import STATE, app
        from studio.takes import TakeManifest

        # 1. Verify save_mhr_data.py exposes --tracking-npz cleanly
        proc = subprocess.run(
            [sys.executable, str(ROOT / "save_mhr_data.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--tracking-npz", proc.stdout)

        # 2. Live FastAPI Tracking endpoints on an isolated temp take (uses REAL YOLO11m-pose!)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid = td_p / "qa_short.mp4"
            # Slice 10 real frames from a real video if available, else synthetic
            real_vids = list(FACE_VID.glob("*.mp4")) if FACE_VID.is_dir() else []
            src_real = next((p for p in real_vids if "overlay" not in p.name and "preview" not in p.name), None)
            if src_real is not None:
                cap = cv2.VideoCapture(str(src_real))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 320)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 240)
                vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
                for _ in range(10):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    vw.write(bgr)
                vw.release()
                cap.release()
            else:
                _make_crossing_actors_video(vid, n_frames=10)

            qa_clip = "_qa_phase4_temp_take"
            STATE.takes_by_clip[qa_clip] = TakeManifest(
                clip_name=qa_clip,
                take_dir=str(td_p),
                video_path=str(vid),
                video_fps=24.0,
                video_frames=10,
            )
            try:
                with TestClient(app) as client:
                    r0 = client.get(f"/api/takes/{qa_clip}/tracking")
                    self.assertEqual(r0.status_code, 200)
                    self.assertFalse(r0.json()["available"])

                    r_prev = client.post(
                        f"/api/takes/{qa_clip}/track-preview",
                        json={"frame": 0, "clicks": [{"frame": 0, "x": 0.5, "y": 0.5, "label": 1}], "text_prompt": "person"},
                    )
                    self.assertEqual(r_prev.status_code, 200, r_prev.text)
                    self.assertTrue(r_prev.json()["ok"])

                    r_tr = client.post(
                        f"/api/takes/{qa_clip}/track-person",
                        json={"engine": "sam31", "text_prompt": "person", "clicks": [{"frame": 0, "x": 0.5, "y": 0.5, "label": 1}]},
                    )
                    self.assertEqual(r_tr.status_code, 200, r_tr.text)
                    self.assertTrue(r_tr.json()["available"])
                    self.assertEqual(r_tr.json()["frames"], 10)

                    r_del = client.delete(f"/api/takes/{qa_clip}/tracking")
                    self.assertEqual(r_del.status_code, 200)
                    self.assertFalse(r_del.json()["available"])
            finally:
                STATE.takes_by_clip.pop(qa_clip, None)


if __name__ == "__main__":
    unittest.main()
