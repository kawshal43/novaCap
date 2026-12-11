"""Phase 6 (Phase 1 Feature Suite): ADMM Contacts, Anatomical IK, GPU Memory, RIFE VFI & Studio API.

Comprehensive tests for Nova Cap v3.8.0 Phase 1 upgrades:
  - Sparse ADMM TrajectoryCorrector (exact hard pins, bounded ball margins, windowed solve)
  - Double-precision Anatomical 2-Bone IK (reach, ankle orientation preservation, straight-leg safety)
  - Airborne jump/flip detection & banded Root-Y spline
  - Multi-level (stairs) vs Flat Floor contact correction & CLI `npz_to_bvh.py --admm-contacts`
  - 8 GB GPU Power Pack (`BlockOffload`, `meta_load_state_dict`, `ResourceSafety`, OOM fallback)
  - Low-FPS video upsampler (`upsample_video_fps` DIS optical flow + RIFE 4.9 IFNet forward pass)
  - Live Studio API endpoints (`/api/system/memory`, `/api/takes/{clip}/contacts`, `/contacts/reset`)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAKES_DIR = ROOT / "studio_takes"
C2_MHR = TAKES_DIR / "c2" / "mhr_frames.npz"


class TestADMMContactsAndAnatomicalIK(unittest.TestCase):
    def test_admm_exact_hard_pins_and_bounded_margins_and_windowed(self):
        from pipeline.admm_contacts import TrajectoryCorrectorADMM, solve_trajectory_windowed

        # 1. Exact hard pins (margin == 0): must match pinned frames to < 1e-8 and stay C2 smooth!
        n = 120
        t = np.linspace(0, 4 * np.pi, n)
        x0 = np.stack([0.05 * np.sin(t), 0.10 + 0.08 * np.abs(np.sin(t)), np.linspace(0, 1.2, n)], axis=1)
        targets = x0.copy()
        margins = np.full(n, -1.0)
        # Pin stance 1 (frames 20..40) at exact anchor
        anchor1 = np.array([0.0, 0.0, 0.30])
        targets[20:40] = anchor1
        margins[20:40] = 0.0
        # Bounded slack margin (radius = 0.015 m) on frames 70..85
        anchor2 = np.array([0.02, 0.0, 0.80])
        targets[70:85] = anchor2
        margins[70:85] = 0.015

        solved = TrajectoryCorrectorADMM(margins, admm_iters=40).solve(x0, targets)
        self.assertEqual(solved.shape, x0.shape)
        self.assertTrue(np.isfinite(solved).all())

        # Exact hard pin error < 1e-8 m
        hard_err = float(np.linalg.norm(solved[20:40] - anchor1, axis=1).max())
        self.assertLess(hard_err, 1e-8, f"Hard pin error too large: {hard_err}")

        # Bounded margin compliance (<= 0.015 + small ADMM tolerance)
        margin_err = float(np.linalg.norm(solved[70:85] - anchor2, axis=1).max())
        self.assertLessEqual(margin_err, 0.0165, f"Bounded margin violated: {margin_err}")

        # 2. Windowed long clip (1,400 frames) runs fast and stays finite
        n_long = 1400
        xl = np.zeros((n_long, 3), dtype=np.float64)
        xl[:, 2] = np.linspace(0, 10.0, n_long)
        tl = xl.copy()
        ml = np.full(n_long, -1.0)
        tl[500:540] = [0.0, 0.0, 3.6]
        ml[500:540] = 0.0
        tl[1100:1140] = [0.0, 0.0, 8.0]
        ml[1100:1140] = 0.0
        sl = solve_trajectory_windowed(xl, tl, ml, window=512, halo=64)
        self.assertTrue(np.isfinite(sl).all())
        self.assertLess(float(np.linalg.norm(sl[500:540] - [0.0, 0.0, 3.6], axis=1).max()), 1e-7)
        self.assertLess(float(np.linalg.norm(sl[1100:1140] - [0.0, 0.0, 8.0], axis=1).max()), 1e-7)

    def test_anatomical_2bone_ik_accuracy_orientation_and_singularity(self):
        from pipeline.admm_contacts import solve_anatomical_2bone_ik
        from pipeline.footskate_cleanup import _fk_world_positions_bvh, _local_to_global_bvh

        # Simple 4-bone leg chain: Hips(0) -> LeftUpLeg(1) -> LeftLeg(2) -> LeftFoot(3)
        parents = [-1, 0, 1, 2]
        offsets = np.array([
            [0.0, 0.90, 0.0],
            [0.10, -0.05, 0.0],
            [0.0, -0.42, 0.0],
            [0.0, -0.40, 0.0],
        ], dtype=np.float64)
        hips_pos = np.array([0.0, 0.90, 0.0], dtype=np.float64)

        # Start from EXACT straight-leg singularity (0 deg flexion!) with tilted foot
        ang_foot = np.radians(22.0)
        R_foot_init = np.array([
            [1, 0, 0],
            [0, np.cos(ang_foot), -np.sin(ang_foot)],
            [0, np.sin(ang_foot), np.cos(ang_foot)],
        ], dtype=np.float64)
        local_rots = np.broadcast_to(np.eye(3, dtype=np.float64), (4, 3, 3)).copy()
        local_rots[3] = R_foot_init
        g_before = _local_to_global_bvh(parents, local_rots)
        R_foot_world_before = g_before[3].copy()

        # Target ankle 14 cm higher and 8 cm forward (requires ~55 deg flexion from straight leg!)
        target = np.array([0.10, 0.17, 0.08], dtype=np.float64)
        R_u, R_l, R_e = solve_anatomical_2bone_ik(
            local_rots, parents, offsets, hips_pos,
            upper_idx=1, lower_idx=2, end_idx=3,
            target_world=target,
            hinge_axis_local=np.array([1.0, 0.0, 0.0]),
            max_flex_deg=160.0,
            preserve_end_world_rot=True,
        )
        # Verify orthonormal rotation matrices
        for R_mat in (R_u, R_l, R_e):
            np.testing.assert_allclose(R_mat @ R_mat.T, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(float(np.linalg.det(R_mat)), 1.0, places=8)

        local_rots[1], local_rots[2], local_rots[3] = R_u, R_l, R_e
        g_after = _local_to_global_bvh(parents, local_rots)
        pos_after = _fk_world_positions_bvh(parents, offsets, g_after, hips_pos)

        # End effector must hit target within 1 mm!
        err_mm = float(np.linalg.norm(pos_after[3] - target)) * 1000.0
        self.assertLess(err_mm, 1.0, f"Anatomical 2-bone IK error = {err_mm:.3f}mm (>1mm)")

        # Foot world rotation must be preserved verbatim!
        np.testing.assert_allclose(g_after[3], R_foot_world_before, atol=1e-6)

    def test_airborne_jump_guard_and_multilevel_stairs_correction(self):
        from pipeline.admm_contacts import (
            apply_admm_contact_correction,
            detect_airborne_excursions,
            save_contacts_json,
        )
        from pipeline.footskate_cleanup import _fk_world_positions_bvh, _local_to_global_bvh

        # 1. Airborne excursion detector catches a 0.55m jump arc cleanly
        fps = 30.0
        n = 120
        fy = np.zeros((n, 2), dtype=np.float64)
        # Jump from frame 40 to 70 (parabolic arc peaking at 0.55m)
        u = np.linspace(0.0, 1.0, 30)
        fy[40:70, 0] = 4.0 * 0.55 * u * (1.0 - u)
        fy[40:70, 1] = 4.0 * 0.52 * u * (1.0 - u)
        flight = detect_airborne_excursions(fy, fps)
        self.assertTrue(bool(flight[55]), "Jump apex (frame 55) not detected as airborne!")
        self.assertFalse(bool(flight[10]), "Standing frame 10 falsely marked airborne!")
        self.assertFalse(bool(flight[100]), "Standing frame 100 falsely marked airborne!")

        # 2. Multi-level (stairs) mode preserves two distinct step elevations!
        names = ["Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"]
        parents = [-1, 0, 1, 2, 0, 4, 5]
        offsets = np.array([
            [0.0, 0.90, 0.0],
            [0.10, -0.05, 0.0], [0.0, -0.42, 0.0], [0.0, -0.40, 0.0],
            [-0.10, -0.05, 0.0], [0.0, -0.42, 0.0], [0.0, -0.40, 0.0],
        ], dtype=np.float64)
        nf = 80
        local_rots = np.broadcast_to(np.eye(3, dtype=np.float64), (nf, 7, 3, 3)).copy()
        hips_pos = np.zeros((nf, 3), dtype=np.float64)
        # Step 1 (frames 0..35) at y=0.90 -> foot at 0.03; Step 2 (frames 45..80) climbs 0.25m higher!
        hips_pos[:35, 1] = 0.90
        hips_pos[35:45, 1] = np.linspace(0.90, 1.15, 10)
        hips_pos[45:, 1] = 1.15
        # Add horizontal footskate noise during stances
        hips_pos[:35, 0] = np.linspace(-0.02, 0.02, 35)
        jc = np.zeros((nf, 15, 3), dtype=np.float64)
        tr = np.zeros((nf, 3), dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            cjson = Path(td) / "contacts.json"
            save_contacts_json(cjson, {
                "mode": "multi_level",
                "overrides": {"left_foot": [[5, 30], [50, 75]], "right_foot": [[5, 30], [50, 75]]},
            })
            res = apply_admm_contact_correction(
                parents, offsets, local_rots, hips_pos, names, jc, tr,
                fps=30.0, pin_feet=True, contacts_json=cjson, contact_mode="multi_level",
            )
            self.assertEqual(res["mode"], "multi_level")
            self.assertTrue(np.isfinite(local_rots).all())
            self.assertTrue(np.isfinite(hips_pos).all())

            # Measure step 1 vs step 2 left foot height -> must stay ~0.25m apart (not collapsed to flat floor!)
            g1 = _local_to_global_bvh(parents, local_rots[15])
            p1 = _fk_world_positions_bvh(parents, offsets, g1, hips_pos[15])[3]
            g2 = _local_to_global_bvh(parents, local_rots[60])
            p2 = _fk_world_positions_bvh(parents, offsets, g2, hips_pos[60])[3]
            step_diff = float(p2[1] - p1[1])
            self.assertGreater(step_diff, 0.20, f"Multi-level stairs collapsed! step_diff={step_diff:.3f}m")

    def test_cli_npz_to_bvh_with_admm_contacts_on_real_c2(self):
        if not C2_MHR.is_file():
            self.skipTest("c2 mhr_frames.npz not present")
        with tempfile.TemporaryDirectory() as td:
            # Slice first 120 frames of c2 for fast real-data CLI test
            src = np.load(str(C2_MHR), allow_pickle=False)
            sl_npz = os.path.join(td, "c2_120.npz")
            payload = {}
            for k in src.files:
                v = src[k]
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(src["joint_coords"]):
                    payload[k] = v[:120]
                else:
                    payload[k] = v
            src.close()
            np.savez(sl_npz, **payload)

            out_bvh = os.path.join(td, "c2_admm.bvh")
            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / "npz_to_bvh.py"),
                    "--input", sl_npz,
                    "--export", "body",
                    "--rest-pose", "tpose",
                    "--root-motion",
                    "--admm-contacts",
                    "--contact-mode", "flat",
                    "--output", out_bvh,
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(proc.returncode, 0, f"CLI --admm-contacts failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("ADMM Contact Solver", proc.stdout)
            self.assertTrue(os.path.isfile(out_bvh) and os.path.getsize(out_bvh) > 50_000)


class TestGPUMemoryAndRifeVFI(unittest.TestCase):
    def test_block_offload_meta_load_and_oom_fallback(self):
        import torch
        import torch.nn as nn
        from pipeline.gpu_memory import (
            BlockOffload,
            apply_vram_budget,
            check_memory_headroom,
            meta_load_state_dict,
            run_with_oom_fallback,
            select_adaptive_batch,
        )

        # Memory headroom & adaptive batch checks
        ok_ram, msg_ram = check_memory_headroom()
        self.assertIsInstance(ok_ram, bool)
        self.assertIn("RAM", msg_ram)
        frac = apply_vram_budget()
        self.assertGreater(frac, 0.4)
        bs = select_adaptive_batch(base_batch=8)
        self.assertIn(bs, (1, 2, 4, 8, 16))

        # Tiny transformer-like model with ModuleList `blocks`
        class TinyNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Linear(16, 16)
                self.blocks = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
                self.head = nn.Linear(16, 8)

            def forward(self, x):
                x = torch.relu(self.stem(x))
                for b in self.blocks:
                    x = x + torch.relu(b(x))
                return self.head(x)

        torch.manual_seed(7)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ref = TinyNet().eval()
        x = torch.randn(4, 16)
        with torch.inference_mode():
            y_ref = ref.to(dev)(x.to(dev)).cpu()

        # Test meta_load_state_dict round-trip
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tiny.pt"
            torch.save(ref.cpu().state_dict(), ckpt)
            loaded = meta_load_state_dict(TinyNet, ckpt, device=dev, low_memory=False)
            with torch.inference_mode():
                y_meta = loaded(x.to(dev)).cpu()
            torch.testing.assert_close(y_meta, y_ref, atol=1e-5, rtol=1e-5)

            # Test BlockOffload produces exact output AND leaves blocks on CPU afterward!
            off_model = TinyNet().eval()
            off_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
            with BlockOffload(off_model, device=dev):
                with torch.inference_mode():
                    y_off = off_model(x.to(dev)).cpu()
                torch.testing.assert_close(y_off, y_ref, atol=1e-5, rtol=1e-5)
                for blk in off_model.blocks:
                    self.assertEqual(next(blk.parameters()).device.type, "cpu")

        # Simulated CUDA OOM fallback triggers low_mem_fn cleanly
        called = {"low": False}
        def _boom():
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        def _safe():
            called["low"] = True
            return "recovered"
        res = run_with_oom_fallback(_boom, _safe)
        self.assertEqual(res, "recovered")
        self.assertTrue(called["low"])

    def test_rife_ifnet_architecture_and_video_upsampling(self):
        import torch
        from pipeline.rife_upsample import _build_rife_v49_ifnet, upsample_video_fps

        # 1. Verify RIFE 4.9 IFNet forward pass produces valid shape & finite output
        net = _build_rife_v49_ifnet().eval()
        i0 = torch.rand(1, 3, 64, 64)
        i1 = torch.rand(1, 3, 64, 64)
        with torch.inference_mode():
            mid = net(i0, i1, timestep=0.5)
        self.assertEqual(tuple(mid.shape), (1, 3, 64, 64))
        self.assertTrue(torch.isfinite(mid).all())

        # 2. End-to-end 15 fps -> 30 fps video upsampling (moving white disc)
        with tempfile.TemporaryDirectory() as td:
            src_mp4 = Path(td) / "low15.mp4"
            dst_mp4 = Path(td) / "up30.mp4"
            w, h = 160, 120
            writer = cv2.VideoWriter(str(src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
            for i in range(10):
                fr = np.zeros((h, w, 3), dtype=np.uint8)
                cx = 30 + i * 10
                cv2.circle(fr, (cx, 60), 12, (255, 255, 255), -1)
                writer.write(fr)
            writer.release()

            res = upsample_video_fps(src_mp4, dst_mp4, target_fps=30.0, prefer_rife=False)
            self.assertTrue(res["ok"])
            self.assertEqual(res["src_frames"], 10)
            self.assertEqual(res["out_frames"], 20)
            self.assertTrue(dst_mp4.is_file() and dst_mp4.stat().st_size > 1000)

            cap = cv2.VideoCapture(str(dst_mp4))
            cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            out_fps = float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            self.assertEqual(cnt, 20)
            self.assertAlmostEqual(out_fps, 30.0, delta=0.5)


class TestStudioPhase1API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import uvicorn
        from studio.server import app

        cls.port = 18799
        cls.base = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{cls.base}/api/health", timeout=0.5) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("Phase 1 test server failed to start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5.0)

    def _req(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15.0) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_memory_and_contacts_api_roundtrip(self):
        code, mem = self._req("GET", "/api/system/memory")
        self.assertEqual(code, 200)
        self.assertIn("ram_available_gib", mem)
        self.assertIn("native_bf16", mem)

        if not C2_MHR.is_file():
            self.skipTest("c2 take not present")

        # GET auto-detected contacts on real c2 take
        code, cdata = self._req("GET", "/api/takes/c2/contacts")
        self.assertEqual(code, 200)
        self.assertTrue(cdata["ok"] and cdata["available"])
        self.assertIn("left_foot", cdata["tracks"])
        self.assertGreater(len(cdata["tracks"]["left_foot"]), 0)

        # POST manual override -> verify persisted -> RESET cleanly back to auto!
        try:
            code, saved = self._req("POST", "/api/takes/c2/contacts", {
                "mode": "multi_level",
                "overrides": {"left_palm": [[10, 30]], "pelvis": [[50, 80]]},
            })
            self.assertEqual(code, 200)
            self.assertEqual(saved["mode"], "multi_level")
            self.assertTrue(saved["manual"])
            self.assertEqual(saved["tracks"]["left_palm"], [[10, 30]])
            self.assertEqual(saved["tracks"]["pelvis"], [[50, 80]])
        finally:
            code, reset = self._req("POST", "/api/takes/c2/contacts/reset")
            self.assertEqual(code, 200)
            self.assertFalse(reset["manual"])
            self.assertEqual(reset["mode"], "flat")


if __name__ == "__main__":
    unittest.main(verbosity=2)
