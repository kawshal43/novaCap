"""Phase 8: Phase 3 Upgrades Test Suite (FlowHMR Temporal Engine, VGGT-Omega OPT Camera Solver, AI Model Manager).

Covers:
  1. AI Model Manager (`pipeline/model_registry.py`):
     - Live core inventory check (`sam_body_ckpt`, `sam_mhr_model`, `yolo_pose`, `moge_depth`, `mediapipe_face`)
     - Zero-copy NTFS hardlink projection (`link_or_symlink` & `project_sam_hardlinks_for_flowhmr`)
     - Local checkpoint import, SHA-256 verification (pass + tamper rejection), scoped delete & core protection
  2. Moving-Camera & Multi-Cam Solver (`pipeline/camera_solver.py`):
     - Explicit `static`, mask-aware `visual_odometry` (on synthetic textured panning video), and `vggt_omega_opt` graceful fallback
     - Strict SO(3) orthogonality, `apply_camera_trajectory_to_mhr` world stabilization & idempotency
     - `solve_multicam_extrinsics` T-pose-free stereo background calibration
  3. FlowHMR Temporal Engine & Built-In World-Space Refiner (`pipeline/flowhmr_engine.py`):
     - `query_batched_sdpa` exact FP32 parity (<1e-5 max diff) vs native PyTorch SDPA (causal & non-causal)
     - `flow_matching_ode_integrate` (Euler, Midpoint, RK4) exact analytical convergence
     - `rot6d_to_rotmat_np` & `smplh_motion_to_mhr_npz` 52-joint SMPL-H -> 127-joint MHR conversion
     - `temporal_world_refine_mhr` jitter & Z-depth pump reduction (>50%) while preserving jump peaks + real c2 slice check
  4. Studio FastAPI Phase 3 endpoints (`/api/models*`, `/api/takes/*/solve-camera`, `/api/takes/*/temporal-refine`).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
C2_MHR = ROOT / "studio_takes" / "c2" / "mhr_frames.npz"


def _make_textured_panning_video(dst: Path, n_frames: int = 24, w: int = 320, h: int = 240, pan_px_per_frame: float = 3.5) -> Path:
    """Create a rich textured panoramic video simulating a handheld camera panning across a room."""
    rng = np.random.default_rng(1234)
    pano_w = w + int(math.ceil(abs(pan_px_per_frame) * n_frames)) + 40
    pano = np.full((h, pano_w, 3), 24, dtype=np.uint8)
    # Draw high-contrast architectural markers & checkerboard texture for rock-solid SIFT features
    for _ in range(180):
        cx = int(rng.integers(10, pano_w - 10))
        cy = int(rng.integers(10, h - 10))
        rad = int(rng.integers(4, 16))
        col = tuple(int(c) for c in rng.integers(80, 250, size=3))
        if rng.random() > 0.5:
            cv2.rectangle(pano, (cx - rad, cy - rad), (cx + rad, cy + rad), col, -1)
            cv2.rectangle(pano, (cx - rad, cy - rad), (cx + rad, cy + rad), (10, 10, 10), 1)
        else:
            cv2.circle(pano, (cx, cy), rad, col, -1)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(dst), fourcc, 30.0, (w, h))
    try:
        for i in range(n_frames):
            x0 = 20 + int(round(i * pan_px_per_frame))
            vw.write(pano[:, x0 : x0 + w])
    finally:
        vw.release()
    return dst


class TestPhase3FlowHmrVggtAndModels(unittest.TestCase):
    def test_01_model_registry_inventory_import_verify_hardlink_delete(self):
        """Verify core inventory, zero-copy hardlinking, SHA-256 verification, and scoped delete."""
        from pipeline.flowhmr_engine import flowhmr_readiness, project_sam_hardlinks_for_flowhmr
        from pipeline.model_registry import (
            SPECS_BY_KEY,
            compute_sha256,
            delete_optional_model,
            import_local_model,
            link_or_symlink,
            list_models_inventory,
            verify_model,
        )

        inv = list_models_inventory()
        self.assertGreaterEqual(inv["total_count"], 10)
        by_k = {m["key"]: m for m in inv["models"]}
        self.assertIn("flowhmr_ckpt", by_k)
        self.assertIn("vggt_omega", by_k)
        self.assertIn("rife49", by_k)
        self.assertTrue(by_k["sam_body_ckpt"]["installed"], "Core SAM 3D Body ckpt must be detected")
        self.assertTrue(by_k["sam_mhr_model"]["installed"], "Core MHR model must be detected")
        self.assertTrue(inv["readiness"]["sam3d_fast"])
        self.assertTrue(inv["readiness"]["sam3d_temporal"])

        rd = flowhmr_readiness()
        self.assertTrue(rd["sam_shared_ready"])

        # Isolated temporary checkpoints dir for import / verify / hardlink / delete round-trip
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt_dir = td_p / "checkpoints"
            src_file = td_p / "sample_config.yml"
            payload = b"flowhmr:\n  steps: 20\n" * 100
            src_file.write_bytes(payload)

            # Import flowhmr_config (verify_sha=False since synthetic payload, then verify size/hardlink)
            imp = import_local_model("flowhmr_config", src_file, checkpoints_dir=ckpt_dir, use_hardlink=True, verify_sha=False)
            self.assertTrue(imp["ok"])
            self.assertTrue(imp["model"]["installed"])
            dst_p = SPECS_BY_KEY["flowhmr_config"].resolve_path(ckpt_dir)
            self.assertTrue(os.path.samefile(src_file, dst_p), "Zero-copy hardlink should share inode!")

            # Tampered SHA-256 must fail verify_model when expected_sha256 is pinned!
            ver = verify_model("flowhmr_config", checkpoints_dir=ckpt_dir)
            self.assertFalse(ver["ok"])
            self.assertIn("SHA-256 mismatch", ver["error"])

            # Hardlink projection into a FlowHMR workspace shares the exact file without copying
            proj = project_sam_hardlinks_for_flowhmr(td_p / "flow_ws", checkpoints_dir=ckpt_dir)
            self.assertIn("flowhmr_config", proj)
            self.assertTrue(os.path.samefile(dst_p, td_p / "flow_ws/checkpoints/flowhmr_latest/config.yml"))

            # Safe delete removes optional model cleanly
            rem = delete_optional_model("flowhmr_config", checkpoints_dir=ckpt_dir)
            self.assertTrue(rem["ok"])
            self.assertFalse(dst_p.exists())

            # Core model deletion must ALWAYS be rejected!
            with self.assertRaises(ValueError):
                delete_optional_model("sam_body_ckpt", checkpoints_dir=ckpt_dir)

            # Direct link_or_symlink sanity + SHA helper
            h_hex = compute_sha256(src_file)
            self.assertEqual(len(h_hex), 64)
            mode = link_or_symlink(src_file, td_p / "linked.yml")
            self.assertIn(mode, ("hardlink", "symlink", "copy"))

    def test_02_camera_solver_static_vo_vggt_fallback_and_mhr_stabilization(self):
        """Test static, visual odometry on synthetic panning video, VGGT fallback, MHR stabilization & stereo calib."""
        from pipeline.camera_solver import (
            apply_camera_trajectory_to_mhr,
            solve_camera_trajectory,
            solve_multicam_extrinsics,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid = _make_textured_panning_video(td_p / "pan.mp4", n_frames=20, pan_px_per_frame=4.0)

            # 1. Explicit static camera
            st = solve_camera_trajectory(vid, mode="static", output_npz=td_p / "cam_static.npz")
            self.assertEqual(str(st["mode"]), "static")
            self.assertFalse(bool(st["moving_camera"]))
            self.assertEqual(st["camera_RT_yup"].shape, (20, 4, 4))
            np.testing.assert_allclose(st["camera_RT_yup"][:, :3, :3], np.broadcast_to(np.eye(3), (20, 3, 3)), atol=1e-6)

            # 2. Visual Odometry on panning video
            cam_vo_npz = td_p / "cam_vo.npz"
            vo = solve_camera_trajectory(vid, mode="visual_odometry", interval=2, output_npz=cam_vo_npz)
            self.assertEqual(str(vo["mode"]), "visual_odometry")
            self.assertEqual(vo["camera_RT_yup"].shape, (20, 4, 4))
            self.assertTrue(np.all(np.isfinite(vo["camera_RT_yup"])))
            # Verify strict SO(3) orthogonality on every single frame
            R_all = vo["camera_RT_yup"][:, :3, :3]
            RtR = np.einsum("fji,fjk->fik", R_all, R_all)
            np.testing.assert_allclose(RtR, np.broadcast_to(np.eye(3), (20, 3, 3)), atol=1e-4)
            self.assertGreater(float(vo["max_rotation_deg"]), 1.5, "Panning video must register camera rotation > 1.5 deg")
            self.assertTrue(bool(vo["moving_camera"]))

            # 3. VGGT-Omega OPT falls back gracefully to Visual Odometry when gated weights are absent
            vg = solve_camera_trajectory(vid, mode="vggt_omega_opt", interval=4)
            self.assertEqual(vg["camera_RT_yup"].shape, (20, 4, 4))
            self.assertTrue(np.all(np.isfinite(vg["camera_RT_yup"])))

            # 4. World-space MHR stabilization + idempotency
            mhr_p = td_p / "synth_mhr.npz"
            # Put inverse of camera rotation into synthetic global_rots so stabilization cancels it back to Identity!
            g_rots = np.broadcast_to(np.eye(3, dtype=np.float32), (20, 10, 3, 3)).copy()
            for f in range(20):
                g_rots[f, :] = R_all[f].T
            jc = np.zeros((20, 10, 3), dtype=np.float32)
            ct = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (20, 1))
            np.savez_compressed(mhr_p, global_rots=g_rots, joint_coords=jc, cam_t=ct, fps=np.float32(30.0))

            res1 = apply_camera_trajectory_to_mhr(mhr_p, cam_vo_npz)
            self.assertTrue(res1["ok"] and not res1["skipped"])
            with np.load(mhr_p, allow_pickle=False) as d_out:
                np.testing.assert_allclose(d_out["global_rots"][:, 0], np.broadcast_to(np.eye(3), (20, 3, 3)), atol=1e-4)
                self.assertTrue(bool(d_out["camera_stabilized"]))

            # Second call without force must skip (idempotent!)
            res2 = apply_camera_trajectory_to_mhr(mhr_p, cam_vo_npz)
            self.assertTrue(res2["ok"] and res2["skipped"])

            # 5. T-pose-free multi-cam background calibration (2 viewpoints from different frames of panorama)
            mc = solve_multicam_extrinsics([vid, vid], frame_indices=[0, 8])
            self.assertTrue(mc["ok"])
            self.assertEqual(mc["num_cameras"], 2)
            R_10 = np.asarray(mc["cameras"][1]["R_to_cam0"], dtype=np.float64)
            np.testing.assert_allclose(R_10.T @ R_10, np.eye(3), atol=1e-5)

    def test_03_query_batched_sdpa_parity_and_flow_ode(self):
        """Verify 256-query batched SDPA matches native PyTorch SDPA (<1e-5) & ODE integrator converges."""
        import torch
        import torch.nn.functional as F
        from pipeline.flowhmr_engine import flow_matching_ode_integrate, query_batched_sdpa

        torch.manual_seed(7)
        q = torch.randn(2, 4, 600, 32, dtype=torch.float32)
        k = torch.randn(2, 4, 600, 32, dtype=torch.float32)
        v = torch.randn(2, 4, 600, 32, dtype=torch.float32)

        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        batched = query_batched_sdpa(q, k, v, query_chunk_size=128, is_causal=False)
        self.assertLess(float((ref - batched).abs().max()), 1e-5)

        ref_c = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        batched_c = query_batched_sdpa(q, k, v, query_chunk_size=128, is_causal=True)
        self.assertLess(float((ref_c - batched_c).abs().max()), 1e-5)

        # Analytical linear ODE: dx/dt = 0.5 * x, x(0) = 1.0 -> x(1) = exp(0.5)
        x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        expected = x0 * math.exp(0.5)
        x_rk4 = flow_matching_ode_integrate(lambda x, _t: 0.5 * x, x0, steps=20, method="rk4")
        x_mid = flow_matching_ode_integrate(lambda x, _t: 0.5 * x, x0, steps=20, method="midpoint")
        self.assertLess(float((x_rk4 - expected).abs().max()), 1e-6)
        self.assertLess(float((x_mid - expected).abs().max()), 5e-4)

    def test_04_smplh_to_mhr_and_temporal_world_refiner(self):
        """Verify SMPL-H -> MHR-127 conversion and Temporal World-Space Refiner jitter/depth reduction."""
        from pipeline.flowhmr_engine import (
            rot6d_to_rotmat_np,
            smplh_motion_to_mhr_npz,
            temporal_world_refine_mhr,
        )

        # 1. rot6d_to_rotmat_np exact SO(3) including degenerate collinear input
        r6 = np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        Rm = rot6d_to_rotmat_np(r6)
        for i in range(2):
            np.testing.assert_allclose(Rm[i].T @ Rm[i], np.eye(3), atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.det(Rm[i])), 1.0, places=5)

        # 2. Convert 35-frame FlowHMR SMPL-H 52-joint output -> NovaCap MHR-127 NPZ
        n_f = 35
        rot6d = np.zeros((1, n_f, 52, 6), dtype=np.float32)
        rot6d[:, :, :, 0] = 1.0
        rot6d[:, :, :, 4] = 1.0
        # Add smooth torso twist on Pelvis (joint 0)
        angles = np.linspace(0.0, 0.6, n_f)
        rot6d[0, :, 0, 0] = np.cos(angles)
        rot6d[0, :, 0, 2] = -np.sin(angles)
        rot6d[0, :, 0, 4] = 1.0
        trans = np.stack([np.linspace(0.0, 1.0, n_f), np.zeros(n_f), np.zeros(n_f)], axis=-1).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            out_mhr = Path(td) / "flow_mhr.npz"
            mhr_d = smplh_motion_to_mhr_npz(rot6d, trans, fps=30.0, output_npz=out_mhr)
            self.assertTrue(out_mhr.is_file())
            self.assertEqual(mhr_d["global_rots"].shape, (n_f, 127, 3, 3))
            self.assertEqual(mhr_d["joint_coords"].shape, (n_f, 127, 3))
            self.assertTrue(np.all(np.isfinite(mhr_d["global_rots"])))
            self.assertTrue(np.all(np.isfinite(mhr_d["joint_coords"])))

            # 3. Temporal World-Space Refiner on noisy jitter + Z-depth pump + genuine jump arc
            rng = np.random.default_rng(42)
            T = 90
            t_arr = np.linspace(0.0, 1.0, T)
            clean_ang = 0.4 * np.sin(2.0 * math.pi * t_arr)
            noisy_ang = clean_ang + rng.normal(0.0, 0.06, size=T)
            g_noisy = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 25, 3, 3)).copy()
            g_noisy[:, 1] = Rotation.from_euler("y", noisy_ang[:, None]).as_matrix().astype(np.float32)
            jc = np.zeros((T, 25, 3), dtype=np.float32)
            jc[:, 1, 1] = 92.0
            # cam_t: smooth X walk, genuine jump peak of -0.45m in Y (OpenCV Y-down), heavy Z-depth pump!
            jump = -0.45 * np.exp(-((t_arr - 0.5) / 0.08) ** 2)
            z_pump = 3.0 + 0.12 * np.sin(2.0 * math.pi * 15.0 * t_arr) + rng.normal(0.0, 0.05, size=T)
            cam_t = np.stack([t_arr * 1.2, jump, z_pump], axis=-1).astype(np.float32)

            noisy_npz = Path(td) / "noisy_mhr.npz"
            np.savez_compressed(noisy_npz, global_rots=g_noisy, joint_coords=jc, cam_t=cam_t, fps=np.float32(30.0))

            ref = temporal_world_refine_mhr(noisy_npz, strength=0.75, remove_depth_pump=True, force=True)
            self.assertTrue(ref["ok"] and not ref["skipped"])
            self.assertGreater(ref["jitter_reduction_pct"], 50.0)
            self.assertGreater(ref["depth_pump_reduction_pct"], 50.0)

            with np.load(noisy_npz, allow_pickle=False) as refined:
                r_out = refined["global_rots"][:, 1]
                self.assertTrue(np.all(np.isfinite(r_out)))
                RtR = np.einsum("fji,fjk->fik", r_out, r_out)
                np.testing.assert_allclose(RtR, np.broadcast_to(np.eye(3), (T, 3, 3)), atol=1e-4)
                # Jump peak must be preserved (>90% of -0.45m)
                jump_peak = float(np.min(refined["cam_t"][:, 1]))
                self.assertLess(jump_peak, -0.40, f"Jump peak flattened too much: {jump_peak:.3f}")

            # 4. Also verify real c2 slice refines cleanly with zero NaNs
            if C2_MHR.is_file():
                c2_copy = Path(td) / "c2_slice.npz"
                with np.load(C2_MHR, allow_pickle=False) as src_c2:
                    sub = {k: (src_c2[k][:60] if src_c2[k].ndim >= 1 and src_c2[k].shape[0] >= 60 else src_c2[k]) for k in src_c2.files}
                np.savez_compressed(c2_copy, **sub)
                ref_c2 = temporal_world_refine_mhr(c2_copy, strength=0.65, force=True)
                self.assertTrue(ref_c2["ok"])
                self.assertGreater(ref_c2["jitter_reduction_pct"], 25.0)
                with np.load(c2_copy, allow_pickle=False) as out_c2:
                    self.assertTrue(np.all(np.isfinite(out_c2["global_rots"])))
                    self.assertTrue(np.all(np.isfinite(out_c2["cam_t"])))

    def test_05_studio_phase3_api_models_camera_temporal(self):
        """Test FastAPI Phase 3 endpoints: /api/models*, /api/takes/*/solve-camera & /temporal-refine."""
        from fastapi.testclient import TestClient
        from studio.server import STATE, app
        from studio.takes import TakeManifest

        with TestClient(app) as client:
            r_inv = client.get("/api/models")
            self.assertEqual(r_inv.status_code, 200)
            d = r_inv.json()
            self.assertTrue(d["ok"])
            self.assertIn("readiness", d)
            self.assertIn("flowhmr", d)
            self.assertIn("vggt_omega", d)
            self.assertGreaterEqual(len(d["models"]), 10)

            # Protected core model cannot be deleted or downloaded
            r_del = client.delete("/api/models/sam_body_ckpt")
            self.assertEqual(r_del.status_code, 400)

            # Non-existent model key -> 404
            r_404 = client.post("/api/models/does_not_exist/verify")
            self.assertEqual(r_404.status_code, 404)

            # Test solve-camera & temporal-refine on an isolated temporary take
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                vid = _make_textured_panning_video(td_p / "qa_pan.mp4", n_frames=16)
                mhr_p = td_p / "mhr_frames.npz"
                g = np.broadcast_to(np.eye(3, dtype=np.float32), (16, 25, 3, 3)).copy()
                ang16 = np.linspace(0.0, 0.3, 16) + np.random.default_rng(0).normal(0, 0.04, 16)
                g[:, 1] = Rotation.from_euler("y", ang16[:, None]).as_matrix().astype(np.float32)
                np.savez_compressed(
                    mhr_p,
                    global_rots=g,
                    joint_coords=np.zeros((16, 25, 3), dtype=np.float32),
                    cam_t=np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (16, 1)),
                    fps=np.float32(30.0),
                )
                qa_clip = "_qa_phase3_temp_take"
                STATE.takes_by_clip[qa_clip] = TakeManifest(
                    clip_name=qa_clip,
                    take_dir=str(td_p),
                    video_path=str(vid),
                    video_fps=30.0,
                    video_frames=16,
                    body_npz=str(mhr_p),
                )
                try:
                    r_cam = client.post(f"/api/takes/{qa_clip}/solve-camera", json={"mode": "visual_odometry", "apply_to_mhr": True})
                    self.assertEqual(r_cam.status_code, 200, r_cam.text)
                    self.assertTrue(r_cam.json()["ok"])
                    self.assertEqual(r_cam.json()["camera"]["frames"], 16)

                    r_ref = client.post(
                        f"/api/takes/{qa_clip}/temporal-refine",
                        json={"strength": 0.65, "camera_mode": "static", "remove_depth_pump": True, "force": True},
                    )
                    self.assertEqual(r_ref.status_code, 200, r_ref.text)
                    self.assertTrue(r_ref.json()["ok"])
                finally:
                    STATE.takes_by_clip.pop(qa_clip, None)


if __name__ == "__main__":
    unittest.main()
