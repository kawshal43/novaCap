"""Phase 5: Body Pipeline Modules, Edge Cases, Security & Bug Regression Tests.

Tests every body mocap post-processing module (`bvh_writer`, `tracking_repair`,
`body_depth_denoise`, `head_rotation_denoise`, `camera_level`, `foot_grounding`,
`footskate_cleanup`, `body_grounding`, `cropped_limbs`, `people_place`,
`ort_backend`, `video_colour`, `capture_camera`), packaging integrity,
FastAPI lifecycle/deprecation cleanliness, and regression checks for all
discovered bugs across the Nova Cap codebase.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAKES_DIR = ROOT / "studio_takes"
C2_DIR = TAKES_DIR / "c2"
C2_MHR = C2_DIR / "mhr_frames.npz"
C2_FACE = C2_DIR / "face_frames.npz"
FACE_ONLY_NPZ = TAKES_DIR / "VID_20261202_011345_face" / "face_frames.npz"


class TestBodyPipelineModules(unittest.TestCase):
    def test_bvh_writer_and_studio_parser_roundtrip(self):
        from pipeline.bvh_writer import write_bvh
        from studio.skeleton_data import parse_bvh_3d

        names = ["Hips", "Spine", "Head", "LeftUpLeg", "LeftLeg", "LeftFoot"]
        parents = [-1, 0, 1, 0, 3, 4]
        offsets = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            [0.0, 35.0, 0.0],
            [10.0, -5.0, 0.0],
            [0.0, -40.0, 0.0],
            [0.0, -40.0, 0.0],
        ], dtype=np.float64)
        n_frames = 30
        local_rots = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, len(names), 3, 3)).copy()
        # Add smooth head nod & forward root locomotion
        t = np.linspace(0, 2 * np.pi, n_frames)
        for f in range(n_frames):
            a = 0.25 * np.sin(t[f])
            ca, sa = np.cos(a), np.sin(a)
            local_rots[f, 2] = [[1, 0, 0], [0, ca, -sa], [0, sa, ca]]
        root_pos = np.zeros((n_frames, 3), dtype=np.float64)
        root_pos[:, 1] = 90.0
        root_pos[:, 2] = np.linspace(0.0, 50.0, n_frames)

        with tempfile.TemporaryDirectory() as td:
            bvh_p = os.path.join(td, "synth.bvh")
            write_bvh(bvh_p, parents, offsets, names, local_rots, root_pos, fps=30.0)
            self.assertTrue(os.path.isfile(bvh_p))
            parsed = parse_bvh_3d(bvh_p)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["total_frames"], n_frames)
            joint_names = [j["name"] for j in parsed["joints"]]
            for nm in names:
                self.assertIn(nm, joint_names)
            pts = np.asarray(parsed["positions"], dtype=np.float64)
            self.assertEqual(pts.shape[0], n_frames)
            self.assertTrue(np.isfinite(pts).all(), "Parsed BVH contains NaN/Inf")
            # Root moved forward along Z by ~0.50 m
            z_span = float(pts[-1, 0, 2] - pts[0, 0, 2])
            self.assertGreater(abs(z_span), 0.35)

    def test_camera_level_and_head_rotation_denoise(self):
        from pipeline import camera_level, head_rotation_denoise

        self.assertIsNone(camera_level.resolve_correction(0.0, 0.0))
        R = camera_level.resolve_correction(12.5, -7.0)
        self.assertEqual(R.shape, (3, 3))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=10)

        N, J = 60, 4
        names = ["Hips", "Spine", "Neck", "Head"]
        parents = [-1, 0, 1, 2]
        gr = np.broadcast_to(np.eye(3), (N, J, 3, 3)).copy()
        jc = np.zeros((N, J, 3), dtype=np.float64)
        cam_t = np.zeros((N, 3), dtype=np.float64)
        gr2, _, _ = camera_level.apply_correction(gr, jc, cam_t, R)
        np.testing.assert_allclose(gr2[0, 0], R, atol=1e-12)

        # Inject 1.5-deg high-freq head wobble at 6 Hz (should be damped by head denoise)
        local_rots = np.broadcast_to(np.eye(3, dtype=np.float64), (N, J, 3, 3)).copy()
        fps = 24.0
        for f in range(N):
            a = np.radians(1.5) * ((-1.0) ** f)
            ca, sa = np.cos(a), np.sin(a)
            local_rots[f, 3] = [[1, 0, 0], [0, ca, -sa], [0, sa, ca]]

        # Raw RMS head pitch angle
        raw_pitch = np.abs(np.arctan2(local_rots[:, 3, 2, 1], local_rots[:, 3, 1, 1]))
        denoised = local_rots.copy()
        head_rotation_denoise.apply_head_rotation_denoise(
            denoised, names, parents, fps=fps, nod_deg=2.5, turn_deg=2.5, tilt_deg=2.5
        )
        self.assertTrue(np.isfinite(denoised).all())
        den_pitch = np.abs(np.arctan2(denoised[:, 3, 2, 1], denoised[:, 3, 1, 1]))
        self.assertLess(
            float(den_pitch[5:-5].mean()),
            float(raw_pitch[5:-5].mean()) * 0.5,
            "Head denoise failed to attenuate 1.5-deg high-freq wobble",
        )

        # Short clip (3 frames) must never crash
        short = local_rots[:3].copy()
        head_rotation_denoise.apply_head_rotation_denoise(
            short, names, parents, fps=fps, nod_deg=2.5, turn_deg=2.5, tilt_deg=2.5
        )
        self.assertTrue(np.isfinite(short).all())

    def test_tracking_repair_with_glitch_and_nan_regression(self):
        """Regression test for BUG #7: a single NaN frame must NOT blind limb-length detection!"""
        from pipeline.tracking_repair import clean_tracking_failures

        N, J = 40, 4
        parents = [-1, 0, 1, 2]
        R0 = np.broadcast_to(np.eye(3, dtype=np.float64), (J, 3, 3)).copy()
        # Non-rest pose (45 deg rotation) so rest-collapse is measurable
        ang = np.radians(45.0)
        R_pose = np.array([
            [1, 0, 0],
            [0, np.cos(ang), -np.sin(ang)],
            [0, np.sin(ang), np.cos(ang)],
        ], dtype=np.float64)
        gr = np.broadcast_to(R_pose, (N, J, 3, 3)).copy()
        jc = np.zeros((N, J, 3), dtype=np.float64)
        for j in range(1, J):
            jc[:, j, 1] = j * 0.4

        # Inject BOTH a NaN dropout at frame 10 AND a massive limb-length spike at frame 25
        jc[10, 2, 1] = np.nan
        jc[25, 2, 1] = 2.5  # 6x bone length explosion!

        gr_clean, jc_clean, runs = clean_tracking_failures(gr, jc, parents, R0)
        self.assertTrue(np.isfinite(gr_clean).all(), "Repaired global_rots still has NaN!")
        self.assertTrue(np.isfinite(jc_clean).all(), "Repaired joint_coords still has NaN!")
        flagged = {f for a, b in runs for f in range(a, b)}
        self.assertIn(10, flagged, "NaN frame 10 was not flagged")
        self.assertIn(25, flagged, "BUG #7: NaN frame blinded limb-anomaly detection on frame 25!")
        self.assertAlmostEqual(float(jc_clean[25, 2, 1]), 0.8, places=3)

    def test_cropped_limbs_edge_cases(self):
        from pipeline import cropped_limbs

        # 20 frames, 5 keypoints; joint 3 leaves frame for frames 6..12 (margin is 20px, so -50 is cleanly outside)
        kp = np.full((20, 5, 2), 500.0, dtype=np.float64)
        kp[6:13, 3, 0] = -50.0  # outside left border
        inside = cropped_limbs.keypoints_inside(kp, (1000, 1000), margin_frac=0.02)
        self.assertTrue(bool(inside[0, 3]))
        self.assertFalse(bool(inside[8, 3]))

        runs = cropped_limbs.held_runs(~inside[:, 3], delay_frames=2, release_frames=2)
        self.assertGreaterEqual(len(runs), 1)
        held = np.zeros(20, dtype=bool)
        for a, b in runs:
            held[a:b] = True
        self.assertTrue(bool(held[9]))
        self.assertFalse(bool(held[0]))

        w = cropped_limbs.mask_weights(held)
        self.assertEqual(w.shape, (20,))
        self.assertTrue(np.isfinite(w).all())

        # Edge cases: 1-frame clip, all-false, all-true
        for mask in (np.array([False]), np.array([True]), np.zeros(10, dtype=bool), np.ones(10, dtype=bool)):
            hw = cropped_limbs.mask_weights(mask)
            self.assertEqual(len(hw), len(mask))
            self.assertTrue(np.isfinite(hw).all())

    def test_foot_grounding_and_body_grounding_on_real_c2_slice(self):
        if not C2_MHR.is_file():
            self.skipTest("c2 mhr_frames.npz not present")
        from pipeline import foot_grounding, body_grounding

        d = np.load(str(C2_MHR), allow_pickle=False)
        N = min(180, len(d["joint_coords"]))
        jc = d["joint_coords"][:N].astype(np.float64)
        tr = d["cam_t"][:N].astype(np.float64)
        fps = float(d["fps"]) if "fps" in d else 30.0
        d.close()

        thresh = foot_grounding.sensitivity_to_thresholds(0.5, fps)
        self.assertIsNotNone(thresh)

        stances = foot_grounding.detect_stances_per_foot(jc, tr, fps=fps, sensitivity=0.5)
        self.assertIsNotNone(stances)

        y_corr = foot_grounding.compute_per_stance_correction(jc, tr, fps=fps, sensitivity=0.5)
        self.assertEqual(len(y_corr), N)
        self.assertTrue(np.isfinite(y_corr).all())

        # Body grounding on synthetic lying-down/kneeling world_pos that dips below floor
        names = ["Hips", "Spine", "Spine3", "Head", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"]
        wp = np.zeros((30, len(names), 3), dtype=np.float64)
        # Lying posture: torso horizontal (Spine3 - Hips along Z) so posture gate engages!
        wp[:, :, 1] = 0.20
        wp[:, 2, 2] = 0.50  # Spine3 horizontal from Hips
        wp[10:20, 0, 1] = -0.15  # Hips dipped below floor!
        bg_corr = body_grounding.compute_body_grounding_correction(
            wp, names, fps=30.0, catch_distance=0.35, floor_y=0.0
        )
        if isinstance(bg_corr, tuple):
            bg_corr = bg_corr[0]
        self.assertEqual(len(bg_corr), 30)
        self.assertTrue(np.isfinite(bg_corr).all())
        self.assertGreater(float(bg_corr[15]), 0.05, "Body grounding failed to lift sub-floor joint")

    def test_ort_backend_and_video_colour_and_people_place(self):
        from pipeline import ort_backend, video_colour, people_place

        provs = ort_backend.select_providers("auto")
        self.assertIsInstance(provs, list)
        self.assertGreaterEqual(len(provs), 1)
        desc = ort_backend.describe_ep(provs[0])
        self.assertIsInstance(desc, str)

        # Video colour matrices (BT.709, BT.601, unknown)
        for code in (1, 5, 6, 9, 999):
            fix = video_colour.correction_for_code(code)
            frame = np.full((16, 16, 3), 128, dtype=np.uint8)
            out = video_colour.apply_fix(frame, fix)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)

        # people_place with empty observations returns None cleanly
        res_empty = people_place.place([], start=[])
        self.assertIsNone(res_empty)


class TestBugRegressionsAndPackaging(unittest.TestCase):
    def test_bug1_no_false_tongue_on_small_fullbody_faces(self):
        """BUG #1 Regression: pixel-based tongueOut must stay inactive on tiny/distant faces (<70px)."""
        from pipeline.face_refine import apply_face_refine, MOUTH_STATS_N_V3
        from pipeline.face_export import load_face_data

        if C2_FACE.is_file():
            # c2 has 22px interocular distance; must report 0 false tongueOut frames!
            fd = load_face_data(str(C2_FACE))
            rep = apply_face_refine(fd)
            t_info = rep.get("tongue", {})
            active = t_info.get("active_frames", 0) if isinstance(t_info, dict) else 0
            self.assertEqual(active, 0, f"BUG #1: c2 (22px face) triggered {active} false tongueOut frames!")

        # Synthetic 55px face with bright red/pink mouth box pixels (would fool old unguarded threshold)
        N = 20
        lms = np.zeros((N, 478, 3), dtype=np.float32)
        lms[:, 33] = [0.40, 0.50, 0.0]
        lms[:, 263] = [0.455, 0.50, 0.0]  # 0.055 * 1000 = 55px (< 70px threshold!)
        lms[:, 13] = [0.427, 0.56, 0.0]
        lms[:, 14] = [0.427, 0.59, 0.0]
        bs_names = ["jawOpen", "tongueOut", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight"]
        bs = np.zeros((N, len(bs_names)), dtype=np.float64)
        mouth_stats = np.zeros((N, MOUTH_STATS_N_V3), dtype=np.float64)
        mouth_stats[:, 0] = 55.0   # io_px = 55px (< 70px!)
        mouth_stats[:, 1] = 200.0
        mouth_stats[:, 2] = 140.0  # skin_v
        mouth_stats[:, 3] = 70.0   # skin_s
        mouth_stats[:, 15] = 90.0  # lip_s
        mouth_stats[:, 212] = 150.0  # mid area
        mouth_stats[:, 213 + 5 * 8 + 3] = 1.0  # saturated lit flesh bin in mid hist
        mouth_stats[:, 83 + 5 * 8 + 3] = 1.0   # saturated lit flesh bin in central hist
        fd_small = {
            "blendshapes": bs,
            "blendshape_names": list(bs_names),
            "bs_name_to_idx": {n: i for i, n in enumerate(bs_names)},
            "landmarks": lms,
            "detected": np.ones(N, dtype=bool),
            "fps": 30.0,
            "frame_size": np.array([1000, 1000], dtype=np.int32),
            "mouth_stats": mouth_stats,
        }
        rep = apply_face_refine(fd_small)
        t_col = bs_names.index("tongueOut")
        self.assertEqual(float(fd_small["blendshapes"][:, t_col].max()), 0.0, "BUG #1: 55px face leaked tongueOut!")

    def test_bug2_no_nan_passthrough_on_small_face_blend(self):
        """BUG #2 Regression: NaN in input MediaPipe blendshapes must never leak when reliability < 1.0."""
        from pipeline.face_refine import apply_face_refine

        N = 15
        lms = np.zeros((N, 478, 3), dtype=np.float32)
        lms[:, 33] = [0.40, 0.50, 0.0]
        lms[:, 263] = [0.43, 0.50, 0.0]  # 30px -> reliability = 0.0
        bs_names = ["jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmileLeft", "mouthSmileRight"]
        bs = np.zeros((N, len(bs_names)), dtype=np.float64)
        bs[5, 0] = np.nan
        bs[7, 1] = np.inf
        fd = {
            "blendshapes": bs,
            "blendshape_names": list(bs_names),
            "bs_name_to_idx": {n: i for i, n in enumerate(bs_names)},
            "landmarks": lms,
            "detected": np.ones(N, dtype=bool),
            "fps": 30.0,
            "frame_size": np.array([1000, 1000], dtype=np.int32),
        }
        apply_face_refine(fd)
        self.assertTrue(
            np.isfinite(fd["blendshapes"]).all(),
            "BUG #2: NaN/Inf leaked through apply_face_refine on small face!",
        )

    def test_bug3_studio_server_zero_deprecation_warnings(self):
        """BUG #3 Regression: importing studio.server must emit zero FastAPI on_event DeprecationWarnings."""
        code = (
            "import warnings\n"
            "with warnings.catch_warnings(record=True) as w:\n"
            "    warnings.simplefilter('always', DeprecationWarning)\n"
            "    import studio.server\n"
            "    deps = [str(x.message) for x in w if 'on_event' in str(x.message)]\n"
            "    assert not deps, f'FastAPI on_event DeprecationWarning still emitted: {deps}'\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"BUG #3 failed:\n{proc.stdout}\n{proc.stderr}")

    def test_bug6_app_js_has_stale_skeleton_race_guard(self):
        """BUG #6 Regression: loadTakeSkeleton in app.js must discard stale responses after take switch."""
        js = (ROOT / "studio" / "web" / "app.js").read_text(encoding="utf-8")
        idx = js.find("async function loadTakeSkeleton(clipName)")
        self.assertGreater(idx, 0)
        body = js[idx : idx + 600]
        self.assertIn(
            "clip_name !== clipName",
            body,
            "BUG #6: loadTakeSkeleton missing stale-take race-condition guard!",
        )

    def test_packaging_zips_integrity_and_sync(self):
        """Both novacap.zip and novacap_bridge.zip must be valid, in-sync, and exclude tests/."""
        bridge_zip = ROOT / "novacap_bridge.zip"
        self.assertTrue(bridge_zip.is_file(), "novacap_bridge.zip missing")
        with zipfile.ZipFile(bridge_zip, "r") as zf:
            self.assertIsNone(zf.testzip(), "novacap_bridge.zip CRC error")
            self.assertEqual(
                zf.read("__init__.py"),
                (ROOT / "bridge" / "__init__.py").read_bytes(),
                "novacap_bridge.zip __init__.py out of sync with bridge/__init__.py",
            )
            self.assertEqual(
                zf.read("blender_manifest.toml"),
                (ROOT / "bridge" / "blender_manifest.toml").read_bytes(),
                "novacap_bridge.zip manifest out of sync with bridge/blender_manifest.toml",
            )

        main_zip = ROOT / "novacap.zip"
        self.assertTrue(main_zip.is_file(), "novacap.zip missing")
        with zipfile.ZipFile(main_zip, "r") as zf:
            self.assertIsNone(zf.testzip(), "novacap.zip CRC error")
            names = zf.namelist()
            bad_tests = [n for n in names if n.startswith("tests/") or "/tests/" in n]
            self.assertEqual(bad_tests, [], f"tests/ leaked into novacap.zip: {bad_tests[:5]}")

    def test_lossless_bf16_gpu_speedup_contracts(self):
        """v3.11.2: GPU env enables BF16+FlashAttn2, shared CUDA Graph pools & MoGe CPU offload."""
        from studio.runner import build_subprocess_env
        import save_mhr_data as smd
        import torch

        gpu_env = build_subprocess_env(backend="GPU", speed_preset="quality")
        self.assertEqual(gpu_env["NOVACAP_BF16_FAST"], "1")
        self.assertEqual(gpu_env["LAYER_DTYPE"], "bf16")
        self.assertEqual(gpu_env["NOVACAP_BACKBONE_GRAPH"], "0")
        self.assertEqual(gpu_env["MHR_USE_CUDA_GRAPH"], "1")

        cpu_env = build_subprocess_env(backend="CPU", speed_preset="quality")
        self.assertEqual(cpu_env["NOVACAP_BF16_FAST"], "0")
        self.assertEqual(cpu_env["LAYER_DTYPE"], "fp32")

        # Shared pool & headroom guard exist on _CudaGraphBackbone
        dummy_bb = torch.nn.Identity()
        wrapped = smd._CudaGraphBackbone(dummy_bb)
        self.assertTrue(hasattr(wrapped, "_pool"))
        self.assertGreaterEqual(wrapped._MIN_FREE_VRAM_BYTES, int(1.0 * (1024 ** 3)))

        # _set_fov_device safely handles CPU offload / restore on a mock nn.Module
        class _MockFE:
            def __init__(self):
                self.use_trt = False
                self.device = "cpu"
                self.fov_estimator = torch.nn.Linear(4, 4)

        class _MockEst:
            fov_estimator = _MockFE()

        smd._set_fov_device(_MockEst(), "cpu")  # no-op when already on cpu

        # Verify Dinov3Backbone.enable_bf16_fast and promptable_decoder FP32 head guard exist in source
        dinov3_src = (
            ROOT / "models" / "fast-sam-3d-body" / "sam_3d_body" / "models" / "backbones" / "dinov3.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def enable_bf16_fast", dinov3_src)
        self.assertIn("torch.bfloat16", dinov3_src)

        dec_src = (
            ROOT / "models" / "fast-sam-3d-body" / "sam_3d_body" / "models" / "decoders" / "promptable_decoder.py"
        ).read_text(encoding="utf-8")
        self.assertIn("enabled=False", dec_src)

        mhr_src = (
            ROOT / "models" / "fast-sam-3d-body" / "sam_3d_body" / "models" / "heads" / "mhr_head.py"
        ).read_text(encoding="utf-8")
        self.assertIn("_get_shared_mhr_graph_pool", mhr_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
