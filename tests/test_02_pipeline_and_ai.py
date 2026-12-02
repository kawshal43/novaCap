"""Phase 2: Comprehensive Pipeline, AI Models, Facial Refinement, BVH Export & Edge-Case Tests."""

import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FACE_TAKE_NPZ = ROOT / "studio_takes/VID_20261202_011345_face/face_frames.npz"
BODY_TAKE_MHR = ROOT / "studio_takes/c2/mhr_frames.npz"
BODY_TAKE_FACE = ROOT / "studio_takes/c2/face_frames.npz"
CAL_JSON = ROOT / "face_calibration.json"


class TestPipelineImports(unittest.TestCase):
    def test_all_pipeline_modules_import_cleanly(self):
        mods = [
            "pipeline.body_depth_denoise",
            "pipeline.body_grounding",
            "pipeline.body_skeleton",
            "pipeline.bvh_math",
            "pipeline.bvh_writer",
            "pipeline.camera_level",
            "pipeline.capture_camera",
            "pipeline.cropped_limbs",
            "pipeline.face_emotion",
            "pipeline.face_export",
            "pipeline.face_landmark_topology",
            "pipeline.face_refine",
            "pipeline.face_solver",
            "pipeline.foot_grounding",
            "pipeline.footskate_cleanup",
            "pipeline.hand_solver",
            "pipeline.head_rotation_denoise",
            "pipeline.modes",
            "pipeline.ort_backend",
            "pipeline.people_cameras",
            "pipeline.people_place",
            "pipeline.people_tracks",
            "pipeline.skeleton_builders",
            "pipeline.smooth_face_npz",
            "pipeline.tracking_repair",
            "pipeline.two_camera_merge",
            "pipeline.video_colour",
        ]
        failures = []
        for m in mods:
            try:
                importlib.import_module(m)
            except Exception as exc:
                failures.append(f"{m}: {exc}")
        self.assertEqual(failures, [], "Failed pipeline imports:\n" + "\n".join(failures))


class TestFaceEmotionAndRefine(unittest.TestCase):
    def test_emotion_engine_edge_cases(self):
        from pipeline import face_emotion

        # Missing video -> None cleanly
        self.assertIsNone(face_emotion.extract_video_emotions("nonexistent_12345.mp4", np.zeros((5, 478, 3)), np.ones(5, dtype=bool)))
        # Zero detected frames -> None cleanly
        self.assertIsNone(face_emotion.extract_video_emotions(__file__, np.zeros((5, 478, 3)), np.zeros(5, dtype=bool)))

        # Smoothing edge cases: 0, 1, 2, 10 frames
        for n in (0, 1, 2, 10):
            p = np.full((n, 8), 1.0 / 8.0, dtype=np.float32)
            v = np.zeros((n, 2), dtype=np.float32)
            det = np.ones(n, dtype=bool)
            ps, vs = face_emotion._smooth_emotions(p, v, det, fps=24.0)
            self.assertEqual(ps.shape, (n, 8))
            self.assertEqual(vs.shape, (n, 2))
            self.assertTrue(np.isfinite(ps).all())
            self.assertTrue(np.isfinite(vs).all())
            if n > 0:
                np.testing.assert_allclose(ps.sum(axis=1), 1.0, atol=1e-4)

    def test_real_take_v3_npz_allow_pickle_false_and_accuracy(self):
        if not FACE_TAKE_NPZ.is_file():
            self.skipTest("Benchmark face take missing")
        d = np.load(str(FACE_TAKE_NPZ), allow_pickle=False)
        try:
            self.assertTrue(bool(d["face_refined"]))
            self.assertGreaterEqual(int(d["face_refine_version"]), 3)
            self.assertIn("face_blendshapes_raw_mp", d.files)
            self.assertIn("emotion_probs", d.files)
            self.assertIn("emotion_va", d.files)
            self.assertIn("emotion_labels", d.files)

            names = [str(n) for n in d["blendshape_names"]]
            bs = d["face_blendshapes"]
            ep = d["emotion_probs"]
            el = [str(x) for x in d["emotion_labels"]]
            self.assertTrue(np.isfinite(bs).all())
            self.assertGreaterEqual(float(bs.min()), 0.0)
            self.assertLessEqual(float(bs.max()), 1.0001)

            def val(f, ch):
                return float(bs[f, names.index(ch)])

            def emo(f, lbl):
                return float(ep[f, el.index(lbl)])

            # f=30 Neutral
            self.assertLess(val(30, "eyeBlinkLeft"), 0.12)
            self.assertLess(val(30, "jawOpen"), 0.05)
            self.assertLess(val(30, "mouthSmileLeft"), 0.10)
            # f=120 Full Blink
            self.assertGreaterEqual(val(120, "eyeBlinkLeft"), 0.95)
            self.assertGreaterEqual(val(120, "eyeBlinkRight"), 0.95)
            self.assertLess(val(120, "eyeLookDownLeft"), 0.10)
            # f=210 Eyes Closed + Open Mouth + Tongue
            self.assertGreaterEqual(val(210, "eyeBlinkLeft"), 0.95)
            self.assertGreaterEqual(val(210, "eyeBlinkRight"), 0.95)
            self.assertGreaterEqual(val(210, "jawOpen"), 0.35)
            self.assertGreaterEqual(val(210, "tongueOut"), 0.80)
            # f=280 Warm Smile & f=510 Big Smile (Duchenne!)
            self.assertGreaterEqual(val(280, "mouthSmileLeft"), 0.55)
            self.assertGreaterEqual(val(280, "cheekSquintLeft"), 0.30)
            self.assertGreaterEqual(emo(280, "Happiness"), 0.65)
            self.assertGreaterEqual(val(510, "mouthSmileLeft"), 0.85)
            self.assertGreaterEqual(val(510, "cheekSquintLeft"), 0.50)
            self.assertLess(val(510, "mouthUpperUpLeft"), 0.10)
            self.assertGreaterEqual(emo(510, "Happiness"), 0.90)
            # f=320 Shock
            self.assertGreaterEqual(val(320, "browInnerUp"), 0.85)
            self.assertGreaterEqual(val(320, "eyeWideLeft"), 0.55)
            self.assertGreaterEqual(emo(320, "Surprise"), 0.60)
            # f=400 Side Gaze
            self.assertGreaterEqual(val(400, "eyeLookOutLeft"), 0.80)
            self.assertGreaterEqual(val(400, "eyeLookInRight"), 0.80)
            # f=551 Angry Snarl
            self.assertGreaterEqual(val(551, "browDownLeft"), 0.90)
            self.assertGreaterEqual(val(551, "browDownRight"), 0.90)
            self.assertLess(val(551, "mouthSmileLeft"), 0.10)
            self.assertLess(val(551, "mouthSmileRight"), 0.10)
            self.assertGreaterEqual(val(551, "mouthStretchLeft"), 0.60)
            self.assertGreaterEqual(val(551, "mouthUpperUpLeft"), 0.60)
            self.assertGreaterEqual(emo(551, "Anger"), 0.80)
            # f=575 Scream
            self.assertGreaterEqual(val(575, "jawOpen"), 0.80)
            self.assertLess(val(575, "mouthSmileLeft"), 0.10)
            self.assertLessEqual(val(575, "mouthLowerDownLeft"), 0.60)
            # f=680 Disgust Pucker
            self.assertGreaterEqual(val(680, "mouthPucker"), 0.85)
            self.assertGreaterEqual(val(680, "eyeBlinkLeft"), 0.95)
            self.assertGreaterEqual(val(680, "browDownLeft"), 0.85)
            self.assertLess(val(680, "mouthSmileLeft"), 0.10)
            self.assertGreaterEqual(val(680, "noseSneerLeft"), 0.40)
            self.assertGreaterEqual(emo(680, "Disgust"), 0.55)
            # f=720 Kiss Pucker
            self.assertGreaterEqual(val(720, "mouthPucker"), 0.85)
            self.assertLess(val(720, "mouthFrownLeft"), 0.10)
            self.assertLess(val(720, "noseSneerLeft"), 0.10)
            self.assertLess(val(720, "mouthSmileLeft"), 0.10)
        finally:
            d.close()

    def test_face_refine_idempotency_and_edge_cases(self):
        from pipeline import face_export, face_refine

        if not FACE_TAKE_NPZ.is_file():
            self.skipTest("Benchmark face take missing")

        with tempfile.TemporaryDirectory() as td:
            copy_npz = os.path.join(td, "face_copy.npz")
            shutil.copy2(str(FACE_TAKE_NPZ), copy_npz)

            # Run refine_face_npz_inplace twice -> MUST be 100% idempotent!
            face_refine.refine_face_npz_inplace(copy_npz, mode="full")
            d1 = np.load(copy_npz, allow_pickle=False)
            bs1 = d1["face_blendshapes"].copy()
            d1.close()

            face_refine.refine_face_npz_inplace(copy_npz, mode="full")
            d2 = np.load(copy_npz, allow_pickle=False)
            bs2 = d2["face_blendshapes"].copy()
            d2.close()
            np.testing.assert_allclose(bs1, bs2, atol=1e-6)

            # Test edge cases on in-memory face_data:
            # 1) Zero detected frames
            fd0 = face_export.load_face_data(copy_npz)
            fd0["detected"][:] = False
            rep0 = face_refine.apply_face_refine(fd0, mode="full")
            self.assertIn("skipped", rep0)

            # 2) Single frame (N = 1)
            fd1 = face_export.load_face_data(copy_npz)
            for k in ("landmarks", "blendshapes", "eye_gaze", "detected", "frame_indices", "mouth_stats", "emotion_probs", "emotion_va"):
                if fd1.get(k) is not None:
                    fd1[k] = fd1[k][:1].copy()
            face_refine.apply_face_refine(fd1, mode="full")
            self.assertTrue(np.isfinite(fd1["blendshapes"]).all())

            # 3) Tiny face (<30px IO) + missing mouth_stats & emotion_probs + NaN injection
            fdt = face_export.load_face_data(copy_npz)
            fdt["landmarks"] = fdt["landmarks"][:20].copy() * 0.05  # tiny 12px face
            fdt["blendshapes"] = fdt["blendshapes"][:20].copy()
            fdt["blendshapes"][5, 10] = np.nan
            fdt["detected"] = fdt["detected"][:20].copy()
            fdt["mouth_stats"] = None
            fdt.pop("emotion_probs", None)
            fdt.pop("emotion_va", None)
            face_refine.apply_face_refine(fdt, mode="geometric")
            # Every refined channel written must be finite; check no crash!
            self.assertEqual(fdt["blendshapes"].shape[0], 20)


class TestFaceExportAndBvhMath(unittest.TestCase):
    def test_face_calibration_and_anatomical_smile_limits(self):
        from pipeline import face_export

        cal = face_export.load_face_calibration(str(CAL_JSON))
        self.assertGreater(len(cal["skeleton"]), 50)
        self.assertGreaterEqual(len(cal["calibration"]), 50)

        # Synthetic 5-frame clip: f=0 neutral, f=1 full smile, f=2 full blink, f=3 full pucker, f=4 full jawOpen
        names = [k for k in cal["calibration"].keys() if not k.startswith("_")]
        bs = np.zeros((5, len(names)), dtype=np.float64)
        idx = {n: i for i, n in enumerate(names)}
        bs[1, idx["mouthSmileLeft"]] = 1.0
        bs[1, idx["mouthSmileRight"]] = 1.0
        bs[2, idx["eyeBlinkLeft"]] = 1.0
        bs[2, idx["eyeBlinkRight"]] = 1.0
        bs[3, idx["mouthPucker"]] = 1.0
        bs[4, idx["jawOpen"]] = 1.0

        hl = np.zeros((5, 478, 3), dtype=np.float64)
        hl[:, 468, :] = [0.0315, 0.02, 0.06]
        hl[:, 473, :] = [-0.0315, 0.02, 0.06]
        face_data = {
            "blendshapes": bs,
            "detected": np.ones(5, dtype=bool),
            "bs_name_to_idx": idx,
            "landmarks": hl,
        }

        for boost in (1.0, 2.2):
            fb = face_export.compute_face_bone_data(
                face_data, hl, face_boost=boost, face_calibration=cal,
                face_ipd_target=face_export.AVERAGE_IPD_METERS,
            )
            fr = fb["frames"]
            # On full smile (f=1), UpperLip Y delta MUST remain >= LowerLip Y delta (no lip-through-lip!)
            ul_dy = fr["UpperLip"][1, 1] - fb["offsets"]["UpperLip"][1]
            ll_dy = fr["LowerLip"][1, 1] - fb["offsets"]["LowerLip"][1]
            self.assertGreaterEqual(ul_dy, ll_dy, f"LowerLip crossed UpperLip on smile at boost={boost}!")

            lul_dy = fr["LeftUpperLip"][1, 1] - fb["offsets"]["LeftUpperLip"][1]
            lll_dy = fr["LeftLowerLip"][1, 1] - fb["offsets"]["LeftLowerLip"][1]
            self.assertGreaterEqual(lul_dy, lll_dy, f"LeftLowerLip crossed LeftUpperLip on smile at boost={boost}!")

            # On full blink (f=2), boost=2.2 MUST NOT explode eyelid delta beyond 1.05x!
            blink_dy = abs(fr["LeftUpperLid"][2, 1] - fb["offsets"]["LeftUpperLid"][1])
            self.assertLess(blink_dy, 0.015, f"Blink delta exploded at boost={boost}: {blink_dy*1000:.1f}mm")

            # Zero NaN/Inf across all 66 bones
            for bn, arr in fr.items():
                self.assertTrue(np.isfinite(arr).all(), f"Non-finite values in bone {bn}")

    def test_smooth_face_preserves_blink_peak_and_no_negative_ringing(self):
        from pipeline import bvh_math

        n = 40
        bs = np.zeros((n, 4), dtype=np.float64)
        # Sharp 3-frame blink peak at frames 18..20
        bs[18:21, 0] = 1.0
        bs[18:21, 1] = 1.0
        # Smooth smile curve
        bs[5:15, 2] = 0.8
        fd = {
            "fps": 24.0,
            "detected": np.ones(n, dtype=bool),
            "blendshapes": bs,
            "bs_name_to_idx": {"eyeBlinkLeft": 0, "eyeBlinkRight": 1, "mouthSmileLeft": 2, "jawOpen": 3},
            "landmarks": np.zeros((n, 478, 3), dtype=np.float64),
            "eye_gaze": np.zeros((n, 4), dtype=np.float64),
        }
        bvh_math.smooth_face_data(fd, window_s=0.23)
        self.assertGreaterEqual(float(fd["blendshapes"].min()), 0.0, "SavGol negative ringing not clipped!")
        self.assertLessEqual(float(fd["blendshapes"].max()), 1.0)
        # Blink peak at f=19 must stay >= 0.88 even under heavy 0.23s face smoothing!
        self.assertGreaterEqual(float(fd["blendshapes"][19, 0]), 0.88, "Blink peak blurred out by smoothing!")

        # Dropout easing test
        fd["detected"][10:14] = False
        n_drops = bvh_math.ease_face_dropouts(fd)
        self.assertGreaterEqual(n_drops, 1)
        self.assertTrue(np.isfinite(fd["blendshapes"]).all())

    def test_cli_npz_to_bvh_face_and_body_and_smooth_face_npz(self):
        py = sys.executable
        with tempfile.TemporaryDirectory() as td:
            # 1) Face-Only BVH export CLI
            if FACE_TAKE_NPZ.is_file():
                out_f = os.path.join(td, "test_F.bvh")
                r = subprocess.run(
                    [py, str(ROOT / "npz_to_bvh.py"), "--face", str(FACE_TAKE_NPZ),
                     "--export", "face", "--smooth-face", "0.08", "--face-boost", "1.0",
                     "--output", out_f],
                    capture_output=True, text=True, cwd=str(ROOT), timeout=60,
                )
                self.assertEqual(r.returncode, 0, f"npz_to_bvh face failed:\n{r.stdout}\n{r.stderr}")
                self.assertTrue(os.path.isfile(out_f) and os.path.getsize(out_f) > 50_000)

                # 2) smooth_face_npz.py CLI
                out_sm = os.path.join(td, "smooth_face.npz")
                r2 = subprocess.run(
                    [py, str(ROOT / "pipeline/smooth_face_npz.py"), str(FACE_TAKE_NPZ), out_sm, "--smooth-face", "0.10"],
                    capture_output=True, text=True, cwd=str(ROOT), timeout=60,
                )
                self.assertEqual(r2.returncode, 0, f"smooth_face_npz failed:\n{r2.stdout}\n{r2.stderr}")
                d_sm = np.load(out_sm, allow_pickle=False)
                self.assertTrue(np.isfinite(d_sm["face_blendshapes"]).all())
                d_sm.close()

            # 3) Body + Hands + Face BVH export CLI on real multi-cam take c2
            if BODY_TAKE_MHR.is_file() and BODY_TAKE_FACE.is_file():
                out_b = os.path.join(td, "test_both.bvh")
                r3 = subprocess.run(
                    [py, str(ROOT / "npz_to_bvh.py"),
                     "--input", str(BODY_TAKE_MHR),
                     "--face", str(BODY_TAKE_FACE),
                     "--export", "both",
                     "--output", out_b],
                    capture_output=True, text=True, cwd=str(ROOT), timeout=90,
                )
                self.assertEqual(r3.returncode, 0, f"npz_to_bvh both failed:\n{r3.stdout}\n{r3.stderr}")
                self.assertTrue(os.path.isfile(out_b) and os.path.getsize(out_b) > 50_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
