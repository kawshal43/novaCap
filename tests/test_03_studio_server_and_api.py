"""Phase 3: Live Nova Cap Studio FastAPI Server, API Routes, Takes, Runner, Skeleton & Hybrid Audio Tests."""

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestStudioLiveServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import uvicorn
        from studio.server import app

        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="error")
        cls.server = uvicorn.Server(cls.config)
        cls.server.install_signal_handlers = lambda: None
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        # Wait until /api/health responds
        deadline = time.time() + 15.0
        ready = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{cls.base}/api/health", timeout=1.5) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("Studio FastAPI server failed to boot within 15s")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5.0)

    def _req(self, method: str, path: str, body=None, timeout: float = 15.0):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                ct = resp.headers.get("Content-Type", "")
                parsed = json.loads(raw.decode("utf-8")) if "json" in ct else raw
                return resp.status, dict(resp.headers), parsed
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception:
                parsed = raw
            return e.code, dict(e.headers), parsed

    def test_index_and_static_assets_and_cache_headers(self):
        status, hdrs, body = self._req("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Nova Cap", body)
        cc = hdrs.get("Cache-Control", hdrs.get("cache-control", ""))
        self.assertIn("no-store", cc)

        for asset in (
            "/static/app.js",
            "/static/viewport3d.js",
            "/static/studio.css",
            "/static/assets/preview_character.glb",
            "/static/vendor/three/three.module.min.js",
            "/static/vendor/three/GLTFLoader.js",
        ):
            st, _h, raw = self._req("GET", asset)
            self.assertEqual(st, 200, f"Static asset {asset} failed with {st}")
            self.assertGreater(len(raw), 100)

    def test_health_gpu_settings_presets_jobs_bridge_endpoints(self):
        st, _, data = self._req("GET", "/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(data.get("ok"))

        st, _, gpu = self._req("GET", "/api/gpu")
        self.assertEqual(st, 200)
        self.assertIsInstance(gpu, dict)

        st, _, settings = self._req("GET", "/api/settings")
        self.assertEqual(st, 200)
        self.assertIsInstance(settings, dict)

        st, _, presets = self._req("GET", "/api/presets/rig")
        self.assertEqual(st, 200)
        self.assertIsInstance(presets, (dict, list))

        st, _, jstat = self._req("GET", "/api/jobs/status")
        self.assertEqual(st, 200)
        self.assertIn("running", jstat)

        st, _, bstat = self._req("GET", "/api/bridge/status?port=19879")
        self.assertEqual(st, 200)
        self.assertIn("connected", bstat)

    def test_takes_list_and_skeleton_api_across_all_real_takes(self):
        st, _, takes_res = self._req("GET", "/api/takes")
        self.assertEqual(st, 200)
        takes = takes_res.get("takes", []) if isinstance(takes_res, dict) else takes_res
        self.assertGreater(len(takes), 0, "Expected at least one take in studio_takes/")

        tested_face = False
        tested_body = False
        for t in takes:
            clip = t["clip_name"]
            if not (t.get("bvh_path") or t.get("body_npz") or t.get("face_npz")):
                continue
            st, _, sk = self._req("GET", f"/api/takes/{urllib.parse.quote(clip)}/skeleton", timeout=30.0)
            self.assertEqual(st, 200, f"/skeleton failed for take {clip}: {sk}")

            if clip == "VID_20261202_011345_face":
                tested_face = True
                s3 = sk.get("skeleton_3d")
                fh = sk.get("face_hud")
                self.assertIsNotNone(s3)
                # Respect whether take currently has only face BVH or also body BVH
                if t.get("is_face_only"):
                    self.assertTrue(s3.get("is_face_only"))
                fa = s3.get("face_anim", {})
                self.assertEqual(len(fa.get("surf_bones", [])), 33)
                self.assertGreater(fa.get("src_eye_slit_l", 0), 0.008)
                self.assertIsNotNone(fh)
                self.assertIn("eyeBlinkLeft", fh["keys"])
                self.assertIn("cheekSquintLeft", fh["keys"])
                self.assertIn("emotion_top", fh)
                self.assertEqual(len(fh["emotion_top"]), len(fh["values"]))
                # Always verify the Face-Only BVH artifact itself parses with is_face_only=True
                face_bvh = ROOT / "studio_takes" / clip / f"{clip}_F.bvh"
                if face_bvh.is_file():
                    from studio.skeleton_data import parse_bvh_3d
                    f3 = parse_bvh_3d(str(face_bvh))
                    self.assertTrue(f3 and f3.get("is_face_only"))
            elif sk.get("skeleton_3d") and not sk["skeleton_3d"].get("is_face_only"):
                tested_body = True
                s3 = sk["skeleton_3d"]
                self.assertGreater(s3["total_frames"], 1)
                self.assertGreater(len(s3["joints"]), 20)

        self.assertTrue(tested_face, "Expected to verify face-only take skeleton API")
        self.assertTrue(tested_body, "Expected to verify full-body take skeleton API")

        # Nonexistent take -> 404
        st404, _, _ = self._req("GET", "/api/takes/__nonexistent_take_xyz__/skeleton")
        self.assertEqual(st404, 404)

    def test_queue_lifecycle_add_list_remove(self):
        st, _, takes_res = self._req("GET", "/api/takes")
        takes = takes_res.get("takes", []) if isinstance(takes_res, dict) else takes_res
        clip = takes[0]["clip_name"]

        st, _, q0 = self._req("GET", "/api/queue")
        self.assertEqual(st, 200)

        st, _, added = self._req("POST", "/api/queue/add", {"clip_name": clip, "bvh_only": True})
        self.assertEqual(st, 200, f"Queue add failed: {added}")
        items = added.get("queue", {}).get("items", [])
        self.assertGreater(len(items), 0, f"Expected queue item in {added}")
        item_id = items[-1]["item_id"]

        st, _, rm = self._req("DELETE", f"/api/queue/{item_id}")
        self.assertEqual(st, 200, f"Queue remove failed: {rm}")
        self.assertFalse(any(x["item_id"] == item_id for x in rm.get("queue", {}).get("items", [])))

    def test_media_probe_and_frame_error_handling(self):
        st, _, res = self._req("POST", "/api/media/probe", {"path": "C:/does_not_exist_novacap_999.mp4"})
        self.assertIn(st, (400, 404))

        st, _, res = self._req("GET", "/api/frame?path=C:/does_not_exist_novacap_999.mp4&frame=0")
        self.assertIn(st, (400, 404))

        # Valid video frame & thumb check if benchmark video exists
        vid = r"C:\Users\kawsh\Downloads\VID_20261202_011345.mp4"
        if os.path.isfile(vid):
            q = urllib.parse.urlencode({"path": vid, "frame": 30, "max_w": 320})
            st, hdrs, raw = self._req("GET", f"/api/frame?{q}")
            self.assertEqual(st, 200)
            self.assertTrue(raw[:2] == b"\xff\xd8", "Expected JPEG header from /api/frame")

            st, _, pr = self._req("POST", "/api/media/probe", {"path": vid})
            self.assertEqual(st, 200)
            media = pr.get("media", {})
            self.assertEqual(media.get("width"), 1080)
            self.assertEqual(media.get("height"), 1920)


class TestStudioCoreModules(unittest.TestCase):
    def test_takes_manifest_and_runner_commands(self):
        from studio.takes import TakeManifest, normalize_face_cam, normalize_cameras
        from studio.runner import BvhConfig, build_bvh_command, _build_multiview_layout

        with tempfile.TemporaryDirectory() as td:
            f_npz = os.path.join(td, "face_frames.npz")
            np.savez(f_npz, face_blendshapes=np.zeros((2, 52), dtype=np.float32))
            m = TakeManifest(clip_name="unit_test_face", take_dir=td, face_npz=f_npz)
            m.capture_settings["capture_body"] = False
            m.capture_settings["capture_face"] = True
            m.save()

            loaded = TakeManifest.load(os.path.join(td, "take.json"))
            self.assertEqual(loaded.clip_name, "unit_test_face")
            self.assertTrue(loaded.is_face_only())

            # Build BVH command for face-only mode
            cfg = BvhConfig(export_mode="face", smooth_face=0.08, face_boost=1.0)
            cmd, bvh_path, _cam, stem = build_bvh_command(loaded, cfg)
            self.assertIn("--export", cmd)
            self.assertIn("face", cmd)
            self.assertTrue(str(bvh_path).endswith("_F.bvh"))

            # Multiview grid layout for 1..8 cameras
            for n_cams in (1, 2, 3, 4, 6, 8):
                tiles = [(f"Cam {i}", f"v{i}.mp4", 1920, 1080) for i in range(n_cams)]
                lay = _build_multiview_layout(tiles, fps=30.0)
                self.assertEqual(len(lay["tiles"]), n_cams)
                for t in lay["tiles"]:
                    x, y, w, h = t["rect"]
                    self.assertGreater(w, 0)
                    self.assertGreater(h, 0)
                    self.assertEqual(w % 2, 0)
                    self.assertEqual(h % 2, 0)

            # Normalization helpers on malformed inputs
            fc = normalize_face_cam(None)
            self.assertEqual(fc["mode"], "off")
            cams = normalize_cameras([])
            self.assertEqual(cams, [])

    def test_bridge_client_and_gpu_monitor_and_hybrid_audio(self):
        from studio import bridge_client, gpu_monitor, face_hybrid, audio_sync

        # BridgeClient on unused port returns clean offline response without hanging
        bc = bridge_client.BridgeClient(port=19879)
        ok, st = bc.health(timeout=0.4)
        self.assertFalse(ok)
        self.assertIsInstance(st, dict)

        # find_blender_exe finds Blender 5.2 on this machine
        exe = bridge_client.find_blender_exe()
        self.assertTrue(exe and os.path.isfile(exe), f"Blender executable not found: {exe}")

        # GPU monitor snapshot
        g = gpu_monitor.query_gpu_once()
        self.assertIsNotNone(g)
        self.assertTrue(hasattr(g, "name"))

        # Audio onset & lag detection: 8s multi-transient clip, signal B delayed by 0.25s (6 frames @ 24fps)
        sr = audio_sync.RATE
        dur = 8.0
        n_samp = int(dur * sr)
        t = np.linspace(0, dur, n_samp, endpoint=False)
        sig_a = np.zeros(n_samp, dtype=np.float32)
        rng = np.random.default_rng(42)
        for pulse_t in (0.6, 1.3, 2.2, 3.1, 3.8, 4.9, 5.7, 6.6):
            i0 = int(pulse_t * sr)
            plen = int(0.05 * sr)
            # Broadband clap-like burst across all 3 onset bands (150-3800Hz)
            burst = (
                0.5 * np.sin(2 * np.pi * 350 * t[:plen])
                + 0.5 * np.sin(2 * np.pi * 1100 * t[:plen])
                + 0.4 * rng.standard_normal(plen)
            ) * np.hanning(plen)
            sig_a[i0 : i0 + plen] = burst.astype(np.float32)
        shift = int(0.25 * sr)
        sig_b = np.zeros_like(sig_a)
        sig_b[shift:] = sig_a[:-shift]
        on_a = audio_sync.onsets(sig_a, rate=sr)
        on_b = audio_sync.onsets(sig_b, rate=sr)
        lag = audio_sync.measure_lag(on_a, on_b, fps=24.0)
        self.assertTrue(lag["ok"], f"Audio sync failed: {lag}")
        self.assertEqual(abs(lag["offset_frames"]), 6, f"Audio sync lag mismatch: {lag}")

        # Face hybrid ARKit CSV import round-trip (standard >=10 ARKit columns)
        with tempfile.TemporaryDirectory() as td:
            csv_p = os.path.join(td, "livelink.csv")
            out_npz = os.path.join(td, "csv_face.npz")
            cols = [
                "JawOpen", "EyeBlinkLeft", "EyeBlinkRight", "MouthSmileLeft", "MouthSmileRight",
                "BrowDownLeft", "BrowDownRight", "BrowInnerUp", "MouthPucker", "MouthFunnel",
                "CheekPuff", "TongueOut",
            ]
            with open(csv_p, "w", encoding="utf-8") as f:
                f.write("Timecode,BlendshapeCount," + ",".join(cols) + "\n")
                for i in range(10):
                    f.write(f"00:00:00:{i:02d},{len(cols)},0.4,0.8,0.8,0.5,0.5,0.2,0.2,0.1,0.3,0.2,0.1,0.0\n")
            res = face_hybrid.import_arkit_csv_to_npz(csv_p, out_npz, target_fps=30.0)
            self.assertTrue(os.path.isfile(out_npz))
            d = np.load(out_npz, allow_pickle=False)
            self.assertEqual(d["face_blendshapes"].shape[0], 10)
            d.close()

            # Speech VAD gate on synthetic 16kHz vocal-band burst
            audio_16k = np.zeros(2 * face_hybrid.WAV2ARKIT_SR, dtype=np.float32)
            t16 = np.linspace(0, 2.0, audio_16k.size, endpoint=False)
            audio_16k[8000:16000] = (0.5 * np.sin(2 * np.pi * 600 * t16[8000:16000])).astype(np.float32)
            vad = face_hybrid.compute_speech_vad_gate(audio_16k, num_frames=48, target_fps=24.0)
            self.assertEqual(len(vad), 48)
            self.assertTrue(np.isfinite(vad).all())
            self.assertGreater(float(vad[14:22].max()), 0.5)
            self.assertLess(float(vad[0:5].mean()), 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
