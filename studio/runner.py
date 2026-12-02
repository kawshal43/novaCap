"""Subprocess pipeline runner for Nova Cap (Single-Cam, 2-6 Multi-Cam, HMC Hybrid Face, Overnight Batch Queue)."""
from dataclasses import dataclass, asdict, field
import ctypes
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from . import CAMERA_LETTERS, CHECKPOINTS_DIR, ROOT_DIR, VENV_PYTHON
from .face_hybrid import (
    align_and_slice_face_npz,
    build_audio_only_face_npz,
    fuse_face_hybrid,
    import_arkit_csv_to_npz,
    wav2arkit_status,
)
from .takes import (
    TakeManifest,
    compute_shared_window,
    normalize_face_cam,
)

_PROGRESS_RE = re.compile(r"\[PROGRESS\s+(\d+)\]\s*(.*)")
_FRAME_RE = re.compile(r"(?:Body|Face|Overlay|Preview)\s+frame\s+(\d+)/(\d+)", re.IGNORECASE)
_DETECT_RE = re.compile(r"Detected.*?(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_CHECKED_RE = re.compile(r"(\d+)\s+frames\s+checked:\s*(\d+)\s+(?:body|face)\s+OK", re.IGNORECASE)
_PREVIEW_FRAME_RE = re.compile(r"Frame\s+(\d+)\s*-\s*(body OK|face OK|NO PERSON|no body|no face)", re.IGNORECASE)


def _set_windows_keep_awake(enable: bool):
    """Prevent Windows idle sleep while overnight batch capture runs."""
    if sys.platform != "win32":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


SPEED_PRESET_IMG_SIZE = {
    "quality": 512,   # Full native resolution (lossless accuracy)
    "fast": 384,      # ~1.5x faster backbone (ideal for 3-6 cam 3D merge)
    "turbo": 320,     # ~2x faster backbone (previews & large film batches)
}


@dataclass
class CaptureConfig:
    capture_body: bool = True
    capture_face: bool = False
    refine_hands: bool = False
    make_overlay: bool = True
    backend: str = "GPU"          # GPU | AUTO | CPU
    speed_preset: str = "quality" # quality (512) | fast (384) | turbo (320)
    batch_size: int = 0           # 0 = Auto optimal (8 body / 4 hands on CUDA)
    capture_skip: int = 0         # 0..5
    fov_mode: str = "FIRST"       # FIRST | EVERY | MANUAL
    focal_mm: float = 35.0
    multi_person: bool = False
    preview_step: int = 10
    force_recapture: bool = False
    # 8 GB GPU Resource Management
    low_memory: bool = False
    resource_safety: bool = True
    # Phase 3: Temporal Body Engine & Moving-Camera Solver
    body_engine: str = "sam3d_fast"       # sam3d_fast | sam3d_temporal | flowhmr
    camera_motion: str = "static"         # static | visual_odometry | vggt_omega_opt | auto
    temporal_strength: float = 0.65
    # Phase 4: Interactive Click-to-Track / SAM 3.1 Target Person Lock
    tracker_mode: str = "yolo_auto"       # yolo_auto | click_reid | sam31
    tracker_prompt: str = "person"
    # Flexible user-selectable Face routing (overrides capture_face when set)
    face_mode: str = ""           # "" (derive from take/capture_face) | off | body_cams | body_cam_pick | hmc_video | hmc_hybrid | audio_only | arkit_csv


@dataclass
class BvhConfig:
    export_mode: str = "body"     # body | both | face | hands | root
    include_hands: bool = True
    root_motion: bool = True
    rest_pose: str = "tpose"      # tpose | frame0
    smoothing_enabled: bool = True
    smooth_body: float = 0.23
    smooth_root: float = 0.27
    smooth_vertical: float = 0.08
    smooth_head: float = 0.23
    smooth_face: float = 0.23
    foot_lock: bool = True
    foot_pin: bool = True
    foot_sensitivity: float = 0.50
    admm_contacts: bool = True
    contact_mode: str = "flat"    # flat | multi_level
    use_contacts_json: bool = True
    body_grounding: bool = False
    feet_define_floor: bool = False
    clean_tracking: bool = False
    hold_cropped_limbs: bool = False
    hand_solver: bool = False
    finger_boost: float = 1.0
    face_boost: float = 1.0


@dataclass
class ProgressEvent:
    pct: float
    stage: str
    detail: str
    fps: float = 0.0
    eta_sec: float = -1.0


def build_subprocess_env(
    backend: str = "GPU",
    speed_preset: str = "quality",
    low_memory: bool = False,
    resource_safety: bool = True,
) -> dict[str, str]:
    """Build an offline-first subprocess environment pointing at local checkpoints."""
    env = os.environ.copy()
    env["BLENDCAP_CHECKPOINTS"] = str(CHECKPOINTS_DIR)
    env["BLENDCAP_MOGE_BASE"] = str(CHECKPOINTS_DIR)
    env["TORCH_HOME"] = str(CHECKPOINTS_DIR / "torch")
    env["HF_HOME"] = str(CHECKPOINTS_DIR / "huggingface")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["YOLO_OFFLINE"] = "true"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    env["NOVACAP_LOW_MEMORY"] = "1" if low_memory else "0"
    env["NOVACAP_RESOURCE_SAFETY"] = "1" if resource_safety else "0"

    preset_key = (speed_preset or "quality").strip().lower()
    img_sz = SPEED_PRESET_IMG_SIZE.get(preset_key, 512)
    env["IMG_SIZE"] = str(img_sz)

    b = (backend or "GPU").upper()
    if b == "GPU":
        env["USE_ORT"] = "0"
        env["NOVACAP_FAST_GPU"] = "1"
        # Backbone CUDA Graph stays OFF by default (avoids pinning 2.5-3.5 GiB on 8 GB GPUs -> prevents WDDM PCIe spillover)
        env.setdefault("NOVACAP_BACKBONE_GRAPH", "0")
        env["MHR_USE_CUDA_GRAPH"] = "1"
        env.setdefault("NOVACAP_BF16_FAST", "1")
        env.setdefault("LAYER_DTYPE", "bf16")
        env.pop("BLENDCAP_FORCE_CPU", None)
        env.pop("BLENDCAP_ORT_CPU", None)
    elif b == "CPU":
        env["BLENDCAP_FORCE_CPU"] = "1"
        env["BLENDCAP_ORT_CPU"] = "1"
        env["USE_ORT"] = "0"
        env["NOVACAP_FAST_GPU"] = "0"
        env["NOVACAP_BACKBONE_GRAPH"] = "0"
        env["MHR_USE_CUDA_GRAPH"] = "0"
        env["NOVACAP_BF16_FAST"] = "0"
        env["LAYER_DTYPE"] = "fp32"
    else:
        env["NOVACAP_FAST_GPU"] = "1"
        env.setdefault("NOVACAP_BACKBONE_GRAPH", "0")
        env["MHR_USE_CUDA_GRAPH"] = "1"
        env.setdefault("NOVACAP_BF16_FAST", "1")
        env.setdefault("LAYER_DTYPE", "bf16")
        env.pop("BLENDCAP_FORCE_CPU", None)
        env.pop("BLENDCAP_ORT_CPU", None)
    return env


def _compute_bvh_stem(take: TakeManifest, cfg: BvhConfig, has_face: bool) -> str:
    mode = cfg.export_mode
    if mode == "face":
        code = "F"
    elif mode == "hands":
        code = "H"
    elif mode == "root":
        code = "R"
    else:
        prefix = ""
        if take.take_type == "multicam":
            n_en = len(take.enabled_cameras())
            if n_en >= 2:
                prefix = f"{n_en}c"
        code = prefix + "B"
        if cfg.include_hands:
            code += "H"
        if cfg.root_motion:
            code += "R"
        if has_face and mode in ("both", "body"):
            code += "F"
    return f"{take.clip_name}_{code}"


def build_bvh_command(take: TakeManifest, cfg: BvhConfig) -> tuple[list[str], Path, Path, str]:
    """Construct the exact npz_to_bvh.py CLI invocation matching BlendCap's pipeline."""
    d = Path(take.take_dir)
    d.mkdir(parents=True, exist_ok=True)
    mhr_model = CHECKPOINTS_DIR / "sam-3d-body-dinov3" / "assets" / "mhr_model.pt"

    has_body = bool(take.body_npz and os.path.isfile(take.body_npz))
    has_face = bool(take.face_npz and os.path.isfile(take.face_npz))
    mode = cfg.export_mode
    if mode == "both" and not has_face:
        mode = "body"
    if mode == "face" and not has_face:
        raise ValueError("Face NPZ not found. Run Face capture or import ARKit CSV first.")
    if mode != "face" and not has_body:
        raise ValueError("Body NPZ not found. Run Body capture first.")

    stem = _compute_bvh_stem(take, cfg, has_face=(has_face and mode in ("both", "face")))
    bvh_path = d / f"{stem}.bvh"
    cam_sidecar = d / "camera.json"

    cmd = [
        str(VENV_PYTHON),
        str(ROOT_DIR / "npz_to_bvh.py"),
        "--mhr-model",
        str(mhr_model),
        "--export",
        mode,
        "--output",
        str(bvh_path),
    ]

    if mode != "face":
        cmd.extend(["--input", take.body_npz, "--rest-pose", cfg.rest_pose])
        if cfg.root_motion and mode in ("body", "both", "root"):
            cmd.append("--root-motion")
        if not cfg.include_hands and mode in ("body", "both"):
            cmd.append("--no-hands")
        if cfg.smoothing_enabled:
            if cfg.smooth_body > 0 and mode in ("body", "both", "hands"):
                cmd.extend(["--smooth", f"{cfg.smooth_body:.3f}"])
            if cfg.smooth_root > 0 and mode in ("body", "both", "root"):
                cmd.extend(["--smooth-root", f"{cfg.smooth_root:.3f}"])
            if cfg.smooth_vertical > 0 and mode in ("body", "both", "root"):
                cmd.extend(["--smooth-vertical", f"{cfg.smooth_vertical:.3f}"])
            if cfg.smooth_head > 0 and mode in ("body", "both"):
                cmd.extend(["--smooth-head", f"{cfg.smooth_head:.3f}"])
        if mode in ("body", "both"):
            if not cfg.foot_lock:
                cmd.append("--no-foot-lock")
            elif cfg.admm_contacts:
                cmd.append("--admm-contacts")
                cmode = cfg.contact_mode if cfg.contact_mode in ("flat", "multi_level") else "flat"
                cmd.extend(["--contact-mode", cmode])
                cjson = d / "contacts.json"
                if cfg.use_contacts_json and cjson.is_file():
                    cmd.extend(["--contacts-json", str(cjson)])
            cmd.extend(["--foot-sensitivity", f"{cfg.foot_sensitivity:.3f}"])
            if not cfg.foot_pin:
                cmd.append("--no-foot-pin")
            if cfg.body_grounding:
                cmd.append("--body-grounding")
            if cfg.feet_define_floor:
                cmd.append("--feet-define-floor")
            if cfg.clean_tracking:
                cmd.append("--clean-tracking")
            if cfg.hold_cropped_limbs:
                cmd.append("--hold-cropped-limbs")
            if cfg.hand_solver:
                cmd.extend(["--hand-solver", "on"])
            if cfg.finger_boost > 1.0:
                cmd.extend(["--finger-boost", f"{cfg.finger_boost:.2f}"])
            cmd.extend(["--camera-sidecar", str(cam_sidecar), "--camera-view", "all"])
        elif mode == "hands":
            if cfg.hand_solver:
                cmd.extend(["--hand-solver", "on"])
            if cfg.finger_boost > 1.0:
                cmd.extend(["--finger-boost", f"{cfg.finger_boost:.2f}"])

    if has_face and mode in ("both", "face"):
        cmd.extend(["--face", take.face_npz])
        sf = cfg.smooth_face if cfg.smoothing_enabled else 0.0
        cmd.extend(["--smooth-face", f"{sf:.3f}"])
        cmd.extend(["--face-boost", f"{cfg.face_boost:.2f}"])

    return cmd, bvh_path, cam_sidecar, stem


def ensure_face_bvh_sync(
    take: TakeManifest,
    face_boost: float = 1.0,
    smooth_face: float = 0.23,
) -> tuple[str, str]:
    """Ensure a standalone Face-Only BVH (<clip>_F.bvh) exists for `take`, building it synchronously if needed.

    Returns (bvh_path, stem). Raises RuntimeError if face_npz is missing or export fails.
    """
    existing = take.find_face_bvh()
    if existing and os.path.isfile(existing):
        return existing, Path(existing).stem
    if not take.face_npz or not os.path.isfile(take.face_npz):
        raise RuntimeError("No Face capture (face_frames.npz) exists yet for this take.")
    cfg = BvhConfig(export_mode="face", smooth_face=float(smooth_face), face_boost=float(face_boost))
    cmd, bvh_path, _cam, stem = build_bvh_command(take, cfg)
    env = build_subprocess_env("GPU")
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        **kwargs,
    )
    if proc.returncode != 0 or not bvh_path.is_file():
        tail = (proc.stdout or "").strip().splitlines()[-4:]
        raise RuntimeError(f"Face BVH export failed (exit {proc.returncode}): {' | '.join(tail)}")
    if not take.bvh_path:
        take.bvh_path = str(bvh_path)
        take.bvh_stem = stem
        take.save()
    return str(bvh_path), stem


def _cam_cache_signature(
    video_path: str,
    start_frame: int,
    max_frames: int,
    focal_mm: float,
    refine_hands: bool,
    capture_skip: int,
    multi_person: bool,
    speed_preset: str = "quality",
) -> dict[str, Any]:
    try:
        mtime = int(os.path.getmtime(video_path))
        size = int(os.path.getsize(video_path))
    except OSError:
        mtime, size = 0, 0
    return {
        "video_path": os.path.normcase(os.path.abspath(video_path)),
        "mtime": mtime,
        "size": size,
        "start_frame": int(start_frame),
        "max_frames": int(max_frames),
        "focal_mm": round(float(focal_mm), 2),
        "refine_hands": bool(refine_hands),
        "capture_skip": int(capture_skip),
        "multi_person": bool(multi_person),
        "speed_preset": (speed_preset or "quality").strip().lower(),
    }


def _cam_cache_matches(cam_dir: Path, sig: dict[str, Any]) -> bool:
    meta_file = cam_dir / ".novacap_cache.json"
    npz_file = cam_dir / "mhr_frames.npz"
    if not meta_file.is_file() or not npz_file.is_file():
        return False
    try:
        saved = json.loads(meta_file.read_text(encoding="utf-8"))
        return saved == sig
    except Exception:
        return False


def _write_cam_cache(cam_dir: Path, sig: dict[str, Any]):
    try:
        (cam_dir / ".novacap_cache.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")
    except Exception:
        pass


def _build_multiview_layout(
    tiles_info: list[tuple[str, str, int, int]],
    fps: float,
    out_w: int = 1920,
    out_h: int = 1080,
) -> dict[str, Any]:
    """Compute crisp aspect-preserving tile rects (2x1, 2x2, 3x2, 4x2) for multicam_overlay.py."""
    n = len(tiles_info)
    if n <= 2:
        cols, rows = max(1, n), 1
    elif n <= 4:
        cols, rows = 2, 2
    elif n <= 6:
        cols, rows = 3, 2
    else:
        cols, rows = 4, 2

    cell_w = out_w // cols
    cell_h = out_h // rows
    tiles = []
    for idx, (label, vid_path, vw, vh) in enumerate(tiles_info):
        r = idx // cols
        c = idx % cols
        cx, cy = c * cell_w, r * cell_h
        if vw > 0 and vh > 0:
            scale = min(cell_w / float(vw), cell_h / float(vh))
            tw = max(2, int(round(vw * scale)) // 2 * 2)
            th = max(2, int(round(vh * scale)) // 2 * 2)
        else:
            tw, th = cell_w // 2 * 2, cell_h // 2 * 2
        tx = cx + (cell_w - tw) // 2
        ty = cy + (cell_h - th) // 2
        tiles.append({"label": label, "video": vid_path, "rect": [tx, ty, tw, th]})

    return {"width": out_w, "height": out_h, "fps": float(fps or 24.0), "tiles": tiles}


def _resolve_face_mode(take: TakeManifest, cap_cfg: CaptureConfig) -> str:
    """Resolve effective face capture mode from user selection."""
    fc = normalize_face_cam(take.face_cam)
    explicit = (cap_cfg.face_mode or "").strip()
    if explicit:
        return explicit
    saved_mode = str(fc.get("mode") or "off")
    if saved_mode and saved_mode != "off":
        return saved_mode
    return "body_cams" if cap_cfg.capture_face else "off"


class PipelineRunner:
    """Runs Nova Cap CLI jobs asynchronously with live progress, ETA, per-cam caching, and clean cancel."""

    def __init__(
        self,
        on_log: Callable[[str], None],
        on_progress: Callable[[ProgressEvent], None],
        on_done: Callable[[bool, str, TakeManifest], None],
    ):
        self._on_log = on_log
        self._on_progress = on_progress
        self._on_done = on_done
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._cancelled = False
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def cancel(self):
        self._cancelled = True
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            self._on_log("[Nova Cap] Cancelling running subprocess...")
            try:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        timeout=5,
                    )
                else:
                    proc.terminate()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _run_step(
        self,
        stage: str,
        cmd: list[str],
        env: dict[str, str],
        pct_base: float,
        pct_span: float,
    ) -> tuple[int, list[str]]:
        self._on_log(f"\n=== {stage} ===")
        self._on_log("CMD: " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        t_start = time.time()
        frame_t0 = None
        frame_n0 = 0
        lines_tail: list[str] = []

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **kwargs,
        )
        with self._lock:
            self._proc = proc

        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                if self._cancelled:
                    break
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                is_debug = (
                    "[DEBUG" in line
                    or "[forward_pose_branch]" in line
                    or "[process_one_image]" in line
                    or "[run_inference]" in line
                    or "postprocess_ik" in line
                    or "Please make sure the input image" in line
                    or "Found boxes:" in line
                    or "Running object detector" in line
                    or "Using provided camera intrinsics" in line
                    or line.strip().startswith("|")
                    or line.strip().startswith("┌")
                    or line.strip().startswith("└")
                )
                if not is_debug:
                    self._on_log(line)
                lines_tail.append(line)
                if len(lines_tail) > 80:
                    lines_tail.pop(0)

                if "[NOVACAP_CAM_START " in line:
                    frame_t0 = None
                    frame_n0 = 0
                m_prog = _PROGRESS_RE.search(line)
                if m_prog:
                    sub_pct = min(100.0, max(0.0, float(m_prog.group(1))))
                    detail = m_prog.group(2).strip() or stage
                    fps = 0.0
                    eta = -1.0
                    m_fr = _FRAME_RE.search(detail)
                    if m_fr:
                        cur_f = int(m_fr.group(1))
                        tot_f = int(m_fr.group(2))
                        now = time.time()
                        if frame_t0 is None:
                            frame_t0 = now
                            frame_n0 = cur_f
                        elif cur_f > frame_n0 and (now - frame_t0) > 0.5:
                            fps = (cur_f - frame_n0) / (now - frame_t0)
                            if fps > 0 and tot_f > cur_f:
                                eta = (tot_f - cur_f) / fps
                    overall = pct_base + (sub_pct / 100.0) * pct_span
                    self._on_progress(ProgressEvent(overall, stage, detail, fps=fps, eta_sec=eta))
            rc = proc.wait()
        finally:
            with self._lock:
                self._proc = None

        elapsed = time.time() - t_start
        self._on_log(f"[{stage}] finished in {elapsed:.1f}s (exit={rc})")
        return rc, lines_tail

    # ------------------------------------------------------------------
    # Public async launchers
    # ------------------------------------------------------------------
    def start_analyze(self, take: TakeManifest, cfg: CaptureConfig):
        if self._running:
            return
        self._running = True
        self._cancelled = False
        threading.Thread(
            target=self._worker_analyze,
            args=(take, cfg),
            daemon=True,
            name="NovaCapAnalyze",
        ).start()

    def start_capture(
        self,
        take: TakeManifest,
        cap_cfg: CaptureConfig,
        bvh_cfg: BvhConfig | None = None,
        run_bvh_after: bool = False,
    ):
        if self._running:
            return
        self._running = True
        self._cancelled = False
        threading.Thread(
            target=self._worker_capture_async,
            args=(take, cap_cfg, bvh_cfg, run_bvh_after),
            daemon=True,
            name="NovaCapCapture",
        ).start()

    def start_bvh(self, take: TakeManifest, bvh_cfg: BvhConfig):
        if self._running:
            return
        self._running = True
        self._cancelled = False
        threading.Thread(
            target=self._worker_bvh,
            args=(take, bvh_cfg),
            daemon=True,
            name="NovaCapBVH",
        ).start()

    def run_capture_sync(
        self,
        take: TakeManifest,
        cap_cfg: CaptureConfig,
        bvh_cfg: BvhConfig | None = None,
        run_bvh_after: bool = False,
    ) -> tuple[bool, str]:
        """Blocking capture execution used by the Overnight Batch Queue."""
        self._running = True
        self._cancelled = False
        try:
            if take.take_type == "multicam" and len(take.enabled_cameras()) >= 2:
                return self._execute_multicam_capture(take, cap_cfg, bvh_cfg, run_bvh_after)
            return self._execute_single_capture(take, cap_cfg, bvh_cfg, run_bvh_after)
        except Exception as exc:
            return False, f"Capture error: {exc}"
        finally:
            self._running = False

    # ------------------------------------------------------------------
    # Analyze worker (Single-Cam & Multi-Cam)
    # ------------------------------------------------------------------
    def _worker_analyze(self, take: TakeManifest, cfg: CaptureConfig):
        try:
            d = Path(take.take_dir)
            d.mkdir(parents=True, exist_ok=True)
            env = build_subprocess_env(cfg.backend)

            if take.take_type == "multicam" and len(take.enabled_cameras()) >= 2 and cfg.capture_body:
                ok, msg = self._analyze_multicam(take, cfg, env)
                self._finish(ok, msg, take)
                return

            preview_mp4 = d / "preview.mp4"
            boxes_json = d / "preview_boxes.json"

            base_trim: list[str] = []
            if take.start_frame > 0:
                base_trim += ["--start-frame", str(take.start_frame)]
            if take.max_frames > 0:
                base_trim += ["--max-frames", str(take.max_frames)]

            # Pure Face-Only Analyze (no YOLO11 body detection needed — works on close-up face clips!)
            if not cfg.capture_body:
                fc = normalize_face_cam(take.face_cam)
                face_vid = (
                    str(fc.get("video_path") or "").strip()
                    if fc.get("mode") in ("hmc_video", "hmc_hybrid") and fc.get("video_path") and os.path.isfile(str(fc["video_path"]))
                    else take.video_path
                )
                if not face_vid or not os.path.isfile(face_vid):
                    self._finish(False, "Valid face video required for Face Analyze.", take)
                    return
                if boxes_json.is_file():
                    try:
                        boxes_json.unlink()
                    except OSError:
                        pass
                cmd_f = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "save_face_data.py"),
                    "--video", face_vid,
                    "--preview",
                    "--preview-step", str(max(1, cfg.preview_step)),
                    "--output", str(preview_mp4),
                ] + base_trim
                rc, tail = self._run_step("Analyze Face Only (MediaPipe)", cmd_f, env, 0.0, 100.0)
            elif cfg.capture_face:
                cmd1 = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "save_mhr_data.py"),
                    "--video", take.video_path,
                    "--preview",
                    "--preview-step", str(max(1, cfg.preview_step)),
                    "--boxes-out", str(boxes_json),
                    "--output", str(preview_mp4),
                ] + base_trim
                rc, tail = self._run_step("Analyze Body (YOLO11)", cmd1, env, 0.0, 50.0)
                if self._cancelled:
                    self._finish(False, "Analysis cancelled.", take)
                    return
                if rc != 0:
                    self._finish(False, f"Body preview failed (exit {rc}).", take)
                    return

                cmd2 = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "save_face_data.py"),
                    "--video", take.video_path,
                    "--preview",
                    "--preview-step", str(max(1, cfg.preview_step)),
                    "--body-boxes", str(boxes_json),
                    "--output", str(preview_mp4),
                ] + base_trim
                rc, tail = self._run_step("Analyze Face (MediaPipe)", cmd2, env, 50.0, 50.0)
            else:
                cmd = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "save_mhr_data.py"),
                    "--video", take.video_path,
                    "--preview",
                    "--preview-step", str(max(1, cfg.preview_step)),
                    "--output", str(preview_mp4),
                ] + base_trim
                rc, tail = self._run_step("Analyze Video (YOLO11 Preview)", cmd, env, 0.0, 100.0)

            if self._cancelled:
                self._finish(False, "Analysis cancelled.", take)
                return
            if rc != 0:
                self._finish(False, f"Analyze preview failed (exit {rc}).", take)
                return

            summary = self._parse_analyze_summary(boxes_json, tail, cfg.preview_step, cfg.capture_face or not cfg.capture_body)
            summary["face_only"] = not cfg.capture_body
            take.preview_mp4 = str(preview_mp4) if preview_mp4.is_file() else ""
            take.boxes_json = str(boxes_json) if boxes_json.is_file() else ""
            take.analyze_summary = summary
            take.save()
            self._on_progress(ProgressEvent(100.0, "Analyze Complete", "Preview video ready"))
            self._finish(True, "Analyze preview complete.", take)
        except Exception as exc:
            self._finish(False, f"Analyze error: {exc}", take)

    def _analyze_multicam(self, take: TakeManifest, cfg: CaptureConfig, env: dict[str, str]) -> tuple[bool, str]:
        d = Path(take.take_dir)
        win = compute_shared_window(take)
        enabled = take.enabled_cameras()
        n_frames = int(win["effective_frames"])
        if n_frames <= 0:
            return False, "No shared synchronized overlap frames across enabled cameras."

        per_cam_cov: dict[str, float] = {}
        tiles: list[tuple[str, str, int, int]] = []
        span_each = 85.0 / max(1, len(enabled))
        cursor = 0.0

        for idx, cam in enumerate(enabled):
            cid = cam["id"]
            sub = d / f"cam_{cid.lower()}"
            sub.mkdir(parents=True, exist_ok=True)
            pv_mp4 = sub / "preview.mp4"
            bx_json = sub / "preview_boxes.json"
            c_start = int(win["cam_starts"][cid])

            cmd = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "save_mhr_data.py"),
                "--video", cam["video_path"],
                "--preview",
                "--preview-step", str(max(1, cfg.preview_step)),
                "--start-frame", str(c_start),
                "--max-frames", str(n_frames),
                "--boxes-out", str(bx_json),
                "--output", str(pv_mp4),
            ]
            rc, tail = self._run_step(
                f"Analyze Cam {cid} ({idx + 1}/{len(enabled)})",
                cmd,
                env,
                cursor,
                span_each,
            )
            cursor += span_each
            if self._cancelled:
                return False, "Multi-cam analysis cancelled."
            if rc != 0:
                return False, f"Cam {cid} analyze failed (exit {rc})."

            s = self._parse_analyze_summary(bx_json, tail, cfg.preview_step, False)
            per_cam_cov[cid] = float(s.get("coverage_pct", 0.0))
            if pv_mp4.is_file():
                tiles.append((cid, str(pv_mp4), int(cam.get("width") or 1920), int(cam.get("height") or 1080)))
            if idx == 0 and bx_json.is_file():
                shutil.copy2(bx_json, d / "preview_boxes.json")

        # Optional HMC face preview check
        fc = normalize_face_cam(take.face_cam)
        if fc.get("mode") in ("hmc_video", "hmc_hybrid") and fc.get("video_path") and os.path.isfile(fc["video_path"]):
            fdir = d / "face_cam"
            fdir.mkdir(parents=True, exist_ok=True)
            fpv = fdir / "preview.mp4"
            f_start = int(win["face_start"])
            cmd_f = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "save_face_data.py"),
                "--video", fc["video_path"],
                "--preview",
                "--preview-step", str(max(1, cfg.preview_step)),
                "--start-frame", str(f_start),
                "--max-frames", str(n_frames),
                "--output", str(fpv),
            ]
            rc_f, _ = self._run_step("Analyze HMC Face Cam", cmd_f, env, cursor, 8.0)
            cursor += 8.0
            if rc_f == 0 and fpv.is_file():
                tiles.append(("FACE", str(fpv), int(fc.get("width") or 1080), int(fc.get("height") or 1920)))

        # Stitch multiview preview
        preview_mp4 = d / "preview.mp4"
        if tiles:
            layout = _build_multiview_layout(tiles, fps=float(win.get("fps") or 24.0))
            layout_path = d / "preview_layout.json"
            layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
            cmd_mv = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "multicam_overlay.py"),
                "--layout", str(layout_path),
                "--output", str(preview_mp4),
            ]
            self._run_step("Build Multiview Preview", cmd_mv, env, cursor, max(2.0, 100.0 - cursor))

        avg_cov = round(sum(per_cam_cov.values()) / max(1, len(per_cam_cov)), 1)
        take.preview_mp4 = str(preview_mp4) if preview_mp4.is_file() else ""
        take.boxes_json = str(d / "preview_boxes.json") if (d / "preview_boxes.json").is_file() else ""
        take.analyze_summary = {
            "preview_step": cfg.preview_step,
            "coverage_pct": avg_cov,
            "per_camera_coverage": per_cam_cov,
            "shared_frames": n_frames,
            "warnings": win.get("warnings", []),
        }
        take.save()
        self._on_progress(ProgressEvent(100.0, "Multi-Cam Analyze Complete", f"Avg coverage {avg_cov}%"))
        return True, f"Multi-cam analyze complete ({len(enabled)} cams, avg {avg_cov}% body OK)."

    def _parse_analyze_summary(
        self, boxes_json: Path, tail: list[str], preview_step: int, face_included: bool
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"preview_step": preview_step, "face_included": face_included}
        if boxes_json.is_file():
            try:
                bdata = json.loads(boxes_json.read_text(encoding="utf-8"))
                frames_dict = bdata.get("boxes", bdata) if isinstance(bdata, dict) else {}
                if isinstance(frames_dict, dict) and frames_dict:
                    sampled = len(frames_dict)
                    detected = sum(1 for v in frames_dict.values() if v)
                    summary["sampled_frames"] = sampled
                    summary["detected_frames"] = detected
                    summary["coverage_pct"] = round(100.0 * detected / max(1, sampled), 1)
                    return summary
            except Exception:
                pass

        sampled_map: dict[str, list] = {}
        for ln in tail:
            mf = _PREVIEW_FRAME_RE.search(ln)
            if mf:
                f_idx = mf.group(1)
                ok_flag = "ok" in mf.group(2).lower()
                sampled_map[f_idx] = [[1]] if ok_flag else []
        if sampled_map:
            try:
                boxes_json.write_text(json.dumps({"boxes": sampled_map}), encoding="utf-8")
            except Exception:
                pass
        for ln in reversed(tail):
            mc = _CHECKED_RE.search(ln)
            if mc:
                tot, det = int(mc.group(1)), int(mc.group(2))
                summary["detected_frames"] = det
                summary["sampled_frames"] = tot
                summary["coverage_pct"] = round(100.0 * det / max(1, tot), 1)
                break
            m = _DETECT_RE.search(ln)
            if m:
                det, tot = int(m.group(1)), int(m.group(2))
                summary["detected_frames"] = det
                summary["sampled_frames"] = tot
                summary["coverage_pct"] = round(100.0 * det / max(1, tot), 1)
                break
        return summary

    # ------------------------------------------------------------------
    # Face Routing Helper (Works identically on Single-Cam AND Multi-Cam!)
    # ------------------------------------------------------------------
    def _run_selected_face_pipeline(
        self,
        take: TakeManifest,
        face_mode: str,
        env: dict[str, str],
        start_frame_body: int,
        num_frames: int,
        fps: float,
        face_start_frame: int,
        body_npz_for_crop: str,
        pct_base: float,
        pct_span: float,
    ) -> tuple[bool, str, str]:
        """Run the exact user-selected face capture mode.

        Returns: (ok, warning_text, hmc_overlay_video_path)
        """
        d = Path(take.take_dir)
        fc = normalize_face_cam(take.face_cam)
        out_face = d / "face_frames.npz"
        fdir = d / "face_cam"
        fdir.mkdir(parents=True, exist_ok=True)
        hmc_overlay = ""

        if face_mode == "off":
            return True, "", ""

        # Mode A: Import external ARKit 52 CSV (Live Link Face / MetaHuman Animator)
        if face_mode == "arkit_csv":
            csv_path = str(fc.get("arkit_csv_path") or "").strip()
            if not csv_path or not os.path.isfile(csv_path):
                return False, "ARKit CSV file not found.", ""
            self._on_log(f"\n=== Face Import (ARKit CSV) ===\nImporting {csv_path}")
            self._on_progress(ProgressEvent(pct_base + pct_span * 0.4, "Face (ARKit CSV)", "Converting CSV to NPZ..."))
            res = import_arkit_csv_to_npz(
                csv_path=csv_path,
                out_npz=out_face,
                target_fps=fps,
                num_frames=num_frames,
                start_frame=max(0, int(fc.get("sync_offset") or 0)),
            )
            take.face_npz = str(out_face)
            self._on_log(f"[Face CSV] Imported {res['frames']} frames ({res['matched_columns']} ARKit cols @ {res['fps']} fps)")
            return True, "", ""

        # Mode B: Pure Audio-Only Lip-Sync (wav2arkit ONNX)
        if face_mode == "audio_only":
            aud_path = (
                str(fc.get("external_audio_path") or "")
                if fc.get("audio_source") == "external"
                else (str(fc.get("video_path") or "") or take.video_path)
            )
            if not aud_path or not os.path.isfile(aud_path):
                return False, "Audio source file not found for Audio-Only face.", ""
            if not wav2arkit_status()["available"]:
                return False, "wav2arkit ONNX weights not found in checkpoints/wav2arkit/.", ""
            start_sec = (
                float(fc.get("external_audio_offset_sec") or 0.0) + start_frame_body / max(1.0, fps)
                if fc.get("audio_source") == "external"
                else face_start_frame / max(1.0, fps)
            )
            self._on_log(f"\n=== Face Capture (Audio-Only wav2arkit ONNX) ===\nAudio: {aud_path}")
            self._on_progress(ProgressEvent(pct_base + pct_span * 0.4, "Face (wav2arkit)", "Generating ARKit 52 lip-sync..."))
            res = build_audio_only_face_npz(
                audio_source_path=aud_path,
                out_npz=out_face,
                start_sec=start_sec,
                num_frames=num_frames,
                target_fps=fps,
                audio_offset_ms=float(fc.get("audio_offset_ms") or 0.0),
            )
            take.face_npz = str(out_face)
            self._on_log(f"[Face Audio] Generated {res['frames']} frames of ARKit 52 lip-sync.")
            return True, "", ""

        # Mode C: Dedicated HMC / Single-Clip Face Video (Video-Only OR Hybrid Video + wav2arkit Audio)
        if face_mode in ("hmc_video", "hmc_hybrid"):
            hmc_vid = str(fc.get("video_path") or "").strip()
            if not hmc_vid or not os.path.isfile(hmc_vid):
                # Allow running Hybrid / HMC Face directly on a single opened Face video!
                hmc_vid = str(take.video_path or "").strip()
            if not hmc_vid or not os.path.isfile(hmc_vid):
                return False, "Face video file not set or missing.", ""

            raw_vid_npz = fdir / "face_frames_video.npz"
            cmd = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "save_face_data.py"),
                "--video", hmc_vid,
                "--output", str(raw_vid_npz),
            ]
            if face_start_frame > 0:
                cmd += ["--start-frame", str(face_start_frame)]
            if num_frames > 0:
                cmd += ["--max-frames", str(num_frames)]

            vid_span = pct_span * (0.68 if face_mode == "hmc_hybrid" else 0.90)
            rc, _ = self._run_step("Face Capture (MediaPipe Face Video)", cmd, env, pct_base, vid_span)
            if self._cancelled:
                return False, "Cancelled during Face video capture.", ""
            if rc != 0 or not raw_vid_npz.is_file():
                return False, f"Face capture failed (exit {rc}).", ""

            # Ensure exact length match if num_frames > 0
            if num_frames > 0:
                align_and_slice_face_npz(raw_vid_npz, raw_vid_npz, start_frame=0, num_frames=num_frames)

            warn = ""
            if face_mode == "hmc_hybrid":
                if wav2arkit_status()["available"]:
                    aud_path = (
                        str(fc.get("external_audio_path") or "")
                        if fc.get("audio_source") == "external" and os.path.isfile(str(fc.get("external_audio_path") or ""))
                        else hmc_vid
                    )
                    start_sec = (
                        float(fc.get("external_audio_offset_sec") or 0.0) + start_frame_body / max(1.0, fps)
                        if (fc.get("audio_source") == "external" and aud_path != hmc_vid)
                        else face_start_frame / max(1.0, fps)
                    )
                    self._on_log(f"\n=== Hybrid Face Video + wav2arkit Lip-Sync Fusion ===\nAudio: {aud_path}")
                    try:
                        fres = fuse_face_hybrid(
                            video_face_npz=raw_vid_npz,
                            audio_source_path=aud_path,
                            out_npz=out_face,
                            start_sec=start_sec,
                            audio_mix=float(fc.get("audio_mix", 0.75)),
                            vad_threshold=float(fc.get("vad_threshold", 0.15)),
                            audio_offset_ms=float(fc.get("audio_offset_ms", 0.0)),
                            progress_cb=lambda p, msg: self._on_progress(
                                ProgressEvent(pct_base + vid_span + (p / 100.0) * (pct_span - vid_span), "Hybrid Face Fusion", msg)
                            ),
                        )
                        self._on_log(
                            f"[Hybrid Face] Fused {fres['frames']} frames "
                            f"(audio_mix={int(fres['audio_mix'] * 100)}%, speech detected on {fres['speech_pct']}% of frames)"
                        )
                    except Exception as exc:
                        self._on_log(f"[WARNING] Hybrid audio lip-sync skipped ({exc}); using pure MediaPipe Video face.")
                        shutil.copy2(raw_vid_npz, out_face)
                        warn = f" (audio lip-sync fallback: {exc})"
                else:
                    self._on_log("[WARNING] wav2arkit weights missing — using pure MediaPipe Video face.")
                    shutil.copy2(raw_vid_npz, out_face)
                    warn = " (wav2arkit weights not installed — used pure video face)"
            else:
                shutil.copy2(raw_vid_npz, out_face)

            take.face_npz = str(out_face)

            # Render optional HMC face overlay clip for multiview tile (reused by single-cam Face-Only too!)
            hmc_ovl = fdir / "overlay.mp4"
            cmd_ov = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "overlay_track.py"),
                "--video", hmc_vid,
                "--face", str(out_face),
                "--output", str(hmc_ovl),
            ]
            rc_ov, _ = self._run_step("Render Face 2D Overlay", cmd_ov, env, pct_base + pct_span * 0.90, pct_span * 0.10)
            if rc_ov == 0 and hmc_ovl.is_file():
                hmc_overlay = str(hmc_ovl)
            return True, warn, hmc_overlay

        # Mode D: Specific Body Camera Pick (user picked e.g. Cam A or Cam B for face)
        if face_mode == "body_cam_pick" and take.take_type == "multicam":
            pick_id = str(fc.get("body_cam_id") or "A").upper()
            picked = next((c for c in take.cameras if c["id"] == pick_id and c.get("video_path")), None)
            if picked is None:
                picked = take.enabled_cameras()[0]
                pick_id = picked["id"]
            win = compute_shared_window(take)
            c_start = int(win["cam_starts"].get(pick_id, 0))
            cam_body = d / f"cam_{pick_id.lower()}" / "mhr_frames.npz"
            raw_npz = fdir / f"face_cam_{pick_id.lower()}.npz"
            cmd = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "save_face_data.py"),
                "--video", picked["video_path"],
                "--output", str(raw_npz),
                "--start-frame", str(c_start),
                "--max-frames", str(num_frames),
            ]
            if cam_body.is_file():
                cmd += ["--body", str(cam_body)]
            rc, _ = self._run_step(f"Face Capture (Body Cam {pick_id})", cmd, env, pct_base, pct_span)
            if self._cancelled:
                return False, "Cancelled during face capture.", ""
            if rc == 0 and raw_npz.is_file():
                shutil.copy2(raw_npz, out_face)
                take.face_npz = str(out_face)
                return True, "", ""
            return True, f" (no face found in Cam {pick_id})", ""

        # Mode E: Single-Cam default body video (optionally with Hybrid wav2arkit if user enabled it)
        cmd = [
            str(VENV_PYTHON),
            str(ROOT_DIR / "save_face_data.py"),
            "--video", take.video_path,
            "--output", str(out_face),
        ]
        if start_frame_body > 0:
            cmd += ["--start-frame", str(start_frame_body)]
        if num_frames > 0:
            cmd += ["--max-frames", str(num_frames)]
        if body_npz_for_crop and os.path.isfile(body_npz_for_crop):
            cmd += ["--body", body_npz_for_crop]
        rc, _ = self._run_step("Face Capture (MediaPipe)", cmd, env, pct_base, pct_span)
        if self._cancelled:
            return False, "Cancelled during Face capture.", ""
        if rc == 0 and out_face.is_file():
            take.face_npz = str(out_face)
            return True, "", ""
        return True, " (no face detected in clip — kept body capture)", ""

    # ------------------------------------------------------------------
    # Single-Cam Capture Worker (supports ALL face modes incl. HMC Hybrid!)
    # ------------------------------------------------------------------
    def _worker_capture_async(
        self,
        take: TakeManifest,
        cap_cfg: CaptureConfig,
        bvh_cfg: BvhConfig | None,
        run_bvh_after: bool,
    ):
        try:
            if take.take_type == "multicam" and len(take.enabled_cameras()) >= 2:
                ok, msg = self._execute_multicam_capture(take, cap_cfg, bvh_cfg, run_bvh_after)
            else:
                ok, msg = self._execute_single_capture(take, cap_cfg, bvh_cfg, run_bvh_after)
            self._finish(ok, msg, take)
        except Exception as exc:
            self._finish(False, f"Capture error: {exc}", take)

    def _execute_single_capture(
        self,
        take: TakeManifest,
        cap_cfg: CaptureConfig,
        bvh_cfg: BvhConfig | None,
        run_bvh_after: bool,
    ) -> tuple[bool, str]:
        face_mode = _resolve_face_mode(take, cap_cfg)
        want_face = face_mode != "off"
        if not cap_cfg.capture_body and not want_face:
            return False, "Enable Body capture or select a Face source first."

        d = Path(take.take_dir)
        d.mkdir(parents=True, exist_ok=True)
        env = build_subprocess_env(
            cap_cfg.backend, cap_cfg.speed_preset,
            low_memory=cap_cfg.low_memory, resource_safety=cap_cfg.resource_safety,
        )

        steps: list[tuple[str, float]] = []
        if cap_cfg.capture_body:
            steps.append(("body", 60.0))
        if want_face:
            steps.append(("face", 20.0))
        if cap_cfg.make_overlay:
            steps.append(("overlay", 10.0))
        if run_bvh_after and bvh_cfg is not None:
            steps.append(("bvh", 10.0))
        total_w = sum(w for _, w in steps) or 1.0
        spans = {name: (w / total_w) * 100.0 for name, w in steps}
        cursor = 0.0

        win = compute_shared_window(take)
        n_frames = int(win["effective_frames"])
        trim_args: list[str] = []
        if take.start_frame > 0:
            trim_args += ["--start-frame", str(take.start_frame)]
        if take.max_frames > 0:
            trim_args += ["--max-frames", str(take.max_frames)]

        body_npz = d / "mhr_frames.npz"
        overlay_mp4 = d / "overlay.mp4"

        if cap_cfg.capture_body:
            engine = (cap_cfg.body_engine or "sam3d_fast").strip().lower()
            cam_mode = (cap_cfg.camera_motion or "static").strip().lower()
            cam_npz = d / "camera_trajectory.npz"

            if engine == "flowhmr":
                from pipeline.flowhmr_engine import run_flowhmr_pipeline
                self._on_log(f"\n=== Body Capture (FlowHMR 0.46B Temporal ODE · Camera: {cam_mode}) ===")
                self._on_progress(ProgressEvent(cursor + 2.0, "FlowHMR Body ODE", "Running 20-step temporal flow-matching..."))
                res_fh = run_flowhmr_pipeline(
                    video_path=take.video_path,
                    out_mhr_npz=body_npz,
                    camera_mode=cam_mode if cam_mode != "static" else "static",
                    start_frame=take.start_frame,
                    max_frames=take.max_frames,
                    allow_fallback_to_temporal_refine=False,
                    progress_cb=lambda cur, tot, m: self._on_progress(
                        ProgressEvent(cursor + (cur / float(max(1, tot))) * spans["body"], "FlowHMR", m)
                    ),
                )
                cursor += spans["body"]
                self._on_log(f"[FlowHMR] Complete: {res_fh}")
            else:
                cmd = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "save_mhr_data.py"),
                    "--video", take.video_path,
                    "--output", str(body_npz),
                ] + trim_args
                if not cap_cfg.refine_hands:
                    cmd.append("--no-hands")
                if cap_cfg.capture_skip > 0:
                    cmd += ["--capture-skip", str(cap_cfg.capture_skip)]
                if cap_cfg.fov_mode == "EVERY":
                    cmd.append("--no-fov-cache")
                elif cap_cfg.fov_mode == "MANUAL" and cap_cfg.focal_mm > 0:
                    cmd += ["--focal-mm", f"{cap_cfg.focal_mm:.2f}"]
                if cap_cfg.multi_person:
                    cmd.append("--people")
                else:
                    track_npz = d / "tracking.npz"
                    t_mode = (cap_cfg.tracker_mode or "yolo_auto").strip().lower()
                    if t_mode == "sam31" and not track_npz.is_file():
                        from pipeline.sam31_tracker import track_person
                        self._on_log(f"\n=== Target Person Tracker (SAM 3.1 / ReID · prompt='{cap_cfg.tracker_prompt}') ===")
                        track_person(
                            take.video_path,
                            engine="sam31",
                            text_prompt=cap_cfg.tracker_prompt or "person",
                            output_npz=track_npz,
                            start_frame=take.start_frame,
                            max_frames=take.max_frames,
                        )
                    if track_npz.is_file() and t_mode != "yolo_auto":
                        cmd += ["--tracking-npz", str(track_npz)]
                    elif track_npz.is_file():
                        # Even in default mode, honor explicit user click-locked tracking.npz!
                        cmd += ["--tracking-npz", str(track_npz)]
                if cap_cfg.batch_size > 0:
                    cmd += ["--batch-size", str(cap_cfg.batch_size)]

                rc, _ = self._run_step(f"Body Capture ({cap_cfg.speed_preset.upper()} · CUDA)", cmd, env, cursor, spans["body"] * 0.85)
                if self._cancelled:
                    return False, "Capture cancelled."
                if rc != 0 or not body_npz.is_file():
                    return False, f"Body capture failed (exit {rc})."

                # Optional Moving-Camera Solver + Temporal World-Space Motion Refiner
                if cam_mode in ("visual_odometry", "vggt_omega_opt", "auto"):
                    from pipeline.camera_solver import apply_camera_trajectory_to_mhr, solve_camera_trajectory
                    self._on_log(f"\n=== Moving-Camera Solver ({cam_mode}) ===")
                    cam_res = solve_camera_trajectory(
                        take.video_path,
                        mode=cam_mode,
                        output_npz=cam_npz,
                        start_frame=take.start_frame,
                        max_frames=take.max_frames,
                    )
                    self._on_log(
                        f"[Camera Solver] mode={cam_res['mode']} · max_rot={float(cam_res.get('max_rotation_deg', 0.0)):.1f} deg"
                    )
                    if engine != "sam3d_temporal":
                        apply_camera_trajectory_to_mhr(body_npz, cam_npz)

                if engine == "sam3d_temporal":
                    from pipeline.flowhmr_engine import temporal_world_refine_mhr
                    self._on_log("\n=== Temporal World-Space Motion Refiner (Riemannian SO(3) + Depth De-Pump) ===")
                    tref = temporal_world_refine_mhr(
                        body_npz,
                        camera_npz_path=cam_npz if cam_npz.is_file() else None,
                        strength=float(cap_cfg.temporal_strength or 0.65),
                    )
                    self._on_log(
                        f"[Temporal Refiner] Jitter -{tref.get('jitter_reduction_pct', 0)}% · "
                        f"Depth pump -{tref.get('depth_pump_reduction_pct', 0)}%"
                    )
                cursor += spans["body"]

            take.body_npz = str(body_npz)
            take.capture_settings = asdict(cap_cfg)
            take.save()

        face_warning = ""
        hmc_ovl_ready = ""
        if want_face:
            ok_f, warn_f, hmc_ovl_ready = self._run_selected_face_pipeline(
                take=take,
                face_mode=face_mode,
                env=env,
                start_frame_body=take.start_frame,
                num_frames=n_frames,
                fps=float(take.video_fps or 24.0),
                face_start_frame=int(win["face_start"]),
                body_npz_for_crop=(take.body_npz if (cap_cfg.capture_body and face_mode == "body_cams") else ""),
                pct_base=cursor,
                pct_span=spans["face"],
            )
            cursor += spans["face"]
            if self._cancelled:
                return False, "Capture cancelled."
            if not ok_f:
                if cap_cfg.capture_body and take.body_npz:
                    face_warning = f" ({warn_f})"
                    self._on_log(f"[WARNING] {warn_f} — continuing with Body capture.")
                else:
                    return False, warn_f
            else:
                face_warning = warn_f
            take.capture_settings = asdict(cap_cfg)
            take.save()

        if cap_cfg.make_overlay and (take.body_npz or take.face_npz):
            # If Face-Only already rendered a crisp face overlay in _run_selected_face_pipeline, reuse it!
            if not cap_cfg.capture_body and hmc_ovl_ready and os.path.isfile(hmc_ovl_ready):
                shutil.copy2(hmc_ovl_ready, overlay_mp4)
                take.overlay_mp4 = str(overlay_mp4)
                take.save()
                cursor += spans["overlay"]
            else:
                ovl_video = (
                    take.face_cam.get("video_path")
                    if (not cap_cfg.capture_body and face_mode in ("hmc_video", "hmc_hybrid") and take.face_cam.get("video_path") and os.path.isfile(str(take.face_cam.get("video_path"))))
                    else take.video_path
                )
                has_body_ovl = bool(cap_cfg.capture_body and take.body_npz and os.path.isfile(take.body_npz))
                has_face_ovl = bool(
                    take.face_npz and os.path.isfile(take.face_npz)
                    and face_mode in ("body_cams", "body_cam_pick", "hmc_video", "hmc_hybrid")
                )
                if ovl_video and os.path.isfile(ovl_video) and (has_body_ovl or has_face_ovl):
                    cmd = [
                        str(VENV_PYTHON),
                        str(ROOT_DIR / "overlay_track.py"),
                        "--video", ovl_video,
                        "--output", str(overlay_mp4),
                    ]
                    if cap_cfg.multi_person and has_body_ovl and (d / "people.json").is_file():
                        cmd += ["--people", str(d)]
                    else:
                        if has_body_ovl:
                            cmd += ["--input", take.body_npz]
                        if has_face_ovl:
                            cmd += ["--face", take.face_npz]
                    rc, _ = self._run_step("Render 2D Overlay", cmd, env, cursor, spans["overlay"])
                    cursor += spans["overlay"]
                    if self._cancelled:
                        return False, "Cancelled during overlay."
                    if rc == 0 and overlay_mp4.is_file():
                        take.overlay_mp4 = str(overlay_mp4)
                        take.save()

        if run_bvh_after and bvh_cfg is not None:
            if not cap_cfg.capture_body and take.face_npz and os.path.isfile(take.face_npz):
                bvh_cfg.export_mode = "face"
            elif cap_cfg.capture_body and take.face_npz and os.path.isfile(take.face_npz) and bvh_cfg.export_mode == "body":
                bvh_cfg.export_mode = "both"
            ok_b, msg_b = self._run_bvh_inline(take, bvh_cfg, env, cursor, spans["bvh"])
            if not ok_b:
                return False, msg_b

        done_label = "Face-Only capture completed" if not cap_cfg.capture_body else "Mocap capture completed successfully"
        self._on_progress(ProgressEvent(100.0, "Complete", done_label + face_warning))
        return True, done_label + face_warning + "."

    # ------------------------------------------------------------------
    # Multi-Cam Capture Worker (2-6 Body Cameras A-F + User-Selectable Face)
    # ------------------------------------------------------------------
    def _execute_multicam_capture(
        self,
        take: TakeManifest,
        cap_cfg: CaptureConfig,
        bvh_cfg: BvhConfig | None,
        run_bvh_after: bool,
    ) -> tuple[bool, str]:
        enabled = take.enabled_cameras()
        if len(enabled) < 2:
            return self._execute_single_capture(take, cap_cfg, bvh_cfg, run_bvh_after)

        win = compute_shared_window(take)
        n_frames = int(win["effective_frames"])
        fps = float(win.get("fps") or take.video_fps or 24.0)
        if n_frames <= 0:
            return False, "No shared synchronized frames across enabled cameras. Check sync offsets."

        d = Path(take.take_dir)
        d.mkdir(parents=True, exist_ok=True)
        env = build_subprocess_env(
            cap_cfg.backend, cap_cfg.speed_preset,
            low_memory=cap_cfg.low_memory, resource_safety=cap_cfg.resource_safety,
        )
        face_mode = _resolve_face_mode(take, cap_cfg)
        mhr_model = CHECKPOINTS_DIR / "sam-3d-body-dinov3" / "assets" / "mhr_model.pt"

        # Face-Only capture on a Multi-Cam take: skip SAM 3D Body & 3D merge completely!
        if not cap_cfg.capture_body:
            if face_mode == "off":
                return False, "Enable Body capture or select a Face source first."
            # If user left face_mode as 'body_cams', route cleanly to primary enabled camera A!
            eff_mode = "body_cam_pick" if face_mode == "body_cams" else face_mode
            ok_f, warn_f, hmc_ovl = self._run_selected_face_pipeline(
                take=take,
                face_mode=eff_mode,
                env=env,
                start_frame_body=int(win["effective_start"]),
                num_frames=n_frames,
                fps=fps,
                face_start_frame=int(win["face_start"]),
                body_npz_for_crop="",
                pct_base=0.0,
                pct_span=72.0,
            )
            if self._cancelled:
                return False, "Cancelled during Face-Only capture."
            if not ok_f:
                return False, warn_f or "Face capture failed."
            take.capture_settings = asdict(cap_cfg)
            take.save()

            if cap_cfg.make_overlay and take.face_npz and os.path.isfile(take.face_npz):
                out_ovl = d / "overlay.mp4"
                if hmc_ovl and os.path.isfile(hmc_ovl):
                    shutil.copy2(hmc_ovl, out_ovl)
                    take.overlay_mp4 = str(out_ovl)
                    take.save()
                elif eff_mode == "body_cam_pick":
                    fc = normalize_face_cam(take.face_cam)
                    pick_id = str(fc.get("body_cam_id") or enabled[0]["id"]).upper()
                    picked = next((c for c in enabled if c["id"] == pick_id), enabled[0])
                    cmd_o = [
                        str(VENV_PYTHON),
                        str(ROOT_DIR / "overlay_track.py"),
                        "--video", picked["video_path"],
                        "--face", take.face_npz,
                        "--output", str(out_ovl),
                    ]
                    rc_o, _ = self._run_step(f"Face Overlay (Cam {picked['id']})", cmd_o, env, 72.0, 14.0)
                    if rc_o == 0 and out_ovl.is_file():
                        take.overlay_mp4 = str(out_ovl)
                        take.save()

            if run_bvh_after and bvh_cfg is not None:
                bvh_cfg.export_mode = "face"
                ok_b, msg_b = self._run_bvh_inline(take, bvh_cfg, env, 86.0, 14.0)
                if not ok_b:
                    return False, msg_b

            self._on_progress(ProgressEvent(100.0, "Complete", "Face-Only capture ready" + warn_f))
            return True, "Face-Only capture complete" + warn_f + "."

        # Allocate progress spans cleanly across all stages
        n_cams = len(enabled)
        w_body_all = 62.0 if cap_cfg.capture_body else 0.0
        w_merge = 8.0 if cap_cfg.capture_body else 0.0
        w_face = 12.0 if face_mode != "off" else 0.0
        w_ovl = 10.0 if cap_cfg.make_overlay else 0.0
        w_bvh = 8.0 if (run_bvh_after and bvh_cfg is not None) else 0.0
        tot_w = max(1.0, w_body_all + w_merge + w_face + w_ovl + w_bvh)

        s_body_total = w_body_all / tot_w * 100.0
        s_body_each = s_body_total / n_cams
        s_merge = w_merge / tot_w * 100.0
        s_face = w_face / tot_w * 100.0
        s_ovl = w_ovl / tot_w * 100.0
        s_bvh = w_bvh / tot_w * 100.0
        cursor = 0.0

        self._on_log(
            f"\n=== Nova Cap Multi-Cam Studio ({n_cams} Body Cams, {n_frames} shared frames @ {fps:.2f} fps, "
            f"Preset={cap_cfg.speed_preset.upper()}, Face={face_mode}) ==="
        )

        # Sequential per-camera folders named strictly cam_a, cam_b, ..., cam_f in merge order
        # so pipeline/modes.py & pipeline/capture_camera.py always find cam_a..cam_f!
        merge_dirs: list[Path] = []
        cam_meta_for_ovl: list[tuple[str, Path, dict[str, Any]]] = []
        uncached_jobs: list[dict[str, Any]] = []
        uncached_meta: list[tuple[str, Path, dict[str, Any]]] = []
        cache_hits = 0

        for idx, cam in enumerate(enabled):
            merge_letter = CAMERA_LETTERS[idx]  # A, B, C, D, E, F
            orig_id = cam["id"]
            cam_dir = d / f"cam_{merge_letter.lower()}"
            cam_dir.mkdir(parents=True, exist_ok=True)
            c_start = int(win["cam_starts"][orig_id])
            focal = float(cam.get("focal_mm") or cap_cfg.focal_mm or 28.0)

            sig = _cam_cache_signature(
                video_path=cam["video_path"],
                start_frame=c_start,
                max_frames=n_frames,
                focal_mm=focal,
                refine_hands=cap_cfg.refine_hands,
                capture_skip=cap_cfg.capture_skip,
                multi_person=cap_cfg.multi_person,
                speed_preset=cap_cfg.speed_preset,
            )

            if cap_cfg.capture_body:
                if not cap_cfg.force_recapture and _cam_cache_matches(cam_dir, sig):
                    cache_hits += 1
                    self._on_log(f"[Cache Hit] Cam {orig_id} (-> slot {merge_letter}) already captured — reusing mhr_frames.npz")
                    cursor += s_body_each
                    self._on_progress(
                        ProgressEvent(cursor, f"Cam {orig_id} (Cached)", "Reusing cached GPU body capture")
                    )
                else:
                    uncached_jobs.append({
                        "cam_id": orig_id,
                        "video": cam["video_path"],
                        "output": str(cam_dir / "mhr_frames.npz"),
                        "start_frame": c_start,
                        "max_frames": n_frames,
                        "focal_mm": round(focal, 2),
                        "no_hands": not cap_cfg.refine_hands,
                        "capture_skip": cap_cfg.capture_skip,
                        "no_fov_cache": False,
                        "people": cap_cfg.multi_person,
                        "batch_size": cap_cfg.batch_size,
                    })
                    uncached_meta.append((orig_id, cam_dir, sig))

            merge_dirs.append(cam_dir)
            cam_meta_for_ovl.append((merge_letter, cam_dir, cam))

        # 1b. Single-Load Multi-Cam GPU Worker: loads SAM 3D Body + YOLO11 ONCE for all uncached cameras!
        if cap_cfg.capture_body and uncached_jobs:
            uncached_span = s_body_each * len(uncached_jobs)
            jobs_file = d / "multicam_jobs.json"
            jobs_file.write_text(json.dumps(uncached_jobs, indent=2), encoding="utf-8")
            cmd_mc = [
                str(VENV_PYTHON),
                str(ROOT_DIR / "save_mhr_data.py"),
                "--jobs-json", str(jobs_file),
            ]
            cam_list_str = ", ".join(j["cam_id"] for j in uncached_jobs)
            rc, _ = self._run_step(
                f"Multi-Cam GPU Worker ({cam_list_str} · {cap_cfg.speed_preset.upper()})",
                cmd_mc,
                env,
                cursor,
                uncached_span,
            )
            cursor += uncached_span
            if self._cancelled:
                return False, "Multi-cam capture cancelled."
            if rc != 0:
                return False, f"Multi-cam GPU body worker failed (exit {rc})."
            for orig_id, cam_dir, sig in uncached_meta:
                if not (cam_dir / "mhr_frames.npz").is_file():
                    return False, f"Body capture missing output for Cam {orig_id}."
                _write_cam_cache(cam_dir, sig)

        # 1c. If face_mode == "body_cams", capture face per body camera before merge!
        if face_mode == "body_cams":
            for idx, (merge_letter, cam_dir, cam) in enumerate(cam_meta_for_ovl):
                orig_id = cam["id"]
                c_start = int(win["cam_starts"][orig_id])
                f_out = cam_dir / "face_frames.npz"
                cmd_f = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "save_face_data.py"),
                    "--video", cam["video_path"],
                    "--output", str(f_out),
                    "--start-frame", str(c_start),
                    "--max-frames", str(n_frames),
                    "--body", str(cam_dir / "mhr_frames.npz"),
                ]
                rc_f, _ = self._run_step(
                    f"Face Cam {orig_id} ({idx + 1}/{n_cams})",
                    cmd_f,
                    env,
                    cursor,
                    s_face / n_cams,
                )
                cursor += s_face / n_cams
                if self._cancelled:
                    return False, "Cancelled during body-cam face capture."
                if rc_f != 0:
                    self._on_log(f"[Info] Cam {orig_id}: no face detected (normal for side/back cameras).")
                    if f_out.is_file():
                        f_out.unlink()

        # 2. Merge all 2..6 cameras with BlendCap's anisotropic 3D fusion + fine sync!
        # Since every camera was already cut to its exact synchronized `c_start`, sync-offset is 0 for all!
        if cap_cfg.capture_body:
            cmd_merge = [
                str(VENV_PYTHON),
                "-m",
                "pipeline.two_camera_merge",
                *[str(p) for p in merge_dirs],
                "-o", str(d),
                "--sync-offset", *(["0"] * (n_cams - 1)),
                "--mhr-model", str(mhr_model),
            ]
            rc_m, tail_m = self._run_step(
                f"3D Multi-Cam Merge ({n_cams} Cams)",
                cmd_merge,
                env,
                cursor,
                s_merge,
            )
            cursor += s_merge
            if self._cancelled:
                return False, "Cancelled during multi-cam merge."
            if rc_m != 0 or not (d / "mhr_frames.npz").is_file():
                return False, f"Multi-cam 3D merge failed (exit {rc_m})."

            take.body_npz = str(d / "mhr_frames.npz")
            if (d / "calibration.npz").is_file():
                take.calibration_npz = str(d / "calibration.npz")
            if face_mode == "body_cams" and (d / "face_frames.npz").is_file():
                take.face_npz = str(d / "face_frames.npz")

            # Store key calibration diagnostics from merge output
            sync_notes = [ln.strip() for ln in tail_m if "Fine sync:" in ln or "floor:" in ln or "disagree" in ln]
            take.multicam_summary = {
                "cameras_merged": n_cams,
                "enabled_ids": [c["id"] for c in enabled],
                "shared_frames": n_frames,
                "cache_hits": cache_hits,
                "notes": sync_notes[-10:],
            }
            take.capture_settings = asdict(cap_cfg)
            take.save()

        # 3. Dedicated Face Source (HMC Video, HMC Hybrid + wav2arkit, Specific Body Cam, Audio Only, or CSV)
        face_warning = ""
        hmc_overlay_path = ""
        if face_mode not in ("off", "body_cams"):
            ok_f, warn_f, hmc_overlay_path = self._run_selected_face_pipeline(
                take=take,
                face_mode=face_mode,
                env=env,
                start_frame_body=int(win["effective_start"]),
                num_frames=n_frames,
                fps=fps,
                face_start_frame=int(win["face_start"]),
                body_npz_for_crop="",
                pct_base=cursor,
                pct_span=s_face,
            )
            cursor += s_face
            if self._cancelled:
                return False, "Cancelled during Face capture."
            if not ok_f:
                face_warning = f" ({warn_f})"
                self._on_log(f"[WARNING] {warn_f} — keeping merged Multi-Cam body.")
            else:
                face_warning = warn_f
            take.save()

        # 4. Per-camera 2D overlays + Multiview 2x2 / 3x2 (+ HMC) Stitch
        if cap_cfg.make_overlay:
            tiles: list[tuple[str, str, int, int]] = []
            per_ovl = (s_ovl * 0.72) / max(1, n_cams)
            for merge_letter, cam_dir, cam in cam_meta_for_ovl:
                c_ovl = cam_dir / "overlay.mp4"
                c_body = cam_dir / "mhr_frames.npz"
                c_face = cam_dir / "face_frames.npz"
                if c_body.is_file():
                    cmd_o = [
                        str(VENV_PYTHON),
                        str(ROOT_DIR / "overlay_track.py"),
                        "--video", cam["video_path"],
                        "--input", str(c_body),
                        "--output", str(c_ovl),
                    ]
                    if face_mode == "body_cams" and c_face.is_file():
                        cmd_o += ["--face", str(c_face)]
                    rc_o, _ = self._run_step(f"Overlay Cam {cam['id']}", cmd_o, env, cursor, per_ovl)
                    cursor += per_ovl
                    if self._cancelled:
                        return False, "Cancelled during multiview overlay."
                    if rc_o == 0 and c_ovl.is_file():
                        tiles.append((
                            f"{cam['id']}",
                            str(c_ovl),
                            int(cam.get("width") or 1920),
                            int(cam.get("height") or 1080),
                        ))
            if hmc_overlay_path and os.path.isfile(hmc_overlay_path):
                fc = normalize_face_cam(take.face_cam)
                tiles.append(("FACE", hmc_overlay_path, int(fc.get("width") or 1080), int(fc.get("height") or 1920)))

            if tiles:
                layout = _build_multiview_layout(tiles, fps=fps)
                layout_path = d / "overlay_layout.json"
                layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
                out_ovl = d / "overlay.mp4"
                cmd_mv = [
                    str(VENV_PYTHON),
                    str(ROOT_DIR / "multicam_overlay.py"),
                    "--layout", str(layout_path),
                    "--output", str(out_ovl),
                ]
                rc_mv, _ = self._run_step("Stitch Multiview Overlay", cmd_mv, env, cursor, s_ovl * 0.28)
                cursor += s_ovl * 0.28
                if rc_mv == 0 and out_ovl.is_file():
                    take.overlay_mp4 = str(out_ovl)
                    take.save()

        # 5. Export Merged Multi-Cam BVH + Multi-View Camera JSON (a..f)
        if run_bvh_after and bvh_cfg is not None:
            if take.face_npz and os.path.isfile(take.face_npz) and bvh_cfg.export_mode == "body":
                bvh_cfg.export_mode = "both"
            ok_b, msg_b = self._run_bvh_inline(take, bvh_cfg, env, cursor, s_bvh)
            if not ok_b:
                return False, msg_b

        self._on_progress(ProgressEvent(100.0, "Multi-Cam Complete", f"{n_cams}-Cam take ready" + face_warning))
        return True, f"Multi-Cam ({n_cams} cams) capture complete" + face_warning + "."

    def _run_bvh_inline(
        self,
        take: TakeManifest,
        bvh_cfg: BvhConfig,
        env: dict[str, str],
        pct_base: float,
        pct_span: float,
    ) -> tuple[bool, str]:
        cmd, bvh_path, cam_sidecar, stem = build_bvh_command(take, bvh_cfg)
        rc, _ = self._run_step("Generate BVH", cmd, env, pct_base, pct_span)
        if self._cancelled:
            return False, "Cancelled during BVH export."
        if rc != 0 or not bvh_path.is_file():
            return False, f"BVH export failed (exit {rc})."
        take.bvh_path = str(bvh_path)
        take.bvh_stem = stem
        if cam_sidecar.is_file():
            take.camera_json = str(cam_sidecar)
        take.bvh_settings = asdict(bvh_cfg)
        take.save()
        return True, f"Generated {bvh_path.name}"

    def _worker_bvh(self, take: TakeManifest, bvh_cfg: BvhConfig):
        try:
            env = build_subprocess_env("GPU")
            ok, msg = self._run_bvh_inline(take, bvh_cfg, env, 0.0, 100.0)
            if ok:
                self._on_progress(ProgressEvent(100.0, "BVH Ready", Path(take.bvh_path).name))
            self._finish(ok, msg, take)
        except Exception as exc:
            self._finish(False, f"BVH error: {exc}", take)

    def _finish(self, ok: bool, msg: str, take: TakeManifest):
        self._running = False
        self._on_done(ok, msg, take)


# ---------------------------------------------------------------------------
# Overnight Film Batch Queue Manager
# ---------------------------------------------------------------------------
@dataclass
class BatchItem:
    item_id: str
    clip_name: str
    display_name: str
    take_type: str
    camera_count: int
    face_mode: str
    est_minutes: float
    cap_cfg: dict[str, Any] = field(default_factory=dict)
    bvh_cfg: dict[str, Any] = field(default_factory=dict)
    run_bvh_after: bool = True
    status: str = "pending"   # pending | running | done | failed | skipped
    message: str = ""
    started_at: str = ""
    finished_at: str = ""


class BatchQueueManager:
    """Runs queued studio takes sequentially overnight with keep-awake & error isolation."""

    def __init__(
        self,
        runner: PipelineRunner,
        resolve_take: Callable[[str], TakeManifest | None],
        on_update: Callable[[dict[str, Any]], None],
        on_take_done: Callable[[bool, str, TakeManifest], None],
        on_log: Callable[[str], None],
    ):
        self._runner = runner
        self._resolve_take = resolve_take
        self._on_update = on_update
        self._on_take_done = on_take_done
        self._on_log = on_log
        self._lock = threading.Lock()
        self._items: list[BatchItem] = []
        self._running = False
        self._stop_requested = False

    @property
    def is_running(self) -> bool:
        return self._running

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = [asdict(it) for it in self._items]
            pending_min = sum(it.est_minutes for it in self._items if it.status in ("pending", "running"))
            done_n = sum(1 for it in self._items if it.status == "done")
            fail_n = sum(1 for it in self._items if it.status == "failed")
            return {
                "running": self._running,
                "total": len(items),
                "done": done_n,
                "failed": fail_n,
                "est_remaining_min": round(pending_min, 1),
                "items": items,
            }

    def add(
        self,
        take: TakeManifest,
        cap_cfg: dict[str, Any],
        bvh_cfg: dict[str, Any],
        run_bvh_after: bool = True,
    ) -> dict[str, Any]:
        win = compute_shared_window(take)
        n_frames = max(1, int(win["effective_frames"] or take.video_frames or 100))
        n_cams = len(take.enabled_cameras()) if take.take_type == "multicam" else 1
        skip = int(cap_cfg.get("capture_skip") or 0)
        preset = str(cap_cfg.get("speed_preset") or "quality").lower()
        refine = bool(cap_cfg.get("refine_hands", False))
        spf_map = {"quality": 0.12, "fast": 0.08, "turbo": 0.06}
        spf = spf_map.get(preset, 0.12) * (2.4 if refine else 1.0)
        eff_frames = n_frames / float(skip + 1)
        est_sec = eff_frames * n_cams * spf + 22.0
        fmode = str(cap_cfg.get("face_mode") or take.face_cam.get("mode") or "off")
        if fmode != "off":
            est_sec += n_frames * 0.04
        item = BatchItem(
            item_id=f"q_{int(time.time() * 1000)}_{len(self._items)}",
            clip_name=take.clip_name,
            display_name=take.display_name or take.clip_name,
            take_type=take.take_type,
            camera_count=n_cams,
            face_mode=fmode,
            est_minutes=round(est_sec / 60.0, 1),
            cap_cfg=dict(cap_cfg),
            bvh_cfg=dict(bvh_cfg),
            run_bvh_after=bool(run_bvh_after),
        )
        with self._lock:
            self._items.append(item)
        snap = self.snapshot()
        self._on_update(snap)
        return snap

    def remove(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            self._items = [it for it in self._items if not (it.item_id == item_id and it.status != "running")]
        snap = self.snapshot()
        self._on_update(snap)
        return snap

    def clear_finished(self) -> dict[str, Any]:
        with self._lock:
            self._items = [it for it in self._items if it.status in ("pending", "running")]
        snap = self.snapshot()
        self._on_update(snap)
        return snap

    def start(self) -> bool:
        with self._lock:
            if self._running or self._runner.is_running:
                return False
            if not any(it.status == "pending" for it in self._items):
                return False
            self._running = True
            self._stop_requested = False
        threading.Thread(target=self._loop, daemon=True, name="NovaCapBatchQueue").start()
        return True

    def stop(self):
        self._stop_requested = True
        if self._runner.is_running:
            self._runner.cancel()

    def _loop(self):
        _set_windows_keep_awake(True)
        self._on_log("\n=== [Batch Queue] Starting overnight studio render queue (Windows sleep prevented) ===")
        self._on_update(self.snapshot())
        try:
            while not self._stop_requested:
                with self._lock:
                    nxt = next((it for it in self._items if it.status == "pending"), None)
                    if nxt is None:
                        break
                    nxt.status = "running"
                    nxt.started_at = time.strftime("%H:%M:%S")
                    nxt.message = "Processing..."
                self._on_update(self.snapshot())

                take = self._resolve_take(nxt.clip_name)
                if take is None:
                    with self._lock:
                        nxt.status = "failed"
                        nxt.message = "Take not found on disk"
                        nxt.finished_at = time.strftime("%H:%M:%S")
                    self._on_update(self.snapshot())
                    continue

                valid_cap = {f.name for f in CaptureConfig.__dataclass_fields__.values()}
                valid_bvh = {f.name for f in BvhConfig.__dataclass_fields__.values()}
                cap_cfg = CaptureConfig(**{k: v for k, v in nxt.cap_cfg.items() if k in valid_cap})
                bvh_cfg = BvhConfig(**{k: v for k, v in nxt.bvh_cfg.items() if k in valid_bvh})

                self._on_log(f"\n>>> [Batch Queue] Running '{nxt.display_name}' ({nxt.camera_count} cam, face={nxt.face_mode})")
                ok, msg = self._runner.run_capture_sync(
                    take, cap_cfg, bvh_cfg=bvh_cfg, run_bvh_after=nxt.run_bvh_after
                )
                with self._lock:
                    nxt.status = "done" if ok else ("skipped" if self._stop_requested else "failed")
                    nxt.message = msg
                    nxt.finished_at = time.strftime("%H:%M:%S")
                self._on_take_done(ok, msg, take)
                self._on_update(self.snapshot())
        finally:
            _set_windows_keep_awake(False)
            with self._lock:
                self._running = False
            self._on_log("\n=== [Batch Queue] Queue finished (Windows power management restored) ===")
            self._on_update(self.snapshot())
