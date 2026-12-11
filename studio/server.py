"""FastAPI + SSE backend powering Nova Cap v3.0 (Single-Cam, 2-6 Multi-Cam, Android HMC Hybrid Face, Batch Queue)."""
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import (
    APP_NAME,
    CAMERA_LETTERS,
    DEFAULT_BRIDGE_HOST,
    DEFAULT_BRIDGE_PORT,
    MAX_BODY_CAMERAS,
    ROOT_DIR,
    STUDIO_VERSION,
    TAKES_DIR,
)
from .audio_sync import conform_video_to_cfr, probe_media_extended, sync_clips_by_audio
from .bridge_client import BridgeClient, launch_blender
from .exporters import (
    DEFAULT_UE5_UDP_HOST,
    DEFAULT_UE5_UDP_PORT,
    UnrealLiveLinkUDPSender,
    export_take_fbx,
    export_ue5_livelink_face_csv,
)
from .face_hybrid import reblend_cached_face_npz, wav2arkit_status
from .gpu_monitor import GpuMonitor
from .live_stream import (
    DEFAULT_LIVE_STREAM_HOST,
    DEFAULT_LIVE_STREAM_PORT,
    LiveBoneStreamServer,
    PreparedStreamTake,
    prepare_stream_take,
)
from .runner import (
    BatchQueueManager,
    BvhConfig,
    CaptureConfig,
    PipelineRunner,
    ProgressEvent,
    ensure_face_bvh_sync,
)
from .skeleton_data import (
    load_2d_keypoints,
    load_detection_heatmap,
    load_face_hud_data,
    load_npz_3d,
    parse_bvh_3d,
)
from .takes import (
    TakeManifest,
    compute_shared_window,
    create_or_open_take,
    create_or_update_multicam_take,
    delete_take,
    import_existing_cache_folder,
    list_takes,
    normalize_cameras,
    normalize_face_cam,
)
from .video_player import probe_video

WEB_DIR = Path(__file__).resolve().parent / "web"
SETTINGS_FILE = ROOT_DIR / ".tools" / "studio_settings.json"
RIG_PRESETS_FILE = ROOT_DIR / ".tools" / "novacap_rig_presets.json"


# ---------------------------------------------------------------------------
# Fast Thread-Safe OpenCV Frame Reader Cache (supports ALL codecs incl. mp4v)
# ---------------------------------------------------------------------------
class _VideoFrameCache:
    def __init__(self, max_handles: int = 8):
        self._lock = threading.Lock()
        self._handles: dict[str, tuple[cv2.VideoCapture, int]] = {}
        self._order: list[str] = []
        self._max = max_handles

    def close_path(self, path: str):
        norm = os.path.normcase(os.path.abspath(path))
        with self._lock:
            item = self._handles.pop(norm, None)
            if item:
                try:
                    item[0].release()
                except Exception:
                    pass
            if norm in self._order:
                self._order.remove(norm)

    def close_all(self):
        with self._lock:
            for cap, _ in self._handles.values():
                try:
                    cap.release()
                except Exception:
                    pass
            self._handles.clear()
            self._order.clear()

    def read_bgr(self, path: str, frame_idx: int, max_w: int = 1280) -> np.ndarray | None:
        if not path or not os.path.isfile(path):
            return None
        norm = os.path.normcase(os.path.abspath(path))
        with self._lock:
            entry = self._handles.get(norm)
            if entry is None:
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    return None
                next_pos = 0
                if len(self._order) >= self._max:
                    evict = self._order.pop(0)
                    old = self._handles.pop(evict, None)
                    if old:
                        try:
                            old[0].release()
                        except Exception:
                            pass
                self._order.append(norm)
            else:
                cap, next_pos = entry

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target = max(0, min(int(frame_idx), max(0, total - 1)))
            if target != next_pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                cap.release()
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    self._handles.pop(norm, None)
                    if norm in self._order:
                        self._order.remove(norm)
                    return None
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    self._handles[norm] = (cap, target)
                    return None
            self._handles[norm] = (cap, target + 1)

        h, w = bgr.shape[:2]
        if max_w > 0 and w > max_w:
            scale = max_w / float(w)
            bgr = cv2.resize(bgr, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return bgr

    def read_jpeg(self, path: str, frame_idx: int, max_w: int = 1280, quality: int = 82) -> bytes | None:
        bgr = self.read_bgr(path, frame_idx, max_w=max_w)
        if bgr is None:
            return None
        ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok_enc else None


# ---------------------------------------------------------------------------
# SSE Broadcaster & App State
# ---------------------------------------------------------------------------
class _StudioState:
    def __init__(self):
        self.gpu_monitor = GpuMonitor(interval=2.0)
        self.frame_cache = _VideoFrameCache(max_handles=8)
        self.takes_by_clip: dict[str, TakeManifest] = {}
        self.log_history: list[str] = []
        self.last_progress: dict[str, Any] = {
            "running": False,
            "pct": 0.0,
            "stage": "Idle",
            "detail": "Ready on CUDA GPU",
            "fps": 0.0,
            "eta_sec": -1.0,
        }
        self._subs_lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []
        self.ever_connected: bool = False
        self.last_disconnect_at: float = 0.0
        self.bridge_port: int = DEFAULT_BRIDGE_PORT
        self.live_stream = LiveBoneStreamServer(DEFAULT_LIVE_STREAM_HOST, DEFAULT_LIVE_STREAM_PORT)
        self.ue5_udp = UnrealLiveLinkUDPSender(DEFAULT_UE5_UDP_HOST, DEFAULT_UE5_UDP_PORT)
        self.active_stream_take: PreparedStreamTake | None = None
        from pipeline.model_registry import ModelDownloadManager
        self.model_downloads = ModelDownloadManager(on_event=lambda snap: self.broadcast("model_download", snap))

        self.runner = PipelineRunner(
            on_log=self._on_log,
            on_progress=self._on_progress,
            on_done=self._on_done,
        )
        self.batch_queue = BatchQueueManager(
            runner=self.runner,
            resolve_take=self.resolve_take,
            on_update=lambda snap: self.broadcast("queue", snap),
            on_take_done=self._on_done,
            on_log=self._on_log,
        )

    def broadcast(self, event: str, data: Any):
        msg = (event, data)
        with self._subs_lock:
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._subs_lock:
            self._subscribers.append(q)
            self.ever_connected = True
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._subs_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)
            if not self._subscribers:
                self.last_disconnect_at = time.time()

    @property
    def active_clients(self) -> int:
        with self._subs_lock:
            return len(self._subscribers)

    def _on_log(self, line: str):
        self.log_history.append(line)
        if len(self.log_history) > 600:
            self.log_history = self.log_history[-450:]
        self.broadcast("log", {"line": line})

    def _on_progress(self, ev: ProgressEvent):
        self.last_progress = {
            "running": self.runner.is_running or self.batch_queue.is_running,
            "pct": round(ev.pct, 1),
            "stage": ev.stage,
            "detail": ev.detail,
            "fps": round(ev.fps, 2),
            "eta_sec": round(ev.eta_sec, 1),
        }
        self.broadcast("progress", self.last_progress)

    def _on_done(self, ok: bool, msg: str, take: TakeManifest):
        take.refresh_artifacts()
        self.takes_by_clip[take.clip_name] = take
        self.frame_cache.close_all()
        self.last_progress = {
            "running": self.batch_queue.is_running,
            "pct": 100.0 if ok else self.last_progress.get("pct", 0.0),
            "stage": "Complete" if ok else "Error",
            "detail": msg,
            "fps": 0.0,
            "eta_sec": -1.0,
        }
        self.broadcast("done", {"ok": ok, "message": msg, "take": _serialize_take(take)})

    def resolve_take(self, clip_name: str) -> TakeManifest | None:
        if clip_name in self.takes_by_clip:
            t = self.takes_by_clip[clip_name]
            t.refresh_artifacts()
            return t
        for t in list_takes():
            self.takes_by_clip[t.clip_name] = t
            if t.clip_name == clip_name:
                return t
        return None


def _serialize_take(t: TakeManifest) -> dict[str, Any]:
    t.refresh_artifacts()
    d = asdict(t)
    d["badges"] = t.badges()
    d["has_body"] = bool(t.body_npz and os.path.isfile(t.body_npz))
    d["has_face"] = bool(t.face_npz and os.path.isfile(t.face_npz))
    d["has_bvh"] = bool(t.bvh_path and os.path.isfile(t.bvh_path))
    d["has_face_bvh"] = bool(t.find_face_bvh())
    d["is_face_only"] = t.is_face_only()
    d["has_camera"] = bool(t.camera_json and os.path.isfile(t.camera_json))
    d["has_overlay"] = bool(t.overlay_mp4 and os.path.isfile(t.overlay_mp4))
    d["has_preview"] = bool(t.preview_mp4 and os.path.isfile(t.preview_mp4))
    d["has_calibration"] = bool(t.calibration_npz and os.path.isfile(t.calibration_npz))
    d["bvh_filename"] = Path(t.bvh_path).name if d["has_bvh"] else ""
    d["video_filename"] = Path(t.video_path).name if t.video_path else ""
    d["camera_views"] = t.available_camera_views()
    d["shared_window"] = compute_shared_window(t)
    # Check whether cached face_frames.npz has hybrid dual tracks for instant live re-blend
    has_hybrid_tracks = False
    if d["has_face"]:
        try:
            with np.load(t.face_npz, allow_pickle=True) as z:
                has_hybrid_tracks = (
                    "face_blendshapes_video" in z.files and "face_blendshapes_audio" in z.files
                )
        except Exception:
            pass
    d["has_hybrid_tracks"] = has_hybrid_tracks
    return d


def _open_native_dialog(kind: str) -> Any:
    """Open a native Windows Explorer picker on top of the desktop app window."""
    import tkinter as tk
    from tkinter import filedialog

    result: list[Any] = [""]

    def _run():
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        try:
            if kind == "video":
                result[0] = filedialog.askopenfilename(
                    parent=root,
                    title="Select Video File — Nova Cap",
                    filetypes=[
                        ("Video Files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),
                        ("All Files", "*.*"),
                    ],
                ) or ""
            elif kind == "videos":
                files = filedialog.askopenfilenames(
                    parent=root,
                    title="Select 2-6 Studio Camera Videos — Nova Cap",
                    filetypes=[
                        ("Video Files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),
                        ("All Files", "*.*"),
                    ],
                )
                result[0] = list(files) if files else []
            elif kind == "audio":
                result[0] = filedialog.askopenfilename(
                    parent=root,
                    title="Select Dialogue Audio Track (WAV / M4A / MP3)",
                    filetypes=[
                        ("Audio / Video", "*.wav *.m4a *.mp3 *.flac *.ogg *.mp4 *.mov"),
                        ("All Files", "*.*"),
                    ],
                ) or ""
            elif kind == "csv":
                result[0] = filedialog.askopenfilename(
                    parent=root,
                    title="Select ARKit 52 CSV (Live Link Face / MetaHuman Animator)",
                    filetypes=[
                        ("CSV Files", "*.csv"),
                        ("All Files", "*.*"),
                    ],
                ) or ""
            elif kind == "model":
                result[0] = filedialog.askopenfilename(
                    parent=root,
                    title="Select AI Model Checkpoint — Nova Cap Model Manager",
                    filetypes=[
                        ("Model Weights", "*.ckpt *.pt *.pth *.safetensors *.npz *.tar *.yml *.yaml *.json"),
                        ("All Files", "*.*"),
                    ],
                ) or ""
            else:
                result[0] = filedialog.askdirectory(
                    parent=root,
                    title="Select BlendCap / Nova Cap Take Folder",
                ) or ""
        finally:
            root.destroy()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=180)
    return result[0]


# ---------------------------------------------------------------------------
# FastAPI App & Pydantic Schemas
# ---------------------------------------------------------------------------
STATE = _StudioState()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    TAKES_DIR.mkdir(parents=True, exist_ok=True)
    STATE.gpu_monitor.start()
    for t in list_takes():
        STATE.takes_by_clip[t.clip_name] = t
    try:
        yield
    finally:
        STATE.live_stream.stop()
        STATE.ue5_udp.stop()
        STATE.gpu_monitor.stop()
        STATE.frame_cache.close_all()
        if STATE.batch_queue.is_running:
            STATE.batch_queue.stop()
        elif STATE.runner.is_running:
            STATE.runner.cancel()


app = FastAPI(title=APP_NAME, version=STUDIO_VERSION, lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OpenVideoReq(BaseModel):
    video_path: str
    face_only: bool = False


class ProbeReq(BaseModel):
    path: str


class ImportCacheReq(BaseModel):
    folder: str


class TrimReq(BaseModel):
    start_frame: int = 0
    max_frames: int = 0


class MultiCamCreateReq(BaseModel):
    display_name: str = ""
    existing_clip: str = ""
    cameras: list[dict[str, Any]]
    face_cam: dict[str, Any] | None = None


class UpdateCamerasReq(BaseModel):
    cameras: list[dict[str, Any]]


class UpdateFaceConfigReq(BaseModel):
    face_cam: dict[str, Any]


class ReblendFaceReq(BaseModel):
    audio_mix: float = 0.75
    vad_threshold: float = 0.15
    audio_offset_frames: int = 0


class RigPresetReq(BaseModel):
    name: str
    cameras: list[dict[str, Any]]
    face_cam: dict[str, Any] | None = None


class AnalyzeReq(BaseModel):
    clip_name: str
    preview_step: int = 10
    capture_body: bool = True
    include_face: bool = False
    backend: str = "GPU"


class CaptureReq(BaseModel):
    clip_name: str
    capture_body: bool = True
    capture_face: bool = False
    face_mode: str = ""
    refine_hands: bool = False
    make_overlay: bool = True
    backend: str = "GPU"
    speed_preset: str = "quality"
    batch_size: int = 0
    capture_skip: int = 0
    fov_mode: str = "FIRST"
    focal_mm: float = 35.0
    multi_person: bool = False
    force_recapture: bool = False
    low_memory: bool = False
    resource_safety: bool = True
    body_engine: str = "sam3d_fast"
    camera_motion: str = "static"
    temporal_strength: float = 0.65
    tracker_mode: str = "yolo_auto"
    tracker_prompt: str = "person"
    run_bvh_after: bool = True
    bvh: dict[str, Any] | None = None


class BvhReq(BaseModel):
    clip_name: str
    export_mode: str = "body"
    include_hands: bool = True
    root_motion: bool = True
    rest_pose: str = "tpose"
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
    contact_mode: str = "flat"
    body_grounding: bool = False
    feet_define_floor: bool = False
    clean_tracking: bool = False
    hold_cropped_limbs: bool = False
    hand_solver: bool = False
    finger_boost: float = 1.0
    face_boost: float = 1.0


class ContactsSaveReq(BaseModel):
    mode: str = "flat"
    overrides: dict[str, list[list[int]]] = {}


class UpsampleFpsReq(BaseModel):
    target_fps: float = 30.0
    prefer_rife: bool = True


class BridgePushReq(BaseModel):
    clip_name: str
    port: int = DEFAULT_BRIDGE_PORT
    face_only_push: bool = False
    import_bvh: bool = True
    armature_name: str = ""
    set_retarget_source: bool = True
    target_rig: str = ""
    import_camera: bool = True
    camera_view: str = "a"           # a..f or "all"
    show_camera_footage: bool = True
    import_overlay: bool = False
    apply_face_shapekeys: bool = False
    target_mesh: str = ""
    face_boost: float = 1.0
    sync_scene: bool = True


class QueueAddReq(BaseModel):
    clip_name: str
    capture: dict[str, Any] = {}
    bvh: dict[str, Any] = {}
    run_bvh_after: bool = True


class SettingsReq(BaseModel):
    settings: dict[str, Any]


class StreamStartReq(BaseModel):
    clip_name: str
    tcp_port: int = DEFAULT_LIVE_STREAM_PORT
    enable_tcp: bool = True
    auto_connect_blender: bool = True
    bridge_port: int = DEFAULT_BRIDGE_PORT
    target_mesh: str = ""
    face_boost: float = 1.0
    enable_ue5_udp: bool = False
    ue5_host: str = DEFAULT_UE5_UDP_HOST
    ue5_port: int = DEFAULT_UE5_UDP_PORT
    initial_frame: int = 0
    face_only: bool = False


class StreamStopReq(BaseModel):
    disconnect_blender: bool = True
    bridge_port: int = DEFAULT_BRIDGE_PORT


class StreamFrameReq(BaseModel):
    frame: int = 0


class StreamBakeReq(BaseModel):
    bridge_port: int = DEFAULT_BRIDGE_PORT


class ExportFbxReq(BaseModel):
    profile: str = "ue5_mannequin"
    add_tpose: bool = False
    scale: float = 1.0
    include_livelink_csv: bool = False
    face_boost: float = 1.0


class ExportLiveLinkCsvReq(BaseModel):
    face_boost: float = 1.0
    fps_override: float = 0.0


class ModelDownloadReq(BaseModel):
    hf_token: str = ""


class ModelImportReq(BaseModel):
    source_path: str
    use_hardlink: bool = True
    verify_sha: bool = True


class SolveCameraReq(BaseModel):
    mode: str = "visual_odometry"
    apply_to_mhr: bool = True
    interval: int = 0


class TemporalRefineReq(BaseModel):
    strength: float = 0.65
    camera_mode: str = "static"
    remove_depth_pump: bool = True
    force: bool = True


class TrackPreviewReq(BaseModel):
    frame: int = 0
    clicks: list[dict[str, Any]] = []
    text_prompt: str = "person"


class TrackPersonReq(BaseModel):
    engine: str = "auto"          # auto | click_reid | sam31
    text_prompt: str = "person"
    clicks: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# Health, GPU & SSE Stream
# ---------------------------------------------------------------------------
@app.get("/api/health")
def api_health():
    return {
        "ok": True,
        "app_name": APP_NAME,
        "version": STUDIO_VERSION,
        "max_body_cameras": MAX_BODY_CAMERAS,
        "root": str(ROOT_DIR),
        "running": STATE.runner.is_running or STATE.batch_queue.is_running,
        "wav2arkit": wav2arkit_status(),
        "queue": STATE.batch_queue.snapshot(),
    }


@app.get("/api/gpu")
def api_gpu():
    st = STATE.gpu_monitor.get()
    return {
        "available": st.available,
        "name": st.name,
        "short_name": st.name.replace("NVIDIA GeForce ", ""),
        "vram_used_mb": st.vram_used_mb,
        "vram_total_mb": st.vram_total_mb,
        "vram_used_gb": round(st.vram_used_gb, 2),
        "vram_total_gb": round(st.vram_total_gb, 2),
        "vram_ratio": round(st.vram_ratio, 3),
        "gpu_util_pct": st.gpu_util_pct,
        "temp_c": st.temp_c,
    }


@app.get("/api/events")
def api_events():
    q = STATE.subscribe()

    def _gen():
        try:
            snap = {
                "progress": STATE.last_progress,
                "logs": STATE.log_history[-120:],
                "gpu": api_gpu(),
                "queue": STATE.batch_queue.snapshot(),
            }
            yield f"event: snapshot\ndata: {json.dumps(snap)}\n\n"
            last_gpu = 0.0
            while True:
                now = time.time()
                if now - last_gpu >= 2.0:
                    last_gpu = now
                    yield f"event: gpu\ndata: {json.dumps(api_gpu())}\n\n"
                try:
                    ev_name, data = q.get(timeout=0.5)
                    yield f"event: {ev_name}\ndata: {json.dumps(data)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            STATE.unsubscribe(q)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Native Windows Pickers & Media Probe
# ---------------------------------------------------------------------------
@app.post("/api/dialog/open-video")
def api_dialog_video():
    return {"path": _open_native_dialog("video")}


@app.post("/api/dialog/open-videos")
def api_dialog_videos():
    return {"paths": _open_native_dialog("videos")}


@app.post("/api/dialog/open-audio")
def api_dialog_audio():
    return {"path": _open_native_dialog("audio")}


@app.post("/api/dialog/open-csv")
def api_dialog_csv():
    return {"path": _open_native_dialog("csv")}


@app.post("/api/dialog/open-folder")
def api_dialog_folder():
    return {"path": _open_native_dialog("folder")}


@app.post("/api/media/probe")
def api_probe_media(req: ProbeReq):
    p = req.path.strip().strip('"')
    if not p or not os.path.isfile(p):
        raise HTTPException(400, f"File not found: {p}")
    return {"media": probe_media_extended(p)}


# ---------------------------------------------------------------------------
# Takes Management (Single-Cam + 2-6 Multi-Cam + Flexible Face/HMC)
# ---------------------------------------------------------------------------
@app.get("/api/takes")
def api_list_takes():
    disk_takes = list_takes()
    merged: dict[str, TakeManifest] = {t.clip_name: t for t in disk_takes}
    for k, v in STATE.takes_by_clip.items():
        if k not in merged:
            merged[k] = v
    STATE.takes_by_clip = merged
    items = sorted(merged.values(), key=lambda t: t.updated_at or "", reverse=True)
    return {"takes": [_serialize_take(t) for t in items]}


@app.post("/api/takes/open-video")
def api_open_video(req: OpenVideoReq):
    vpath = req.video_path.strip().strip('"')
    if not vpath or not os.path.isfile(vpath):
        raise HTTPException(400, f"Video file not found: {vpath}")
    info = probe_media_extended(vpath)
    if info["frames"] <= 0:
        raise HTTPException(400, f"OpenCV could not read frames from: {vpath}")
    default_fmode = (
        "hmc_hybrid"
        if (req.face_only and info.get("has_audio") and wav2arkit_status()["available"])
        else "body_cams"
    )
    take = create_or_open_take(
        vpath,
        meta={
            "fps": info["fps"],
            "frames": info["frames"],
            "width": info["width"],
            "height": info["height"],
            "has_audio": info.get("has_audio", False),
        },
        face_only=req.face_only,
        default_face_mode=default_fmode,
    )
    STATE.takes_by_clip[take.clip_name] = take
    return {"take": _serialize_take(take), "media": info}


@app.post("/api/takes/multicam")
def api_create_multicam_take(req: MultiCamCreateReq):
    if not req.cameras:
        raise HTTPException(400, "Add at least 1 camera video.")
    if len(req.cameras) > MAX_BODY_CAMERAS:
        raise HTTPException(400, f"Maximum {MAX_BODY_CAMERAS} body cameras supported.")

    enriched_cams: list[dict[str, Any]] = []
    for i, raw in enumerate(req.cameras):
        vpath = str(raw.get("video_path") or "").strip().strip('"')
        if not vpath or not os.path.isfile(vpath):
            raise HTTPException(400, f"Camera {CAMERA_LETTERS[i]} video not found: {vpath}")
        info = probe_media_extended(vpath)
        if info["frames"] <= 0:
            raise HTTPException(400, f"Could not decode frames from Camera {CAMERA_LETTERS[i]}: {vpath}")
        merged_cam = dict(raw)
        merged_cam["id"] = str(raw.get("id") or CAMERA_LETTERS[i]).upper()[:1]
        merged_cam["video_path"] = str(Path(vpath).resolve())
        merged_cam["fps"] = info["fps"]
        merged_cam["frames"] = info["frames"]
        merged_cam["width"] = info["width"]
        merged_cam["height"] = info["height"]
        merged_cam["has_audio"] = info["has_audio"]
        merged_cam["vfr_warning"] = info["vfr_warning"]
        merged_cam["vfr_detail"] = info["vfr_detail"]
        enriched_cams.append(merged_cam)

    fc = normalize_face_cam(req.face_cam)
    if fc.get("video_path"):
        fv = str(fc["video_path"]).strip().strip('"')
        if os.path.isfile(fv):
            finfo = probe_media_extended(fv)
            fc["video_path"] = str(Path(fv).resolve())
            fc["fps"] = finfo["fps"]
            fc["frames"] = finfo["frames"]
            fc["width"] = finfo["width"]
            fc["height"] = finfo["height"]
            fc["has_audio"] = finfo["has_audio"]
            fc["vfr_warning"] = finfo["vfr_warning"]
            fc["vfr_detail"] = finfo["vfr_detail"]

    take = create_or_update_multicam_take(
        display_name=req.display_name,
        cameras=enriched_cams,
        face_cam=fc,
        existing_clip=req.existing_clip,
    )
    STATE.takes_by_clip[take.clip_name] = take
    return {"take": _serialize_take(take)}


@app.post("/api/takes/{clip_name}/cameras")
def api_update_cameras(clip_name: str, req: UpdateCamerasReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    enriched: list[dict[str, Any]] = []
    for i, raw in enumerate(req.cameras[:MAX_BODY_CAMERAS]):
        c = dict(raw)
        vp = str(c.get("video_path") or "").strip().strip('"')
        if vp and os.path.isfile(vp) and int(c.get("frames") or 0) <= 0:
            info = probe_media_extended(vp)
            c.update({
                "video_path": str(Path(vp).resolve()),
                "fps": info["fps"],
                "frames": info["frames"],
                "width": info["width"],
                "height": info["height"],
                "has_audio": info["has_audio"],
                "vfr_warning": info["vfr_warning"],
                "vfr_detail": info["vfr_detail"],
            })
        enriched.append(c)

    take.cameras = normalize_cameras(enriched)
    take.take_type = "multicam" if len(take.cameras) >= 2 else "single"
    en = take.enabled_cameras()
    if en:
        take.video_path = en[0]["video_path"]
        take.video_fps = float(en[0].get("fps") or take.video_fps)
        take.video_width = int(en[0].get("width") or take.video_width)
        take.video_height = int(en[0].get("height") or take.video_height)
    win = compute_shared_window(take)
    take.video_frames = int(win["shared_frames"] or take.video_frames)
    take.save()
    return {"take": _serialize_take(take)}


@app.post("/api/takes/{clip_name}/face-config")
def api_update_face_config(clip_name: str, req: UpdateFaceConfigReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    fc = normalize_face_cam(req.face_cam)
    vp = str(fc.get("video_path") or "").strip().strip('"')
    if vp and os.path.isfile(vp):
        info = probe_media_extended(vp)
        fc["video_path"] = str(Path(vp).resolve())
        fc["fps"] = info["fps"]
        fc["frames"] = info["frames"]
        fc["width"] = info["width"]
        fc["height"] = info["height"]
        fc["has_audio"] = info["has_audio"]
        fc["vfr_warning"] = info["vfr_warning"]
        fc["vfr_detail"] = info["vfr_detail"]
    for extra_key in ("external_audio_path", "arkit_csv_path"):
        ep = str(fc.get(extra_key) or "").strip().strip('"')
        if ep and os.path.isfile(ep):
            fc[extra_key] = str(Path(ep).resolve())
    take.face_cam = fc
    win = compute_shared_window(take)
    if take.take_type == "multicam" and win["shared_frames"] > 0:
        take.video_frames = int(win["shared_frames"])
    take.save()
    return {"take": _serialize_take(take)}


@app.post("/api/takes/{clip_name}/conform-fps")
def api_conform_fps(clip_name: str):
    """Conform any VFR or mismatched-FPS camera clips to Reference Camera A's exact CFR."""
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "Cannot conform cameras while a capture job is running.")
    take = STATE.resolve_take(clip_name)
    if take is None or not take.cameras:
        raise HTTPException(404, "Multi-cam take not found.")
    ref_fps = float(take.cameras[0].get("fps") or take.video_fps or 30.0)
    target_fps = float(round(ref_fps)) if abs(ref_fps - round(ref_fps)) < 0.15 else ref_fps
    cfr_dir = Path(take.take_dir) / "cfr_sources"
    conformed: list[str] = []

    for c in take.cameras:
        vp = c.get("video_path") or ""
        if not vp or not os.path.isfile(vp):
            continue
        cfps = float(c.get("fps") or target_fps)
        needs = bool(c.get("vfr_warning")) or abs(cfps - target_fps) > 0.35
        if needs:
            out_mp4 = cfr_dir / f"cam_{c['id'].lower()}_{int(round(target_fps))}fps.mp4"
            res = conform_video_to_cfr(vp, out_mp4, target_fps=target_fps, max_width=1920)
            info = probe_media_extended(out_mp4)
            c["video_path"] = str(out_mp4)
            c["fps"] = info["fps"]
            c["frames"] = info["frames"]
            c["width"] = info["width"]
            c["height"] = info["height"]
            c["has_audio"] = info["has_audio"]
            c["vfr_warning"] = info["vfr_warning"]
            c["vfr_detail"] = info["vfr_detail"]
            conformed.append(f"Cam {c['id']} ({cfps:.1f} -> {info['fps']:.1f} fps)")

    fc = normalize_face_cam(take.face_cam)
    fvp = str(fc.get("video_path") or "")
    if fvp and os.path.isfile(fvp):
        ffps = float(fc.get("fps") or target_fps)
        if bool(fc.get("vfr_warning")) or abs(ffps - target_fps) > 0.35:
            out_mp4 = cfr_dir / f"hmc_face_{int(round(target_fps))}fps.mp4"
            conform_video_to_cfr(fvp, out_mp4, target_fps=target_fps, max_width=1080)
            info = probe_media_extended(out_mp4)
            fc["video_path"] = str(out_mp4)
            fc["fps"] = info["fps"]
            fc["frames"] = info["frames"]
            fc["width"] = info["width"]
            fc["height"] = info["height"]
            fc["vfr_warning"] = info["vfr_warning"]
            fc["vfr_detail"] = info["vfr_detail"]
            conformed.append(f"HMC Face ({ffps:.1f} -> {info['fps']:.1f} fps)")
            take.face_cam = fc

    win = compute_shared_window(take)
    take.video_frames = int(win["shared_frames"] or take.video_frames)
    take.save()
    STATE.frame_cache.close_all()
    return {"ok": True, "conformed": conformed, "take": _serialize_take(take)}


@app.post("/api/takes/{clip_name}/auto-sync")
def api_auto_sync(clip_name: str):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")

    if take.take_type == "multicam" and take.cameras:
        ref_cam = take.cameras[0]
        ref_path = ref_cam["video_path"]
        fps = float(ref_cam.get("fps") or take.video_fps or 24.0)
        targets: dict[str, str] = {}
        for c in take.cameras[1:]:
            if c.get("video_path"):
                targets[f"cam_{c['id']}"] = c["video_path"]
    else:
        ref_path = take.video_path
        fps = float(take.video_fps or 24.0)
        targets = {}

    fc = normalize_face_cam(take.face_cam)
    if fc.get("video_path") and os.path.isfile(str(fc["video_path"])):
        targets["face_hmc"] = str(fc["video_path"])
    if fc.get("external_audio_path") and os.path.isfile(str(fc["external_audio_path"])):
        targets["external_audio"] = str(fc["external_audio_path"])

    if not targets:
        return {"ok": True, "results": {}, "take": _serialize_take(take), "message": "Nothing secondary to sync."}

    results = sync_clips_by_audio(ref_path, targets, fps=fps)

    # Apply locked (high/medium confidence) sync offsets automatically
    if take.take_type == "multicam" and take.cameras:
        take.cameras[0]["sync_offset"] = 0
        take.cameras[0]["sync_confidence"] = "high"
        take.cameras[0]["sync_why"] = "Reference camera"
        for c in take.cameras[1:]:
            r = results.get(f"cam_{c['id']}")
            if r:
                c["sync_confidence"] = r["confidence"]
                c["sync_why"] = r["why"]
                if r["ok"]:
                    c["sync_offset"] = int(r["offset_frames"])

    if "face_hmc" in results:
        rf = results["face_hmc"]
        fc["sync_confidence"] = rf["confidence"]
        fc["sync_why"] = rf["why"]
        if rf["ok"]:
            fc["sync_offset"] = int(rf["offset_frames"])
    if "external_audio" in results and results["external_audio"]["ok"]:
        fc["external_audio_offset_sec"] = float(-results["external_audio"]["lag_sec"])

    take.face_cam = fc
    win = compute_shared_window(take)
    if take.take_type == "multicam" and win["shared_frames"] > 0:
        take.video_frames = int(win["shared_frames"])
    take.save()
    return {"ok": True, "results": results, "take": _serialize_take(take)}


@app.post("/api/takes/{clip_name}/reblend-face")
def api_reblend_face(clip_name: str, req: ReblendFaceReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    if not take.face_npz or not os.path.isfile(take.face_npz):
        raise HTTPException(400, "No face capture exists yet for this take.")
    try:
        res = reblend_cached_face_npz(
            take.face_npz,
            audio_mix=req.audio_mix,
            vad_threshold=req.vad_threshold,
            audio_offset_frames=req.audio_offset_frames,
        )
    except Exception as exc:
        raise HTTPException(400, str(exc))
    take.face_cam["audio_mix"] = float(req.audio_mix)
    take.face_cam["vad_threshold"] = float(req.vad_threshold)
    take.save()
    face_hud = load_face_hud_data(take.face_npz)
    return {"ok": True, "reblend": res, "face_hud": face_hud, "take": _serialize_take(take)}


# ---------------------------------------------------------------------------
# Phase 1: Interactive 16-Track Contacts, RIFE/VFI Upsampling & 8GB GPU Info
# ---------------------------------------------------------------------------
@app.get("/api/system/memory")
def api_system_memory():
    from pipeline.gpu_memory import check_memory_headroom, get_system_ram_gb, supports_native_bf16
    from pipeline.rife_upsample import rife_weights_path
    avail_gb, total_gb = get_system_ram_gb()
    ram_ok, ram_msg = check_memory_headroom()
    rife_p = rife_weights_path()
    return {
        "ram_available_gib": round(avail_gb, 2),
        "ram_total_gib": round(total_gb, 2),
        "ram_ok": ram_ok,
        "ram_detail": ram_msg,
        "native_bf16": supports_native_bf16(),
        "rife_v49_installed": rife_p.is_file(),
        "rife_weights_path": str(rife_p),
    }


@app.get("/api/takes/{clip_name}/contacts")
def api_get_contacts(clip_name: str, sensitivity: float = Query(0.50, ge=0.05, le=1.0)):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    if not take.body_npz or not os.path.isfile(take.body_npz):
        return {
            "ok": True,
            "available": False,
            "frames": int(take.video_frames or 0),
            "mode": "flat",
            "tracks": {},
            "automatic": {},
            "overrides": {},
            "airborne": [],
            "manual": False,
        }
    from pipeline.admm_contacts import detect_contacts_from_npz
    cjson = Path(take.take_dir) / "contacts.json"
    data = detect_contacts_from_npz(take.body_npz, sensitivity=sensitivity, contacts_json_path=cjson)
    return {"ok": True, "available": True, **data}


@app.post("/api/takes/{clip_name}/contacts")
def api_save_contacts(clip_name: str, req: ContactsSaveReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    from pipeline.admm_contacts import (
        ALL_TRACK_KEYS,
        detect_contacts_from_npz,
        normalize_intervals,
        save_contacts_json,
    )
    mode = req.mode if req.mode in ("flat", "multi_level") else "flat"
    n_frames = max(1, int(take.video_frames or 1))
    if take.body_npz and os.path.isfile(take.body_npz):
        with np.load(take.body_npz, allow_pickle=False) as d:
            if "joint_coords" in d:
                n_frames = max(1, int(len(d["joint_coords"])))

    clean_overrides: dict[str, list[list[int]]] = {}
    for k, ivs in (req.overrides or {}).items():
        if k in ALL_TRACK_KEYS and isinstance(ivs, list):
            clean_overrides[k] = normalize_intervals(ivs, n_frames)

    cjson = Path(take.take_dir) / "contacts.json"
    save_contacts_json(cjson, {"mode": mode, "overrides": clean_overrides, "frames": n_frames})
    if take.body_npz and os.path.isfile(take.body_npz):
        data = detect_contacts_from_npz(take.body_npz, contacts_json_path=cjson)
        return {"ok": True, "available": True, **data}
    return {"ok": True, "available": False, "mode": mode, "overrides": clean_overrides, "tracks": clean_overrides, "manual": bool(clean_overrides)}


@app.post("/api/takes/{clip_name}/contacts/reset")
def api_reset_contacts(clip_name: str):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    cjson = Path(take.take_dir) / "contacts.json"
    if cjson.is_file():
        cjson.unlink()
    if take.body_npz and os.path.isfile(take.body_npz):
        from pipeline.admm_contacts import detect_contacts_from_npz
        data = detect_contacts_from_npz(take.body_npz, contacts_json_path=cjson)
        return {"ok": True, "available": True, **data}
    return {"ok": True, "available": False, "mode": "flat", "tracks": {}, "overrides": {}, "manual": False}


@app.post("/api/takes/{clip_name}/upsample-fps")
def api_upsample_fps(clip_name: str, req: UpsampleFpsReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "Cannot upsample while another job is running.")
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    src_video = take.video_path
    if not src_video or not os.path.isfile(src_video):
        raise HTTPException(400, "No valid source video attached to this take.")
    target_fps = float(max(12.0, min(120.0, req.target_fps)))
    dst = Path(take.take_dir) / f"{take.clip_name}_vfi_{int(round(target_fps))}fps.mp4"
    STATE.frame_cache.close_all()
    from pipeline.rife_upsample import upsample_video_fps
    try:
        res = upsample_video_fps(src_video, dst, target_fps=target_fps, prefer_rife=req.prefer_rife)
    except Exception as exc:
        raise HTTPException(400, f"Frame upsampling failed: {exc}")

    # Update take to use the smooth CFR upsampled video
    take.video_path = str(dst)
    take.video_fps = float(res["target_fps"])
    take.video_frames = int(res["out_frames"])
    take.start_frame = 0
    take.max_frames = 0
    if take.cameras:
        take.cameras[0]["video_path"] = str(dst)
        take.cameras[0]["fps"] = float(res["target_fps"])
        take.cameras[0]["frames"] = int(res["out_frames"])
    take.save()
    return {"ok": True, "upsample": res, "take": _serialize_take(take)}


@app.get("/api/takes/{clip_name}/sync-grid")
def api_sync_grid(
    clip_name: str,
    frame: int = Query(0, ge=0),
    max_w: int = Query(1280, ge=320, le=1920),
):
    """Render a live synced multiview JPEG grid (all enabled body cams + HMC Face) at shared frame `frame`."""
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")

    win = compute_shared_window(take)
    base_starts = win.get("base_cam_starts") or win.get("cam_starts") or {}
    sources: list[tuple[str, str, int, int]] = []  # (label, path, frame_idx, offset)

    if take.take_type == "multicam" and take.cameras:
        for c in take.enabled_cameras():
            cid = c["id"]
            st = int(base_starts.get(cid, 0))
            sources.append((f"CAM {cid}", c["video_path"], st + frame, int(c.get("sync_offset") or 0)))
    elif take.video_path and os.path.isfile(take.video_path):
        sources.append(("CAM A", take.video_path, frame, 0))

    fc = normalize_face_cam(take.face_cam)
    if fc.get("mode") in ("hmc_video", "hmc_hybrid") and fc.get("video_path") and os.path.isfile(str(fc["video_path"])):
        fst = int(win.get("base_face_start", 0))
        sources.append(("HMC FACE", str(fc["video_path"]), fst + frame, int(fc.get("sync_offset") or 0)))

    if not sources:
        raise HTTPException(404, "No camera sources to preview")

    n = len(sources)
    if n == 1:
        cols, rows = 1, 1
    elif n == 2:
        cols, rows = 2, 1
    elif n <= 4:
        cols, rows = 2, 2
    elif n <= 6:
        cols, rows = 3, 2
    else:
        cols, rows = 4, 2

    canvas_w = (max_w // 2) * 2
    canvas_h = int(round(canvas_w * 9.0 / 16.0)) // 2 * 2
    cell_w = canvas_w // cols
    cell_h = canvas_h // rows
    canvas = np.full((canvas_h, canvas_w, 3), 12, dtype=np.uint8)

    for idx, (label, vpath, f_idx, off) in enumerate(sources):
        r, c = idx // cols, idx % cols
        x0, y0 = c * cell_w, r * cell_h
        img = STATE.frame_cache.read_bgr(vpath, max(0, f_idx), max_w=cell_w)
        if img is not None:
            ih, iw = img.shape[:2]
            scale = min((cell_w - 4) / float(max(1, iw)), (cell_h - 4) / float(max(1, ih)))
            tw, th = max(2, int(iw * scale)), max(2, int(ih * scale))
            resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            ox = x0 + (cell_w - tw) // 2
            oy = y0 + (cell_h - th) // 2
            canvas[oy : oy + th, ox : ox + tw] = resized

        # Crisp tile border & label badge
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (36, 42, 54), 1)
        is_face = label == "HMC FACE"
        badge_col = (190, 95, 255) if is_face else (246, 130, 59)  # BGR purple / blue
        tag = f"{label}  f:{f_idx}  ({off:+d}f)"
        cv2.rectangle(canvas, (x0 + 8, y0 + 8), (x0 + 8 + len(tag) * 8 + 14, y0 + 30), (14, 17, 24), -1)
        cv2.rectangle(canvas, (x0 + 8, y0 + 8), (x0 + 12, y0 + 30), badge_col, -1)
        cv2.putText(canvas, tag, (x0 + 18, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (238, 242, 248), 1, cv2.LINE_AA)

    ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok_enc:
        raise HTTPException(500, "Failed to encode sync grid")
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/takes/import-cache")
def api_import_cache(req: ImportCacheReq):
    folder = req.folder.strip().strip('"')
    if not folder or not os.path.isdir(folder):
        raise HTTPException(400, f"Folder not found: {folder}")
    take = import_existing_cache_folder(folder)
    if take.video_path and os.path.isfile(take.video_path) and take.video_frames <= 0:
        meta = probe_video(take.video_path)
        take.video_fps = meta.fps
        take.video_frames = meta.frame_count
        take.video_width = meta.width
        take.video_height = meta.height
    STATE.takes_by_clip[take.clip_name] = take
    return {"take": _serialize_take(take)}


@app.post("/api/takes/{clip_name}/trim")
def api_set_trim(clip_name: str, req: TrimReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    take.start_frame = max(0, int(req.start_frame))
    take.max_frames = max(0, int(req.max_frames))
    take.save()
    return {"take": _serialize_take(take)}


# ---------------------------------------------------------------------------
# Studio Rig Presets & App Settings
# ---------------------------------------------------------------------------
@app.get("/api/presets/rig")
def api_get_rig_presets():
    if RIG_PRESETS_FILE.is_file():
        try:
            return {"presets": json.loads(RIG_PRESETS_FILE.read_text(encoding="utf-8"))}
        except Exception:
            pass
    # Ship sensible default 5-cam studio + Android HMC preset!
    defaults = [
        {
            "name": "5-Cam Studio + Android HMC (24fps)",
            "cameras": [
                {"id": "A", "label": "Front-Left (Ref)", "focal_mm": 26.0, "enabled": True},
                {"id": "B", "label": "Front-Right", "focal_mm": 26.0, "enabled": True},
                {"id": "C", "label": "Side-Right", "focal_mm": 26.0, "enabled": True},
                {"id": "D", "label": "Back-Center", "focal_mm": 26.0, "enabled": True},
                {"id": "E", "label": "Side-Left (Safety)", "focal_mm": 26.0, "enabled": True},
            ],
            "face_cam": {"mode": "hmc_hybrid", "audio_mix": 0.75, "vad_threshold": 0.15},
        }
    ]
    return {"presets": defaults}


@app.post("/api/presets/rig")
def api_save_rig_preset(req: RigPresetReq):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "Preset name required")
    existing = api_get_rig_presets()["presets"]
    existing = [p for p in existing if p.get("name") != name]
    existing.insert(0, {
        "name": name,
        "cameras": [
            {
                "id": str(c.get("id") or CAMERA_LETTERS[i]),
                "label": str(c.get("label") or f"Cam {CAMERA_LETTERS[i]}"),
                "focal_mm": float(c.get("focal_mm") or 26.0),
                "enabled": bool(c.get("enabled", True)),
            }
            for i, c in enumerate(req.cameras[:MAX_BODY_CAMERAS])
        ],
        "face_cam": req.face_cam or {"mode": "hmc_hybrid", "audio_mix": 0.75},
    })
    RIG_PRESETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RIG_PRESETS_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return {"ok": True, "presets": existing}


@app.get("/api/settings")
def api_get_settings():
    if SETTINGS_FILE.is_file():
        try:
            return {"settings": json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return {"settings": {}}


@app.post("/api/settings")
def api_save_settings(req: SettingsReq):
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(req.settings, indent=2), encoding="utf-8")
    return {"ok": True}


@app.delete("/api/takes/{clip_name}")
def api_delete_take(clip_name: str):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "Cannot delete take while a job is running.")
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")
    STATE.frame_cache.close_all()
    deleted_disk = delete_take(take)
    STATE.takes_by_clip.pop(clip_name, None)
    return {"ok": True, "deleted_disk": deleted_disk}


@app.post("/api/takes/{clip_name}/open-folder")
def api_open_folder(clip_name: str):
    take = STATE.resolve_take(clip_name)
    target = take.take_dir if take else str(TAKES_DIR)
    Path(target).mkdir(parents=True, exist_ok=True)
    os.startfile(target)
    return {"ok": True, "folder": target}


# ---------------------------------------------------------------------------
# Frames, Thumbnails & Skeleton / Face HUD Data
# ---------------------------------------------------------------------------
@app.get("/api/frame")
def api_frame(
    path: str = Query(...),
    frame: int = Query(0, ge=0),
    max_w: int = Query(1280, ge=160, le=2560),
):
    jpg = STATE.frame_cache.read_jpeg(path, frame, max_w=max_w, quality=82)
    if jpg is None:
        raise HTTPException(404, "Could not decode video frame")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/thumb")
def api_thumb(path: str = Query(...), max_w: int = Query(360, ge=80, le=800)):
    if not path or not os.path.isfile(path):
        raise HTTPException(404, "Video not found")
    meta = probe_video(path)
    mid = max(0, meta.frame_count // 4)
    jpg = STATE.frame_cache.read_jpeg(path, mid, max_w=max_w, quality=76)
    if jpg is None:
        raise HTTPException(404, "Could not build thumbnail")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "max-age=60"})


@app.get("/api/takes/{clip_name}/skeleton")
def api_take_skeleton(clip_name: str):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found")

    skel_3d = None
    if take.bvh_path and os.path.isfile(take.bvh_path):
        try:
            skel_3d = parse_bvh_3d(take.bvh_path)
        except Exception as exc:
            print(f"[Nova Cap] BVH parse fallback: {exc}")
    if skel_3d is None and take.body_npz and os.path.isfile(take.body_npz):
        skel_3d = load_npz_3d(take.body_npz)

    kp_2d = load_2d_keypoints(take.body_npz) if take.body_npz else None
    heatmap = load_detection_heatmap(take.boxes_json, take.body_npz, take.video_frames, face_npz=take.face_npz)
    face_hud = load_face_hud_data(take.face_npz) if take.face_npz else None
    return {
        "clip_name": take.clip_name,
        "skeleton_3d": skel_3d,
        "keypoints_2d": kp_2d,
        "heatmap": heatmap,
        "face_hud": face_hud,
    }


# ---------------------------------------------------------------------------
# Single-Job & Overnight Batch Queue Routes
# ---------------------------------------------------------------------------
@app.get("/api/jobs/status")
def api_job_status():
    return {
        "running": STATE.runner.is_running or STATE.batch_queue.is_running,
        "progress": STATE.last_progress,
        "logs": STATE.log_history[-150:],
        "queue": STATE.batch_queue.snapshot(),
    }


@app.post("/api/jobs/analyze")
def api_run_analyze(req: AnalyzeReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "A capture or export job is already running.")
    take = STATE.resolve_take(req.clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    fc = normalize_face_cam(take.face_cam)
    has_any_video = bool(
        (take.video_path and os.path.isfile(take.video_path))
        or (fc.get("video_path") and os.path.isfile(str(fc["video_path"])))
    )
    if not has_any_video:
        raise HTTPException(400, "Valid video take required.")
    STATE.frame_cache.close_all()
    cap_body = bool(req.capture_body)
    inc_face = bool(req.include_face) or (not cap_body)
    cfg = CaptureConfig(
        capture_body=cap_body,
        capture_face=inc_face,
        backend=req.backend,
        preview_step=max(1, req.preview_step),
    )
    STATE.last_progress = {
        "running": True,
        "pct": 1.0,
        "stage": "Face Analyze" if not cap_body else "Analyze",
        "detail": "Starting MediaPipe Face preview..." if not cap_body else "Starting YOLO11 preview...",
        "fps": 0.0,
        "eta_sec": -1.0,
    }
    STATE.runner.start_analyze(take, cfg)
    return {"ok": True, "started": "analyze"}


@app.post("/api/jobs/capture")
def api_run_capture(req: CaptureReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "A capture or export job is already running.")
    take = STATE.resolve_take(req.clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    if req.capture_body and (not take.video_path or not os.path.isfile(take.video_path)):
        raise HTTPException(400, "Valid video take required for Body capture.")
    STATE.frame_cache.close_all()
    cap_cfg = CaptureConfig(
        capture_body=req.capture_body,
        capture_face=req.capture_face,
        face_mode=req.face_mode,
        refine_hands=req.refine_hands,
        make_overlay=req.make_overlay,
        backend=req.backend,
        speed_preset=req.speed_preset if req.speed_preset in ("quality", "fast", "turbo") else "quality",
        batch_size=max(0, min(16, req.batch_size)),
        capture_skip=max(0, min(5, req.capture_skip)),
        fov_mode=req.fov_mode,
        focal_mm=req.focal_mm,
        multi_person=req.multi_person,
        force_recapture=req.force_recapture,
        low_memory=req.low_memory,
        resource_safety=req.resource_safety,
    )
    bvh_cfg = None
    if req.run_bvh_after:
        b = req.bvh or {}
        valid_fields = {f.name for f in BvhConfig.__dataclass_fields__.values()}
        bvh_cfg = BvhConfig(**{k: v for k, v in b.items() if k in valid_fields})
        effective_face = (req.face_mode or take.face_cam.get("mode") or ("body_cams" if req.capture_face else "off")) != "off"
        if cap_cfg.capture_body and effective_face and bvh_cfg.export_mode == "body":
            bvh_cfg.export_mode = "both"
        elif effective_face and not cap_cfg.capture_body:
            bvh_cfg.export_mode = "face"
    STATE.last_progress = {
        "running": True,
        "pct": 1.0,
        "stage": "Capture",
        "detail": "Starting Nova Cap CUDA mocap pipeline...",
        "fps": 0.0,
        "eta_sec": -1.0,
    }
    STATE.runner.start_capture(take, cap_cfg, bvh_cfg=bvh_cfg, run_bvh_after=req.run_bvh_after)
    return {"ok": True, "started": "capture"}


@app.post("/api/jobs/bvh")
def api_run_bvh(req: BvhReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "A job is already running.")
    take = STATE.resolve_take(req.clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    valid_fields = {f.name for f in BvhConfig.__dataclass_fields__.values()}
    bvh_cfg = BvhConfig(**{k: v for k, v in req.model_dump().items() if k in valid_fields})
    STATE.last_progress = {
        "running": True,
        "pct": 2.0,
        "stage": "BVH Export",
        "detail": "Generating BVH...",
        "fps": 0.0,
        "eta_sec": -1.0,
    }
    STATE.runner.start_bvh(take, bvh_cfg)
    return {"ok": True, "started": "bvh"}


@app.post("/api/jobs/cancel")
def api_cancel():
    if STATE.batch_queue.is_running:
        STATE.batch_queue.stop()
    else:
        STATE.runner.cancel()
    return {"ok": True}


@app.get("/api/queue")
def api_queue_get():
    return {"queue": STATE.batch_queue.snapshot()}


@app.post("/api/queue/add")
def api_queue_add(req: QueueAddReq):
    take = STATE.resolve_take(req.clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    snap = STATE.batch_queue.add(take, req.capture, req.bvh, run_bvh_after=req.run_bvh_after)
    return {"ok": True, "queue": snap}


@app.delete("/api/queue/{item_id}")
def api_queue_remove(item_id: str):
    return {"ok": True, "queue": STATE.batch_queue.remove(item_id)}


@app.post("/api/queue/clear")
def api_queue_clear():
    return {"ok": True, "queue": STATE.batch_queue.clear_finished()}


@app.post("/api/queue/start")
def api_queue_start():
    ok = STATE.batch_queue.start()
    if not ok:
        raise HTTPException(409, "Queue cannot start (already running or no pending takes).")
    return {"ok": True, "queue": STATE.batch_queue.snapshot()}


@app.post("/api/queue/stop")
def api_queue_stop():
    STATE.batch_queue.stop()
    return {"ok": True, "queue": STATE.batch_queue.snapshot()}


# ---------------------------------------------------------------------------
# Blender 5.2 Bridge Routes
# ---------------------------------------------------------------------------
@app.get("/api/bridge/status")
def api_bridge_status(port: int = Query(DEFAULT_BRIDGE_PORT, ge=1024, le=65535)):
    STATE.bridge_port = port
    client = BridgeClient(DEFAULT_BRIDGE_HOST, port)
    ok_h, health = client.health(timeout=1.2)
    scene_data = {}
    if ok_h:
        ok_s, s = client.scene(timeout=2.0)
        if ok_s:
            scene_data = s
    return {"connected": bool(ok_h and health.get("ok")), "health": health, "scene": scene_data}


@app.post("/api/bridge/launch")
def api_bridge_launch():
    ok, msg = launch_blender()
    if not ok:
        raise HTTPException(500, msg)
    return {"ok": True, "message": msg}


@app.post("/api/bridge/push")
def api_bridge_push(req: BridgePushReq):
    take = STATE.resolve_take(req.clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    take.refresh_artifacts()

    is_face_push = bool(req.face_only_push or take.is_face_only())
    bvh_to_send = take.bvh_path
    arm_stem = req.armature_name.strip() or take.bvh_stem or take.clip_name

    if is_face_push:
        if not take.face_npz and not take.find_face_bvh():
            raise HTTPException(400, "No Face data captured yet for this take. Run Face Capture first.")
        if req.import_bvh:
            try:
                bvh_to_send, f_stem = ensure_face_bvh_sync(
                    take,
                    face_boost=float(req.face_boost or 1.0),
                    smooth_face=float((take.bvh_settings or {}).get("smooth_face", 0.23)),
                )
                if not req.armature_name.strip() or not arm_stem.endswith("_F"):
                    arm_stem = f_stem
            except Exception as exc:
                if not (req.apply_face_shapekeys and take.face_npz):
                    raise HTTPException(400, str(exc))
                bvh_to_send = ""
    else:
        if req.import_bvh and not bvh_to_send and not (req.apply_face_shapekeys and take.face_npz):
            raise HTTPException(400, "No BVH generated yet for this take. Generate BVH first.")

    if not (req.import_bvh and bvh_to_send) and not (req.apply_face_shapekeys and take.face_npz) and not (req.import_overlay and take.overlay_mp4):
        raise HTTPException(400, "Nothing selected to send to Blender (enable BVH Armature or ARKit Face Keys).")

    # Map camera view -> specific camera video path for footage background matching
    view_sel = (req.camera_view or "a").lower()
    cam_video_map: dict[str, str] = {}
    if take.take_type == "multicam" and take.cameras:
        for idx, c in enumerate(take.enabled_cameras()):
            cam_video_map[CAMERA_LETTERS[idx].lower()] = c["video_path"]
    elif take.video_path:
        cam_video_map["a"] = take.video_path

    payload = {
        "clip_name": take.clip_name,
        "take_dir": take.take_dir,
        "face_only": is_face_push,
        "video_path": cam_video_map.get(view_sel, take.video_path),
        "camera_videos": cam_video_map,
        "start_frame": take.start_frame,
        "fps": take.video_fps,
        "import_bvh": bool(req.import_bvh and bvh_to_send),
        "bvh_path": bvh_to_send,
        "armature_name": arm_stem,
        "set_retarget_source": bool(req.set_retarget_source),
        "target_rig": req.target_rig.strip(),
        "import_camera": bool(req.import_camera and take.camera_json and not is_face_push),
        "camera_view": view_sel,
        "camera_json": "" if is_face_push else take.camera_json,
        "show_camera_footage": bool(req.show_camera_footage),
        "import_overlay": bool(req.import_overlay and take.overlay_mp4),
        "overlay_path": take.overlay_mp4,
        "apply_face_shapekeys": bool(req.apply_face_shapekeys and take.face_npz),
        "face_npz": take.face_npz,
        "target_mesh": req.target_mesh,
        "face_boost": float(req.face_boost),
        "sync_scene": bool(req.sync_scene),
    }
    client = BridgeClient(DEFAULT_BRIDGE_HOST, req.port)
    ok, res = client.push_take(payload, timeout=60.0)
    if not ok or not res.get("ok"):
        raise HTTPException(502, res.get("error", "Could not reach Nova Cap Blender Bridge."))
    return res


# ---------------------------------------------------------------------------
# Phase 2: 60 fps Live Bone/Face TCP + UE5 UDP Stream & Pro FBX / Live Link CSV
# ---------------------------------------------------------------------------
@app.get("/api/stream/status")
def api_stream_status():
    return {
        "ok": True,
        "tcp": STATE.live_stream.status(),
        "udp": STATE.ue5_udp.status(),
    }


@app.post("/api/stream/start")
def api_stream_start(req: StreamStartReq):
    take = STATE.resolve_take(req.clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    take.refresh_artifacts()

    bvh_path = take.bvh_path
    is_face = bool(req.face_only or take.is_face_only())
    if is_face and take.face_npz:
        try:
            bvh_path, _fstem = ensure_face_bvh_sync(
                take,
                face_boost=float(req.face_boost or 1.0),
                smooth_face=float((take.bvh_settings or {}).get("smooth_face", 0.23)),
            )
        except Exception:
            bvh_path = take.find_face_bvh() or take.bvh_path

    if (not bvh_path or not os.path.isfile(bvh_path)) and (not take.face_npz or not os.path.isfile(take.face_npz)):
        raise HTTPException(400, "No BVH or Face NPZ available for this take. Generate BVH or capture face first.")

    try:
        prepared = prepare_stream_take(
            clip_name=take.clip_name,
            bvh_path=bvh_path if (bvh_path and os.path.isfile(bvh_path)) else None,
            face_npz=take.face_npz if (take.face_npz and os.path.isfile(take.face_npz)) else None,
            actor_name=take.bvh_stem or take.clip_name,
        )
    except Exception as exc:
        raise HTTPException(400, f"Could not prepare live stream buffer: {exc}")

    STATE.active_stream_take = prepared
    blender_connected = False
    blender_live: dict[str, Any] = {}

    if req.enable_tcp:
        STATE.live_stream.start(req.tcp_port)
        STATE.live_stream.set_take(prepared, initial_frame=req.initial_frame)
        if req.auto_connect_blender:
            client = BridgeClient(DEFAULT_BRIDGE_HOST, req.bridge_port)
            ok_c, b_res = client.live_connect(
                host=DEFAULT_LIVE_STREAM_HOST,
                port=STATE.live_stream.port,
                target_mesh=req.target_mesh,
                face_boost=req.face_boost,
                timeout=4.0,
            )
            blender_connected = bool(ok_c and b_res.get("ok"))
            blender_live = b_res.get("live_stream", {}) if isinstance(b_res, dict) else {}

    if req.enable_ue5_udp:
        STATE.ue5_udp.start(host=req.ue5_host, port=req.ue5_port, subject=prepared.actor_name)
        _emit_ue5_udp_frame(prepared, req.initial_frame)

    return {
        "ok": True,
        "tcp": STATE.live_stream.status(),
        "udp": STATE.ue5_udp.status(),
        "blender_connected": blender_connected,
        "blender_live": blender_live,
    }


def _emit_ue5_udp_frame(prepared: PreparedStreamTake, frame_idx: int) -> None:
    if not STATE.ue5_udp.enabled:
        return
    f = max(0, min(prepared.total_frames - 1, int(frame_idx)))
    arkit_row = prepared.arkit_vals[min(f, len(prepared.arkit_vals) - 1)] if prepared.n_arkit > 0 and len(prepared.arkit_vals) > 0 else None
    root_pos = prepared.poses_zup[f, 0, :, 3].tolist() if prepared.n_bones > 0 else [0.0, 0.0, 0.0]
    STATE.ue5_udp.send_frame(
        frame_idx=f,
        fps=prepared.fps,
        arkit_names=prepared.arkit_names,
        arkit_vals=arkit_row,
        root_pos=root_pos,
        subject=prepared.actor_name,
    )


@app.post("/api/stream/stop")
def api_stream_stop(req: StreamStopReq):
    if req.disconnect_blender:
        try:
            BridgeClient(DEFAULT_BRIDGE_HOST, req.bridge_port).live_disconnect(timeout=2.0)
        except Exception:
            pass
    STATE.live_stream.stop()
    STATE.ue5_udp.stop()
    return {
        "ok": True,
        "tcp": STATE.live_stream.status(),
        "udp": STATE.ue5_udp.status(),
    }


@app.post("/api/stream/frame")
def api_stream_frame(req: StreamFrameReq):
    if STATE.live_stream.is_running:
        STATE.live_stream.publish_frame(req.frame)
    if STATE.ue5_udp.enabled and STATE.active_stream_take is not None:
        _emit_ue5_udp_frame(STATE.active_stream_take, req.frame)
    return {"ok": True, "frame": req.frame}


@app.post("/api/stream/bake")
def api_stream_bake(req: StreamBakeReq):
    if not STATE.live_stream.is_running:
        raise HTTPException(400, "Live 60fps TCP stream is not running. Start Live Stream first.")
    ok = STATE.live_stream.trigger_bake()
    if not ok:
        raise HTTPException(400, "No Blender client connected to the Live Stream yet. Connect Blender Bridge first.")
    return {"ok": True, "tcp": STATE.live_stream.status()}


@app.post("/api/takes/{clip_name}/export-fbx")
def api_export_fbx(clip_name: str, req: ExportFbxReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    take.refresh_artifacts()

    bvh_path = take.bvh_path
    if (not bvh_path or not os.path.isfile(bvh_path)) and take.face_npz:
        try:
            bvh_path, _ = ensure_face_bvh_sync(
                take,
                face_boost=float(req.face_boost or 1.0),
                smooth_face=float((take.bvh_settings or {}).get("smooth_face", 0.23)),
            )
        except Exception as exc:
            raise HTTPException(400, f"Could not prepare Face BVH for FBX export: {exc}")

    if not bvh_path or not os.path.isfile(bvh_path):
        raise HTTPException(400, "No BVH generated yet for this take. Generate BVH first.")

    prof = req.profile if req.profile in ("native", "mixamo", "ue5_mannequin") else "native"
    stem = take.bvh_stem or take.clip_name
    out_fbx = Path(take.take_dir) / f"{stem}_{prof}.fbx"
    try:
        fbx_res = export_take_fbx(
            bvh_path=bvh_path,
            output_fbx=out_fbx,
            profile=prof,
            add_tpose=bool(req.add_tpose),
            scale=float(req.scale or 1.0),
            fps=float(take.video_fps or 0.0),
        )
    except Exception as exc:
        raise HTTPException(500, f"FBX export failed: {exc}")

    csv_res = None
    if req.include_livelink_csv and take.face_npz and os.path.isfile(take.face_npz):
        out_csv = Path(take.take_dir) / f"{take.clip_name}_UE5_LiveLinkFace.csv"
        try:
            csv_res = export_ue5_livelink_face_csv(
                face_npz=take.face_npz,
                out_csv=out_csv,
                fps_override=float(take.video_fps or 0.0),
                face_boost=float(req.face_boost or 1.0),
            )
        except Exception as exc:
            csv_res = {"ok": False, "error": str(exc)}

    return {"ok": True, "fbx": fbx_res, "livelink_csv": csv_res}


@app.post("/api/takes/{clip_name}/export-livelink-csv")
def api_export_livelink_csv(clip_name: str, req: ExportLiveLinkCsvReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    take.refresh_artifacts()
    if not take.face_npz or not os.path.isfile(take.face_npz):
        raise HTTPException(400, "No Face NPZ captured yet for this take. Run Face Capture first.")

    out_csv = Path(take.take_dir) / f"{take.clip_name}_UE5_LiveLinkFace.csv"
    try:
        csv_res = export_ue5_livelink_face_csv(
            face_npz=take.face_npz,
            out_csv=out_csv,
            fps_override=float(req.fps_override or take.video_fps or 0.0),
            face_boost=float(req.face_boost or 1.0),
        )
    except Exception as exc:
        raise HTTPException(500, f"UE5 Live Link CSV export failed: {exc}")
    return {"ok": True, "csv": csv_res}


# ---------------------------------------------------------------------------
# Phase 3: AI Model Manager, Moving-Camera Solver & Temporal World Refiner
# ---------------------------------------------------------------------------
@app.post("/api/dialog/open-model-file")
def api_dialog_open_model_file():
    return {"path": _open_native_dialog("model")}


@app.get("/api/models")
def api_models_inventory():
    from pipeline.camera_solver import vggt_omega_ready
    from pipeline.flowhmr_engine import flowhmr_readiness
    from pipeline.model_registry import list_models_inventory
    from pipeline.sam31_tracker import sam31_ready

    inv = list_models_inventory()
    ok_vggt, vggt_msg = vggt_omega_ready()
    ok_sam31, sam31_msg = sam31_ready()
    inv["downloads"] = STATE.model_downloads.snapshot()
    inv["flowhmr"] = flowhmr_readiness()
    inv["vggt_omega"] = {"ready": ok_vggt, "detail": vggt_msg}
    inv["sam31"] = {"ready": ok_sam31, "detail": sam31_msg}
    return {"ok": True, **inv}


@app.post("/api/models/{model_key}/download")
def api_models_download(model_key: str, req: ModelDownloadReq):
    try:
        job = STATE.model_downloads.start_download(model_key, hf_token=req.hf_token)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True, "job": job}


@app.post("/api/models/{model_key}/cancel")
def api_models_cancel(model_key: str):
    cancelled = STATE.model_downloads.cancel_download(model_key)
    return {"ok": True, "cancelled": cancelled}


@app.post("/api/models/{model_key}/import")
def api_models_import(model_key: str, req: ModelImportReq):
    from pipeline.model_registry import import_local_model
    try:
        res = import_local_model(
            model_key,
            source_path=req.source_path,
            use_hardlink=bool(req.use_hardlink),
            verify_sha=bool(req.verify_sha),
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc))
    return res


@app.post("/api/models/{model_key}/verify")
def api_models_verify(model_key: str):
    from pipeline.model_registry import verify_model
    try:
        res = verify_model(model_key)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    if not res.get("ok"):
        raise HTTPException(400, res.get("error", "Verification failed"))
    return res


@app.delete("/api/models/{model_key}")
def api_models_delete(model_key: str):
    from pipeline.model_registry import delete_optional_model
    try:
        res = delete_optional_model(model_key)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return res


@app.post("/api/takes/{clip_name}/solve-camera")
def api_solve_camera(clip_name: str, req: SolveCameraReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "Cannot solve camera while another job is running.")
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    if not take.video_path or not os.path.isfile(take.video_path):
        raise HTTPException(400, "No valid source video attached to this take.")

    from pipeline.camera_solver import apply_camera_trajectory_to_mhr, solve_camera_trajectory
    cam_npz = Path(take.take_dir) / "camera_trajectory.npz"
    try:
        cam_data = solve_camera_trajectory(
            take.video_path,
            mode=req.mode,
            output_npz=cam_npz,
            interval=int(req.interval or 0),
            start_frame=int(take.start_frame or 0),
            max_frames=int(take.max_frames or 0),
        )
    except Exception as exc:
        raise HTTPException(400, f"Camera solver failed: {exc}")

    stab = None
    if req.apply_to_mhr and take.body_npz and os.path.isfile(take.body_npz):
        try:
            stab = apply_camera_trajectory_to_mhr(take.body_npz, cam_npz, force=True)
        except Exception as exc:
            stab = {"ok": False, "error": str(exc)}

    return {
        "ok": True,
        "camera": {
            "mode": str(cam_data.get("mode", req.mode)),
            "moving_camera": bool(cam_data.get("moving_camera", False)),
            "max_rotation_deg": round(float(cam_data.get("max_rotation_deg", 0.0)), 2),
            "frames": int(cam_data["camera_RT_yup"].shape[0]),
            "path": str(cam_npz),
        },
        "stabilized": stab,
    }


@app.post("/api/takes/{clip_name}/temporal-refine")
def api_temporal_refine(clip_name: str, req: TemporalRefineReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "Cannot refine take while another job is running.")
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    if not take.body_npz or not os.path.isfile(take.body_npz):
        raise HTTPException(400, "No Body NPZ captured yet for this take. Capture body first.")

    from pipeline.camera_solver import solve_camera_trajectory
    from pipeline.flowhmr_engine import temporal_world_refine_mhr

    cam_npz = Path(take.take_dir) / "camera_trajectory.npz"
    if req.camera_mode in ("visual_odometry", "vggt_omega_opt", "auto") and take.video_path and os.path.isfile(take.video_path):
        solve_camera_trajectory(
            take.video_path,
            mode=req.camera_mode,
            output_npz=cam_npz,
            start_frame=int(take.start_frame or 0),
            max_frames=int(take.max_frames or 0),
        )

    try:
        ref = temporal_world_refine_mhr(
            take.body_npz,
            camera_npz_path=cam_npz if cam_npz.is_file() else None,
            strength=float(req.strength),
            remove_depth_pump=bool(req.remove_depth_pump),
            force=bool(req.force),
        )
    except Exception as exc:
        raise HTTPException(400, f"Temporal refinement failed: {exc}")

    return {"ok": True, "refine": ref}


# ---------------------------------------------------------------------------
# Phase 4: SAM 3.1 Text/Click & Occlusion-Resistant ReID Person Tracking
# ---------------------------------------------------------------------------
@app.get("/api/takes/{clip_name}/tracking")
def api_get_tracking(clip_name: str):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    from pipeline.sam31_tracker import load_tracking_summary, sam31_ready
    tpath = Path(take.take_dir) / "tracking.npz"
    summary = load_tracking_summary(tpath)
    ok_s, s_msg = sam31_ready()
    return {"ok": True, "sam31_ready": ok_s, "sam31_detail": s_msg, **summary}


@app.post("/api/takes/{clip_name}/track-preview")
def api_track_preview(clip_name: str, req: TrackPreviewReq):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    if not take.video_path or not os.path.isfile(take.video_path):
        raise HTTPException(400, "No valid source video attached to this take.")
    from pipeline.sam31_tracker import preview_click_target
    try:
        res = preview_click_target(
            take.video_path,
            frame_idx=int(req.frame),
            clicks=req.clicks,
            text_prompt=req.text_prompt,
        )
    except Exception as exc:
        raise HTTPException(400, f"Click preview failed: {exc}")
    return res


@app.post("/api/takes/{clip_name}/track-person")
def api_track_person(clip_name: str, req: TrackPersonReq):
    if STATE.runner.is_running or STATE.batch_queue.is_running:
        raise HTTPException(409, "Cannot run person tracking while another job is running.")
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    if not take.video_path or not os.path.isfile(take.video_path):
        raise HTTPException(400, "No valid source video attached to this take.")
    from pipeline.sam31_tracker import load_tracking_summary, track_person
    tpath = Path(take.take_dir) / "tracking.npz"
    try:
        track_person(
            take.video_path,
            engine=req.engine,
            clicks=req.clicks,
            output_npz=tpath,
            text_prompt=req.text_prompt,
            start_frame=int(take.start_frame or 0),
            max_frames=int(take.max_frames or 0),
        )
    except Exception as exc:
        raise HTTPException(400, f"Person tracking failed: {exc}")
    return {"ok": True, **load_tracking_summary(tpath)}


@app.delete("/api/takes/{clip_name}/tracking")
def api_clear_tracking(clip_name: str):
    take = STATE.resolve_take(clip_name)
    if take is None:
        raise HTTPException(404, "Take not found.")
    tpath = Path(take.take_dir) / "tracking.npz"
    if tpath.is_file():
        tpath.unlink()
    return {"ok": True, "available": False}


# Mount static frontend (explicitly register .js & .glb MIME types for Windows ES modules & WebGL)
import mimetypes as _mimetypes
_mimetypes.add_type("application/javascript", ".js")
_mimetypes.add_type("model/gltf-binary", ".glb")
WEB_DIR.mkdir(parents=True, exist_ok=True)


@app.middleware("http")
async def _no_stale_app_cache(request: Request, call_next):
    response = await call_next(request)
    p = request.url.path
    if p == "/" or (p.startswith("/static/") and not p.startswith("/static/vendor/") and not p.endswith(".glb")):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.is_file():
        return JSONResponse({"error": "Frontend index.html missing"}, status_code=500)
    return FileResponse(str(idx), headers={"Cache-Control": "no-store"})
