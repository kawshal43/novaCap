"""Take/session manifest management for Nova Cap (Single-Cam, 2-6 Multi-Cam, HMC Face, and Cache import)."""
from dataclasses import dataclass, field, asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

from . import CAMERA_LETTERS, MAX_BODY_CAMERAS, TAKES_DIR


def sanitize_clip_name(name: str, max_len: int = 40) -> str:
    """Make an ASCII-safe, URL-safe, Windows-path-safe folder/stem slug.

    Non-ASCII names (e.g. Sinhala/CJK/emoji) get a deterministic short hash
    suffix so two distinct Unicode filenames never collide while keeping all
    BVH paths, Blender armature names, and HTTP routes 100% ASCII-safe.
    """
    raw_stem = Path(name).stem if ("." in name or "/" in name or "\\" in name) else name
    ascii_only = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem)
    ascii_only = re.sub(r"_+", "_", ascii_only).strip("_-")
    needs_hash = ascii_only.lower() != re.sub(r"\s+", "_", raw_stem).strip().lower()
    h = hashlib.sha1(raw_stem.encode("utf-8", errors="ignore")).hexdigest()[:6]
    if not ascii_only:
        return f"take_{h}"
    if len(ascii_only) > max_len:
        ascii_only = ascii_only[:max_len].rstrip("_-")
        needs_hash = True
    return f"{ascii_only}_{h}" if needs_hash else ascii_only


def default_face_cam() -> dict[str, Any]:
    return {
        "mode": "off",  # off | body_cams | body_cam_pick | hmc_video | hmc_hybrid | audio_only | arkit_csv
        "body_cam_id": "A",
        "video_path": "",
        "sync_offset": 0,
        "sync_confidence": "",
        "sync_why": "",
        "fps": 24.0,
        "frames": 0,
        "width": 0,
        "height": 0,
        "has_audio": False,
        "vfr_warning": False,
        "vfr_detail": "",
        "audio_source": "auto",  # auto | external
        "external_audio_path": "",
        "external_audio_offset_sec": 0.0,
        "arkit_csv_path": "",
        "audio_mix": 0.75,
        "vad_threshold": 0.15,
        "audio_offset_ms": 0.0,
    }


def normalize_face_cam(fc: dict[str, Any] | None) -> dict[str, Any]:
    base = default_face_cam()
    if isinstance(fc, dict):
        for k in base:
            if k in fc and fc[k] is not None:
                base[k] = fc[k]
    return base


def normalize_cameras(cameras: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, raw in enumerate((cameras or [])[:MAX_BODY_CAMERAS]):
        cid = str(raw.get("id") or CAMERA_LETTERS[i]).upper()[:1]
        if cid not in CAMERA_LETTERS:
            cid = CAMERA_LETTERS[i]
        out.append({
            "id": cid,
            "label": str(raw.get("label") or f"Cam {cid}"),
            "video_path": str(raw.get("video_path") or "").strip().strip('"'),
            "focal_mm": float(raw.get("focal_mm") or 28.0),
            "enabled": bool(raw.get("enabled", True)),
            "sync_offset": int(raw.get("sync_offset") or 0),
            "sync_confidence": str(raw.get("sync_confidence") or ""),
            "sync_why": str(raw.get("sync_why") or ""),
            "fps": float(raw.get("fps") or 24.0),
            "frames": int(raw.get("frames") or 0),
            "width": int(raw.get("width") or 0),
            "height": int(raw.get("height") or 0),
            "has_audio": bool(raw.get("has_audio", False)),
            "vfr_warning": bool(raw.get("vfr_warning", False)),
            "vfr_detail": str(raw.get("vfr_detail") or ""),
        })
    return out


def compute_shared_window(take: "TakeManifest") -> dict[str, Any]:
    """Compute exact synchronized frame start per camera & shared frame count.

    Uses the exact same offset convention as `two_camera_merge.py`:
      positive `sync_offset` means Camera A started earlier (leads that camera).
      `first = max(0, max(rel_offs))` -> `start_k = first - rel_off_k`.
    """
    if take.take_type != "multicam" or not take.cameras:
        total = max(0, int(take.video_frames))
        s = min(max(0, int(take.start_frame)), max(0, total - 1)) if total else 0
        eff = max(0, total - s)
        if take.max_frames > 0:
            eff = min(eff, int(take.max_frames))
        fc = normalize_face_cam(take.face_cam)
        f_off = int(fc.get("sync_offset") or 0)
        face_start = max(0, s - f_off) if fc.get("video_path") else s
        return {
            "shared_frames": total,
            "cam_starts": {"A": s},
            "face_start": face_start,
            "effective_start": s,
            "effective_frames": eff,
            "enabled_ids": ["A"],
            "warnings": [],
        }

    enabled = [c for c in take.cameras if c.get("enabled", True) and c.get("video_path")]
    if not enabled:
        enabled = [c for c in take.cameras if c.get("video_path")]
    if not enabled:
        return {
            "shared_frames": 0,
            "cam_starts": {},
            "face_start": 0,
            "effective_start": 0,
            "effective_frames": 0,
            "enabled_ids": [],
            "warnings": ["No camera videos attached."],
        }

    ref_off = int(enabled[0].get("sync_offset") or 0)
    rel_offs = [int(c.get("sync_offset") or 0) - ref_off for c in enabled]

    fc = normalize_face_cam(take.face_cam)
    has_hmc_vid = (
        fc.get("mode") in ("hmc_video", "hmc_hybrid")
        and bool(fc.get("video_path"))
        and os.path.isfile(str(fc.get("video_path")))
    )
    hmc_rel_off = int(fc.get("sync_offset") or 0) - ref_off if has_hmc_vid else 0

    all_offs = list(rel_offs) + ([hmc_rel_off] if has_hmc_vid else [])
    first = max(0, max(all_offs))

    cam_starts: dict[str, int] = {}
    avails: list[int] = []
    warnings: list[str] = []
    ref_fps = float(enabled[0].get("fps") or take.video_fps or 24.0)

    for c, ro in zip(enabled, rel_offs):
        cid = c["id"]
        st = first - ro
        cam_starts[cid] = st
        fr = int(c.get("frames") or 0)
        if fr > 0:
            avails.append(max(0, fr - st))
        cfps = float(c.get("fps") or ref_fps)
        if abs(cfps - ref_fps) > 0.25:
            warnings.append(
                f"Cam {cid} is {cfps:.2f} fps vs Cam {enabled[0]['id']} {ref_fps:.2f} fps — matching FPS recommended."
            )
        if c.get("vfr_warning"):
            warnings.append(f"Cam {cid}: {c.get('vfr_detail') or 'Variable Frame Rate detected.'}")

    face_start = max(0, first - hmc_rel_off)
    if has_hmc_vid and int(fc.get("frames") or 0) > 0:
        avails.append(max(0, int(fc["frames"]) - face_start))
        ffps = float(fc.get("fps") or ref_fps)
        if abs(ffps - ref_fps) > 0.25:
            warnings.append(f"HMC Face Cam is {ffps:.2f} fps vs Body {ref_fps:.2f} fps.")

    shared = min(avails) if avails else 0
    trim_s = min(max(0, int(take.start_frame)), max(0, shared - 1)) if shared else 0
    eff = max(0, shared - trim_s)
    if take.max_frames > 0:
        eff = min(eff, int(take.max_frames))

    # Apply user In-trim shift onto all per-camera starts
    cam_starts_trimmed = {cid: st + trim_s for cid, st in cam_starts.items()}
    face_start_trimmed = face_start + trim_s

    return {
        "shared_frames": shared,
        "base_cam_starts": cam_starts,
        "cam_starts": cam_starts_trimmed,
        "base_face_start": face_start,
        "face_start": face_start_trimmed,
        "effective_start": trim_s,
        "effective_frames": eff,
        "enabled_ids": [c["id"] for c in enabled],
        "fps": ref_fps,
        "warnings": warnings,
    }


@dataclass
class TakeManifest:
    clip_name: str
    take_dir: str
    display_name: str = ""
    take_type: str = "single"  # "single" | "multicam"
    video_path: str = ""
    video_fps: float = 30.0
    video_frames: int = 0
    video_width: int = 0
    video_height: int = 0
    start_frame: int = 0
    max_frames: int = 0
    cameras: list[dict[str, Any]] = field(default_factory=list)
    face_cam: dict[str, Any] = field(default_factory=default_face_cam)
    preview_mp4: str = ""
    boxes_json: str = ""
    body_npz: str = ""
    face_npz: str = ""
    calibration_npz: str = ""
    overlay_mp4: str = ""
    bvh_path: str = ""
    bvh_stem: str = ""
    camera_json: str = ""
    analyze_summary: dict[str, Any] = field(default_factory=dict)
    multicam_summary: dict[str, Any] = field(default_factory=dict)
    capture_settings: dict[str, Any] = field(default_factory=dict)
    bvh_settings: dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def __post_init__(self):
        if not self.display_name:
            self.display_name = Path(self.video_path).stem if self.video_path else self.clip_name
        self.cameras = normalize_cameras(self.cameras)
        self.face_cam = normalize_face_cam(self.face_cam)

    @property
    def manifest_path(self) -> Path:
        return Path(self.take_dir) / "take.json"

    def save(self) -> Path:
        d = Path(self.take_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, ensure_ascii=False)
        return self.manifest_path

    @classmethod
    def load(cls, path: Path | str) -> "TakeManifest":
        p = Path(path)
        if p.is_dir():
            p = p / "take.json"
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if not filtered.get("take_dir"):
            filtered["take_dir"] = str(p.parent)
        return cls(**filtered)

    def refresh_artifacts(self):
        """Re-check file existence on disk so badges stay accurate."""
        for attr in (
            "preview_mp4",
            "boxes_json",
            "body_npz",
            "face_npz",
            "calibration_npz",
            "overlay_mp4",
            "bvh_path",
            "camera_json",
        ):
            val = getattr(self, attr)
            if val and not os.path.isfile(val):
                setattr(self, attr, "")

        d = Path(self.take_dir)
        if not self.body_npz and (d / "mhr_frames.npz").is_file():
            self.body_npz = str(d / "mhr_frames.npz")
        if not self.face_npz and (d / "face_frames.npz").is_file():
            self.face_npz = str(d / "face_frames.npz")
        if not self.calibration_npz and (d / "calibration.npz").is_file():
            self.calibration_npz = str(d / "calibration.npz")
        if not self.preview_mp4 and (d / "preview.mp4").is_file():
            self.preview_mp4 = str(d / "preview.mp4")
        if not self.boxes_json and (d / "preview_boxes.json").is_file():
            self.boxes_json = str(d / "preview_boxes.json")
        if not self.overlay_mp4 and (d / "overlay.mp4").is_file():
            self.overlay_mp4 = str(d / "overlay.mp4")
        if not self.camera_json and (d / "camera.json").is_file():
            self.camera_json = str(d / "camera.json")
        if not self.bvh_path and d.is_dir():
            bvhs = sorted(d.glob("*.bvh"), key=lambda x: x.stat().st_mtime, reverse=True)
            if bvhs:
                self.bvh_path = str(bvhs[0])
                self.bvh_stem = bvhs[0].stem

    def enabled_cameras(self) -> list[dict[str, Any]]:
        return [c for c in self.cameras if c.get("enabled", True) and c.get("video_path")]

    def available_camera_views(self) -> list[str]:
        """Return calibrated camera view letters available in camera.json (e.g. ['a','b','c','d','e'])."""
        if self.camera_json and os.path.isfile(self.camera_json):
            try:
                data = json.loads(Path(self.camera_json).read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("views"), dict):
                    return sorted(data["views"].keys())
                if isinstance(data, dict) and data.get("view"):
                    return [str(data["view"]).lower()]
            except Exception:
                pass
        if self.take_type == "multicam" and self.cameras:
            return [c["id"].lower() for c in self.enabled_cameras()]
        return ["a"] if self.camera_json else []

    def find_face_bvh(self) -> str:
        """Return path to a standalone Face-Only BVH (*_F.bvh) if one exists in this take."""
        if self.bvh_path and os.path.isfile(self.bvh_path) and Path(self.bvh_path).stem.endswith("_F"):
            return self.bvh_path
        d = Path(self.take_dir)
        cand = d / f"{self.clip_name}_F.bvh"
        if cand.is_file():
            return str(cand)
        if d.is_dir():
            face_bvhs = sorted(d.glob("*_F.bvh"), key=lambda x: x.stat().st_mtime, reverse=True)
            if face_bvhs:
                return str(face_bvhs[0])
        return ""

    def is_face_only(self) -> bool:
        """True if this take is configured or captured strictly as Face-Only (no body)."""
        has_body = bool(self.body_npz and os.path.isfile(self.body_npz))
        has_face = bool(self.face_npz and os.path.isfile(self.face_npz))
        if self.take_type == "face":
            return True
        if has_face and not has_body:
            return True
        if self.capture_settings and self.capture_settings.get("capture_body") is False:
            return True
        return False

    def badges(self) -> str:
        tags = []
        if self.take_type == "multicam":
            n_en = len(self.enabled_cameras())
            tags.append(f"{n_en}CAM")
        elif self.is_face_only():
            tags.append("FACE ONLY")
        if self.body_npz and os.path.isfile(self.body_npz):
            tags.append("BODY")
        if self.face_npz and os.path.isfile(self.face_npz):
            fmode = self.face_cam.get("mode", "")
            if fmode == "hmc_hybrid":
                tags.append("HMC+AUD")
            elif fmode == "hmc_video":
                tags.append("HMC")
            elif fmode == "audio_only":
                tags.append("AUDIO")
            elif fmode == "arkit_csv":
                tags.append("CSV")
            else:
                tags.append("FACE")
        if self.bvh_path and os.path.isfile(self.bvh_path):
            tags.append("BVH")
        if self.camera_json and os.path.isfile(self.camera_json):
            tags.append("CAM")
        if self.overlay_mp4 and os.path.isfile(self.overlay_mp4):
            tags.append("OVL")
        elif self.preview_mp4 and os.path.isfile(self.preview_mp4):
            tags.append("PRV")
        return " · ".join(tags) if tags else "RAW"


def create_or_open_take(
    video_path: str,
    meta: dict[str, Any] | None = None,
    face_only: bool = False,
    default_face_mode: str = "body_cams",
) -> TakeManifest:
    """Create or load the studio take folder for a single-camera or face-only video file."""
    TAKES_DIR.mkdir(parents=True, exist_ok=True)
    raw_stem = Path(video_path).stem
    clip = sanitize_clip_name(f"{raw_stem}_face" if face_only else raw_stem)
    take_dir = TAKES_DIR / clip
    manifest_file = take_dir / "take.json"
    if manifest_file.is_file():
        try:
            take = TakeManifest.load(manifest_file)
            take.video_path = str(Path(video_path).resolve())
            take.display_name = f"{raw_stem} (Face)" if face_only else raw_stem
            if face_only:
                take.take_type = "face"
                if take.face_cam.get("mode", "off") == "off":
                    take.face_cam["mode"] = default_face_mode or "body_cams"
                take.face_cam["video_path"] = take.video_path
            if meta:
                take.video_fps = float(meta.get("fps", take.video_fps))
                take.video_frames = int(meta.get("frames", take.video_frames))
                take.video_width = int(meta.get("width", take.video_width))
                take.video_height = int(meta.get("height", take.video_height))
            take.refresh_artifacts()
            take.save()
            return take
        except Exception:
            pass

    meta = meta or {}
    fc = default_face_cam()
    if face_only:
        fc["mode"] = default_face_mode or "body_cams"
        fc["video_path"] = str(Path(video_path).resolve())
        fc["fps"] = float(meta.get("fps", 30.0))
        fc["frames"] = int(meta.get("frames", 0))
        fc["width"] = int(meta.get("width", 0))
        fc["height"] = int(meta.get("height", 0))
        fc["has_audio"] = bool(meta.get("has_audio", False))
    take = TakeManifest(
        clip_name=clip,
        display_name=f"{raw_stem} (Face)" if face_only else raw_stem,
        take_type="face" if face_only else "single",
        take_dir=str(take_dir),
        video_path=str(Path(video_path).resolve()),
        video_fps=float(meta.get("fps", 30.0)),
        video_frames=int(meta.get("frames", 0)),
        video_width=int(meta.get("width", 0)),
        video_height=int(meta.get("height", 0)),
        face_cam=fc,
        capture_settings={"capture_body": not face_only, "capture_face": face_only} if face_only else {},
    )
    take.refresh_artifacts()
    take.save()
    return take


def create_or_update_multicam_take(
    display_name: str,
    cameras: list[dict[str, Any]],
    face_cam: dict[str, Any] | None = None,
    existing_clip: str = "",
) -> TakeManifest:
    """Create or update a 2-6 Multi-Camera + optional HMC Face take."""
    TAKES_DIR.mkdir(parents=True, exist_ok=True)
    norm_cams = normalize_cameras(cameras)
    if len(norm_cams) < 1:
        raise ValueError("At least 1 camera video is required.")

    raw_name = (display_name or "").strip() or (
        Path(norm_cams[0]["video_path"]).stem + f"_{len(norm_cams)}cam"
        if norm_cams[0]["video_path"]
        else f"Studio_Take_{datetime.now().strftime('%H%M%S')}"
    )
    clip = existing_clip.strip() if existing_clip else sanitize_clip_name(raw_name)
    take_dir = TAKES_DIR / clip
    manifest_file = take_dir / "take.json"

    old_video = ""
    if manifest_file.is_file() and existing_clip:
        take = TakeManifest.load(manifest_file)
        old_video = take.video_path or ""
        take.display_name = raw_name
    else:
        # Ensure unique slug if creating brand new take
        if manifest_file.is_file() and not existing_clip:
            clip = sanitize_clip_name(f"{raw_name}_{datetime.now().strftime('%H%M%S')}")
            take_dir = TAKES_DIR / clip
        take = TakeManifest(
            clip_name=clip,
            display_name=raw_name,
            take_type="multicam" if len(norm_cams) >= 2 else "single",
            take_dir=str(take_dir),
        )

    take.take_type = "multicam" if len(norm_cams) >= 2 else "single"
    take.cameras = norm_cams
    if face_cam is not None:
        take.face_cam = normalize_face_cam(face_cam)

    # Mirror Cam A as primary video_path for compatibility with single-cam tools
    primary = next((c for c in norm_cams if c.get("enabled", True) and c.get("video_path")), norm_cams[0])
    new_video = primary["video_path"]
    if (
        old_video
        and new_video
        and os.path.normcase(os.path.abspath(old_video)) != os.path.normcase(os.path.abspath(new_video))
    ):
        # Source video changed on an existing take -> purge stale video-bound artifacts & trim
        # so an old overlay.mp4 or tracking lock can NEVER ghost onto the new video!
        take.start_frame = 0
        take.max_frames = 0
        take.overlay_mp4 = ""
        take.preview_mp4 = ""
        take.boxes_json = ""
        take.camera_json = ""
        for stale_name in ("overlay.mp4", "preview.mp4", "preview_boxes.json", "tracking.npz", "camera_trajectory.npz"):
            stale_p = Path(take.take_dir) / stale_name
            if stale_p.is_file():
                try:
                    stale_p.unlink()
                except OSError:
                    pass

    take.video_path = new_video
    take.video_fps = float(primary.get("fps") or 24.0)
    take.video_width = int(primary.get("width") or 0)
    take.video_height = int(primary.get("height") or 0)

    win = compute_shared_window(take)
    take.video_frames = int(win["shared_frames"] or primary.get("frames") or 0)
    take.refresh_artifacts()
    take.save()
    return take


def list_takes() -> list[TakeManifest]:
    """Return all studio takes sorted by most recently updated."""
    if not TAKES_DIR.is_dir():
        return []
    items: list[TakeManifest] = []
    for sub in TAKES_DIR.iterdir():
        if not sub.is_dir():
            continue
        mf = sub / "take.json"
        if mf.is_file():
            try:
                t = TakeManifest.load(mf)
                t.refresh_artifacts()
                items.append(t)
            except Exception:
                continue
    items.sort(key=lambda t: t.updated_at or "", reverse=True)
    return items


def delete_take(take: TakeManifest) -> bool:
    """Safely remove a studio_takes/ subfolder (never deletes external Blendcap_Cache)."""
    tdir = Path(take.take_dir).resolve()
    root = TAKES_DIR.resolve()
    try:
        tdir.relative_to(root)
    except ValueError:
        return False
    if tdir.is_dir():
        shutil.rmtree(tdir, ignore_errors=False)
        return True
    return False


def import_existing_cache_folder(folder: str) -> TakeManifest:
    """Wrap an existing BlendCap Capture_* cache folder (single or multi-cam) into a TakeManifest."""
    d = Path(folder)
    if (d / "take.json").is_file():
        t = TakeManifest.load(d / "take.json")
        t.refresh_artifacts()
        return t

    raw_name = d.name
    if raw_name.startswith("Capture_"):
        raw_name = raw_name[len("Capture_") :]
    clip = sanitize_clip_name(raw_name)

    video_path = ""
    cache_params = d / ".cache_params"
    if cache_params.is_file():
        lines = cache_params.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) >= 7 and os.path.isfile(lines[6].strip()):
            video_path = lines[6].strip()

    # Detect multi-cam BlendCap cache folders (cam_a, cam_b, ...)
    cams: list[dict[str, Any]] = []
    for ch in CAMERA_LETTERS:
        sub = d / f"cam_{ch.lower()}"
        if sub.is_dir() and (sub / "mhr_frames.npz").is_file():
            cp = sub / ".cache_params"
            vp = ""
            if cp.is_file():
                lns = cp.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lns) >= 7 and os.path.isfile(lns[6].strip()):
                    vp = lns[6].strip()
            cams.append({"id": ch, "label": f"Cam {ch}", "video_path": vp, "enabled": True})

    take = TakeManifest(
        clip_name=clip,
        display_name=raw_name,
        take_type="multicam" if len(cams) >= 2 else "single",
        take_dir=str(d),
        video_path=video_path or (cams[0]["video_path"] if cams else ""),
        cameras=cams,
    )
    for name in ("overlay.mp4", "mocap_overlay.mp4", "preview_overlay.mp4"):
        if (d / name).is_file():
            take.overlay_mp4 = str(d / name)
            break
    take.refresh_artifacts()
    if not take.bvh_path and d.parent.name == "Blendcap_Cache":
        bvh_dir = d.parent / "bvh_exports"
        if bvh_dir.is_dir():
            matches = sorted(
                [f for f in bvh_dir.glob("*.bvh") if raw_name[:12] in f.stem],
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            if matches:
                take.bvh_path = str(matches[0])
                take.bvh_stem = matches[0].stem
    return take
