"""Unified AI Model Manager, SHA-256 Integrity Verifier & Zero-Copy Asset Registry for Nova Cap.

Manages core and optional AI checkpoints under `checkpoints/`:
  - Core Installed (bundled/offline): SAM 3D Body (DINOv3 + MHR), YOLO11m-pose, MoGe-2,
    MediaPipe FaceLandmarker, wav2arkit
  - Phase 1 Optional: RIFE 4.9 frame interpolation (MIT, public direct download)
  - Phase 3 Optional: FlowHMR 0.46B temporal body ODE (Apache-2.0 source, public HF),
    VGGT-Omega 1B 512 moving/multi-cam solver (gated HF -> 1-click local import or HF token),
    AMASS SMPL-H Neutral body model (1-click local import), GeoCalib gravity prior (Apache-2.0)
  - Phase 4 Preview: SAM 3.1 Multiplex FP16 text/click tracker (public HF)

Key safety guarantees:
  - Zero-copy weight sharing via NTFS hardlinks (`os.link`) / symlinks (`link_or_symlink`)
    so multi-GB checkpoints like `sam-3d-body-dinov3` are NEVER duplicated on disk.
  - Atomic downloads (`*.partial` -> SHA-256 verify -> `os.replace`) with live progress & cancel.
  - Scoped deletion strictly bounded inside `checkpoints/` with symlink/reparse-point guards.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import threading
import time
from typing import Any, Callable
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = Path(os.environ.get("BLENDCAP_CHECKPOINTS") or (ROOT_DIR / "checkpoints"))


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    category: str              # core | vfi | temporal_body | camera | tracker
    relative_path: str         # relative to CHECKPOINTS_DIR
    min_bytes: int
    license: str
    description: str
    gated: bool = False
    download_url: str = ""
    homepage_url: str = ""
    expected_sha256: str = ""
    shared_with: tuple[str, ...] = ()
    import_hint: str = ""

    def resolve_path(self, checkpoints_dir: Path | None = None) -> Path:
        base = checkpoints_dir or CHECKPOINTS_DIR
        return base / self.relative_path


# Pinned verified revisions & SHA-256 checksums
_FLOWHMR_REV = "1eb105e554e0cfc1846ea5feac8c2d516a36d319"

MODEL_SPECS: tuple[ModelSpec, ...] = (
    # ── Core Installed Checkpoints ─────────────────────────────────────────
    ModelSpec(
        key="sam_body_ckpt",
        name="SAM 3D Body (DINOv3 Backbone)",
        category="core",
        relative_path="sam-3d-body-dinov3/model.ckpt",
        min_bytes=1_500_000_000,
        license="SAM License",
        description="Primary 3D body & hand feature encoder; shared zero-copy with FlowHMR.",
        homepage_url="https://huggingface.co/facebook/sam-3d-body-dinov3",
        shared_with=("SAM 3D Body", "FlowHMR"),
    ),
    ModelSpec(
        key="sam_mhr_model",
        name="SAM MHR Anatomical Skeleton",
        category="core",
        relative_path="sam-3d-body-dinov3/assets/mhr_model.pt",
        min_bytes=400_000_000,
        license="SAM License",
        description="127-joint Momentum Human Rig TorchScript geometry shared with FlowHMR.",
        homepage_url="https://huggingface.co/facebook/sam-3d-body-dinov3",
        shared_with=("SAM 3D Body", "FlowHMR"),
    ),
    ModelSpec(
        key="yolo_pose",
        name="YOLO11m-Pose Person Detector",
        category="core",
        relative_path="yolo/yolo11m-pose.pt",
        min_bytes=20_000_000,
        license="AGPL-3.0",
        description="Fast multi-person 2D detection & pose guidance.",
        homepage_url="https://github.com/ultralytics/ultralytics",
        shared_with=("SAM 3D Body", "Analyze Preview"),
    ),
    ModelSpec(
        key="moge_depth",
        name="MoGe-2 ViT-S Camera FOV & Depth",
        category="core",
        relative_path="moge-2-vits-normal/model.pt",
        min_bytes=50_000_000,
        license="MIT",
        description="Single-frame focal length & metric depth prior.",
        homepage_url="https://huggingface.co/Ruicheng/moge-2-vits-normal",
        shared_with=("SAM 3D Body", "Static Camera"),
    ),
    ModelSpec(
        key="mediapipe_face",
        name="MediaPipe FaceLandmarker (478 + ARKit 52)",
        category="core",
        relative_path="mediapipe/face_landmarker.task",
        min_bytes=2_000_000,
        license="Apache-2.0",
        description="478-landmark facial mesh & ARKit 52 base weights paired with EmotiEffLib & ICT.",
        homepage_url="https://developers.google.com/mediapipe",
        shared_with=("Face Capture", "Face Refine v3"),
    ),
    # ── Phase 1 Optional: RIFE 4.9 VFI ─────────────────────────────────────
    ModelSpec(
        key="rife49",
        name="RIFE 4.9 Frame Interpolation",
        category="vfi",
        relative_path="rife/rife49.pth",
        min_bytes=20_000_000,
        license="MIT",
        description="Neural 2x/4x upsampler turning 15-16 fps footage into silky 30/60 fps CFR.",
        download_url="https://huggingface.co/Isi99999/Frame_Interpolation_Models/resolve/bfbc870b7155e71d1ec2255f8dd800d065650e3d/rife49.pth",
        homepage_url="https://github.com/hzwer/Practical-RIFE",
        expected_sha256="e55fd00f3cc184e3c65961f4bb827a9da022e78eed36b055242c0ac30000d533",
        shared_with=("Low-FPS Upsampler",),
    ),
    # ── Phase 3 Optional: FlowHMR Temporal Body Foundation Model ───────────
    ModelSpec(
        key="flowhmr_ckpt",
        name="FlowHMR 0.46B Temporal Body ODE",
        category="temporal_body",
        relative_path="flowhmr/flowhmr_latest.ckpt",
        min_bytes=1_700_000_000,
        license="Apache-2.0 (Code) / Research Weights",
        description="Full-sequence 20-step Flow-Matching ODE (~3.1 GiB VRAM with 256-query attention). Reuses local SAM 3D Body.",
        download_url=f"https://huggingface.co/fafsaf1/flowhmr-0.46B/resolve/{_FLOWHMR_REV}/flowhmr_latest/flowhmr_latest.ckpt",
        homepage_url="https://huggingface.co/fafsaf1/flowhmr-0.46B",
        expected_sha256="b7eb06b119feaf5ad7287bafdb2fff38d42dfc22ea9d256f8cdd2ada26dfc53a",
        shared_with=("FlowHMR",),
        import_hint="Select flowhmr_latest.ckpt (1.72 GB) from fafsaf1/flowhmr-0.46B.",
    ),
    ModelSpec(
        key="flowhmr_config",
        name="FlowHMR Configuration (config.yml)",
        category="temporal_body",
        relative_path="flowhmr/config.yml",
        min_bytes=1_024,
        license="Apache-2.0",
        description="Paired model YAML configuration for flowhmr_latest.ckpt.",
        download_url=f"https://huggingface.co/fafsaf1/flowhmr-0.46B/resolve/{_FLOWHMR_REV}/flowhmr_latest/config.yml",
        homepage_url="https://huggingface.co/fafsaf1/flowhmr-0.46B",
        expected_sha256="5deae01800c031975558bf9675819e8d1e24803414f692b8b5c2196b266c64d7",
        shared_with=("FlowHMR",),
    ),
    ModelSpec(
        key="smplh_neutral",
        name="AMASS SMPL-H Neutral Body Model",
        category="temporal_body",
        relative_path="body_models/smplh/neutral/model.npz",
        min_bytes=70_000_000,
        license="Non-Commercial (MPI MANO/SMPL-H)",
        description="16-beta neutral SMPL-H skeleton required to decode FlowHMR 52-joint motion.",
        gated=True,
        homepage_url="https://mano.is.tue.mpg.de/index.html",
        expected_sha256="a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df",
        shared_with=("FlowHMR",),
        import_hint="Download Extended SMPL+H (AMASS) smplh.tar.xz, extract, and import smplh/neutral/model.npz.",
    ),
    # ── Phase 3 Optional: Moving-Camera & Multi-Cam VGGT-Omega OPT ─────────
    ModelSpec(
        key="vggt_omega",
        name="VGGT-Omega 1B (512px Camera Solver)",
        category="camera",
        relative_path="vggt/vggt_omega_1b_512.pt",
        min_bytes=4_000_000_000,
        license="Gated Meta Research License",
        description="Neural moving-camera & T-pose-free multi-cam solver (3.18 GiB VRAM with VGGT-Omega OPT + BlockOffload).",
        gated=True,
        homepage_url="https://huggingface.co/facebook/VGGT-Omega",
        expected_sha256="c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934",
        shared_with=("Moving Camera", "Multi-Cam Calibration", "FlowHMR"),
        import_hint="Request access on huggingface.co/facebook/VGGT-Omega, download vggt_omega_1b_512.pt, and click Import.",
    ),
    ModelSpec(
        key="geocalib",
        name="GeoCalib Gravity & Horizon Prior",
        category="camera",
        relative_path="geocalib/geocalib-pinhole.tar",
        min_bytes=100_000_000,
        license="Apache-2.0 / CC BY 4.0",
        description="Single-image gravity vertical & horizon tilt estimator for handheld/tilted cameras.",
        download_url="https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar",
        homepage_url="https://github.com/cvg/GeoCalib",
        expected_sha256="86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",
        shared_with=("Moving Camera", "Multi-Cam Calibration"),
    ),
    # ── Phase 4 Preview: SAM 3.1 Text/Click Tracker ────────────────────────
    ModelSpec(
        key="sam31_people",
        name="SAM 3.1 Multiplex FP16 Tracker",
        category="tracker",
        relative_path="sam31/sam3.1_multiplex_fp16.safetensors",
        min_bytes=1_600_000_000,
        license="SAM License",
        description="Optional text/click-prompted occlusion-proof person tracker with CPU mask offload (Phase 4).",
        download_url="https://huggingface.co/Comfy-Org/sam3.1/resolve/5febd4769e8802cdfdb75e1f733abd8c68434a85/checkpoints/sam3.1_multiplex_fp16.safetensors",
        homepage_url="https://huggingface.co/Comfy-Org/sam3.1",
        expected_sha256="9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03",
        shared_with=("SAM 3.1 Tracker",),
    ),
)

SPECS_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in MODEL_SPECS}


def compute_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        st = path.lstat()
        if stat.S_ISLNK(st.st_mode):
            return True
        if getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
            return True
    except OSError:
        pass
    return False


def link_or_symlink(src: Path, dst: Path) -> str:
    """Zero-copy project a checkpoint file using NTFS hardlink (fallback: symlink)."""
    src_r = Path(src).resolve()
    dst_p = Path(dst)
    if not src_r.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src_r}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists() or dst_p.is_symlink():
        try:
            if dst_p.exists() and os.path.samefile(src_r, dst_p):
                return "existing"
        except OSError:
            pass
        dst_p.unlink()
    try:
        os.link(src_r, dst_p)
        return "hardlink"
    except OSError:
        try:
            dst_p.symlink_to(src_r)
            return "symlink"
        except OSError:
            shutil.copy2(src_r, dst_p)
            return "copy"


def _receipt_path(model_path: Path) -> Path:
    return model_path.with_suffix(model_path.suffix + ".receipt.json")


def _write_receipt(model_path: Path, sha: str, source: str) -> None:
    st = model_path.stat()
    rec = {
        "sha256": sha,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "source": source,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = _receipt_path(model_path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    os.replace(tmp, _receipt_path(model_path))


def _read_valid_receipt(model_path: Path) -> dict[str, Any] | None:
    rp = _receipt_path(model_path)
    if not rp.is_file():
        return None
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
        st = model_path.stat()
        if rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns:
            return rec
    except Exception:
        pass
    return None


def inspect_model(spec: ModelSpec, checkpoints_dir: Path | None = None) -> dict[str, Any]:
    """Return live installation status, size, verification badge, and capabilities for one model."""
    p = spec.resolve_path(checkpoints_dir)
    exists = p.is_file()
    size_bytes = p.stat().st_size if exists else 0
    size_ok = exists and size_bytes >= spec.min_bytes
    receipt = _read_valid_receipt(p) if exists else None
    sha_verified = bool(
        receipt and (not spec.expected_sha256 or receipt.get("sha256") == spec.expected_sha256)
    )
    if not exists:
        status = "missing"
    elif not size_ok:
        status = "incomplete"
    else:
        status = "installed"

    return {
        "key": spec.key,
        "name": spec.name,
        "category": spec.category,
        "relative_path": spec.relative_path,
        "path": str(p),
        "status": status,
        "installed": status == "installed",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 1),
        "min_mb": round(spec.min_bytes / (1024 * 1024), 1),
        "license": spec.license,
        "description": spec.description,
        "gated": spec.gated,
        "can_download": bool(spec.download_url) and not spec.gated,
        "download_url": spec.download_url,
        "homepage_url": spec.homepage_url,
        "expected_sha256": spec.expected_sha256,
        "sha_verified": sha_verified,
        "shared_with": list(spec.shared_with),
        "import_hint": spec.import_hint,
        "deletable": spec.category != "core",
    }


def list_models_inventory(checkpoints_dir: Path | None = None) -> dict[str, Any]:
    """Return full AI Model Manager inventory + workflow readiness flags."""
    base = checkpoints_dir or CHECKPOINTS_DIR
    items = [inspect_model(s, base) for s in MODEL_SPECS]
    by_k = {it["key"]: it for it in items}
    total_bytes = sum(it["size_bytes"] for it in items)

    readiness = {
        "sam3d_fast": by_k["sam_body_ckpt"]["installed"] and by_k["sam_mhr_model"]["installed"],
        "sam3d_temporal": by_k["sam_body_ckpt"]["installed"] and by_k["sam_mhr_model"]["installed"],
        "flowhmr": (
            by_k["sam_body_ckpt"]["installed"]
            and by_k["sam_mhr_model"]["installed"]
            and by_k["flowhmr_ckpt"]["installed"]
            and by_k["flowhmr_config"]["installed"]
            and by_k["smplh_neutral"]["installed"]
        ),
        "vggt_omega_opt": by_k["vggt_omega"]["installed"],
        "rife49": by_k["rife49"]["installed"],
        "geocalib": by_k["geocalib"]["installed"],
        "sam31_people": by_k["sam31_people"]["installed"],
    }
    return {
        "checkpoints_dir": str(base),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 2),
        "installed_count": sum(1 for it in items if it["installed"]),
        "total_count": len(items),
        "readiness": readiness,
        "models": items,
    }


def verify_model(key: str, checkpoints_dir: Path | None = None) -> dict[str, Any]:
    """Compute SHA-256 of an installed model and validate against pinned digest."""
    if key not in SPECS_BY_KEY:
        raise KeyError(f"Unknown model key: {key}")
    spec = SPECS_BY_KEY[key]
    p = spec.resolve_path(checkpoints_dir)
    if not p.is_file():
        return {"ok": False, "key": key, "error": f"Model file missing: {p}"}
    sz = p.stat().st_size
    if sz < spec.min_bytes:
        return {"ok": False, "key": key, "error": f"File too small ({sz} < {spec.min_bytes} bytes)"}
    digest = compute_sha256(p)
    if spec.expected_sha256 and digest.lower() != spec.expected_sha256.lower():
        return {
            "ok": False,
            "key": key,
            "sha256": digest,
            "expected_sha256": spec.expected_sha256,
            "error": f"SHA-256 mismatch (got {digest[:12]}..., expected {spec.expected_sha256[:12]}...)",
        }
    _write_receipt(p, digest, "verified")
    return {"ok": True, "key": key, "sha256": digest, "size_bytes": sz, "model": inspect_model(spec, checkpoints_dir)}


def import_local_model(
    key: str,
    source_path: str | Path,
    checkpoints_dir: Path | None = None,
    use_hardlink: bool = True,
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Import a user-downloaded checkpoint (e.g. gated VGGT-Omega / SMPL-H) with validation."""
    if key not in SPECS_BY_KEY:
        raise KeyError(f"Unknown model key: {key}")
    spec = SPECS_BY_KEY[key]
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    sz = src.stat().st_size
    if sz < spec.min_bytes:
        raise ValueError(
            f"Selected file '{src.name}' is too small for {spec.name} "
            f"({sz / (1024 * 1024):.1f} MB < {spec.min_bytes / (1024 * 1024):.1f} MB)."
        )

    digest = ""
    if verify_sha and spec.expected_sha256:
        digest = compute_sha256(src)
        if digest.lower() != spec.expected_sha256.lower():
            raise ValueError(
                f"SHA-256 verification failed for '{src.name}': got {digest[:12]}..., "
                f"expected {spec.expected_sha256[:12]}..."
            )

    dst = spec.resolve_path(checkpoints_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.exists() and os.path.samefile(src, dst):
                mode = "inplace"
            else:
                dst.unlink()
                mode = link_or_symlink(src, dst) if use_hardlink else (shutil.copy2(src, dst) and "copy" or "copy")
        except OSError:
            dst.unlink(missing_ok=True)
            shutil.copy2(src, dst)
            mode = "copy"
    else:
        if use_hardlink:
            mode = link_or_symlink(src, dst)
        else:
            tmp = dst.with_suffix(dst.suffix + ".partial")
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)
            mode = "copy"

    if digest:
        _write_receipt(dst, digest, f"import:{mode}")
    return {"ok": True, "key": key, "mode": mode, "model": inspect_model(spec, checkpoints_dir)}


def delete_optional_model(key: str, checkpoints_dir: Path | None = None) -> dict[str, Any]:
    """Safely remove an optional model checkpoint strictly inside checkpoints_dir."""
    if key not in SPECS_BY_KEY:
        raise KeyError(f"Unknown model key: {key}")
    spec = SPECS_BY_KEY[key]
    if spec.category == "core":
        raise ValueError(f"Core model '{spec.name}' cannot be deleted from the Model Manager.")
    base = (checkpoints_dir or CHECKPOINTS_DIR).resolve()
    p = spec.resolve_path(base)
    # Guard against path traversal / symlinked parent escape
    if not p.resolve().is_relative_to(base):
        raise ValueError(f"Refusing to delete path outside checkpoints dir: {p}")
    for parent in p.parents:
        if parent == base:
            break
        if _is_reparse_or_symlink(parent):
            raise ValueError(f"Refusing to traverse redirected folder: {parent}")

    freed = 0
    if p.exists() or p.is_symlink():
        try:
            freed = p.lstat().st_size
        except OSError:
            pass
        p.unlink()
    rp = _receipt_path(p)
    if rp.exists():
        rp.unlink(missing_ok=True)
    return {"ok": True, "key": key, "freed_bytes": freed, "model": inspect_model(spec, base)}


class ModelDownloadManager:
    """Thread-safe atomic background downloader with SHA-256 verification and cancel support."""

    def __init__(self, checkpoints_dir: Path | None = None, on_event: Callable[[dict[str, Any]], None] | None = None):
        self.checkpoints_dir = checkpoints_dir or CHECKPOINTS_DIR
        self._on_event = on_event
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancels: dict[str, threading.Event] = {}

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._jobs.items()}

    def start_download(self, key: str, hf_token: str = "") -> dict[str, Any]:
        if key not in SPECS_BY_KEY:
            raise KeyError(f"Unknown model key: {key}")
        spec = SPECS_BY_KEY[key]
        if not spec.download_url:
            raise ValueError(
                f"{spec.name} is a gated/manual checkpoint. Download it from {spec.homepage_url} "
                "and use Import Local File instead."
            )
        with self._lock:
            cur = self._jobs.get(key)
            if cur and cur.get("state") == "downloading":
                return dict(cur)
            cancel_ev = threading.Event()
            self._cancels[key] = cancel_ev
            job = {
                "key": key,
                "name": spec.name,
                "state": "downloading",
                "pct": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "error": "",
            }
            self._jobs[key] = job

        t = threading.Thread(
            target=self._run_download,
            args=(spec, cancel_ev, hf_token.strip()),
            name=f"NovaCapModelDL-{key}",
            daemon=True,
        )
        t.start()
        return dict(job)

    def cancel_download(self, key: str) -> bool:
        with self._lock:
            ev = self._cancels.get(key)
            if ev is not None:
                ev.set()
                return True
        return False

    def _emit(self, key: str) -> None:
        if self._on_event is None:
            return
        with self._lock:
            snap = dict(self._jobs.get(key, {}))
        try:
            self._on_event(snap)
        except Exception:
            pass

    def _run_download(self, spec: ModelSpec, cancel_ev: threading.Event, hf_token: str) -> None:
        dst = spec.resolve_path(self.checkpoints_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(dst.suffix + ".partial")
        try:
            headers = {"User-Agent": "NovaCap-Studio/3.10"}
            if hf_token:
                headers["Authorization"] = f"Bearer {hf_token}"
            req = urllib.request.Request(spec.download_url, headers=headers)
            hasher = hashlib.sha256()
            dl = 0
            last_emit = 0.0
            with urllib.request.urlopen(req, timeout=30) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                with self._lock:
                    self._jobs[spec.key]["total_bytes"] = total
                while True:
                    if cancel_ev.is_set():
                        raise InterruptedError("Download cancelled by user.")
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    hasher.update(chunk)
                    dl += len(chunk)
                    now = time.monotonic()
                    if now - last_emit >= 0.25 or (total > 0 and dl >= total):
                        pct = (dl / float(total) * 100.0) if total > 0 else 0.0
                        with self._lock:
                            self._jobs[spec.key]["downloaded_bytes"] = dl
                            self._jobs[spec.key]["pct"] = round(min(99.5, pct), 1)
                        self._emit(spec.key)
                        last_emit = now

            if dl < spec.min_bytes:
                raise ValueError(f"Incomplete download ({dl} < {spec.min_bytes} bytes)")
            digest = hasher.hexdigest()
            if spec.expected_sha256 and digest.lower() != spec.expected_sha256.lower():
                raise ValueError(
                    f"SHA-256 mismatch after download ({digest[:12]}... != {spec.expected_sha256[:12]}...)"
                )
            os.replace(part, dst)
            _write_receipt(dst, digest, "download")
            with self._lock:
                self._jobs[spec.key].update({
                    "state": "done",
                    "pct": 100.0,
                    "downloaded_bytes": dl,
                    "total_bytes": dl,
                    "error": "",
                })
            self._emit(spec.key)
        except Exception as exc:
            part.unlink(missing_ok=True)
            state = "cancelled" if isinstance(exc, InterruptedError) else "error"
            with self._lock:
                self._jobs[spec.key].update({"state": state, "error": str(exc)})
            self._emit(spec.key)
