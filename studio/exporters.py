"""Pro Export Suite for Nova Cap v3.9:
1. Direct FBX Export (Native NovaCap, Mixamo, UE5 Manny/Quinn) via headless Blender 5.2
2. Apple / UE5 MetaHuman Live Link Face 61-Channel CSV Export (63 columns incl. Timecode & BlendshapeCount)
3. Real-time Unreal Engine 5 Live Link UDP Telemetry Streamer (127.0.0.1:11111)
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import threading
from typing import Any

import numpy as np

from . import ROOT_DIR
from .bridge_client import find_blender_exe

DEFAULT_UE5_UDP_HOST = "127.0.0.1"
DEFAULT_UE5_UDP_PORT = 11111

# Exact 52 canonical Apple iOS / UE5 MetaHuman Live Link Face blendshape headers (PascalCase)
ARKIT52_UE5_NAMES: tuple[str, ...] = (
    "EyeBlinkLeft",
    "EyeLookDownLeft",
    "EyeLookInLeft",
    "EyeLookOutLeft",
    "EyeLookUpLeft",
    "EyeSquintLeft",
    "EyeWideLeft",
    "EyeBlinkRight",
    "EyeLookDownRight",
    "EyeLookInRight",
    "EyeLookOutRight",
    "EyeLookUpRight",
    "EyeSquintRight",
    "EyeWideRight",
    "JawForward",
    "JawRight",
    "JawLeft",
    "JawOpen",
    "MouthClose",
    "MouthFunnel",
    "MouthPucker",
    "MouthRight",
    "MouthLeft",
    "MouthSmileLeft",
    "MouthSmileRight",
    "MouthFrownLeft",
    "MouthFrownRight",
    "MouthDimpleLeft",
    "MouthDimpleRight",
    "MouthStretchLeft",
    "MouthStretchRight",
    "MouthRollLower",
    "MouthRollUpper",
    "MouthShrugLower",
    "MouthShrugUpper",
    "MouthPressLeft",
    "MouthPressRight",
    "MouthLowerDownLeft",
    "MouthLowerDownRight",
    "MouthUpperUpLeft",
    "MouthUpperUpRight",
    "BrowDownLeft",
    "BrowDownRight",
    "BrowInnerUp",
    "BrowOuterUpLeft",
    "BrowOuterUpRight",
    "CheekPuff",
    "CheekSquintLeft",
    "CheekSquintRight",
    "NoseSneerLeft",
    "NoseSneerRight",
    "TongueOut",
)

UE5_LIVELINK_ROT_NAMES: tuple[str, ...] = (
    "HeadYaw",
    "HeadPitch",
    "HeadRoll",
    "LeftEyeYaw",
    "LeftEyePitch",
    "LeftEyeRoll",
    "RightEyeYaw",
    "RightEyePitch",
    "RightEyeRoll",
)

# 63 columns total: Timecode, BlendshapeCount (61), 52 ARKit blendshapes + 9 Head/Eye rotations
UE5_LIVELINK_CSV_HEADERS: tuple[str, ...] = (
    "Timecode",
    "BlendshapeCount",
    *ARKIT52_UE5_NAMES,
    *UE5_LIVELINK_ROT_NAMES,
)


def _norm_key(name: str) -> str:
    s = str(name or "").strip().lower().lstrip("_")
    if s.endswith(("_l", ".l", "-l")):
        s = s[:-2] + "left"
    elif s.endswith(("_r", ".r", "-r")):
        s = s[:-2] + "right"
    return "".join(ch for ch in s if ch.isalnum())


def _format_timecode(frame_idx: int, fps: float) -> str:
    """Format SMPTE-like iOS Live Link Face timecode HH:MM:SS:FF.mmm."""
    fps_safe = max(1.0, float(fps))
    fps_int = max(1, int(round(fps_safe)))
    sec_total = frame_idx / fps_safe
    hh = int(sec_total // 3600) % 24
    mm = int((sec_total % 3600) // 60)
    ss = int(sec_total % 60)
    frac_sec = sec_total - math.floor(sec_total)
    ff = min(fps_int - 1, int(math.floor(frac_sec * fps_int)))
    mmm = int(round((sec_total - math.floor(sec_total)) * 1000.0)) % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}.{mmm:03d}"


def _extract_head_ypr_rad(face_transform: np.ndarray | None, n_frames: int) -> np.ndarray:
    """Extract (F, 3) [HeadYaw, HeadPitch, HeadRoll] in radians from MediaPipe 4x4 face_transform."""
    out = np.zeros((n_frames, 3), dtype=np.float64)
    if face_transform is None or face_transform.ndim != 3 or face_transform.shape[1:] != (4, 4):
        return out
    m = min(n_frames, face_transform.shape[0])
    R = face_transform[:m, :3, :3].astype(np.float64)
    # Standard right-handed camera-space YXZ extraction (yaw around Y, pitch around X, roll around Z)
    pitch = np.arcsin(np.clip(-R[:, 1, 2], -1.0, 1.0))
    yaw = np.arctan2(R[:, 0, 2], R[:, 2, 2])
    roll = np.arctan2(R[:, 1, 0], R[:, 1, 1])
    ypr = np.stack([yaw, pitch, roll], axis=1)
    np.nan_to_num(ypr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    # Center against neutral first valid frame so resting head pose starts near 0
    norms = np.linalg.norm(R.reshape(m, 9), axis=1)
    valid = np.flatnonzero(norms > 0.5)
    if len(valid) > 0:
        ypr = ypr - ypr[valid[0]]
    np.clip(ypr, -1.35, 1.35, out=ypr)
    out[:m] = ypr
    return out


def _extract_eye_gaze_rad(eye_gaze: np.ndarray | None, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (left_ypr (F,3), right_ypr (F,3)) in radians from face_frames.npz eye_gaze."""
    left = np.zeros((n_frames, 3), dtype=np.float64)
    right = np.zeros((n_frames, 3), dtype=np.float64)
    if eye_gaze is None or eye_gaze.ndim != 2 or eye_gaze.shape[1] < 2:
        return left, right
    m = min(n_frames, eye_gaze.shape[0])
    eg = np.nan_to_num(eye_gaze[:m].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Scale normalized [-1, 1] gaze offsets to realistic human eye swing (~0.45 rad = ~26 deg)
    max_abs = float(np.max(np.abs(eg))) if eg.size else 0.0
    scale = 0.45 if max_abs <= 1.2 else 1.0
    if eg.shape[1] >= 4:
        left[:m, 0] = np.clip(eg[:, 0] * scale, -0.7, 0.7)
        left[:m, 1] = np.clip(eg[:, 1] * scale, -0.5, 0.5)
        right[:m, 0] = np.clip(eg[:, 2] * scale, -0.7, 0.7)
        right[:m, 1] = np.clip(eg[:, 3] * scale, -0.5, 0.5)
    else:
        left[:m, 0] = right[:m, 0] = np.clip(eg[:, 0] * scale, -0.7, 0.7)
        left[:m, 1] = right[:m, 1] = np.clip(eg[:, 1] * scale, -0.5, 0.5)
    return left, right


def export_ue5_livelink_face_csv(
    face_npz: str | Path,
    out_csv: str | Path,
    fps_override: float = 0.0,
    face_boost: float = 1.0,
) -> dict[str, Any]:
    """Export face_frames.npz as an official Unreal Engine 5 MetaHuman Live Link Face CSV."""
    src = Path(face_npz)
    if not src.is_file():
        raise FileNotFoundError(f"Face NPZ not found: {src}")

    with np.load(str(src), allow_pickle=True) as fd:
        if "face_blendshapes" not in fd or "blendshape_names" not in fd:
            raise ValueError(f"Face NPZ missing face_blendshapes/blendshape_names: {src}")
        bs_raw = np.asarray(fd["face_blendshapes"], dtype=np.float64)
        src_names = [str(x) for x in fd["blendshape_names"]]
        fps = float(fps_override) if fps_override and fps_override > 0 else float(fd["fps"]) if "fps" in fd else 30.0
        face_tf = fd["face_transform"] if "face_transform" in fd else None
        eye_gaze = fd["eye_gaze"] if "eye_gaze" in fd else None

    n_frames = int(bs_raw.shape[0])
    if n_frames <= 0:
        raise ValueError("Face NPZ contains zero frames.")

    np.nan_to_num(bs_raw, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    bs_scaled = np.clip(bs_raw * float(face_boost or 1.0), 0.0, 1.0)

    src_map = {_norm_key(n): i for i, n in enumerate(src_names)}
    arkit_mat = np.zeros((n_frames, len(ARKIT52_UE5_NAMES)), dtype=np.float64)
    matched = 0
    for col_i, ue_name in enumerate(ARKIT52_UE5_NAMES):
        idx = src_map.get(_norm_key(ue_name))
        if idx is not None and idx < bs_scaled.shape[1]:
            arkit_mat[:, col_i] = bs_scaled[:, idx]
            matched += 1

    head_ypr = _extract_head_ypr_rad(face_tf, n_frames)
    left_eye_ypr, right_eye_ypr = _extract_eye_gaze_rad(eye_gaze, n_frames)
    rot_mat = np.concatenate([head_ypr, left_eye_ypr, right_eye_ypr], axis=1)  # (F, 9)

    dst = Path(out_csv)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(UE5_LIVELINK_CSV_HEADERS)
        for f in range(n_frames):
            tc = _format_timecode(f, fps)
            row = [tc, 61]
            row.extend(f"{v:.6f}" for v in arkit_mat[f])
            row.extend(f"{v:.6f}" for v in rot_mat[f])
            w.writerow(row)

    return {
        "ok": True,
        "csv_path": str(dst.resolve()),
        "filename": dst.name,
        "frames": n_frames,
        "fps": round(fps, 3),
        "columns": len(UE5_LIVELINK_CSV_HEADERS),
        "blendshape_count": 61,
        "matched_arkit": matched,
        "size_bytes": dst.stat().st_size,
    }


def export_take_fbx(
    bvh_path: str | Path,
    output_fbx: str | Path,
    profile: str = "ue5_mannequin",
    add_tpose: bool = False,
    scale: float = 1.0,
    fps: float = 0.0,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run headless Blender 5.2 to export a Nova Cap BVH take into a production FBX file."""
    bvh = Path(bvh_path)
    if not bvh.is_file():
        raise FileNotFoundError(f"BVH file not found: {bvh}")
    blender_exe = find_blender_exe()
    if not blender_exe:
        raise RuntimeError("Blender 4.2+/5.2 executable not found. Install Blender to export FBX.")
    script = ROOT_DIR / "pipeline" / "blender_fbx_export.py"
    if not script.is_file():
        raise FileNotFoundError(f"FBX export script missing: {script}")

    prof = profile if profile in ("native", "mixamo", "ue5_mannequin") else "native"
    out = Path(output_fbx)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        blender_exe,
        "--background",
        "--factory-startup",
        "--python",
        str(script),
        "--",
        "--bvh",
        str(bvh.resolve()),
        "--output",
        str(out.resolve()),
        "--profile",
        prof,
        "--scale",
        str(float(scale)),
    ]
    if add_tpose:
        cmd.append("--add-tpose")
    if fps and fps > 0:
        cmd.extend(["--fps", str(float(fps))])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"Blender FBX export failed (exit {proc.returncode}): {tail}")

    parsed: dict[str, Any] = {}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("NOVACAP_FBX_RESULT:"):
            parsed = json.loads(line.split("NOVACAP_FBX_RESULT:", 1)[1])
            break
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("Blender exited cleanly but did not produce a non-empty FBX file.")
    parsed.setdefault("ok", True)
    parsed["fbx_path"] = str(out.resolve())
    parsed["filename"] = out.name
    parsed["profile"] = prof
    parsed["size_bytes"] = out.stat().st_size
    return parsed


class UnrealLiveLinkUDPSender:
    """Non-blocking localhost UDP telemetry sender for Unreal Engine 5 Live Link receivers."""

    def __init__(self, host: str = DEFAULT_UE5_UDP_HOST, port: int = DEFAULT_UE5_UDP_PORT):
        self.host = host
        self.port = int(port)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._enabled: bool = False
        self._packets_sent: int = 0
        self._last_frame: int = -1
        self._subject: str = "NovaCap_Actor"

    @property
    def enabled(self) -> bool:
        return self._enabled and self._sock is not None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "host": self.host,
                "port": self.port,
                "subject": self._subject,
                "packets_sent": self._packets_sent,
                "last_frame": self._last_frame,
            }

    def start(self, host: str = DEFAULT_UE5_UDP_HOST, port: int = DEFAULT_UE5_UDP_PORT, subject: str = "") -> dict[str, Any]:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
            self.host = str(host or DEFAULT_UE5_UDP_HOST)
            self.port = int(port or DEFAULT_UE5_UDP_PORT)
            if subject:
                self._subject = str(subject)
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)
            self._enabled = True
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._enabled = False
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
        return self.status()

    def send_frame(
        self,
        frame_idx: int,
        fps: float,
        arkit_names: list[str] | None = None,
        arkit_vals: np.ndarray | list[float] | None = None,
        root_pos: list[float] | None = None,
        subject: str = "",
    ) -> bool:
        with self._lock:
            if not self._enabled or self._sock is None:
                return False
            sock = self._sock
            dest = (self.host, self.port)
            subj = subject or self._subject

        blendshapes: dict[str, float] = {}
        if arkit_names and arkit_vals is not None:
            for name, val in zip(arkit_names, arkit_vals):
                fv = float(val)
                if math.isfinite(fv):
                    blendshapes[str(name)] = round(max(0.0, min(1.0, fv)), 4)

        packet = {
            "protocol": "novacap_livelink_v1",
            "subject": subj,
            "frame": int(frame_idx),
            "fps": round(float(fps or 30.0), 3),
            "timecode": _format_timecode(int(frame_idx), float(fps or 30.0)),
            "blendshapes": blendshapes,
            "root_pos": [round(float(x), 5) for x in root_pos] if root_pos else [0.0, 0.0, 0.0],
        }
        raw = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        try:
            sock.sendto(raw, dest)
            with self._lock:
                self._packets_sent += 1
                self._last_frame = int(frame_idx)
            return True
        except OSError:
            return False
