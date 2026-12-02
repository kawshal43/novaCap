"""Live 60 fps Binary TCP Bone + 66-Bone Face + ARKit 52 Stream Server for Nova Cap.

Streams real-time body, hands, 66 facial bones, and 52 ARKit blendshape weights
over localhost TCP (127.0.0.1:19880) directly into Blender 5.2 while playing or
scrubbing Nova Cap Studio, plus chunked 1-click full-take Action Bake!

Wire format (little-endian, framed):
  Header: <I (payload_len + 1) + 1-byte ASCII tag + payload
  Server -> Client tags:
    b'S' : JSON schema {actor, clip_name, fps, total_frames, is_face_only,
                        bones: [[name, parent, bind_3x4_flat12, length], ...],
                        arkit_names: [...]}
    b'P' : Live Pose Snapshot:
           <IfH (frame_idx, fps, n_bones) + n_bones*12*<f4 + <H (n_arkit) + n_arkit*<f4
    b'H' : Bake Header JSON {actor, fps, total_frames, n_bones, n_arkit}
    b'D' : Bake Data Chunk (up to 16 frames: <I frame_idx + pose_bytes + arkit_bytes)
    b'Z' : Bake Complete (b'\\x01')
  Client -> Server tags:
    b'R' : Request full take bake (payload b'BAKE')
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from select import select
import socket
import struct
import threading
import time
from typing import Any

import numpy as np

DEFAULT_LIVE_STREAM_HOST = "127.0.0.1"
DEFAULT_LIVE_STREAM_PORT = 19880
MAX_PACKET_BYTES = 4 * 1024 * 1024

# BVH Y-up (-Z forward) -> Blender Z-up (-Y forward) orthonormal basis change
Y_TO_Z = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)


def encode_packet(tag: bytes, payload: bytes) -> bytes:
    size = len(payload) + 1
    if size > MAX_PACKET_BYTES:
        raise ValueError(f"Live stream packet too large ({size} bytes)")
    return struct.pack("<I", size) + tag[:1] + payload


def _euler_to_mat_batch(angles_rad: np.ndarray, order: tuple[int, int, int]) -> np.ndarray:
    """Vectorized (F, 3) Euler -> (F, 3, 3) rotation matrices matching BVH channel order."""
    n = angles_rad.shape[0]
    mats = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    for col, ax in enumerate(order):
        a = angles_rad[:, col]
        c = np.cos(a)
        s = np.sin(a)
        R = np.zeros((n, 3, 3), dtype=np.float64)
        if ax == 0:  # X
            R[:, 0, 0] = 1.0
            R[:, 1, 1] = c; R[:, 1, 2] = -s
            R[:, 2, 1] = s; R[:, 2, 2] = c
        elif ax == 1:  # Y
            R[:, 1, 1] = 1.0
            R[:, 0, 0] = c; R[:, 0, 2] = s
            R[:, 2, 0] = -s; R[:, 2, 2] = c
        else:  # Z
            R[:, 2, 2] = 1.0
            R[:, 0, 0] = c; R[:, 0, 1] = -s
            R[:, 1, 0] = s; R[:, 1, 1] = c
        mats = mats @ R
    return mats


def _reference_frame_from_dir(direction: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 bone rest frame whose +Y column points along `direction`."""
    n = float(np.linalg.norm(direction))
    if n < 1e-6:
        return np.eye(3, dtype=np.float64)
    y = direction / n
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(y, ref))) > 0.95:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x = np.cross(y, ref)
    x /= max(float(np.linalg.norm(x)), 1e-9)
    z = np.cross(x, y)
    z /= max(float(np.linalg.norm(z)), 1e-9)
    return np.stack([x, y, z], axis=1)


class PreparedStreamTake:
    """Compact Z-up pose + ARKit 52 frame buffer ready for 60 fps zero-overhead streaming."""

    def __init__(
        self,
        clip_name: str,
        actor_name: str,
        fps: float,
        is_face_only: bool,
        bones_schema: list[list[Any]],
        poses_zup: np.ndarray,      # (F, J, 3, 4) float32 in Blender Z-up meters
        arkit_names: list[str],
        arkit_vals: np.ndarray,     # (F, K) float32 in [0, 1]
    ):
        self.clip_name = clip_name
        self.actor_name = actor_name
        self.fps = float(fps)
        self.is_face_only = bool(is_face_only)
        self.bones_schema = bones_schema
        self.poses_zup = np.ascontiguousarray(poses_zup, dtype=np.float32)
        self.total_frames = int(self.poses_zup.shape[0])
        self.n_bones = int(self.poses_zup.shape[1]) if self.poses_zup.ndim >= 2 else 0
        self.arkit_names = list(arkit_names)
        self.arkit_vals = np.ascontiguousarray(arkit_vals, dtype=np.float32)
        self.n_arkit = int(self.arkit_vals.shape[1]) if self.arkit_vals.ndim == 2 else 0

    def schema_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor_name,
            "clip_name": self.clip_name,
            "fps": round(self.fps, 4),
            "total_frames": self.total_frames,
            "is_face_only": self.is_face_only,
            "bones": self.bones_schema,
            "arkit_names": self.arkit_names,
        }

    def schema_packet(self) -> bytes:
        raw = json.dumps(self.schema_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return encode_packet(b"S", raw)

    def frame_pose_bytes(self, frame_idx: int) -> bytes:
        f = max(0, min(self.total_frames - 1, int(frame_idx)))
        return self.poses_zup[f].astype("<f4", copy=False).tobytes()

    def frame_arkit_bytes(self, frame_idx: int) -> bytes:
        if self.n_arkit == 0 or len(self.arkit_vals) == 0:
            return b""
        f = max(0, min(len(self.arkit_vals) - 1, int(frame_idx)))
        return self.arkit_vals[f].astype("<f4", copy=False).tobytes()

    def live_pose_packet(self, frame_idx: int) -> bytes:
        f = max(0, min(self.total_frames - 1, int(frame_idx)))
        p_bytes = self.frame_pose_bytes(f)
        a_bytes = self.frame_arkit_bytes(f)
        payload = (
            struct.pack("<IfH", f, self.fps, self.n_bones)
            + p_bytes
            + struct.pack("<H", self.n_arkit)
            + a_bytes
        )
        return encode_packet(b"P", payload)

    def iter_bake_packets(self, chunk_size: int = 16):
        hdr = json.dumps({
            "actor": self.actor_name,
            "clip_name": self.clip_name,
            "fps": round(self.fps, 4),
            "total_frames": self.total_frames,
            "n_bones": self.n_bones,
            "n_arkit": self.n_arkit,
        }, separators=(",", ":")).encode("utf-8")
        yield encode_packet(b"H", hdr)
        buf: list[bytes] = []
        for f in range(self.total_frames):
            buf.append(struct.pack("<I", f) + self.frame_pose_bytes(f) + self.frame_arkit_bytes(f))
            if len(buf) >= chunk_size:
                yield encode_packet(b"D", b"".join(buf))
                buf.clear()
        if buf:
            yield encode_packet(b"D", b"".join(buf))
        yield encode_packet(b"Z", b"\x01")


def prepare_stream_take(
    clip_name: str,
    bvh_path: str | Path | None = None,
    face_npz: str | Path | None = None,
    actor_name: str = "",
) -> PreparedStreamTake:
    """Parse BVH + optional face_frames.npz into a compact Z-up live stream buffer."""
    arkit_names: list[str] = []
    arkit_vals = np.zeros((0, 0), dtype=np.float32)
    face_fps = 24.0

    if face_npz and os.path.isfile(str(face_npz)):
        with np.load(str(face_npz), allow_pickle=False) as fd:
            if "face_blendshapes" in fd and "blendshape_names" in fd:
                bs = np.asarray(fd["face_blendshapes"], dtype=np.float32)
                np.nan_to_num(bs, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
                np.clip(bs, 0.0, 1.0, out=bs)
                arkit_vals = bs
                arkit_names = [str(x) for x in fd["blendshape_names"]]
                if "fps" in fd:
                    face_fps = float(fd["fps"])

    if not bvh_path or not os.path.isfile(str(bvh_path)):
        # Pure ARKit face-key take without BVH
        n_f = max(1, len(arkit_vals))
        return PreparedStreamTake(
            clip_name=clip_name,
            actor_name=actor_name or f"{clip_name}_Live",
            fps=face_fps,
            is_face_only=True,
            bones_schema=[],
            poses_zup=np.zeros((n_f, 0, 3, 4), dtype=np.float32),
            arkit_names=arkit_names,
            arkit_vals=arkit_vals,
        )

    # Fast exact BVH hierarchy + motion parser
    lines = Path(bvh_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    joints: list[dict[str, Any]] = []
    stack: list[int] = []
    motion_idx = -1
    chan_cursor = 0

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "MOTION":
            motion_idx = i
            break
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            jname = s.split(None, 1)[1].strip()
            parent = stack[-1] if stack else -1
            joints.append({
                "name": jname,
                "parent": parent,
                "offset": np.zeros(3, dtype=np.float64),
                "channels": [],
                "chan_start": chan_cursor,
                "end_offset": None,
                "children": [],
            })
            jidx = len(joints) - 1
            if parent >= 0:
                joints[parent]["children"].append(jidx)
            stack.append(jidx)
        elif s.startswith("End Site"):
            # Read end site offset for bone tail length
            i += 1
            while i < len(lines) and "}" not in lines[i]:
                es = lines[i].strip()
                if es.startswith("OFFSET ") and stack:
                    parts = es.split()[1:4]
                    joints[stack[-1]]["end_offset"] = np.array([float(x) for x in parts], dtype=np.float64)
                i += 1
        elif s.startswith("OFFSET ") and stack:
            parts = s.split()[1:4]
            joints[stack[-1]]["offset"] = np.array([float(x) for x in parts], dtype=np.float64)
        elif s.startswith("CHANNELS ") and stack:
            parts = s.split()
            n_ch = int(parts[1])
            chs = parts[2 : 2 + n_ch]
            joints[stack[-1]]["channels"] = chs
            joints[stack[-1]]["chan_start"] = chan_cursor
            chan_cursor += n_ch
        elif s == "}":
            if stack:
                stack.pop()
        i += 1

    if motion_idx < 0 or not joints:
        raise ValueError(f"Invalid BVH file: {bvh_path}")

    n_frames = 0
    frame_time = 1.0 / 24.0
    data_start = motion_idx + 1
    for k in range(motion_idx + 1, min(len(lines), motion_idx + 10)):
        st = lines[k].strip()
        if st.startswith("Frames:"):
            n_frames = int(st.split(":", 1)[1].strip())
        elif st.startswith("Frame Time:"):
            frame_time = float(st.split(":", 1)[1].strip())
            data_start = k + 1
            break
    fps = (1.0 / frame_time) if frame_time > 1e-6 else 24.0

    # Parse motion rows with numpy
    rows = []
    for ln in lines[data_start:]:
        st = ln.strip()
        if st:
            rows.append(np.fromstring(st, sep=" ", dtype=np.float64))
            if n_frames > 0 and len(rows) >= n_frames:
                break
    if not rows:
        raise ValueError(f"BVH has no motion frames: {bvh_path}")
    motion = np.vstack(rows)
    n_frames = motion.shape[0]
    n_joints = len(joints)

    # Detect BVH units: if rest skeleton span > 10.0, it's in cm -> convert to meters
    rest_pos = np.zeros((n_joints, 3), dtype=np.float64)
    for j_i, j in enumerate(joints):
        p = j["parent"]
        rest_pos[j_i] = (rest_pos[p] if p >= 0 else 0.0) + j["offset"]
    span = float(np.ptp(rest_pos[:, 1])) if n_joints > 1 else 0.0
    unit_scale = 0.01 if span > 10.0 else 1.0
    rest_pos *= unit_scale

    # Build rest bone directions, lengths, and rest-frame display matrices (in Y-up first)
    rest_bind_yup = np.zeros((n_joints, 3, 4), dtype=np.float64)
    bone_lengths = np.zeros(n_joints, dtype=np.float64)
    display_rots = np.zeros((n_joints, 3, 3), dtype=np.float64)

    for j_i, j in enumerate(joints):
        ch = j["children"]
        if ch:
            tail = np.mean([rest_pos[c] for c in ch], axis=0)
            direction = tail - rest_pos[j_i]
        elif j["end_offset"] is not None:
            direction = j["end_offset"] * unit_scale
        else:
            direction = np.array([0.0, 0.02, 0.0], dtype=np.float64)
        length = float(np.linalg.norm(direction))
        if length < 0.005:
            direction = np.array([0.0, 0.02, 0.0], dtype=np.float64)
            length = 0.02
        R_disp = _reference_frame_from_dir(direction)
        display_rots[j_i] = R_disp
        bone_lengths[j_i] = length
        rest_bind_yup[j_i, :, :3] = R_disp
        rest_bind_yup[j_i, :, 3] = rest_pos[j_i]

    # Forward Kinematics across all F frames in Y-up meters
    world_pos = np.zeros((n_frames, n_joints, 3), dtype=np.float64)
    world_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, n_joints, 3, 3)).copy()
    axis_map = {"Xrotation": 0, "Yrotation": 1, "Zrotation": 2}
    pos_map = {"Xposition": 0, "Yposition": 1, "Zposition": 2}

    for j_i, j in enumerate(joints):
        chs = j["channels"]
        c0 = j["chan_start"]
        p = j["parent"]
        off = j["offset"] * unit_scale

        # Local translation
        loc_t = np.broadcast_to(off, (n_frames, 3)).copy()
        p_cols = [(idx, pos_map[c]) for idx, c in enumerate(chs) if c in pos_map]
        if p_cols:
            for idx, ax in p_cols:
                loc_t[:, ax] = motion[:, c0 + idx] * unit_scale

        # Local rotation
        r_cols = [(idx, axis_map[c]) for idx, c in enumerate(chs) if c in axis_map]
        if len(r_cols) == 3:
            ang_deg = np.stack([motion[:, c0 + idx] for idx, _ in r_cols], axis=1)
            order = tuple(ax for _, ax in r_cols)
            loc_r = _euler_to_mat_batch(np.radians(ang_deg), order)
        else:
            loc_r = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 3, 3)).copy()

        if p < 0:
            world_pos[:, j_i] = loc_t
            world_rot[:, j_i] = loc_r
        else:
            world_pos[:, j_i] = world_pos[:, p] + np.einsum("fij,fj->fi", world_rot[:, p], loc_t)
            world_rot[:, j_i] = world_rot[:, p] @ loc_r

    # Convert both rest bind and posed frames to Blender Z-up (Y_TO_Z @ [R @ R_disp | pos])
    y2z = Y_TO_Z.astype(np.float64)
    bones_schema: list[list[Any]] = []
    for j_i, j in enumerate(joints):
        bind_z = y2z @ rest_bind_yup[j_i]
        bones_schema.append([
            j["name"],
            int(j["parent"]),
            [round(float(x), 6) for x in bind_z.ravel()],
            round(float(bone_lengths[j_i]), 5),
        ])

    poses_yup = np.empty((n_frames, n_joints, 3, 4), dtype=np.float64)
    poses_yup[:, :, :, :3] = np.einsum("fjab,jbc->fjac", world_rot, display_rots)
    poses_yup[:, :, :, 3] = world_pos
    poses_zup = np.einsum("ab,fjbc->fjac", y2z, poses_yup).astype(np.float32)

    jnames_set = {j["name"] for j in joints}
    is_face_only = ("Head" in jnames_set) and ("Hips" not in jnames_set)

    # Match ARKit length if needed
    if arkit_vals.shape[0] > 0 and arkit_vals.shape[0] != n_frames:
        idx = np.clip(np.round(np.linspace(0, arkit_vals.shape[0] - 1, n_frames)).astype(int), 0, arkit_vals.shape[0] - 1)
        arkit_vals = arkit_vals[idx]

    return PreparedStreamTake(
        clip_name=clip_name,
        actor_name=actor_name or f"{clip_name}_Live",
        fps=fps,
        is_face_only=is_face_only,
        bones_schema=bones_schema,
        poses_zup=poses_zup,
        arkit_names=arkit_names,
        arkit_vals=arkit_vals,
    )


class LiveBoneStreamServer:
    """Multi-client 60 fps localhost TCP binary bone + face stream server."""

    def __init__(self, host: str = DEFAULT_LIVE_STREAM_HOST, port: int = DEFAULT_LIVE_STREAM_PORT):
        self.host = host
        self.port = int(port)
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._clients: list[socket.socket] = []
        self._client_schemas: dict[int, str] = {}  # id(sock) -> clip_name
        self._active_take: PreparedStreamTake | None = None
        self._last_frame: int = 0
        self._frames_sent: int = 0
        self._pending_bake = threading.Event()
        self._new_frame = threading.Event()

    @property
    def is_running(self) -> bool:
        return self._listener is not None and not self._stop.is_set()

    def status(self) -> dict[str, Any]:
        with self._lock:
            n_clients = len(self._clients)
            t = self._active_take
            return {
                "running": self.is_running,
                "host": self.host,
                "port": self.port,
                "clients": n_clients,
                "clip_name": t.clip_name if t else "",
                "actor": t.actor_name if t else "",
                "n_bones": t.n_bones if t else 0,
                "n_arkit": t.n_arkit if t else 0,
                "total_frames": t.total_frames if t else 0,
                "last_frame": self._last_frame,
                "frames_sent": self._frames_sent,
            }

    def start(self, port: int | None = None) -> dict[str, Any]:
        if port is not None and int(port) != self.port and self.is_running:
            self.stop()
        if port is not None:
            self.port = int(port)
        if self.is_running:
            return self.status()

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        self.port = sock.getsockname()[1]
        sock.listen(4)
        sock.settimeout(0.05)

        self._stop.clear()
        self._listener = sock
        self._thread = threading.Thread(target=self._serve_loop, name="NovaCapLiveStreamTCP", daemon=True)
        self._thread.start()
        return self.status()

    def stop(self) -> None:
        self._stop.set()
        self._new_frame.set()
        if self._listener is not None:
            try:
                self._listener.close()
            except Exception:
                pass
            self._listener = None
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except Exception:
                    pass
            self._clients.clear()
            self._client_schemas.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def set_take(self, take: PreparedStreamTake, initial_frame: int = 0) -> None:
        with self._lock:
            self._active_take = take
            self._last_frame = max(0, min(take.total_frames - 1, int(initial_frame)))
            self._client_schemas.clear()  # force schema push to all connected clients
        self._new_frame.set()

    def publish_frame(self, frame_idx: int) -> None:
        with self._lock:
            if self._active_take is None:
                return
            self._last_frame = max(0, min(self._active_take.total_frames - 1, int(frame_idx)))
        self._new_frame.set()

    def trigger_bake(self) -> bool:
        with self._lock:
            if self._active_take is None or not self._clients:
                return False
        self._pending_bake.set()
        self._new_frame.set()
        return True

    def _send_all(self, sock: socket.socket, data: bytes) -> bool:
        try:
            sock.sendall(data)
            return True
        except OSError:
            return False

    def _poll_client_commands(self, sock: socket.socket) -> bool:
        """Check for incoming client tag (e.g. b'R' bake request); return False if disconnected."""
        try:
            r, _, _ = select([sock], [], [], 0.0)
            if not r:
                return True
            hdr = sock.recv(4)
            if not hdr:
                return False
            if len(hdr) < 4:
                return True
            sz = struct.unpack("<I", hdr)[0]
            if sz <= 0 or sz > 65536:
                return False
            body = b""
            while len(body) < sz:
                chunk = sock.recv(sz - len(body))
                if not chunk:
                    return False
                body += chunk
            if body[:1] == b"R":
                self._pending_bake.set()
            return True
        except OSError:
            return False

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            # 1. Accept new Blender clients cleanly
            if self._listener is not None:
                try:
                    conn, _addr = self._listener.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.settimeout(2.0)
                    with self._lock:
                        self._clients.append(conn)
                    self._new_frame.set()
                except socket.timeout:
                    pass
                except OSError:
                    if self._stop.is_set():
                        break

            # 2. Poll incoming commands (e.g. client-initiated Bake)
            with self._lock:
                snapshot_clients = list(self._clients)
                take = self._active_take
                frame_idx = self._last_frame

            dead: list[socket.socket] = []
            for c in snapshot_clients:
                if not self._poll_client_commands(c):
                    dead.append(c)

            # 3. Push schema + live pose or full chunked bake
            do_bake = self._pending_bake.is_set()
            do_frame = self._new_frame.is_set()
            if do_bake:
                self._pending_bake.clear()
            if do_frame:
                self._new_frame.clear()

            if take is not None and snapshot_clients and (do_frame or do_bake):
                schema_pkt = take.schema_packet()
                pose_pkt = take.live_pose_packet(frame_idx)
                for c in snapshot_clients:
                    if c in dead:
                        continue
                    cid = id(c)
                    if self._client_schemas.get(cid) != take.clip_name:
                        if not self._send_all(c, schema_pkt):
                            dead.append(c)
                            continue
                        self._client_schemas[cid] = take.clip_name
                    if do_bake:
                        ok_b = True
                        for pkt in take.iter_bake_packets(chunk_size=16):
                            if not self._send_all(c, pkt):
                                ok_b = False
                                break
                        if not ok_b:
                            dead.append(c)
                            continue
                    elif do_frame:
                        if not self._send_all(c, pose_pkt):
                            dead.append(c)
                            continue
                        with self._lock:
                            self._frames_sent += 1

            if dead:
                with self._lock:
                    for c in dead:
                        if c in self._clients:
                            self._clients.remove(c)
                        self._client_schemas.pop(id(c), None)
                        try:
                            c.close()
                        except Exception:
                            pass

            if not self._new_frame.is_set() and not self._pending_bake.is_set():
                time.sleep(0.008)
