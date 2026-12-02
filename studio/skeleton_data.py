"""Fast 3D/2D skeleton extraction from BVH files and BlendCap NPZ captures for the 3D Stage."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import CHECKPOINTS_DIR

# MHR-70 2D skeleton edges matching overlay_track.py (for crisp live 2D HUD)
MHR70_EDGES = [
    # Legs
    (13, 11, "L"), (11, 9, "L"), (14, 12, "R"), (12, 10, "R"),
    # Torso
    (9, 10, "C"), (5, 9, "C"), (6, 10, "C"), (5, 6, "C"),
    # Arms
    (5, 7, "L"), (7, 62, "L"), (6, 8, "R"), (8, 41, "R"),
    # Head / Face
    (0, 1, "C"), (0, 2, "C"), (1, 3, "C"), (2, 4, "C"), (69, 0, "C"),
    # Feet
    (13, 15, "L"), (13, 16, "L"), (13, 17, "L"),
    (14, 18, "R"), (14, 19, "R"), (14, 20, "R"),
    # Right hand fingers
    (41, 24, "RH"), (24, 23, "RH"), (23, 22, "RH"), (22, 21, "RH"),
    (41, 28, "RH"), (28, 27, "RH"), (27, 26, "RH"), (26, 25, "RH"),
    (41, 32, "RH"), (32, 31, "RH"), (31, 30, "RH"), (30, 29, "RH"),
    (41, 36, "RH"), (36, 35, "RH"), (35, 34, "RH"), (34, 33, "RH"),
    (41, 40, "RH"), (40, 39, "RH"), (39, 38, "RH"), (38, 37, "RH"),
    # Left hand fingers
    (62, 45, "LH"), (45, 44, "LH"), (44, 43, "LH"), (43, 42, "LH"),
    (62, 49, "LH"), (49, 48, "LH"), (48, 47, "LH"), (47, 46, "LH"),
    (62, 53, "LH"), (53, 52, "LH"), (52, 51, "LH"), (51, 50, "LH"),
    (62, 57, "LH"), (57, 56, "LH"), (56, 55, "LH"), (55, 54, "LH"),
    (62, 61, "LH"), (61, 60, "LH"), (60, 59, "LH"), (59, 58, "LH"),
]


def _classify_joint(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("thumb", "index", "middle", "ring", "pinky", "finger")):
        if low.startswith("left") or "_l" in low or ".l" in low:
            return "LH"
        if low.startswith("right") or "_r" in low or ".r" in low:
            return "RH"
        return "H"
    if any(k in low for k in ("brow", "eye", "lid", "cheek", "lip", "mouth", "jaw", "nose", "tongue", "chin", "face_")):
        return "F"
    if low.startswith("left") or "_l" in low or ".l" in low:
        return "L"
    if low.startswith("right") or "_r" in low or ".r" in low:
        return "R"
    return "C"


def _euler_to_mat_batch(angles_deg: np.ndarray, order: list[str]) -> np.ndarray:
    """Vectorized Euler (degrees) -> (N, 3, 3) rotation matrices matching BVH order."""
    n = angles_deg.shape[0]
    rad = np.deg2rad(angles_deg)
    res = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
    for axis_idx, ch in enumerate(order):
        c = np.cos(rad[:, axis_idx]).astype(np.float32)
        s = np.sin(rad[:, axis_idx]).astype(np.float32)
        m = np.zeros((n, 3, 3), dtype=np.float32)
        if ch == "Xrotation":
            m[:, 0, 0] = 1.0
            m[:, 1, 1] = c
            m[:, 1, 2] = -s
            m[:, 2, 1] = s
            m[:, 2, 2] = c
        elif ch == "Yrotation":
            m[:, 1, 1] = 1.0
            m[:, 0, 0] = c
            m[:, 0, 2] = s
            m[:, 2, 0] = -s
            m[:, 2, 2] = c
        elif ch == "Zrotation":
            m[:, 2, 2] = 1.0
            m[:, 0, 0] = c
            m[:, 0, 1] = -s
            m[:, 1, 0] = s
            m[:, 1, 1] = c
        else:
            m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = 1.0
        res = res @ m
    return res


def _mat_to_quat_batch(R: np.ndarray) -> np.ndarray:
    """Vectorized (..., 3, 3) rotation matrices -> unit quaternions (..., 4) as [qx, qy, qz, qw]."""
    orig_shape = R.shape[:-2]
    m = R.reshape(-1, 3, 3).astype(np.float64)
    n = m.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)

    r00, r01, r02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    r10, r11, r12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    r20, r21, r22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    tr = r00 + r11 + r22

    c0 = tr > 0.0
    c1 = (~c0) & (r00 >= r11) & (r00 >= r22)
    c2 = (~c0) & (~c1) & (r11 >= r22)
    c3 = (~c0) & (~c1) & (~c2)

    if np.any(c0):
        s = 2.0 * np.sqrt(np.maximum(1e-12, tr[c0] + 1.0))
        q[c0, 3] = 0.25 * s
        q[c0, 0] = (r21[c0] - r12[c0]) / s
        q[c0, 1] = (r02[c0] - r20[c0]) / s
        q[c0, 2] = (r10[c0] - r01[c0]) / s
    if np.any(c1):
        s = 2.0 * np.sqrt(np.maximum(1e-12, 1.0 + r00[c1] - r11[c1] - r22[c1]))
        q[c1, 3] = (r21[c1] - r12[c1]) / s
        q[c1, 0] = 0.25 * s
        q[c1, 1] = (r01[c1] + r10[c1]) / s
        q[c1, 2] = (r02[c1] + r20[c1]) / s
    if np.any(c2):
        s = 2.0 * np.sqrt(np.maximum(1e-12, 1.0 + r11[c2] - r00[c2] - r22[c2]))
        q[c2, 3] = (r02[c2] - r20[c2]) / s
        q[c2, 0] = (r01[c2] + r10[c2]) / s
        q[c2, 1] = 0.25 * s
        q[c2, 2] = (r12[c2] + r21[c2]) / s
    if np.any(c3):
        s = 2.0 * np.sqrt(np.maximum(1e-12, 1.0 + r22[c3] - r00[c3] - r11[c3]))
        q[c3, 3] = (r10[c3] - r01[c3]) / s
        q[c3, 0] = (r02[c3] + r20[c3]) / s
        q[c3, 1] = (r12[c3] + r21[c3]) / s
        q[c3, 2] = 0.25 * s

    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    # Canonical hemisphere (qw >= 0) keeps interpolation & JSON clean
    flip = q[:, 3] < 0.0
    q[flip] = -q[flip]
    return q.astype(np.float32).reshape(*orig_shape, 4)


def parse_bvh_3d(bvh_path: str, max_frames: int = 2400) -> dict[str, Any]:
    """Parse any BVH file and compute world 3D joint positions via vectorized FK."""
    with open(bvh_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    joints: list[dict[str, Any]] = []
    stack: list[int] = []
    ch_offset = 0
    in_end_site = False
    motion_idx = -1

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        if s == "MOTION":
            motion_idx = idx
            break
        parts = s.split()
        head = parts[0]
        if head in ("ROOT", "JOINT"):
            name = parts[1] if len(parts) > 1 else f"Joint_{len(joints)}"
            parent = stack[-1] if stack else -1
            joints.append({
                "name": name,
                "parent": parent,
                "offset": [0.0, 0.0, 0.0],
                "channels": [],
                "ch_start": ch_offset,
                "is_end": False,
                "group": _classify_joint(name),
            })
            stack.append(len(joints) - 1)
            in_end_site = False
        elif head == "End" and len(parts) > 1 and parts[1] == "Site":
            parent = stack[-1] if stack else -1
            pname = joints[parent]["name"] if parent >= 0 else "End"
            joints.append({
                "name": f"{pname}_End",
                "parent": parent,
                "offset": [0.0, 0.0, 0.0],
                "channels": [],
                "ch_start": ch_offset,
                "is_end": True,
                "group": _classify_joint(pname),
            })
            stack.append(len(joints) - 1)
            in_end_site = True
        elif head == "OFFSET" and stack:
            joints[stack[-1]]["offset"] = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif head == "CHANNELS" and stack and not in_end_site:
            cnt = int(parts[1])
            chs = parts[2:2 + cnt]
            joints[stack[-1]]["channels"] = chs
            joints[stack[-1]]["ch_start"] = ch_offset
            ch_offset += cnt
        elif head == "}":
            if stack:
                stack.pop()
            in_end_site = False

    if motion_idx < 0 or not joints:
        raise ValueError("Invalid BVH: missing MOTION section or joints.")

    n_frames = 0
    frame_time = 1.0 / 30.0
    data_start = motion_idx + 1
    for i in range(motion_idx + 1, min(len(lines), motion_idx + 10)):
        s = lines[i].strip()
        if s.startswith("Frames:"):
            n_frames = int(s.split(":", 1)[1].strip())
        elif s.startswith("Frame Time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            data_start = i + 1
            break

    fps = round(1.0 / frame_time, 3) if frame_time > 0 else 30.0
    raw_rows: list[list[float]] = []
    for raw in lines[data_start:]:
        s = raw.strip()
        if not s:
            continue
        vals = [float(x) for x in s.split()]
        if len(vals) >= ch_offset:
            raw_rows.append(vals[:ch_offset])

    if not raw_rows:
        raise ValueError("BVH contains no motion frames.")

    data = np.asarray(raw_rows, dtype=np.float32)
    total_frames = data.shape[0]
    stride = 1
    if total_frames > max_frames:
        stride = max(1, int(math.ceil(total_frames / max_frames)))
        data = data[::stride]
    f_count = data.shape[0]
    j_count = len(joints)

    world_pos = np.zeros((f_count, j_count, 3), dtype=np.float32)
    world_rot = np.broadcast_to(np.eye(3, dtype=np.float32), (f_count, j_count, 3, 3)).copy()

    for j_idx, j in enumerate(joints):
        p = j["parent"]
        off = np.asarray(j["offset"], dtype=np.float32)
        chs = j["channels"]
        cs = j["ch_start"]

        local_pos = np.broadcast_to(off, (f_count, 3)).copy()
        rot_chs: list[str] = []
        rot_cols: list[int] = []
        for k, ch in enumerate(chs):
            col = cs + k
            if ch == "Xposition":
                local_pos[:, 0] = data[:, col]
            elif ch == "Yposition":
                local_pos[:, 1] = data[:, col]
            elif ch == "Zposition":
                local_pos[:, 2] = data[:, col]
            elif ch in ("Xrotation", "Yrotation", "Zrotation"):
                rot_chs.append(ch)
                rot_cols.append(col)

        if rot_chs:
            local_rot = _euler_to_mat_batch(data[:, rot_cols], rot_chs)
        else:
            local_rot = np.broadcast_to(np.eye(3, dtype=np.float32), (f_count, 3, 3))

        if p < 0:
            world_pos[:, j_idx] = local_pos
            world_rot[:, j_idx] = local_rot
        else:
            p_rot = world_rot[:, p]
            world_pos[:, j_idx] = world_pos[:, p] + np.einsum("nij,nj->ni", p_rot, local_pos)
            world_rot[:, j_idx] = p_rot @ local_rot

    # Compute BVH rest-pose bone positions & primary bone directions (for exact A-pose/T-pose 3D character retargeting!)
    rest_pos = np.zeros((j_count, 3), dtype=np.float32)
    children_map: dict[int, list[int]] = {i: [] for i in range(j_count)}
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        off = np.asarray(j["offset"], dtype=np.float32)
        if p < 0:
            rest_pos[j_idx] = off
        else:
            rest_pos[j_idx] = rest_pos[p] + off
            children_map[p].append(j_idx)

    def _primary_child_dir(old_i: int) -> list[float] | None:
        ch_list = children_map.get(old_i, [])
        if not ch_list:
            return None
        jname = joints[old_i]["name"].lower()
        # Pick anatomical primary child for multi-child hubs (Hand -> Middle1, Hips -> Spine, Spine3 -> Neck)
        pick = None
        if jname.endswith("hand"):
            for c in ch_list:
                if "middle1" in joints[c]["name"].lower():
                    pick = c
                    break
        elif jname == "hips":
            for c in ch_list:
                if joints[c]["name"].lower() == "spine":
                    pick = c
                    break
        elif jname == "spine3":
            for c in ch_list:
                if joints[c]["name"].lower() == "neck":
                    pick = c
                    break
        if pick is None:
            # Prefer non-end child with largest offset length
            non_end = [c for c in ch_list if not joints[c]["is_end"]]
            cands = non_end if non_end else ch_list
            pick = max(cands, key=lambda c: float(np.linalg.norm(joints[c]["offset"])))
        vec = np.asarray(joints[pick]["offset"], dtype=np.float32)
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-5:
            return None
        u = vec / nrm
        return [round(float(u[0]), 4), round(float(u[1]), 4), round(float(u[2]), 4)]

    # Compute exact 3-DOF rest-pose hand frames (forward = Hand->Middle1, across = Pinky1->Index1)
    # so the 3D Stage aligns both finger direction AND palm curl plane cleanly (zero sideways crossing!)
    name_to_old_idx = {j["name"]: i for i, j in enumerate(joints)}
    hand_frames: dict[str, dict[str, list[float]]] = {}
    for side in ("Left", "Right"):
        h_nm = f"{side}Hand"
        ih = name_to_old_idx.get(h_nm)
        im = name_to_old_idx.get(f"{side}HandMiddle1")
        ii = name_to_old_idx.get(f"{side}HandIndex1")
        ip = name_to_old_idx.get(f"{side}HandPinky1")
        if ih is not None and im is not None and ii is not None and ip is not None:
            fwd = rest_pos[im] - rest_pos[ih]
            acr = rest_pos[ii] - rest_pos[ip]
            fn = float(np.linalg.norm(fwd))
            if fn > 1e-5:
                fwd = fwd / fn
                acr = acr - fwd * float(np.dot(acr, fwd))
                an = float(np.linalg.norm(acr))
                if an > 1e-5:
                    acr = acr / an
                    hand_frames[h_nm] = {
                        "fwd": [round(float(fwd[0]), 4), round(float(fwd[1]), 4), round(float(fwd[2]), 4)],
                        "across": [round(float(acr[0]), 4), round(float(acr[1]), 4), round(float(acr[2]), 4)],
                    }

    # Detect standalone Face-Only BVH (Head + face bones, no Hips/body)
    is_face_only = not any(j["name"].lower() == "hips" for j in joints)

    # Filter out dense facial micro-bones on full-body rigs to keep body viewport crisp;
    # keep all facial bones on standalone Face-Only BVHs so 3D Face Bones view works cleanly!
    keep_indices = list(range(len(joints))) if is_face_only else [i for i, j in enumerate(joints) if j["group"] != "F"]
    remap = {old: new for new, old in enumerate(keep_indices)}

    out_joints = []
    edges = []
    rest_dirs = []
    for old_i in keep_indices:
        j = joints[old_i]
        new_i = remap[old_i]
        new_p = remap.get(j["parent"], -1)
        out_joints.append({
            "name": j["name"],
            "parent": new_p,
            "group": j["group"],
            "end": j["is_end"],
        })
        rest_dirs.append(_primary_child_dir(old_i))
        if new_p >= 0:
            # Skip drawing the synthetic Root -> Hips vertical stalk if both exist
            p_name = joints[j["parent"]]["name"].lower()
            if not (p_name == "root" and j["name"].lower() == "hips"):
                edges.append([new_p, new_i, j["group"]])

    pos_kept = world_pos[:, keep_indices, :]
    # Cast to float64 before rounding so JSON emits compact 3-decimal numbers (3x smaller payload!)
    pos_list = np.round(pos_kept.astype(np.float64), 3).tolist()

    # World quaternions [qx, qy, qz, qw] for all non-end kept bones (drives live skinned 3D character!)
    rot_joint_indices = [new_i for new_i, old_i in enumerate(keep_indices) if not joints[old_i]["is_end"]]
    rot_old_indices = [keep_indices[ni] for ni in rot_joint_indices]
    rot_quats = _mat_to_quat_batch(world_rot[:, rot_old_indices, :, :])  # (F, J_rot, 4)
    rot_list = np.round(rot_quats.astype(np.float64), 3).tolist()

    # Extract compact head-local facial animation (Jaw, Eyes, Tongue + ALL 33 facial expression bones!)
    # Source->Target mapping matches blendcap_to_novacap.json (using BrowMuscle1/2/3 & Nostril1 for rich scowls/sneers!)
    _SURF_FACE_MAP = (
        ("LeftUpperLid",     "LeftUpperLid",     1.0),
        ("LeftLowerLid",     "LeftLowerLid",     1.0),
        ("RightUpperLid",    "RightUpperLid",    1.0),
        ("RightLowerLid",    "RightLowerLid",    1.0),
        ("LeftBrow",         "LeftBrow",         1.0),
        ("LeftBrowMuscle1",  "LeftBrow1",        1.0),
        ("LeftBrowMuscle2",  "LeftBrow2",        1.0),
        ("LeftBrowMuscle3",  "LeftBrow3",        1.0),
        ("LeftBrowMuscle3",  "LeftBrowInner",    0.85),
        ("RightBrow",        "RightBrow",        1.0),
        ("RightBrowMuscle1", "RightBrow1",       1.0),
        ("RightBrowMuscle2", "RightBrow2",       1.0),
        ("RightBrowMuscle3", "RightBrow3",       1.0),
        ("RightBrowMuscle3", "RightBrowInner",   0.85),
        ("UpperLip",         "UpperLip",         1.0),
        ("LeftUpperLip",     "LeftUpperLip",     1.0),
        ("RightUpperLip",    "RightUpperLip",    1.0),
        ("LowerLip",         "LowerLip",         1.0),
        ("LeftLowerLip",     "LeftLowerLip",     1.0),
        ("RightLowerLip",    "RightLowerLip",    1.0),
        ("LeftMouthCorner",  "LeftMouthCorner",  1.0),
        ("RightMouthCorner", "RightMouthCorner", 1.0),
        ("LeftCheekUpper",   "LeftCheekUpper",   1.0),
        ("RightCheekUpper",  "RightCheekUpper",  1.0),
        ("LeftCheekLower",   "LeftCheekLower",   1.0),
        ("RightCheekLower",  "RightCheekLower",  1.0),
        ("Chin",             "Chin",             1.0),
        ("Chin1",            "Chin1",            1.0),
        ("Nose",             "Nose",             1.0),
        ("Nose1",            "Nose1",            1.0),
        ("Nose2",            "Nose2",            1.0),
        ("LeftNostril1",     "LeftNostril",      1.0),
        ("RightNostril1",    "RightNostril",     1.0),
    )

    name_to_old = {j["name"]: idx for idx, j in enumerate(joints)}
    face_anim: dict[str, Any] = {}
    head_old = name_to_old.get("Head")
    if head_old is not None:
        head_r_t = np.swapaxes(world_rot[:, head_old, :, :], -1, -2)  # (F, 3, 3)
        head_p = world_pos[:, head_old, :]  # (F, 3)
        jaw_old = name_to_old.get("Jaw")
        if jaw_old is not None:
            jaw_local_r = head_r_t @ world_rot[:, jaw_old, :, :]
            face_anim["jaw_rot"] = np.round(_mat_to_quat_batch(jaw_local_r).astype(np.float64), 3).tolist()
        for eye_key, eye_name in (("eye_l_delta", "LeftEye"), ("eye_r_delta", "RightEye")):
            e_old = name_to_old.get(eye_name)
            if e_old is not None:
                e_in_head = np.einsum("nij,nj->ni", head_r_t, world_pos[:, e_old, :] - head_p)
                e_rest_in_head = rest_pos[e_old] - rest_pos[head_old]
                face_anim[eye_key] = np.round((e_in_head - e_rest_in_head[None, :]).astype(np.float64), 4).tolist()
        tg_old = name_to_old.get("Tongue")
        if tg_old is not None:
            tg_local_r = head_r_t @ world_rot[:, tg_old, :, :]
            face_anim["tongue_rot"] = np.round(_mat_to_quat_batch(tg_local_r).astype(np.float64), 3).tolist()

        # Source IPD & exact eye-slit height for proportional scaling onto the 3D Stage character
        le_old = name_to_old.get("LeftEye")
        re_old = name_to_old.get("RightEye")
        if le_old is not None and re_old is not None:
            src_ipd = float(np.linalg.norm(rest_pos[le_old] - rest_pos[re_old]))
            if src_ipd > 0.01:
                face_anim["src_ipd"] = round(src_ipd, 4)
        for slit_key, u_nm, l_nm in (
            ("src_eye_slit_l", "LeftUpperLid", "LeftLowerLid"),
            ("src_eye_slit_r", "RightUpperLid", "RightLowerLid"),
        ):
            u_old = name_to_old.get(u_nm)
            l_old = name_to_old.get(l_nm)
            if u_old is not None and l_old is not None:
                slit_h = float(abs(rest_pos[u_old, 1] - rest_pos[l_old, 1]))
                if slit_h > 0.003:
                    face_anim[slit_key] = round(slit_h, 4)

        surf_names: list[str] = []
        surf_arrs: list[np.ndarray] = []
        for src_nm, tgt_nm, scale in _SURF_FACE_MAP:
            s_old = name_to_old.get(src_nm)
            if s_old is None:
                # Fallback if BVH used LeftBrow1/LeftNostril directly without Muscle/1 suffix
                s_old = name_to_old.get(tgt_nm)
            if s_old is None:
                continue
            p_in_head = np.einsum("nij,nj->ni", head_r_t, world_pos[:, s_old, :] - head_p)
            p_rest_in_head = rest_pos[s_old] - rest_pos[head_old]
            delta = (p_in_head - p_rest_in_head[None, :]) * scale
            # Only stream bones that actually move across the clip (saves bandwidth!)
            if float(np.abs(delta).max()) > 0.0002:
                surf_names.append(tgt_nm)
                surf_arrs.append(delta)
        if surf_names:
            # Shape: (F, B, 3) rounded to 0.1 mm (4 decimals in meters)
            stacked = np.stack(surf_arrs, axis=1)
            face_anim["surf_bones"] = surf_names
            face_anim["surf_deltas"] = np.round(stacked.astype(np.float64), 4).tolist()

    # Track hip/root center for camera follow + exact rest Hips height for floor-accurate character scaling
    if is_face_only:
        hip_idx = -1
        rest_hips_y = 0.0
    else:
        hip_idx = next((i for i, j in enumerate(out_joints) if j["name"].lower() == "hips"), 0)
        hip_old = keep_indices[hip_idx] if keep_indices else 0
        rest_hips_y = round(float(rest_pos[hip_old, 1]), 4)

    return {
        "source": "bvh",
        "is_face_only": is_face_only,
        "fps": fps,
        "total_frames": total_frames,
        "stride": stride,
        "hip_index": hip_idx,
        "rest_hips_y": rest_hips_y,
        "joints": out_joints,
        "rest_dirs": rest_dirs,
        "hand_frames": hand_frames,
        "edges": edges,
        "positions": pos_list,
        "rot_joints": rot_joint_indices,
        "rotations": rot_list,
        "face_anim": face_anim,
    }


@lru_cache(maxsize=1)
def _load_mhr_parent_indices() -> tuple[list[int], dict[int, str]] | None:
    """Load MHR-127 skeleton parent list + names once from mhr_model.pt (CPU)."""
    mhr_pt = CHECKPOINTS_DIR / "sam-3d-body-dinov3" / "assets" / "mhr_model.pt"
    if not mhr_pt.is_file():
        return None
    try:
        import torch
        from pipeline.body_skeleton import HARDCODED_NAMES

        model = torch.jit.load(str(mhr_pt), map_location="cpu")
        parents = None
        for name, buf in model.named_buffers():
            if "skeleton.joint_parents" in name:
                parents = buf.numpy().astype(int).tolist()
                break
        if parents is None:
            return None
        return parents, dict(HARDCODED_NAMES)
    except Exception:
        return None


def load_npz_3d(body_npz: str, max_frames: int = 2400) -> dict[str, Any] | None:
    """Build 3D skeleton frames directly from mhr_frames.npz (before BVH export)."""
    if not body_npz or not os.path.isfile(body_npz):
        return None
    npz = np.load(body_npz, allow_pickle=True)
    if "joint_coords" not in npz.files:
        return None
    jc = np.asarray(npz["joint_coords"], dtype=np.float32)  # (N, 127, 3)
    fps = float(npz["fps"]) if "fps" in npz.files else 30.0
    total_frames = jc.shape[0]
    stride = 1
    if total_frames > max_frames:
        stride = max(1, int(math.ceil(total_frames / max_frames)))
        jc = jc[::stride]

    # Convert SAM camera space (Y-down, Z-forward) -> Y-up stage space
    pos = jc.copy()
    pos[:, :, 1] = -pos[:, :, 1]
    pos[:, :, 2] = -pos[:, :, 2]

    # Shift floor to y=0 using minimum joint height across clip
    min_y = float(np.percentile(pos[:, :, 1], 2))
    pos[:, :, 1] -= min_y

    parent_info = _load_mhr_parent_indices()
    if parent_info is not None:
        raw_parents, names_map = parent_info
        kept = sorted(k for k in names_map.keys() if 0 <= k < pos.shape[1])
        remap = {old: new for new, old in enumerate(kept)}
        out_joints = []
        edges = []
        for old_i in kept:
            new_i = remap[old_i]
            nm = names_map[old_i]
            grp = _classify_joint(nm)
            p = raw_parents[old_i] if old_i < len(raw_parents) else -1
            while p >= 0 and p not in remap:
                p = raw_parents[p] if p < len(raw_parents) else -1
            new_p = remap.get(p, -1)
            out_joints.append({"name": nm, "parent": new_p, "group": grp, "end": False})
            if new_p >= 0:
                edges.append([new_p, new_i, grp])
        pos_kept = pos[:, kept, :]
        hip_idx = next((i for i, j in enumerate(out_joints) if j["name"].lower() == "hips"), 0)
    else:
        n_j = min(pos.shape[1], 70)
        out_joints = [{"name": f"J{i}", "parent": -1, "group": "C", "end": False} for i in range(n_j)]
        edges = []
        pos_kept = pos[:, :n_j, :]
        hip_idx = 1 if n_j > 1 else 0

    return {
        "source": "npz",
        "fps": fps,
        "total_frames": total_frames,
        "stride": stride,
        "hip_index": hip_idx,
        "joints": out_joints,
        "edges": edges,
        "positions": np.round(pos_kept, 3).tolist(),
    }


def load_2d_keypoints(body_npz: str) -> dict[str, Any] | None:
    """Return MHR-70 2D keypoints per frame for crisp live 2D skeleton overlay on video."""
    if not body_npz or not os.path.isfile(body_npz):
        return None
    try:
        npz = np.load(body_npz, allow_pickle=True)
        if "keypoints_2d" not in npz.files:
            return None
        kp = np.asarray(npz["keypoints_2d"], dtype=np.float32)  # (N, 70, 2)
        fps = float(npz["fps"]) if "fps" in npz.files else 30.0
        # Round to 1 decimal pixel precision for fast transfer
        return {
            "fps": fps,
            "frames": int(kp.shape[0]),
            "edges": MHR70_EDGES,
            "points": np.round(kp, 1).tolist(),
        }
    except Exception:
        return None


def load_detection_heatmap(
    boxes_json: str,
    body_npz: str,
    total_frames: int,
    face_npz: str = "",
) -> list[int]:
    """Return a compact per-frame detection status array: 1=detected, 0=missing, -1=unsampled."""
    n = max(1, int(total_frames or 1))
    # Prefer full body NPZ when available
    if body_npz and os.path.isfile(body_npz):
        try:
            npz = np.load(body_npz, allow_pickle=True)
            if "keypoints_2d" in npz.files:
                kp = np.asarray(npz["keypoints_2d"], dtype=np.float32)
                present = (np.abs(kp).sum(axis=(1, 2)) > 1.0).astype(int).tolist()
                return present
        except Exception:
            pass

    # Face-Only capture heatmap from face_frames.npz!
    if face_npz and os.path.isfile(face_npz):
        try:
            npz = np.load(face_npz, allow_pickle=True)
            if "face_detected" in npz.files:
                det = np.asarray(npz["face_detected"], dtype=bool)
                return [1 if bool(v) else 0 for v in det]
        except Exception:
            pass

    if boxes_json and os.path.isfile(boxes_json):
        try:
            raw = json.loads(Path(boxes_json).read_text(encoding="utf-8"))
            boxes = raw.get("boxes", raw) if isinstance(raw, dict) else {}
            if isinstance(boxes, dict) and boxes:
                arr = [-1] * n
                for k, v in boxes.items():
                    try:
                        idx = int(k)
                        if 0 <= idx < n:
                            arr[idx] = 1 if v else 0
                    except Exception:
                        pass
                return arr
        except Exception:
            pass
    return []


_ARKIT_HUD_TRACKS = [
    ("jawOpen", "Jaw Open"),
    ("eyeBlinkLeft", "Blink L"),
    ("eyeBlinkRight", "Blink R"),
    ("eyeWideLeft", "Eye Wide"),
    ("browInnerUp", "Brow Up"),
    ("browDownLeft", "Brow Down L"),
    ("browDownRight", "Brow Down R"),
    ("cheekSquintLeft", "Cheek L"),
    ("noseSneerLeft", "Sneer L"),
    ("noseSneerRight", "Sneer R"),
    ("mouthSmileLeft", "Smile L"),
    ("mouthSmileRight", "Smile R"),
    ("mouthUpperUpLeft", "Lip Up"),
    ("mouthLowerDownLeft", "Lip Down"),
    ("mouthStretchLeft", "Stretch"),
    ("mouthFrownLeft", "Frown L"),
    ("mouthFunnel", "Funnel"),
    ("mouthPucker", "Pucker"),
    ("tongueOut", "Tongue Out"),
]


def load_face_hud_data(face_npz: str, max_frames: int = 2400) -> dict[str, Any] | None:
    """Return compact per-frame refined ARKit expression weights, AI emotions & eye gaze."""
    if not face_npz or not os.path.isfile(face_npz):
        return None
    try:
        npz = np.load(face_npz, allow_pickle=True)
        if "face_blendshapes" not in npz.files or "blendshape_names" not in npz.files:
            npz.close()
            return None
        refine_ver = int(npz["face_refine_version"]) if "face_refine_version" in npz.files else 0
        has_landmarks = "face_landmarks" in npz.files
        fps = float(npz["fps"]) if "fps" in npz.files else 30.0
        emo_probs = np.asarray(npz["emotion_probs"], dtype=np.float32) if "emotion_probs" in npz.files else None
        emo_labels = [str(x) for x in npz["emotion_labels"]] if "emotion_labels" in npz.files else None
        npz.close()

        # Auto-apply v3 landmark/pixel/ICT face refinement in-memory for older unrefined takes
        if refine_ver < 3 and has_landmarks:
            try:
                from pipeline.face_export import load_face_data
                from pipeline.face_refine import apply_face_refine

                fd = load_face_data(face_npz)
                if fd.get("face_refined") and "blendshapes_raw_mp" in fd:
                    raw_names = fd["blendshape_names_raw_mp"]
                    fd["blendshapes"] = fd["blendshapes_raw_mp"].copy()
                    fd["blendshape_names"] = list(raw_names)
                    fd["bs_name_to_idx"] = {n: i for i, n in enumerate(raw_names)}
                apply_face_refine(fd, mode="full")
                bs = np.asarray(fd["blendshapes"], dtype=np.float32)
                names = [str(n) for n in fd["blendshape_names"]]
                detected = np.asarray(fd["detected"], dtype=bool)
            except Exception:
                npz2 = np.load(face_npz, allow_pickle=True)
                bs = np.asarray(npz2["face_blendshapes"], dtype=np.float32)
                names = [str(n) for n in npz2["blendshape_names"]]
                detected = np.asarray(npz2["face_detected"], dtype=bool) if "face_detected" in npz2.files else np.ones(len(bs), dtype=bool)
                npz2.close()
        else:
            npz2 = np.load(face_npz, allow_pickle=True)
            bs = np.asarray(npz2["face_blendshapes"], dtype=np.float32)
            names = [str(n) for n in npz2["blendshape_names"]]
            detected = np.asarray(npz2["face_detected"], dtype=bool) if "face_detected" in npz2.files else np.ones(len(bs), dtype=bool)
            npz2.close()

        name_to_idx = {n: i for i, n in enumerate(names)}
        chosen = [(k, name_to_idx[k], label) for k, label in _ARKIT_HUD_TRACKS if k in name_to_idx]
        if not chosen:
            return None

        total = bs.shape[0]
        stride = 1
        if total > max_frames:
            stride = max(1, int(math.ceil(total / max_frames)))
            bs_sub = bs[::stride]
            detected = detected[::stride]
            if emo_probs is not None:
                emo_probs = emo_probs[::stride]
        else:
            bs_sub = bs

        # Derive compact [yaw_l, pitch_l, yaw_r, pitch_r] from ARKit eyeLook* for Face-Only 3D preview!
        def _col(k: str) -> np.ndarray:
            ci = name_to_idx.get(k)
            return np.clip(bs_sub[:, ci], 0.0, 1.0) if ci is not None else np.zeros(len(bs_sub), dtype=np.float32)

        yaw_l = (_col("eyeLookOutLeft") - _col("eyeLookInLeft")) * 0.45
        pitch_l = (_col("eyeLookUpLeft") - _col("eyeLookDownLeft")) * 0.35
        yaw_r = (_col("eyeLookInRight") - _col("eyeLookOutRight")) * 0.45
        pitch_r = (_col("eyeLookUpRight") - _col("eyeLookDownRight")) * 0.35
        gaze = np.stack([yaw_l, pitch_l, yaw_r, pitch_r], axis=1)

        keys = [k for k, _, _ in chosen]
        cols = [ci for _, ci, _ in chosen]
        labels = [lbl for _, _, lbl in chosen]
        vals = np.clip(bs_sub[:, cols], 0.0, 1.0)
        out_hud: dict[str, Any] = {
            "fps": fps,
            "total_frames": total,
            "detected_frames": int(detected.sum()) * stride,
            "stride": stride,
            "keys": keys,
            "labels": labels,
            "values": np.round(vals, 3).tolist(),
            "gaze": np.round(gaze, 3).tolist(),
        }
        if emo_probs is not None and emo_labels and len(emo_probs) == len(bs_sub):
            dom_idx = np.argmax(emo_probs, axis=1)
            dom_conf = np.max(emo_probs, axis=1)
            out_hud["emotion_labels"] = emo_labels
            out_hud["emotion_top"] = [
                [int(dom_idx[i]), int(round(float(dom_conf[i]) * 100))]
                for i in range(len(bs_sub))
            ]
        return out_hud
    except Exception:
        return None

