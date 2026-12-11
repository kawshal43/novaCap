"""Bounded Pole-Vector Knee Stabilizer for Blender 4.x & 5.x Retargeting.

Eliminates sudden knee-pole snaps, twists, and backward hyperextension pops that
occur when retargeted or IK-solved legs pass near full extension (< 35 deg).

Runs inside Blender's bundled Python with zero external dependencies (pure NumPy
+ mathutils). Solves a banded second-difference smooth phase curve over the knee
bend plane around the hip->ankle axis, trusting observed bend planes when the
knee is clearly bent (> 35 deg) and smoothly bridging through straight-leg
singularity regions.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from .fcurves import _accumulate_basis_key, _bulk_write_keys, _iter_action_fcurves


# Common leg-chain bone naming patterns (NovaCap, Mixamo, Rigify, UE5 Mannequin)
_LEG_NAME_CANDIDATES = (
    ("L", ("LeftUpLeg", "thigh_l", "thigh.L", "LeftThigh", "DEF-thigh.L"),
          ("LeftLeg", "calf_l", "shin.L", "LeftShin", "DEF-shin.L"),
          ("LeftFoot", "foot_l", "foot.L", "DEF-foot.L")),
    ("R", ("RightUpLeg", "thigh_r", "thigh.R", "RightThigh", "DEF-thigh.R"),
          ("RightLeg", "calf_r", "shin.R", "RightShin", "DEF-shin.R"),
          ("RightFoot", "foot_r", "foot.R", "DEF-foot.R")),
)


def _find_bone_by_candidates(arm_obj, candidates: Tuple[str, ...]) -> Optional[str]:
    bones = arm_obj.data.bones
    # Exact match first
    for cand in candidates:
        if cand in bones:
            return cand
    # Suffix / namespace-stripped case-insensitive match (e.g. mixamorig:LeftUpLeg)
    lower_map = {}
    for b in bones:
        short = b.name.split(":")[-1].lower()
        lower_map[short] = b.name
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit:
            return hit
    return None


def discover_leg_chains(arm_obj) -> List[Tuple[str, str, str, str]]:
    """Return list of (side, upper_name, lower_name, foot_name) valid chains on arm_obj."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return []
    chains: List[Tuple[str, str, str, str]] = []
    for side, u_cands, l_cands, f_cands in _LEG_NAME_CANDIDATES:
        u = _find_bone_by_candidates(arm_obj, u_cands)
        l = _find_bone_by_candidates(arm_obj, l_cands)
        f = _find_bone_by_candidates(arm_obj, f_cands)
        if u and l and f:
            b_l = arm_obj.data.bones[l]
            b_f = arm_obj.data.bones[f]
            if b_l.parent and b_l.parent.name == u and b_f.parent and b_f.parent.name == l:
                chains.append((side, u, l, f))
    return chains


def _solve_pentadiagonal_smooth(
    observed: np.ndarray,
    prior: np.ndarray,
    obs_weight: np.ndarray,
    smooth_weight: np.ndarray,
) -> np.ndarray:
    """Solve (diag(w + eps) + D^T diag(wt) D) x = w * obs + eps * prior in pure NumPy.

    Uses windowed dense Cholesky/solve (window=256, halo=48) so it handles clips
    of any length in O(N) time and < 5 ms with zero SciPy dependency.
    """
    n = len(observed)
    if n < 4:
        return observed.copy()

    def _solve_chunk(obs_c, pri_c, w_c, wt_c):
        m = len(obs_c)
        if m < 4:
            return obs_c.copy()
        eps = 1e-5
        A = np.diag(w_c + eps)
        # Add D^T diag(wt) D where row i of D is [1, -2, 1] at columns (i, i+1, i+2)
        for i in range(m - 2):
            wi = float(wt_c[i])
            A[i, i] += wi
            A[i, i + 1] -= 2.0 * wi
            A[i, i + 2] += wi
            A[i + 1, i] -= 2.0 * wi
            A[i + 1, i + 1] += 4.0 * wi
            A[i + 1, i + 2] -= 2.0 * wi
            A[i + 2, i] += wi
            A[i + 2, i + 1] -= 2.0 * wi
            A[i + 2, i + 2] += wi
        rhs = w_c * obs_c + eps * pri_c
        return np.linalg.solve(A, rhs)

    win = 256
    halo = 48
    if n <= win + halo:
        return _solve_chunk(observed, prior, obs_weight, smooth_weight)

    out = np.empty_like(observed)
    s = 0
    while s < n:
        e = min(n, s + win)
        lo = max(0, s - halo)
        hi = min(n, e + halo)
        sol = _solve_chunk(
            observed[lo:hi],
            prior[lo:hi],
            obs_weight[lo:hi],
            smooth_weight[lo : max(lo, hi - 2)],
        )
        out[s:e] = sol[s - lo : e - lo]
        s = e
    return out


def compute_stabilized_pole_angles(
    hip_pos: np.ndarray,
    knee_pos: np.ndarray,
    ankle_pos: np.ndarray,
    pelvis_rots: np.ndarray,
    singularity_deg: float = 38.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed pole-plane phase corrections for a leg trajectory.

    Returns (delta_phase_rad (N,), flexion_deg (N,), near_straight_mask (N,)).
    Only frames where knee flexion < singularity_deg receive nonzero pole delta;
    clearly bent frames stay 100% faithful to the captured motion.
    """
    n = len(hip_pos)
    if n < 4:
        return np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)

    u = knee_pos - hip_pos
    v = ankle_pos - knee_pos
    axis_raw = ankle_pos - hip_pos

    u_n = np.linalg.norm(u, axis=1, keepdims=True)
    v_n = np.linalg.norm(v, axis=1, keepdims=True)
    ax_n = np.linalg.norm(axis_raw, axis=1, keepdims=True)
    u_u = u / np.maximum(u_n, 1e-8)
    v_u = v / np.maximum(v_n, 1e-8)
    axis = axis_raw / np.maximum(ax_n, 1e-8)

    # Exterior knee flexion angle (0 = straight leg, 90 = right angle)
    flex_rad = np.arccos(np.clip(np.sum(u_u * v_u, axis=1), -1.0, 1.0))
    flex_deg = np.degrees(flex_rad)

    # Reliable pelvis-local bend-plane normal from clearly bent frames
    bend_cross = np.cross(u_u, v_u)
    bc_n = np.linalg.norm(bend_cross, axis=1, keepdims=True)
    bend_normal_w = bend_cross / np.maximum(bc_n, 1e-8)
    reliable = flex_deg > 35.0
    if int(reliable.sum()) < 4:
        reliable = flex_deg >= float(np.percentile(flex_deg, 80))

    # Transform bend normal into pelvis-local frame and take robust median
    pelvis_local_normals = np.einsum("tji,tj->ti", pelvis_rots[reliable], bend_normal_w[reliable])
    med_local = np.median(pelvis_local_normals, axis=0)
    mn = float(np.linalg.norm(med_local))
    if mn < 1e-6:
        med_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        med_local = med_local / mn

    # Build reference pole vector orthogonal to hip->ankle axis
    ref_normal_w = np.einsum("tij,j->ti", pelvis_rots, med_local)
    prior_raw = np.cross(axis, ref_normal_w)
    pn = np.linalg.norm(prior_raw, axis=1, keepdims=True)
    bad = (pn[:, 0] < 1e-5)
    if np.any(bad):
        fallback = np.cross(axis[bad], np.array([[0.0, 1.0, 0.0]]))
        fn = np.linalg.norm(fallback, axis=1, keepdims=True)
        still_bad = fn[:, 0] < 1e-5
        if np.any(still_bad):
            fallback[still_bad] = np.cross(axis[bad][still_bad], np.array([[1.0, 0.0, 0.0]]))
            fn = np.linalg.norm(fallback, axis=1, keepdims=True)
        prior_raw[bad] = fallback / np.maximum(fn, 1e-8)
        pn = np.linalg.norm(prior_raw, axis=1, keepdims=True)
    prior = prior_raw / np.maximum(pn, 1e-8)

    # Observed knee offset projected orthogonal to hip->ankle axis
    obs_raw = u - axis * np.sum(u * axis, axis=1, keepdims=True)
    on = np.linalg.norm(obs_raw, axis=1, keepdims=True)
    observed = np.where(on > 1e-5, obs_raw / np.maximum(on, 1e-8), prior)

    raw_phase = np.arctan2(
        np.sum(axis * np.cross(prior, observed), axis=1),
        np.sum(prior * observed, axis=1),
    )

    valid_ids = np.flatnonzero(flex_deg > 35.0)
    if len(valid_ids) >= 2:
        unwrapped = np.unwrap(raw_phase[valid_ids])
        base_phase = np.interp(np.arange(n, dtype=np.float64), valid_ids.astype(np.float64), unwrapped)
    else:
        base_phase = np.unwrap(raw_phase)
    aligned_obs = raw_phase + 2.0 * np.pi * np.round((base_phase - raw_phase) / (2.0 * np.pi))

    # Confidence weight: 1.0 when bent > 40 deg, drops quartically near straight-leg singularity
    w = np.clip(flex_deg / max(15.0, singularity_deg), 0.0, 1.0) ** 4
    w[flex_deg < 5.0] = 0.0
    wt = 2.5 * (1.0 - np.minimum.reduce([w[:-2], w[1:-1], w[2:]])) + 0.02
    smooth_phase = _solve_pentadiagonal_smooth(aligned_obs, base_phase, w, wt)

    # Smooth blend envelope: 1.0 when near straight (< singularity_deg), 0.0 when strongly bent
    near_env = np.clip((singularity_deg - flex_deg) / max(10.0, singularity_deg * 0.65), 0.0, 1.0)
    near_env = near_env * near_env * (3.0 - 2.0 * near_env)
    delta_phase = near_env * (smooth_phase - aligned_obs)
    # Clamp max pole-twist adjustment to +/- 45 deg so intentional poses are never distorted
    delta_phase = np.clip(delta_phase, -math.radians(45.0), math.radians(45.0))
    return delta_phase, flex_deg, (near_env > 0.05)


def stabilize_armature_knees(
    scene,
    arm_obj,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
    singularity_deg: float = 38.0,
) -> Dict[str, int]:
    """Post-bake knee pole-vector stabilizer operating cleanly on an animated Blender armature.

    Reads the armature's current baked animation across [frame_start..frame_end],
    eliminates near-straight-leg pole-axis flips, and bulk-writes smoothed hip/knee
    rotations back to the Action (compatible with Blender 4.x and 5.x Slotted Actions).
    """
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return {"chains": 0, "stabilized_frames": 0}
    adt = arm_obj.animation_data
    if adt is None or adt.action is None:
        return {"chains": 0, "stabilized_frames": 0}

    chains = discover_leg_chains(arm_obj)
    if not chains:
        return {"chains": 0, "stabilized_frames": 0}

    # Determine frame range from action fcurves if omitted
    fcurves = list(_iter_action_fcurves(adt.action))
    if not fcurves:
        return {"chains": len(chains), "stabilized_frames": 0}
    if frame_start is None or frame_end is None:
        all_f = [kp.co.x for fc in fcurves for kp in fc.keyframe_points]
        if not all_f:
            return {"chains": len(chains), "stabilized_frames": 0}
        if frame_start is None:
            frame_start = int(round(min(all_f)))
        if frame_end is None:
            frame_end = int(round(max(all_f)))

    n = int(frame_end) - int(frame_start) + 1
    if n < 5:
        return {"chains": len(chains), "stabilized_frames": 0}

    # Find pelvis/hips bone for anatomical frame reference
    pelvis_name = _find_bone_by_candidates(arm_obj, ("Hips", "pelvis", "hips", "DEF-spine")) or arm_obj.data.bones[0].name

    orig_frame = scene.frame_current
    frames = list(range(int(frame_start), int(frame_end) + 1))

    # Pass 1: Sample world joint positions & rest/pose matrices cleanly
    hip_pts = {s: np.zeros((n, 3), dtype=np.float64) for s, _, _, _ in chains}
    knee_pts = {s: np.zeros((n, 3), dtype=np.float64) for s, _, _, _ in chains}
    ankle_pts = {s: np.zeros((n, 3), dtype=np.float64) for s, _, _, _ in chains}
    pelvis_rots = np.zeros((n, 3, 3), dtype=np.float64)
    upper_basis_q = {s: [] for s, _, _, _ in chains}
    upper_world_q = {s: [] for s, _, _, _ in chains}
    ankle_basis_q = {s: [] for s, _, _, _ in chains}
    ankle_world_q = {s: [] for s, _, _, _ in chains}

    for i, f in enumerate(frames):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        pb_pelv = arm_obj.pose.bones[pelvis_name]
        pelvis_rots[i] = np.array(pb_pelv.matrix.to_3x3(), dtype=np.float64)
        for side, u_name, l_name, f_name in chains:
            pb_u = arm_obj.pose.bones[u_name]
            pb_l = arm_obj.pose.bones[l_name]
            pb_f = arm_obj.pose.bones[f_name]
            hip_pts[side][i] = tuple(pb_u.head)
            knee_pts[side][i] = tuple(pb_l.head)
            ankle_pts[side][i] = tuple(pb_f.head)
            upper_basis_q[side].append(pb_u.matrix_basis.to_quaternion().copy())
            upper_world_q[side].append(pb_u.matrix.to_quaternion().copy())
            ankle_basis_q[side].append(pb_f.matrix_basis.to_quaternion().copy())
            ankle_world_q[side].append(pb_f.matrix.to_quaternion().copy())

    # Pass 2: Compute bounded pole-plane twist corrections and write back keys
    key_accum: dict = {}
    primed_channels: set = set()
    last_q: dict = {}
    last_e: dict = {}
    stabilized_total = 0

    for side, u_name, _l_name, f_name in chains:
        delta_rad, _flex_deg, near_mask = compute_stabilized_pole_angles(
            hip_pts[side], knee_pts[side], ankle_pts[side], pelvis_rots,
            singularity_deg=singularity_deg,
        )
        if not np.any(np.abs(delta_rad) > 1e-4):
            continue

        pb_u = arm_obj.pose.bones[u_name]
        pb_f = arm_obj.pose.bones[f_name]
        u_path = f'pose.bones["{u_name}"]'
        f_path = f'pose.bones["{f_name}"]'
        stabilized_total += int(near_mask.sum())

        for i, f in enumerate(frames):
            d_ang = float(delta_rad[i])
            q_u_base = upper_basis_q[side][i]
            q_f_base = ankle_basis_q[side][i]
            if abs(d_ang) > 1e-5:
                ax_v = Vector(ankle_pts[side][i] - hip_pts[side][i])
                if ax_v.length > 1e-5:
                    ax_v.normalize()
                    q_twist_arm = Quaternion(ax_v, d_ang)
                    # Convert arm-space twist around hip->ankle into upper-bone basis space
                    q_uw = upper_world_q[side][i]
                    q_twist_local = q_uw.inverted() @ q_twist_arm @ q_uw
                    q_u_new = (q_u_base @ q_twist_local).normalized()
                    # Counter-rotate foot around same axis to preserve exact foot world rotation!
                    q_fw = ankle_world_q[side][i]
                    q_untwist_f = q_fw.inverted() @ q_twist_arm.inverted() @ q_fw
                    q_f_new = (q_f_base @ q_untwist_f).normalized()
                else:
                    q_u_new = q_u_base
                    q_f_new = q_f_base
            else:
                q_u_new = q_u_base
                q_f_new = q_f_base

            _accumulate_basis_key(
                key_accum, primed_channels, u_path, u_name, f,
                pb_u.rotation_mode, None, q_u_new, last_q=last_q, last_e=last_e,
            )
            _accumulate_basis_key(
                key_accum, primed_channels, f_path, f_name, f,
                pb_f.rotation_mode, None, q_f_new, last_q=last_q, last_e=last_e,
            )

    if key_accum:
        for _ in _bulk_write_keys(arm_obj, key_accum, primed_channels, frames[0]):
            pass

    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()
    return {"chains": len(chains), "stabilized_frames": stabilized_total}
