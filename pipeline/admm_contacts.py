"""Global ADMM Trajectory Contact Solver & Anatomical 2-Bone IK for Nova Cap.

Implements a pure-NumPy/SciPy port of:
  1. Global sparse ADMM trajectory optimization (Overby 2017 / Kimodo MotionCorrection
     Apache-2.0 formulation): minimizes position + velocity + acceleration deviation
     subject to exact hard pins (margin == 0) or bounded slack margins (margin > 0).
  2. Double-precision source-relative anatomical 2-bone leg & arm IK (hinge-axis
     bounded flexion <= 160 deg, straight-limb singularity guard, exact world-space
     ankle/wrist orientation preservation).
  3. Banded second-difference Root-Y spline solver (scipy.linalg.solve_banded) +
     airborne jump/flip excursion detector (protects jumps & flips from grounding).
  4. 16-track interactive contact model (Left/Right Foot, Left/Right Palm, and
     12 Body Contact regions) supporting both Flat Floor and Multi-Level (stairs /
     platforms) contact modes with manual JSON overrides.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.sparse import csc_matrix, diags, eye as speye
from scipy.sparse.linalg import splu

from .bvh_math import _rotmats_to_quats_xyzw, _slerp_quats_xyzw, quats_xyzw_to_rotmats
from .foot_grounding import detect_stances_per_foot
from .footskate_cleanup import (
    _fk_world_positions_bvh,
    _local_to_global_bvh,
    _rotation_between,
    _world_rest_positions,
)

# ---------------------------------------------------------------------------
# 16-Track Contact Schema (matching interactive timeline editor)
# ---------------------------------------------------------------------------
PRIMARY_TRACKS = (
    ("left_foot", "L Foot", "#10b981"),
    ("right_foot", "R Foot", "#f59e0b"),
    ("left_palm", "L Palm", "#38bdf8"),
    ("right_palm", "R Palm", "#a78bfa"),
)

BODY_CONTACT_TRACKS = (
    ("left_knee", "L Knee", "LeftLeg"),
    ("right_knee", "R Knee", "RightLeg"),
    ("left_shin", "L Shin", "LeftLeg"),
    ("right_shin", "R Shin", "RightLeg"),
    ("left_thigh", "L Thigh / Seat", "LeftUpLeg"),
    ("right_thigh", "R Thigh / Seat", "RightUpLeg"),
    ("left_elbow", "L Elbow", "LeftForeArm"),
    ("right_elbow", "R Elbow", "RightForeArm"),
    ("left_shoulder", "L Shoulder", "LeftArm"),
    ("right_shoulder", "R Shoulder", "RightArm"),
    ("pelvis", "Pelvis", "Hips"),
    ("head", "Head", "Head"),
)

ALL_TRACK_KEYS = tuple(k for k, _, _ in PRIMARY_TRACKS) + tuple(k for k, _, _ in BODY_CONTACT_TRACKS)

# Approximate surface clearance radius (meters) for body-contact regions
_BODY_RADII_M = {
    "left_knee": 0.055, "right_knee": 0.055,
    "left_shin": 0.045, "right_shin": 0.045,
    "left_thigh": 0.085, "right_thigh": 0.085,
    "left_elbow": 0.045, "right_elbow": 0.045,
    "left_shoulder": 0.075, "right_shoulder": 0.075,
    "pelvis": 0.105, "head": 0.105,
}


# ---------------------------------------------------------------------------
# Interval & JSON Persistence Helpers
# ---------------------------------------------------------------------------
def mask_to_intervals(mask: np.ndarray) -> list[list[int]]:
    """Convert boolean (N,) mask to sorted [[start, end], ...] half-open intervals."""
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.size == 0:
        return []
    edges = np.diff(np.r_[False, m, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [[int(s), int(e)] for s, e in zip(starts, ends)]


def intervals_to_mask(intervals: list[list[int]] | list[tuple[int, int]], n_frames: int) -> np.ndarray:
    """Convert [[start, end], ...] half-open intervals to boolean (N,) mask."""
    mask = np.zeros(max(0, int(n_frames)), dtype=bool)
    for iv in intervals or []:
        if not isinstance(iv, (list, tuple)) or len(iv) < 2:
            continue
        s = max(0, min(n_frames, int(iv[0])))
        e = max(0, min(n_frames, int(iv[1])))
        if e > s:
            mask[s:e] = True
    return mask


def normalize_intervals(intervals: list[Any], n_frames: int) -> list[list[int]]:
    """Validate, clamp, sort, and merge overlapping half-open [start, end) intervals."""
    cleaned: list[tuple[int, int]] = []
    for iv in intervals or []:
        if not isinstance(iv, (list, tuple)) or len(iv) < 2:
            continue
        s = max(0, min(n_frames, int(iv[0])))
        e = max(0, min(n_frames, int(iv[1])))
        if e > s:
            cleaned.append((s, e))
    cleaned.sort()
    merged: list[list[int]] = []
    for s, e in cleaned:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def load_contacts_json(path: str | Path) -> dict[str, Any]:
    """Load saved contact overrides JSON cleanly (returns {} if absent/invalid)."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_contacts_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write contact overrides JSON (partial write + os.replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


# ---------------------------------------------------------------------------
# 1. Global Sparse ADMM Trajectory Corrector (Kimodo / Overby 2017)
# ---------------------------------------------------------------------------
def _build_diff_matrices(n: int) -> tuple[csc_matrix, csc_matrix]:
    """Build sparse 1st-difference V (n-1, n) and 2nd-difference A (n-2, n)."""
    if n >= 2:
        V = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc")
    else:
        V = csc_matrix((0, n), dtype=np.float64)
    if n >= 3:
        A = diags(
            [-np.ones(n - 2), 2.0 * np.ones(n - 2), -np.ones(n - 2)],
            [0, 1, 2],
            shape=(n - 2, n),
            format="csc",
        )
    else:
        A = csc_matrix((0, n), dtype=np.float64)
    return V, A


class TrajectoryCorrectorADMM:
    """Sparse quadratic trajectory optimizer with exact hard pins & bounded ADMM margins.

    Minimizes over x in R^(N x D):
        E(x) = w_pos * ||x - x0||^2 + w_vel * ||V(x - x0)||^2 + w_acc * ||A(x - x0)||^2
    subject to:
        x[i] == target[i]                   where margins[i] == 0   (exact hard pin)
        ||x[i] - target[i]||_2 <= margins[i] where margins[i] > 0   (bounded ball margin)
        free                                 where margins[i] < 0   (unconstrained)
    """

    def __init__(
        self,
        margins: np.ndarray,
        pos_weight: float = 1.0,
        vel_weight: float = 12.0,
        acc_weight: float = 40.0,
        admm_iters: int = 25,
        rho: float = 25.0,
    ):
        self.margins = np.asarray(margins, dtype=np.float64).reshape(-1)
        self.n = int(self.margins.size)
        self.pos_weight = float(max(0.0, pos_weight))
        self.vel_weight = float(max(0.0, vel_weight))
        self.acc_weight = float(max(0.0, acc_weight))
        self.admm_iters = int(max(1, admm_iters))
        self.rho = float(max(1e-3, rho))

        self.pinned_idx = np.flatnonzero(self.margins == 0.0)
        self.free_idx = np.flatnonzero(self.margins != 0.0)
        self.margin_idx = np.flatnonzero(self.margins > 0.0)
        self.margin_vals = self.margins[self.margin_idx]

        # Map global margin indices into the reduced free-variable vector
        if self.margin_idx.size > 0 and self.free_idx.size > 0:
            self.margin_in_free = np.searchsorted(self.free_idx, self.margin_idx)
        else:
            self.margin_in_free = np.zeros(0, dtype=np.int64)

        self._H_full: csc_matrix | None = None
        self._H_ff: csc_matrix | None = None
        self._H_fc: csc_matrix | None = None
        self._lu = None

        if self.n >= 2 and self.free_idx.size > 0:
            V, A = _build_diff_matrices(self.n)
            I = speye(self.n, format="csc", dtype=np.float64)
            H = (
                self.pos_weight * I
                + self.vel_weight * (V.T @ V)
                + self.acc_weight * (A.T @ A)
            ).tocsc()
            self._H_full = H
            H_ff = H[self.free_idx, :][:, self.free_idx].tocsc()
            self._H_ff = H_ff
            if self.pinned_idx.size > 0:
                self._H_fc = H[self.free_idx, :][:, self.pinned_idx].tocsc()
            else:
                self._H_fc = None

            if self.margin_in_free.size > 0:
                # Add rho on margin-constrained free rows for ADMM x-step
                diag_add = np.zeros(self.free_idx.size, dtype=np.float64)
                diag_add[self.margin_in_free] = self.rho
                sys_mat = (H_ff + diags(diag_add, format="csc")).tocsc()
            else:
                sys_mat = (H_ff + 1e-12 * speye(self.free_idx.size, format="csc")).tocsc()
            self._lu = splu(sys_mat)

    def solve(self, x_orig: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Solve for the corrected (N, D) trajectory."""
        x0 = np.asarray(x_orig, dtype=np.float64)
        tgt = np.asarray(targets, dtype=np.float64)
        squeeze_1d = x0.ndim == 1
        if squeeze_1d:
            x0 = x0[:, None]
            tgt = tgt[:, None]
        if x0.shape[0] != self.n or tgt.shape != x0.shape:
            raise ValueError(f"Shape mismatch: expected ({self.n}, D), got {x0.shape} / {tgt.shape}")

        if self.n < 2 or (self.pinned_idx.size == 0 and self.margin_idx.size == 0):
            return x0[:, 0].copy() if squeeze_1d else x0.copy()

        out = x0.copy()
        if self.pinned_idx.size > 0:
            out[self.pinned_idx] = tgt[self.pinned_idx]

        if self.free_idx.size == 0 or self._lu is None or self._H_full is None:
            return out[:, 0] if squeeze_1d else out

        # RHS from original energy: H_full @ x0 evaluated on free rows
        rhs_base = (self._H_full @ x0)[self.free_idx]
        if self._H_fc is not None:
            rhs_base = rhs_base - self._H_fc @ out[self.pinned_idx]

        if self.margin_in_free.size == 0:
            # Pure exact hard-pin solve: single sparse back-substitution!
            out[self.free_idx] = self._lu.solve(rhs_base)
            return out[:, 0] if squeeze_1d else out

        # Overby-2017 ADMM iterations for bounded margin constraints ||x_i - tgt_i|| <= r_i
        m_pos = self.margin_in_free
        t_m = tgt[self.margin_idx]
        r_m = self.margin_vals[:, None]
        z = x0[self.margin_idx].copy()
        u = np.zeros_like(z)

        x_free = x0[self.free_idx].copy()
        for _ in range(self.admm_iters):
            rhs = rhs_base.copy()
            rhs[m_pos] += self.rho * (z - u)
            x_free = self._lu.solve(rhs)
            # z-update: Euclidean projection onto ball B(t_m, r_m)
            v = x_free[m_pos] + u
            diff = v - t_m
            dist = np.linalg.norm(diff, axis=-1, keepdims=True)
            scale = np.where(dist > r_m, r_m / np.maximum(dist, 1e-12), 1.0)
            z = t_m + diff * scale
            u = u + (x_free[m_pos] - z)

        out[self.free_idx] = x_free
        return out[:, 0] if squeeze_1d else out


def solve_trajectory_windowed(
    x_orig: np.ndarray,
    targets: np.ndarray,
    margins: np.ndarray,
    pos_weight: float = 1.0,
    vel_weight: float = 12.0,
    acc_weight: float = 40.0,
    window: int = 1024,
    halo: int = 120,
    admm_iters: int = 25,
) -> np.ndarray:
    """Windowed wrapper around TrajectoryCorrectorADMM for arbitrarily long clips."""
    n = len(x_orig)
    if n <= window + halo:
        return TrajectoryCorrectorADMM(
            margins, pos_weight=pos_weight, vel_weight=vel_weight,
            acc_weight=acc_weight, admm_iters=admm_iters,
        ).solve(x_orig, targets)

    out = np.asarray(x_orig, dtype=np.float64).copy()
    start = 0
    while start < n:
        end = min(n, start + window)
        w_lo = max(0, start - halo)
        w_hi = min(n, end + halo)
        solved = TrajectoryCorrectorADMM(
            margins[w_lo:w_hi], pos_weight=pos_weight, vel_weight=vel_weight,
            acc_weight=acc_weight, admm_iters=admm_iters,
        ).solve(x_orig[w_lo:w_hi], targets[w_lo:w_hi])
        out[start:end] = solved[start - w_lo : end - w_lo]
        start = end
    return out


# ---------------------------------------------------------------------------
# 2. Airborne Excursion Detector & Banded Root-Y Spline
# ---------------------------------------------------------------------------
def detect_airborne_excursions(foot_y: np.ndarray, fps: float) -> np.ndarray:
    """Detect genuine two-foot airborne jumps & flips so grounding never flattens them.

    foot_y: (N, 2) world Y heights of left/right feet in meters.
    Returns boolean (N,) flight mask. Only arcs with observed lower ground samples
    on BOTH sides (rise > 0.15m + descent/landing) are marked airborne.
    """
    fy = np.asarray(foot_y, dtype=np.float64)
    n = fy.shape[0]
    flight = np.zeros(n, dtype=bool)
    if n < 5 or not np.isfinite(fps) or fps <= 0:
        return flight

    h = np.nanmin(fy, axis=1)
    if not np.isfinite(h).all():
        h = np.nan_to_num(h, nan=float(np.nanmedian(h)) if np.isfinite(h).any() else 0.0)

    reach = min(n, max(2, int(round(fps * 4.0))))
    baseline = minimum_filter1d(h, size=2 * reach + 1, mode="nearest")
    raised = h - baseline
    smoothed = gaussian_filter1d(h, max(0.5, fps * 0.03), mode="nearest")
    vel = np.gradient(smoothed) * fps

    for first, end in mask_to_intervals(raised > 0.15):
        peak = first + int(np.argmax(smoothed[first:end]))
        lo = max(0, peak - reach)
        hi = min(n, peak + reach + 1)
        if peak == lo or peak + 1 >= hi:
            continue
        left_min = float(smoothed[lo:peak].min())
        right_min = float(smoothed[peak + 1 : hi].min())
        top = float(smoothed[peak])
        if top - max(left_min, right_min) < 0.15:
            continue
        before = np.flatnonzero(smoothed[lo:peak] < left_min + 0.06)
        after = np.flatnonzero(smoothed[peak + 1 : hi] < right_min + 0.06)
        if not len(before) or not len(after):
            continue
        start = lo + int(before[-1]) + 1
        stop = peak + 1 + int(after[0])
        descent = vel[peak + 1 : stop + 1]
        landed = np.flatnonzero(
            (np.minimum.accumulate(descent) < -0.8)
            & (descent > -0.35)
            & (top - smoothed[peak + 1 : stop + 1] > 0.15)
        )
        if len(landed):
            stop = peak + 1 + int(landed[0])
        if stop - start > int(round(8.0 * fps)):
            continue
        flight[start:stop] = True
    return flight


def solve_banded_root_y(
    support_height: np.ndarray,
    support_mask: np.ndarray,
    floor_y: float,
    fps: float,
    max_shift: float = 0.45,
) -> np.ndarray:
    """Continuous C2 Root-Y delta spline putting active support surfaces on floor_y."""
    sup = np.asarray(support_mask, dtype=bool).reshape(-1)
    h = np.asarray(support_height, dtype=np.float64).reshape(-1)
    n = sup.size
    if n == 0 or not sup.any():
        return np.zeros(n, dtype=np.float64)

    desired = np.clip(float(floor_y) - h[sup], -max_shift, max_shift)
    target = np.interp(np.arange(n, dtype=np.float64), np.flatnonzero(sup).astype(np.float64), desired)
    if n < 3:
        return target

    weight = np.where(sup, 1.0, 0.02)
    smooth = 4.0 * (max(fps, 1.0) / 30.0) ** 4
    if n >= 4:
        diag = weight + smooth * np.r_[1.0, 5.0, np.full(n - 4, 6.0), 5.0, 1.0]
        first = -2.0 * smooth * np.r_[1.0, np.full(n - 3, 2.0), 1.0]
    else:
        diag = weight + smooth * np.array([1.0, 4.0, 1.0])
        first = -2.0 * smooth * np.array([1.0, 1.0])

    bands = np.zeros((5, n), dtype=np.float64)
    bands[2] = diag
    bands[1, 1:] = first
    bands[3, :-1] = first
    bands[0, 2:] = smooth
    bands[4, :-2] = smooth
    return solve_banded((2, 2), bands, weight * target, check_finite=False)


# ---------------------------------------------------------------------------
# 3. Double-Precision Source-Relative Anatomical 2-Bone IK (RGBMoCapAnatomical)
# ---------------------------------------------------------------------------
def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """Axis-angle to 3x3 float64 rotation matrix."""
    n = float(np.linalg.norm(axis))
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / n
    c = math.cos(angle)
    s = math.sin(angle)
    K = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def solve_anatomical_2bone_ik(
    local_rots_frame: np.ndarray,
    parents: list[int],
    bvh_offsets: np.ndarray,
    hips_pos_frame: np.ndarray,
    upper_idx: int,
    lower_idx: int,
    end_idx: int,
    target_world: np.ndarray,
    hinge_axis_local: np.ndarray | None = None,
    max_flex_deg: float = 160.0,
    min_flex_deg: float = 1.5,
    preserve_end_world_rot: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source-relative double-precision 2-bone IK preserving anatomical bend axis.

    Rotates the middle joint strictly around its anatomical hinge axis (fixing
    straight-limb collinearity singularities and preventing backward hyperextension),
    aligns the upper limb to place `end_idx` at `target_world`, and optionally
    compensates `end_idx` local rotation so its world orientation (e.g. heel-toe
    foot roll or wrist orientation) is preserved verbatim.

    Returns (R_upper_local, R_lower_local, R_end_local) as float64 3x3 matrices.
    """
    g = _local_to_global_bvh(parents, local_rots_frame.astype(np.float64))
    pos = _fk_world_positions_bvh(parents, bvh_offsets.astype(np.float64), g, hips_pos_frame.astype(np.float64))

    parent_upper = parents[upper_idx]
    R_parent_w = g[parent_upper] if parent_upper >= 0 else np.eye(3, dtype=np.float64)
    R_upper_w = g[upper_idx]
    R_lower_loc = local_rots_frame[lower_idx].astype(np.float64)
    R_end_w = g[end_idx]

    upper_v = bvh_offsets[lower_idx].astype(np.float64)
    lower_v = bvh_offsets[end_idx].astype(np.float64)
    l_u = float(np.linalg.norm(upper_v))
    l_l = float(np.linalg.norm(lower_v))
    if l_u < 1e-6 or l_l < 1e-6:
        return local_rots_frame[upper_idx], local_rots_frame[lower_idx], local_rots_frame[end_idx]

    # Determine anatomical hinge axis in upper-bone local space
    if hinge_axis_local is None:
        # Default leg knee hinge: +X in standard Y-up BVH (flexes lower leg backward)
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        axis = np.asarray(hinge_axis_local, dtype=np.float64)
        an = float(np.linalg.norm(axis))
        axis = axis / an if an > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    delta_w = np.asarray(target_world, dtype=np.float64) - pos[upper_idx]
    dist = float(np.linalg.norm(delta_w))
    max_reach = (l_u + l_l) * 0.9995
    min_reach = abs(l_u - l_l) + 0.002
    if dist > max_reach and dist > 1e-9:
        delta_w = delta_w * (max_reach / dist)
        dist = max_reach
    elif dist < min_reach and dist > 1e-9:
        delta_w = delta_w * (min_reach / dist)
        dist = min_reach

    # Compute exact knee increment around anatomical hinge axis (RGBMoCapAnatomical.h eq.)
    v = R_lower_loc @ lower_v
    dot_ax = float(np.dot(v, axis))
    a = float(np.dot(v - axis * dot_ax, upper_v))
    b = float(np.dot(np.cross(axis, v), upper_v))
    hypot_ab = max(math.hypot(a, b), 1e-12)

    desired_cos_num = 0.5 * (dist * dist - l_u * l_u - l_l * l_l) - float(np.dot(upper_v, axis)) * dot_ax
    cos_val = max(-1.0, min(1.0, desired_cos_num / hypot_ab))
    # Exterior flexion angle: 0 = straight, pi = folded completely back
    flex = math.acos(cos_val)
    flex = max(math.radians(min_flex_deg), min(math.radians(max_flex_deg), flex))

    # Choose sign matching anatomical bend direction (flex > 0 bends knee cleanly without flipping)
    increment = math.atan2(b, a) + flex
    R_inc = _rodrigues(axis, increment)
    R_lower_new = R_inc @ R_lower_loc

    # Verify distance moved closer; if axis sign was opposite for this skeleton, flip sign
    end_pos_1 = upper_v + R_lower_new @ lower_v
    err_1 = abs(float(np.linalg.norm(end_pos_1)) - dist)
    R_lower_alt = _rodrigues(axis, math.atan2(b, a) - flex) @ R_lower_loc
    end_pos_2 = upper_v + R_lower_alt @ lower_v
    err_2 = abs(float(np.linalg.norm(end_pos_2)) - dist)
    if err_2 + 1e-6 < err_1:
        R_lower_new = R_lower_alt
        end_pos_local = end_pos_2
    else:
        end_pos_local = end_pos_1

    # Stage 2: rotate upper bone in world space so (hip -> new_ankle) aligns with delta_w
    cur_vec_w = R_upper_w @ end_pos_local
    R_align = _rotation_between(cur_vec_w, delta_w)
    R_upper_w_new = R_align @ R_upper_w

    R_upper_loc_new = R_parent_w.T @ R_upper_w_new
    if preserve_end_world_rot:
        R_end_loc_new = (R_upper_w_new @ R_lower_new).T @ R_end_w
    else:
        R_end_loc_new = local_rots_frame[end_idx].astype(np.float64)

    return R_upper_loc_new, R_lower_new, R_end_loc_new


# ---------------------------------------------------------------------------
# 4. Automatic 16-Track Contact Detection (from MHR NPZ / FK skeleton)
# ---------------------------------------------------------------------------
def _detect_palm_contacts_from_fk(
    world_pos: np.ndarray,
    names: list[str],
    floor_y: float,
    fps: float,
    height_tol: float = 0.08,
    speed_tol: float = 0.25,
    min_frames: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect palm/hand support contacts (handstands, push-ups, crawling, leaning)."""
    n = world_pos.shape[0]
    name_idx = {nm: i for i, nm in enumerate(names)}
    out = []
    for hname in ("LeftHand", "RightHand"):
        idx = name_idx.get(hname)
        if idx is None or n < min_frames:
            out.append(np.zeros(n, dtype=bool))
            continue
        p = world_pos[:, idx]
        vel = np.zeros(n, dtype=np.float64)
        if n > 1:
            vel[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps
            vel[0] = vel[1]
        near = (p[:, 1] <= floor_y + height_tol) & (vel <= speed_tol)
        # Drop tiny noise blips shorter than min_frames
        clean = np.zeros(n, dtype=bool)
        for s, e in mask_to_intervals(near):
            if e - s >= min_frames:
                clean[s:e] = True
        out.append(clean)
    return out[0], out[1]


def detect_contacts_from_npz(
    mhr_npz_path: str | Path,
    sensitivity: float = 0.50,
    contacts_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Auto-detect Foot, Palm, Body & Airborne contacts for Studio timeline display.

    Merges any saved user overrides from `contacts_json_path` so the timeline UI
    displays both automatic detections and manual edits seamlessly.
    """
    p = Path(mhr_npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Body NPZ not found: {p}")

    d = np.load(str(p), allow_pickle=False)
    jc = np.asarray(d["joint_coords"], dtype=np.float64)
    cam_t = np.asarray(d["cam_t"], dtype=np.float64) if "cam_t" in d else np.zeros((len(jc), 3), dtype=np.float64)
    fps = float(d["fps"]) if "fps" in d else 24.0
    d.close()

    n = len(jc)
    if n == 0:
        return {"frames": 0, "fps": fps, "mode": "flat", "tracks": {}, "automatic": {}, "airborne": [], "manual": False}

    # Foot stances via proven velocity/height detector
    stances = detect_stances_per_foot(jc, cam_t, fps=fps, sensitivity=sensitivity)
    # detect_stances_per_foot returns dict with 'left'/'right' lists of (s, e) or tuple
    lf_mask = np.zeros(n, dtype=bool)
    rf_mask = np.zeros(n, dtype=bool)
    if isinstance(stances, dict):
        for s, e in stances.get("left", []):
            lf_mask[int(s) : int(e)] = True
        for s, e in stances.get("right", []):
            rf_mask[int(s) : int(e)] = True
    elif isinstance(stances, (tuple, list)) and len(stances) >= 2:
        for s, e in stances[0]:
            lf_mask[int(s) : int(e)] = True
        for s, e in stances[1]:
            rf_mask[int(s) : int(e)] = True

    # SAM 127-joint foot indices (7=LeftAnkle, 8=RightAnkle, 13=LeftFoot, 14=RightFoot)
    # Fallback cleanly if joint layout differs
    if jc.shape[1] >= 15:
        l_y = np.minimum(jc[:, 7, 1], jc[:, 13, 1]) + cam_t[:, 1]
        r_y = np.minimum(jc[:, 8, 1], jc[:, 14, 1]) + cam_t[:, 1]
        foot_y = np.stack([l_y, r_y], axis=1)
        airborne_mask = detect_airborne_excursions(foot_y, fps)
        # Do not auto-lock feet during clear airborne flight arcs
        lf_mask &= ~airborne_mask
        rf_mask &= ~airborne_mask
    else:
        airborne_mask = np.zeros(n, dtype=bool)

    auto_tracks: dict[str, list[list[int]]] = {k: [] for k in ALL_TRACK_KEYS}
    auto_tracks["left_foot"] = mask_to_intervals(lf_mask)
    auto_tracks["right_foot"] = mask_to_intervals(rf_mask)

    # Palm detection on raw 3D wrists (SAM 127: 41=R_wrist, 62=L_wrist) if near floor
    if jc.shape[1] > 62:
        floor_est = float(np.percentile(np.minimum(l_y, r_y), 5))
        for key, j_idx in (("left_palm", 62), ("right_palm", 41)):
            pw = jc[:, j_idx] + cam_t
            vel = np.zeros(n, dtype=np.float64)
            if n > 1:
                vel[1:] = np.linalg.norm(np.diff(pw, axis=0), axis=1) * fps
                vel[0] = vel[1]
            pm = (pw[:, 1] <= floor_est + 0.10) & (vel <= 0.25) & ~airborne_mask
            auto_tracks[key] = [iv for iv in mask_to_intervals(pm) if iv[1] - iv[0] >= 4]

    saved = load_contacts_json(contacts_json_path) if contacts_json_path else {}
    mode = saved.get("mode", "flat")
    if mode not in ("flat", "multi_level"):
        mode = "flat"

    overrides = saved.get("overrides", {}) if isinstance(saved.get("overrides"), dict) else {}
    active_tracks: dict[str, list[list[int]]] = {}
    for k in ALL_TRACK_KEYS:
        if k in overrides and isinstance(overrides[k], list):
            active_tracks[k] = normalize_intervals(overrides[k], n)
        else:
            active_tracks[k] = auto_tracks[k]

    return {
        "frames": n,
        "fps": round(fps, 3),
        "mode": mode,
        "tracks": active_tracks,
        "automatic": auto_tracks,
        "overrides": overrides,
        "airborne": mask_to_intervals(airborne_mask),
        "manual": bool(overrides),
        "schema": {
            "primary": [{"key": k, "label": lbl, "color": col} for k, lbl, col in PRIMARY_TRACKS],
            "body": [{"key": k, "label": lbl, "bone": b} for k, lbl, b in BODY_CONTACT_TRACKS],
        },
    }


# ---------------------------------------------------------------------------
# 5. Full Pass-2 ADMM Contact Correction Orchestrator (Drop-in for modes.py)
# ---------------------------------------------------------------------------
def apply_admm_contact_correction(
    parents: list[int],
    bvh_offsets: np.ndarray,
    local_rots: np.ndarray,
    hips_pos: np.ndarray,
    names: list[str],
    joint_coords: np.ndarray,
    translation: np.ndarray,
    fps: float,
    sensitivity: float = 0.50,
    pin_feet: bool = True,
    pin_strength: float = 1.0,
    pin_locomotion_xz: np.ndarray | None = None,
    contacts_json: str | Path | None = None,
    contact_mode: str = "flat",
    enable_palms: bool = True,
    valid_feet: tuple[bool, bool] | None = None,
) -> dict[str, Any]:
    """Apply global ADMM trajectory optimization + anatomical 2-bone IK in-place.

    Mutates `local_rots` and `hips_pos` in-place so downstream BVH writing and
    head stabilization see clean, footskate-free, anatomically bounded poses.
    Returns a compact diagnostics summary dict.
    """
    n_frames = local_rots.shape[0]
    n_joints = local_rots.shape[1]
    if n_frames < 3:
        return {"frames": n_frames, "mode": contact_mode, "skipped": "too_short"}

    name_to_idx = {nm: i for i, nm in enumerate(names)}
    rest_world = _world_rest_positions(parents, bvh_offsets)
    l_foot_i = name_to_idx.get("LeftFoot")
    r_foot_i = name_to_idx.get("RightFoot")
    if l_foot_i is None or r_foot_i is None:
        return {"frames": n_frames, "mode": contact_mode, "skipped": "missing_feet"}

    floor_y = 0.5 * (float(rest_world[l_foot_i, 1]) + float(rest_world[r_foot_i, 1]))

    # Viewer-frame locomotion offset (added during anchor evaluation, removed before IK)
    loc_xz = np.zeros((n_frames, 3), dtype=np.float64)
    if pin_locomotion_xz is not None and len(pin_locomotion_xz) == n_frames:
        loc_xz[:, 0] = pin_locomotion_xz[:, 0]
        loc_xz[:, 2] = pin_locomotion_xz[:, 1]

    # Step 1: Forward-kinematics over all frames
    world_pos = np.empty((n_frames, n_joints, 3), dtype=np.float64)
    for f in range(n_frames):
        g = _local_to_global_bvh(parents, local_rots[f])
        world_pos[f] = _fk_world_positions_bvh(parents, bvh_offsets, g, hips_pos[f])

    foot_y = np.stack([world_pos[:, l_foot_i, 1], world_pos[:, r_foot_i, 1]], axis=1)
    airborne = detect_airborne_excursions(foot_y, fps)

    # Step 2: Resolve Foot / Palm / Body contact masks (Auto + optional JSON overrides)
    saved = load_contacts_json(contacts_json) if contacts_json else {}
    mode = str(saved.get("mode") or contact_mode or "flat").lower()
    if mode not in ("flat", "multi_level"):
        mode = "flat"
    overrides = saved.get("overrides", {}) if isinstance(saved.get("overrides"), dict) else {}

    # Automatic foot stances (skip SAM-127 detector if both feet are manually overridden
    # or if joint_coords belongs to a pruned/synthetic skeleton with <25 joints)
    auto_lf = np.zeros(n_frames, dtype=bool)
    auto_rf = np.zeros(n_frames, dtype=bool)
    need_auto_feet = ("left_foot" not in overrides) or ("right_foot" not in overrides)
    if (
        need_auto_feet
        and joint_coords is not None
        and np.asarray(joint_coords).ndim == 3
        and np.asarray(joint_coords).shape[1] >= 25
    ):
        stances = detect_stances_per_foot(joint_coords, translation, fps=fps, sensitivity=sensitivity)
        if isinstance(stances, dict):
            for s, e in stances.get("left", []):
                auto_lf[int(s) : int(e)] = True
            for s, e in stances.get("right", []):
                auto_rf[int(s) : int(e)] = True
        elif isinstance(stances, (tuple, list)) and len(stances) >= 2:
            for s, e in stances[0]:
                auto_lf[int(s) : int(e)] = True
            for s, e in stances[1]:
                auto_rf[int(s) : int(e)] = True
    auto_lf &= ~airborne
    auto_rf &= ~airborne
    if valid_feet is not None:
        if not valid_feet[0]:
            auto_lf[:] = False
        if not valid_feet[1]:
            auto_rf[:] = False

    lf_mask = intervals_to_mask(overrides["left_foot"], n_frames) if "left_foot" in overrides else auto_lf
    rf_mask = intervals_to_mask(overrides["right_foot"], n_frames) if "right_foot" in overrides else auto_rf

    auto_lp, auto_rp = _detect_palm_contacts_from_fk(world_pos, names, floor_y, fps)
    auto_lp &= ~airborne
    auto_rp &= ~airborne
    lp_mask = intervals_to_mask(overrides["left_palm"], n_frames) if "left_palm" in overrides else (auto_lp if enable_palms else np.zeros(n_frames, dtype=bool))
    rp_mask = intervals_to_mask(overrides["right_palm"], n_frames) if "right_palm" in overrides else (auto_rp if enable_palms else np.zeros(n_frames, dtype=bool))

    # Step 3: Banded continuous Root-Y grounding (Flat mode only; Multi-Level preserves stairs!)
    if mode == "flat":
        any_foot = lf_mask | rf_mask
        if any_foot.any():
            sup_h = np.where(
                lf_mask & rf_mask,
                np.minimum(foot_y[:, 0], foot_y[:, 1]),
                np.where(lf_mask, foot_y[:, 0], foot_y[:, 1]),
            )
            root_y_delta = solve_banded_root_y(sup_h, any_foot, floor_y, fps, max_shift=0.35)
            # Never drag airborne jumps down to floor
            root_y_delta = np.where(airborne, 0.0, root_y_delta)
            hips_pos[:, 1] += root_y_delta
            world_pos[:, :, 1] += root_y_delta[:, None]

    # Step 4: Body-region manual contact support (knees, elbows, pelvis, head, etc.)
    body_lifted_frames = 0
    for key, _lbl, bone_name in BODY_CONTACT_TRACKS:
        if key not in overrides:
            continue
        b_idx = name_to_idx.get(bone_name)
        if b_idx is None:
            continue
        bmask = intervals_to_mask(overrides[key], n_frames)
        if not bmask.any():
            continue
        rad = _BODY_RADII_M.get(key, 0.06)
        surf_y = world_pos[:, b_idx, 1] - rad
        dy = solve_banded_root_y(surf_y, bmask, floor_y, fps, max_shift=0.35)
        hips_pos[:, 1] += dy
        world_pos[:, :, 1] += dy[:, None]
        body_lifted_frames += int(bmask.sum())

    # Step 5: Global Sparse ADMM Trajectory Correction for Legs (+ Optional Palms!)
    chains = [
        ("left_foot", lf_mask, "LeftUpLeg", "LeftLeg", "LeftFoot", np.array([1.0, 0.0, 0.0]), True),
        ("right_foot", rf_mask, "RightUpLeg", "RightLeg", "RightFoot", np.array([1.0, 0.0, 0.0]), True),
    ]
    if lp_mask.any() or rp_mask.any():
        chains.extend([
            ("left_palm", lp_mask, "LeftArm", "LeftForeArm", "LeftHand", np.array([0.0, 1.0, 0.0]), False),
            ("right_palm", rp_mask, "RightArm", "RightForeArm", "RightHand", np.array([0.0, -1.0, 0.0]), False),
        ])

    strength = float(np.clip(pin_strength, 0.0, 1.0))
    total_pinned = 0
    max_pin_err_mm = 0.0

    for c_key, mask, u_name, l_name, e_name, hinge_ax, is_foot in chains:
        if not mask.any():
            continue
        u_i = name_to_idx.get(u_name)
        l_i = name_to_idx.get(l_name)
        e_i = name_to_idx.get(e_name)
        if u_i is None or l_i is None or e_i is None:
            continue

        # Work in viewer frame (world_pos + loc_xz) so walking stances are stationary!
        orig_viewer = world_pos[:, e_i] + loc_xz
        targets_viewer = orig_viewer.copy()
        margins = np.full(n_frames, -1.0, dtype=np.float64)

        for s, e in mask_to_intervals(mask):
            seg = orig_viewer[s:e]
            med = np.median(seg, axis=0)
            target_y = float(med[1]) if mode == "multi_level" else (floor_y if is_foot else float(min(med[1], floor_y + 0.02)))
            if pin_feet and strength > 0.01:
                targets_viewer[s:e, 0] = (1.0 - strength) * seg[:, 0] + strength * med[0]
                targets_viewer[s:e, 2] = (1.0 - strength) * seg[:, 2] + strength * med[2]
                targets_viewer[s:e, 1] = target_y
                # Hard pin (margin=0) when strength >= 0.95, else bounded slack margin
                margins[s:e] = 0.0 if strength >= 0.95 else (1.0 - strength) * 0.04
            else:
                # Y-only lock (free XZ)
                targets_viewer[s:e, 1] = target_y
                margins[s:e] = 0.0
            total_pinned += (e - s)

        # Solve globally smooth C2 trajectory via Sparse ADMM!
        if pin_feet:
            solved_viewer = solve_trajectory_windowed(
                orig_viewer, targets_viewer, margins,
                pos_weight=1.0, vel_weight=12.0, acc_weight=45.0,
            )
        else:
            # Y-only ADMM solve (keep X/Z verbatim)
            solved_viewer = orig_viewer.copy()
            solved_viewer[:, 1] = solve_trajectory_windowed(
                orig_viewer[:, 1], targets_viewer[:, 1], margins,
                pos_weight=1.0, vel_weight=12.0, acc_weight=45.0,
            )

        # Convert solved targets back to in-place skeleton frame and bake anatomical 2-bone IK!
        solved_local = solved_viewer - loc_xz
        disp = np.linalg.norm(solved_local - world_pos[:, e_i], axis=1)
        active_ik = mask | (disp > 1e-4)

        # Check hip reachability on pinned foot frames; softly drop pelvis if slightly stretched
        if is_foot:
            l_u = float(np.linalg.norm(bvh_offsets[l_i]))
            l_l = float(np.linalg.norm(bvh_offsets[e_i]))
            max_r = (l_u + l_l) * 0.995
            hip_to_t = solved_local - world_pos[:, u_i]
            horiz_sq = hip_to_t[:, 0] ** 2 + hip_to_t[:, 2] ** 2
            vert = world_pos[:, u_i, 1] - solved_local[:, 1]
            lim = np.sqrt(np.maximum(max_r * max_r - horiz_sq, 0.0))
            need_drop = np.where(mask & (horiz_sq < max_r * max_r) & (vert > lim), vert - lim, 0.0)
            need_drop = np.minimum(need_drop, 0.12)
            if need_drop.max() > 1e-4:
                drop_s = gaussian_filter1d(need_drop, sigma=max(0.8, fps * 0.04), mode="nearest")
                hips_pos[:, 1] -= drop_s
                world_pos[:, :, 1] -= drop_s[:, None]

        for f in np.flatnonzero(active_ik):
            R_u, R_l, R_e = solve_anatomical_2bone_ik(
                local_rots[f], parents, bvh_offsets, hips_pos[f],
                u_i, l_i, e_i, solved_local[f],
                hinge_axis_local=hinge_ax,
                max_flex_deg=160.0,
                min_flex_deg=1.5,
                preserve_end_world_rot=True,
            )
            local_rots[f, u_i] = R_u
            local_rots[f, l_i] = R_l
            local_rots[f, e_i] = R_e

        # Measure achieved pin accuracy on pinned frames
        if mask.any():
            for f in np.flatnonzero(mask)[:: max(1, int(mask.sum()) // 20)]:
                g = _local_to_global_bvh(parents, local_rots[f])
                wp = _fk_world_positions_bvh(parents, bvh_offsets, g, hips_pos[f])
                err_mm = float(np.linalg.norm(wp[e_i] - solved_local[f])) * 1000.0
                if err_mm > max_pin_err_mm:
                    max_pin_err_mm = err_mm

    print(
        f"       ADMM Contact Solver ({mode}): {total_pinned} pinned limb-frames, "
        f"{int(airborne.sum())} airborne frames protected, "
        f"{body_lifted_frames} body-contact frames"
    )
    return {
        "frames": n_frames,
        "mode": mode,
        "pinned_limb_frames": total_pinned,
        "airborne_frames": int(airborne.sum()),
        "body_contact_frames": body_lifted_frames,
        "left_foot_intervals": mask_to_intervals(lf_mask),
        "right_foot_intervals": mask_to_intervals(rf_mask),
        "left_palm_intervals": mask_to_intervals(lp_mask),
        "right_palm_intervals": mask_to_intervals(rp_mask),
        "max_pin_err_mm": round(max_pin_err_mm, 3),
    }
