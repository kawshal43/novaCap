"""Studio Body Self-Collision Cleaner for Nova Cap (Blender 4.2 / 5.2+).

Standalone, non-destructive post-retarget / animation self-collision avoidance
engine designed for stylized (big-head Pixar/anime) and realistic characters:
  - Auto-measures real character mesh volumes per bone in REST pose (anisotropic
    Head/Face/Hair, Neck, Chest/Bust, Spine, Hips/Pelvis ellipsoids & limb capsules)
  - Optional live 3D Viewport Collider Preview (wire/translucent safety bubbles,
    hidden from renders)
  - Fast Clip Scanner (counts Head / Torso / Arm / Leg / Floor overlaps and jumps
    to the worst frame for instant inspection)
  - Iterative multi-point penetration solver across:
      * Hands / Fingers / Forearms / Elbows vs Head, Hair, Neck, Chest, Spine, Hips, Thighs
      * Left Arm/Hand vs Right Arm/Hand (symmetric separation)
      * Left Thigh/Knee/Shin/Foot vs Right Thigh/Knee/Shin/Foot (symmetric separation)
      * Optional Floor Lock (Z >= floor_z)
  - Peak-preserving Gaussian anticipation/ease temporal smoothing (starts arcing
    cleanly around the head/torso 4-6 frames before contact -> ZERO robotic snapping!)
  - Exact analytical 2-bone IK (+ gentle optional Clavicle reach assist & wrist/foot
    orientation preservation) working on any humanoid rig (NovaCap, Mixamo, Rigify, UE5)
  - Non-destructive automatic Backup Action + 1-click Restore Original (re-runs always
    solve fresh from the untouched original animation — zero drift accumulation!)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .markers import (
    ensure_object_in_view_layer,
    get_world_bbox,
    safe_deselect_all,
    safe_object_mode,
    unexclude_collection_in_view_layer,
)
from ..retarget.fcurves import _accumulate_basis_key, _iter_action_fcurves

# ---------------------------------------------------------------------------
# Constants & Universal Humanoid Bone Mapping
# ---------------------------------------------------------------------------
COL_PREVIEW_COLLECTION = "NovaCap_CollisionPreview"
COL_PREVIEW_PREFIX = "NC_ColPreview_"
BACKUP_ACTION_PROP = "novacap_bodycol_backup_action"

# Universal bone-name candidate tables (NovaCap, Mixamo, Rigify, UE5, ARP)
_BONE_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "Hips": ("Hips", "pelvis", "hips", "DEF-spine", "mixamorig:Hips"),
    "Spine": ("Spine", "spine_01", "spine", "DEF-spine.001", "mixamorig:Spine"),
    "Spine1": ("Spine1", "spine_02", "DEF-spine.002", "mixamorig:Spine1"),
    "Spine2": ("Spine2", "chest", "spine_03", "DEF-spine.003", "mixamorig:Spine2"),
    "Spine3": ("Spine3", "upper_chest", "spine_04"),
    "Neck": ("Neck", "neck_01", "neck", "DEF-spine.004", "mixamorig:Neck"),
    "Head": ("Head", "head", "DEF-spine.006", "mixamorig:Head"),
    "LeftShoulder": ("LeftShoulder", "clavicle_l", "shoulder.L", "DEF-shoulder.L", "mixamorig:LeftShoulder"),
    "LeftArm": ("LeftArm", "upperarm_l", "upper_arm.L", "DEF-upper_arm.L", "mixamorig:LeftArm"),
    "LeftForeArm": ("LeftForeArm", "lowerarm_l", "forearm.L", "DEF-forearm.L", "mixamorig:LeftForeArm"),
    "LeftHand": ("LeftHand", "hand_l", "hand.L", "DEF-hand.L", "mixamorig:LeftHand"),
    "RightShoulder": ("RightShoulder", "clavicle_r", "shoulder.R", "DEF-shoulder.R", "mixamorig:RightShoulder"),
    "RightArm": ("RightArm", "upperarm_r", "upper_arm.R", "DEF-upper_arm.R", "mixamorig:RightArm"),
    "RightForeArm": ("RightForeArm", "lowerarm_r", "forearm.R", "DEF-forearm.R", "mixamorig:RightForeArm"),
    "RightHand": ("RightHand", "hand_r", "hand.R", "DEF-hand.R", "mixamorig:RightHand"),
    "LeftUpLeg": ("LeftUpLeg", "thigh_l", "thigh.L", "DEF-thigh.L", "mixamorig:LeftUpLeg"),
    "LeftLeg": ("LeftLeg", "calf_l", "shin.L", "DEF-shin.L", "mixamorig:LeftLeg"),
    "LeftFoot": ("LeftFoot", "foot_l", "foot.L", "DEF-foot.L", "mixamorig:LeftFoot"),
    "LeftToe": ("LeftToe", "LeftToeBase", "ball_l", "toe.L", "DEF-toe.L", "mixamorig:LeftToeBase"),
    "RightUpLeg": ("RightUpLeg", "thigh_r", "thigh.R", "DEF-thigh.R", "mixamorig:RightUpLeg"),
    "RightLeg": ("RightLeg", "calf_r", "shin.R", "DEF-shin.R", "mixamorig:RightLeg"),
    "RightFoot": ("RightFoot", "foot_r", "foot.R", "DEF-foot.R", "mixamorig:RightFoot"),
    "RightToe": ("RightToe", "RightToeBase", "ball_r", "toe.R", "DEF-toe.R", "mixamorig:RightToeBase"),
}


def _find_bone(arm_obj: bpy.types.Object, key: str) -> Optional[str]:
    bones = arm_obj.data.bones
    cands = _BONE_CANDIDATES.get(key, (key,))
    for c in cands:
        if c in bones:
            return c
    lower_map = {b.name.split(":")[-1].lower(): b.name for b in bones}
    for c in cands:
        hit = lower_map.get(c.split(":")[-1].lower())
        if hit:
            return hit
    return None


def discover_collision_rig(arm_obj: Optional[bpy.types.Object]) -> Dict[str, str]:
    """Map canonical humanoid body/limb keys to actual bone names on `arm_obj`."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return {}
    out: Dict[str, str] = {}
    for key in _BONE_CANDIDATES:
        found = _find_bone(arm_obj, key)
        if found:
            out[key] = found
    return out


def resolve_collision_targets(context) -> Tuple[Optional[bpy.types.Object], Optional[bpy.types.Object]]:
    """Resolve target Armature & Body Mesh (standalone overrides -> AutoRig fallback -> viewport selection)."""
    scene = context.scene
    props = scene.novacap_autorig

    arm = getattr(props, "bodycol_rig", None)
    if arm is None or arm.type != "ARMATURE" or arm.name not in scene.objects:
        arm = props.generated_rig
    if arm is None or arm.type != "ARMATURE" or arm.name not in scene.objects:
        act = context.active_object
        if act is not None and act.type == "ARMATURE":
            arm = act
        else:
            arm = next((o for o in scene.objects if o.type == "ARMATURE" and o.visible_get()), None)

    body = getattr(props, "bodycol_body_mesh", None)
    if body is None or body.type != "MESH" or body.name not in scene.objects:
        body = props.body_mesh
    if body is None or body.type != "MESH" or body.name not in scene.objects:
        # Try finding main mesh bound to `arm`
        if arm is not None:
            cands = [
                o for o in scene.objects
                if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)
            ]
            if cands:
                # Prefer mesh named body/skin, else largest non-hair mesh
                named = [o for o in cands if any(k in o.name.lower() for k in ("body", "skin", "base"))]
                body = named[0] if named else max(cands, key=lambda o: len(o.data.vertices))
    return arm, body


# ---------------------------------------------------------------------------
# Geometric Primitives: Anisotropic Ellipsoids & Segment-to-Segment Capsules
# ---------------------------------------------------------------------------
def _closest_pts_segments(
    p1: Vector, q1: Vector, p2: Vector, q2: Vector
) -> Tuple[Vector, Vector, float, float, float]:
    """Exact closed-form closest points between segment (p1,q1) and segment (p2,q2)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1.dot(d1)
    e = d2.dot(d2)
    f = d2.dot(r)
    eps = 1e-10

    if a <= eps and e <= eps:
        return p1.copy(), p2.copy(), 0.0, 0.0, (p1 - p2).length
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / max(e, eps)))
    else:
        c = d1.dot(r)
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / max(a, eps)))
        else:
            b = d1.dot(d2)
            denom = a * e - b * b
            if denom > eps:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))

    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return c1, c2, s, t, (c1 - c2).length


def _eval_ellipsoid_push(
    pt_w: Vector,
    bone_mw: Matrix,
    bone_mw_inv: Matrix,
    center_l: Vector,
    radii: Tuple[float, float, float],
    probe_r: float,
    margin: float,
    side_bias_w: Optional[Vector] = None,
) -> Optional[Tuple[Vector, float]]:
    """Evaluate exact smooth push-out vector for sphere `(pt_w, probe_r + margin)` vs bone-local ellipsoid.

    Returns `(push_vec_world, penetration_depth)` if colliding, else `None`.
    """
    ax = max(0.008, radii[0] + probe_r + margin)
    ay = max(0.008, radii[1] + probe_r + margin)
    az = max(0.008, radii[2] + probe_r + margin)

    q = (bone_mw_inv @ pt_w) - center_l
    nx = q.x / ax
    ny = q.y / ay
    nz = q.z / az
    k2 = nx * nx + ny * ny + nz * nz
    if k2 >= 1.0:
        return None

    k = math.sqrt(max(k2, 1e-10))
    # Smooth outward direction: ellipsoid gradient gives exact shortest surface escape!
    grad_l = Vector((nx / ax, ny / ay, nz / az))
    if grad_l.length > 1e-6:
        dir_l = grad_l.normalized()
    else:
        dir_l = Vector((1.0, 0.0, 0.0))

    # When inside (k < bias_k_max), blend in anatomical side preference so Right hands escape right & Left hands escape left!
    if side_bias_w is not None and k < 0.78:
        bias_l = (bone_mw_inv.to_3x3() @ side_bias_w)
        if bias_l.length > 1e-6:
            bias_l.normalize()
            b_w = max(0.0, min(0.85, (0.78 - k) / 0.65))
            dir_l = (dir_l * (1.0 - b_w) + bias_l * b_w)
            if dir_l.length > 1e-6:
                dir_l.normalize()
            else:
                dir_l = bias_l

    # Ray-intersect from q along dir_l to exact ellipsoid surface (k == 1.0)!
    # Solve ||(q + t * dir_l) / a||^2 = 1 -> A*t^2 + 2*B*t + C = 0
    dx, dy, dz = dir_l.x / ax, dir_l.y / ay, dir_l.z / az
    A = dx * dx + dy * dy + dz * dz
    B = nx * dx + ny * dy + nz * dz
    C = k2 - 1.0
    disc = max(0.0, B * B - A * C)
    t_hit = (-B + math.sqrt(disc)) / max(A, 1e-10)
    if t_hit <= 1e-6:
        return None

    push_l = dir_l * t_hit
    push_w = bone_mw.to_3x3() @ push_l
    pen_depth = push_w.length
    if pen_depth <= 1e-5:
        return None
    return push_w, pen_depth


# ---------------------------------------------------------------------------
# Auto-Measured Rest-Pose Character Colliders (Adapts to Big Stylized Heads!)
# ---------------------------------------------------------------------------
def build_body_colliders(
    context,
    arm_obj: bpy.types.Object,
    body_obj: Optional[bpy.types.Object],
    props=None,
) -> Dict[str, dict]:
    """Measure exact character bone-local ellipsoids & limb radii from real mesh geometry in REST pose."""
    if props is None:
        props = context.scene.novacap_autorig
    bmap = discover_collision_rig(arm_obj)
    if not bmap:
        return {}

    include_hair = bool(getattr(props, "bodycol_include_hair", True))
    head_pad = float(getattr(props, "bodycol_head_pad", 0.020))

    saved_pose = arm_obj.data.pose_position
    arm_obj.data.pose_position = "REST"
    try:
        context.view_layer.update()
        amw = arm_obj.matrix_world.copy()

        # Estimate character scale H
        if body_obj is not None and body_obj.type == "MESH" and len(body_obj.data.vertices) >= 16:
            b_min, b_max = get_world_bbox(body_obj)
            H = max(0.30, b_max.z - b_min.z)
        else:
            zs = [(amw @ b.head_local).z for b in arm_obj.data.bones] + [(amw @ b.tail_local).z for b in arm_obj.data.bones]
            H = max(0.30, max(zs) - min(zs))
        char_scale = max(0.45, min(2.0, H / 1.65))

        # Collect rest world vertices + vertex group lookup for body_obj
        body_wco = None
        body_vg_idx: Dict[str, int] = {}
        body_v_weights: Dict[int, List[int]] = {}
        if body_obj is not None and body_obj.type == "MESH" and len(body_obj.data.vertices) >= 16:
            me = body_obj.data
            n_v = len(me.vertices)
            co = np.empty(n_v * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(n_v, 3)
            bmw = np.array(body_obj.matrix_world, dtype=np.float32)
            body_wco = co @ bmw[:3, :3].T + bmw[:3, 3]
            body_vg_idx = {g.name: g.index for g in body_obj.vertex_groups}
            # Include Head + all non-Hair facial descendant bones (Jaw, Cheek, Lip, Nose, Brow, Lid, Chin)
            # so Head ellipsoid captures the ENTIRE stylized face, cheeks & chin, not just the back scalp!
            head_family_vgs: Set[int] = set()
            head_bn = bmap.get("Head")
            if head_bn and head_bn in arm_obj.data.bones:
                def _is_head_desc(bn_obj) -> bool:
                    cur = bn_obj
                    while cur is not None:
                        if cur.name == head_bn:
                            return True
                        cur = cur.parent
                    return False
                for bo in arm_obj.data.bones:
                    if not bo.name.startswith("Hair_") and _is_head_desc(bo):
                        if bo.name in body_vg_idx:
                            head_family_vgs.add(body_vg_idx[bo.name])

            target_vg_indices = {body_vg_idx[bn] for bn in bmap.values() if bn in body_vg_idx} | head_family_vgs
            if target_vg_indices:
                for vi, v in enumerate(me.vertices):
                    for g in v.groups:
                        if g.group in target_vg_indices and g.weight >= 0.25:
                            body_v_weights.setdefault(g.group, []).append(vi)

        # Optional Hair vertices (to gently expand Head collider to include puffy hair envelope!)
        hair_wco = None
        if include_hair:
            from .hair_rig import get_assigned_hair_objects
            h_objs = list(get_assigned_hair_objects(props, context.scene))
            if not h_objs:
                h_objs = [
                    o for o in context.scene.objects
                    if o.type == "MESH" and o != body_obj and o.visible_get()
                    and any(k in o.name.lower() for k in ("hair", "bang", "ponytail", "braid"))
                    and len(o.data.vertices) >= 24
                ]
            h_pts_list = []
            for ho in h_objs:
                me_h = ho.data
                nh = len(me_h.vertices)
                if nh == 0:
                    continue
                step = max(1, nh // 2500)
                coh = np.empty(nh * 3, dtype=np.float32)
                me_h.vertices.foreach_get("co", coh)
                coh = coh.reshape(nh, 3)[::step]
                hmw = np.array(ho.matrix_world, dtype=np.float32)
                h_pts_list.append(coh @ hmw[:3, :3].T + hmw[:3, 3])
            if h_pts_list:
                hair_wco = np.concatenate(h_pts_list, axis=0)

        def _bone_local_pts(bname: str, z_pad_lo: float = 0.0, z_pad_hi: float = 0.0, max_r_frac: float = 0.25, extra_vgs: Optional[Set[int]] = None) -> Optional[np.ndarray]:
            if body_wco is None:
                return None
            b = arm_obj.data.bones[bname]
            bm_w = amw @ b.matrix_local
            bm_inv = np.array(bm_w.inverted(), dtype=np.float32)
            idx_set: List[int] = []
            if extra_vgs:
                seen_v: Set[int] = set()
                for vgi in extra_vgs:
                    for vi in body_v_weights.get(vgi, ()):
                        if vi not in seen_v:
                            seen_v.add(vi)
                            idx_set.append(vi)
            else:
                vgi = body_vg_idx.get(bname)
                if vgi is not None and vgi in body_v_weights:
                    idx_set = body_v_weights[vgi]
            if len(idx_set) >= 12:
                pts_w = body_wco[idx_set]
                pts_l = pts_w @ bm_inv[:3, :3].T + bm_inv[:3, 3]
                return pts_l
            # Spatial cylinder fallback along bone +Y (0..b.length)
            pts_l = body_wco @ bm_inv[:3, :3].T + bm_inv[:3, 3]
            blen = max(0.02, b.length)
            r_lim = max_r_frac * H
            rad_xz = np.sqrt(pts_l[:, 0] ** 2 + pts_l[:, 2] ** 2)
            mask = (pts_l[:, 1] >= -z_pad_lo) & (pts_l[:, 1] <= blen + z_pad_hi) & (rad_xz <= r_lim)
            if int(np.sum(mask)) >= 10:
                return pts_l[mask]
            return None

        colliders: Dict[str, dict] = {"_meta": {"H": H, "char_scale": char_scale, "bmap": bmap}}

        # --- 1. Axial Ellipsoids: Head, Neck, Spine3, Spine2 (Chest), Spine1, Spine, Hips ---
        axial_defaults: Dict[str, Tuple[float, float, float, float]] = {
            # key -> (default_rx, default_ry_frac_of_len, default_rz, max_r_frac_H)
            "Head": (0.088 * char_scale, 0.58, 0.095 * char_scale, 0.16),
            "Neck": (0.044 * char_scale, 0.55, 0.044 * char_scale, 0.07),
            "Spine3": (0.115 * char_scale, 0.65, 0.090 * char_scale, 0.14),
            "Spine2": (0.120 * char_scale, 0.65, 0.095 * char_scale, 0.14),
            "Spine1": (0.105 * char_scale, 0.65, 0.085 * char_scale, 0.13),
            "Spine": (0.105 * char_scale, 0.65, 0.085 * char_scale, 0.13),
            "Hips": (0.130 * char_scale, 0.72, 0.095 * char_scale, 0.15),
        }

        for key, (def_rx, def_ry_f, def_rz, max_rf) in axial_defaults.items():
            bname = bmap.get(key)
            if not bname:
                continue
            b = arm_obj.data.bones[bname]
            blen = max(0.03, b.length)
            bm_w = amw @ b.matrix_local
            pts_l = _bone_local_pts(
                bname,
                z_pad_lo=0.02 * char_scale,
                z_pad_hi=0.04 * char_scale,
                max_r_frac=max_rf,
                extra_vgs=(head_family_vgs if (key == "Head" and body_wco is not None and head_family_vgs) else None),
            )

            if pts_l is not None and len(pts_l) >= 12:
                pct_hi = 96.0 if key == "Head" else 92.0
                pct_lo = 4.0 if key == "Head" else 8.0
                lo_v = np.percentile(pts_l, pct_lo, axis=0)
                hi_v = np.percentile(pts_l, pct_hi, axis=0)
                c_l = Vector((
                    float(0.5 * (lo_v[0] + hi_v[0])),
                    float(0.5 * (lo_v[1] + hi_v[1])),
                    float(0.5 * (lo_v[2] + hi_v[2])),
                ))
                rx = max(0.020 * char_scale, float(0.5 * (hi_v[0] - lo_v[0])))
                ry = max(0.020 * char_scale, float(0.5 * (hi_v[1] - lo_v[1])))
                rz = max(0.020 * char_scale, float(0.5 * (hi_v[2] - lo_v[2])))

                # For Head: optionally expand smoothly to cover hair crown/cheeks (using head_pad)
                if key == "Head":
                    if hair_wco is not None and len(hair_wco) >= 16:
                        bm_inv = np.array(bm_w.inverted(), dtype=np.float32)
                        hl = hair_wco @ bm_inv[:3, :3].T + bm_inv[:3, 3]
                        # Only include upper/side hair around the skull (not long hair hanging down back!)
                        near_skull = (hl[:, 1] >= c_l.y - ry * 1.05) & (hl[:, 1] <= c_l.y + ry * 1.45) & (np.abs(hl[:, 0] - c_l.x) <= rx * 1.75) & (np.abs(hl[:, 2] - c_l.z) <= rz * 1.75)
                        if int(np.sum(near_skull)) >= 12:
                            h_lo = np.percentile(hl[near_skull], 8, axis=0)
                            h_hi = np.percentile(hl[near_skull], 92, axis=0)
                            h_rx = float(0.5 * (h_hi[0] - h_lo[0]))
                            h_ry = float(0.5 * (h_hi[1] - h_lo[1]))
                            h_rz = float(0.5 * (h_hi[2] - h_lo[2]))
                            # Blend conservatively so loose flyaways don't over-inflate the head bubble
                            rx = max(rx, min(rx + 0.045 * char_scale, 0.55 * rx + 0.45 * h_rx))
                            ry = max(ry, min(ry + 0.040 * char_scale, 0.60 * ry + 0.40 * h_ry))
                            rz = max(rz, min(rz + 0.040 * char_scale, 0.55 * rz + 0.45 * h_rz))
                    rx += head_pad * char_scale
                    ry += head_pad * 0.75 * char_scale
                    rz += head_pad * char_scale
                elif key in ("Spine3", "Spine2", "Spine1", "Spine"):
                    # Keep torso width slightly inside shoulder sockets so hanging arms in rest pose never falsely trigger!
                    rx = min(rx, 0.095 * H)
            else:
                c_l = Vector((0.0, 0.5 * blen, 0.0))
                rx = def_rx + (head_pad * char_scale if key == "Head" else 0.0)
                ry = max(0.025 * char_scale, def_ry_f * blen) + (head_pad * 0.75 * char_scale if key == "Head" else 0.0)
                rz = def_rz + (head_pad * char_scale if key == "Head" else 0.0)

            colliders[key] = {
                "kind": "ELLIPSOID",
                "bone": bname,
                "center_l": c_l,
                "radii": (float(rx), float(ry), float(rz)),
            }

        # --- 2. Limb Capsule Radii (Arms, Forearms, Hands, Thighs, Shins, Feet) ---
        limb_defaults: Dict[str, Tuple[float, float]] = {
            # key -> (default_radius, max_r_frac_H)
            "LeftArm": (0.036 * char_scale, 0.06),
            "RightArm": (0.036 * char_scale, 0.06),
            "LeftForeArm": (0.028 * char_scale, 0.05),
            "RightForeArm": (0.028 * char_scale, 0.05),
            "LeftHand": (0.024 * char_scale, 0.05),
            "RightHand": (0.024 * char_scale, 0.05),
            "LeftUpLeg": (0.062 * char_scale, 0.08),
            "RightUpLeg": (0.062 * char_scale, 0.08),
            "LeftLeg": (0.042 * char_scale, 0.06),
            "RightLeg": (0.042 * char_scale, 0.06),
            "LeftFoot": (0.034 * char_scale, 0.06),
            "RightFoot": (0.034 * char_scale, 0.06),
        }

        for key, (def_r, max_rf) in limb_defaults.items():
            bname = bmap.get(key)
            if not bname:
                continue
            b = arm_obj.data.bones[bname]
            blen = max(0.02, b.length)
            pts_l = _bone_local_pts(bname, z_pad_lo=0.0, z_pad_hi=0.01 * char_scale, max_r_frac=max_rf)
            if pts_l is not None and len(pts_l) >= 10:
                rad_xz = np.sqrt(pts_l[:, 0] ** 2 + pts_l[:, 2] ** 2)
                # Use 70th percentile radial thickness (tight snug fit, ignores flare/cuffs)
                r_meas = float(np.percentile(rad_xz, 70))
                r_val = max(0.014 * char_scale, min(def_r * 1.65, r_meas))
            else:
                r_val = def_r

            # Measure exact hand span (wrist -> fingertips) if finger bones exist!
            tip_len = blen
            if "Hand" in key:
                side_pre = "Left" if key.startswith("Left") else "Right"
                bm_inv_w = (amw @ b.matrix_local).inverted()
                max_y = blen
                for fb in arm_obj.data.bones:
                    fn_l = fb.name.lower()
                    if (side_pre.lower() in fn_l or (f".{side_pre[0].lower()}" in fn_l)) and any(
                        fk in fn_l for fk in ("middle", "index", "ring", "finger")
                    ):
                        ty = (bm_inv_w @ (amw @ fb.tail_local)).y
                        if ty > max_y:
                            max_y = ty
                tip_len = max(blen, min(0.24 * char_scale, max_y))

            colliders[key] = {
                "kind": "CAPSULE",
                "bone": bname,
                "radius": float(r_val),
                "length": float(blen),
                "tip_len": float(tip_len),
            }

        # Ensure left/right limb radii stay cleanly symmetric
        for base in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot"):
            kl, kr = f"Left{base}", f"Right{base}"
            if kl in colliders and kr in colliders:
                avg_r = 0.5 * (colliders[kl]["radius"] + colliders[kr]["radius"])
                colliders[kl]["radius"] = avg_r
                colliders[kr]["radius"] = avg_r

        # Safety-clamp torso radii against actual REST arm clearance so neutral A-pose/T-pose has 0 false hits!
        if "LeftForeArm" in colliders and "RightForeArm" in colliders:
            l_el = amw @ arm_obj.data.bones[bmap["LeftForeArm"]].head_local
            r_el = amw @ arm_obj.data.bones[bmap["RightForeArm"]].head_local
            el_half_span = 0.5 * abs(l_el.x - r_el.x)
            for tkey in ("Spine3", "Spine2", "Spine1", "Spine", "Hips"):
                if tkey in colliders:
                    rx, ry, rz = colliders[tkey]["radii"]
                    max_safe_rx = max(0.03 * char_scale, el_half_span - colliders["LeftForeArm"]["radius"] - 0.015 * char_scale)
                    colliders[tkey]["radii"] = (min(rx, max_safe_rx), ry, rz)

        # Safety-clamp leg capsule radii against actual REST leg spacing so neutral standing pose has 0 false hits!
        if "LeftLeg" in colliders and "RightLeg" in colliders:
            l_kn = amw @ arm_obj.data.bones[bmap["LeftLeg"]].head_local
            r_kn = amw @ arm_obj.data.bones[bmap["RightLeg"]].head_local
            kn_gap = (l_kn - r_kn).length
            max_leg_r = max(0.016 * char_scale, 0.44 * kn_gap)
            for lk in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"):
                if lk in colliders:
                    colliders[lk]["radius"] = min(colliders[lk]["radius"], max_leg_r)

        return colliders
    finally:
        arm_obj.data.pose_position = saved_pose
        try:
            context.view_layer.update()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Live 3D Viewport Collider Preview (Wireframe / Translucent Bubbles)
# ---------------------------------------------------------------------------
def clear_collider_preview() -> int:
    removed = 0
    for obj in list(bpy.data.objects):
        if obj.get("novacap_col_preview") or obj.name.startswith(COL_PREVIEW_PREFIX):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0 and isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            removed += 1
    col = bpy.data.collections.get(COL_PREVIEW_COLLECTION)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)
    return removed


def has_collider_preview(scene: Optional[bpy.types.Scene] = None) -> bool:
    sc = scene or getattr(bpy.context, "scene", None)
    if sc is None:
        return False
    return any(o.get("novacap_col_preview") or o.name.startswith(COL_PREVIEW_PREFIX) for o in sc.objects)


def build_collider_preview(
    context,
    arm_obj: bpy.types.Object,
    colliders: Dict[str, dict],
) -> int:
    """Spawn bone-parented wireframe preview shapes for every measured collider (hidden from render)."""
    clear_collider_preview()
    if not colliders or arm_obj is None:
        return 0
    scene = context.scene
    col = bpy.data.collections.get(COL_PREVIEW_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COL_PREVIEW_COLLECTION)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    unexclude_collection_in_view_layer(context, col)
    col.hide_render = True

    saved_pose = arm_obj.data.pose_position
    arm_obj.data.pose_position = "REST"
    context.view_layer.update()
    created = 0
    try:
        amw = arm_obj.matrix_world.copy()
        for key, cd in colliders.items():
            if key.startswith("_"):
                continue
            bname = cd["bone"]
            b = arm_obj.data.bones.get(bname)
            if b is None:
                continue

            bm = bmesh.new()
            if cd["kind"] == "ELLIPSOID":
                bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1.0)
                rx, ry, rz = cd["radii"]
                c_l = cd["center_l"]
                for v in bm.verts:
                    v.co = Vector((v.co.x * rx + c_l.x, v.co.y * ry + c_l.y, v.co.z * rz + c_l.z))
                color = (0.15, 0.85, 1.0, 0.35) if key == "Head" else (0.25, 0.95, 0.55, 0.30)
            else:
                r = cd["radius"]
                ln = cd.get("tip_len", cd["length"])
                bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=r)
                for v in bm.verts:
                    if v.co.y > 0.0:
                        v.co.y += ln
                color = (1.0, 0.65, 0.15, 0.30)

            me = bpy.data.meshes.new(f"{COL_PREVIEW_PREFIX}{key}")
            bm.to_mesh(me)
            bm.free()

            obj = bpy.data.objects.new(f"{COL_PREVIEW_PREFIX}{key}", me)
            col.objects.link(obj)
            obj.display_type = "WIRE"
            obj.show_in_front = True
            obj.hide_render = True
            obj.hide_select = True
            obj.color = color
            obj["novacap_col_preview"] = True

            # Bone-parent strictly to the bone's head space (Blender bone parent anchors at bone tail!)
            bm_w = amw @ b.matrix_local
            tail_w = amw @ b.matrix_local @ Matrix.Translation((0.0, b.length, 0.0))
            obj.parent = arm_obj
            obj.parent_type = "BONE"
            obj.parent_bone = bname
            obj.matrix_parent_inverse = tail_w.inverted()
            obj.matrix_world = bm_w
            created += 1
    finally:
        arm_obj.data.pose_position = saved_pose
        context.view_layer.update()
    return created


# ---------------------------------------------------------------------------
# Action Backup / Restore & Range-Safe Slotted F-Curve Merge Writer
# ---------------------------------------------------------------------------
def _copy_fcurves_between_actions(arm_obj: bpy.types.Object, src_action: bpy.types.Action, dst_action: bpy.types.Action):
    """Ensure `arm_obj` cleanly adopts a fresh copy of `src_action` (works on Blender 4.x & 5.2 Slotted Actions!)."""
    dup = src_action.copy()
    dup.name = dst_action.name if dst_action else f"{src_action.name}_Copy"
    return dup


def ensure_backup_action(arm_obj: bpy.types.Object) -> Optional[bpy.types.Action]:
    """Ensure a clean untouched backup Action exists before modifying keyframes; return it."""
    if arm_obj is None or not arm_obj.animation_data or not arm_obj.animation_data.action:
        return None
    cur_act = arm_obj.animation_data.action
    bk_name = str(arm_obj.get(BACKUP_ACTION_PROP, "") or "")
    if bk_name:
        bk_act = bpy.data.actions.get(bk_name)
        if bk_act is not None:
            return bk_act

    bk = cur_act.copy()
    bk.name = f"{cur_act.name}_PreColBackup"
    bk.use_fake_user = True
    arm_obj[BACKUP_ACTION_PROP] = bk.name
    return bk


def restore_backup_action(context, arm_obj: bpy.types.Object) -> Tuple[bool, str]:
    """Restore the untouched pre-collision-fix Action onto `arm_obj`."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False, "No target Armature found."
    bk_name = str(arm_obj.get(BACKUP_ACTION_PROP, "") or "")
    bk_act = bpy.data.actions.get(bk_name) if bk_name else None
    if bk_act is None:
        return False, "No pre-collision backup Action stored on this rig yet."

    orig_act = arm_obj.animation_data.action if arm_obj.animation_data else None
    restored = bk_act.copy()
    if orig_act is not None:
        base_name = orig_act.name
        orig_act.name = f"{base_name}_OldCol"
        restored.name = base_name
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = restored
    # Re-bind Blender 5.x Action Slot if present
    slots = getattr(restored, "slots", None)
    if slots and len(slots) > 0:
        try:
            arm_obj.animation_data.action_slot = slots[0]
        except Exception:
            pass
    if orig_act is not None and orig_act.users == 0:
        try:
            bpy.data.actions.remove(orig_act)
        except Exception:
            pass
    # Reset limb pose bones cleanly so any bone that was keyed during collision fix (e.g. Clavicle/Hand)
    # but NOT keyed in the original backup action snaps back cleanly to rest!
    bmap_r = discover_collision_rig(arm_obj)
    for bn in bmap_r.values():
        pb = arm_obj.pose.bones.get(bn)
        if pb is not None:
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
    context.scene.frame_set(context.scene.frame_current)
    context.view_layer.update()
    return True, f"Restored untouched original animation from '{bk_act.name}'."


def _merge_write_keys_range(
    arm_obj: bpy.types.Object,
    key_accum: Dict[Tuple[str, int], List[float]],
    primed_channels: Set[Tuple[str, str]],
    f_start: int,
    f_end: int,
) -> int:
    """Write accumulated keyframes strictly within [f_start..f_end] while preserving all keys outside that range!"""
    if not key_accum:
        return 0

    for bone_name, channel_suffix in primed_channels:
        if bone_name in arm_obj.pose.bones:
            try:
                arm_obj.pose.bones[bone_name].keyframe_insert(channel_suffix, frame=f_start)
            except Exception:
                pass

    action = arm_obj.animation_data.action if arm_obj.animation_data else None
    if action is None:
        return 0

    fcurve_index = {(fc.data_path, fc.array_index): fc for fc in _iter_action_fcurves(action)}
    written = 0
    for (data_path, array_index), flat_new in key_accum.items():
        fc = fcurve_index.get((data_path, array_index))
        if fc is None or not flat_new:
            continue

        # Preserve any keyframes strictly outside [f_start, f_end]
        before_pairs: List[Tuple[float, float]] = []
        after_pairs: List[Tuple[float, float]] = []
        n_ex = len(fc.keyframe_points)
        if n_ex > 0:
            buf = np.empty(n_ex * 2, dtype=np.float64)
            fc.keyframe_points.foreach_get("co", buf)
            for k in range(0, len(buf), 2):
                fx, vy = float(buf[k]), float(buf[k + 1])
                if fx < f_start - 0.25:
                    before_pairs.append((fx, vy))
                elif fx > f_end + 0.25:
                    after_pairs.append((fx, vy))

        merged: List[float] = []
        for fx, vy in before_pairs:
            merged.extend((fx, vy))
        merged.extend(flat_new)
        for fx, vy in after_pairs:
            merged.extend((fx, vy))

        n_target = len(merged) // 2
        if n_target <= 0:
            continue
        if n_ex < n_target:
            fc.keyframe_points.add(n_target - n_ex)
        elif n_ex > n_target:
            for _ in range(n_ex - n_target):
                fc.keyframe_points.remove(fc.keyframe_points[-1], fast=True)
        fc.keyframe_points.foreach_set("co", merged)
        fc.update()
        written += 1
    return written


# ---------------------------------------------------------------------------
# Temporal Peak-Preserving Anticipation / Ease Smoothing
# ---------------------------------------------------------------------------
def _gaussian_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure NumPy edge-clamped 1D Gaussian filter along axis 0 for shape (T, D)."""
    n = arr.shape[0]
    if n < 3 or sigma <= 0.15:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (xs / sigma) ** 2)
    ker /= ker.sum()
    padded = np.pad(arr, ((rad, rad), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    for k, wk in enumerate(ker):
        out += wk * padded[k:k + n]
    return out


def _smooth_correction_offsets(raw: np.ndarray, smooth_frames: float) -> np.ndarray:
    """Peak-preserving smooth anticipation & ease curve for 3D push-out vectors (T, 3).

    Starts curving limbs smoothly around the body 4-6 frames BEFORE contact,
    NEVER shrinks peak clearance below the required push-out on colliding frames,
    and leaves frames far from any collision strictly (0, 0, 0)!
    """
    n = raw.shape[0]
    if n < 3 or smooth_frames <= 0.5:
        return raw.copy()
    mags = np.linalg.norm(raw, axis=1)
    if float(mags.max()) < 1e-6:
        return raw.copy()

    sigma = max(1.0, float(smooth_frames) * 0.55)
    # Step 1: Smooth Gaussian anticipation/ease envelope
    sm = _gaussian_1d(raw, sigma)

    # Step 2: Peak-preserving dominance on colliding frames (never dips back inside body!)
    # Project sm onto raw push direction; if sm falls short of raw magnitude, boost cleanly!
    out = sm.copy()
    hit_idx = np.nonzero(mags > 1e-5)[0]
    for t in hit_idx:
        r_vec = raw[t]
        r_len = mags[t]
        r_dir = r_vec / r_len
        proj = float(np.dot(out[t], r_dir))
        if proj < r_len:
            out[t] = out[t] + r_dir * (r_len - proj)

    # Step 3: One gentle C2 micro-polish (sigma=1.0) + final hard dominance floor so transitions are velvet-smooth
    out = _gaussian_1d(out, min(1.15, sigma * 0.45))
    for t in hit_idx:
        r_vec = raw[t]
        r_len = mags[t]
        r_dir = r_vec / r_len
        proj = float(np.dot(out[t], r_dir))
        if proj < r_len * 0.98:
            out[t] = out[t] + r_dir * (r_len - proj)

    # Clean tiny noise tail (< 0.15 mm) back to exact zero
    out_m = np.linalg.norm(out, axis=1)
    out[out_m < 1.5e-4] = 0.0
    return out


# ---------------------------------------------------------------------------
# Analytical 2-Bone IK Solver (Zero-Twist-Pop + Clavicle Assist + Hand Keep)
# ---------------------------------------------------------------------------
def _solve_two_bone_ik_world(
    p_root: Vector,
    p_mid_orig: Vector,
    p_end_orig: Vector,
    p_end_target: Vector,
    pole_offset: Vector,
    fallback_pole_w: Vector,
) -> Tuple[Vector, Vector]:
    """Exact Law-of-Cosines 2-bone IK returning `(p_mid_new, p_end_new)` in world space."""
    L1 = max(1e-4, (p_mid_orig - p_root).length)
    L2 = max(1e-4, (p_end_orig - p_mid_orig).length)

    vec = p_end_target - p_root
    dist = vec.length
    min_d = max(0.08 * (L1 + L2), abs(L1 - L2) + 1e-4)
    max_d = 0.996 * (L1 + L2)
    if dist < 1e-6:
        dir_u = (p_end_orig - p_root).normalized() if (p_end_orig - p_root).length > 1e-6 else Vector((0.0, 0.0, -1.0))
        d_clamped = min_d
    else:
        dir_u = vec / dist
        d_clamped = max(min_d, min(max_d, dist))

    cos_a = max(-1.0, min(1.0, (L1 * L1 + d_clamped * d_clamped - L2 * L2) / (2.0 * L1 * d_clamped)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Build smooth bend-plane pole orthogonal to root->target axis
    pole_raw = (p_mid_orig - p_root) + pole_offset
    pole_perp = pole_raw - dir_u * pole_raw.dot(dir_u)
    if pole_perp.length < 1e-4:
        fb = fallback_pole_w - dir_u * fallback_pole_w.dot(dir_u)
        if fb.length < 1e-4:
            fb = dir_u.orthogonal()
        pole_perp = fb
    pole_u = pole_perp.normalized()

    p_mid_new = p_root + dir_u * (L1 * cos_a) + pole_u * (L1 * sin_a)
    p_end_new = p_root + dir_u * d_clamped
    return p_mid_new, p_end_new


def _world_rot_to_basis_quat(
    bone: bpy.types.Bone,
    parent_pose_mw: Matrix,
    arm_mw: Matrix,
    desired_world_rot3: Matrix,
) -> Quaternion:
    """Convert a desired world-space 3x3 bone orientation into exact Blender pose `matrix_basis` quaternion."""
    # In Blender:
    #   bone_world_rot = (parent_pose_mw @ rest_rel_mat).to_3x3() @ basis_rot
    # where rest_rel_mat = parent.matrix_local.inverted() @ bone.matrix_local (or bone.matrix_local if root).
    if bone.parent is not None:
        rest_rel = bone.parent.matrix_local.inverted() @ bone.matrix_local
        base_mw = parent_pose_mw @ rest_rel
    else:
        base_mw = arm_mw @ bone.matrix_local
    base_rot3 = base_mw.to_3x3().normalized()
    des_rot3 = desired_world_rot3.normalized()
    basis_rot3 = base_rot3.inverted() @ des_rot3
    q = basis_rot3.to_quaternion()
    q.normalize()
    return q


# ---------------------------------------------------------------------------
# Frame-Level Penetration Evaluator (Shared by Scanner & Solver!)
# ---------------------------------------------------------------------------
def _evaluate_frame_penetrations(
    arm_obj: bpy.types.Object,
    colliders: Dict[str, dict],
    margin: float,
    check_head: bool,
    check_torso: bool,
    check_arm_arm: bool,
    check_leg_leg: bool,
    check_floor: bool,
    floor_z: float,
    override_arm_pts: Optional[Dict[str, Tuple[Vector, Vector, Vector, Vector]]] = None,
    override_leg_pts: Optional[Dict[str, Tuple[Vector, Vector, Vector]]] = None,
) -> dict:
    """Evaluate all enabled body self-collision pairs at the current pose.

    Returns dict with per-limb push vectors (`arm_wrist_push`, `arm_elbow_push`,
    `leg_ankle_push`, `leg_knee_push`), max penetration depth, and category hit counts.
    """
    bmap = colliders["_meta"]["bmap"]
    char_scale = colliders["_meta"]["char_scale"]
    amw = arm_obj.matrix_world
    pbs = arm_obj.pose.bones

    # Precompute world matrices of axial body colliders
    axial_mats: Dict[str, Tuple[Matrix, Matrix]] = {}
    for akey in ("Head", "Neck", "Spine3", "Spine2", "Spine1", "Spine", "Hips"):
        if akey in colliders:
            pb = pbs[colliders[akey]["bone"]]
            mw = amw @ pb.matrix
            axial_mats[akey] = (mw, mw.inverted())

    # Character anatomical right (+X in character hips space -> Left side of body) & forward (-Y)
    hips_b = bmap.get("Hips")
    if hips_b and hips_b in pbs:
        h_rot = (amw @ pbs[hips_b].matrix).to_3x3().normalized()
        char_left_w = (h_rot @ Vector((1.0, 0.0, 0.0))).normalized()
        char_fwd_w = (h_rot @ Vector((0.0, 0.0, 1.0))).normalized()
    else:
        char_left_w = Vector((1.0, 0.0, 0.0))
        char_fwd_w = Vector((0.0, -1.0, 0.0))

    arm_wrist_push = {"Left": Vector((0.0, 0.0, 0.0)), "Right": Vector((0.0, 0.0, 0.0))}
    arm_elbow_push = {"Left": Vector((0.0, 0.0, 0.0)), "Right": Vector((0.0, 0.0, 0.0))}
    leg_ankle_push = {"Left": Vector((0.0, 0.0, 0.0)), "Right": Vector((0.0, 0.0, 0.0))}
    leg_knee_push = {"Left": Vector((0.0, 0.0, 0.0)), "Right": Vector((0.0, 0.0, 0.0))}

    hits = {"head": 0, "torso": 0, "arms": 0, "legs": 0, "floor": 0}
    max_pen = 0.0

    # Gather arm & leg world points (or overridden candidate positions during iterative solve)
    arm_pts: Dict[str, Tuple[Vector, Vector, Vector, Vector]] = {}
    for side in ("Left", "Right"):
        if override_arm_pts and side in override_arm_pts:
            arm_pts[side] = override_arm_pts[side]
        elif f"{side}Arm" in bmap and f"{side}ForeArm" in bmap and f"{side}Hand" in bmap:
            p_sh = amw @ pbs[bmap[f"{side}Arm"]].head
            p_el = amw @ pbs[bmap[f"{side}ForeArm"]].head
            pb_h = pbs[bmap[f"{side}Hand"]]
            p_wr = amw @ pb_h.head
            tip_l = colliders[f"{side}Hand"]["tip_len"]
            h_dir = (amw @ pb_h.tail - p_wr)
            h_dir = h_dir.normalized() if h_dir.length > 1e-5 else Vector((0.0, 0.0, -1.0))
            p_tip = p_wr + h_dir * tip_l
            arm_pts[side] = (p_sh, p_el, p_wr, p_tip)

    leg_pts: Dict[str, Tuple[Vector, Vector, Vector]] = {}
    for side in ("Left", "Right"):
        if override_leg_pts and side in override_leg_pts:
            leg_pts[side] = override_leg_pts[side]
        elif f"{side}UpLeg" in bmap and f"{side}Leg" in bmap and f"{side}Foot" in bmap:
            p_hp = amw @ pbs[bmap[f"{side}UpLeg"]].head
            p_kn = amw @ pbs[bmap[f"{side}Leg"]].head
            p_an = amw @ pbs[bmap[f"{side}Foot"]].head
            leg_pts[side] = (p_hp, p_kn, p_an)

    # --- 1. Arms (Hands / Fingers / Forearms / Elbows) vs Head, Neck, Chest, Spine, Hips ---
    head_keys = ("Head", "Neck") if check_head else ()
    torso_keys = ("Spine3", "Spine2", "Spine1", "Spine", "Hips") if check_torso else ()
    active_axial = [k for k in (head_keys + torso_keys) if k in axial_mats]

    for side, (_p_sh, p_el, p_wr, p_tip) in arm_pts.items():
        r_fa = colliders[f"{side}ForeArm"]["radius"]
        r_ha = colliders[f"{side}Hand"]["radius"]
        side_sign = 1.0 if side == "Left" else -1.0
        bias_w = (char_left_w * side_sign * 0.85 + char_fwd_w * 0.25).normalized()

        # 5 sample probes along the arm: (world_pt, radius, wrist_weight, elbow_weight)
        p_fa_mid = p_el.lerp(p_wr, 0.52)
        p_palm = p_wr.lerp(p_tip, 0.50)
        probes = (
            (p_el, r_fa * 1.05, 0.15, 1.00),
            (p_fa_mid, r_fa, 0.65, 0.55),
            (p_wr, r_ha, 1.00, 0.15),
            (p_palm, r_ha * 0.95, 1.00, 0.05),
            (p_tip, r_ha * 0.80, 0.95, 0.0),
        )

        best_wr_push = Vector((0.0, 0.0, 0.0))
        best_el_push = Vector((0.0, 0.0, 0.0))

        for akey in active_axial:
            cd = colliders[akey]
            bmw, bmwi = axial_mats[akey]
            is_h = akey in ("Head", "Neck")
            # For Elbow vs Chest/Spine2: use slightly gentler margin so arms at rest don't flare outward
            eff_m = margin if is_h else margin * 0.80
            for pt_w, r_pr, w_wr, w_el in probes:
                if not is_h and w_el > 0.9 and akey == "Spine2":
                    # Elbow naturally sits close to upper ribcage; only push if truly intersecting!
                    eff_r = r_pr * 0.72
                else:
                    eff_r = r_pr
                res = _eval_ellipsoid_push(pt_w, bmw, bmwi, cd["center_l"], cd["radii"], eff_r, eff_m, side_bias_w=bias_w)
                if res is not None:
                    pv, pd = res
                    if pd > max_pen:
                        max_pen = pd
                    if is_h:
                        hits["head"] += 1
                    else:
                        hits["torso"] += 1
                    if w_wr > 0.0:
                        cand_w = pv * w_wr
                        if cand_w.length > best_wr_push.length:
                            best_wr_push = cand_w
                    if w_el > 0.0:
                        cand_e = pv * w_el
                        if cand_e.length > best_el_push.length:
                            best_el_push = cand_e

        # Also check Hand/ForeArm vs Thighs (prevents arms swinging straight through raised dancing thighs!)
        if check_torso:
            for lside, (p_hp, p_kn, _p_an) in leg_pts.items():
                r_th = colliders[f"{lside}UpLeg"]["radius"]
                c1, c2, s1, _s2, dist = _closest_pts_segments(p_el, p_tip, p_hp, p_kn)
                min_d = r_ha + r_th + margin * 0.65
                if dist < min_d:
                    pen = min_d - dist
                    nrm = (c1 - c2).normalized() if dist > 1e-5 else bias_w
                    pv = nrm * pen
                    if pen > max_pen:
                        max_pen = pen
                    hits["torso"] += 1
                    if pv.length > best_wr_push.length:
                        best_wr_push = pv * max(0.45, s1)
                    if s1 < 0.5 and (pv * (1.0 - s1)).length > best_el_push.length:
                        best_el_push = pv * (1.0 - s1)

        arm_wrist_push[side] += best_wr_push
        arm_elbow_push[side] += best_el_push

    # --- 2. Arm vs Arm (Left Forearm/Hand vs Right Forearm/Hand — Symmetric Split!) ---
    if check_arm_arm and "Left" in arm_pts and "Right" in arm_pts:
        _, l_el, l_wr, l_tip = arm_pts["Left"]
        _, r_el, r_wr, r_tip = arm_pts["Right"]
        r_l = colliders["LeftHand"]["radius"]
        r_r = colliders["RightHand"]["radius"]
        c_l, c_r, s_l, s_r, dist = _closest_pts_segments(l_el, l_tip, r_el, r_tip)
        min_d = r_l + r_r + margin * 0.55
        if dist < min_d:
            pen = min_d - dist
            nrm = (c_l - c_r).normalized() if dist > 1e-5 else char_left_w
            if pen > max_pen:
                max_pen = pen
            hits["arms"] += 1
            half_p = nrm * (0.52 * pen)
            arm_wrist_push["Left"] += half_p * max(0.4, s_l)
            arm_wrist_push["Right"] -= half_p * max(0.4, s_r)
            if s_l < 0.45:
                arm_elbow_push["Left"] += half_p * (1.0 - s_l)
            if s_r < 0.45:
                arm_elbow_push["Right"] -= half_p * (1.0 - s_r)

    # --- 3. Leg vs Leg (Left Thigh/Shin vs Right Thigh/Shin — Symmetric Separation!) ---
    if check_leg_leg and "Left" in leg_pts and "Right" in leg_pts:
        l_hp, l_kn, l_an = leg_pts["Left"]
        r_hp, r_kn, r_an = leg_pts["Right"]
        r_th = colliders["LeftUpLeg"]["radius"]
        r_sh = colliders["LeftLeg"]["radius"]

        # Check all 4 lower-limb segment pairs (thigh-thigh, thigh-shin, shin-thigh, shin-shin)
        seg_pairs = (
            (l_hp.lerp(l_kn, 0.30), l_kn, r_hp.lerp(r_kn, 0.30), r_kn, r_th * 0.90, r_th * 0.90, "thigh", "thigh"),
            (l_kn, l_an, r_kn, r_an, r_sh, r_sh, "shin", "shin"),
            (l_hp.lerp(l_kn, 0.30), l_kn, r_kn, r_an, r_th * 0.90, r_sh, "thigh", "shin"),
            (l_kn, l_an, r_hp.lerp(r_kn, 0.30), r_kn, r_sh, r_th * 0.90, "shin", "thigh"),
        )
        for la, lb, ra, rb, rl_r, rr_r, lk_t, rk_t in seg_pairs:
            c_l, c_r, s_l, s_r, dist = _closest_pts_segments(la, lb, ra, rb)
            min_d = rl_r + rr_r + margin * 0.50
            if dist < min_d:
                pen = min_d - dist
                nrm = (c_l - c_r).normalized() if dist > 1e-5 else char_left_w
                # Keep separation predominantly horizontal so legs don't sink through floor!
                nrm_h = Vector((nrm.x, nrm.y, nrm.z * 0.35))
                if nrm_h.length > 1e-5:
                    nrm = nrm_h.normalized()
                if pen > max_pen:
                    max_pen = pen
                hits["legs"] += 1
                half_p = nrm * (0.55 * pen)
                # Route thigh pushes to BOTH knee pole & ankle so nearly-straight crossed legs separate cleanly!
                if lk_t == "thigh":
                    leg_knee_push["Left"] += half_p * max(0.65, s_l)
                    leg_ankle_push["Left"] += half_p * max(0.55, 0.90 * s_l)
                else:
                    leg_ankle_push["Left"] += half_p * max(0.50, s_l)
                    leg_knee_push["Left"] += half_p * (1.0 - 0.55 * s_l)
                if rk_t == "thigh":
                    leg_knee_push["Right"] -= half_p * max(0.65, s_r)
                    leg_ankle_push["Right"] -= half_p * max(0.55, 0.90 * s_r)
                else:
                    leg_ankle_push["Right"] -= half_p * max(0.50, s_r)
                    leg_knee_push["Right"] -= half_p * (1.0 - 0.55 * s_r)

    # --- 4. Optional Floor Lock (Feet & Hands Z >= floor_z) ---
    if check_floor:
        for side, (_p_hp, _p_kn, p_an) in leg_pts.items():
            foot_r = colliders.get(f"{side}Foot", {}).get("radius", 0.03 * char_scale)
            min_z = floor_z + foot_r
            if p_an.z < min_z:
                pen = min_z - p_an.z
                leg_ankle_push[side].z += pen
                hits["floor"] += 1
                max_pen = max(max_pen, pen)
        for side, (_p_sh, _p_el, p_wr, p_tip) in arm_pts.items():
            hand_r = colliders.get(f"{side}Hand", {}).get("radius", 0.02 * char_scale)
            low_z = min(p_wr.z, p_tip.z)
            min_z = floor_z + hand_r
            if low_z < min_z:
                pen = min_z - low_z
                arm_wrist_push[side].z += pen
                hits["floor"] += 1
                max_pen = max(max_pen, pen)

    return {
        "arm_wrist_push": arm_wrist_push,
        "arm_elbow_push": arm_elbow_push,
        "leg_ankle_push": leg_ankle_push,
        "leg_knee_push": leg_knee_push,
        "hits": hits,
        "max_pen": max_pen,
    }


def _resolve_frame_range(context, arm_obj: bpy.types.Object, props) -> Tuple[int, int]:
    scene = context.scene
    if getattr(props, "bodycol_use_custom_range", False):
        f0 = int(props.bodycol_frame_start)
        f1 = max(f0, int(props.bodycol_frame_end))
        return f0, f1
    # Prefer active action keyframe range if present, bounded by scene range
    if arm_obj.animation_data and arm_obj.animation_data.action:
        fcs = list(_iter_action_fcurves(arm_obj.animation_data.action))
        xs = [kp.co.x for fc in fcs for kp in fc.keyframe_points]
        if xs:
            af0, af1 = int(round(min(xs))), int(round(max(xs)))
            if af1 > af0:
                return max(scene.frame_start, af0), min(scene.frame_end, af1) if scene.frame_end > scene.frame_start else af1
    return int(scene.frame_start), max(int(scene.frame_start), int(scene.frame_end))


# ---------------------------------------------------------------------------
# Fast Clip Scanner (Reports Exact Breakdown & Jumps to Worst Clip Frame!)
# ---------------------------------------------------------------------------
def scan_self_collisions(
    context,
    arm_obj: Optional[bpy.types.Object] = None,
    body_obj: Optional[bpy.types.Object] = None,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[bool, str, dict]:
    """Scan animation frames for body self-collisions without modifying any keyframes."""
    props = context.scene.novacap_autorig
    if arm_obj is None or body_obj is None:
        r_arm, r_body = resolve_collision_targets(context)
        arm_obj = arm_obj or r_arm
        body_obj = body_obj or r_body
    if arm_obj is None:
        return False, "Select or assign an Armature first.", {}

    colliders = build_body_colliders(context, arm_obj, body_obj, props=props)
    if not colliders:
        return False, f"Could not detect humanoid limb bones on '{arm_obj.name}'.", {}

    f0, f1 = _resolve_frame_range(context, arm_obj, props)
    if frame_start is not None:
        f0 = int(frame_start)
    if frame_end is not None:
        f1 = max(f0, int(frame_end))

    char_scale = colliders["_meta"]["char_scale"]
    margin = float(getattr(props, "bodycol_margin", 0.015)) * char_scale
    c_head = bool(getattr(props, "bodycol_head", True))
    c_torso = bool(getattr(props, "bodycol_torso", True))
    c_arms = bool(getattr(props, "bodycol_arms", True))
    c_legs = bool(getattr(props, "bodycol_legs", True))
    c_floor = bool(getattr(props, "bodycol_floor", False))
    floor_z = float(getattr(props, "bodycol_floor_z", 0.0))

    scene = context.scene
    orig_frame = scene.frame_current
    totals = {"head": 0, "torso": 0, "arms": 0, "legs": 0, "floor": 0}
    clip_frames = 0
    worst_frame = orig_frame
    worst_pen = 0.0

    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        context.view_layer.update()
        ev = _evaluate_frame_penetrations(
            arm_obj, colliders, margin, c_head, c_torso, c_arms, c_legs, c_floor, floor_z,
        )
        if ev["max_pen"] > 1e-4:
            clip_frames += 1
            for k in totals:
                if ev["hits"][k] > 0:
                    totals[k] += 1
            if ev["max_pen"] > worst_pen:
                worst_pen = ev["max_pen"]
                worst_frame = f

    # Jump to worst clip frame if any found so user immediately sees it!
    scene.frame_set(worst_frame if clip_frames > 0 else orig_frame)
    context.view_layer.update()

    stats = {
        "frames_scanned": f1 - f0 + 1,
        "clip_frames": clip_frames,
        "worst_frame": worst_frame,
        "worst_pen_cm": worst_pen * 100.0,
        "totals": totals,
    }
    if clip_frames == 0:
        msg = f"Clean! 0 self-collisions across frames {f0}-{f1}."
    else:
        parts = [f"{k.capitalize()}={v}" for k, v in totals.items() if v > 0]
        msg = (
            f"Found {clip_frames}/{f1 - f0 + 1} clipped frame(s) ({', '.join(parts)}; "
            f"worst {worst_pen * 100.0:.1f} cm at f={worst_frame})."
        )
    props.bodycol_last_scan = msg
    props.status_message = msg
    return True, msg, stats


# ---------------------------------------------------------------------------
# Main Film-Grade Self-Collision Solver & Keyframe Baker
# ---------------------------------------------------------------------------
def solve_and_bake_self_collisions(
    context,
    arm_obj: Optional[bpy.types.Object] = None,
    body_obj: Optional[bpy.types.Object] = None,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[bool, str, dict]:
    """Detect & smoothly resolve all body/limb self-collisions using 2-bone IK + peak-preserving temporal arcs."""
    scene = context.scene
    props = scene.novacap_autorig
    if arm_obj is None or body_obj is None:
        r_arm, r_body = resolve_collision_targets(context)
        arm_obj = arm_obj or r_arm
        body_obj = body_obj or r_body
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False, "Select or assign an animated Armature first.", {}
    if not arm_obj.animation_data or not arm_obj.animation_data.action:
        return False, f"Armature '{arm_obj.name}' has no active Action to clean.", {}

    colliders = build_body_colliders(context, arm_obj, body_obj, props=props)
    if not colliders:
        return False, f"Could not detect humanoid limb bones on '{arm_obj.name}'.", {}

    bmap = colliders["_meta"]["bmap"]
    char_scale = colliders["_meta"]["char_scale"]

    f0, f1 = _resolve_frame_range(context, arm_obj, props)
    if frame_start is not None:
        f0 = int(frame_start)
    if frame_end is not None:
        f1 = max(f0, int(frame_end))

    n_frames = f1 - f0 + 1
    if n_frames < 1:
        return False, "Invalid frame range.", {}

    # Non-destructive backup: always solve cleanly FROM the original backup if re-running!
    bk_name = str(arm_obj.get(BACKUP_ACTION_PROP, "") or "")
    bk_act = bpy.data.actions.get(bk_name) if bk_name else None
    if bk_act is not None:
        # Reset current action cleanly to backup before re-solving (prevents drift on repeated tweaks!)
        restore_backup_action(context, arm_obj)
    else:
        ensure_backup_action(arm_obj)

    margin = float(getattr(props, "bodycol_margin", 0.015)) * char_scale
    smooth_frames = float(getattr(props, "bodycol_smooth_frames", 5.0))
    c_head = bool(getattr(props, "bodycol_head", True))
    c_torso = bool(getattr(props, "bodycol_torso", True))
    c_arms = bool(getattr(props, "bodycol_arms", True))
    c_legs = bool(getattr(props, "bodycol_legs", True))
    c_floor = bool(getattr(props, "bodycol_floor", False))
    floor_z = float(getattr(props, "bodycol_floor_z", 0.0))
    use_clavicle = bool(getattr(props, "bodycol_clavicle_assist", True))
    keep_hand_orient = bool(getattr(props, "bodycol_keep_hand_orient", True))

    orig_frame = scene.frame_current
    frames = list(range(f0, f1 + 1))
    pbs = arm_obj.pose.bones

    # Check which limb chains actually exist on this rig
    arm_sides = [s for s in ("Left", "Right") if f"{s}Arm" in bmap and f"{s}ForeArm" in bmap and f"{s}Hand" in bmap]
    leg_sides = [s for s in ("Left", "Right") if f"{s}UpLeg" in bmap and f"{s}Leg" in bmap and f"{s}Foot" in bmap]

    # --- Pass 1: Sample original trajectory & iteratively compute exact raw collision-free offsets ---
    raw_arm_wr = {s: np.zeros((n_frames, 3), dtype=np.float64) for s in arm_sides}
    raw_arm_el = {s: np.zeros((n_frames, 3), dtype=np.float64) for s in arm_sides}
    raw_leg_an = {s: np.zeros((n_frames, 3), dtype=np.float64) for s in leg_sides}
    raw_leg_kn = {s: np.zeros((n_frames, 3), dtype=np.float64) for s in leg_sides}

    # Cache per-frame original pose data for fast Pass 3 exact IK bake!
    frame_cache: List[dict] = []
    pre_clip_frames = 0
    pre_worst_pen = 0.0

    for fi, f in enumerate(frames):
        scene.frame_set(f)
        context.view_layer.update()
        amw = arm_obj.matrix_world.copy()

        # Fallback anatomical poles in world space (backwards for elbows, forwards for knees)
        hips_b = bmap.get("Hips")
        if hips_b and hips_b in pbs:
            h_rot = (amw @ pbs[hips_b].matrix).to_3x3().normalized()
            fwd_w = (h_rot @ Vector((0.0, 0.0, 1.0))).normalized()
            left_w = (h_rot @ Vector((1.0, 0.0, 0.0))).normalized()
        else:
            fwd_w = Vector((0.0, -1.0, 0.0))
            left_w = Vector((1.0, 0.0, 0.0))

        # Capture original arm & leg world geometry + parent matrices
        arm_orig: Dict[str, dict] = {}
        cur_arm_pts: Dict[str, Tuple[Vector, Vector, Vector, Vector]] = {}
        for s in arm_sides:
            b_u, b_l, b_e = bmap[f"{s}Arm"], bmap[f"{s}ForeArm"], bmap[f"{s}Hand"]
            pb_u, pb_l, pb_e = pbs[b_u], pbs[b_l], pbs[b_e]
            p_sh = amw @ pb_u.head
            p_el = amw @ pb_l.head
            p_wr = amw @ pb_e.head
            tip_l = colliders[f"{s}Hand"]["tip_len"]
            h_dir = (amw @ pb_e.tail - p_wr)
            h_dir = h_dir.normalized() if h_dir.length > 1e-5 else Vector((0.0, 0.0, -1.0))
            p_tip = p_wr + h_dir * tip_l

            b_cl = bmap.get(f"{s}Shoulder")
            cl_data = None
            if b_cl and b_cl in pbs:
                pb_cl = pbs[b_cl]
                cl_par = amw @ pb_cl.parent.matrix if pb_cl.parent else amw
                cl_data = {
                    "bone": b_cl,
                    "head": amw @ pb_cl.head,
                    "tail": amw @ pb_cl.tail,
                    "rot_w": (amw @ pb_cl.matrix).to_3x3().normalized(),
                    "basis_q": pb_cl.matrix_basis.to_quaternion().copy(),
                    "parent_mw": cl_par.copy(),
                }

            u_par_mw = amw @ pb_u.parent.matrix if pb_u.parent else amw
            arm_orig[s] = {
                "p_sh": p_sh, "p_el": p_el, "p_wr": p_wr, "p_tip": p_tip,
                "h_dir": h_dir, "tip_l": tip_l,
                "u_rot_w": (amw @ pb_u.matrix).to_3x3().normalized(),
                "l_rot_w": (amw @ pb_l.matrix).to_3x3().normalized(),
                "e_rot_w": (amw @ pb_e.matrix).to_3x3().normalized(),
                "u_basis_q": pb_u.matrix_basis.to_quaternion().copy(),
                "l_basis_q": pb_l.matrix_basis.to_quaternion().copy(),
                "e_basis_q": pb_e.matrix_basis.to_quaternion().copy(),
                "u_parent_mw": u_par_mw.copy(),
                "clavicle": cl_data,
                "fb_pole": (-fwd_w * 0.7 + left_w * (0.5 if s == "Left" else -0.5)).normalized(),
            }
            cur_arm_pts[s] = (p_sh, p_el, p_wr, p_tip)

        leg_orig: Dict[str, dict] = {}
        cur_leg_pts: Dict[str, Tuple[Vector, Vector, Vector]] = {}
        for s in leg_sides:
            b_u, b_l, b_e = bmap[f"{s}UpLeg"], bmap[f"{s}Leg"], bmap[f"{s}Foot"]
            pb_u, pb_l, pb_e = pbs[b_u], pbs[b_l], pbs[b_e]
            p_hp = amw @ pb_u.head
            p_kn = amw @ pb_l.head
            p_an = amw @ pb_e.head
            u_par_mw = amw @ pb_u.parent.matrix if pb_u.parent else amw
            leg_orig[s] = {
                "p_hp": p_hp, "p_kn": p_kn, "p_an": p_an,
                "u_rot_w": (amw @ pb_u.matrix).to_3x3().normalized(),
                "l_rot_w": (amw @ pb_l.matrix).to_3x3().normalized(),
                "e_rot_w": (amw @ pb_e.matrix).to_3x3().normalized(),
                "u_basis_q": pb_u.matrix_basis.to_quaternion().copy(),
                "l_basis_q": pb_l.matrix_basis.to_quaternion().copy(),
                "e_basis_q": pb_e.matrix_basis.to_quaternion().copy(),
                "u_parent_mw": u_par_mw.copy(),
                "fb_pole": fwd_w.copy(),
            }
            cur_leg_pts[s] = (p_hp, p_kn, p_an)

        # Iterative Gauss-Seidel penetration resolution on this frame (6 micro-iterations)
        acc_wr = {s: Vector((0.0, 0.0, 0.0)) for s in arm_sides}
        acc_el = {s: Vector((0.0, 0.0, 0.0)) for s in arm_sides}
        acc_an = {s: Vector((0.0, 0.0, 0.0)) for s in leg_sides}
        acc_kn = {s: Vector((0.0, 0.0, 0.0)) for s in leg_sides}

        for it in range(6):
            ev = _evaluate_frame_penetrations(
                arm_obj, colliders, margin, c_head, c_torso, c_arms, c_legs, c_floor, floor_z,
                override_arm_pts=cur_arm_pts, override_leg_pts=cur_leg_pts,
            )
            if it == 0 and ev["max_pen"] > 1e-4:
                pre_clip_frames += 1
                if ev["max_pen"] > pre_worst_pen:
                    pre_worst_pen = ev["max_pen"]
            if ev["max_pen"] <= 5e-4:
                break

            step_g = 1.0 if it == 0 else 0.82
            for s in arm_sides:
                pw = ev["arm_wrist_push"][s] * step_g
                pe = ev["arm_elbow_push"][s] * step_g
                if pw.length > 1e-5 or pe.length > 1e-5:
                    acc_wr[s] += pw
                    acc_el[s] += pe
                    ao = arm_orig[s]
                    p_sh_eff = ao["p_sh"]
                    # Account for Clavicle assist reach during iterative solve too!
                    if use_clavicle and ao["clavicle"] is not None:
                        cl_i = ao["clavicle"]
                        L12 = (ao["p_el"] - p_sh_eff).length + (ao["p_wr"] - ao["p_el"]).length
                        tgt_w = ao["p_wr"] + acc_wr[s]
                        if (tgt_w - p_sh_eff).length > 0.90 * L12:
                            cl_v = cl_i["tail"] - cl_i["head"]
                            tv = tgt_w - cl_i["head"]
                            if cl_v.length > 1e-4 and tv.length > 1e-4:
                                qf = cl_v.normalized().rotation_difference(tv.normalized())
                                ang_c = min(math.radians(14.0), qf.angle * 0.42)
                                if ang_c > 1e-4 and qf.axis.length > 1e-5:
                                    p_sh_eff = cl_i["head"] + (Quaternion(qf.axis.normalized(), ang_c) @ cl_v)
                    p_el_n, p_wr_n = _solve_two_bone_ik_world(
                        p_sh_eff, ao["p_el"], ao["p_wr"],
                        ao["p_wr"] + acc_wr[s], acc_el[s], ao["fb_pole"],
                    )
                    # Update hand tip direction cleanly along rotated forearm
                    v_old = (ao["p_wr"] - ao["p_el"]).normalized()
                    v_new = (p_wr_n - p_el_n).normalized()
                    q_fa = v_old.rotation_difference(v_new)
                    h_dir_n = (q_fa @ ao["h_dir"]).normalized()
                    cur_arm_pts[s] = (p_sh_eff, p_el_n, p_wr_n, p_wr_n + h_dir_n * ao["tip_l"])

            for s in leg_sides:
                pa = ev["leg_ankle_push"][s] * step_g
                pk = ev["leg_knee_push"][s] * step_g
                if pa.length > 1e-5 or pk.length > 1e-5:
                    acc_an[s] += pa
                    acc_kn[s] += pk
                    lo = leg_orig[s]
                    p_kn_n, p_an_n = _solve_two_bone_ik_world(
                        lo["p_hp"], lo["p_kn"], lo["p_an"],
                        lo["p_an"] + acc_an[s], acc_kn[s], lo["fb_pole"],
                    )
                    cur_leg_pts[s] = (lo["p_hp"], p_kn_n, p_an_n)

        for s in arm_sides:
            raw_arm_wr[s][fi] = tuple(acc_wr[s])
            raw_arm_el[s][fi] = tuple(acc_el[s])
        for s in leg_sides:
            raw_leg_an[s][fi] = tuple(acc_an[s])
            raw_leg_kn[s][fi] = tuple(acc_kn[s])

        frame_cache.append({"amw": amw, "arms": arm_orig, "legs": leg_orig})

    if pre_clip_frames == 0:
        scene.frame_set(orig_frame)
        context.view_layer.update()
        msg = f"No self-collisions found across frames {f0}-{f1}. Animation left untouched."
        props.bodycol_last_scan = msg
        props.status_message = msg
        return True, msg, {"pre_clip_frames": 0, "post_clip_frames": 0, "modified_frames": 0}

    # --- Pass 2: Peak-Preserving Anticipation/Ease Temporal Smoothing ---
    sm_arm_wr = {s: _smooth_correction_offsets(raw_arm_wr[s], smooth_frames) for s in arm_sides}
    sm_arm_el = {s: _smooth_correction_offsets(raw_arm_el[s], smooth_frames) for s in arm_sides}
    sm_leg_an = {s: _smooth_correction_offsets(raw_leg_an[s], smooth_frames) for s in leg_sides}
    sm_leg_kn = {s: _smooth_correction_offsets(raw_leg_kn[s], smooth_frames) for s in leg_sides}

    # Check which sides actually received any non-zero correction
    active_arm_sides = [
        s for s in arm_sides
        if float(np.linalg.norm(sm_arm_wr[s], axis=1).max()) > 2e-4
        or float(np.linalg.norm(sm_arm_el[s], axis=1).max()) > 2e-4
    ]
    active_leg_sides = [
        s for s in leg_sides
        if float(np.linalg.norm(sm_leg_an[s], axis=1).max()) > 2e-4
        or float(np.linalg.norm(sm_leg_kn[s], axis=1).max()) > 2e-4
    ]

    # --- Pass 3: Exact Analytical 2-Bone IK + Clavicle Assist -> Keyframe Accumulator ---
    key_accum: Dict[Tuple[str, int], List[float]] = {}
    primed_channels: Set[Tuple[str, str]] = set()
    last_q: Dict[str, Quaternion] = {}
    last_e: Dict[str, object] = {}
    modified_frames = 0

    for fi, f in enumerate(frames):
        fc = frame_cache[fi]
        amw = fc["amw"]
        frame_touched = False

        # --- Arms ---
        for s in active_arm_sides:
            ao = fc["arms"][s]
            off_wr = Vector(sm_arm_wr[s][fi])
            off_el = Vector(sm_arm_el[s][fi])
            b_u, b_l, b_e = bmap[f"{s}Arm"], bmap[f"{s}ForeArm"], bmap[f"{s}Hand"]
            cl_info = ao["clavicle"]

            if off_wr.length <= 2e-4 and off_el.length <= 2e-4:
                q_u_new = ao["u_basis_q"]
                q_l_new = ao["l_basis_q"]
                q_e_new = ao["e_basis_q"]
                q_cl_new = cl_info["basis_q"] if cl_info else None
            else:
                frame_touched = True
                p_sh = ao["p_sh"].copy()
                p_wr_tgt = ao["p_wr"] + off_wr
                L1 = max(1e-4, (ao["p_el"] - ao["p_sh"]).length)
                L2 = max(1e-4, (ao["p_wr"] - ao["p_el"]).length)
                u_par_mw = ao["u_parent_mw"]
                q_cl_new = cl_info["basis_q"] if cl_info else None

                # Gentle optional Clavicle reach assist when target pushes near full arm reach (> 92%)
                if use_clavicle and cl_info is not None:
                    req_d = (p_wr_tgt - p_sh).length
                    if req_d > 0.90 * (L1 + L2):
                        cl_v = cl_info["tail"] - cl_info["head"]
                        tgt_v = p_wr_tgt - cl_info["head"]
                        if cl_v.length > 1e-4 and tgt_v.length > 1e-4:
                            q_full = cl_v.normalized().rotation_difference(tgt_v.normalized())
                            ang = min(math.radians(14.0), q_full.angle * 0.42)
                            if ang > 1e-4 and q_full.axis.length > 1e-5:
                                q_cl_delta = Quaternion(q_full.axis.normalized(), ang)
                                cl_rot_new = q_cl_delta.to_matrix() @ cl_info["rot_w"]
                                q_cl_new = _world_rot_to_basis_quat(
                                    arm_obj.data.bones[cl_info["bone"]],
                                    cl_info["parent_mw"], amw, cl_rot_new,
                                )
                                p_sh = cl_info["head"] + (q_cl_delta @ cl_v)
                                # Update upper-arm parent matrix with new clavicle orientation
                                u_par_mw = Matrix.Translation(cl_info["head"]) @ cl_rot_new.to_4x4()

                p_el_new, p_wr_new = _solve_two_bone_ik_world(
                    p_sh, ao["p_el"], ao["p_wr"], p_wr_tgt, off_el, ao["fb_pole"],
                )

                # Compute minimal-swing world rotations for Arm & ForeArm
                u_old = (ao["p_el"] - ao["p_sh"]).normalized()
                u_new = (p_el_new - p_sh).normalized()
                q_u_w = u_old.rotation_difference(u_new)
                u_rot_new = q_u_w.to_matrix() @ ao["u_rot_w"]

                v_old = (ao["p_wr"] - ao["p_el"]).normalized()
                v_carried = (q_u_w @ v_old).normalized()
                v_new = (p_wr_new - p_el_new).normalized()
                q_l_w = v_carried.rotation_difference(v_new)
                l_rot_new = q_l_w.to_matrix() @ (q_u_w.to_matrix() @ ao["l_rot_w"])

                # Hand orientation: softly preserve original pose on gentle pushes, fade out on big pushes
                # so fingertips never dip back into the head/chest!
                e_carried_rot = q_l_w.to_matrix() @ (q_u_w.to_matrix() @ ao["e_rot_w"])
                if keep_hand_orient:
                    q_car = e_carried_rot.to_quaternion()
                    q_orig = ao["e_rot_w"].to_quaternion()
                    q_diff = q_car.rotation_difference(q_orig)
                    # Dial back hand counter-rotation smoothly when push > 4cm (keeps fingers clear of skull/chest!)
                    hand_keep_w = max(0.15, 0.72 * (1.0 - min(1.0, off_wr.length / max(0.05, 0.14 * char_scale))))
                    blend_ang = min(math.radians(32.0), q_diff.angle * hand_keep_w)
                    if blend_ang > 1e-4 and q_diff.axis.length > 1e-5:
                        e_rot_new = (Quaternion(q_diff.axis.normalized(), blend_ang) @ q_car).to_matrix()
                    else:
                        e_rot_new = e_carried_rot
                else:
                    e_rot_new = e_carried_rot

                # Convert exact world orientations -> Blender pose basis quaternions
                q_u_new = _world_rot_to_basis_quat(arm_obj.data.bones[b_u], u_par_mw, amw, u_rot_new)
                u_pose_mw = Matrix.Translation(p_sh) @ u_rot_new.to_4x4()
                q_l_new = _world_rot_to_basis_quat(arm_obj.data.bones[b_l], u_pose_mw, amw, l_rot_new)
                l_pose_mw = Matrix.Translation(p_el_new) @ l_rot_new.to_4x4()
                q_e_new = _world_rot_to_basis_quat(arm_obj.data.bones[b_e], l_pose_mw, amw, e_rot_new)

            if use_clavicle and cl_info is not None and q_cl_new is not None:
                b_cl = cl_info["bone"]
                _accumulate_basis_key(
                    key_accum, primed_channels, f'pose.bones["{b_cl}"]', b_cl,
                    f, pbs[b_cl].rotation_mode, None, q_cl_new, last_q=last_q, last_e=last_e,
                )
            for bn, qv in ((b_u, q_u_new), (b_l, q_l_new), (b_e, q_e_new)):
                _accumulate_basis_key(
                    key_accum, primed_channels, f'pose.bones["{bn}"]', bn,
                    f, pbs[bn].rotation_mode, None, qv, last_q=last_q, last_e=last_e,
                )

        # --- Legs ---
        for s in active_leg_sides:
            lo = fc["legs"][s]
            off_an = Vector(sm_leg_an[s][fi])
            off_kn = Vector(sm_leg_kn[s][fi])
            b_u, b_l, b_e = bmap[f"{s}UpLeg"], bmap[f"{s}Leg"], bmap[f"{s}Foot"]

            if off_an.length <= 2e-4 and off_kn.length <= 2e-4:
                q_u_new = lo["u_basis_q"]
                q_l_new = lo["l_basis_q"]
                q_e_new = lo["e_basis_q"]
            else:
                frame_touched = True
                p_hp = lo["p_hp"]
                p_kn_new, p_an_new = _solve_two_bone_ik_world(
                    p_hp, lo["p_kn"], lo["p_an"], lo["p_an"] + off_an, off_kn, lo["fb_pole"],
                )
                u_old = (lo["p_kn"] - p_hp).normalized()
                u_new = (p_kn_new - p_hp).normalized()
                q_u_w = u_old.rotation_difference(u_new)
                u_rot_new = q_u_w.to_matrix() @ lo["u_rot_w"]

                v_old = (lo["p_an"] - lo["p_kn"]).normalized()
                v_carried = (q_u_w @ v_old).normalized()
                v_new = (p_an_new - p_kn_new).normalized()
                q_l_w = v_carried.rotation_difference(v_new)
                l_rot_new = q_l_w.to_matrix() @ (q_u_w.to_matrix() @ lo["l_rot_w"])

                # Preserve foot world orientation so planted feet stay level on floor!
                e_carried = q_l_w.to_matrix() @ (q_u_w.to_matrix() @ lo["e_rot_w"])
                q_car = e_carried.to_quaternion()
                q_orig = lo["e_rot_w"].to_quaternion()
                q_diff = q_car.rotation_difference(q_orig)
                blend_ang = min(math.radians(35.0), q_diff.angle * 0.85)
                if blend_ang > 1e-4 and q_diff.axis.length > 1e-5:
                    e_rot_new = (Quaternion(q_diff.axis.normalized(), blend_ang) @ q_car).to_matrix()
                else:
                    e_rot_new = e_carried

                q_u_new = _world_rot_to_basis_quat(arm_obj.data.bones[b_u], lo["u_parent_mw"], amw, u_rot_new)
                u_pose_mw = Matrix.Translation(p_hp) @ u_rot_new.to_4x4()
                q_l_new = _world_rot_to_basis_quat(arm_obj.data.bones[b_l], u_pose_mw, amw, l_rot_new)
                l_pose_mw = Matrix.Translation(p_kn_new) @ l_rot_new.to_4x4()
                q_e_new = _world_rot_to_basis_quat(arm_obj.data.bones[b_e], l_pose_mw, amw, e_rot_new)

            for bn, qv in ((b_u, q_u_new), (b_l, q_l_new), (b_e, q_e_new)):
                _accumulate_basis_key(
                    key_accum, primed_channels, f'pose.bones["{bn}"]', bn,
                    f, pbs[bn].rotation_mode, None, qv, last_q=last_q, last_e=last_e,
                )

        if frame_touched:
            modified_frames += 1

    # Write smoothed IK keyframes back strictly inside [f0..f1]!
    _merge_write_keys_range(arm_obj, key_accum, primed_channels, f0, f1)

    # --- Pass 4: Fast Post-Bake Verification Scan ---
    post_clip_frames = 0
    post_worst_pen = 0.0
    check_step = max(1, n_frames // 28)
    for f in range(f0, f1 + 1, check_step):
        scene.frame_set(f)
        context.view_layer.update()
        ev = _evaluate_frame_penetrations(
            arm_obj, colliders, margin * 0.85, c_head, c_torso, c_arms, c_legs, c_floor, floor_z,
        )
        if ev["max_pen"] > 0.002 * char_scale:
            post_clip_frames += 1
            if ev["max_pen"] > post_worst_pen:
                post_worst_pen = ev["max_pen"]

    scene.frame_set(orig_frame)
    context.view_layer.update()

    stats = {
        "frames_total": n_frames,
        "pre_clip_frames": pre_clip_frames,
        "pre_worst_pen_cm": pre_worst_pen * 100.0,
        "modified_frames": modified_frames,
        "post_clip_samples": post_clip_frames,
        "post_worst_pen_cm": post_worst_pen * 100.0,
    }
    msg = (
        f"Cleaned {pre_clip_frames} clipped frame(s) ({modified_frames} smoothed arc frames, f={f0}-{f1}) | "
        f"Max penetration: {pre_worst_pen * 100.0:.1f} cm -> {post_worst_pen * 100.0:.1f} cm. (Backup saved)"
    )
    props.bodycol_last_scan = msg
    props.status_message = msg
    return True, msg, stats


# ---------------------------------------------------------------------------
# Blender Operators (Dedicated External Feature Panel)
# ---------------------------------------------------------------------------
class NOVACAP_OT_bodycol_toggle_preview(bpy.types.Operator):
    bl_idname = "novacap.bodycol_toggle_preview"
    bl_label = "Preview Body Colliders"
    bl_description = "Show or hide live wireframe safety bubbles fitted to your character's real mesh proportions"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if has_collider_preview(context.scene):
            n = clear_collider_preview()
            self.report({"INFO"}, f"Hid {n} collider preview bubble(s).")
            return {"FINISHED"}
        arm, body = resolve_collision_targets(context)
        if arm is None:
            self.report({"ERROR"}, "Select or assign an Armature first.")
            return {"CANCELLED"}
        colliders = build_body_colliders(context, arm, body, props=context.scene.novacap_autorig)
        n = build_collider_preview(context, arm, colliders)
        self.report({"INFO"}, f"Showing {n} auto-fitted body collider preview bubble(s) on '{arm.name}'.")
        return {"FINISHED"}


class NOVACAP_OT_bodycol_clear_preview(bpy.types.Operator):
    bl_idname = "novacap.bodycol_clear_preview"
    bl_label = "Clear Collider Preview"
    bl_description = "Remove all temporary collider preview wireframe objects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        n = clear_collider_preview()
        self.report({"INFO"}, f"Removed {n} collider preview bubble(s).")
        return {"FINISHED"}


class NOVACAP_OT_bodycol_scan(bpy.types.Operator):
    bl_idname = "novacap.bodycol_scan"
    bl_label = "Scan Self-Collisions"
    bl_description = "Scan animation frames for hand/arm/leg penetrations and jump timeline to the worst frame"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _ = scan_self_collisions(context)
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_bodycol_fix(bpy.types.Operator):
    bl_idname = "novacap.bodycol_fix"
    bl_label = "Fix Self-Collisions"
    bl_description = "Resolve all hand/arm/torso/head/leg penetrations using smooth anticipation arcs & 2-bone IK (auto-saves backup Action)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _ = solve_and_bake_self_collisions(context)
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_bodycol_restore(bpy.types.Operator):
    bl_idname = "novacap.bodycol_restore"
    bl_label = "Restore Original"
    bl_description = "Revert immediately to the untouched pre-collision-fix backup animation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, _ = resolve_collision_targets(context)
        ok, msg = restore_backup_action(context, arm)
        if ok:
            context.scene.novacap_autorig.bodycol_last_scan = msg
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}
