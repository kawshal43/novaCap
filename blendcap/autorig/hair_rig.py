"""Nova Cap Smart Hair Rigger — Women's Hairstyle Bone Chains, Click-Draw Guides & Scalp-Locked Skinning.

Solves two major problems for rigged characters with hair (especially women's hairstyles):
  1. Scalp-Locked Hairline: Crown, scalp & forehead hairline vertices are locked 100% rigidly
     to `Head` so hair NEVER slips backward off the forehead during head turns or tilts.
  2. Dynamic Hair Bone Chains: Auto-fits multi-bone chains for Ponytails, Twin Tails / Pigtails,
     Long Flowing Hair, and Front Bangs — plus Auto-Rig Pro–style interactive 3D viewport
     click-to-draw custom hair chains — cleanly parented to `Head` in a dedicated `Hair` BoneCollection.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector

from .markers import (
    build_world_bvhtree,
    ensure_object_in_view_layer,
    get_marker_pos,
    get_world_bbox,
    safe_deselect_all,
    safe_object_mode,
    unexclude_collection_in_view_layer,
)

HAIR_GUIDE_COLLECTION = "NovaCap_Hair_Guides"
HAIR_GUIDE_PREFIX = "NC_HMKR_"
HAIR_BONE_PREFIX = "Hair_"

HAIR_KEYWORDS = (
    "hair", "bang", "pony", "pigtail", "twintail", "braid", "bun", "scalp",
    "wig", "double_high", "fringe", "lock", "strand", "curl", "tress", "updo",
    "bob_hair", "coiff", "dread", "afro", "mullet", "space_bun",
)

_NON_HAIR_KEYWORDS = (
    "body", "skin", "eye", "cornea", "teeth", "tooth", "tongue", "tear",
    "lash", "brow", "occlusion", "oem3d", "bra", "pant", "underwear", "shirt",
    "dress", "skirt", "shoe", "boot", "sock", "glove", "jacket", "coat", "hat",
    "glasses", "ring", "earring", "necklace",
)


# ---------------------------------------------------------------------------
# Hair Object List Helpers & Smart Auto-Detector
# ---------------------------------------------------------------------------
def get_assigned_hair_objects(props, scene: Optional[bpy.types.Scene] = None) -> List[bpy.types.Object]:
    """Return unique valid MESH/CURVES objects currently in props.hair_meshes (present in scene)."""
    seen: Set[int] = set()
    out: List[bpy.types.Object] = []
    sc = scene or getattr(bpy.context, "scene", None)
    for item in props.hair_meshes:
        o = item.mesh
        if o is None or o.type not in {"MESH", "CURVES"}:
            continue
        if sc is not None and o.name not in sc.objects:
            continue
        if o.name in bpy.data.objects and o.as_pointer() not in seen:
            seen.add(o.as_pointer())
            out.append(o)
    return out


def _add_hair_object_unique(props, obj: bpy.types.Object) -> bool:
    if obj is None or obj.type not in {"MESH", "CURVES"} or obj.name.startswith("WGT-"):
        return False
    for item in props.hair_meshes:
        if item.mesh == obj:
            return False
    item = props.hair_meshes.add()
    item.mesh = obj
    props.hair_meshes_index = len(props.hair_meshes) - 1
    return True


def auto_detect_hair_objects(context) -> List[bpy.types.Object]:
    """Auto-discover hair meshes (cards/ponytail/bangs/scalp) AND Blender CURVES hair objects."""
    props = context.scene.novacap_autorig
    body = props.body_mesh

    exclude = {body, props.tongue_mesh}
    if props.eye_mode == "COMBINED":
        exclude.add(props.eye_combined_mesh)
    elif props.eye_mode == "SEPARATE":
        exclude.add(props.eye_left_mesh)
        exclude.add(props.eye_right_mesh)
    if props.teeth_mode == "COMBINED":
        exclude.add(props.teeth_combined_mesh)
    elif props.teeth_mode == "SEPARATE":
        exclude.add(props.teeth_upper_mesh)
        exclude.add(props.teeth_lower_mesh)

    b_min = b_max = None
    head_z_lo = -1e9
    if body is not None and body.type == "MESH":
        b_min, b_max = get_world_bbox(body)
        H = max(0.2, b_max.z - b_min.z)
        head_z_lo = b_min.z + 0.50 * H

    found: List[bpy.types.Object] = []
    for obj in context.scene.objects:
        if obj in exclude or obj.name.startswith(("WGT-", "NC_")):
            continue
        if obj.type not in {"MESH", "CURVES"}:
            continue
        if obj.type == "MESH" and len(obj.data.vertices) < 16:
            continue
        nl = obj.name.lower()
        if any(bad in nl for bad in _NON_HAIR_KEYWORDS):
            continue

        # Spatial check against character head volume if body is assigned
        if b_min is not None and b_max is not None:
            mn, mx = get_world_bbox(obj)
            H = max(0.2, b_max.z - b_min.z)
            margin = 0.45 * H
            if (
                mx.x < b_min.x - margin or mn.x > b_max.x + margin
                or mx.y < b_min.y - margin or mn.y > b_max.y + margin
                or mx.z < head_z_lo
            ):
                continue

        is_kw = any(k in nl for k in HAIR_KEYWORDS)
        is_curves = obj.type == "CURVES"
        # Also detect top-of-head crown meshes even if generically named (e.g. "Female_01_Top")
        is_crown_mesh = False
        if not is_kw and obj.type == "MESH" and b_min is not None and b_max is not None:
            mn, mx = get_world_bbox(obj)
            H = max(0.2, b_max.z - b_min.z)
            if mx.z >= b_max.z - 0.05 * H and mn.z >= b_min.z + 0.55 * H and len(obj.data.vertices) >= 200:
                # Check material names for "hair" or "scalp"
                mat_names = " ".join(m.name.lower() for m in obj.data.materials if m)
                if any(k in mat_names for k in ("hair", "scalp", "bang", "pony", "strand")):
                    is_crown_mesh = True

        if is_kw or is_curves or is_crown_mesh:
            found.append(obj)

    props.hair_meshes.clear()
    for obj in found:
        _add_hair_object_unique(props, obj)
    return found


# ---------------------------------------------------------------------------
# Skull Ellipsoid Estimation & Hair Geometry Analysis
# ---------------------------------------------------------------------------
def _estimate_skull_ellipsoid(arm_obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    """Return (center, radii=(rx, ry, rz)) of the character's skull in world space."""
    amw = arm_obj.matrix_world
    bones = arm_obj.data.bones
    if "Head" in bones:
        h_head = amw @ bones["Head"].head_local
        h_tail = amw @ bones["Head"].tail_local
        head_len = max(0.14, (h_tail - h_head).length)
    else:
        h_head = Vector((0.0, 0.0, 1.40))
        h_tail = Vector((0.0, 0.0, 1.62))
        head_len = 0.22

    # Estimate skull width from IPD or head height
    rx = 0.36 * head_len
    if "LeftEye" in bones and "RightEye" in bones:
        ipd = abs((amw @ bones["LeftEye"].head_local).x - (amw @ bones["RightEye"].head_local).x)
        rx = max(rx, 1.15 * ipd)
    ry = 0.44 * head_len
    rz = 0.48 * head_len
    center = h_head.lerp(h_tail, 0.52)
    return center, Vector((rx, ry, rz))


def _collect_hair_world_points(hair_objs: Sequence[bpy.types.Object]) -> np.ndarray:
    """Gather all world-space vertices of MESH hair objects as an (N, 3) float32 array."""
    chunks: List[np.ndarray] = []
    for obj in hair_objs:
        if obj.type != "MESH" or len(obj.data.vertices) == 0:
            continue
        n = len(obj.data.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        mw = np.array(obj.matrix_world, dtype=np.float32)
        wco = co @ mw[:3, :3].T + mw[:3, 3]
        chunks.append(wco)
    if not chunks:
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def _trace_chain_polyline(
    cluster: np.ndarray,
    root_pt: Vector,
    segments: int,
    fallback_dir: Vector,
    fallback_len: float,
) -> List[Vector]:
    """Trace a smooth (segments + 1) joint polyline from root_pt through the cluster's centerline."""
    n_pts = segments + 1
    if len(cluster) < 8:
        d = fallback_dir.normalized() if fallback_dir.length > 1e-4 else Vector((0.0, 0.3, -1.0)).normalized()
        return [root_pt + d * (fallback_len * i / segments) for i in range(n_pts)]

    r_np = np.array([root_pt.x, root_pt.y, root_pt.z], dtype=np.float32)
    dists = np.linalg.norm(cluster - r_np[None, :], axis=1)
    # Use 96th percentile farthest point to avoid outlier flyaway hair card vertices
    p96 = float(np.percentile(dists, 96))
    if p96 < 0.025:
        d = fallback_dir.normalized()
        return [root_pt + d * (fallback_len * i / segments) for i in range(n_pts)]

    far_mask = dists >= p96 * 0.90
    tip_np = np.median(cluster[far_mask], axis=0)
    tip_pt = Vector((float(tip_np[0]), float(tip_np[1]), float(tip_np[2])))

    axis = tip_pt - root_pt
    axis_len = max(0.03, axis.length)
    axis_u = np.array([axis.x / axis_len, axis.y / axis_len, axis.z / axis_len], dtype=np.float32)
    proj = (cluster - r_np[None, :]) @ axis_u

    pts: List[Vector] = [root_pt.copy()]
    for i in range(1, segments):
        t0 = axis_len * ((i - 0.55) / segments)
        t1 = axis_len * ((i + 0.55) / segments)
        sl = cluster[(proj >= t0) & (proj <= t1)]
        if len(sl) >= 4:
            med = np.median(sl, axis=0)
            p = Vector((float(med[0]), float(med[1]), float(med[2])))
            # Blend slightly with linear interpolation for guaranteed smooth monotonically progressing chain
            lin = root_pt.lerp(tip_pt, i / segments)
            pts.append(p.lerp(lin, 0.25))
        else:
            pts.append(root_pt.lerp(tip_pt, i / segments))
    pts.append(tip_pt)

    # Light Laplacian smoothing on interior joints so bone angles stay clean and natural
    for _ in range(2):
        new_pts = [pts[0]]
        for i in range(1, len(pts) - 1):
            new_pts.append(pts[i].lerp(0.5 * (pts[i - 1] + pts[i + 1]), 0.30))
        new_pts.append(pts[-1])
        pts = new_pts
    return pts


# ---------------------------------------------------------------------------
# Custom Drawn Hair Guide Empties (ARP-style Click Root -> Tip!)
# ---------------------------------------------------------------------------
def ensure_hair_guide_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    col = bpy.data.collections.get(HAIR_GUIDE_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(HAIR_GUIDE_COLLECTION)
        scene.collection.children.link(col)
    elif col.name not in scene.collection.children:
        try:
            scene.collection.children.link(col)
        except RuntimeError:
            pass
    if bpy.context and bpy.context.view_layer:
        unexclude_collection_in_view_layer(bpy.context, col)
    return col


def get_custom_hair_guides() -> List[Tuple[str, Vector, Vector]]:
    """Return [(chain_name, root_pos, tip_pos)] for all user-drawn NC_HMKR_* guide pairs."""
    roots: Dict[str, Vector] = {}
    tips: Dict[str, Vector] = {}
    for obj in bpy.data.objects:
        if not obj.name.startswith(HAIR_GUIDE_PREFIX):
            continue
        rest = obj.name[len(HAIR_GUIDE_PREFIX):]
        if rest.endswith("_root"):
            roots[rest[:-5]] = obj.matrix_world.translation.copy()
        elif rest.endswith("_tip"):
            tips[rest[:-4]] = obj.matrix_world.translation.copy()
    chains: List[Tuple[str, Vector, Vector]] = []
    for cname in sorted(roots.keys()):
        if cname in tips and (tips[cname] - roots[cname]).length > 0.015:
            chains.append((cname, roots[cname], tips[cname]))
    return chains


def clear_custom_hair_guides():
    col = bpy.data.collections.get(HAIR_GUIDE_COLLECTION)
    for obj in list(bpy.data.objects):
        if obj.name.startswith(HAIR_GUIDE_PREFIX):
            bpy.data.objects.remove(obj, do_unlink=True)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)


def _create_hair_guide_pair(
    scene: bpy.types.Scene,
    chain_name: str,
    root_pos: Vector,
    tip_pos: Vector,
):
    col = ensure_hair_guide_collection(scene)
    for suffix, pos, sz, rgba in (
        ("root", root_pos, 0.014, (1.0, 0.65, 0.1, 1.0)),
        ("tip",  tip_pos,  0.010, (1.0, 0.88, 0.2, 1.0)),
    ):
        nm = f"{HAIR_GUIDE_PREFIX}{chain_name}_{suffix}"
        obj = bpy.data.objects.get(nm)
        if obj is None:
            obj = bpy.data.objects.new(nm, None)
            obj.empty_display_type = "SPHERE"
            col.objects.link(obj)
        obj.location = pos.copy()
        obj.empty_display_size = sz
        obj.show_in_front = True
        obj.color = rgba


# ---------------------------------------------------------------------------
# Auto-Fit Hair Chain Specs (Ponytail / Twin Tails / Long Flowing / Bangs)
# ---------------------------------------------------------------------------
def compute_hair_chain_polylines(
    props,
    arm_obj: bpy.types.Object,
) -> Dict[str, List[Vector]]:
    """Compute {chain_name: [joint0, joint1, ..., jointN]} for all preset + custom hair chains."""
    chains: Dict[str, List[Vector]] = {}
    segments = max(2, min(8, int(props.hair_chain_segments)))
    hair_objs = get_assigned_hair_objects(props)
    skull_c, skull_r = _estimate_skull_ellipsoid(arm_obj)
    mid_x = skull_c.x

    # 1. Include any user-drawn custom click-to-draw chains first!
    h_pts = _collect_hair_world_points(hair_objs)
    for cname, r_pt, t_pt in get_custom_hair_guides():
        # Gently conform interior points to nearby hair vertices if available
        if len(h_pts) > 10:
            # Take points within a tube around r_pt -> t_pt
            vec = t_pt - r_pt
            vlen = max(0.02, vec.length)
            u = np.array([vec.x / vlen, vec.y / vlen, vec.z / vlen], dtype=np.float32)
            r_np = np.array([r_pt.x, r_pt.y, r_pt.z], dtype=np.float32)
            rel = h_pts - r_np[None, :]
            proj = rel @ u
            perp = np.linalg.norm(rel - proj[:, None] * u[None, :], axis=1)
            tube = h_pts[(proj >= -0.01) & (proj <= vlen + 0.02) & (perp <= 0.055)]
            if len(tube) >= 12:
                poly = _trace_chain_polyline(tube, r_pt, segments, vec, vlen)
                poly[-1] = t_pt.copy()
                chains[cname] = poly
                continue
        chains[cname] = [r_pt.lerp(t_pt, i / segments) for i in range(segments + 1)]

    style = props.hair_style
    if style == "SCALP_ONLY" or not hair_objs or len(h_pts) < 16:
        return chains

    # Compute normalized ellipsoid distance from skull center for every hair vertex
    sc_np = np.array([skull_c.x, skull_c.y, skull_c.z], dtype=np.float32)
    sr_np = np.array([max(0.04, skull_r.x), max(0.04, skull_r.y), max(0.04, skull_r.z)], dtype=np.float32)
    norm_rel = (h_pts - sc_np[None, :]) / sr_np[None, :]
    ell_d = np.linalg.norm(norm_rel, axis=1)

    # Hanging hair outside the skull cap (back/ponytail/long hair + front bangs)
    hang_mask = ell_d > 1.06
    hang_pts = h_pts[hang_mask]
    back_mask = hang_mask & ((h_pts[:, 1] > skull_c.y + 0.35 * skull_r.y) | (h_pts[:, 2] < skull_c.z - 0.80 * skull_r.z))
    back_pts = h_pts[back_mask]
    front_mask = hang_mask & (h_pts[:, 1] < skull_c.y - 0.70 * skull_r.y) & (h_pts[:, 2] > skull_c.z - 0.70 * skull_r.z)
    front_pts = h_pts[front_mask]

    # Auto-detect hairstyle when style == "AUTO"
    if style == "AUTO":
        if len(hang_pts) < max(20, int(0.04 * len(h_pts))):
            return chains  # Short / crown-only hair -> Scalp Lock Only!
        if len(back_pts) >= 30:
            left_n = int(np.sum(back_pts[:, 0] > mid_x + 0.042))
            right_n = int(np.sum(back_pts[:, 0] < mid_x - 0.042))
            center_n = int(np.sum(np.abs(back_pts[:, 0] - mid_x) <= 0.042))
            max_back_y = float(back_pts[:, 1].max())
            min_back_z = float(back_pts[:, 2].min())
            if left_n > 0.22 * len(back_pts) and right_n > 0.22 * len(back_pts) and center_n < 0.28 * len(back_pts):
                style = "TWINTAILS"
            elif max_back_y > skull_c.y + skull_r.y + 0.055 and center_n >= 0.32 * len(back_pts):
                style = "BANGS_AND_BACK" if len(front_pts) >= 120 else "PONYTAIL"
            elif min_back_z < skull_c.z - 1.35 * skull_r.z:
                style = "LONG_FLOWING"
            else:
                style = "BANGS_AND_BACK" if len(front_pts) >= 120 else "PONYTAIL"
        elif len(front_pts) >= 80:
            style = "BANGS_AND_BACK"
        else:
            return chains

    def _surface_root(pts_sub: np.ndarray, fallback: Vector) -> Vector:
        if len(pts_sub) < 6:
            return fallback
        # Root is the cluster median closest to the skull ellipsoid surface (1.0 <= ell_d <= 1.25)
        nr = (pts_sub - sc_np[None, :]) / sr_np[None, :]
        ed = np.linalg.norm(nr, axis=1)
        near = pts_sub[(ed >= 0.90) & (ed <= 1.28)]
        if len(near) < 4:
            order = np.argsort(np.abs(ed - 1.05))
            near = pts_sub[order[:min(24, len(pts_sub))]]
        med = np.median(near, axis=0)
        return Vector((float(med[0]), float(med[1]), float(med[2])))

    # --- Build Preset Chains ---
    if style in {"PONYTAIL", "BANGS_AND_BACK"} and len(back_pts) >= 16:
        # Ponytail root sits where ponytail mass exits the back of the skull (hair tie!)
        back_ext = back_pts[back_pts[:, 1] > skull_c.y + 0.70 * skull_r.y]
        if len(back_ext) < 16:
            back_ext = back_pts
        root_p = _surface_root(back_ext, Vector((mid_x, skull_c.y + skull_r.y * 0.98, skull_c.z + 0.25 * skull_r.z)))
        root_p.x = mid_x  # Clean center symmetry for single ponytail
        chains["Ponytail"] = _trace_chain_polyline(
            back_ext, root_p, segments, Vector((0.0, 0.45, -0.89)), 0.22
        )

    elif style == "TWINTAILS":
        for sfx, sign in (("L", +1.0), ("R", -1.0)):
            side_pts = back_pts[(back_pts[:, 0] - mid_x) * sign > 0.02]
            if len(side_pts) < 12:
                side_pts = hang_pts[(hang_pts[:, 0] - mid_x) * sign > 0.02]
            fb_root = Vector((mid_x + sign * skull_r.x * 0.85, skull_c.y + skull_r.y * 0.65, skull_c.z + 0.15 * skull_r.z))
            root_p = _surface_root(side_pts, fb_root)
            chains[f"Tail_{sfx}"] = _trace_chain_polyline(
                side_pts, root_p, segments, Vector((sign * 0.35, 0.35, -0.86)), 0.24
            )

    elif style == "LONG_FLOWING":
        # 5 chains around the head: Back_C, Back_L, Back_R, Side_L, Side_R
        specs = [
            ("Back_C", lambda p: (np.abs(p[:, 0] - mid_x) <= 0.045) & (p[:, 1] > skull_c.y + 0.25 * skull_r.y),
             Vector((mid_x, skull_c.y + skull_r.y * 0.95, skull_c.z - 0.10 * skull_r.z)), Vector((0.0, 0.15, -0.98))),
            ("Back_L", lambda p: (p[:, 0] > mid_x + 0.030) & (p[:, 1] > skull_c.y + 0.15 * skull_r.y),
             Vector((mid_x + 0.65 * skull_r.x, skull_c.y + 0.78 * skull_r.y, skull_c.z - 0.10 * skull_r.z)), Vector((0.12, 0.15, -0.98))),
            ("Back_R", lambda p: (p[:, 0] < mid_x - 0.030) & (p[:, 1] > skull_c.y + 0.15 * skull_r.y),
             Vector((mid_x - 0.65 * skull_r.x, skull_c.y + 0.78 * skull_r.y, skull_c.z - 0.10 * skull_r.z)), Vector((-0.12, 0.15, -0.98))),
            ("Side_L", lambda p: (p[:, 0] > mid_x + 0.050) & (p[:, 1] <= skull_c.y + 0.35 * skull_r.y),
             Vector((mid_x + 0.96 * skull_r.x, skull_c.y - 0.05 * skull_r.y, skull_c.z - 0.05 * skull_r.z)), Vector((0.15, -0.10, -0.98))),
            ("Side_R", lambda p: (p[:, 0] < mid_x - 0.050) & (p[:, 1] <= skull_c.y + 0.35 * skull_r.y),
             Vector((mid_x - 0.96 * skull_r.x, skull_c.y - 0.05 * skull_r.y, skull_c.z - 0.05 * skull_r.z)), Vector((-0.15, -0.10, -0.98))),
        ]
        for cname, pred, fb_root, fb_dir in specs:
            sub = hang_pts[pred(hang_pts)] if len(hang_pts) else np.zeros((0, 3), dtype=np.float32)
            if len(sub) >= 12:
                root_p = _surface_root(sub, fb_root)
                chains[cname] = _trace_chain_polyline(sub, root_p, segments, fb_dir, 0.28)

    # Add lightweight front/side Bangs chains when BANGS_AND_BACK (or LONG_FLOWING with bangs)
    if style in {"BANGS_AND_BACK", "LONG_FLOWING"} and len(front_pts) >= 40:
        bang_segs = max(2, min(3, segments - 1))
        for sfx, sign in (("L", +1.0), ("R", -1.0)):
            bsub = front_pts[(front_pts[:, 0] - mid_x) * sign >= -0.01]
            if len(bsub) >= 20:
                # Bangs root sits near upper hairline, tips drape downward across brow/cheek!
                hi_z = float(np.percentile(bsub[:, 2], 82))
                lo_z = float(np.percentile(bsub[:, 2], 12))
                if hi_z - lo_z > 0.035:
                    top_sl = bsub[bsub[:, 2] >= hi_z - 0.012]
                    bot_sl = bsub[bsub[:, 2] <= lo_z + 0.015]
                    r_m = np.median(top_sl, axis=0)
                    t_m = np.median(bot_sl, axis=0)
                    r_p = Vector((float(r_m[0]), float(r_m[1]), float(r_m[2])))
                    t_p = Vector((float(t_m[0]), float(t_m[1]), float(t_m[2])))
                    if (t_p - r_p).length > 0.035:
                        chains[f"Bang_{sfx}"] = [r_p.lerp(t_p, i / bang_segs) for i in range(bang_segs + 1)]

    return chains


# ---------------------------------------------------------------------------
# Hair Bone Chain Builder on Armature (Blender 4.2+ / 5.2 BoneCollections)
# ---------------------------------------------------------------------------
def _ensure_hair_bone_collection(arm_data: bpy.types.Armature, bone_name: str):
    if not hasattr(arm_data, "collections"):
        return
    col = arm_data.collections.get("Hair")
    if col is None:
        col = arm_data.collections.new("Hair")
    b = arm_data.bones.get(bone_name)
    if b is not None:
        col.assign(b)


def _color_hair_bone(arm_obj: bpy.types.Object, bone_name: str):
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is not None and hasattr(pb, "color"):
        pb.color.palette = "THEME02"  # Warm gold-orange so Hair chains stand out clearly!


def generate_hair_bones_on_armature(
    context,
    arm_obj: bpy.types.Object,
) -> Tuple[bool, str, List[str]]:
    """Add (or rebuild) dynamic Hair_* bone chains parented to Head on arm_obj."""
    props = context.scene.novacap_autorig
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False, "Generate or assign a Nova Cap Rig first.", []
    if "Head" not in arm_obj.data.bones:
        return False, "Armature has no 'Head' bone.", []

    # Auto-detect hair meshes if user hasn't added any yet
    if len(get_assigned_hair_objects(props)) == 0:
        auto_detect_hair_objects(context)

    chains = compute_hair_chain_polylines(props, arm_obj)

    # Switch cleanly to Edit Mode on arm_obj (safe from any mode or excluded collection!)
    if not ensure_object_in_view_layer(context, arm_obj):
        return False, f"Armature '{arm_obj.name}' is not in active ViewLayer.", []
    safe_object_mode(context)
    safe_deselect_all(context)
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_obj.data.edit_bones
    amw_inv = arm_obj.matrix_world.inverted()

    # Remove previously generated Hair_* bones cleanly
    for b in list(eb):
        if b.name.startswith(HAIR_BONE_PREFIX):
            eb.remove(b)

    created_bones: List[str] = []
    chain_meta: Dict[str, List[str]] = {}
    head_eb = eb["Head"]

    for cname, pts in chains.items():
        if len(pts) < 2:
            continue
        prev_eb = head_eb
        c_bones: List[str] = []
        for idx in range(len(pts) - 1):
            p0 = amw_inv @ pts[idx]
            p1 = amw_inv @ pts[idx + 1]
            if (p1 - p0).length < 0.006:
                p1 = p0 + Vector((0.0, 0.0, -0.02))
            bname = f"{HAIR_BONE_PREFIX}{cname}_{idx + 1:02d}"
            b = eb.new(bname)
            b.head = p0
            b.tail = p1
            b.parent = prev_eb
            b.use_connect = (idx > 0)
            b.use_deform = True
            b.align_roll(Vector((0.0, -1.0, 0.0)))
            prev_eb = b
            created_bones.append(bname)
            c_bones.append(bname)
        if c_bones:
            chain_meta[cname] = c_bones

    bpy.ops.object.mode_set(mode="OBJECT")

    for bname in created_bones:
        _ensure_hair_bone_collection(arm_obj.data, bname)
        _color_hair_bone(arm_obj, bname)

    arm_obj["novacap_hair_chains"] = ",".join(chain_meta.keys())
    if not created_bones:
        msg = "Hair set to Rigid Scalp Lock (100% Head; 0 dynamic chains)."
    else:
        msg = f"Generated {len(chain_meta)} hair chain(s) ({len(created_bones)} bones): {', '.join(chain_meta.keys())}"
    props.status_message = msg
    return True, msg, created_bones


def clear_hair_bones_on_armature(context, arm_obj: bpy.types.Object) -> int:
    """Remove all Hair_* bones from arm_obj."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return 0
    if not ensure_object_in_view_layer(context, arm_obj):
        return 0
    safe_object_mode(context)
    safe_deselect_all(context)
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    removed = 0
    for b in list(eb):
        if b.name.startswith(HAIR_BONE_PREFIX):
            eb.remove(b)
            removed += 1
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj["novacap_hair_chains"] = ""
    return removed


# ---------------------------------------------------------------------------
# Scalp-Locked, Strand-Coherent Hair Skinning (Zero Forehead Slippage!)
# ---------------------------------------------------------------------------
def skin_hair_object(
    hair_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    clean_old: bool = True,
) -> str:
    """Bind a single MESH or CURVES hair object to arm_obj with rigid scalp lock + smooth chain weights."""
    from .skinner import _clean_armature_modifiers, _clear_rig_vertex_groups, _get_or_create_vg

    if hair_obj is None or arm_obj is None or arm_obj.type != "ARMATURE":
        return "skipped"

    # Case 1: Blender 4.2+ / 5.2 Hair Curves object -> bone-parent cleanly to Head with EXACT inverse matrix!
    if hair_obj.type == "CURVES":
        mw = hair_obj.matrix_world.copy()
        bname = "Head" if "Head" in arm_obj.data.bones else arm_obj.data.bones[0].name
        bone = arm_obj.data.bones[bname]
        # In Blender, parent_type='BONE' attaches to the bone's TAIL in bone local space!
        tail_w = arm_obj.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
        hair_obj.parent = arm_obj
        hair_obj.parent_type = "BONE"
        hair_obj.parent_bone = bname
        hair_obj.matrix_parent_inverse = tail_w.inverted()
        hair_obj.matrix_world = mw
        return f"{hair_obj.name}(curves->Head)"

    if hair_obj.type != "MESH" or len(hair_obj.data.vertices) == 0:
        return "empty"

    rig_bones = set(arm_obj.data.bones.keys())
    _clear_rig_vertex_groups(hair_obj, rig_bones, clear_old_rig_groups=clean_old)

    hair_bone_names = [b.name for b in arm_obj.data.bones if b.name.startswith(HAIR_BONE_PREFIX) and b.use_deform]
    n_verts = len(hair_obj.data.vertices)

    # Case 2: No dynamic Hair_* chains (Short / Scalp Only) -> 100.0% rigid Head lock!
    if not hair_bone_names or "Head" not in rig_bones:
        vg_head = _get_or_create_vg(hair_obj, "Head" if "Head" in rig_bones else arm_obj.data.bones[0].name)
        vg_head.add(list(range(n_verts)), 1.0, "REPLACE")
        _clean_armature_modifiers(hair_obj, arm_obj, clean_old=clean_old)
        return f"{hair_obj.name}(100% Head)"

    # Case 3: Dynamic Hair_* bone chains -> Rigid Scalp Lock + Vectorized Smooth Chain Skinning!
    amw = arm_obj.matrix_world
    skull_c, skull_r = _estimate_skull_ellipsoid(arm_obj)
    sc_np = np.array([skull_c.x, skull_c.y, skull_c.z], dtype=np.float32)
    sr_np = np.array([max(0.04, skull_r.x), max(0.04, skull_r.y), max(0.04, skull_r.z)], dtype=np.float32)

    # Group Hair_* bones by chain name (e.g. "Ponytail": [Hair_Ponytail_01, ...])
    chains: Dict[str, List[str]] = {}
    for bname in sorted(hair_bone_names):
        parts = bname[len(HAIR_BONE_PREFIX):].rsplit("_", 1)
        cname = parts[0] if len(parts) == 2 else bname
        chains.setdefault(cname, []).append(bname)

    # Flatten all chain segments for vectorized vertex-to-segment distance computation
    seg_bones: List[str] = []
    seg_chain_id: List[int] = []
    seg_t_start: List[float] = []
    seg_t_end: List[float] = []
    seg_is_bang: List[bool] = []
    seg_a_list: List[List[float]] = []
    seg_b_list: List[List[float]] = []

    chain_names = list(chains.keys())
    for cid, cname in enumerate(chain_names):
        blist = chains[cname]
        nb = len(blist)
        is_bang = "bang" in cname.lower() or "fringe" in cname.lower()
        for bi, bname in enumerate(blist):
            b = arm_obj.data.bones[bname]
            ha = amw @ b.head_local
            tb = amw @ b.tail_local
            seg_bones.append(bname)
            seg_chain_id.append(cid)
            seg_t_start.append(bi / max(1, nb))
            seg_t_end.append((bi + 1) / max(1, nb))
            seg_is_bang.append(is_bang)
            seg_a_list.append([ha.x, ha.y, ha.z])
            seg_b_list.append([tb.x, tb.y, tb.z])

    seg_a = np.asarray(seg_a_list, dtype=np.float32)             # (S, 3)
    seg_b = np.asarray(seg_b_list, dtype=np.float32)             # (S, 3)
    seg_ab = seg_b - seg_a                                       # (S, 3)
    seg_ab_len2 = np.maximum(np.sum(seg_ab * seg_ab, axis=1), 1e-8)
    seg_cid_arr = np.asarray(seg_chain_id, dtype=np.int32)
    seg_t0_arr = np.asarray(seg_t_start, dtype=np.float32)
    seg_t1_arr = np.asarray(seg_t_end, dtype=np.float32)
    seg_bang_arr = np.asarray(seg_is_bang, dtype=bool)

    # World coordinates of all hair vertices
    co = np.empty(n_verts * 3, dtype=np.float32)
    hair_obj.data.vertices.foreach_get("co", co)
    co = co.reshape(n_verts, 3)
    hmw = np.array(hair_obj.matrix_world, dtype=np.float32)
    wco = co @ hmw[:3, :3].T + hmw[:3, 3]                        # (V, 3)

    # Skull normalized ellipsoid distance per vertex (<= 1.02 => rigid scalp!)
    ell_d = np.linalg.norm((wco - sc_np[None, :]) / sr_np[None, :], axis=1)  # (V,)

    # Pre-create vertex groups
    vg_head = _get_or_create_vg(hair_obj, "Head")
    vg_hair = {bn: _get_or_create_vg(hair_obj, bn) for bn in seg_bones}
    bone_add_idx: Dict[str, List[int]] = {"Head": []}
    bone_add_w: Dict[str, List[float]] = {"Head": []}
    for bn in seg_bones:
        bone_add_idx[bn] = []
        bone_add_w[bn] = []

    # Process in vectorized chunks of 4096 verts (keeps peak RAM tiny even on 50k-vert hair!)
    chunk = 4096
    for s0 in range(0, n_verts, chunk):
        s1 = min(n_verts, s0 + chunk)
        pts = wco[s0:s1]                                         # (M, 3)
        ed = ell_d[s0:s1]                                        # (M,)

        # Point-to-segment distance matrix (M, S)
        ap = pts[:, None, :] - seg_a[None, :, :]                 # (M, S, 3)
        t_local = np.clip(np.sum(ap * seg_ab[None, :, :], axis=2) / seg_ab_len2[None, :], 0.0, 1.0)
        closest = seg_a[None, :, :] + t_local[:, :, None] * seg_ab[None, :, :]
        dist = np.linalg.norm(pts[:, None, :] - closest, axis=2) # (M, S)

        best_seg = np.argmin(dist, axis=1)                       # (M,)
        best_dist = dist[np.arange(s1 - s0), best_seg]           # (M,)
        best_cid = seg_cid_arr[best_seg]                         # (M,)
        best_is_bang = seg_bang_arr[best_seg]                    # (M,)
        chain_t = seg_t0_arr[best_seg] + t_local[np.arange(s1 - s0), best_seg] * (seg_t1_arr[best_seg] - seg_t0_arr[best_seg])

        for li in range(s1 - s0):
            vi = s0 + li
            d_min = float(best_dist[li])
            ct = float(chain_t[li])
            is_bg = bool(best_is_bang[li])
            ed_v = float(ed[li])

            # Max capture radius around chain (tighter for bangs so forehead scalp stays rock solid!)
            max_rad = 0.065 if is_bg else 0.145
            # Rigid scalp cap guard: anything hugging the skull (ell_d < 1.03) OR far from any chain -> 100% Head!
            if d_min > max_rad or (ed_v < 1.02 and (not is_bg or ct < 0.15)):
                vg_head.add([vi], 1.0, "REPLACE")
                continue

            # Smooth transition from 100% Head at chain root (ct=0) -> dynamic chain (ct >= 0.25)
            # Also blend gently back toward Head if vertex is near the skull surface (1.02..1.14)
            t_ramp = min(1.0, max(0.0, ct / 0.25))
            t_ramp = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)
            rad_ramp = 1.0 - min(1.0, max(0.0, (d_min - max_rad * 0.65) / (max_rad * 0.35)))
            skull_ramp = 1.0 if is_bg else min(1.0, max(0.0, (ed_v - 1.00) / 0.14))
            chain_influence = t_ramp * rad_ramp * skull_ramp
            if is_bg:
                # Bangs retain soft 25% head anchoring so fringe never detaches from hairline
                chain_influence *= 0.78

            w_head = max(0.0, min(1.0, 1.0 - chain_influence))
            if w_head > 0.985:
                vg_head.add([vi], 1.0, "REPLACE")
                continue

            # Distribute (1 - w_head) smoothly across segments of ONLY the winning chain (prevents cross-chain tearing!)
            cid = int(best_cid[li])
            same_c_segs = np.where(seg_cid_arr == cid)[0]
            c_dists = dist[li, same_c_segs]
            # Gaussian falloff along chain segments (sigma ~ 0.035m gives silky Bezier bends!)
            sigma = 0.025 if is_bg else 0.042
            raw_w = np.exp(-0.5 * ((c_dists - c_dists.min()) / sigma) ** 2)
            # Keep top 3 closest bones in the winning chain
            if len(raw_w) > 3:
                top_k = np.argsort(raw_w)[-3:]
                same_c_segs = same_c_segs[top_k]
                raw_w = raw_w[top_k]
            w_sum = float(raw_w.sum())
            if w_sum <= 1e-8:
                vg_head.add([vi], 1.0, "REPLACE")
                continue

            if w_head > 0.005:
                vg_head.add([vi], w_head, "REPLACE")
            scale = (1.0 - w_head) / w_sum
            for si_idx, rw in zip(same_c_segs, raw_w):
                bw = float(rw) * scale
                if bw > 0.002:
                    vg_hair[seg_bones[int(si_idx)]].add([vi], bw, "REPLACE")

    _clean_armature_modifiers(hair_obj, arm_obj, clean_old=clean_old)
    return f"{hair_obj.name}({len(chains)} chains, {n_verts}v)"


def skin_all_hair_objects(context, arm_obj: bpy.types.Object) -> str:
    """Bind all assigned hair meshes & Curves objects with scalp lock + dynamic hair chains."""
    props = context.scene.novacap_autorig
    hair_objs = get_assigned_hair_objects(props)
    if not hair_objs:
        return "none"
    results = [skin_hair_object(h, arm_obj, clean_old=props.clean_old_armatures) for h in hair_objs]
    return ", ".join(results)


# ---------------------------------------------------------------------------
# Operators: Hair Mesh List, Auto-Detect, Generate Chains, Click-to-Draw Chain
# ---------------------------------------------------------------------------
class NOVACAP_OT_autorig_detect_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_detect_hair"
    bl_label = "Auto-Detect Hair"
    bl_description = "Scan scene for hair meshes (ponytail, bangs, scalp, hair cards) and Blender Curves hair"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        found = auto_detect_hair_objects(context)
        msg = f"Detected {len(found)} hair object(s): {', '.join(o.name for o in found)}" if found else "No hair meshes auto-detected. Select your hair and click '+ Add Selected'."
        context.scene.novacap_autorig.status_message = msg
        self.report({"INFO" if found else "WARNING"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_autorig_hair_add_selected(bpy.types.Operator):
    bl_idname = "novacap.autorig_hair_add_selected"
    bl_label = "Add Selected Hair"
    bl_description = "Add currently selected Mesh or Curves objects to the Nova Cap Hair list"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        added = 0
        for obj in context.selected_objects:
            if obj == props.body_mesh:
                continue
            if _add_hair_object_unique(props, obj):
                added += 1
        if added == 0:
            self.report({"WARNING"}, "Select one or more Hair Mesh or Curves objects first (not Body Mesh).")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added {added} hair object(s).")
        return {"FINISHED"}


class NOVACAP_OT_autorig_hair_remove(bpy.types.Operator):
    bl_idname = "novacap.autorig_hair_remove"
    bl_label = "Remove Hair Item"
    bl_description = "Remove the active item from the Hair list"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        idx = props.hair_meshes_index
        if 0 <= idx < len(props.hair_meshes):
            props.hair_meshes.remove(idx)
            props.hair_meshes_index = max(0, min(idx, len(props.hair_meshes) - 1))
        return {"FINISHED"}


class NOVACAP_OT_autorig_generate_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_generate_hair"
    bl_label = "Generate & Skin Hair Chains"
    bl_description = "Generate dynamic Hair bone chains on the active Nova Cap Rig and bind all hair objects with 100% scalp lock"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        arm = props.generated_rig
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Generate a Nova Cap Rig first.")
            return {"CANCELLED"}
        ok, msg, _ = generate_hair_bones_on_armature(context, arm)
        if not ok:
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        skin_info = skin_all_hair_objects(context, arm)
        full = f"{msg} | Bound: {skin_info}"
        props.status_message = full
        self.report({"INFO"}, full)
        return {"FINISHED"}


class NOVACAP_OT_autorig_clear_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_clear_hair"
    bl_label = "Clear Hair Chains & Guides"
    bl_description = "Remove custom hair guide markers and Hair_* bone chains"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        clear_custom_hair_guides()
        n = clear_hair_bones_on_armature(context, props.generated_rig) if props.generated_rig else 0
        msg = f"Cleared custom hair guides and {n} Hair_* bones."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_autorig_draw_hair_chain(bpy.types.Operator):
    """Auto-Rig Pro style 3D Viewport click-to-draw Hair Chain (Click Root -> Click Tip!)."""

    bl_idname = "novacap.autorig_draw_hair_chain"
    bl_label = "Draw Hair Chain (Click Root -> Tip)"
    bl_description = "Click Hair Root (e.g. hair tie / parting), then click Hair Tip in the 3D Viewport to place a custom dynamic hair bone chain"
    bl_options = {"REGISTER", "UNDO"}

    _root_pt: Optional[Vector] = None
    _trees: List = []

    def _raycast_hair_or_body(self, context, event) -> Optional[Vector]:
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return None
        coord = (event.mouse_region_x, event.mouse_region_y)
        ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord).normalized()

        best_loc = None
        best_dist = 1e9
        for tree in self._trees:
            loc, _, _, dist = tree.ray_cast(ray_origin, ray_dir)
            if loc is not None and dist < best_dist:
                best_dist = dist
                best_loc = loc
        if best_loc is not None:
            return best_loc
        # Fallback: project onto depth plane passing through cursor or head
        props = context.scene.novacap_autorig
        ref = context.scene.cursor.location
        if props.generated_rig and "Head" in props.generated_rig.data.bones:
            ref = props.generated_rig.matrix_world @ props.generated_rig.data.bones["Head"].head_local
        return view3d_utils.region_2d_to_location_3d(region, rv3d, coord, ref)

    def invoke(self, context, event):
        if context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run Draw Hair Chain from the 3D Viewport.")
            return {"CANCELLED"}
        props = context.scene.novacap_autorig
        self._trees = []
        for obj in get_assigned_hair_objects(props):
            if obj.type == "MESH" and len(obj.data.vertices) > 0:
                self._trees.append(build_world_bvhtree(obj))
        if props.body_mesh and props.body_mesh.type == "MESH":
            self._trees.append(build_world_bvhtree(props.body_mesh))
        self._root_pt = None
        context.window.cursor_modal_set("CROSSHAIR")
        context.area.header_text_set("Nova Cap Hair Chain: Click HAIR ROOT (hair tie / parting) | Right-Click/ESC to cancel")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC"}:
            context.window.cursor_modal_restore()
            context.area.header_text_set(None)
            return {"CANCELLED"}
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            region = context.region
            if region is None or not (0 <= event.mouse_region_x <= region.width and 0 <= event.mouse_region_y <= region.height):
                return {"PASS_THROUGH"}
            hit = self._raycast_hair_or_body(context, event)
            if hit is None:
                return {"RUNNING_MODAL"}
            if self._root_pt is None:
                self._root_pt = hit.copy()
                context.area.header_text_set("Nova Cap Hair Chain: Now click HAIR TIP (end of ponytail / strand) | ESC to cancel")
                return {"RUNNING_MODAL"}

            # Second click = tip! Save custom guide pair (+ X-mirror if enabled)
            props = context.scene.novacap_autorig
            existing = [n for n, _, _ in get_custom_hair_guides()]
            idx = 1
            while f"Custom{idx}" in existing or f"Custom{idx}_L" in existing:
                idx += 1

            mid_x = 0.0
            if props.body_mesh and props.body_mesh.type == "MESH":
                b_min, b_max = get_world_bbox(props.body_mesh)
                mid_x = 0.5 * (b_min.x + b_max.x)

            if props.hair_mirror_draw:
                _create_hair_guide_pair(context.scene, f"Custom{idx}_L", self._root_pt, hit)
                mr = Vector((2.0 * mid_x - self._root_pt.x, self._root_pt.y, self._root_pt.z))
                mt = Vector((2.0 * mid_x - hit.x, hit.y, hit.z))
                _create_hair_guide_pair(context.scene, f"Custom{idx}_R", mr, mt)
                label = f"Custom{idx}_L/R (mirrored)"
            else:
                _create_hair_guide_pair(context.scene, f"Custom{idx}", self._root_pt, hit)
                label = f"Custom{idx}"

            context.window.cursor_modal_restore()
            context.area.header_text_set(None)
            msg = f"Placed Hair Chain guide '{label}'. Click 'Generate & Skin Hair Chains' to build bones."
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}
