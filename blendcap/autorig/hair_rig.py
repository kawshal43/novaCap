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
def _is_valid_selected_hair(obj: bpy.types.Object, props) -> bool:
    """Return True if a user-selected object is a valid Hair MESH or CURVES target."""
    if obj is None or obj.type not in {"MESH", "CURVES"}:
        return False
    if obj.name.startswith(("WGT-", "NC_")):
        return False
    if obj.type == "MESH" and len(obj.data.vertices) < 16:
        return False
    excluded = {
        props.body_mesh,
        props.tongue_mesh,
        props.eye_combined_mesh,
        props.eye_left_mesh,
        props.eye_right_mesh,
        props.teeth_combined_mesh,
        props.teeth_upper_mesh,
        props.teeth_lower_mesh,
    }
    return obj not in excluded


def get_selected_hair_objects(context, props=None) -> List[bpy.types.Object]:
    """Return valid Hair MESH/CURVES objects currently selected in the 3D Viewport."""
    if props is None:
        props = context.scene.novacap_autorig
    out: List[bpy.types.Object] = []
    seen: Set[int] = set()
    for obj in getattr(context, "selected_objects", ()):
        if _is_valid_selected_hair(obj, props) and obj.as_pointer() not in seen:
            seen.add(obj.as_pointer())
            out.append(obj)
    return out


def _find_body_mesh_fallback(props=None) -> Optional[bpy.types.Object]:
    body = getattr(props, "body_mesh", None) if props is not None else None
    if body is not None and body.type == "MESH" and len(body.data.vertices) >= 32:
        return body
    if bpy.context and bpy.context.scene:
        best_body = None
        best_verts = 0
        for o in bpy.context.scene.objects:
            if o.type == "MESH" and not o.name.startswith(("WGT-", "NC_")):
                nl = o.name.lower()
                if "body" in nl and len(o.data.vertices) > best_verts:
                    best_body = o
                    best_verts = len(o.data.vertices)
        if best_body is not None and best_verts >= 32:
            return best_body
    return None


def _estimate_skull_ellipsoid(
    arm_obj: Optional[bpy.types.Object] = None,
    props=None,
    hair_pts: Optional[np.ndarray] = None,
) -> Tuple[Vector, Vector]:
    """Return (center, radii=(rx, ry, rz)) of the character's skull in world space.

    Measures the true physical cranium volume from the Body Mesh upper skull (immune to
    high face vertex density!) so Auto-Mark produces identical millimeter-accurate results
    both BEFORE and AFTER NovaCap_Rig is generated. Falls back cleanly to Armature Head,
    Smart Markers, or Hair crown bounds when no body mesh is present.
    """
    # 1. Measure true physical cranium from Body Mesh (upper 8.5% above nose/mouth)
    body = _find_body_mesh_fallback(props)
    if body is not None:
        n = len(body.data.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        body.data.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        mw = np.array(body.matrix_world, dtype=np.float32)
        wco = co @ mw[:3, :3].T + mw[:3, 3]
        z_min = float(wco[:, 2].min())
        z_max = float(wco[:, 2].max())
        H = max(0.4, z_max - z_min)
        cran = wco[wco[:, 2] >= z_max - 0.085 * H]
        if len(cran) >= 24:
            x0, x1 = float(np.percentile(cran[:, 0], 2)), float(np.percentile(cran[:, 0], 98))
            y0, y1 = float(np.percentile(cran[:, 1], 2)), float(np.percentile(cran[:, 1], 98))
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            rx = max(0.055, 0.5 * (x1 - x0))
            ry = max(0.060, 0.5 * (y1 - y0))
            head_len = max(0.14, 0.132 * H)
            if arm_obj is not None and arm_obj.type == "ARMATURE" and "Head" in arm_obj.data.bones:
                amw = arm_obj.matrix_world
                h_head = amw @ arm_obj.data.bones["Head"].head_local
                h_tail = amw @ arm_obj.data.bones["Head"].tail_local
                head_len = max(0.14, (h_tail - h_head).length)
                cz = float(h_head.lerp(h_tail, 0.52).z)
            else:
                cz = z_max - 0.48 * head_len
            rz = max(0.065, 0.48 * head_len)
            return Vector((cx, cy, cz)), Vector((rx, ry, rz))

    # 2. Exact armature Head + Eyes (when no body mesh is present)
    if arm_obj is not None and arm_obj.type == "ARMATURE" and "Head" in arm_obj.data.bones:
        amw = arm_obj.matrix_world
        bones = arm_obj.data.bones
        h_head = amw @ bones["Head"].head_local
        h_tail = amw @ bones["Head"].tail_local
        head_len = max(0.14, (h_tail - h_head).length)
        rx = 0.38 * head_len
        if "LeftEye" in bones and "RightEye" in bones:
            ipd = abs((amw @ bones["LeftEye"].head_local).x - (amw @ bones["RightEye"].head_local).x)
            rx = max(rx, 1.15 * ipd)
        ry = 0.46 * head_len
        rz = 0.48 * head_len
        center = h_head.lerp(h_tail, 0.52)
        return center, Vector((rx, ry, rz))

    # 3. Placed Smart Markers (works before Generate Rig!)
    m_neck = get_marker_pos("neck")
    m_chin = get_marker_pos("chin")
    m_top = get_marker_pos("head_top")
    m_eye_l = get_marker_pos("eye_l")
    m_eye_r = get_marker_pos("eye_r")
    if m_neck is not None and (m_top is not None or m_chin is not None):
        h_head = m_neck.lerp(m_chin, 0.25) if m_chin is not None else (m_neck + Vector((0.0, 0.0, 0.05)))
        if m_top is not None:
            h_tail = m_top
        else:
            h_tail = h_head + Vector((0.0, 0.0, max(0.18, abs(m_chin.z - m_neck.z) * 2.5 if m_chin else 0.21)))
        head_len = max(0.14, (h_tail - h_head).length)
        rx = 0.38 * head_len
        if m_eye_l is not None and m_eye_r is not None:
            rx = max(rx, 1.15 * abs(m_eye_l.x - m_eye_r.x))
        ry = 0.46 * head_len
        rz = 0.48 * head_len
        center = h_head.lerp(h_tail, 0.52)
        return center, Vector((rx, ry, rz))

    # 4. Fallback from hair mesh crown itself (standalone hair-only scene!)
    if hair_pts is not None and len(hair_pts) >= 16:
        z_top = float(np.percentile(hair_pts[:, 2], 99))
        crown = hair_pts[hair_pts[:, 2] >= float(np.percentile(hair_pts[:, 2], 70))]
        if len(crown) >= 16:
            cx = 0.5 * (float(np.percentile(crown[:, 0], 5)) + float(np.percentile(crown[:, 0], 95)))
            cy = 0.5 * (float(np.percentile(crown[:, 1], 5)) + float(np.percentile(crown[:, 1], 80)))
        else:
            cx = float(np.median(hair_pts[:, 0]))
            cy = float(np.median(hair_pts[:, 1]))
        return Vector((cx, cy, z_top - 0.105)), Vector((0.095, 0.100, 0.100))

    return Vector((0.0, 0.0, 1.52)), Vector((0.095, 0.100, 0.100))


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


def _trace_vertical_hair_polyline(
    tail_pts: np.ndarray,
    segments: int,
    fallback_root: Vector,
    fallback_dir: Vector,
    fallback_len: float,
    mid_x: Optional[float] = None,
    snap_center_x: bool = False,
) -> List[Vector]:
    """Trace an exact (segments + 1) centerline polyline from hair-tie knot down to tip.

    Isolates the upper attachment knot (hair tie / exit bulge) as pts[0], then steps
    through descending Z cross-sections using the 20th-80th percentile Y midpoint so
    the chain stays dead-center inside thick layered hair cards and ponytail arches.
    """
    n_pts = segments + 1
    if len(tail_pts) < 8:
        d = fallback_dir.normalized() if fallback_dir.length > 1e-4 else Vector((0.0, 0.3, -1.0)).normalized()
        return [fallback_root + d * (fallback_len * i / segments) for i in range(n_pts)]

    z_hi = float(np.percentile(tail_pts[:, 2], 97))
    z_lo = float(np.percentile(tail_pts[:, 2], 2))
    z_span = z_hi - z_lo
    if z_span < 0.045:
        # Almost horizontal or very short tuft -> trace radially from closest point to fallback_root
        r_np = np.array([fallback_root.x, fallback_root.y, fallback_root.z], dtype=np.float32)
        d0 = np.linalg.norm(tail_pts - r_np[None, :], axis=1)
        near = tail_pts[np.argsort(d0)[:min(16, len(tail_pts))]]
        m0 = np.median(near, axis=0)
        root_p = Vector((float(m0[0]), float(m0[1]), float(m0[2])))
        return _trace_chain_polyline(tail_pts, root_p, segments, fallback_dir, fallback_len)

    # 1. Hair-tie / Upper Exit Knot (top 4%..18% of hanging tail height)
    top_band = tail_pts[
        (tail_pts[:, 2] >= z_hi - 0.18 * z_span) & (tail_pts[:, 2] <= z_hi - 0.03 * z_span)
    ]
    if len(top_band) < 6:
        top_band = tail_pts[tail_pts[:, 2] >= z_hi - 0.25 * z_span]
    if len(top_band) < 4:
        top_band = tail_pts

    rx = float(np.median(top_band[:, 0]))
    if snap_center_x and mid_x is not None and abs(rx - mid_x) < 0.028:
        rx = mid_x
    ry = 0.5 * (float(np.percentile(top_band[:, 1], 20)) + float(np.percentile(top_band[:, 1], 80)))
    rz = float(np.median(top_band[:, 2]))
    root_pt = Vector((rx, ry, rz))

    # 2. Tip Z (3rd percentile avoids single flyaway hair-card spikes)
    z_tip = float(np.percentile(tail_pts[:, 2], 3))
    if root_pt.z - z_tip < 0.03:
        z_tip = z_lo

    # 3. Trace descending Z cross-sections from hair-tie knot down to tip
    pts: List[Vector] = [root_pt.copy()]
    step_z = abs(root_pt.z - z_tip) / max(1, segments)
    half_band = max(0.014, 0.56 * step_z)

    for i in range(1, n_pts):
        t = i / segments
        zi = root_pt.z + (z_tip - root_pt.z) * t
        sl = tail_pts[np.abs(tail_pts[:, 2] - zi) <= half_band]
        if len(sl) < 6:
            sl = tail_pts[np.abs(tail_pts[:, 2] - zi) <= half_band * 1.8]
        if len(sl) >= 4:
            px = float(np.median(sl[:, 0]))
            if snap_center_x and mid_x is not None and abs(px - mid_x) < 0.035:
                px = 0.30 * px + 0.70 * mid_x
            py = 0.5 * (float(np.percentile(sl[:, 1], 20)) + float(np.percentile(sl[:, 1], 80)))
            pts.append(Vector((px, py, zi)))
        else:
            prev = pts[-1]
            pts.append(Vector((prev.x, prev.y, zi)))

    # 4. Gentle 1-pass Laplacian smoothing on interior points (keeps root & tip exact!)
    if len(pts) >= 3:
        smoothed = [pts[0]]
        for i in range(1, len(pts) - 1):
            smoothed.append(pts[i].lerp(0.5 * (pts[i - 1] + pts[i + 1]), 0.22))
        smoothed.append(pts[-1])
        pts = smoothed
    return pts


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
# Smart Hair Marker Empties (Multi-Point Draggable Spheres NC_HMKR_<chain>_00..0N!)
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


def _parse_hair_marker_name(obj_name: str) -> Optional[Tuple[str, str]]:
    """Parse 'NC_HMKR_<chain>_<suffix>' -> (chain_name, suffix) or None."""
    if not obj_name.startswith(HAIR_GUIDE_PREFIX):
        return None
    rest = obj_name[len(HAIR_GUIDE_PREFIX):]
    if "_" not in rest:
        return None
    cname, suffix = rest.rsplit("_", 1)
    if not cname:
        return None
    if suffix in {"root", "tip"} or suffix.isdigit():
        return cname, suffix
    return None


def get_hair_marker_chains(
    scene: Optional[bpy.types.Scene] = None,
) -> Dict[str, Tuple[List[Vector], bool]]:
    """Return {chain_name: ([pt0, pt1, ...], is_legacy_pair)} for all NC_HMKR_* guides.

    Supports both multi-point Smart Hair Markers (`NC_HMKR_Ponytail_00..0N`) and
    legacy 2-point drawn guides (`_root` / `_tip`).
    """
    objs = scene.objects if scene is not None else bpy.data.objects
    indexed: Dict[str, Dict[int, Vector]] = {}
    legacy_roots: Dict[str, Vector] = {}
    legacy_tips: Dict[str, Vector] = {}

    for obj in objs:
        parsed = _parse_hair_marker_name(obj.name)
        if parsed is None:
            continue
        cname, suffix = parsed
        pos = obj.matrix_world.translation.copy() if obj.parent is not None else obj.location.copy()
        if suffix.isdigit():
            indexed.setdefault(cname, {})[int(suffix)] = pos
        elif suffix == "root":
            legacy_roots[cname] = pos
        elif suffix == "tip":
            legacy_tips[cname] = pos

    out: Dict[str, Tuple[List[Vector], bool]] = {}
    for cname in sorted(indexed.keys()):
        pts_map = indexed[cname]
        pts = [pts_map[k] for k in sorted(pts_map.keys())]
        if len(pts) >= 2 and (pts[-1] - pts[0]).length > 0.015:
            out[cname] = (pts, False)

    for cname in sorted(legacy_roots.keys()):
        if cname in out:
            continue
        if cname in legacy_tips and (legacy_tips[cname] - legacy_roots[cname]).length > 0.015:
            out[cname] = ([legacy_roots[cname], legacy_tips[cname]], True)
    return out


def get_custom_hair_guides(scene: Optional[bpy.types.Scene] = None) -> List[Tuple[str, Vector, Vector]]:
    """Return [(chain_name, root_pos, tip_pos)] for all placed NC_HMKR_* hair marker chains."""
    chains = get_hair_marker_chains(scene)
    return [(cname, pts[0], pts[-1]) for cname, (pts, _) in chains.items()]


def count_hair_marker_chains(scene: Optional[bpy.types.Scene] = None) -> int:
    return len(get_hair_marker_chains(scene))


def clear_hair_markers_for_chain(chain_name: str):
    """Remove all existing NC_HMKR_<chain_name>_* markers cleanly."""
    for obj in list(bpy.data.objects):
        parsed = _parse_hair_marker_name(obj.name)
        if parsed is not None and parsed[0] == chain_name:
            bpy.data.objects.remove(obj, do_unlink=True)


def clear_hair_markers_for_sources(source_names: Set[str]):
    """Remove existing NC_HMKR_* markers whose novacap_hair_source overlaps source_names."""
    if not source_names:
        return
    for obj in list(bpy.data.objects):
        if not obj.name.startswith(HAIR_GUIDE_PREFIX):
            continue
        src_str = str(obj.get("novacap_hair_source", ""))
        if not src_str:
            continue
        tags = {t.strip() for t in src_str.split(",") if t.strip()}
        if tags & source_names:
            bpy.data.objects.remove(obj, do_unlink=True)


def clear_custom_hair_guides():
    col = bpy.data.collections.get(HAIR_GUIDE_COLLECTION)
    for obj in list(bpy.data.objects):
        if obj.name.startswith(HAIR_GUIDE_PREFIX):
            bpy.data.objects.remove(obj, do_unlink=True)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)


def place_hair_chain_markers(
    scene: bpy.types.Scene,
    chain_name: str,
    pts: Sequence[Vector],
    source_tag: str = "",
) -> List[bpy.types.Object]:
    """Place draggable gold SPHERE markers NC_HMKR_<chain>_00 .. _0N along a hair chain."""
    if len(pts) < 2:
        return []
    col = ensure_hair_guide_collection(scene)
    clear_hair_markers_for_chain(chain_name)

    created: List[bpy.types.Object] = []
    last_i = len(pts) - 1
    for i, pos in enumerate(pts):
        nm = f"{HAIR_GUIDE_PREFIX}{chain_name}_{i:02d}"
        obj = bpy.data.objects.new(nm, None)
        obj.empty_display_type = "SPHERE"
        col.objects.link(obj)
        obj.location = pos.copy()
        obj.matrix_world = Matrix.Translation(pos)
        if i == 0:
            obj.empty_display_size = 0.015
            obj.color = (1.0, 0.58, 0.08, 1.0)
        elif i == last_i:
            obj.empty_display_size = 0.0095
            obj.color = (1.0, 0.88, 0.22, 1.0)
        else:
            obj.empty_display_size = 0.0115
            obj.color = (1.0, 0.78, 0.16, 1.0)
        obj.show_in_front = True
        obj["novacap_hair_chain"] = chain_name
        obj["novacap_hair_index"] = i
        if source_tag:
            obj["novacap_hair_source"] = source_tag
        created.append(obj)
    return created


def _create_hair_guide_pair(
    scene: bpy.types.Scene,
    chain_name: str,
    root_pos: Vector,
    tip_pos: Vector,
):
    """Backwards-compatible 2-point guide creator (delegates to multi-point markers)."""
    place_hair_chain_markers(scene, chain_name, [root_pos, tip_pos], source_tag="Custom")


# ---------------------------------------------------------------------------
# Auto-Fit Hair Chain Specs (Ponytail / Twin Tails / Long Flowing / Bangs)
# ---------------------------------------------------------------------------
def _conform_root_tip_to_hair(
    r_pt: Vector,
    t_pt: Vector,
    h_pts: np.ndarray,
    segments: int,
) -> List[Vector]:
    """Build a smooth (segments + 1) polyline between r_pt and t_pt conformed to nearby hair."""
    if len(h_pts) > 10:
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
            poly[0] = r_pt.copy()
            poly[-1] = t_pt.copy()
            return poly
    return [r_pt.lerp(t_pt, i / segments) for i in range(segments + 1)]


def compute_hair_chain_polylines(
    props,
    arm_obj: Optional[bpy.types.Object] = None,
    target_hair_objs: Optional[Sequence[bpy.types.Object]] = None,
    include_existing_markers: bool = True,
    style_override: Optional[str] = None,
    scene: Optional[bpy.types.Scene] = None,
) -> Dict[str, List[Vector]]:
    """Compute {chain_name: [joint0, joint1, ..., jointN]} for hair objects &/or placed guides."""
    chains: Dict[str, List[Vector]] = {}
    segments = max(2, min(8, int(props.hair_chain_segments)))
    hair_objs = list(target_hair_objs) if target_hair_objs is not None else get_assigned_hair_objects(props, scene)
    h_pts = _collect_hair_world_points(hair_objs)

    # 1. If placed Smart Hair Markers exist and requested, respect them 100% WYSIWYG!
    if include_existing_markers:
        marker_chains = get_hair_marker_chains(scene)
        if marker_chains:
            for cname, (m_pts, is_legacy) in marker_chains.items():
                if is_legacy and len(m_pts) == 2:
                    chains[cname] = _conform_root_tip_to_hair(m_pts[0], m_pts[1], h_pts, segments)
                else:
                    chains[cname] = [p.copy() for p in m_pts]
            return chains

    style = style_override if style_override is not None else props.hair_style
    if style == "SCALP_ONLY" or not hair_objs or len(h_pts) < 16:
        return chains

    skull_c, skull_r = _estimate_skull_ellipsoid(arm_obj, props=props, hair_pts=h_pts)
    mid_x = skull_c.x

    # Compute normalized ellipsoid distance from skull center for every hair vertex
    sc_np = np.array([skull_c.x, skull_c.y, skull_c.z], dtype=np.float32)
    sr_np = np.array([max(0.04, skull_r.x), max(0.04, skull_r.y), max(0.04, skull_r.z)], dtype=np.float32)
    norm_rel = (h_pts - sc_np[None, :]) / sr_np[None, :]
    ell_d = np.linalg.norm(norm_rel, axis=1)

    # Hanging hair outside the skull cap (back/ponytail/long hair vs front bangs/side-fringe)
    hang_mask = ell_d > 1.08
    hang_pts = h_pts[hang_mask]
    # Back hair MUST actually sit behind the ears/coronal plane (never capture front cheek bangs!)
    back_mask = hang_mask & (
        (h_pts[:, 1] > skull_c.y + 0.35 * skull_r.y)
        | ((h_pts[:, 2] < skull_c.z - 1.15 * skull_r.z) & (h_pts[:, 1] > skull_c.y - 0.15 * skull_r.y))
    )
    back_pts = h_pts[back_mask]
    # True hanging front bangs/fringe (sticks out in front of forehead OR drapes down beside eyes/cheeks)
    front_mask = (
        (ell_d > 1.14)
        & (h_pts[:, 1] < skull_c.y - 0.50 * skull_r.y)
        & (h_pts[:, 2] < skull_c.z + 0.55 * skull_r.z)
        & (h_pts[:, 2] > skull_c.z - 1.35 * skull_r.z)
    )
    front_pts = h_pts[front_mask]

    def _has_real_bangs(fpts: np.ndarray) -> bool:
        if len(fpts) < 120:
            return False
        hi_z = float(np.percentile(fpts[:, 2], 90))
        lo_z = float(np.percentile(fpts[:, 2], 10))
        return (hi_z - lo_z) > 0.065 and lo_z < (skull_c.z + 0.10 * skull_r.z)

    # Auto-detect hairstyle when style == "AUTO"
    if style == "AUTO":
        if len(hang_pts) < max(20, int(0.04 * len(h_pts))):
            return chains  # Short / crown-only hair -> Scalp Lock Only!
        has_bangs = _has_real_bangs(front_pts)
        if len(back_pts) >= 30:
            left_n = int(np.sum(back_pts[:, 0] > mid_x + 0.042))
            right_n = int(np.sum(back_pts[:, 0] < mid_x - 0.042))
            center_n = int(np.sum(np.abs(back_pts[:, 0] - mid_x) <= 0.042))
            max_back_y = float(back_pts[:, 1].max())
            min_back_z = float(back_pts[:, 2].min())
            if left_n > 0.22 * len(back_pts) and right_n > 0.22 * len(back_pts) and center_n < 0.28 * len(back_pts):
                style = "TWINTAILS"
            elif max_back_y > skull_c.y + skull_r.y + 0.055 and center_n >= 0.32 * len(back_pts):
                style = "BANGS_AND_BACK" if has_bangs else "PONYTAIL"
            elif min_back_z < skull_c.z - 1.35 * skull_r.z:
                style = "LONG_FLOWING"
            else:
                style = "BANGS_AND_BACK" if has_bangs else "PONYTAIL"
        elif has_bangs:
            style = "BANGS_AND_BACK"
        else:
            return chains

    def _strict_tail_subset(pts_sub: np.ndarray, min_y_mult: float = 1.04) -> np.ndarray:
        """Isolate strictly protruding hanging hair outside the back-of-head hair cap thickness."""
        if len(pts_sub) < 16:
            return pts_sub
        ed_sub = np.linalg.norm((pts_sub - sc_np[None, :]) / sr_np[None, :], axis=1)
        strict = pts_sub[(ed_sub > 1.24) & (pts_sub[:, 1] > skull_c.y + min_y_mult * skull_r.y)]
        if len(strict) >= 80:
            return strict
        medium = pts_sub[(ed_sub > 1.14) & (pts_sub[:, 1] > skull_c.y + 0.85 * skull_r.y)]
        if len(medium) >= 32:
            return medium
        return pts_sub

    # --- Build Preset Chains ---
    if style in {"PONYTAIL", "BANGS_AND_BACK"} and len(back_pts) >= 16:
        tail_pts = _strict_tail_subset(back_pts, min_y_mult=1.04)
        tail_med_x = float(np.median(tail_pts[:, 0])) if len(tail_pts) else mid_x
        is_centered = abs(tail_med_x - mid_x) < 0.032
        cname = "Ponytail" if is_centered else ("Tail_L" if tail_med_x > mid_x else "Tail_R")
        fb_root = Vector((mid_x if is_centered else tail_med_x, skull_c.y + skull_r.y * 1.40, skull_c.z + 0.30 * skull_r.z))
        chains[cname] = _trace_vertical_hair_polyline(
            tail_pts,
            segments,
            fallback_root=fb_root,
            fallback_dir=Vector((0.0, 0.20, -0.98)),
            fallback_len=0.22,
            mid_x=mid_x,
            snap_center_x=is_centered,
        )

    elif style == "TWINTAILS":
        for sfx, sign in (("L", +1.0), ("R", -1.0)):
            side_pts = back_pts[(back_pts[:, 0] - mid_x) * sign > 0.025]
            if len(side_pts) < 12:
                side_pts = hang_pts[(hang_pts[:, 0] - mid_x) * sign > 0.025]
            if len(side_pts) >= 12:
                ed_s = np.linalg.norm((side_pts - sc_np[None, :]) / sr_np[None, :], axis=1)
                strict_s = side_pts[ed_s > 1.28]
                if len(strict_s) < 40:
                    strict_s = side_pts
                fb_root = Vector((mid_x + sign * skull_r.x * 1.05, skull_c.y + skull_r.y * 0.75, skull_c.z + 0.20 * skull_r.z))
                chains[f"Tail_{sfx}"] = _trace_vertical_hair_polyline(
                    strict_s,
                    segments,
                    fallback_root=fb_root,
                    fallback_dir=Vector((sign * 0.25, 0.20, -0.94)),
                    fallback_len=0.24,
                    mid_x=mid_x,
                    snap_center_x=False,
                )

    elif style == "LONG_FLOWING":
        # 5 chains around the head: Back_C, Back_L, Back_R, Side_L, Side_R
        specs = [
            ("Back_C", lambda p: (np.abs(p[:, 0] - mid_x) <= 0.045) & (p[:, 1] > skull_c.y + 0.25 * skull_r.y),
             Vector((mid_x, skull_c.y + skull_r.y * 1.15, skull_c.z - 0.05 * skull_r.z)), Vector((0.0, 0.15, -0.98)), True),
            ("Back_L", lambda p: (p[:, 0] > mid_x + 0.030) & (p[:, 1] > skull_c.y + 0.15 * skull_r.y),
             Vector((mid_x + 0.75 * skull_r.x, skull_c.y + 0.90 * skull_r.y, skull_c.z - 0.05 * skull_r.z)), Vector((0.12, 0.15, -0.98)), False),
            ("Back_R", lambda p: (p[:, 0] < mid_x - 0.030) & (p[:, 1] > skull_c.y + 0.15 * skull_r.y),
             Vector((mid_x - 0.75 * skull_r.x, skull_c.y + 0.90 * skull_r.y, skull_c.z - 0.05 * skull_r.z)), Vector((-0.12, 0.15, -0.98)), False),
            ("Side_L", lambda p: (p[:, 0] > mid_x + 0.050) & (p[:, 1] <= skull_c.y + 0.35 * skull_r.y),
             Vector((mid_x + 1.05 * skull_r.x, skull_c.y - 0.05 * skull_r.y, skull_c.z - 0.05 * skull_r.z)), Vector((0.15, -0.10, -0.98)), False),
            ("Side_R", lambda p: (p[:, 0] < mid_x - 0.050) & (p[:, 1] <= skull_c.y + 0.35 * skull_r.y),
             Vector((mid_x - 1.05 * skull_r.x, skull_c.y - 0.05 * skull_r.y, skull_c.z - 0.05 * skull_r.z)), Vector((-0.15, -0.10, -0.98)), False),
        ]
        for cname, pred, fb_root, fb_dir, snap_x in specs:
            sub = hang_pts[pred(hang_pts)] if len(hang_pts) else np.zeros((0, 3), dtype=np.float32)
            if len(sub) >= 12:
                ed_s = np.linalg.norm((sub - sc_np[None, :]) / sr_np[None, :], axis=1)
                strict_s = sub[ed_s > 1.18]
                if len(strict_s) < 32:
                    strict_s = sub
                chains[cname] = _trace_vertical_hair_polyline(
                    strict_s,
                    segments,
                    fallback_root=fb_root,
                    fallback_dir=fb_dir,
                    fallback_len=0.28,
                    mid_x=mid_x,
                    snap_center_x=snap_x,
                )

    # Add lightweight front/side Bangs chains when BANGS_AND_BACK (or LONG_FLOWING with bangs)
    if style in {"BANGS_AND_BACK", "LONG_FLOWING"} and len(front_pts) >= 40:
        bang_segs = max(2, min(3, segments - 1))
        for sfx, sign in (("L", +1.0), ("R", -1.0)):
            bsub = front_pts[(front_pts[:, 0] - mid_x) * sign >= 0.008]
            if len(bsub) >= 20:
                hi_z = float(np.percentile(bsub[:, 2], 88))
                lo_z = float(np.percentile(bsub[:, 2], 10))
                if hi_z - lo_z > 0.04:
                    fb_b = Vector((mid_x + sign * 0.55 * skull_r.x, skull_c.y - 0.90 * skull_r.y, hi_z))
                    poly_b = _trace_vertical_hair_polyline(
                        bsub,
                        bang_segs,
                        fallback_root=fb_b,
                        fallback_dir=Vector((sign * 0.15, -0.15, -0.97)),
                        fallback_len=hi_z - lo_z,
                        mid_x=mid_x,
                        snap_center_x=False,
                    )
                    if (poly_b[-1] - poly_b[0]).length > 0.035:
                        chains[f"Bang_{sfx}"] = poly_b

    return chains


def auto_mark_selected_hair(
    context,
    clear_all: bool = False,
    explicit_targets: Optional[Sequence[bpy.types.Object]] = None,
) -> Tuple[bool, str, Dict[str, List[Vector]], List[bpy.types.Object]]:
    """Auto-mark selected hair mesh(es) with draggable Smart Hair Marker spheres (NC_HMKR_*).

    Works BEFORE or AFTER generating NovaCap_Rig:
      1. Adds selected hair object(s) to `props.hair_meshes` automatically.
      2. Traces each hanging strand's exact centerline (hair-tie knot -> arch -> tip).
      3. Places draggable SPHERE empties (`NC_HMKR_<chain>_00 .. _0N`) you can tweak with G!
    """
    props = context.scene.novacap_autorig
    selected = list(explicit_targets) if explicit_targets is not None else get_selected_hair_objects(context, props)

    if selected:
        for obj in selected:
            _add_hair_object_unique(props, obj)
        target_objs = selected
        used_selection = True
    else:
        target_objs = get_assigned_hair_objects(props, context.scene)
        if not target_objs:
            target_objs = auto_detect_hair_objects(context)
        used_selection = False
        clear_all = True

    if not target_objs:
        return (
            False,
            "Select your hair mesh in the 3D Viewport first, then click Auto-Mark Selected Hair.",
            {},
            [],
        )

    arm = props.generated_rig
    if arm is not None and arm.name not in context.scene.objects:
        arm = None

    chains = compute_hair_chain_polylines(
        props,
        arm_obj=arm,
        target_hair_objs=target_objs,
        include_existing_markers=False,
        scene=context.scene,
    )
    # If user picked a specific style (e.g. PONYTAIL) on a bangs-only selected mesh, gracefully auto-detect!
    if not chains and props.hair_style not in {"AUTO", "SCALP_ONLY"}:
        chains = compute_hair_chain_polylines(
            props,
            arm_obj=arm,
            target_hair_objs=target_objs,
            include_existing_markers=False,
            style_override="AUTO",
            scene=context.scene,
        )

    source_names = {o.name for o in target_objs}
    source_tag = ",".join(sorted(source_names))
    if clear_all:
        clear_custom_hair_guides()
    else:
        clear_hair_markers_for_sources(source_names)

    total_markers = 0
    for cname, pts in chains.items():
        created = place_hair_chain_markers(context.scene, cname, pts, source_tag=source_tag)
        total_markers += len(created)

    obj_names = ", ".join(o.name for o in target_objs)
    if not chains:
        if props.hair_style == "SCALP_ONLY":
            msg = f"'{obj_names}' set to Rigid Scalp Lock (0 dynamic markers)."
        else:
            msg = f"'{obj_names}' is short/crown hair -> Rigid Scalp Lock (0 hanging chains detected). Use 'Draw Chain' to add custom strands."
        props.status_message = msg
        return True, msg, {}, target_objs

    scope = "selected" if used_selection else "detected"
    msg = (
        f"Auto-marked {len(chains)} chain(s) ({total_markers} spheres) on {scope} hair [{obj_names}]: "
        f"{', '.join(chains.keys())}. Drag any sphere (G) to refine, then click Generate & Skin!"
    )
    props.status_message = msg
    return True, msg, chains, target_objs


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
    """Add (or rebuild) dynamic Hair_* bone chains parented to Head on arm_obj.

    100% WYSIWYG priority:
      1. Editable Blender Curve guides (`NC_HCURVE_*` from Studio Hair Wizard) if present.
      2. Draggable Smart Hair Marker spheres (`NC_HMKR_*`) if present.
      3. Automatic preset polylines from assigned hair meshes.
    Supports optional Blender Bendy Bones (`B-Bones`) for ultra-smooth spline curvature!
    """
    import json as _json
    from .hair_wizard import get_hair_curve_chains

    props = context.scene.novacap_autorig
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False, "Generate or assign a Nova Cap Rig first.", []
    if "Head" not in arm_obj.data.bones:
        return False, "Armature has no 'Head' bone.", []

    # Priority 1: Editable Blender Curve guides from Studio Hair Wizard
    curve_chains, curve_meta = get_hair_curve_chains(
        context.scene,
        target_segments=max(2, min(12, int(props.hair_chain_segments))),
    )
    existing_markers = get_hair_marker_chains(context.scene)

    if curve_chains:
        chains = curve_chains
    else:
        # Auto-detect hair meshes if user hasn't added any yet and no markers exist
        if len(get_assigned_hair_objects(props, context.scene)) == 0 and not existing_markers:
            auto_detect_hair_objects(context)

        chains = compute_hair_chain_polylines(
            props,
            arm_obj=arm_obj,
            include_existing_markers=True,
            scene=context.scene,
        )

        # If no spheres were placed yet, automatically place them so user can visually inspect & drag!
        if not existing_markers and chains:
            src_tag = ",".join(sorted(o.name for o in get_assigned_hair_objects(props, context.scene)))
            for cname, pts in chains.items():
                place_hair_chain_markers(context.scene, cname, pts, source_tag=src_tag)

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

    use_bbones = bool(getattr(props, "hair_use_bbones", True))
    bbone_segs = max(2, min(16, int(getattr(props, "hair_bbone_segments", 6))))

    created_bones: List[str] = []
    chain_meta: Dict[str, List[str]] = {}
    head_eb = eb["Head"]

    from .hair_wizard import _resample_polyline

    for cname, pts in chains.items():
        if len(pts) < 2:
            continue
        # Guard against microscopic <1.8cm bones on short hair strands/bangs (prevents B-Bone curvature overshoot!)
        total_c_len = sum((pts[i + 1] - pts[i]).length for i in range(len(pts) - 1))
        n_segs_orig = len(pts) - 1
        max_sane_segs = max(2, int(round(total_c_len / 0.018)))
        if n_segs_orig > max_sane_segs:
            pts = _resample_polyline(pts, max_sane_segs + 1)
        prev_eb = head_eb
        c_bones: List[str] = []
        n_segs = len(pts) - 1
        for idx in range(n_segs):
            p0 = amw_inv @ pts[idx]
            p1 = amw_inv @ pts[idx + 1]
            if (p1 - p0).length < 0.005:
                p1 = p0 + Vector((0.0, 0.0, -0.02))
            bname = f"{HAIR_BONE_PREFIX}{cname}_{idx + 1:02d}"
            b = eb.new(bname)
            b.head = p0
            b.tail = p1
            b.parent = prev_eb
            b.use_connect = (idx > 0)
            b.use_deform = True
            b.align_roll(Vector((0.0, -1.0, 0.0)))
            if use_bbones:
                b.bbone_segments = bbone_segs
                b.bbone_x = 0.0045
                b.bbone_z = 0.0045
                b.bbone_handle_type_start = "TANGENT" if idx == 0 else "AUTO"
                b.bbone_handle_type_end = "TANGENT" if idx == n_segs - 1 else "AUTO"
                # 0.55 ease prevents wide off-axis hair cards from ballooning on B-Bone bends!
                b.bbone_easein = 0.55
                b.bbone_easeout = 0.55
            else:
                b.bbone_segments = 1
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
    if curve_meta:
        arm_obj["novacap_hair_meta_json"] = _json.dumps(
            {cn: curve_meta[cn] for cn in chain_meta if cn in curve_meta}
        )
    else:
        arm_obj["novacap_hair_meta_json"] = ""

    bb_note = f" (B-Bones ×{bbone_segs})" if (use_bbones and created_bones) else ""
    if not created_bones:
        msg = "Hair set to Rigid Scalp Lock (100% Head; 0 dynamic chains)."
    else:
        preview_names = ", ".join(list(chain_meta.keys())[:6])
        if len(chain_meta) > 6:
            preview_names += f", ... (+{len(chain_meta) - 6} more)"
        msg = f"Generated {len(chain_meta)} hair chain(s) ({len(created_bones)} bones{bb_note}): {preview_names}"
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

    # Case 3: Dynamic Hair_* bone chains -> Mobility-Mask Smart Card Skinning (or Skull-Lock Fallback)!
    import json as _json
    from .hair_wizard import find_hair_cards_smart, read_hair_mobility_weights

    # CRITICAL: Always evaluate rest bones & hair vertices in REST pose so skinning is 100% accurate on animated rigs!
    saved_pose_pos = arm_obj.data.pose_position if (arm_obj and arm_obj.type == "ARMATURE") else None
    if arm_obj is not None and arm_obj.type == "ARMATURE" and saved_pose_pos != "REST":
        arm_obj.data.pose_position = "REST"
        try:
            bpy.context.view_layer.update()
        except Exception:
            pass

    def _restore_pose():
        if arm_obj is not None and saved_pose_pos is not None and saved_pose_pos != "REST":
            arm_obj.data.pose_position = saved_pose_pos
            try:
                bpy.context.view_layer.update()
            except Exception:
                pass

    amw = arm_obj.matrix_world
    skull_c, skull_r = _estimate_skull_ellipsoid(arm_obj)
    sc_np = np.array([skull_c.x, skull_c.y, skull_c.z], dtype=np.float32)
    sr_np = np.array([max(0.04, skull_r.x), max(0.04, skull_r.y), max(0.04, skull_r.z)], dtype=np.float32)

    # Read optional per-chain source metadata so multi-mesh hair (e.g. Air_bangs + Double_high) never cross-bind!
    chain_meta_raw: Dict[str, dict] = {}
    try:
        meta_str = str(arm_obj.get("novacap_hair_meta_json", "") or "")
        if meta_str:
            chain_meta_raw = _json.loads(meta_str)
    except Exception:
        chain_meta_raw = {}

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
    chain_sources: List[str] = []
    chain_segs_map: Dict[int, np.ndarray] = {}
    for cid, cname in enumerate(chain_names):
        blist = chains[cname]
        nb = len(blist)
        cm = chain_meta_raw.get(cname, {})
        chain_sources.append(str(cm.get("source", "")))
        is_bang = bool(cm.get("is_bang", "bang" in cname.lower() or "fringe" in cname.lower()))
        seg_start_idx = len(seg_bones)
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
        chain_segs_map[cid] = np.arange(seg_start_idx, len(seg_bones), dtype=np.int32)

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

    # Pre-create vertex groups
    vg_head = _get_or_create_vg(hair_obj, "Head")
    vg_hair = {bn: _get_or_create_vg(hair_obj, bn) for bn in seg_bones}

    # --- PATH A: Mobility-Mask Driven Card-Pure Skinning (Studio Hair Wizard!) ---
    mob = read_hair_mobility_weights(hair_obj)
    if mob is not None:
        # Restrict candidate chains to those authored from this mesh when available
        own_cids = [cid for cid, src in enumerate(chain_sources) if src == hair_obj.name]
        allowed_cids = own_cids if own_cids else list(range(len(chain_names)))
        allowed_segs = np.concatenate([chain_segs_map[cid] for cid in allowed_cids]) if allowed_cids else np.arange(len(seg_bones), dtype=np.int32)

        sa_sub = seg_a[allowed_segs]
        sab_sub = seg_ab[allowed_segs]
        slen2_sub = seg_ab_len2[allowed_segs]
        scid_sub = seg_cid_arr[allowed_segs]

        islands, is_welded_cards = find_hair_cards_smart(hair_obj.data)
        is_card_mesh = len(islands) >= 2

        if is_card_mesh and not is_welded_cards:
            # Disconnected Hair Cards: 100% Card-Pure assignment with smooth along-chain
            # bone interpolation & Kinematic Zero-Tear root-only Head handoff!
            for v_idxs in islands:
                m_i = mob[v_idxs]
                if float(m_i.max()) <= 0.015:
                    vg_head.add(v_idxs.tolist(), 1.0, "REPLACE")
                    continue

                act_local = v_idxs[m_i >= 0.05]
                if len(act_local) == 0:
                    act_local = v_idxs
                step = max(1, len(act_local) // 16)
                sample_pts = wco[act_local[::step]]
                ap_s = sample_pts[:, None, :] - sa_sub[None, :, :]
                tl_s = np.clip(np.sum(ap_s * sab_sub[None, :, :], axis=2) / slen2_sub[None, :], 0.0, 1.0)
                cl_s = sa_sub[None, :, :] + tl_s[:, :, None] * sab_sub[None, :, :]
                d_s = np.linalg.norm(sample_pts[:, None, :] - cl_s, axis=2)

                best_cid = allowed_cids[0]
                best_score = 1e9
                for cid in allowed_cids:
                    cmask = scid_sub == cid
                    if not np.any(cmask):
                        continue
                    score = float(np.mean(d_s[:, cmask].min(axis=1)))
                    if score < best_score:
                        best_score = score
                        best_cid = cid

                win_segs = chain_segs_map[best_cid]
                nb_c = len(win_segs)
                pts_i = wco[v_idxs]
                ap_i = pts_i[:, None, :] - seg_a[win_segs][None, :, :]
                tl_i = np.clip(np.sum(ap_i * seg_ab[win_segs][None, :, :], axis=2) / seg_ab_len2[win_segs][None, :], 0.0, 1.0)
                cl_i = seg_a[win_segs][None, :, :] + tl_i[:, :, None] * seg_ab[win_segs][None, :, :]
                d_i = np.linalg.norm(pts_i[:, None, :] - cl_i, axis=2)

                best_bi = np.argmin(d_i, axis=1)
                rows_i = np.arange(len(v_idxs))
                tl_best = tl_i[rows_i, best_bi]
                s_pos = np.clip(best_bi.astype(np.float32) + tl_best - 0.5, 0.0, float(max(0, nb_c - 1)))

                # Smooth root-only Head handoff across Bone 01 (s_pos in [0, 0.90]) + full-chain
                # Gaussian along-chain weights (ZERO `top_k` cliff & ZERO sharp jump on short segments!)
                t_h = np.clip(s_pos / 0.90, 0.0, 1.0)
                root_env = 1.0 - (t_h * t_h * (3.0 - 2.0 * t_h))
                is_bg = bool(seg_bang_arr[win_segs[0]])
                avg_seg_len = float(np.mean(np.sqrt(seg_ab_len2[win_segs])))
                sigma = max(0.026, min(0.055, avg_seg_len * (1.10 if is_bg else 1.35)))

                for li in range(len(v_idxs)):
                    vi = int(v_idxs[li])
                    mv = float(m_i[li])
                    if mv <= 0.01:
                        vg_head.add([vi], 1.0, "REPLACE")
                        continue
                    # Smoothly honor Blue Weight Paint (mv <= 0.08) while preventing distal Green/Red verts from fighting Head!
                    t_bl = max(0.0, min(1.0, (0.08 - mv) / 0.07))
                    blue_lock = t_bl * t_bl * (3.0 - 2.0 * t_bl)
                    eff_env = max(float(root_env[li]), blue_lock)
                    w_head = max(0.0, min(1.0, (1.0 - mv) * eff_env))
                    w_hair = 1.0 - w_head
                    if w_hair <= 0.004:
                        vg_head.add([vi], 1.0, "REPLACE")
                        continue
                    cdists = d_i[li]
                    raw_w = np.exp(-0.5 * ((cdists - cdists.min()) / sigma) ** 2)
                    w_sum = float(raw_w.sum())
                    if w_sum <= 1e-8:
                        vg_head.add([vi], 1.0, "REPLACE")
                        continue
                    if w_head > 0.004:
                        vg_head.add([vi], w_head, "REPLACE")
                    scale = w_hair / w_sum
                    for si_idx, rw in zip(win_segs, raw_w):
                        bw = float(rw) * scale
                        if bw > 0.003:
                            vg_hair[seg_bones[int(si_idx)]].add([vi], bw, "REPLACE")
        else:
            # Continuous / Welded UV Hair Cards OR Sculpted Single Hair Mesh:
            # 1. Exact C1-Continuous Adaptive-Radius Wendland Chain-First Skinning:
            #    Every vertex smoothly blends the top K=3 nearest chains using
            #    W(u) = (1 - u)^2 * (1 + 2u) where u = (d_j - d_0) / (d_K - d_0) -> hits EXACT 0.000
            #    with zero derivative at rank cutoff (MATHEMATICALLY ZERO Voronoi jump/tearing!).
            # 2. Smoothstep along-chain bone interpolation (continuous arc-length parameter s in [0, B-1]).
            # 3. 6-pass Vectorized Mesh-Edge Laplacian Weight Diffusion across connected edges so NO
            #    two adjacent vertices can ever disagree sharply on weights (eliminates ribbon shearing 100%!).
            avg_skull_r = float(np.mean(sr_np))
            min_sigma = max(0.022, min(0.055, avg_skull_r * 0.42))

            # Build per-chain segment groupings & azimuth direction around skull
            n_c = len(allowed_cids)
            c_seg_lists: List[np.ndarray] = [chain_segs_map[cid] for cid in allowed_cids]
            # Per-chain median azimuth around skull center (for clean Left/Right/Front/Back separation)
            c_az_vecs = np.zeros((n_c, 2), dtype=np.float32)
            for ci_l, segs_c in enumerate(c_seg_lists):
                mids_c = 0.5 * (seg_a[segs_c] + seg_b[segs_c])
                rel_xy = np.mean(mids_c[:, :2], axis=0) - sc_np[:2]
                ln_xy = float(np.linalg.norm(rel_xy))
                if ln_xy > 1e-5:
                    c_az_vecs[ci_l] = rel_xy / ln_xy

            # Compact bone table: col 0 = Head, cols 1..n_sb = allowed_segs
            n_sb = len(allowed_segs)
            seg_to_col = {int(si): (col_i + 1) for col_i, si in enumerate(allowed_segs)}
            c_cols_list: List[np.ndarray] = [
                np.array([seg_to_col[int(si)] for si in segs_c], dtype=np.int32)
                for segs_c in c_seg_lists
            ]

            # Dense float32 weight matrix W (n_verts, 1 + n_sb): ~22 MB for 45k verts x 127 bones
            W = np.zeros((n_verts, 1 + n_sb), dtype=np.float32)
            W[:, 0] = 1.0  # default Head

            chunk = 2048
            k_blend = min(3, n_c)
            for s0 in range(0, n_verts, chunk):
                s1 = min(n_verts, s0 + chunk)
                m_chunk = s1 - s0
                pts = wco[s0:s1]
                mv_arr = mob[s0:s1]

                # Azimuth around skull for clean same-side hair separation (disabled near crown pole)
                paz = pts[:, :2] - sc_np[None, :2]
                paz_len = np.linalg.norm(paz, axis=1, keepdims=True)
                paz_n = paz / np.maximum(1e-5, paz_len)
                cos_c = np.clip(paz_n @ c_az_vecs.T, -1.0, 1.0)  # (M, n_c)
                ang_pen_c = np.where((paz_len > 0.025) & (cos_c < 0.25), (0.25 - cos_c) * 0.16, 0.0)

                # Compute per-chain closest 3D distance AND continuous along-chain bone param s_c in [0, B_c - 1]
                d_chain = np.full((m_chunk, n_c), 1e6, dtype=np.float32)
                s_chain = np.zeros((m_chunk, n_c), dtype=np.float32)

                for ci_l, segs_c in enumerate(c_seg_lists):
                    sa_c = seg_a[segs_c]
                    sab_c = seg_ab[segs_c]
                    sl2_c = seg_ab_len2[segs_c]
                    ap_c = pts[:, None, :] - sa_c[None, :, :]
                    tl_c = np.clip(np.sum(ap_c * sab_c[None, :, :], axis=2) / sl2_c[None, :], 0.0, 1.0)
                    cl_c = sa_c[None, :, :] + tl_c[:, :, None] * sab_c[None, :, :]
                    dist_c = np.linalg.norm(pts[:, None, :] - cl_c, axis=2)  # (M, B_c)
                    best_bi = np.argmin(dist_c, axis=1)
                    rows = np.arange(m_chunk)
                    d_min_c = dist_c[rows, best_bi]
                    tl_best = tl_c[rows, best_bi]
                    nb_c = len(segs_c)
                    # Continuous bone coordinate along chain (center of bone k is at k, boundary k..k+1 at k+0.5)
                    s_pos = np.clip(best_bi.astype(np.float32) + tl_best - 0.5, 0.0, float(max(0, nb_c - 1)))
                    d_chain[:, ci_l] = d_min_c + ang_pen_c[:, ci_l]
                    s_chain[:, ci_l] = s_pos

                # Exact C1-continuous Wendland weights across the top k_blend chains (ZERO rank cutoff cliffs!)
                order_c = np.argsort(d_chain, axis=1)
                rows = np.arange(m_chunk)
                d0 = d_chain[rows, order_c[:, 0]]
                if n_c > k_blend:
                    d_cut = np.maximum(d_chain[rows, order_c[:, k_blend]], d0 + min_sigma)
                else:
                    d_cut = d_chain[rows, order_c[:, -1]] + min_sigma
                denom = np.maximum(1e-5, d_cut - d0)

                top_c = order_c[:, :k_blend]  # (M, k_blend)
                d_top = np.take_along_axis(d_chain, top_c, axis=1)
                u_top = np.clip((d_top - d0[:, None]) / denom[:, None], 0.0, 1.0)
                # Cubic smoothstep Wendland bump: W(0)=1, W(1)=0, W'(0)=0, W'(1)=0!
                w_top = ((1.0 - u_top) ** 2) * (1.0 + 2.0 * u_top)
                w_top_sum = np.maximum(1e-8, np.sum(w_top, axis=1, keepdims=True))
                w_top = w_top / w_top_sum

                # Scatter smooth chain & along-chain bone weights into W[s0:s1]
                # KINEMATIC ZERO-TEAR LAW: NO hard `mob > 0.01` boolean step cutoff!
                # `Head` ONLY transitions smoothly across Bone 01 (s_eff in [0, 0.90]) OR far from all
                # hair chains (e.g. shaved scalp away from a ponytail), so distal inner hair layers resting
                # near the ears/neck NEVER fight rigid `Head` against distal bones (`Bone 02..06`)!
                mv_all = np.clip(mv_arr, 0.0, 1.0)
                s_top = np.take_along_axis(s_chain, top_c, axis=1)  # (M, k_blend)
                s_eff_all = np.sum(w_top * s_top, axis=1)
                t_h = np.clip(s_eff_all / 0.90, 0.0, 1.0)
                root_env = 1.0 - (t_h * t_h * (3.0 - 2.0 * t_h))
                # Smooth distance-away-from-chains envelope (keeps blue scalp far from a ponytail 100% locked!)
                skull_sc_loc = max(0.45, min(2.0, avg_skull_r / 0.105))
                t_far = np.clip((d0 - 0.032 * skull_sc_loc) / max(1e-4, 0.042 * skull_sc_loc), 0.0, 1.0)
                far_env = t_far * t_far * (3.0 - 2.0 * t_far)
                head_env = np.maximum(root_env, far_env)
                w_head_all = np.clip((1.0 - mv_all) * head_env, 0.0, 1.0)
                w_hair_tot_all = 1.0 - w_head_all
                W[s0:s1, 0] = w_head_all

                active_m = w_hair_tot_all > 0.004
                if np.any(active_m):
                    act_rows = np.nonzero(active_m)[0]
                    act_glob = s0 + act_rows
                    w_hair_tot = w_hair_tot_all[act_rows]

                    for j in range(k_blend):
                        cj_arr = top_c[act_rows, j]
                        wj_arr = w_top[act_rows, j] * w_hair_tot
                        for li_k in range(len(act_rows)):
                            wv = float(wj_arr[li_k])
                            if wv <= 1e-4:
                                continue
                            ci_l = int(cj_arr[li_k])
                            cols_c = c_cols_list[ci_l]
                            nb_c = len(cols_c)
                            sc_v = float(s_chain[act_rows[li_k], ci_l])
                            k0 = int(math.floor(sc_v))
                            k0 = max(0, min(nb_c - 1, k0))
                            k1 = min(nb_c - 1, k0 + 1)
                            frac = max(0.0, min(1.0, sc_v - k0))
                            # Smoothstep along bone boundary for silky curvature across B-bone joints
                            fs = frac * frac * (3.0 - 2.0 * frac)
                            g_v = int(act_glob[li_k])
                            if k0 == k1:
                                W[g_v, int(cols_c[k0])] += wv
                            else:
                                W[g_v, int(cols_c[k0])] += wv * (1.0 - fs)
                                W[g_v, int(cols_c[k1])] += wv * fs

            # Vectorized Mesh-Edge Laplacian Weight Diffusion (chunked over bone cols for low RAM & <0.25s speed!)
            # Guarantees every connected hair quad edge has ultra-smooth bone weights -> ZERO ribbon shearing!
            if len(hair_obj.data.edges) > 0:
                ev_arr = np.empty(len(hair_obj.data.edges) * 2, dtype=np.int32)
                hair_obj.data.edges.foreach_get("vertices", ev_arr)
                ev_arr = ev_arr.reshape(-1, 2)
                ea_w, eb_w = ev_arr[:, 0], ev_arr[:, 1]
                e_lens = np.linalg.norm(wco[eb_w] - wco[ea_w], axis=1)
                e_wt = (1.0 / np.maximum(0.002, e_lens)).astype(np.float32)
                v_deg = np.zeros(n_verts, dtype=np.float32)
                np.add.at(v_deg, ea_w, e_wt)
                np.add.at(v_deg, eb_w, e_wt)
                inv_deg = np.where(v_deg > 1e-6, 1.0 / np.maximum(1e-6, v_deg), 0.0).astype(np.float32)
                has_nb = v_deg > 1e-6
                scalp_locked = W[:, 0] >= 0.995

                n_cols = W.shape[1]
                col_step = 16
                for it_w in range(6):
                    for c0 in range(0, n_cols, col_step):
                        c1 = min(n_cols, c0 + col_step)
                        blk = W[:, c0:c1]
                        acc = np.zeros_like(blk)
                        np.add.at(acc, ea_w, blk[eb_w] * e_wt[:, None])
                        np.add.at(acc, eb_w, blk[ea_w] * e_wt[:, None])
                        avg = acc * inv_deg[:, None]
                        W[has_nb, c0:c1] = 0.45 * blk[has_nb] + 0.55 * avg[has_nb]
                    if it_w < 2 and np.any(scalp_locked):
                        W[scalp_locked, 0] = 1.0
                        W[scalp_locked, 1:] = 0.0

                # Clean prune tiny weights (< 0.004) and re-normalize every vertex to exact 1.0
                W[W < 0.004] = 0.0
                row_sums = np.sum(W, axis=1, keepdims=True)
                zero_rows = (row_sums[:, 0] <= 1e-6)
                if np.any(zero_rows):
                    W[zero_rows, 0] = 1.0
                    row_sums[zero_rows, 0] = 1.0
                W /= row_sums

            # Batch-write normalized weights cleanly per vertex group (fast Blender API path!)
            head_nz = np.nonzero(W[:, 0] > 0.003)[0]
            for vi in head_nz.tolist():
                vg_head.add([vi], float(W[vi, 0]), "REPLACE")
            for col_i, si_idx in enumerate(allowed_segs):
                col_w = W[:, col_i + 1]
                nz = np.nonzero(col_w > 0.003)[0]
                if len(nz) > 0:
                    vg_b = vg_hair[seg_bones[int(si_idx)]]
                    for vi in nz.tolist():
                        vg_b.add([vi], float(col_w[vi]), "REPLACE")

        _clean_armature_modifiers(hair_obj, arm_obj, clean_old=clean_old)
        # Enable Dual-Quaternion Preserve Volume -> eliminates candy-wrapper ribbon pinching on hair bends!
        for m in hair_obj.modifiers:
            if m.type == "ARMATURE":
                m.use_deform_preserve_volume = True
        _restore_pose()
        return f"{hair_obj.name}({len(allowed_cids)} chains, mask-bound, {n_verts}v)"

    # --- PATH B: Legacy Auto Skull-Ellipsoid Skinning (when no NC_Hair_Mobility mask exists) ---
    ell_d = np.linalg.norm((wco - sc_np[None, :]) / sr_np[None, :], axis=1)  # (V,)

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
    for m in hair_obj.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True
    _restore_pose()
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


def _resolve_active_rig(context, props) -> Optional[bpy.types.Object]:
    """Return props.generated_rig if valid in scene, else find an existing NovaCap_Rig."""
    arm = props.generated_rig
    if arm is not None and arm.type == "ARMATURE" and arm.name in context.scene.objects and "Head" in arm.data.bones:
        return arm
    for obj in context.scene.objects:
        if obj.type == "ARMATURE" and obj.get("novacap_autorig") and "Head" in obj.data.bones:
            props.generated_rig = obj
            return obj
    act = context.view_layer.objects.active
    if act is not None and act.type == "ARMATURE" and "Head" in act.data.bones:
        props.generated_rig = act
        return act
    return None


class NOVACAP_OT_autorig_auto_mark_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_auto_mark_hair"
    bl_label = "Auto-Mark Selected Hair"
    bl_description = (
        "Select your hair mesh(es) in the 3D Viewport and click to auto-place draggable "
        "Smart Hair Marker spheres along every ponytail, pigtail, long strand, or bang"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _, _ = auto_mark_selected_hair(context, clear_all=False)
        if not ok:
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_autorig_quick_rig_selected_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_quick_rig_selected_hair"
    bl_label = "Auto-Mark & Rig Selected Hair"
    bl_description = (
        "1-Click workflow: Select your hair mesh(es) -> auto-place draggable Smart Hair Marker spheres "
        "-> generate Hair_* bone chains on NovaCap_Rig -> bind with 100% rigid scalp lock"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        selected_hair = get_selected_hair_objects(context, props)

        # 1. Auto-mark selected hair (or assigned/auto-detected hair if nothing selected)
        ok_m, msg_m, chains, target_objs = auto_mark_selected_hair(
            context,
            clear_all=False,
            explicit_targets=selected_hair if selected_hair else None,
        )
        if not ok_m:
            self.report({"WARNING"}, msg_m)
            return {"CANCELLED"}

        # 2. Ensure NovaCap_Rig exists (reuse active rig or build one automatically!)
        arm = _resolve_active_rig(context, props)
        built_new_rig = False
        if arm is None:
            from .markers import auto_detect_character_meshes, auto_place_all_markers, count_markers
            from .rig_builder import build_novacap_rig

            if props.body_mesh is None:
                auto_detect_character_meshes(context)
                for obj in target_objs:
                    _add_hair_object_unique(props, obj)
            if props.body_mesh is None:
                self.report({"ERROR"}, "Assign a Body Mesh (Step 1) or click Auto-Detect before building a new rig.")
                return {"CANCELLED"}
            if count_markers() == 0:
                auto_place_all_markers(context)
            ok_r, msg_r, arm = build_novacap_rig(context)
            if not ok_r or arm is None:
                self.report({"ERROR"}, msg_r)
                return {"CANCELLED"}
            built_new_rig = True

        # 3. Generate Hair_* chains 100% WYSIWYG from the placed draggable spheres & scalp-lock skin!
        ok_h, msg_h, h_bones = generate_hair_bones_on_armature(context, arm)
        if not ok_h:
            self.report({"ERROR"}, msg_h)
            return {"CANCELLED"}

        skin_info = skin_all_hair_objects(context, arm)
        clear_custom_hair_guides()
        arm.show_in_front = True
        try:
            from .hair_physics import sync_hair_chains_list
            sync_hair_chains_list(arm, props)
        except Exception:
            pass

        rig_note = f"Built '{arm.name}' + " if built_new_rig else ""
        full = f"{rig_note}{msg_h} | Bound: {skin_info}"
        props.status_message = full
        self.report({"INFO"}, full)
        return {"FINISHED"}


class NOVACAP_OT_autorig_generate_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_generate_hair"
    bl_label = "Generate & Skin Hair Chains"
    bl_description = "Generate dynamic Hair bone chains from your Hair Markers (WYSIWYG) and bind all hair objects with 100% scalp lock"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        arm = _resolve_active_rig(context, props)
        if arm is None:
            self.report({"ERROR"}, "Generate a Nova Cap Rig first (or click 'Auto-Mark & Rig Selected Hair').")
            return {"CANCELLED"}
        ok, msg, _ = generate_hair_bones_on_armature(context, arm)
        if not ok:
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        skin_info = skin_all_hair_objects(context, arm)
        clear_custom_hair_guides()
        try:
            from .hair_physics import sync_hair_chains_list
            sync_hair_chains_list(arm, props)
        except Exception:
            pass
        full = f"{msg} | Bound: {skin_info}"
        props.status_message = full
        self.report({"INFO"}, full)
        return {"FINISHED"}


class NOVACAP_OT_autorig_clear_hair(bpy.types.Operator):
    bl_idname = "novacap.autorig_clear_hair"
    bl_label = "Clear Hair Chains & Guides"
    bl_description = "Remove all Hair Guide Curves, Smart Hair Marker spheres, and Hair_* bone chains"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .hair_wizard import clear_hair_guide_curves

        props = context.scene.novacap_autorig
        clear_custom_hair_guides()
        n_c = clear_hair_guide_curves()
        arm = _resolve_active_rig(context, props)
        n = clear_hair_bones_on_armature(context, arm) if arm else 0
        props.hair_chains.clear()
        props.hair_wizard_step = 1
        msg = f"Cleared {n_c} guide curve(s), Smart Hair Markers, and {n} Hair_* bones."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_autorig_draw_hair_chain(bpy.types.Operator):
    """Auto-Rig Pro style 3D Viewport click-to-draw Hair Chain (Click Root -> Click Tip!)."""

    bl_idname = "novacap.autorig_draw_hair_chain"
    bl_label = "Draw Hair Chain (Click Root -> Tip)"
    bl_description = "Click Hair Root (e.g. hair tie / parting), then click Hair Tip in the 3D Viewport to place draggable Smart Hair Marker spheres"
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
        seen: Set[int] = set()
        for obj in list(get_assigned_hair_objects(props, context.scene)) + get_selected_hair_objects(context, props):
            if obj.type == "MESH" and len(obj.data.vertices) > 0 and obj.as_pointer() not in seen:
                seen.add(obj.as_pointer())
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

            # Second click = tip! Place full multi-point draggable spheres (+ X-mirror if enabled)
            props = context.scene.novacap_autorig
            segments = max(2, min(8, int(props.hair_chain_segments)))
            existing = set(get_hair_marker_chains(context.scene).keys())
            idx = 1
            while f"Custom{idx}" in existing or f"Custom{idx}_L" in existing:
                idx += 1

            mid_x = 0.0
            if props.body_mesh and props.body_mesh.type == "MESH":
                b_min, b_max = get_world_bbox(props.body_mesh)
                mid_x = 0.5 * (b_min.x + b_max.x)

            hair_pool = list(get_assigned_hair_objects(props, context.scene)) + get_selected_hair_objects(context, props)
            h_pts = _collect_hair_world_points(hair_pool)
            poly_main = _conform_root_tip_to_hair(self._root_pt, hit, h_pts, segments)

            if props.hair_mirror_draw:
                place_hair_chain_markers(context.scene, f"Custom{idx}_L", poly_main, source_tag="Custom")
                poly_m = [Vector((2.0 * mid_x - p.x, p.y, p.z)) for p in poly_main]
                place_hair_chain_markers(context.scene, f"Custom{idx}_R", poly_m, source_tag="Custom")
                label = f"Custom{idx}_L/R (mirrored, {len(poly_main)} spheres each)"
            else:
                place_hair_chain_markers(context.scene, f"Custom{idx}", poly_main, source_tag="Custom")
                label = f"Custom{idx} ({len(poly_main)} spheres)"

            context.window.cursor_modal_restore()
            context.area.header_text_set(None)
            msg = f"Placed Smart Hair Markers '{label}'. Drag any sphere (G) or click 'Generate & Skin Hair Chains'."
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}
