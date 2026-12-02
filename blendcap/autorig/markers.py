"""Auto-Rig Pro style Smart Marker placement, viewport raycasting & mesh auto-detection."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
from bpy_extras import view3d_utils
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MARKER_COLLECTION = "NovaCap_Markers"
MARKER_PREFIX = "NC_MKR_"

# Marker specifications: key -> (label, symmetric_lr, center_in_volume, display_radius_frac, color_rgba)
# Symmetric markers are placed on Left (+X) side and automatically mirrored to Right (-X) when symmetry is on.
MARKER_SPECS: Dict[str, Tuple[str, bool, bool, float, Tuple[float, float, float, float]]] = {
    # Core 6 Body Markers (ARP-style fast workflow)
    "neck":          ("Neck",          False, True,  0.016, (0.20, 0.85, 1.00, 1.0)),
    "chin":          ("Chin",          False, False, 0.012, (0.20, 0.85, 1.00, 1.0)),
    "shoulder_l":    ("Shoulder (L)",  True,  True,  0.018, (0.25, 0.95, 0.45, 1.0)),
    "elbow_l":       ("Elbow (L)",     True,  True,  0.014, (0.25, 0.85, 0.45, 1.0)),
    "wrist_l":       ("Wrist (L)",     True,  True,  0.012, (0.25, 0.95, 0.45, 1.0)),
    "spine_root":    ("Spine Root",    False, True,  0.022, (1.00, 0.78, 0.18, 1.0)),
    "hip_l":         ("Hip (L)",       True,  True,  0.016, (1.00, 0.65, 0.20, 1.0)),
    "knee_l":        ("Knee (L)",      True,  True,  0.016, (1.00, 0.65, 0.20, 1.0)),
    "ankle_l":       ("Ankle (L)",     True,  True,  0.015, (1.00, 0.50, 0.20, 1.0)),
    "toe_l":         ("Toe (L)",       True,  False, 0.012, (1.00, 0.45, 0.20, 1.0)),
    "head_top":      ("Head Top",      False, False, 0.014, (0.35, 0.75, 1.00, 1.0)),

    # Face Markers (Eyes, Brows, Nose, Mouth, Jaw, Tongue)
    "eye_l":         ("Eye Center (L)", True, False, 0.009, (0.95, 0.35, 0.95, 1.0)),
    "brow_l":        ("Brow Mid (L)",   True, False, 0.007, (0.95, 0.55, 0.95, 1.0)),
    "nose_tip":      ("Nose Tip",       False, False, 0.008, (0.95, 0.45, 0.80, 1.0)),
    "mouth_center":  ("Mouth Center",   False, False, 0.008, (1.00, 0.30, 0.45, 1.0)),
    "mouth_corner_l":("Mouth Corner(L)",True, False, 0.007, (1.00, 0.35, 0.55, 1.0)),
    "jaw_pivot":     ("Jaw Pivot",      False, True,  0.010, (1.00, 0.40, 0.30, 1.0)),
    "tongue_root":   ("Tongue Root",    False, False, 0.007, (1.00, 0.55, 0.60, 1.0)),
    "tongue_tip":    ("Tongue Tip",     False, False, 0.007, (1.00, 0.65, 0.70, 1.0)),

    # 5 Finger Tip Markers on Left Hand (base knuckle + tip; mirrored to Right)
    "thumb_base_l":  ("Thumb Base (L)",  True, True, 0.006, (0.30, 0.95, 0.95, 1.0)),
    "thumb_tip_l":   ("Thumb Tip (L)",   True, True, 0.005, (0.30, 0.95, 0.95, 1.0)),
    "index_base_l":  ("Index Base (L)",  True, True, 0.006, (0.30, 0.95, 0.95, 1.0)),
    "index_tip_l":   ("Index Tip (L)",   True, True, 0.005, (0.30, 0.95, 0.95, 1.0)),
    "middle_base_l": ("Middle Base (L)", True, True, 0.006, (0.30, 0.95, 0.95, 1.0)),
    "middle_tip_l":  ("Middle Tip (L)",  True, True, 0.005, (0.30, 0.95, 0.95, 1.0)),
    "ring_base_l":   ("Ring Base (L)",   True, True, 0.006, (0.30, 0.95, 0.95, 1.0)),
    "ring_tip_l":    ("Ring Tip (L)",    True, True, 0.005, (0.30, 0.95, 0.95, 1.0)),
    "pinky_base_l":  ("Pinky Base (L)",  True, True, 0.006, (0.30, 0.95, 0.95, 1.0)),
    "pinky_tip_l":   ("Pinky Tip (L)",   True, True, 0.005, (0.30, 0.95, 0.95, 1.0)),
}

GUIDED_SEQUENCE = ["neck", "chin", "shoulder_l", "wrist_l", "spine_root", "ankle_l"]

# Concise 1-line anatomical placement hints shown in BOTH the 3D Viewport floating label AND the Body Map panel!
MARKER_HINTS: Dict[str, str] = {
    "head_top":       "Very top crown of the skull (centerline)",
    "neck":           "Base of the neck, centered front-to-back",
    "chin":           "Front tip of the chin directly below the lower lip",
    "spine_root":     "Center of pelvis / hips just above crotch (midline)",
    "shoulder_l":     "Center of upper shoulder / deltoid pivot",
    "elbow_l":        "Center of elbow bend joint (slightly back +Y)",
    "wrist_l":        "Narrowest wrist crease where hand begins",
    "hip_l":          "Top of upper thigh / hip socket inside the leg",
    "knee_l":         "Center of knee joint (slightly forward -Y)",
    "ankle_l":        "Narrowest ankle joint above the heel",
    "toe_l":          "Ball of the foot / base of toes near floor",
    "eye_l":          "Exact center of the eyeball sphere",
    "brow_l":         "Middle arch of the eyebrow on forehead surface",
    "nose_tip":       "Front tip of the nose (centerline)",
    "mouth_center":   "Center seam between upper and lower lips",
    "mouth_corner_l": "Outer corner crease of the mouth",
    "jaw_pivot":      "Jaw hinge (TMJ) inside head near ear level",
    "tongue_root":    "Back base of tongue inside mouth",
    "tongue_tip":     "Front tip of tongue behind teeth",
    "thumb_base_l":   "Thumb base knuckle (CMC) on palm edge",
    "thumb_tip_l":    "Tip of the thumb",
    "index_base_l":   "Index finger main knuckle (MCP)",
    "index_tip_l":    "Tip of the index finger",
    "middle_base_l":  "Middle finger main knuckle (MCP)",
    "middle_tip_l":   "Tip of the middle finger",
    "ring_base_l":    "Ring finger main knuckle (MCP)",
    "ring_tip_l":     "Tip of the ring finger",
    "pinky_base_l":   "Pinky finger main knuckle (MCP)",
    "pinky_tip_l":    "Tip of the pinky finger",
}


def get_base_marker_key(key: str) -> str:
    """Normalize a right-side key (`knee_r`) back to its spec key (`knee_l`)."""
    if key in MARKER_SPECS:
        return key
    if key.endswith("_r"):
        cand = key[:-2] + "_l"
        if cand in MARKER_SPECS:
            return cand
    return key


def get_mirror_key(key: str) -> Optional[str]:
    """Return mirror partner key (`knee_l` <-> `knee_r`), or None for centerline markers."""
    if key.endswith("_l"):
        return key[:-2] + "_r"
    if key.endswith("_r"):
        return key[:-2] + "_l"
    return None


def get_marker_label(key: str) -> str:
    """Return clean human-readable label for any marker key (Left, Right, or Centerline)."""
    if key in MARKER_SPECS:
        return MARKER_SPECS[key][0]
    if key.endswith("_r"):
        base = key[:-2] + "_l"
        if base in MARKER_SPECS:
            return MARKER_SPECS[base][0].replace("(L)", "(R)")
    return key.replace("_", " ").title()


def get_marker_hint(key: str) -> str:
    """Return short anatomical placement hint for any marker key."""
    base = get_base_marker_key(key)
    hint = MARKER_HINTS.get(base, "Position inside the joint center (press G to move)")
    if key.endswith("_r"):
        return hint.replace("Left", "Right").replace("left", "right")
    return hint


def get_marker_color(key: str) -> Tuple[float, float, float, float]:
    base = get_base_marker_key(key)
    spec = MARKER_SPECS.get(base)
    return spec[4] if spec else (1.0, 0.85, 0.2, 1.0)


def get_marker_obj(key: str, scene: Optional[bpy.types.Scene] = None) -> Optional[bpy.types.Object]:
    """Return the NC_MKR_<key> Empty object if it exists in the scene."""
    obj = bpy.data.objects.get(f"{MARKER_PREFIX}{key}")
    if obj is None:
        return None
    if scene is not None and obj.name not in scene.objects:
        return None
    return obj


def get_marker_key_of(obj: Optional[bpy.types.Object]) -> Optional[str]:
    """Return marker key for any NC_MKR_* object (supports both custom property and legacy object name)."""
    if obj is None:
        return None
    mk = obj.get("novacap_marker_key")
    if mk:
        return str(mk)
    if obj.name.startswith(MARKER_PREFIX):
        return obj.name[len(MARKER_PREFIX):]
    return None


def get_active_marker_key(context) -> Optional[str]:
    """Return the marker_key of the currently selected/active Smart Marker in the 3D Viewport, or None."""
    if context is None:
        return None
    sel_objs = list(getattr(context, "selected_objects", ()))
    sel_ptrs = {o.as_pointer() for o in sel_objs if o is not None}
    act = getattr(context, "active_object", None)
    if act is not None:
        mk = get_marker_key_of(act)
        if mk and (not sel_ptrs or act.as_pointer() in sel_ptrs):
            try:
                if act.select_get():
                    return mk
            except Exception:
                return mk
    for o in sel_objs:
        mk = get_marker_key_of(o)
        if mk:
            return mk
    return None


def select_marker_by_key(context, key: str) -> Optional[bpy.types.Object]:
    """Select and activate the Smart Marker object for `key` so it highlights immediately in the 3D Viewport."""
    obj = get_marker_obj(key, context.scene)
    if obj is None:
        return None
    safe_object_mode(context)
    if not ensure_object_in_view_layer(context, obj):
        return None
    safe_deselect_all(context)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    # Ensure 3D overlay is registered & redraw 3D viewports so highlight ring + floating name pill appear immediately
    try:
        from .marker_overlay import ensure_marker_overlay_registered, tag_view3d_redraw
        ensure_marker_overlay_registered()
        tag_view3d_redraw(context)
    except Exception:
        pass
    return obj


# ---------------------------------------------------------------------------
# Safe ViewLayer / Selection / Mode Helpers (Prevents Blender RuntimeErrors!)
# ---------------------------------------------------------------------------
def _find_layer_collection(layer_col, target_col):
    if layer_col.collection == target_col:
        return layer_col
    for child in layer_col.children:
        found = _find_layer_collection(child, target_col)
        if found is not None:
            return found
    return None


def unexclude_collection_in_view_layer(context, col: bpy.types.Collection):
    """Ensure a collection is linked to scene.collection and NOT excluded/hidden in active ViewLayer."""
    if col is None:
        return
    scene = context.scene
    if col.name not in scene.collection.children and col != scene.collection:
        try:
            scene.collection.children.link(col)
        except RuntimeError:
            pass
    lc = _find_layer_collection(context.view_layer.layer_collection, col)
    if lc is not None:
        lc.exclude = False
        lc.hide_viewport = False
    if hasattr(col, "hide_viewport"):
        col.hide_viewport = False


def ensure_object_in_view_layer(context, obj: bpy.types.Object) -> bool:
    """Guarantee `obj` is linked, visible, and selectable in `context.view_layer` before select_set / mode_set."""
    if obj is None or obj.name not in bpy.data.objects:
        return False
    vl = context.view_layer
    scene = context.scene

    # If object is NOT in the active ViewLayer (e.g. unlinked orphan, other Scene, or excluded collection),
    # link it directly into the root scene.collection (which is always active in the ViewLayer!).
    if obj.name not in vl.objects:
        try:
            if obj.name not in scene.collection.objects:
                scene.collection.objects.link(obj)
        except RuntimeError:
            pass
        vl.update()

    # If still hidden by an excluded parent collection, un-exclude any collection holding obj
    if obj.name not in vl.objects:
        for col in list(obj.users_collection):
            unexclude_collection_in_view_layer(context, col)
        vl.update()

    if obj.name not in vl.objects:
        return False

    obj.hide_viewport = False
    obj.hide_select = False
    try:
        obj.hide_set(False)
    except Exception:
        pass
    vl.update()
    return True


def safe_object_mode(context):
    """Safely switch Blender to OBJECT mode from EDIT/POSE/WEIGHT_PAINT/SCULPT without context crashes."""
    if context.mode == "OBJECT":
        return
    try:
        bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        # Active object might be hidden/unlinked — temporarily bind any visible scene object and retry
        for o in context.view_layer.objects:
            if not o.hide_viewport and not o.hide_get():
                context.view_layer.objects.active = o
                try:
                    bpy.ops.object.mode_set(mode="OBJECT")
                    break
                except Exception:
                    pass


def safe_deselect_all(context):
    """Deselect all objects in active ViewLayer without triggering select_all poll failures."""
    for o in list(context.selected_objects):
        try:
            o.select_set(False)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Geometry & Island Analysis Helpers
# ---------------------------------------------------------------------------
def get_world_bbox(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    """Return (min_co, max_co) in world space from mesh vertices or object bound_box (works for MESH & CURVES!)."""
    if obj is None:
        return Vector((0, 0, 0)), Vector((0, 0, 1.7))
    mw = obj.matrix_world
    if obj.type == "MESH" and obj.data and obj.data.vertices:
        verts = obj.data.vertices
        xs, ys, zs = [], [], []
        step = max(1, len(verts) // 50000)
        for i in range(0, len(verts), step):
            p = mw @ verts[i].co
            xs.append(p.x)
            ys.append(p.y)
            zs.append(p.z)
        return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))
    if hasattr(obj, "bound_box") and obj.bound_box:
        corners = [mw @ Vector(c) for c in obj.bound_box]
        return (
            Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))),
            Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners))),
        )
    return Vector((0, 0, 0)), Vector((0, 0, 1.7))


def get_mesh_islands(obj: bpy.types.Object) -> List[Dict]:
    """Return connected vertex islands in world space sorted largest-first.

    Each item: {'vert_indices': [int], 'center': Vector, 'min': Vector, 'max': Vector}
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    mw = obj.matrix_world

    visited = [False] * len(bm.verts)
    islands: List[Dict] = []
    for v in bm.verts:
        if visited[v.index]:
            continue
        stack = [v]
        visited[v.index] = True
        v_idxs: List[int] = []
        pts: List[Vector] = []
        while stack:
            cur = stack.pop()
            v_idxs.append(cur.index)
            pts.append(mw @ cur.co)
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if not visited[ov.index]:
                    visited[ov.index] = True
                    stack.append(ov)
        if not pts:
            continue
        mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        ctr = sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))
        islands.append({
            "vert_indices": v_idxs,
            "center": ctr,
            "min": mn,
            "max": mx,
            "count": len(v_idxs),
        })
    bm.free()
    islands.sort(key=lambda d: -d["count"])
    return islands


def build_world_bvhtree(obj: bpy.types.Object) -> BVHTree:
    """Build a world-space BVHTree for raycasting/surface snapping on a mesh."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def center_point_in_mesh_y(tree: BVHTree, pt: Vector, span: float = 0.6) -> Vector:
    """Center a point along the character front-back (Y) axis inside the mesh volume."""
    origin_front = Vector((pt.x, pt.y - span, pt.z))
    hit_f, _, _, _ = tree.ray_cast(origin_front, Vector((0.0, 1.0, 0.0)), span * 2.0)
    origin_back = Vector((pt.x, pt.y + span, pt.z))
    hit_b, _, _, _ = tree.ray_cast(origin_back, Vector((0.0, -1.0, 0.0)), span * 2.0)
    if hit_f is not None and hit_b is not None:
        return Vector((pt.x, 0.5 * (hit_f.y + hit_b.y), pt.z))
    return pt.copy()


def center_point_in_limb(tree: BVHTree, pt: Vector, axis: str = "YZ", span: float = 0.25) -> Vector:
    """Center a point inside a limb cross-section using opposing raycasts."""
    out = pt.copy()
    if "Y" in axis:
        hf, _, _, _ = tree.ray_cast(Vector((out.x, out.y - span, out.z)), Vector((0, 1, 0)), span * 2)
        hb, _, _, _ = tree.ray_cast(Vector((out.x, out.y + span, out.z)), Vector((0, -1, 0)), span * 2)
        if hf is not None and hb is not None and abs(hb.y - hf.y) < span * 1.4:
            out.y = 0.5 * (hf.y + hb.y)
    if "Z" in axis:
        hd, _, _, _ = tree.ray_cast(Vector((out.x, out.y, out.z - span)), Vector((0, 0, 1)), span * 2)
        hu, _, _, _ = tree.ray_cast(Vector((out.x, out.y, out.z + span)), Vector((0, 0, -1)), span * 2)
        if hd is not None and hu is not None and abs(hu.z - hd.z) < span * 1.4:
            out.z = 0.5 * (hd.z + hu.z)
    if "X" in axis:
        hl, _, _, _ = tree.ray_cast(Vector((out.x - span, out.y, out.z)), Vector((1, 0, 0)), span * 2)
        hr, _, _, _ = tree.ray_cast(Vector((out.x + span, out.y, out.z)), Vector((-1, 0, 0)), span * 2)
        if hl is not None and hr is not None and abs(hr.x - hl.x) < span * 1.4:
            out.x = 0.5 * (hl.x + hr.x)
    return out


def compute_eye_centers_from_meshes(props, mid_x: float) -> Tuple[Optional[Vector], Optional[Vector]]:
    """Compute exact geometric Left (+X) and Right (-X) eyeball centers from assigned eye mesh(es).

    Supports BOTH:
      - COMBINED: 1 mesh with 2+ islands (eyeball + cornea shells grouped by X vs mid_x)
      - SEPARATE: 2 separate meshes (eye_left_mesh & eye_right_mesh)
    """
    if props.eye_mode == "SEPARATE":
        left_c = right_c = None
        if props.eye_left_mesh and props.eye_left_mesh.type == "MESH":
            mn, mx = get_world_bbox(props.eye_left_mesh)
            left_c = 0.5 * (mn + mx)
        if props.eye_right_mesh and props.eye_right_mesh.type == "MESH":
            mn, mx = get_world_bbox(props.eye_right_mesh)
            right_c = 0.5 * (mn + mx)
        return left_c, right_c

    if props.eye_mode == "COMBINED" and props.eye_combined_mesh and props.eye_combined_mesh.type == "MESH":
        islands = get_mesh_islands(props.eye_combined_mesh)
        left_pts = [isl for isl in islands if isl["center"].x >= mid_x]
        right_pts = [isl for isl in islands if isl["center"].x < mid_x]
        left_c = right_c = None
        if left_pts:
            mn = Vector((min(i["min"].x for i in left_pts), min(i["min"].y for i in left_pts), min(i["min"].z for i in left_pts)))
            mx = Vector((max(i["max"].x for i in left_pts), max(i["max"].y for i in left_pts), max(i["max"].z for i in left_pts)))
            left_c = 0.5 * (mn + mx)
        if right_pts:
            mn = Vector((min(i["min"].x for i in right_pts), min(i["min"].y for i in right_pts), min(i["min"].z for i in right_pts)))
            mx = Vector((max(i["max"].x for i in right_pts), max(i["max"].y for i in right_pts), max(i["max"].z for i in right_pts)))
            right_c = 0.5 * (mn + mx)
        return left_c, right_c

    return None, None


def compute_teeth_split_z(props) -> Tuple[Optional[float], Optional[Vector], Optional[Vector]]:
    """Return (split_z, upper_center, lower_center) from assigned teeth mesh(es)."""
    if props.teeth_mode == "SEPARATE":
        up_c = lo_c = None
        if props.teeth_upper_mesh and props.teeth_upper_mesh.type == "MESH":
            mn, mx = get_world_bbox(props.teeth_upper_mesh)
            up_c = 0.5 * (mn + mx)
        if props.teeth_lower_mesh and props.teeth_lower_mesh.type == "MESH":
            mn, mx = get_world_bbox(props.teeth_lower_mesh)
            lo_c = 0.5 * (mn + mx)
        split_z = 0.5 * (up_c.z + lo_c.z) if (up_c and lo_c) else None
        return split_z, up_c, lo_c

    if props.teeth_mode == "COMBINED" and props.teeth_combined_mesh and props.teeth_combined_mesh.type == "MESH":
        islands = get_mesh_islands(props.teeth_combined_mesh)
        if not islands:
            return None, None, None
        zs = [isl["center"].z for isl in islands]
        if len(zs) == 1:
            mn, mx = islands[0]["min"], islands[0]["max"]
            split_z = 0.5 * (mn.z + mx.z)
            up_c = Vector((islands[0]["center"].x, islands[0]["center"].y, 0.5 * (split_z + mx.z)))
            lo_c = Vector((islands[0]["center"].x, islands[0]["center"].y, 0.5 * (mn.z + split_z)))
            return split_z, up_c, lo_c

        # 1D 2-means clustering on island Z centroids (separates Upper Arch vs Lower Arch cleanly)
        c_lo, c_hi = min(zs), max(zs)
        for _ in range(16):
            lo_grp = [z for z in zs if abs(z - c_lo) <= abs(z - c_hi)]
            hi_grp = [z for z in zs if abs(z - c_lo) > abs(z - c_hi)]
            if not lo_grp or not hi_grp:
                break
            new_lo = sum(lo_grp) / len(lo_grp)
            new_hi = sum(hi_grp) / len(hi_grp)
            if abs(new_lo - c_lo) < 1e-6 and abs(new_hi - c_hi) < 1e-6:
                break
            c_lo, c_hi = new_lo, new_hi
        split_z = 0.5 * (c_lo + c_hi)
        up_isls = [i for i in islands if i["center"].z >= split_z]
        lo_isls = [i for i in islands if i["center"].z < split_z]
        up_c = (
            sum((i["center"] * i["count"] for i in up_isls), Vector((0, 0, 0)))
            / max(1, sum(i["count"] for i in up_isls))
            if up_isls else None
        )
        lo_c = (
            sum((i["center"] * i["count"] for i in lo_isls), Vector((0, 0, 0)))
            / max(1, sum(i["count"] for i in lo_isls))
            if lo_isls else None
        )
        return split_z, up_c, lo_c

    return None, None, None


# ---------------------------------------------------------------------------
# Marker Object Management
# ---------------------------------------------------------------------------
def ensure_marker_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    col = bpy.data.collections.get(MARKER_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(MARKER_COLLECTION)
        scene.collection.children.link(col)
    elif col.name not in scene.collection.children:
        try:
            scene.collection.children.link(col)
        except RuntimeError:
            pass
    if bpy.context and bpy.context.view_layer:
        unexclude_collection_in_view_layer(bpy.context, col)
    return col


def marker_obj_name(key: str) -> str:
    return f"{MARKER_PREFIX}{key}"


def mirror_marker_key(key: str) -> Optional[str]:
    if key.endswith("_l"):
        return key[:-2] + "_r"
    if key.endswith("_r"):
        return key[:-2] + "_l"
    return None


def get_marker_pos(key: str) -> Optional[Vector]:
    obj = bpy.data.objects.get(marker_obj_name(key))
    if obj is None:
        return None
    if obj.parent is None:
        return obj.location.copy()
    return obj.matrix_world.translation.copy()


def set_marker(
    scene: bpy.types.Scene,
    key: str,
    location: Vector,
    char_height: float = 1.65,
    mirror: bool = False,
    mid_x: float = 0.0,
) -> bpy.types.Object:
    """Create or update a visual Smart Marker Empty in the NovaCap_Markers collection."""
    col = ensure_marker_collection(scene)
    base_key = key[:-2] + "_l" if key.endswith("_r") else key
    spec = MARKER_SPECS.get(base_key, (key, False, False, 0.012, (0.2, 0.9, 1.0, 1.0)))
    _, is_sym, _, rad_frac, rgba = spec

    name = marker_obj_name(key)
    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "SPHERE"
        col.objects.link(obj)
    elif col not in obj.users_collection:
        col.objects.link(obj)

    obj.location = location.copy()
    obj.matrix_world.translation = location.copy()
    obj.empty_display_size = max(0.004, rad_frac * max(0.3, char_height))
    obj.show_in_front = True
    obj.show_name = False
    obj.color = rgba
    obj["novacap_marker_key"] = key

    if mirror and is_sym:
        m_key = mirror_marker_key(key)
        if m_key:
            mir_loc = Vector((2.0 * mid_x - location.x, location.y, location.z))
            set_marker(scene, m_key, mir_loc, char_height=char_height, mirror=False, mid_x=mid_x)
    return obj


def clear_all_markers():
    col = bpy.data.collections.get(MARKER_COLLECTION)
    for obj in list(bpy.data.objects):
        if obj.name.startswith(MARKER_PREFIX) or obj.get("novacap_marker_key"):
            bpy.data.objects.remove(obj, do_unlink=True)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)
    try:
        from .marker_overlay import tag_view3d_redraw
        tag_view3d_redraw()
    except Exception:
        pass


def count_markers() -> int:
    return sum(1 for o in bpy.data.objects if o.name.startswith(MARKER_PREFIX))


# ---------------------------------------------------------------------------
# Smart Character Mesh Auto-Detector (Supports Combined & Separate!)
# ---------------------------------------------------------------------------
def auto_detect_character_meshes(context) -> Dict[str, str]:
    """Scan scene meshes (ignoring WGT-* rig widgets) and populate props automatically."""
    props = context.scene.novacap_autorig
    candidates = [
        o for o in context.scene.objects
        if o.type == "MESH" and not o.name.startswith("WGT-") and len(o.data.vertices) >= 8
    ]
    if not candidates:
        return {"summary": "No character meshes found in scene."}

    # 1. Body mesh: prefer name matching body/char/skin/avatar/human with largest height & vert count
    def _body_score(o):
        mn, mx = get_world_bbox(o)
        h = mx.z - mn.z
        w = mx.x - mn.x
        nl = o.name.lower()
        bonus = 0.0
        if any(k in nl for k in ("body", "skin", "human", "character", "base_body", "avatar", "genesis", "cc_base")):
            bonus += 5.0
        if any(k in nl for k in ("hair", "bang", "bra", "pant", "shirt", "dress", "shoe", "eye", "teeth", "tooth", "tongue", "tear", "lash", "brow", "occlusion", "oem3d")):
            bonus -= 8.0
        # Exclude tiny face strips even if named Body.001
        if len(o.data.vertices) < 500 or h < 0.35:
            bonus -= 10.0
        return bonus + h * 3.0 + w * 1.5 + min(len(o.data.vertices), 50000) / 10000.0

    body = max(candidates, key=_body_score)
    props.body_mesh = body
    b_min, b_max = get_world_bbox(body)
    mid_x = 0.5 * (b_min.x + b_max.x)

    # 2. Eye meshes: distinguish eyeballs vs eye_occlusion / tearline / lashes / brows!
    eye_objs = []
    for o in candidates:
        if o == body:
            continue
        nl = o.name.lower()
        if any(bad in nl for bad in ("occlusion", "oem3d", "tear", "lash", "brow", "shadow", "cornea_outer", "wet")):
            continue
        if re.search(r"(^|[_\W])eyes?([_\W0-9]|$)|eyeball|cornea", nl):
            eye_objs.append(o)

    if len(eye_objs) == 1:
        props.eye_mode = "COMBINED"
        props.eye_combined_mesh = eye_objs[0]
        props.eye_left_mesh = None
        props.eye_right_mesh = None
    elif len(eye_objs) >= 2:
        # Pick the two closest to left (+X) and right (-X)
        scored = [(0.5 * (get_world_bbox(o)[0].x + get_world_bbox(o)[1].x), o) for o in eye_objs]
        left_cands = [o for x, o in scored if x >= mid_x]
        right_cands = [o for x, o in scored if x < mid_x]
        if left_cands and right_cands:
            props.eye_mode = "SEPARATE"
            props.eye_left_mesh = left_cands[0]
            props.eye_right_mesh = right_cands[0]
            props.eye_combined_mesh = None
        else:
            props.eye_mode = "COMBINED"
            props.eye_combined_mesh = eye_objs[0]
    else:
        props.eye_mode = "NONE"

    # 3. Teeth meshes: combined vs separate upper/lower
    teeth_objs = [
        o for o in candidates
        if o != body and any(k in o.name.lower() for k in ("teeth", "tooth", "dental", "gum"))
    ]
    if len(teeth_objs) == 1:
        props.teeth_mode = "COMBINED"
        props.teeth_combined_mesh = teeth_objs[0]
        props.teeth_upper_mesh = None
        props.teeth_lower_mesh = None
    elif len(teeth_objs) >= 2:
        by_z = sorted(
            teeth_objs,
            key=lambda o: 0.5 * (get_world_bbox(o)[0].z + get_world_bbox(o)[1].z),
            reverse=True,
        )
        props.teeth_mode = "SEPARATE"
        props.teeth_upper_mesh = by_z[0]
        props.teeth_lower_mesh = by_z[-1]
        props.teeth_combined_mesh = None
    else:
        props.teeth_mode = "NONE"

    # 4. Tongue mesh
    tongue_objs = [o for o in candidates if o != body and "tongue" in o.name.lower()]
    props.tongue_mesh = tongue_objs[0] if tongue_objs else None

    # 5. Hair meshes & Blender Curves hair objects
    from .hair_rig import auto_detect_hair_objects
    hair_objs = auto_detect_hair_objects(context)

    summary = (
        f"Body={body.name} | Eyes={props.eye_mode}"
        f" | Teeth={props.teeth_mode}"
        f" | Tongue={props.tongue_mesh.name if props.tongue_mesh else 'None'}"
        f" | Hair={len(hair_objs)}"
    )
    props.status_message = summary
    return {"summary": summary}


# ---------------------------------------------------------------------------
# Smart Automatic Marker Placement from Actual Mesh Geometry
# ---------------------------------------------------------------------------
def auto_place_all_markers(context) -> Tuple[bool, str]:
    """Analyze the character mesh cross-sections + eye/teeth/tongue geometry and place all Smart Markers."""
    scene = context.scene
    props = scene.novacap_autorig
    try:
        context.view_layer.update()
    except Exception:
        pass
    body = props.body_mesh
    if body is None or body.type != "MESH":
        auto_detect_character_meshes(context)
        body = props.body_mesh
    if body is None or body.type != "MESH":
        return False, "Assign a Body Mesh first."

    mw = body.matrix_world
    # Collect main body island vertices (exclude loose eyelashes/accessories inside body mesh)
    islands = get_mesh_islands(body)
    if not islands:
        return False, "Body mesh has no vertices."
    main_isl = islands[0]
    b_min, b_max = main_isl["min"], main_isl["max"]
    H = max(0.2, b_max.z - b_min.z)
    mid_x = 0.5 * (b_min.x + b_max.x)
    base_z = b_min.z
    top_z = b_max.z

    # Extract main-island world coords for fast slice analysis
    verts = body.data.vertices
    pts = [mw @ verts[i].co for i in main_isl["vert_indices"]]
    tree = build_world_bvhtree(body)

    def _slice_pts(z0: float, z1: float, x_lo: float = -1e9, x_hi: float = 1e9) -> List[Vector]:
        return [p for p in pts if z0 <= p.z <= z1 and x_lo <= p.x <= x_hi]

    # --- Resolution-Independent 2D Front-Projection BVH Silhouette Helpers ---
    # Casting opposing front/back Y-rays through the body BVH gives exact solid vs empty-air
    # intervals at any (x, z) — 100% immune to mesh density, stylized proportions, A-pose arms,
    # and hanging hands beside the hips/thighs!
    y_front_ray = b_min.y - 0.15 * H
    y_back_ray = b_max.y + 0.15 * H
    y_ray_dist = max(0.4 * H, (b_max.y - b_min.y) + 0.35 * H)

    def _bvh_solid_at(x: float, z: float) -> Tuple[bool, float, float, float]:
        """Return (is_solid, y_center, y_front, y_back) along the front-to-back Y line at (x, z)."""
        hf, _, _, _ = tree.ray_cast(Vector((x, y_front_ray, z)), Vector((0.0, 1.0, 0.0)), y_ray_dist)
        if hf is None:
            return False, 0.0, 0.0, 0.0
        hb, _, _, _ = tree.ray_cast(Vector((x, y_back_ray, z)), Vector((0.0, -1.0, 0.0)), y_ray_dist)
        if hb is None or hb.y < hf.y - 1e-4:
            return False, 0.0, 0.0, 0.0
        return True, 0.5 * (hf.y + hb.y), hf.y, hb.y

    def _first_solid_interval_x(
        z: float,
        start_x: float,
        max_x: float,
        step_x: float,
    ) -> Optional[Tuple[float, float, float]]:
        """Walk outward in +X from start_x and return (x_in, x_out, y_center) of the FIRST solid interval.

        Stops immediately at the VERY FIRST empty-air gap after entering solid mesh, making it
        mathematically impossible for torso or leg measurements to ever jump across empty air to an arm or hand!
        """
        in_solid = False
        x_in = start_x
        x_out = start_x
        y_sum = 0.0
        y_cnt = 0
        x = start_x
        while x <= max_x + 1e-6:
            solid, yc, _, _ = _bvh_solid_at(x, z)
            if solid:
                if not in_solid:
                    in_solid = True
                    x_in = x
                x_out = x
                y_sum += yc
                y_cnt += 1
            elif in_solid:
                break
            x += step_x
        if y_cnt == 0:
            return None
        return x_in, x_out, y_sum / y_cnt

    def _ensure_point_inside_mesh(p: Vector, inset: float = 0.014) -> Vector:
        """Guarantee an interior joint marker NEVER floats in empty air outside the body mesh."""
        solid, yc, yf, yb = _bvh_solid_at(p.x, p.z)
        if solid:
            # Keep point strictly inside front/back skin bounds
            margin = min(0.004 * H, 0.20 * max(0.0, yb - yf))
            if yf + margin <= p.y <= yb - margin:
                return p
            return Vector((p.x, yc, p.z))
        # Point fell in empty air -> pull directly onto nearest mesh surface and push inward!
        loc, norm, _, _ = tree.find_nearest(p)
        if loc is None:
            return p
        inward = loc - norm.normalized() * (inset * H) if norm is not None and norm.length > 1e-6 else loc
        solid2, yc2, _, _ = _bvh_solid_at(inward.x, inward.z)
        if solid2:
            return Vector((inward.x, yc2, inward.z))
        return center_point_in_mesh_y(tree, inward, span=0.20 * H)

    # --- 1. Head Top, Eyes, Chin, Neck ---
    eye_l, eye_r = compute_eye_centers_from_meshes(props, mid_x)
    split_z, up_teeth_c, lo_teeth_c = compute_teeth_split_z(props)

    head_top_p = Vector((mid_x, 0.5 * (b_min.y + b_max.y), top_z))
    top_slice = _slice_pts(top_z - 0.03 * H, top_z, mid_x - 0.06 * H, mid_x + 0.06 * H)
    if top_slice:
        head_top_p = Vector((
            mid_x,
            sum(p.y for p in top_slice) / len(top_slice),
            max(p.z for p in top_slice),
        ))

    # Find narrowest continuous neck band in upper 66%..90% height (works for BOTH realistic 8-head AND stylized big-head!)
    neck_z_lo = base_z + 0.66 * H
    neck_z_hi = base_z + 0.90 * H
    if eye_l is not None:
        neck_z_hi = min(neck_z_hi, eye_l.z - 0.035 * H)
    if neck_z_hi <= neck_z_lo + 0.03 * H:
        neck_z_lo = base_z + 0.62 * H
        neck_z_hi = base_z + 0.89 * H

    neck_samples: List[Tuple[float, float, float]] = []  # (z, half_w, y_center)
    for k in range(32):
        zk = neck_z_lo + (neck_z_hi - neck_z_lo) * (k / 31.0)
        iv = _first_solid_interval_x(zk, mid_x, mid_x + 0.14 * H, step_x=0.003 * H)
        if iv is not None:
            neck_samples.append((zk, iv[1] - mid_x, iv[2]))
    if neck_samples:
        min_nw = min(s[1] for s in neck_samples)
        # Collect the full narrow neck cylinder (within 14% of narrowest neck radius) and place neck
        # cleanly at its lower-middle (base of neck above collarbones, never colliding with the chin!)
        narrow_band = [s for s in neck_samples if s[1] <= min_nw * 1.14 + 0.003 * H]
        # Keep the longest contiguous Z run containing the narrowest slice
        min_idx = min(range(len(neck_samples)), key=lambda i: neck_samples[i][1])
        z_min_w = neck_samples[min_idx][0]
        # Filter narrow_band to slices within 0.07*H of the narrowest slice
        near_narrow = [s for s in narrow_band if abs(s[0] - z_min_w) <= 0.07 * H]
        if near_narrow:
            nz_bot = min(s[0] for s in near_narrow)
            nz_top = max(s[0] for s in near_narrow)
            best_neck_z = nz_bot + 0.38 * (nz_top - nz_bot)
            best_neck_y = sum(s[2] for s in near_narrow) / len(near_narrow)
        else:
            best_neck_z = neck_samples[min_idx][0]
            best_neck_y = neck_samples[min_idx][2]
    else:
        best_neck_z = base_z + 0.82 * H
        best_neck_y = head_top_p.y
    neck_p = center_point_in_mesh_y(tree, Vector((mid_x, best_neck_y, best_neck_z)), span=0.25 * H)

    # Chin: lowest forward (-Y) point on face just above neck
    chin_z_est = best_neck_z + 0.028 * H
    if lo_teeth_c is not None:
        chin_z_est = lo_teeth_c.z - 0.025 * H
    chin_band = _slice_pts(best_neck_z + 0.005 * H, chin_z_est + 0.028 * H, mid_x - 0.025 * H, mid_x + 0.025 * H)
    if chin_band:
        front_pt = min(chin_band, key=lambda p: p.y)
        chin_p = Vector((mid_x, front_pt.y, min(front_pt.z, chin_z_est + 0.008 * H)))
    else:
        chin_p = Vector((mid_x, neck_p.y - 0.055 * H, chin_z_est))

    # Eye Center (exact from eye mesh when present, else anatomical head ratio)
    if eye_l is None:
        eye_z = chin_p.z + 0.50 * (top_z - chin_p.z)
        eye_x = mid_x + 0.024 * H
        eye_y = chin_p.y + 0.015 * H
        eye_l = Vector((eye_x, eye_y, eye_z))

    # --- 2. Spine Root (Pelvis) & Crotch Detection ---
    # Cast vertical upward BVH rays between the legs along X = mid_x to hit the exact crotch underside!
    torso_mid_y = neck_p.y
    crotch_hits = []
    for dy_frac in (-0.025, -0.012, 0.0, 0.012, 0.025):
        hit, _, _, _ = tree.ray_cast(
            Vector((mid_x, torso_mid_y + dy_frac * H, base_z + 0.10 * H)),
            Vector((0.0, 0.0, 1.0)),
            0.55 * H,
        )
        if hit is not None and base_z + 0.33 * H <= hit.z <= base_z + 0.58 * H:
            crotch_hits.append(hit.z)
    if crotch_hits:
        crotch_z = min(crotch_hits)
    else:
        crotch_z = base_z + 0.47 * H
        for k in range(34):
            zk = base_z + (0.34 + 0.24 * k / 33.0) * H
            solid_c, _, _, _ = _bvh_solid_at(mid_x, zk)
            if solid_c:
                crotch_z = zk
                break
    pelvis_z = crotch_z + 0.052 * H
    pelvis_iv = _first_solid_interval_x(pelvis_z, mid_x, mid_x + 0.16 * H, step_x=0.004 * H)
    pelvis_y = pelvis_iv[2] if pelvis_iv is not None else neck_p.y
    spine_root_p = _ensure_point_inside_mesh(
        center_point_in_mesh_y(tree, Vector((mid_x, pelvis_y, pelvis_z)), span=0.35 * H)
    )

    # --- 2b. BVH Silhouette-Isolated Left Leg (Hip, Knee, Ankle, Toe) ---
    # Because `_first_solid_interval_x` walks outward from mid_x and STOPS at the VERY FIRST
    # empty-air gap after the pelvis/leg, hanging hands/wrists/forearms beside the hips can
    # NEVER hijack hip_l, knee_l, or ankle_l!
    hip_z = crotch_z + 0.022 * H
    hip_pelvis_iv = _first_solid_interval_x(hip_z, mid_x, mid_x + 0.16 * H, step_x=0.003 * H)
    hip_outer_x = hip_pelvis_iv[1] if hip_pelvis_iv is not None else (mid_x + 0.095 * H)

    # Also measure exact upper-thigh cross-section just below crotch for anatomical femur centerline
    thigh_iv = _first_solid_interval_x(crotch_z - 0.032 * H, mid_x + 0.002 * H, mid_x + 0.16 * H, step_x=0.003 * H)
    if thigh_iv is not None:
        thigh_cx = 0.5 * (thigh_iv[0] + thigh_iv[1])
        hip_y_seed = thigh_iv[2]
        leg_max_x_seen = max(hip_outer_x, thigh_iv[1])
    else:
        thigh_cx = mid_x + 0.52 * (hip_outer_x - mid_x)
        hip_y_seed = spine_root_p.y
        leg_max_x_seen = hip_outer_x

    # Clamp hip_x cleanly inside the pelvis/upper thigh (never floating in empty space!)
    hip_x = min(hip_outer_x - 0.018 * H, max(mid_x + 0.026 * H, thigh_cx))
    if hip_x <= mid_x + 0.015 * H:
        hip_x = mid_x + 0.50 * (hip_outer_x - mid_x)
    hip_l_p = _ensure_point_inside_mesh(
        center_point_in_mesh_y(tree, Vector((hip_x, hip_y_seed, hip_z)), span=0.25 * H)
    )

    # Ankle: narrowest FIRST-solid leg interval in 4.5%..11.5% height (cleanly above the wider foot!)
    ankle_z = base_z + 0.052 * H
    best_ank_w = 1e9
    ankle_x = hip_l_p.x
    ankle_y = hip_l_p.y
    for k in range(18):
        zk = base_z + (0.044 + 0.072 * k / 17.0) * H
        iv = _first_solid_interval_x(zk, mid_x + 0.002 * H, mid_x + 0.18 * H, step_x=0.003 * H)
        if iv is not None:
            w = iv[1] - iv[0]
            if w >= 0.010 * H and w < best_ank_w:
                best_ank_w = w
                ankle_z = zk
                ankle_x = 0.5 * (iv[0] + iv[1])
                ankle_y = iv[2]
                if iv[1] > leg_max_x_seen:
                    leg_max_x_seen = iv[1]
    ankle_l_p = _ensure_point_inside_mesh(Vector((ankle_x, ankle_y, ankle_z)))

    # Knee: midpoint between hip and ankle + slight upward patella offset, strictly inside FIRST-solid leg!
    knee_z = 0.50 * (hip_l_p.z + ankle_l_p.z) + 0.020 * H
    knee_iv = _first_solid_interval_x(knee_z, mid_x + 0.002 * H, mid_x + 0.18 * H, step_x=0.003 * H)
    if knee_iv is not None:
        kx = 0.5 * (knee_iv[0] + knee_iv[1])
        ky = knee_iv[2] - 0.004 * H
        if knee_iv[1] > leg_max_x_seen:
            leg_max_x_seen = knee_iv[1]
    else:
        kx, ky = 0.5 * (hip_l_p.x + ankle_l_p.x), ankle_l_p.y - 0.004 * H
    knee_l_p = _ensure_point_inside_mesh(center_point_in_mesh_y(tree, Vector((kx, ky, knee_z)), span=0.18 * H))
    knee_l_p.y -= 0.004 * H

    # Toe: forward-most (-Y) foot points near floor around ankle_x
    foot_sl = [
        p for p in pts
        if p.z <= ankle_z + 0.012 * H
        and max(mid_x + 0.002 * H, ankle_l_p.x - 0.06 * H) <= p.x <= ankle_l_p.x + 0.07 * H
    ]
    if foot_sl:
        min_fy = min(p.y for p in foot_sl)
        toe_pts = [p for p in foot_sl if p.y <= min_fy + 0.045 * H]
        toe_l_p = Vector((
            sum(p.x for p in toe_pts) / len(toe_pts),
            min_fy + 0.022 * H,
            base_z + 0.012 * H,
        ))
    else:
        toe_l_p = Vector((ankle_l_p.x, ankle_l_p.y - 0.08 * H, base_z + 0.012 * H))

    # --- 3. Arms: Armpit-Detected Shoulder (L), Elbow (L), Wrist (L) & 5 Fingers (L) ---
    # Works accurately for T-pose, A-pose, Steep-A-pose, Arms-Down, AND stylized slim-torso characters!
    max_arm_x = b_max.x
    arm_span_x = max_arm_x - mid_x
    torso_h = max(0.14 * H, neck_p.z - crotch_z)

    # Scan continuous torso outer edge from waist up to neck base (stops at the underarm air gap!)
    torso_profile: List[Tuple[float, float, float]] = []  # (z, edge_x_rel, y_center)
    z_scan_lo = crotch_z + 0.25 * torso_h
    z_scan_hi = neck_p.z - 0.01 * torso_h
    n_tscan = 30
    for k in range(n_tscan):
        zk = z_scan_lo + (z_scan_hi - z_scan_lo) * (k / max(1, n_tscan - 1))
        iv = _first_solid_interval_x(zk, mid_x, mid_x + 0.28 * H, step_x=0.003 * H)
        if iv is not None:
            torso_profile.append((zk, iv[1] - mid_x, iv[2]))

    # Walk UPWARD from the narrowest waist slice along the ribcage wall until the exact ARMPIT JUMP
    # (where the underarm air gap closes and the continuous silhouette suddenly jumps outward onto the arm!).
    rib_half_w: Optional[float] = None
    armpit_z: Optional[float] = None
    if len(torso_profile) >= 6:
        # Find narrowest waist slice in the lower-middle 25%..65% of torso height
        waist_cands = [
            i for i, (z, _, _) in enumerate(torso_profile)
            if crotch_z + 0.25 * torso_h <= z <= crotch_z + 0.65 * torso_h
        ]
        waist_idx = min(waist_cands, key=lambda i: torso_profile[i][1]) if waist_cands else 0
        for i in range(max(1, waist_idx + 1), len(torso_profile)):
            z_cur, e_cur, _ = torso_profile[i]
            z_prev, e_prev, _ = torso_profile[i - 1]
            # Stop searching once we enter the narrow neck taper above 92% torso height
            if z_cur > crotch_z + 0.92 * torso_h:
                break
            if (e_cur - e_prev) >= 0.018 * H and e_cur >= e_prev * 1.20:
                rib_half_w = e_prev
                armpit_z = 0.5 * (z_prev + z_cur)
                break

    if rib_half_w is None:
        # Fallback if arms are fused flush with torso: 80th percentile of mid-ribcage width
        mid_rib = [e for z, e, _ in torso_profile if crotch_z + 0.45 * torso_h <= z <= crotch_z + 0.72 * torso_h]
        if mid_rib:
            mid_rib.sort()
            rib_half_w = mid_rib[min(len(mid_rib) - 1, int(0.80 * len(mid_rib)))]
        else:
            rib_half_w = 0.075 * H
    rib_half_w = min(max(rib_half_w, 0.048 * H), 0.115 * H)
    rib_outer_x = mid_x + rib_half_w

    # Cross-check / refine armpit Z via upward vertical BVH rays just outside the ribcage wall!
    armpit_ray_hits: List[float] = []
    for dx_frac in (0.012, 0.020, 0.028):
        rx = rib_outer_x + dx_frac * H
        for dy_frac in (-0.012, 0.0, 0.012):
            hit, _, _, _ = tree.ray_cast(
                Vector((rx, neck_p.y + dy_frac * H, crotch_z + 0.35 * torso_h)),
                Vector((0.0, 0.0, 1.0)),
                torso_h * 0.78,
            )
            if hit is not None and crotch_z + 0.50 * torso_h <= hit.z <= neck_p.z - 0.04 * torso_h:
                armpit_ray_hits.append(hit.z)
    if armpit_ray_hits:
        ray_armpit_z = max(armpit_ray_hits)  # highest roof of the underarm arch = true axilla apex!
        armpit_z = ray_armpit_z if armpit_z is None else 0.5 * (armpit_z + ray_armpit_z)
    if armpit_z is None:
        armpit_z = neck_p.z - 0.24 * torso_h

    # Anatomical shoulder ball joint (glenohumeral pivot) sits right outside the ribcage wall inside the deltoid cap!
    shoulder_x = rib_outer_x + 0.014 * H
    # Raycast downward onto the top of the shoulder/deltoid at shoulder_x to find exact shoulder_top_z
    sh_top_hits: List[float] = []
    for dy_frac in (-0.015, 0.0, 0.015):
        hit, _, _, _ = tree.ray_cast(
            Vector((shoulder_x, neck_p.y + dy_frac * H, neck_p.z + 0.06 * H)),
            Vector((0.0, 0.0, -1.0)),
            0.35 * torso_h + 0.12 * H,
        )
        if hit is not None and hit.z > armpit_z + 0.012 * H:
            sh_top_hits.append(hit.z)
    if sh_top_hits:
        shoulder_top_z = max(sh_top_hits)
    else:
        shoulder_top_z = neck_p.z - 0.05 * torso_h

    # Center shoulder vertically between armpit apex and deltoid top surface (works for T-pose, A-pose & Arms-Down!)
    sh_z = 0.50 * (armpit_z + shoulder_top_z)
    sh_z = min(shoulder_top_z - 0.015 * H, max(armpit_z + 0.012 * H, sh_z))
    sh_solid, sh_yc, _, _ = _bvh_solid_at(shoulder_x, sh_z)
    if not sh_solid:
        # On very steeply sloped stylized shoulders, step slightly inward toward the ribcage wall
        for pull in (0.005, 0.010, 0.016):
            cand_x = shoulder_x - pull * H
            ok_s, yc_s, _, _ = _bvh_solid_at(cand_x, sh_z)
            if ok_s:
                shoulder_x, sh_yc, sh_solid = cand_x, yc_s, True
                break
    sh_y = sh_yc if sh_solid else neck_p.y
    shoulder_l_p = _ensure_point_inside_mesh(
        center_point_in_mesh_y(tree, Vector((shoulder_x, sh_y, sh_z)), span=0.22 * H)
    )

    # Find actual fingertip (for T/A-pose: max +X point outside leg width -> NEVER touches thigh!)
    if arm_span_x > 0.22 * H:
        outer_pts = [
            p for p in pts
            if p.x >= max(mid_x + 0.18 * H, leg_max_x_seen + 0.02 * H)
            and p.z >= base_z + 0.22 * H
            and p.z <= top_z
        ]
        hand_tip_p = max(outer_pts, key=lambda p: p.x) if outer_pts else Vector((max_arm_x, sh_y, sh_z - 0.15 * H))
    else:
        # Arms hanging downward alongside body
        outer_pts = [
            p for p in pts
            if p.x >= max(shoulder_x, leg_max_x_seen + 0.015 * H)
            and p.z >= base_z + 0.25 * H
            and p.z <= sh_z
        ]
        hand_tip_p = min(outer_pts, key=lambda p: p.z) if outer_pts else Vector((shoulder_x + 0.03 * H, sh_y, crotch_z - 0.06 * H))

    arm_vec = hand_tip_p - shoulder_l_p
    arm_len = max(0.18 * H, arm_vec.length)
    arm_dir = arm_vec.normalized()

    # Strictly isolate ONLY vertices inside the arm tube (cylinder around true shoulder -> fingertip)!
    arm_pts = []
    tube_r = 0.072 * H
    for p in pts:
        if p.x < shoulder_x - 0.010 * H:
            continue
        rel = p - shoulder_l_p
        t = rel.dot(arm_dir)
        if t > 0.14 * arm_len and p.x < rib_outer_x + 0.008 * H:
            continue
        if -0.01 * H <= t <= arm_len + 0.01 * H:
            perp = (rel - arm_dir * t).length
            if perp <= tube_r:
                arm_pts.append(p)

    # Hand is ~23%..26% of shoulder->fingertip length; scan narrowest wrist constriction in 68%..80%!
    wrist_t = 0.74 * arm_len
    best_wrist_rad = 1e9
    best_wrist_c = shoulder_l_p + arm_dir * wrist_t
    for k in range(15):
        tk = (0.68 + 0.12 * k / 14.0) * arm_len
        sl = [p for p in arm_pts if abs((p - shoulder_l_p).dot(arm_dir) - tk) <= 0.010 * H]
        if len(sl) >= 6:
            c = sum(sl, Vector((0, 0, 0))) / len(sl)
            rad = max(((p - c) - arm_dir * (p - c).dot(arm_dir)).length for p in sl)
            if rad < best_wrist_rad:
                best_wrist_rad = rad
                wrist_t = tk
                best_wrist_c = c
    wrist_l_p = _ensure_point_inside_mesh(best_wrist_c, inset=0.008)

    # Refine arm axis strictly along true shoulder -> wrist for clean anatomical elbow placement!
    sw_vec = wrist_l_p - shoulder_l_p
    sw_len = max(0.12 * H, sw_vec.length)
    sw_dir = sw_vec.normalized()
    elbow_t = 0.48 * sw_len
    elbow_sl = [p for p in arm_pts if abs((p - shoulder_l_p).dot(sw_dir) - elbow_t) <= 0.016 * H]
    if elbow_sl:
        elbow_l_p = sum(elbow_sl, Vector((0, 0, 0))) / len(elbow_sl)
        elbow_l_p.y += 0.004 * H
    else:
        elbow_l_p = shoulder_l_p.lerp(wrist_l_p, 0.48) + Vector((0, 0.004 * H, 0))
    elbow_l_p = _ensure_point_inside_mesh(elbow_l_p, inset=0.010)

    # --- 4. 5 Fingers on Left Hand (Topological Tube Separation + Mesh Snap!) ---
    # Recompute hand axis from wrist to fingertip for exact palm alignment!
    hand_vec = hand_tip_p - wrist_l_p
    hand_len = max(0.06 * H, hand_vec.length)
    u = hand_vec.normalized()
    hand_pts = [p for p in arm_pts if (p - wrist_l_p).dot(u) >= -0.005 * H]

    # Build orthonormal hand basis:
    #   u = wrist -> middle fingertip
    #   v = anterior / thumb-ward axis (roughly -Y in T/A-pose, orthogonalized to u)
    #   w = dorsal/palmar normal (u x v)
    v_ref = Vector((0.0, -1.0, 0.0))
    v = v_ref - u * v_ref.dot(u)
    v = v.normalized() if v.length > 1e-4 else Vector((0.0, -1.0, 0.0))
    w = u.cross(v).normalized()

    # Collect main-island vertex indices inside the left hand for exact topological finger-tube separation.
    # Slicing past the inter-finger webbing (u >= 0.62..0.72 * hand_len) splits the 4 fingers into
    # 4 completely disconnected mesh tubes (Pinky, Ring, Middle, Index), making it mathematically
    # impossible for a longer neighbor (e.g. Ring) to hijack a shorter finger's tip (e.g. Pinky)!
    hand_v_world: Dict[int, Vector] = {}
    for vi in main_isl["vert_indices"]:
        p = mw @ verts[vi].co
        if p.x < shoulder_x - 0.015 * H:
            continue
        rel_arm = p - shoulder_l_p
        t_arm = rel_arm.dot(arm_dir)
        if -0.01 * H <= t_arm <= arm_len + 0.01 * H:
            if (rel_arm - arm_dir * t_arm).length <= tube_r:
                if (p - wrist_l_p).dot(u) >= -0.005 * H:
                    hand_v_world[vi] = p

    hand_adj: Dict[int, List[int]] = {vi: [] for vi in hand_v_world}
    for e in body.data.edges:
        a, b = e.vertices[0], e.vertices[1]
        if a in hand_adj and b in hand_adj:
            hand_adj[a].append(b)
            hand_adj[b].append(a)

    def _connected_comps(vset: set) -> List[List[int]]:
        seen = set()
        comps: List[List[int]] = []
        for s in vset:
            if s in seen:
                continue
            stack = [s]
            seen.add(s)
            comp = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in hand_adj.get(cur, ()):
                    if nb in vset and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            comps.append(comp)
        return comps

    # Measure palm thickness center (w_mid) and fallback 4-finger v-span
    knuckle_pts = [p for p in hand_pts if 0.38 * hand_len <= (p - wrist_l_p).dot(u) <= 0.56 * hand_len]
    w_mid = (
        0.5 * (min((p - wrist_l_p).dot(w) for p in knuckle_pts) + max((p - wrist_l_p).dot(w) for p in knuckle_pts))
        if knuckle_pts else 0.0
    )

    finger_positions: Dict[str, Vector] = {}
    topo_four: Optional[Dict[str, List[int]]] = None
    topo_u_cut = 0.65

    # Scan webbing cut plane to find 4 clean disconnected finger tubes (Index, Middle, Ring, Pinky)
    for u_cut in (0.65, 0.62, 0.68, 0.59, 0.71, 0.56):
        distal_set = {vi for vi, p in hand_v_world.items() if (p - wrist_l_p).dot(u) >= u_cut * hand_len}
        comps = [c for c in _connected_comps(distal_set) if len(c) >= 12]
        # Filter out thumb if it extends past u_cut (thumb has much lower max_u than 4 fingers and highest v)
        if len(comps) > 4:
            # Keep the 4 components with largest max_u (the 4 long fingers always out-reach the thumb)
            comps.sort(key=lambda c: max((hand_v_world[vi] - wrist_l_p).dot(u) for vi in c), reverse=True)
            comps = comps[:4]
        if len(comps) == 4:
            # Sort strictly from Pinky (min v) -> Ring -> Middle -> Index (max v)
            comps.sort(key=lambda c: sum((hand_v_world[vi] - wrist_l_p).dot(v) for vi in c) / len(c))
            # Sanity verify 4 distinct non-overlapping v-centers
            v_means = [sum((hand_v_world[vi] - wrist_l_p).dot(v) for vi in c) / len(c) for c in comps]
            if (v_means[3] - v_means[0]) >= 0.018 * H:
                topo_four = {
                    "pinky": comps[0],
                    "ring": comps[1],
                    "middle": comps[2],
                    "index": comps[3],
                }
                topo_u_cut = u_cut
                break

    if topo_four is not None:
        ub_map = {"index": 0.50, "middle": 0.51, "ring": 0.49, "pinky": 0.46}
        for fname in ("pinky", "ring", "middle", "index"):
            comp = topo_four[fname]
            c_pts = [hand_v_world[vi] for vi in comp]
            u_vals = [(p - wrist_l_p).dot(u) for p in c_pts]
            max_u = max(u_vals)
            min_u = min(u_vals)
            # Exact fingertip strictly inside this finger's own disconnected mesh tube!
            tip_cl = [p for p, uv in zip(c_pts, u_vals) if uv >= max_u - 0.005 * H]
            c_t = sum(tip_cl, Vector((0, 0, 0))) / len(tip_cl)
            # Proximal shaft ring of this finger tube -> exact true finger axis
            prox_cl = [p for p, uv in zip(c_pts, u_vals) if uv <= min_u + 0.009 * H]
            c_prox = sum(prox_cl, Vector((0, 0, 0))) / len(prox_cl)
            f_vec = c_t - c_prox
            f_dir = f_vec.normalized() if f_vec.length > 1e-4 else u
            p_tip = c_t - f_dir * (0.0025 * H)
            # Extrapolate straight back along the finger's true shaft axis to its MCP knuckle plane!
            target_u = ub_map[fname] * hand_len
            cur_u = (c_prox - wrist_l_p).dot(u)
            du = max(0.0, cur_u - target_u)
            cos_fu = max(0.5, f_dir.dot(u))
            p_base = c_prox - f_dir * (du / cos_fu)
            # Keep base cleanly centered in palm thickness (w)
            b_rel = p_base - wrist_l_p
            p_base = wrist_l_p + u * b_rel.dot(u) + v * b_rel.dot(v) + w * (0.65 * b_rel.dot(w) + 0.35 * w_mid)
            finger_positions[f"{fname}_base_l"] = p_base
            finger_positions[f"{fname}_tip_l"] = p_tip

        # Thumb: vertices strictly anterior to Index finger's anterior border!
        idx_v_max = max((hand_v_world[vi] - wrist_l_p).dot(v) for vi in topo_four["index"])
        four_v_span = max(
            0.025 * H,
            (finger_positions["index_base_l"] - wrist_l_p).dot(v)
            - (finger_positions["pinky_base_l"] - wrist_l_p).dot(v),
        )
        four_verts = set().union(*topo_four.values())
        thumb_set = {
            vi for vi, p in hand_v_world.items()
            if vi not in four_verts
            and 0.14 * hand_len <= (p - wrist_l_p).dot(u) <= 0.74 * hand_len
            and (p - wrist_l_p).dot(v) > idx_v_max + 0.003 * H
        }
        thumb_comps = [c for c in _connected_comps(thumb_set) if len(c) >= 10]
        if thumb_comps:
            t_comp = max(thumb_comps, key=len)
            thumb_cands = [hand_v_world[vi] for vi in t_comp]
        else:
            thumb_cands = [hand_v_world[vi] for vi in thumb_set]
        if thumb_cands:
            min_tu = min((p - wrist_l_p).dot(u) for p in thumb_cands)
            base_cl = [p for p in thumb_cands if (p - wrist_l_p).dot(u) <= min_tu + 0.015 * H]
            p_base = sum(base_cl, Vector((0, 0, 0))) / len(base_cl) if base_cl else (
                wrist_l_p + u * (0.24 * hand_len) + v * (idx_v_max + 0.25 * four_v_span) + w * w_mid
            )
            max_td = max((p - p_base).length for p in thumb_cands)
            tip_cl = [p for p in thumb_cands if (p - p_base).length >= max_td - 0.006 * H]
            c_t = sum(tip_cl, Vector((0, 0, 0))) / len(tip_cl)
            t_dir = (c_t - p_base).normalized() if (c_t - p_base).length > 1e-4 else (u + v).normalized()
            p_tip = c_t - t_dir * (0.0025 * H)
        else:
            p_base = wrist_l_p + u * (0.24 * hand_len) + v * (idx_v_max + 0.25 * four_v_span) + w * w_mid
            p_tip = wrist_l_p + u * (0.58 * hand_len) + v * (idx_v_max + 0.60 * four_v_span) + w * w_mid
        finger_positions["thumb_base_l"] = p_base
        finger_positions["thumb_tip_l"] = p_tip
    else:
        # Mitten / merged-fingers fallback: geometric quarter-bands with strict anatomical pinky cap
        distal_pts = [p for p in hand_pts if (p - wrist_l_p).dot(u) >= 0.66 * hand_len]
        if len(distal_pts) >= 12:
            vs = [(p - wrist_l_p).dot(v) for p in distal_pts]
            v_pinky, v_index = min(vs), max(vs)
        else:
            v_pinky, v_index = -0.025 * H, 0.025 * H
        four_span = max(0.028 * H, v_index - v_pinky)
        finger_specs = {
            "thumb":  (0.24, 1.15, 0.58, 1.48),
            "index":  (0.50, 0.875, 0.94, 0.875),
            "middle": (0.51, 0.625, 1.00, 0.625),
            "ring":   (0.49, 0.375, 0.94, 0.375),
            "pinky":  (0.46, 0.125, 0.80, 0.125),
        }
        for fname, (ub, vb_q, ut, vt_q) in finger_specs.items():
            vb_val = v_pinky + vb_q * four_span
            vt_val = v_pinky + vt_q * four_span
            p_base = wrist_l_p + u * (ub * hand_len) + v * vb_val + w * w_mid
            p_tip = wrist_l_p + u * (ut * hand_len) + v * vt_val + w * w_mid
            if hand_pts and fname != "thumb":
                band_half = 0.08 * four_span
                u_cap = (0.85 if fname == "pinky" else 1.02) * hand_len
                near_t = [
                    p for p in hand_pts
                    if abs((p - wrist_l_p).dot(v) - vt_val) <= band_half
                    and 0.54 * hand_len <= (p - wrist_l_p).dot(u) <= u_cap
                ]
                if near_t:
                    max_u = max((p - wrist_l_p).dot(u) for p in near_t)
                    tip_cl = [p for p in near_t if (p - wrist_l_p).dot(u) >= max_u - 0.005 * H]
                    c_t = sum(tip_cl, Vector((0, 0, 0))) / len(tip_cl)
                    p_tip = c_t - u * (0.002 * H)
            finger_positions[f"{fname}_base_l"] = p_base
            finger_positions[f"{fname}_tip_l"] = p_tip

    # --- 5. Face Landmarks (Snapped to Head Surface / Eye / Teeth / Tongue!) ---
    head_h = max(0.10 * H, top_z - chin_p.z)
    ipd = abs(eye_l.x - mid_x) * 2.0 if eye_l else 0.042 * H

    # Brow Mid (L): above eye center, raycast onto front forehead surface
    brow_z = eye_l.z + 0.14 * head_h
    brow_hit, _, _, _ = tree.ray_cast(Vector((eye_l.x, eye_l.y - 0.18 * H, brow_z)), Vector((0, 1, 0)), 0.30 * H)
    brow_l_p = brow_hit if brow_hit is not None else Vector((eye_l.x, eye_l.y - 0.015 * H, brow_z))

    # Nose Tip: front-most (-Y) point on midline between eyes and mouth
    nose_z_lo = chin_p.z + 0.30 * head_h
    nose_z_hi = eye_l.z - 0.04 * head_h
    nose_pts = _slice_pts(nose_z_lo, nose_z_hi, mid_x - 0.012 * H, mid_x + 0.012 * H)
    if nose_pts:
        nose_tip_p = min(nose_pts, key=lambda p: p.y)
        nose_tip_p = Vector((mid_x, nose_tip_p.y, nose_tip_p.z))
    else:
        nose_tip_p = Vector((mid_x, eye_l.y - 0.032 * H, chin_p.z + 0.36 * head_h))

    # Mouth Center: detect exact midline lip slit (inward +Y crease STRICTLY below nose/philtrum & above chin!)
    # Searching strictly below nose_tip_p.z - 0.09*head_h ensures we NEVER pick the nose-philtrum dimple!
    mouth_z = split_z if split_z is not None else (chin_p.z + 0.16 * head_h)
    lip_z_lo = chin_p.z + 0.07 * head_h
    lip_z_hi = nose_tip_p.z - 0.095 * head_h
    if lip_z_hi > lip_z_lo + 0.008:
        n_rays = max(16, int((lip_z_hi - lip_z_lo) / 0.0008))
        prof_z: List[float] = []
        prof_y: List[float] = []
        for k in range(n_rays + 1):
            zk = lip_z_lo + (lip_z_hi - lip_z_lo) * (k / n_rays)
            hit, _, _, _ = tree.ray_cast(Vector((mid_x, nose_tip_p.y - 0.10 * H, zk)), Vector((0.0, 1.0, 0.0)), 0.20 * H)
            if hit is not None:
                prof_z.append(zk)
                prof_y.append(hit.y)
        # Find deepest sharp inward (+Y) crease sandwiched closely (±7 mm) between upper lip peak & lower lip peak!
        win = max(3, int(0.007 / max(1e-4, (lip_z_hi - lip_z_lo) / max(1, n_rays))))
        best_crease_score = -1e9
        best_crease_z = None
        for i in range(2, len(prof_y) - 2):
            lo_min_y = min(prof_y[max(0, i - win):i])
            hi_min_y = min(prof_y[i + 1:min(len(prof_y), i + win + 1)])
            depth = prof_y[i] - max(lo_min_y, hi_min_y)
            if depth > 0.0008:
                # Slight preference for being near teeth split (biased slightly below for natural overbite)
                prior_z = (split_z - 0.005) if split_z is not None else mouth_z
                score = depth - abs(prof_z[i] - prior_z) * 0.15
                if score > best_crease_score:
                    best_crease_score = score
                    best_crease_z = prof_z[i]
        if best_crease_z is not None:
            mouth_z = best_crease_z
    mouth_hit, _, _, _ = tree.ray_cast(Vector((mid_x, nose_tip_p.y - 0.12 * H, mouth_z)), Vector((0, 1, 0)), 0.25 * H)
    mouth_center_p = mouth_hit if mouth_hit is not None else Vector((mid_x, chin_p.y - 0.004 * H, mouth_z))

    # Mouth Corner (L)
    mc_x = mid_x + 0.40 * ipd
    mc_hit, _, _, _ = tree.ray_cast(Vector((mc_x, mouth_center_p.y - 0.12 * H, mouth_z)), Vector((0, 1, 0)), 0.25 * H)
    mouth_corner_l_p = mc_hit if mc_hit is not None else Vector((mc_x, mouth_center_p.y + 0.015 * H, mouth_z))

    # Jaw Pivot (TMJ): vertically between mouth and eye, depth behind eye (near ear/neck axis)
    jaw_pivot_p = Vector((
        mid_x,
        neck_p.y - 0.004 * H,
        0.55 * mouth_center_p.z + 0.45 * eye_l.z,
    ))

    # Tongue Root & Tip: exact from tongue_mesh if assigned, else inside mouth behind lips
    if props.tongue_mesh and props.tongue_mesh.type == "MESH":
        t_min, t_max = get_world_bbox(props.tongue_mesh)
        t_x = 0.5 * (t_min.x + t_max.x)
        t_z = 0.5 * (t_min.z + t_max.z)
        t_len = max(0.015, t_max.y - t_min.y)
        tongue_root_p = Vector((t_x, t_max.y - 0.08 * t_len, t_z))
        tongue_tip_p = Vector((t_x, t_min.y + 0.05 * t_len, t_z))
    else:
        tongue_root_p = Vector((mid_x, jaw_pivot_p.y - 0.015 * H, mouth_center_p.z - 0.004 * H))
        tongue_tip_p = Vector((mid_x, mouth_center_p.y + 0.016 * H, mouth_center_p.z - 0.004 * H))

    # Write ALL markers into NovaCap_Markers collection (with X-mirroring!)
    use_sym = bool(props.use_symmetry)
    placements = {
        "head_top": head_top_p,
        "neck": neck_p,
        "chin": chin_p,
        "shoulder_l": shoulder_l_p,
        "elbow_l": elbow_l_p,
        "wrist_l": wrist_l_p,
        "spine_root": spine_root_p,
        "hip_l": hip_l_p,
        "knee_l": knee_l_p,
        "ankle_l": ankle_l_p,
        "toe_l": toe_l_p,
        "eye_l": eye_l,
        "brow_l": brow_l_p,
        "nose_tip": nose_tip_p,
        "mouth_center": mouth_center_p,
        "mouth_corner_l": mouth_corner_l_p,
        "jaw_pivot": jaw_pivot_p,
        "tongue_root": tongue_root_p,
        "tongue_tip": tongue_tip_p,
        **finger_positions,
    }
    for k, loc in placements.items():
        set_marker(scene, k, loc, char_height=H, mirror=use_sym, mid_x=mid_x)

    # If separate or combined right eye was measured asymmetrically, honor its exact center
    if eye_r is not None:
        set_marker(scene, "eye_r", eye_r, char_height=H, mirror=False, mid_x=mid_x)

    props.status_message = f"Placed {count_markers()} Smart Markers (H={H:.2f}m). Adjust any marker or click Generate Rig."
    # Ensure 3D overlay is registered & redraw all 3D viewports immediately!
    try:
        from .marker_overlay import ensure_marker_overlay_registered, tag_view3d_redraw
        ensure_marker_overlay_registered()
        tag_view3d_redraw(context)
    except Exception:
        pass
    return True, props.status_message


# ---------------------------------------------------------------------------
# Blender Operators: Detect, Auto-Place, Clear, Interactive Cursor Click
# ---------------------------------------------------------------------------
class NOVACAP_OT_autorig_detect_meshes(bpy.types.Operator):
    bl_idname = "novacap.autorig_detect_meshes"
    bl_label = "Auto-Detect Character Meshes"
    bl_description = "Scan the scene for Body, Eyes (Combined or Separate), Teeth (Combined or Separate), and Tongue meshes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        res = auto_detect_character_meshes(context)
        self.report({"INFO"}, res["summary"])
        return {"FINISHED"}


class NOVACAP_OT_autorig_auto_markers(bpy.types.Operator):
    bl_idname = "novacap.autorig_auto_markers"
    bl_label = "Auto-Place All Markers"
    bl_description = "Automatically detect and place Body, 30-Finger, and Face Smart Markers on the character mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg = auto_place_all_markers(context)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_autorig_clear_markers(bpy.types.Operator):
    bl_idname = "novacap.autorig_clear_markers"
    bl_label = "Clear Markers"
    bl_description = "Remove all Nova Cap Smart Marker empties from the scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        clear_all_markers()
        context.scene.novacap_autorig.status_message = "Cleared all Smart Markers."
        self.report({"INFO"}, "Cleared all Nova Cap Smart Markers.")
        return {"FINISHED"}


class NOVACAP_OT_autorig_click_marker(bpy.types.Operator):
    """Auto-Rig Pro style modal cursor raycast placement on the character mesh."""

    bl_idname = "novacap.autorig_click_marker"
    bl_label = "Place Smart Marker"
    bl_description = "Click on the character mesh in the 3D Viewport to place this Smart Marker (Esc/Right-Click to cancel)"
    bl_options = {"REGISTER", "UNDO"}

    marker_key: bpy.props.StringProperty(default="neck")  # type: ignore
    guided: bpy.props.BoolProperty(default=False)  # type: ignore

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Run Smart Marker placement from the 3D Viewport.")
            return {"CANCELLED"}
        props = context.scene.novacap_autorig
        if props.body_mesh is None:
            auto_detect_character_meshes(context)
        if props.body_mesh is None:
            self.report({"ERROR"}, "Assign a Body Mesh first.")
            return {"CANCELLED"}

        self._queue = list(GUIDED_SEQUENCE) if self.guided else [self.marker_key]
        self._step = 0
        self._tree = build_world_bvhtree(props.body_mesh)
        b_min, b_max = get_world_bbox(props.body_mesh)
        self._H = max(0.2, b_max.z - b_min.z)
        self._mid_x = 0.5 * (b_min.x + b_max.x)

        context.window.cursor_modal_set("CROSSHAIR")
        self._update_header(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _update_header(self, context):
        key = self._queue[self._step]
        label = MARKER_SPECS.get(key, (key,))[0]
        if self.guided:
            txt = f"Nova Cap Smart Rig [{self._step + 1}/{len(self._queue)}]: Left-Click on {label}  |  Right-Click / ESC to cancel"
        else:
            txt = f"Nova Cap Smart Rig: Left-Click on {label}  |  Right-Click / ESC to cancel"
        context.area.header_text_set(txt)

    def _finish(self, context, cancelled: bool = False):
        context.window.cursor_modal_restore()
        if context.area:
            context.area.header_text_set(None)
        if not cancelled and self.guided:
            # Fill in derived elbow/knee/toe/face/finger markers automatically around the 6 clicked anchors!
            self._fill_derived_from_core(context)
        return {"CANCELLED"} if cancelled else {"FINISHED"}

    def _fill_derived_from_core(self, context):
        """Derive Elbow, Knee, Hip, Toe, Head Top, Face & Fingers cleanly around the 6 user-placed core markers."""
        props = context.scene.novacap_autorig
        # Keep user's exact clicked core markers, auto-place the rest, then restore user clicks!
        saved = {k: get_marker_pos(k) for k in GUIDED_SEQUENCE if get_marker_pos(k) is not None}
        auto_place_all_markers(context)
        for k, pos in saved.items():
            set_marker(context.scene, k, pos, char_height=self._H, mirror=bool(props.use_symmetry), mid_x=self._mid_x)
        # Re-interpolate elbow & knee strictly between user's clicked shoulder/wrist and root/ankle!
        sh = get_marker_pos("shoulder_l")
        wr = get_marker_pos("wrist_l")
        if sh and wr:
            elb = center_point_in_limb(self._tree, sh.lerp(wr, 0.48), axis="YZ", span=0.14 * self._H)
            elb.y += 0.004 * self._H
            set_marker(context.scene, "elbow_l", elb, char_height=self._H, mirror=bool(props.use_symmetry), mid_x=self._mid_x)
        hp = get_marker_pos("hip_l")
        ak = get_marker_pos("ankle_l")
        if hp and ak:
            kn = center_point_in_limb(self._tree, hp.lerp(ak, 0.48), axis="XY", span=0.14 * self._H)
            kn.y -= 0.005 * self._H
            set_marker(context.scene, "knee_l", kn, char_height=self._H, mirror=bool(props.use_symmetry), mid_x=self._mid_x)

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC"}:
            return self._finish(context, cancelled=True)

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            region = context.region
            rv3d = context.region_data
            if region is None or rv3d is None:
                return {"PASS_THROUGH"}
            # Ignore clicks outside the 3D viewport canvas (e.g. N-panel sidebar / header)
            if not (0 <= event.mouse_region_x <= region.width and 0 <= event.mouse_region_y <= region.height):
                return {"PASS_THROUGH"}
            props = context.scene.novacap_autorig
            if props.body_mesh is None or props.body_mesh.name not in context.scene.objects:
                return self._finish(context, cancelled=True)
            coord = (event.mouse_region_x, event.mouse_region_y)
            ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)

            hit_loc, _, _, _ = self._tree.ray_cast(ray_origin, ray_dir)
            if hit_loc is None:
                # Fallback: intersect vertical plane at character Y center
                props = context.scene.novacap_autorig
                b_min, b_max = get_world_bbox(props.body_mesh)
                mid_y = 0.5 * (b_min.y + b_max.y)
                if abs(ray_dir.y) > 1e-6:
                    t = (mid_y - ray_origin.y) / ray_dir.y
                    if t > 0:
                        hit_loc = ray_origin + ray_dir * t

            if hit_loc is not None:
                props = context.scene.novacap_autorig
                key = self._queue[self._step]
                base_key = get_base_marker_key(key)
                _, is_sym, center_vol, _, _ = MARKER_SPECS.get(base_key, (key, False, False, 0.012, (1, 1, 1, 1)))
                loc = hit_loc.copy()
                # If user placed a Right (_r) marker, store cleanly on right side and mirror onto Left if symmetry on
                if is_sym and key.endswith("_r"):
                    if props.snap_to_volume and center_vol:
                        loc = center_point_in_mesh_y(self._tree, loc, span=0.30 * self._H)
                    set_marker(context.scene, key, loc, char_height=self._H, mirror=False, mid_x=self._mid_x)
                    if props.use_symmetry:
                        mir_loc = Vector((2.0 * self._mid_x - loc.x, loc.y, loc.z))
                        set_marker(context.scene, base_key, mir_loc, char_height=self._H, mirror=False, mid_x=self._mid_x)
                    select_marker_by_key(context, key)
                else:
                    if is_sym and key.endswith("_l") and loc.x < self._mid_x:
                        if props.use_symmetry:
                            loc.x = 2.0 * self._mid_x - loc.x
                    if props.snap_to_volume and center_vol:
                        loc = center_point_in_mesh_y(self._tree, loc, span=0.30 * self._H)
                    if not is_sym and props.use_symmetry and key in ("neck", "chin", "spine_root", "head_top", "nose_tip", "mouth_center", "jaw_pivot", "tongue_root", "tongue_tip"):
                        loc.x = self._mid_x
                    set_marker(
                        context.scene,
                        key,
                        loc,
                        char_height=self._H,
                        mirror=bool(props.use_symmetry),
                        mid_x=self._mid_x,
                    )
                    select_marker_by_key(context, key)
                self._step += 1
                if self._step >= len(self._queue):
                    props.status_message = f"Placed {get_marker_label(key)}. Drag (G) to fine-tune or click Generate Rig."
                    return self._finish(context, cancelled=False)
                self._update_header(context)
            return {"RUNNING_MODAL"}

        # Allow viewport orbit / pan / zoom while placing markers!
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}


class NOVACAP_OT_autorig_select_marker(bpy.types.Operator):
    """Click a joint on the Visual Body Map Layout to highlight & select it (or place if missing)."""

    bl_idname = "novacap.autorig_select_marker"
    bl_label = "Select / Highlight Smart Marker"
    bl_description = "Highlight & select this Smart Marker in the 3D Viewport (shows its name & placement guide; places it if not created yet)"
    bl_options = {"REGISTER", "UNDO"}

    marker_key: bpy.props.StringProperty(default="neck")  # type: ignore
    reposition: bpy.props.BoolProperty(default=False)  # type: ignore

    def execute(self, context):
        key = self.marker_key
        obj = get_marker_obj(key, context.scene)
        if obj is not None and not self.reposition:
            select_marker_by_key(context, key)
            label = get_marker_label(key)
            hint = get_marker_hint(key)
            context.scene.novacap_autorig.status_message = f"Selected '{label}': {hint} (press G to move)"
            self.report({"INFO"}, f"{label}: {hint}")
            return {"FINISHED"}

        # Not placed yet (or explicit Reposition requested) -> start interactive click-placement if in 3D Viewport!
        if context.area is not None and context.area.type == "VIEW_3D":
            bpy.ops.novacap.autorig_click_marker("INVOKE_DEFAULT", marker_key=key, guided=False)
            return {"FINISHED"}
        self.report({"WARNING"}, f"Marker '{get_marker_label(key)}' not placed yet. Click Auto-Place Markers first.")
        return {"CANCELLED"}


class NOVACAP_OT_autorig_mirror_markers(bpy.types.Operator):
    """Mirror all Left (+X) Smart Markers symmetrically across to Right (-X), or active marker to its partner."""

    bl_idname = "novacap.autorig_mirror_markers"
    bl_label = "Sync Mirror (L -> R)"
    bl_description = "Mirror all Left (+X) Smart Markers across the character centerline to Right (-X) (or active Right marker to Left)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        mid_x = 0.0
        H = 1.65
        if props.body_mesh and props.body_mesh.type == "MESH":
            b_min, b_max = get_world_bbox(props.body_mesh)
            mid_x = 0.5 * (b_min.x + b_max.x)
            H = max(0.2, b_max.z - b_min.z)

        # If a Right (_r) marker is actively selected, mirror that specific R -> L; otherwise mirror ALL L -> R!
        act_key = get_active_marker_key(context)
        mirrored = 0
        if act_key and act_key.endswith("_r"):
            pos = get_marker_pos(act_key)
            if pos is not None:
                partner = act_key[:-2] + "_l"
                set_marker(context.scene, partner, Vector((2.0 * mid_x - pos.x, pos.y, pos.z)), char_height=H, mirror=False, mid_x=mid_x)
                mirrored = 1
        else:
            for k, (_, is_sym, _, _, _) in MARKER_SPECS.items():
                if not is_sym or not k.endswith("_l"):
                    continue
                pos = get_marker_pos(k)
                if pos is not None:
                    partner = k[:-2] + "_r"
                    set_marker(context.scene, partner, Vector((2.0 * mid_x - pos.x, pos.y, pos.z)), char_height=H, mirror=False, mid_x=mid_x)
                    mirrored += 1

        msg = f"Synced {mirrored} symmetric Smart Marker pair(s) across X={mid_x:.3f}."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_autorig_snap_marker_center(bpy.types.Operator):
    """Snap the currently selected Smart Marker cleanly into the center of the body/limb mesh depth."""

    bl_idname = "novacap.autorig_snap_marker_center"
    bl_label = "Snap Inside Limb"
    bl_description = "Center the selected Smart Marker inside the character's mesh thickness (front-to-back Y)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        key = get_active_marker_key(context)
        if not key:
            self.report({"WARNING"}, "Select a Smart Marker first.")
            return {"CANCELLED"}
        obj = get_marker_obj(key, context.scene)
        if obj is None or props.body_mesh is None or props.body_mesh.type != "MESH":
            self.report({"WARNING"}, "Assign a Body Mesh and select a Smart Marker first.")
            return {"CANCELLED"}
        tree = build_world_bvhtree(props.body_mesh)
        b_min, b_max = get_world_bbox(props.body_mesh)
        H = max(0.2, b_max.z - b_min.z)
        mid_x = 0.5 * (b_min.x + b_max.x)
        snapped = center_point_in_mesh_y(tree, obj.matrix_world.translation.copy(), span=0.35 * H)
        obj.location = snapped
        # Also mirror partner if X-Mirror Symmetry is ON
        if props.use_symmetry:
            mk = get_mirror_key(key)
            if mk:
                mobj = get_marker_obj(mk, context.scene)
                if mobj is not None:
                    mobj.location = Vector((2.0 * mid_x - snapped.x, snapped.y, snapped.z))
        msg = f"Snapped '{get_marker_label(key)}' cleanly inside limb volume."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}
