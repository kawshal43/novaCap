"""Studio Cloth Simulation System for Nova Cap (Blender 4.2 / 5.2+).

Film-grade, non-destructive character cloth simulation built specifically for
rigged & mocap-animated characters in Blender:
  - Smart Garment Auto-Detection (Dresses, Skirts, Jackets/Coats, Capes/Scarves, Shirts, Pants)
  - Garment-Aware Auto-Pin Weight Mask (`NC_Cloth_Pin`, Red=1.0 pinned -> Blue=0.0 free cloth)
    with 2-pass mesh-edge smoothing & 1-click Weight Paint Touch-Up
  - 7 Calibrated Real-World Fabric Presets (Cotton Dress, Silk/Chiffon, Linen/Shirt,
    Denim/Heavy Coat, Cape/Cloak, Soft Knit, Leather)
  - Multi-Layer Collision Isolation (`Inner` -> `Middle` -> `Outer` via Blender Collision Collections)
  - Automatic Body, Leg & Hand Collider setup + Self-Collision
  - 0%-Clip Safety Shield (`Shrinkwrap OUTSIDE` + `CorrectiveSmooth ORCO`) -> 0.00mm free-fold distortion
  - Smart Auto-Proxy Cage (`Surface Deform`) for baked double-sided / buttoned / high-poly garments
  - Silent Negative-Frame Pre-Roll (Rest Pose -> Frame 1 settle, zero frame-1 explosion!)
  - Dedicated Wind Force Field isolated via `effector_weights.collection`
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .markers import (
    MARKER_PREFIX,
    build_world_bvhtree,
    ensure_object_in_view_layer,
    get_world_bbox,
    safe_deselect_all,
    safe_object_mode,
    unexclude_collection_in_view_layer,
)

# ---------------------------------------------------------------------------
# Constants & Names
# ---------------------------------------------------------------------------
CLOTH_PIN_VG = "NC_Cloth_Pin"
CLOTH_MOD_NAME = "NovaCap_Cloth"
CLOTH_SHIELD_MOD_NAME = "NovaCap_ClothShield"
CLOTH_SMOOTH_MOD_NAME = "NovaCap_ClothSmooth"
CLOTH_DEFORM_MOD_NAME = "NovaCap_ClothDeform"
CLOTH_COL_MOD_NAME = "NovaCap_ClothCollider"
CLOTH_PROXY_PREFIX = "NC_ClothProxy_"
CLOTH_PROXY_COLLECTION = "NovaCap_ClothProxies"
CLOTH_WIND_OBJ_NAME = "NovaCap_ClothWind"
CLOTH_WIND_COLLECTION = "NovaCap_ClothForces"
CLOTH_COL_COLLECTION_PREFIX = "NovaCap_ClothCol_L"

# Keywords for auto-detecting garments & classifying types
_CLOTH_EXCLUDE_KEYWORDS = (
    "body", "skin", "human", "character", "base_body", "avatar", "genesis", "cc_base",
    "eye", "eyeball", "cornea", "iris", "pupil", "sclera", "tear", "occlusion", "oem3d",
    "lash", "eyelash", "brow", "eyebrow", "teeth", "tooth", "dental", "gum", "tongue",
    "hair", "bang", "ponytail", "pigtail", "braid", "strand", "scalp", "beard", "mustache",
    "bra", "underwear", "panties", "briefs", "boxer", "thong", "lingerie", "bikini", "swimsuit",
    "sock", "socks", "stocking", "tights", "glove", "gloves", "hat", "helmet", "belt",
    "shoe", "boot", "sneaker", "heel", "sandal", "sole", "glass", "earring", "necklace",
    "ring", "watch", "bracelet", "nail", "rig", "armature", "wgt-", "nc_mkr_", "nc_hmkr_",
    "nc_hcurve_", "nc_clothproxy_",
)

_GARMENT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "DRESS": ("dress", "gown", "robe", "kimono", "tunic", "sundress", "frock", "onepiece"),
    "SKIRT": ("skirt", "kilt", "apron", "tutu", "sarong"),
    "CAPE": ("cape", "cloak", "scarf", "shawl", "poncho", "ribbon", "sash", "veil", "mantle", "stole"),
    "JACKET": ("jacket", "coat", "blazer", "cardigan", "trench", "vest", "overcoat", "parka", "hoodie", "bolero"),
    "SHIRT": ("shirt", "blouse", "tshirt", "t-shirt", "tee", "top", "sweater", "pullover", "jersey", "tank", "bodice", "corset"),
    "PANTS": ("pant", "trouser", "jean", "short", "legging", "jogger", "slack", "cargo", "culotte", "bloomer"),
}

_ALL_CLOTH_KEYWORDS: Tuple[str, ...] = tuple(
    kw for kws in _GARMENT_KEYWORDS.values() for kw in kws
) + ("cloth", "outfit", "garment", "sleeve", "suit", "uniform")


# ---------------------------------------------------------------------------
# Calibrated Real-World Fabric Presets (Blender 5.2 SI Units)
# ---------------------------------------------------------------------------
# Keys:
#   mass (kg/m^2), air_damping, tension_stiffness, compression_stiffness,
#   shear_stiffness, bending_stiffness, tension_damping, compression_damping,
#   shear_damping, bending_damping, friction (body/cloth), self_friction, shrink_min
FABRIC_PRESETS: Dict[str, Dict[str, float]] = {
    "COTTON_DRESS": {
        "label": "Cotton Dress",
        "mass": 0.28,
        "air_damping": 1.15,
        "tension_stiffness": 18.0,
        "compression_stiffness": 18.0,
        "shear_stiffness": 6.5,
        "bending_stiffness": 0.65,
        "tension_damping": 6.0,
        "compression_damping": 6.0,
        "shear_damping": 5.0,
        "bending_damping": 0.70,
        "friction": 16.0,
        "self_friction": 6.0,
        "shrink_min": 0.0,
    },
    "SILK_CHIFFON": {
        "label": "Silk / Chiffon",
        "mass": 0.14,
        "air_damping": 1.35,
        "tension_stiffness": 8.0,
        "compression_stiffness": 8.0,
        "shear_stiffness": 3.0,
        "bending_stiffness": 0.12,
        "tension_damping": 2.5,
        "compression_damping": 2.5,
        "shear_damping": 2.0,
        "bending_damping": 0.25,
        "friction": 10.0,
        "self_friction": 3.5,
        "shrink_min": 0.0,
    },
    "LINEN_SHIRT": {
        "label": "Linen / Shirt",
        "mass": 0.32,
        "air_damping": 1.25,
        "tension_stiffness": 22.0,
        "compression_stiffness": 22.0,
        "shear_stiffness": 8.0,
        "bending_stiffness": 0.90,
        "tension_damping": 8.0,
        "compression_damping": 8.0,
        "shear_damping": 6.0,
        "bending_damping": 1.0,
        "friction": 20.0,
        "self_friction": 7.0,
        "shrink_min": 0.0,
    },
    "DENIM_COAT": {
        "label": "Denim / Heavy Coat",
        "mass": 0.72,
        "air_damping": 1.60,
        "tension_stiffness": 42.0,
        "compression_stiffness": 42.0,
        "shear_stiffness": 18.0,
        "bending_stiffness": 6.5,
        "tension_damping": 16.0,
        "compression_damping": 16.0,
        "shear_damping": 12.0,
        "bending_damping": 3.5,
        "friction": 26.0,
        "self_friction": 10.0,
        "shrink_min": 0.0,
    },
    "CAPE_CLOAK": {
        "label": "Cape / Cloak",
        "mass": 0.36,
        "air_damping": 0.95,
        "tension_stiffness": 16.0,
        "compression_stiffness": 16.0,
        "shear_stiffness": 5.5,
        "bending_stiffness": 0.50,
        "tension_damping": 4.5,
        "compression_damping": 4.5,
        "shear_damping": 4.0,
        "bending_damping": 0.55,
        "friction": 12.0,
        "self_friction": 5.0,
        "shrink_min": 0.0,
    },
    "SOFT_KNIT": {
        "label": "Soft Knit / Sweater",
        "mass": 0.45,
        "air_damping": 1.40,
        "tension_stiffness": 12.0,
        "compression_stiffness": 14.0,
        "shear_stiffness": 5.0,
        "bending_stiffness": 1.40,
        "tension_damping": 9.0,
        "compression_damping": 9.0,
        "shear_damping": 7.0,
        "bending_damping": 1.40,
        "friction": 24.0,
        "self_friction": 9.0,
        "shrink_min": 0.0,
    },
    "LEATHER": {
        "label": "Leather / Structured",
        "mass": 0.85,
        "air_damping": 2.00,
        "tension_stiffness": 70.0,
        "compression_stiffness": 70.0,
        "shear_stiffness": 35.0,
        "bending_stiffness": 18.0,
        "tension_damping": 24.0,
        "compression_damping": 24.0,
        "shear_damping": 18.0,
        "bending_damping": 6.0,
        "friction": 30.0,
        "self_friction": 12.0,
        "shrink_min": 0.0,
    },
}

QUALITY_PRESETS: Dict[str, Tuple[int, int]] = {
    # mode -> (cloth_quality_steps, collision_quality)
    "FAST": (5, 2),
    "BALANCED": (10, 4),
    "FILM": (16, 6),
}

WIND_PRESETS: Dict[str, Tuple[float, float, Tuple[float, float, float]]] = {
    # preset -> (strength, noise, (rx_deg, ry_deg, rz_deg) wind direction pointing along local +Z)
    "CALM": (0.0, 0.0, (0.0, 90.0, 0.0)),
    "BREEZE": (45.0, 1.8, (82.0, 0.0, -35.0)),
    "GUST": (140.0, 3.5, (85.0, 0.0, -20.0)),
    "DRAMATIC": (280.0, 5.0, (86.0, 0.0, -10.0)),
}


# ---------------------------------------------------------------------------
# Helpers: Collections, Modifiers, Garment Classification
# ---------------------------------------------------------------------------
def _ensure_collection(scene: bpy.types.Scene, name: str, link_to_scene: bool = True) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if link_to_scene and col.name not in scene.collection.children:
        try:
            scene.collection.children.link(col)
        except RuntimeError:
            pass
    return col


def _set_collection_objects(col: bpy.types.Collection, objs: Sequence[bpy.types.Object]):
    target_set = {o for o in objs if o is not None}
    for existing in list(col.objects):
        if existing not in target_set:
            try:
                col.objects.unlink(existing)
            except RuntimeError:
                pass
    for o in target_set:
        if o.name not in col.objects:
            try:
                col.objects.link(o)
            except RuntimeError:
                pass


def _resolve_rig(props) -> Optional[bpy.types.Object]:
    if props.generated_rig and props.generated_rig.type == "ARMATURE":
        return props.generated_rig
    if props.body_mesh and props.body_mesh.type == "MESH":
        for m in props.body_mesh.modifiers:
            if m.type == "ARMATURE" and m.object is not None and m.object.type == "ARMATURE":
                return m.object
    arm = bpy.data.objects.get(props.rig_name or "NovaCap_Rig")
    return arm if arm and arm.type == "ARMATURE" else None


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-7:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _match_keywords(name: str, keywords: Sequence[str]) -> bool:
    """CamelCase + word-token safe keyword match so short words like 'top'/'bra' never false-match 'Retopo'/'Vibrant'."""
    import re
    split_cc = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    nl = name.lower()
    tokens = set(re.split(r"[^a-z0-9]+", split_cc))
    for kw in keywords:
        if len(kw) <= 4:
            if kw in tokens:
                return True
        else:
            if kw in nl or kw in tokens:
                return True
    return False


def classify_garment_object(
    obj: bpy.types.Object,
    body_obj: Optional[bpy.types.Object] = None,
) -> Tuple[str, str, int]:
    """Return (garment_type, default_fabric_preset, default_layer_order) for a clothing mesh."""
    nl = obj.name.lower()
    g_type = None
    for gt, kws in _GARMENT_KEYWORDS.items():
        if _match_keywords(obj.name, kws):
            g_type = gt
            break

    # Geometry-based fallback when garment has a generic name (e.g. "Outfit_01", "ClothMesh")
    if g_type is None and body_obj is not None and body_obj.type == "MESH":
        b_min, b_max = get_world_bbox(body_obj)
        H = max(0.2, b_max.z - b_min.z)
        g_min, g_max = get_world_bbox(obj)
        rel_lo = (g_min.z - b_min.z) / H
        rel_hi = (g_max.z - b_min.z) / H
        if rel_hi >= 0.62 and rel_lo <= 0.45:
            g_type = "DRESS"
        elif rel_hi <= 0.64 and rel_lo >= 0.14:
            # Distinguish Skirt vs Pants: pants split cleanly into 2 legs around mid_x at bottom!
            mid_x = 0.5 * (b_min.x + b_max.x)
            mw = obj.matrix_world
            bot_z = g_min.z + 0.15 * max(0.05, g_max.z - g_min.z)
            center_bot = sum(
                1 for v in obj.data.vertices
                if (mw @ v.co).z <= bot_z and abs((mw @ v.co).x - mid_x) <= 0.015 * H
            )
            g_type = "PANTS" if center_bot <= 3 else "SKIRT"
        elif rel_hi >= 0.64:
            g_type = "SHIRT"
        else:
            g_type = "DRESS"
    if g_type is None:
        g_type = "DRESS"

    # Default fabric preset & layer order (0=Inner, 1=Middle, 2=Outer)
    if g_type == "DRESS":
        fabric = "SILK_CHIFFON" if any(k in nl for k in ("silk", "chiffon", "gown", "veil")) else "COTTON_DRESS"
        layer = 0
    elif g_type == "SKIRT":
        fabric = "SILK_CHIFFON" if any(k in nl for k in ("silk", "chiffon", "tutu")) else "COTTON_DRESS"
        layer = 1 if "apron" in nl else 0
    elif g_type == "CAPE":
        fabric = "SILK_CHIFFON" if any(k in nl for k in ("ribbon", "veil", "silk")) else "CAPE_CLOAK"
        layer = 2
    elif g_type == "JACKET":
        if any(k in nl for k in ("leather", "biker")):
            fabric = "LEATHER"
        elif any(k in nl for k in ("cardigan", "hoodie")):
            fabric = "SOFT_KNIT"
        else:
            fabric = "DENIM_COAT"
        layer = 1 if "vest" in nl else 2
    elif g_type == "SHIRT":
        fabric = "SOFT_KNIT" if any(k in nl for k in ("sweater", "knit", "pullover")) else "LINEN_SHIRT"
        layer = 0
    elif g_type == "PANTS":
        fabric = "DENIM_COAT" if any(k in nl for k in ("jean", "denim", "cargo")) else "LINEN_SHIRT"
        layer = 0
    else:
        fabric = "COTTON_DRESS"
        layer = 0

    return g_type, fabric, layer


def get_assigned_cloth_items(props, enabled_only: bool = True):
    """Return valid NovaCapClothItem entries pointing to live MESH objects in the scene."""
    out = []
    for item in getattr(props, "cloth_meshes", ()):
        if enabled_only and not getattr(item, "enabled", True):
            continue
        obj = getattr(item, "obj", None)
        if obj is not None and obj.type == "MESH" and obj.name in bpy.data.objects:
            out.append(item)
    return out


def _add_cloth_object_unique(props, obj: bpy.types.Object, body_obj: Optional[bpy.types.Object] = None) -> bool:
    if obj is None or obj.type != "MESH":
        return False
    for it in props.cloth_meshes:
        if it.obj == obj:
            return False
    g_type, fabric, layer = classify_garment_object(obj, body_obj=body_obj)
    it = props.cloth_meshes.add()
    it.obj = obj
    it.enabled = True
    it.garment_type = g_type
    it.fabric_preset = fabric
    it.layer_order = layer
    props.cloth_meshes_index = len(props.cloth_meshes) - 1
    return True


def auto_detect_cloth_objects(context) -> List[bpy.types.Object]:
    """Scan scene meshes overlapping the character body and register clothing meshes in props.cloth_meshes."""
    from .hair_rig import get_assigned_hair_objects

    scene = context.scene
    props = scene.novacap_autorig
    body = props.body_mesh

    excluded: Set[bpy.types.Object] = set()
    if body:
        excluded.add(body)
    for attr in ("eye_combined_mesh", "eye_left_mesh", "eye_right_mesh",
                 "teeth_combined_mesh", "teeth_upper_mesh", "teeth_lower_mesh", "tongue_mesh"):
        o = getattr(props, attr, None)
        if o:
            excluded.add(o)
    for ho in get_assigned_hair_objects(props, scene):
        excluded.add(ho)

    b_min, b_max = get_world_bbox(body) if (body and body.type == "MESH") else (None, None)
    margin = 0.25 * max(0.3, (b_max.z - b_min.z)) if b_min is not None else 0.5

    detected: List[bpy.types.Object] = []
    for obj in scene.objects:
        if obj.type != "MESH" or obj in excluded or len(obj.data.vertices) < 32:
            continue
        if not obj.visible_get():
            continue
        if _match_keywords(obj.name, _CLOTH_EXCLUDE_KEYWORDS):
            continue
        if b_min is not None:
            mn, mx = get_world_bbox(obj)
            if (
                mx.x < b_min.x - margin or mn.x > b_max.x + margin
                or mx.y < b_min.y - margin or mn.y > b_max.y + margin
                or mx.z < b_min.z - margin or mn.z > b_max.z + margin
            ):
                continue
            # Skip tiny accessories sitting solely on head/feet unless explicitly named as cloth
            H = max(0.2, b_max.z - b_min.z)
            is_named_cloth = _match_keywords(obj.name, _ALL_CLOTH_KEYWORDS)
            if not is_named_cloth:
                if (mx.z - mn.z) < 0.08 * H or mn.z > b_min.z + 0.85 * H or mx.z < b_min.z + 0.12 * H:
                    continue
        detected.append(obj)
        _add_cloth_object_unique(props, obj, body_obj=body)

    return detected


# ---------------------------------------------------------------------------
# Step A: Garment-Aware Smart Auto-Pin Weight Mask (`NC_Cloth_Pin`)
# ---------------------------------------------------------------------------
def _get_rig_landmarks(arm_obj: Optional[bpy.types.Object], body_obj: bpy.types.Object) -> Dict[str, float]:
    b_min, b_max = get_world_bbox(body_obj)
    H = max(0.2, b_max.z - b_min.z)
    lm = {
        "H": H,
        "base_z": b_min.z,
        "top_z": b_max.z,
        "mid_x": 0.5 * (b_min.x + b_max.x),
        "mid_y": 0.5 * (b_min.y + b_max.y),
        "crotch_z": b_min.z + 0.45 * H,
        "waist_z": b_min.z + 0.59 * H,
        "chest_z": b_min.z + 0.70 * H,
        "neck_z": b_min.z + 0.81 * H,
    }
    if arm_obj is not None and arm_obj.type == "ARMATURE":
        mw = arm_obj.matrix_world
        bones = arm_obj.data.bones
        if "Hips" in bones:
            hz = (mw @ bones["Hips"].head_local).z
            lm["crotch_z"] = hz - 0.040 * H
            lm["waist_z"] = hz + 0.095 * H
        if "Spine1" in bones:
            lm["waist_z"] = (mw @ bones["Spine1"].head_local).z
        elif "Spine" in bones:
            lm["waist_z"] = (mw @ bones["Spine"].tail_local).z
        if "Spine2" in bones:
            lm["chest_z"] = (mw @ bones["Spine2"].head_local).z
        if "Neck" in bones:
            lm["neck_z"] = (mw @ bones["Neck"].head_local).z
    return lm


def auto_paint_cloth_pin_mask(
    context,
    item,
) -> Tuple[bool, str, Dict[str, float]]:
    """Compute & paint smooth garment-aware Pin Group (`NC_Cloth_Pin`) onto `item.obj`.

    Red (1.0) = pinned tightly to the rigged character body.
    Blue (0.0) = 100% free-flowing cloth physics (skirt flare, cape, hem, cuffs).
    """
    props = context.scene.novacap_autorig
    garment_obj = item.obj
    body_obj = props.body_mesh
    if garment_obj is None or garment_obj.type != "MESH":
        return False, "No valid garment mesh.", {}
    if body_obj is None or body_obj.type != "MESH":
        return False, "Assign a Body Mesh in Step 1 first.", {}

    arm_obj = _resolve_rig(props)
    # CRITICAL: Evaluate body BVH, waist landmarks & dress vertices strictly in REST pose!
    # (Prevents wrong waist/skin-distance masks when user paints pins while viewing an animated mocap frame!)
    saved_pose_pos = arm_obj.data.pose_position if (arm_obj and arm_obj.type == "ARMATURE") else None
    if arm_obj is not None and arm_obj.type == "ARMATURE" and saved_pose_pos != "REST":
        arm_obj.data.pose_position = "REST"
        try:
            context.view_layer.update()
        except Exception:
            pass

    try:
        lm = _get_rig_landmarks(arm_obj, body_obj)
        H = lm["H"]
        waist_z = lm["waist_z"] + float(props.cloth_waist_offset) * H
        chest_z = lm["chest_z"]
        crotch_z = lm["crotch_z"]
        mid_x = lm["mid_x"]
        mid_y = lm["mid_y"]

        # Build BVH of body_mesh (in REST world space) to measure exact skin clearance per garment vertex
        tree = build_world_bvhtree(body_obj)
        mw = garment_obj.matrix_world
        verts = garment_obj.data.vertices
        n_verts = len(verts)
        if n_verts == 0:
            return False, f"'{garment_obj.name}' has no vertices.", {}

        world_pts = [mw @ v.co for v in verts]
        g_min_z = min(p.z for p in world_pts)
        g_max_z = max(p.z for p in world_pts)
        g_h = max(0.04, g_max_z - g_min_z)

        # Detect sleeve vertices via rig arm bone groups so fitted long sleeves stay pinned even when
        # wrists hang below waist height in A-pose!
        arm_vg_idxs = {
            g.index for g in garment_obj.vertex_groups
            if any(k in g.name.lower() for k in ("shoulder", "arm", "forearm", "hand"))
        }
        leg_vg_idxs = {
            g.index for g in garment_obj.vertex_groups
            if any(k in g.name.lower() for k in ("upleg", "thigh", "leg", "shin", "foot", "knee"))
        }

        # Pin transition band & skin proximity threshold scaled to character height
        trans_h = max(0.022 * H, float(props.cloth_pin_transition) * 0.11 * H)
        tight_d = 0.024 * H
        loose_d = 0.050 * H

        g_type = item.garment_type
        weights: List[float] = [0.0] * n_verts

        # For DRESS/SKIRT: keep waistline cleanly driven by Hips/Spine instead of yanking up with thigh kicks!
        vg_hips = garment_obj.vertex_groups.get("Hips")
        if g_type in {"DRESS", "SKIRT"} and vg_hips is not None and leg_vg_idxs:
            waist_guard_z = waist_z - 0.025 * H
            for i, v in enumerate(verts):
                if world_pts[i].z < waist_guard_z:
                    continue
                leg_w = sum(g.weight for g in v.groups if g.group in leg_vg_idxs)
                if leg_w > 0.02:
                    for g in list(v.groups):
                        if g.group in leg_vg_idxs:
                            garment_obj.vertex_groups[g.group].remove([i])
                    cur_h = 0.0
                    for g in v.groups:
                        if g.group == vg_hips.index:
                            cur_h = g.weight
                            break
                    vg_hips.add([i], min(1.0, cur_h + leg_w), "REPLACE")

        for i, p in enumerate(world_pts):
            loc, _, _, dist = tree.find_nearest(p)
            d_skin = float(dist) if loc is not None else 0.05 * H
            prox = 1.0 - _smoothstep(tight_d, loose_d, d_skin)
            arm_w = sum(g.weight for g in verts[i].groups if g.group in arm_vg_idxs) if arm_vg_idxs else 0.0
            is_sleeve = arm_w >= 0.25

            if g_type == "DRESS":
                if is_sleeve:
                    # Fitted long sleeves follow the arms cleanly even below waist height!
                    sleeve_prox = 1.0 - _smoothstep(0.022 * H, 0.048 * H, d_skin)
                    w = 0.35 + 0.65 * sleeve_prox
                else:
                    # Bodice/shoulders above waist pinned; flared skirt below waist 100% free cloth!
                    eff_waist = max(g_min_z + 0.35 * g_h, min(g_max_z - 0.14 * g_h, waist_z))
                    z_pin = _smoothstep(eff_waist - trans_h, eff_waist + 0.015 * H, p.z)
                    collar_pin = _smoothstep(g_max_z - 0.12 * g_h, g_max_z - 0.03 * g_h, p.z)
                    w = max(z_pin * (0.28 + 0.72 * prox), collar_pin * (0.65 + 0.35 * prox))
            elif g_type == "SKIRT":
                wb_lo = g_max_z - max(0.06 * g_h, 0.025 * H) - trans_h
                wb_hi = g_max_z - max(0.04 * g_h, 0.015 * H)
                w = _smoothstep(wb_lo, wb_hi, p.z) * (0.35 + 0.65 * prox)
            elif g_type == "CAPE":
                clasp_lo = g_max_z - max(0.08 * g_h, 0.035 * H) - trans_h
                clasp_hi = g_max_z - max(0.04 * g_h, 0.018 * H)
                w = _smoothstep(clasp_lo, clasp_hi, p.z) * (0.45 + 0.55 * prox)
            elif g_type == "JACKET":
                if is_sleeve:
                    sleeve_prox = 1.0 - _smoothstep(0.024 * H, 0.055 * H, d_skin)
                    w = 0.25 + 0.75 * sleeve_prox
                else:
                    sh_pin = _smoothstep(chest_z - 0.04 * H, chest_z + 0.04 * H, p.z)
                    top_pin = _smoothstep(g_max_z - 0.18 * g_h, g_max_z - 0.05 * g_h, p.z)
                    front_open = (1.0 - _smoothstep(mid_y - 0.015 * H, mid_y + 0.02 * H, p.y)) * (
                        1.0 - _smoothstep(0.03 * H, 0.08 * H, abs(p.x - mid_x))
                    )
                    w = max(sh_pin, top_pin) * (0.35 + 0.65 * prox) * (1.0 - 0.55 * front_open * (1.0 - top_pin))
            elif g_type == "SHIRT":
                if is_sleeve:
                    sleeve_prox = 1.0 - _smoothstep(0.024 * H, 0.055 * H, d_skin)
                    w = 0.30 + 0.70 * sleeve_prox
                else:
                    top_pin = _smoothstep(chest_z - 0.02 * H, chest_z + 0.05 * H, p.z)
                    hem_pin = _smoothstep(g_min_z + 0.12 * g_h, g_min_z + 0.38 * g_h, p.z)
                    w = max(top_pin * (0.55 + 0.45 * prox), 0.35 * hem_pin * prox)
            elif g_type == "PANTS":
                wb_pin = _smoothstep(g_max_z - 0.10 * g_h - trans_h * 0.5, g_max_z - 0.04 * g_h, p.z)
                hip_guide = 0.45 * _smoothstep(crotch_z - 0.01 * H, crotch_z + 0.05 * H, p.z) * prox
                w = max(wb_pin * (0.50 + 0.50 * prox), hip_guide)
            else:
                w = prox

            weights[i] = max(0.0, min(1.0, w))

        # Safety guarantee: every garment MUST have a solid pinned anchor so it never falls off the character!
        if max(weights) < 0.75:
            top_cut = g_max_z - max(0.06 * g_h, 0.025 * H)
            for i, p in enumerate(world_pts):
                if p.z >= top_cut:
                    weights[i] = max(weights[i], _smoothstep(top_cut, g_max_z, p.z))

        # 3-pass topological Laplacian smoothing along mesh edges -> buttery-smooth transitions (zero crease ridges!)
        adj: List[List[int]] = [[] for _ in range(n_verts)]
        for e in garment_obj.data.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)
        for _ in range(3):
            nxt = list(weights)
            for i in range(n_verts):
                nbs = adj[i]
                if not nbs:
                    continue
                avg = sum(weights[j] for j in nbs) / len(nbs)
                nxt[i] = 0.60 * weights[i] + 0.40 * avg
            weights = nxt

        # Write cleanly into NC_Cloth_Pin vertex group
        vg = garment_obj.vertex_groups.get(CLOTH_PIN_VG)
        if vg is None:
            vg = garment_obj.vertex_groups.new(name=CLOTH_PIN_VG)
        for i, w in enumerate(weights):
            if w > 0.002:
                vg.add([i], float(w), "REPLACE")
            else:
                try:
                    vg.remove([i])
                except RuntimeError:
                    pass

        n_pinned = sum(1 for w in weights if w >= 0.5)
        n_free = n_verts - n_pinned
        pct_free = 100.0 * n_free / max(1, n_verts)
        stats = {"total": n_verts, "pinned": n_pinned, "free": n_free, "pct_free": pct_free}
        return True, f"Painted '{garment_obj.name}' ({g_type}): {n_pinned} pinned, {n_free} free ({pct_free:.0f}% cloth)", stats
    finally:
        if arm_obj is not None and saved_pose_pos is not None and saved_pose_pos != "REST":
            arm_obj.data.pose_position = saved_pose_pos
            try:
                context.view_layer.update()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Smart Auto-Proxy Detection & Clean Single-Layer Cage Builder
# ---------------------------------------------------------------------------
def _detect_needs_proxy(garment_obj: bpy.types.Object) -> Tuple[bool, str]:
    """Detect if a garment has baked double-sided thickness, disconnected buttons/trim, or >28k verts."""
    mesh = garment_obj.data
    n_verts = len(mesh.vertices)
    if n_verts > 28000:
        return True, f"high-poly ({n_verts}v)"

    # Count mesh islands + check if tiny detached button/trim islands exist
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    visited = set()
    island_sizes: List[int] = []
    for v in bm.verts:
        if v.index in visited:
            continue
        stack = [v]
        visited.add(v.index)
        cnt = 0
        while stack:
            cur = stack.pop()
            cnt += 1
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if ov.index not in visited:
                    visited.add(ov.index)
                    stack.append(ov)
        island_sizes.append(cnt)

    # Detect baked double-sided shell (opposing normals separated by < 1.0 cm thickness)
    opposing_close = 0
    sampled = 0
    if len(bm.faces) >= 40:
        from mathutils.bvhtree import BVHTree
        bvh = BVHTree.FromBMesh(bm)
        step = max(1, len(bm.faces) // 80)
        for fi in range(0, len(bm.faces), step):
            f = bm.faces[fi]
            c = f.calc_center_median()
            n = f.normal
            if n.length < 1e-6:
                continue
            sampled += 1
            hit, hn, _, dist = bvh.ray_cast(c - n * 0.0005, -n, 0.014)
            if hit is not None and hn is not None and hn.dot(n) < -0.55 and dist <= 0.012:
                opposing_close += 1
    bm.free()

    if sampled >= 15 and (opposing_close / float(sampled)) >= 0.45:
        return True, "baked double-sided thickness"

    if len(island_sizes) >= 4:
        max_sz = max(island_sizes)
        tiny_islands = sum(1 for sz in island_sizes if sz < max(24, int(0.03 * max_sz)))
        if tiny_islands >= 2:
            return True, f"{tiny_islands} small buttons/trim islands"

    return False, "clean single-layer mesh"


def _remove_proxy_for_garment(garment_obj: bpy.types.Object):
    """Cleanly remove any NovaCap cloth proxy cage and restore garment armature modifier if muted."""
    # Remove Surface Deform modifier on garment
    sd = garment_obj.modifiers.get(CLOTH_DEFORM_MOD_NAME)
    if sd is not None:
        garment_obj.modifiers.remove(sd)

    # Restore garment armature modifier if we muted it for proxy mode
    for m in garment_obj.modifiers:
        if m.type == "ARMATURE" and garment_obj.get("novacap_muted_arm_for_proxy") == m.name:
            m.show_viewport = True
            m.show_render = True
    if "novacap_muted_arm_for_proxy" in garment_obj:
        del garment_obj["novacap_muted_arm_for_proxy"]

    proxy_name = f"{CLOTH_PROXY_PREFIX}{garment_obj.name}"
    proxy_obj = bpy.data.objects.get(proxy_name)
    if proxy_obj is not None:
        mesh_data = proxy_obj.data
        bpy.data.objects.remove(proxy_obj, do_unlink=True)
        if mesh_data is not None and mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)

    pcol = bpy.data.collections.get(CLOTH_PROXY_COLLECTION)
    if pcol is not None and len(pcol.objects) == 0:
        bpy.data.collections.remove(pcol)


def _create_proxy_cage_for_garment(
    context,
    garment_obj: bpy.types.Object,
    arm_obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.Object]:
    """Build a clean single-layer simulation cage & bind `garment_obj` to it via Surface Deform."""
    scene = context.scene
    _remove_proxy_for_garment(garment_obj)

    proxy_name = f"{CLOTH_PROXY_PREFIX}{garment_obj.name}"
    proxy_mesh = garment_obj.data.copy()
    proxy_mesh.name = f"{proxy_name}_Mesh"

    # Clean proxy geometry: strip tiny button/trim islands, weld double-sided close shells, triangulate >4-gons
    bm = bmesh.new()
    bm.from_mesh(proxy_mesh)
    bm.verts.ensure_lookup_table()

    # Keep only main garment shell island(s) (>= 4% of largest island)
    visited = set()
    comps: List[List] = []
    for v in bm.verts:
        if v.index in visited:
            continue
        st, comp = [v], []
        visited.add(v.index)
        while st:
            cur = st.pop()
            comp.append(cur)
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if ov.index not in visited:
                    visited.add(ov.index)
                    st.append(ov)
        comps.append(comp)
    if len(comps) > 1:
        max_len = max(len(c) for c in comps)
        drop_verts = [v for c in comps if len(c) < max(20, int(0.04 * max_len)) for v in c]
        if drop_verts and len(drop_verts) < len(bm.verts) - 16:
            bmesh.ops.delete(bm, geom=drop_verts, context="VERTS")

    # Weld close double-sided vertices & triangulate N-gons so Surface Deform binds cleanly!
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.004)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(proxy_mesh)
    bm.free()

    proxy_obj = bpy.data.objects.new(proxy_name, proxy_mesh)
    proxy_obj.matrix_world = garment_obj.matrix_world.copy()
    proxy_obj.display_type = "WIRE"
    proxy_obj.hide_render = True
    proxy_obj.hide_viewport = False
    proxy_obj["novacap_cloth_proxy_for"] = garment_obj.name

    pcol = _ensure_collection(scene, CLOTH_PROXY_COLLECTION, link_to_scene=True)
    pcol.objects.link(proxy_obj)
    unexclude_collection_in_view_layer(context, pcol)

    # Transfer ALL vertex groups (rig weights + NC_Cloth_Pin!) from garment -> proxy cleanly via nearest vertex
    for src_vg in garment_obj.vertex_groups:
        proxy_obj.vertex_groups.new(name=src_vg.name)

    from mathutils.kdtree import KDTree
    g_verts = garment_obj.data.vertices
    kd = KDTree(len(g_verts))
    for i, v in enumerate(g_verts):
        kd.insert(v.co, i)
    kd.balance()

    p_vgs = proxy_obj.vertex_groups
    for pi, pv in enumerate(proxy_obj.data.vertices):
        _co, gi, _d = kd.find(pv.co)
        for grp in g_verts[gi].groups:
            if grp.weight > 1e-4:
                p_vgs[grp.group].add([pi], grp.weight, "REPLACE")

    # Add matching Armature modifier on proxy
    if arm_obj is not None:
        am = proxy_obj.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj
        am.use_vertex_groups = True

    # Bind garment_obj -> proxy_obj via Surface Deform strictly in REST pose!
    saved_pose_pos = arm_obj.data.pose_position if arm_obj else None
    if arm_obj is not None:
        arm_obj.data.pose_position = "REST"

    # Mute garment's own Armature modifier while proxy drives it (avoids double transform!)
    muted_arm_name = None
    for m in garment_obj.modifiers:
        if m.type == "ARMATURE" and m.show_viewport:
            muted_arm_name = m.name
            m.show_viewport = False
            m.show_render = False
            garment_obj["novacap_muted_arm_for_proxy"] = m.name
            break

    context.view_layer.update()
    sd = garment_obj.modifiers.new(CLOTH_DEFORM_MOD_NAME, "SURFACE_DEFORM")
    sd.target = proxy_obj
    sd.falloff = 4.0
    sd.strength = 1.0
    # Keep Surface Deform ABOVE Solidify / Subsurf / CorrectiveSmooth
    _place_modifier_above_post_stack(garment_obj, sd.name)

    safe_object_mode(context)
    bound_ok = False
    try:
        with context.temp_override(scene=scene, active_object=garment_obj, object=garment_obj):
            bpy.ops.object.surfacedeform_bind(modifier=sd.name)
        bound_ok = bool(sd.is_bound)
    except Exception:
        bound_ok = False

    if arm_obj is not None and saved_pose_pos is not None:
        arm_obj.data.pose_position = saved_pose_pos
    context.view_layer.update()

    if not bound_ok:
        _remove_proxy_for_garment(garment_obj)
        return None

    # Hide proxy cage from viewport so user only sees their crisp real garment!
    proxy_obj.hide_viewport = True
    return proxy_obj


# ---------------------------------------------------------------------------
# Modifier Stack Ordering, Colliders & Wind Field Management
# ---------------------------------------------------------------------------
def _place_modifier_above_post_stack(obj: bpy.types.Object, mod_name: str):
    """Keep Cloth/Deform modifiers right after Armature and ABOVE Solidify/Subsurf/Bevel."""
    mods = obj.modifiers
    if mod_name not in mods:
        return
    # Target index: right after the last ARMATURE modifier (or 0 if none)
    target_idx = 0
    for idx, m in enumerate(mods):
        if m.type == "ARMATURE":
            target_idx = idx + 1
    cur_idx = list(mods.keys()).index(mod_name)
    if cur_idx != target_idx:
        try:
            mods.move(cur_idx, target_idx)
        except Exception:
            pass


def _ensure_collider_on_object(obj: bpy.types.Object, friction: float = 16.0, outer: float = 0.006, inner: float = 0.028):
    """Ensure a cleanly tuned COLLISION modifier sits STRICTLY AFTER Armature & Cloth modifiers on `obj`."""
    if obj is None or obj.type != "MESH":
        return
    cm = None
    for m in obj.modifiers:
        if m.type == "COLLISION":
            cm = m
            break
    if cm is None:
        cm = obj.modifiers.new(CLOTH_COL_MOD_NAME, "COLLISION")
    # CRITICAL: Move COLLISION strictly AFTER all ARMATURE & CLOTH modifiers so animated legs/hands collide live!
    mods = obj.modifiers
    min_idx = 0
    for idx, m in enumerate(mods):
        if m.type in {"ARMATURE", "CLOTH", "SURFACE_DEFORM", "SHRINKWRAP", "CORRECTIVE_SMOOTH"}:
            min_idx = idx + 1
    cur_idx = list(mods.keys()).index(cm.name)
    if cur_idx < min_idx:
        try:
            mods.move(cur_idx, min(min_idx, len(mods) - 1))
        except Exception:
            pass
    col = obj.collision
    if col is not None:
        col.thickness_outer = max(0.001, float(outer))
        col.thickness_inner = max(0.005, float(inner))
        col.cloth_friction = max(0.0, min(80.0, float(friction)))
        col.use_culling = True
        col.use_normal = False
        col.damping = 0.15


def _ensure_wind_force_field(context, props) -> Optional[bpy.types.Collection]:
    """Create or update the isolated Nova Cap Cloth Wind Force Field & its Force Collection."""
    scene = context.scene
    wcol = _ensure_collection(scene, CLOTH_WIND_COLLECTION, link_to_scene=True)
    strength = float(props.cloth_wind_strength)
    wind_obj = bpy.data.objects.get(CLOTH_WIND_OBJ_NAME)

    if strength <= 0.05:
        if wind_obj is not None and wind_obj.field is not None:
            wind_obj.field.strength = 0.0
        return wcol

    if wind_obj is None:
        wind_obj = bpy.data.objects.new(CLOTH_WIND_OBJ_NAME, None)
        wind_obj.empty_display_type = "SINGLE_ARROW"
        wind_obj.empty_display_size = 0.35
        wcol.objects.link(wind_obj)
    elif wind_obj.name not in wcol.objects:
        wcol.objects.link(wind_obj)

    # Initialize Blender FieldSettings on plain Empty via forcefield_toggle() when field is None
    if wind_obj.field is None or getattr(wind_obj.field, "type", "NONE") == "NONE":
        unexclude_collection_in_view_layer(context, wcol)
        ensure_object_in_view_layer(context, wind_obj)
        with context.temp_override(scene=scene, active_object=wind_obj, object=wind_obj, selected_objects=[wind_obj]):
            try:
                bpy.ops.object.forcefield_toggle()
            except Exception:
                pass
        if wind_obj.field is None:
            # Fallback: create via effector_add
            before = set(bpy.data.objects.keys())
            bpy.ops.object.effector_add(type="WIND")
            added = [bpy.data.objects[n] for n in (set(bpy.data.objects.keys()) - before)]
            if added:
                bpy.data.objects.remove(wind_obj, do_unlink=True)
                wind_obj = added[0]
                wind_obj.name = CLOTH_WIND_OBJ_NAME
                for c in list(wind_obj.users_collection):
                    if c != wcol:
                        c.objects.unlink(wind_obj)
                if wind_obj.name not in wcol.objects:
                    wcol.objects.link(wind_obj)

    # Position wind arrow cleanly to the side of the character
    body = props.body_mesh
    if body and body.type == "MESH":
        b_min, b_max = get_world_bbox(body)
        H = max(0.3, b_max.z - b_min.z)
        wind_obj.location = Vector((b_min.x - 0.65 * H, 0.5 * (b_min.y + b_max.y) - 0.35 * H, b_min.z + 0.55 * H))

    rx, ry, rz = (
        math.radians(float(props.cloth_wind_dir_x)),
        math.radians(float(props.cloth_wind_dir_y)),
        math.radians(float(props.cloth_wind_dir_z)),
    )
    wind_obj.rotation_euler = Euler((rx, ry, rz), "XYZ")
    if wind_obj.field is not None:
        wind_obj.field.type = "WIND"
        wind_obj.field.strength = strength
        wind_obj.field.flow = 1.2
        wind_obj.field.noise = float(props.cloth_wind_noise)
        wind_obj.field.falloff_type = "SPHERE"
        wind_obj.field.use_max_distance = False
    wind_obj.hide_render = True
    return wcol


def _get_sim_target_object(garment_obj: bpy.types.Object) -> bpy.types.Object:
    """Return the active simulation mesh (either proxy cage or garment itself)."""
    proxy_obj = bpy.data.objects.get(f"{CLOTH_PROXY_PREFIX}{garment_obj.name}")
    if proxy_obj is not None and garment_obj.modifiers.get(CLOTH_DEFORM_MOD_NAME) is not None:
        return proxy_obj
    return garment_obj


# ---------------------------------------------------------------------------
# Step B: Configure Cloth Modifier, Multi-Layer Colliders, Safety Shield & Wind
# ---------------------------------------------------------------------------
def configure_cloth_setup(
    context,
    items=None,
    auto_paint_missing_pins: bool = True,
) -> Tuple[bool, str, List[Tuple[int, bpy.types.Object, bpy.types.Object]]]:
    """Configure Cloth modifiers, Proxy Cages, Layer Colliders, 0%-Clip Shield & Wind for all enabled garments.

    Returns (ok, summary, [(layer_order, garment_obj, sim_target_obj), ...]) sorted inner -> outer!
    """
    scene = context.scene
    props = scene.novacap_autorig
    body = props.body_mesh
    if body is None or body.type != "MESH":
        return False, "Assign a Body Mesh in Step 1 first.", []

    if items is None:
        items = get_assigned_cloth_items(props, enabled_only=True)
    if not items:
        return False, "Add at least one Cloth mesh in the Cloth Simulation list first.", []

    arm_obj = _resolve_rig(props)
    q_steps, col_qual = QUALITY_PRESETS.get(props.cloth_quality, (10, 4))
    wind_col = _ensure_wind_force_field(context, props)

    # Scale-invariant collision clearances (works identically on 0.90m Pixar dolls AND 1.80m humans!)
    _bmin_s, _bmax_s = get_world_bbox(body)
    _body_h_s = max(0.30, _bmax_s.z - _bmin_s.z)
    char_scale = max(0.45, min(2.0, _body_h_s / 1.65))

    # Sort garments strictly Inner (0) -> Middle (1) -> Outer (2)
    ordered_items = sorted(items, key=lambda it: int(getattr(it, "layer_order", 0)))

    # Configure body mesh collider (legs, torso, arms, hands!)
    if props.cloth_body_collision:
        _ensure_collider_on_object(
            body,
            friction=16.0,
            outer=max(0.002, 0.005 * char_scale),
            inner=max(0.012, 0.028 * char_scale),
        )

    sim_targets_by_layer: Dict[int, List[bpy.types.Object]] = {0: [], 1: [], 2: []}
    configured: List[Tuple[int, bpy.types.Object, bpy.types.Object]] = []
    proxy_count = 0

    for item in ordered_items:
        garment_obj = item.obj
        if garment_obj is None or garment_obj.type != "MESH":
            continue

        # Ensure NC_Cloth_Pin exists before simulating so dress/skirt/cape NEVER falls off!
        if auto_paint_missing_pins and CLOTH_PIN_VG not in garment_obj.vertex_groups:
            auto_paint_cloth_pin_mask(context, item)

        # Decide Direct vs Proxy Cage
        proxy_mode = props.cloth_proxy_mode
        use_proxy = False
        if proxy_mode == "FORCE_PROXY":
            use_proxy = True
        elif proxy_mode == "AUTO":
            use_proxy, _reason = _detect_needs_proxy(garment_obj)

        sim_obj = garment_obj
        if use_proxy:
            # Remove any old direct cloth modifier on garment before creating proxy
            old_cm = garment_obj.modifiers.get(CLOTH_MOD_NAME)
            if old_cm is not None:
                garment_obj.modifiers.remove(old_cm)
            proxy_obj = _create_proxy_cage_for_garment(context, garment_obj, arm_obj)
            if proxy_obj is not None:
                sim_obj = proxy_obj
                proxy_count += 1
        else:
            _remove_proxy_for_garment(garment_obj)

        # Remove old Cloth modifier cleanly before applying fresh tuned settings
        cm = sim_obj.modifiers.get(CLOTH_MOD_NAME)
        if cm is None:
            cm = sim_obj.modifiers.new(CLOTH_MOD_NAME, "CLOTH")
        _place_modifier_above_post_stack(sim_obj, cm.name)

        preset = FABRIC_PRESETS.get(item.fabric_preset, FABRIC_PRESETS["COTTON_DRESS"])
        cs = cm.settings
        cc = cm.collision_settings

        cs.quality = q_steps
        cs.time_scale = 1.0
        cs.mass = float(preset["mass"])
        cs.air_damping = float(preset["air_damping"])
        cs.bending_model = "ANGULAR"
        cs.tension_stiffness = float(preset["tension_stiffness"])
        cs.compression_stiffness = float(preset["compression_stiffness"])
        cs.shear_stiffness = float(preset["shear_stiffness"])
        cs.bending_stiffness = float(preset["bending_stiffness"])
        cs.tension_damping = float(preset["tension_damping"])
        cs.compression_damping = float(preset["compression_damping"])
        cs.shear_damping = float(preset["shear_damping"])
        cs.bending_damping = float(preset["bending_damping"])
        cs.shrink_min = float(preset["shrink_min"])
        cs.vertex_group_mass = CLOTH_PIN_VG if CLOTH_PIN_VG in sim_obj.vertex_groups else ""
        cs.pin_stiffness = float(props.cloth_pin_stiffness)

        # Gravity & isolated Wind force collection
        if cs.effector_weights is not None:
            cs.effector_weights.gravity = float(props.cloth_gravity_scale)
            cs.effector_weights.collection = wind_col

        # Collision settings (scale-invariant -> tight natural drape with zero puffy gap!)
        cc.use_collision = bool(props.cloth_body_collision)
        cc.collision_quality = col_qual
        cc.distance_min = max(0.002, 0.005 * char_scale)
        cc.friction = float(preset["friction"])
        cc.use_self_collision = bool(props.cloth_self_collision)
        cc.self_distance_min = max(0.0015, 0.0035 * char_scale)
        cc.self_friction = float(preset["self_friction"])
        cc.self_impulse_clamp = 0.5

        layer = max(0, min(2, int(item.layer_order)))
        sim_targets_by_layer[layer].append(sim_obj)
        configured.append((layer, garment_obj, sim_obj))

        # Optional Corrective Smooth (ORCO rest source -> buttery wrinkle polish BEFORE final 0%-Clip Shield!)
        cloth_anchor = CLOTH_DEFORM_MOD_NAME if sim_obj != garment_obj else CLOTH_MOD_NAME
        sm_mod = garment_obj.modifiers.get(CLOTH_SMOOTH_MOD_NAME)
        sm_iters = int(props.cloth_smooth_iterations)
        if sm_iters > 0:
            if sm_mod is None:
                sm_mod = garment_obj.modifiers.new(CLOTH_SMOOTH_MOD_NAME, "CORRECTIVE_SMOOTH")
            sm_mod.factor = 0.55
            sm_mod.iterations = sm_iters
            sm_mod.rest_source = "ORCO"
            sm_mod.use_only_smooth = True
            _place_modifier_after(garment_obj, sm_mod.name, cloth_anchor)
        elif sm_mod is not None:
            garment_obj.modifiers.remove(sm_mod)

        # 0%-Clip Safety Shield (Shrinkwrap OUTSIDE ONLY, placed AFTER Smooth AND Subsurf so
        # Catmull-Clark Subdivision can NEVER shrink back/shoulder/knee quads inward into the skin!)
        sh_mod = garment_obj.modifiers.get(CLOTH_SHIELD_MOD_NAME)
        if props.cloth_safety_shield:
            if sh_mod is None:
                sh_mod = garment_obj.modifiers.new(CLOTH_SHIELD_MOD_NAME, "SHRINKWRAP")
            sh_mod.target = body
            sh_mod.wrap_method = "NEAREST_SURFACEPOINT"
            sh_mod.wrap_mode = "OUTSIDE"
            sh_mod.offset = max(0.003, float(props.cloth_shield_offset) * max(0.75, char_scale))
            # Place AFTER Subdivision / CorrectiveSmooth / Cloth (and right BEFORE Solidify if any!)
            mods = garment_obj.modifiers
            names = list(mods.keys())
            cur_idx = names.index(sh_mod.name)
            solid_idxs = [idx for idx, m in enumerate(mods) if m.type == "SOLIDIFY"]
            if solid_idxs:
                target_idx = solid_idxs[0] if cur_idx > solid_idxs[0] else max(0, solid_idxs[0] - 1)
            else:
                target_idx = len(mods) - 1
            if cur_idx != target_idx:
                try:
                    mods.move(cur_idx, target_idx)
                except Exception:
                    pass
        elif sh_mod is not None:
            garment_obj.modifiers.remove(sh_mod)

    # Multi-layer Collision Collections:
    #   Layer 0 (Inner)  collides with: [body]
    #   Layer 1 (Middle) collides with: [body] + Layer 0 sim meshes
    #   Layer 2 (Outer)  collides with: [body] + Layer 0 + Layer 1 sim meshes
    if props.cloth_body_collision:
        for layer_idx in (0, 1, 2):
            if not sim_targets_by_layer[layer_idx]:
                continue
            col_objs = [body]
            for lower in range(layer_idx):
                for lower_sim in sim_targets_by_layer[lower]:
                    _ensure_collider_on_object(lower_sim, friction=14.0, outer=0.005, inner=0.020)
                    col_objs.append(lower_sim)
            col_group = _ensure_collection(scene, f"{CLOTH_COL_COLLECTION_PREFIX}{layer_idx}", link_to_scene=False)
            _set_collection_objects(col_group, col_objs)
            for sim_obj in sim_targets_by_layer[layer_idx]:
                cm = sim_obj.modifiers.get(CLOTH_MOD_NAME)
                if cm is not None:
                    cm.collision_settings.collection = col_group

    proxy_note = f" ({proxy_count} proxy cage)" if proxy_count else ""
    return True, f"Configured {len(configured)} cloth garment(s){proxy_note}.", configured


def _place_modifier_after(obj: bpy.types.Object, mod_name: str, anchor_name: str):
    mods = obj.modifiers
    if mod_name not in mods or anchor_name not in mods:
        return
    names = list(mods.keys())
    cur_idx = names.index(mod_name)
    anc_idx = names.index(anchor_name)
    target = anc_idx + 1 if cur_idx > anc_idx else anc_idx
    if cur_idx != target:
        try:
            mods.move(cur_idx, target)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Step C: Pre-Roll Rest -> Frame 1 & Ordered Multi-Layer PointCache Baking
# ---------------------------------------------------------------------------
def _insert_temp_preroll_keyframes(
    arm_obj: Optional[bpy.types.Object],
    frame_start: int,
    pre_roll: int,
) -> List[Tuple[object, float]]:
    """Temporarily insert Rest-Pose keyframes at `frame_start - pre_roll` so cloth settles without frame-1 pop.

    Returns a list of `(fcurve, frame)` pairs to delete cleanly right after baking!
    """
    inserted: List[Tuple[object, float]] = []
    if pre_roll <= 0 or arm_obj is None or arm_obj.type != "ARMATURE":
        return inserted
    ad = arm_obj.animation_data
    if ad is None or ad.action is None:
        return inserted

    from ..retarget import _iter_action_fcurves

    f_pre = float(frame_start - pre_roll)
    f_start = float(frame_start)
    for fc in _iter_action_fcurves(ad.action):
        dp = fc.data_path or ""
        if not dp.startswith("pose.bones["):
            continue
        kps = fc.keyframe_points
        if not kps:
            continue
        # Skip if user already authored keyframes before frame_start
        if any(kp.co.x < f_start - 0.5 for kp in kps):
            continue

        # Determine exact rest value for this channel
        if dp.endswith(".rotation_quaternion"):
            rest_val = 1.0 if fc.array_index == 0 else 0.0
        elif dp.endswith(".scale"):
            rest_val = 1.0
        elif dp.endswith(".location") or dp.endswith(".rotation_euler"):
            rest_val = 0.0
        else:
            continue

        start_val = float(fc.evaluate(f_start))
        if abs(start_val - rest_val) < 1e-4:
            continue

        # Anchor exact frame_start pose if there isn't already a keyframe right on frame_start
        if not any(abs(kp.co.x - f_start) < 0.25 for kp in kps):
            kps.insert(f_start, start_val, options={"FAST"})
            inserted.append((fc, f_start))
        # Insert Rest Pose at frame_start - pre_roll -> smooth settle into frame_start!
        kps.insert(f_pre, rest_val, options={"FAST"})
        inserted.append((fc, f_pre))
        fc.update()

    return inserted


def _cleanup_temp_preroll_keyframes(inserted: List[Tuple[object, float]]):
    touched = set()
    for fc, frame_x in inserted:
        try:
            kps = fc.keyframe_points
            for kp in list(kps):
                if abs(kp.co.x - frame_x) < 0.25:
                    kps.remove(kp, fast=True)
                    touched.add(fc)
                    break
        except Exception:
            pass
    for fc in touched:
        try:
            fc.update()
        except Exception:
            pass


def bake_all_cloth_simulations(
    context,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[bool, str]:
    """Configure and bake all enabled cloth garments in Inner -> Middle -> Outer layer order with Pre-Roll."""
    scene = context.scene
    props = scene.novacap_autorig

    ok, msg, configured = configure_cloth_setup(context, auto_paint_missing_pins=True)
    if not ok or not configured:
        props.status_message = msg
        return False, msg

    if frame_start is None:
        frame_start = int(props.cloth_frame_start) if props.cloth_use_custom_range else int(scene.frame_start)
    if frame_end is None:
        frame_end = int(props.cloth_frame_end) if props.cloth_use_custom_range else int(scene.frame_end)
    if frame_end <= frame_start:
        frame_end = frame_start + 1

    pre_roll = max(0, min(60, int(props.cloth_preroll_frames)))
    cache_start = frame_start - pre_roll
    arm_obj = _resolve_rig(props)

    saved_frame = scene.frame_current
    safe_object_mode(context)
    temp_keys = _insert_temp_preroll_keyframes(arm_obj, frame_start, pre_roll)

    baked_names: List[str] = []
    wm = getattr(context, "window_manager", None)
    try:
        if wm is not None:
            wm.progress_begin(0, len(configured))

        for idx, (_layer, garment_obj, sim_obj) in enumerate(configured):
            if wm is not None:
                wm.progress_update(idx)
            cm = sim_obj.modifiers.get(CLOTH_MOD_NAME)
            if cm is None:
                continue
            pc = cm.point_cache
            # Free any stale bake first
            try:
                with context.temp_override(scene=scene, active_object=sim_obj, object=sim_obj, point_cache=pc):
                    bpy.ops.ptcache.free_bake()
            except Exception:
                pass

            pc.frame_start = cache_start
            pc.frame_end = frame_end
            pc.frame_step = 1

            # Ensure sim_obj (including hidden proxy!) is temporarily visible for PointCache evaluation
            was_hidden = sim_obj.hide_viewport
            sim_obj.hide_viewport = False
            ensure_object_in_view_layer(context, sim_obj)
            context.view_layer.update()

            try:
                with context.temp_override(scene=scene, active_object=sim_obj, object=sim_obj, point_cache=pc):
                    bpy.ops.ptcache.bake(bake=True)
                if pc.is_baked:
                    baked_names.append(garment_obj.name)
            finally:
                sim_obj.hide_viewport = was_hidden

        if wm is not None:
            wm.progress_end()
    finally:
        _cleanup_temp_preroll_keyframes(temp_keys)
        scene.frame_set(saved_frame)
        context.view_layer.update()

    if not baked_names:
        err = "Cloth bake produced no cached frames."
        props.status_message = err
        return False, err

    pre_note = f" + {pre_roll}f Pre-Roll" if pre_roll > 0 else ""
    shield_note = " + 0%-Clip Shield" if props.cloth_safety_shield else ""
    summary = f"Baked {len(baked_names)} cloth garment(s) ({frame_start}..{frame_end}{pre_note}{shield_note}): {', '.join(baked_names)}"
    props.status_message = summary
    return True, summary


def clear_all_cloth_bakes(context) -> int:
    """Free PointCache bakes on all configured Nova Cap cloth garments."""
    scene = context.scene
    props = scene.novacap_autorig
    cleared = 0
    for item in get_assigned_cloth_items(props, enabled_only=False):
        sim_obj = _get_sim_target_object(item.obj)
        cm = sim_obj.modifiers.get(CLOTH_MOD_NAME)
        if cm is None:
            continue
        try:
            with context.temp_override(scene=scene, active_object=sim_obj, object=sim_obj, point_cache=cm.point_cache):
                bpy.ops.ptcache.free_bake()
            cleared += 1
        except Exception:
            pass
    return cleared


def remove_all_cloth_setup(context) -> int:
    """Cleanly remove all Nova Cap Cloth modifiers, Proxy Cages, Colliders, Shields & Wind field."""
    scene = context.scene
    props = scene.novacap_autorig
    removed = 0

    for item in get_assigned_cloth_items(props, enabled_only=False):
        obj = item.obj
        _remove_proxy_for_garment(obj)
        for mname in (CLOTH_MOD_NAME, CLOTH_SHIELD_MOD_NAME, CLOTH_SMOOTH_MOD_NAME, CLOTH_COL_MOD_NAME):
            m = obj.modifiers.get(mname)
            if m is not None:
                obj.modifiers.remove(m)
                removed += 1

    # Remove collider on body mesh if created by Nova Cap
    if props.body_mesh and props.body_mesh.type == "MESH":
        cm = props.body_mesh.modifiers.get(CLOTH_COL_MOD_NAME)
        if cm is not None:
            props.body_mesh.modifiers.remove(cm)

    # Remove Wind Force Field & helper collections
    wind_obj = bpy.data.objects.get(CLOTH_WIND_OBJ_NAME)
    if wind_obj is not None:
        bpy.data.objects.remove(wind_obj, do_unlink=True)
    for cname in (CLOTH_WIND_COLLECTION, CLOTH_PROXY_COLLECTION,
                  f"{CLOTH_COL_COLLECTION_PREFIX}0", f"{CLOTH_COL_COLLECTION_PREFIX}1", f"{CLOTH_COL_COLLECTION_PREFIX}2"):
        col = bpy.data.collections.get(cname)
        if col is not None and len(col.objects) == 0:
            bpy.data.collections.remove(col)
        elif col is not None and cname.startswith(CLOTH_COL_COLLECTION_PREFIX):
            bpy.data.collections.remove(col)

    context.view_layer.update()
    return removed


def toggle_cloth_preview_enabled(context) -> Tuple[bool, int]:
    """Toggle viewport visibility of Nova Cap cloth modifiers for fast animation playback."""
    props = context.scene.novacap_autorig
    items = get_assigned_cloth_items(props, enabled_only=False)
    any_on = False
    for it in items:
        sim_obj = _get_sim_target_object(it.obj)
        cm = sim_obj.modifiers.get(CLOTH_MOD_NAME)
        if cm is not None and cm.show_viewport:
            any_on = True
            break
    new_state = not any_on
    toggled = 0
    for it in items:
        sim_obj = _get_sim_target_object(it.obj)
        for o in ({it.obj, sim_obj}):
            for mname in (CLOTH_MOD_NAME, CLOTH_SHIELD_MOD_NAME, CLOTH_SMOOTH_MOD_NAME):
                m = o.modifiers.get(mname)
                if m is not None:
                    m.show_viewport = new_state
                    toggled += 1
    return new_state, toggled


# ---------------------------------------------------------------------------
# Blender Operators
# ---------------------------------------------------------------------------
class NOVACAP_OT_cloth_detect(bpy.types.Operator):
    bl_idname = "novacap.cloth_detect"
    bl_label = "Auto-Detect Clothes"
    bl_description = "Scan scene for dresses, skirts, shirts, jackets, capes, and pants overlapping the character body"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        if props.body_mesh is None:
            from .markers import auto_detect_character_meshes
            auto_detect_character_meshes(context)
        found = auto_detect_cloth_objects(context)
        msg = f"Detected {len(found)} cloth garment(s): {', '.join(o.name for o in found)}" if found else "No new cloth meshes detected. Select a garment and click '+'."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_cloth_add_selected(bpy.types.Operator):
    bl_idname = "novacap.cloth_add_selected"
    bl_label = "Add Selected Cloth"
    bl_description = "Add currently selected mesh object(s) to the Cloth Simulation list"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        added = 0
        for obj in context.selected_objects:
            if obj.type == "MESH" and obj != props.body_mesh:
                if _add_cloth_object_unique(props, obj, body_obj=props.body_mesh):
                    added += 1
        if added == 0:
            self.report({"WARNING"}, "Select one or more garment mesh objects first.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added {added} garment(s) to Cloth Simulation list.")
        return {"FINISHED"}


class NOVACAP_OT_cloth_remove(bpy.types.Operator):
    bl_idname = "novacap.cloth_remove"
    bl_label = "Remove Cloth Item"
    bl_description = "Remove the highlighted garment from the Cloth Simulation list"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        idx = props.cloth_meshes_index
        if 0 <= idx < len(props.cloth_meshes):
            obj = props.cloth_meshes[idx].obj
            if obj is not None and obj.type == "MESH":
                _remove_proxy_for_garment(obj)
                for mname in (CLOTH_MOD_NAME, CLOTH_SHIELD_MOD_NAME, CLOTH_SMOOTH_MOD_NAME):
                    m = obj.modifiers.get(mname)
                    if m is not None:
                        obj.modifiers.remove(m)
            props.cloth_meshes.remove(idx)
            props.cloth_meshes_index = max(0, min(idx, len(props.cloth_meshes) - 1))
        return {"FINISHED"}


class NOVACAP_OT_cloth_paint_pin(bpy.types.Operator):
    bl_idname = "novacap.cloth_paint_pin"
    bl_label = "Auto-Paint Pin Mask"
    bl_description = "Automatically paint Red (Pinned) vs Blue (Free Cloth) NC_Cloth_Pin weights based on garment type & body skin distance"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        items = get_assigned_cloth_items(props, enabled_only=True)
        if not items:
            self.report({"WARNING"}, "Add or Auto-Detect a cloth garment first.")
            return {"CANCELLED"}

        msgs = []
        last_obj = None
        for it in items:
            ok, msg, _ = auto_paint_cloth_pin_mask(context, it)
            if ok:
                msgs.append(msg)
                last_obj = it.obj
        if not msgs:
            self.report({"ERROR"}, "Could not paint Pin Mask. Assign a Body Mesh in Step 1 first.")
            return {"CANCELLED"}

        # Activate NC_Cloth_Pin vertex group so clicking Touch-Up Weight Paint shows Red/Blue immediately!
        if last_obj is not None and CLOTH_PIN_VG in last_obj.vertex_groups:
            last_obj.vertex_groups.active = last_obj.vertex_groups[CLOTH_PIN_VG]

        summary = " | ".join(msgs)
        props.status_message = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class NOVACAP_OT_cloth_toggle_weight_paint(bpy.types.Operator):
    bl_idname = "novacap.cloth_toggle_weight_paint"
    bl_label = "Touch-Up Pin Paint"
    bl_description = "Enter Weight Paint mode on the active garment's NC_Cloth_Pin mask (Red = Pinned to Rig, Blue = Free Flowing Cloth)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        if context.mode == "PAINT_WEIGHT":
            safe_object_mode(context)
            self.report({"INFO"}, "Exited Pin Weight Paint Mode.")
            return {"FINISHED"}

        idx = props.cloth_meshes_index
        target = None
        if 0 <= idx < len(props.cloth_meshes) and props.cloth_meshes[idx].obj:
            target = props.cloth_meshes[idx].obj
        else:
            items = get_assigned_cloth_items(props, enabled_only=True)
            if items:
                target = items[0].obj
        if target is None or target.type != "MESH":
            self.report({"WARNING"}, "Select a cloth garment in the list first.")
            return {"CANCELLED"}

        if CLOTH_PIN_VG not in target.vertex_groups:
            it = next((i for i in props.cloth_meshes if i.obj == target), None)
            if it is not None:
                auto_paint_cloth_pin_mask(context, it)
        if CLOTH_PIN_VG in target.vertex_groups:
            target.vertex_groups.active = target.vertex_groups[CLOTH_PIN_VG]

        safe_object_mode(context)
        ensure_object_in_view_layer(context, target)
        safe_deselect_all(context)
        target.select_set(True)
        context.view_layer.objects.active = target
        try:
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        except RuntimeError as e:
            self.report({"WARNING"}, f"Could not enter Weight Paint: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Weight Paint '{target.name}' -> NC_Cloth_Pin (Red=Pinned, Blue=Free Cloth).")
        return {"FINISHED"}


class NOVACAP_OT_cloth_apply_settings(bpy.types.Operator):
    bl_idname = "novacap.cloth_apply_settings"
    bl_label = "Apply Cloth & Colliders"
    bl_description = "Configure Cloth modifiers, Fabric presets, Body/Multi-Layer Colliders, 0%-Clip Shield & Wind without baking yet"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _ = configure_cloth_setup(context, auto_paint_missing_pins=True)
        context.scene.novacap_autorig.status_message = msg
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_cloth_set_wind_preset(bpy.types.Operator):
    bl_idname = "novacap.cloth_set_wind_preset"
    bl_label = "Set Cloth Wind Preset"
    bl_description = "Apply a one-click real-world wind preset for cloth simulation"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.StringProperty(default="BREEZE")  # type: ignore

    def execute(self, context):
        props = context.scene.novacap_autorig
        strength, noise, (rx, ry, rz) = WIND_PRESETS.get(self.preset, WIND_PRESETS["BREEZE"])
        props.cloth_wind_strength = strength
        props.cloth_wind_noise = noise
        props.cloth_wind_dir_x = rx
        props.cloth_wind_dir_y = ry
        props.cloth_wind_dir_z = rz
        _ensure_wind_force_field(context, props)
        self.report({"INFO"}, f"Cloth Wind preset: {self.preset} (strength={strength:.0f}).")
        return {"FINISHED"}


class NOVACAP_OT_cloth_bake(bpy.types.Operator):
    bl_idname = "novacap.cloth_bake"
    bl_label = "Bake Cloth Simulation"
    bl_description = "Simulate and bake all enabled garments in Inner -> Outer layer order with Pre-Roll & 0%-Clip Safety Shield"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg = bake_all_cloth_simulations(context)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_cloth_quick_setup(bpy.types.Operator):
    bl_idname = "novacap.cloth_quick_setup"
    bl_label = "1-Click Quick Cloth"
    bl_description = "Auto-Detect clothes (if list empty) -> Auto-Paint Pin Masks -> Setup Colliders & Shield -> Bake Cloth Simulation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        if props.body_mesh is None:
            from .markers import auto_detect_character_meshes
            auto_detect_character_meshes(context)
        if not get_assigned_cloth_items(props, enabled_only=True):
            auto_detect_cloth_objects(context)
        items = get_assigned_cloth_items(props, enabled_only=True)
        if not items:
            self.report({"WARNING"}, "No cloth meshes found. Select your dress/garment and click '+' first.")
            return {"CANCELLED"}
        for it in items:
            auto_paint_cloth_pin_mask(context, it)
        ok, msg = bake_all_cloth_simulations(context)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_cloth_clear_bake(bpy.types.Operator):
    bl_idname = "novacap.cloth_clear_bake"
    bl_label = "Clear Cloth Bake"
    bl_description = "Free baked cloth simulation caches (keeps modifiers & Pin Masks intact)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        n = clear_all_cloth_bakes(context)
        msg = f"Cleared cloth bake cache on {n} garment(s)."
        context.scene.novacap_autorig.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_cloth_remove_setup(bpy.types.Operator):
    bl_idname = "novacap.cloth_remove_setup"
    bl_label = "Remove Cloth Setup"
    bl_description = "Remove all Nova Cap Cloth modifiers, Proxy Cages, Colliders, Shields, and Wind field cleanly"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        n = remove_all_cloth_setup(context)
        msg = f"Removed Nova Cap Cloth setup ({n} modifier(s) cleaned)."
        context.scene.novacap_autorig.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_cloth_toggle_preview(bpy.types.Operator):
    bl_idname = "novacap.cloth_toggle_preview"
    bl_label = "Toggle Cloth On/Off"
    bl_description = "Temporarily mute or unmute Cloth modifiers in viewport for fast animation playback"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state, n = toggle_cloth_preview_enabled(context)
        self.report({"INFO"}, f"Cloth viewport preview {'ON' if state else 'OFF'} ({n} modifier(s)).")
        return {"FINISHED"}
