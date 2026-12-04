"""Nova Cap Hair Groom Studio — Film-Grade Native Hair Curves, Default Presets,
Hair Cards -> Real Strands Converter & Blender 5.2 XPBD Hair Dynamics.

Standalone production module designed for Blender 5.2+ LTS (gracefully degrades
XPBD dynamics on Blender 4.x while keeping full Hair Curves + Procedural Grooming).

Key architecture highlights:
  - Strict REST-pose anatomical scalp detection with exact Head coordinate frame
    (eye/brow/nose/neck/shoulder landmarks + pure-mesh fallback when unrigged).
  - Exact barycentric triangle UV attachment (`surface_uv_coordinate` + `rest_position`
    on the body mesh) for 0.00 mm root tracking across animated deforming rigs.
  - 9 sculpted 3D default hairstyle presets (Long Wavy, Long Straight, Shoulder Bob,
    High Ponytail, Low Ponytail, Twin-Tails, Long Braid, Voluminous Curls, Short Pixie)
    with customizable Parting (Center/Left/Right/Swept Back) and 5 Bangs styles
    (Curtain, Wispy, Full, Side-Swept, None), layered 3D shell volume clearance over
    the skull/cheeks/shoulders/dress, and matching fabric Hair Tie accessories.
  - Non-destructive Hair Cards -> Real Film Hair Curves converter (supports both
    welded UV hair-card sheets and disconnected cards via `find_hair_cards_smart`,
    with automatic BaseColor texture sampling for `Principled Hair BSDF`).
  - Dual-output film hair material: physical `Principled Hair BSDF (CHIANG)` for
    Cycles + rich strand-varied sheen `Principled BSDF` for EEVEE / Material Preview.
  - Native Blender 5.2 XPBD `Hair Dynamics` C++ solver running ONLY on lightweight
    guide curves BEFORE child strand expansion (`Mode='Physics (Experimental)'`,
    automatic Deform-on-Surface handoff to avoid double deformation, deforming body
    surface collision, extra dress/cloth `Collider` bundles, and turbulent Wind
    `Custom Force` effector!).
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .hair_rig import _estimate_skull_ellipsoid, _find_body_mesh_fallback
from .hair_wizard import (
    _sanitize_guide_polyline,
    _trace_card_centerline,
    find_hair_cards_smart,
)
from .markers import (
    ensure_object_in_view_layer,
    safe_deselect_all,
    safe_object_mode,
    unexclude_collection_in_view_layer,
)

# ---------------------------------------------------------------------------
# Constants & Naming
# ---------------------------------------------------------------------------
HAIRGROOM_COLLECTION = "NovaCap_HairGroom"
HAIRGROOM_SCALP_VG = "NC_Hair_Scalp"
HAIRGROOM_TAG_PROP = "novacap_hairgroom"
HAIRGROOM_SOURCE_PROP = "nc_hairgroom_source_mesh"
HAIRGROOM_PRESET_PROP = "nc_hairgroom_preset"
HAIRGROOM_SCALE_PROP = "nc_hairgroom_head_scale"
HAIRGROOM_TIES_TAG = "novacap_hairgroom_tie"
HAIRGROOM_MAT_PREFIX = "NC_FilmHair_"
HAIRGROOM_TIE_MAT = "NC_HairTie_Mat"

MOD_DEFORM_SURF = "NC_Hair_DeformSurface"
MOD_DYNAMICS = "NC_Hair_Dynamics"
MOD_GUIDE_GUARD = "NC_Hair_GuideGuard"
MOD_DUPLICATE = "NC_Hair_Duplicate"
MOD_SNAP_ROOTS = "NC_Hair_SnapRoots"
MOD_CLUMP_MACRO = "NC_Hair_Clump"
MOD_CLUMP_MICRO = "NC_Hair_ClumpSub"
MOD_CURL = "NC_Hair_Curl"
MOD_BRAID = "NC_Hair_Braid"
MOD_NOISE = "NC_Hair_Noise"
MOD_FRIZZ = "NC_Hair_Frizz"
MOD_TRIM = "NC_Hair_Trim"
MOD_SMOOTH = "NC_Hair_Smooth"
MOD_PROFILE = "NC_Hair_Profile"
MOD_REST_POS = "NC_Hair_RestPos"

# ---------------------------------------------------------------------------
# Enum Catalogs (shared with props.py & UI)
# ---------------------------------------------------------------------------
HAIRGROOM_PRESET_ITEMS = [
    ("LONG_WAVY", "Long Wavy (Hero)", "Voluminous cascading S-waves past chest/mid-back with natural parting & face-framing tendrils"),
    ("LONG_STRAIGHT", "Long Silky Straight", "Sleek glossy straight curtain reaching mid-back with soft inward-feathered tips"),
    ("SHOULDER_BOB", "Shoulder Bob", "Chic layered chin-to-shoulder curved bob gently framing the jawline"),
    ("HIGH_PONYTAIL", "High Ponytail", "Smoothly gathered radial crown wrap with hair tie & bouncy wavy ponytail"),
    ("LOW_PONYTAIL", "Low Ponytail", "Soft parted sides gathered gracefully at the nape with hair tie & flowing tail"),
    ("TWIN_TAILS", "Twin-Tails", "Center-parted symmetric radial wraps with hair ties & lively wavy pigtails"),
    ("LONG_BRAID", "Long Braid", "Sleek gathered scalp feeding into a lush intertwined 3-strand back braid"),
    ("CURLY_VOLUMINOUS", "Voluminous Curls", "Rich bouncy spiral ringlets forming a soft layered halo silhouette"),
    ("SHORT_PIXIE", "Short Layered / Pixie", "Modern textured layered short cut tapering neatly around temples, ears & nape"),
]

HAIRGROOM_PART_ITEMS = [
    ("CENTER", "Center Part", "Classic balanced center crown part"),
    ("LEFT", "Left Part", "Asymmetric part shifted toward character's left"),
    ("RIGHT", "Right Part", "Asymmetric part shifted toward character's right"),
    ("NONE", "Swept Back", "Smooth continuous backward flow with no hard part line"),
]

HAIRGROOM_BANGS_ITEMS = [
    ("CURTAIN", "Curtain Bangs", "Soft center-parted swooping bangs framing the cheekbones (clears eyes)"),
    ("WISPY", "Wispy Fringe", "Airy feathered forehead wisps grazing just above the eyebrows"),
    ("FULL_STRAIGHT", "Full Rounded", "Classic soft rounded brow-skimming fringe hugging the forehead"),
    ("SIDE_SWEPT", "Side-Swept", "Elegant diagonal fringe sweeping across upper forehead into side locks"),
    ("NONE", "No Bangs", "Clean open forehead hairline"),
]

HAIRGROOM_SHADER_ITEMS = [
    ("GOLDEN_BLONDE", "Golden Blonde", "Warm sunlit Pixar blonde with soft honey roots"),
    ("HONEY_BROWN", "Honey Brown", "Warm caramel-chestnut brown with golden highlights"),
    ("CHOCOLATE_BROWN", "Chocolate Brown", "Rich glossy medium-dark brown"),
    ("DARK_ESPRESSO", "Dark Espresso", "Deep natural near-black brown with warm sheen"),
    ("JET_BLACK", "Jet Black", "Silk raven black with crisp cool-neutral reflection"),
    ("AUBURN_GINGER", "Auburn / Ginger", "Warm natural redhead with copper-gold glow"),
    ("COPPER_RED", "Copper Red", "Vibrant cinematic fiery copper-red"),
    ("PLATINUM_SILVER", "Platinum Silver", "Luminous cool icy silver-blonde"),
    ("STRAWBERRY_BLONDE", "Strawberry Blonde", "Delicate peach-gold blonde"),
    ("ROSE_PASTEL", "Rose Pastel", "Soft stylized dusty rose-pink cinema tint"),
    ("AUTO_SAMPLE", "Auto-Sample Card", "Automatically match color from original hair card mesh texture"),
    ("CUSTOM", "Custom Color", "Use custom root/tip color picker below"),
]

# Style-calibrated modifier defaults (values are relative to head_scale = skull_r_avg / 0.080)
_PRESET_DEFAULTS: Dict[str, Dict[str, float]] = {
    "LONG_WAVY": {
        "dup_amount": 116, "dup_radius": 0.0118, "clump": 0.28, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0052, "curl_freq": 2.0, "curl_start": 0.30,
        "noise": 0.0038, "noise_scale": 4.2, "frizz": 0.0018, "trim_rand": 0.16,
        "radius_mm": 0.46, "tip_taper": 0.09, "bendiness": 0.44, "root_bend": 0.11,
    },
    "LONG_STRAIGHT": {
        "dup_amount": 118, "dup_radius": 0.0108, "clump": 0.24, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0032, "curl_freq": 1.1, "curl_start": 0.50,
        "noise": 0.0020, "noise_scale": 3.5, "frizz": 0.0012, "trim_rand": 0.11,
        "radius_mm": 0.44, "tip_taper": 0.08, "bendiness": 0.60, "root_bend": 0.16,
    },
    "SHOULDER_BOB": {
        "dup_amount": 112, "dup_radius": 0.0102, "clump": 0.30, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0038, "curl_freq": 1.2, "curl_start": 0.40,
        "noise": 0.0024, "noise_scale": 4.2, "frizz": 0.0014, "trim_rand": 0.10,
        "radius_mm": 0.45, "tip_taper": 0.11, "bendiness": 0.42, "root_bend": 0.14,
    },
    "HIGH_PONYTAIL": {
        "dup_amount": 106, "dup_radius": 0.0080, "clump": 0.36, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0050, "curl_freq": 2.0, "curl_start": 0.46,
        "noise": 0.0028, "noise_scale": 4.6, "frizz": 0.0014, "trim_rand": 0.22,
        "radius_mm": 0.45, "tip_taper": 0.08, "bendiness": 0.54, "root_bend": 0.13,
    },
    "LOW_PONYTAIL": {
        "dup_amount": 106, "dup_radius": 0.0082, "clump": 0.34, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0046, "curl_freq": 1.8, "curl_start": 0.48,
        "noise": 0.0026, "noise_scale": 4.4, "frizz": 0.0013, "trim_rand": 0.18,
        "radius_mm": 0.45, "tip_taper": 0.08, "bendiness": 0.55, "root_bend": 0.14,
    },
    "TWIN_TAILS": {
        "dup_amount": 104, "dup_radius": 0.0076, "clump": 0.38, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0052, "curl_freq": 2.2, "curl_start": 0.42,
        "noise": 0.0026, "noise_scale": 4.8, "frizz": 0.0014, "trim_rand": 0.22,
        "radius_mm": 0.44, "tip_taper": 0.08, "bendiness": 0.52, "root_bend": 0.13,
    },
    "LONG_BRAID": {
        "dup_amount": 100, "dup_radius": 0.0068, "clump": 0.46, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0028, "curl_freq": 1.4, "curl_start": 0.84,
        "noise": 0.0016, "noise_scale": 5.2, "frizz": 0.0012, "trim_rand": 0.07,
        "radius_mm": 0.45, "tip_taper": 0.10, "bendiness": 0.35, "root_bend": 0.12,
    },
    "CURLY_VOLUMINOUS": {
        "dup_amount": 114, "dup_radius": 0.0112, "clump": 0.48, "clump_sub": 0.0,
        "curl": 0.52, "curl_radius": 0.0082, "curl_freq": 4.2, "curl_start": 0.18,
        "noise": 0.0038, "noise_scale": 5.4, "frizz": 0.0024, "trim_rand": 0.16,
        "radius_mm": 0.45, "tip_taper": 0.10, "bendiness": 0.46, "root_bend": 0.15,
    },
    "SHORT_PIXIE": {
        "dup_amount": 108, "dup_radius": 0.0086, "clump": 0.38, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0038, "curl_freq": 1.4, "curl_start": 0.32,
        "noise": 0.0024, "noise_scale": 6.5, "frizz": 0.0013, "trim_rand": 0.15,
        "radius_mm": 0.43, "tip_taper": 0.09, "bendiness": 0.25, "root_bend": 0.10,
    },
    "CONVERTED_CARDS": {
        "dup_amount": 92, "dup_radius": 0.0098, "clump": 0.38, "clump_sub": 0.0,
        "curl": 0.0, "curl_radius": 0.0038, "curl_freq": 1.8, "curl_start": 0.28,
        "noise": 0.0028, "noise_scale": 4.6, "frizz": 0.0016, "trim_rand": 0.11,
        "radius_mm": 0.46, "tip_taper": 0.09, "bendiness": 0.54, "root_bend": 0.15,
    },
}

# Dual shader preset definitions — calibrated TRUE linear RGB reflectance (rich Pixar tone under AgX!)
_SHADER_PRESETS: Dict[str, dict] = {
    "GOLDEN_BLONDE": {
        "param": "MELANIN", "melanin": 0.28, "redness": 0.46, "tint": (1.0, 0.88, 0.64),
        "root": (0.105, 0.064, 0.024), "mid": (0.310, 0.200, 0.078), "tip": (0.480, 0.330, 0.138),
        "rough": 0.30, "rad_rough": 0.36, "coat": 0.24, "rand_col": 0.28,
    },
    "HONEY_BROWN": {
        "param": "MELANIN", "melanin": 0.48, "redness": 0.50, "tint": (1.0, 0.84, 0.68),
        "root": (0.055, 0.030, 0.014), "mid": (0.175, 0.095, 0.042), "tip": (0.295, 0.172, 0.078),
        "rough": 0.28, "rad_rough": 0.34, "coat": 0.28, "rand_col": 0.26,
    },
    "CHOCOLATE_BROWN": {
        "param": "MELANIN", "melanin": 0.66, "redness": 0.40, "tint": (1.0, 0.90, 0.82),
        "root": (0.028, 0.015, 0.008), "mid": (0.088, 0.045, 0.022), "tip": (0.155, 0.082, 0.042),
        "rough": 0.26, "rad_rough": 0.32, "coat": 0.32, "rand_col": 0.24,
    },
    "DARK_ESPRESSO": {
        "param": "MELANIN", "melanin": 0.82, "redness": 0.30, "tint": (1.0, 0.94, 0.90),
        "root": (0.014, 0.009, 0.006), "mid": (0.038, 0.023, 0.015), "tip": (0.072, 0.044, 0.028),
        "rough": 0.24, "rad_rough": 0.30, "coat": 0.36, "rand_col": 0.20,
    },
    "JET_BLACK": {
        "param": "MELANIN", "melanin": 0.96, "redness": 0.14, "tint": (0.92, 0.96, 1.0),
        "root": (0.006, 0.007, 0.009), "mid": (0.015, 0.017, 0.022), "tip": (0.030, 0.033, 0.044),
        "rough": 0.22, "rad_rough": 0.28, "coat": 0.42, "rand_col": 0.14,
    },
    "AUBURN_GINGER": {
        "param": "MELANIN", "melanin": 0.44, "redness": 0.86, "tint": (1.0, 0.76, 0.56),
        "root": (0.082, 0.024, 0.009), "mid": (0.245, 0.078, 0.024), "tip": (0.395, 0.142, 0.046),
        "rough": 0.29, "rad_rough": 0.35, "coat": 0.26, "rand_col": 0.30,
    },
    "COPPER_RED": {
        "param": "COLOR", "melanin": 0.36, "redness": 0.95, "tint": (1.0, 0.62, 0.42),
        "root": (0.110, 0.020, 0.007), "mid": (0.320, 0.068, 0.018), "tip": (0.480, 0.135, 0.036),
        "rough": 0.28, "rad_rough": 0.34, "coat": 0.28, "rand_col": 0.26,
    },
    "PLATINUM_SILVER": {
        "param": "MELANIN", "melanin": 0.07, "redness": 0.12, "tint": (0.91, 0.94, 1.0),
        "root": (0.180, 0.190, 0.220), "mid": (0.440, 0.455, 0.505), "tip": (0.620, 0.635, 0.680),
        "rough": 0.27, "rad_rough": 0.33, "coat": 0.30, "rand_col": 0.20,
    },
    "STRAWBERRY_BLONDE": {
        "param": "MELANIN", "melanin": 0.30, "redness": 0.76, "tint": (1.0, 0.82, 0.68),
        "root": (0.125, 0.052, 0.025), "mid": (0.355, 0.175, 0.082), "tip": (0.520, 0.295, 0.150),
        "rough": 0.29, "rad_rough": 0.35, "coat": 0.26, "rand_col": 0.28,
    },
    "ROSE_PASTEL": {
        "param": "COLOR", "melanin": 0.14, "redness": 0.50, "tint": (0.94, 0.66, 0.72),
        "root": (0.175, 0.068, 0.098), "mid": (0.445, 0.205, 0.265), "tip": (0.620, 0.355, 0.415),
        "rough": 0.30, "rad_rough": 0.35, "coat": 0.26, "rand_col": 0.20,
    },
}


# ---------------------------------------------------------------------------
# Bundled Asset Loader & Blender 5.2 NodesModifier Helpers
# ---------------------------------------------------------------------------
def _asset_blend_path(filename: str) -> str:
    local_res = bpy.utils.resource_path("LOCAL")
    return os.path.join(local_res, "datafiles", "assets", "nodes", filename)


def supports_native_hair_dynamics() -> bool:
    """Return True if this Blender build ships the native XPBD Hair Dynamics node asset (5.0+)."""
    return bpy.app.version >= (5, 0, 0) and os.path.exists(
        _asset_blend_path("geometry_nodes_dynamics_assets.blend")
    )


def _ensure_node_groups(filename: str, names: Sequence[str]) -> Dict[str, Optional[bpy.types.NodeTree]]:
    """Append requested Geometry Node groups from Blender's built-in Essentials asset library if missing."""
    missing = [n for n in names if n not in bpy.data.node_groups]
    if missing:
        path = _asset_blend_path(filename)
        if os.path.exists(path):
            with bpy.data.libraries.load(path, link=False) as (data_from, data_to):
                avail = set(data_from.node_groups)
                to_load = [n for n in missing if n in avail]
                data_to.node_groups = list(to_load)
    return {n: bpy.data.node_groups.get(n) for n in names}


def _find_interface_socket(
    ng: bpy.types.NodeTree,
    name: str,
    in_out: str = "INPUT",
    socket_type: Optional[str] = None,
):
    if ng is None or not hasattr(ng, "interface"):
        return None
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET":
            continue
        if item.in_out != in_out or item.name != name:
            continue
        if socket_type is not None and item.socket_type != socket_type:
            continue
        return item
    return None


def _set_gn_mod_input(
    mod: bpy.types.NodesModifier,
    name: str,
    value,
    socket_type: Optional[str] = None,
) -> bool:
    """Set a Geometry Nodes modifier input safely on BOTH Blender 5.x (`properties.inputs`) and 4.x (`mod[id]`)."""
    ng = getattr(mod, "node_group", None)
    if ng is None:
        return False
    sock = _find_interface_socket(ng, name, in_out="INPUT", socket_type=socket_type)
    if sock is None:
        return False
    ident = sock.identifier
    # Blender 5.0+ GeometryNodesModifierInterface API
    props_iface = getattr(mod, "properties", None)
    if props_iface is not None and hasattr(props_iface, "inputs"):
        try:
            entry = props_iface.inputs.get(ident)
            if entry is not None:
                if sock.socket_type == "NodeSocketBool":
                    entry["value"] = bool(value)
                elif sock.socket_type == "NodeSocketInt":
                    entry["value"] = int(value)
                elif sock.socket_type in {
                    "NodeSocketFloat", "NodeSocketFloatFactor", "NodeSocketFloatDistance",
                    "NodeSocketFloatAngle", "NodeSocketFloatPercentage", "NodeSocketFloatTime",
                    "NodeSocketFloatMass", "NodeSocketFloatTimeAbsolute",
                }:
                    entry["value"] = float(value)
                elif sock.socket_type in {"NodeSocketVector", "NodeSocketVectorAcceleration", "NodeSocketVectorEuler"}:
                    entry["value"] = [float(value[0]), float(value[1]), float(value[2])]
                else:
                    entry["value"] = value
                return True
        except Exception:
            pass
    # Legacy Blender 4.x fallback
    try:
        mod[ident] = value
        return True
    except Exception:
        return False


def _set_gn_mod_attribute_input(mod: bpy.types.NodesModifier, name: str, attr_name: str) -> bool:
    """Bind a Geometry Nodes modifier input to a named geometry attribute (e.g. vertex group / UV)."""
    ng = getattr(mod, "node_group", None)
    if ng is None:
        return False
    sock = _find_interface_socket(ng, name, in_out="INPUT")
    if sock is None:
        return False
    ident = sock.identifier
    props_iface = getattr(mod, "properties", None)
    if props_iface is not None and hasattr(props_iface, "inputs"):
        try:
            entry = props_iface.inputs.get(ident)
            if entry is not None:
                entry["type"] = 2  # Input Attribute mode in Blender 5.x
                entry["attribute_name"] = str(attr_name)
                return True
        except Exception:
            pass
    try:
        mod[f"{ident}_use_attribute"] = 1
        mod[f"{ident}_attribute_name"] = str(attr_name)
        return True
    except Exception:
        return False


def _ensure_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        root = parent if parent is not None else bpy.context.scene.collection
        root.children.link(col)
    elif parent is None and col.name not in bpy.context.scene.collection.children:
        # Check if linked anywhere inside scene collection tree
        def _has(c):
            for ch in c.children:
                if ch == col or _has(ch):
                    return True
            return False
        if not _has(bpy.context.scene.collection):
            bpy.context.scene.collection.children.link(col)
    unexclude_collection_in_view_layer(bpy.context, col)
    return col


def _link_only_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    if obj.name not in col.objects:
        col.objects.link(obj)
    for c in list(obj.users_collection):
        if c != col:
            try:
                c.objects.unlink(obj)
            except RuntimeError:
                pass


# ---------------------------------------------------------------------------
# Target Resolution (Body, Armature, Active Hair Groom, Source Hair Card, Dress)
# ---------------------------------------------------------------------------
def resolve_groom_targets(context, props=None) -> Tuple[Optional[bpy.types.Object], Optional[bpy.types.Object]]:
    """Return `(body_mesh, armature)` for Hair Groom Studio using explicit pickers or smart auto-detect."""
    if props is None:
        props = context.scene.novacap_autorig

    body = getattr(props, "hairgroom_body_mesh", None)
    if body is not None and (body.name not in context.scene.objects or body.type != "MESH"):
        body = None

    arm = getattr(props, "target_armature", None)
    if arm is not None and (arm.name not in context.scene.objects or arm.type != "ARMATURE"):
        arm = None

    # Check body's parent/armature modifier first
    if body is not None and arm is None:
        for m in body.modifiers:
            if m.type == "ARMATURE" and m.object is not None:
                arm = m.object
                break
        if arm is None and body.parent and body.parent.type == "ARMATURE":
            arm = body.parent

    if arm is None:
        nc = bpy.data.objects.get("NovaCap_Rig")
        if nc is not None and nc.type == "ARMATURE" and nc.name in context.scene.objects:
            arm = nc

    if body is None:
        # Check main auto-rig body picker
        bm = getattr(props, "body_mesh", None)
        if bm is not None and bm.type == "MESH" and bm.name in context.scene.objects:
            body = bm
    if body is None:
        # Fallback to active object if it looks like a character body mesh
        ao = getattr(context, "active_object", None)
        if ao is not None and ao.type == "MESH" and not ao.get(HAIRGROOM_TIES_TAG):
            low = ao.name.lower()
            if not any(k in low for k in ("hair", "bang", "eye", "teeth", "tongue", "lash", "brow", "dress", "skirt", "shirt", "pants", "shoe")):
                body = ao
    if body is None:
        body = _find_body_mesh_fallback(context, arm, exclude=set())

    if body is not None and arm is None:
        for m in body.modifiers:
            if m.type == "ARMATURE" and m.object is not None:
                arm = m.object
                break
        if arm is None and body.parent and body.parent.type == "ARMATURE":
            arm = body.parent

    return body, arm


def resolve_active_groom(context, props=None) -> Optional[bpy.types.Object]:
    """Return the active Nova Cap Hair Curves groom object (picker -> active -> first tagged in scene)."""
    if props is None:
        props = context.scene.novacap_autorig
    ao = getattr(context, "active_object", None)
    if ao is not None and ao.type == "CURVES" and ao.name in context.scene.objects and ao.get(HAIRGROOM_TAG_PROP):
        return ao
    cur = getattr(props, "hairgroom_active_curves", None)
    if cur is not None and cur.type == "CURVES" and cur.name in context.scene.objects:
        return cur
    for o in context.scene.objects:
        if o.type == "CURVES" and o.get(HAIRGROOM_TAG_PROP):
            return o
    if ao is not None and ao.type == "CURVES" and ao.name in context.scene.objects:
        return ao
    return None


def resolve_source_hair_card(context, props=None) -> Optional[bpy.types.Object]:
    """Resolve a candidate hair-card mesh for Cards -> Hair Curves conversion."""
    if props is None:
        props = context.scene.novacap_autorig
    src = getattr(props, "hairgroom_source_card", None)
    if src is not None and src.type == "MESH" and src.name in context.scene.objects:
        return src
    body, arm = resolve_groom_targets(context, props)
    ao = getattr(context, "active_object", None)
    if ao is not None and ao.type == "MESH" and ao != body and not ao.get(HAIRGROOM_TIES_TAG):
        return ao
    # Auto-detect highest-scoring visible hair mesh parented to arm (or matching hair keywords)
    cands: List[Tuple[int, bpy.types.Object]] = []
    for o in context.scene.objects:
        if o.type != "MESH" or o == body or o.get(HAIRGROOM_TIES_TAG):
            continue
        if len(o.data.vertices) < 16 or o.hide_viewport:
            continue
        low = o.name.lower()
        if any(k in low for k in ("particle", "eyebrow", "brow", "eyelash", "lash", "teeth", "tongue", "eye", "proxy", "collider")):
            continue
        score = 0
        if any(k in low for k in ("hair", "bang", "ponytail", "braid", "fringe", "scalp", "wig", "twin", "bob")):
            score += 10
        if arm is not None and (o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)):
            score += 6
        if score >= 10:
            cands.append((score * 100000 + len(o.data.vertices), o))
    if cands:
        cands.sort(key=lambda t: -t[0])
        return cands[0][1]
    return None


def find_extra_colliders(context, body: bpy.types.Object, arm: Optional[bpy.types.Object], props=None) -> List[bpy.types.Object]:
    """Find character garment/dress meshes (e.g. shirt, dress, cape) for hair collision."""
    if props is None:
        props = context.scene.novacap_autorig
    out: List[bpy.types.Object] = []
    explicit = getattr(props, "hairgroom_collider_mesh", None)
    if explicit is not None and explicit.type == "MESH" and explicit != body and explicit.name in context.scene.objects:
        out.append(explicit)
        return out
    if not getattr(props, "hairgroom_collide_clothes", True):
        return out
    seen: Set[int] = {body.as_pointer()}
    # Check assigned Nova Cap cloth items first
    for it in getattr(props, "cloth_meshes", []):
        o = getattr(it, "obj", None)
        if o is not None and o.type == "MESH" and o.as_pointer() not in seen and o.name in context.scene.objects and not o.hide_viewport:
            seen.add(o.as_pointer())
            out.append(o)
    # Also pick rigged visible garment meshes near the upper torso if none listed
    if not out and arm is not None:
        for o in context.scene.objects:
            if o.type != "MESH" or o.as_pointer() in seen or o.hide_viewport:
                continue
            if o.get(HAIRGROOM_TIES_TAG) or len(o.data.vertices) < 40:
                continue
            low = o.name.lower()
            if any(k in low for k in ("hair", "bang", "eye", "brow", "lash", "teeth", "tongue", "particle", "proxy", "collider", "body.")):
                continue
            is_rigged = o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)
            has_cloth = any(m.type == "CLOTH" for m in o.modifiers)
            if has_cloth or (is_rigged and any(k in low for k in ("dress", "shirt", "top", "jacket", "coat", "robe", "cape", "cloth", "outfit", "sweater", "hoodie", "retopo"))):
                seen.add(o.as_pointer())
                out.append(o)
                if len(out) >= 2:
                    break
    return out


# ---------------------------------------------------------------------------
# Rest-Pose Context & Body Surface `rest_position` + UV Guarantee
# ---------------------------------------------------------------------------
HAIRGROOM_UV_NAME = "NC_Hair_UV"


def _uv_layer_is_hair_safe(me: bpy.types.Mesh, uv_layer: bpy.types.MeshUVLoopLayer) -> bool:
    """Return True if `uv_layer` lies strictly inside [0, 1] with non-degenerate UVs (no UDIMs / collapsed shells)."""
    n_l = len(uv_layer.data)
    if n_l < 3 or len(me.polygons) == 0:
        return False
    uvs = np.empty(n_l * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uvs)
    if not np.all(np.isfinite(uvs)):
        return False
    uvs = uvs.reshape(n_l, 2)
    # Blender's `Deform Curves on Surface` rejects out-of-[0,1] UDIMs / negative UV wraps!
    if float(uvs.min()) < 0.0005 or float(uvs.max()) > 0.9995:
        return False
    # Check quick spatial hash of polygon centroids to catch heavy mirrored/stacked UV overlaps
    n_p = len(me.polygons)
    ls = np.empty(n_p, dtype=np.int32)
    lt = np.empty(n_p, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    # Sample up to 2,048 polygons evenly
    step = max(1, n_p // 2048)
    s_ls = ls[::step]
    s_lt = lt[::step]
    p0 = uvs[s_ls]
    p1 = uvs[np.minimum(n_l - 1, s_ls + 1)]
    p2 = uvs[np.minimum(n_l - 1, s_ls + np.minimum(2, s_lt - 1))]
    area2 = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    if float(np.mean(area2 < 1e-9)) > 0.02:
        return False
    ctr = (p0 + p1 + p2) / 3.0
    keys = (np.round(ctr[:, 0] * 1000.0).astype(np.int64) << 20) | np.round(ctr[:, 1] * 1000.0).astype(np.int64)
    if len(np.unique(keys)) < int(len(keys) * 0.94):
        return False
    return True


def _build_disjoint_hair_uv(me: bpy.types.Mesh, name: str = HAIRGROOM_UV_NAME) -> str:
    """Create a mathematically 100% injective, non-overlapping per-polygon grid UV map strictly inside [0, 1]
    WITHOUT altering `active` or `active_render` texture UVs. Works on UDIMs, overlapping mirrored meshes,
    AI-generated meshes, and un-UV'd sculpts under Subdivision Surface with 0.00 mm attachment error!"""
    orig_active = me.uv_layers.active
    orig_render = next((u for u in me.uv_layers if u.active_render), None)

    uv_lay = me.uv_layers.get(name)
    if uv_lay is None:
        uv_lay = me.uv_layers.new(name=name, do_init=False)

    n_p = len(me.polygons)
    n_l = len(me.loops)
    if n_p > 0 and n_l > 0:
        grid_n = max(1, int(math.ceil(math.sqrt(n_p))))
        cell = 0.98 / grid_n
        pad = cell * 0.12
        inner = cell - 2.0 * pad

        ls = np.empty(n_p, dtype=np.int32)
        lt = np.empty(n_p, dtype=np.int32)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        uv_out = np.empty((n_l, 2), dtype=np.float32)

        idx_p = np.arange(n_p, dtype=np.int32)
        u0 = 0.01 + (idx_p % grid_n) * cell + pad
        v0 = 0.01 + (idx_p // grid_n) * cell + pad

        # Vectorized fast path for quads & tris (~99.9% of all character meshes!)
        q_mask = lt == 4
        if np.any(q_mask):
            ql = ls[q_mask]
            qu, qv = u0[q_mask], v0[q_mask]
            uv_out[ql, 0] = qu;           uv_out[ql, 1] = qv
            uv_out[ql + 1, 0] = qu + inner; uv_out[ql + 1, 1] = qv
            uv_out[ql + 2, 0] = qu + inner; uv_out[ql + 2, 1] = qv + inner
            uv_out[ql + 3, 0] = qu;         uv_out[ql + 3, 1] = qv + inner

        t_mask = lt == 3
        if np.any(t_mask):
            tl = ls[t_mask]
            tu, tv = u0[t_mask], v0[t_mask]
            uv_out[tl, 0] = tu;           uv_out[tl, 1] = tv
            uv_out[tl + 1, 0] = tu + inner; uv_out[tl + 1, 1] = tv
            uv_out[tl + 2, 0] = tu;         uv_out[tl + 2, 1] = tv + inner

        # General n-gon fallback (regular convex polygon inscribed in cell circle)
        o_idx = np.where((lt != 4) & (lt != 3))[0]
        if len(o_idx) > 0:
            half = 0.48 * inner
            for pi in o_idx.tolist():
                s0 = int(ls[pi]); m = int(lt[pi])
                cu = float(u0[pi]) + 0.5 * inner
                cv = float(v0[pi]) + 0.5 * inner
                for k in range(m):
                    a = 2.0 * math.pi * k / max(1, m)
                    uv_out[s0 + k, 0] = cu + half * math.cos(a)
                    uv_out[s0 + k, 1] = cv + half * math.sin(a)

        uv_lay.data.foreach_set("uv", uv_out.ravel())

    # Preserve user's original active & render UV maps so skin textures stay 100% untouched!
    if orig_active is not None:
        me.uv_layers.active = orig_active
    if orig_render is not None:
        orig_render.active_render = True
    return uv_lay.name


def _ensure_body_uv_and_rest_position(body: bpy.types.Object) -> str:
    """Ensure `body` has a hair-safe non-overlapping [0,1] UV map AND valid `rest_position` point attribute."""
    me = body.data
    uv_name = None
    # Prefer existing clean non-overlapping [0, 1] UV layer when valid (zero extra attributes added!)
    if len(me.uv_layers) > 0:
        act = me.uv_layers.active or me.uv_layers[0]
        if act.name != HAIRGROOM_UV_NAME and _uv_layer_is_hair_safe(me, act):
            uv_name = act.name
    # Otherwise create/refresh our dedicated 100% disjoint `NC_Hair_UV` (handles UDIMs, overlaps & un-UV'd meshes!)
    if uv_name is None:
        if HAIRGROOM_UV_NAME in me.uv_layers or len(me.uv_layers) < 8:
            uv_name = _build_disjoint_hair_uv(me, HAIRGROOM_UV_NAME)
        else:
            uv_name = (me.uv_layers.active or me.uv_layers[0]).name

    # Populate / refresh `rest_position` attribute on base mesh (preserved across Armature & Subsurf!)
    n_v = len(me.vertices)
    rp = me.attributes.get("rest_position")
    if rp is None or rp.data_type != "FLOAT_VECTOR" or rp.domain != "POINT":
        if rp is not None:
            me.attributes.remove(rp)
        rp = me.attributes.new("rest_position", "FLOAT_VECTOR", "POINT")
    cos_flat = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", cos_flat)
    rp.data.foreach_set("vector", cos_flat)
    me.update()
    return uv_name


# ---------------------------------------------------------------------------
# Anatomical Head Frame, BVH + Exact Barycentric UV Sampler
# ---------------------------------------------------------------------------
class _HeadAnatomy:
    """Exact REST-pose anatomical coordinate frame, skull dimensions, BVH & barycentric UV sampler."""

    def __init__(
        self,
        body: bpy.types.Object,
        arm: Optional[bpy.types.Object],
        extra_meshes: Optional[Sequence[bpy.types.Object]] = None,
    ):
        self.body = body
        self.arm = arm
        self.mw = body.matrix_world.copy()
        self.mw_inv = self.mw.inverted()
        self.uv_name = _ensure_body_uv_and_rest_position(body)

        # Build triangulated world-space bmesh of base body for exact BVH + barycentric UVs
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bm.transform(self.mw)
        uv_lay = bm.loops.layers.uv.get(self.uv_name) or bm.loops.layers.uv.active
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        self.tri_verts: List[Tuple[Vector, Vector, Vector]] = []
        self.tri_uvs: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
        for f in bm.faces:
            ls = f.loops
            self.tri_verts.append((ls[0].vert.co.copy(), ls[1].vert.co.copy(), ls[2].vert.co.copy()))
            if uv_lay is not None:
                u0, u1, u2 = ls[0][uv_lay].uv, ls[1][uv_lay].uv, ls[2][uv_lay].uv
                self.tri_uvs.append(((float(u0.x), float(u0.y)), (float(u1.x), float(u1.y)), (float(u2.x), float(u2.y))))
            else:
                self.tri_uvs.append(((0.5, 0.5), (0.5, 0.5), (0.5, 0.5)))

        self.body_bvh = BVHTree.FromBMesh(bm)
        all_pts = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float32)
        bm.free()

        # Combined drape BVH (body + upper garments/dress so hair rests ON TOP of collars & shoulders!)
        if extra_meshes:
            bm_c = bmesh.new()
            bm_c.from_mesh(body.data)
            bm_c.transform(self.mw)
            for em in extra_meshes:
                if em is None or em.type != "MESH" or em == body:
                    continue
                try:
                    bm_e = bmesh.new()
                    bm_e.from_mesh(em.data)
                    bm_e.transform(em.matrix_world)
                    bmesh.ops.triangulate(bm_e, faces=bm_e.faces)
                    for f in bm_e.faces:
                        vs = [bm_c.verts.new(v.co) for v in f.verts]
                        try:
                            bm_c.faces.new(vs)
                        except ValueError:
                            pass
                    bm_e.free()
                except Exception:
                    pass
            bmesh.ops.triangulate(bm_c, faces=bm_c.faces)
            self.drape_bvh = BVHTree.FromBMesh(bm_c)
            bm_c.free()
        else:
            self.drape_bvh = self.body_bvh

        # Full body height
        z_min_all = float(all_pts[:, 2].min()) if len(all_pts) else 0.0
        z_max_all = float(all_pts[:, 2].max()) if len(all_pts) else 1.6
        self.char_height = max(0.20, z_max_all - z_min_all)

        # Estimate initial head landmarks from armature bones (with pure-mesh fallback)
        def _bone_w(candidates: Sequence[str], tail: bool = False) -> Optional[Vector]:
            if arm is None:
                return None
            bmap = {b.name.lower(): b for b in arm.data.bones}
            for cname in candidates:
                b = bmap.get(cname.lower())
                if b is not None:
                    return arm.matrix_world @ (b.tail_local if tail else b.head_local)
            for cname in candidates:
                cl = cname.lower()
                for k, b in bmap.items():
                    if cl in k and "hair" not in k:
                        return arm.matrix_world @ (b.tail_local if tail else b.head_local)
            return None

        head_base = _bone_w(["Head", "head", "mixamorig:Head", "Bip01_Head", "CC_Base_Head"])
        head_tip = _bone_w(["Head", "head", "mixamorig:Head", "Bip01_Head", "CC_Base_Head"], tail=True)
        neck_pt = _bone_w(["Neck", "neck", "mixamorig:Neck", "CC_Base_NeckTwist01"])
        l_eye = _bone_w(["LeftEye", "Eye_L", "eye.L", "CC_Base_L_Eye"])
        r_eye = _bone_w(["RightEye", "Eye_R", "eye.R", "CC_Base_R_Eye"])
        nose_pt = _bone_w(["Nose", "nose", "nose_bridge"])
        l_brow = _bone_w(["LeftBrow2", "LeftBrow1", "LeftBrow", "brow.L"])
        r_brow = _bone_w(["RightBrow2", "RightBrow1", "RightBrow", "brow.R"])
        l_arm = _bone_w(["LeftArm", "UpperArm_L", "upper_arm.L", "mixamorig:LeftArm", "CC_Base_L_Upperarm"])
        r_arm = _bone_w(["RightArm", "UpperArm_R", "upper_arm.R", "mixamorig:RightArm", "CC_Base_R_Upperarm"])
        spine2 = _bone_w(["Spine2", "Chest", "spine.003", "mixamorig:Spine2"])

        # Pure-mesh fallback if unrigged or missing Head bone
        if head_base is None:
            head_z_cut = z_max_all - 0.16 * self.char_height
            top_pts = all_pts[all_pts[:, 2] >= head_z_cut]
            if len(top_pts) < 12:
                top_pts = all_pts
            med_xy = np.median(top_pts[:, :2], axis=0)
            head_base = Vector((float(med_xy[0]), float(med_xy[1]), float(head_z_cut)))
            head_tip = Vector((float(med_xy[0]), float(med_xy[1]), float(z_max_all)))
        if neck_pt is None:
            neck_pt = head_base - Vector((0.0, 0.0, max(0.03, 0.28 * (z_max_all - head_base.z))))

        # Determine canonical orthonormal head frame: (right, fwd, up)
        # Note: keep `up` close to world +Z so gravity-draped hairstyles sit naturally upright!
        up = Vector((0.0, 0.0, 1.0))

        fwd_guess = Vector((0.0, -1.0, 0.0))  # Blender default character facing -Y
        if nose_pt is not None:
            fv = Vector((nose_pt.x - head_base.x, nose_pt.y - head_base.y, 0.0))
            if fv.length > 0.008:
                fwd_guess = fv.normalized()
        elif l_eye is not None and r_eye is not None:
            em = 0.5 * (l_eye + r_eye)
            fv = Vector((em.x - head_base.x, em.y - head_base.y, 0.0))
            if fv.length > 0.008:
                fwd_guess = fv.normalized()
        elif l_arm is not None and r_arm is not None:
            lr = Vector((l_arm.x - r_arm.x, l_arm.y - r_arm.y, 0.0))
            if lr.length > 0.02:
                # Left minus Right crossed with Up points toward character's front (-Y when L=+X, R=-X)
                fwd_guess = up.cross(lr.normalized()).normalized()
        self.up = up
        self.fwd = Vector((fwd_guess.x, fwd_guess.y, 0.0)).normalized()
        # `left` is character's anatomical left (e.g. +X when facing -Y); `right` = -left
        self.left = self.fwd.cross(self.up).normalized()
        if l_arm is not None and r_arm is not None:
            if (l_arm - r_arm).dot(self.left) < 0.0:
                self.left = -self.left
        self.right = -self.left

        # Measure actual head mesh envelope (excluding neck/shoulders, and ears filtered via quantile!)
        z_head_lo = neck_pt.z + 0.12 * max(0.05, z_max_all - neck_pt.z)
        h_mask = all_pts[:, 2] >= z_head_lo
        h_pts = all_pts[h_mask] if np.count_nonzero(h_mask) >= 24 else all_pts
        # Reject stray raised hands if mesh isn't in A/T pose by keeping verts close in XY to head_base
        xy_d = np.hypot(h_pts[:, 0] - head_base.x, h_pts[:, 1] - head_base.y)
        rough_r = max(0.08, min(0.28, (z_max_all - neck_pt.z) * 0.88))
        h_pts = h_pts[xy_d <= rough_r] if np.count_nonzero(xy_d <= rough_r) >= 24 else h_pts

        # Measure in local (left, fwd, up)
        rel = h_pts - np.array([head_base.x, head_base.y, 0.0], dtype=np.float32)
        u_arr = rel @ np.array([self.left.x, self.left.y, self.left.z], dtype=np.float32)
        v_arr = rel @ np.array([self.fwd.x, self.fwd.y, self.fwd.z], dtype=np.float32)
        w_arr = h_pts[:, 2]

        # Upper skull ring (excludes nose/chin/ears) for exact cranial center & radius!
        z_crown = float(w_arr.max())
        head_span = max(0.08, z_crown - neck_pt.z)
        cran_mask = w_arr >= (z_crown - 0.42 * head_span)
        c_u = u_arr[cran_mask] if np.count_nonzero(cran_mask) >= 16 else u_arr
        c_v = v_arr[cran_mask] if np.count_nonzero(cran_mask) >= 16 else v_arr

        u_mid = 0.5 * (float(np.percentile(c_u, 2)) + float(np.percentile(c_u, 98)))
        v_mid = 0.5 * (float(np.percentile(c_v, 2)) + float(np.percentile(c_v, 98)))
        self.rx = max(0.035, 0.5 * (float(np.percentile(c_u, 98.5)) - float(np.percentile(c_u, 1.5))))
        self.ry = max(0.038, 0.5 * (float(np.percentile(c_v, 98.5)) - float(np.percentile(c_v, 1.5))))
        self.z_crown = z_crown
        self.z_neck = float(neck_pt.z)
        self.head_h = head_span

        # Skull center sits ~0.43 head_h below crown (true cranium sphere center, above jaw!)
        z_center = z_crown - min(self.rx, self.ry) * 1.02
        self.rz = max(0.04, z_crown - z_center)
        self.center = (
            Vector((head_base.x, head_base.y, z_center))
            + self.left * u_mid
            + self.fwd * v_mid
        )
        self.r_avg = (self.rx + self.ry + self.rz) / 3.0
        # Normalized scale factor relative to CHARACTER_TEST stylized head (~0.080m radius)
        self.head_scale = max(0.35, min(3.5, self.r_avg / 0.080))

        # Anatomical eye, brow, chin, forehead, ear, nape heights
        if l_eye is not None and r_eye is not None:
            self.z_eye = 0.5 * (l_eye.z + r_eye.z)
        elif nose_pt is not None:
            self.z_eye = nose_pt.z + 0.08 * self.rz
        else:
            self.z_eye = z_crown - 0.48 * head_span

        if l_brow is not None and r_brow is not None:
            self.z_brow = 0.5 * (l_brow.z + r_brow.z)
        elif l_brow is not None:
            self.z_brow = l_brow.z
        elif r_brow is not None:
            self.z_brow = r_brow.z
        else:
            self.z_brow = self.z_eye + 0.40 * self.rz

        # Also check any separate Eyebrow mesh object so hairline ALWAYS clears visible brow geometry!
        for o in bpy.context.scene.objects:
            if o.type == "MESH" and not o.hide_viewport and "brow" in o.name.lower() and len(o.data.vertices) > 0:
                if arm is None or o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers):
                    bz = max((o.matrix_world @ v.co).z for v in o.data.vertices)
                    if self.z_eye < bz < z_crown - 0.18 * self.rz:
                        self.z_brow = max(self.z_brow, bz)

        # Forehead center hairline sits artistically between brow top and crown (natural Pixar proportion!)
        forehead_room = max(0.015, z_crown - self.z_brow)
        self.z_hairline_front = self.z_brow + 0.34 * forehead_room
        self.z_chin = z_crown - 0.84 * head_span
        self.z_nape = self.z_neck + 0.14 * head_span

        if l_arm is not None and r_arm is not None:
            self.shoulder_z = 0.5 * (l_arm.z + r_arm.z)
            self.shoulder_half_w = max(self.rx * 0.92, 0.5 * abs((l_arm - r_arm).dot(self.left)))
        else:
            self.shoulder_z = self.z_neck - 0.22 * head_span
            self.shoulder_half_w = self.rx * 1.15

        self.chest_z = spine2.z if spine2 is not None else (self.shoulder_z - 0.40 * head_span)
        # Body length unit for natural garment-proportioned hair lengths
        self.torso_span = max(head_span * 1.15, self.shoulder_z - (z_min_all + 0.48 * self.char_height))

    def to_head(self, p_w: Vector) -> Tuple[float, float, float]:
        d = p_w - self.center
        return (d.dot(self.left), d.dot(self.fwd), d.dot(self.up))

    def from_head(self, u: float, v: float, w: float) -> Vector:
        return self.center + self.left * u + self.fwd * v + self.up * w

    def hairline_z_at_azimuth(self, theta: float) -> float:
        """Anatomical hairline Z height as a smooth function of azimuth `theta`:
          theta = 0      -> center forehead (straight ahead along +fwd)
          theta = +-pi/2 -> temple / directly above ear
          theta = +-pi   -> center back nape (along -fwd)
        """
        a = abs(math.atan2(math.sin(theta), math.cos(theta)))  # [0, pi]
        # Key landmarks:
        # 0.00 * pi (center front): z_hairline_front (subtle soft widow's peak dip)
        # 0.22 * pi (forehead corner): slightly higher rounded arch
        # 0.40 * pi (temple in front of ear): drops gently toward brow/eye level
        # 0.54 * pi (over ear arch): rises slightly to clear ear top cleanly!
        # 0.72 * pi (behind ear): drops smoothly behind ear mastoid
        # 1.00 * pi (center nape): z_nape
        zf = self.z_hairline_front
        f_room = max(0.015, self.z_crown - self.z_brow)
        # Lush anatomical hairline hugging cleanly over temples, ear roots & nape (no bald side undercut!)
        knots_a = (0.00, 0.16 * math.pi, 0.29 * math.pi, 0.42 * math.pi, 0.55 * math.pi, 0.69 * math.pi, 1.00 * math.pi)
        knots_z = (
            zf - 0.05 * f_room,                                # delicate soft front widow's peak
            zf + 0.02 * f_room,                                # rounded forehead arch
            self.z_brow - 0.04 * f_room,                       # soft temple corner (well beside eye!)
            self.z_eye - 0.16 * self.rz,                       # natural sideburn/temple in front of ear
            self.z_eye - 0.04 * self.rz,                       # hugs right along top ear attachment!
            self.z_nape + 0.14 * (self.z_eye - self.z_nape),   # full behind-ear mastoid sweep
            self.z_nape - 0.04 * self.rz,                      # low natural nape center
        )
        # Smooth Hermite interpolation across knots
        for i in range(len(knots_a) - 1):
            if a <= knots_a[i + 1]:
                t = (a - knots_a[i]) / max(1e-6, knots_a[i + 1] - knots_a[i])
                s = t * t * (3.0 - 2.0 * t)
                return knots_z[i] * (1.0 - s) + knots_z[i + 1] * s
        return knots_z[-1]

    def is_on_scalp(self, p_w: Vector, margin_z: float = 0.0) -> Tuple[bool, float]:
        """Return `(inside_scalp, soft_weight_0_1)` for world point `p_w`."""
        u, v, w = self.to_head(p_w)
        # Must sit near head (not raised arm/hand!)
        rn = math.sqrt((u / max(1e-4, self.rx * 1.28)) ** 2 + (v / max(1e-4, self.ry * 1.28)) ** 2)
        if rn > 1.22 or p_w.z < self.z_nape - 0.032 * self.head_scale:
            return False, 0.0
        # Exclude ONLY protruding outer ear pinna (never shave the flat temple above the ear!)
        r_lat = math.hypot(u, v)
        theta = math.atan2(u, v)
        if r_lat > 0.30 * self.rx:
            a = abs(theta)
            if 0.45 * math.pi <= a <= 0.65 * math.pi and p_w.z < self.z_eye + 0.05 * self.rz:
                if abs(u) > self.rx * 1.045:
                    return False, 0.0
        # Top cap near crown is always 100% scalp regardless of azimuth
        if p_w.z >= self.z_hairline_front + 0.16 * max(0.015, self.z_crown - self.z_brow):
            return True, 1.0
        hz = self.hairline_z_at_azimuth(theta) + margin_z
        feather = max(0.004, 0.010 * self.head_scale)
        t = (p_w.z - hz) / feather
        if t <= 0.0:
            return False, 0.0
        if t >= 1.0:
            return True, 1.0
        s = t * t * (3.0 - 2.0 * t)
        return True, s

    def sample_scalp_ray(self, direction: Vector) -> Optional[Tuple[Vector, Vector, Tuple[float, float]]]:
        """Ray-cast outward (or from far inward) from `self.center` along `direction` to hit the outer scalp surface."""
        d = direction.normalized()
        # Cast inward from outside the skull so we never hit interior mouth/eye-socket cavities!
        origin_out = self.center + d * (max(self.rx, self.ry, self.rz) * 2.2)
        hit, normal, fidx, _ = self.body_bvh.ray_cast(origin_out, -d, max(self.rx, self.ry, self.rz) * 2.0)
        if hit is None or fidx is None:
            return None
        # Ensure normal points outward from skull
        if normal.dot(d) < 0.0:
            normal = -normal
        uv = self.barycentric_uv(hit, fidx)
        return hit.copy(), normal.normalized(), uv

    def nearest_surface_uv(self, p_w: Vector) -> Tuple[Vector, Vector, Tuple[float, float]]:
        """Snap `p_w` to exact nearest point on `body` and return `(hit_w, normal_w, (u, v))`."""
        loc, normal, fidx, _ = self.body_bvh.find_nearest(p_w)
        if loc is None or fidx is None:
            return p_w.copy(), Vector((0.0, 0.0, 1.0)), (0.5, 0.5)
        uv = self.barycentric_uv(loc, fidx)
        return loc.copy(), normal.normalized(), uv

    def barycentric_uv(self, p_w: Vector, tri_idx: int) -> Tuple[float, float]:
        """Exact barycentric UV interpolation inside triangle `tri_idx` (seam-safe!)."""
        a, b, c = self.tri_verts[tri_idx]
        uv0, uv1, uv2 = self.tri_uvs[tri_idx]
        v0 = b - a
        v1 = c - a
        v2 = p_w - a
        d00 = v0.dot(v0)
        d01 = v0.dot(v1)
        d11 = v1.dot(v1)
        d20 = v2.dot(v0)
        d21 = v2.dot(v1)
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-12:
            return uv0
        bv = (d11 * d20 - d01 * d21) / denom
        bw = (d00 * d21 - d01 * d20) / denom
        bu = 1.0 - bv - bw
        # Clamp mild numerical overshoot
        bu = max(0.0, min(1.0, bu))
        bv = max(0.0, min(1.0, bv))
        bw = max(0.0, min(1.0, bw))
        s = bu + bv + bw
        if s > 1e-9:
            bu /= s; bv /= s; bw /= s
        return (
            bu * uv0[0] + bv * uv1[0] + bw * uv2[0],
            bu * uv0[1] + bv * uv1[1] + bw * uv2[1],
        )

    def push_outside_body(
        self,
        p_w: Vector,
        clearance: float,
        avoid_face: bool = True,
        side_sign: float = 0.0,
    ) -> Vector:
        """Push world point `p_w` cleanly outside `body` (+ garments) AND optionally keep side locks off the eyes/nose."""
        out = p_w.copy()
        # 1. Exact smooth cranium interior guard (prevents falling inside eye sockets / ear folds)
        u, v, w = self.to_head(out)
        if out.z > self.z_chin - 0.01 * self.head_scale:
            rx_c = self.rx + clearance * 0.90
            ry_c = self.ry + clearance * 0.90
            rz_c = self.rz + clearance * 0.85
            en = math.sqrt((u / rx_c) ** 2 + (v / ry_c) ** 2 + (w / rz_c) ** 2)
            if 1e-5 < en < 1.0:
                inv = 1.0 / en
                out = self.from_head(u * inv, v * inv, w * inv)
                u, v, w = self.to_head(out)

        # 2. Keep main side/back curtains from crossing across eyes, nose & mouth!
        if avoid_face and (self.z_chin - 0.02 * self.head_scale) <= out.z <= (self.z_hairline_front + 0.008 * self.head_scale):
            # Face window width narrows slightly near chin, widest around cheeks/eyes
            face_half_u = self.rx * 0.80
            if v > self.ry * 0.14 and abs(u) < face_half_u:
                sgn = side_sign if abs(side_sign) > 0.1 else (1.0 if u >= 0.0 else -1.0)
                push_t = min(1.0, (v - self.ry * 0.14) / max(1e-4, self.ry * 0.45))
                target_u = sgn * (face_half_u + clearance * 0.65)
                u_new = u + (target_u - u) * (0.65 + 0.35 * push_t)
                out = self.from_head(u_new, min(v, self.ry * 0.46), w)

        # 3. Teleport-proof BVH clearance push-out!
        #    NEVER trust `signed_d < 0` on distant single-sided garment backfaces (which caused 10cm neck->dress jumps!).
        hs = self.head_scale
        max_body_probe = max(clearance * 2.2, 0.026 * hs)
        max_garment_probe = max(clearance * 1.5, 0.015 * hs)
        spine_xy = Vector((self.center.x, self.center.y, out.z))
        rad_out = out - spine_xy
        rad_dir = rad_out.normalized() if rad_out.length > 1e-5 else -self.fwd

        for _ in range(2):
            loc, no, _, dist = self.body_bvh.find_nearest(out)
            if loc is not None and dist <= max_body_probe:
                diff = out - loc
                signed_d = diff.dot(no)
                if dist < clearance or (signed_d < clearance and no.dot(rad_dir) > -0.35):
                    push_dir = no if (no.length > 1e-6 and no.dot(rad_dir) > -0.35) else rad_dir
                    cand = loc + push_dir * clearance
                    if (cand - out).length <= max_body_probe * 1.15:
                        out = cand
            # Extra garment check ONLY strictly close to surface along outward radial direction
            if self.drape_bvh is not self.body_bvh and out.z <= self.z_neck + 0.01 * hs:
                loc_g, no_g, _, dist_g = self.drape_bvh.find_nearest(out)
                if loc_g is not None and dist_g < min(clearance, max_garment_probe):
                    diff_g = out - loc_g
                    push_g = diff_g.normalized() if diff_g.length > 1e-5 else rad_dir
                    if push_g.dot(rad_dir) < 0.0:
                        push_g = no_g if (no_g.length > 1e-6 and no_g.dot(rad_dir) > 0.1) else rad_dir
                    cand_g = loc_g + push_g * clearance
                    if (cand_g - out).length <= max_garment_probe:
                        out = cand_g
        return out


def paint_scalp_vertex_group(body: bpy.types.Object, anatomy: _HeadAnatomy) -> int:
    """Create/refresh `NC_Hair_Scalp` vertex group on `body` (1.0 on scalp, 0.0 on face/ears/body)."""
    vg = body.vertex_groups.get(HAIRGROOM_SCALP_VG)
    if vg is None:
        vg = body.vertex_groups.new(name=HAIRGROOM_SCALP_VG)
    mw = body.matrix_world
    n_pos = 0
    for v in body.data.vertices:
        pw = mw @ v.co
        inside, w = anatomy.is_on_scalp(pw)
        if inside and w > 0.01:
            vg.add([v.index], float(w), "REPLACE")
            n_pos += 1
        else:
            try:
                vg.remove([v.index])
            except RuntimeError:
                pass
    return n_pos


# ---------------------------------------------------------------------------
# Stratified Blue-Noise Scalp Root Sampler (Zero Bald Gaps, Crisp Part Line!)
# ---------------------------------------------------------------------------
def _sample_scalp_roots(
    anatomy: _HeadAnatomy,
    n_target: int,
    part_style: str = "CENTER",
    seed: int = 42,
    extra_part_density: bool = True,
    extra_hairline_density: bool = True,
) -> List[Tuple[Vector, Vector, Tuple[float, float], float, float, float]]:
    """Sample well-distributed scalp roots over the exact anatomical scalp dome.

    Returns list of `(root_w, normal_w, uv, theta, elev_0_1, side_sign)` where:
      - `theta` in [-pi, pi]: 0 = front forehead, +-pi = back nape, +pi/2 = left, -pi/2 = right
      - `elev_0_1` in [0, 1]: 0 = right on hairline edge, 1 = top crown/part line
      - `side_sign` in {-1.0, +1.0}: which side of the part line this root belongs to (+1 = left, -1 = right)
    """
    rng = np.random.default_rng(seed)
    part_u_offset = 0.0
    if part_style == "LEFT":
        part_u_offset = 0.30 * anatomy.rx
    elif part_style == "RIGHT":
        part_u_offset = -0.30 * anatomy.rx

    roots: List[Tuple[Vector, Vector, Tuple[float, float], float, float, float]] = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))

    def _try_add(d_vec: Vector, force_side: Optional[float] = None, elev_bias: Optional[float] = None):
        hit_res = anatomy.sample_scalp_ray(d_vec)
        if hit_res is None:
            return False
        hw, nw, uv = hit_res
        inside, sw = anatomy.is_on_scalp(hw, margin_z=0.0015 * anatomy.head_scale)
        if not inside or sw < 0.25:
            return False
        u, v, w = anatomy.to_head(hw)
        theta = math.atan2(u, v)
        hz = anatomy.hairline_z_at_azimuth(theta)
        elev = max(0.0, min(1.0, (hw.z - hz) / max(0.015, anatomy.z_crown - hz)))
        if elev_bias is not None:
            elev = elev_bias
        if force_side is not None:
            sgn = force_side
        elif part_style == "NONE":
            sgn = 1.0 if u >= 0.0 else -1.0
        else:
            # Part line curves gracefully from front hairline back to rear crown
            du = u - part_u_offset * max(0.0, min(1.0, (v / max(1e-4, anatomy.ry)) + 0.55))
            sgn = 1.0 if du >= 0.0 else -1.0
        roots.append((hw, nw, uv, theta, elev, sgn))
        return True

    # 1. Golden-spiral Fibonacci upper sphere distribution (even blue-noise coverage, zero pole clumping!)
    n_fib = int(n_target * 1.95)
    for i in range(n_fib):
        if len(roots) >= n_target:
            break
        # Cover z from -0.68 (nape) up to +1.0 (crown)
        fz = 1.0 - (i + 0.5) / n_fib * 1.68
        r_xy = math.sqrt(max(0.0, 1.0 - fz * fz))
        ang = i * golden_angle + float(rng.uniform(-0.08, 0.08))
        fu = r_xy * math.sin(ang)
        fv = r_xy * math.cos(ang)
        fz_j = fz + float(rng.uniform(-0.025, 0.025))
        d_vec = anatomy.left * fu + anatomy.fwd * fv + anatomy.up * fz_j
        if d_vec.length < 1e-4:
            continue
        _try_add(d_vec)

    # 2. Extra lush twin rows kissing BOTH sides of the part line (eliminates bald crown part stripe!)
    if extra_part_density and part_style != "NONE":
        n_part_pairs = max(24, int(n_target * 0.14))
        for i in range(n_part_pairs):
            tv = i / max(1, n_part_pairs - 1)
            # Run from front hairline (v = +0.86*ry) past crown to rear vortex (v = -0.52*ry)
            fv = (0.86 - 1.38 * tv) * anatomy.ry
            fade_u = max(0.0, min(1.0, (fv / max(1e-4, anatomy.ry)) + 0.55))
            pu = part_u_offset * fade_u
            for sgn in (-1.0, 1.0):
                # Tight 2.2mm + 5.5mm double kiss along part crease for razor-natural scalp parting!
                off = sgn * (0.0022 + 0.0038 * (i % 2)) * anatomy.head_scale
                p_tgt = anatomy.from_head(pu + off, fv, anatomy.rz * 1.15)
                d_vec = p_tgt - anatomy.center
                _try_add(d_vec, force_side=sgn)

    # 3. Extra hairline perimeter ring (soft continuous forehead, temple, over-ear & nape rim!)
    if extra_hairline_density:
        n_rim = max(36, int(n_target * 0.16))
        for i in range(n_rim):
            theta = -math.pi + (2.0 * math.pi) * (i + float(rng.uniform(0.15, 0.85))) / n_rim
            hz = anatomy.hairline_z_at_azimuth(theta) + (0.0045 + 0.004 * (i % 2)) * anatomy.head_scale
            w_loc = hz - anatomy.center.z
            r_h = math.sqrt(max(0.08, 1.0 - min(0.92, (w_loc / max(1e-4, anatomy.rz)) ** 2)))
            u_loc = r_h * anatomy.rx * math.sin(theta)
            v_loc = r_h * anatomy.ry * math.cos(theta)
            d_vec = anatomy.left * u_loc + anatomy.fwd * v_loc + anatomy.up * w_loc
            _try_add(d_vec)

        # 3b. Dedicated temple & over-ear fill fan (3 staggered rows on both sides bypassing outer ear shadow!)
        hs = anatomy.head_scale
        for sgn in (-1.0, 1.0):
            for row_i, z_frac in enumerate((0.08, 0.36, 0.68)):
                for j in range(9):
                    tj = (j + 0.5) / 9.0
                    theta = sgn * (0.31 + 0.42 * tj) * math.pi
                    hz = anatomy.hairline_z_at_azimuth(theta) + 0.002 * hs
                    z_top_band = anatomy.z_brow + 0.022 * hs
                    z_tgt = hz + z_frac * max(0.014 * hs, z_top_band - hz)
                    w_loc = z_tgt - anatomy.center.z
                    r_h = math.sqrt(max(0.10, 1.0 - min(0.90, (w_loc / max(1e-4, anatomy.rz)) ** 2)))
                    # Place probe just inside skull width so nearest_surface hits flat temple, NOT outer ear pinna!
                    p_probe = anatomy.from_head(
                        r_h * anatomy.rx * 0.96 * math.sin(theta),
                        r_h * anatomy.ry * 0.96 * math.cos(theta),
                        w_loc,
                    )
                    hw, nw, uv = anatomy.nearest_surface_uv(p_probe)
                    uh, vh, wh = anatomy.to_head(hw)
                    # Reject if snapped onto protruding outer ear tip
                    if abs(uh) > anatomy.rx * 1.035 and hw.z < anatomy.z_eye + 0.05 * anatomy.rz:
                        continue
                    # Ensure normal points outward from skull center
                    d_out = hw - anatomy.center
                    if d_out.length > 1e-5 and nw.dot(d_out) < 0.0:
                        nw = -nw
                    elev = max(0.0, min(1.0, (hw.z - hz) / max(0.015, anatomy.z_crown - hz)))
                    roots.append((hw, nw.normalized(), uv, theta, elev, sgn))

    # 4. Spatial dedup so no two guides sit on top of each other (< min_gap)
    min_gap = 0.0030 * anatomy.head_scale
    min_gap2 = min_gap * min_gap
    kept: List[Tuple[Vector, Vector, Tuple[float, float], float, float, float]] = []
    # Keep part-line & hairline roots high priority by iterating from end? No, shuffle lightly after keeping part pairs
    for item in roots:
        p = item[0]
        too_close = False
        for k in kept:
            if (p - k[0]).length_squared < min_gap2 and item[5] == k[5]:
                too_close = True
                break
        if not too_close:
            kept.append(item)
    return kept


# ---------------------------------------------------------------------------
# Polyline Resampling, Arc-Length Restoration & Smooth Polishing
# ---------------------------------------------------------------------------
def _restore_arc_length(pts: List[Vector], target_len: float) -> List[Vector]:
    """Re-space points smoothly from pinned `pts[0]` to exact `target_len`."""
    if len(pts) < 2:
        return pts
    out = [pts[0].copy()]
    seg = target_len / (len(pts) - 1)
    for i in range(1, len(pts)):
        d = pts[i] - out[-1]
        dl = d.length
        if dl < 1e-7:
            d = (out[-1] - out[-2]) if len(out) >= 2 else Vector((0.0, 0.0, -1.0))
            dl = max(1e-7, d.length)
        out.append(out[-1] + d * (seg / dl))
    return out


def _smooth_polyline(pts: List[Vector], passes: int = 2, weight: float = 0.30, lock_tip: bool = False) -> List[Vector]:
    out = [p.copy() for p in pts]
    n = len(out)
    if n < 3:
        return out
    for _ in range(passes):
        nxt = [out[0].copy()]
        for i in range(1, n - 1):
            # Protect root tangent stiffness near index 1 so root lift stays lush
            w_i = weight * (0.45 if i == 1 else 1.0)
            avg = 0.5 * (out[i - 1] + out[i + 1])
            nxt.append(out[i].lerp(avg, w_i))
        nxt.append(out[-1].copy() if lock_tip else out[-1].lerp(out[-2] + (out[-1] - out[-2]), 0.1))
        out = nxt
    return out


# ---------------------------------------------------------------------------
# Bangs / Fringe Guide Generator (Works cleanly on ALL presets!)
# ---------------------------------------------------------------------------
def _generate_bangs_guides(
    anatomy: _HeadAnatomy,
    bangs_style: str,
    part_style: str,
    length_scale: float,
    volume_scale: float,
    n_pts: int = 14,
    seed: int = 107,
) -> List[Tuple[List[Vector], Tuple[float, float]]]:
    """Generate soft, natural, eye-clearing front bangs/fringe guides."""
    if bangs_style == "NONE":
        return []
    rng = np.random.default_rng(seed)
    hs = anatomy.head_scale
    guides: List[Tuple[List[Vector], Tuple[float, float]]] = []

    f_room = max(0.015, anatomy.z_crown - anatomy.z_brow)
    # Two soft depth rows along forehead hairline for authentic layered fringe volume
    if bangs_style == "CURTAIN":
        # Swooping parted curtain bangs framing eyes & curving outward along cheekbones!
        n_per_side = 18
        for sgn in (-1.0, 1.0):
            for i in range(n_per_side):
                t_idx = i / max(1, n_per_side - 1)  # 0 = near center part, 1 = temple side
                row = i % 2
                theta = sgn * (0.04 + 0.34 * t_idx) * math.pi + float(rng.uniform(-0.02, 0.02))
                hz = anatomy.hairline_z_at_azimuth(theta) + (0.004 + 0.013 * row) * hs
                w_loc = hz - anatomy.center.z
                r_h = math.sqrt(max(0.08, 1.0 - min(0.92, (w_loc / max(1e-4, anatomy.rz)) ** 2)))
                d_vec = (
                    anatomy.left * (r_h * anatomy.rx * math.sin(theta))
                    + anatomy.fwd * (r_h * anatomy.ry * math.cos(theta))
                    + anatomy.up * w_loc
                )
                hit = anatomy.sample_scalp_ray(d_vec)
                if hit is None:
                    continue
                rw, nw, uv = hit
                # Longer toward cheeks/temples, shorter near center part -> iconic Pixar curtain arch!
                base_len = (0.068 + 0.062 * (t_idx ** 0.85) + 0.010 * row) * hs * (0.72 + 0.28 * length_scale)
                base_len *= float(rng.uniform(0.91, 1.09))
                ds = base_len / (n_pts - 1)
                pts = [rw.copy()]
                p = rw.copy()
                # Subtle lift outward then graceful arc sideways around eyebrow & cheekbone!
                lift = (0.010 + 0.007 * row) * hs * volume_scale
                swoop = (0.58 + 0.32 * (1.0 - t_idx)) * sgn
                for k in range(1, n_pts):
                    tk = k / (n_pts - 1)
                    # Outward forehead cushion peaks near tk=0.25 then hugs lightly past cheekbone
                    out_w = (1.0 - tk) ** 1.6 * 0.55 * volume_scale
                    lat_w = swoop * (0.85 * math.sin(tk * math.pi * 0.78) + 0.22 * (1.0 - tk))
                    # Gentle feather-back around temple near tips (tk > 0.55)
                    back_w = -0.35 * max(0.0, tk - 0.35) - 0.28 * t_idx * tk
                    down_w = -(0.42 + 0.88 * (tk ** 0.75))
                    dir_v = (
                        anatomy.left * lat_w
                        + anatomy.fwd * (out_w + back_w)
                        + anatomy.up * down_w
                    ).normalized()
                    p = p + dir_v * ds
                    pad = (0.0045 + 0.0065 * row + lift * math.sin(tk * math.pi * 0.7)) * (0.35 + 0.65 * tk)
                    # Keep center of eyes clear (push curtain outside eye core!)
                    u_p, v_p, w_p = anatomy.to_head(p)
                    if p.z < anatomy.z_brow + 0.004 * hs and abs(u_p) < anatomy.rx * (0.48 + 0.28 * t_idx):
                        u_tgt = sgn * anatomy.rx * (0.52 + 0.32 * t_idx)
                        u_p = u_p + (u_tgt - u_p) * min(1.0, tk * 1.4)
                        p = anatomy.from_head(u_p, v_p, w_p)
                    p = anatomy.push_outside_body(p, pad, avoid_face=False)
                    pts.append(p)
                pts = _smooth_polyline(pts, passes=2, weight=0.28)
                pts = _restore_arc_length(pts, base_len)
                guides.append((pts, uv))

    elif bangs_style in ("WISPY", "FULL_STRAIGHT"):
        n_total = 24 if bangs_style == "WISPY" else 34
        spread = 0.29 if bangs_style == "WISPY" else 0.32
        for i in range(n_total):
            t_s = -1.0 + 2.0 * (i + float(rng.uniform(0.15, 0.85))) / n_total
            row = i % 2
            theta = t_s * spread * math.pi
            hz = anatomy.hairline_z_at_azimuth(theta) + (0.003 + 0.011 * row) * hs
            w_loc = hz - anatomy.center.z
            r_h = math.sqrt(max(0.08, 1.0 - min(0.92, (w_loc / max(1e-4, anatomy.rz)) ** 2)))
            d_vec = (
                anatomy.left * (r_h * anatomy.rx * math.sin(theta))
                + anatomy.fwd * (r_h * anatomy.ry * math.cos(theta))
                + anatomy.up * w_loc
            )
            hit = anatomy.sample_scalp_ray(d_vec)
            if hit is None:
                continue
            rw, nw, uv = hit
            # Stop right at/just above eyebrows in center, gracefully curving longer at temples!
            drop_to_brow = max(0.018 * hs, rw.z - (anatomy.z_brow - (0.002 if bangs_style == "FULL_STRAIGHT" else -0.003) * hs))
            side_ext = (0.026 * (t_s ** 2) + 0.010 * row) * hs
            base_len = (drop_to_brow * 1.18 + side_ext) * (0.85 + 0.15 * length_scale)
            if bangs_style == "WISPY":
                base_len *= float(rng.uniform(0.76, 1.08))
            else:
                base_len *= float(rng.uniform(0.95, 1.04))
            ds = base_len / (n_pts - 1)
            pts = [rw.copy()]
            p = rw.copy()
            # Natural rounded dome puff over forehead curving subtly inward at tip
            clump_sway = math.sin(t_s * math.pi * 4.0) * (0.14 if bangs_style == "WISPY" else 0.04)
            for k in range(1, n_pts):
                tk = k / (n_pts - 1)
                fwd_curve = (0.58 * (1.0 - tk * 1.45)) * volume_scale
                lat_curve = t_s * 0.24 * (0.4 + 0.6 * tk) + clump_sway * tk
                down_curve = -(0.55 + 0.72 * tk)
                dir_v = (
                    anatomy.left * lat_curve
                    + anatomy.fwd * fwd_curve
                    + anatomy.up * down_curve
                ).normalized()
                p = p + dir_v * ds
                pad = (0.0055 + 0.0055 * row + 0.006 * math.sin(tk * math.pi) * volume_scale) * hs
                p = anatomy.push_outside_body(p, pad, avoid_face=False)
                pts.append(p)
            pts = _smooth_polyline(pts, passes=2, weight=0.25)
            pts = _restore_arc_length(pts, base_len)
            guides.append((pts, uv))

    elif bangs_style == "SIDE_SWEPT":
        sweep_dir = -1.0 if part_style == "LEFT" else 1.0
        n_total = 28
        for i in range(n_total):
            t_idx = i / max(1, n_total - 1)  # 0 = part origin side, 1 = destination temple side
            row = i % 2
            theta = (-sweep_dir * 0.22 + sweep_dir * 0.54 * t_idx) * math.pi
            hz = anatomy.hairline_z_at_azimuth(theta) + (0.003 + 0.012 * row) * hs
            w_loc = hz - anatomy.center.z
            r_h = math.sqrt(max(0.08, 1.0 - min(0.92, (w_loc / max(1e-4, anatomy.rz)) ** 2)))
            d_vec = (
                anatomy.left * (r_h * anatomy.rx * math.sin(theta))
                + anatomy.fwd * (r_h * anatomy.ry * math.cos(theta))
                + anatomy.up * w_loc
            )
            hit = anatomy.sample_scalp_ray(d_vec)
            if hit is None:
                continue
            rw, nw, uv = hit
            base_len = (0.056 + 0.068 * t_idx + 0.009 * row) * hs * (0.78 + 0.22 * length_scale)
            base_len *= float(rng.uniform(0.92, 1.07))
            ds = base_len / (n_pts - 1)
            pts = [rw.copy()]
            p = rw.copy()
            for k in range(1, n_pts):
                tk = k / (n_pts - 1)
                lat_w = sweep_dir * (0.72 * (1.0 - 0.35 * tk))
                fwd_w = (0.48 * (1.0 - tk * 1.5) - 0.25 * t_idx * tk) * volume_scale
                down_w = -(0.45 + 0.78 * tk)
                dir_v = (anatomy.left * lat_w + anatomy.fwd * fwd_w + anatomy.up * down_w).normalized()
                p = p + dir_v * ds
                pad = (0.006 + 0.006 * row + 0.006 * math.sin(tk * math.pi) * volume_scale) * hs
                p = anatomy.push_outside_body(p, pad, avoid_face=False)
                pts.append(p)
            pts = _smooth_polyline(pts, passes=2, weight=0.28)
            pts = _restore_arc_length(pts, base_len)
            guides.append((pts, uv))

    return guides


# ---------------------------------------------------------------------------
# 9 Sculpted Feature-Film Hairstyle Preset Guide Builders
# ---------------------------------------------------------------------------
def _build_flowing_preset_guides(
    anatomy: _HeadAnatomy,
    preset: str,
    part_style: str,
    length_scale: float,
    volume_scale: float,
    n_guides: int,
    n_pts: int,
    seed: int,
) -> List[Tuple[List[Vector], Tuple[float, float]]]:
    """Build sleek, salon-sculpted flowing hairstyles using geodesic-crown-then-gravity draping
    + smooth NON-CUMULATIVE coherent 3D Hollywood S-waves (zero lampshade flare, zero teleport spikes!)."""
    rng = np.random.default_rng(seed)
    hs = anatomy.head_scale
    roots = _sample_scalp_roots(anatomy, n_target=n_guides, part_style=part_style, seed=seed)
    guides: List[Tuple[List[Vector], Tuple[float, float]]] = []

    for idx, (rw, nw, uv, theta, elev, sgn) in enumerate(roots):
        a = abs(theta)  # 0 = front forehead, pi/2 = temple/ear, pi = back nape
        front_factor = max(0.0, math.cos(theta))
        back_factor = max(0.0, -math.cos(theta))
        side_factor = abs(math.sin(theta))

        # Salon-layered lengths (crown roots naturally travel over skull dome to meet feathered hemline!)
        if preset == "LONG_WAVY":
            hem_z = anatomy.chest_z - 0.055 * hs - (length_scale - 1.0) * 0.22 * hs
            layer_raise = (0.048 * front_factor + 0.018 * side_factor + 0.026 * elev * (0.4 + 0.6 * front_factor)) * hs
            base_len = max(0.11 * hs, (rw.z - (hem_z + layer_raise)) * 1.18 + 0.036 * hs * elev)
        elif preset == "LONG_STRAIGHT":
            hem_z = anatomy.chest_z - 0.068 * hs - (length_scale - 1.0) * 0.24 * hs
            layer_raise = (0.036 * front_factor + 0.010 * side_factor + 0.015 * elev * front_factor) * hs
            base_len = max(0.11 * hs, (rw.z - (hem_z + layer_raise)) * 1.12 + 0.028 * hs * elev)
        elif preset == "SHOULDER_BOB":
            hem_z = anatomy.shoulder_z + 0.028 * hs - (length_scale - 1.0) * 0.10 * hs
            layer_raise = (0.010 * front_factor + 0.012 * back_factor * (1.0 - elev)) * hs
            base_len = max(0.055 * hs, (rw.z - (hem_z + layer_raise)) * 1.12 + 0.024 * hs * elev)
        elif preset == "CURLY_VOLUMINOUS":
            hem_z = anatomy.shoulder_z - 0.042 * hs - (length_scale - 1.0) * 0.16 * hs
            layer_raise = (0.042 * front_factor + 0.024 * elev) * hs
            base_len = max(0.095 * hs, (rw.z - (hem_z + layer_raise)) * 1.24 + 0.038 * hs * elev)
        else:  # SHORT_PIXIE
            base_len = (0.028 + 0.048 * elev + 0.020 * front_factor - 0.012 * back_factor * (1.0 - elev)) * hs
            base_len *= (0.65 + 0.35 * length_scale)

        base_len *= float(rng.uniform(0.92, 1.08))
        ds = base_len / (n_pts - 1)

        # Sleek, realistic layered shell thickness over the skull (NO giant mushroom/lampshade helmet!)
        if preset == "CURLY_VOLUMINOUS":
            shell_pad = (0.0055 + 0.0185 * elev + 0.0055 * side_factor) * hs * volume_scale
        elif preset == "LONG_WAVY":
            shell_pad = (0.0040 + 0.0125 * elev + 0.0035 * side_factor) * hs * volume_scale
        elif preset == "SHOULDER_BOB":
            shell_pad = (0.0036 + 0.0105 * elev + 0.0030 * side_factor) * hs * volume_scale
        elif preset == "SHORT_PIXIE":
            shell_pad = (0.0030 + 0.0090 * elev) * hs * volume_scale
        else:  # LONG_STRAIGHT
            shell_pad = (0.0032 + 0.0088 * elev + 0.0022 * side_factor) * hs * volume_scale

        # Target azimuth angle along which this root drapes around the skull equator!
        # Parted crown roots slide gently sideways off the part line into side/back lanes (never flying horizontally!)
        if part_style == "NONE":
            target_theta = sgn * max(a, 0.58 * math.pi + 0.36 * math.pi * (1.0 - side_factor))
        else:
            # Front forehead roots gently sweep behind eye corner (min |theta| = 0.38*pi) to frame cheeks!
            min_lane = 0.38 * math.pi + 0.08 * math.pi * elev
            target_theta = sgn * max(a, min_lane) if a < 0.72 * math.pi else theta
            # Keep back roots evenly fanned (no weird split gap down the middle of the back!)
            if a >= 0.68 * math.pi:
                target_theta = theta

        # Ideal smooth skull-hugging curtain lane radius in XY at equator
        # (slightly wider on mid/lower LONG_WAVY & CURLY for soft feminine A-line movement, sleek at temple!)
        eq_rx = anatomy.rx + shell_pad + (0.005 if preset in ("LONG_WAVY", "CURLY_VOLUMINOUS") else 0.001) * hs
        eq_ry = anatomy.ry + shell_pad + (0.004 if preset in ("LONG_WAVY", "CURLY_VOLUMINOUS") else 0.001) * hs
        u_eq = eq_rx * math.sin(target_theta)
        v_eq = eq_ry * math.cos(target_theta)
        # Keep side curtains sitting softly beside the cheek/ear, cleanly showing side-profile cheek!
        if v_eq > anatomy.ry * 0.19:
            v_eq = anatomy.ry * 0.19
            u_eq = sgn * max(abs(u_eq), anatomy.rx * 0.90 + shell_pad * 0.85)

        # Back/side shoulder flare (very tasteful: +1.0..1.8cm at shoulder, tapering back slightly on straight/bob!)
        over_front_shoulder = (a < 0.34 * math.pi and elev < 0.45 and preset in ("LONG_WAVY", "LONG_STRAIGHT"))

        u0, v0, w0 = anatomy.to_head(rw)
        pts: List[Vector] = [rw.copy()]
        p = rw.copy()
        for k in range(1, n_pts):
            tk = k / (n_pts - 1)
            u_c, v_c, w_c = anatomy.to_head(p)

            # Soft gentle crown root lift (only first 15% of strand length!)
            root_lift = math.exp(-((tk / 0.14) ** 2)) * (0.20 + 0.24 * elev) * volume_scale
            if preset == "LONG_STRAIGHT":
                root_lift *= 0.72

            # While above the ear/skull equator (`p.z > z_eye`), glide gracefully toward `(u_eq, v_eq)`!
            above_eq = max(0.0, min(1.0, (p.z - (anatomy.z_eye - 0.02 * hs)) / max(0.02, anatomy.z_crown - anatomy.z_eye)))
            steer_u = (u_eq - u_c) * (6.5 * above_eq + 1.1 * (1.0 - above_eq))
            steer_v = (v_eq - v_c) * (6.5 * above_eq + 1.1 * (1.0 - above_eq))

            # Subtle natural lower-length silhouette shaping
            if preset == "SHOULDER_BOB" and tk > 0.52:
                # Chic inward J-curl hugging gently toward jawline/neck!
                tuck = ((tk - 0.52) / 0.48) ** 1.4
                steer_u -= sgn * 0.48 * tuck * (0.4 + 0.6 * side_factor)
                steer_v += 0.32 * tuck * back_factor
            elif preset == "LONG_STRAIGHT" and tk > 0.76:
                tuck = ((tk - 0.76) / 0.24) ** 1.4
                steer_u -= sgn * 0.14 * tuck
                steer_v += 0.10 * tuck * back_factor
            elif preset == "LONG_WAVY" and tk > 0.35:
                # Subtle soft A-line cascade flow (gentle feminine fullness near shoulder/chest, never lampshade!)
                flare = math.sin(((tk - 0.35) / 0.65) * math.pi * 0.82)
                steer_u += sgn * 0.14 * side_factor * flare * volume_scale
                steer_v -= 0.14 * (0.35 + 0.65 * back_factor) * flare * volume_scale
            elif preset == "CURLY_VOLUMINOUS" and tk > 0.24:
                flare = math.sin(((tk - 0.24) / 0.76) * math.pi * 0.85)
                steer_u += sgn * 0.28 * side_factor * flare * volume_scale
                steer_v -= 0.24 * (0.3 + 0.7 * back_factor) * flare * volume_scale
            elif preset == "SHORT_PIXIE":
                if front_factor > 0.35 and elev > 0.42:
                    steer_v += 0.38 * (1.0 - tk * 0.4)
                    steer_u += sgn * 0.28
                elif back_factor > 0.35:
                    steer_v += 0.30 * tk

            if over_front_shoulder and tk > 0.45:
                steer_v += 0.22 * (tk - 0.45)

            # Gravity dominates smoothly once off the flat top of the crown!
            down_w = 0.28 + 1.18 * (1.0 - 0.62 * above_eq * elev)
            if preset == "SHORT_PIXIE":
                down_w *= 0.85

            dir_v = (
                nw * root_lift
                + anatomy.left * max(-0.95, min(0.95, steer_u))
                + anatomy.fwd * max(-0.95, min(0.95, steer_v))
                - anatomy.up * down_w
            )
            if dir_v.length < 1e-6:
                dir_v = -anatomy.up
            dir_v.normalize()
            p_prev = p
            p = p + dir_v * ds

            # Smooth teleport-proof clearance over skull, cheeks, neck, shoulders & dress
            cur_pad = shell_pad * min(1.0, tk / 0.26) + 0.0020 * hs
            p = anatomy.push_outside_body(p, cur_pad, avoid_face=(preset != "SHORT_PIXIE" or front_factor < 0.6), side_sign=sgn)
            step_v = p - p_prev
            if step_v.length > ds * 1.38:
                p = p_prev + step_v.normalized() * (ds * 1.38)
            pts.append(p)

        pts = _smooth_polyline(pts, passes=3, weight=0.34)
        pts = _restore_arc_length(pts, base_len)

        # Apply smooth NON-CUMULATIVE coherent Hollywood S-waves AFTER smooth drape (distinct from LONG_STRAIGHT!)
        if preset == "LONG_WAVY":
            # Spatially coherent soft romantic Rapunzel wave bands flowing together smoothly
            w_ph = math.cos(theta * 2.0) * 0.95 + float(rng.uniform(-0.28, 0.28))
            w_ph_f = elev * 1.4 + float(rng.uniform(-0.25, 0.25))
            out_dir = (anatomy.left * math.sin(target_theta) + anatomy.fwd * math.cos(target_theta))
            if out_dir.length < 1e-5:
                out_dir = -anatomy.fwd
            out_dir.normalize()
            tan_dir = anatomy.up.cross(out_dir).normalized()
            for k in range(1, n_pts):
                tk = k / (n_pts - 1)
                if tk <= 0.18:
                    continue
                env = ((tk - 0.18) / 0.82) ** 1.05
                # Lush smooth Hollywood S-waves peaking along cheek->chest (~1.8-2.2cm ripple!)
                amp_rad = 0.0195 * hs * env * (0.78 + 0.35 * volume_scale)
                amp_tan = 0.0170 * hs * env * (0.78 + 0.35 * volume_scale)
                rad_wave = (0.5 + 0.5 * math.sin(tk * math.pi * 4.4 + w_ph)) * amp_rad
                tan_wave = math.sin(tk * math.pi * 4.4 + w_ph_f + 0.85) * amp_tan
                pts[k] = pts[k] + out_dir * rad_wave + tan_dir * tan_wave
            pts = _smooth_polyline(pts, passes=1, weight=0.18)
        elif preset == "CURLY_VOLUMINOUS":
            w_ph = theta * 3.2 + float(rng.uniform(-0.45, 0.45))
            for k in range(1, n_pts):
                tk = k / (n_pts - 1)
                if tk <= 0.16:
                    continue
                env = ((tk - 0.16) / 0.84) ** 0.90
                amp = 0.0110 * hs * env * (0.8 + 0.3 * volume_scale)
                ang_h = tk * math.pi * 5.2 + w_ph
                pts[k] = pts[k] + anatomy.left * (math.cos(ang_h) * amp) + anatomy.fwd * (math.sin(ang_h) * amp)

        # Final clamped skin-clearance pass (guarantees max_seg <= 1.38*ds and 0.00mm teleport spikes!)
        for k in range(1, len(pts)):
            tk = k / (n_pts - 1)
            min_p = (0.0026 + 0.004 * min(1.0, tk / 0.25)) * hs
            cand = anatomy.push_outside_body(pts[k], min_p, avoid_face=False)
            dv = cand - pts[k - 1]
            if dv.length > ds * 1.40:
                cand = pts[k - 1] + dv.normalized() * (ds * 1.40)
            pts[k] = cand
        guides.append((pts, uv))

    return guides


def _build_gathered_preset_guides(
    anatomy: _HeadAnatomy,
    preset: str,
    part_style: str,
    length_scale: float,
    volume_scale: float,
    n_guides: int,
    n_pts: int,
    seed: int,
) -> Tuple[List[Tuple[List[Vector], Tuple[float, float]]], List[Tuple[Vector, Vector, float]]]:
    """Build gathered hairstyles (`HIGH_PONYTAIL`, `LOW_PONYTAIL`, `TWIN_TAILS`, `LONG_BRAID`).

    Returns `(guides, hair_ties)` where each hair_tie is `(center_w, axis_dir_w, radius)`.
    """
    rng = np.random.default_rng(seed)
    hs = anatomy.head_scale
    eff_part = "CENTER" if preset == "TWIN_TAILS" else part_style
    roots = _sample_scalp_roots(anatomy, n_target=n_guides, part_style=eff_part, seed=seed)
    guides: List[Tuple[List[Vector], Tuple[float, float]]] = []
    ties: List[Tuple[Vector, Vector, float]] = []

    if preset == "HIGH_PONYTAIL":
        tie_w = anatomy.from_head(0.0, -anatomy.ry * 0.94, anatomy.rz * 0.64)
        tie_w = anatomy.push_outside_body(tie_w, 0.011 * hs, avoid_face=False)
        tie_r = 0.0145 * hs * (0.85 + 0.20 * volume_scale)
        tie_axis = (-anatomy.fwd * 0.82 + anatomy.up * 0.57).normalized()
        ties.append((tie_w, tie_axis, tie_r))
        tail_anchors = [(0.0, tie_w, tie_axis, tie_r)]
    elif preset == "LOW_PONYTAIL":
        tie_w = anatomy.from_head(0.0, -anatomy.ry * 0.98, anatomy.z_nape - anatomy.center.z + 0.016 * hs)
        tie_w = anatomy.push_outside_body(tie_w, 0.011 * hs, avoid_face=False)
        tie_r = 0.0150 * hs * (0.85 + 0.20 * volume_scale)
        tie_axis = (-anatomy.fwd * 0.72 - anatomy.up * 0.69).normalized()
        ties.append((tie_w, tie_axis, tie_r))
        tail_anchors = [(0.0, tie_w, tie_axis, tie_r)]
    elif preset == "TWIN_TAILS":
        tail_anchors = []
        for sgn in (-1.0, 1.0):
            tw = anatomy.from_head(sgn * anatomy.rx * 0.92, -anatomy.ry * 0.44, anatomy.rz * 0.38)
            tw = anatomy.push_outside_body(tw, 0.011 * hs, avoid_face=False)
            tr = 0.0128 * hs * (0.85 + 0.20 * volume_scale)
            ta = (anatomy.left * (sgn * 0.62) - anatomy.fwd * 0.40 + anatomy.up * 0.28).normalized()
            ties.append((tw, ta, tr))
            tail_anchors.append((sgn, tw, ta, tr))
    else:  # LONG_BRAID
        tie_w = anatomy.from_head(0.0, -anatomy.ry * 0.98, anatomy.z_nape - anatomy.center.z + 0.020 * hs)
        tie_w = anatomy.push_outside_body(tie_w, 0.012 * hs, avoid_face=False)
        tie_r = 0.0155 * hs * (0.85 + 0.18 * volume_scale)
        tie_axis = (-anatomy.fwd * 0.45 - anatomy.up * 0.89).normalized()
        ties.append((tie_w, tie_axis, tie_r))
        tail_anchors = [(0.0, tie_w, tie_axis, tie_r)]

    # Split guide points: more scalp wrap steps on low ties so forehead->nape segments stay short (<3.5cm) & smooth!
    is_low_preset = preset in ("LOW_PONYTAIL", "LONG_BRAID")
    k_tie = max(7 if is_low_preset else 5, int(round(n_pts * (0.42 if is_low_preset else 0.36))))
    n_tail = max(7, n_pts - k_tie + (2 if is_low_preset else 0))

    # Pre-assign 3 balanced plait bundles for LONG_BRAID
    braid_len = (0.31 * hs) * length_scale
    braid_end_tie_w = None

    for idx, (rw, nw, uv, theta, elev, sgn) in enumerate(roots):
        # Pick matching tie anchor
        if preset == "TWIN_TAILS":
            anc = tail_anchors[0] if sgn < 0.0 else tail_anchors[1]
        else:
            anc = tail_anchors[0]
        a_sgn, tie_c, tie_ax, tie_r = anc

        # Build orthonormal cross-section frame at tie
        ref = anatomy.up if abs(tie_ax.dot(anatomy.up)) < 0.9 else anatomy.left
        tb1 = tie_ax.cross(ref).normalized()
        tb2 = tie_ax.cross(tb1).normalized()

        # Assign radial slot inside the hair-tie disk (smoothly preserving scalp side so strands NEVER cross through skull!)
        u_r, v_r, w_r = anatomy.to_head(rw)
        rel_tie = rw - tie_c
        ang_slot = math.atan2(rel_tie.dot(tb2), rel_tie.dot(tb1))
        rad_frac = math.sqrt(float(rng.uniform(0.06, 0.92)))
        tie_pt = tie_c + (tb1 * math.cos(ang_slot) + tb2 * math.sin(ang_slot)) * (tie_r * 0.84 * rad_frac)

        # --- Segment 1: Sleek spherical geodesic wrap over the scalp from `rw` -> `tie_pt` ---
        #     (Routes cleanly OVER/BEHIND ears so LOW_PONYTAIL & LONG_BRAID NEVER loop under the jaw!)
        d_start = (rw - anatomy.center).normalized()
        d_end = (tie_pt - anatomy.center).normalized()
        is_low_tie = preset in ("LOW_PONYTAIL", "LONG_BRAID")
        wrap_pts: List[Vector] = [rw.copy()]
        for k in range(1, k_tie + 1):
            tk = k / k_tie
            dot_se = max(-0.999, min(0.999, d_start.dot(d_end)))
            omega = math.acos(dot_se)
            if omega > 1e-4:
                dk = (d_start * math.sin((1.0 - tk) * omega) + d_end * math.sin(tk * omega)) / math.sin(omega)
            else:
                dk = d_start.lerp(d_end, tk).normalized()
            # Keep front/temple/behind-ear strands riding sleekly above/around ear & jaw on low ties!
            if is_low_tie and tk < 0.84 and abs(theta) < 0.86 * math.pi:
                ear_lift = math.sin(tk * math.pi) * (0.46 + 0.24 * max(0.0, math.cos(theta)))
                dk = (dk + anatomy.up * ear_lift + anatomy.left * (sgn * 0.16 * math.sin(tk * math.pi))).normalized()
            hit = anatomy.sample_scalp_ray(dk)
            base_p = hit[0] if hit is not None else (anatomy.center + dk * anatomy.r_avg)
            # Soft crown lift near root for natural volume
            wrap_pad = (0.0038 + 0.0058 * math.sin(tk * math.pi) * (0.5 + 0.5 * elev) * volume_scale) * hs
            pk = base_p + dk * wrap_pad
            if is_low_tie and tk < 0.72 and abs(theta) < 0.82 * math.pi:
                # Never allow a side wrap segment to dip below nape/ear-lobe under the chin!
                min_wrap_z = anatomy.z_nape + (anatomy.z_eye - anatomy.z_nape) * (0.45 * (1.0 - tk / 0.72))
                if pk.z < min_wrap_z:
                    pk.z = min_wrap_z
            if tk > 0.62:
                bt = ((tk - 0.62) / 0.38) ** 1.6
                pk = pk.lerp(tie_pt, bt)
            pk = anatomy.push_outside_body(pk, 0.0026 * hs, avoid_face=False)
            wrap_pts.append(pk)

        # --- Segment 2: Lush cascading tail (or intertwined 3-strand braid!) ---
        tail_pts: List[Vector] = []
        if preset == "LONG_BRAID":
            strand_id = idx % 3  # 0, 1, 2 -> authentic 3-strand overlapping figure-8 braid!
            phase0 = strand_id * (2.0 * math.pi / 3.0)
            local_r_jit = float(rng.uniform(0.0, 0.0042)) * hs * volume_scale
            local_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            n_plaits = 6.2 * (0.75 + 0.25 * length_scale)
            this_len = braid_len * float(rng.uniform(0.94, 1.06))
            for k in range(1, n_tail):
                tk = k / max(1, n_tail - 1)
                # Spine hangs smoothly down behind back
                back_off = (0.018 + 0.022 * math.sin(tk * math.pi * 0.75)) * hs
                spine_p = tie_c - anatomy.fwd * (back_off * min(1.0, tk * 3.0)) - anatomy.up * (this_len * tk)
                spine_p = anatomy.push_outside_body(spine_p, 0.016 * hs, avoid_face=False)
                if tk <= 0.84:
                    # True 3-strand over-under figure-8 curve (tapers gently toward bottom hair tie!)
                    tb = tk / 0.84
                    taper = (1.0 - 0.36 * tb) * (0.85 + 0.25 * volume_scale)
                    braid_w = 0.0165 * hs * taper
                    braid_d = 0.0095 * hs * taper
                    ang = tb * n_plaits * math.pi + phase0
                    bx = math.sin(ang) * braid_w
                    by = math.sin(2.0 * ang) * braid_d
                    sub_r = (0.0055 * taper * hs) + local_r_jit * 0.45
                    ox = bx + math.cos(local_ang + ang * 0.5) * sub_r
                    oy = by + math.sin(local_ang + ang * 0.5) * sub_r
                    pk = spine_p + anatomy.left * ox - anatomy.fwd * oy
                    if idx == 0 and abs(tk - 0.84) < (1.0 / max(1, n_tail)):
                        braid_end_tie_w = spine_p.copy()
                else:
                    # Soft flared tasseled tip below bottom hair tie!
                    tf = (tk - 0.84) / 0.16
                    flare = (0.005 + 0.016 * (tf ** 0.85)) * hs * volume_scale
                    pk = spine_p + anatomy.left * (math.cos(local_ang + phase0) * flare) - anatomy.fwd * (math.sin(local_ang + phase0) * flare * 0.85)
                pk = anatomy.push_outside_body(pk, 0.004 * hs, avoid_face=False)
                tail_pts.append(pk)
        else:
            # High Ponytail / Low Ponytail / Twin-Tails: bouncy arch -> lush mid bloom -> tapered wavy tip!
            if preset == "HIGH_PONYTAIL":
                tail_len = (0.31 + 0.045 * (1.0 - rad_frac)) * hs * length_scale * float(rng.uniform(0.84, 1.12))
                max_bloom_r = 0.036 * hs * volume_scale
                arch_out = 0.088 * hs
            elif preset == "TWIN_TAILS":
                tail_len = (0.28 + 0.042 * (1.0 - rad_frac)) * hs * length_scale * float(rng.uniform(0.84, 1.12))
                max_bloom_r = 0.038 * hs * volume_scale
                arch_out = 0.068 * hs
            else:  # LOW_PONYTAIL
                tail_len = (0.28 + 0.040 * (1.0 - rad_frac)) * hs * length_scale * float(rng.uniform(0.86, 1.12))
                max_bloom_r = 0.026 * hs * volume_scale
                arch_out = 0.044 * hs

            radial_out = (tb1 * math.cos(ang_slot) + tb2 * math.sin(ang_slot)).normalized()
            horiz_ax = Vector((tie_ax.x, tie_ax.y, 0.0))
            if horiz_ax.length < 1e-4:
                horiz_ax = -anatomy.fwd
            horiz_ax.normalize()
            w_phase = math.sin(ang_slot) * 0.8 + float(rng.uniform(-0.35, 0.35))
            for k in range(1, n_tail):
                tk = k / max(1, n_tail - 1)
                # Graceful parabolic fountain spine (perky rise near tie -> silky gravity fall!)
                rise = (0.024 * hs if preset == "HIGH_PONYTAIL" else (0.012 * hs if preset == "TWIN_TAILS" else 0.0)) * math.sin(min(1.0, tk * 2.2) * math.pi)
                out_d = arch_out * (1.0 - math.exp(-tk * 3.6))
                drop_d = tail_len * (tk ** 1.18)
                spine_p = tie_c + horiz_ax * out_d + anatomy.up * (rise - drop_d)
                # Teardrop cross-section profile: tight at tie (0.0) -> lush round mid (0.42) -> soft tapered tip (1.0)!
                profile = (0.24 + 0.88 * math.sin((tk ** 0.72) * math.pi * 0.90)) * (1.0 - 0.42 * (tk ** 1.8))
                r_k = (tie_r * 0.72 * (1.0 - tk) + max_bloom_r * profile) * rad_frac
                # Coherent silky S-wave along the hanging tail!
                wave_e = max(0.0, (tk - 0.22) / 0.78) ** 1.15
                w_lat = math.sin(tk * math.pi * 2.8 + w_phase) * 0.011 * hs * wave_e * volume_scale
                w_fb = math.cos(tk * math.pi * 2.6 + w_phase) * 0.008 * hs * wave_e * volume_scale
                pk = spine_p + radial_out * r_k + anatomy.left * w_lat - anatomy.fwd * w_fb
                pk = anatomy.push_outside_body(pk, (0.004 + 0.006 * rad_frac) * hs, avoid_face=False)
                tail_pts.append(pk)

        full_pts = wrap_pts + tail_pts
        # Keep tie pinch crisp by smoothing wrap and tail softly with only 1 pass over tie
        full_pts = _smooth_polyline(full_pts, passes=1, weight=0.22)
        guides.append((full_pts, uv))

    # Add bottom hair tie on LONG_BRAID right above the tassel!
    if preset == "LONG_BRAID":
        if braid_end_tie_w is None:
            braid_end_tie_w = tie_w - anatomy.fwd * (0.025 * hs) - anatomy.up * (braid_len * 0.84)
            braid_end_tie_w = anatomy.push_outside_body(braid_end_tie_w, 0.012 * hs, avoid_face=False)
        ties.append((braid_end_tie_w, -anatomy.up, 0.0095 * hs))

    return guides, ties


# ---------------------------------------------------------------------------
# Matching Fabric Hair Tie / Scrunchy Accessory Builder
# ---------------------------------------------------------------------------
def _get_or_create_tie_material(color_rgb: Tuple[float, float, float] = (0.14, 0.11, 0.10)) -> bpy.types.Material:
    mat = bpy.data.materials.get(HAIRGROOM_TIE_MAT)
    if mat is None:
        mat = bpy.data.materials.new(HAIRGROOM_TIE_MAT)
    nt = mat.node_tree
    if nt is not None:
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (color_rgb[0], color_rgb[1], color_rgb[2], 1.0)
            bsdf.inputs["Roughness"].default_value = 0.58
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.65
    return mat


def _clear_hair_ties(owner_name: Optional[str] = None) -> None:
    for o in list(bpy.data.objects):
        if o.get(HAIRGROOM_TIES_TAG):
            if owner_name is None or o.get("nc_tie_owner") == owner_name:
                me = o.data if o.type == "MESH" else None
                bpy.data.objects.remove(o, do_unlink=True)
                if me is not None and me.users == 0:
                    bpy.data.meshes.remove(me)


def _create_hair_tie_objects(
    owner: bpy.types.Object,
    arm: Optional[bpy.types.Object],
    body: bpy.types.Object,
    ties: Sequence[Tuple[Vector, Vector, float]],
    col: bpy.types.Collection,
    tie_color: Tuple[float, float, float] = (0.15, 0.28, 0.18),
) -> List[bpy.types.Object]:
    """Create sleek rounded fabric hair-tie torus rings parented to the Head bone (or body)."""
    _clear_hair_ties(owner.name)
    created: List[bpy.types.Object] = []
    mat = _get_or_create_tie_material(tie_color)
    head_bone_name = None
    if arm is not None:
        for bn in ("Head", "head", "mixamorig:Head", "Bip01_Head", "CC_Base_Head"):
            if bn in arm.data.bones:
                head_bone_name = bn
                break

    for ti, (ctr_w, axis_w, maj_r) in enumerate(ties):
        min_r = max(0.0028, maj_r * 0.34)
        n_maj, n_min = 24, 12
        bm = bmesh.new()
        rings = []
        for i in range(n_maj):
            a = 2.0 * math.pi * i / n_maj
            # Subtle fabric scrunchy micro-ruffle for realistic studio detail!
            ruff = 1.0 + 0.09 * math.sin(a * 9.0)
            ca, sa = math.cos(a), math.sin(a)
            ring = []
            for j in range(n_min):
                b = 2.0 * math.pi * j / n_min
                r = maj_r + min_r * ruff * math.cos(b)
                z = min_r * ruff * math.sin(b)
                ring.append(bm.verts.new((r * ca, r * sa, z)))
            rings.append(ring)
        for i in range(n_maj):
            r0 = rings[i]
            r1 = rings[(i + 1) % n_maj]
            for j in range(n_min):
                jn = (j + 1) % n_min
                bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
        for f in bm.faces:
            f.smooth = True
        me = bpy.data.meshes.new(f"{owner.name}_Tie_{ti:02d}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        tobj = bpy.data.objects.new(f"{owner.name}_Tie_{ti:02d}", me)
        col.objects.link(tobj)
        rot_q = Vector((0.0, 0.0, 1.0)).rotation_difference(axis_w.normalized())
        mw_tie = Matrix.Translation(ctr_w) @ rot_q.to_matrix().to_4x4()
        if arm is not None and head_bone_name is not None:
            tobj.parent = arm
            tobj.parent_type = "BONE"
            tobj.parent_bone = head_bone_name
            hb = arm.data.bones[head_bone_name]
            bone_tip_mw = arm.matrix_world @ Matrix.Translation(hb.tail_local) @ hb.matrix_local.to_3x3().to_4x4()
            tobj.matrix_parent_inverse = bone_tip_mw.inverted()
            tobj.matrix_world = mw_tie
        else:
            tobj.parent = body
            tobj.matrix_parent_inverse = body.matrix_world.inverted()
            tobj.matrix_world = mw_tie
        tobj[HAIRGROOM_TIES_TAG] = True
        tobj["nc_tie_owner"] = owner.name
        created.append(tobj)
    return created


# ---------------------------------------------------------------------------
# BaseColor Texture Auto-Sampler (for Hair Cards -> Real Film Hair Curves)
# ---------------------------------------------------------------------------
def sample_mesh_hair_color(mesh_obj: Optional[bpy.types.Object]) -> Tuple[float, float, float]:
    """Sample representative linear RGB hair color from a hair-card mesh's BaseColor image texture or BSDF."""
    fallback = (0.58, 0.44, 0.25)  # warm natural blonde-brown
    if mesh_obj is None or mesh_obj.type != "MESH" or not mesh_obj.data.materials:
        return fallback
    for mat in mesh_obj.data.materials:
        if mat is None or mat.node_tree is None:
            continue
        nt = mat.node_tree
        # Look for a COLOR Image Texture linked to Base Color (strictly skipping Non-Color masks like Root/Depth/AO!)
        _MASK_WORDS = ("root", "depth", "alpha", "opacity", "mask", "rough", "normal", "bump", "ao", "spec", "metal", "flow", "id", "height", "disp")
        img = None
        fallback_img = None
        bsdf = next((n for n in nt.nodes if n.bl_idname in ("ShaderNodeBsdfPrincipled", "ShaderNodeBsdfHairPrincipled")), None)
        if bsdf is not None:
            bc_sock = bsdf.inputs.get("Base Color") or bsdf.inputs.get("Color")
            if bc_sock is not None and bc_sock.is_linked:
                visited = set()
                stack = [bc_sock.links[0].from_node]
                cands = []
                while stack:
                    nd = stack.pop()
                    if nd.as_pointer() in visited:
                        continue
                    visited.add(nd.as_pointer())
                    if nd.bl_idname == "ShaderNodeTexImage" and nd.image is not None:
                        inm = (nd.image.name + " " + nd.name + " " + nd.label).lower()
                        cs = getattr(nd.image.colorspace_settings, "name", "sRGB").lower()
                        score = 0
                        if "srgb" in cs:
                            score += 10
                        if any(k in inm for k in ("basecolor", "base_color", "base color", "albedo", "diffuse", "diff")):
                            score += 20
                        elif "color" in inm and "non-color" not in cs:
                            score += 8
                        if any(k in inm for k in _MASK_WORDS) or "non-color" in cs:
                            score -= 25
                        cands.append((score, nd.image))
                    else:
                        for inp in nd.inputs:
                            # Skip Factor/Fac mask sockets on Mix nodes when hunting color albedo!
                            if inp.is_linked and inp.name.lower() not in ("fac", "factor", "alpha"):
                                stack.append(inp.links[0].from_node)
                if cands:
                    cands.sort(key=lambda t: -t[0])
                    if cands[0][0] > 0:
                        img = cands[0][1]
                    else:
                        fallback_img = cands[0][1]
        if img is None:
            for nd in nt.nodes:
                if nd.bl_idname == "ShaderNodeTexImage" and nd.image is not None:
                    low = (nd.image.name + " " + nd.name).lower()
                    cs = getattr(nd.image.colorspace_settings, "name", "sRGB").lower()
                    if "non-color" in cs or any(k in low for k in _MASK_WORDS):
                        continue
                    if any(k in low for k in ("basecolor", "base_color", "base", "albedo", "diff", "color")):
                        img = nd.image
                        break
        if img is None:
            img = fallback_img
        if img is not None:
            try:
                w, h = img.size[0], img.size[1]
                if w > 0 and h > 0:
                    ch = img.channels
                    n_pix = w * h
                    px = np.empty(n_pix * ch, dtype=np.float32)
                    img.pixels.foreach_get(px)
                    px = px.reshape(n_pix, ch)
                    # Subsample with odd coprime stride so power-of-2 hair atlases never alias onto blank column gutters!
                    step = max(1, (n_pix // 12000) | 1)
                    while step > 1 and math.gcd(step, w) > 1:
                        step += 2
                    sub = px[::step]
                    rgb = sub[:, :3]
                    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
                    has_alpha = (ch >= 4) and (int(np.count_nonzero(sub[:, 3] > 0.35)) >= 32)
                    if has_alpha:
                        mask = (sub[:, 3] > 0.35) & (lum > 0.04) & (lum < 0.96)
                    else:
                        mask = (lum > 0.05) & (lum < 0.96)
                    if int(np.count_nonzero(mask)) < 32:
                        mask = lum > 0.02
                    valid = rgb[mask] if np.count_nonzero(mask) >= 16 else rgb
                    # Use 58th percentile so dark between-strand shadow crevices don't muddy blonde/red tones
                    rep = np.percentile(valid, 58, axis=0)
                    cs_name = getattr(img.colorspace_settings, "name", "sRGB").lower()
                    vals = [float(np.clip(rep[i], 0.015, 0.95)) for i in range(3)]
                    if "srgb" in cs_name:
                        vals = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
                    return (vals[0], vals[1], vals[2])
            except Exception:
                pass
        if bsdf is not None:
            bc_sock = bsdf.inputs.get("Base Color") or bsdf.inputs.get("Color")
            if bc_sock is not None and not bc_sock.is_linked:
                c = bc_sock.default_value
                return (float(c[0]), float(c[1]), float(c[2]))
    return fallback


# ---------------------------------------------------------------------------
# Dual-Output Film Hair Material (Cycles Principled Hair + EEVEE Rich Sheen)
# ---------------------------------------------------------------------------
def build_film_hair_material(
    preset_key: str = "GOLDEN_BLONDE",
    custom_color: Optional[Tuple[float, float, float]] = None,
    roughness_override: Optional[float] = None,
    mat_name: Optional[str] = None,
) -> bpy.types.Material:
    """Create or update a dual-output studio film hair material:
      - `CYCLES` output: Physical `Principled Hair BSDF` (CHIANG) with per-strand
        melanin/roughness variation and subtle root-to-tip intercept depth.
      - `EEVEE` output: Rich strand-varied `Principled BSDF` with dark roots, luminous
        sun-kissed tips, glossy clearcoat sheen & warm subsurface scattering so EEVEE
        viewport & renders look cinema-grade right out of the box!
    """
    key = preset_key if preset_key in _SHADER_PRESETS else "GOLDEN_BLONDE"
    cfg = dict(_SHADER_PRESETS[key])

    if preset_key in ("AUTO_SAMPLE", "CUSTOM") and custom_color is not None:
        cr, cg, cb = [max(0.012, min(0.95, float(c))) for c in custom_color[:3]]
        # Derive natural darker root & slightly warmer/lighter sun-kissed tips!
        cfg["param"] = "COLOR"
        cfg["root"] = (cr * 0.42, cg * 0.39, cb * 0.35)
        cfg["mid"] = (cr, cg, cb)
        cfg["tip"] = (min(0.96, cr * 1.24 + 0.03), min(0.96, cg * 1.22 + 0.025), min(0.96, cb * 1.16 + 0.015))
        cfg["tint"] = (min(1.0, cr * 1.15), min(1.0, cg * 1.15), min(1.0, cb * 1.15))
        cfg["rough"] = 0.29
        cfg["rad_rough"] = 0.35
        cfg["coat"] = 0.34
        cfg["rand_col"] = 0.24

    if roughness_override is not None:
        r_ov = max(0.08, min(0.85, float(roughness_override)))
        cfg["rough"] = r_ov
        cfg["rad_rough"] = min(0.90, r_ov + 0.06)

    name = mat_name or f"{HAIRGROOM_MAT_PREFIX}{preset_key}"
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    # Blender 5.2 creates node_tree automatically without deprecated `use_nodes = True`
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    # Shared Hair Info (Intercept = 0 at root -> 1 at tip; Random = per-strand [0, 1])
    hinfo = nt.nodes.new("ShaderNodeHairInfo")
    hinfo.location = (-780, 120)

    # Root -> Mid -> Tip natural pigment gradient ramp
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-500, 260)
    ramp.color_ramp.interpolation = "B_SPLINE"
    e0 = ramp.color_ramp.elements[0]
    e0.position = 0.0
    e0.color = (*cfg["root"], 1.0)
    e1 = ramp.color_ramp.elements[1]
    e1.position = 1.0
    e1.color = (*cfg["tip"], 1.0)
    em = ramp.color_ramp.elements.new(0.32)
    em.color = (*cfg["mid"], 1.0)
    nt.links.new(hinfo.outputs["Intercept"], ramp.inputs["Fac"])

    # Per-strand subtle brightness/hue variation via Hue/Saturation/Value driven by Hair Random
    map_v = nt.nodes.new("ShaderNodeMapRange")
    map_v.location = (-500, -10)
    map_v.inputs["From Min"].default_value = 0.0
    map_v.inputs["From Max"].default_value = 1.0
    map_v.inputs["To Min"].default_value = 0.62
    map_v.inputs["To Max"].default_value = 1.14
    nt.links.new(hinfo.outputs["Random"], map_v.inputs["Value"])

    map_s = nt.nodes.new("ShaderNodeMapRange")
    map_s.location = (-500, -220)
    map_s.inputs["From Min"].default_value = 0.0
    map_s.inputs["From Max"].default_value = 1.0
    map_s.inputs["To Min"].default_value = 0.88
    map_s.inputs["To Max"].default_value = 1.12
    nt.links.new(hinfo.outputs["Random"], map_s.inputs["Value"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-210, 200)
    hsv.inputs["Hue"].default_value = 0.5
    nt.links.new(map_s.outputs["Result"], hsv.inputs["Saturation"])
    nt.links.new(map_v.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(ramp.outputs["Color"], hsv.inputs["Color"])

    # Per-strand roughness shimmer
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.location = (-210, -80)
    map_r.inputs["To Min"].default_value = max(0.08, cfg["rough"] - 0.07)
    map_r.inputs["To Max"].default_value = min(0.85, cfg["rough"] + 0.09)
    nt.links.new(hinfo.outputs["Random"], map_r.inputs["Value"])

    # --- CYCLES OUTPUT: Physical Principled Hair BSDF (CHIANG) ---
    hair_bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair_bsdf.location = (120, 320)
    hair_bsdf.model = "CHIANG"
    hair_bsdf.parametrization = cfg["param"]
    if cfg["param"] == "MELANIN":
        # Subtle root-to-tip melanin fade (richer roots, sun-kissed ends!)
        mel_map = nt.nodes.new("ShaderNodeMapRange")
        mel_map.location = (-210, 460)
        mel_map.inputs["To Min"].default_value = min(1.0, cfg["melanin"] * 1.28)
        mel_map.inputs["To Max"].default_value = max(0.01, cfg["melanin"] * 0.82)
        nt.links.new(hinfo.outputs["Intercept"], mel_map.inputs["Value"])
        nt.links.new(mel_map.outputs["Result"], hair_bsdf.inputs["Melanin"])
        hair_bsdf.inputs["Melanin Redness"].default_value = cfg["redness"]
        hair_bsdf.inputs["Tint"].default_value = (*cfg["tint"], 1.0)
    else:
        nt.links.new(hsv.outputs["Color"], hair_bsdf.inputs["Color"])
    if "Roughness" in hair_bsdf.inputs:
        hair_bsdf.inputs["Roughness"].default_value = cfg["rough"]
    if "Radial Roughness" in hair_bsdf.inputs:
        hair_bsdf.inputs["Radial Roughness"].default_value = cfg["rad_rough"]
    if "Coat" in hair_bsdf.inputs:
        hair_bsdf.inputs["Coat"].default_value = cfg["coat"]
    if "IOR" in hair_bsdf.inputs:
        hair_bsdf.inputs["IOR"].default_value = 1.55
    if "Random Color" in hair_bsdf.inputs:
        hair_bsdf.inputs["Random Color"].default_value = cfg["rand_col"]
    if "Random Roughness" in hair_bsdf.inputs:
        hair_bsdf.inputs["Random Roughness"].default_value = 0.28
    if "Random" in hair_bsdf.inputs:
        nt.links.new(hinfo.outputs["Random"], hair_bsdf.inputs["Random"])

    out_cycles = nt.nodes.new("ShaderNodeOutputMaterial")
    out_cycles.location = (430, 320)
    out_cycles.target = "CYCLES"
    nt.links.new(hair_bsdf.outputs["BSDF"], out_cycles.inputs["Surface"])

    # --- EEVEE OUTPUT: Cinema-tuned glossy strand Principled BSDF with inner-lock AO self-shadowing ---
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.location = (-210, -290)
    ao.inputs["Distance"].default_value = 0.048
    nt.links.new(hsv.outputs["Color"], ao.inputs["Color"])

    ao_map = nt.nodes.new("ShaderNodeMapRange")
    ao_map.location = (-20, -290)
    ao_map.inputs["From Min"].default_value = 0.0
    ao_map.inputs["From Max"].default_value = 1.0
    ao_map.inputs["To Min"].default_value = 0.36
    ao_map.inputs["To Max"].default_value = 1.0
    nt.links.new(ao.outputs["AO"], ao_map.inputs["Value"])

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.location = (-20, -40)
    ao_mix.inputs["Factor"].default_value = 0.78
    nt.links.new(hsv.outputs["Color"], ao_mix.inputs[6])
    nt.links.new(ao_map.outputs["Result"], ao_mix.inputs[7])

    p_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    p_bsdf.location = (180, -60)
    nt.links.new(ao_mix.outputs[2], p_bsdf.inputs["Base Color"])
    nt.links.new(map_r.outputs["Result"], p_bsdf.inputs["Roughness"])
    if "Specular IOR Level" in p_bsdf.inputs:
        p_bsdf.inputs["Specular IOR Level"].default_value = 0.40
    if "Specular Tint" in p_bsdf.inputs:
        # Warm tinted secondary hair sheen reflection
        st = cfg["tip"]
        p_bsdf.inputs["Specular Tint"].default_value = (
            0.35 + 0.65 * st[0], 0.35 + 0.65 * st[1], 0.35 + 0.65 * st[2], 1.0
        )
    if "Coat Weight" in p_bsdf.inputs:
        p_bsdf.inputs["Coat Weight"].default_value = min(0.38, cfg["coat"] * 0.72)
    if "Coat Roughness" in p_bsdf.inputs:
        p_bsdf.inputs["Coat Roughness"].default_value = max(0.28, cfg["rough"] * 0.96)
    if "Sheen Weight" in p_bsdf.inputs:
        p_bsdf.inputs["Sheen Weight"].default_value = 0.14
    if "Sheen Roughness" in p_bsdf.inputs:
        p_bsdf.inputs["Sheen Roughness"].default_value = 0.45
    if "Sheen Tint" in p_bsdf.inputs:
        p_bsdf.inputs["Sheen Tint"].default_value = (*cfg["tip"], 1.0)
    if "Subsurface Weight" in p_bsdf.inputs:
        p_bsdf.inputs["Subsurface Weight"].default_value = 0.04
    if "Subsurface Scale" in p_bsdf.inputs:
        p_bsdf.inputs["Subsurface Scale"].default_value = 0.005

    out_eevee = nt.nodes.new("ShaderNodeOutputMaterial")
    out_eevee.location = (430, -60)
    out_eevee.target = "EEVEE"
    nt.links.new(p_bsdf.outputs["BSDF"], out_eevee.inputs["Surface"])

    # Viewport solid-mode color preview
    mat.diffuse_color = (*cfg["mid"], 1.0)
    return mat


def configure_film_hair_render_settings(scene: bpy.types.Scene) -> None:
    """Configure optimal film-grade hair curve rendering for BOTH EEVEE (STRIP) and Cycles (RIBBON)."""
    try:
        scene.render.hair_type = "STRIP"
        scene.render.hair_subdiv = 2
    except Exception:
        pass
    try:
        if hasattr(scene, "cycles_curves"):
            scene.cycles_curves.shape = "RIBBONS"
            if hasattr(scene.cycles_curves, "subdivisions"):
                scene.cycles_curves.subdivisions = 2
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Procedural Non-Destructive Hair Modifier Stack + Native 5.2 XPBD Dynamics
# ---------------------------------------------------------------------------
def _get_or_create_deform_surface_ng() -> bpy.types.NodeTree:
    name = "NC_HairGroom_DeformOnSurface"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ni = ng.nodes.new("NodeGroupInput")
    no = ng.nodes.new("NodeGroupOutput")
    nd = ng.nodes.new("GeometryNodeDeformCurvesOnSurface")
    ni.location = (-260, 0)
    nd.location = (0, 0)
    no.location = (260, 0)
    ng.links.new(ni.outputs["Geometry"], nd.inputs["Curves"])
    ng.links.new(nd.outputs["Curves"], no.inputs["Geometry"])
    return ng


def _get_or_create_safe_snap_ng() -> bpy.types.NodeTree:
    """Distance-bounded nearest-face root snapper (`GeometryNodeProximity`) replacing `Attach Hair Curves`
    UV lookup so NO duplicated child root can EVER snap to `(0, 0, 0)` across a subdivided UV seam!"""
    name = "NC_HairGroom_SafeSnapRoots"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketObject")
    s_max = ng.interface.new_socket("Max Snap Distance", in_out="INPUT", socket_type="NodeSocketFloat")
    s_max.default_value = 0.020
    s_blend = ng.interface.new_socket("Blend Length", in_out="INPUT", socket_type="NodeSocketFloat")
    s_blend.default_value = 0.16
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    ni = ng.nodes.new("NodeGroupInput"); ni.location = (-720, 0)
    no = ng.nodes.new("NodeGroupOutput"); no.location = (560, 0)

    oi = ng.nodes.new("GeometryNodeObjectInfo"); oi.location = (-520, -180)
    oi.transform_space = "RELATIVE"
    ng.links.new(ni.outputs["Surface"], oi.inputs["Object"])

    # Evaluate curve root position (`Evaluate at Index`? Simpler: `Sample Curve` at factor 0 on CURVE domain,
    # or `Proximity` directly at `Position` gated by `Endpoint/Spline Factor` -> smooth delta propagated along 0..Blend!)
    pos = ng.nodes.new("GeometryNodeInputPosition"); pos.location = (-520, -340)
    prox = ng.nodes.new("GeometryNodeProximity"); prox.location = (-300, -220)
    prox.target_element = "FACES"
    ng.links.new(oi.outputs["Geometry"], prox.inputs["Geometry"])
    ng.links.new(pos.outputs["Position"], prox.inputs["Source Position"])

    # Delta = nearest_face_pos - current_pos (computed at curve root `index 0` of spline via Factor==0!)
    sub = ng.nodes.new("ShaderNodeVectorMath"); sub.operation = "SUBTRACT"; sub.location = (-100, -220)
    ng.links.new(prox.outputs["Position"], sub.inputs[0])
    ng.links.new(pos.outputs["Position"], sub.inputs[1])

    # Guard: ONLY snap when `Distance <= Max Snap Distance` (prevents ANY stray jump!)
    cmp_d = ng.nodes.new("ShaderNodeMath"); cmp_d.operation = "LESS_THAN"; cmp_d.location = (-100, -390)
    ng.links.new(prox.outputs["Distance"], cmp_d.inputs[0])
    ng.links.new(ni.outputs["Max Snap Distance"], cmp_d.inputs[1])

    sp = ng.nodes.new("GeometryNodeSplineParameter"); sp.location = (-300, -520)
    # Smooth 1.0 at root (factor=0) -> 0.0 at Blend Length (factor=0.16)
    mr = ng.nodes.new("ShaderNodeMapRange"); mr.clamp = True; mr.interpolation_type = "SMOOTHSTEP"
    mr.location = (-100, -540)
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    ng.links.new(sp.outputs["Factor"], mr.inputs["Value"])
    ng.links.new(ni.outputs["Blend Length"], mr.inputs["From Max"])

    mul_w = ng.nodes.new("ShaderNodeMath"); mul_w.operation = "MULTIPLY"; mul_w.location = (110, -420)
    ng.links.new(cmp_d.outputs["Value"], mul_w.inputs[0])
    ng.links.new(mr.outputs["Result"], mul_w.inputs[1])

    sc_v = ng.nodes.new("ShaderNodeVectorMath"); sc_v.operation = "SCALE"; sc_v.location = (140, -220)
    ng.links.new(sub.outputs["Vector"], sc_v.inputs[0])
    ng.links.new(mul_w.outputs["Value"], sc_v.inputs["Scale"])

    set_p = ng.nodes.new("GeometryNodeSetPosition"); set_p.location = (350, 0)
    ng.links.new(ni.outputs["Geometry"], set_p.inputs["Geometry"])
    ng.links.new(sc_v.outputs["Vector"], set_p.inputs["Offset"])
    ng.links.new(set_p.outputs["Geometry"], no.inputs["Geometry"])
    return ng


def _get_or_create_flyaway_ng(frizz_ng: Optional[bpy.types.NodeTree]) -> Optional[bpy.types.NodeTree]:
    """Disney/Pixar 86/14 Flyaway wrapper: applies wispy frizz only to a soft random subset of curves
    so the vast majority of strands remain glossy, sleek salon ribbons!"""
    if frizz_ng is None:
        return None
    name = "NC_HairGroom_CinemaFlyaways"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_dist = ng.interface.new_socket("Distance", in_out="INPUT", socket_type="NodeSocketFloat")
    s_dist.default_value = 0.0025
    s_prob = ng.interface.new_socket("Probability", in_out="INPUT", socket_type="NodeSocketFloat")
    s_prob.default_value = 0.14
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    ni = ng.nodes.new("NodeGroupInput"); ni.location = (-520, 0)
    no = ng.nodes.new("NodeGroupOutput"); no.location = (380, 0)

    # Evaluate a per-CURVE boolean mask (14% flyaways, 86% silky!)
    rv = ng.nodes.new("FunctionNodeRandomValue")
    rv.data_type = "BOOLEAN"
    rv.inputs["Seed"].default_value = 73
    rv.location = (-320, -180)
    ng.links.new(ni.outputs["Probability"], rv.inputs["Probability"])

    ev_dom = ng.nodes.new("GeometryNodeFieldOnDomain")
    ev_dom.domain = "CURVE"
    ev_dom.data_type = "FLOAT"
    ev_dom.location = (-120, -180)
    ng.links.new(rv.outputs["Value"], ev_dom.inputs["Value"])

    # Slight extra subtle micro-variation on non-flyaways (0.12) vs full wisps (0.85)
    mr = ng.nodes.new("ShaderNodeMapRange")
    mr.location = (-120, -340)
    mr.inputs["To Min"].default_value = 0.10
    mr.inputs["To Max"].default_value = 0.85
    ng.links.new(ev_dom.outputs["Value"], mr.inputs["Value"])

    nf = ng.nodes.new("GeometryNodeGroup")
    nf.node_tree = frizz_ng
    nf.location = (120, 0)
    ng.links.new(ni.outputs["Geometry"], nf.inputs["Geometry"])
    ng.links.new(mr.outputs["Result"], nf.inputs["Factor"])
    ng.links.new(ni.outputs["Distance"], nf.inputs["Distance"])
    nf.inputs["Cumulative Offset"].default_value = False
    nf.inputs["Shape"].default_value = 0.24
    nf.inputs["Preserve Length"].default_value = True
    nf.inputs["Seed"].default_value = 71
    ng.links.new(nf.outputs["Geometry"], no.inputs["Geometry"])
    return ng


def _build_or_update_dynamics_wrapper(
    cobj: bpy.types.Object,
    extra_colliders: Sequence[bpy.types.Object],
    props=None,
) -> Optional[bpy.types.NodeTree]:
    """Build thin wrapper GeometryNodeTree around Blender 5.2 native `Hair Dynamics` XPBD solver,
    wiring `Mode='Physics (Experimental)'`, deforming surface collision, optional garment/dress
    `Collider` bundles, and gentle turbulent Wind `Custom Force` via `NodeCombineBundle`!
    """
    if not supports_native_hair_dynamics():
        return None
    loaded = _ensure_node_groups(
        "geometry_nodes_dynamics_assets.blend",
        ("Hair Dynamics", "Collider", "Custom Force"),
    )
    hd_ng = loaded.get("Hair Dynamics")
    col_ng = loaded.get("Collider")
    force_ng = loaded.get("Custom Force")
    if hd_ng is None:
        return None

    wname = f"NC_HairGroom_XPBD_{cobj.name}"
    ng = bpy.data.node_groups.get(wname)
    if ng is None:
        ng = bpy.data.node_groups.new(wname, "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ng.nodes.clear()

    ni = ng.nodes.new("NodeGroupInput")
    ni.location = (-540, 0)
    no = ng.nodes.new("NodeGroupOutput")
    no.location = (420, 0)

    whd = ng.nodes.new("GeometryNodeGroup")
    whd.name = "NC_XPBD_Core"
    whd.node_tree = hd_ng
    whd.location = (80, 0)

    ng.links.new(ni.outputs["Geometry"], whd.inputs["Hair"])
    ng.links.new(whd.outputs["Hair"], no.inputs["Geometry"])

    # CRITICAL: Blender 5.2 defaults Mode='Animation' (which skips physics!).
    # Switch to 'Physics (Experimental)' so the real C++ XPBD solver runs!
    mode_sock = whd.inputs.get("Mode")
    if mode_sock is not None:
        try:
            mode_sock.default_value = "Physics (Experimental)"
        except Exception:
            # Find any physics menu label dynamically
            for nd in hd_ng.nodes:
                if hasattr(nd, "enum_items"):
                    for it in nd.enum_items:
                        if "phys" in it.name.lower():
                            try:
                                mode_sock.default_value = it.name
                            except Exception:
                                pass
                            break

    # Apply physics parameters
    substeps = int(getattr(props, "hairgroom_dyn_substeps", 8)) if props else 8
    csteps = int(getattr(props, "hairgroom_dyn_constraint_steps", 12)) if props else 12
    bend = float(getattr(props, "hairgroom_dyn_bendiness", 0.55)) if props else 0.55
    root_bend = float(getattr(props, "hairgroom_dyn_root_bend", 0.16)) if props else 0.16
    stretch = float(getattr(props, "hairgroom_dyn_stretchiness", 0.02)) if props else 0.02
    damping = float(getattr(props, "hairgroom_dyn_damping", 3.5)) if props else 3.5
    grav_scale = float(getattr(props, "hairgroom_dyn_gravity", 0.65)) if props else 0.65
    surf_col = bool(getattr(props, "hairgroom_dyn_surface_collision", True)) if props else True
    friction = float(getattr(props, "hairgroom_dyn_friction", 0.28)) if props else 0.28
    wind_str = float(getattr(props, "hairgroom_dyn_wind", 0.0)) if props else 0.0
    wind_dir = tuple(getattr(props, "hairgroom_dyn_wind_dir", (1.0, 0.25, 0.05))) if props else (1.0, 0.25, 0.05)

    def _set_in(sname: str, val, stype: Optional[str] = None):
        for s in whd.inputs:
            if s.name == sname and (stype is None or s.bl_idname == stype):
                try:
                    s.default_value = val
                except Exception:
                    pass
                return

    _set_in("Substeps", max(2, min(24, substeps)))
    _set_in("Constraint Steps", max(4, min(32, csteps)))
    _set_in("Time Scale", 1.0)
    _set_in("Mass", 0.012)
    _set_in("Friction", max(0.0, min(1.0, friction)))
    _set_in("Stretchiness", max(0.0, min(0.5, stretch)))
    _set_in("Bendiness", max(0.01, min(1.0, bend)))
    _set_in("Root Bendiness", max(0.0, min(0.85, root_bend)))
    # Pixar Bangs Eye-Protection: keep front bangs (nc_is_bang == 1.0) firmer & softly bouncy
    # while the long flowing back/side curtain dances freely!
    try:
        bend_sock = whd.inputs.get("Bendiness")
        rb_sock = whd.inputs.get("Root Bendiness")
        if bend_sock is not None and getattr(bend_sock, "is_multi_input", False) is False:
            na_b = ng.nodes.new("GeometryNodeInputNamedAttribute")
            na_b.data_type = "FLOAT"
            na_b.inputs["Name"].default_value = "nc_is_bang"
            na_b.location = (-460, 260)
            mr_b = ng.nodes.new("ShaderNodeMapRange")
            mr_b.clamp = True
            mr_b.location = (-220, 300)
            mr_b.inputs["To Min"].default_value = max(0.01, min(1.0, bend))
            mr_b.inputs["To Max"].default_value = max(0.01, min(0.32, bend * 0.28))
            ng.links.new(na_b.outputs["Attribute"], mr_b.inputs["Value"])
            ng.links.new(mr_b.outputs["Result"], bend_sock)
            if rb_sock is not None:
                mr_r = ng.nodes.new("ShaderNodeMapRange")
                mr_r.clamp = True
                mr_r.location = (-220, 120)
                mr_r.inputs["To Min"].default_value = max(0.0, min(0.85, root_bend))
                mr_r.inputs["To Max"].default_value = max(0.0, min(0.12, root_bend * 0.22))
                ng.links.new(na_b.outputs["Attribute"], mr_r.inputs["Value"])
                ng.links.new(mr_r.outputs["Result"], rb_sock)
    except Exception:
        pass
    _set_in("Randomness", True)
    _set_in("Randomness Bendiness", 0.20)
    _set_in("Randomness Root Bendiness", 0.15)
    _set_in("Linear", max(0.2, min(15.0, damping)))
    _set_in("Angular", max(0.2, min(15.0, damping * 1.05)))
    _set_in("Surface Collision", surf_col)
    _set_in("Deforming", True)
    _set_in("Edge Contacts", False)
    _set_in("Surface Friction", max(0.0, min(1.0, friction)))
    _set_in("Gravity", grav_scale > 1e-4, "NodeSocketBool")
    _set_in("Gravity", (0.0, 0.0, -9.81 * grav_scale), "NodeSocketVectorAcceleration")

    # Wire extra garment/dress Colliders + optional Gusty Wind via NodeCombineBundle -> Effectors
    bundle_sources = []
    y_cursor = -180
    head_scale = float(cobj.get(HAIRGROOM_SCALE_PROP, 1.0))
    if surf_col and col_ng is not None:
        for ci, col_obj in enumerate(extra_colliders):
            if col_obj is None or col_obj.type != "MESH":
                continue
            try:
                oi = ng.nodes.new("GeometryNodeObjectInfo")
                oi.location = (-560, y_cursor)
                oi.transform_space = "RELATIVE"
                oi.inputs["Object"].default_value = col_obj
                cn = ng.nodes.new("GeometryNodeGroup")
                cn.node_tree = col_ng
                cn.location = (-320, y_cursor)
                cn.inputs["Deforming"].default_value = True
                cn.inputs["Margin"].default_value = 0.0045 * head_scale
                cn.inputs["Friction"].default_value = max(0.05, min(1.0, friction))
                ng.links.new(oi.outputs["Geometry"], cn.inputs["Geometry"])
                bundle_sources.append((f"col_{ci}", cn.outputs["Collider"]))
                y_cursor -= 200
            except Exception:
                pass

    if wind_str > 1e-4 and force_ng is not None:
        try:
            wd = Vector((float(wind_dir[0]), float(wind_dir[1]), float(wind_dir[2])))
            if wd.length < 1e-5:
                wd = Vector((1.0, 0.0, 0.0))
            wd.normalize()
            # Natural gust modulation via Scene Time -> sin() so hair sways organically instead of stiff static tilt!
            st = ng.nodes.new("GeometryNodeInputSceneTime")
            st.location = (-860, y_cursor)
            mul_t = ng.nodes.new("ShaderNodeMath")
            mul_t.operation = "MULTIPLY"
            mul_t.location = (-690, y_cursor)
            mul_t.inputs[1].default_value = 2.4
            ng.links.new(st.outputs["Seconds"], mul_t.inputs[0])
            sin_t = ng.nodes.new("ShaderNodeMath")
            sin_t.operation = "SINE"
            sin_t.location = (-540, y_cursor)
            ng.links.new(mul_t.outputs["Value"], sin_t.inputs[0])
            map_g = ng.nodes.new("ShaderNodeMapRange")
            map_g.location = (-540, y_cursor - 150)
            map_g.inputs["From Min"].default_value = -1.0
            map_g.inputs["From Max"].default_value = 1.0
            # Soft gust fluctuation 0.55x..1.35x around base wind strength
            map_g.inputs["To Min"].default_value = wind_str * 0.55
            map_g.inputs["To Max"].default_value = wind_str * 1.35
            ng.links.new(sin_t.outputs["Value"], map_g.inputs["Value"])

            vscale = ng.nodes.new("ShaderNodeVectorMath")
            vscale.operation = "SCALE"
            vscale.location = (-360, y_cursor - 80)
            vscale.inputs[0].default_value = (wd.x, wd.y, wd.z)
            ng.links.new(map_g.outputs["Result"], vscale.inputs["Scale"])

            fn = ng.nodes.new("GeometryNodeGroup")
            fn.node_tree = force_ng
            fn.location = (-180, y_cursor)
            ng.links.new(vscale.outputs["Vector"], fn.inputs["Force"])
            bundle_sources.append(("wind_gust", fn.outputs["Force"]))
        except Exception:
            pass

    if bundle_sources and "Effectors" in whd.inputs:
        try:
            cb = ng.nodes.new("NodeCombineBundle")
            cb.location = (-80, -240)
            for bname, bsoc in bundle_sources:
                cb.bundle_items.new("BUNDLE", bname)
                ng.links.new(bsoc, cb.inputs[-1])
            ng.links.new(cb.outputs["Bundle"], whd.inputs["Effectors"])
        except Exception:
            pass

    return ng


def attach_or_update_modifier_stack(
    context,
    cobj: bpy.types.Object,
    body: bpy.types.Object,
    arm: Optional[bpy.types.Object],
    preset_key: str,
    props=None,
    enable_dynamics: bool = False,
) -> None:
    """Build or refresh the full non-destructive Pixar-grade Hair Curves Geometry Nodes modifier stack."""
    if props is None:
        props = context.scene.novacap_autorig
    hs = float(cobj.get(HAIRGROOM_SCALE_PROP, 1.0))
    pdef = _PRESET_DEFAULTS.get(preset_key, _PRESET_DEFAULTS["LONG_WAVY"])

    needed = (
        "Duplicate Hair Curves",
        "Attach Hair Curves to Surface",
        "Clump Hair Curves",
        "Curl Hair Curves",
        "Hair Curves Noise",
        "Frizz Hair Curves",
        "Trim Hair Curves",
        "Smooth Hair Curves",
        "Set Hair Curve Profile",
        "Shrinkwrap Hair Curves",
    )
    ngs = _ensure_node_groups("procedural_hair_node_assets.blend", needed)

    def _get_mod(name: str, ng: Optional[bpy.types.NodeTree]) -> Optional[bpy.types.NodesModifier]:
        if ng is None:
            return None
        m = cobj.modifiers.get(name)
        if m is None:
            m = cobj.modifiers.new(name, "NODES")
        m.node_group = ng
        m.show_expanded = False
        return m

    # 1. Deform Curves on Surface (active when XPBD Dynamics is OFF; disabled when Dynamics is ON to prevent double-deform!)
    m_def = _get_mod(MOD_DEFORM_SURF, _get_or_create_deform_surface_ng())
    has_dyn_active = bool(enable_dynamics and supports_native_hair_dynamics())
    if m_def is not None:
        m_def.show_viewport = not has_dyn_active
        m_def.show_render = not has_dyn_active

    # 2. Native Blender 5.2 XPBD Hair Dynamics (runs on lightweight GUIDES BEFORE duplication!)
    if has_dyn_active:
        extra_cols = find_extra_colliders(context, body, arm, props=props)
        wrap_ng = _build_or_update_dynamics_wrapper(cobj, extra_cols, props=props)
        m_dyn = _get_mod(MOD_DYNAMICS, wrap_ng)
        if m_dyn is not None:
            m_dyn.show_viewport = True
            m_dyn.show_render = True
    else:
        m_dyn_old = cobj.modifiers.get(MOD_DYNAMICS)
        if m_dyn_old is not None:
            m_dyn_old.show_viewport = False
            m_dyn_old.show_render = False

    # 3. Gentle Guide 0%-Clip Safety Guard (only needed during aggressive dynamics)
    m_guard = _get_mod(MOD_GUIDE_GUARD, ngs.get("Shrinkwrap Hair Curves"))
    if m_guard is not None:
        use_guard = bool(has_dyn_active and getattr(props, "hairgroom_dyn_clip_guard", True))
        m_guard.show_viewport = use_guard
        m_guard.show_render = use_guard
        _set_gn_mod_input(m_guard, "Surface", body)
        _set_gn_mod_input(m_guard, "Factor", 1.0)
        _set_gn_mod_input(m_guard, "Offset Distance", 0.0028 * hs)
        _set_gn_mod_input(m_guard, "Above Surface", 0.0)
        _set_gn_mod_input(m_guard, "Smoothing Steps", 2)
        _set_gn_mod_input(m_guard, "Lock Roots", True)

    # 4. Duplicate Hair Curves (expands ~380-520 sculpted guides -> 32,000-55,000 lush individual strands
    #    with ZERO cross-part webbing and ZERO stray hairs on face/eyes/body!)
    density_mult = float(getattr(props, "hairgroom_density", 1.0))
    vp_ratio = float(getattr(props, "hairgroom_viewport_ratio", 0.35))
    dup_amt = max(4, min(220, int(round(pdef["dup_amount"] * density_mult))))
    dup_rad = pdef["dup_radius"] * hs * float(getattr(props, "hairgroom_spread", 1.0))

    m_dup = _get_mod(MOD_DUPLICATE, ngs.get("Duplicate Hair Curves"))
    if m_dup is not None:
        m_dup.show_viewport = True
        m_dup.show_render = True
        _set_gn_mod_input(m_dup, "Amount", dup_amt)
        _set_gn_mod_input(m_dup, "Viewport Amount", max(0.05, min(1.0, vp_ratio)))
        _set_gn_mod_input(m_dup, "Radius", dup_rad)
        _set_gn_mod_input(m_dup, "Distribution Shape", 0.28)
        _set_gn_mod_input(m_dup, "Tip Roundness", 0.48)
        _set_gn_mod_input(m_dup, "Even Thickness", False)
        _set_gn_mod_input(m_dup, "Seed", 17)

    # 5. Distance-bounded nearest-face root snap (0.00mm flush scalp roots, ZERO UV-seam (0,0,0) neck drops!)
    m_snap = _get_mod(MOD_SNAP_ROOTS, _get_or_create_safe_snap_ng())
    if m_snap is not None:
        m_snap.show_viewport = True
        m_snap.show_render = True
        _set_gn_mod_input(m_snap, "Surface", body)
        _set_gn_mod_input(m_snap, "Max Snap Distance", max(0.014 * hs, dup_rad * 1.9))
        _set_gn_mod_input(m_snap, "Blend Length", 0.14)

    # 6. Macro Lock Clumping — uses `Duplicate Hair Curves`'s exact `guide_curve_index` (`Existing Guide Map = True`)
    #    so bangs NEVER pull to back locks, left NEVER crosses the part line, and ZERO D-loops occur!
    clump_val = float(getattr(props, "hairgroom_clump", pdef["clump"]))
    m_cl = _get_mod(MOD_CLUMP_MACRO, ngs.get("Clump Hair Curves"))
    if m_cl is not None:
        m_cl.show_viewport = clump_val > 0.005
        m_cl.show_render = clump_val > 0.005
        _set_gn_mod_input(m_cl, "Factor", max(0.0, min(1.0, clump_val)))
        _set_gn_mod_input(m_cl, "Shape", 0.48)
        _set_gn_mod_input(m_cl, "Tip Spread", 0.0014 * hs)
        _set_gn_mod_input(m_cl, "Preserve Length", False)
        _set_gn_mod_input(m_cl, "Existing Guide Map", True)
        _set_gn_mod_input(m_cl, "Seed", 11)

    # Remove legacy random micro-clump if present so `guide_curve_index` stays 100% pure!
    m_cls_old = cobj.modifiers.get(MOD_CLUMP_MICRO)
    if m_cls_old is not None:
        cobj.modifiers.remove(m_cls_old)

    # 7. Curl / Wave — also honors `Existing Guide Map = True` so child ribbons twist TOGETHER around their own lock!
    curl_val = float(getattr(props, "hairgroom_curl", pdef["curl"]))
    curl_freq = float(getattr(props, "hairgroom_curl_freq", pdef["curl_freq"]))
    m_cu = _get_mod(MOD_CURL, ngs.get("Curl Hair Curves"))
    if m_cu is not None:
        m_cu.show_viewport = curl_val > 0.005
        m_cu.show_render = curl_val > 0.005
        _set_gn_mod_input(m_cu, "Factor", max(0.0, min(1.0, curl_val)))
        _set_gn_mod_input(m_cu, "Subdivision", 2 if curl_freq >= 3.5 else 1)
        _set_gn_mod_input(m_cu, "Curl Start", pdef["curl_start"])
        _set_gn_mod_input(m_cu, "Radius", pdef["curl_radius"] * hs * (0.65 + 0.65 * curl_val))
        _set_gn_mod_input(m_cu, "Factor Start", 0.08)
        _set_gn_mod_input(m_cu, "Factor End", 1.0)
        _set_gn_mod_input(m_cu, "Frequency", max(0.2, min(12.0, curl_freq)))
        _set_gn_mod_input(m_cu, "Random Offset", 0.25)
        _set_gn_mod_input(m_cu, "Existing Guide Map", True)
        _set_gn_mod_input(m_cu, "Seed", 23)

    # 8. Organic Macro Flow Noise (smooth low-frequency breakup preserving silky ribbon alignment!)
    noise_val = float(getattr(props, "hairgroom_noise", 1.0)) * pdef["noise"] * hs
    m_no = _get_mod(MOD_NOISE, ngs.get("Hair Curves Noise"))
    if m_no is not None:
        m_no.show_viewport = noise_val > 1e-5
        m_no.show_render = noise_val > 1e-5
        _set_gn_mod_input(m_no, "Cumulative Offset", False)
        _set_gn_mod_input(m_no, "Factor", 0.68)
        _set_gn_mod_input(m_no, "Distance", noise_val)
        _set_gn_mod_input(m_no, "Shape", 0.26)  # 0 at root -> gentle toward mid/tip!
        _set_gn_mod_input(m_no, "Scale", pdef["noise_scale"] / max(0.35, hs))
        _set_gn_mod_input(m_no, "Scale along Curve", 1.35)
        _set_gn_mod_input(m_no, "Offset per Curve", 0.08)
        _set_gn_mod_input(m_no, "Preserve Length", True)
        _set_gn_mod_input(m_no, "Seed", 53)

    # 9. Delicate 15% Cinema Flyaways (85% stay silky glossy ribbons while 15% catch natural rim light!)
    frizz_val = float(getattr(props, "hairgroom_frizz", 0.35)) * pdef["frizz"] * 2.2 * hs
    fly_ng = _get_or_create_flyaway_ng(ngs.get("Frizz Hair Curves"))
    m_fr = _get_mod(MOD_FRIZZ, fly_ng or ngs.get("Frizz Hair Curves"))
    if m_fr is not None:
        m_fr.show_viewport = frizz_val > 1e-5
        m_fr.show_render = frizz_val > 1e-5
        if fly_ng is not None:
            _set_gn_mod_input(m_fr, "Distance", frizz_val)
            _set_gn_mod_input(m_fr, "Probability", 0.14)
        else:
            _set_gn_mod_input(m_fr, "Cumulative Offset", False)
            _set_gn_mod_input(m_fr, "Factor", 0.22)
            _set_gn_mod_input(m_fr, "Distance", frizz_val)
            _set_gn_mod_input(m_fr, "Shape", 0.22)
            _set_gn_mod_input(m_fr, "Preserve Length", True)
            _set_gn_mod_input(m_fr, "Seed", 71)

    # 11. Subtle Natural Feathered Tip Length Variation (never laser-cut flat ends!)
    trim_r = pdef["trim_rand"]
    m_tr = _get_mod(MOD_TRIM, ngs.get("Trim Hair Curves"))
    if m_tr is not None:
        m_tr.show_viewport = trim_r > 0.005
        m_tr.show_render = trim_r > 0.005
        _set_gn_mod_input(m_tr, "Scale Uniform", False)
        _set_gn_mod_input(m_tr, "Length Factor", 0.98)
        _set_gn_mod_input(m_tr, "Replace Length", False)
        _set_gn_mod_input(m_tr, "Random Offset", trim_r)
        _set_gn_mod_input(m_tr, "Pin at Parameter", 0.0)
        _set_gn_mod_input(m_tr, "Seed", 89)

    # 12. Silky Smooth pass (gentle curve spline polish after frizz/clump)
    smooth_it = int(getattr(props, "hairgroom_smooth", 2))
    m_sm = _get_mod(MOD_SMOOTH, ngs.get("Smooth Hair Curves"))
    if m_sm is not None:
        m_sm.show_viewport = smooth_it > 0
        m_sm.show_render = smooth_it > 0
        _set_gn_mod_input(m_sm, "Amount", 0.35)
        _set_gn_mod_input(m_sm, "Shape", 0.5)
        _set_gn_mod_input(m_sm, "Iterations", max(0, min(12, smooth_it)))
        _set_gn_mod_input(m_sm, "Weight", 0.45)
        _set_gn_mod_input(m_sm, "Lock Tips", False)
        _set_gn_mod_input(m_sm, "Preserve Length", True)

    # 13. Set Hair Curve Profile (scale-invariant tapered strand radius!)
    rad_mm = float(getattr(props, "hairgroom_thickness_mm", pdef["radius_mm"]))
    tip_taper = float(getattr(props, "hairgroom_tip_taper", pdef["tip_taper"]))
    m_pr = _get_mod(MOD_PROFILE, ngs.get("Set Hair Curve Profile"))
    if m_pr is not None:
        m_pr.show_viewport = True
        m_pr.show_render = True
        _set_gn_mod_input(m_pr, "Replace Radius", True)
        _set_gn_mod_input(m_pr, "Radius", max(0.00008, rad_mm * 0.001 * hs))
        _set_gn_mod_input(m_pr, "Shape", 0.42)
        _set_gn_mod_input(m_pr, "Factor Min", max(0.02, min(0.85, tip_taper)))
        _set_gn_mod_input(m_pr, "Factor Max", 1.0)

    # Enforce strict deterministic modifier order
    order = [
        MOD_DEFORM_SURF, MOD_DYNAMICS, MOD_GUIDE_GUARD,
        MOD_DUPLICATE, MOD_SNAP_ROOTS,
        MOD_CLUMP_MACRO, MOD_CLUMP_MICRO, MOD_CURL,
        MOD_NOISE, MOD_FRIZZ, MOD_TRIM, MOD_SMOOTH, MOD_PROFILE,
    ]
    pos = 0
    for mname in order:
        m = cobj.modifiers.get(mname)
        if m is not None:
            cur_i = list(cobj.modifiers).index(m)
            if cur_i != pos:
                cobj.modifiers.move(cur_i, pos)
            pos += 1

    cobj.data.update_tag()


def sync_preset_sliders_to_props(props, preset_key: str) -> None:
    """Populate live UI groom sliders with artist-calibrated defaults for `preset_key`."""
    pdef = _PRESET_DEFAULTS.get(preset_key)
    if pdef is None:
        return
    # Use guard flag so property update callbacks don't fire 10 times redundantly
    props["_nc_hg_batch"] = 1
    try:
        props.hairgroom_clump = pdef["clump"]
        props.hairgroom_curl = pdef["curl"]
        props.hairgroom_curl_freq = pdef["curl_freq"]
        props.hairgroom_thickness_mm = pdef["radius_mm"]
        props.hairgroom_tip_taper = pdef["tip_taper"]
        props.hairgroom_noise = 1.0
        props.hairgroom_frizz = 0.35
        props.hairgroom_spread = 1.0
        props.hairgroom_dyn_bendiness = pdef["bendiness"]
        props.hairgroom_dyn_root_bend = pdef["root_bend"]
    finally:
        if "_nc_hg_batch" in props:
            del props["_nc_hg_batch"]


def live_update_active_groom(context, props=None) -> None:
    """Refresh modifiers on the active Hair Groom Curves object immediately when a slider moves."""
    if props is None:
        props = context.scene.novacap_autorig
    if props.get("_nc_hg_batch"):
        return
    cobj = resolve_active_groom(context, props)
    if cobj is None or cobj.type != "CURVES":
        return
    body = cobj.data.surface
    if body is None or body.type != "MESH":
        body, arm = resolve_groom_targets(context, props)
    else:
        _, arm = resolve_groom_targets(context, props)
    if body is None:
        return
    preset_key = str(cobj.get(HAIRGROOM_PRESET_PROP, "LONG_WAVY"))
    m_dyn = cobj.modifiers.get(MOD_DYNAMICS)
    dyn_on = bool(m_dyn is not None and m_dyn.show_viewport)
    attach_or_update_modifier_stack(context, cobj, body, arm, preset_key, props=props, enable_dynamics=dyn_on)


def live_update_active_shader(context, props=None) -> None:
    """Refresh material on the active Hair Groom Curves object when shader preset/color/roughness changes."""
    if props is None:
        props = context.scene.novacap_autorig
    if props.get("_nc_hg_batch"):
        return
    cobj = resolve_active_groom(context, props)
    if cobj is None or cobj.type != "CURVES":
        return
    apply_shader_to_groom(context, cobj, props=props)


def apply_shader_to_groom(context, cobj: bpy.types.Object, props=None, source_mesh: Optional[bpy.types.Object] = None) -> bpy.types.Material:
    if props is None:
        props = context.scene.novacap_autorig
    skey = getattr(props, "hairgroom_shader", "GOLDEN_BLONDE")
    custom_col = None
    if skey == "AUTO_SAMPLE":
        sm = source_mesh
        if sm is None and cobj.get(HAIRGROOM_SOURCE_PROP):
            sm = bpy.data.objects.get(str(cobj.get(HAIRGROOM_SOURCE_PROP)))
        if sm is None:
            sm = resolve_source_hair_card(context, props)
        custom_col = sample_mesh_hair_color(sm)
    elif skey == "CUSTOM":
        c = getattr(props, "hairgroom_custom_color", (0.58, 0.44, 0.25))
        custom_col = (float(c[0]), float(c[1]), float(c[2]))
    rough = float(getattr(props, "hairgroom_roughness", 0.29))
    mat = build_film_hair_material(
        preset_key=skey,
        custom_color=custom_col,
        roughness_override=rough,
        mat_name=f"{HAIRGROOM_MAT_PREFIX}{cobj.name}",
    )
    cobj.data.materials.clear()
    cobj.data.materials.append(mat)
    # Match hair-tie color tastefully to hair shade (or dress if visible!)
    for to in bpy.data.objects:
        if to.get(HAIRGROOM_TIES_TAG) and to.get("nc_tie_owner") == cobj.name:
            t_col = (0.14, 0.24, 0.16)
            if skey in _SHADER_PRESETS:
                r0 = _SHADER_PRESETS[skey]["root"]
                t_col = (max(0.05, r0[0] * 0.65), max(0.05, r0[1] * 0.65), max(0.05, r0[2] * 0.65))
            _get_or_create_tie_material(t_col)
    return mat


# ---------------------------------------------------------------------------
# Core `Curves` Datablock Creation
# ---------------------------------------------------------------------------
def _create_hair_curves_object(
    name: str,
    body: bpy.types.Object,
    uv_name: str,
    guides: Sequence[Tuple[List[Vector], Tuple[float, float]]],
    col: bpy.types.Collection,
    replace_existing: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    """Create (or replace) a Blender `CURVES` hair object parented to `body` with exact local positions & barycentric UVs."""
    if replace_existing is not None and replace_existing.name in bpy.data.objects:
        old_data = replace_existing.data
        _clear_hair_ties(replace_existing.name)
        bpy.data.objects.remove(replace_existing, do_unlink=True)
        if old_data is not None and old_data.users == 0:
            bpy.data.hair_curves.remove(old_data)

    cdata = bpy.data.hair_curves.new(name)
    cdata.surface = body
    cdata.surface_uv_map = uv_name

    cobj = bpy.data.objects.new(name, cdata)
    _link_only_to_collection(cobj, col)
    cobj.parent = body
    cobj.matrix_parent_inverse = Matrix.Identity(4)
    cobj.matrix_basis = Matrix.Identity(4)

    if guides:
        mw_inv = body.matrix_world.inverted()
        sizes = [len(pts) for pts, _ in guides]
        cdata.add_curves(sizes)
        total_pts = sum(sizes)
        pos_flat = np.empty(total_pts * 3, dtype=np.float32)
        uv_flat = np.empty(len(guides) * 2, dtype=np.float32)
        p_off = 0
        for ci, (pts, uv) in enumerate(guides):
            uv_flat[ci * 2] = float(uv[0])
            uv_flat[ci * 2 + 1] = float(uv[1])
            for pw in pts:
                pl = mw_inv @ pw
                pos_flat[p_off] = pl.x
                pos_flat[p_off + 1] = pl.y
                pos_flat[p_off + 2] = pl.z
                p_off += 3
        cdata.attributes["position"].data.foreach_set("vector", pos_flat)
        uv_attr = cdata.attributes.get("surface_uv_coordinate")
        if uv_attr is None:
            uv_attr = cdata.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
        uv_attr.data.foreach_set("vector", uv_flat)
        # Set base guide radius so even un-modified curves/XPBD have physical thickness
        rad_attr = cdata.attributes.get("radius")
        if rad_attr is None:
            rad_attr = cdata.attributes.new("radius", "FLOAT", "POINT")
        rad_attr.data.foreach_set("value", np.full(total_pts, 0.0012, dtype=np.float32))
        cdata.update_tag()

    cobj[HAIRGROOM_TAG_PROP] = True
    return cobj


def _hide_existing_hair_cards(context, body: bpy.types.Object, arm: Optional[bpy.types.Object], props=None) -> Optional[bpy.types.Object]:
    """Non-destructively hide the primary existing hair-card mesh (never deletes it!) and return it."""
    src = resolve_source_hair_card(context, props)
    if src is not None and src != body:
        src.hide_viewport = True
        src.hide_render = True
        return src
    return None


# ---------------------------------------------------------------------------
# High-Level Public API (Called by Operators & Integration Tests)
# ---------------------------------------------------------------------------
def generate_hair_preset(
    context,
    preset_key: Optional[str] = None,
    part_style: Optional[str] = None,
    bangs_style: Optional[str] = None,
    replace_active: bool = True,
    hide_original_cards: Optional[bool] = None,
    apply_preset_defaults: bool = True,
    enable_dynamics: Optional[bool] = None,
    props=None,
) -> Tuple[bpy.types.Object, str]:
    """Generate a film-grade default hairstyle preset attached strictly to the character's scalp."""
    if props is None:
        props = context.scene.novacap_autorig
    body, arm = resolve_groom_targets(context, props)
    if body is None:
        raise RuntimeError("No character Body mesh found. Pick a Body Mesh in Hair Groom Studio.")

    pkey = preset_key or getattr(props, "hairgroom_preset", "LONG_WAVY")
    part = part_style or getattr(props, "hairgroom_part", "CENTER")
    bangs = bangs_style or getattr(props, "hairgroom_bangs", "CURTAIN")
    len_sc = float(getattr(props, "hairgroom_length_scale", 1.0))
    vol_sc = float(getattr(props, "hairgroom_volume", 1.0))
    n_guides = int(getattr(props, "hairgroom_guide_count", 360))
    seed = int(getattr(props, "hairgroom_seed", 42))
    hide_src = bool(getattr(props, "hairgroom_hide_original", True)) if hide_original_cards is None else bool(hide_original_cards)
    if apply_preset_defaults:
        sync_preset_sliders_to_props(props, pkey)

    safe_object_mode(context)
    old_pp = arm.data.pose_position if arm is not None else None
    if arm is not None:
        arm.data.pose_position = "REST"
        context.view_layer.update()

    try:
        extra_cols = find_extra_colliders(context, body, arm, props=props)
        anatomy = _HeadAnatomy(body, arm, extra_meshes=extra_cols)
        n_scalp_v = paint_scalp_vertex_group(body, anatomy)

        n_pts = 16 if pkey in ("LONG_WAVY", "CURLY_VOLUMINOUS", "LONG_BRAID", "HIGH_PONYTAIL", "TWIN_TAILS") else 14
        ties: List[Tuple[Vector, Vector, float]] = []
        if pkey in ("HIGH_PONYTAIL", "LOW_PONYTAIL", "TWIN_TAILS", "LONG_BRAID"):
            guides, ties = _build_gathered_preset_guides(
                anatomy, pkey, part, len_sc, vol_sc, n_guides=n_guides, n_pts=n_pts, seed=seed
            )
        else:
            guides = _build_flowing_preset_guides(
                anatomy, pkey, part, len_sc, vol_sc, n_guides=n_guides, n_pts=n_pts, seed=seed
            )

        bang_guides = _generate_bangs_guides(
            anatomy, bangs, part, len_sc, vol_sc, n_pts=12, seed=seed + 65
        )
        n_main_guides = len(guides)
        guides.extend(bang_guides)
        if not guides:
            raise RuntimeError("Could not sample scalp roots on body mesh — check mesh orientation/scale.")

        col = _ensure_collection(HAIRGROOM_COLLECTION)
        prev = resolve_active_groom(context, props) if replace_active else None
        prev_src_name = str(prev.get(HAIRGROOM_SOURCE_PROP, "")) if prev is not None else ""
        obj_name = f"NC_Hair_{pkey.title().replace('_', '')}"
        cobj = _create_hair_curves_object(obj_name, body, anatomy.uv_name, guides, col, replace_existing=prev)
        # Tag front bangs curves (`nc_is_bang = 1.0`) so XPBD dynamics keeps bangs softly styled & off the eyes!
        bang_attr = cobj.data.attributes.get("nc_is_bang")
        if bang_attr is None:
            bang_attr = cobj.data.attributes.new("nc_is_bang", "FLOAT", "CURVE")
        b_flags = np.zeros(len(guides), dtype=np.float32)
        if len(bang_guides) > 0:
            b_flags[n_main_guides:] = 1.0
        bang_attr.data.foreach_set("value", b_flags)
        cobj.data.update_tag()
        cobj[HAIRGROOM_PRESET_PROP] = pkey
        cobj[HAIRGROOM_SCALE_PROP] = float(anatomy.head_scale)

        # Remember & optionally hide original hair-card mesh non-destructively
        hidden_src = None
        if hide_src:
            hidden_src = _hide_existing_hair_cards(context, body, arm, props=props)
        if hidden_src is not None:
            cobj[HAIRGROOM_SOURCE_PROP] = hidden_src.name
        elif prev_src_name and bpy.data.objects.get(prev_src_name) is not None:
            cobj[HAIRGROOM_SOURCE_PROP] = prev_src_name

        # Build matching fabric hair-tie rings for Ponytail / Twin-Tails / Braid
        if ties and getattr(props, "hairgroom_add_ties", True):
            _create_hair_tie_objects(cobj, arm, body, ties, col)

        use_dyn = bool(getattr(props, "hairgroom_auto_dynamics", False)) if enable_dynamics is None else bool(enable_dynamics)
        attach_or_update_modifier_stack(context, cobj, body, arm, pkey, props=props, enable_dynamics=use_dyn)
        apply_shader_to_groom(context, cobj, props=props, source_mesh=hidden_src)
        configure_film_hair_render_settings(context.scene)

        props.hairgroom_active_curves = cobj
    finally:
        if arm is not None and old_pp is not None:
            arm.data.pose_position = old_pp
            context.view_layer.update()

    # Select new groom cleanly
    ensure_object_in_view_layer(context, cobj)
    safe_deselect_all(context)
    cobj.select_set(True)
    context.view_layer.objects.active = cobj

    pdef = _PRESET_DEFAULTS.get(pkey, _PRESET_DEFAULTS["LONG_WAVY"])
    est_render = len(guides) * max(4, int(round(pdef["dup_amount"] * float(getattr(props, "hairgroom_density", 1.0)))))
    msg = (
        f"Created {pkey} ({len(guides)} guides -> ~{est_render:,} render strands, "
        f"bangs={bangs}, scalp={n_scalp_v}v)"
    )
    if hidden_src is not None:
        msg += f" · hid {hidden_src.name}"
    return cobj, msg


def convert_hair_cards_to_curves(
    context,
    source_mesh: Optional[bpy.types.Object] = None,
    replace_active: bool = True,
    hide_source: Optional[bool] = None,
    max_guides: Optional[int] = None,
    props=None,
) -> Tuple[bpy.types.Object, str]:
    """Convert any existing Hair Card mesh (welded UV sheets OR disconnected cards) into clean,
    scalp-attached, film-grade Blender `Hair Curves` with auto-sampled `Principled Hair BSDF`!
    """
    if props is None:
        props = context.scene.novacap_autorig
    body, arm = resolve_groom_targets(context, props)
    if body is None:
        raise RuntimeError("No character Body mesh found. Pick a Body Mesh in Hair Groom Studio.")
    src = source_mesh or resolve_source_hair_card(context, props)
    if src is None or src.type != "MESH" or src == body:
        raise RuntimeError("No Hair Card mesh found. Select a hair mesh or assign Source Cards above.")

    hide_s = bool(getattr(props, "hairgroom_hide_original", True)) if hide_source is None else bool(hide_source)
    target_n = int(max_guides if max_guides is not None else getattr(props, "hairgroom_guide_count", 360))
    target_n = max(40, min(800, target_n))
    n_pts = 14

    safe_object_mode(context)
    old_pp = arm.data.pose_position if arm is not None else None
    if arm is not None:
        arm.data.pose_position = "REST"
        context.view_layer.update()

    try:
        anatomy = _HeadAnatomy(body, arm)
        paint_scalp_vertex_group(body, anatomy)

        me = src.data
        n_v = len(me.vertices)
        if n_v < 8:
            raise RuntimeError(f"Hair mesh '{src.name}' has too few vertices ({n_v}).")

        # World coordinates of source hair mesh in REST pose
        local_cos = np.empty(n_v * 3, dtype=np.float32)
        me.vertices.foreach_get("co", local_cos)
        local_cos = local_cos.reshape(n_v, 3)
        mw_np = np.array(src.matrix_world, dtype=np.float32)
        wco = local_cos @ mw_np[:3, :3].T + mw_np[:3, 3]

        islands, is_welded = find_hair_cards_smart(me)
        skull_c = anatomy.center
        skull_r = Vector((anatomy.rx, anatomy.ry, anatomy.rz))
        hs = anatomy.head_scale

        # Distance from skull surface gives pseudo-mobility (0 near root -> 1 near tip)
        raw_guides: List[Tuple[float, List[Vector], float]] = []
        for isl in islands:
            if len(isl) < 4:
                continue
            pts_i = wco[isl]
            # Approximate mobility from height & distance to skull center
            d_c = np.linalg.norm(pts_i - np.array([skull_c.x, skull_c.y, skull_c.z + 0.25 * skull_r.z], dtype=np.float32), axis=1)
            d_min, d_max = float(d_c.min()), float(d_c.max())
            mob_i = ((d_c - d_min) / max(1e-4, d_max - d_min)).astype(np.float32)
            traced = _trace_card_centerline(pts_i, mob_i, skull_c, segments=n_pts - 1, skull_r=skull_r)
            if traced is None:
                continue
            poly, perp_r = traced
            poly = _sanitize_guide_polyline(poly)
            chord_len = (poly[-1] - poly[0]).length
            if chord_len < 0.018 * hs:
                continue
            raw_guides.append((chord_len * (1.0 + perp_r * 10.0), poly, perp_r))

            # Wide ribbon cards spawn 2 subtle flanking strands so wide flat cards stay lush & full!
            if perp_r > 0.016 * hs and len(islands) < target_n:
                ch_dir = (poly[-1] - poly[0]).normalized()
                # Compute lateral axis across card width via covariance SVD
                ctr_i = pts_i.mean(axis=0)
                perp_pts = (pts_i - ctr_i) - np.outer((pts_i - ctr_i) @ np.array(ch_dir), np.array(ch_dir))
                if len(perp_pts) >= 4:
                    _, _, vt = np.linalg.svd(perp_pts, full_matrices=False)
                    lat = Vector((float(vt[0, 0]), float(vt[0, 1]), float(vt[0, 2])))
                    if lat.length > 1e-5:
                        lat.normalize()
                        off_mag = min(0.018 * hs, perp_r * 0.58)
                        for sgn in (-1.0, 1.0):
                            shifted = [
                                p + lat * (sgn * off_mag * (0.55 + 0.45 * (k / (n_pts - 1))))
                                for k, p in enumerate(poly)
                            ]
                            raw_guides.append((chord_len * 0.75, shifted, perp_r * 0.5))

        if not raw_guides:
            raise RuntimeError(f"Could not extract valid hair-card strands from '{src.name}'.")

        # Prioritize longer / wider silhouette cards while spatially deduplicating overcrowded roots+mids
        raw_guides.sort(key=lambda t: -t[0])
        if len(raw_guides) > target_n:
            # Greedy farthest-root/mid selection for balanced full-head coverage
            feats = np.array([
                [p[0].x, p[0].y, p[0].z, p[len(p) // 2].x, p[len(p) // 2].y, p[len(p) // 2].z, p[-1].x, p[-1].y, p[-1].z]
                for _, p, _ in raw_guides
            ], dtype=np.float32)
            chosen_idx = [0]
            min_d2 = np.sum((feats - feats[0]) ** 2, axis=1)
            for _ in range(1, target_n):
                nxt = int(np.argmax(min_d2))
                if min_d2[nxt] < (0.002 * hs) ** 2:
                    break
                chosen_idx.append(nxt)
                d2_n = np.sum((feats - feats[nxt]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2_n)
            selected = [raw_guides[i] for i in chosen_idx]
        else:
            selected = raw_guides

        # Smoothly anchor every card root onto the nearest exact `body` scalp triangle UV
        final_guides: List[Tuple[List[Vector], Tuple[float, float]]] = []
        for _, poly, _ in selected:
            r_orig = poly[0]
            hit_w, nw, uv = anatomy.nearest_surface_uv(r_orig)
            # If the card root floated far below the head (e.g. mid-back extension card), project toward upper scalp
            if (hit_w - r_orig).length > 0.045 * hs or hit_w.z < anatomy.z_nape - 0.01 * hs:
                d_to_head = (r_orig - anatomy.center)
                if d_to_head.length > 1e-5:
                    ray_res = anatomy.sample_scalp_ray(Vector((d_to_head.x, d_to_head.y, max(d_to_head.z, 0.01))).normalized())
                    if ray_res is not None:
                        hit_w, nw, uv = ray_res
            delta = hit_w - r_orig
            snapped: List[Vector] = []
            for k, p in enumerate(poly):
                tk = k / max(1, len(poly) - 1)
                # Blend root snap cleanly over first 30% so card silhouette stays faithful!
                w_snap = max(0.0, 1.0 - tk / 0.32) ** 1.5
                pk = p + delta * w_snap
                if k > 0:
                    pk = anatomy.push_outside_body(pk, 0.0022 * hs, avoid_face=False)
                snapped.append(pk)
            snapped = _smooth_polyline(snapped, passes=1, weight=0.22)
            final_guides.append((snapped, uv))

        col = _ensure_collection(HAIRGROOM_COLLECTION)
        prev = resolve_active_groom(context, props) if replace_active else None
        obj_name = f"NC_HairCurves_{src.name[:24]}"
        sync_preset_sliders_to_props(props, "CONVERTED_CARDS")

        cobj = _create_hair_curves_object(obj_name, body, anatomy.uv_name, final_guides, col, replace_existing=prev)
        cobj[HAIRGROOM_PRESET_PROP] = "CONVERTED_CARDS"
        cobj[HAIRGROOM_SCALE_PROP] = float(anatomy.head_scale)
        cobj[HAIRGROOM_SOURCE_PROP] = src.name

        if hide_s:
            src.hide_viewport = True
            src.hide_render = True

        use_dyn = bool(getattr(props, "hairgroom_auto_dynamics", False))
        attach_or_update_modifier_stack(context, cobj, body, arm, "CONVERTED_CARDS", props=props, enable_dynamics=use_dyn)

        # Auto-sample source card BaseColor unless user explicitly switched shader
        prev_shader = getattr(props, "hairgroom_shader", "GOLDEN_BLONDE")
        props["_nc_hg_batch"] = 1
        try:
            props.hairgroom_shader = "AUTO_SAMPLE"
        finally:
            if "_nc_hg_batch" in props:
                del props["_nc_hg_batch"]
        apply_shader_to_groom(context, cobj, props=props, source_mesh=src)
        configure_film_hair_render_settings(context.scene)

        props.hairgroom_active_curves = cobj
        props.hairgroom_source_card = src
    finally:
        if arm is not None and old_pp is not None:
            arm.data.pose_position = old_pp
            context.view_layer.update()

    ensure_object_in_view_layer(context, cobj)
    safe_deselect_all(context)
    cobj.select_set(True)
    context.view_layer.objects.active = cobj

    mode_lbl = "welded sheets" if is_welded else "cards"
    est_render = len(final_guides) * max(4, int(round(_PRESET_DEFAULTS["CONVERTED_CARDS"]["dup_amount"] * float(getattr(props, "hairgroom_density", 1.0)))))
    return cobj, f"Converted {len(islands)} {mode_lbl} -> {len(final_guides)} guides (~{est_render:,} film strands)"


def add_empty_hair_groom(context, props=None) -> Tuple[bpy.types.Object, str]:
    """Create a blank scalp-attached `Hair Curves` groom ready for immediate `Curves Sculpt Mode` painting."""
    if props is None:
        props = context.scene.novacap_autorig
    body, arm = resolve_groom_targets(context, props)
    if body is None:
        raise RuntimeError("No character Body mesh found. Pick a Body Mesh in Hair Groom Studio.")
    safe_object_mode(context)
    old_pp = arm.data.pose_position if arm is not None else None
    if arm is not None:
        arm.data.pose_position = "REST"
        context.view_layer.update()
    try:
        anatomy = _HeadAnatomy(body, arm)
        paint_scalp_vertex_group(body, anatomy)
        col = _ensure_collection(HAIRGROOM_COLLECTION)
        cobj = _create_hair_curves_object("NC_Hair_CustomGroom", body, anatomy.uv_name, [], col, replace_existing=None)
        cobj[HAIRGROOM_PRESET_PROP] = "LONG_WAVY"
        cobj[HAIRGROOM_SCALE_PROP] = float(anatomy.head_scale)
        # Attach Deform-on-Surface + Profile so every hand-added strand tracks the rig & has soft taper!
        m_def = cobj.modifiers.new(MOD_DEFORM_SURF, "NODES")
        m_def.node_group = _get_or_create_deform_surface_ng()
        m_def.show_expanded = False
        ngs = _ensure_node_groups("procedural_hair_node_assets.blend", ("Set Hair Curve Profile",))
        if ngs.get("Set Hair Curve Profile") is not None:
            m_pr = cobj.modifiers.new(MOD_PROFILE, "NODES")
            m_pr.node_group = ngs["Set Hair Curve Profile"]
            m_pr.show_expanded = False
            _set_gn_mod_input(m_pr, "Replace Radius", True)
            _set_gn_mod_input(m_pr, "Radius", 0.0008 * anatomy.head_scale)
            _set_gn_mod_input(m_pr, "Factor Min", 0.12)
            _set_gn_mod_input(m_pr, "Factor Max", 1.0)
        apply_shader_to_groom(context, cobj, props=props)
        configure_film_hair_render_settings(context.scene)
        props.hairgroom_active_curves = cobj
    finally:
        if arm is not None and old_pp is not None:
            arm.data.pose_position = old_pp
            context.view_layer.update()

    ensure_object_in_view_layer(context, cobj)
    safe_deselect_all(context)
    cobj.select_set(True)
    context.view_layer.objects.active = cobj
    return cobj, "Created blank scalp-attached Hair Groom — enter Sculpt Mode & use Add/Comb brushes!"


def setup_hair_dynamics(
    context,
    cobj: Optional[bpy.types.Object] = None,
    enable: bool = True,
    props=None,
) -> str:
    """Attach/update (or disable) native Blender 5.2 XPBD Hair Dynamics on the active groom's guides."""
    if props is None:
        props = context.scene.novacap_autorig
    target = cobj or resolve_active_groom(context, props)
    if target is None or target.type != "CURVES":
        raise RuntimeError("No Hair Groom Curves object found. Create a preset or convert hair cards first.")
    if enable and not supports_native_hair_dynamics():
        raise RuntimeError(f"Native XPBD Hair Dynamics requires Blender 5.0+ (current: {bpy.app.version_string}).")

    body = target.data.surface
    body_fb, arm = resolve_groom_targets(context, props)
    if body is None:
        body = body_fb
    if body is None:
        raise RuntimeError("Hair Groom has no attached Body surface mesh.")

    # Ensure `rest_position` is present on body for 0.00 mm XPBD root tracking
    old_pp = arm.data.pose_position if arm is not None else None
    if arm is not None and "rest_position" not in body.data.attributes:
        arm.data.pose_position = "REST"
        context.view_layer.update()
        _ensure_body_uv_and_rest_position(body)
        arm.data.pose_position = old_pp
        context.view_layer.update()

    pkey = str(target.get(HAIRGROOM_PRESET_PROP, "LONG_WAVY"))
    attach_or_update_modifier_stack(context, target, body, arm, pkey, props=props, enable_dynamics=enable)
    clear_hair_dynamics_cache(context, target)
    if enable:
        extra = find_extra_colliders(context, body, arm, props=props)
        col_txt = f"body + {len(extra)} garment(s)" if extra else "body"
        return f"XPBD Hair Dynamics active on {len(target.data.curves)} guides (colliders: {col_txt})."
    return "XPBD Hair Dynamics disabled (Deform Curves on Surface re-enabled)."


def bake_hair_dynamics_cache(
    context,
    cobj: Optional[bpy.types.Object] = None,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
    props=None,
) -> str:
    """Bake the native Blender 5.2 Simulation Nodes XPBD cache on `cobj` across the target frame range."""
    if props is None:
        props = context.scene.novacap_autorig
    target = cobj or resolve_active_groom(context, props)
    if target is None or target.type != "CURVES":
        raise RuntimeError("No active Hair Groom Curves object to bake.")
    m_dyn = target.modifiers.get(MOD_DYNAMICS)
    if m_dyn is None or not m_dyn.show_viewport:
        setup_hair_dynamics(context, target, enable=True, props=props)

    safe_object_mode(context)
    ensure_object_in_view_layer(context, target)
    safe_deselect_all(context)
    target.select_set(True)
    context.view_layer.objects.active = target

    sc = context.scene
    old_fs, old_fe = sc.frame_start, sc.frame_end
    if frame_start is not None and frame_end is not None:
        fs, fe = int(frame_start), int(frame_end)
    elif getattr(props, "hairgroom_dyn_use_custom_range", False):
        fs = int(getattr(props, "hairgroom_dyn_frame_start", old_fs))
        fe = int(getattr(props, "hairgroom_dyn_frame_end", old_fe))
    else:
        fs, fe = old_fs, old_fe
    fe = max(fs + 1, fe)

    # Clear old cache first so new settings take effect cleanly
    try:
        bpy.ops.object.simulation_nodes_cache_delete(selected=True)
    except Exception:
        pass

    sc.frame_start = fs
    sc.frame_end = fe
    try:
        res = bpy.ops.object.simulation_nodes_cache_bake(selected=True)
        if "FINISHED" not in res:
            raise RuntimeError(f"Bake returned {res}")
    finally:
        sc.frame_start = old_fs
        sc.frame_end = old_fe

    return f"Baked XPBD Hair Dynamics cache for '{target.name}' (frames {fs}..{fe})."


def clear_hair_dynamics_cache(context, cobj: Optional[bpy.types.Object] = None) -> bool:
    """Clear the Simulation Nodes XPBD cache on `cobj`."""
    target = cobj or resolve_active_groom(context)
    if target is None or target.type != "CURVES":
        return False
    prev_act = getattr(context.view_layer.objects, "active", None)
    prev_sel = [o for o in context.scene.objects if o.select_get()]
    try:
        ensure_object_in_view_layer(context, target)
        safe_deselect_all(context)
        target.select_set(True)
        context.view_layer.objects.active = target
        bpy.ops.object.simulation_nodes_cache_delete(selected=True)
        return True
    except Exception:
        return False
    finally:
        try:
            safe_deselect_all(context)
            for o in prev_sel:
                if o.name in context.scene.objects:
                    o.select_set(True)
            if prev_act is not None and prev_act.name in context.scene.objects:
                context.view_layer.objects.active = prev_act
        except Exception:
            pass


def remove_hair_groom(context, cobj: Optional[bpy.types.Object] = None, restore_source: bool = True, props=None) -> str:
    """Cleanly remove a Nova Cap Hair Groom, its hair ties & wrapper node tree, restoring any hidden source hair mesh."""
    if props is None:
        props = context.scene.novacap_autorig
    target = cobj or resolve_active_groom(context, props)
    if target is None:
        return "No active Hair Groom to remove."

    safe_object_mode(context)
    t_name = target.name
    src_name = str(target.get(HAIRGROOM_SOURCE_PROP, ""))
    wname = f"NC_HairGroom_XPBD_{t_name}"
    cdata = target.data if target.type == "CURVES" else None

    _clear_hair_ties(t_name)
    bpy.data.objects.remove(target, do_unlink=True)
    if cdata is not None and cdata.users == 0:
        bpy.data.hair_curves.remove(cdata)

    wng = bpy.data.node_groups.get(wname)
    if wng is not None and wng.users == 0:
        bpy.data.node_groups.remove(wng)

    col = bpy.data.collections.get(HAIRGROOM_COLLECTION)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)

    restored_msg = ""
    if restore_source and src_name:
        src = bpy.data.objects.get(src_name)
        if src is not None:
            src.hide_viewport = False
            src.hide_render = False
            restored_msg = f" · restored '{src_name}'"

    if props.hairgroom_active_curves == target or props.hairgroom_active_curves is None:
        props.hairgroom_active_curves = resolve_active_groom(context, props)

    return f"Removed Hair Groom '{t_name}'{restored_msg}."


def is_dynamics_enabled(cobj: Optional[bpy.types.Object]) -> bool:
    if cobj is None or cobj.type != "CURVES":
        return False
    m = cobj.modifiers.get(MOD_DYNAMICS)
    return bool(m is not None and m.show_viewport)


# ---------------------------------------------------------------------------
# Blender Operators
# ---------------------------------------------------------------------------
class NOVACAP_OT_hairgroom_generate_preset(bpy.types.Operator):
    """Generate a film-grade default hairstyle preset attached to the character's scalp"""

    bl_idname = "novacap.hairgroom_generate_preset"
    bl_label = "Apply Hairstyle Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.StringProperty(default="")  # type: ignore
    replace_existing: bpy.props.BoolProperty(default=True)  # type: ignore

    def execute(self, context):
        props = context.scene.novacap_autorig
        pkey = self.preset or props.hairgroom_preset
        if self.preset:
            props.hairgroom_preset = self.preset
        try:
            _, msg = generate_hair_preset(
                context,
                preset_key=pkey,
                replace_active=self.replace_existing,
                props=props,
            )
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class NOVACAP_OT_hairgroom_convert_cards(bpy.types.Operator):
    """Convert an existing Hair Card mesh into real individual film Hair Curves strands"""

    bl_idname = "novacap.hairgroom_convert_cards"
    bl_label = "Convert Cards to Real Hair"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        try:
            _, msg = convert_hair_cards_to_curves(context, props=props)
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class NOVACAP_OT_hairgroom_add_empty(bpy.types.Operator):
    """Add a blank scalp-attached Hair Curves object ready for hand-sculpting with Add/Comb brushes"""

    bl_idname = "novacap.hairgroom_add_empty"
    bl_label = "Blank Scalp Groom"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        try:
            _, msg = add_empty_hair_groom(context, props=props)
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class NOVACAP_OT_hairgroom_toggle_sculpt(bpy.types.Operator):
    """Toggle Curves Sculpt Mode on the active Hair Groom for direct Comb/Add/Cut hand-polishing"""

    bl_idname = "novacap.hairgroom_toggle_sculpt"
    bl_label = "Toggle Hair Sculpt Mode"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        cobj = resolve_active_groom(context, props)
        if cobj is None:
            self.report({"WARNING"}, "No active Hair Groom Curves object found.")
            return {"CANCELLED"}
        ensure_object_in_view_layer(context, cobj)
        if context.mode == "SCULPT_CURVES" and context.active_object == cobj:
            bpy.ops.object.mode_set(mode="OBJECT")
            self.report({"INFO"}, "Exited Hair Sculpt Mode.")
            return {"FINISHED"}
        safe_object_mode(context)
        safe_deselect_all(context)
        cobj.select_set(True)
        context.view_layer.objects.active = cobj
        try:
            bpy.ops.object.mode_set(mode="SCULPT_CURVES")
            self.report({"INFO"}, "Curves Sculpt Mode active — use Comb, Snake Hook, Grow/Shrink & Puff brushes!")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Could not enter Curves Sculpt Mode: {exc}")
            return {"CANCELLED"}


class NOVACAP_OT_hairgroom_apply_shader(bpy.types.Operator):
    """Apply or refresh the dual-output Cycles/EEVEE film hair shader on the active groom"""

    bl_idname = "novacap.hairgroom_apply_shader"
    bl_label = "Apply Film Hair Shader"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        cobj = resolve_active_groom(context, props)
        if cobj is None:
            self.report({"WARNING"}, "No active Hair Groom Curves object found.")
            return {"CANCELLED"}
        mat = apply_shader_to_groom(context, cobj, props=props)
        configure_film_hair_render_settings(context.scene)
        self.report({"INFO"}, f"Applied film shader '{mat.name}' ({props.hairgroom_shader}).")
        return {"FINISHED"}


class NOVACAP_OT_hairgroom_setup_dynamics(bpy.types.Operator):
    """Enable, update, or disable native Blender 5.2 XPBD Hair Dynamics on the groom's guide curves"""

    bl_idname = "novacap.hairgroom_setup_dynamics"
    bl_label = "Apply XPBD Dynamics"
    bl_options = {"REGISTER", "UNDO"}

    enable: bpy.props.BoolProperty(default=True)  # type: ignore

    def execute(self, context):
        props = context.scene.novacap_autorig
        try:
            msg = setup_hair_dynamics(context, enable=self.enable, props=props)
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class NOVACAP_OT_hairgroom_bake_dynamics(bpy.types.Operator):
    """Bake Blender 5.2 XPBD Hair Dynamics simulation cache across the timeline (or custom range)"""

    bl_idname = "novacap.hairgroom_bake_dynamics"
    bl_label = "Bake Hair Physics"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        try:
            msg = bake_hair_dynamics_cache(context, props=props)
            props.status_message = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class NOVACAP_OT_hairgroom_clear_bake(bpy.types.Operator):
    """Clear the baked XPBD Hair Dynamics cache on the active groom"""

    bl_idname = "novacap.hairgroom_clear_bake"
    bl_label = "Clear Hair Bake"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok = clear_hair_dynamics_cache(context)
        if ok:
            self.report({"INFO"}, "Cleared XPBD Hair Dynamics cache.")
            return {"FINISHED"}
        self.report({"WARNING"}, "No active Hair Groom cache to clear.")
        return {"CANCELLED"}


class NOVACAP_OT_hairgroom_paint_scalp(bpy.types.Operator):
    """Auto-paint `NC_Hair_Scalp` vertex group on Body mesh and toggle Weight Paint for inspection/touch-up"""

    bl_idname = "novacap.hairgroom_paint_scalp"
    bl_label = "Inspect / Paint Scalp"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        body, arm = resolve_groom_targets(context, props)
        if body is None:
            self.report({"WARNING"}, "No character Body mesh found.")
            return {"CANCELLED"}
        ensure_object_in_view_layer(context, body)
        if context.mode == "PAINT_WEIGHT" and context.active_object == body:
            bpy.ops.object.mode_set(mode="OBJECT")
            self.report({"INFO"}, "Exited Scalp Weight Paint.")
            return {"FINISHED"}
        safe_object_mode(context)
        if HAIRGROOM_SCALP_VG not in body.vertex_groups:
            old_pp = arm.data.pose_position if arm is not None else None
            if arm is not None:
                arm.data.pose_position = "REST"
                context.view_layer.update()
            try:
                anatomy = _HeadAnatomy(body, arm)
                paint_scalp_vertex_group(body, anatomy)
            finally:
                if arm is not None and old_pp is not None:
                    arm.data.pose_position = old_pp
                    context.view_layer.update()
        vg = body.vertex_groups.get(HAIRGROOM_SCALP_VG)
        if vg is not None:
            body.vertex_groups.active_index = vg.index
        safe_deselect_all(context)
        body.select_set(True)
        context.view_layer.objects.active = body
        try:
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        except Exception:
            pass
        self.report({"INFO"}, f"Active vertex group: {HAIRGROOM_SCALP_VG} (red = scalp, blue = face/body).")
        return {"FINISHED"}


class NOVACAP_OT_hairgroom_toggle_source(bpy.types.Operator):
    """Show or hide the original hair-card mesh for instant A/B comparison"""

    bl_idname = "novacap.hairgroom_toggle_source"
    bl_label = "Toggle Original Hair"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        cobj = resolve_active_groom(context, props)
        src = None
        if cobj is not None and cobj.get(HAIRGROOM_SOURCE_PROP):
            src = bpy.data.objects.get(str(cobj.get(HAIRGROOM_SOURCE_PROP)))
        if src is None:
            src = getattr(props, "hairgroom_source_card", None)
        if src is None:
            self.report({"WARNING"}, "No original hair-card mesh recorded.")
            return {"CANCELLED"}
        new_hide = not src.hide_viewport
        src.hide_viewport = new_hide
        src.hide_render = new_hide
        self.report({"INFO"}, f"{'Hid' if new_hide else 'Shown'} original hair mesh '{src.name}'.")
        return {"FINISHED"}


class NOVACAP_OT_hairgroom_remove(bpy.types.Operator):
    """Remove the active Hair Groom Curves object and restore the hidden original hair mesh"""

    bl_idname = "novacap.hairgroom_remove"
    bl_label = "Remove Hair Groom"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        msg = remove_hair_groom(context, props=props)
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}
