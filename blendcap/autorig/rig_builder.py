"""Native Nova Cap Armature Generator (Body + 30 Fingers + Face / Eyes / Teeth / Tongue).

Generates a clean, anatomically rolled Blender armature whose bone names and hierarchy
match Nova Cap's exact native BVH skeleton (`pipeline/body_skeleton.py` + `face_calibration.json`),
eliminating bone-conversion distortion during mocap retargeting.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .markers import (
    auto_detect_character_meshes,
    auto_place_all_markers,
    build_world_bvhtree,
    compute_eye_centers_from_meshes,
    compute_teeth_split_z,
    ensure_object_in_view_layer,
    get_marker_pos,
    get_mesh_islands,
    get_world_bbox,
    safe_deselect_all,
    safe_object_mode,
)

# Exact bone sets for organized bone collections & skinning roles
EYE_BONES = ("LeftEye", "RightEye")
TEETH_BONES = ("UpperTeeth", "LowerTeeth")
TONGUE_BONES = ("Tongue", "Tongue1", "Tongue2")
NON_BODY_SKIN_BONES = ("Root",) + EYE_BONES + TEETH_BONES + TONGUE_BONES

EYELID_VISOR_BONES = (
    "LeftUpperLid_Def", "LeftLowerLid_Def",
    "RightUpperLid_Def", "RightLowerLid_Def",
)

FACIAL_SURFACE_BONES = (
    "LeftUpperLid", "LeftLowerLid", "RightUpperLid", "RightLowerLid",
    "LeftBrow", "LeftBrow1", "LeftBrow2", "LeftBrow3", "LeftBrowInner",
    "RightBrow", "RightBrow1", "RightBrow2", "RightBrow3", "RightBrowInner",
    "UpperLip", "LeftUpperLip", "RightUpperLip",
    "LowerLip", "LeftLowerLip", "RightLowerLip",
    "LeftMouthCorner", "RightMouthCorner",
    "LeftCheekUpper", "RightCheekUpper", "LeftCheekLower", "RightCheekLower",
    "Chin", "Chin1",
    "Nose", "Nose1", "Nose2", "LeftNostril", "RightNostril",
) + EYELID_VISOR_BONES

FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def _safe_tail(head: Vector, tail: Vector, fallback_dir: Vector, min_len: float = 0.006) -> Vector:
    if (tail - head).length < min_len:
        d = fallback_dir.normalized() if fallback_dir.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        return head + d * min_len
    return tail


def _build_main_skin_bvhtree(body: bpy.types.Object) -> Optional[BVHTree]:
    """Build a world-space BVHTree over ONLY the main skin island (excluding loose eyelashes/caruncles)."""
    if body is None or body.type != "MESH" or not body.data.polygons:
        return None
    me = body.data
    mw = body.matrix_world
    islands = get_mesh_islands(body)
    main_verts = set(islands[0]["vert_indices"]) if islands else set(range(len(me.vertices)))
    # Exclude polygons with eyelash materials (even if welded on some meshes)
    lash_slots = {
        idx for idx, mat in enumerate(me.materials)
        if mat is not None and "lash" in mat.name.lower()
    }
    verts_w = [mw @ v.co for v in me.vertices]
    polys = [
        tuple(p.vertices)
        for p in me.polygons
        if p.material_index not in lash_slots and p.vertices[0] in main_verts
    ]
    if not polys:
        return build_world_bvhtree(body)
    return BVHTree.FromPolygons(verts_w, polys)


def _snap_front_surface(tree, pt: Vector, span: float = 0.20, max_y: Optional[float] = None) -> Vector:
    """Snap a facial landmark cleanly onto the front (-Y facing) exterior head skin surface."""
    if tree is None:
        return pt.copy()
    hit, nrm, _, _ = tree.ray_cast(Vector((pt.x, pt.y - span, pt.z)), Vector((0.0, 1.0, 0.0)), span * 2.0)
    if hit is not None and abs(hit.y - pt.y) < span * 0.9:
        if max_y is None or hit.y <= max_y:
            if nrm is None or nrm.y < 0.25:
                return hit
    return pt.copy()


def _estimate_eye_front_and_radius(props, eye_l: Vector, eye_r: Vector, ipd: float, mid_x: float) -> Tuple[float, float]:
    """Return (eye_front_y, eye_rad_z) from assigned eye mesh(es), falling back to IPD proportions."""
    eye_objs = []
    if props.eye_mode == "COMBINED" and props.eye_combined_mesh and props.eye_combined_mesh.type == "MESH":
        eye_objs.append(props.eye_combined_mesh)
    elif props.eye_mode == "SEPARATE":
        if props.eye_left_mesh and props.eye_left_mesh.type == "MESH":
            eye_objs.append(props.eye_left_mesh)
        if props.eye_right_mesh and props.eye_right_mesh.type == "MESH":
            eye_objs.append(props.eye_right_mesh)

    front_ys = []
    rads = []
    for eo in eye_objs:
        mn, mx = get_world_bbox(eo)
        front_ys.append(mn.y)
        rads.append(0.5 * (mx.z - mn.z))

    if front_ys and rads:
        return min(front_ys), max(0.008, sum(rads) / len(rads))
    rad = max(0.010, 0.20 * ipd)
    return min(eye_l.y, eye_r.y) - rad, rad


def _find_eyelid_rims(
    face_tree: Optional[BVHTree],
    eye_c: Vector,
    eye_front_y: float,
    eye_rad_z: float,
    ipd: float,
    span: float,
) -> Tuple[Vector, Vector]:
    """Scan vertically from eyeball center to locate exact front upper & lower eyelid skin margins.

    Prevents rays from shooting straight through open eye sockets onto the back socket wall!
    """
    fallback_dz = max(0.007, 0.14 * ipd)
    fallback_y = min(eye_front_y - 0.001, eye_c.y - eye_rad_z)
    up_pt = Vector((eye_c.x, fallback_y, eye_c.z + fallback_dz))
    lo_pt = Vector((eye_c.x, fallback_y, eye_c.z - fallback_dz))
    if face_tree is None:
        return up_pt, lo_pt

    # Valid front eyelid skin must sit IN FRONT of the eyeball's front hemisphere (never behind center!)
    y_max_valid = eye_front_y + max(0.010, 0.42 * eye_rad_z)
    max_scan = max(0.42 * ipd, 1.35 * eye_rad_z)
    step = 0.0012

    def _scan(sign_z: float) -> Optional[Vector]:
        z_off = 0.002
        while z_off <= max_scan:
            z_test = eye_c.z + sign_z * z_off
            hit, nrm, _, _ = face_tree.ray_cast(
                Vector((eye_c.x, eye_front_y - span, z_test)),
                Vector((0.0, 1.0, 0.0)),
                span * 2.0,
            )
            if hit is not None and hit.y <= y_max_valid and (nrm is None or nrm.y < -0.10):
                # Step slightly onto the solid lid margin (1.5mm past the sharp opening edge)
                z_solid = z_test + sign_z * 0.0015
                hit2, nrm2, _, _ = face_tree.ray_cast(
                    Vector((eye_c.x, eye_front_y - span, z_solid)),
                    Vector((0.0, 1.0, 0.0)),
                    span * 2.0,
                )
                if hit2 is not None and hit2.y <= y_max_valid and (nrm2 is None or nrm2.y < -0.10):
                    return hit2
                return hit
            z_off += step
        return None

    found_up = _scan(+1.0)
    found_lo = _scan(-1.0)
    if found_up is not None:
        up_pt = found_up
    if found_lo is not None:
        lo_pt = found_lo
    return up_pt, lo_pt


def _assign_bone_collection(arm_data: bpy.types.Armature, bone_name: str, coll_name: str):
    """Assign bone to a Blender 4.2+ / 5.2 BoneCollection cleanly."""
    if not hasattr(arm_data, "collections"):
        return
    coll = arm_data.collections.get(coll_name)
    if coll is None:
        coll = arm_data.collections.new(coll_name)
    b = arm_data.bones.get(bone_name)
    if b is not None:
        coll.assign(b)


def _assign_bone_color(arm_obj: bpy.types.Object, bone_name: str, palette: str):
    """Color-code bones (Left=Blue, Right=Red, Center=Yellow, Face=Purple)."""
    b = arm_obj.data.bones.get(bone_name)
    if b is not None and hasattr(b, "color"):
        try:
            b.color.palette = palette
        except Exception:
            pass
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is not None and hasattr(pb, "color"):
        try:
            pb.color.palette = palette
        except Exception:
            pass


def build_novacap_rig(context) -> Tuple[bool, str, Optional[bpy.types.Object]]:
    """Build (or rebuild) the native Nova Cap armature from placed Smart Markers."""
    scene = context.scene
    props = scene.novacap_autorig
    body = props.body_mesh
    if body is None or body.type != "MESH" or body.name not in scene.objects:
        auto_detect_character_meshes(context)
        body = props.body_mesh
    if body is None or body.type != "MESH" or body.name not in scene.objects:
        return False, "Assign a Body Mesh in this scene first.", None

    # Ensure core markers exist — auto-place if user hasn't placed any yet!
    if get_marker_pos("spine_root") is None or get_marker_pos("neck") is None:
        ok, msg = auto_place_all_markers(context)
        if not ok:
            return False, msg, None

    b_min, b_max = get_world_bbox(body)
    H = max(0.2, b_max.z - b_min.z)
    mid_x = 0.5 * (b_min.x + b_max.x)
    floor_z = b_min.z
    tree = build_world_bvhtree(body)

    def _m(key: str, fallback: Vector) -> Vector:
        p = get_marker_pos(key)
        return p if p is not None else fallback.copy()

    def _mirror_x(p: Vector) -> Vector:
        return Vector((2.0 * mid_x - p.x, p.y, p.z))

    # --- Read / derive all key joint coordinates in world space ---
    head_top = _m("head_top", Vector((mid_x, 0.5 * (b_min.y + b_max.y), b_max.z)))
    neck = _m("neck", Vector((mid_x, head_top.y, floor_z + 0.835 * H)))
    chin = _m("chin", Vector((mid_x, neck.y - 0.055 * H, neck.z + 0.03 * H)))
    spine_root = _m("spine_root", Vector((mid_x, neck.y, floor_z + 0.52 * H)))

    # Head pivot sits cleanly above neck base (between neck and chin/ear base)
    head_base = neck.lerp(Vector((mid_x, neck.y, chin.z + 0.025 * H)), 0.85)
    if head_base.z <= neck.z + 0.015 * H:
        head_base = neck + Vector((0.0, 0.0, 0.035 * H))

    # Spine chain: Hips -> Spine -> Spine1 -> Spine2 -> Spine3 -> Neck -> Head
    # (Matches exact Nova Cap BVH spine segment count!)
    sp_pts = [
        spine_root,                             # Hips head
        spine_root.lerp(neck, 0.18),            # Spine head
        spine_root.lerp(neck, 0.40),            # Spine1 head
        spine_root.lerp(neck, 0.62),            # Spine2 head
        spine_root.lerp(neck, 0.82),            # Spine3 head
        neck,                                   # Neck head
        head_base,                              # Head head
        head_top,                               # Head tail
    ]

    # Limbs (Left = +X, Right = -X)
    hip_l = _m("hip_l", spine_root + Vector((+0.055 * H, 0.0, -0.02 * H)))
    ankle_l = _m("ankle_l", Vector((hip_l.x, spine_root.y, floor_z + 0.052 * H)))
    knee_l = _m("knee_l", hip_l.lerp(ankle_l, 0.48) + Vector((0.0, -0.006 * H, 0.0)))
    toe_l = _m("toe_l", Vector((ankle_l.x, ankle_l.y - 0.08 * H, floor_z + 0.014 * H)))

    hip_r = _m("hip_r", _mirror_x(hip_l))
    knee_r = _m("knee_r", _mirror_x(knee_l))
    ankle_r = _m("ankle_r", _mirror_x(ankle_l))
    toe_r = _m("toe_r", _mirror_x(toe_l))

    shoulder_l = _m("shoulder_l", Vector((mid_x + 0.095 * H, neck.y, neck.z - 0.022 * H)))
    wrist_l = _m("wrist_l", shoulder_l + Vector((+0.30 * H, 0.0, -0.08 * H)))
    elbow_l = _m("elbow_l", shoulder_l.lerp(wrist_l, 0.48) + Vector((0.0, 0.005 * H, 0.0)))

    shoulder_r = _m("shoulder_r", _mirror_x(shoulder_l))
    elbow_r = _m("elbow_r", _mirror_x(elbow_l))
    wrist_r = _m("wrist_r", _mirror_x(wrist_l))

    # Clavicle inner root near top sternum/Spine3
    clav_l_head = Vector((mid_x + 0.018 * H, sp_pts[4].y - 0.012 * H, sp_pts[4].z + 0.012 * H))
    clav_r_head = _mirror_x(clav_l_head)

    # Hand tail direction (points toward Middle knuckle or extends along forearm)
    mid_base_l = get_marker_pos("middle_base_l")
    mid_base_r = get_marker_pos("middle_base_r")
    hand_tail_l = mid_base_l if mid_base_l is not None else (wrist_l + (wrist_l - elbow_l).normalized() * (0.052 * H))
    hand_tail_r = mid_base_r if mid_base_r is not None else (wrist_r + (wrist_r - elbow_r).normalized() * (0.052 * H))

    # --- Create or safely reuse Armature in the active ViewLayer ---
    rig_name = (props.rig_name or "NovaCap_Rig").strip() or "NovaCap_Rig"
    arm_obj = scene.objects.get(rig_name)
    if arm_obj is None and props.generated_rig is not None and props.generated_rig.name in scene.objects and props.generated_rig.type == "ARMATURE":
        arm_obj = props.generated_rig
    if arm_obj is None:
        orphan = bpy.data.objects.get(rig_name)
        if orphan is not None and orphan.type == "ARMATURE":
            arm_obj = orphan

    if arm_obj is not None and arm_obj.type == "ARMATURE":
        arm_data = arm_obj.data
    else:
        arm_data = bpy.data.armatures.new(rig_name)
        arm_obj = bpy.data.objects.new(rig_name, arm_data)
        scene.collection.objects.link(arm_obj)

    if not ensure_object_in_view_layer(context, arm_obj):
        return False, f"Could not bring armature '{arm_obj.name}' into active ViewLayer.", None

    arm_obj.location = Vector((0.0, 0.0, 0.0))
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    arm_obj.show_in_front = True
    arm_data.display_type = "OCTAHEDRAL"
    arm_data.pose_position = "POSE"

    # Switch cleanly to Edit Mode on our armature (works from ANY mode / ViewLayer state!)
    safe_object_mode(context)
    safe_deselect_all(context)
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones
    for b in list(eb):
        eb.remove(b)

    bone_groups: Dict[str, List[str]] = {
        "Body": [],
        "Fingers": [],
        "Eyes & Mouth": [],
        "Face Expression": [],
    }
    bone_colors: Dict[str, str] = {}

    def _add_bone(
        name: str,
        head: Vector,
        tail: Vector,
        parent_name: Optional[str] = None,
        connected: bool = False,
        deform: bool = True,
        roll_axis: Optional[Vector] = None,
        group: str = "Body",
        color: str = "THEME09",
    ):
        b = eb.new(name)
        b.head = head.copy()
        b.tail = _safe_tail(head, tail, roll_axis or Vector((0.0, -1.0, 0.0)))
        if parent_name and parent_name in eb:
            b.parent = eb[parent_name]
            b.use_connect = connected
        b.use_deform = deform
        if roll_axis is not None and roll_axis.length > 1e-6:
            b.align_roll(roll_axis)
        bone_groups.setdefault(group, []).append(name)
        bone_colors[name] = color
        return b

    # --- 1. Root & Spine Chain ---
    root_origin = Vector((mid_x, spine_root.y, floor_z))
    _add_bone(
        "Root", root_origin, root_origin + Vector((0.0, -0.14 * H, 0.0)),
        parent_name=None, connected=False, deform=False,
        roll_axis=Vector((0.0, 0.0, 1.0)), group="Body", color="THEME09",
    )
    _add_bone("Hips",   sp_pts[0], sp_pts[1], "Root",   False, True, Vector((0, -1, 0)), "Body", "THEME09")
    _add_bone("Spine",  sp_pts[1], sp_pts[2], "Hips",   True,  True, Vector((0, -1, 0)), "Body", "THEME09")
    _add_bone("Spine1", sp_pts[2], sp_pts[3], "Spine",  True,  True, Vector((0, -1, 0)), "Body", "THEME09")
    _add_bone("Spine2", sp_pts[3], sp_pts[4], "Spine1", True,  True, Vector((0, -1, 0)), "Body", "THEME09")
    _add_bone("Spine3", sp_pts[4], sp_pts[5], "Spine2", True,  True, Vector((0, -1, 0)), "Body", "THEME09")
    _add_bone("Neck",   sp_pts[5], sp_pts[6], "Spine3", True,  True, Vector((0, -1, 0)), "Body", "THEME09")
    _add_bone("Head",   sp_pts[6], sp_pts[7], "Neck",   True,  True, Vector((0, -1, 0)), "Body", "THEME09")

    # --- 2. Legs (Left +X = Blue, Right -X = Red) ---
    for side, col_t, hp, kn, ak, to in (
        ("Left",  "THEME04", hip_l, knee_l, ankle_l, toe_l),
        ("Right", "THEME01", hip_r, knee_r, ankle_r, toe_r),
    ):
        _add_bone(f"{side}UpLeg", hp, kn, "Hips", False, True, Vector((0, -1, 0)), "Body", col_t)
        _add_bone(f"{side}Leg",   kn, ak, f"{side}UpLeg", True, True, Vector((0, -1, 0)), "Body", col_t)
        _add_bone(f"{side}Foot",  ak, to, f"{side}Leg", True, True, Vector((0, 0, 1)), "Body", col_t)
        toe_dir = Vector((to.x - ak.x, to.y - ak.y, 0.0))
        if toe_dir.length < 1e-4:
            toe_dir = Vector((0.0, -1.0, 0.0))
        toe_end = to + toe_dir.normalized() * (0.036 * H)
        _add_bone(f"{side}Toe", to, toe_end, f"{side}Foot", True, True, Vector((0, 0, 1)), "Body", col_t)

    # --- 3. Arms & Shoulders ---
    for side, col_t, cl, sh, el, wr, ht in (
        ("Left",  "THEME04", clav_l_head, shoulder_l, elbow_l, wrist_l, hand_tail_l),
        ("Right", "THEME01", clav_r_head, shoulder_r, elbow_r, wrist_r, hand_tail_r),
    ):
        _add_bone(f"{side}Shoulder", cl, sh, "Spine3", False, True, Vector((0, 0, 1)), "Body", col_t)
        _add_bone(f"{side}Arm",      sh, el, f"{side}Shoulder", True, True, Vector((0, 1, 0)), "Body", col_t)
        _add_bone(f"{side}ForeArm",  el, wr, f"{side}Arm", True, True, Vector((0, 1, 0)), "Body", col_t)
        _add_bone(f"{side}Hand",     wr, ht, f"{side}ForeArm", True, True, Vector((0, 0, 1)), "Body", col_t)

    # --- 4. 30 Finger Bones (Exact Nova Cap BVH names!) ---
    if props.include_fingers:
        for side, sfx, col_t, wr, ht in (
            ("Left",  "l", "THEME04", wrist_l, hand_tail_l),
            ("Right", "r", "THEME01", wrist_r, hand_tail_r),
        ):
            hand_u = (ht - wr).normalized() if (ht - wr).length > 1e-4 else Vector((1 if side == "Left" else -1, 0, 0))
            curl_z = Vector((0.0, 0.0, 1.0))
            for fname in FINGER_NAMES:
                fl = fname.lower()
                p_base = get_marker_pos(f"{fl}_base_{sfx}")
                p_tip = get_marker_pos(f"{fl}_tip_{sfx}")
                if p_base is None and sfx == "r":
                    pb_l = get_marker_pos(f"{fl}_base_l")
                    if pb_l is not None:
                        p_base = _mirror_x(pb_l)
                if p_tip is None and sfx == "r":
                    pt_l = get_marker_pos(f"{fl}_tip_l")
                    if pt_l is not None:
                        p_tip = _mirror_x(pt_l)
                if p_base is None or p_tip is None:
                    # Fallback anatomical placement along hand_u
                    idx_off = {"Thumb": 0.024, "Index": 0.018, "Middle": 0.006, "Ring": -0.008, "Pinky": -0.020}[fname]
                    b_dist = 0.018 * H if fname == "Thumb" else 0.045 * H
                    f_len = 0.036 * H if fname == "Thumb" else (0.048 * H if fname == "Middle" else 0.042 * H)
                    p_base = wr + hand_u * b_dist + Vector((0.0, -idx_off * (H / 1.65), 0.0))
                    p_tip = p_base + hand_u * f_len

                # Anatomical 3-phalanx proportions: 44% proximal, 32% middle, 24% distal
                j1 = p_base
                j2 = p_base.lerp(p_tip, 0.44)
                j3 = p_base.lerp(p_tip, 0.76)
                j4 = p_tip
                f_roll = Vector((0.0, -1.0, 0.0)) if fname == "Thumb" else curl_z
                _add_bone(f"{side}Hand{fname}1", j1, j2, f"{side}Hand", False, True, f_roll, "Fingers", col_t)
                _add_bone(f"{side}Hand{fname}2", j2, j3, f"{side}Hand{fname}1", True, True, f_roll, "Fingers", col_t)
                _add_bone(f"{side}Hand{fname}3", j3, j4, f"{side}Hand{fname}2", True, True, f_roll, "Fingers", col_t)

    # --- 5. Dedicated Eyes, Jaw, Teeth & Tongue + Full Facial Rig ---
    if props.include_face_rig:
        eye_mesh_l, eye_mesh_r = compute_eye_centers_from_meshes(props, mid_x)
        split_z, up_teeth_c, lo_teeth_c = compute_teeth_split_z(props)

        head_h = max(0.10 * H, head_top.z - chin.z)
        eye_l = _m("eye_l", eye_mesh_l if eye_mesh_l is not None else Vector((mid_x + 0.024 * H, chin.y + 0.015 * H, chin.z + 0.50 * head_h)))
        eye_r = _m("eye_r", eye_mesh_r if eye_mesh_r is not None else _mirror_x(eye_l))
        ipd = max(0.03, abs(eye_l.x - eye_r.x))

        mouth_c = _m("mouth_center", Vector((mid_x, chin.y - 0.004 * H, split_z if split_z is not None else (chin.z + 0.21 * head_h))))
        mouth_cl = _m("mouth_corner_l", Vector((mid_x + 0.40 * ipd, mouth_c.y + 0.014 * H, mouth_c.z)))
        mouth_cr = _m("mouth_corner_r", _mirror_x(mouth_cl))
        brow_l = _m("brow_l", Vector((eye_l.x, eye_l.y - 0.015 * H, eye_l.z + 0.14 * head_h)))
        brow_r = _m("brow_r", _mirror_x(brow_l))
        nose_tip = _m("nose_tip", Vector((mid_x, eye_l.y - 0.032 * H, chin.z + 0.36 * head_h)))
        jaw_piv = _m("jaw_pivot", Vector((mid_x, neck.y - 0.004 * H, 0.55 * mouth_c.z + 0.45 * eye_l.z)))

        # Eyes (exact geometric eyeball pivot, tail points forward -Y)
        eye_len = max(0.018, 0.35 * ipd)
        eye_lever = max(0.06, 1.35 * ipd)
        _add_bone("LeftEye",  eye_l, eye_l + Vector((0, -eye_len, 0)), "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME04")
        _add_bone("RightEye", eye_r, eye_r + Vector((0, -eye_len, 0)), "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME01")
        # Non-deform Gaze Look-At targets (matches Nova Cap BVH LeftEye/RightEye translation channel!)
        t_el = eye_l + Vector((0, -eye_lever, 0))
        t_er = eye_r + Vector((0, -eye_lever, 0))
        _add_bone("LeftEyeTarget",  t_el, t_el + Vector((0, 0, 0.22 * ipd)), "Head", False, False, Vector((0, -1, 0)), "Eyes & Mouth", "THEME04")
        _add_bone("RightEyeTarget", t_er, t_er + Vector((0, 0, 0.22 * ipd)), "Head", False, False, Vector((0, -1, 0)), "Eyes & Mouth", "THEME01")

        # Jaw (TMJ hinge -> Chin; roll_axis=-Z aligns local +X to world +X so +X rotation opens jaw downward!)
        _add_bone("Jaw", jaw_piv, chin, "Head", False, True, Vector((0, 0, -1)), "Eyes & Mouth", "THEME06")

        # Upper Teeth (child of Head -> rigid skull) & Lower Teeth (child of Jaw -> rigid jaw)
        if up_teeth_c is None:
            up_teeth_c = Vector((mid_x, mouth_c.y + 0.016 * H, mouth_c.z + 0.008 * H))
        if lo_teeth_c is None:
            lo_teeth_c = Vector((mid_x, mouth_c.y + 0.018 * H, mouth_c.z - 0.010 * H))
        t_len = max(0.015, 0.25 * ipd)
        _add_bone("UpperTeeth", up_teeth_c, up_teeth_c + Vector((0, -t_len, 0)), "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME06")
        _add_bone("LowerTeeth", lo_teeth_c, lo_teeth_c + Vector((0, -t_len, 0)), "Jaw",  False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME06")

        # Tongue 3-bone chain (Tongue -> Tongue1 -> Tongue2, child of Jaw!)
        t_root = get_marker_pos("tongue_root")
        t_tip = get_marker_pos("tongue_tip")
        if (t_root is None or t_tip is None) and props.tongue_mesh and props.tongue_mesh.type == "MESH":
            tm_min, tm_max = get_world_bbox(props.tongue_mesh)
            tc_x = 0.5 * (tm_min.x + tm_max.x)
            tc_z = 0.5 * (tm_min.z + tm_max.z)
            ty_len = max(0.015, tm_max.y - tm_min.y)
            t_root = Vector((tc_x, tm_max.y - 0.06 * ty_len, tc_z))
            t_tip = Vector((tc_x, tm_min.y + 0.04 * ty_len, tc_z))
        if t_root is None:
            t_root = Vector((mid_x, jaw_piv.y - 0.015 * H, mouth_c.z - 0.005 * H))
        if t_tip is None:
            t_tip = Vector((mid_x, mouth_c.y + 0.015 * H, mouth_c.z - 0.005 * H))
        tg0 = t_root
        tg1 = t_root.lerp(t_tip, 0.36)
        tg2 = t_root.lerp(t_tip, 0.70)
        tg3 = t_tip
        _add_bone("Tongue",  tg0, tg1, "Jaw",     False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME06")
        _add_bone("Tongue1", tg1, tg2, "Tongue",  True,  True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME06")
        _add_bone("Tongue2", tg2, tg3, "Tongue1", True,  True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME06")

        # --- Facial Surface Expression Deform Bones (Exact face_calibration.json names!) ---
        # Snap strictly onto the main skin island (ignoring loose eyelashes/caruncles!)
        face_tree = _build_main_skin_bvhtree(body) or tree
        stub = max(0.008, 0.14 * ipd)
        snap_span = 0.14 * H

        def _add_surf_at(name: str, p: Vector, parent_name: str, col_t: str = "THEME06", tail_vec: Optional[Vector] = None):
            tv = tail_vec if tail_vec is not None else Vector((0.0, 0.0, stub))
            _add_bone(name, p, p + tv, parent_name, False, True, Vector((0, -1, 0)), "Face Expression", col_t)

        def _surf_bone(name: str, pos: Vector, parent_name: str, col_t: str = "THEME06", tail_vec: Optional[Vector] = None):
            p = _snap_front_surface(face_tree, pos, span=snap_span)
            _add_surf_at(name, p, parent_name, col_t, tail_vec)

        def _surf_pair(
            left_name: str,
            right_name: str,
            pos_l: Vector,
            pos_r: Vector,
            parent_name: str,
        ):
            """Snap a L/R facial bone pair cleanly onto main skin with exact Y/Z symmetry."""
            pl = _snap_front_surface(face_tree, pos_l, span=snap_span)
            pr = _snap_front_surface(face_tree, pos_r, span=snap_span)
            # Symmetrize Y & Z so minor mesh asymmetry never warps left vs right facial skinning
            sym_y = 0.5 * (pl.y + pr.y)
            sym_z = 0.5 * (pl.z + pr.z)
            pl = Vector((pl.x, sym_y, sym_z))
            pr = Vector((pr.x, sym_y, sym_z))
            _add_surf_at(left_name, pl, parent_name, "THEME04")
            _add_surf_at(right_name, pr, parent_name, "THEME01")

        # Eyelids (anatomical ray scan finds exact front upper/lower eyelid margins — never shoots into socket!)
        # LeftUpperLid/RightUpperLid/LeftLowerLid/RightLowerLid act as non-deform 1:1 BVH retarget handles,
        # while *_Def visor bones pivot at the EXACT eyeball sphere center and DAMPED_TRACK the handles so
        # eyelids glide spherically over the eyeball with ZERO clipping even on stylized big-eyed characters!
        eye_front_y, eye_rad_z = _estimate_eye_front_and_radius(props, eye_l, eye_r, ipd, mid_x)
        up_lid_l, lo_lid_l = _find_eyelid_rims(face_tree, eye_l, eye_front_y, eye_rad_z, ipd, snap_span)
        up_lid_r, lo_lid_r = _find_eyelid_rims(face_tree, eye_r, eye_front_y, eye_rad_z, ipd, snap_span)
        # Guarantee exact L/R eyelid Y/Z symmetry
        up_sym_y = min(up_lid_l.y, up_lid_r.y) if abs(up_lid_l.y - up_lid_r.y) > 0.004 else 0.5 * (up_lid_l.y + up_lid_r.y)
        up_sym_z = 0.5 * (up_lid_l.z + up_lid_r.z)
        lo_sym_y = min(lo_lid_l.y, lo_lid_r.y) if abs(lo_lid_l.y - lo_lid_r.y) > 0.004 else 0.5 * (lo_lid_l.y + lo_lid_r.y)
        lo_sym_z = 0.5 * (lo_lid_l.z + lo_lid_r.z)
        ul_pos_l = Vector((eye_l.x, up_sym_y, up_sym_z))
        ul_pos_r = Vector((eye_r.x, up_sym_y, up_sym_z))
        ll_pos_l = Vector((eye_l.x, lo_sym_y, lo_sym_z))
        ll_pos_r = Vector((eye_r.x, lo_sym_y, lo_sym_z))
        _add_bone("LeftUpperLid",  ul_pos_l, ul_pos_l + Vector((0, 0, stub)), "Head", False, False, Vector((0, -1, 0)), "Face Expression", "THEME04")
        _add_bone("RightUpperLid", ul_pos_r, ul_pos_r + Vector((0, 0, stub)), "Head", False, False, Vector((0, -1, 0)), "Face Expression", "THEME01")
        _add_bone("LeftLowerLid",  ll_pos_l, ll_pos_l + Vector((0, 0, stub)), "Head", False, False, Vector((0, -1, 0)), "Face Expression", "THEME04")
        _add_bone("RightLowerLid", ll_pos_r, ll_pos_r + Vector((0, 0, stub)), "Head", False, False, Vector((0, -1, 0)), "Face Expression", "THEME01")
        # Spherical Visor Eyelid deform bones (head at exact eyeball sphere center -> tail at eyelid rim)
        _add_bone("LeftUpperLid_Def",  eye_l, ul_pos_l, "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME04")
        _add_bone("RightUpperLid_Def", eye_r, ul_pos_r, "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME01")
        _add_bone("LeftLowerLid_Def",  eye_l, ll_pos_l, "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME04")
        _add_bone("RightLowerLid_Def", eye_r, ll_pos_r, "Head", False, True, Vector((0, 0, 1)), "Eyes & Mouth", "THEME01")

        # Brow ridge (outer -> inner: 5 native symmetric bones per side)
        inner_dx = 0.22 * ipd
        outer_dx = 0.76 * ipd
        arch_z = 0.5 * (brow_l.z + brow_r.z)
        brow_y = 0.5 * (brow_l.y + brow_r.y)
        brow_specs = [
            ("Brow",      outer_dx,                           arch_z - 0.05 * ipd),
            ("Brow1",     outer_dx * 0.72 + inner_dx * 0.28,  arch_z + 0.02 * ipd),
            ("Brow2",     0.50 * (outer_dx + inner_dx),       arch_z + 0.04 * ipd),
            ("Brow3",     outer_dx * 0.25 + inner_dx * 0.75,  arch_z + 0.01 * ipd),
            ("BrowInner", inner_dx,                           arch_z - 0.04 * ipd),
        ]
        for suffix, bdx, bz in brow_specs:
            _surf_pair(
                f"Left{suffix}",
                f"Right{suffix}",
                Vector((mid_x + bdx, brow_y, bz)),
                Vector((mid_x - bdx, brow_y, bz)),
                "Head",
            )

        # Lips & Mouth Corners
        lip_dy = max(0.004, 0.07 * ipd)
        _surf_bone("UpperLip", Vector((mid_x, mouth_c.y, mouth_c.z + lip_dy)), "Head", "THEME06")
        _surf_pair(
            "LeftUpperLip", "RightUpperLip",
            Vector((0.5 * (mid_x + mouth_cl.x), mouth_c.y, mouth_c.z + lip_dy * 0.85)),
            Vector((0.5 * (mid_x + mouth_cr.x), mouth_c.y, mouth_c.z + lip_dy * 0.85)),
            "Head",
        )
        _surf_bone("LowerLip", Vector((mid_x, mouth_c.y, mouth_c.z - lip_dy)), "Jaw", "THEME06")
        _surf_pair(
            "LeftLowerLip", "RightLowerLip",
            Vector((0.5 * (mid_x + mouth_cl.x), mouth_c.y, mouth_c.z - lip_dy * 0.85)),
            Vector((0.5 * (mid_x + mouth_cr.x), mouth_c.y, mouth_c.z - lip_dy * 0.85)),
            "Jaw",
        )
        _surf_pair("LeftMouthCorner", "RightMouthCorner", mouth_cl, mouth_cr, "Head")

        # Cheeks, Chin & Nose
        _surf_pair(
            "LeftCheekUpper", "RightCheekUpper",
            Vector((mid_x + 0.68 * ipd, eye_l.y, 0.55 * eye_l.z + 0.45 * nose_tip.z)),
            Vector((mid_x - 0.68 * ipd, eye_r.y, 0.55 * eye_r.z + 0.45 * nose_tip.z)),
            "Head",
        )
        _surf_pair(
            "LeftCheekLower", "RightCheekLower",
            Vector((mid_x + 0.72 * ipd, mouth_c.y, mouth_c.z)),
            Vector((mid_x - 0.72 * ipd, mouth_c.y, mouth_c.z)),
            "Head",
        )
        _surf_bone("Chin",  chin, "Jaw", "THEME06")
        _surf_bone("Chin1", chin.lerp(mouth_c, 0.45), "Jaw", "THEME06")
        _surf_bone("Nose",  Vector((mid_x, eye_l.y - 0.01, eye_l.z - 0.04 * head_h)), "Head", "THEME06")
        _surf_bone("Nose1", nose_tip.lerp(Vector((mid_x, eye_l.y - 0.01, eye_l.z)), 0.42), "Head", "THEME06")
        _surf_bone("Nose2", nose_tip, "Head", "THEME06")
        _surf_pair(
            "LeftNostril", "RightNostril",
            Vector((mid_x + 0.24 * ipd, nose_tip.y + 0.006, nose_tip.z - 0.004)),
            Vector((mid_x - 0.24 * ipd, nose_tip.y + 0.006, nose_tip.z - 0.004)),
            "Head",
        )

    # Exit Edit Mode so bone data commits cleanly
    bpy.ops.object.mode_set(mode="OBJECT")

    # Wire DAMPED_TRACK gaze constraints so LeftEye/RightEye eyeballs rotate cleanly toward Look-At targets
    for eye_b, tgt_b in (("LeftEye", "LeftEyeTarget"), ("RightEye", "RightEyeTarget")):
        if eye_b in arm_obj.pose.bones and tgt_b in arm_obj.pose.bones:
            pb = arm_obj.pose.bones[eye_b]
            for c in list(pb.constraints):
                pb.constraints.remove(c)
            con = pb.constraints.new("DAMPED_TRACK")
            con.name = "NovaCap_EyeGaze"
            con.target = arm_obj
            con.subtarget = tgt_b
            con.track_axis = "TRACK_Y"

    # Wire spherical Visor Eyelid DAMPED_TRACK constraints so eyelids orbit cleanly around eyeball spheres!
    for def_b, ctrl_b in (
        ("LeftUpperLid_Def",  "LeftUpperLid"),
        ("RightUpperLid_Def", "RightUpperLid"),
        ("LeftLowerLid_Def",  "LeftLowerLid"),
        ("RightLowerLid_Def", "RightLowerLid"),
    ):
        if def_b in arm_obj.pose.bones and ctrl_b in arm_obj.pose.bones:
            pb = arm_obj.pose.bones[def_b]
            for c in list(pb.constraints):
                pb.constraints.remove(c)
            con = pb.constraints.new("DAMPED_TRACK")
            con.name = "NovaCap_EyelidVisor"
            con.target = arm_obj
            con.subtarget = ctrl_b
            con.track_axis = "TRACK_Y"

    # Assign Bone Collections & Color Themes
    for grp_name, names in bone_groups.items():
        for bname in names:
            _assign_bone_collection(arm_data, bname, grp_name)
    for bname, pal in bone_colors.items():
        _assign_bone_color(arm_obj, bname, pal)

    # Stamp metadata so Nova Cap knows this is a native 1:1 Nova Cap Auto-Rig!
    arm_obj["novacap_autorig"] = True
    arm_obj["novacap_autorig_version"] = "1.1"
    props.generated_rig = arm_obj

    # Generate dynamic Hair bone chains (Ponytail / Pigtails / Long Hair / Bangs / Custom) if enabled!
    hair_note = ""
    if getattr(props, "include_hair_rig", True):
        from .hair_rig import (
            generate_hair_bones_on_armature,
            get_assigned_hair_objects,
            get_custom_hair_guides,
        )
        if get_assigned_hair_objects(props) or get_custom_hair_guides():
            ok_h, _, h_bones = generate_hair_bones_on_armature(context, arm_obj)
            if ok_h and h_bones:
                hair_note = f" incl. {len(h_bones)} Hair bones"
                from .hair_physics import sync_hair_chains_list
                sync_hair_chains_list(arm_obj, props)

    n_bones = len(arm_data.bones)
    msg = f"Generated '{arm_obj.name}' ({n_bones} native Nova Cap bones{hair_note}). Tweak in Edit Mode or click Bind & Auto-Weight."
    props.status_message = msg
    return True, msg, arm_obj


class NOVACAP_OT_autorig_generate(bpy.types.Operator):
    bl_idname = "novacap.autorig_generate"
    bl_label = "Generate Nova Cap Rig"
    bl_description = "Generate the native Nova Cap skeleton (Body + 30 Fingers + Face/Eyes/Teeth/Tongue) from your Smart Markers"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _ = build_novacap_rig(context)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}
