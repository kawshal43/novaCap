"""Native Nova Cap Armature Generator (Body + 30 Fingers + Face / Eyes / Teeth / Tongue).

Generates a clean, anatomically rolled Blender armature whose bone names and hierarchy
match Nova Cap's exact native BVH skeleton (`pipeline/body_skeleton.py` + `face_calibration.json`),
eliminating bone-conversion distortion during mocap retargeting.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Vector

from .markers import (
    auto_detect_character_meshes,
    auto_place_all_markers,
    build_world_bvhtree,
    compute_eye_centers_from_meshes,
    compute_teeth_split_z,
    ensure_object_in_view_layer,
    get_marker_pos,
    get_world_bbox,
    safe_deselect_all,
    safe_object_mode,
)

# Exact bone sets for organized bone collections & skinning roles
EYE_BONES = ("LeftEye", "RightEye")
TEETH_BONES = ("UpperTeeth", "LowerTeeth")
TONGUE_BONES = ("Tongue", "Tongue1", "Tongue2")
NON_BODY_SKIN_BONES = ("Root",) + EYE_BONES + TEETH_BONES + TONGUE_BONES

FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def _safe_tail(head: Vector, tail: Vector, fallback_dir: Vector, min_len: float = 0.006) -> Vector:
    if (tail - head).length < min_len:
        d = fallback_dir.normalized() if fallback_dir.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        return head + d * min_len
    return tail


def _snap_front_surface(tree, pt: Vector, span: float = 0.20) -> Vector:
    """Snap a facial landmark cleanly onto the front (-Y facing) head surface."""
    if tree is None:
        return pt.copy()
    hit, _, _, _ = tree.ray_cast(Vector((pt.x, pt.y - span, pt.z)), Vector((0.0, 1.0, 0.0)), span * 2.0)
    if hit is not None and abs(hit.y - pt.y) < span * 0.9:
        return hit
    return pt.copy()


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
        stub = max(0.008, 0.14 * ipd)

        def _surf_bone(name: str, pos: Vector, parent_name: str, col_t: str = "THEME06", tail_vec: Optional[Vector] = None):
            p = _snap_front_surface(tree, pos, span=0.14 * H)
            tv = tail_vec if tail_vec is not None else Vector((0.0, 0.0, stub))
            _add_bone(name, p, p + tv, parent_name, False, True, Vector((0, -1, 0)), "Face Expression", col_t)

        # Eyelids (upper & lower lids on front eye rim)
        lid_dz = max(0.006, 0.12 * ipd)
        _surf_bone("LeftUpperLid",  Vector((eye_l.x, eye_l.y - 0.012, eye_l.z + lid_dz)), "Head", "THEME04")
        _surf_bone("LeftLowerLid",  Vector((eye_l.x, eye_l.y - 0.012, eye_l.z - lid_dz)), "Head", "THEME04")
        _surf_bone("RightUpperLid", Vector((eye_r.x, eye_r.y - 0.012, eye_r.z + lid_dz)), "Head", "THEME01")
        _surf_bone("RightLowerLid", Vector((eye_r.x, eye_r.y - 0.012, eye_r.z - lid_dz)), "Head", "THEME01")

        # Brow ridge (outer -> inner: 5 native bones per side)
        for side, col_t, br, ey, sign in (
            ("Left",  "THEME04", brow_l, eye_l, +1.0),
            ("Right", "THEME01", brow_r, eye_r, -1.0),
        ):
            inner_x = mid_x + sign * (0.22 * ipd)
            outer_x = mid_x + sign * (0.76 * ipd)
            arch_z = br.z
            pts_brow = [
                (f"{side}Brow",      outer_x,                           arch_z - 0.05 * ipd),
                (f"{side}Brow1",     outer_x * 0.72 + inner_x * 0.28,   arch_z + 0.02 * ipd),
                (f"{side}Brow2",     0.50 * (outer_x + inner_x),        arch_z + 0.04 * ipd),
                (f"{side}Brow3",     outer_x * 0.25 + inner_x * 0.75,   arch_z + 0.01 * ipd),
                (f"{side}BrowInner", inner_x,                           arch_z - 0.04 * ipd),
            ]
            for bname, bx, bz in pts_brow:
                _surf_bone(bname, Vector((bx, br.y, bz)), "Head", col_t)

        # Lips & Mouth Corners
        lip_dy = max(0.004, 0.07 * ipd)
        _surf_bone("UpperLip",        Vector((mid_x, mouth_c.y, mouth_c.z + lip_dy)), "Head", "THEME06")
        _surf_bone("LeftUpperLip",    Vector((0.5 * (mid_x + mouth_cl.x), mouth_c.y, mouth_c.z + lip_dy * 0.85)), "Head", "THEME04")
        _surf_bone("RightUpperLip",   Vector((0.5 * (mid_x + mouth_cr.x), mouth_c.y, mouth_c.z + lip_dy * 0.85)), "Head", "THEME01")
        _surf_bone("LowerLip",        Vector((mid_x, mouth_c.y, mouth_c.z - lip_dy)), "Jaw",  "THEME06")
        _surf_bone("LeftLowerLip",    Vector((0.5 * (mid_x + mouth_cl.x), mouth_c.y, mouth_c.z - lip_dy * 0.85)), "Jaw",  "THEME04")
        _surf_bone("RightLowerLip",   Vector((0.5 * (mid_x + mouth_cr.x), mouth_c.y, mouth_c.z - lip_dy * 0.85)), "Jaw",  "THEME01")
        _surf_bone("LeftMouthCorner",  mouth_cl, "Head", "THEME04")
        _surf_bone("RightMouthCorner", mouth_cr, "Head", "THEME01")

        # Cheeks, Chin & Nose
        _surf_bone("LeftCheekUpper",  Vector((mid_x + 0.68 * ipd, eye_l.y, 0.55 * eye_l.z + 0.45 * nose_tip.z)), "Head", "THEME04")
        _surf_bone("RightCheekUpper", Vector((mid_x - 0.68 * ipd, eye_r.y, 0.55 * eye_r.z + 0.45 * nose_tip.z)), "Head", "THEME01")
        _surf_bone("LeftCheekLower",  Vector((mid_x + 0.72 * ipd, mouth_c.y, mouth_c.z)), "Head", "THEME04")
        _surf_bone("RightCheekLower", Vector((mid_x - 0.72 * ipd, mouth_c.y, mouth_c.z)), "Head", "THEME01")
        _surf_bone("Chin",  chin, "Jaw", "THEME06")
        _surf_bone("Chin1", chin.lerp(mouth_c, 0.45), "Jaw", "THEME06")
        _surf_bone("Nose",  Vector((mid_x, eye_l.y - 0.01, eye_l.z - 0.04 * head_h)), "Head", "THEME06")
        _surf_bone("Nose1", nose_tip.lerp(Vector((mid_x, eye_l.y - 0.01, eye_l.z)), 0.42), "Head", "THEME06")
        _surf_bone("Nose2", nose_tip, "Head", "THEME06")
        _surf_bone("LeftNostril",  Vector((mid_x + 0.24 * ipd, nose_tip.y + 0.006, nose_tip.z - 0.004)), "Head", "THEME04")
        _surf_bone("RightNostril", Vector((mid_x - 0.24 * ipd, nose_tip.y + 0.006, nose_tip.z - 0.004)), "Head", "THEME01")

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
