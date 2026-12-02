"""Headless Blender 4.2+/5.2 FBX Exporter for Nova Cap (Native, Mixamo, UE5 Manny/Quinn).

Run via:
  blender --background --factory-startup --python pipeline/blender_fbx_export.py -- \
      --bvh <input.bvh> --output <output.fbx> --profile ue5_mannequin [--add-tpose] [--scale 1.0] [--fps 30]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import bpy


MIXAMO_BONE_MAP: dict[str, str] = {
    "Hips": "mixamorig:Hips",
    "Spine": "mixamorig:Spine",
    "Spine1": "mixamorig:Spine1",
    "Spine2": "mixamorig:Spine2",
    "Spine3": "mixamorig:Spine3",
    "Neck": "mixamorig:Neck",
    "Head": "mixamorig:Head",
    "LeftUpLeg": "mixamorig:LeftUpLeg",
    "LeftLeg": "mixamorig:LeftLeg",
    "LeftFoot": "mixamorig:LeftFoot",
    "LeftToe": "mixamorig:LeftToeBase",
    "RightUpLeg": "mixamorig:RightUpLeg",
    "RightLeg": "mixamorig:RightLeg",
    "RightFoot": "mixamorig:RightFoot",
    "RightToe": "mixamorig:RightToeBase",
    "LeftShoulder": "mixamorig:LeftShoulder",
    "LeftArm": "mixamorig:LeftArm",
    "LeftForeArm": "mixamorig:LeftForeArm",
    "LeftHand": "mixamorig:LeftHand",
    "RightShoulder": "mixamorig:RightShoulder",
    "RightArm": "mixamorig:RightArm",
    "RightForeArm": "mixamorig:RightForeArm",
    "RightHand": "mixamorig:RightHand",
}
for _side in ("Left", "Right"):
    for _finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for _seg in (1, 2, 3):
            _src = f"{_side}Hand{_finger}{_seg}"
            MIXAMO_BONE_MAP[_src] = f"mixamorig:{_src}"


UE5_MANNEQUIN_BONE_MAP: dict[str, str] = {
    "Root": "root",
    "Hips": "pelvis",
    "Spine": "spine_01",
    "Spine1": "spine_02",
    "Spine2": "spine_03",
    "Spine3": "spine_04",
    "Neck": "neck_01",
    "Head": "head",
    "LeftUpLeg": "thigh_l",
    "LeftLeg": "calf_l",
    "LeftFoot": "foot_l",
    "LeftToe": "ball_l",
    "RightUpLeg": "thigh_r",
    "RightLeg": "calf_r",
    "RightFoot": "foot_r",
    "RightToe": "ball_r",
    "LeftShoulder": "clavicle_l",
    "LeftArm": "upperarm_l",
    "LeftForeArm": "lowerarm_l",
    "LeftHand": "hand_l",
    "RightShoulder": "clavicle_r",
    "RightArm": "upperarm_r",
    "RightForeArm": "lowerarm_r",
    "RightHand": "hand_r",
}
for _side, _suf in (("Left", "l"), ("Right", "r")):
    for _finger, _ue_f in (
        ("Thumb", "thumb"),
        ("Index", "index"),
        ("Middle", "middle"),
        ("Ring", "ring"),
        ("Pinky", "pinky"),
    ):
        for _seg in (1, 2, 3):
            UE5_MANNEQUIN_BONE_MAP[f"{_side}Hand{_finger}{_seg}"] = f"{_ue_f}_0{_seg}_{_suf}"


PROFILE_MAPS: dict[str, dict[str, str]] = {
    "native": {},
    "mixamo": MIXAMO_BONE_MAP,
    "ue5_mannequin": UE5_MANNEQUIN_BONE_MAP,
}


def _collect_fcurves(adt) -> list:
    fcurves = []
    act = adt.action if adt else None
    if act is None:
        return fcurves
    slot = getattr(adt, "action_slot", None)
    if slot is not None and hasattr(act, "layers"):
        for layer in act.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbag"):
                    try:
                        cb = strip.channelbag(slot)
                        if cb and hasattr(cb, "fcurves"):
                            fcurves.extend(cb.fcurves)
                    except Exception:
                        pass
    elif hasattr(act, "fcurves"):
        fcurves.extend(act.fcurves)
    return fcurves


def _insert_tpose_frame0(arm_obj) -> None:
    """Shift existing keyframes +1 frame and insert a neutral rest T-pose on frame 1."""
    adt = arm_obj.animation_data
    if not adt or not adt.action:
        return
    fcurves = _collect_fcurves(adt)
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.co.x += 1.0
            kp.handle_left.x += 1.0
            kp.handle_right.x += 1.0
        fc.update()

    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        pb.keyframe_insert(data_path="location", frame=1)
        if pb.rotation_mode == "QUATERNION":
            pb.keyframe_insert(data_path="rotation_quaternion", frame=1)
        else:
            pb.keyframe_insert(data_path="rotation_euler", frame=1)

    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end += 1


def _rename_armature_bones(arm_obj, mapping: dict[str, str]) -> int:
    if not mapping:
        return 0
    renamed = 0
    # Rename in Object Mode via Armature data bones (Blender auto-remaps pose F-Curves!)
    old_to_new: dict[str, str] = {}
    for bone in list(arm_obj.data.bones):
        target = mapping.get(bone.name)
        if target and target != bone.name and target not in arm_obj.data.bones:
            old_name = bone.name
            bone.name = target
            old_to_new[old_name] = target
            renamed += 1

    # Defensive check: ensure all Slotted Action F-Curve data paths match renamed bones
    if old_to_new and arm_obj.animation_data:
        for fc in _collect_fcurves(arm_obj.animation_data):
            dp = fc.data_path
            if dp.startswith('pose.bones["'):
                end_q = dp.find('"]', 12)
                if end_q > 12:
                    bname = dp[12:end_q]
                    if bname in old_to_new:
                        fc.data_path = f'pose.bones["{old_to_new[bname]}"]{dp[end_q + 2:]}'
    return renamed


def export_bvh_to_fbx(
    bvh_path: str,
    output_fbx: str,
    profile: str = "ue5_mannequin",
    add_tpose: bool = False,
    scale: float = 1.0,
    fps_override: float = 0.0,
) -> dict:
    if not os.path.isfile(bvh_path):
        raise FileNotFoundError(f"BVH file not found: {bvh_path}")
    prof = profile if profile in PROFILE_MAPS else "native"

    # Clean empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    bpy.ops.import_anim.bvh(
        filepath=bvh_path,
        axis_forward="-Z",
        axis_up="Y",
        global_scale=float(scale),
        use_fps_scale=False,
        update_scene_fps=True,
        update_scene_duration=True,
    )
    arm_obj = bpy.context.active_object
    if arm_obj is None or arm_obj.type != "ARMATURE":
        arms = [o for o in scene.objects if o.type == "ARMATURE"]
        if not arms:
            raise RuntimeError("BVH import did not create an Armature.")
        arm_obj = arms[0]

    if fps_override and 1.0 <= fps_override <= 240.0:
        scene.render.fps = int(round(fps_override))

    # For UE5 Mannequin, naming the armature object "Armature" prevents Unreal from
    # wrapping an extra bone above `root`.
    if prof == "ue5_mannequin":
        arm_obj.name = "Armature"
        arm_obj.data.name = "Armature"

    renamed_count = _rename_armature_bones(arm_obj, PROFILE_MAPS[prof])

    if add_tpose:
        _insert_tpose_frame0(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    os.makedirs(os.path.dirname(os.path.abspath(output_fbx)), exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=output_fbx,
        use_selection=True,
        object_types={"ARMATURE"},
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_NONE",
        use_space_transform=True,
        axis_forward="-Z",
        axis_up="Y",
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        armature_nodetype="NULL",
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
    )

    return {
        "ok": True,
        "fbx_path": os.path.abspath(output_fbx),
        "profile": prof,
        "bones": len(arm_obj.data.bones),
        "bone_names_sample": [b.name for b in arm_obj.data.bones[:12]],
        "renamed_count": renamed_count,
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "frames": max(1, int(scene.frame_end - scene.frame_start + 1)),
        "fps": int(scene.render.fps),
        "size_bytes": os.path.getsize(output_fbx) if os.path.isfile(output_fbx) else 0,
    }


def _main():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Headless Blender 5.2 FBX Exporter for Nova Cap")
    p.add_argument("--bvh", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--profile", default="ue5_mannequin", choices=["native", "mixamo", "ue5_mannequin"])
    p.add_argument("--add-tpose", action="store_true")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--fps", type=float, default=0.0)
    args = p.parse_args(argv)

    result = export_bvh_to_fbx(
        bvh_path=args.bvh,
        output_fbx=args.output,
        profile=args.profile,
        add_tpose=args.add_tpose,
        scale=args.scale,
        fps_override=args.fps,
    )
    print("NOVACAP_FBX_RESULT:" + json.dumps(result))


if __name__ == "__main__":
    _main()
