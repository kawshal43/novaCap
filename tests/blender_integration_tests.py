"""Phase 4 (Blender 5.2 Headless Runner): Full End-to-End Integration & Bug Hunt.

Executed inside Blender 5.2 against D:\\2026\\character\\testCharacter.blend (READ-ONLY!):
  1. Addon & Bridge registration, operators, and scene properties check.
  2. Smart Auto-Rig: auto-detect, auto-place 49 markers (0 at origin), build 108+ bone rig,
     Studio 2-pass facial skinning (0 unweighted fallback, face weights verified, 0 Neck bleed on face,
     eyelash glue verified, eye/teeth/tongue/hair skinning verified).
  3. Hair Auto-Mark from Selection, Quick Rig Selected Hair, Hair Spring Physics bake & clear!
  4. Face-Only BVH Import & Retargeting (BOTH fast FK engine & classic FK engine!)
     - Verifies NO 23.68x auto-scale explosion!
     - Verifies 100% eye closure on f=120 via automatic eye-slit proportion scaling!
     - Verifies natural smile (f=510), angry brow scowl (f=551), wide scream (f=575), 0 NaN/Inf!
  5. Full-Body + Hands + Face BVH Import & Retargeting (c2_2cBHRF.bvh) on NovaCap_Rig!
  6. Nova Cap Bridge (_handle_health, _handle_scene, _handle_import face-only BVH + shape keys)!
"""

import math
import os
import sys
import traceback
import bpy
from mathutils import Vector

ROOT = r"e:\2026\BlendCap-main\BlendCap-main"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from blendcap.autorig import markers, rig_builder, skinner, hair_rig, hair_wizard, hair_physics
from blendcap import retarget as bc_retarget
import bridge as nc_bridge

FACE_BVH = os.path.join(ROOT, "studio_takes", "VID_20261202_011345_face", "VID_20261202_011345_face_F.bvh")
FACE_NPZ = os.path.join(ROOT, "studio_takes", "VID_20261202_011345_face", "face_frames.npz")
BODY_BVH = os.path.join(ROOT, "studio_takes", "c2", "c2_2cBHRF.bvh")
NOVACAP_MAP = os.path.join(ROOT, "retarget_maps", "blendcap_standard", "blendcap_to_novacap.json")

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print(f"  [FAIL] {msg}")
    else:
        print(f"  [PASS] {msg}")


def run_all():
    scene = bpy.context.scene

    # ── TEST 1: Addon & Bridge Registration ──────────────────────────────────
    print("\n=== [1] Blender 5.2 Addon & Bridge Registration ===")
    check(hasattr(scene, "novacap_autorig"), "scene.novacap_autorig PropertyGroup registered")
    check(hasattr(scene, "blendcap_retarget_pairs"), "scene.blendcap_retarget_pairs registered")
    for op_path in (
        "novacap.autorig_detect",
        "novacap.autorig_auto_markers",
        "novacap.autorig_select_marker",
        "novacap.autorig_mirror_markers",
        "novacap.autorig_snap_marker_center",
        "novacap.autorig_generate",
        "novacap.autorig_bind",
        "novacap.autorig_auto_mark_hair",
        "novacap.autorig_quick_rig_selected_hair",
        "novacap.autorig_bake_hair_physics",
        "novacap.autorig_bake_hair_cloth",
        "novacap.autorig_cancel_hair_sim",
        "novacap.autorig_clear_hair_sim",
        "novacap.hair_sync_chains",
        "novacap.hair_select_bones",
        "novacap.hair_toggle_bones_vis",
        "novacap.hair_set_wind_preset",
        "novacap.hair_modify_amplitude",
        "novacap.hair_modify_tip_whip",
        "novacap.hair_modify_smooth",
        "novacap.hair_modify_time_shift",
        "novacap.hair_apply_mesh_modifiers",
        "novacap.hair_reset_pose",
        "novacap.hair_wizard_paint_mobility",
        "novacap.hair_wizard_toggle_weight_paint",
        "novacap.hair_wizard_detect_cards",
        "novacap.hair_wizard_build_rig",
        "novacap.hair_wizard_toggle_curves_vis",
        "novacap.cloth_detect",
        "novacap.cloth_add_selected",
        "novacap.cloth_remove",
        "novacap.cloth_paint_pin",
        "novacap.cloth_toggle_weight_paint",
        "novacap.cloth_apply_settings",
        "novacap.cloth_set_wind_preset",
        "novacap.cloth_bake",
        "novacap.cloth_quick_setup",
        "novacap.cloth_clear_bake",
        "novacap.cloth_remove_setup",
        "novacap.cloth_toggle_preview",
        "novacap.bodycol_toggle_preview",
        "novacap.bodycol_clear_preview",
        "novacap.bodycol_scan",
        "novacap.bodycol_fix",
        "novacap.bodycol_restore",
        "blendcap.retarget_apply",
        "blendcap.import_bvh",
    ):
        cat, name = op_path.split(".")
        exists = hasattr(getattr(bpy.ops, cat, None), name)
        check(exists, f"Operator bpy.ops.{op_path} registered")
    check(hasattr(bpy.types, "VIEW3D_PT_novacap_hair_modify"), "Panel VIEW3D_PT_novacap_hair_modify registered")
    check(hasattr(bpy.types, "NOVACAP_UL_hair_chains"), "UIList NOVACAP_UL_hair_chains registered")
    check(hasattr(bpy.types, "VIEW3D_PT_novacap_cloth"), "Panel VIEW3D_PT_novacap_cloth registered")
    check(hasattr(bpy.types, "NOVACAP_UL_cloth_meshes"), "UIList NOVACAP_UL_cloth_meshes registered")
    check(hasattr(bpy.types, "VIEW3D_PT_novacap_body_collision"), "Panel VIEW3D_PT_novacap_body_collision registered")

    # Verify EVERY icon="..." literal across blendcap/ & bridge/ exists in Blender 5.2's live icon enum!
    import ast as _ast
    import pathlib as _pl
    _valid_icons = {
        it.identifier
        for it in bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items
    }
    def _str_lits(node):
        if isinstance(node, _ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, _ast.IfExp):
            yield from _str_lits(node.body)
            yield from _str_lits(node.orelse)
    _bad_icons = []
    _checked_icons = 0
    for _p in list((_pl.Path(ROOT) / "blendcap").rglob("*.py")) + list((_pl.Path(ROOT) / "bridge").rglob("*.py")):
        _tree = _ast.parse(_p.read_text(encoding="utf-8", errors="ignore"), filename=str(_p))
        for _node in _ast.walk(_tree):
            if isinstance(_node, _ast.Call):
                for _kw in _node.keywords:
                    if _kw.arg == "icon":
                        for _s in _str_lits(_kw.value):
                            _checked_icons += 1
                            if _s not in _valid_icons:
                                _bad_icons.append((_p.name, _node.lineno, _s))
    check(len(_bad_icons) == 0, f"All {_checked_icons} UI icon literals valid in Blender 5.2 (bad={_bad_icons})")

    # ── TEST 2: Clean Character Setup + Smart Auto-Rig + Studio Facial Skinning ──
    print("\n=== [2] Smart Auto-Rig & Studio 2-Pass Facial Skinning ===")
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.name.startswith(("WGT-", "NC_")):
            bpy.data.objects.remove(o, do_unlink=True)
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.parent = None
            for m in list(o.modifiers):
                if m.type in ("ARMATURE", "SHRINKWRAP", "CORRECTIVE_SMOOTH"):
                    o.modifiers.remove(m)
            o.vertex_groups.clear()
    bpy.context.view_layer.update()

    det = markers.auto_detect_character_meshes(bpy.context)
    props = scene.novacap_autorig
    check(props.body_mesh is not None and props.body_mesh.name == "EM3D_Base_Body", f"Auto-detect body: {det}")
    check(props.eye_mode == "COMBINED" and props.eye_combined_mesh is not None, "Auto-detect combined eyes")
    check(props.teeth_mode == "COMBINED" and props.teeth_combined_mesh is not None, "Auto-detect combined teeth")
    check(props.tongue_mesh is not None, "Auto-detect tongue")

    ok, msg = markers.auto_place_all_markers(bpy.context)
    check(ok, f"Auto-place markers: {msg}")
    marker_objs = [o for o in bpy.data.objects if o.get("novacap_marker_key")]
    zero_markers = [o.name for o in marker_objs if markers.get_marker_pos(o["novacap_marker_key"]).length < 0.01]
    check(len(marker_objs) >= 45, f"Placed {len(marker_objs)} Smart Markers")
    check(len(zero_markers) == 0, f"Zero Smart Markers stuck at origin (got {zero_markers})")

    # Verify leg markers sit strictly inside leg X corridor (NEVER dragged outward by A-pose hands!)
    b_min_c, b_max_c = markers.get_world_bbox(props.body_mesh)
    H_c = max(0.2, b_max_c.z - b_min_c.z)
    mid_xc = 0.5 * (b_min_c.x + b_max_c.x)
    for lk in ("hip_l", "knee_l", "ankle_l"):
        lp = markers.get_marker_pos(lk)
        check(
            lp is not None and 0.02 * H_c <= (lp.x - mid_xc) <= 0.14 * H_c,
            f"Leg marker '{lk}' stays strictly inside leg corridor (dx={(lp.x - mid_xc)/H_c:.3f}*H)",
        )

    # Verify Body Map click-to-select/highlight, Snap Inside Limb, and Mirror Sync operators
    check(bpy.ops.novacap.autorig_select_marker(marker_key="knee_l", reposition=False) == {"FINISHED"},
          "novacap.autorig_select_marker(knee_l) selected & highlighted marker")
    check(markers.get_active_marker_key(bpy.context) == "knee_l",
          f"Active marker detected as 'knee_l' ({markers.get_active_marker_key(bpy.context)})")
    check(bpy.ops.novacap.autorig_snap_marker_center() == {"FINISHED"},
          "novacap.autorig_snap_marker_center() snapped selected marker inside limb")
    check(bpy.ops.novacap.autorig_mirror_markers() == {"FINISHED"},
          "novacap.autorig_mirror_markers() synced L->R symmetry")
    from blendcap.autorig import marker_overlay as _mo
    check(hasattr(_mo, "_draw_smart_markers_callback"), "3D Viewport marker_overlay module ready")

    ok, msg, arm_obj = rig_builder.build_novacap_rig(bpy.context)
    check(ok and arm_obj is not None, f"Build NovaCap Rig: {msg}")
    zero_bones = [b.name for b in arm_obj.data.bones if b.name != "Root" and b.head_local.length < 0.01]
    check(len(zero_bones) == 0, f"Zero non-Root bones at origin (got {zero_bones})")
    for req_b in ("Hips", "Head", "Jaw", "LeftEye", "RightEye", "LeftUpperLid_Def", "RightUpperLid_Def",
                  "LeftLowerLid_Def", "RightLowerLid_Def", "UpperLip", "LowerLip", "LeftMouthCorner",
                  "LeftBrow1", "LeftBrow2", "LeftBrow3", "LeftCheekUpper", "LeftNostril", "Chin", "Tongue"):
        check(req_b in arm_obj.data.bones, f"Rig has bone '{req_b}'")

    ok, msg = skinner.bind_character_to_novacap_rig(bpy.context)
    check(ok, f"Bind & Auto-Weight: {msg}")
    check("0 fallback" in msg, f"Zero unweighted fallback vertices on EM3D_Base_Body ({msg})")
    check(
        markers.count_markers() == 0 and bpy.data.collections.get(markers.MARKER_COLLECTION) is None,
        f"Smart Markers & 3D overlay collection auto-removed after bind (left={markers.count_markers()})",
    )
    check(
        hair_rig.count_hair_marker_chains(scene) == 0
        and bpy.data.collections.get(hair_rig.HAIR_GUIDE_COLLECTION) is None,
        "Hair Guide Markers auto-removed after bind",
    )

    body_obj = bpy.data.objects["EM3D_Base_Body"]
    vgs = {vg.index: vg.name for vg in body_obj.vertex_groups}
    vg_counts = {}
    for v in body_obj.data.vertices:
        for g in v.groups:
            if g.weight > 0.05:
                nm = vgs[g.group]
                vg_counts[nm] = vg_counts.get(nm, 0) + 1
    for req_vg in ("Jaw", "UpperLip", "LowerLip", "LeftMouthCorner", "RightMouthCorner",
                   "LeftUpperLid_Def", "RightUpperLid_Def", "LeftBrow2", "RightBrow2",
                   "LeftCheekUpper", "LeftNostril", "Chin"):
        check(vg_counts.get(req_vg, 0) >= 8, f"Facial VG '{req_vg}' painted ({vg_counts.get(req_vg, 0)} verts)")

    # Verify ZERO Neck weight bleed on front lips & nose!
    ul_pos = arm_obj.matrix_world @ arm_obj.data.bones["UpperLip"].head_local
    lip_v = min(body_obj.data.vertices, key=lambda v: ((body_obj.matrix_world @ v.co) - ul_pos).length)
    lip_ws = {vgs[g.group]: g.weight for g in lip_v.groups}
    check(lip_ws.get("Neck", 0.0) < 0.01, f"Zero Neck bleed on UpperLip (Neck={lip_ws.get('Neck', 0.0):.4f})")

    # ── TEST 3: Hair Auto-Mark from Selection + Hair Rig + Spring Physics ────
    print("\n=== [3] Hair Auto-Mark, Quick Rig & Spring Physics ===")
    assigned_hairs = hair_rig.get_assigned_hair_objects(props, scene)
    hair_obj = bpy.data.objects.get("Double_high") or (assigned_hairs[0] if assigned_hairs else None)
    check(hair_obj is not None, f"Hair mesh present ({hair_obj.name if hair_obj else None})")
    markers.safe_deselect_all(bpy.context)
    hair_obj.select_set(True)
    bpy.context.view_layer.objects.active = hair_obj

    ok_h, msg_h, _polylines, _targets = hair_rig.auto_mark_selected_hair(
        bpy.context, clear_all=True, explicit_targets=[hair_obj]
    )
    check(ok_h, f"auto_mark_selected_hair: {msg_h}")
    n_chains = hair_rig.count_hair_marker_chains(scene)
    check(n_chains >= 1, f"Hair marker chains created ({n_chains})")

    ok_g, msg_g, hb_names = hair_rig.generate_hair_bones_on_armature(bpy.context, arm_obj)
    check(ok_g and len(hb_names) >= 3, f"generate_hair_bones_on_armature: {msg_g} ({len(hb_names)} bones)")

    # Bake short 20-frame hair spring physics simulation, test live % progress, ESC cancel & Hair Modification panel!
    scene.frame_start = 1
    scene.frame_end = 20
    scene.frame_set(7)
    # Add mild head nod on frames 1..20 so spring physics has real inertia to simulate
    head_pb = arm_obj.pose.bones["Head"]
    head_pb.rotation_mode = "XYZ"
    for f, ang in ((1, 0.0), (10, 0.45), (20, -0.35)):
        head_pb.rotation_euler = (ang, 0.0, 0.0)
        head_pb.keyframe_insert(data_path="rotation_euler", frame=f)

    chains_disc = hair_physics.discover_hair_chains(arm_obj)
    check(len(chains_disc) >= 1, f"discover_hair_chains found {len(chains_disc)} chain(s)")
    all_h_bones = [b for ch in chains_disc.values() for b in ch]

    # 3a. Sync Hair Chains list for Hair Modification panel
    res_sync = bpy.ops.novacap.hair_sync_chains()
    check(res_sync == {"FINISHED"} and len(props.hair_chains) == len(chains_disc),
          f"novacap.hair_sync_chains synced {len(props.hair_chains)} chain(s) into UIList")

    # 3b. Spring-Verlet live % progress + ESC cancel cleanup (close generator mid-bake!)
    verlet_pcts = []
    gen_v = hair_physics.iter_simulate_and_bake_hair_physics(bpy.context, arm_obj, frame_start=1, frame_end=20)
    try:
        for pct, _stage, _done, _tot in gen_v:
            verlet_pcts.append(float(pct))
            if pct >= 45.0:
                break
    finally:
        gen_v.close()
    check(
        len(verlet_pcts) >= 3 and verlet_pcts[0] >= 0.0 and verlet_pcts[-1] >= 45.0 and verlet_pcts[-1] < 100.0
        and all(verlet_pcts[i] <= verlet_pcts[i + 1] + 1e-6 for i in range(len(verlet_pcts) - 1)),
        f"Spring-Verlet incremental progress monotonic before ESC cancel ({verlet_pcts[0] if verlet_pcts else -1:.1f}% -> {verlet_pcts[-1] if verlet_pcts else -1:.1f}%)",
    )
    check(scene.frame_current == 7, f"Spring-Verlet ESC cancel restored scene.frame_current ({scene.frame_current} == 7)")
    leftover_v_fcs = [
        fc for fcs in hair_physics._get_action_fcurve_collections(arm_obj)
        for fc in fcs if any(f'pose.bones["{bn}"].' in fc.data_path for bn in all_h_bones)
    ]
    check(len(leftover_v_fcs) == 0, f"Spring-Verlet ESC cancel purged partial Hair F-Curves (leftover={len(leftover_v_fcs)})")

    # 3c. Cloth-Proxy live % progress + ESC cancel cleanup (close generator after frame 3!)
    cloth_pcts = []
    gen_c = hair_physics.iter_simulate_and_bake_hair_cloth_proxy(bpy.context, arm_obj, frame_start=1, frame_end=20)
    try:
        for pct, _stage, _done, _tot in gen_c:
            cloth_pcts.append(float(pct))
            if len(cloth_pcts) >= 5 and pct > 10.0:
                break
    finally:
        gen_c.close()
    check(
        len(cloth_pcts) >= 3 and cloth_pcts[-1] > 5.0 and cloth_pcts[-1] < 100.0,
        f"Cloth-Proxy incremental progress advanced before ESC cancel ({cloth_pcts[0] if cloth_pcts else -1:.1f}% -> {cloth_pcts[-1] if cloth_pcts else -1:.1f}%)",
    )
    check(scene.frame_current == 7, f"Cloth-Proxy ESC cancel restored scene.frame_current ({scene.frame_current} == 7)")
    leftover_cloth_objs = [o.name for o in bpy.data.objects if o.name.startswith(("NC_HairCloth_", "NC_HairTgt_"))]
    leftover_cloth_cons = [
        c.name for bn in all_h_bones if bn in arm_obj.pose.bones
        for c in arm_obj.pose.bones[bn].constraints if c.name == "NC_HairClothTrack"
    ]
    leftover_coll_mods = [
        o.name for o in bpy.data.objects
        if o.type == "MESH" and o.modifiers.get("NovaCap_TempHairCollision") is not None
    ]
    check(
        len(leftover_cloth_objs) == 0 and len(leftover_cloth_cons) == 0 and len(leftover_coll_mods) == 0,
        f"Cloth-Proxy ESC cancel purged all temp proxies/constraints/collision "
        f"(objs={leftover_cloth_objs}, cons={leftover_cloth_cons}, coll={leftover_coll_mods})",
    )

    # 3d. Full Spring-Verlet bake with Hair Modification overrides (custom range, bend limit, wind preset & turbulence)
    props.hair_use_custom_range = True
    props.hair_frame_start = 1
    props.hair_frame_end = 20
    props.hair_max_bend_deg = 65.0
    props.hair_wind_turbulence = 0.6
    props.hair_root_pin = 1.2
    check(bpy.ops.novacap.hair_set_wind_preset(direction="BACK") == {"FINISHED"}, "novacap.hair_set_wind_preset(BACK) succeeded")
    full_pcts = []
    ok_p, msg_p = False, ""
    gen_full = hair_physics.iter_simulate_and_bake_hair_physics(bpy.context, arm_obj)
    try:
        while True:
            pct, _stage, _done, _tot = next(gen_full)
            full_pcts.append(float(pct))
    except StopIteration as stop:
        if isinstance(stop.value, tuple) and len(stop.value) == 2:
            ok_p, msg_p = bool(stop.value[0]), str(stop.value[1])
    check(ok_p and full_pcts and full_pcts[-1] >= 99.9, f"Full Spring-Verlet bake reached 100%: {msg_p}")

    def _max_hair_rot_angle():
        from mathutils import Quaternion as _Q
        mx = 0.0
        for bn in all_h_bones:
            fc_map = hair_physics._get_bone_quat_fcurves(arm_obj, bn)
            if not fc_map:
                continue
            for kp_idx in range(len(fc_map[0].keyframe_points)):
                q = _Q((fc_map[0].keyframe_points[kp_idx].co.y,
                        fc_map[1].keyframe_points[kp_idx].co.y,
                        fc_map[2].keyframe_points[kp_idx].co.y,
                        fc_map[3].keyframe_points[kp_idx].co.y))
                check_finite = all(math.isfinite(c) for c in q)
                if not check_finite:
                    return float("nan")
                ang = abs(q.normalized().angle)
                if ang > mx:
                    mx = ang
        return mx

    ang_orig = _max_hair_rot_angle()
    check(math.isfinite(ang_orig) and ang_orig > 0.01, f"Baked Hair_* max deflection angle = {math.degrees(ang_orig):.2f}° (>0.5°)")

    # 3e. Hair Modification Panel Post-Bake Operators (Amplitude, Tip Whip, Smooth, Time Shift, Mesh Modifiers, Bone Controls)
    props.hair_mod_amplitude = 0.50
    check(bpy.ops.novacap.hair_modify_amplitude() == {"FINISHED"}, "novacap.hair_modify_amplitude (0.5x) finished")
    ang_half = _max_hair_rot_angle()
    check(
        math.isfinite(ang_half) and abs(ang_half - 0.5 * ang_orig) < max(0.05, 0.12 * ang_orig),
        f"Amplitude 0.5x scaled hair deflection cleanly ({math.degrees(ang_orig):.2f}° -> {math.degrees(ang_half):.2f}°)",
    )

    props.hair_mod_tip_whip = 1.60
    check(bpy.ops.novacap.hair_modify_tip_whip() == {"FINISHED"}, "novacap.hair_modify_tip_whip (1.6x) finished")
    check(math.isfinite(_max_hair_rot_angle()), "Tip Whip produced finite quaternions")

    props.hair_mod_smooth_passes = 3
    check(bpy.ops.novacap.hair_modify_smooth() == {"FINISHED"}, "novacap.hair_modify_smooth (3 passes) finished")
    check(math.isfinite(_max_hair_rot_angle()), "Smooth Curves produced finite quaternions")

    props.hair_mod_time_shift = 4
    check(bpy.ops.novacap.hair_modify_time_shift() == {"FINISHED"}, "novacap.hair_modify_time_shift (+4f) finished")
    first_fc = hair_physics._get_bone_quat_fcurves(arm_obj, all_h_bones[0])
    shifted_f0 = float(first_fc[0].keyframe_points[0].co.x) if first_fc else -999.0
    check(abs(shifted_f0 - 5.0) < 1e-3, f"Time Shift +4 moved first Hair keyframe 1.0 -> {shifted_f0:.1f}")

    # Hair Mesh Smooth & Volume modifiers (assign Double_high if not yet in hair list)
    markers.safe_deselect_all(bpy.context)
    hair_obj.select_set(True)
    bpy.context.view_layer.objects.active = hair_obj
    props.hair_mesh_corrective_smooth = 0.60
    props.hair_mesh_volume_offset = 0.005
    check(bpy.ops.novacap.hair_apply_mesh_modifiers(remove=False) == {"FINISHED"}, "novacap.hair_apply_mesh_modifiers(apply) finished")
    check(
        hair_obj.modifiers.get("NovaCap_HairSmooth") is not None and hair_obj.modifiers.get("NovaCap_HairVolume") is not None,
        "Added NovaCap_HairSmooth & NovaCap_HairVolume modifiers on Double_high",
    )
    check(bpy.ops.novacap.hair_apply_mesh_modifiers(remove=True) == {"FINISHED"}, "novacap.hair_apply_mesh_modifiers(remove) finished")
    check(
        hair_obj.modifiers.get("NovaCap_HairSmooth") is None and hair_obj.modifiers.get("NovaCap_HairVolume") is None,
        "Cleanly removed Hair mesh modifiers on Double_high",
    )

    # Bone select, visibility toggle, pose reset, and Clear Sim operator
    check(bpy.ops.novacap.hair_select_bones(mode="ALL") == {"FINISHED"}, "novacap.hair_select_bones(ALL) finished")
    bpy.ops.object.mode_set(mode="OBJECT")
    check(bpy.ops.novacap.hair_toggle_bones_vis() == {"FINISHED"}, "novacap.hair_toggle_bones_vis (hide) finished")
    check(bpy.ops.novacap.hair_toggle_bones_vis() == {"FINISHED"}, "novacap.hair_toggle_bones_vis (show) finished")
    check(bpy.ops.novacap.hair_reset_pose() == {"FINISHED"}, "novacap.hair_reset_pose finished")
    check(bpy.ops.novacap.autorig_clear_hair_sim() == {"FINISHED"}, "novacap.autorig_clear_hair_sim finished")

    props.hair_use_custom_range = False
    props.hair_mod_amplitude = 1.0
    props.hair_mod_tip_whip = 1.0
    props.hair_mod_time_shift = 0
    # Also clear test head nod action cleanly
    arm_obj.animation_data_clear()
    for pb in arm_obj.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)

    # ── TEST 3B: Studio Hair Wizard (Mobility Paint -> Card Curves -> B-Bones + 0%-Clip Shield + Film Physics) ──
    print("\n=== [3B] Studio Hair Wizard, Card Curves, B-Bones & Film BVH/Self-Collision Physics ===")
    wiz_hair_objs = [o for o in hair_rig.get_assigned_hair_objects(props, scene) if o.type == "MESH"]
    check(len(wiz_hair_objs) >= 1, f"Hair mesh(es) present for Studio Hair Wizard: {[o.name for o in wiz_hair_objs]}")
    if wiz_hair_objs:
        import numpy as _np
        primary_hair = wiz_hair_objs[0]
        markers.safe_deselect_all(bpy.context)
        for ho in wiz_hair_objs:
            ho.select_set(True)
        bpy.context.view_layer.objects.active = primary_hair

        # Step A: Auto-Paint Skull-Distance Mobility Mask (Blue = Scalp, Green -> Red = Free Flow)
        ok_m, msg_m, painted_objs = hair_wizard.auto_paint_hair_mobility_mask(
            bpy.context, enter_weight_paint=False
        )
        check(ok_m and len(painted_objs) == len(wiz_hair_objs), f"auto_paint_hair_mobility_mask painted {len(painted_objs)} hair mesh(es): {msg_m}")
        mob_dh = hair_wizard.read_hair_mobility_weights(primary_hair)
        check(
            mob_dh is not None and float(mob_dh.min()) <= 0.02 and float(mob_dh.max()) >= 0.75,
            f"{primary_hair.name} NC_Hair_Mobility spans Blue->Red ({float(mob_dh.min()):.2f}..{float(mob_dh.max()):.2f})",
        )

        # Step B: Detect EVERY Hair Card & Build Real Editable Blender Guide Curves!
        props.hair_accuracy_preset = "BALANCED"
        props.hair_target_chains = 12
        props.hair_chain_segments = 5
        check(bpy.ops.novacap.hair_wizard_detect_cards() == {"FINISHED"}, "novacap.hair_wizard_detect_cards finished")
        n_cards = int(props.hair_detected_cards_count)
        n_curves_init = hair_wizard.count_hair_guide_curves(scene)
        check(n_cards >= 10, f"Detected {n_cards} active hair-card islands across {[o.name for o in wiz_hair_objs]}")
        check(4 <= n_curves_init <= 12, f"Created {n_curves_init} editable Blender Curve guide lines (NC_HCURVE_*)")

        # Verify ZERO V-loop / hairpin guide curves (every curve progresses smoothly root->tip!)
        curve_chains_chk, _ = hair_wizard.get_hair_curve_chains(scene)
        min_seg_dot = 1.0
        for _cn, _pts in curve_chains_chk.items():
            for _k in range(1, len(_pts) - 1):
                _v0 = _pts[_k] - _pts[_k - 1]
                _v1 = _pts[_k + 1] - _pts[_k]
                if _v0.length > 1e-4 and _v1.length > 1e-4:
                    min_seg_dot = min(min_seg_dot, float(_v0.normalized().dot(_v1.normalized())))
        check(min_seg_dot > 0.20, f"Zero V-loop/hairpin guide curves (min_seg_dot={min_seg_dot:.3f} > 0.20)")

        # Verify WYSIWYG curve deletion: delete 1 editable curve and confirm build builds exact (n-1) chains!
        curve_objs = [o for o in scene.objects if o.type == "CURVE" and o.get("novacap_hair_curve")]
        bpy.data.objects.remove(curve_objs[-1], do_unlink=True)
        expected_chains = n_curves_init - 1

        # Step C: Confirm Curves -> Build Hair_* Chains (with Bendy Bones + Mobility Skinning + 0%-Clip Shield!)
        props.hair_use_bbones = True
        props.hair_bbone_segments = 6
        props.hair_outside_surface_shield = True
        props.hair_shield_offset = 0.002
        check(bpy.ops.novacap.hair_wizard_build_rig() == {"FINISHED"}, "novacap.hair_wizard_build_rig finished")
        wiz_chains = hair_physics.discover_hair_chains(arm_obj)
        check(
            len(wiz_chains) == expected_chains,
            f"WYSIWYG editable curves built exact {len(wiz_chains)}/{expected_chains} Hair_* chains",
        )
        wiz_bones = [bn for bl in wiz_chains.values() for bn in bl]
        bbone_ok = all(arm_obj.data.bones[bn].bbone_segments == 6 for bn in wiz_bones)
        check(bbone_ok, f"All {len(wiz_bones)} Hair_* bones have Bendy Bones enabled (bbone_segments=6)")

        # Verify Blue-painted scalp verts stayed 100% Head while Red tips bound to Hair_* bones!
        vg_dh = {vg.index: vg.name for vg in primary_hair.vertex_groups}
        blue_idxs = [i for i in range(len(mob_dh)) if mob_dh[i] <= 0.01][:50]
        red_idxs = [i for i in range(len(mob_dh)) if mob_dh[i] >= 0.85][:50]
        blue_head_ok = all(
            sum(g.weight for g in primary_hair.data.vertices[i].groups if vg_dh.get(g.group) == "Head") >= 0.98
            for i in blue_idxs
        ) if blue_idxs else True
        red_hair_ok = any(
            sum(g.weight for g in primary_hair.data.vertices[i].groups if vg_dh.get(g.group, "").startswith("Hair_")) >= 0.70
            for i in red_idxs
        ) if red_idxs else True
        check(blue_head_ok and red_hair_ok, f"Card-pure Mobility Skinning: Blue=100% Head ({len(blue_idxs)} checked), Red=Hair_* ({len(red_idxs)} checked)")

        # Verify 0%-Clip Safety Shield uses OUTSIDE (NOT OUTSIDE_SURFACE!) & causes 0.0% rest-pose hair collapse!
        shield_ok = all(
            ho.modifiers.get("NovaCap_HairShield") is not None
            and ho.modifiers["NovaCap_HairShield"].wrap_mode == "OUTSIDE"
            for ho in wiz_hair_objs
        )
        check(shield_ok, "0%-Clip Safety Shield attached with wrap_mode='OUTSIDE' (never collapses outside hair!)")

        bpy.context.view_layer.update()
        raw_h = _np.empty(len(primary_hair.data.vertices) * 3, dtype=_np.float32)
        primary_hair.data.vertices.foreach_get("co", raw_h)
        raw_h = raw_h.reshape(-1, 3)
        ev_h = primary_hair.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me_h = ev_h.to_mesh()
        ev_co = _np.empty(len(me_h.vertices) * 3, dtype=_np.float32)
        me_h.vertices.foreach_get("co", ev_co)
        ev_co = ev_co.reshape(-1, 3)
        ev_h.to_mesh_clear()
        p95_rest_disp = float(_np.percentile(_np.linalg.norm(ev_co - raw_h, axis=1), 95))
        check(
            p95_rest_disp < 0.002,
            f"Zero rest-pose hair collapse after Build Rig (p95 displacement = {p95_rest_disp * 1000:.2f} mm < 2.0 mm)",
        )

        # Step D: Film-Grade Coupled Physics Bake (Pre-Roll + Face/Body/Hands BVH + Hair Self-Collision + Cohesion + Air Drag!)
        head_pb = arm_obj.pose.bones["Head"]
        head_pb.rotation_mode = "XYZ"
        for f, rot in ((1, (0.0, 0.0, 0.0)), (8, (0.32, 0.0, 0.35)), (16, (-0.25, 0.0, -0.30))):
            head_pb.rotation_euler = rot
            head_pb.keyframe_insert(data_path="rotation_euler", frame=f)
        if "LeftArm" in arm_obj.pose.bones and "LeftForeArm" in arm_obj.pose.bones:
            la = arm_obj.pose.bones["LeftArm"]
            lfa = arm_obj.pose.bones["LeftForeArm"]
            la.rotation_mode = "XYZ"
            lfa.rotation_mode = "XYZ"
            for f, r_a, r_f in (
                (1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                (8, (-0.9, 0.0, 0.6), (0.0, 0.0, 1.1)),
                (16, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ):
                la.rotation_euler = r_a
                lfa.rotation_euler = r_f
                la.keyframe_insert(data_path="rotation_euler", frame=f)
                lfa.keyframe_insert(data_path="rotation_euler", frame=f)

        props.hair_use_custom_range = True
        props.hair_frame_start = 1
        props.hair_frame_end = 16
        props.hair_preroll_frames = 6
        props.hair_mesh_surface_collision = True
        props.hair_self_collision = True
        props.hair_cohesion = 0.35
        props.hair_air_drag_aniso = 0.45
        props.hair_twist_coupling = 0.35
        props.hair_substeps = 4

        ok_film, msg_film = hair_physics.simulate_and_bake_hair_physics(bpy.context, arm_obj, frame_start=1, frame_end=16)
        check(
            ok_film and "Face/Body/Hands BVH" in msg_film and "Self-Collision" in msg_film and "Pre-Roll" in msg_film,
            f"Film Hair Physics baked with BVH + Self-Collision + Pre-Roll: {msg_film}",
        )

        # Verify 0 NaN/Inf across all baked multi-strand Hair_* F-Curves & check BVH penetration on peak frame 8!
        scene.frame_set(8)
        bpy.context.view_layer.update()
        eval_bvh = hair_physics._build_body_surface_bvh(body_obj, bpy.context.evaluated_depsgraph_get(), scene)
        deep_clips = 0
        nan_quats = 0
        for bn in wiz_bones:
            pb = arm_obj.pose.bones[bn]
            if not all(math.isfinite(c) for c in pb.rotation_quaternion):
                nan_quats += 1
            if eval_bvh is not None:
                tip_w = arm_obj.matrix_world @ pb.tail
                bvh_t, mw_t, mwi_t, nm_t = eval_bvh
                loc_l, no_l, _i, _d = bvh_t.find_nearest(mwi_t @ tip_w)
                if loc_l is not None and no_l is not None:
                    sd = (tip_w - (mw_t @ loc_l)).dot((nm_t @ no_l).normalized())
                    if sd < -0.008:
                        deep_clips += 1
        check(nan_quats == 0, f"Film Hair Physics produced 0 NaN quaternions across {len(wiz_bones)} bones")
        check(deep_clips == 0, f"Zero deep face/body/hand bone penetrations on peak frame 8 (clips={deep_clips})")

        # Clean up wizard test guides/action cleanly before TEST 4
        props.hair_use_custom_range = False
        hair_wizard.clear_hair_guide_curves()
        arm_obj.animation_data_clear()
        for pb in arm_obj.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_euler = (0, 0, 0)

    # ── TEST 4: Face-Only BVH Import & Retargeting (Fast + Classic FK!) ──────
    print("\n=== [4] Face-Only BVH Import & Retargeting (Fast + Classic FK) ===")
    if os.path.isfile(FACE_BVH):
        before_objs = set(bpy.data.objects.keys())
        bpy.ops.import_anim.bvh(
            filepath=FACE_BVH, axis_forward='-Z', axis_up='Y',
            global_scale=1.0, use_fps_scale=False,
            update_scene_fps=False, update_scene_duration=False,
        )
        new_objs = [bpy.data.objects[n] for n in (set(bpy.data.objects.keys()) - before_objs) if bpy.data.objects[n].type == "ARMATURE"]
        check(len(new_objs) == 1, f"Imported Face-Only BVH armature ({[o.name for o in new_objs]})")
        src_face = new_objs[0]

        # Test auto-scale guard: height of Face-Only BVH must be ~0.18m (small, NOT 23x explosion!)
        src_h = bc_retarget._compute_rig_height(src_face)
        check(0.05 < src_h < 0.35, f"Face-Only BVH height properly recognized as small ({src_h:.3f}m)")

        # Load blendcap_to_novacap.json pairs into scene
        import json as _json
        with open(NOVACAP_MAP, "r", encoding="utf-8") as f:
            map_data = _json.load(f)
        bc_retarget._populate_pairs_from_map(scene, map_data)
        scene.blendcap_retarget_source = src_face
        scene.blendcap_retarget_target = arm_obj
        scene.blendcap_retarget_face_head_source = "Head"
        scene.blendcap_retarget_face_head_target = "Head"

        # Bake frames 1..600 (covering f=30, 120, 510, 551, 575!) with Fast FK & Classic FK engines!
        for engine_name, fast_flag in (("Fast FK", True), ("Classic FK", False)):
            arm_obj.animation_data_clear()
            for pb in arm_obj.pose.bones:
                pb.location = (0, 0, 0)
                pb.rotation_quaternion = (1, 0, 0, 0)
                pb.rotation_euler = (0, 0, 0)
            f_end = 600 if fast_flag else 125
            pairs_list = list(scene.blendcap_retarget_pairs)
            resolved = bc_retarget._resolve_pair_names_for_bake(scene)
            try:
                if fast_flag:
                    from blendcap.retarget.bake_fk_fast import _matrix_bake_pairs_iter_fast
                    for _ in _matrix_bake_pairs_iter_fast(pairs_list, src_face, arm_obj, 1, f_end):
                        pass
                else:
                    from blendcap.retarget.bake_fk import _matrix_bake_pairs_iter
                    for _ in _matrix_bake_pairs_iter(pairs_list, src_face, arm_obj, 1, f_end):
                        pass
            finally:
                bc_retarget._restore_pair_names_after_bake(resolved)

            check(arm_obj.animation_data is not None and arm_obj.animation_data.action is not None, f"{engine_name} created Action")
            # Check f=121 (BVH frame 120, 1-indexed) full blink closure via automatic eye-slit proportion scaling!
            scene.frame_set(121)
            bpy.context.view_layer.update()
            ul_pb = arm_obj.pose.bones["LeftUpperLid"]
            ul_rest_z = (arm_obj.matrix_world @ ul_pb.bone.head_local).z
            ll_rest_z = (arm_obj.matrix_world @ arm_obj.pose.bones["LeftLowerLid"].bone.head_local).z
            ul_cur_z = (arm_obj.matrix_world @ ul_pb.matrix.translation).z
            slit_h = ul_rest_z - ll_rest_z
            close_pct = (ul_rest_z - ul_cur_z) / max(slit_h, 1e-4) * 100.0
            check(
                close_pct >= 88.0 and close_pct <= 125.0,
                f"{engine_name} f=120 full blink eye-slit closure = {close_pct:.1f}% (slit={slit_h*1000:.1f}mm)"
            )

            if fast_flag:
                # Check f=552 (f=551 angry snarl) brow down & f=576 (f=575 scream) jaw open!
                scene.frame_set(552)
                bpy.context.view_layer.update()
                b2_pb = arm_obj.pose.bones["LeftBrow2"]
                b2_drop_mm = ((arm_obj.matrix_world @ b2_pb.bone.head_local).z - (arm_obj.matrix_world @ b2_pb.matrix.translation).z) * 1000.0
                check(b2_drop_mm > 3.5, f"Fast FK f=551 angry scowl LeftBrow2 drop = {b2_drop_mm:.2f}mm (>3.5mm)")

                scene.frame_set(576)
                bpy.context.view_layer.update()
                jaw_pb = arm_obj.pose.bones["Jaw"]
                jaw_ang = math.degrees(jaw_pb.matrix.to_quaternion().rotation_difference(jaw_pb.bone.matrix_local.to_quaternion()).angle)
                check(jaw_ang > 12.0 and jaw_ang < 45.0, f"Fast FK f=575 scream Jaw angle = {jaw_ang:.1f} deg")

                # Verify zero NaN across every fcurve
                fcurves = list(bc_retarget._iter_action_fcurves(arm_obj.animation_data.action))
                has_nan = any(
                    not math.isfinite(kp.co.y)
                    for fc in fcurves
                    for kp in fc.keyframe_points
                )
                check(len(fcurves) > 0 and not has_nan, f"Fast FK zero NaN/Inf across {len(fcurves)} F-Curves")

        bpy.data.objects.remove(src_face, do_unlink=True)

    # ── TEST 5: Full-Body + Hands + Face BVH Retargeting (c2_2cBHRF.bvh) ─────
    print("\n=== [5] Full-Body + Hands + Face BVH Retargeting ===")
    if os.path.isfile(BODY_BVH):
        before_objs = set(bpy.data.objects.keys())
        bpy.ops.import_anim.bvh(
            filepath=BODY_BVH, axis_forward='-Z', axis_up='Y',
            global_scale=1.0, use_fps_scale=False,
            update_scene_fps=False, update_scene_duration=False,
        )
        new_objs = [bpy.data.objects[n] for n in (set(bpy.data.objects.keys()) - before_objs) if bpy.data.objects[n].type == "ARMATURE"]
        check(len(new_objs) == 1, f"Imported Body+Hands+Face BVH ({[o.name for o in new_objs]})")
        src_body = new_objs[0]

        arm_obj.animation_data_clear()
        for pb in arm_obj.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_euler = (0, 0, 0)

        scene.blendcap_retarget_source = src_body
        scene.blendcap_retarget_target = arm_obj
        pairs_list = list(scene.blendcap_retarget_pairs)
        resolved = bc_retarget._resolve_pair_names_for_bake(scene)
        try:
            from blendcap.retarget.bake_fk_fast import _matrix_bake_pairs_iter_fast
            for _ in _matrix_bake_pairs_iter_fast(pairs_list, src_body, arm_obj, 1, 60):
                pass
        finally:
            bc_retarget._restore_pair_names_after_bake(resolved)

        fcurves = list(bc_retarget._iter_action_fcurves(arm_obj.animation_data.action))
        driven_bones = set()
        for fc in fcurves:
            if fc.data_path.startswith('pose.bones["'):
                driven_bones.add(fc.data_path.split('"')[1])
        for must_drive in ("Hips", "Spine", "Head", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg", "LeftHandIndex1", "Jaw"):
            check(must_drive in driven_bones, f"Full-Body retarget drove '{must_drive}'")
        has_nan = any(not math.isfinite(kp.co.y) for fc in fcurves for kp in fc.keyframe_points)
        check(len(fcurves) > 0 and not has_nan, f"Full-Body retarget zero NaN/Inf across {len(fcurves)} F-Curves")

        # Also test Retarget utilities: bone ordering & name matching
        from blendcap.retarget import bone_ordering, name_matching
        ordered = bone_ordering._ordered_bones_for_add_all(arm_obj)
        check(len(ordered) == len(arm_obj.data.bones), f"bone_ordering._ordered_bones_for_add_all returned all {len(ordered)} bones")
        matched_head = name_matching._resolve_against_rig("Head", arm_obj, "")
        check(matched_head == "Head", f"name_matching._resolve_against_rig matched Head -> {matched_head}")
        auto_pairs = name_matching._auto_match_pairs(src_body, arm_obj, "", "")
        check(len(auto_pairs) >= 40, f"name_matching._auto_match_pairs matched {len(auto_pairs)} body/hand/face pairs")

        # Test Phase 1 Bounded Pole-Vector Knee Stabilizer directly on retargeted armature!
        chains = bc_retarget.discover_leg_chains(arm_obj)
        check(len(chains) == 2, f"knee_stabilizer.discover_leg_chains found {len(chains)} leg chains: {chains}")
        ks_res = bc_retarget.stabilize_armature_knees(scene, arm_obj, frame_start=1, frame_end=60)
        fcurves_after = list(bc_retarget._iter_action_fcurves(arm_obj.animation_data.action))
        has_nan_ks = any(not math.isfinite(kp.co.y) for fc in fcurves_after for kp in fc.keyframe_points)
        check(ks_res.get("chains") == 2 and not has_nan_ks, f"knee_stabilizer stabilized knees cleanly: {ks_res}")

        bpy.data.objects.remove(src_body, do_unlink=True)

    # ── TEST 6: Nova Cap Bridge Handlers, ARKit Shape Keys & Live HTTP ───────
    print("\n=== [6] Nova Cap Bridge Handlers, ARKit Shape Keys & Live HTTP ===")
    h = nc_bridge._handle_health()
    check(h.get("ok") is True and "blender_version" in h, f"Bridge _handle_health: {h}")

    sc = nc_bridge._handle_scene()
    check(sc.get("ok") is True and len(sc.get("armatures", [])) >= 1, f"Bridge _handle_scene armatures={sc.get('armatures')}")

    # Create a synthetic mesh with ARKit Shape Keys to test _apply_face_shapekeys end-to-end!
    sk_mesh_data = bpy.data.meshes.new("QA_ARKit_Head_Mesh")
    sk_mesh_data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    sk_obj = bpy.data.objects.new("QA_ARKit_Head", sk_mesh_data)
    scene.collection.objects.link(sk_obj)
    sk_obj.shape_key_add(name="Basis", from_mix=False)
    for sk_name in ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight", "browDownLeft", "browDownRight", "mouthPucker", "tongueOut"):
        sk_obj.shape_key_add(name=sk_name, from_mix=False)

    if os.path.isfile(FACE_BVH) and os.path.isfile(FACE_NPZ):
        res_imp = nc_bridge._handle_import({
            "clip_name": "QA_FaceOnly_Bridge",
            "armature_name": "QA_FaceOnly_Bridge_F",
            "import_bvh": True,
            "bvh_path": FACE_BVH,
            "face_npz": FACE_NPZ,
            "face_only": True,
            "set_retarget_source": True,
            "target_rig": arm_obj.name,
            "apply_face_shapekeys": True,
            "target_mesh": sk_obj.name,
            "face_boost": 1.0,
            "sync_scene": True,
            "fps": 16.6,
        })
        check(
            res_imp.get("ok") is True
            and res_imp.get("armature") == "QA_FaceOnly_Bridge_F"
            and res_imp.get("face_only") is True
            and res_imp.get("retarget_source_set") is True
            and res_imp.get("retarget_target_set") == arm_obj.name
            and res_imp.get("face_mesh") == sk_obj.name
            and res_imp.get("face_keys_matched") == 9
            and res_imp.get("face_frames", 0) > 500,
            f"Bridge _handle_import Face-Only BVH + ARKit Shape Keys: {res_imp}"
        )
        # Verify ARKit shape key values actually animated on frame 120 (blink) & frame 576 (jawOpen)
        scene.frame_set(120)
        bpy.context.view_layer.update()
        bl_val = float(sk_obj.data.shape_keys.key_blocks["eyeBlinkLeft"].value)
        check(bl_val > 0.85, f"ARKit Shape Key eyeBlinkLeft f=120 = {bl_val:.3f} (>0.85)")

        scene.frame_set(576)
        bpy.context.view_layer.update()
        jw_val = float(sk_obj.data.shape_keys.key_blocks["jawOpen"].value)
        check(jw_val > 0.35, f"ARKit Shape Key jawOpen f=576 = {jw_val:.3f} (>0.35)")

        # Live HTTP server round-trip (start Bridge server on high test port, drain jobs, call BridgeClient)
        import threading
        from studio.bridge_client import BridgeClient
        test_port = 19877
        started_ok = bool(nc_bridge.start_server(test_port))
        check(started_ok, f"Bridge HTTP server started on port {test_port}")
        if started_ok:
            try:
                client = BridgeClient("127.0.0.1", test_port)
                resp_box = {}
                def _bg_call():
                    resp_box["health"] = client.health(timeout=4.0)
                    resp_box["scene"] = client.scene(timeout=4.0)
                t = threading.Thread(target=_bg_call, daemon=True)
                t.start()
                import time
                t0 = time.monotonic()
                while t.is_alive() and (time.monotonic() - t0) < 5.0:
                    nc_bridge._drain_jobs()
                    time.sleep(0.02)
                t.join(timeout=1.0)
                h_ok, h_data = resp_box.get("health", (False, {}))
                s_ok, s_data = resp_box.get("scene", (False, {}))
                check(h_ok and h_data.get("ok") is True, f"Live Bridge HTTP /health: {h_data}")
                check(
                    s_ok and s_data.get("ok") is True and any(
                        m.get("name") == sk_obj.name and m.get("arkit_matches", 0) >= 8
                        for m in s_data.get("shapekey_meshes", [])
                    ),
                    f"Live Bridge HTTP /scene shapekey_meshes={s_data.get('shapekey_meshes')}",
                )
            finally:
                nc_bridge.stop_server()

    # ── TEST 7: Standalone apply_face_blendshapes.py in Blender 5.2 ──────────
    print("\n=== [7] Standalone apply_face_blendshapes.py in Blender 5.2 ===")
    if os.path.isfile(FACE_NPZ):
        sk_obj.data.shape_keys.animation_data_clear()
        bpy.ops.object.select_all(action='DESELECT')
        sk_obj.select_set(True)
        bpy.context.view_layer.objects.active = sk_obj
        import apply_face_blendshapes as afb
        afb.NPZ_PATH = FACE_NPZ
        try:
            afb.main()
            scene.frame_set(120)
            bpy.context.view_layer.update()
            bl_afb = float(sk_obj.data.shape_keys.key_blocks["eyeBlinkLeft"].value)
            check(bl_afb > 0.85, f"apply_face_blendshapes.py keyframed eyeBlinkLeft f=120 = {bl_afb:.3f}")
        except Exception as exc:
            check(False, f"apply_face_blendshapes.py crashed in Blender 5.2: {type(exc).__name__}: {exc}")

    # ── TEST 8: Phase 2 60fps Binary TCP Live Stream + 1-Click Slotted Action Bake ──
    print("\n=== [8] Phase 2 60fps TCP Live Bone/ARKit Stream & Blender 5.2 Bake ===")
    if os.path.isfile(FACE_BVH) and os.path.isfile(FACE_NPZ):
        import time as _time
        from studio.live_stream import LiveBoneStreamServer, prepare_stream_take

        sk_obj.data.shape_keys.animation_data_clear()
        for kb in sk_obj.data.shape_keys.key_blocks:
            kb.value = 0.0

        prepared = prepare_stream_take("QA_LiveFace", bvh_path=FACE_BVH, face_npz=FACE_NPZ)
        # Keep bake snappy in CI by slicing first 140 frames (covers f=120 full blink!)
        prepared.poses_zup = prepared.poses_zup[:140].copy()
        prepared.arkit_vals = prepared.arkit_vals[:140].copy()
        prepared.total_frames = int(prepared.poses_zup.shape[0])

        srv = LiveBoneStreamServer("127.0.0.1", 0)
        srv.start()
        srv.set_take(prepared, initial_frame=0)
        live_arm_name = ""
        try:
            st = nc_bridge.start_live_stream("127.0.0.1", srv.port, target_mesh=sk_obj.name, face_boost=1.0)
            check(st.get("connected") is True, f"Bridge TCP live client connected on port {srv.port}")

            # Wait for schema + initial pose and publish blink frame 120!
            t0 = _time.monotonic()
            while (_time.monotonic() - t0) < 4.0:
                nc_bridge._LIVE_CLIENT.poll_main_thread()
                if nc_bridge.get_live_status().get("armature"):
                    break
                _time.sleep(0.02)

            srv.publish_frame(120)
            t1 = _time.monotonic()
            while (_time.monotonic() - t1) < 4.0:
                nc_bridge._LIVE_CLIENT.poll_main_thread()
                if nc_bridge.get_live_status().get("last_frame") == 120 and nc_bridge.get_live_status().get("frames_applied", 0) >= 2:
                    break
                _time.sleep(0.02)

            lst = nc_bridge.get_live_status()
            live_arm_name = lst.get("armature", "")
            live_arm = bpy.data.objects.get(live_arm_name) if live_arm_name else None
            check(live_arm is not None and len(live_arm.data.bones) == prepared.n_bones,
                  f"Live TCP created armature '{live_arm_name}' with {len(live_arm.data.bones) if live_arm else 0} bones")
            live_blink = float(sk_obj.data.shape_keys.key_blocks["eyeBlinkLeft"].value)
            check(live_blink > 0.85, f"Live TCP drove ARKit eyeBlinkLeft f=120 = {live_blink:.3f} (>0.85)")

            # Request 1-click full-take Bake -> Blender 5.2 Slotted Action
            req_b = nc_bridge.request_live_bake()
            check(req_b.get("ok") is True, "Client requested 1-click full-take bake (tag b'R')")
            t2 = _time.monotonic()
            while (_time.monotonic() - t2) < 8.0:
                nc_bridge._LIVE_CLIENT.poll_main_thread()
                if nc_bridge.get_live_status().get("last_bake", {}).get("ok"):
                    break
                _time.sleep(0.02)

            lb = nc_bridge.get_live_status().get("last_bake", {})
            check(
                lb.get("ok") is True and lb.get("frames") == 140 and lb.get("bones") == prepared.n_bones and lb.get("face_keys") == 9,
                f"Live 1-click Blender 5.2 Slotted Action bake: {lb}",
            )
            if live_arm is not None and live_arm.animation_data and live_arm.animation_data.action:
                live_fcs = list(bc_retarget._iter_action_fcurves(live_arm.animation_data.action))
                has_nan_live = any(not math.isfinite(kp.co.y) for fc in live_fcs for kp in fc.keyframe_points)
                check(len(live_fcs) > 0 and not has_nan_live,
                      f"Baked live Action has {len(live_fcs)} F-Curves with 0 NaN/Inf")
        finally:
            nc_bridge.stop_live_stream()
            srv.stop()
            if live_arm_name and live_arm_name in bpy.data.objects:
                bpy.data.objects.remove(bpy.data.objects[live_arm_name], do_unlink=True)

    # Clean up QA objects
    bpy.data.objects.remove(sk_obj, do_unlink=True)

    # ── TEST 9: Stylized Big-Head Slim-Waist A-Pose Auto-Markers (Zero Floating Joints!) ──
    print("\n=== [9] Stylized Big-Head A-Pose Auto-Markers (Armpit Shoulder + Anti-Float Hip) ===")
    import bmesh as _bm
    from mathutils import Vector as _Vec
    _H = 1.60
    _b = _bm.new()

    def _cap(p0, p1, r0, r1, segs=12, rings=8):
        p0, p1 = _Vec(p0), _Vec(p1)
        ax = p1 - p0
        if ax.length < 1e-6:
            return
        zd = ax.normalized()
        up = _Vec((0, 1, 0)) if abs(zd.y) < 0.9 else _Vec((1, 0, 0))
        xd = up.cross(zd).normalized()
        yd = zd.cross(xd).normalized()
        rv_all = []
        for ri in range(rings + 1):
            t = ri / rings
            c = p0.lerp(p1, t)
            r = r0 * (1.0 - t) + r1 * t
            rv_all.append([
                _b.verts.new(c + xd * (r * math.cos(2 * math.pi * si / segs)) + yd * (r * math.sin(2 * math.pi * si / segs)))
                for si in range(segs)
            ])
        for ri in range(rings):
            for si in range(segs):
                sn = (si + 1) % segs
                _b.faces.new((rv_all[ri][si], rv_all[ri][sn], rv_all[ri + 1][sn], rv_all[ri + 1][si]))
        c0, c1 = _b.verts.new(p0), _b.verts.new(p1)
        for si in range(segs):
            sn = (si + 1) % segs
            _b.faces.new((rv_all[0][sn], rv_all[0][si], c0))
            _b.faces.new((rv_all[-1][si], rv_all[-1][sn], c1))

    def _ell(center, rx, ry, rz):
        ret = _bm.ops.create_uvsphere(_b, u_segments=16, v_segments=12, radius=1.0)
        for v in ret["verts"]:
            v.co = _Vec((center[0] + v.co.x * rx, center[1] + v.co.y * ry, center[2] + v.co.z * rz))

    _ell((0, 0, 0.89 * _H), 0.092 * _H, 0.098 * _H, 0.11 * _H)
    _cap((0, 0, 0.73 * _H), (0, 0, 0.79 * _H), 0.025 * _H, 0.023 * _H)
    _ell((0, 0, 0.69 * _H), 0.075 * _H, 0.055 * _H, 0.055 * _H)
    _cap((0, 0, 0.56 * _H), (0, 0, 0.68 * _H), 0.048 * _H, 0.068 * _H)
    _ell((0, 0, 0.49 * _H), 0.092 * _H, 0.068 * _H, 0.078 * _H)
    for _sgn in (1.0, -1.0):
        _cap((_sgn * 0.048 * _H, 0, 0.45 * _H), (_sgn * 0.044 * _H, 0, 0.25 * _H), 0.044 * _H, 0.029 * _H)
        _cap((_sgn * 0.044 * _H, 0, 0.25 * _H), (_sgn * 0.038 * _H, 0, 0.05 * _H), 0.028 * _H, 0.017 * _H)
        _ell((_sgn * 0.042 * _H, -0.025 * _H, 0.018 * _H), 0.022 * _H, 0.055 * _H, 0.018 * _H)
        _sh = _Vec((_sgn * 0.075 * _H, 0.0, 0.71 * _H))
        _el = _Vec((_sgn * 0.145 * _H, 0.008 * _H, 0.59 * _H))
        _wr = _Vec((_sgn * 0.215 * _H, -0.005 * _H, 0.48 * _H))
        _hp = _Vec((_sgn * 0.255 * _H, -0.010 * _H, 0.45 * _H))
        _cap(_sh, _el, 0.028 * _H, 0.021 * _H)
        _cap(_el, _wr, 0.020 * _H, 0.014 * _H)
        _cap(_wr, _hp, 0.022 * _H, 0.020 * _H)
        for _dy in (-0.022, -0.011, 0.0, 0.011, 0.020):
            _f0 = _hp + _Vec((0, _dy * _H, 0))
            _f1 = _f0 + _Vec((_sgn * 0.038 * _H, _dy * 0.25 * _H, -0.026 * _H))
            _cap(_f0, _f1, 0.0045 * _H, 0.003 * _H, segs=6, rings=3)

    _smesh = bpy.data.meshes.new("QA_StylizedGirl")
    _b.to_mesh(_smesh)
    _b.free()
    # Link parts into one connected island (matching single body mesh topology)
    _b2 = _bm.new()
    _b2.from_mesh(_smesh)
    _b2.verts.ensure_lookup_table()
    _vis, _comps = set(), []
    for _v in _b2.verts:
        if _v.index in _vis:
            continue
        _stk, _cmp = [_v], []
        _vis.add(_v.index)
        while _stk:
            _cur = _stk.pop()
            _cmp.append(_cur)
            for _e in _cur.link_edges:
                _ov = _e.other_vert(_cur)
                if _ov.index not in _vis:
                    _vis.add(_ov.index)
                    _stk.append(_ov)
        _comps.append(_cmp)
    for _ci in range(1, len(_comps)):
        _b2.edges.new((_comps[0][0], _comps[_ci][0]))
    _b2.to_mesh(_smesh)
    _b2.free()

    _sobj = bpy.data.objects.new("QA_StylizedGirl", _smesh)
    scene.collection.objects.link(_sobj)
    bpy.context.view_layer.update()

    _old_body = props.body_mesh
    _old_eye_mode = props.eye_mode
    _old_teeth_mode = props.teeth_mode
    _old_tongue = props.tongue_mesh
    try:
        props.body_mesh = _sobj
        props.eye_mode = "NONE"
        props.teeth_mode = "NONE"
        props.tongue_mesh = None
        markers.clear_all_markers()
        ok_sty, msg_sty = markers.auto_place_all_markers(bpy.context)
        check(ok_sty, f"Stylized A-Pose Auto-Place All succeeded: {msg_sty}")

        _stree = markers.build_world_bvhtree(_sobj)
        _interior_keys = ("neck", "spine_root", "shoulder_l", "elbow_l", "wrist_l", "hip_l", "knee_l", "ankle_l")
        _outside_joints = []
        for _jk in _interior_keys:
            _jp = markers.get_marker_pos(_jk)
            if _jp is None:
                _outside_joints.append(f"{_jk}=None")
                continue
            _yp, _, _, _ = _stree.ray_cast(_jp, _Vec((0, 1, 0)), 0.5)
            _yn, _, _, _ = _stree.ray_cast(_jp, _Vec((0, -1, 0)), 0.5)
            _xp, _, _, _ = _stree.ray_cast(_jp, _Vec((1, 0, 0)), 0.5)
            _xn, _, _, _ = _stree.ray_cast(_jp, _Vec((-1, 0, 0)), 0.5)
            if not ((_yp is not None and _yn is not None) or (_xp is not None and _xn is not None)):
                _outside_joints.append(f"{_jk}=({_jp.x/_H:+.3f}H,{_jp.z/_H:.3f}H)")
        check(len(_outside_joints) == 0, f"All 8 stylized A-pose interior joints strictly inside mesh (outside={_outside_joints})")

        _sh_p = markers.get_marker_pos("shoulder_l")
        _el_p = markers.get_marker_pos("elbow_l")
        _hip_p = markers.get_marker_pos("hip_l")
        check(
            _sh_p is not None and 0.055 * _H <= _sh_p.x <= 0.100 * _H and 0.675 * _H <= _sh_p.z <= 0.745 * _H,
            f"Stylized shoulder_l inside deltoid (NOT mid-bicep): ({_sh_p.x/_H:+.3f}H, {_sh_p.z/_H:.3f}H)",
        )
        check(
            _el_p is not None and (_el_p - _Vec((0.145 * _H, 0.008 * _H, 0.59 * _H))).length < 0.045,
            f"Stylized elbow_l accurate to elbow hinge: ({_el_p.x/_H:+.3f}H, {_el_p.z/_H:.3f}H)",
        )
        check(
            _hip_p is not None and 0.025 * _H <= _hip_p.x <= 0.075 * _H,
            f"Stylized hip_l inside upper thigh (NOT floating beside hip!): x={_hip_p.x/_H:+.3f}H",
        )
        # Verify marker_overlay & active selection helper work cleanly
        from blendcap.autorig import marker_overlay
        _sel_obj = markers.select_marker_by_key(bpy.context, "shoulder_l")
        check(
            _sel_obj is not None and markers.get_active_marker_key(bpy.context) == "shoulder_l"
            and markers.get_marker_key_of(_sel_obj) == "shoulder_l"
            and callable(marker_overlay.ensure_marker_overlay_registered),
            "Active marker selection & overlay helpers work cleanly",
        )
    finally:
        props.body_mesh = _old_body
        props.eye_mode = _old_eye_mode
        props.teeth_mode = _old_teeth_mode
        props.tongue_mesh = _old_tongue
        markers.clear_all_markers()
        bpy.data.objects.remove(_sobj, do_unlink=True)
        bpy.data.meshes.remove(_smesh, do_unlink=True)

    # ── TEST 10: Studio Cloth Simulation (Multi-Layer Dress + Cape, Pre-Roll, Wind, 0%-Clip Shield & Proxy Cage) ──
    print("\n=== [10] Studio Cloth Simulation (Multi-Layer Dress + Cape + Pre-Roll + Proxy Cage) ===")
    from blendcap.autorig import cloth_sim
    _cb_min, _cb_max = markers.get_world_bbox(body_obj)
    _cH = max(0.3, _cb_max.z - _cb_min.z)
    _cmid_x = 0.5 * (_cb_min.x + _cb_max.x)
    _cmid_y = 0.5 * (_cb_min.y + _cb_max.y)

    # Build a flared single-layer Dress (Layer 0) around body_obj (bodice z=0.58..0.76*H, flared skirt down to 0.30*H)
    _bm_d = _bm.new()
    _d_segs, _d_rings = 24, 14
    _d_rows = []
    for _ri in range(_d_rings + 1):
        _t = _ri / float(_d_rings)  # 0=hem (0.30H), 1=top bodice (0.76H)
        _z = _cb_min.z + (0.30 + 0.46 * _t) * _cH
        # Flared bell skirt below waist (0.60H), fitted bodice above waist
        _rx = (0.165 - 0.080 * _t) * _cH if _t < 0.65 else (0.112 + 0.012 * (_t - 0.65)) * _cH
        _ry = (0.140 - 0.060 * _t) * _cH if _t < 0.65 else (0.098 + 0.010 * (_t - 0.65)) * _cH
        _row = []
        for _si in range(_d_segs):
            _ang = 2.0 * math.pi * _si / float(_d_segs)
            _row.append(_bm_d.verts.new(_Vec((_cmid_x + _rx * math.cos(_ang), _cmid_y + _ry * math.sin(_ang), _z))))
        _d_rows.append(_row)
    for _ri in range(_d_rings):
        for _si in range(_d_segs):
            _sn = (_si + 1) % _d_segs
            _bm_d.faces.new((_d_rows[_ri][_si], _d_rows[_ri][_sn], _d_rows[_ri + 1][_sn], _d_rows[_ri + 1][_si]))
    _d_mesh = bpy.data.meshes.new("QA_GreenDress")
    _bm_d.to_mesh(_d_mesh)
    _bm_d.free()
    _d_obj = bpy.data.objects.new("QA_GreenDress", _d_mesh)
    scene.collection.objects.link(_d_obj)

    # Build an outer flowing Cape (Layer 2) draped behind the dress
    _bm_c = _bm.new()
    _c_cols, _c_rows_n = 10, 12
    _c_grid = []
    for _ri in range(_c_rows_n + 1):
        _t = _ri / float(_c_rows_n)  # 0=bottom (0.28H), 1=collar (0.80H)
        _z = _cb_min.z + (0.28 + 0.52 * _t) * _cH
        _y = _cmid_y + (0.19 - 0.09 * _t) * _cH
        _hw = (0.19 - 0.09 * _t) * _cH
        _row = [_bm_c.verts.new(_Vec((_cmid_x + (-_hw + 2.0 * _hw * (_ci / float(_c_cols))), _y, _z))) for _ci in range(_c_cols + 1)]
        _c_grid.append(_row)
    for _ri in range(_c_rows_n):
        for _ci in range(_c_cols):
            _bm_c.faces.new((_c_grid[_ri][_ci], _c_grid[_ri][_ci + 1], _c_grid[_ri + 1][_ci + 1], _c_grid[_ri + 1][_ci]))
    _c_mesh = bpy.data.meshes.new("QA_OuterCape")
    _bm_c.to_mesh(_c_mesh)
    _bm_c.free()
    _c_obj = bpy.data.objects.new("QA_OuterCape", _c_mesh)
    scene.collection.objects.link(_c_obj)
    bpy.context.view_layer.update()

    # Transfer body rig weights cleanly onto Dress & Cape so pinned bodice/collar follows NovaCap_Rig
    skinner._transfer_body_weights_kdtree(body_obj, _d_obj, arm_obj, clean_old=True, k_neighbors=4)
    skinner._transfer_body_weights_kdtree(body_obj, _c_obj, arm_obj, clean_old=True, k_neighbors=4)

    # Animate a dynamic leg kick on NovaCap_Rig (frames 1..14) so skirt collides with moving thigh!
    arm_obj.animation_data_clear()
    for _pb in arm_obj.pose.bones:
        _pb.location = (0, 0, 0)
        _pb.rotation_quaternion = (1, 0, 0, 0)
        _pb.rotation_euler = (0, 0, 0)
    _leg_pb = arm_obj.pose.bones.get("LeftUpLeg")
    if _leg_pb is not None:
        _leg_pb.rotation_mode = "XYZ"
        for _fr, _rx in ((1, -0.15), (7, -0.95), (14, 0.15)):
            _leg_pb.rotation_euler = (_rx, 0.0, 0.0)
            _leg_pb.keyframe_insert(data_path="rotation_euler", frame=_fr)

    try:
        props.cloth_meshes.clear()
        _det_cloth = cloth_sim.auto_detect_cloth_objects(bpy.context)
        _det_names = [o.name for o in _det_cloth]
        check("QA_GreenDress" in _det_names and "QA_OuterCape" in _det_names, f"Auto-detected both garments: {_det_names}")

        _it_d = next((i for i in props.cloth_meshes if i.obj == _d_obj), None)
        _it_c = next((i for i in props.cloth_meshes if i.obj == _c_obj), None)
        check(
            _it_d is not None and _it_d.garment_type == "DRESS" and _it_d.layer_order == 0
            and _it_c is not None and _it_c.garment_type == "CAPE" and _it_c.layer_order == 2,
            f"Auto-classified Dress(type={_it_d.garment_type if _it_d else None}, L={_it_d.layer_order if _it_d else -1}) & Cape(type={_it_c.garment_type if _it_c else None}, L={_it_c.layer_order if _it_c else -1})",
        )

        # Keep only our 2 QA garments enabled for fast deterministic bake
        for _it in props.cloth_meshes:
            _it.enabled = _it.obj in (_d_obj, _c_obj)

        # Step A: Auto-Paint Pin Mask on Dress & Cape
        _ok_pd, _msg_pd, _st_pd = cloth_sim.auto_paint_cloth_pin_mask(bpy.context, _it_d)
        _ok_pc, _msg_pc, _st_pc = cloth_sim.auto_paint_cloth_pin_mask(bpy.context, _it_c)
        check(
            _ok_pd and _st_pd.get("pinned", 0) > 20 and _st_pd.get("free", 0) > 80,
            f"Dress Auto-Pin Mask balanced bodice/skirt: {_msg_pd}",
        )
        check(
            _ok_pc and _st_pc.get("pinned", 0) >= 8 and _st_pc.get("free", 0) > 80,
            f"Cape Auto-Pin Mask anchored collar & freed drape: {_msg_pc}",
        )

        # Step B + C: Wind Breeze + Pre-Roll + Multi-Layer Bake + 0%-Clip Shield
        props.cloth_quality = "FAST"
        props.cloth_proxy_mode = "DIRECT"
        props.cloth_body_collision = True
        props.cloth_self_collision = True
        props.cloth_safety_shield = True
        props.cloth_shield_offset = 0.004
        props.cloth_smooth_iterations = 3
        props.cloth_preroll_frames = 6
        props.cloth_use_custom_range = True
        props.cloth_frame_start = 1
        props.cloth_frame_end = 14
        bpy.ops.novacap.cloth_set_wind_preset(preset="BREEZE")

        _ok_bk, _msg_bk = cloth_sim.bake_all_cloth_simulations(bpy.context, frame_start=1, frame_end=14)
        check(_ok_bk, f"Multi-layer Cloth Bake (Dress L0 -> Cape L2 + Pre-Roll + Wind): {_msg_bk}")

        _cm_d = _d_obj.modifiers.get(cloth_sim.CLOTH_MOD_NAME)
        _cm_c = _c_obj.modifiers.get(cloth_sim.CLOTH_MOD_NAME)
        check(
            _cm_d is not None and _cm_d.point_cache.is_baked and _cm_c is not None and _cm_c.point_cache.is_baked,
            "PointCache baked cleanly on both Dress (Layer 0) and Cape (Layer 2)",
        )
        # Verify Pre-Roll temporary negative keyframes were cleanly removed from NovaCap_Rig!
        _neg_keys = [
            kp.co.x for fc in bc_retarget._iter_action_fcurves(arm_obj.animation_data.action)
            for kp in fc.keyframe_points if kp.co.x < 0.5
        ]
        check(len(_neg_keys) == 0, f"Pre-Roll cleaned up all temporary negative keyframes (left={len(_neg_keys)})")

        # Verify real cloth motion & zero NaN & zero deep body clipping on peak kick frame 7!
        scene.frame_set(1)
        bpy.context.view_layer.update()
        _dp1 = bpy.context.evaluated_depsgraph_get()
        _ev_d1 = _d_obj.evaluated_get(_dp1)
        _hem1 = [_d_obj.matrix_world @ v.co for v in _ev_d1.data.vertices[:_d_segs]]

        scene.frame_set(7)
        bpy.context.view_layer.update()
        _dp7 = bpy.context.evaluated_depsgraph_get()
        _ev_d7 = _d_obj.evaluated_get(_dp7)
        _hem7 = [_d_obj.matrix_world @ v.co for v in _ev_d7.data.vertices[:_d_segs]]
        _nan_cloth = sum(1 for v in _ev_d7.data.vertices if not all(math.isfinite(c) for c in v.co))
        _hem_disp = max((a - b).length for a, b in zip(_hem1, _hem7))
        check(_nan_cloth == 0, f"Zero NaN/Inf vertices in baked cloth on peak frame 7")
        check(_hem_disp > 0.008, f"Skirt hem responds naturally to kick + gravity + wind (max disp={_hem_disp*100:.1f}cm)")

        # Check 0%-Clip Safety Shield against evaluated animated body mesh on peak kick frame 7!
        _ev_body7 = body_obj.evaluated_get(_dp7)
        _bm_b7 = _bm.new()
        _bm_b7.from_mesh(_ev_body7.to_mesh())
        from mathutils.bvhtree import BVHTree as _BVH
        _b7_tree = _BVH.FromBMesh(_bm_b7)
        _bm_b7.free()
        _ev_body7.to_mesh_clear()
        _bmwi7 = body_obj.matrix_world.inverted()
        _bnm7 = body_obj.matrix_world.to_3x3().inverted().transposed()
        _deep_cloth_clips = 0
        for _v in _ev_d7.data.vertices:
            _pw = _d_obj.matrix_world @ _v.co
            _loc, _no, _, _ = _b7_tree.find_nearest(_bmwi7 @ _pw)
            if _loc is not None and _no is not None:
                _sd = (_pw - (body_obj.matrix_world @ _loc)).dot((_bnm7 @ _no).normalized())
                if _sd < -0.005:
                    _deep_cloth_clips += 1
        check(_deep_cloth_clips == 0, f"Zero deep body/leg clip penetrations on peak kick frame 7 (clips={_deep_cloth_clips})")

        # Test Force Proxy Cage + Surface Deform binding + clean teardown!
        props.cloth_proxy_mode = "FORCE_PROXY"
        _ok_px, _msg_px, _cfg_px = cloth_sim.configure_cloth_setup(bpy.context, items=[_it_d])
        _px_obj = bpy.data.objects.get(f"{cloth_sim.CLOTH_PROXY_PREFIX}{_d_obj.name}")
        _sd_mod = _d_obj.modifiers.get(cloth_sim.CLOTH_DEFORM_MOD_NAME)
        check(
            _ok_px and _px_obj is not None and _sd_mod is not None and _sd_mod.is_bound,
            f"Auto-Proxy Cage built & Surface Deform bound cleanly ({_msg_px})",
        )
        # Verify garment's own Armature was muted to avoid double-transform & restored on cleanup!
        _arm_m_d = next((m for m in _d_obj.modifiers if m.type == "ARMATURE"), None)
        check(_arm_m_d is not None and not _arm_m_d.show_viewport, "Garment Armature muted while Proxy Cage active (0 double-transform)")

        cloth_sim.remove_all_cloth_setup(bpy.context)
        check(
            _arm_m_d is not None and _arm_m_d.show_viewport
            and bpy.data.objects.get(f"{cloth_sim.CLOTH_PROXY_PREFIX}{_d_obj.name}") is None
            and bpy.data.objects.get(cloth_sim.CLOTH_WIND_OBJ_NAME) is None,
            "remove_all_cloth_setup cleanly removed proxies, modifiers & wind and restored garment Armature",
        )
    finally:
        cloth_sim.remove_all_cloth_setup(bpy.context)
        props.cloth_meshes.clear()
        props.cloth_use_custom_range = False
        props.cloth_proxy_mode = "AUTO"
        arm_obj.animation_data_clear()
        bpy.data.objects.remove(_d_obj, do_unlink=True)
        bpy.data.meshes.remove(_d_mesh, do_unlink=True)
        bpy.data.objects.remove(_c_obj, do_unlink=True)
        bpy.data.meshes.remove(_c_mesh, do_unlink=True)

    # ── TEST 11: v3.15 Film-Grade Welded UV Hair Curtain + Cloth Sleeve/Subsurf/Token Guards ──
    print("\n=== [11] Film-Grade Welded Hair Curtain (Zero-Tear C1 Skinning) & Cloth Guards ===")
    from blendcap.autorig import hair_wizard as _hw11, hair_rig as _hr11, hair_physics as _hp11
    import numpy as _np11

    # 11A. Build a synthetic welded multi-card 360-deg hair curtain (16 UV-separated strips welded at top crown!)
    _hd_b = arm_obj.data.bones["Head"]
    _hc = arm_obj.matrix_world @ (0.5 * (_hd_b.head_local + _hd_b.tail_local))
    _hr = max(0.08, (arm_obj.matrix_world @ _hd_b.tail_local - arm_obj.matrix_world @ _hd_b.head_local).length * 0.55)
    _bm_wh = _bm.new()
    _uv_l = _bm_wh.loops.layers.uv.new("UVMap")
    _crown_v = _bm_wh.verts.new(_Vec((_hc.x, _hc.y, _hc.z + _hr * 1.05)))
    _n_strips = 16
    _n_rows = 8
    for _si in range(_n_strips):
        _ang = 2.0 * math.pi * _si / float(_n_strips)
        _nx, _ny = math.cos(_ang), math.sin(_ang)
        _tx, _ty = -_ny, _nx
        _strip_rows = []
        for _ri in range(_n_rows):
            _t = (_ri + 1) / float(_n_rows)
            _rad = _hr * (0.35 + 0.90 * min(1.0, _t * 1.6))
            _z = _hc.z + _hr * (1.02 - 2.6 * _t)
            _w_half = 0.014
            _vL = _bm_wh.verts.new(_Vec((_hc.x + _nx * _rad - _tx * _w_half, _hc.y + _ny * _rad - _ty * _w_half, _z)))
            _vR = _bm_wh.verts.new(_Vec((_hc.x + _nx * _rad + _tx * _w_half, _hc.y + _ny * _rad + _ty * _w_half, _z)))
            _strip_rows.append((_vL, _vR))
        # Weld every strip's top triangle to the shared crown vertex -> 1 giant welded component!
        _f0 = _bm_wh.faces.new((_crown_v, _strip_rows[0][0], _strip_rows[0][1]))
        _u_off = _si * 0.06
        for _lp, _uvc in zip(_f0.loops, ((_u_off + 0.02, 1.0), (_u_off, 0.9), (_u_off + 0.04, 0.9))):
            _lp[_uv_l].uv = _uvc
        for _ri in range(_n_rows - 1):
            _aL, _aR = _strip_rows[_ri]
            _bL, _bR = _strip_rows[_ri + 1]
            _fq = _bm_wh.faces.new((_aL, _bL, _bR, _aR))
            _v0 = 0.9 - 0.1 * _ri
            _v1 = 0.9 - 0.1 * (_ri + 1)
            for _lp, _uvc in zip(_fq.loops, ((_u_off, _v0), (_u_off, _v1), (_u_off + 0.04, _v1), (_u_off + 0.04, _v0))):
                _lp[_uv_l].uv = _uvc
    _wh_mesh = bpy.data.meshes.new("QA_WeldedHairCurtain")
    _bm_wh.to_mesh(_wh_mesh)
    _bm_wh.free()
    _wh_obj = bpy.data.objects.new("QA_WeldedHairCurtain", _wh_mesh)
    scene.collection.objects.link(_wh_obj)
    bpy.context.view_layer.update()

    # Animate lively head shake + tilt on frames 1..16
    arm_obj.animation_data_clear()
    for _pb in arm_obj.pose.bones:
        _pb.location = (0, 0, 0)
        _pb.rotation_quaternion = (1, 0, 0, 0)
        _pb.rotation_euler = (0, 0, 0)
    _hpb = arm_obj.pose.bones.get("Head")
    if _hpb is not None:
        _hpb.rotation_mode = "XYZ"
        for _fr, _eul in ((1, (0.0, 0.0, 0.0)), (6, (0.35, 0.45, 0.20)), (12, (-0.25, -0.45, -0.18)), (16, (0.10, 0.15, 0.0))):
            _hpb.rotation_euler = _eul
            _hpb.keyframe_insert("rotation_euler", frame=_fr)

    try:
        _isl11, _is_w11 = _hw11.find_hair_cards_smart(_wh_mesh)
        check(_is_w11 and len(_isl11) >= 12, f"find_hair_cards_smart decomposed welded UV curtain: welded={_is_w11}, cards={len(_isl11)}")

        props.hair_meshes.clear()
        props.hair_meshes.add().mesh = _wh_obj
        props.hair_target_chains = 12
        props.hair_chain_segments = 6
        props.hair_use_bbones = True
        props.hair_bbone_segments = 6
        props.hair_outside_surface_shield = True

        _ok_m11, _msg_m11, _ = _hw11.auto_paint_hair_mobility_mask(bpy.context, explicit_targets=[_wh_obj], enter_weight_paint=False)
        check(_ok_m11, f"Welded hair mobility mask painted cleanly: {_msg_m11}")

        _ok_d11, _msg_d11, _ch11, _nc11 = _hw11.detect_hair_cards_and_build_guide_curves(bpy.context, explicit_targets=[_wh_obj])
        _hcol11 = bpy.data.collections.get(_hw11.HAIR_CURVE_COLLECTION)
        _curves_hidden_render = bool(_hcol11 and _hcol11.hide_render and all(o.hide_render for o in _hcol11.objects))
        check(_ok_d11 and len(_ch11) >= 6 and _curves_hidden_render, f"Full-curtain guide curves built & hidden from render: chains={len(_ch11)}")

        _ok_g11, _msg_g11, _hb11 = _hr11.generate_hair_bones_on_armature(bpy.context, arm_obj)
        _skin11 = _hr11.skin_all_hair_objects(bpy.context, arm_obj)
        _arm_m11 = next((m for m in _wh_obj.modifiers if m.type == "ARMATURE"), None)
        _bb_ease_ok = all(abs(arm_obj.data.bones[bn].bbone_easein - 0.55) < 0.05 for bn in _hb11)
        check(
            _ok_g11 and len(_hb11) >= 18 and _arm_m11 is not None and _arm_m11.use_deform_preserve_volume and _bb_ease_ok,
            f"Hair rig C1-skinned with DQ preserve_volume & smooth B-Bone ease ({_skin11})",
        )

        _ok_p11, _msg_p11 = _hp11.simulate_and_bake_hair_physics(bpy.context, arm_obj, frame_start=1, frame_end=16)
        check(_ok_p11, f"Baked welded hair physics: {_msg_p11}")

        # Measure peak-frame edge stretch & max hair bone rotation (zero ribbon tearing & zero kinks!)
        arm_obj.data.pose_position = "REST"
        scene.frame_set(1)
        bpy.context.view_layer.update()
        _dp_r11 = bpy.context.evaluated_depsgraph_get()
        _ev_r11 = _wh_obj.evaluated_get(_dp_r11)
        _mr11 = _ev_r11.to_mesh()
        _mw11 = _wh_obj.matrix_world.copy()
        _vr11 = _np11.array([list(_mw11 @ v.co) for v in _mr11.vertices], dtype=_np11.float64)
        _ed11 = _np11.array([[e.vertices[0], e.vertices[1]] for e in _mr11.edges], dtype=_np11.int32)
        _lr11 = _np11.linalg.norm(_vr11[_ed11[:, 1]] - _vr11[_ed11[:, 0]], axis=1)
        _ev_r11.to_mesh_clear()

        arm_obj.data.pose_position = "POSE"
        scene.frame_set(10)
        bpy.context.view_layer.update()
        _dp_p11 = bpy.context.evaluated_depsgraph_get()
        _ev_p11 = _wh_obj.evaluated_get(_dp_p11)
        _mp11 = _ev_p11.to_mesh()
        _vp11 = _np11.array([list(_mw11 @ v.co) for v in _mp11.vertices], dtype=_np11.float64)
        _lp11 = _np11.linalg.norm(_vp11[_ed11[:, 1]] - _vp11[_ed11[:, 0]], axis=1)
        _ev_p11.to_mesh_clear()
        _rat11 = _lp11 / _np11.maximum(_lr11, 1e-6)
        _p99_11 = float(_np11.percentile(_rat11, 99))
        _over2_11 = int((_rat11 > 2.0).sum())
        _max_rot_11 = max(
            (math.degrees(arm_obj.pose.bones[bn].rotation_quaternion.angle) for bn in _hb11),
            default=0.0,
        )
        check(
            _p99_11 < 1.40 and _over2_11 == 0 and _max_rot_11 <= 42.0,
            f"Zero ribbon tearing & zero kinks on animated frame 10 (p99={_p99_11:.3f}x, >2x={_over2_11}, max_rot={_max_rot_11:.1f} deg)",
        )

        # 11B. Cloth Guards: token-safe classification ("Retopo" != "top"), undergarment exclusion & post-Subsurf shield!
        check(
            not cloth_sim._match_keywords("Retopo_tripo_node_529d7a05", ("top",)),
            "Token-safe cloth matching does not false-match 'top' inside 'Retopo_tripo_node'",
        )
        _bra_m = bpy.data.meshes.new("Bra_QA")
        _bra_m.from_pydata([(0, 0, 1.0), (0.1, 0, 1.0), (0, 0.1, 1.1)], [], [(0, 1, 2)])
        _bra_o = bpy.data.objects.new("Bra", _bra_m)
        scene.collection.objects.link(_bra_o)
        try:
            props.cloth_meshes.clear()
            _det_u = cloth_sim.auto_detect_cloth_objects(bpy.context)
            check(_bra_o not in _det_u, "Fitted undergarment 'Bra' excluded from cloth auto-detection")
        finally:
            bpy.data.objects.remove(_bra_o, do_unlink=True)
            bpy.data.meshes.remove(_bra_m, do_unlink=True)

        # Verify NovaCap_ClothShield is placed strictly AFTER Subsurf modifier!
        _ss_m = bpy.data.meshes.new("QA_SubsurfDress")
        _ss_m.from_pydata(
            [(0.1, 0, 0.6), (-0.1, 0, 0.6), (-0.1, 0, 1.2), (0.1, 0, 1.2)],
            [],
            [(0, 1, 2, 3)],
        )
        _ss_o = bpy.data.objects.new("QA_SubsurfDress", _ss_m)
        scene.collection.objects.link(_ss_o)
        try:
            _ss_o.modifiers.new(name="Subdivision", type="SUBSURF")
            props.cloth_meshes.clear()
            _it_ss = props.cloth_meshes.add()
            _it_ss.obj = _ss_o
            _it_ss.garment_type = "DRESS"
            props.cloth_proxy_mode = "DIRECT"
            props.cloth_safety_shield = True
            cloth_sim.configure_cloth_setup(bpy.context, items=[_it_ss], auto_paint_missing_pins=False)
            _m_names = [m.name for m in _ss_o.modifiers]
            _idx_sub = _m_names.index("Subdivision")
            _idx_sh = _m_names.index(cloth_sim.CLOTH_SHIELD_MOD_NAME)
            check(_idx_sh > _idx_sub, f"NovaCap_ClothShield placed AFTER Subdivision ({_m_names})")
            cloth_sim.remove_all_cloth_setup(bpy.context)
            props.cloth_meshes.clear()
        finally:
            bpy.data.objects.remove(_ss_o, do_unlink=True)
            bpy.data.meshes.remove(_ss_m, do_unlink=True)
    finally:
        _hw11.clear_hair_guide_curves()
        _hr11.clear_hair_bones_on_armature(bpy.context, arm_obj)
        props.hair_meshes.clear()
        arm_obj.animation_data_clear()
        bpy.data.objects.remove(_wh_obj, do_unlink=True)
        bpy.data.meshes.remove(_wh_mesh, do_unlink=True)

    # ── TEST 12: Standalone Studio Body Self-Collision Cleaner (Hand-in-Head, Chest, Legs, Preview & Backup Restore) ──
    print("\n=== [12] Studio Body Self-Collision Cleaner (Head/Torso/Legs + Preview + Backup Restore) ===")
    from blendcap.autorig import body_collision as _bc12
    from mathutils import Matrix as _Mat12

    arm_obj.animation_data_clear()
    if _bc12.BACKUP_ACTION_PROP in arm_obj:
        del arm_obj[_bc12.BACKUP_ACTION_PROP]
    for _pb in arm_obj.pose.bones:
        _pb.location = (0, 0, 0)
        _pb.rotation_quaternion = (1, 0, 0, 0)
        _pb.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()

    try:
        props.bodycol_rig = None
        props.bodycol_body_mesh = None
        props.bodycol_head = True
        props.bodycol_torso = True
        props.bodycol_arms = True
        props.bodycol_legs = True
        props.bodycol_include_hair = False
        props.bodycol_margin = 0.015
        props.bodycol_head_pad = 0.020
        props.bodycol_smooth_frames = 4

        _cols12 = _bc12.build_body_colliders(bpy.context, arm_obj, body_obj, props=props)
        check(
            "Head" in _cols12 and "Spine2" in _cols12 and "RightHand" in _cols12 and "LeftUpLeg" in _cols12,
            f"Auto-measured body colliders on {arm_obj.name} ({len(_cols12) - 1} colliders, H={_cols12['_meta']['H']:.2f}m)",
        )

        # Verify wireframe collider preview spawn & cleanup (and hide_render=True)
        _np12 = _bc12.build_collider_preview(bpy.context, arm_obj, _cols12)
        _pcol12 = bpy.data.collections.get(_bc12.COL_PREVIEW_COLLECTION)
        check(
            _np12 >= 10 and _bc12.has_collider_preview(scene) and _pcol12 is not None and _pcol12.hide_render,
            f"Collider preview spawned {_np12} render-hidden wireframe bubbles",
        )
        _bc12.clear_collider_preview()
        check(not _bc12.has_collider_preview(scene), "Collider preview cleared cleanly")

        # Synthesize 30-frame animation driving RightHand deep INSIDE Head + Legs crossing at f=12 (plus outer keys at f=28!)
        _amw12 = arm_obj.matrix_world.copy()
        _hc12 = _amw12 @ (arm_obj.pose.bones["Head"].matrix @ _cols12["Head"]["center_l"])
        _rsh = _amw12 @ arm_obj.pose.bones["RightArm"].head
        _rel = _amw12 @ arm_obj.pose.bones["RightForeArm"].head
        _rwr = _amw12 @ arm_obj.pose.bones["RightHand"].head
        _ru0 = (_amw12 @ arm_obj.pose.bones["RightArm"].matrix).to_3x3().normalized()
        _rl0 = (_amw12 @ arm_obj.pose.bones["RightForeArm"].matrix).to_3x3().normalized()
        _rp0 = (_amw12 @ arm_obj.pose.bones["RightArm"].parent.matrix).copy()

        for _f in range(1, 31):
            _t = math.sin(math.pi * max(0.0, min(1.0, (_f - 1) / 22.0))) ** 1.4 if _f <= 23 else 0.0
            _rtgt = _rwr.lerp(_hc12 + _Vec((-0.02, -0.01, 0.0)), _t)
            _el_n, _wr_n = _bc12._solve_two_bone_ik_world(_rsh, _rel, _rwr, _rtgt, _Vec((-0.05, -0.10, -0.05)), _Vec((-0.5, -0.8, 0.0)))
            _qu = (_rel - _rsh).normalized().rotation_difference((_el_n - _rsh).normalized())
            _un = _qu.to_matrix() @ _ru0
            _ql = (_qu @ (_rwr - _rel).normalized()).rotation_difference((_wr_n - _el_n).normalized())
            _ln = _ql.to_matrix() @ (_qu.to_matrix() @ _rl0)
            arm_obj.pose.bones["RightArm"].rotation_mode = "QUATERNION"
            arm_obj.pose.bones["RightForeArm"].rotation_mode = "QUATERNION"
            arm_obj.pose.bones["RightArm"].rotation_quaternion = _bc12._world_rot_to_basis_quat(arm_obj.data.bones["RightArm"], _rp0, _amw12, _un)
            arm_obj.pose.bones["RightForeArm"].rotation_quaternion = _bc12._world_rot_to_basis_quat(arm_obj.data.bones["RightForeArm"], _Mat12.Translation(_rsh) @ _un.to_4x4(), _amw12, _ln)
            arm_obj.pose.bones["RightArm"].keyframe_insert("rotation_quaternion", frame=_f)
            arm_obj.pose.bones["RightForeArm"].keyframe_insert("rotation_quaternion", frame=_f)
            _lu = arm_obj.pose.bones["LeftUpLeg"]
            _ru = arm_obj.pose.bones["RightUpLeg"]
            _lu.rotation_mode = "XYZ"; _ru.rotation_mode = "XYZ"
            _lu.rotation_euler = (-0.20 * _t, 0.0, -0.22 * _t)
            _ru.rotation_euler = (-0.20 * _t, 0.0, 0.22 * _t)
            _lu.keyframe_insert("rotation_euler", frame=_f)
            _ru.keyframe_insert("rotation_euler", frame=_f)

        # Record outer keyframe at f=28 to verify custom sub-range [1..24] preserves keys outside range!
        scene.frame_set(28)
        bpy.context.view_layer.update()
        _outer_q_before = arm_obj.pose.bones["RightArm"].matrix_basis.to_quaternion().copy()

        _ok_sc12, _msg_sc12, _st_sc12 = _bc12.scan_self_collisions(bpy.context, arm_obj, body_obj, 1, 24)
        check(
            _ok_sc12 and _st_sc12.get("clip_frames", 0) >= 8 and _st_sc12.get("worst_pen_cm", 0.0) > 4.0,
            f"Scanner detected deep head + leg collisions: {_msg_sc12}",
        )

        props.bodycol_use_custom_range = True
        props.bodycol_frame_start = 1
        props.bodycol_frame_end = 24
        _ok_fx12, _msg_fx12, _st_fx12 = _bc12.solve_and_bake_self_collisions(bpy.context, arm_obj, body_obj, 1, 24)
        check(
            _ok_fx12 and _st_fx12.get("post_worst_pen_cm", 99.0) < 0.8,
            f"Self-Collision solver resolved deep penetrations smoothly: {_msg_fx12}",
        )

        # Verify keys outside custom sub-range (f=28) were preserved untouched!
        scene.frame_set(28)
        bpy.context.view_layer.update()
        _outer_q_after = arm_obj.pose.bones["RightArm"].matrix_basis.to_quaternion().copy()
        check(
            abs(_outer_q_before.dot(_outer_q_after)) > 0.999,
            "Custom frame range [1..24] preserved outer keyframes at f=28 untouched",
        )

        # Verify 1-click Restore Original brings back the exact pre-fix clip count!
        _ok_rs12, _msg_rs12 = _bc12.restore_backup_action(bpy.context, arm_obj)
        _ok_sc_after, _, _st_sc_after = _bc12.scan_self_collisions(bpy.context, arm_obj, body_obj, 1, 24)
        check(
            _ok_rs12 and _ok_sc_after and _st_sc_after.get("clip_frames") == _st_sc12.get("clip_frames"),
            f"1-Click Restore Original recovered exact pre-fix animation ({_msg_rs12})",
        )
    finally:
        _bc12.clear_collider_preview()
        props.bodycol_use_custom_range = False
        if _bc12.BACKUP_ACTION_PROP in arm_obj:
            _bk_n12 = str(arm_obj.get(_bc12.BACKUP_ACTION_PROP) or "")
            if _bk_n12 and _bk_n12 in bpy.data.actions:
                bpy.data.actions.remove(bpy.data.actions[_bk_n12])
            del arm_obj[_bc12.BACKUP_ACTION_PROP]
        arm_obj.animation_data_clear()

    # ── TEST 13: Hair Groom Studio (Presets, Cards->Curves, Dual Shader & 5.2 XPBD Dynamics) ──
    print("\n=== [13] Hair Groom Studio (Native Hair Curves + Presets + Cards->Curves + 5.2 XPBD) ===")
    from blendcap.autorig import hair_groom as _hg13
    import numpy as _np13
    from mathutils.bvhtree import BVHTree as _BVH13

    _hg_ops = (
        "hairgroom_generate_preset",
        "hairgroom_convert_cards",
        "hairgroom_add_empty",
        "hairgroom_toggle_sculpt",
        "hairgroom_apply_shader",
        "hairgroom_setup_dynamics",
        "hairgroom_bake_dynamics",
        "hairgroom_clear_bake",
        "hairgroom_paint_scalp",
        "hairgroom_toggle_source",
        "hairgroom_remove",
    )
    for _opn in _hg_ops:
        check(hasattr(bpy.ops.novacap, _opn), f"Operator novacap.{_opn} registered")
    check(hasattr(bpy.types, "VIEW3D_PT_novacap_hair_groom"), "Panel VIEW3D_PT_novacap_hair_groom registered")

    _prev_hg_body = props.hairgroom_body_mesh
    _prev_hg_src = props.hairgroom_source_card
    _prev_hg_vp = props.hairgroom_viewport_ratio
    _prev_hg_gc = props.hairgroom_guide_count
    _created_hg = None
    try:
        props.hairgroom_body_mesh = body_obj
        props.hairgroom_viewport_ratio = 0.25
        props.hairgroom_guide_count = 180
        props.hairgroom_shader = "GOLDEN_BLONDE"
        props.hairgroom_hide_original = True

        # 13a. Generate LONG_WAVY preset with Curtain Bangs & verify scalp mask, curves, shader, zero NaNs/warnings
        _c_wavy, _msg_w = _hg13.generate_hair_preset(
            bpy.context, preset_key="LONG_WAVY", part_style="CENTER", bangs_style="CURTAIN", props=props
        )
        _created_hg = _c_wavy
        check(
            _c_wavy is not None and _c_wavy.type == "CURVES" and len(_c_wavy.data.curves) >= 150,
            f"LONG_WAVY preset created valid Curves object: {_msg_w}",
        )
        _vg_sc = body_obj.vertex_groups.get(_hg13.HAIRGROOM_SCALP_VG)
        _sc_pos = 0
        _sc_leg_hit = 0
        if _vg_sc is not None:
            _bmw = body_obj.matrix_world
            _zs_all = [(_bmw @ v.co).z for v in body_obj.data.vertices]
            _z_mid = 0.5 * (min(_zs_all) + max(_zs_all))
            for _v in body_obj.data.vertices:
                try:
                    _wt = _vg_sc.weight(_v.index)
                except RuntimeError:
                    _wt = 0.0
                if _wt > 0.01:
                    _sc_pos += 1
                    if (_bmw @ _v.co).z < _z_mid:
                        _sc_leg_hit += 1
        check(_sc_pos >= 20 and _sc_leg_hit == 0, f"NC_Hair_Scalp mask covers {_sc_pos} head verts, {_sc_leg_hit} lower-body leaks")

        # Verify evaluated child strands > 2,000, zero NaNs, zero modifier node_warnings
        _dg13 = bpy.context.evaluated_depsgraph_get()
        _ev_w = _c_wavy.evaluated_get(_dg13)
        _n_ev_c = len(_ev_w.data.curves)
        _pos_w = _np13.empty(len(_ev_w.data.points) * 3, dtype=_np13.float32)
        _ev_w.data.attributes["position"].data.foreach_get("vector", _pos_w)
        _n_nan_w = int(_np13.count_nonzero(~_np13.isfinite(_pos_w)))
        _warns_w = [
            f"{m.name}:{w.message}"
            for m in _c_wavy.modifiers
            if m.type == "NODES" and m.show_viewport
            for w in m.node_warnings
        ]
        check(
            _n_ev_c >= 2000 and _n_nan_w == 0 and len(_warns_w) == 0,
            f"LONG_WAVY evaluated {_n_ev_c} curves, nan={_n_nan_w}, warnings={len(_warns_w)}",
        )

        # Verify dual-output film shader (Cycles Principled Hair BSDF + EEVEE Principled BSDF)
        _mat13 = _c_wavy.data.materials[0] if len(_c_wavy.data.materials) else None
        _nt13 = _mat13.node_tree if _mat13 else None
        _outs13 = {n.target for n in _nt13.nodes if n.bl_idname == "ShaderNodeOutputMaterial"} if _nt13 else set()
        _has_ph = any(n.bl_idname == "ShaderNodeBsdfHairPrincipled" for n in _nt13.nodes) if _nt13 else False
        check(
            _has_ph and "CYCLES" in _outs13 and "EEVEE" in _outs13,
            f"Dual-output film hair material valid (PrincipledHair={_has_ph}, targets={sorted(_outs13)})",
        )

        # Verify COLOR-parametrized shader preset works without KeyError ("Random Color")
        props.hairgroom_shader = "COPPER_RED"
        _hg13.apply_shader_to_groom(bpy.context, _c_wavy, props=props)
        check(True, "COLOR-parametrized shader preset (COPPER_RED) applied cleanly")

        # 13b. Verify gathered presets (HIGH_PONYTAIL + LONG_BRAID) create Hair Tie accessories cleanly
        for _gpk in ("HIGH_PONYTAIL", "LONG_BRAID"):
            _cg, _msgg = _hg13.generate_hair_preset(
                bpy.context, preset_key=_gpk, part_style="CENTER", bangs_style="CURTAIN", props=props
            )
            _created_hg = _cg
            _ties_n = sum(1 for o in bpy.data.objects if o.get(_hg13.HAIRGROOM_TIES_TAG) and o.get("nc_tie_owner") == _cg.name)
            check(_cg is not None and len(_cg.data.curves) >= 120 and _ties_n >= 1, f"{_gpk} built cleanly with {_ties_n} hair tie(s)")

        # 13c. Verify Deform Curves on Surface tracks animated Head bone (< 3 mm root error!)
        arm_obj.animation_data_clear()
        arm_obj.data.pose_position = "POSE"
        _pb_h13 = arm_obj.pose.bones["Head"]
        _pb_h13.rotation_mode = "XYZ"
        for _fr, _ang in ((1, 0.0), (6, 0.55), (12, -0.45)):
            _pb_h13.rotation_euler = (0.12 * _ang, 0.0, _ang)
            _pb_h13.keyframe_insert("rotation_euler", frame=_fr)
        scene.frame_set(6)
        _dg13 = bpy.context.evaluated_depsgraph_get()
        _ev_b6 = body_obj.evaluated_get(_dg13)
        _bm6 = _bm.new(); _bm6.from_mesh(_ev_b6.data); _bm6.transform(body_obj.matrix_world)
        _bm.ops.triangulate(_bm6, faces=_bm6.faces)
        _bvh6 = _BVH13.FromBMesh(_bm6); _bm6.free()
        _ev_c6 = _created_hg.evaluated_get(_dg13)
        _p6 = _np13.empty(len(_ev_c6.data.points) * 3, dtype=_np13.float32)
        _ev_c6.data.attributes["position"].data.foreach_get("vector", _p6)
        _p6 = _p6.reshape(-1, 3)
        _r_errs13 = []
        for _ci in range(0, len(_ev_c6.data.curves), max(1, len(_ev_c6.data.curves) // 25)):
            _rw6 = _created_hg.matrix_world @ _Vec(_p6[_ev_c6.data.curves[_ci].first_point_index])
            _, _, _, _d6 = _bvh6.find_nearest(_rw6)
            _r_errs13.append(_d6)
        check(max(_r_errs13) < 0.003, f"Deform-on-Surface animated root error max={max(_r_errs13)*1000:.2f}mm (<3mm)")

        # 13d. Verify Native Blender 5.2 XPBD Hair Dynamics attaches, bakes 1..10 cleanly, 0 NaN, < 3mm root error
        if _hg13.supports_native_hair_dynamics():
            props.hairgroom_dyn_substeps = 4
            props.hairgroom_dyn_constraint_steps = 8
            props.hairgroom_dyn_wind = 2.0
            _msg_d13 = _hg13.setup_hair_dynamics(bpy.context, _created_hg, enable=True, props=props)
            check(
                _hg13.is_dynamics_enabled(_created_hg) and not _created_hg.modifiers[_hg13.MOD_DEFORM_SURF].show_viewport,
                f"XPBD Dynamics enabled & DeformSurface auto-disabled (no double-deform): {_msg_d13}",
            )
            _msg_bk13 = _hg13.bake_hair_dynamics_cache(bpy.context, _created_hg, frame_start=1, frame_end=10, props=props)
            scene.frame_set(10)
            _ev_cd = _created_hg.evaluated_get(bpy.context.evaluated_depsgraph_get())
            _pd = _np13.empty(len(_ev_cd.data.points) * 3, dtype=_np13.float32)
            _ev_cd.data.attributes["position"].data.foreach_get("vector", _pd)
            _nan_d = int(_np13.count_nonzero(~_np13.isfinite(_pd)))
            _max_ext_d = float(_np13.max(_np13.linalg.norm(_pd.reshape(-1, 3), axis=1)))
            check(
                _nan_d == 0 and _max_ext_d < 3.0,
                f"XPBD 10f bake stable (nan={_nan_d}, max_r={_max_ext_d:.2f}m): {_msg_bk13}",
            )
            _hg13.clear_hair_dynamics_cache(bpy.context, _created_hg)

        # 13e. Verify Hair Cards -> Real Hair Curves converter on disconnected card mesh (Air_bangs.006 if present)
        _src_bang = bpy.data.objects.get("Air_bangs.006")
        if _src_bang is not None and _src_bang.type == "MESH":
            _src_was_hidden = bool(_src_bang.hide_viewport)
            _src_bang.hide_viewport = False
            _src_bang.hide_render = False
            _c_cv13, _msg_cv13 = _hg13.convert_hair_cards_to_curves(
                bpy.context, source_mesh=_src_bang, max_guides=120, props=props
            )
            _created_hg = _c_cv13
            check(
                _c_cv13 is not None and len(_c_cv13.data.curves) >= 30 and _src_bang.hide_viewport,
                f"Cards->Curves converted Air_bangs.006 non-destructively: {_msg_cv13}",
            )
            # Verify Remove Groom cleanly deletes curves & restores original Air_bangs.006 visibility!
            _msg_rm13 = _hg13.remove_hair_groom(bpy.context, _c_cv13, restore_source=True, props=props)
            _created_hg = None
            check(
                not _src_bang.hide_viewport and _src_bang.name in bpy.data.objects,
                f"Remove Groom cleaned up & restored source card visibility: {_msg_rm13}",
            )
            _src_bang.hide_viewport = _src_was_hidden
            _src_bang.hide_render = _src_was_hidden
        else:
            _hg13.remove_hair_groom(bpy.context, _created_hg, restore_source=True, props=props)
            _created_hg = None

        # 13f. Verify Blank Scalp Groom starter
        _c_emp, _ = _hg13.add_empty_hair_groom(bpy.context, props=props)
        check(_c_emp is not None and _c_emp.type == "CURVES" and _c_emp.data.surface == body_obj, "Blank scalp groom attached to body")
        _hg13.remove_hair_groom(bpy.context, _c_emp, restore_source=False, props=props)
    finally:
        if _created_hg is not None and _created_hg.name in bpy.data.objects:
            _hg13.remove_hair_groom(bpy.context, _created_hg, restore_source=True, props=props)
        props.hairgroom_body_mesh = _prev_hg_body
        props.hairgroom_source_card = _prev_hg_src
        props.hairgroom_viewport_ratio = _prev_hg_vp
        props.hairgroom_guide_count = _prev_hg_gc
        arm_obj.animation_data_clear()

    # Summary
    print("\n==========================================")
    if FAILURES:
        print(f"BLENDER INTEGRATION FAILED: {len(FAILURES)} failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("ALL BLENDER 5.2 INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    try:
        run_all()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
