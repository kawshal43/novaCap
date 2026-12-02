"""Built-in Zero-Dependency Hair Physics Engine & Keyframe Baker for Nova Cap Auto-Rig.

Provides two native Blender 4.2+ / 5.2 hair animation solvers:
  1. Spring-Verlet Bone Chain Physics (Default — fast, real-time, game/export ready):
     Simulates head inertia, whip, gravity, rest-pose spring stiffness, air damping,
     organic wind gusts, and automatic Head / Neck / Chest / Shoulder capsule collision,
     baking smooth quaternion F-Curves directly onto `Hair_*` pose bones.
  2. Native Cloth-Proxy Guide Strips (Optional Advanced Mode):
     Generates hidden pinned Cloth ribbon guides + Body Collision, drives `Hair_*` chains
     via `DAMPED_TRACK`, bakes visual keyframes, and cleans up proxy clutter.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Quaternion, Vector

from .hair_rig import HAIR_BONE_PREFIX
from .markers import ensure_object_in_view_layer, safe_object_mode


# ---------------------------------------------------------------------------
# Hair Chain Discovery & Collision Capsules
# ---------------------------------------------------------------------------
def discover_hair_chains(arm_obj: bpy.types.Object) -> Dict[str, List[str]]:
    """Return {chain_name: [bone_01, bone_02, ...]} ordered root-to-tip for all Hair_* chains."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return {}
    bones = arm_obj.data.bones
    roots = [
        b for b in bones
        if b.name.startswith(HAIR_BONE_PREFIX)
        and (b.parent is None or not b.parent.name.startswith(HAIR_BONE_PREFIX))
    ]
    chains: Dict[str, List[str]] = {}
    for rb in sorted(roots, key=lambda x: x.name):
        chain: List[str] = [rb.name]
        cur = rb
        while True:
            kids = [c for c in cur.children if c.name.startswith(HAIR_BONE_PREFIX)]
            if not kids:
                break
            cur = kids[0]
            chain.append(cur.name)
        parts = rb.name[len(HAIR_BONE_PREFIX):].rsplit("_", 1)
        cname = parts[0] if len(parts) == 2 else rb.name
        chains[cname] = chain
    return chains


def _extract_body_capsules(
    arm_obj: bpy.types.Object,
    margin: float,
    use_rest: bool = False,
) -> List[Tuple[str, Vector, Vector, float]]:
    """Extract world-space body collision capsules (name, pA, pB, radius) from REST or animated POSE bones."""
    amw = arm_obj.matrix_world
    src = arm_obj.data.bones if use_rest else arm_obj.pose.bones

    def _head(bn: str) -> Vector:
        b = src[bn]
        return amw @ (b.head_local if use_rest else b.head)

    def _tail(bn: str) -> Vector:
        b = src[bn]
        return amw @ (b.tail_local if use_rest else b.tail)

    head_len = 0.21
    if "Head" in src:
        head_len = max(0.12, (_tail("Head") - _head("Head")).length)

    sh_half_w = 0.14
    if "LeftArm" in src and "RightArm" in src:
        sh_half_w = max(0.08, 0.5 * (_head("LeftArm") - _head("RightArm")).length)

    capsules: List[Tuple[str, Vector, Vector, float]] = []

    def _add_cap(tag: str, b_start: str, b_end: Optional[str], rad: float, use_tail: bool = True):
        if b_start not in src:
            return
        pa = _head(b_start)
        if b_end and b_end in src:
            pb = _tail(b_end) if use_tail else _head(b_end)
        else:
            pb = _tail(b_start)
        capsules.append((tag, pa, pb, max(0.015, rad + margin)))

    # Skull ellipsoid approximated by 2-point head capsule
    if "Head" in src:
        hh = _head("Head")
        ht = _tail("Head")
        capsules.append(("Skull", hh.lerp(ht, 0.34), hh.lerp(ht, 0.72), max(0.05, 0.40 * head_len + margin)))

    # Neck, Chest/Upper Back, and Shoulders/Upper Arms
    _add_cap("Neck", "Neck", None, 0.24 * head_len)
    if "Spine2" in src and "Spine3" in src:
        _add_cap("Chest", "Spine2", "Spine3", 0.62 * sh_half_w, use_tail=True)
    elif "Spine3" in src:
        _add_cap("Chest", "Spine3", None, 0.62 * sh_half_w)

    for side in ("Left", "Right"):
        if f"{side}Shoulder" in src and f"{side}Arm" in src:
            capsules.append((f"{side}Shoulder", _head(f"{side}Shoulder"), _head(f"{side}Arm"), 0.27 * head_len + margin))
        if f"{side}Arm" in src:
            capsules.append((f"{side}UpperArm", _head(f"{side}Arm"), _tail(f"{side}Arm"), 0.22 * head_len + margin))

    return capsules


def _point_to_capsule_dist(p: Vector, a: Vector, b: Vector) -> Tuple[float, Vector]:
    """Return (distance, unit_push_normal) from point p to segment a->b."""
    ab = b - a
    len2 = ab.length_squared
    if len2 < 1e-10:
        diff = p - a
    else:
        t = max(0.0, min(1.0, (p - a).dot(ab) / len2))
        diff = p - (a + ab * t)
    d = diff.length
    if d < 1e-7:
        return 0.0, Vector((0.0, 1.0, 0.0))
    return d, diff / d


def _clear_hair_fcurves(arm_obj: bpy.types.Object, bone_names: Sequence[str]):
    """Remove existing rotation/location F-Curves on hair bones (supports Blender 4.x & 5.x slotted actions!)."""
    ad = arm_obj.animation_data
    if ad is None or ad.action is None:
        return
    act = ad.action
    prefixes = tuple(f'pose.bones["{bn}"].' for bn in bone_names)

    def _purge_collection(fcurves):
        for fc in list(fcurves):
            if fc.data_path.startswith(prefixes):
                fcurves.remove(fc)

    if hasattr(act, "fcurves") and not hasattr(act, "layers"):
        _purge_collection(act.fcurves)
    elif hasattr(act, "layers"):
        for layer in act.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags"):
                    for bag in strip.channelbags:
                        _purge_collection(bag.fcurves)


# ---------------------------------------------------------------------------
# Primary Engine: Spring-Verlet Hair Physics Simulator + Keyframe Baker
# ---------------------------------------------------------------------------
def simulate_and_bake_hair_physics(
    context,
    arm_obj: bpy.types.Object,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[bool, str]:
    """Simulate realistic Spring-Verlet hair dynamics across timeline & bake keyframes onto Hair_* bones."""
    scene = context.scene
    props = scene.novacap_autorig
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.name not in scene.objects:
        return False, "Assign or generate a Nova Cap Rig in this scene first."
    if "Head" not in arm_obj.pose.bones:
        return False, "Rig is missing 'Head' bone."
    safe_object_mode(context)
    ensure_object_in_view_layer(context, arm_obj)

    chains = discover_hair_chains(arm_obj)
    if not chains:
        return False, "No Hair_* bone chains found on rig. Click 'Generate & Skin Hair Chains' first."

    f0 = int(scene.frame_start if frame_start is None else frame_start)
    f1 = int(scene.frame_end if frame_end is None else frame_end)
    if f1 < f0:
        f0, f1 = f1, f0
    n_frames = f1 - f0 + 1
    fps = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
    dt_frame = 1.0 / max(1.0, fps)
    substeps = max(1, min(10, int(props.hair_substeps)))
    dt_sub = dt_frame / substeps

    gravity_scale = float(props.hair_gravity)
    stiffness = float(props.hair_stiffness)
    damping = float(props.hair_damping)
    wind_strength = float(props.hair_wind_strength)
    wind_dir = Vector(props.hair_wind_dir)
    if wind_dir.length > 1e-4:
        wind_dir.normalize()
    else:
        wind_dir = Vector((1.0, 0.0, 0.0))
    use_coll = bool(props.hair_body_collision)
    coll_margin = float(props.hair_collision_margin)

    all_hair_bones = [bn for blist in chains.values() for bn in blist]
    _clear_hair_fcurves(arm_obj, all_hair_bones)

    # Reset Hair_* pose bones to identity rest before sampling rest geometry & animated Head trajectory
    for bn in all_hair_bones:
        pb = arm_obj.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))

    # Capture rest-pose head-local geometry for every chain + per-node rest clearance to body capsules!
    head_rest_m = arm_obj.data.bones["Head"].matrix_local.copy()
    head_rest_inv = head_rest_m.inverted()
    amw = arm_obj.matrix_world

    # Evaluate body capsules strictly in pure REST pose (immune to active mocap pose on current frame!)
    rest_caps = _extract_body_capsules(arm_obj, coll_margin, use_rest=True) if use_coll else []

    chain_data: Dict[str, dict] = {}
    for c_idx, (cname, blist) in enumerate(chains.items()):
        is_bang = "bang" in cname.lower() or "fringe" in cname.lower()
        rest_nodes_h: List[Vector] = []
        seg_lens: List[float] = []
        rest_rel_mats: List[Matrix] = []
        rest_dirs_local: List[Vector] = []
        node_cap_clearances: List[Dict[str, float]] = []

        for bi, bn in enumerate(blist):
            b = arm_obj.data.bones[bn]
            if bi == 0:
                rest_nodes_h.append(head_rest_inv @ b.head_local)
            rest_nodes_h.append(head_rest_inv @ b.tail_local)
            seg_lens.append(max(0.005, (b.tail_local - b.head_local).length))
            p_mat = b.parent.matrix_local if b.parent else Matrix.Identity(4)
            rest_rel_mats.append(p_mat.inverted() @ b.matrix_local)
            # In Blender edit bone space, bone always points along local +Y!
            rest_dirs_local.append(Vector((0.0, 1.0, 0.0)))

        # Compute each node's natural rest clearance to every capsule so rest pose never pops outward!
        for ni in range(len(rest_nodes_h)):
            rest_w = amw @ (head_rest_m @ rest_nodes_h[ni])
            clr: Dict[str, float] = {}
            for tag, ca, cb, crad in rest_caps:
                d_rest, _ = _point_to_capsule_dist(rest_w, ca, cb)
                # Effective capsule radius for this node cannot exceed its natural rest clearance
                clr[tag] = min(crad, max(0.0, d_rest - 0.003))
            node_cap_clearances.append(clr)

        chain_data[cname] = {
            "bones": blist,
            "is_bang": is_bang,
            "phase": c_idx * 1.37,
            "rest_h": rest_nodes_h,
            "seg_lens": seg_lens,
            "rest_rel": rest_rel_mats,
            "cap_clr": node_cap_clearances,
            "sim_pos": [],  # Filled per frame: list of [Vector, ...]
        }

    # --- Pass 1: Sample animated Head world matrix & body collision capsules across f0..f1 ---
    orig_frame = scene.frame_current
    head_mws: List[Matrix] = []
    frame_caps: List[List[Tuple[str, Vector, Vector, float]]] = []
    arm_mws: List[Matrix] = []

    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        context.view_layer.update()
        cur_amw = arm_obj.matrix_world.copy()
        arm_mws.append(cur_amw)
        head_mws.append(cur_amw @ arm_obj.pose.bones["Head"].matrix.copy())
        if use_coll:
            frame_caps.append(_extract_body_capsules(arm_obj, coll_margin))
        else:
            frame_caps.append([])

    # --- Pass 2: Substepped Verlet Spring Physics + Capsule Collision ---
    # Air drag calibrated per substep (frame-rate independent!)
    drag_per_sub = 1.0 - math.exp(-damping * 14.0 * dt_sub)
    drag_per_sub = max(0.005, min(0.55, drag_per_sub))

    for cname, cd in chain_data.items():
        rest_h = cd["rest_h"]
        seg_lens = cd["seg_lens"]
        cap_clr = cd["cap_clr"]
        is_bang = cd["is_bang"]
        phase = cd["phase"]
        n_nodes = len(rest_h)

        # Initialize Verlet nodes at exact Frame 0 rest pose (zero velocity)
        p_cur = [head_mws[0] @ rh for rh in rest_h]
        p_prev = [p.copy() for p in p_cur]
        sim_frames: List[List[Vector]] = []

        # Allow 6 warm-up settle substeps at Frame 0 so gravity drapes naturally from frame 1!
        grav_vec = Vector((0.0, 0.0, -9.81 * gravity_scale * (0.35 if is_bang else 1.0)))
        max_bend_rad = math.radians(40.0 if is_bang else 74.0)
        cos_max_bend = math.cos(max_bend_rad)

        for fi in range(n_frames):
            h_prev = head_mws[max(0, fi - 1)]
            h_curr = head_mws[fi]
            caps = frame_caps[fi]
            t_sec = fi * dt_frame

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                # Interpolate head transform cleanly across substep
                loc_h = h_prev.translation.lerp(h_curr.translation, alpha)
                quat_h = h_prev.to_quaternion().slerp(h_curr.to_quaternion(), alpha)
                h_sub = Matrix.Translation(loc_h) @ quat_h.to_matrix().to_4x4()

                # Target sculpted positions in current Head space
                targets = [h_sub @ rh for rh in rest_h]

                # Pin root node 0 strictly to Head
                p_cur[0] = targets[0].copy()
                p_prev[0] = targets[0].copy()

                # Integrate dynamic nodes 1..K
                for ni in range(1, n_nodes):
                    vel = (p_cur[ni] - p_prev[ni]) * (1.0 - drag_per_sub)
                    # Cap runaway velocity if animation has a teleport/cut between frames
                    if vel.length > 0.25:
                        vel = vel.normalized() * 0.25
                    p_prev[ni] = p_cur[ni].copy()

                    acc = grav_vec.copy()
                    if wind_strength > 1e-4:
                        gust = 0.60 + 0.40 * math.sin((t_sec + sub * dt_sub) * 2.9 + ni * 0.55 + phase) * math.cos(
                            (t_sec + sub * dt_sub) * 1.4 + phase * 0.7
                        )
                        acc += wind_dir * (wind_strength * 4.5 * gust * (0.45 if is_bang else 1.0))

                    p_cur[ni] = p_cur[ni] + vel + acc * (dt_sub * dt_sub)

                    # Restoring spring pull toward sculpted rest shape (stronger near root, looser at tips!)
                    tip_frac = ni / max(1, n_nodes - 1)
                    k_base = stiffness * (0.34 if is_bang else 0.19) * (1.25 - 0.55 * tip_frac)
                    k_sub = 1.0 - math.pow(max(0.01, 1.0 - min(0.92, k_base)), 1.0 / max(1.0, substeps * 0.5))
                    p_cur[ni] = p_cur[ni].lerp(targets[ni], min(0.85, k_sub))

                # Constraint relaxation (3 iterations: exact bone length + bend cone + body collision!)
                for _ in range(3):
                    p_cur[0] = targets[0].copy()
                    for ni in range(1, n_nodes):
                        # 1. Segment length preservation
                        seg_v = p_cur[ni] - p_cur[ni - 1]
                        if seg_v.length < 1e-6:
                            seg_v = targets[ni] - targets[ni - 1]
                        d_u = seg_v.normalized()

                        # 2. Max bend angle cone relative to sculpted rest direction
                        rest_u = (targets[ni] - targets[ni - 1]).normalized()
                        dot_v = max(-1.0, min(1.0, d_u.dot(rest_u)))
                        if dot_v < cos_max_bend:
                            ang = math.acos(dot_v)
                            axis = rest_u.cross(d_u)
                            if axis.length > 1e-6:
                                q_clamp = Quaternion(axis.normalized(), max_bend_rad)
                                d_u = (q_clamp @ rest_u).normalized()

                        p_cur[ni] = p_cur[ni - 1] + d_u * seg_lens[ni - 1]

                        # 3. Body capsule collision deflection (Head / Neck / Chest / Shoulders)
                        if caps:
                            for tag, ca, cb, crad in caps:
                                eff_r = cap_clr[ni].get(tag, crad)
                                if eff_r <= 0.002:
                                    continue
                                d_c, n_c = _point_to_capsule_dist(p_cur[ni], ca, cb)
                                if d_c < eff_r:
                                    p_cur[ni] = p_cur[ni] + n_c * (eff_r - d_c)
                                    # Re-enforce exact segment length immediately after collision push-out
                                    sv2 = p_cur[ni] - p_cur[ni - 1]
                                    if sv2.length > 1e-6:
                                        p_cur[ni] = p_cur[ni - 1] + sv2.normalized() * seg_lens[ni - 1]

            sim_frames.append([p.copy() for p in p_cur])

        cd["sim_pos"] = sim_frames

    # --- Pass 3: Convert Simulated Node Positions -> Exact Pose Bone Quaternions & Keyframe ---
    for fi in range(n_frames):
        f = f0 + fi
        cur_amw = arm_mws[fi]
        head_w = head_mws[fi]

        for cname, cd in chain_data.items():
            blist = cd["bones"]
            rest_rels = cd["rest_rel"]
            nodes = cd["sim_pos"][fi]

            parent_w = head_w
            for bi, bn in enumerate(blist):
                pb = arm_obj.pose.bones[bn]
                # Bone's rest-oriented world matrix before its own pose rotation
                base_w = parent_w @ rest_rels[bi]
                base_rot = base_w.to_3x3().normalized()
                rest_dir_w = (base_rot @ Vector((0.0, 1.0, 0.0))).normalized()

                sim_vec = nodes[bi + 1] - nodes[bi]
                if sim_vec.length > 1e-6:
                    sim_dir_w = sim_vec.normalized()
                    q_delta_w = rest_dir_w.rotation_difference(sim_dir_w)
                    # Convert world delta into bone's own local rotation frame:
                    # R_final = R_delta_w @ R_base  ==>  R_local = R_base^T @ R_delta_w @ R_base
                    base_q = base_rot.to_quaternion()
                    q_local = base_q.inverted() @ q_delta_w @ base_q
                    q_local.normalize()
                else:
                    q_local = Quaternion((1.0, 0.0, 0.0, 0.0))

                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = q_local
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

                # Propagate exact posed world matrix to next bone in chain
                parent_w = base_w @ q_local.to_matrix().to_4x4()

    scene.frame_set(orig_frame)
    context.view_layer.update()

    msg = f"Baked Spring-Verlet hair physics on {len(chains)} chain(s) ({len(all_hair_bones)} bones, frames {f0}-{f1})."
    props.status_message = msg
    return True, msg


# ---------------------------------------------------------------------------
# Optional Advanced Engine: Native Blender Cloth-Proxy Guide Strips -> Bake
# ---------------------------------------------------------------------------
def simulate_and_bake_hair_cloth_proxy(
    context,
    arm_obj: bpy.types.Object,
) -> Tuple[bool, str]:
    """Build hidden pinned Cloth guide strips + Body Collision, drive Hair_* via DAMPED_TRACK, bake & clean up."""
    scene = context.scene
    props = scene.novacap_autorig
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.name not in scene.objects:
        return False, "Assign or generate a Nova Cap Rig in this scene first."
    safe_object_mode(context)
    ensure_object_in_view_layer(context, arm_obj)

    chains = discover_hair_chains(arm_obj)
    if not chains:
        return False, "No Hair_* bone chains found on rig. Click 'Generate & Skin Hair Chains' first."

    f0, f1 = int(scene.frame_start), int(scene.frame_end)
    if f1 < f0:
        f0, f1 = f1, f0
    all_hair_bones = [bn for blist in chains.values() for bn in blist]
    _clear_hair_fcurves(arm_obj, all_hair_bones)

    orig_frame = scene.frame_current
    scene.frame_set(f0)
    context.view_layer.update()

    temp_objs: List[bpy.types.Object] = []
    temp_constraints: List[Tuple[bpy.types.PoseBone, bpy.types.Constraint]] = []
    added_body_coll = False
    body_obj = props.body_mesh if (props.body_mesh and props.body_mesh.name in scene.objects) else None

    try:
        # Ensure Body Mesh has a Collision modifier during cloth simulation if requested
        if props.hair_body_collision and body_obj and body_obj.type == "MESH":
            has_coll = any(m.type == "COLLISION" for m in body_obj.modifiers)
            if not has_coll:
                cm = body_obj.modifiers.new(name="NovaCap_TempHairCollision", type="COLLISION")
                body_obj.collision.thickness_outer = max(0.008, float(props.hair_collision_margin))
                added_body_coll = True

        # Create one pinned low-poly Cloth ribbon + target Empties per Hair_* chain (in arm_obj local space!)
        for cname, blist in chains.items():
            verts_l: List[Vector] = []
            for bi, bn in enumerate(blist):
                b = arm_obj.data.bones[bn]
                if bi == 0:
                    verts_l.append(b.head_local.copy())
                verts_l.append(b.tail_local.copy())

            me = bpy.data.meshes.new(f"NC_HairCloth_{cname}")
            v_list = []
            f_list = []
            strip_w = 0.008
            for p in verts_l:
                v_list.append((p.x - strip_w, p.y, p.z))
                v_list.append((p.x + strip_w, p.y, p.z))
            for i in range(len(verts_l) - 1):
                a, b, c, d = 2 * i, 2 * i + 1, 2 * (i + 1) + 1, 2 * (i + 1)
                f_list.append((a, b, c, d))
            me.from_pydata(v_list, [], f_list)
            me.update()

            cloth_obj = bpy.data.objects.new(f"NC_HairCloth_{cname}", me)
            cloth_obj.matrix_world = arm_obj.matrix_world.copy()
            scene.collection.objects.link(cloth_obj)
            temp_objs.append(cloth_obj)

            # Pin top row (vertices 0, 1) to Head bone via Armature modifier!
            vg_pin = cloth_obj.vertex_groups.new(name="Pin")
            vg_pin.add([0, 1], 1.0, "REPLACE")
            vg_head = cloth_obj.vertex_groups.new(name="Head")
            vg_head.add(list(range(len(v_list))), 1.0, "REPLACE")

            arm_mod = cloth_obj.modifiers.new("Arm", "ARMATURE")
            arm_mod.object = arm_obj

            cl_mod = cloth_obj.modifiers.new("Cloth", "CLOTH")
            cs = cl_mod.settings
            cs.vertex_group_mass = "Pin"
            cs.pin_stiffness = 1.0
            cs.mass = 0.25
            cs.tension_stiffness = 5.0 + 35.0 * float(props.hair_stiffness)
            cs.bending_stiffness = 0.5 + 15.0 * float(props.hair_stiffness)
            cs.air_damping = 1.0 + 4.0 * float(props.hair_damping)
            cs.effector_weights.gravity = float(props.hair_gravity)
            cs.quality = max(3, int(props.hair_substeps) + 1)
            cl_mod.collision_settings.use_collision = bool(props.hair_body_collision)
            cl_mod.collision_settings.distance_min = max(0.005, float(props.hair_collision_margin))
            cl_mod.point_cache.frame_start = f0
            cl_mod.point_cache.frame_end = f1

            # Create vertex-parented tracking Empties at each bone tail & constrain Hair_* bones
            for bi, bn in enumerate(blist):
                emp = bpy.data.objects.new(f"NC_HairTgt_{bn}", None)
                emp.empty_display_size = 0.005
                scene.collection.objects.link(emp)
                emp.parent = cloth_obj
                emp.parent_type = "VERTEX"
                emp.parent_vertices = (2 * (bi + 1), 2 * (bi + 1) + 1, 2 * bi)
                temp_objs.append(emp)

                pb = arm_obj.pose.bones[bn]
                pb.rotation_mode = "QUATERNION"
                con = pb.constraints.new("DAMPED_TRACK")
                con.name = "NC_HairClothTrack"
                con.target = emp
                con.track_axis = "TRACK_Y"
                temp_constraints.append((pb, con))

        # Step through frames sequentially so Cloth cache simulates, baking visual bone rotations!
        for f in range(f0, f1 + 1):
            scene.frame_set(f)
            context.view_layer.update()
            for bn in all_hair_bones:
                pb = arm_obj.pose.bones[bn]
                # Capture evaluated visual rotation into rotation_quaternion!
                p_mat = pb.parent.matrix if pb.parent else Matrix.Identity(4)
                b = arm_obj.data.bones[bn]
                rest_rel = (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local
                local_m = (p_mat @ rest_rel).inverted() @ pb.matrix
                pb.rotation_quaternion = local_m.to_quaternion().normalized()
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

    finally:
        # Remove temporary constraints, cloth strips, empties & temp collision modifier cleanly!
        for pb, con in temp_constraints:
            try:
                pb.constraints.remove(con)
            except Exception:
                pass
        for o in temp_objs:
            try:
                data = o.data
                bpy.data.objects.remove(o, do_unlink=True)
                if data and data.users == 0 and isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
            except Exception:
                pass
        if added_body_coll and body_obj:
            cm = body_obj.modifiers.get("NovaCap_TempHairCollision")
            if cm:
                body_obj.modifiers.remove(cm)
        scene.frame_set(orig_frame)
        context.view_layer.update()

    msg = f"Baked Cloth-Proxy hair physics on {len(chains)} chain(s) (frames {f0}-{f1})."
    props.status_message = msg
    return True, msg


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------
class NOVACAP_OT_autorig_bake_hair_physics(bpy.types.Operator):
    bl_idname = "novacap.autorig_bake_hair_physics"
    bl_label = "Simulate & Bake Hair Physics"
    bl_description = "Simulate Spring-Verlet hair dynamics (head inertia, gravity, wind, head/shoulder collision) and bake smooth keyframes onto Hair_* bones"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.scene.novacap_autorig.generated_rig
        ok, msg = simulate_and_bake_hair_physics(context, arm)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_autorig_bake_hair_cloth(bpy.types.Operator):
    bl_idname = "novacap.autorig_bake_hair_cloth"
    bl_label = "Cloth-Proxy Hair Bake"
    bl_description = "Simulate Hair_* chains using Blender's native Cloth modifier guide strips + Body Collision, then bake to keyframes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.scene.novacap_autorig.generated_rig
        ok, msg = simulate_and_bake_hair_cloth_proxy(context, arm)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_autorig_clear_hair_sim(bpy.types.Operator):
    bl_idname = "novacap.autorig_clear_hair_sim"
    bl_label = "Clear Hair Sim"
    bl_description = "Clear baked animation keyframes on all Hair_* bones and reset them to rest pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.scene.novacap_autorig.generated_rig
        if arm is None or arm.type != "ARMATURE":
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        chains = discover_hair_chains(arm)
        bones = [bn for blist in chains.values() for bn in blist]
        _clear_hair_fcurves(arm, bones)
        for bn in bones:
            pb = arm.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        msg = f"Cleared hair physics keyframes on {len(bones)} bone(s)."
        context.scene.novacap_autorig.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}
