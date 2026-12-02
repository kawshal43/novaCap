"""Built-in Zero-Dependency Hair Physics Engine, Cancellable Modal Baker & Hair Modification Tools.

Provides two native Blender 4.2+ / 5.2 hair animation solvers with live percentage progress & ESC cancel:
  1. Spring-Verlet Bone Chain Physics (Default — fast, real-time, game/export ready):
     Simulates head inertia, whip, gravity, rest-pose spring stiffness, air damping,
     organic wind gusts, and automatic Head / Neck / Chest / Shoulder capsule collision,
     baking smooth quaternion F-Curves directly onto `Hair_*` pose bones.
  2. Native Cloth-Proxy Guide Strips (Optional Advanced Mode):
     Generates hidden pinned Cloth ribbon guides + Body Collision, drives `Hair_*` chains
     via `DAMPED_TRACK`, bakes visual keyframes, and cleans up proxy clutter.

Also provides the Hair Modification toolkit:
  - Per-chain enable/mute, stiffness/gravity multipliers, bone selection & visibility toggle
  - Post-bake quaternion F-Curve sculpting (Motion Scale, Smooth, Time Shift, Tip Whip)
  - Live non-destructive hair mesh Corrective Smooth & Volume Inflate modifiers
"""
from __future__ import annotations

import math
import time
from typing import Dict, Generator, List, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Quaternion, Vector

from .hair_rig import HAIR_BONE_PREFIX, get_assigned_hair_objects
from .markers import ensure_object_in_view_layer, safe_deselect_all, safe_object_mode


# ---------------------------------------------------------------------------
# Live Shared Modal Progress State (read by UI Panel & Cancel Operator)
# ---------------------------------------------------------------------------
hair_sim_progress_state: Dict[str, object] = {
    "running": False,
    "cancel_requested": False,
    "mode": "",
    "stage": "",
    "progress": 0.0,
    "frame_done": 0,
    "frame_total": 0,
    "eta_sec": -1.0,
}


def _redraw_view3d_ui(context) -> None:
    """Tag all 3D Viewport sidebar regions to redraw immediately so progress % updates live."""
    try:
        wm = getattr(context, "window_manager", None) or bpy.context.window_manager
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for region in area.regions:
                        if region.type in ("UI", "HEADER"):
                            region.tag_redraw()
    except Exception:
        pass


def _resolve_active_hair_rig(context) -> Optional[bpy.types.Object]:
    """Return the active Nova Cap Rig (generated_rig, or active selected armature with Hair_* bones)."""
    scene = getattr(context, "scene", None)
    if scene is None:
        return None
    props = getattr(scene, "novacap_autorig", None)
    if props is not None:
        arm = props.generated_rig
        if arm is not None and arm.type == "ARMATURE" and arm.name in scene.objects:
            return arm
    active = getattr(context, "active_object", None)
    if active is not None and active.type == "ARMATURE" and active.name in scene.objects:
        if discover_hair_chains(active):
            return active
    for obj in scene.objects:
        if obj.type == "ARMATURE" and discover_hair_chains(obj):
            return obj
    return None


# ---------------------------------------------------------------------------
# Hair Chain Discovery, Sync & Collision Capsules
# ---------------------------------------------------------------------------
def discover_hair_chains(arm_obj: Optional[bpy.types.Object]) -> Dict[str, List[str]]:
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


def sync_hair_chains_list(arm_obj: Optional[bpy.types.Object], props) -> Dict[str, List[str]]:
    """Sync props.hair_chains collection with discovered Hair_* chains, preserving user overrides."""
    chains = discover_hair_chains(arm_obj)
    existing = {}
    for item in props.hair_chains:
        existing[item.chain_name] = (
            bool(item.enabled),
            float(item.stiffness_mult),
            float(item.gravity_mult),
        )
    props.hair_chains.clear()
    for cname, blist in chains.items():
        it = props.hair_chains.add()
        it.chain_name = cname
        it.bone_count = len(blist)
        if cname in existing:
            it.enabled, it.stiffness_mult, it.gravity_mult = existing[cname]
        else:
            it.enabled = True
            it.stiffness_mult = 1.0
            it.gravity_mult = 1.0
    if props.hair_chains_index >= len(props.hair_chains):
        props.hair_chains_index = max(0, len(props.hair_chains) - 1)
    return chains


def _chain_override_map(props) -> Dict[str, Tuple[bool, float, float]]:
    """Return {chain_name: (enabled, stiffness_mult, gravity_mult)} from props.hair_chains."""
    out: Dict[str, Tuple[bool, float, float]] = {}
    for item in getattr(props, "hair_chains", ()):
        if item.chain_name:
            out[item.chain_name] = (
                bool(item.enabled),
                max(0.1, float(item.stiffness_mult)),
                max(0.0, float(item.gravity_mult)),
            )
    return out


def _resolve_sim_frame_range(
    scene,
    props,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[int, int]:
    """Resolve simulation start/end frames honoring explicit args or Custom Frame Range toggle."""
    if frame_start is not None and frame_end is not None:
        f0, f1 = int(frame_start), int(frame_end)
    elif getattr(props, "hair_use_custom_range", False):
        f0 = int(props.hair_frame_start) if frame_start is None else int(frame_start)
        f1 = int(props.hair_frame_end) if frame_end is None else int(frame_end)
    else:
        f0 = int(scene.frame_start if frame_start is None else frame_start)
        f1 = int(scene.frame_end if frame_end is None else frame_end)
    if f1 < f0:
        f0, f1 = f1, f0
    return f0, f1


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


def _get_action_fcurve_collections(arm_obj: bpy.types.Object) -> List:
    """Return all F-Curve collections on arm_obj's active Action (Blender 4.x & 5.2 Slotted Actions!)."""
    ad = arm_obj.animation_data
    if ad is None or ad.action is None:
        return []
    act = ad.action
    out = []
    if hasattr(act, "fcurves") and not hasattr(act, "layers"):
        out.append(act.fcurves)
    elif hasattr(act, "layers"):
        for layer in act.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags"):
                    for bag in strip.channelbags:
                        out.append(bag.fcurves)
    return out


def _clear_hair_fcurves(arm_obj: bpy.types.Object, bone_names: Sequence[str]):
    """Remove existing rotation/location F-Curves on hair bones (supports Blender 4.x & 5.x slotted actions!)."""
    if not bone_names:
        return
    prefixes = tuple(f'pose.bones["{bn}"].' for bn in bone_names)
    for fcurves in _get_action_fcurve_collections(arm_obj):
        for fc in list(fcurves):
            if fc.data_path.startswith(prefixes):
                fcurves.remove(fc)


def _reset_hair_bones_rest(arm_obj: bpy.types.Object, bone_names: Sequence[str]):
    """Reset specified Hair_* pose bones cleanly to identity rest pose."""
    for bn in bone_names:
        pb = arm_obj.pose.bones.get(bn)
        if pb is not None:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = Vector((0.0, 0.0, 0.0))
            pb.scale = Vector((1.0, 1.0, 1.0))


# ---------------------------------------------------------------------------
# Primary Engine: Incremental Spring-Verlet Hair Physics Simulator + Baker
# ---------------------------------------------------------------------------
def iter_simulate_and_bake_hair_physics(
    context,
    arm_obj: bpy.types.Object,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Generator[Tuple[float, str, int, int], None, Tuple[bool, str]]:
    """Incremental generator yielding (pct, stage_text, done, total) for modal progress & ESC cancel."""
    scene = context.scene
    props = scene.novacap_autorig
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.name not in scene.objects:
        return False, "Assign or generate a Nova Cap Rig in this scene first."
    if "Head" not in arm_obj.pose.bones:
        return False, "Rig is missing 'Head' bone."
    safe_object_mode(context)
    ensure_object_in_view_layer(context, arm_obj)

    all_chains = discover_hair_chains(arm_obj)
    if not all_chains:
        return False, "No Hair_* bone chains found on rig. Click 'Generate & Skin Hair Chains' first."

    overrides = _chain_override_map(props)
    chains = {
        cn: bl for cn, bl in all_chains.items()
        if overrides.get(cn, (True, 1.0, 1.0))[0]
    }
    if not chains:
        return False, "All hair chains are disabled in Hair Modification. Enable at least one chain."

    f0, f1 = _resolve_sim_frame_range(scene, props, frame_start, frame_end)
    n_frames = max(1, f1 - f0 + 1)
    fps = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
    dt_frame = 1.0 / max(1.0, fps)
    substeps = max(1, min(10, int(props.hair_substeps)))
    dt_sub = dt_frame / substeps

    gravity_scale = float(props.hair_gravity)
    stiffness = float(props.hair_stiffness)
    damping = float(props.hair_damping)
    wind_strength = float(props.hair_wind_strength)
    wind_turb = float(getattr(props, "hair_wind_turbulence", 0.40))
    root_pin = float(getattr(props, "hair_root_pin", 1.0))
    max_bend_main_deg = float(getattr(props, "hair_max_bend_deg", 74.0))
    max_bend_bangs_deg = float(getattr(props, "hair_bangs_bend_deg", 40.0))

    wind_dir = Vector(props.hair_wind_dir)
    if wind_dir.length > 1e-4:
        wind_dir.normalize()
    else:
        wind_dir = Vector((1.0, 0.0, 0.0))
    use_coll = bool(props.hair_body_collision)
    coll_margin = float(props.hair_collision_margin)

    all_hair_bones = [bn for blist in chains.values() for bn in blist]
    _clear_hair_fcurves(arm_obj, all_hair_bones)
    _reset_hair_bones_rest(arm_obj, all_hair_bones)

    head_rest_m = arm_obj.data.bones["Head"].matrix_local.copy()
    head_rest_inv = head_rest_m.inverted()
    amw = arm_obj.matrix_world
    rest_caps = _extract_body_capsules(arm_obj, coll_margin, use_rest=True) if use_coll else []

    chain_data: Dict[str, dict] = {}
    for c_idx, (cname, blist) in enumerate(chains.items()):
        is_bang = "bang" in cname.lower() or "fringe" in cname.lower()
        _, c_stiff_m, c_grav_m = overrides.get(cname, (True, 1.0, 1.0))
        rest_nodes_h: List[Vector] = []
        seg_lens: List[float] = []
        rest_rel_mats: List[Matrix] = []
        node_cap_clearances: List[Dict[str, float]] = []

        for bi, bn in enumerate(blist):
            b = arm_obj.data.bones[bn]
            if bi == 0:
                rest_nodes_h.append(head_rest_inv @ b.head_local)
            rest_nodes_h.append(head_rest_inv @ b.tail_local)
            seg_lens.append(max(0.005, (b.tail_local - b.head_local).length))
            p_mat = b.parent.matrix_local if b.parent else Matrix.Identity(4)
            rest_rel_mats.append(p_mat.inverted() @ b.matrix_local)

        for ni in range(len(rest_nodes_h)):
            rest_w = amw @ (head_rest_m @ rest_nodes_h[ni])
            clr: Dict[str, float] = {}
            for tag, ca, cb, crad in rest_caps:
                d_rest, _ = _point_to_capsule_dist(rest_w, ca, cb)
                clr[tag] = min(crad, max(0.0, d_rest - 0.003))
            node_cap_clearances.append(clr)

        chain_data[cname] = {
            "bones": blist,
            "is_bang": is_bang,
            "stiff_mult": c_stiff_m,
            "grav_mult": c_grav_m,
            "phase": c_idx * 1.37,
            "rest_h": rest_nodes_h,
            "seg_lens": seg_lens,
            "rest_rel": rest_rel_mats,
            "cap_clr": node_cap_clearances,
            "sim_pos": [],
        }

    orig_frame = scene.frame_current
    completed = False

    try:
        # --- Pass 1 (0% -> 40%): Sample animated Head world matrix & body collision capsules ---
        head_mws: List[Matrix] = []
        frame_caps: List[List[Tuple[str, Vector, Vector, float]]] = []
        arm_mws: List[Matrix] = []

        for fi, f in enumerate(range(f0, f1 + 1)):
            scene.frame_set(f)
            context.view_layer.update()
            cur_amw = arm_obj.matrix_world.copy()
            arm_mws.append(cur_amw)
            head_mws.append(cur_amw @ arm_obj.pose.bones["Head"].matrix.copy())
            if use_coll:
                frame_caps.append(_extract_body_capsules(arm_obj, coll_margin))
            else:
                frame_caps.append([])
            pct = 40.0 * ((fi + 1) / float(n_frames))
            yield pct, f"Sampling Head ({fi + 1}/{n_frames})", fi + 1, n_frames

        # --- Pass 2 (40% -> 75%): Substepped Verlet Spring Physics + Capsule Collision ---
        drag_per_sub = 1.0 - math.exp(-damping * 14.0 * dt_sub)
        drag_per_sub = max(0.005, min(0.55, drag_per_sub))
        total_sim_steps = max(1, len(chain_data) * n_frames)
        sim_done = 0

        for cname, cd in chain_data.items():
            rest_h = cd["rest_h"]
            seg_lens = cd["seg_lens"]
            cap_clr = cd["cap_clr"]
            is_bang = cd["is_bang"]
            c_stiff = max(0.02, min(0.98, stiffness * cd["stiff_mult"]))
            c_grav = gravity_scale * cd["grav_mult"]
            phase = cd["phase"]
            n_nodes = len(rest_h)

            p_cur = [head_mws[0] @ rh for rh in rest_h]
            p_prev = [p.copy() for p in p_cur]
            sim_frames: List[List[Vector]] = []

            grav_vec = Vector((0.0, 0.0, -9.81 * c_grav * (0.35 if is_bang else 1.0)))
            max_bend_rad = math.radians(max_bend_bangs_deg if is_bang else max_bend_main_deg)
            cos_max_bend = math.cos(max_bend_rad)

            for fi in range(n_frames):
                h_prev = head_mws[max(0, fi - 1)]
                h_curr = head_mws[fi]
                caps = frame_caps[fi]
                t_sec = fi * dt_frame

                for sub in range(substeps):
                    alpha = (sub + 1) / substeps
                    loc_h = h_prev.translation.lerp(h_curr.translation, alpha)
                    quat_h = h_prev.to_quaternion().slerp(h_curr.to_quaternion(), alpha)
                    h_sub = Matrix.Translation(loc_h) @ quat_h.to_matrix().to_4x4()

                    targets = [h_sub @ rh for rh in rest_h]
                    p_cur[0] = targets[0].copy()
                    p_prev[0] = targets[0].copy()

                    for ni in range(1, n_nodes):
                        vel = (p_cur[ni] - p_prev[ni]) * (1.0 - drag_per_sub)
                        if vel.length > 0.25:
                            vel = vel.normalized() * 0.25
                        p_prev[ni] = p_cur[ni].copy()

                        acc = grav_vec.copy()
                        if wind_strength > 1e-4:
                            osc = math.sin((t_sec + sub * dt_sub) * 2.9 + ni * 0.55 + phase) * math.cos(
                                (t_sec + sub * dt_sub) * 1.4 + phase * 0.7
                            )
                            gust = max(0.0, 1.0 - 0.4 * wind_turb + wind_turb * osc)
                            acc += wind_dir * (wind_strength * 4.5 * gust * (0.45 if is_bang else 1.0))

                        p_cur[ni] = p_cur[ni] + vel + acc * (dt_sub * dt_sub)

                        tip_frac = ni / max(1, n_nodes - 1)
                        # Root pin strengthens spring near scalp while keeping hair tips supple
                        root_boost = 1.0 + (root_pin - 1.0) * (1.0 - tip_frac)
                        k_base = c_stiff * (0.34 if is_bang else 0.19) * (1.25 - 0.55 * tip_frac) * max(0.2, root_boost)
                        k_sub = 1.0 - math.pow(max(0.01, 1.0 - min(0.95, k_base)), 1.0 / max(1.0, substeps * 0.5))
                        p_cur[ni] = p_cur[ni].lerp(targets[ni], min(0.88, k_sub))

                    for _ in range(3):
                        p_cur[0] = targets[0].copy()
                        for ni in range(1, n_nodes):
                            seg_v = p_cur[ni] - p_cur[ni - 1]
                            if seg_v.length < 1e-6:
                                seg_v = targets[ni] - targets[ni - 1]
                            d_u = seg_v.normalized()

                            rest_u = (targets[ni] - targets[ni - 1]).normalized()
                            dot_v = max(-1.0, min(1.0, d_u.dot(rest_u)))
                            if dot_v < cos_max_bend:
                                axis = rest_u.cross(d_u)
                                if axis.length > 1e-6:
                                    q_clamp = Quaternion(axis.normalized(), max_bend_rad)
                                    d_u = (q_clamp @ rest_u).normalized()

                            p_cur[ni] = p_cur[ni - 1] + d_u * seg_lens[ni - 1]

                            if caps:
                                for tag, ca, cb, crad in caps:
                                    eff_r = cap_clr[ni].get(tag, crad)
                                    if eff_r <= 0.002:
                                        continue
                                    d_c, n_c = _point_to_capsule_dist(p_cur[ni], ca, cb)
                                    if d_c < eff_r:
                                        p_cur[ni] = p_cur[ni] + n_c * (eff_r - d_c)
                                        sv2 = p_cur[ni] - p_cur[ni - 1]
                                        if sv2.length > 1e-6:
                                            p_cur[ni] = p_cur[ni - 1] + sv2.normalized() * seg_lens[ni - 1]

                sim_frames.append([p.copy() for p in p_cur])
                sim_done += 1
                pct = 40.0 + 35.0 * (sim_done / float(total_sim_steps))
                yield pct, f"Simulating {cname} ({fi + 1}/{n_frames})", fi + 1, n_frames

            cd["sim_pos"] = sim_frames

        # --- Pass 3 (75% -> 100%): Convert Simulated Positions -> Pose Quaternions & Bake Keyframes ---
        for fi in range(n_frames):
            f = f0 + fi
            head_w = head_mws[fi]

            for cname, cd in chain_data.items():
                blist = cd["bones"]
                rest_rels = cd["rest_rel"]
                nodes = cd["sim_pos"][fi]

                parent_w = head_w
                for bi, bn in enumerate(blist):
                    pb = arm_obj.pose.bones[bn]
                    base_w = parent_w @ rest_rels[bi]
                    base_rot = base_w.to_3x3().normalized()
                    rest_dir_w = (base_rot @ Vector((0.0, 1.0, 0.0))).normalized()

                    sim_vec = nodes[bi + 1] - nodes[bi]
                    if sim_vec.length > 1e-6:
                        sim_dir_w = sim_vec.normalized()
                        q_delta_w = rest_dir_w.rotation_difference(sim_dir_w)
                        base_q = base_rot.to_quaternion()
                        q_local = base_q.inverted() @ q_delta_w @ base_q
                        q_local.normalize()
                    else:
                        q_local = Quaternion((1.0, 0.0, 0.0, 0.0))

                    pb.rotation_mode = "QUATERNION"
                    pb.rotation_quaternion = q_local
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

                    parent_w = base_w @ q_local.to_matrix().to_4x4()

            pct = 75.0 + 25.0 * ((fi + 1) / float(n_frames))
            yield pct, f"Baking Keyframes ({fi + 1}/{n_frames})", fi + 1, n_frames

        completed = True
    finally:
        if not completed:
            # Cancelled mid-bake: purge partial half-baked F-Curves and restore clean rest pose!
            _clear_hair_fcurves(arm_obj, all_hair_bones)
            _reset_hair_bones_rest(arm_obj, all_hair_bones)
        scene.frame_set(orig_frame)
        context.view_layer.update()

    msg = f"Baked Spring-Verlet hair physics on {len(chains)} chain(s) ({len(all_hair_bones)} bones, frames {f0}-{f1})."
    props.status_message = msg
    return True, msg


def simulate_and_bake_hair_physics(
    context,
    arm_obj: bpy.types.Object,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[bool, str]:
    """Synchronous wrapper for Spring-Verlet hair simulation & bake (headless / scripted API)."""
    gen = iter_simulate_and_bake_hair_physics(context, arm_obj, frame_start=frame_start, frame_end=frame_end)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value if isinstance(done.value, tuple) else (True, "Hair physics baked.")


# ---------------------------------------------------------------------------
# Optional Advanced Engine: Incremental Native Cloth-Proxy Guide Strips -> Bake
# ---------------------------------------------------------------------------
def iter_simulate_and_bake_hair_cloth_proxy(
    context,
    arm_obj: bpy.types.Object,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Generator[Tuple[float, str, int, int], None, Tuple[bool, str]]:
    """Incremental Cloth-Proxy Hair generator yielding (pct, stage_text, done, total) with ESC cleanup."""
    scene = context.scene
    props = scene.novacap_autorig
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.name not in scene.objects:
        return False, "Assign or generate a Nova Cap Rig in this scene first."
    safe_object_mode(context)
    ensure_object_in_view_layer(context, arm_obj)

    all_chains = discover_hair_chains(arm_obj)
    if not all_chains:
        return False, "No Hair_* bone chains found on rig. Click 'Generate & Skin Hair Chains' first."

    overrides = _chain_override_map(props)
    chains = {
        cn: bl for cn, bl in all_chains.items()
        if overrides.get(cn, (True, 1.0, 1.0))[0]
    }
    if not chains:
        return False, "All hair chains are disabled in Hair Modification. Enable at least one chain."

    f0, f1 = _resolve_sim_frame_range(scene, props, frame_start, frame_end)
    n_frames = max(1, f1 - f0 + 1)
    all_hair_bones = [bn for blist in chains.values() for bn in blist]
    _clear_hair_fcurves(arm_obj, all_hair_bones)
    _reset_hair_bones_rest(arm_obj, all_hair_bones)

    orig_frame = scene.frame_current
    scene.frame_set(f0)
    context.view_layer.update()

    temp_objs: List[bpy.types.Object] = []
    temp_constraints: List[Tuple[bpy.types.PoseBone, bpy.types.Constraint]] = []
    added_body_coll = False
    body_obj = props.body_mesh if (props.body_mesh and props.body_mesh.name in scene.objects) else None
    completed = False

    try:
        yield 2.0, "Building Cloth Guide Strips", 0, n_frames

        if props.hair_body_collision and body_obj and body_obj.type == "MESH":
            has_coll = any(m.type == "COLLISION" for m in body_obj.modifiers)
            if not has_coll:
                body_obj.modifiers.new(name="NovaCap_TempHairCollision", type="COLLISION")
                body_obj.collision.thickness_outer = max(0.008, float(props.hair_collision_margin))
                added_body_coll = True

        for cname, blist in chains.items():
            _, c_stiff_m, c_grav_m = overrides.get(cname, (True, 1.0, 1.0))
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
                a, b_i, c_i, d_i = 2 * i, 2 * i + 1, 2 * (i + 1) + 1, 2 * (i + 1)
                f_list.append((a, b_i, c_i, d_i))
            me.from_pydata(v_list, [], f_list)
            me.update()

            cloth_obj = bpy.data.objects.new(f"NC_HairCloth_{cname}", me)
            cloth_obj.matrix_world = arm_obj.matrix_world.copy()
            scene.collection.objects.link(cloth_obj)
            temp_objs.append(cloth_obj)

            vg_pin = cloth_obj.vertex_groups.new(name="Pin")
            vg_pin.add([0, 1], 1.0, "REPLACE")
            vg_head = cloth_obj.vertex_groups.new(name="Head")
            vg_head.add(list(range(len(v_list))), 1.0, "REPLACE")

            arm_mod = cloth_obj.modifiers.new("Arm", "ARMATURE")
            arm_mod.object = arm_obj

            cl_mod = cloth_obj.modifiers.new("Cloth", "CLOTH")
            cs = cl_mod.settings
            eff_stiff = max(0.02, min(1.0, float(props.hair_stiffness) * c_stiff_m))
            cs.vertex_group_mass = "Pin"
            cs.pin_stiffness = float(getattr(props, "hair_root_pin", 1.0))
            cs.mass = 0.25
            cs.tension_stiffness = 5.0 + 35.0 * eff_stiff
            cs.bending_stiffness = 0.5 + 15.0 * eff_stiff
            cs.air_damping = 1.0 + 4.0 * float(props.hair_damping)
            cs.effector_weights.gravity = float(props.hair_gravity) * c_grav_m
            cs.quality = max(3, int(props.hair_substeps) + 1)
            cl_mod.collision_settings.use_collision = bool(props.hair_body_collision)
            cl_mod.collision_settings.distance_min = max(0.005, float(props.hair_collision_margin))
            cl_mod.point_cache.frame_start = f0
            cl_mod.point_cache.frame_end = f1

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

        yield 5.0, f"Simulating Cloth Hair (0/{n_frames})", 0, n_frames

        for fi, f in enumerate(range(f0, f1 + 1)):
            scene.frame_set(f)
            context.view_layer.update()
            for bn in all_hair_bones:
                pb = arm_obj.pose.bones[bn]
                p_mat = pb.parent.matrix if pb.parent else Matrix.Identity(4)
                b = arm_obj.data.bones[bn]
                rest_rel = (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local
                local_m = (p_mat @ rest_rel).inverted() @ pb.matrix
                pb.rotation_quaternion = local_m.to_quaternion().normalized()
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

            pct = 5.0 + 95.0 * ((fi + 1) / float(n_frames))
            yield pct, f"Baking Cloth Hair ({fi + 1}/{n_frames})", fi + 1, n_frames

        completed = True
    finally:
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
        if not completed:
            _clear_hair_fcurves(arm_obj, all_hair_bones)
            _reset_hair_bones_rest(arm_obj, all_hair_bones)
        scene.frame_set(orig_frame)
        context.view_layer.update()

    msg = f"Baked Cloth-Proxy hair physics on {len(chains)} chain(s) (frames {f0}-{f1})."
    props.status_message = msg
    return True, msg


def simulate_and_bake_hair_cloth_proxy(
    context,
    arm_obj: bpy.types.Object,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[bool, str]:
    """Synchronous wrapper for Cloth-Proxy hair bake (headless / scripted API)."""
    gen = iter_simulate_and_bake_hair_cloth_proxy(context, arm_obj, frame_start=frame_start, frame_end=frame_end)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value if isinstance(done.value, tuple) else (True, "Cloth-Proxy hair physics baked.")


# ---------------------------------------------------------------------------
# Post-Bake Quaternion F-Curve Modifiers (Instant Hair Modification Tools!)
# ---------------------------------------------------------------------------
def _get_bone_quat_fcurves(arm_obj: bpy.types.Object, bone_name: str) -> Optional[List]:
    """Return [fc_w, fc_x, fc_y, fc_z] for bone_name if all 4 quaternion F-Curves exist."""
    dp = f'pose.bones["{bone_name}"].rotation_quaternion'
    found: Dict[int, object] = {}
    for fcurves in _get_action_fcurve_collections(arm_obj):
        for fc in fcurves:
            if fc.data_path == dp and fc.array_index in (0, 1, 2, 3):
                found[fc.array_index] = fc
        if len(found) == 4:
            return [found[0], found[1], found[2], found[3]]
    return None


def _target_modification_chains(arm_obj: bpy.types.Object, props) -> Dict[str, List[str]]:
    """Return enabled Hair_* chains (falling back to all chains if list hasn't been synced)."""
    all_chains = discover_hair_chains(arm_obj)
    if not all_chains:
        return {}
    overrides = _chain_override_map(props)
    if not overrides:
        return all_chains
    return {cn: bl for cn, bl in all_chains.items() if overrides.get(cn, (True, 1.0, 1.0))[0]}


def modify_hair_fcurves_amplitude(
    arm_obj: bpy.types.Object,
    chains: Dict[str, List[str]],
    scale: float,
    tip_taper: bool = False,
) -> int:
    """Scale baked quaternion rotation amplitude (or progressive root->tip whip) on Hair_* F-Curves."""
    modified_bones = 0
    for _cname, blist in chains.items():
        n_b = max(1, len(blist))
        for bi, bn in enumerate(blist):
            fcs = _get_bone_quat_fcurves(arm_obj, bn)
            if not fcs:
                continue
            n_kp = min(len(fc.keyframe_points) for fc in fcs)
            if n_kp == 0:
                continue
            if tip_taper:
                frac = (bi + 1) / float(n_b)
                eff_scale = 1.0 + (scale - 1.0) * frac
            else:
                eff_scale = scale

            prev_q: Optional[Quaternion] = None
            for ki in range(n_kp):
                q = Quaternion((
                    fcs[0].keyframe_points[ki].co.y,
                    fcs[1].keyframe_points[ki].co.y,
                    fcs[2].keyframe_points[ki].co.y,
                    fcs[3].keyframe_points[ki].co.y,
                ))
                if q.magnitude < 1e-6:
                    q = Quaternion((1.0, 0.0, 0.0, 0.0))
                else:
                    q.normalize()
                if q.w < 0.0:
                    q.negate()
                axis, angle = q.to_axis_angle()
                new_ang = max(-math.pi * 0.92, min(math.pi * 0.92, angle * eff_scale))
                q_new = Quaternion(axis, new_ang) if axis.length > 1e-6 else Quaternion((1.0, 0.0, 0.0, 0.0))
                q_new.normalize()
                if prev_q is not None and q_new.dot(prev_q) < 0.0:
                    q_new.negate()
                prev_q = q_new
                fcs[0].keyframe_points[ki].co.y = q_new.w
                fcs[1].keyframe_points[ki].co.y = q_new.x
                fcs[2].keyframe_points[ki].co.y = q_new.y
                fcs[3].keyframe_points[ki].co.y = q_new.z
            for fc in fcs:
                fc.update()
            modified_bones += 1
    return modified_bones


def modify_hair_fcurves_smooth(
    arm_obj: bpy.types.Object,
    chains: Dict[str, List[str]],
    passes: int = 2,
) -> int:
    """Apply hemisphere-aligned multi-pass quaternion smoothing on baked Hair_* F-Curves."""
    passes = max(1, min(20, int(passes)))
    modified_bones = 0
    for _cname, blist in chains.items():
        for bn in blist:
            fcs = _get_bone_quat_fcurves(arm_obj, bn)
            if not fcs:
                continue
            n_kp = min(len(fc.keyframe_points) for fc in fcs)
            if n_kp < 3:
                continue
            quats: List[Quaternion] = []
            for ki in range(n_kp):
                q = Quaternion((
                    fcs[0].keyframe_points[ki].co.y,
                    fcs[1].keyframe_points[ki].co.y,
                    fcs[2].keyframe_points[ki].co.y,
                    fcs[3].keyframe_points[ki].co.y,
                ))
                q = q.normalized() if q.magnitude > 1e-6 else Quaternion((1.0, 0.0, 0.0, 0.0))
                if quats and q.dot(quats[-1]) < 0.0:
                    q.negate()
                quats.append(q)

            for _ in range(passes):
                nxt = [quats[0].copy()]
                for ki in range(1, n_kp - 1):
                    qa, qb, qc = quats[ki - 1], quats[ki], quats[ki + 1]
                    w = 0.25 * qa.w + 0.50 * qb.w + 0.25 * qc.w
                    x = 0.25 * qa.x + 0.50 * qb.x + 0.25 * qc.x
                    y = 0.25 * qa.y + 0.50 * qb.y + 0.25 * qc.y
                    z = 0.25 * qa.z + 0.50 * qb.z + 0.25 * qc.z
                    qn = Quaternion((w, x, y, z))
                    qn = qn.normalized() if qn.magnitude > 1e-6 else qb.copy()
                    if qn.dot(nxt[-1]) < 0.0:
                        qn.negate()
                    nxt.append(qn)
                nxt.append(quats[-1].copy())
                quats = nxt

            for ki, qn in enumerate(quats):
                fcs[0].keyframe_points[ki].co.y = qn.w
                fcs[1].keyframe_points[ki].co.y = qn.x
                fcs[2].keyframe_points[ki].co.y = qn.y
                fcs[3].keyframe_points[ki].co.y = qn.z
            for fc in fcs:
                fc.update()
            modified_bones += 1
    return modified_bones


def modify_hair_fcurves_time_shift(
    arm_obj: bpy.types.Object,
    chains: Dict[str, List[str]],
    delta_frames: int,
) -> int:
    """Shift baked Hair_* keyframe times by delta_frames to tune artistic drag/follow-through."""
    if delta_frames == 0:
        return 0
    modified_bones = 0
    dx = float(delta_frames)
    for _cname, blist in chains.items():
        for bn in blist:
            fcs = _get_bone_quat_fcurves(arm_obj, bn)
            if not fcs:
                continue
            for fc in fcs:
                for kp in fc.keyframe_points:
                    kp.co.x += dx
                    kp.handle_left.x += dx
                    kp.handle_right.x += dx
                fc.update()
            modified_bones += 1
    return modified_bones


def apply_hair_mesh_modifiers(
    context,
    props,
    remove: bool = False,
) -> Tuple[int, str]:
    """Apply or remove non-destructive Corrective Smooth & Volume Inflate modifiers on hair meshes."""
    objs = [o for o in get_assigned_hair_objects(props, context.scene) if o.type == "MESH"]
    if not objs:
        # Fallback: check selected mesh objects if none assigned in Step 1 list
        objs = [
            o for o in getattr(context, "selected_objects", ())
            if o.type == "MESH" and o != props.body_mesh
        ]
    if not objs:
        return 0, "Assign or select at least one Hair Mesh first."

    smooth_val = float(getattr(props, "hair_mesh_corrective_smooth", 0.50))
    vol_val = float(getattr(props, "hair_mesh_volume_offset", 0.0))
    touched = 0

    for obj in objs:
        if remove:
            for mname in ("NovaCap_HairSmooth", "NovaCap_HairVolume"):
                m = obj.modifiers.get(mname)
                if m is not None:
                    obj.modifiers.remove(m)
            touched += 1
            continue

        # 1. Corrective Smooth (prevents sharp polygon creases during deep hair bends)
        sm = obj.modifiers.get("NovaCap_HairSmooth")
        if smooth_val > 1e-3:
            if sm is None:
                sm = obj.modifiers.new(name="NovaCap_HairSmooth", type="CORRECTIVE_SMOOTH")
            sm.factor = smooth_val
            sm.iterations = max(2, int(round(2 + 8 * smooth_val)))
            sm.smooth_type = "LENGTH_WEIGHTED"
            sm.use_only_smooth = False
        elif sm is not None:
            obj.modifiers.remove(sm)

        # 2. Volume Inflate (subtle normal-axis Displace for fuller hair silhouette)
        dm = obj.modifiers.get("NovaCap_HairVolume")
        if abs(vol_val) > 1e-4:
            if dm is None:
                dm = obj.modifiers.new(name="NovaCap_HairVolume", type="DISPLACE")
            dm.direction = "NORMAL"
            dm.mid_level = 0.0
            dm.strength = vol_val
        elif dm is not None:
            obj.modifiers.remove(dm)

        touched += 1

    action = "Removed hair modifiers on" if remove else "Updated hair mesh modifiers on"
    return touched, f"{action} {touched} hair mesh(es)."


# ---------------------------------------------------------------------------
# Modal Cancellable Bake Base Class + Operators
# ---------------------------------------------------------------------------
class _HairBakeModalMixin:
    """Shared interactive modal timer loop with live % bar, status bar, ETA & ESC cancel."""

    _sim_mode_label = "Spring-Verlet"
    _gen = None
    _timer = None
    _wm = None
    _t0 = 0.0
    _last_pct = 0.0
    _arm_obj = None

    def _make_generator(self, context, arm_obj):
        raise NotImplementedError

    def _cleanup_modal(self, context, cancelled: bool = False):
        wm = self._wm or getattr(context, "window_manager", None)
        if self._timer is not None and wm is not None:
            try:
                wm.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        if wm is not None:
            try:
                wm.progress_end()
            except Exception:
                pass
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        hair_sim_progress_state.update({
            "running": False,
            "cancel_requested": False,
            "mode": "",
            "stage": "",
            "progress": 0.0,
            "frame_done": 0,
            "frame_total": 0,
            "eta_sec": -1.0,
        })
        self._wm = None
        self._arm_obj = None
        _redraw_view3d_ui(context)

    def invoke(self, context, event):
        # Headless / background mode: run synchronously so automated scripts & tests finish cleanly
        if bpy.app.background or getattr(context, "window", None) is None:
            return self.execute(context)

        if hair_sim_progress_state.get("running"):
            self.report({"WARNING"}, "Hair simulation is already running. Press ESC to cancel.")
            return {"CANCELLED"}

        arm = _resolve_active_hair_rig(context)
        if arm is None:
            self.report({"ERROR"}, "Assign or generate a Nova Cap Rig in this scene first.")
            return {"CANCELLED"}

        # Sync chains list before starting so UI reflects active rig
        sync_hair_chains_list(arm, context.scene.novacap_autorig)

        self._arm_obj = arm
        self._gen = self._make_generator(context, arm)
        self._t0 = time.perf_counter()
        self._last_pct = 0.0
        self._wm = context.window_manager

        hair_sim_progress_state.update({
            "running": True,
            "cancel_requested": False,
            "mode": self._sim_mode_label,
            "stage": "Initializing...",
            "progress": 0.0,
            "frame_done": 0,
            "frame_total": 0,
            "eta_sec": -1.0,
        })

        try:
            self._wm.progress_begin(0, 100)
            self._wm.progress_update(0)
        except Exception:
            pass
        try:
            context.workspace.status_text_set(f"Nova Cap Hair ({self._sim_mode_label}): 0% — Press ESC to cancel")
        except Exception:
            pass

        self._timer = self._wm.event_timer_add(0.01, window=context.window)
        self._wm.modal_handler_add(self)
        _redraw_view3d_ui(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        # Immediate cancellation via ESC key OR red Cancel button in the panel
        if (event.type == "ESC" and event.value == "PRESS") or hair_sim_progress_state.get("cancel_requested"):
            pct = float(self._last_pct)
            self._cleanup_modal(context, cancelled=True)
            msg = f"Hair simulation cancelled at {pct:.0f}% (ESC)."
            context.scene.novacap_autorig.status_message = msg
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if self._gen is None:
            self._cleanup_modal(context, cancelled=False)
            return {"FINISHED"}

        # Advance up to ~45ms per timer tick so simulation stays fast AND ESC stays instant!
        tick_end = time.perf_counter() + 0.045
        try:
            while time.perf_counter() < tick_end:
                pct, stage, done, total = next(self._gen)
                self._last_pct = float(pct)
                elapsed = max(1e-3, time.perf_counter() - self._t0)
                eta = (elapsed * (100.0 - pct) / pct) if pct >= 2.0 else -1.0
                hair_sim_progress_state.update({
                    "running": True,
                    "mode": self._sim_mode_label,
                    "stage": stage,
                    "progress": float(pct),
                    "frame_done": int(done),
                    "frame_total": int(total),
                    "eta_sec": float(eta),
                })
        except StopIteration as stop:
            res = stop.value
            ok, msg = res if isinstance(res, tuple) else (True, "Hair physics baked.")
            self._gen = None
            self._cleanup_modal(context, cancelled=False)
            context.scene.novacap_autorig.status_message = msg
            self.report({"INFO" if ok else "ERROR"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}
        except Exception as exc:
            self._cleanup_modal(context, cancelled=True)
            msg = f"Hair simulation error: {exc}"
            context.scene.novacap_autorig.status_message = msg
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        pct = float(hair_sim_progress_state["progress"])
        stage = str(hair_sim_progress_state["stage"])
        eta = float(hair_sim_progress_state["eta_sec"])
        eta_txt = f" · ~{int(eta)}s left" if eta >= 1.0 else ""
        try:
            if self._wm is not None:
                self._wm.progress_update(int(max(0, min(100, round(pct)))))
        except Exception:
            pass
        try:
            context.workspace.status_text_set(
                f"Nova Cap Hair ({self._sim_mode_label}): {pct:.0f}% — {stage}{eta_txt} | Press ESC to cancel"
            )
        except Exception:
            pass
        _redraw_view3d_ui(context)
        return {"RUNNING_MODAL"}


class NOVACAP_OT_autorig_bake_hair_physics(_HairBakeModalMixin, bpy.types.Operator):
    bl_idname = "novacap.autorig_bake_hair_physics"
    bl_label = "Simulate & Bake Hair Physics"
    bl_description = "Simulate Spring-Verlet hair dynamics (head inertia, gravity, wind, collision) with live % progress & ESC cancel"
    bl_options = {"REGISTER", "UNDO"}
    _sim_mode_label = "Spring-Verlet"

    def _make_generator(self, context, arm_obj):
        return iter_simulate_and_bake_hair_physics(context, arm_obj)

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        ok, msg = simulate_and_bake_hair_physics(context, arm)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_autorig_bake_hair_cloth(_HairBakeModalMixin, bpy.types.Operator):
    bl_idname = "novacap.autorig_bake_hair_cloth"
    bl_label = "Cloth-Proxy Hair Bake"
    bl_description = "Simulate Hair_* chains using Blender's native Cloth modifier guide strips + Body Collision with live % progress & ESC cancel"
    bl_options = {"REGISTER", "UNDO"}
    _sim_mode_label = "Cloth-Proxy"

    def _make_generator(self, context, arm_obj):
        return iter_simulate_and_bake_hair_cloth_proxy(context, arm_obj)

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        ok, msg = simulate_and_bake_hair_cloth_proxy(context, arm)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_autorig_cancel_hair_sim(bpy.types.Operator):
    bl_idname = "novacap.autorig_cancel_hair_sim"
    bl_label = "Cancel Hair Sim (ESC)"
    bl_description = "Cancel the active hair physics simulation and clean up cleanly (same as pressing ESC)"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return bool(hair_sim_progress_state.get("running", False))

    def execute(self, context):
        hair_sim_progress_state["cancel_requested"] = True
        return {"FINISHED"}


class NOVACAP_OT_autorig_clear_hair_sim(bpy.types.Operator):
    bl_idname = "novacap.autorig_clear_hair_sim"
    bl_label = "Clear Hair Sim"
    bl_description = "Clear baked animation keyframes on all Hair_* bones and reset them to rest pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        if arm is None or arm.type != "ARMATURE":
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        chains = discover_hair_chains(arm)
        bones = [bn for blist in chains.values() for bn in blist]
        _clear_hair_fcurves(arm, bones)
        _reset_hair_bones_rest(arm, bones)
        msg = f"Cleared hair physics keyframes on {len(bones)} bone(s)."
        context.scene.novacap_autorig.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Hair Modification Panel Operators
# ---------------------------------------------------------------------------
class NOVACAP_OT_hair_sync_chains(bpy.types.Operator):
    bl_idname = "novacap.hair_sync_chains"
    bl_label = "Refresh Hair Chains"
    bl_description = "Scan the active rig and refresh the Hair_* chain modification list"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        if arm is None:
            self.report({"WARNING"}, "No active armature with Hair_* chains found.")
            return {"CANCELLED"}
        chains = sync_hair_chains_list(arm, context.scene.novacap_autorig)
        self.report({"INFO"}, f"Found {len(chains)} hair chain(s) on '{arm.name}'.")
        return {"FINISHED"}


class NOVACAP_OT_hair_select_bones(bpy.types.Operator):
    bl_idname = "novacap.hair_select_bones"
    bl_label = "Select Hair Bones"
    bl_description = "Enter Pose Mode and select the active hair chain (or all Hair_* bones) for manual tweaking or Graph Editor inspection"
    bl_options = {"REGISTER", "UNDO"}

    mode: bpy.props.EnumProperty(  # type: ignore
        items=[("ACTIVE", "Active Chain", ""), ("ALL", "All Hair Bones", "")],
        default="ALL",
    )

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        props = context.scene.novacap_autorig
        chains = discover_hair_chains(arm)
        if not chains:
            self.report({"WARNING"}, "No Hair_* bones found on rig.")
            return {"CANCELLED"}

        target_bones: List[str] = []
        if self.mode == "ACTIVE" and 0 <= props.hair_chains_index < len(props.hair_chains):
            cn = props.hair_chains[props.hair_chains_index].chain_name
            target_bones = list(chains.get(cn, []))
        if not target_bones:
            target_bones = [bn for blist in chains.values() for bn in blist]

        ensure_object_in_view_layer(context, arm)
        safe_object_mode(context)
        safe_deselect_all(context)
        arm.select_set(True)
        context.view_layer.objects.active = arm
        try:
            bpy.ops.object.mode_set(mode="POSE")
        except Exception:
            pass
        # Ensure Hair bone collection is visible
        if hasattr(arm.data, "collections"):
            hc = arm.data.collections.get("Hair")
            if hc is not None:
                hc.is_visible = True
        for pb in arm.pose.bones:
            if hasattr(pb, "select"):
                pb.select = False
            elif hasattr(pb.bone, "select"):
                pb.bone.select = False
        first_bone = None
        for bn in target_bones:
            pb = arm.pose.bones.get(bn)
            if pb is not None:
                if hasattr(pb, "select"):
                    pb.select = True
                elif hasattr(pb.bone, "select"):
                    pb.bone.select = True
                if first_bone is None:
                    first_bone = pb.bone
        if first_bone is not None:
            arm.data.bones.active = first_bone
        self.report({"INFO"}, f"Selected {len(target_bones)} hair bone(s) in Pose Mode.")
        return {"FINISHED"}


class NOVACAP_OT_hair_toggle_bones_vis(bpy.types.Operator):
    bl_idname = "novacap.hair_toggle_bones_vis"
    bl_label = "Show/Hide Hair Bones"
    bl_description = "Toggle visibility of the Hair bone collection on the active rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        if hasattr(arm.data, "collections"):
            hc = arm.data.collections.get("Hair")
            if hc is not None:
                hc.is_visible = not hc.is_visible
                state = "shown" if hc.is_visible else "hidden"
                self.report({"INFO"}, f"Hair bones {state}.")
                return {"FINISHED"}
        self.report({"WARNING"}, "No 'Hair' bone collection found on rig.")
        return {"CANCELLED"}


class NOVACAP_OT_hair_set_wind_preset(bpy.types.Operator):
    bl_idname = "novacap.hair_set_wind_preset"
    bl_label = "Set Wind Direction"
    bl_description = "Set hair wind breeze direction preset"
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(  # type: ignore
        items=[
            ("LEFT", "Left", "Breeze blowing toward character Left (+X)"),
            ("RIGHT", "Right", "Breeze blowing toward character Right (-X)"),
            ("BACK", "Back", "Front-to-back breeze (+Y, sweeps hair back)"),
            ("FRONT", "Front", "Back-to-front breeze (-Y, sweeps hair forward)"),
        ],
        default="BACK",
    )

    def execute(self, context):
        props = context.scene.novacap_autorig
        vec_map = {
            "LEFT": (1.0, 0.15, 0.0),
            "RIGHT": (-1.0, 0.15, 0.0),
            "BACK": (0.0, 1.0, 0.08),
            "FRONT": (0.0, -1.0, 0.05),
        }
        props.hair_wind_dir = vec_map.get(self.direction, (0.0, 1.0, 0.0))
        if props.hair_wind_strength < 0.05:
            props.hair_wind_strength = 0.35
        return {"FINISHED"}


class NOVACAP_OT_hair_modify_amplitude(bpy.types.Operator):
    bl_idname = "novacap.hair_modify_amplitude"
    bl_label = "Apply Motion Scale"
    bl_description = "Scale baked Hair_* rotation motion by Motion Scale (no re-sim required)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        props = context.scene.novacap_autorig
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        chains = _target_modification_chains(arm, props)
        n = modify_hair_fcurves_amplitude(arm, chains, float(props.hair_mod_amplitude), tip_taper=False)
        if n == 0:
            self.report({"WARNING"}, "No baked Hair_* keyframes found. Run Simulate & Bake Hair Physics first.")
            return {"CANCELLED"}
        msg = f"Scaled hair motion by {props.hair_mod_amplitude:.2f}× across {n} bone(s)."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_hair_modify_tip_whip(bpy.types.Operator):
    bl_idname = "novacap.hair_modify_tip_whip"
    bl_label = "Apply Tip Whip"
    bl_description = "Apply progressive root-to-tip rotation scaling along each Hair_* chain for livelier or calmer hair tips"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        props = context.scene.novacap_autorig
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        chains = _target_modification_chains(arm, props)
        n = modify_hair_fcurves_amplitude(arm, chains, float(props.hair_mod_tip_whip), tip_taper=True)
        if n == 0:
            self.report({"WARNING"}, "No baked Hair_* keyframes found. Run Simulate & Bake Hair Physics first.")
            return {"CANCELLED"}
        msg = f"Applied {props.hair_mod_tip_whip:.2f}× tip whip taper across {n} bone(s)."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_hair_modify_smooth(bpy.types.Operator):
    bl_idname = "novacap.hair_modify_smooth"
    bl_label = "Smooth Hair Curves"
    bl_description = "Smooth baked Hair_* quaternion F-Curves to remove high-frequency jitter"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        props = context.scene.novacap_autorig
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        chains = _target_modification_chains(arm, props)
        n = modify_hair_fcurves_smooth(arm, chains, int(props.hair_mod_smooth_passes))
        if n == 0:
            self.report({"WARNING"}, "No baked Hair_* keyframes found. Run Simulate & Bake Hair Physics first.")
            return {"CANCELLED"}
        msg = f"Smoothed hair curves ({props.hair_mod_smooth_passes} pass(es)) on {n} bone(s)."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_hair_modify_time_shift(bpy.types.Operator):
    bl_idname = "novacap.hair_modify_time_shift"
    bl_label = "Shift Follow-Through"
    bl_description = "Shift baked Hair_* keyframes forward (+) or backward (-) by the specified frame offset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        props = context.scene.novacap_autorig
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        delta = int(props.hair_mod_time_shift)
        if delta == 0:
            self.report({"INFO"}, "Time Shift is 0 frames (nothing shifted).")
            return {"CANCELLED"}
        chains = _target_modification_chains(arm, props)
        n = modify_hair_fcurves_time_shift(arm, chains, delta)
        if n == 0:
            self.report({"WARNING"}, "No baked Hair_* keyframes found. Run Simulate & Bake Hair Physics first.")
            return {"CANCELLED"}
        msg = f"Shifted hair keyframes by {delta:+d} frame(s) on {n} bone(s)."
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_hair_apply_mesh_modifiers(bpy.types.Operator):
    bl_idname = "novacap.hair_apply_mesh_modifiers"
    bl_label = "Apply Hair Mesh Modifiers"
    bl_description = "Apply or remove live Corrective Smooth (anti-pinch) & Volume Inflate modifiers on assigned hair meshes"
    bl_options = {"REGISTER", "UNDO"}

    remove: bpy.props.BoolProperty(default=False)  # type: ignore

    def execute(self, context):
        props = context.scene.novacap_autorig
        cnt, msg = apply_hair_mesh_modifiers(context, props, remove=bool(self.remove))
        if cnt == 0:
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        props.status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NOVACAP_OT_hair_reset_pose(bpy.types.Operator):
    bl_idname = "novacap.hair_reset_pose"
    bl_label = "Reset Hair Pose"
    bl_description = "Reset enabled Hair_* pose bones cleanly back to rest pose on the current frame"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_hair_rig(context)
        props = context.scene.novacap_autorig
        if arm is None:
            self.report({"WARNING"}, "No active Nova Cap Rig.")
            return {"CANCELLED"}
        chains = _target_modification_chains(arm, props)
        bones = [bn for blist in chains.values() for bn in blist]
        _reset_hair_bones_rest(arm, bones)
        self.report({"INFO"}, f"Reset {len(bones)} hair bone(s) to rest pose.")
        return {"FINISHED"}
