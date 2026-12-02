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

import json
import math
import time
from typing import Dict, Generator, List, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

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

    # Skull ellipsoid approximated by 2-point head capsule + lower Face/Jaw guard
    if "Head" in src:
        hh = _head("Head")
        ht = _tail("Head")
        capsules.append(("Skull", hh.lerp(ht, 0.34), hh.lerp(ht, 0.72), max(0.05, 0.40 * head_len + margin)))
    if "Jaw" in src:
        jh = _head("Jaw")
        jt = _tail("Jaw")
        capsules.append(("FaceJaw", jh.lerp(jt, 0.25), jt, max(0.032, 0.24 * head_len + margin * 0.5)))

    # Neck, Chest/Upper Back, Abdomen, Shoulders, Arms, ForeArms, Hands & Fingers!
    _add_cap("Neck", "Neck", None, 0.24 * head_len)
    if "Spine2" in src and "Spine3" in src:
        _add_cap("Chest", "Spine2", "Spine3", 0.62 * sh_half_w, use_tail=True)
    elif "Spine3" in src:
        _add_cap("Chest", "Spine3", None, 0.62 * sh_half_w)
    if "Spine" in src and "Spine1" in src:
        _add_cap("Abdomen", "Spine", "Spine1", 0.54 * sh_half_w, use_tail=True)

    for side in ("Left", "Right"):
        if f"{side}Shoulder" in src and f"{side}Arm" in src:
            capsules.append((f"{side}Shoulder", _head(f"{side}Shoulder"), _head(f"{side}Arm"), 0.27 * head_len + margin))
        if f"{side}Arm" in src:
            capsules.append((f"{side}UpperArm", _head(f"{side}Arm"), _tail(f"{side}Arm"), 0.22 * head_len + margin))
        if f"{side}ForeArm" in src:
            capsules.append((f"{side}ForeArm", _head(f"{side}ForeArm"), _tail(f"{side}ForeArm"), 0.17 * head_len + margin))
        if f"{side}Hand" in src:
            h_p0 = _head(f"{side}Hand")
            h_p1 = _tail(f"{side}Hand")
            capsules.append((f"{side}Hand", h_p0, h_p1, max(0.022, 0.15 * head_len + margin * 0.7)))
            # Aggregate finger-blade capsule (palm -> average finger tips) so fast hand sweeps push hair cleanly!
            ftips = [
                _tail(f"{side}Hand{fn}3")
                for fn in ("Index", "Middle", "Ring", "Pinky")
                if f"{side}Hand{fn}3" in src
            ]
            if ftips:
                f_avg = sum(ftips, Vector((0.0, 0.0, 0.0))) / float(len(ftips))
                capsules.append((f"{side}Fingers", h_p1, f_avg, max(0.018, 0.12 * head_len + margin * 0.5)))

    return capsules


def _build_body_surface_bvh(
    body_obj: Optional[bpy.types.Object],
    depsgraph,
    scene: bpy.types.Scene,
) -> Optional[Tuple[BVHTree, Matrix, Matrix, Matrix]]:
    """Build native C++ evaluated world-queryable BVHTree for the character's animated Face/Body/Hands."""
    if (
        body_obj is None
        or body_obj.type != "MESH"
        or body_obj.name not in scene.objects
        or body_obj.hide_viewport
    ):
        return None
    try:
        obj_eval = body_obj.evaluated_get(depsgraph)
        bvh = BVHTree.FromObject(obj_eval, depsgraph)
        mw = obj_eval.matrix_world.copy()
        mw_inv = mw.inverted()
        norm_m = mw.to_3x3().inverted().transposed()
        return (bvh, mw, mw_inv, norm_m)
    except Exception:
        return None


def _bvh_push_outside(
    p_w: Vector,
    bvh_pack: Tuple[BVHTree, Matrix, Matrix, Matrix],
    eff_margin: float,
    strict_inside_out: float = 0.0025,
) -> Tuple[Optional[Vector], Optional[Vector]]:
    """Test world point p_w against evaluated Body/Face/Hands BVH.

    Returns (projected_world_pos, unit_outward_normal) if penetrating or within eff_margin,
    else (None, None). Uses signed normal distance so points inside the face/body/hand
    are ALWAYS ejected cleanly outside!
    """
    bvh, mw, mw_inv, norm_m = bvh_pack
    p_l = mw_inv @ p_w
    loc_l, no_l, _idx, dist_l = bvh.find_nearest(p_l)
    if loc_l is None or no_l is None:
        return None, None
    # Quick coarse skip: only points within 6cm of the body mesh need world normal transform
    if dist_l is not None and dist_l > max(0.06, eff_margin * 2.5):
        return None, None
    loc_w = mw @ loc_l
    no_w = norm_m @ no_l
    if no_w.length < 1e-7:
        return None, None
    no_w.normalize()
    sd = (p_w - loc_w).dot(no_w)
    # If inside the skin (sd < 0), ALWAYS enforce at least strict_inside_out outside the surface!
    req_m = max(eff_margin, strict_inside_out) if sd < 0.0 else eff_margin
    if sd < req_m:
        # Guard against far-interior false hits (> 9cm deep -> likely opposite side of torso)
        if sd < -0.095:
            return None, None
        return p_w + no_w * (req_m - sd), no_w
    return None, None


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
# Primary Engine: Film-Grade Coupled XPBD Hair Physics Simulator + Baker
#   (Pre-Roll + Anisotropic Air Drag + Face/Body/Hands BVH + Hair Self-Collision + Cohesion)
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

    # Read optional per-chain metadata (clump radius, painted mobility, is_bang) from Studio Hair Wizard
    chain_meta_raw: Dict[str, dict] = {}
    try:
        ms = str(arm_obj.get("novacap_hair_meta_json", "") or "")
        if ms:
            chain_meta_raw = json.loads(ms)
    except Exception:
        chain_meta_raw = {}

    f0, f1 = _resolve_sim_frame_range(scene, props, frame_start, frame_end)
    n_frames = max(1, f1 - f0 + 1)
    fps = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
    dt_frame = 1.0 / max(1.0, fps)
    substeps = max(1, min(12, int(props.hair_substeps)))
    dt_sub = dt_frame / substeps

    gravity_scale = float(props.hair_gravity)
    stiffness = float(props.hair_stiffness)
    damping = float(props.hair_damping)
    wind_strength = float(props.hair_wind_strength)
    wind_turb = float(getattr(props, "hair_wind_turbulence", 0.40))
    root_pin = float(getattr(props, "hair_root_pin", 1.0))
    max_bend_main_deg = float(getattr(props, "hair_max_bend_deg", 74.0))
    max_bend_bangs_deg = float(getattr(props, "hair_bangs_bend_deg", 40.0))

    preroll = max(0, min(60, int(getattr(props, "hair_preroll_frames", 18))))
    use_coll = bool(props.hair_body_collision)
    coll_margin = float(props.hair_collision_margin)
    use_bvh = use_coll and bool(getattr(props, "hair_mesh_surface_collision", True))
    use_self_coll = bool(getattr(props, "hair_self_collision", True)) and len(chains) >= 2
    base_strand_r = max(0.002, float(getattr(props, "hair_self_collision_radius", 0.012)))
    cohesion_str = max(0.0, min(1.0, float(getattr(props, "hair_cohesion", 0.32)))) if len(chains) >= 2 else 0.0
    air_drag_aniso = max(0.0, min(1.0, float(getattr(props, "hair_air_drag_aniso", 0.45))))
    twist_coupling = max(0.0, min(1.0, float(getattr(props, "hair_twist_coupling", 0.35))))

    wind_dir = Vector(props.hair_wind_dir)
    if wind_dir.length > 1e-4:
        wind_dir.normalize()
    else:
        wind_dir = Vector((1.0, 0.0, 0.0))

    body_obj = props.body_mesh if (use_bvh and props.body_mesh and props.body_mesh.name in scene.objects) else None
    # Collect enabled cloth garments too so long hair slides cleanly over dresses, jackets & capes!
    cloth_collider_objs: List[bpy.types.Object] = []
    if use_bvh:
        for cit in getattr(props, "cloth_meshes", ()):
            co = getattr(cit, "obj", None)
            if getattr(cit, "enabled", True) and co is not None and co.type == "MESH" and co.name in scene.objects and co != body_obj:
                cloth_collider_objs.append(co)

    all_hair_bones = [bn for blist in chains.values() for bn in blist]
    _clear_hair_fcurves(arm_obj, all_hair_bones)
    _reset_hair_bones_rest(arm_obj, all_hair_bones)

    head_rest_m = arm_obj.data.bones["Head"].matrix_local.copy()
    head_rest_inv = head_rest_m.inverted()
    amw = arm_obj.matrix_world

    # Scale-invariant physics factor (1.0 for 1.65m human; ~0.55 for 0.90m stylized Pixar character!)
    char_scale = 1.0
    if body_obj is not None:
        _bm0, _bm1 = (
            Vector((min(c[0] for c in body_obj.bound_box), min(c[1] for c in body_obj.bound_box), min(c[2] for c in body_obj.bound_box))),
            Vector((max(c[0] for c in body_obj.bound_box), max(c[1] for c in body_obj.bound_box), max(c[2] for c in body_obj.bound_box))),
        )
        _body_h = abs((body_obj.matrix_world @ _bm1).z - (body_obj.matrix_world @ _bm0).z)
        if _body_h > 0.20:
            char_scale = max(0.45, min(2.0, _body_h / 1.65))
    elif "Head" in arm_obj.data.bones:
        _hl = (amw @ arm_obj.data.bones["Head"].tail_local - amw @ arm_obj.data.bones["Head"].head_local).length
        if _hl > 0.04:
            char_scale = max(0.45, min(2.0, _hl / 0.22))

    eff_coll_margin = coll_margin * char_scale
    rest_caps = _extract_body_capsules(arm_obj, eff_coll_margin, use_rest=True) if use_coll else []

    # Temporarily disable high-level SUBSURF on body_obj during BVH sampling for blazing C++ speed!
    saved_subsurf: List[Tuple[bpy.types.Modifier, bool]] = []
    orig_frame = scene.frame_current
    prev_pose_pos = arm_obj.data.pose_position
    completed = False

    try:
        if body_obj is not None:
            for m in body_obj.modifiers:
                if m.type == "SUBSURF" and m.show_viewport:
                    saved_subsurf.append((m, True))
                    m.show_viewport = False

        # Compute exact rest-pose Body/Face/Hands BVH clearance (keeps bangs close to forehead without exploding!)
        rest_bvh_pack = None
        if body_obj is not None:
            arm_obj.data.pose_position = "REST"
            context.view_layer.update()
            rest_bvh_pack = _build_body_surface_bvh(body_obj, context.evaluated_depsgraph_get(), scene)
            arm_obj.data.pose_position = prev_pose_pos
            context.view_layer.update()

        chain_list: List[dict] = []
        for c_idx, (cname, blist) in enumerate(chains.items()):
            cm = chain_meta_raw.get(cname, {})
            is_bang = bool(cm.get("is_bang", "bang" in cname.lower() or "fringe" in cname.lower()))
            _, c_stiff_m, c_grav_m = overrides.get(cname, (True, 1.0, 1.0))
            strand_r = max(0.003 * char_scale, min(0.040 * char_scale, (0.5 * base_strand_r + 0.5 * float(cm.get("radius", base_strand_r))) * char_scale))
            mob_avg = max(0.25, min(1.0, float(cm.get("mobility", 0.85))))

            rest_nodes_h: List[Vector] = []
            rest_nodes_w: List[Vector] = []
            seg_lens: List[float] = []
            rest_rel_mats: List[Matrix] = []
            node_cap_clearances: List[Dict[str, float]] = []
            node_bvh_clearances: List[float] = []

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
                rest_nodes_w.append(rest_w)
                clr: Dict[str, float] = {}
                for tag, ca, cb, crad in rest_caps:
                    d_rest, _ = _point_to_capsule_dist(rest_w, ca, cb)
                    # Arms/Hands/Fingers always keep full collision radius (hair doesn't rest inside hands!)
                    if "Hand" in tag or "Finger" in tag or "ForeArm" in tag:
                        clr[tag] = crad
                    else:
                        clr[tag] = min(crad, max(0.0, d_rest - 0.0025 * char_scale))
                node_cap_clearances.append(clr)

                bvh_clr = eff_coll_margin
                if rest_bvh_pack is not None:
                    bvh_r, mw_r, mw_inv_r, nm_r = rest_bvh_pack
                    loc_l, no_l, _idx, _dl = bvh_r.find_nearest(mw_inv_r @ rest_w)
                    if loc_l is not None and no_l is not None:
                        loc_w = mw_r @ loc_l
                        no_w = (nm_r @ no_l).normalized()
                        sd_rest = (rest_w - loc_w).dot(no_w)
                        bvh_clr = min(eff_coll_margin, max(0.0025 * char_scale, sd_rest - 0.0012 * char_scale))
                node_bvh_clearances.append(bvh_clr)

            # Subtle natural layered-mass variation across chains so adjacent strands stagger organically
            # without tearing continuous hair curtains apart
            mass_factor = 0.90 + 0.20 * ((c_idx % 5) / 4.0)
            # Per-segment relative bend limit: real silky hair curves gracefully across all segments
            # (e.g. 6 segs x 28 deg = 168 deg full sweep!) without sharp 115-deg coat-hanger kinks!
            n_seg_c = max(1, len(blist))
            max_total_rad = math.radians(max_bend_bangs_deg if is_bang else max_bend_main_deg)
            per_joint_deg = min(22.0 if is_bang else 30.0, max(14.0, (max_bend_bangs_deg if is_bang else max_bend_main_deg) * 0.45))
            per_joint_rad = math.radians(per_joint_deg)

            chain_list.append({
                "name": cname,
                "bones": blist,
                "is_bang": is_bang,
                "stiff_mult": c_stiff_m * (1.25 - 0.35 * mob_avg),
                "grav_mult": c_grav_m,
                "radius": strand_r,
                "mass_factor": mass_factor,
                "phase": c_idx * 1.37,
                "rest_h": rest_nodes_h,
                "rest_w": rest_nodes_w,
                "seg_lens": seg_lens,
                "rest_rel": rest_rel_mats,
                "cap_clr": node_cap_clearances,
                "bvh_clr": node_bvh_clearances,
                "max_bend_rad": max_total_rad,
                "cos_max_bend": math.cos(max_total_rad),
                "per_joint_rad": per_joint_rad,
                "cos_per_joint": math.cos(per_joint_rad),
                "sim_pos": [],
            })

        # Precompute Vellum-style bilateral sheet-wave cohesion links between nearby sibling chains at rest!
        # Also record exact rest-pair minimum distances so self-collision NEVER explodes tight strands apart on frame 1!
        cohesion_links: List[Tuple[int, int, int, int, float, float]] = []
        pair_rest_dist: Dict[Tuple[int, int, int, int], float] = {}
        if len(chain_list) >= 2:
            for ci in range(len(chain_list)):
                cd_i = chain_list[ci]
                n_i = len(cd_i["rest_w"])
                for ni in range(1, n_i):
                    pi = cd_i["rest_w"][ni]
                    tip_f = ni / max(1, n_i - 1)
                    # Find up to 2 nearest sibling chains at matching normalized depth (left & right curtain neighbors!)
                    nbrs: List[Tuple[float, int, int]] = []
                    for cj in range(len(chain_list)):
                        if cj == ci:
                            continue
                        cd_j = chain_list[cj]
                        if cd_i["is_bang"] != cd_j["is_bang"]:
                            continue
                        n_j = len(cd_j["rest_w"])
                        nj = max(1, min(n_j - 1, int(round(tip_f * (n_j - 1)))))
                        d0 = (pi - cd_j["rest_w"][nj]).length
                        if d0 <= 0.085 * char_scale:
                            key = (ci, ni, cj, nj) if ci < cj else (cj, nj, ci, ni)
                            pair_rest_dist[key] = d0
                            if d0 >= 0.002 * char_scale:
                                nbrs.append((d0, cj, nj))
                    if cohesion_str > 1e-3:
                        nbrs.sort(key=lambda x: x[0])
                        for d0, cj, nj in nbrs[:2]:
                            if ci < cj or all(not (a == cj and b == nj and c == ci and d == ni) for a, b, c, d, _, _ in cohesion_links[-6:]):
                                # Strong silky root/mid sheet cohesion -> zero curtain tearing; airy tips!
                                w_coh = cohesion_str * (0.68 * (1.0 - 0.52 * tip_f))
                                if w_coh > 1e-4:
                                    cohesion_links.append((ci, ni, cj, nj, d0, w_coh))

        # --- Pass 1 (0% -> 38%): Sample Head, Full Body/Hands Capsules & Animated Body+Cloth BVHs ---
        head_mws: List[Matrix] = []
        frame_caps: List[List[Tuple[str, Vector, Vector, float]]] = []
        frame_bvhs: List[Optional[Tuple[BVHTree, Matrix, Matrix, Matrix]]] = []
        frame_cloth_bvhs: List[List[Tuple[BVHTree, Matrix, Matrix, Matrix]]] = []

        for fi, f in enumerate(range(f0, f1 + 1)):
            scene.frame_set(f)
            context.view_layer.update()
            cur_amw = arm_obj.matrix_world.copy()
            head_mws.append(cur_amw @ arm_obj.pose.bones["Head"].matrix.copy())
            if use_coll:
                frame_caps.append(_extract_body_capsules(arm_obj, eff_coll_margin, use_rest=False))
                deps_f = context.evaluated_depsgraph_get()
                if body_obj is not None:
                    frame_bvhs.append(_build_body_surface_bvh(body_obj, deps_f, scene))
                else:
                    frame_bvhs.append(None)
                c_bvhs: List[Tuple[BVHTree, Matrix, Matrix, Matrix]] = []
                for c_obj in cloth_collider_objs:
                    cb_pack = _build_body_surface_bvh(c_obj, deps_f, scene)
                    if cb_pack is not None:
                        c_bvhs.append(cb_pack)
                frame_cloth_bvhs.append(c_bvhs)
            else:
                frame_caps.append([])
                frame_bvhs.append(None)
                frame_cloth_bvhs.append([])
            pct = 38.0 * ((fi + 1) / float(n_frames))
            stage_lbl = "Sampling Body/Cloth/Hands BVH" if body_obj is not None else "Sampling Head & Body"
            yield pct, f"{stage_lbl} ({fi + 1}/{n_frames})", fi + 1, n_frames

        # --- Pass 2 (38% -> 78%): Coupled Multi-Strand XPBD Simulation (With Pre-Roll!) ---
        drag_per_sub = 1.0 - math.exp(-damping * 14.0 * dt_sub)
        drag_per_sub = max(0.005, min(0.55, drag_per_sub))
        max_r_cell = max((cd["radius"] for cd in chain_list), default=base_strand_r)
        cell_size = max(0.015, max_r_cell * 2.4)
        inv_cell = 1.0 / cell_size

        # Initialize all chain particles cleanly at frame 0 rest-in-head-frame
        p_cur_all: List[List[Vector]] = []
        p_prev_all: List[List[Vector]] = []
        for cd in chain_list:
            pts0 = [head_mws[0] @ rh for rh in cd["rest_h"]]
            p_cur_all.append(pts0)
            p_prev_all.append([p.copy() for p in pts0])
            cd["sim_pos"] = []

        total_sim_frames = preroll + n_frames
        for step_idx in range(total_sim_frames):
            is_preroll = step_idx < preroll
            fi = 0 if is_preroll else (step_idx - preroll)
            fi_prev = max(0, fi - 1) if not is_preroll else 0

            h_prev = head_mws[fi_prev]
            h_curr = head_mws[fi]
            caps_prev = frame_caps[fi_prev]
            caps_curr = frame_caps[fi]
            bvh_pack = frame_bvhs[fi]
            cloth_bvhs = frame_cloth_bvhs[fi]
            t_sec = fi * dt_frame

            # Smooth gravity ramp during pre-roll so hair settles gently with zero bounce pop
            pre_grav_mult = min(1.0, 0.25 + 0.75 * ((step_idx + 1) / max(1, preroll * 0.6))) if is_preroll else 1.0

            # Pair prev & curr capsules by index for fast substep interpolation (catches fast hands!)
            can_interp_caps = (len(caps_prev) == len(caps_curr) and len(caps_curr) > 0)

            for sub in range(substeps):
                alpha = (sub + 1) / float(substeps)
                loc_h = h_prev.translation.lerp(h_curr.translation, alpha)
                quat_h = h_prev.to_quaternion().slerp(h_curr.to_quaternion(), alpha)
                h_sub = Matrix.Translation(loc_h) @ quat_h.to_matrix().to_4x4()

                # Interpolated capsules at this substep (prevents fast hands/arms from tunneling!)
                if can_interp_caps:
                    caps_sub = [
                        (
                            caps_curr[k][0],
                            caps_prev[k][1].lerp(caps_curr[k][1], alpha),
                            caps_prev[k][2].lerp(caps_curr[k][2], alpha),
                            caps_curr[k][3],
                        )
                        for k in range(len(caps_curr))
                    ]
                else:
                    caps_sub = caps_curr

                # 2a. Integrate Verlet + Anisotropic Air Drag + Wind + Goal Stiffness across ALL chains
                targets_all: List[List[Vector]] = []
                for ci, cd in enumerate(chain_list):
                    rest_h = cd["rest_h"]
                    p_cur = p_cur_all[ci]
                    p_prev = p_prev_all[ci]
                    is_bang = cd["is_bang"]
                    c_stiff = max(0.02, min(0.98, stiffness * cd["stiff_mult"]))
                    c_grav = gravity_scale * cd["grav_mult"] * pre_grav_mult
                    phase = cd["phase"]
                    mf = cd["mass_factor"]
                    n_nodes = len(rest_h)

                    targets = [h_sub @ rh for rh in rest_h]
                    targets_all.append(targets)
                    p_cur[0] = targets[0].copy()
                    p_prev[0] = targets[0].copy()

                    grav_vec = Vector((0.0, 0.0, -9.81 * char_scale * c_grav * (0.35 if is_bang else 1.0)))

                    for ni in range(1, n_nodes):
                        raw_vel = p_cur[ni] - p_prev[ni]
                        # Anisotropic Air Drag: perpendicular motion gets silky drag; lengthwise flows freely!
                        if air_drag_aniso > 1e-3 and raw_vel.length_squared > 1e-10:
                            tang = p_cur[ni] - p_cur[ni - 1]
                            if tang.length_squared > 1e-10:
                                tang.normalize()
                                v_par = tang * raw_vel.dot(tang)
                                v_perp = raw_vel - v_par
                                d_par = drag_per_sub * (1.0 - 0.45 * air_drag_aniso)
                                d_perp = min(0.75, drag_per_sub * (1.0 + 1.85 * air_drag_aniso / mf))
                                vel = v_par * (1.0 - d_par) + v_perp * (1.0 - d_perp)
                            else:
                                vel = raw_vel * (1.0 - drag_per_sub)
                        else:
                            vel = raw_vel * (1.0 - drag_per_sub)

                        max_vel = 0.25 * char_scale
                        if vel.length > max_vel:
                            vel = vel.normalized() * max_vel
                        p_prev[ni] = p_cur[ni].copy()

                        acc = grav_vec.copy()
                        if wind_strength > 1e-4 and not is_preroll:
                            osc = math.sin((t_sec + sub * dt_sub) * 2.9 + ni * 0.55 + phase) * math.cos(
                                (t_sec + sub * dt_sub) * 1.4 + phase * 0.7
                            )
                            gust = max(0.0, 1.0 - 0.4 * wind_turb + wind_turb * osc)
                            acc += wind_dir * (wind_strength * 4.5 * char_scale * gust * (0.45 if is_bang else (1.0 / mf)))

                        p_cur[ni] = p_cur[ni] + vel + acc * (dt_sub * dt_sub)

                        tip_frac = ni / max(1, n_nodes - 1)
                        # Film-grade quadratic root-to-tip release: crown/parting stays sculpted, tips flow & drape naturally!
                        root_boost = 1.0 + (root_pin - 1.0) * ((1.0 - tip_frac) ** 1.5)
                        shape_curve = 1.15 * ((1.0 - 0.78 * tip_frac) ** 1.35)
                        k_base = c_stiff * (0.30 if is_bang else 0.16) * shape_curve * max(0.2, root_boost)
                        k_sub = 1.0 - math.pow(max(0.01, 1.0 - min(0.95, k_base)), 1.0 / max(1.0, substeps * 0.5))
                        p_cur[ni] = p_cur[ni].lerp(targets[ni], min(0.88, k_sub))

                # 2b. Coupled XPBD Constraint Projection (4 iterations: Length + Bend + Cohesion + Self-Coll + Face/Body/Hands!)
                n_iters = 4 if (use_self_coll or bvh_pack is not None) else 3
                for it in range(n_iters):
                    # (i) Neighbor Strand Bilateral Sheet-Wave Cohesion (prevents curtain tearing & collapse!)
                    if cohesion_links and it < n_iters - 1:
                        for ci, ni, cj, nj, d0, w_coh in cohesion_links:
                            pa = p_cur_all[ci][ni]
                            pb = p_cur_all[cj][nj]
                            diff = pb - pa
                            dist = diff.length
                            if dist > d0 + 1e-4 and dist < 0.30 * char_scale:
                                corr = diff * (((dist - d0) / dist) * (0.5 * w_coh))
                                p_cur_all[ci][ni] = pa + corr
                                p_cur_all[cj][nj] = pb - corr
                            elif dist > 1e-5 and dist < d0 * 0.80:
                                corr = diff * (((dist - d0 * 0.80) / dist) * (0.22 * w_coh))
                                p_cur_all[ci][ni] = pa + corr
                                p_cur_all[cj][nj] = pb - corr

                    # (ii) Hair-to-Hair Self-Collision via Spatial Hash Grid (Zero inter-strand collapse!)
                    if use_self_coll:
                        grid: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
                        for ci, cd in enumerate(chain_list):
                            p_cur = p_cur_all[ci]
                            for ni in range(1, len(p_cur)):
                                pt = p_cur[ni]
                                gx = int(math.floor(pt.x * inv_cell))
                                gy = int(math.floor(pt.y * inv_cell))
                                gz = int(math.floor(pt.z * inv_cell))
                                grid.setdefault((gx, gy, gz), []).append((ci, ni))

                        for (gx, gy, gz), bucket in grid.items():
                            # Check current cell + forward half-neighborhood to test every pair once
                            for dx in (-1, 0, 1):
                                for dy in (-1, 0, 1):
                                    for dz in (-1, 0, 1):
                                        if (dx, dy, dz) < (0, 0, 0):
                                            continue
                                        other_b = grid.get((gx + dx, gy + dy, gz + dz))
                                        if not other_b:
                                            continue
                                        same_cell = (dx == 0 and dy == 0 and dz == 0)
                                        for bi_i, (ci, ni) in enumerate(bucket):
                                            start_j = (bi_i + 1) if same_cell else 0
                                            ri = chain_list[ci]["radius"]
                                            pi = p_cur_all[ci][ni]
                                            for bj_i in range(start_j, len(other_b)):
                                                cj, nj = other_b[bj_i]
                                                if ci == cj:
                                                    continue
                                                min_d = ri + chain_list[cj]["radius"]
                                                pk = (ci, ni, cj, nj) if ci < cj else (cj, nj, ci, ni)
                                                d_rest_pair = pair_rest_dist.get(pk)
                                                if d_rest_pair is not None:
                                                    min_d = min(min_d, d_rest_pair * 0.86)
                                                pj = p_cur_all[cj][nj]
                                                dv = pi - pj
                                                d2 = dv.length_squared
                                                if d2 < min_d * min_d:
                                                    d = math.sqrt(d2)
                                                    if d < 1e-6:
                                                        nrm = Vector((1.0, 0.0, 0.0))
                                                    else:
                                                        nrm = dv / d
                                                    # Ramp self-collision smoothly from roots (0.0) -> mid/tips (1.0)
                                                    # so crown roots stay silky & cohesive without fighting!
                                                    tf_i = ni / max(1, len(p_cur_all[ci]) - 1)
                                                    tf_j = nj / max(1, len(p_cur_all[cj]) - 1)
                                                    sc_ramp = min(1.0, max(0.0, (min(tf_i, tf_j) - 0.18) / 0.35))
                                                    if sc_ramp <= 1e-3:
                                                        continue
                                                    push = 0.36 * sc_ramp * (min_d - d)
                                                    pi = pi + nrm * push
                                                    p_cur_all[ci][ni] = pi
                                                    p_cur_all[cj][nj] = pj - nrm * push

                    # (iii) Length Lock + Bend Cone + Dual-Shield Face/Body/Hands Collision!
                    do_bvh_this_iter = (bvh_pack is not None) and (it == 0 or it == n_iters - 1)
                    for ci, cd in enumerate(chain_list):
                        p_cur = p_cur_all[ci]
                        p_prev = p_prev_all[ci]
                        targets = targets_all[ci]
                        seg_lens = cd["seg_lens"]
                        cap_clr = cd["cap_clr"]
                        bvh_clr = cd["bvh_clr"]
                        cos_mb = cd["cos_max_bend"]
                        mb_rad = cd["max_bend_rad"]
                        cos_pj = cd["cos_per_joint"]
                        pj_rad = cd["per_joint_rad"]
                        n_nodes = len(p_cur)

                        p_cur[0] = targets[0].copy()
                        prev_d_u = None
                        for ni in range(1, n_nodes):
                            seg_v = p_cur[ni] - p_cur[ni - 1]
                            if seg_v.length < 1e-6:
                                seg_v = targets[ni] - targets[ni - 1]
                            d_u = seg_v.normalized()

                            # 1. Global rest-cone guard + Progressive Scalp-Root Bend Guard!
                            # Real hair hugs the scalp at Bone 01 (max ~15 deg), transitions smoothly at Bone 02 (~24 deg),
                            # and flows with dramatic silky freedom through mid-to-tips (Bone 03..06)!
                            rest_u = (targets[ni] - targets[ni - 1]).normalized()
                            if ni == 1:
                                seg_mb = min(mb_rad, math.radians(12.0 if cd["is_bang"] else 16.0))
                                seg_cos_mb = math.cos(seg_mb)
                            elif ni == 2:
                                seg_mb = min(mb_rad, math.radians(24.0 if cd["is_bang"] else 34.0))
                                seg_cos_mb = math.cos(seg_mb)
                            else:
                                seg_mb = mb_rad
                                seg_cos_mb = cos_mb
                            dot_v = max(-1.0, min(1.0, d_u.dot(rest_u)))
                            if dot_v < seg_cos_mb:
                                axis = rest_u.cross(d_u)
                                if axis.length > 1e-6:
                                    d_u = (Quaternion(axis.normalized(), seg_mb) @ rest_u).normalized()

                            # 2. Smooth Per-Joint Relative Curvature Limit (prevents accordion zig-zags!)
                            if prev_d_u is not None:
                                # Preserve natural rest bend between parent segment and this segment
                                rest_prev_u = (targets[ni - 1] - targets[ni - 2]).normalized()
                                q_rest_turn = rest_prev_u.rotation_difference(rest_u)
                                expected_u = (q_rest_turn @ prev_d_u).normalized()
                                loc_pj = min(pj_rad, math.radians(18.0 if cd["is_bang"] else 22.0)) if ni == 2 else pj_rad
                                loc_cos_pj = math.cos(loc_pj)
                                dot_j = max(-1.0, min(1.0, d_u.dot(expected_u)))
                                if dot_j < loc_cos_pj:
                                    ax_j = expected_u.cross(d_u)
                                    if ax_j.length > 1e-6:
                                        d_u = (Quaternion(ax_j.normalized(), loc_pj) @ expected_u).normalized()
                                # Gentle Cosserat bending elasticity toward smooth spline continuity
                                d_u = d_u.lerp(expected_u, 0.18).normalized()

                            p_cur[ni] = p_cur[ni - 1] + d_u * seg_lens[ni - 1]
                            prev_d_u = d_u
                            collided_normal = None

                            # Fast Interpolated Capsules (Head/Face/Neck/Chest/Shoulders/Arms/Hands/Fingers)
                            if caps_sub:
                                for tag, ca, cb, crad in caps_sub:
                                    eff_r = cap_clr[ni].get(tag, crad)
                                    if eff_r <= 0.002:
                                        continue
                                    # Check endpoint AND segment midpoint so middle of bone can't slice through nose/hand!
                                    d_c, n_c = _point_to_capsule_dist(p_cur[ni], ca, cb)
                                    if d_c < eff_r:
                                        p_cur[ni] = p_cur[ni] + n_c * (eff_r - d_c)
                                        collided_normal = n_c
                                    mid_p = 0.5 * (p_cur[ni - 1] + p_cur[ni])
                                    d_m, n_m = _point_to_capsule_dist(mid_p, ca, cb)
                                    if d_m < eff_r * 0.92:
                                        p_cur[ni] = p_cur[ni] + n_m * ((eff_r * 0.92 - d_m) * 1.15)
                                        collided_normal = n_m

                            # Exact Evaluated Body/Face/Hands & Outfit Surface BVH (Zero Face/Shoulder/Dress Clip!)
                            if do_bvh_this_iter:
                                eff_m = bvh_clr[ni]
                                strict_out = max(0.0025, 0.0035 * char_scale)
                                pushed, hit_n = _bvh_push_outside(p_cur[ni], bvh_pack, eff_m, strict_inside_out=strict_out)
                                if pushed is not None:
                                    p_cur[ni] = pushed
                                    collided_normal = hit_n
                                # Mid-segment surface check
                                mid_p = 0.5 * (p_cur[ni - 1] + p_cur[ni])
                                pushed_m, hit_nm = _bvh_push_outside(mid_p, bvh_pack, eff_m * 0.85, strict_inside_out=strict_out)
                                if pushed_m is not None:
                                    p_cur[ni] = p_cur[ni] + (pushed_m - mid_p) * 1.15
                                    collided_normal = hit_nm
                                # Also slide long hair over active animated cloth garments (dresses/jackets/capes!)
                                for cb_pack in cloth_bvhs:
                                    pushed_c, hit_nc = _bvh_push_outside(p_cur[ni], cb_pack, max(0.002, eff_m * 0.65), strict_inside_out=strict_out * 0.8)
                                    if pushed_c is not None:
                                        p_cur[ni] = pushed_c
                                        collided_normal = hit_nc

                            if collided_normal is not None:
                                # Re-enforce bone length while keeping node cleanly outside the collision surface!
                                seg_l = seg_lens[ni - 1]
                                sv2 = p_cur[ni] - p_cur[ni - 1]
                                if sv2.length > 1e-6:
                                    cand = p_cur[ni - 1] + sv2.normalized() * seg_l
                                    if do_bvh_this_iter and bvh_pack is not None:
                                        p_chk, n_chk = _bvh_push_outside(cand, bvh_pack, bvh_clr[ni])
                                        if p_chk is not None and n_chk is not None:
                                            # Slide tangentially along skin surface at exact bone length seg_l!
                                            rel_v = p_chk - p_cur[ni - 1]
                                            h_n = rel_v.dot(n_chk)
                                            t_vec = rel_v - n_chk * h_n
                                            rem2 = seg_l * seg_l - h_n * h_n
                                            if rem2 > 1e-6 and t_vec.length > 1e-6:
                                                cand = p_cur[ni - 1] + n_chk * h_n + t_vec.normalized() * math.sqrt(rem2)
                                            else:
                                                cand = p_chk
                                    p_cur[ni] = cand
                                # Update prev_d_u after collision slide so next segment follows smoothly!
                                sv_after = p_cur[ni] - p_cur[ni - 1]
                                if sv_after.length > 1e-6:
                                    prev_d_u = sv_after.normalized()
                                # Gentle tangential sliding friction on skin/shoulders/hands (prevents jitter!)
                                dv_slide = p_cur[ni] - p_prev[ni]
                                vn = collided_normal * dv_slide.dot(collided_normal)
                                vt = dv_slide - vn
                                p_prev[ni] = p_cur[ni] - (vn + vt * 0.72)

            if not is_preroll:
                # Final strict per-frame outside-skin check + smooth curvature polish before recording!
                for ci, cd in enumerate(chain_list):
                    p_cur = p_cur_all[ci]
                    seg_lens = cd["seg_lens"]
                    bvh_clr = cd["bvh_clr"]
                    cos_pj = cd["cos_per_joint"]
                    pj_rad = cd["per_joint_rad"]
                    if bvh_pack is not None:
                        for ni in range(1, len(p_cur)):
                            pushed, hit_n = _bvh_push_outside(p_cur[ni], bvh_pack, bvh_clr[ni])
                            if pushed is not None and hit_n is not None:
                                seg_l = seg_lens[ni - 1]
                                rel_v = pushed - p_cur[ni - 1]
                                h_n = rel_v.dot(hit_n)
                                t_vec = rel_v - hit_n * h_n
                                rem2 = seg_l * seg_l - h_n * h_n
                                if rem2 > 1e-6 and t_vec.length > 1e-6:
                                    p_cur[ni] = p_cur[ni - 1] + hit_n * h_n + t_vec.normalized() * math.sqrt(rem2)
                                else:
                                    p_cur[ni] = pushed
                    # Gentle curvature clamp pass so BVH push NEVER creates a sharp kink or scalp lift!
                    if len(p_cur) >= 2:
                        rest_u0 = (h_curr @ cd["rest_h"][1] - h_curr @ cd["rest_h"][0]).normalized()
                        sv0 = p_cur[1] - p_cur[0]
                        if sv0.length > 1e-6:
                            du0 = sv0.normalized()
                            max_r0 = math.radians(13.0 if cd["is_bang"] else 17.0)
                            if du0.dot(rest_u0) < math.cos(max_r0):
                                ax0 = rest_u0.cross(du0)
                                if ax0.length > 1e-6:
                                    du0 = (Quaternion(ax0.normalized(), max_r0) @ rest_u0).normalized()
                                    p_cur[1] = p_cur[0] + du0 * seg_lens[0]
                        prev_u = (p_cur[1] - p_cur[0]).normalized()
                        for ni in range(2, len(p_cur)):
                            sv = p_cur[ni] - p_cur[ni - 1]
                            if sv.length < 1e-6:
                                continue
                            du = sv.normalized()
                            if du.dot(prev_u) < cos_pj:
                                ax = prev_u.cross(du)
                                if ax.length > 1e-6:
                                    du = (Quaternion(ax.normalized(), pj_rad) @ prev_u).normalized()
                                    p_cur[ni] = p_cur[ni - 1] + du * seg_lens[ni - 1]
                            prev_u = (p_cur[ni] - p_cur[ni - 1]).normalized()
                    cd["sim_pos"].append([p.copy() for p in p_cur])

            pct = 38.0 + 40.0 * ((step_idx + 1) / float(max(1, total_sim_frames)))
            if is_preroll:
                yield pct, f"Pre-Roll Settling ({step_idx + 1}/{preroll})", step_idx + 1, total_sim_frames
            else:
                yield pct, f"Simulating {len(chain_list)} Strand(s) ({fi + 1}/{n_frames})", fi + 1, n_frames

        # --- Pass 3 (78% -> 100%): Convert Simulated Positions -> Pose Quaternions (+ Natural Twist) & Bake ---
        for fi in range(n_frames):
            f = f0 + fi
            head_w = head_mws[fi]

            for cd in chain_list:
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

                        # Progressive per-bone rotation guard: scalp root hugs skull (<=18 deg),
                        # mid & tips flow with silky full amplitude (<=36 deg/joint -> 150+ deg full sweep!)
                        if bi == 0:
                            max_seg_q = math.radians(14.0 if cd["is_bang"] else 18.0)
                        elif bi == 1:
                            max_seg_q = math.radians(20.0 if cd["is_bang"] else 26.0)
                        else:
                            max_seg_q = math.radians(26.0 if cd["is_bang"] else 36.0)
                        if q_local.angle > max_seg_q and q_local.axis.length > 1e-6:
                            q_local = Quaternion(q_local.axis.normalized(), max_seg_q)

                        # Subtle axial twist coupling: gentle roll around bone +Y (capped at +-10 deg -> zero candy-wrapper!)
                        if twist_coupling > 1e-3:
                            local_sim_dir = (base_rot.inverted() @ sim_dir_w).normalized()
                            lat_x = max(-1.0, min(1.0, float(local_sim_dir.x)))
                            twist_rad = max(-0.17, min(0.17, lat_x * 0.20 * twist_coupling))
                            if abs(twist_rad) > 1e-4:
                                q_local = q_local @ Quaternion(Vector((0.0, 1.0, 0.0)), twist_rad)
                                q_local.normalize()
                    else:
                        q_local = Quaternion((1.0, 0.0, 0.0, 0.0))

                    pb.rotation_mode = "QUATERNION"
                    pb.rotation_quaternion = q_local
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

                    parent_w = base_w @ q_local.to_matrix().to_4x4()

            pct = 78.0 + 22.0 * ((fi + 1) / float(n_frames))
            yield pct, f"Baking Keyframes ({fi + 1}/{n_frames})", fi + 1, n_frames

        completed = True
    finally:
        for mod_s, prev_vis in saved_subsurf:
            try:
                mod_s.show_viewport = prev_vis
            except Exception:
                pass
        try:
            arm_obj.data.pose_position = prev_pose_pos
        except Exception:
            pass
        if not completed:
            # Cancelled mid-bake: purge partial half-baked F-Curves and restore clean rest pose!
            _clear_hair_fcurves(arm_obj, all_hair_bones)
            _reset_hair_bones_rest(arm_obj, all_hair_bones)
        scene.frame_set(orig_frame)
        context.view_layer.update()

    feats = []
    if body_obj is not None:
        feats.append("Face/Body/Hands BVH")
    if use_self_coll:
        feats.append("Self-Collision")
    if preroll > 0:
        feats.append(f"Pre-Roll {preroll}f")
    feat_str = f" [{', '.join(feats)}]" if feats else ""
    msg = (
        f"Baked Film Hair Physics on {len(chains)} chain(s) ({len(all_hair_bones)} bones, "
        f"frames {f0}-{f1}){feat_str}."
    )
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
    """Apply or remove non-destructive Corrective Smooth, Volume Inflate & 0%-Clip Safety Shield on hair meshes."""
    from .hair_wizard import apply_hair_safety_shield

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
    use_shield = bool(getattr(props, "hair_outside_surface_shield", True))
    body_obj = getattr(props, "body_mesh", None)
    touched = 0

    for obj in objs:
        if remove:
            for mname in ("NovaCap_HairShield", "NovaCap_HairSmooth", "NovaCap_HairVolume"):
                m = obj.modifiers.get(mname)
                if m is not None:
                    obj.modifiers.remove(m)
            touched += 1
            continue

        # 0. Optional 0%-Clip Outside-Surface Safety Shield (before Corrective Smooth!)
        if use_shield and body_obj is not None and body_obj != obj:
            apply_hair_safety_shield(obj, body_obj, props, remove=False)
        else:
            apply_hair_safety_shield(obj, body_obj, props, remove=True)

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
