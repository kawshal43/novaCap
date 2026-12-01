"""Bulletproof Automatic Skinning & Facial Weight Painting for Nova Cap Auto-Rig.

Handles:
  1. Body + 30 Fingers + Facial Skin (Blender Heat Diffusion + vectorized fallback for unweighted/loose islands)
  2. Eyes — BOTH Combined (1 mesh, multi-island eyeball+cornea auto-split) AND Separate (2 L/R meshes)
  3. Teeth — BOTH Combined (1 mesh, 1D 2-means island split Upper vs Lower arch) AND Separate (2 Up/Low meshes)
  4. Tongue — Smooth 3-bone gradient weights (Tongue -> Tongue1 -> Tongue2)
  5. Extra Character Meshes — Hair (Head/Neck falloff) & Clothes/Brows/TearLine/Occlusion (KDTree surface transfer
     from skinned Body, preserving shape keys, particle systems, and non-rig utility vertex groups!)
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from .markers import (
    build_world_bvhtree,
    compute_teeth_split_z,
    ensure_object_in_view_layer,
    get_marker_pos,
    get_mesh_islands,
    get_world_bbox,
    safe_deselect_all,
    safe_object_mode,
)
from .rig_builder import (
    EYE_BONES,
    NON_BODY_SKIN_BONES,
    TEETH_BONES,
    TONGUE_BONES,
    build_novacap_rig,
)

_HAIR_KEYWORDS = ("hair", "bang", "pony", "braid", "bun", "scalp", "wig", "double_high", "ponytail", "fringe")
_OLD_RIG_PREFIXES = ("DEF-", "ORG-", "MCH-", "CC_Base_", "mixamorig:", "J_")


def _clean_armature_modifiers(obj: bpy.types.Object, arm_obj: bpy.types.Object, clean_old: bool = True):
    """Attach a single clean Armature modifier pointing to arm_obj (optionally removing stale ones)."""
    existing = [m for m in obj.modifiers if m.type == "ARMATURE"]
    if clean_old:
        for m in existing:
            obj.modifiers.remove(m)
    else:
        for m in existing:
            if m.object is None or m.object == arm_obj or m.name == "NovaCap_Armature":
                obj.modifiers.remove(m)

    mod = obj.modifiers.new(name="NovaCap_Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True

    # Place Armature modifier ABOVE any PARTICLE_SYSTEM / SUBSURF / SOLIDIFY / MASK modifiers
    # so hair/eyebrow particle systems & subdivision surfaces deform cleanly with the rig!
    post_deform_types = {"PARTICLE_SYSTEM", "SUBSURF", "SOLIDIFY", "MASK", "SMOOTH", "CORRECTIVE_SMOOTH"}
    target_idx = None
    for idx, m in enumerate(obj.modifiers):
        if m == mod:
            break
        if m.type in post_deform_types:
            target_idx = idx
            break
    if target_idx is not None:
        cur_idx = list(obj.modifiers).index(mod)
        try:
            obj.modifiers.move(cur_idx, target_idx)
        except Exception:
            pass

    # Parent cleanly preserving world transform (replaces any stale old-rig parent!)
    mw = obj.matrix_world.copy()
    obj.parent = arm_obj
    obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
    obj.matrix_world = mw
    return mod


def _clear_rig_vertex_groups(obj: bpy.types.Object, bone_names: Set[str], clear_old_rig_groups: bool = False):
    """Remove existing vertex groups belonging to our rig bones (preserving non-rig Displace/Particle groups!)."""
    for vg in list(obj.vertex_groups):
        if vg.name in bone_names:
            obj.vertex_groups.remove(vg)
        elif clear_old_rig_groups and vg.name.startswith(_OLD_RIG_PREFIXES):
            obj.vertex_groups.remove(vg)


def _get_or_create_vg(obj: bpy.types.Object, name: str) -> bpy.types.VertexGroup:
    vg = obj.vertex_groups.get(name)
    if vg is None:
        vg = obj.vertex_groups.new(name=name)
    return vg


def _set_rigid_weight(obj: bpy.types.Object, vert_indices: Iterable[int], bone_name: str, rig_bone_names: Set[str]):
    """Assign 100% rigid weight (1.0) on bone_name for vert_indices (clearing other rig bone weights on those verts)."""
    idxs = list(vert_indices)
    if not idxs:
        return
    for vg in obj.vertex_groups:
        if vg.name in rig_bone_names and vg.name != bone_name:
            try:
                vg.remove(idxs)
            except Exception:
                pass
    vg = _get_or_create_vg(obj, bone_name)
    vg.add(idxs, 1.0, "REPLACE")


# ---------------------------------------------------------------------------
# Stage 1: Body + 30 Fingers + Facial Skin (Heat Diffusion + Vectorized Fallback)
# ---------------------------------------------------------------------------
def _repair_unweighted_vertices(
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    active_deform_bones: List[str],
) -> Tuple[int, int]:
    """Guarantee 100% of vertices on body_obj have smooth, normalized weights.

    Checks every vertex after Blender's ARMATURE_AUTO heat pass; any vertex with total
    rig weight < 0.01 (e.g. loose eyelash/caruncle islands or heat-solver failure) is
    weighted via vectorized point-to-bone-segment inverse-distance-squared falloff.

    Returns: (repaired_count, total_verts)
    """
    me = body_obj.data
    n_verts = len(me.vertices)
    if n_verts == 0 or not active_deform_bones:
        return 0, n_verts

    deform_set = set(active_deform_bones)
    vg_idx_to_name = {vg.index: vg.name for vg in body_obj.vertex_groups if vg.name in deform_set}

    unweighted: List[int] = []
    for v in me.vertices:
        tot = 0.0
        for g in v.groups:
            if g.group in vg_idx_to_name:
                tot += g.weight
        if tot < 0.01:
            unweighted.append(v.index)

    if not unweighted:
        return 0, n_verts

    # Build bone segment arrays in world space: A (M,3), B (M,3), AB (M,3), len2 (M,)
    amw = arm_obj.matrix_world
    heads = []
    tails = []
    bnames = []
    for bname in active_deform_bones:
        b = arm_obj.data.bones.get(bname)
        if b is None:
            continue
        heads.append(amw @ b.head_local)
        tails.append(amw @ b.tail_local)
        bnames.append(bname)

    if not bnames:
        return 0, n_verts

    A = np.array([[p.x, p.y, p.z] for p in heads], dtype=np.float64)  # (M, 3)
    B = np.array([[p.x, p.y, p.z] for p in tails], dtype=np.float64)  # (M, 3)
    AB = B - A
    AB_len2 = np.maximum(1e-10, np.sum(AB * AB, axis=1))              # (M,)
    # Adaptive bone radius based on bone length so tiny finger/face bones stay tightly localized
    b_lens = np.sqrt(AB_len2)
    b_sigma = np.maximum(0.012, 0.35 * b_lens)                        # (M,)

    bmw = body_obj.matrix_world
    P = np.array(
        [[(bmw @ me.vertices[i].co).x, (bmw @ me.vertices[i].co).y, (bmw @ me.vertices[i].co).z] for i in unweighted],
        dtype=np.float64,
    )  # (K, 3)

    vgs = {bn: _get_or_create_vg(body_obj, bn) for bn in bnames}

    # Chunked vectorized distance-to-segment so RAM stays tiny even on 50k-vert meshes
    chunk = 2048
    for s0 in range(0, len(unweighted), chunk):
        pc = P[s0 : s0 + chunk]                                       # (C, 3)
        AP = pc[:, None, :] - A[None, :, :]                           # (C, M, 3)
        t = np.clip(np.sum(AP * AB[None, :, :], axis=2) / AB_len2[None, :], 0.0, 1.0)
        proj = A[None, :, :] + t[:, :, None] * AB[None, :, :]
        d2 = np.sum((pc[:, None, :] - proj) ** 2, axis=2)             # (C, M)
        # Sharp localized falloff normalized by bone length scale
        score = 1.0 / (d2 / (b_sigma[None, :] ** 2) + 1e-6)
        # Keep top 4 bones per vertex
        top_k = min(4, len(bnames))
        top_idx = np.argpartition(-score, top_k - 1, axis=1)[:, :top_k]
        for row_i, v_idx in enumerate(unweighted[s0 : s0 + chunk]):
            bi = top_idx[row_i]
            ws = score[row_i, bi]
            # Suppress weak secondary bones (< 8% of strongest bone) to keep deformations crisp
            w_max = float(ws.max())
            ws = np.where(ws >= 0.08 * w_max, ws, 0.0)
            w_sum = float(ws.sum())
            if w_sum <= 1e-12:
                vgs[bnames[int(bi[0])]].add([v_idx], 1.0, "REPLACE")
            else:
                for b_j, w_val in zip(bi, ws / w_sum):
                    if w_val > 1e-4:
                        vgs[bnames[int(b_j)]].add([v_idx], float(w_val), "REPLACE")

    return len(unweighted), n_verts


def _refine_face_jaw_weights(body_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> int:
    """Cleanly partition Upper Lip / Face from Lower Lip / Jaw / Chin using mesh edge geodesics.

    Blender's Automatic Heat Weights diffuse in 3D space across closed-mouth lip seams, causing
    Jaw rotation to drag the upper lip downward. Because real character meshes separate the
    upper and lower lips topologically (meeting only at the mouth corners and deep throat),
    a multi-source geodesic Dijkstra traversal on the mesh edge graph separates outer+inner
    upper lip from outer+inner lower lip with 100% topological precision and silky-smooth
    natural falloff around the mouth corners, cheeks, and throat!
    """
    import heapq

    bones = arm_obj.data.bones
    if "Jaw" not in bones or "Head" not in bones:
        return 0

    arm_mw = arm_obj.matrix_world
    body_mw = body_obj.matrix_world
    jaw_head = arm_mw @ bones["Jaw"].head_local
    jaw_tail = arm_mw @ bones["Jaw"].tail_local

    # Resolve exact mouth seam center (prefer lip-crease marker, fallback to UpperLip/LowerLip midpoint)
    mouth_c = get_marker_pos("mouth_center")
    if mouth_c is None:
        if "UpperLip" in bones and "LowerLip" in bones:
            mouth_c = 0.5 * ((arm_mw @ bones["UpperLip"].head_local) + (arm_mw @ bones["LowerLip"].head_local))
        else:
            mouth_c = Vector((jaw_tail.x, jaw_tail.y - 0.004, jaw_tail.z + 0.35 * (jaw_head.z - jaw_tail.z)))

    mid_x = mouth_c.x
    if "LeftMouthCorner" in bones and "RightMouthCorner" in bones:
        mouth_half_w = max(
            0.018,
            0.5 * abs((arm_mw @ bones["LeftMouthCorner"].head_local).x - (arm_mw @ bones["RightMouthCorner"].head_local).x),
        )
    else:
        mouth_half_w = max(0.020, 0.38 * abs(jaw_head.z - jaw_tail.z))

    neck_z = (arm_mw @ bones["Neck"].head_local).z if "Neck" in bones else (jaw_tail.z - 0.045)
    head_top_z = (arm_mw @ bones["Head"].tail_local).z
    jaw_span_y = max(0.025, jaw_head.y - (mouth_c.y + 0.036))

    rig_bone_set = set(bones.keys())
    jaw_chain = {"Jaw", "LowerLip", "LeftLowerLip", "RightLowerLip", "Chin", "Chin1"} & rig_bone_set
    upper_lip_only = {
        "UpperLip", "LeftUpperLip", "RightUpperLip",
        "Nose", "Nose1", "Nose2", "LeftNostril", "RightNostril",
    } & rig_bone_set

    _get_or_create_vg(body_obj, "Head")
    _get_or_create_vg(body_obj, "Jaw")
    if "LowerLip" in rig_bone_set:
        _get_or_create_vg(body_obj, "LowerLip")
    vg_by_name = {vg.name: vg for vg in body_obj.vertex_groups}
    idx_to_name = {vg.index: vg.name for vg in body_obj.vertex_groups}

    me = body_obj.data
    # Precompute world coords for vertices inside the head/jaw region + build local edge adjacency!
    head_verts: Dict[int, Vector] = {}
    for v in me.vertices:
        p = body_mw @ v.co
        if (
            neck_z - 0.035 <= p.z <= head_top_z + 0.05
            and abs(p.x - mid_x) <= 4.8 * mouth_half_w
        ):
            head_verts[v.index] = p

    if not head_verts:
        return 0

    adj: Dict[int, List[Tuple[int, float]]] = {vi: [] for vi in head_verts}
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        if a in head_verts and b in head_verts:
            d = (head_verts[a] - head_verts[b]).length
            adj[a].append((b, d))
            adj[b].append((a, d))

    # Multi-source geodesic Dijkstra from Upper Face (philtrum / upper palate / nose / cheeks)
    # vs Lower Face (chin / lower jaw / floor of mouth)
    upper_seeds: List[int] = []
    lower_seeds: List[int] = []
    for vi, p in head_verts.items():
        dx = abs(p.x - mid_x)
        if p.y > jaw_head.y + 0.015:
            continue
        # Upper seeds: clearly above upper lip (philtrum, nose base, upper cheeks, upper palate roof)
        if mouth_c.z + 0.014 <= p.z <= mouth_c.z + 0.055 and dx <= 2.4 * mouth_half_w:
            upper_seeds.append(vi)
        # Lower seeds: clearly below lower lip (chin pad, front mandible, under-chin)
        elif jaw_tail.z - 0.008 <= p.z <= mouth_c.z - 0.013 and dx <= 1.35 * mouth_half_w and p.y <= mouth_c.y + 0.050:
            lower_seeds.append(vi)

    def _dijkstra(seeds: List[int]) -> Dict[int, float]:
        dist: Dict[int, float] = {}
        pq: List[Tuple[float, int]] = []
        for s in seeds:
            dist[s] = 0.0
            heapq.heappush(pq, (0.0, s))
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e9) + 1e-9:
                continue
            for nxt, w in adj[u]:
                nd = d + w
                if nd < dist.get(nxt, 1e9):
                    dist[nxt] = nd
                    heapq.heappush(pq, (nd, nxt))
        return dist

    d_up = _dijkstra(upper_seeds) if upper_seeds else {}
    d_lo = _dijkstra(lower_seeds) if lower_seeds else {}

    def _smoothstep(edge0: float, edge1: float, x: float) -> float:
        if abs(edge1 - edge0) < 1e-6:
            return 1.0 if x >= edge1 else 0.0
        t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)

    modified = 0
    for vi, p in head_verts.items():
        v = me.vertices[vi]
        dx = abs(p.x - mid_x)

        # Read current rig bone weights on this vertex
        w_map: Dict[str, float] = {}
        for g in v.groups:
            bn = idx_to_name.get(g.group, "")
            if bn in rig_bone_set and g.weight > 1e-6:
                w_map[bn] = g.weight
        if not w_map:
            continue

        # Compute geodesic jaw ownership score in [0.0 = pure Upper Face, 1.0 = pure Lower Jaw/Lip]
        du = d_up.get(vi, 1e6)
        dl = d_lo.get(vi, 1e6)
        if du + dl < 1e5 and (du + dl) > 1e-6:
            geo_ratio = du / (du + dl)
            # Crisp topological lip separation: <0.34 => 0.0 (upper lip), >0.66 => 1.0 (lower lip), smooth at mouth corners!
            geo_jaw = _smoothstep(0.34, 0.66, geo_ratio)
        else:
            # Disconnected island fallback (e.g. eye eyelashes/caruncles): pure Z check
            geo_jaw = 0.0 if p.z >= mouth_c.z else 1.0

        # Spatial mandible envelope: fades Jaw cleanly to 0 toward ears, temples, upper cheeks, back of head, and lower neck!
        lat_f = 1.0 - _smoothstep(1.15 * mouth_half_w, 2.35 * mouth_half_w, dx)
        depth_f = 1.0 - _smoothstep(mouth_c.y + 0.048, jaw_head.y + 0.015, p.y)
        bot_f = _smoothstep(jaw_tail.z - 0.032, jaw_tail.z - 0.005, p.z)
        # Hard guard: nothing above eye/nose level or behind the jaw hinge should EVER get Jaw weight
        top_guard = 1.0 - _smoothstep(mouth_c.z + 0.016, mouth_c.z + 0.038, p.z)
        mandible_env = lat_f * depth_f * bot_f * top_guard

        # Desired maximum & minimum Jaw influence for this vertex
        target_jaw = 0.94 * geo_jaw * mandible_env
        max_jaw_allowed = min(1.0, geo_jaw * mandible_env * 1.15)
        if geo_jaw < 0.02 or top_guard < 0.02 or p.y > jaw_head.y + 0.018:
            max_jaw_allowed = 0.0

        changed = False
        cur_jaw_sum = sum(w_map.get(b, 0.0) for b in jaw_chain)

        # 1. Strip Jaw bleed on Upper Lip / Upper Face / Upper Palate / Nose / Forehead / Back of Head
        if cur_jaw_sum > max_jaw_allowed + 1e-4:
            scale_down = (max_jaw_allowed / cur_jaw_sum) if cur_jaw_sum > 1e-6 else 0.0
            removed = 0.0
            for b in list(jaw_chain):
                if b in w_map:
                    old_w = w_map[b]
                    new_w = old_w * scale_down
                    removed += (old_w - new_w)
                    if new_w < 1e-4:
                        del w_map[b]
                    else:
                        w_map[b] = new_w
            if removed > 1e-5:
                upper_cands = [(bw, bn) for bn, bw in w_map.items() if bn not in jaw_chain]
                if upper_cands:
                    best_up = max(upper_cands)[1]
                    w_map[best_up] = w_map.get(best_up, 0.0) + removed
                else:
                    w_map["Head"] = w_map.get("Head", 0.0) + removed
                changed = True

        # 2. On Lower Lip & Chin (geo_jaw > 0.65): strip leaked UpperLip/Nose weights & enforce crisp Jaw ownership!
        if geo_jaw > 0.65 and mandible_env > 0.05:
            ul_removed = 0.0
            for b in list(upper_lip_only):
                if b in w_map:
                    ul_removed += w_map.pop(b)
            if ul_removed > 1e-5:
                recv = "LowerLip" if (p.z > mouth_c.z - 0.016 and dx < 1.1 * mouth_half_w and "LowerLip" in rig_bone_set) else "Jaw"
                w_map[recv] = w_map.get(recv, 0.0) + ul_removed
                changed = True

        cur_jaw_sum = sum(w_map.get(b, 0.0) for b in jaw_chain)
        if target_jaw > 0.05 and cur_jaw_sum < target_jaw - 1e-4:
            cur_non_jaw = sum(bw for bn, bw in w_map.items() if bn not in jaw_chain)
            target_non_jaw = max(0.0, 1.0 - target_jaw)
            if cur_non_jaw > 1e-5:
                scale_nj = target_non_jaw / cur_non_jaw
                for bn in list(w_map.keys()):
                    if bn not in jaw_chain:
                        w_map[bn] *= scale_nj
                        if w_map[bn] < 1e-4:
                            del w_map[bn]
            if cur_jaw_sum > 0.05:
                scale_j = target_jaw / cur_jaw_sum
                for bn in list(w_map.keys()):
                    if bn in jaw_chain:
                        w_map[bn] *= scale_j
            else:
                w_map["Jaw"] = w_map.get("Jaw", 0.0) + (target_jaw - cur_jaw_sum)
            changed = True

        if changed:
            tot = sum(w_map.values())
            if tot <= 1e-6:
                w_map = {"Head": 1.0}
                tot = 1.0
            for g in list(v.groups):
                bn = idx_to_name.get(g.group, "")
                if bn in rig_bone_set and bn not in w_map:
                    vg_by_name[bn].remove([v.index])
            for bn, bw in w_map.items():
                vg = vg_by_name.get(bn)
                if vg is None:
                    vg = _get_or_create_vg(body_obj, bn)
                    vg_by_name[bn] = vg
                    idx_to_name[vg.index] = bn
                vg.add([v.index], bw / tot, "REPLACE")
            modified += 1

    return modified


def _skin_body_mesh(
    context,
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    clean_old: bool = True,
) -> Dict[str, int]:
    """Bind body_obj with Blender Heat Diffusion + 100% unweighted-vertex fallback."""
    all_rig_bones = set(arm_obj.data.bones.keys())
    _clear_rig_vertex_groups(body_obj, all_rig_bones, clear_old_rig_groups=clean_old)

    # Remove old armature modifiers before fresh ARMATURE_AUTO bind
    if clean_old:
        for m in [m for m in body_obj.modifiers if m.type == "ARMATURE"]:
            body_obj.modifiers.remove(m)
    else:
        for m in [m for m in body_obj.modifiers if m.type == "ARMATURE" and (m.object is None or m.object == arm_obj)]:
            body_obj.modifiers.remove(m)

    # Guard against stale disabled MIRROR modifiers on already-symmetric full-body meshes
    for m in body_obj.modifiers:
        if m.type == "MIRROR" and not m.show_viewport:
            b_min, b_max = get_world_bbox(body_obj)
            if b_min.x < -0.10 and b_max.x > 0.10:
                m.show_render = False

    # Temporarily disable deform on Root, Eyes, Teeth, Tongue, and Hair_* bones so body skin never sticks to them!
    saved_deform: Dict[str, bool] = {}
    for b in arm_obj.data.bones:
        if b.name in NON_BODY_SKIN_BONES or b.name.startswith("Hair_"):
            saved_deform[b.name] = b.use_deform
            b.use_deform = False

    active_deform_bones = [b.name for b in arm_obj.data.bones if b.use_deform]
    prev_pose_pos = arm_obj.data.pose_position
    arm_obj.data.pose_position = "REST"

    heat_ok = False
    repaired = 0
    total = len(body_obj.data.vertices)
    try:
        safe_object_mode(context)
        ensure_object_in_view_layer(context, body_obj)
        ensure_object_in_view_layer(context, arm_obj)

        # Save world transform and run Blender's native ARMATURE_AUTO heat diffusion
        mw = body_obj.matrix_world.copy()
        safe_deselect_all(context)
        body_obj.select_set(True)
        arm_obj.select_set(True)
        context.view_layer.objects.active = arm_obj

        try:
            bpy.ops.object.parent_set(type="ARMATURE_AUTO", keep_transform=True)
            heat_ok = True
        except Exception as exc:
            print(f"[NovaCap AutoRig] Heat solver note on {body_obj.name}: {exc} -> using geometric fallback")
            _clean_armature_modifiers(body_obj, arm_obj, clean_old=False)

        # Ensure exactly one clean Armature modifier with Dual-Quaternion Preserve Volume ON & proper stack order
        arm_mods = [m for m in body_obj.modifiers if m.type == "ARMATURE" and m.object == arm_obj]
        if not arm_mods:
            _clean_armature_modifiers(body_obj, arm_obj, clean_old=False)
        else:
            arm_mods[0].name = "NovaCap_Armature"
            arm_mods[0].use_deform_preserve_volume = True
            for extra in arm_mods[1:]:
                body_obj.modifiers.remove(extra)
            post_deform_types = {"PARTICLE_SYSTEM", "SUBSURF", "SOLIDIFY", "MASK", "SMOOTH", "CORRECTIVE_SMOOTH"}
            target_idx = next((i for i, m in enumerate(body_obj.modifiers) if m.type in post_deform_types), None)
            cur_idx = list(body_obj.modifiers).index(arm_mods[0])
            if target_idx is not None and cur_idx > target_idx:
                try:
                    body_obj.modifiers.move(cur_idx, target_idx)
                except Exception:
                    pass
        body_obj.matrix_world = mw

        # Repair ANY vertices missed by heat weighting (loose eyelashes, caruncles, or heat failure!)
        repaired, total = _repair_unweighted_vertices(body_obj, arm_obj, active_deform_bones)

        # Cleanly partition Upper Lip / Face vs Lower Lip / Jaw across closed-mouth seams!
        _refine_face_jaw_weights(body_obj, arm_obj)
    finally:
        # ALWAYS restore use_deform & pose_position even if heat solver throws!
        arm_obj.data.pose_position = prev_pose_pos
        for bname, was_def in saved_deform.items():
            b = arm_obj.data.bones.get(bname)
            if b is not None:
                b.use_deform = (bname != "Root") and was_def

    return {"total": total, "repaired": repaired, "heat_ok": int(heat_ok)}


# ---------------------------------------------------------------------------
# Stage 2: Eyes (Supports BOTH Combined 1-Mesh AND Separate 2-Mesh!)
# ---------------------------------------------------------------------------
def _skin_eyes(props, arm_obj: bpy.types.Object, mid_x: float) -> str:
    all_rig_bones = set(arm_obj.data.bones.keys())
    if "LeftEye" not in all_rig_bones or "RightEye" not in all_rig_bones:
        return "skipped (no eye bones)"

    if props.eye_mode == "SEPARATE":
        done = []
        for mesh_obj, bname in ((props.eye_left_mesh, "LeftEye"), (props.eye_right_mesh, "RightEye")):
            if mesh_obj is None or mesh_obj.type != "MESH":
                continue
            _clear_rig_vertex_groups(mesh_obj, all_rig_bones, clear_old_rig_groups=props.clean_old_armatures)
            _set_rigid_weight(mesh_obj, range(len(mesh_obj.data.vertices)), bname, all_rig_bones)
            _clean_armature_modifiers(mesh_obj, arm_obj, clean_old=props.clean_old_armatures)
            done.append(f"{mesh_obj.name}->{bname}")
        return ", ".join(done) if done else "no separate eye meshes assigned"

    if props.eye_mode == "COMBINED" and props.eye_combined_mesh and props.eye_combined_mesh.type == "MESH":
        eye_obj = props.eye_combined_mesh
        _clear_rig_vertex_groups(eye_obj, all_rig_bones, clear_old_rig_groups=props.clean_old_armatures)
        islands = get_mesh_islands(eye_obj)
        left_v: List[int] = []
        right_v: List[int] = []
        for isl in islands:
            if isl["center"].x >= mid_x:
                left_v.extend(isl["vert_indices"])
            else:
                right_v.extend(isl["vert_indices"])
        # Single-island fallback (if both eyes were somehow welded together)
        if not left_v or not right_v:
            mw = eye_obj.matrix_world
            left_v = [v.index for v in eye_obj.data.vertices if (mw @ v.co).x >= mid_x]
            right_v = [v.index for v in eye_obj.data.vertices if (mw @ v.co).x < mid_x]

        _set_rigid_weight(eye_obj, left_v, "LeftEye", all_rig_bones)
        _set_rigid_weight(eye_obj, right_v, "RightEye", all_rig_bones)
        _clean_armature_modifiers(eye_obj, arm_obj, clean_old=props.clean_old_armatures)
        return f"{eye_obj.name} (combined: L={len(left_v)}v, R={len(right_v)}v across {len(islands)} islands)"

    return "none"


# ---------------------------------------------------------------------------
# Stage 3: Teeth (Supports BOTH Combined 1-Mesh AND Separate 2-Mesh!)
# ---------------------------------------------------------------------------
def _skin_teeth(props, arm_obj: bpy.types.Object) -> str:
    all_rig_bones = set(arm_obj.data.bones.keys())
    if "UpperTeeth" not in all_rig_bones or "LowerTeeth" not in all_rig_bones:
        return "skipped (no teeth bones)"

    if props.teeth_mode == "SEPARATE":
        done = []
        for mesh_obj, bname in ((props.teeth_upper_mesh, "UpperTeeth"), (props.teeth_lower_mesh, "LowerTeeth")):
            if mesh_obj is None or mesh_obj.type != "MESH":
                continue
            _clear_rig_vertex_groups(mesh_obj, all_rig_bones, clear_old_rig_groups=props.clean_old_armatures)
            _set_rigid_weight(mesh_obj, range(len(mesh_obj.data.vertices)), bname, all_rig_bones)
            _clean_armature_modifiers(mesh_obj, arm_obj, clean_old=props.clean_old_armatures)
            done.append(f"{mesh_obj.name}->{bname}")
        return ", ".join(done) if done else "no separate teeth meshes assigned"

    if props.teeth_mode == "COMBINED" and props.teeth_combined_mesh and props.teeth_combined_mesh.type == "MESH":
        teeth_obj = props.teeth_combined_mesh
        _clear_rig_vertex_groups(teeth_obj, all_rig_bones, clear_old_rig_groups=props.clean_old_armatures)
        islands = get_mesh_islands(teeth_obj)
        split_z, _, _ = compute_teeth_split_z(props)
        if split_z is None:
            mc = get_marker_pos("mouth_center")
            if mc is not None:
                split_z = mc.z
            else:
                mn, mx = get_world_bbox(teeth_obj)
                split_z = 0.5 * (mn.z + mx.z)

        upper_v: List[int] = []
        lower_v: List[int] = []
        if len(islands) >= 2:
            for isl in islands:
                if isl["center"].z >= split_z:
                    upper_v.extend(isl["vert_indices"])
                else:
                    lower_v.extend(isl["vert_indices"])
        if not upper_v or not lower_v:
            # Single-island welded teeth fallback: split per vertex at split_z
            mw = teeth_obj.matrix_world
            upper_v = [v.index for v in teeth_obj.data.vertices if (mw @ v.co).z >= split_z]
            lower_v = [v.index for v in teeth_obj.data.vertices if (mw @ v.co).z < split_z]

        _set_rigid_weight(teeth_obj, upper_v, "UpperTeeth", all_rig_bones)
        _set_rigid_weight(teeth_obj, lower_v, "LowerTeeth", all_rig_bones)
        _clean_armature_modifiers(teeth_obj, arm_obj, clean_old=props.clean_old_armatures)
        return f"{teeth_obj.name} (combined: Up={len(upper_v)}v, Low={len(lower_v)}v across {len(islands)} islands)"

    return "none"


# ---------------------------------------------------------------------------
# Stage 4: Tongue (Smooth 3-Bone Chain: Tongue -> Tongue1 -> Tongue2)
# ---------------------------------------------------------------------------
def _skin_tongue(props, arm_obj: bpy.types.Object) -> str:
    tongue_obj = props.tongue_mesh
    if tongue_obj is None or tongue_obj.type != "MESH":
        return "none"
    all_rig_bones = set(arm_obj.data.bones.keys())
    if not all(b in all_rig_bones for b in TONGUE_BONES):
        return "skipped (no tongue bones)"

    _clear_rig_vertex_groups(tongue_obj, all_rig_bones, clear_old_rig_groups=props.clean_old_armatures)
    amw = arm_obj.matrix_world
    p_root = amw @ arm_obj.data.bones["Tongue"].head_local
    p_tip = amw @ arm_obj.data.bones["Tongue2"].tail_local
    axis = p_tip - p_root
    axis_len = max(1e-4, axis.length)
    axis_dir = axis / axis_len

    vg0 = _get_or_create_vg(tongue_obj, "Tongue")
    vg1 = _get_or_create_vg(tongue_obj, "Tongue1")
    vg2 = _get_or_create_vg(tongue_obj, "Tongue2")

    mw = tongue_obj.matrix_world
    for v in tongue_obj.data.vertices:
        pw = mw @ v.co
        t = max(0.0, min(1.0, (pw - p_root).dot(axis_dir) / axis_len))
        # Smooth overlapping Gaussian/tent weights along root(0.15) -> mid(0.50) -> tip(0.85)
        w0 = math.exp(-((t - 0.12) / 0.30) ** 2) if t < 0.72 else 0.0
        w1 = math.exp(-((t - 0.50) / 0.28) ** 2)
        w2 = math.exp(-((t - 0.88) / 0.30) ** 2) if t > 0.28 else 0.0
        s = w0 + w1 + w2
        if s <= 1e-9:
            w0, w1, w2, s = 1.0, 0.0, 0.0, 1.0
        if w0 > 1e-4:
            vg0.add([v.index], w0 / s, "REPLACE")
        if w1 > 1e-4:
            vg1.add([v.index], w1 / s, "REPLACE")
        if w2 > 1e-4:
            vg2.add([v.index], w2 / s, "REPLACE")

    _clean_armature_modifiers(tongue_obj, arm_obj, clean_old=props.clean_old_armatures)
    return f"{tongue_obj.name} (smooth 3-bone chain, {len(tongue_obj.data.vertices)}v)"


# ---------------------------------------------------------------------------
# Stage 5: Extra Character Meshes (Hair, Clothing, Brows, TearLine, EyeOcclusion)
# ---------------------------------------------------------------------------
def _transfer_body_weights_kdtree(
    src_body: bpy.types.Object,
    dst_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    clean_old: bool = True,
    k_neighbors: int = 4,
):
    """Transfer ONLY NovaCap_Rig vertex weights from src_body -> dst_obj via KDTree IDW.

    Preserves 100% of dst_obj's shape keys, particle systems, and non-rig utility vertex groups!
    """
    rig_bones = set(arm_obj.data.bones.keys())
    _clear_rig_vertex_groups(dst_obj, rig_bones, clear_old_rig_groups=clean_old)

    src_me = src_body.data
    src_mw = src_body.matrix_world
    src_vg_names = {vg.index: vg.name for vg in src_body.vertex_groups if vg.name in rig_bones}

    # Build KDTree over skinned source body vertices
    kd = KDTree(len(src_me.vertices))
    src_weights: List[List[Tuple[str, float]]] = []
    for i, v in enumerate(src_me.vertices):
        kd.insert(src_mw @ v.co, i)
        wl = [(src_vg_names[g.group], g.weight) for g in v.groups if g.group in src_vg_names and g.weight > 1e-4]
        src_weights.append(wl)
    kd.balance()

    dst_vgs: Dict[str, bpy.types.VertexGroup] = {}

    def _vg(name: str):
        g = dst_vgs.get(name)
        if g is None:
            g = _get_or_create_vg(dst_obj, name)
            dst_vgs[name] = g
        return g

    dst_mw = dst_obj.matrix_world
    for v in dst_obj.data.vertices:
        pw = dst_mw @ v.co
        hits = kd.find_n(pw, k_neighbors)
        acc: Dict[str, float] = {}
        for _co, idx, dist in hits:
            inv_w = 1.0 / (dist * dist + 1e-8)
            for bname, bw in src_weights[idx]:
                acc[bname] = acc.get(bname, 0.0) + inv_w * bw
        tot = sum(acc.values())
        if tot <= 1e-9:
            _vg("Head").add([v.index], 1.0, "REPLACE")
        else:
            # Keep top 4 bones cleanly normalized
            top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
            t_sum = sum(w for _, w in top)
            for bname, w in top:
                wn = w / t_sum
                if wn > 1e-4:
                    _vg(bname).add([v.index], wn, "REPLACE")

    _clean_armature_modifiers(dst_obj, arm_obj, clean_old=clean_old)


def _skin_hair_mesh(
    hair_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    clean_old: bool = True,
):
    """Weight hair mesh rigidly to Head with smooth Neck/Spine3 falloff for long hair strands."""
    rig_bones = set(arm_obj.data.bones.keys())
    _clear_rig_vertex_groups(hair_obj, rig_bones, clear_old_rig_groups=clean_old)

    amw = arm_obj.matrix_world
    neck_z = (amw @ arm_obj.data.bones["Neck"].head_local).z if "Neck" in arm_obj.data.bones else 1.35
    head_z = (amw @ arm_obj.data.bones["Head"].head_local).z if "Head" in arm_obj.data.bones else neck_z + 0.06
    span = max(0.05, head_z - neck_z)

    vg_head = _get_or_create_vg(hair_obj, "Head")
    vg_neck = _get_or_create_vg(hair_obj, "Neck") if "Neck" in rig_bones else None
    vg_sp3 = _get_or_create_vg(hair_obj, "Spine3") if "Spine3" in rig_bones else None

    mw = hair_obj.matrix_world
    for v in hair_obj.data.vertices:
        z = (mw @ v.co).z
        if z >= head_z or vg_neck is None:
            vg_head.add([v.index], 1.0, "REPLACE")
        elif z >= neck_z:
            a = (z - neck_z) / span
            vg_head.add([v.index], a, "REPLACE")
            vg_neck.add([v.index], 1.0 - a, "REPLACE")
        else:
            below = min(1.0, (neck_z - z) / (span * 2.0))
            if vg_sp3 is not None:
                vg_neck.add([v.index], 1.0 - below, "REPLACE")
                vg_sp3.add([v.index], below, "REPLACE")
            else:
                vg_neck.add([v.index], 1.0, "REPLACE")

    _clean_armature_modifiers(hair_obj, arm_obj, clean_old=clean_old)


def _skin_extra_meshes(
    context,
    props,
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
) -> List[str]:
    """Auto-bind remaining visible character meshes (clothes, brows, tearline, eye occlusion, unassigned hair)."""
    from .hair_rig import HAIR_KEYWORDS, get_assigned_hair_objects, skin_hair_object

    handled = {body_obj, props.tongue_mesh}
    handled.update(get_assigned_hair_objects(props))
    if props.eye_mode == "COMBINED":
        handled.add(props.eye_combined_mesh)
    elif props.eye_mode == "SEPARATE":
        handled.add(props.eye_left_mesh)
        handled.add(props.eye_right_mesh)
    if props.teeth_mode == "COMBINED":
        handled.add(props.teeth_combined_mesh)
    elif props.teeth_mode == "SEPARATE":
        handled.add(props.teeth_upper_mesh)
        handled.add(props.teeth_lower_mesh)

    b_min, b_max = get_world_bbox(body_obj)
    margin = 0.35 * max(0.3, b_max.z - b_min.z)

    bound_names: List[str] = []
    for obj in context.scene.objects:
        if obj.type != "MESH" or obj in handled or obj.name.startswith("WGT-"):
            continue
        if not obj.visible_get() or len(obj.data.vertices) == 0:
            continue
        # Only auto-bind meshes spatially overlapping the character's bounding volume
        mn, mx = get_world_bbox(obj)
        if (
            mx.x < b_min.x - margin or mn.x > b_max.x + margin
            or mx.y < b_min.y - margin or mn.y > b_max.y + margin
            or mx.z < b_min.z - margin or mn.z > b_max.z + margin
        ):
            continue

        nl = obj.name.lower()
        is_hair = any(k in nl for k in HAIR_KEYWORDS)
        if is_hair:
            skin_hair_object(obj, arm_obj, clean_old=props.clean_old_armatures)
            bound_names.append(f"{obj.name}(hair)")
        else:
            _transfer_body_weights_kdtree(body_obj, obj, arm_obj, clean_old=props.clean_old_armatures)
            bound_names.append(obj.name)

    return bound_names


# ---------------------------------------------------------------------------
# Full Bind Orchestrator & 1:1 Retarget Auto-Linker
# ---------------------------------------------------------------------------
def link_rig_to_novacap_retarget(context, arm_obj: bpy.types.Object) -> bool:
    """Point Nova Cap's Retarget Target at arm_obj and load the 1:1 native Nova Cap bone map."""
    scene = context.scene
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False
    if hasattr(scene, "blendcap_retarget_target"):
        scene.blendcap_retarget_target = arm_obj
    if hasattr(scene, "blendcap_retarget_namespace_strip"):
        scene.blendcap_retarget_namespace_strip = ""
    if hasattr(scene, "blendcap_retarget_face_head_target") and "Head" in arm_obj.data.bones:
        scene.blendcap_retarget_face_head_target = "Head"
    # Select bundled 1:1 Nova Cap preset (dynamic EnumProperty -> query get_combined_preset_items!)
    if hasattr(scene, "blendcap_retarget_preset"):
        try:
            from .. import retarget as _retarget
            items = _retarget.get_combined_preset_items(scene, context)
            for it in items:
                if not it or not isinstance(it, tuple):
                    continue
                ident, label = it[0], it[1]
                if "blendcap_to_novacap" in ident.lower() or "nova cap auto-rig" in label.lower():
                    scene.blendcap_retarget_preset = ident
                    break
        except Exception as e:
            print(f"[NovaCap AutoRig] Preset link skipped: {e}")
    return True


def bind_character_to_novacap_rig(context) -> Tuple[bool, str]:
    """Run full end-to-end automatic skinning for Body, Eyes, Teeth, Tongue, and Extra Meshes."""
    props = context.scene.novacap_autorig
    body_obj = props.body_mesh
    if body_obj is None or body_obj.type != "MESH" or body_obj.name not in context.scene.objects:
        return False, "Assign a Body Mesh in this scene first."

    arm_obj = props.generated_rig
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.name not in context.scene.objects:
        ok, msg, arm_obj = build_novacap_rig(context)
        if not ok or arm_obj is None:
            return False, msg
    ensure_object_in_view_layer(context, arm_obj)

    b_min, b_max = get_world_bbox(body_obj)
    mid_x = 0.5 * (b_min.x + b_max.x)

    # 1. Body + 30 Fingers + Facial Skin
    body_stats = _skin_body_mesh(context, body_obj, arm_obj, clean_old=props.clean_old_armatures)

    # 2. Eyes (Combined OR Separate)
    eye_info = _skin_eyes(props, arm_obj, mid_x=mid_x)

    # 3. Teeth (Combined OR Separate)
    teeth_info = _skin_teeth(props, arm_obj)

    # 4. Tongue (Smooth 3-bone chain)
    tongue_info = _skin_tongue(props, arm_obj)

    # 5. Hair Meshes & Curves (100% Rigid Scalp Lock + Dynamic Hair Chains!)
    from .hair_rig import skin_all_hair_objects
    hair_info = skin_all_hair_objects(context, arm_obj)

    # 6. Extra Meshes (Clothes / Brows / TearLine / EyeOcclusion)
    extras: List[str] = []
    if props.bind_extra_meshes:
        extras = _skin_extra_meshes(context, props, body_obj, arm_obj)

    # 7. Auto-link to Nova Cap Retargeter (1:1 Native Map!)
    if props.auto_link_retarget:
        link_rig_to_novacap_retarget(context, arm_obj)

    # Select the rigged armature cleanly in Object Mode
    safe_object_mode(context)
    safe_deselect_all(context)
    if ensure_object_in_view_layer(context, arm_obj):
        arm_obj.select_set(True)
        context.view_layer.objects.active = arm_obj

    summary = (
        f"Bound '{body_obj.name}' ({body_stats['total']}v, {body_stats['repaired']} fallback) | "
        f"Eyes: {eye_info} | Teeth: {teeth_info} | Tongue: {tongue_info} | Hair: {hair_info} | Extras: {len(extras)}"
    )
    props.status_message = summary
    return True, summary


class NOVACAP_OT_autorig_bind(bpy.types.Operator):
    bl_idname = "novacap.autorig_bind"
    bl_label = "Bind & Auto-Weight All"
    bl_description = "Automatically weight-paint and bind Body, 30 Fingers, Eyes (Combined/Separate), Teeth (Combined/Separate), Tongue, and Hair/Clothing to Nova Cap Rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg = bind_character_to_novacap_rig(context)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_autorig_link_retarget(bpy.types.Operator):
    bl_idname = "novacap.autorig_link_retarget"
    bl_label = "Link 1:1 to Nova Cap Retargeter"
    bl_description = "Set the generated Nova Cap Rig as the Retarget Target and load the exact 1:1 Nova Cap bone map"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        arm_obj = props.generated_rig or bpy.data.objects.get(props.rig_name or "NovaCap_Rig")
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Generate a Nova Cap Rig first.")
            return {"CANCELLED"}
        link_rig_to_novacap_retarget(context, arm_obj)
        self.report({"INFO"}, f"Linked '{arm_obj.name}' as 1:1 Nova Cap Retarget Target.")
        return {"FINISHED"}
