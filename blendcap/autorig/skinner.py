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
    FACIAL_SURFACE_BONES,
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

    # Place Armature modifier ABOVE any PARTICLE_SYSTEM / SUBSURF / SOLIDIFY / MASK / SHRINKWRAP modifiers
    # so hair/eyebrow particle systems, subdivision & hair safety shields deform cleanly with the rig!
    post_deform_types = {"PARTICLE_SYSTEM", "SUBSURF", "SOLIDIFY", "MASK", "SMOOTH", "CORRECTIVE_SMOOTH", "SHRINKWRAP"}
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


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-6:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _paint_smooth_facial_weights(body_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> int:
    """Studio-quality 2nd-pass anatomical facial skinning for Nova Cap Auto-Rig.

    Pass 1 (ARMATURE_AUTO) runs ONLY on Body + 30 Fingers + Neck + Head (with Jaw and
    all 33 tiny facial surface bones temporarily excluded), giving clean skeletal heat
    weights with zero Voronoi spikes and a pristine Head/Neck transition.

    Pass 2 (this function) smoothly subdivides each front-face vertex's `Head` weight
    budget across Jaw + all 33 facial expression bones using:
      1. Multi-source edge-graph geodesic Dijkstra to separate Upper Lip vs Lower Lip
         (outer + inner mouth!) and Upper Eyelid vs Lower Eyelid with 100% topological precision.
      2. Wide C²-smooth overlapping Gaussian/B-spline ribbons for Lips, Mouth Corners,
         Eyelids, 5-bone Brows, Cheeks, Nose, and Jaw/Chin (eliminating all lip spikes,
         vampire fangs, chin dimples, and eyelid pinches!).
      3. Seam-respecting Laplacian weight polish on main facial skin.
      4. Root-to-tip topological weight propagation onto loose head islands (eyelashes,
         tear caruncles) so eyelashes stay 100% rigidly glued to the eyelid margin!
    """
    import heapq

    bones = arm_obj.data.bones
    if "Head" not in bones or "Jaw" not in bones:
        return 0

    rig_bone_set = set(bones.keys())
    face_bone_set = (set(FACIAL_SURFACE_BONES) | {"Jaw"}) & rig_bone_set
    arm_mw = arm_obj.matrix_world
    body_mw = body_obj.matrix_world
    me = body_obj.data

    def _bpos(name: str) -> Optional[Vector]:
        b = bones.get(name)
        return (arm_mw @ b.head_local) if b is not None else None

    jaw_head = _bpos("Jaw")
    jaw_tail = arm_mw @ bones["Jaw"].tail_local
    head_head = _bpos("Head")
    head_top = arm_mw @ bones["Head"].tail_local
    neck_z = (_bpos("Neck").z if "Neck" in bones else jaw_tail.z - 0.045)

    eye_l = _bpos("LeftEye")
    eye_r = _bpos("RightEye")
    if eye_l is not None and eye_r is not None:
        mid_x = 0.5 * (eye_l.x + eye_r.x)
        ipd = max(0.035, (eye_l - eye_r).length)
    else:
        mid_x = head_head.x
        ipd = max(0.055, 0.34 * max(0.12, head_top.z - jaw_tail.z))

    ul_c = _bpos("UpperLip")
    ll_c = _bpos("LowerLip")
    mc_l = _bpos("LeftMouthCorner")
    mc_r = _bpos("RightMouthCorner")
    mouth_c = get_marker_pos("mouth_center")
    if mouth_c is None:
        if ul_c is not None and ll_c is not None:
            mouth_c = 0.5 * (ul_c + ll_c)
        else:
            mouth_c = Vector((mid_x, jaw_tail.y - 0.004, jaw_tail.z + 0.35 * (jaw_head.z - jaw_tail.z)))
    if ul_c is None:
        ul_c = mouth_c + Vector((0.0, 0.0, 0.07 * ipd))
    if ll_c is None:
        ll_c = mouth_c - Vector((0.0, 0.0, 0.07 * ipd))
    if mc_l is not None and mc_r is not None:
        mouth_half_w = max(0.016, 0.5 * abs(mc_l.x - mc_r.x))
        mouth_corner_y = 0.5 * (mc_l.y + mc_r.y)
    else:
        mouth_half_w = max(0.020, 0.40 * ipd)
        mouth_corner_y = mouth_c.y + 0.014

    chin_p = _bpos("Chin") or jaw_tail
    chin1_p = _bpos("Chin1") or chin_p.lerp(mouth_c, 0.45)

    up_lid_l = _bpos("LeftUpperLid")
    lo_lid_l = _bpos("LeftLowerLid")
    up_lid_r = _bpos("RightUpperLid")
    lo_lid_r = _bpos("RightLowerLid")

    nose_p = _bpos("Nose")
    nose1_p = _bpos("Nose1")
    nose2_p = _bpos("Nose2")
    nostril_l = _bpos("LeftNostril")
    nostril_r = _bpos("RightNostril")

    cheek_up_l = _bpos("LeftCheekUpper")
    cheek_up_r = _bpos("RightCheekUpper")
    cheek_lo_l = _bpos("LeftCheekLower")
    cheek_lo_r = _bpos("RightCheekLower")

    brow_names_l = [n for n in ("LeftBrow", "LeftBrow1", "LeftBrow2", "LeftBrow3", "LeftBrowInner") if n in rig_bone_set]
    brow_names_r = [n for n in ("RightBrow", "RightBrow1", "RightBrow2", "RightBrow3", "RightBrowInner") if n in rig_bone_set]
    brow_pts_l = [(n, _bpos(n)) for n in brow_names_l]
    brow_pts_r = [(n, _bpos(n)) for n in brow_names_r]

    # Identify main continuous skin island vs loose facial islands (eyelashes, tear caruncles)
    islands = get_mesh_islands(body_obj)
    main_verts: Set[int] = set(islands[0]["vert_indices"]) if islands else set(range(len(me.vertices)))
    # Also treat any vertices belonging exclusively to eyelash materials as loose lash verts
    lash_slots = {idx for idx, mat in enumerate(me.materials) if mat is not None and "lash" in mat.name.lower()}
    skin_mat_verts: Set[int] = set()
    if lash_slots:
        for poly in me.polygons:
            if poly.material_index not in lash_slots:
                skin_mat_verts.update(poly.vertices)
        if skin_mat_verts:
            main_verts = main_verts & skin_mat_verts

    # Ensure vertex groups exist and index lookup is current
    for bn in ("Head", "Jaw") + FACIAL_SURFACE_BONES:
        if bn in rig_bone_set:
            _get_or_create_vg(body_obj, bn)
    vg_by_name = {vg.name: vg for vg in body_obj.vertex_groups}
    idx_to_name = {vg.index: vg.name for vg in body_obj.vertex_groups}

    # Collect world coordinates & existing Pass-1 weights for main-skin head vertices.
    # Crucially strip Neck/Spine3 heat bleed off the entire front face, chin, lips, nose & cranium
    # so head rotations NEVER leave the face lagging behind the teeth/eyes!
    head_verts: Dict[int, Vector] = {}
    orig_head_w: Dict[int, float] = {}
    orig_other_w: Dict[int, Dict[str, float]] = {}

    for vi in main_verts:
        v = me.vertices[vi]
        p = body_mw @ v.co
        if p.z < neck_z - 0.045 or p.z > head_top.z + 0.08:
            continue
        w_head = 0.0
        other: Dict[str, float] = {}
        for g in v.groups:
            bn = idx_to_name.get(g.group, "")
            if bn not in rig_bone_set or g.weight <= 1e-6:
                continue
            if bn == "Head" or bn in face_bone_set:
                w_head += g.weight
            else:
                other[bn] = g.weight

        # Enforce 100% Head-frame ownership on front face (chin & up) and cranium (ear-base & up),
        # while keeping Pass-1's smooth Neck<->Head blend strictly on the neck cylinder & throat!
        cranium_own = _smoothstep(head_head.z + 0.004, head_head.z + 0.024, p.z)
        front_of_neck = 1.0 - _smoothstep(head_head.y - 0.025, head_head.y + 0.005, p.y)
        above_throat = _smoothstep(neck_z + 0.005, chin_p.z - 0.006, p.z)
        face_own = front_of_neck * above_throat
        min_head = max(cranium_own, face_own)

        if min_head > w_head:
            other_sum = sum(other.values())
            rem_other = max(0.0, 1.0 - min_head)
            if rem_other <= 1e-4 or other_sum <= 1e-6:
                other = {}
                w_head = 1.0
            else:
                sc = rem_other / other_sum
                other = {bn: bw * sc for bn, bw in other.items() if bw * sc > 1e-4}
                w_head = 1.0 - sum(other.values())

        if w_head > 0.015:
            head_verts[vi] = p
            orig_head_w[vi] = w_head
            orig_other_w[vi] = other

    if not head_verts:
        return 0

    # Build local edge adjacency over main-skin head vertices
    adj: Dict[int, List[Tuple[int, float]]] = {vi: [] for vi in head_verts}
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        if a in head_verts and b in head_verts:
            d = (head_verts[a] - head_verts[b]).length
            adj[a].append((b, d))
            adj[b].append((a, d))

    def _dijkstra(seeds: List[int], allowed: Optional[Set[int]] = None) -> Dict[int, float]:
        dist: Dict[int, float] = {}
        pq: List[Tuple[float, int]] = []
        for s in seeds:
            if allowed is None or s in allowed:
                dist[s] = 0.0
                heapq.heappush(pq, (0.0, s))
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e9) + 1e-9:
                continue
            for nxt, w in adj[u]:
                if allowed is not None and nxt not in allowed:
                    continue
                nd = d + w
                if nd < dist.get(nxt, 1e9):
                    dist[nxt] = nd
                    heapq.heappush(pq, (nd, nxt))
        return dist

    # --- 1. Topological Geodesic Partition: Upper Face/Lip vs Lower Jaw/Lip ---
    upper_seeds: List[int] = []
    lower_seeds: List[int] = []
    for vi, p in head_verts.items():
        dx = abs(p.x - mid_x)
        if p.y > jaw_head.y + 0.015:
            continue
        if mouth_c.z + 0.012 <= p.z <= mouth_c.z + 0.060 and dx <= 2.4 * mouth_half_w:
            upper_seeds.append(vi)
        elif chin_p.z - 0.010 <= p.z <= mouth_c.z - 0.011 and dx <= 1.35 * mouth_half_w and p.y <= mouth_c.y + 0.055:
            lower_seeds.append(vi)

    d_up_m = _dijkstra(upper_seeds) if upper_seeds else {}
    d_lo_m = _dijkstra(lower_seeds) if lower_seeds else {}

    geo_jaw_map: Dict[int, float] = {}
    for vi, p in head_verts.items():
        du = d_up_m.get(vi, 1e6)
        dl = d_lo_m.get(vi, 1e6)
        if du + dl < 1e5 and (du + dl) > 1e-6:
            geo_jaw_map[vi] = _smoothstep(0.32, 0.68, du / (du + dl))
        else:
            geo_jaw_map[vi] = 0.0 if p.z >= mouth_c.z else 1.0

    # --- 2. Topological Geodesic Partition: Upper Eyelid vs Lower Eyelid (L & R) ---
    eye_geo: Dict[str, Dict[int, float]] = {"L": {}, "R": {}}
    eye_geom: Dict[str, Dict[str, float]] = {}
    for skey, ec, ulid, llid, brows in (
        ("L", eye_l, up_lid_l, lo_lid_l, brow_pts_l),
        ("R", eye_r, up_lid_r, lo_lid_r, brow_pts_r),
    ):
        if ec is None or ulid is None or llid is None:
            continue
        ap_h = max(0.008, ulid.z - llid.z)
        mid_z = 0.5 * (ulid.z + llid.z)
        # Asymmetric inner vs outer eye half-width (handles wide almond/anime eyes cleanly!)
        inner_w = max(0.18 * ipd, min(0.32 * ipd, abs(ec.x - mid_x) - 0.14 * ipd))
        outer_w = max(0.32 * ipd, min(0.50 * ipd, 1.25 * ap_h))
        half_w = max(inner_w, outer_w)
        brow_z = max([bp.z for _, bp in brows]) if brows else (ulid.z + 0.28 * ipd)
        eye_geom[skey] = {
            "cx": ec.x, "cy": ec.y, "cz": ec.z,
            "up_z": ulid.z, "lo_z": llid.z, "up_y": ulid.y, "lo_y": llid.y,
            "ap_h": ap_h, "mid_z": mid_z, "half_w": half_w,
            "inner_w": inner_w, "outer_w": outer_w, "brow_z": brow_z,
        }
        local_set = {
            vi for vi, p in head_verts.items()
            if abs(p.x - ec.x) <= 1.65 * half_w
            and abs(p.z - mid_z) <= max(1.65 * ap_h, 0.45 * ipd)
            and p.y <= ec.y + 0.015
        }
        up_s = [
            vi for vi in local_set
            if head_verts[vi].y < ec.y
            and abs(head_verts[vi].x - ec.x) <= 0.72 * half_w
            and (ulid.z + 0.003) <= head_verts[vi].z <= (ulid.z + max(0.018, 0.24 * ipd))
        ]
        lo_s = [
            vi for vi in local_set
            if head_verts[vi].y < ec.y
            and abs(head_verts[vi].x - ec.x) <= 0.72 * half_w
            and (llid.z - max(0.018, 0.24 * ipd)) <= head_verts[vi].z <= (llid.z - 0.003)
        ]
        d_eu = _dijkstra(up_s, local_set) if up_s else {}
        d_el = _dijkstra(lo_s, local_set) if lo_s else {}
        emap: Dict[int, float] = {}
        for vi in local_set:
            du = d_eu.get(vi, 1e6)
            dl = d_el.get(vi, 1e6)
            if du + dl < 1e5 and (du + dl) > 1e-6:
                emap[vi] = 1.0 - _smoothstep(0.32, 0.68, du / (du + dl))
            else:
                emap[vi] = 1.0 if head_verts[vi].z >= mid_z else 0.0
        eye_geo[skey] = emap

    # --- 3. Smooth Analytical Facial Weight Field ---
    nose_base_z = (
        min(nose2_p.z - 0.003, nostril_l.z - 0.002)
        if (nose2_p is not None and nostril_l is not None)
        else (ul_c.z + max(0.014, 0.22 * ipd))
    )
    nose_base_z = max(nose_base_z, ul_c.z + max(0.012, 0.16 * ipd))
    chin_span_z = max(0.018, mouth_c.z - chin_p.z)

    # Lip ribbon control nodes in normalized mouth-width coordinate u = (x - mid_x) / mouth_half_w
    ul_ribbon = [
        ("RightMouthCorner", -1.0),
        ("RightUpperLip",    -0.5),
        ("UpperLip",          0.0),
        ("LeftUpperLip",     +0.5),
        ("LeftMouthCorner",  +1.0),
    ]
    ll_ribbon = [
        ("RightMouthCorner", -1.0),
        ("RightLowerLip",    -0.5),
        ("LowerLip",          0.0),
        ("LeftLowerLip",     +0.5),
        ("LeftMouthCorner",  +1.0),
    ]
    ul_ribbon = [(bn, u0) for bn, u0 in ul_ribbon if bn in rig_bone_set]
    ll_ribbon = [(bn, u0) for bn, u0 in ll_ribbon if bn in rig_bone_set]
    lip_sigma_u = 0.38  # Wide B-spline-like overlap across the 5 lip control points!

    # Compute normalized facial sub-weights (summing to 1.0 within each vertex's Head budget)
    face_subweights: Dict[int, Dict[str, float]] = {}

    for vi, p in head_verts.items():
        fw: Dict[str, float] = {}
        dx = abs(p.x - mid_x)
        gj = geo_jaw_map[vi]

        # Front-face guard (expression bones never affect ears/occiput/back of skull)
        front_f = 1.0 - _smoothstep(jaw_head.y - 0.025, jaw_head.y + 0.008, p.y)
        if front_f <= 1e-4:
            face_subweights[vi] = {"Head": 1.0}
            continue

        # --- ZONE A: Eyelids (Spherical Visor Deform Bones + topologically separated almond arch!) ---
        eye_claim = 0.0
        for skey, side, side_sign in (("L", "Left", +1.0), ("R", "Right", -1.0)):
            eg = eye_geom.get(skey)
            if eg is None or vi not in eye_geo[skey]:
                continue
            ul_name = f"{side}UpperLid_Def" if f"{side}UpperLid_Def" in rig_bone_set else f"{side}UpperLid"
            ll_name = f"{side}LowerLid_Def" if f"{side}LowerLid_Def" in rig_bone_set else f"{side}LowerLid"
            # Asymmetric inner vs outer horizontal span (0 at inner canthus, 0 at outer canthus!)
            rel_x = (p.x - eg["cx"]) * side_sign  # <0 toward nose/inner corner, >0 toward temple/outer corner
            w_span = eg["outer_w"] if rel_x >= 0.0 else eg["inner_w"]
            hx = abs(rel_x) / max(1e-4, 1.05 * w_span)
            if hx >= 1.0:
                continue
            # Broad smooth almond arch curtain across eye width, tapering cleanly to 0 at both corners
            arch_x = math.cos(0.5 * math.pi * hx) ** 0.78
            # Front eyelid depth guard (keeps outer + inner lid rim, fades to 0 inside socket back)
            lid_depth = 1.0 - _smoothstep(eg["cy"] - 0.004, eg["cy"] + 0.010, p.y)
            if lid_depth <= 1e-4:
                continue
            g_up = eye_geo[skey][vi]

            # Upper Eyelid Visor: full spherical orbit across rim + upper lid hood, fading cleanly BELOW brow ridge
            if ul_name in rig_bone_set and g_up > 1e-3:
                up_taper_top = eg["up_z"] + 0.52 * max(0.014, eg["brow_z"] - eg["up_z"])
                env_up = 1.0 - _smoothstep(eg["up_z"] + 0.002, up_taper_top, p.z)
                env_up *= _smoothstep(eg["lo_z"] - 0.006, eg["mid_z"], p.z)
                w_ul = 0.98 * g_up * arch_x * env_up * lid_depth
                if w_ul > 1e-4:
                    fw[ul_name] = fw.get(ul_name, 0.0) + w_ul
                    eye_claim += w_ul

            # Lower Eyelid Visor: full spherical orbit at lower rim, smooth taper into upper cheek
            if ll_name in rig_bone_set and (1.0 - g_up) > 1e-3:
                lo_taper_bot = eg["lo_z"] - max(0.012, 0.22 * ipd)
                env_lo = _smoothstep(lo_taper_bot, eg["lo_z"] - 0.001, p.z)
                env_lo *= 1.0 - _smoothstep(eg["mid_z"], eg["up_z"] + 0.006, p.z)
                w_ll = 0.92 * (1.0 - g_up) * arch_x * env_lo * lid_depth
                if w_ll > 1e-4:
                    fw[ll_name] = fw.get(ll_name, 0.0) + w_ll
                    eye_claim += w_ll

        # --- ZONE B: Eyebrows (5-bone smooth elastic brow arch per side!) ---
        brow_claim = 0.0
        for skey, bpts in (("L", brow_pts_l), ("R", brow_pts_r)):
            if not bpts:
                continue
            eg = eye_geom.get(skey)
            min_bz_lid = (eg["up_z"] + 0.34 * max(0.012, eg["brow_z"] - eg["up_z"])) if eg else (mouth_c.z + 0.85 * ipd)
            if p.z < min_bz_lid - 0.005:
                continue
            if eg is not None and p.y > eg["cy"] + 0.005:
                continue
            # Ensure side isolation across nose bridge (smooth fade near mid_x)
            side_sign = +1.0 if skey == "L" else -1.0
            sx_signed = side_sign * (p.x - mid_x)
            if sx_signed < -0.08 * ipd:
                continue
            # Evaluate smooth horizontal Gaussian across the 5 brow bones
            xs_b = [bp.x for _, bp in bpts]
            x_lo_b, x_hi_b = min(xs_b), max(xs_b)
            # Distance outside brow span
            x_excess = 0.0
            if p.x < x_lo_b:
                x_excess = x_lo_b - p.x
            elif p.x > x_hi_b:
                x_excess = p.x - x_hi_b
            lat_b = math.exp(-0.5 * (x_excess / (0.18 * ipd)) ** 2)
            # Interpolate local brow arch Z at vertex X
            b_ws = []
            sigma_bx = max(0.008, 0.145 * ipd)
            z_arch_acc = 0.0
            bw_sum = 0.0
            for bn, bp in bpts:
                g = math.exp(-0.5 * ((p.x - bp.x) / sigma_bx) ** 2)
                b_ws.append((bn, g))
                z_arch_acc += g * bp.z
                bw_sum += g
            if bw_sum <= 1e-8:
                continue
            z_arch = z_arch_acc / bw_sum
            # Vertical envelope: 0 at eyelid crease, 1 on brow, smooth Gaussian upward into forehead
            below_f = _smoothstep(min_bz_lid, z_arch - 0.03 * ipd, p.z)
            above_f = 1.0 if p.z <= z_arch else math.exp(-0.5 * ((p.z - z_arch) / (0.20 * ipd)) ** 2)
            side_f = _smoothstep(-0.04 * ipd, 0.14 * ipd, sx_signed)
            brow_depth = 1.0 - _smoothstep((eg["cy"] if eg else jaw_head.y) - 0.015, (eg["cy"] if eg else jaw_head.y) + 0.008, p.y)
            s_brow = 0.92 * below_f * above_f * lat_b * side_f * brow_depth * max(0.0, 1.0 - eye_claim)
            if s_brow > 1e-4:
                for bn, g in b_ws:
                    wb = s_brow * (g / bw_sum)
                    if wb > 1e-4:
                        fw[bn] = fw.get(bn, 0.0) + wb
                        brow_claim += wb

        # --- ZONE C: Lips & Mouth Corners (C²-smooth 5-bone ribbon — ZERO fangs!) ---
        u = (p.x - mid_x) / mouth_half_w
        abs_u = abs(u)
        mouth_depth_f = 1.0 - _smoothstep(mouth_corner_y + 0.014, mouth_corner_y + 0.044, p.y)
        lat_lip = 1.0 - _smoothstep(0.95, 1.85, abs_u)

        s_ul = 0.0
        s_ll = 0.0
        if lat_lip > 1e-4 and mouth_depth_f > 1e-4:
            # Upper Lip Ribbon (gated strictly by 1 - gj so zero lower-lip bleed!)
            if (1.0 - gj) > 1e-3 and ul_ribbon:
                env_ul = 1.0 - _smoothstep(ul_c.z + 0.002, nose_base_z, p.z)
                env_ul *= _smoothstep(mouth_c.z - 0.022, mouth_c.z - 0.006, p.z)
                s_ul = 0.96 * (1.0 - gj) * env_ul * lat_lip * mouth_depth_f
                if s_ul > 1e-4:
                    gs = [(bn, math.exp(-0.5 * ((u - u0) / lip_sigma_u) ** 2)) for bn, u0 in ul_ribbon]
                    g_tot = sum(g for _, g in gs)
                    if g_tot > 1e-9:
                        for bn, g in gs:
                            w = s_ul * (g / g_tot)
                            if w > 1e-4:
                                fw[bn] = fw.get(bn, 0.0) + w

            # Lower Lip Ribbon (gated strictly by gj so zero upper-lip bleed!)
            if gj > 1e-3 and ll_ribbon:
                ll_bot_z = ll_c.z - 0.48 * chin_span_z
                env_ll = _smoothstep(ll_bot_z, ll_c.z - 0.002, p.z)
                env_ll *= 1.0 - _smoothstep(mouth_c.z + 0.006, mouth_c.z + 0.022, p.z)
                s_ll = 0.96 * gj * env_ll * lat_lip * mouth_depth_f
                if s_ll > 1e-4:
                    gs = [(bn, math.exp(-0.5 * ((u - u0) / lip_sigma_u) ** 2)) for bn, u0 in ll_ribbon]
                    g_tot = sum(g for _, g in gs)
                    if g_tot > 1e-9:
                        for bn, g in gs:
                            w = s_ll * (g / g_tot)
                            if w > 1e-4:
                                fw[bn] = fw.get(bn, 0.0) + w

        # --- ZONE D: Jaw, Chin & Chin1 (smooth mandible envelope — ZERO chin dimples!) ---
        lat_j = 1.0 - _smoothstep(1.15 * mouth_half_w, 2.35 * mouth_half_w, dx)
        depth_j = 1.0 - _smoothstep(mouth_c.y + 0.048, jaw_head.y + 0.015, p.y)
        bot_j = _smoothstep(jaw_tail.z - 0.032, jaw_tail.z - 0.005, p.z)
        top_j = 1.0 - _smoothstep(mouth_c.z + 0.014, mouth_c.z + 0.034, p.z)
        mandible_env = lat_j * depth_j * bot_j * top_j

        s_jaw_total = 0.95 * gj * mandible_env
        rem_jaw = max(0.0, s_jaw_total - s_ll)
        if rem_jaw > 1e-4:
            # Soft wide Chin / Chin1 sculpt weights blended smoothly into Jaw
            w_c1 = 0.0
            w_c0 = 0.0
            if "Chin1" in rig_bone_set and chin1_p is not None:
                c1_x = math.exp(-0.5 * (dx / (0.85 * mouth_half_w)) ** 2)
                c1_z = math.exp(-0.5 * ((p.z - chin1_p.z) / (0.36 * chin_span_z)) ** 2)
                w_c1 = 0.50 * c1_x * c1_z * mouth_depth_f
            if "Chin" in rig_bone_set and chin_p is not None:
                c0_x = math.exp(-0.5 * (dx / (0.95 * mouth_half_w)) ** 2)
                c0_z = math.exp(-0.5 * ((p.z - chin_p.z) / (0.42 * chin_span_z)) ** 2)
                w_c0 = 0.50 * c0_x * c0_z * mouth_depth_f
            c_sum = w_c0 + w_c1
            if c_sum > 0.65:
                sc = 0.65 / c_sum
                w_c0 *= sc
                w_c1 *= sc
            if w_c1 * rem_jaw > 1e-4:
                fw["Chin1"] = fw.get("Chin1", 0.0) + w_c1 * rem_jaw
            if w_c0 * rem_jaw > 1e-4:
                fw["Chin"] = fw.get("Chin", 0.0) + w_c0 * rem_jaw
            w_jaw = max(0.0, 1.0 - w_c0 - w_c1) * rem_jaw
            if w_jaw > 1e-4:
                fw["Jaw"] = fw.get("Jaw", 0.0) + w_jaw

        # --- ZONE E: Soft Cheeks & Nose (strictly within remaining Head budget!) ---
        claimed = sum(fw.values())
        rem_head = max(0.0, 1.0 - claimed)
        if rem_head > 0.03 and front_f > 0.05:
            extra_acc: Dict[str, float] = {}
            # Upper Cheeks (below lower lid, above mouth corner)
            for cname, cp, skey in (
                ("LeftCheekUpper",  cheek_up_l, "L"),
                ("RightCheekUpper", cheek_up_r, "R"),
            ):
                if cp is not None and cname in rig_bone_set:
                    eg = eye_geom.get(skey)
                    below_lid = (1.0 - _smoothstep(eg["lo_z"] - 0.008, eg["lo_z"] + 0.002, p.z)) if eg else 1.0
                    d2 = (p - cp).length_squared
                    sig = 0.32 * ipd
                    w = 0.55 * math.exp(-0.5 * d2 / (sig * sig)) * below_lid * (1.0 - gj) * front_f
                    if w > 1e-3:
                        extra_acc[cname] = w

            # Lower Cheeks (lateral to mouth corners)
            for cname, cp in (("LeftCheekLower", cheek_lo_l), ("RightCheekLower", cheek_lo_r)):
                if cp is not None and cname in rig_bone_set:
                    d2 = (p - cp).length_squared
                    sig = 0.34 * ipd
                    w = 0.50 * math.exp(-0.5 * d2 / (sig * sig)) * front_f
                    if w > 1e-3:
                        extra_acc[cname] = w

            # Nose & Nostrils (strictly above upper lip!)
            above_ul = _smoothstep(ul_c.z + 0.003, nose_base_z + 0.003, p.z)
            if above_ul > 1e-3:
                for nname, np_pos, sig_f, peak in (
                    ("Nose",         nose_p,    0.15, 0.45),
                    ("Nose1",        nose1_p,   0.15, 0.50),
                    ("Nose2",        nose2_p,   0.15, 0.58),
                    ("LeftNostril",  nostril_l, 0.12, 0.60),
                    ("RightNostril", nostril_r, 0.12, 0.60),
                ):
                    if np_pos is not None and nname in rig_bone_set:
                        d2 = (p - np_pos).length_squared
                        sig = sig_f * ipd
                        w = peak * math.exp(-0.5 * d2 / (sig * sig)) * above_ul * front_f
                        if w > 1e-3:
                            extra_acc[nname] = w

            ex_tot = sum(extra_acc.values())
            if ex_tot > 1e-4:
                # Softly cap combined cheek+nose pull at 0.72 of remaining Head budget
                ex_scale = min(1.0, 0.72 / ex_tot) * rem_head
                for bn, w in extra_acc.items():
                    fw[bn] = fw.get(bn, 0.0) + w * ex_scale

        # Normalize into [0, 1] with remainder going to rigid Head
        tot_f = sum(fw.values())
        if tot_f > 1.0:
            inv = 1.0 / tot_f
            for bn in list(fw.keys()):
                fw[bn] *= inv
        elif 1.0 - tot_f > 1e-4:
            fw["Head"] = fw.get("Head", 0.0) + (1.0 - tot_f)

        face_subweights[vi] = fw

    # --- 4. Seam-Respecting Topological Laplacian Weight Polish (2 passes) ---
    # Smooths weights ONLY across edges that stay on the same side of mouth & eye seams!
    eye_geo_l = eye_geo.get("L", {})
    eye_geo_r = eye_geo.get("R", {})
    smooth_adj: Dict[int, List[int]] = {}
    for vi in head_verts:
        gj_a = geo_jaw_map[vi]
        el_a = eye_geo_l.get(vi, -1.0)
        er_a = eye_geo_r.get(vi, -1.0)
        nbs = []
        for nb, _d in adj[vi]:
            if abs(gj_a - geo_jaw_map[nb]) > 0.22:
                continue
            el_b = eye_geo_l.get(nb, -1.0)
            if el_a >= 0.0 and el_b >= 0.0 and abs(el_a - el_b) > 0.22:
                continue
            er_b = eye_geo_r.get(nb, -1.0)
            if er_a >= 0.0 and er_b >= 0.0 and abs(er_a - er_b) > 0.22:
                continue
            nbs.append(nb)
        if nbs:
            smooth_adj[vi] = nbs

    for _ in range(2):
        next_sub: Dict[int, Dict[str, float]] = {}
        for vi, fw in face_subweights.items():
            nbs = smooth_adj.get(vi)
            if not nbs:
                next_sub[vi] = fw
                continue
            acc: Dict[str, float] = {bn: 0.68 * w for bn, w in fw.items()}
            nb_scale = 0.32 / len(nbs)
            for nb in nbs:
                for bn, w in face_subweights[nb].items():
                    acc[bn] = acc.get(bn, 0.0) + nb_scale * w
            # Keep top 5 bones cleanly normalized
            top = sorted(((bn, w) for bn, w in acc.items() if w > 1e-4), key=lambda kv: -kv[1])[:5]
            ts = sum(w for _, w in top)
            next_sub[vi] = {bn: w / ts for bn, w in top} if ts > 1e-9 else {"Head": 1.0}
        face_subweights = next_sub

    # Commit main-skin head weights (combining smoothly with original Neck/body weights!)
    final_main_weights: Dict[int, List[Tuple[str, float]]] = {}
    modified = 0
    for vi, fw in face_subweights.items():
        w_h = orig_head_w[vi]
        combined: Dict[str, float] = dict(orig_other_w[vi])
        for bn, sw in fw.items():
            combined[bn] = combined.get(bn, 0.0) + w_h * sw
        top = sorted(((bn, w) for bn, w in combined.items() if w > 1e-4), key=lambda kv: -kv[1])[:5]
        ts = sum(w for _, w in top)
        if ts <= 1e-9:
            top = [("Head", 1.0)]
            ts = 1.0
        norm_list = [(bn, w / ts) for bn, w in top]
        final_main_weights[vi] = norm_list

        v = me.vertices[vi]
        keep_names = {bn for bn, _ in norm_list}
        for g in list(v.groups):
            bn = idx_to_name.get(g.group, "")
            if bn in rig_bone_set and bn not in keep_names:
                vg_by_name[bn].remove([vi])
        for bn, bw in norm_list:
            vg_by_name[bn].add([vi], bw, "REPLACE")
        modified += 1

    # --- 5. Glue Loose Head Islands (Eyelashes, Tear Caruncles) Root-to-Tip onto Main Skin! ---
    loose_head_islands = []
    for isl in islands[1:]:
        if isl["center"].z >= neck_z - 0.05:
            loose_head_islands.append(isl)
    # Also handle any vertices excluded via eyelash material slot that weren't in islands[1:]
    loose_handled: Set[int] = set()
    for isl in loose_head_islands:
        loose_handled.update(isl["vert_indices"])
    extra_lash_verts = [
        v.index for v in me.vertices
        if v.index not in main_verts and v.index not in loose_handled and (body_mw @ v.co).z >= neck_z - 0.05
    ]
    if extra_lash_verts:
        loose_head_islands.append({"vert_indices": extra_lash_verts})

    if loose_head_islands and final_main_weights:
        skin_indices = list(final_main_weights.keys())
        kd = KDTree(len(skin_indices))
        for k_i, svi in enumerate(skin_indices):
            kd.insert(head_verts[svi], k_i)
        kd.balance()

        # Build edge adjacency for loose islands so eyelash tips inherit their OWN root's eyelid weight!
        loose_all: Set[int] = set()
        for isl in loose_head_islands:
            loose_all.update(isl["vert_indices"])
        loose_adj: Dict[int, List[Tuple[int, float]]] = {vi: [] for vi in loose_all}
        loose_pos: Dict[int, Vector] = {vi: body_mw @ me.vertices[vi].co for vi in loose_all}
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            if a in loose_adj and b in loose_adj:
                d = (loose_pos[a] - loose_pos[b]).length
                loose_adj[a].append((b, d))
                loose_adj[b].append((a, d))

        for isl in loose_head_islands:
            iverts = list(isl["vert_indices"])
            if not iverts:
                continue
            # Measure distance from every island vertex to nearest main-skin vertex
            nearest_skin: Dict[int, Tuple[int, float]] = {}
            for vi in iverts:
                _co, k_i, dist = kd.find(loose_pos[vi])
                nearest_skin[vi] = (skin_indices[k_i], dist)

            # Identify root vertices touching/closest to the skin (<= min_dist + 3.0mm or closest 25%)
            dists_sorted = sorted(d for _, d in nearest_skin.values())
            root_thresh = max(dists_sorted[0] + 0.0030, dists_sorted[max(0, int(0.25 * (len(dists_sorted) - 1)))])
            roots = [vi for vi in iverts if nearest_skin[vi][1] <= root_thresh + 1e-6]

            # Multi-source Dijkstra along the island's own edges to map every lash tip to its exact root!
            root_owner: Dict[int, int] = {}
            dist_isl: Dict[int, float] = {}
            pq: List[Tuple[float, int, int]] = []
            for rvi in roots:
                dist_isl[rvi] = 0.0
                root_owner[rvi] = rvi
                heapq.heappush(pq, (0.0, rvi, rvi))
            while pq:
                d, u, owner = heapq.heappop(pq)
                if d > dist_isl.get(u, 1e9) + 1e-9:
                    continue
                for nxt, ew in loose_adj.get(u, ()):
                    nd = d + ew
                    if nd < dist_isl.get(nxt, 1e9):
                        dist_isl[nxt] = nd
                        root_owner[nxt] = owner
                        heapq.heappush(pq, (nd, nxt, owner))

            for vi in iverts:
                rvi = root_owner.get(vi, vi)
                skin_vi = nearest_skin[rvi][0]
                norm_list = final_main_weights[skin_vi]
                v = me.vertices[vi]
                keep_names = {bn for bn, _ in norm_list}
                for g in list(v.groups):
                    bn = idx_to_name.get(g.group, "")
                    if bn in rig_bone_set and bn not in keep_names:
                        vg_by_name[bn].remove([vi])
                for bn, bw in norm_list:
                    vg_by_name[bn].add([vi], bw, "REPLACE")
                modified += 1

    return modified


def _point_seg_dist_and_t(p: Vector, a: Vector, b: Vector) -> Tuple[float, float]:
    ab = b - a
    len_sq = ab.length_squared
    if len_sq < 1e-12:
        return (p - a).length, 0.0
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    proj = a + ab * t
    return (p - proj).length, t


def _isolate_finger_weights(body_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> int:
    """Eliminate cross-finger heat-diffusion weight leaks (e.g. Ring <-> Pinky webbing/tearing).

    Vertices on a finger shaft (past the knuckle webbing) are strictly isolated to their
    single closest finger chain (1/2/3), while palm/webbing saddles keep smooth Hand + *1 blends
    with zero distal (*2/*3) neighbor bleeding.
    """
    mesh = body_obj.data
    mw_mesh = body_obj.matrix_world
    mw_arm = arm_obj.matrix_world
    vgroups = body_obj.vertex_groups
    vg_by_name = {vg.name: vg for vg in vgroups}
    bones = arm_obj.data.bones
    finger_names = ("Thumb", "Index", "Middle", "Ring", "Pinky")
    cleaned = 0

    for side in ("Left", "Right"):
        hand_name = f"{side}Hand"
        hand_vg = vg_by_name.get(hand_name)
        finger_chains: Dict[str, List[Tuple[str, int, Vector, Vector]]] = {}
        vg_to_finger: Dict[int, Tuple[str, int]] = {}

        for fn in finger_names:
            chain = []
            for p_idx in (1, 2, 3):
                bname = f"{side}Hand{fn}{p_idx}"
                b = bones.get(bname)
                if b is None:
                    continue
                vg = vg_by_name.get(bname)
                if vg is None:
                    vg = vgroups.new(name=bname)
                    vg_by_name[bname] = vg
                h_w = mw_arm @ b.head_local
                t_w = mw_arm @ b.tail_local
                chain.append((bname, vg.index, h_w, t_w))
                vg_to_finger[vg.index] = (fn, p_idx)
            if chain:
                finger_chains[fn] = chain

        if len(finger_chains) < 2:
            continue

        all_finger_vg_idxs = set(vg_to_finger.keys())
        max_finger_len = max(
            ((ch[-1][3] - ch[0][2]).length for ch in finger_chains.values()),
            default=0.075,
        )
        max_finger_dist = max(0.032, 0.55 * max_finger_len)

        for v in mesh.vertices:
            cur_w: Dict[int, float] = {}
            finger_w_sum = 0.0
            for g in v.groups:
                if g.weight > 1e-4:
                    cur_w[g.group] = g.weight
                    if g.group in all_finger_vg_idxs:
                        finger_w_sum += g.weight
            if finger_w_sum <= 1e-4:
                continue

            p = mw_mesh @ v.co
            best_fn = None
            best_d = 1e9
            best_t_chain = 0.0
            for fn, chain in finger_chains.items():
                d_min = 1e9
                for _bn, _vgi, hw, tw in chain:
                    d, _ = _point_seg_dist_and_t(p, hw, tw)
                    if d < d_min:
                        d_min = d
                if d_min < best_d:
                    best_d = d_min
                    best_fn = fn
                    # Projection along entire finger chain (knuckle -> tip)
                    _, best_t_chain = _point_seg_dist_and_t(p, chain[0][2], chain[-1][3])

            if best_fn is None:
                continue

            # Guard: vertices far outside the hand must NEVER be hijacked by stray finger heat bleed!
            if best_d > max_finger_dist:
                if finger_w_sum < 0.20:
                    stripped = False
                    for gi in list(cur_w.keys()):
                        if gi in all_finger_vg_idxs:
                            vgroups[gi].remove([v.index])
                            cur_w.pop(gi, None)
                            stripped = True
                    if stripped and cur_w:
                        tot = sum(cur_w.values())
                        if tot > 1e-6:
                            for gi, wt in cur_w.items():
                                vgroups[gi].add([v.index], wt / tot, "REPLACE")
                continue

            best_chain = finger_chains[best_fn]
            best_vgs = [item[1] for item in best_chain]
            changed = False

            # Smooth ramp across the knuckle webbing saddle [0.04 .. 0.22]:
            #   - t >= 0.22 (finger shaft & tip): 0.0 neighbor finger weight (100% isolated!)
            #   - 0.04 < t < 0.22 (webbing transition): smooth cosine fade of neighbor *1 weight (0% *2/*3)
            #   - t <= 0.04 (palm/knuckle base): keep smooth Hand + *1 blend, still 0% neighbor *2/*3
            if best_t_chain >= 0.22:
                neighbor_keep = 0.0
            elif best_t_chain > 0.04:
                u_ramp = (best_t_chain - 0.04) / 0.18
                neighbor_keep = 0.5 * (1.0 + math.cos(math.pi * u_ramp))
            else:
                neighbor_keep = 1.0

            for gi in list(cur_w.keys()):
                info = vg_to_finger.get(gi)
                if info is None or info[0] == best_fn:
                    continue
                # Distal phalanges (*2, *3) must NEVER leak onto another finger at any t!
                if info[1] >= 2 or neighbor_keep <= 1e-4:
                    vgroups[gi].remove([v.index])
                    cur_w.pop(gi, None)
                    changed = True
                elif neighbor_keep < 0.999:
                    cur_w[gi] *= neighbor_keep
                    changed = True

            if best_t_chain >= 0.34 and hand_vg is not None and hand_vg.index in cur_w:
                hand_vg.remove([v.index])
                cur_w.pop(hand_vg.index, None)
                changed = True

            if best_t_chain >= 0.14 and best_d <= 0.40 * max_finger_len:
                best_sum = sum(cur_w.get(gi, 0.0) for gi in best_vgs)
                if best_sum < 0.25:
                    # Vertex was misassigned by heat diffusion -> assign clean smooth phalanx weights!
                    for gi in list(cur_w.keys()):
                        vgroups[gi].remove([v.index])
                    cur_w.clear()
                    # Map t in [0..1] across 3 phalanges (0..0.44, 0.44..0.76, 0.76..1.0)
                    if len(best_vgs) == 3:
                        if best_t_chain < 0.34:
                            cur_w[best_vgs[0]] = 1.0
                        elif best_t_chain < 0.54:
                            a = (best_t_chain - 0.34) / 0.20
                            cur_w[best_vgs[0]] = 1.0 - a
                            cur_w[best_vgs[1]] = a
                        elif best_t_chain < 0.66:
                            cur_w[best_vgs[1]] = 1.0
                        elif best_t_chain < 0.86:
                            a = (best_t_chain - 0.66) / 0.20
                            cur_w[best_vgs[1]] = 1.0 - a
                            cur_w[best_vgs[2]] = a
                        else:
                            cur_w[best_vgs[2]] = 1.0
                    else:
                        cur_w[best_vgs[0]] = 1.0
                    changed = True

            if changed and cur_w:
                tot = sum(cur_w.values())
                if tot > 1e-6:
                    for gi, wt in cur_w.items():
                        vgroups[gi].add([v.index], wt / tot, "REPLACE")
                cleaned += 1

        # 2-pass topology-aware weight smoothing on hand/finger vertices (preserves strict shaft isolation!)
        hand_verts_set = set()
        v_own_finger: Dict[int, str] = {}
        v_is_shaft: Dict[int, bool] = {}
        for v in mesh.vertices:
            f_sum = 0.0
            for g in v.groups:
                if g.weight > 1e-4 and g.group in all_finger_vg_idxs:
                    f_sum += g.weight
            if f_sum < 0.08:
                continue
            p = mw_mesh @ v.co
            b_fn, b_d, b_t = None, 1e9, 0.0
            for fn, chain in finger_chains.items():
                d_min = min(_point_seg_dist_and_t(p, hw, tw)[0] for _bn, _vgi, hw, tw in chain)
                if d_min < b_d:
                    b_d = d_min
                    b_fn = fn
                    _, b_t = _point_seg_dist_and_t(p, chain[0][2], chain[-1][3])
            if b_fn is not None and b_d <= max_finger_dist:
                hand_verts_set.add(v.index)
                v_own_finger[v.index] = b_fn
                v_is_shaft[v.index] = (b_t >= 0.20)

        if hand_verts_set:
            h_adj: Dict[int, List[int]] = {vi: [] for vi in hand_verts_set}
            for e in mesh.edges:
                a, b = e.vertices[0], e.vertices[1]
                if a in h_adj and b in h_adj:
                    # Never diffuse weights across two DIFFERENT finger shafts!
                    if v_is_shaft.get(a, False) and v_is_shaft.get(b, False) and v_own_finger.get(a) != v_own_finger.get(b):
                        continue
                    h_adj[a].append(b)
                    h_adj[b].append(a)

            w_cache: Dict[int, Dict[int, float]] = {}
            for vi in hand_verts_set:
                w_cache[vi] = {g.group: g.weight for g in mesh.vertices[vi].groups if g.weight > 1e-4}

            for _ in range(2):
                next_cache: Dict[int, Dict[int, float]] = {}
                for vi, cw in w_cache.items():
                    nbs = h_adj[vi]
                    if not nbs:
                        next_cache[vi] = cw
                        continue
                    own_fn = v_own_finger.get(vi)
                    shaft = v_is_shaft.get(vi, False)
                    acc: Dict[int, float] = {gi: wt * 0.55 for gi, wt in cw.items()}
                    nb_scale = 0.45 / float(len(nbs))
                    for nb in nbs:
                        for gi, wt in w_cache[nb].items():
                            info = vg_to_finger.get(gi)
                            if info is not None and own_fn is not None and info[0] != own_fn:
                                if shaft or info[1] >= 2:
                                    continue
                            acc[gi] = acc.get(gi, 0.0) + wt * nb_scale
                    # Keep top 4 influences cleanly normalized (matches glTF 4-joint limit!)
                    top4 = sorted(((gi, wt) for gi, wt in acc.items() if wt > 1e-3), key=lambda x: -x[1])[:4]
                    tot = sum(wt for _, wt in top4)
                    next_cache[vi] = {gi: wt / tot for gi, wt in top4} if tot > 1e-6 else cw
                w_cache = next_cache

            for vi, nw in w_cache.items():
                old_groups = [g.group for g in mesh.vertices[vi].groups]
                for gi in old_groups:
                    if gi not in nw:
                        vgroups[gi].remove([vi])
                for gi, wt in nw.items():
                    vgroups[gi].add([vi], wt, "REPLACE")

    return cleaned


def _skin_body_mesh(
    context,
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    clean_old: bool = True,
) -> Dict[str, int]:
    """Bind body_obj with clean 2-pass skinning:
      1. Blender Heat Diffusion on Body + 30 Fingers + Neck + Head
      2. Studio geodesic/ribbon facial skinning for Jaw + 33 Facial Expression bones + glued eyelashes
    """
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

    # Temporarily disable deform on Root, Eyes, Teeth, Tongue, Hair_* AND (when facial rig is active)
    # Jaw + all 33 tiny facial surface bones so Pass-1 Heat Diffusion gives pristine Body+Fingers+Head weights!
    has_face_rig = ("Head" in all_rig_bones and "Jaw" in all_rig_bones and "UpperLip" in all_rig_bones)
    facial_pass2_bones = (set(FACIAL_SURFACE_BONES) | {"Jaw"}) if has_face_rig else set()

    saved_deform: Dict[str, bool] = {}
    for b in arm_obj.data.bones:
        if b.name in NON_BODY_SKIN_BONES or b.name in facial_pass2_bones or b.name.startswith("Hair_"):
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

        # Pass 1B: Isolate finger shaft weights per finger (eliminates Ring<->Pinky webbing/tearing!)
        _isolate_finger_weights(body_obj, arm_obj)

        # Pass 2: Studio geodesic + smooth ribbon facial skinning for Jaw + 33 face expression bones + eyelashes!
        if has_face_rig:
            _paint_smooth_facial_weights(body_obj, arm_obj)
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

    # Build KDTree strictly over the main skinned body surface island (ignoring protruding eyelashes!)
    islands = get_mesh_islands(src_body)
    main_v_set: Set[int] = set(islands[0]["vert_indices"]) if islands else set(range(len(src_me.vertices)))
    lash_slots = {idx for idx, mat in enumerate(src_me.materials) if mat is not None and "lash" in mat.name.lower()}
    if lash_slots:
        skin_mat_v: Set[int] = set()
        for poly in src_me.polygons:
            if poly.material_index not in lash_slots:
                skin_mat_v.update(poly.vertices)
        if skin_mat_v:
            main_v_set = main_v_set & skin_mat_v
    src_indices = sorted(main_v_set) if main_v_set else list(range(len(src_me.vertices)))

    kd = KDTree(len(src_indices))
    src_weights: List[List[Tuple[str, float]]] = []
    for k_i, vi in enumerate(src_indices):
        v = src_me.vertices[vi]
        kd.insert(src_mw @ v.co, k_i)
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
            k_nb = 12 if any(k in nl for k in ("occlusion", "lusion", "tearline", "tear_line")) else 4
            _transfer_body_weights_kdtree(
                body_obj, obj, arm_obj,
                clean_old=props.clean_old_armatures,
                k_neighbors=k_nb,
            )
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
    # Select bundled 1:1 Nova Cap preset (query registered RNA enum_items first so
    # hybrid dev/extension environments never mismatch preset paths!)
    if hasattr(scene, "blendcap_retarget_preset"):
        try:
            candidates = []
            prop = scene.bl_rna.properties.get("blendcap_retarget_preset")
            if prop is not None and getattr(prop, "enum_items", None):
                candidates = [(it.identifier, it.name) for it in prop.enum_items]
            if not candidates:
                from .. import retarget as _retarget
                for it in _retarget.get_combined_preset_items(scene, context):
                    if it and isinstance(it, tuple):
                        candidates.append((it[0], it[1]))
            for ident, label in candidates:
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

    # 8. Clean up all temporary Smart Markers, Hair Guide Markers & 3D Overlay Lines after successful bind!
    try:
        from .markers import clear_all_markers
        clear_all_markers()
    except Exception:
        pass
    try:
        from .hair_rig import clear_custom_hair_guides
        clear_custom_hair_guides()
    except Exception:
        pass
    try:
        from .hair_wizard import clear_hair_guide_curves
        clear_hair_guide_curves()
    except Exception:
        pass
    try:
        from .marker_overlay import tag_view3d_redraw
        tag_view3d_redraw(context)
    except Exception:
        pass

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
