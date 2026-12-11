"""Studio Hair Rigging Wizard — Skull-Distance Mobility Paint, Per-Card Detection & Editable Guide Curves.

Implements the film-grade 4-step Hair Setup Pipeline:
  Step 1: Select Hair target(s) — single object, multiple objects, or a Blender Collection.
  Step 2: Auto-Paint `NC_Hair_Mobility` heatmap (Blue=0.0 locked to Head skull -> Green -> Red=1.0 free tips)
          and open Weight Paint so the user can directly brush which parts animate or stay locked.
  Step 3: Detect EVERY hair-card island inside the active mobility mask, trace each card's exact root->tip
          spine, cluster parallel cards into layered clumps (or 1:1 per card when count <= target), and
          display real editable Blender Curve guide lines (`NC_HCURVE_*`) the user can tweak or delete.
  Step 4: Confirm curves -> build Hair_* chains (with optional Bendy Bones) + card-pure mobility skinning
          + optional non-destructive Outside-Surface 0%-Clip Safety Shield!
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .hair_rig import (
    _add_hair_object_unique,
    _collect_hair_world_points,
    _estimate_skull_ellipsoid,
    _find_body_mesh_fallback,
    _is_valid_selected_hair,
    auto_detect_hair_objects,
    clear_custom_hair_guides,
    get_assigned_hair_objects,
    get_selected_hair_objects,
)
from .markers import (
    ensure_object_in_view_layer,
    safe_deselect_all,
    safe_object_mode,
    unexclude_collection_in_view_layer,
)

HAIR_MOBILITY_VG = "NC_Hair_Mobility"
HAIR_CURVE_COLLECTION = "NovaCap_Hair_Curves"
HAIR_CURVE_PREFIX = "NC_HCURVE_"


# ---------------------------------------------------------------------------
# Fast Vectorized Helpers (Union-Find Islands, Smoothstep, Resampling, K-Means++)
# ---------------------------------------------------------------------------
def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = max(1e-6, edge1 - edge0)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def find_mesh_islands_fast(mesh: bpy.types.Mesh) -> List[np.ndarray]:
    """Return connected vertex islands as a list of int32 numpy index arrays, largest-first."""
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return []
    n_edges = len(mesh.edges)
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if n_edges > 0:
        ev = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", ev)
        ev = ev.reshape(n_edges, 2)
        for a, b in ev.tolist():
            ra = _find(a)
            rb = _find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

    groups: Dict[int, List[int]] = {}
    for i in range(n_verts):
        r = _find(i)
        groups.setdefault(r, []).append(i)

    islands = [np.asarray(v, dtype=np.int32) for v in groups.values()]
    islands.sort(key=lambda arr: -len(arr))
    return islands


def find_hair_cards_smart(mesh: bpy.types.Mesh) -> Tuple[List[np.ndarray], bool]:
    """Detect individual hair cards cleanly on BOTH disconnected card meshes AND welded/merged hair-card meshes.

    Many production hair assets (e.g. CC4 / Reallusion / FBX with Merge-by-Distance) weld touching edges
    between hair cards, collapsing thousands of cards into 1 giant non-manifold island plus a handful of
    tiny stray flyaways. Whenever a single island holds >25% of vertices (>=1,200v), this splits that giant
    island along UV seams & non-manifold edges (len(link_faces) != 2), recovering every true hair card!

    Returns (list_of_card_vert_index_arrays, is_welded_cards).
    """
    raw_islands = find_mesh_islands_fast(mesh)
    n_verts = len(mesh.vertices)
    if not raw_islands or n_verts == 0:
        return raw_islands, False

    giant_thresh = max(180, int(0.25 * n_verts))
    has_giant = any(len(isl) >= giant_thresh for isl in raw_islands)
    if not has_giant or len(mesh.polygons) < 16:
        return raw_islands, False

    # Split giant welded island(s) into UV-continuous manifold face sheets via fast bmesh traversal
    import bmesh as _bm

    giant_vert_set: Set[int] = set()
    kept_islands: List[np.ndarray] = []
    for isl in raw_islands:
        if len(isl) >= giant_thresh:
            giant_vert_set.update(isl.tolist())
        else:
            kept_islands.append(isl)

    bm = _bm.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    uv_lay = bm.loops.layers.uv.active

    # Cache rounded loop UVs per face for fast O(1) UV-seam checks across shared edges
    face_uv_maps: List[Optional[Dict[int, Tuple[int, int]]]] = [None] * len(bm.faces)
    if uv_lay is not None:
        for f in bm.faces:
            # Only cache for faces belonging to giant island(s)
            if f.verts and f.verts[0].index in giant_vert_set:
                face_uv_maps[f.index] = {
                    lp.vert.index: (int(round(lp[uv_lay].uv.x * 10000.0)), int(round(lp[uv_lay].uv.y * 10000.0)))
                    for lp in f.loops
                }

    face_vis = set()
    split_cards: List[np.ndarray] = []
    for f in bm.faces:
        if f.index in face_vis or not f.verts or f.verts[0].index not in giant_vert_set:
            continue
        stack = [f]
        face_vis.add(f.index)
        card_vset: Set[int] = set()
        while stack:
            cf = stack.pop()
            for v in cf.verts:
                card_vset.add(v.index)
            c_uv = face_uv_maps[cf.index]
            for e in cf.edges:
                # Non-manifold edges (3+ faces) or boundary edges ALWAYS separate distinct hair cards!
                if len(e.link_faces) != 2:
                    continue
                nf = e.link_faces[0] if e.link_faces[1] == cf else e.link_faces[1]
                if nf.index in face_vis:
                    continue
                if c_uv is not None:
                    n_uv = face_uv_maps[nf.index]
                    if n_uv is not None:
                        v0i, v1i = e.verts[0].index, e.verts[1].index
                        if c_uv.get(v0i) != n_uv.get(v0i) or c_uv.get(v1i) != n_uv.get(v1i):
                            continue
                face_vis.add(nf.index)
                stack.append(nf)
        if len(card_vset) >= 4:
            split_cards.append(np.asarray(sorted(card_vset), dtype=np.int32))
    bm.free()

    # Only adopt the UV/manifold split if it cleanly decomposed the giant blob into multiple cards!
    if len(split_cards) >= 6:
        all_cards = split_cards + kept_islands
        all_cards.sort(key=lambda arr: -len(arr))
        return all_cards, True

    return raw_islands, False


def _resample_polyline(pts: Sequence[Vector], n_out: int) -> List[Vector]:
    """Arc-length resample a 3D polyline to exactly `n_out` evenly spaced points."""
    if not pts:
        return []
    if len(pts) == 1 or n_out <= 1:
        return [pts[0].copy()]
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + (pts[i] - pts[i - 1]).length)
    total = cum[-1]
    if total < 1e-6:
        return [pts[0].copy() for _ in range(n_out)]

    out: List[Vector] = [pts[0].copy()]
    seg_idx = 0
    for k in range(1, n_out - 1):
        target = total * (k / float(n_out - 1))
        while seg_idx + 1 < len(cum) - 1 and cum[seg_idx + 1] < target:
            seg_idx += 1
        s0, s1 = cum[seg_idx], cum[seg_idx + 1]
        denom = max(1e-8, s1 - s0)
        frac = max(0.0, min(1.0, (target - s0) / denom))
        out.append(pts[seg_idx].lerp(pts[seg_idx + 1], frac))
    out.append(pts[-1].copy())
    return out


def _kmeans_pp_deterministic(
    features: np.ndarray,
    k: int,
    weights: Optional[np.ndarray] = None,
    max_iter: int = 24,
) -> np.ndarray:
    """Deterministic K-Means++ clustering returning integer cluster labels in [0, k)."""
    n = len(features)
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=np.int32)
    if k >= n:
        return np.arange(n, dtype=np.int32)

    w = np.ones(n, dtype=np.float64) if weights is None else np.maximum(1e-3, weights.astype(np.float64))
    feat = features.astype(np.float64)

    # 1. Deterministic K-Means++ initialization (start at highest-weight item, then farthest weighted point)
    centers = np.zeros((k, feat.shape[1]), dtype=np.float64)
    first_idx = int(np.argmax(w))
    centers[0] = feat[first_idx]
    min_d2 = np.sum((feat - centers[0][None, :]) ** 2, axis=1)

    for ci in range(1, k):
        scores = min_d2 * np.sqrt(w)
        nxt = int(np.argmax(scores))
        centers[ci] = feat[nxt]
        d2_new = np.sum((feat - centers[ci][None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        d2 = np.sum((feat[:, None, :] - centers[None, :, :]) ** 2, axis=2)  # (N, K)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                cw = w[mask]
                centers[ci] = np.sum(feat[mask] * cw[:, None], axis=0) / max(1e-9, float(cw.sum()))
            else:
                # Re-seed empty cluster to farthest point from its assigned center
                assigned_d2 = d2[np.arange(n), labels]
                far_i = int(np.argmax(assigned_d2))
                centers[ci] = feat[far_i]
                labels[far_i] = ci

    return labels


# ---------------------------------------------------------------------------
# Step 1: Resolve Hair Targets (Collection / Multi-Select / Assigned / Auto)
# ---------------------------------------------------------------------------
def _iter_collection_objects(col: bpy.types.Collection) -> List[bpy.types.Object]:
    out: List[bpy.types.Object] = []
    seen: Set[int] = set()

    def _walk(c):
        for o in c.objects:
            if o.as_pointer() not in seen:
                seen.add(o.as_pointer())
                out.append(o)
        for child in c.children:
            _walk(child)

    if col is not None:
        _walk(col)
    return out


def resolve_wizard_hair_targets(
    context,
    props=None,
    explicit_targets: Optional[Sequence[bpy.types.Object]] = None,
    prefer_selection: bool = True,
) -> List[bpy.types.Object]:
    """Resolve hair MESH/CURVES targets from explicit list, Hair Collection, viewport selection, or assigned list."""
    if props is None:
        props = context.scene.novacap_autorig

    targets: List[bpy.types.Object] = []
    seen: Set[int] = set()

    def _collect(objs):
        for o in objs:
            if o is None or o.as_pointer() in seen:
                continue
            if o.name not in context.scene.objects:
                continue
            if _is_valid_selected_hair(o, props):
                seen.add(o.as_pointer())
                targets.append(o)

    if explicit_targets is not None:
        _collect(explicit_targets)
    else:
        # 1. Hair Collection picker (if user explicitly chose a Hair Collection)
        hcol = getattr(props, "hair_source_collection", None)
        if hcol is not None:
            _collect(_iter_collection_objects(hcol))
        # 2. Currently selected hair objects in 3D Viewport
        if prefer_selection and not targets:
            _collect(get_selected_hair_objects(context, props))
        # 3. Assigned props.hair_meshes
        if not targets:
            _collect(get_assigned_hair_objects(props, context.scene))
        # 4. Auto-detect fallback
        if not targets:
            _collect(auto_detect_hair_objects(context))

    for o in targets:
        _add_hair_object_unique(props, o)
    return targets


# ---------------------------------------------------------------------------
# Step 2: Auto-Paint Skull-Distance Mobility Mask (`NC_Hair_Mobility`)
# ---------------------------------------------------------------------------
def _build_head_surface_bvh(
    body_obj: Optional[bpy.types.Object],
    skull_c: Vector,
    skull_r: Vector,
) -> Optional[BVHTree]:
    """Build a world-space BVHTree of the character's head/face/neck/upper-shoulder surface."""
    if body_obj is None or body_obj.type != "MESH" or len(body_obj.data.vertices) < 32:
        return None
    me = body_obj.data
    n_v = len(me.vertices)
    co = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n_v, 3)
    mw = np.array(body_obj.matrix_world, dtype=np.float32)
    wco = co @ mw[:3, :3].T + mw[:3, 3]

    z_cut = float(skull_c.z - 3.2 * max(0.06, skull_r.z))
    keep_v = wco[:, 2] >= z_cut
    if not np.any(keep_v):
        return None

    remap = np.full(n_v, -1, dtype=np.int32)
    kept_idxs = np.nonzero(keep_v)[0]
    remap[kept_idxs] = np.arange(len(kept_idxs), dtype=np.int32)
    verts_list = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in wco[kept_idxs]]

    polys_list: List[Tuple[int, ...]] = []
    for poly in me.polygons:
        pvs = poly.vertices
        if all(remap[vi] >= 0 for vi in pvs):
            polys_list.append(tuple(int(remap[vi]) for vi in pvs))
    if not polys_list:
        return None
    return BVHTree.FromPolygons(verts_list, polys_list, all_triangles=False)


def read_hair_mobility_weights(hair_obj: bpy.types.Object) -> Optional[np.ndarray]:
    """Read `NC_Hair_Mobility` vertex weights as float32 array of length N_verts, or None if missing."""
    if hair_obj is None or hair_obj.type != "MESH":
        return None
    vg = hair_obj.vertex_groups.get(HAIR_MOBILITY_VG)
    if vg is None:
        return None
    n = len(hair_obj.data.vertices)
    out = np.zeros(n, dtype=np.float32)
    vg_idx = vg.index
    for v in hair_obj.data.vertices:
        for g in v.groups:
            if g.group == vg_idx:
                out[v.index] = float(g.weight)
                break
    return out


def has_hair_mobility_mask(hair_objs: Sequence[bpy.types.Object]) -> bool:
    return any(
        o is not None and o.type == "MESH" and o.vertex_groups.get(HAIR_MOBILITY_VG) is not None
        for o in hair_objs
    )


def auto_paint_hair_mobility_mask(
    context,
    explicit_targets: Optional[Sequence[bpy.types.Object]] = None,
    enter_weight_paint: bool = True,
) -> Tuple[bool, str, List[bpy.types.Object]]:
    """Auto-paint `NC_Hair_Mobility` heatmap: Blue(0.0)=skull-locked scalp -> Green -> Red(1.0)=free hanging hair."""
    try:
        context.view_layer.update()
    except Exception:
        pass
    safe_object_mode(context)
    props = context.scene.novacap_autorig

    targets = resolve_wizard_hair_targets(context, props, explicit_targets=explicit_targets)
    mesh_targets = [o for o in targets if o.type == "MESH" and len(o.data.vertices) >= 8]
    if not mesh_targets:
        return False, "Select one or more Hair Meshes (or pick a Hair Collection) first.", []

    arm = props.generated_rig
    if arm is not None and arm.name not in context.scene.objects:
        arm = None

    # CRITICAL: Evaluate skull BVH, head ellipsoid & hair vertices strictly in REST pose!
    # (Prevents 30cm mismatch when user runs the Hair Wizard while viewing an animated mocap frame!)
    saved_pose_pos = arm.data.pose_position if (arm and arm.type == "ARMATURE") else None
    if arm is not None and arm.type == "ARMATURE":
        arm.data.pose_position = "REST"
        try:
            context.view_layer.update()
        except Exception:
            pass

    try:
        all_pts = _collect_hair_world_points(mesh_targets)
        skull_c, skull_r = _estimate_skull_ellipsoid(arm, props=props, hair_pts=all_pts)
        sc_np = np.array([skull_c.x, skull_c.y, skull_c.z], dtype=np.float32)
        sr_np = np.array([max(0.045, skull_r.x), max(0.045, skull_r.y), max(0.045, skull_r.z)], dtype=np.float32)
        skull_scale = max(0.45, min(2.0, float(np.mean(sr_np)) / 0.105))

        body = _find_body_mesh_fallback(props)
        head_bvh = _build_head_surface_bvh(body, skull_c, skull_r)

        scalp_margin = float(getattr(props, "hair_mask_scalp_margin", 0.014)) * skull_scale
        falloff = max(0.015 * skull_scale, float(getattr(props, "hair_mask_falloff", 0.075)) * skull_scale)

        total_verts = 0
        total_mobile = 0
        total_locked = 0

        for obj in mesh_targets:
            me = obj.data
            n_v = len(me.vertices)
            co = np.empty(n_v * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(n_v, 3)
            hmw = np.array(obj.matrix_world, dtype=np.float32)
            wco = co @ hmw[:3, :3].T + hmw[:3, 3]

            # 1. Exact distance from skull/head surface (BVH if body exists, plus ellipsoid inside guard)
            ell_d = np.linalg.norm((wco - sc_np[None, :]) / sr_np[None, :], axis=1)
            avg_r = float(np.mean(sr_np))
            d_surf = np.maximum(0.0, (ell_d - 1.0) * avg_r).astype(np.float32)

            if head_bvh is not None:
                for vi in range(n_v):
                    p = Vector((float(wco[vi, 0]), float(wco[vi, 1]), float(wco[vi, 2])))
                    loc, normal, _idx, dist = head_bvh.find_nearest(p)
                    if loc is not None and dist is not None:
                        signed = (p - loc).dot(normal) if normal is not None else dist
                        # Inside or tightly hugging the skull surface -> 0.0
                        d_bvh = 0.0 if signed <= 0.0 else float(dist)
                        # If clearly below the jaw/chin (long hair hanging past neck/shoulders),
                        # use distance from skull center so long wavy hair resting on back/shoulders stays RED!
                        if p.z < skull_c.z - 1.05 * skull_r.z:
                            d_surf[vi] = max(d_bvh, float(max(0.0, (ell_d[vi] - 1.0) * avg_r)))
                        else:
                            d_surf[vi] = d_bvh

            # 2. Smart Card-Aware Blue -> Green -> Red gradient (supports BOTH separate cards AND welded UV cards!)
            islands, is_welded_cards = find_hair_cards_smart(me)
            mob_sum = np.zeros(n_v, dtype=np.float32)
            mob_cnt = np.zeros(n_v, dtype=np.float32)
            is_card_mesh = len(islands) >= 2

            for v_idxs in islands:
                if len(v_idxs) == 0:
                    continue
                pts_i = wco[v_idxs]
                ds_i = d_surf[v_idxs]
                ed_i = ell_d[v_idxs]

                mn_co = pts_i.min(axis=0)
                mx_co = pts_i.max(axis=0)
                diag = float(np.linalg.norm(mx_co - mn_co))
                med_co = np.median(pts_i, axis=0)
                max_ds = float(ds_i.max())

                # Detect front forehead bangs (sit closer to forehead skin than back ponytail!)
                is_bang = (
                    float(med_co[1]) < skull_c.y - 0.35 * skull_r.y
                    and float(med_co[2]) > skull_c.z - 1.10 * skull_r.z
                )
                eff_margin = scalp_margin * (0.42 if is_bang else 1.0)
                eff_falloff = falloff * (0.65 if is_bang else 1.0)

                w_dist = _smoothstep_np(eff_margin, eff_margin + eff_falloff, ds_i)

                if is_card_mesh and len(v_idxs) >= 4:
                    # Tiny or completely scalp-hugging card (scalp cap / bun base) -> 100% Blue (0.0)!
                    if max_ds <= eff_margin * 1.05 and diag < 0.045 * skull_scale:
                        w_card = np.zeros(len(v_idxs), dtype=np.float32)
                    elif max_ds <= 0.0035 * skull_scale and not is_bang:
                        w_card = np.zeros(len(v_idxs), dtype=np.float32)
                    else:
                        # Card root anchor = closest-to-crown/skull 15% vertices on this card
                        crown_np = np.array([skull_c.x, skull_c.y, skull_c.z + 0.30 * skull_r.z], dtype=np.float32)
                        d_crown = np.linalg.norm(pts_i - crown_np[None, :], axis=1)
                        k_root = max(1, int(math.ceil(0.15 * len(v_idxs))))
                        order_root = np.argsort(ds_i + 0.35 * d_crown)
                        root_co = np.median(pts_i[order_root[:k_root]], axis=0)
                        d_from_root = np.linalg.norm(pts_i - root_co[None, :], axis=1)
                        card_len = max(1e-4, float(np.percentile(d_from_root, 96)))
                        t_card = np.clip(d_from_root / card_len, 0.0, 1.0)

                        if card_len < 0.022 * skull_scale:
                            w_card = np.zeros(len(v_idxs), dtype=np.float32)
                        else:
                            # Smooth root pin (0..22% of card length anchored Blue -> seamless crown parting!)
                            root_ramp = _smoothstep_np(0.06, 0.24, t_card)
                            if is_bang:
                                tip_ramp = _smoothstep_np(0.16, 0.92, t_card)
                                w_card = np.clip(root_ramp * np.maximum(w_dist, 0.78 * tip_ramp), 0.0, 0.88)
                            else:
                                # Long flowing waves / ponytail: root hugs skull Blue, mid->tip ramps smoothly to Red (1.0)!
                                hang_boost = 0.92 * _smoothstep_np(0.16, 0.78, t_card) if (max_ds > eff_margin * 1.15 or card_len > 0.12 * skull_scale) else 0.0
                                w_card = np.clip(root_ramp * np.maximum(w_dist, hang_boost), 0.0, 1.0)
                            # Strict scalp-interior guard ONLY above chin/jawline (long hair resting on shoulders stays free!)
                            upper_scalp = pts_i[:, 2] >= (skull_c.z - 0.55 * skull_r.z)
                            w_card[(ds_i < eff_margin * 0.45) & upper_scalp] = 0.0
                    mob_sum[v_idxs] += w_card
                    mob_cnt[v_idxs] += 1.0
                else:
                    mob_sum[v_idxs] += w_dist
                    mob_cnt[v_idxs] += 1.0

            mob = np.where(mob_cnt > 0.0, mob_sum / np.maximum(1.0, mob_cnt), 0.0).astype(np.float32)

            # On welded/merged hair meshes, apply a smooth continuous crown lock ramp + 10-pass
            # mesh-edge Laplacian diffusion so NO two connected vertices ever jump sharply (e.g. 0.0 -> 0.45)!
            if len(me.edges) > 0:
                ev = np.empty(len(me.edges) * 2, dtype=np.int32)
                me.edges.foreach_get("vertices", ev)
                ev = ev.reshape(-1, 2)
                ea, eb = ev[:, 0], ev[:, 1]
                e_lens = np.linalg.norm(wco[eb] - wco[ea], axis=1)
                e_w = (1.0 / np.maximum(0.002 * skull_scale, e_lens)).astype(np.float32)

                if is_welded_cards:
                    # Continuous crown-lock gate (smoothstep in BOTH skull-distance AND height — zero hard step!)
                    z_crown_blend = _smoothstep_np(
                        skull_c.z - 0.35 * skull_r.z,
                        skull_c.z + 0.15 * skull_r.z,
                        wco[:, 2],
                    )
                    d_crown_free = _smoothstep_np(scalp_margin * 0.65, scalp_margin * 2.25, d_surf)
                    crown_gate = (1.0 - z_crown_blend) + z_crown_blend * d_crown_free
                    mob = (mob * crown_gate).astype(np.float32)

                    deep_scalp = (wco[:, 2] >= (skull_c.z + 0.10 * skull_r.z)) & (d_surf <= 0.0025 * skull_scale)
                    mob[deep_scalp] = 0.0

                    # 10 passes of inverse-length weighted Laplacian diffusion (anchor deep scalp first 7 passes,
                    # then 3 free micro-passes so even the scalp boundary transitions smoothly over 2-3 edge rings!)
                    for it_s in range(10):
                        m_acc = np.zeros(n_v, dtype=np.float32)
                        m_deg = np.zeros(n_v, dtype=np.float32)
                        np.add.at(m_acc, ea, mob[eb] * e_w)
                        np.add.at(m_deg, ea, e_w)
                        np.add.at(m_acc, eb, mob[ea] * e_w)
                        np.add.at(m_deg, eb, e_w)
                        avg_nb = np.where(m_deg > 1e-6, m_acc / np.maximum(1e-6, m_deg), mob)
                        mob = (0.45 * mob + 0.55 * avg_nb).astype(np.float32)
                        if it_s < 7:
                            mob[deep_scalp] = 0.0
                else:
                    # Disconnected cards: edges ONLY connect vertices within the SAME card,
                    # so 3 light passes make each individual card's root->tip gradient silky smooth!
                    for _ in range(3):
                        m_acc = np.zeros(n_v, dtype=np.float32)
                        m_deg = np.zeros(n_v, dtype=np.float32)
                        np.add.at(m_acc, ea, mob[eb] * e_w)
                        np.add.at(m_deg, ea, e_w)
                        np.add.at(m_acc, eb, mob[ea] * e_w)
                        np.add.at(m_deg, eb, e_w)
                        avg_nb = np.where(m_deg > 1e-6, m_acc / np.maximum(1e-6, m_deg), mob)
                        mob = (0.60 * mob + 0.40 * avg_nb).astype(np.float32)

            # Write NC_Hair_Mobility vertex group cleanly without touching any bone groups!
            vg = obj.vertex_groups.get(HAIR_MOBILITY_VG)
            if vg is None:
                vg = obj.vertex_groups.new(name=HAIR_MOBILITY_VG)
            else:
                vg.remove(list(range(n_v)))
            for vi in range(n_v):
                w_val = float(mob[vi])
                if w_val > 1e-4:
                    vg.add([vi], w_val, "REPLACE")
                else:
                    vg.add([vi], 0.0, "REPLACE")
            obj.vertex_groups.active_index = vg.index

            total_verts += n_v
            total_mobile += int(np.sum(mob >= float(props.hair_mask_threshold)))
            total_locked += int(np.sum(mob < 0.02))
    finally:
        if arm is not None and saved_pose_pos is not None:
            arm.data.pose_position = saved_pose_pos
            try:
                context.view_layer.update()
            except Exception:
                pass

    props.hair_wizard_step = 2

    # Switch to Weight Paint mode on the first hair mesh in interactive Blender so user sees Blue->Red!
    if enter_weight_paint and not bpy.app.background:
        primary = mesh_targets[0]
        if ensure_object_in_view_layer(context, primary):
            safe_deselect_all(context)
            primary.select_set(True)
            context.view_layer.objects.active = primary
            try:
                bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
            except Exception:
                pass

    pct_mob = (100.0 * total_mobile / max(1, total_verts))
    names = ", ".join(o.name for o in mesh_targets)
    msg = (
        f"Auto-painted Mobility Mask on [{names}]: {pct_mob:.0f}% animated (Green-Red), "
        f"{total_locked} scalp verts locked Blue. Edit in Weight Paint if needed, then click Confirm & Detect Cards."
    )
    props.status_message = msg
    return True, msg, mesh_targets


# ---------------------------------------------------------------------------
# Step 3: Per-Card Detection, Smart Clump Clustering & Editable Blender Curves
# ---------------------------------------------------------------------------
def _get_or_create_curve_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    col = bpy.data.collections.get(HAIR_CURVE_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(HAIR_CURVE_COLLECTION)
    if col.name not in scene.collection.children:
        try:
            scene.collection.children.link(col)
        except RuntimeError:
            pass
    if bpy.context and getattr(bpy.context, "view_layer", None):
        unexclude_collection_in_view_layer(bpy.context, col)
    return col


def clear_hair_guide_curves() -> int:
    """Remove all NC_HCURVE_* editable hair guide curve objects from the scene."""
    removed = 0
    for obj in list(bpy.data.objects):
        if obj.get("novacap_hair_curve") or obj.name.startswith(HAIR_CURVE_PREFIX):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0 and isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)
            removed += 1
    col = bpy.data.collections.get(HAIR_CURVE_COLLECTION)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)
    return removed


def count_hair_guide_curves(scene: Optional[bpy.types.Scene] = None) -> int:
    sc = scene or getattr(bpy.context, "scene", None)
    if sc is None:
        return 0
    return sum(1 for o in sc.objects if o.type == "CURVE" and o.get("novacap_hair_curve"))


def _trace_card_centerline(
    pts_w: np.ndarray,
    mob_w: np.ndarray,
    skull_c: Vector,
    segments: int,
    skull_r: Optional[Vector] = None,
) -> Optional[Tuple[List[Vector], float]]:
    """Trace an exact (segments+1) root->tip centerline through a hair card island's world vertices."""
    if len(pts_w) < 4:
        return None
    rz = float(skull_r.z) if skull_r is not None else 0.10
    # Anchor distance to upper crown/scalp (not lower neck!) so hanging ponytail cards always root at the top tie!
    crown_np = np.array([skull_c.x, skull_c.y, skull_c.z + 0.35 * rz], dtype=np.float32)
    d_crown = np.linalg.norm(pts_w - crown_np[None, :], axis=1)
    z_min = float(pts_w[:, 2].min())

    # Root = lowest mobility + closest to upper crown + higher Z tie-breaker (for uniform-mobility loose cards)
    root_score = mob_w * 2.2 + d_crown - 0.55 * (pts_w[:, 2] - z_min)
    k_root = max(1, min(6, int(math.ceil(0.15 * len(pts_w)))))
    root_idx = np.argsort(root_score)[:k_root]
    root_np = np.median(pts_w[root_idx], axis=0)
    root_pt = Vector((float(root_np[0]), float(root_np[1]), float(root_np[2])))

    # Tip = farthest vertices from root (biased toward lower/outer hanging end)
    d_root = np.linalg.norm(pts_w - root_np[None, :], axis=1)
    p96 = float(np.percentile(d_root, 96))
    if p96 < 0.022:
        return None
    far_mask = d_root >= p96 * 0.88
    tip_np = np.median(pts_w[far_mask], axis=0)
    tip_pt = Vector((float(tip_np[0]), float(tip_np[1]), float(tip_np[2])))

    # Sanity guard: if tip ended up significantly higher AND closer to upper crown than root, swap cleanly!
    crown_v = Vector((float(crown_np[0]), float(crown_np[1]), float(crown_np[2])))
    if tip_pt.z > root_pt.z + 0.02 and (tip_pt - crown_v).length < (root_pt - crown_v).length + 0.015:
        root_pt, tip_pt = tip_pt, root_pt
        root_np = np.array([root_pt.x, root_pt.y, root_pt.z], dtype=np.float32)

    chord = tip_pt - root_pt
    chord_len = chord.length
    if chord_len < 0.022:
        return None

    axis = np.array([chord.x / chord_len, chord.y / chord_len, chord.z / chord_len], dtype=np.float32)
    proj = (pts_w - root_np[None, :]) @ axis

    # Measure perpendicular half-width of card for natural self-collision radius estimation
    perp = (pts_w - root_np[None, :]) - proj[:, None] * axis[None, :]
    perp_r = float(np.percentile(np.linalg.norm(perp, axis=1), 75))

    poly: List[Vector] = [root_pt]
    for i in range(1, segments):
        t = i / float(segments)
        t0 = chord_len * max(0.0, t - 0.55 / segments)
        t1 = chord_len * min(1.0, t + 0.55 / segments)
        sl = pts_w[(proj >= t0) & (proj <= t1)]
        lin = root_pt.lerp(tip_pt, t)
        if len(sl) >= 2:
            med = np.median(sl, axis=0)
            p = Vector((float(med[0]), float(med[1]), float(med[2])))
            poly.append(p.lerp(lin, 0.22))
        else:
            poly.append(lin)
    poly.append(tip_pt)

    # Light Laplacian polish on interior joints
    if len(poly) >= 3:
        sm = [poly[0]]
        for i in range(1, len(poly) - 1):
            sm.append(poly[i].lerp(0.5 * (poly[i - 1] + poly[i + 1]), 0.25))
        sm.append(poly[-1])
        poly = sm

    return poly, perp_r


def _sanitize_guide_polyline(pts: List[Vector]) -> List[Vector]:
    """Ensure a guide curve progresses smoothly root->tip with zero V-loops or hairpin kinks."""
    if len(pts) < 3:
        return pts
    out = [p.copy() for p in pts]
    root_p = out[0]
    tip_p = out[-1]
    chord = tip_p - root_p
    chord_len = chord.length
    if chord_len < 1e-4:
        return out
    chord_u = chord / chord_len

    # 1. Enforce monotonic forward progress along the root->tip chord (prevents V-loops!)
    n_seg = len(out) - 1
    prev_proj = 0.0
    for i in range(1, n_seg):
        rel = out[i] - root_p
        pr = rel.dot(chord_u)
        min_pr = prev_proj + (chord_len * 0.25 / n_seg)
        max_pr = chord_len - (chord_len * 0.25 * (n_seg - i) / n_seg)
        if pr < min_pr:
            out[i] = out[i] + chord_u * (min_pr - pr)
            pr = min_pr
        elif pr > max_pr:
            out[i] = out[i] - chord_u * (pr - max_pr)
            pr = max_pr
        prev_proj = pr

    # 2. Smooth any sharp interior kink (> ~65 deg bend) cleanly without moving root or tip
    for _ in range(4):
        changed = False
        for i in range(1, len(out) - 1):
            v0 = out[i] - out[i - 1]
            v1 = out[i + 1] - out[i]
            if v0.length > 1e-5 and v1.length > 1e-5:
                if v0.normalized().dot(v1.normalized()) < 0.42:
                    mid = 0.5 * (out[i - 1] + out[i + 1])
                    out[i] = out[i].lerp(mid, 0.55)
                    changed = True
        if not changed:
            break
    return out


def _create_hair_guide_curve_object(
    scene: bpy.types.Scene,
    chain_name: str,
    pts: Sequence[Vector],
    source_name: str,
    clump_radius: float,
    avg_mob: float,
    card_count: int,
    is_bang: bool,
    color_rgba: Tuple[float, float, float, float],
) -> bpy.types.Object:
    """Create a sleek editable 3D Blender Curve object representing one Hair_* guide chain."""
    col = _get_or_create_curve_collection(scene)
    cname_clean = re.sub(r"[^A-Za-z0-9_]", "_", chain_name).strip("_") or "Strand"
    obj_name = f"{HAIR_CURVE_PREFIX}{cname_clean}"

    cdata = bpy.data.curves.new(name=obj_name, type="CURVE")
    cdata.dimensions = "3D"
    cdata.resolution_u = 4
    cdata.bevel_depth = 0.0024 if is_bang else 0.0030
    cdata.bevel_resolution = 2
    cdata.use_fill_caps = True

    spline = cdata.splines.new(type="POLY")
    spline.points.add(max(0, len(pts) - 1))
    for i, p in enumerate(pts):
        spline.points[i].co = (float(p.x), float(p.y), float(p.z), 1.0)

    obj = bpy.data.objects.new(obj_name, cdata)
    col.objects.link(obj)
    obj.show_in_front = True
    obj.hide_render = True
    obj.color = color_rgba

    # Lightweight distinct viewport material so curves read clearly in Solid/Material/Rendered views
    mat_key = "NC_HairCurve_Bang" if is_bang else "NC_HairCurve_Main"
    mat = bpy.data.materials.get(mat_key)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_key)
        mat.diffuse_color = color_rgba
    if len(cdata.materials) == 0:
        cdata.materials.append(mat)

    obj["novacap_hair_curve"] = True
    obj["novacap_hair_chain"] = cname_clean
    obj["novacap_hair_source"] = source_name
    obj["novacap_hair_radius"] = float(max(0.006, min(0.035, clump_radius)))
    obj["novacap_hair_mobility"] = float(max(0.1, min(1.0, avg_mob)))
    obj["novacap_hair_card_count"] = int(max(1, card_count))
    obj["novacap_hair_is_bang"] = bool(is_bang)
    return obj


def _sanitize_mesh_prefix(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    if len(clean) > 12:
        clean = clean[:12].rstrip("_")
    return clean or "Hair"


def detect_hair_cards_and_build_guide_curves(
    context,
    explicit_targets: Optional[Sequence[bpy.types.Object]] = None,
) -> Tuple[bool, str, Dict[str, List[Vector]], int]:
    """Detect every active hair card inside `NC_Hair_Mobility`, cluster by accuracy, and build editable Blender Curves."""
    try:
        context.view_layer.update()
    except Exception:
        pass
    safe_object_mode(context)
    props = context.scene.novacap_autorig

    targets = resolve_wizard_hair_targets(
        context, props, explicit_targets=explicit_targets, prefer_selection=False
    )
    mesh_targets = [o for o in targets if o.type == "MESH" and len(o.data.vertices) >= 8]
    if not mesh_targets:
        return False, "No Hair Meshes assigned. Select your hair in Step 1 first.", {}, 0

    # Auto-paint mobility mask if any target doesn't have NC_Hair_Mobility yet
    missing_mask = [o for o in mesh_targets if o.vertex_groups.get(HAIR_MOBILITY_VG) is None]
    if missing_mask:
        auto_paint_hair_mobility_mask(context, explicit_targets=missing_mask, enter_weight_paint=False)

    arm = props.generated_rig
    if arm is not None and arm.name not in context.scene.objects:
        arm = None

    # CRITICAL: Evaluate hair cards & guide curves strictly in REST pose!
    saved_pose_pos = arm.data.pose_position if (arm and arm.type == "ARMATURE") else None
    if arm is not None and arm.type == "ARMATURE":
        arm.data.pose_position = "REST"
        try:
            context.view_layer.update()
        except Exception:
            pass

    try:
        all_pts = _collect_hair_world_points(mesh_targets)
        skull_c, skull_r = _estimate_skull_ellipsoid(arm, props=props, hair_pts=all_pts)
        body = _find_body_mesh_fallback(props)
        head_bvh = _build_head_surface_bvh(body, skull_c, skull_r)

        def _project_polyline_outside_head(pts_in: List[Vector], min_gap: float = 0.004) -> List[Vector]:
            """Prevent chord-averaged guide curves from dipping inside the curved skull/face surface!"""
            if head_bvh is None:
                return pts_in
            out_pts: List[Vector] = []
            for p in pts_in:
                loc, no, _idx, dist = head_bvh.find_nearest(p)
                if loc is not None and no is not None and dist is not None and dist < 0.08:
                    sd = (p - loc).dot(no)
                    if sd < min_gap:
                        out_pts.append(p + no * (min_gap - sd))
                        continue
                out_pts.append(p)
            return out_pts

        segments = max(2, min(12, int(props.hair_chain_segments)))
        target_chains = max(1, min(120, int(props.hair_target_chains)))
        threshold = float(getattr(props, "hair_mask_threshold", 0.12))

        # Extract per-card candidates grouped into buckets: (obj_name, is_bang) -> list of card dicts
        buckets: Dict[Tuple[str, bool], List[dict]] = {}
        total_detected_cards = 0

        for obj in mesh_targets:
            me = obj.data
            n_v = len(me.vertices)
            co = np.empty(n_v * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(n_v, 3)
            hmw = np.array(obj.matrix_world, dtype=np.float32)
            wco = co @ hmw[:3, :3].T + hmw[:3, 3]

            mob = read_hair_mobility_weights(obj)
            if mob is None:
                mob = np.ones(n_v, dtype=np.float32)

            islands, is_welded = find_hair_cards_smart(me)
            is_card_mesh = len(islands) >= 2
            skull_scale = max(0.45, min(2.0, float((skull_r.x + skull_r.y + skull_r.z) / 3.0) / 0.105))

            if is_card_mesh and not is_welded:
                # Disconnected separate hair cards (e.g. ponytail + bangs cards): trace per-card!
                raw_cards: List[dict] = []
                for v_idxs in islands:
                    if len(v_idxs) < 4:
                        continue
                    m_i = mob[v_idxs]
                    if float(m_i.max()) < threshold:
                        continue
                    pts_i = wco[v_idxs]
                    traced = _trace_card_centerline(pts_i, m_i, skull_c, segments, skull_r=skull_r)
                    if traced is None:
                        continue
                    poly, perp_r = traced
                    card_len = (poly[-1] - poly[0]).length
                    mid_p = poly[len(poly) // 2]
                    is_bang = (
                        mid_p.y < skull_c.y - 0.32 * skull_r.y
                        and mid_p.z > skull_c.z - 1.15 * skull_r.z
                    )
                    active_m = m_i[m_i >= threshold * 0.5]
                    avg_mob = float(np.mean(active_m)) if len(active_m) else float(m_i.mean())
                    raw_cards.append({
                        "poly": poly,
                        "len": card_len,
                        "area": float(len(v_idxs)),
                        "avg_mob": avg_mob,
                        "radius": max(0.007, perp_r),
                        "is_bang": is_bang,
                        "obj_name": obj.name,
                    })
                # Filter out tiny stub fragments when main hair has long cards (keeps guide chains full-length!)
                if len(raw_cards) >= 12:
                    med_len = float(np.median([c["len"] for c in raw_cards]))
                    filtered = [c for c in raw_cards if c["is_bang"] or c["len"] >= med_len * 0.38]
                    if len(filtered) >= max(4, target_chains // 2):
                        raw_cards = filtered
                for c in raw_cards:
                    buckets.setdefault((obj.name, c["is_bang"]), []).append(c)
                    total_detected_cards += 1
            else:
                # Continuous / Welded / Layered Hair Curtain (e.g. merged wavy hair cards or sculpted hair):
                # Build FULL-LENGTH SCALP-TO-TIP 360-degree Azimuthal Sector Guide Chains!
                # Every single chain roots cleanly on the scalp hairline/crown and spans the full curtain length
                # (ZERO floating mid-back rigid roots, ZERO overlapping 5cm vs 30cm chain collisions!).
                sc_arr = np.array([skull_c.x, skull_c.y, skull_c.z], dtype=np.float32)
                sr_arr = np.array([max(0.045, skull_r.x), max(0.045, skull_r.y), max(0.045, skull_r.z)], dtype=np.float32)

                # Include root-transition vertices (mob >= 0.025) so every chain starts right on the scalp!
                act_idx = np.nonzero(mob >= max(0.025, threshold * 0.25))[0]
                if len(act_idx) < 12:
                    act_idx = np.nonzero(mob >= 0.01)[0]
                if len(act_idx) < 12:
                    continue

                pts_a = wco[act_idx]
                mob_a = mob[act_idx]
                rel = pts_a - sc_arr[None, :]
                # Azimuth around head: 0 = center back (+Y), +pi/2 = right (+X), -pi/2 = left (-X), +-pi = center front (-Y)
                az = np.arctan2(rel[:, 0], rel[:, 1])

                # Detect genuine short front forehead bangs vs long parted curtain hair:
                # Short bangs live strictly in front of the forehead/eyes and do NOT extend below chin level!
                front_zone = (
                    (pts_a[:, 1] < skull_c.y - 0.48 * skull_r.y)
                    & (np.abs(pts_a[:, 0] - skull_c.x) < 0.78 * skull_r.x)
                    & (pts_a[:, 2] > skull_c.z - 0.85 * skull_r.z)
                    & (mob_a >= threshold)
                )
                # Only treat as separate bangs bucket if there is substantial forehead fringe (>= 1.5% of active verts)
                # AND it isn't just a few tiny wisps of a center-parted long curtain!
                n_front = int(np.sum(front_zone))
                has_real_bangs = n_front >= max(80, int(0.025 * len(act_idx)))

                def _build_full_curtain_sector(
                    s_pts: np.ndarray,
                    s_mob: np.ndarray,
                    is_bang_sec: bool,
                ) -> Optional[dict]:
                    if len(s_pts) < 8:
                        return None
                # 1. Root anchor: scalp-exit hairline/parting vertices where hair transitions from locked -> mobile!
                    # (Never bury root_pt 11cm deep inside the frozen crown cap when hair hugs the skull!)
                    crown_pt = np.array([skull_c.x, skull_c.y, skull_c.z + 0.45 * skull_r.z], dtype=np.float32)
                    d_cr = np.linalg.norm(s_pts - crown_pt[None, :], axis=1)
                    z_max = float(s_pts[:, 2].max())
                    # Target vertices right at the scalp-release collar (mob ~ 0.08..0.28, high Z, near skull)
                    mob_collar = np.abs(s_mob - 0.14)
                    root_sc = mob_collar * 2.4 + d_cr * 1.1 + (z_max - s_pts[:, 2]) * 1.1
                    k_r = max(4, min(40, int(math.ceil(0.08 * len(s_pts)))))
                    r_idx = np.argsort(root_sc)[:k_r]
                    root_np = np.median(s_pts[r_idx], axis=0)
                    root_pt = Vector((float(root_np[0]), float(root_np[1]), float(root_np[2])))

                    # 2. Tip anchor: lowest/farthest flowing tips in this wedge (full hanging hem!)
                    d_r = np.linalg.norm(s_pts - root_np[None, :], axis=1)
                    # Combine distance from root + downward hang so tips always reach the true bottom hem
                    tip_sc = d_r + 0.45 * np.maximum(0.0, root_np[2] - s_pts[:, 2])
                    p94 = float(np.percentile(tip_sc, 94))
                    if p94 < 0.030 * skull_scale:
                        return None
                    far_m = tip_sc >= p94 * 0.90
                    tip_np = np.median(s_pts[far_m], axis=0)
                    tip_pt = Vector((float(tip_np[0]), float(tip_np[1]), float(tip_np[2])))

                    chord = tip_pt - root_pt
                    chord_len = chord.length
                    if chord_len < 0.030 * skull_scale:
                        return None

                    axis = np.array([chord.x / chord_len, chord.y / chord_len, chord.z / chord_len], dtype=np.float32)
                    proj = (s_pts - root_np[None, :]) @ axis
                    perp = (s_pts - root_np[None, :]) - proj[:, None] * axis[None, :]
                    perp_r = float(np.percentile(np.linalg.norm(perp, axis=1), 65))

                    # 3. Trace smooth median spine through ALL layers of this azimuthal curtain wedge
                    poly: List[Vector] = [root_pt]
                    for si in range(1, segments):
                        t = si / float(segments)
                        half_win = max(0.65 / segments, 0.10)
                        t0 = chord_len * max(0.0, t - half_win)
                        t1 = chord_len * min(1.0, t + half_win)
                        sl = s_pts[(proj >= t0) & (proj <= t1)]
                        lin = root_pt.lerp(tip_pt, t)
                        if len(sl) >= 4:
                            med = np.median(sl, axis=0)
                            p = Vector((float(med[0]), float(med[1]), float(med[2])))
                            poly.append(p.lerp(lin, 0.20))
                        else:
                            poly.append(lin)
                    poly.append(tip_pt)

                    # Polish interior smoothness
                    for _ in range(2):
                        sm = [poly[0]]
                        for si in range(1, len(poly) - 1):
                            sm.append(poly[si].lerp(0.5 * (poly[si - 1] + poly[si + 1]), 0.30))
                        sm.append(poly[-1])
                        poly = sm

                    act_m = s_mob[s_mob >= threshold * 0.5]
                    return {
                        "poly": poly,
                        "area": float(len(s_pts)),
                        "avg_mob": float(np.mean(act_m)) if len(act_m) else float(s_mob.mean()),
                        "radius": max(0.008 * skull_scale, min(0.028 * skull_scale, perp_r * 0.55)),
                        "is_bang": is_bang_sec,
                        "obj_name": obj.name,
                    }

                # Partition main curtain into equal-mass azimuthal wedges around the 360-deg head!
                k_bang = max(2, min(4, int(round(target_chains * (n_front / max(1, len(act_idx))) * 1.4)))) if has_real_bangs else 0
                k_main = max(4, target_chains - k_bang)

                if has_real_bangs:
                    b_pts = pts_a[front_zone]
                    b_mob = mob_a[front_zone]
                    b_x = b_pts[:, 0]
                    b_edges = np.quantile(b_x, np.linspace(0.0, 1.0, k_bang + 1))
                    for bi in range(k_bang):
                        if bi < k_bang - 1:
                            bm = (b_x >= b_edges[bi]) & (b_x < b_edges[bi + 1])
                        else:
                            bm = (b_x >= b_edges[bi]) & (b_x <= b_edges[bi + 1])
                        sec = _build_full_curtain_sector(b_pts[bm], b_mob[bm], is_bang_sec=True)
                        if sec is not None:
                            buckets.setdefault((obj.name, True), []).append(sec)
                            total_detected_cards += max(1, len(islands) // max(1, target_chains))

                main_mask = ~front_zone if has_real_bangs else np.ones(len(act_idx), dtype=bool)
                m_pts = pts_a[main_mask]
                m_mob = mob_a[main_mask]
                m_az = az[main_mask]
                if len(m_pts) >= 16:
                    # Quantile wedges in azimuth [-pi, +pi] -> uniform density 360-deg fan with ZERO overlap!
                    # Slight overlap padding (+-18% wedge width) gives silky coherent cross-sector splines!
                    az_edges = np.quantile(m_az, np.linspace(0.0, 1.0, k_main + 1))
                    for wi in range(k_main):
                        lo = float(az_edges[wi])
                        hi = float(az_edges[wi + 1])
                        pad = 0.15 * max(0.05, hi - lo)
                        if wi == 0:
                            wm = m_az <= hi + pad
                        elif wi == k_main - 1:
                            wm = m_az >= lo - pad
                        else:
                            wm = (m_az >= lo - pad) & (m_az <= hi + pad)
                        sec = _build_full_curtain_sector(m_pts[wm], m_mob[wm], is_bang_sec=False)
                        if sec is not None:
                            buckets.setdefault((obj.name, False), []).append(sec)
                    if is_welded:
                        total_detected_cards = max(total_detected_cards, len(islands))
                    else:
                        total_detected_cards += k_main

        props.hair_detected_cards_count = total_detected_cards
        if total_detected_cards == 0:
            return (
                False,
                "No active hair cards found above Active Cutoff. Paint Red/Green on movable hair in Step 2 (or lower Active Cutoff).",
                {},
                0,
            )

        # Allocate target_chains quota across buckets proportionally (each active bucket gets >= 1 chain!)
        bucket_keys = sorted(buckets.keys(), key=lambda kb: (kb[1], kb[0]))
        total_cards_all = sum(len(buckets[k]) for k in bucket_keys)
        quotas: Dict[Tuple[str, bool], int] = {}
        if total_cards_all <= target_chains:
            for bk in bucket_keys:
                quotas[bk] = len(buckets[bk])
        else:
            rem = target_chains
            for bk in bucket_keys:
                quotas[bk] = 1
                rem -= 1
            if rem > 0:
                weights_b = [math.sqrt(len(buckets[bk])) for bk in bucket_keys]
                w_tot = max(1e-6, sum(weights_b))
                for bk, wb in zip(bucket_keys, weights_b):
                    extra = int(round(rem * (wb / w_tot)))
                    quotas[bk] = min(len(buckets[bk]), quotas[bk] + extra)
                cur_tot = sum(quotas.values())
                while cur_tot > target_chains:
                    biggest = max(bucket_keys, key=lambda bk: quotas[bk])
                    if quotas[biggest] <= 1:
                        break
                    quotas[biggest] -= 1
                    cur_tot -= 1
                while cur_tot < min(target_chains, total_cards_all):
                    candidates = [bk for bk in bucket_keys if quotas[bk] < len(buckets[bk])]
                    if not candidates:
                        break
                    best_bk = max(candidates, key=lambda bk: len(buckets[bk]) - quotas[bk])
                    quotas[best_bk] += 1
                    cur_tot += 1

        # Clear old guide curves & legacy sphere guides so viewport stays super clean!
        clear_hair_guide_curves()
        clear_custom_hair_guides()

        final_chains: Dict[str, List[Vector]] = {}
        multi_obj = len({bk[0] for bk in bucket_keys}) > 1

        for (obj_name, is_bang) in bucket_keys:
            cards = buckets[(obj_name, is_bang)]
            k_q = max(1, min(len(cards), quotas[(obj_name, is_bang)]))

            if k_q >= len(cards):
                cluster_groups = [[c] for c in cards]
            else:
                feat_rows = []
                w_rows = []
                for c in cards:
                    p = c["poly"]
                    pr = p[0]
                    pm = p[len(p) // 2]
                    pt = p[-1]
                    feat_rows.append([
                        pr.x * 1.25, pr.y * 1.25, pr.z * 1.25,
                        pm.x, pm.y, pm.z,
                        pt.x * 1.15, pt.y * 1.15, pt.z * 1.15,
                    ])
                    w_rows.append(c["area"])
                labels = _kmeans_pp_deterministic(
                    np.asarray(feat_rows, dtype=np.float64),
                    k_q,
                    weights=np.asarray(w_rows, dtype=np.float64),
                )
                cluster_groups = []
                for ci in range(k_q):
                    grp = [cards[j] for j in range(len(cards)) if labels[j] == ci]
                    if grp:
                        cluster_groups.append(grp)

            cluster_groups.sort(
                key=lambda grp: (
                    -sum(c["poly"][len(c["poly"]) // 2].x for c in grp) / len(grp),
                    sum(c["poly"][len(c["poly"]) // 2].y for c in grp) / len(grp),
                )
            )

            eff_segs = max(2, min(segments, 4)) if is_bang else segments
            prefix_base = "Bang" if is_bang else (_sanitize_mesh_prefix(obj_name) if multi_obj else "Strand")

            for gi, grp in enumerate(cluster_groups, start=1):
                w_tot = max(1e-6, sum(c["area"] for c in grp))
                ref_card = max(grp, key=lambda c: c["area"])
                ref_vec = ref_card["poly"][-1] - ref_card["poly"][0]
                ref_dir = ref_vec.normalized() if ref_vec.length > 1e-5 else Vector((0.0, 0.0, -1.0))

                n_raw = len(grp[0]["poly"])
                avg_pts: List[Vector] = []
                for pi in range(n_raw):
                    acc = Vector((0.0, 0.0, 0.0))
                    for c in grp:
                        cp = c["poly"]
                        if (cp[-1] - cp[0]).dot(ref_dir) < 0.0:
                            acc += cp[n_raw - 1 - pi] * c["area"]
                        else:
                            acc += cp[pi] * c["area"]
                    avg_pts.append(acc / w_tot)

                avg_pts = _sanitize_guide_polyline(avg_pts)
                avg_pts = _project_polyline_outside_head(avg_pts, min_gap=0.004)
                pts_final = _resample_polyline(avg_pts, eff_segs + 1)
                pts_final = _sanitize_guide_polyline(pts_final)
                pts_final = _project_polyline_outside_head(pts_final, min_gap=0.004)

                mid_c = pts_final[len(pts_final) // 2]
                if len(grp) > 1:
                    spreads = [(c["poly"][len(c["poly"]) // 2] - mid_c).length for c in grp]
                    clump_r = max(0.008, min(0.028, float(np.percentile(spreads, 70)) + 0.005))
                else:
                    clump_r = max(0.007, min(0.020, grp[0]["radius"]))

                avg_mob = sum(c["avg_mob"] * c["area"] for c in grp) / w_tot
                cname = f"{prefix_base}_{gi:02d}"
                while cname in final_chains:
                    gi += 1
                    cname = f"{prefix_base}_{gi:02d}"

                col_rgba = (0.18, 0.88, 1.0, 1.0) if is_bang else (1.0, 0.68, 0.15, 1.0)
                _create_hair_guide_curve_object(
                    context.scene,
                    chain_name=cname,
                    pts=pts_final,
                    source_name=obj_name,
                    clump_radius=clump_r,
                    avg_mob=avg_mob,
                    card_count=len(grp),
                    is_bang=is_bang,
                    color_rgba=col_rgba,
                )
                final_chains[cname] = pts_final

        hcol = bpy.data.collections.get(HAIR_CURVE_COLLECTION)
        if hcol is not None:
            hcol.hide_render = True
            hcol.hide_viewport = False

        props.hair_wizard_step = 3
        msg = (
            f"Detected {total_detected_cards} active hair card(s) -> created {len(final_chains)} editable guide curve(s) "
            f"({segments} bones/chain). Edit curves (Tab/G) or delete (X), then click Confirm & Build Hair Rig."
        )
        props.status_message = msg
        return True, msg, final_chains, total_detected_cards
    finally:
        if arm is not None and saved_pose_pos is not None:
            arm.data.pose_position = saved_pose_pos
            try:
                context.view_layer.update()
            except Exception:
                pass


def get_hair_curve_chains(
    scene: Optional[bpy.types.Scene] = None,
    target_segments: Optional[int] = None,
) -> Tuple[Dict[str, List[Vector]], Dict[str, dict]]:
    """Read all editable `NC_HCURVE_*` Blender Curve guide objects in world space.

    Returns (chains_polylines, chain_metadata) so edited/deleted/duplicated curves map 1:1 to Hair_* bones!
    """
    sc = scene or getattr(bpy.context, "scene", None)
    if sc is None:
        return {}, {}

    curves = [
        o for o in sc.objects
        if o.type == "CURVE" and (o.get("novacap_hair_curve") or o.name.startswith(HAIR_CURVE_PREFIX))
    ]
    curves.sort(key=lambda o: o.name)

    chains: Dict[str, List[Vector]] = {}
    meta: Dict[str, dict] = {}
    for obj in curves:
        if not obj.data or not obj.data.splines:
            continue
        mw = obj.matrix_world
        base_name = str(obj.get("novacap_hair_chain") or obj.name.replace(HAIR_CURVE_PREFIX, ""))
        base_name = re.sub(r"[^A-Za-z0-9_]", "_", base_name).strip("_") or "Strand"

        for si, spline in enumerate(obj.data.splines):
            raw_pts: List[Vector] = []
            if spline.type == "BEZIER":
                for bp in spline.bezier_points:
                    raw_pts.append(mw @ bp.co.copy())
            else:
                for pt in spline.points:
                    raw_pts.append(mw @ Vector((pt.co.x, pt.co.y, pt.co.z)))
            if len(raw_pts) < 2:
                continue

            # Preserve exact point count if already matches, or resample if user edited/drew BEZIER/NURBS
            if target_segments is not None and (spline.type != "POLY" or len(raw_pts) != target_segments + 1):
                is_bang = bool(obj.get("novacap_hair_is_bang", False))
                eff_s = max(2, min(target_segments, 4)) if is_bang else target_segments
                pts = _resample_polyline(raw_pts, eff_s + 1)
            else:
                pts = raw_pts

            cname = base_name if si == 0 else f"{base_name}_S{si + 1}"
            # Handle user Shift+D duplicated curves gracefully without colliding names!
            if cname in chains:
                suffix = 2
                while f"{cname}_{suffix:02d}" in chains:
                    suffix += 1
                cname = f"{cname}_{suffix:02d}"

            chains[cname] = pts
            meta[cname] = {
                "source": str(obj.get("novacap_hair_source", "")),
                "radius": float(obj.get("novacap_hair_radius", 0.012)),
                "mobility": float(obj.get("novacap_hair_mobility", 0.85)),
                "card_count": int(obj.get("novacap_hair_card_count", 1)),
                "is_bang": bool(obj.get("novacap_hair_is_bang", "bang" in cname.lower())),
            }

    return chains, meta


# ---------------------------------------------------------------------------
# Step 4 Helper: Non-Destructive 0%-Clip Outside-Surface Safety Shield
# ---------------------------------------------------------------------------
def apply_hair_safety_shield(
    hair_obj: bpy.types.Object,
    body_obj: Optional[bpy.types.Object],
    props,
    remove: bool = False,
) -> bool:
    """Attach/remove `NovaCap_HairShield` (OUTSIDE_SURFACE Shrinkwrap) + gentle Corrective Smooth on hair_obj."""
    if hair_obj is None or hair_obj.type != "MESH":
        return False

    if remove or body_obj is None or body_obj.type != "MESH" or body_obj == hair_obj:
        removed = False
        for mname in ("NovaCap_HairShield",):
            m = hair_obj.modifiers.get(mname)
            if m is not None:
                hair_obj.modifiers.remove(m)
                removed = True
        return removed

    # Remove CorrectiveSmooth on non-manifold welded hair cards (prevents cross-card ribbon crinkling!)
    sm_old = hair_obj.modifiers.get("NovaCap_HairSmooth")
    if sm_old is not None:
        hair_obj.modifiers.remove(sm_old)

    sw = hair_obj.modifiers.get("NovaCap_HairShield")
    if sw is None:
        sw = hair_obj.modifiers.new(name="NovaCap_HairShield", type="SHRINKWRAP")
    sw.target = body_obj
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    # CRITICAL: "OUTSIDE" leaves all hair outside the skin 100% untouched and ONLY pushes penetrating verts out!
    sw.wrap_mode = "OUTSIDE"
    sw.offset = max(0.0025, float(getattr(props, "hair_shield_offset", 0.003)))
    # Restrict safety shield to painted movable hair so Blue scalp roots never budge!
    if hair_obj.vertex_groups.get(HAIR_MOBILITY_VG) is not None:
        sw.vertex_group = HAIR_MOBILITY_VG
    return True


# ---------------------------------------------------------------------------
# Studio Hair Wizard Operators (Step 1 -> Step 2 -> Step 3 -> Step 4)
# ---------------------------------------------------------------------------
class NOVACAP_OT_hair_wizard_paint_mobility(bpy.types.Operator):
    bl_idname = "novacap.hair_wizard_paint_mobility"
    bl_label = "Auto-Paint Mobility Mask"
    bl_description = (
        "Step 1->2: Use selected hair object(s) or Hair Collection to auto-paint Blue (locked scalp) "
        "-> Green -> Red (free flowing tips) and open Weight Paint for manual touch-ups"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _ = auto_paint_hair_mobility_mask(context, enter_weight_paint=True)
        self.report({"INFO" if ok else "WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_hair_wizard_toggle_weight_paint(bpy.types.Operator):
    bl_idname = "novacap.hair_wizard_toggle_weight_paint"
    bl_label = "Edit / Exit Weight Paint"
    bl_description = "Toggle Weight Paint mode on the active Hair Mesh to paint Blue (lock) or Red (animate) on NC_Hair_Mobility"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.novacap_autorig
        if context.mode == "PAINT_WEIGHT":
            safe_object_mode(context)
            self.report({"INFO"}, "Exited Weight Paint mode.")
            return {"FINISHED"}

        targets = resolve_wizard_hair_targets(context, props, prefer_selection=True)
        mesh_targets = [o for o in targets if o.type == "MESH"]
        if not mesh_targets:
            self.report({"WARNING"}, "Assign or select a Hair Mesh first.")
            return {"CANCELLED"}

        obj = mesh_targets[0]
        if obj.vertex_groups.get(HAIR_MOBILITY_VG) is None:
            auto_paint_hair_mobility_mask(context, explicit_targets=[obj], enter_weight_paint=False)
        vg = obj.vertex_groups.get(HAIR_MOBILITY_VG)
        if vg is not None:
            obj.vertex_groups.active_index = vg.index

        if not bpy.app.background and ensure_object_in_view_layer(context, obj):
            safe_object_mode(context)
            safe_deselect_all(context)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            try:
                bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
            except Exception:
                pass
        self.report({"INFO"}, f"Weight Painting '{HAIR_MOBILITY_VG}' on '{obj.name}' (Blue=Lock, Red=Animate).")
        return {"FINISHED"}


class NOVACAP_OT_hair_wizard_detect_cards(bpy.types.Operator):
    bl_idname = "novacap.hair_wizard_detect_cards"
    bl_label = "Confirm Mask & Detect Hair Cards"
    bl_description = (
        "Step 2->3: Confirm your Mobility Mask, detect every active hair card island, and display "
        "editable Blender Curve guide lines according to your Detail Preset / Target Chains"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, msg, _chains, _n_cards = detect_hair_cards_and_build_guide_curves(context)
        self.report({"INFO" if ok else "WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class NOVACAP_OT_hair_wizard_build_rig(bpy.types.Operator):
    bl_idname = "novacap.hair_wizard_build_rig"
    bl_label = "Confirm Curves & Build Hair Rig"
    bl_description = (
        "Step 3->4: Convert your editable guide curves into Hair_* bone chains (with optional Bendy Bones), "
        "apply card-pure Mobility-Mask skinning, and attach the 0%-Clip Safety Shield"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .hair_physics import sync_hair_chains_list
        from .hair_rig import (
            _resolve_active_rig,
            generate_hair_bones_on_armature,
            skin_all_hair_objects,
        )
        from .markers import auto_detect_character_meshes, auto_place_all_markers, count_markers
        from .rig_builder import build_novacap_rig

        safe_object_mode(context)
        props = context.scene.novacap_autorig

        # Ensure guide curves exist (auto-detect if user clicked Build directly from Step 2!)
        if count_hair_guide_curves(context.scene) == 0:
            ok_d, msg_d, _, _ = detect_hair_cards_and_build_guide_curves(context)
            if not ok_d:
                self.report({"WARNING"}, msg_d)
                return {"CANCELLED"}

        arm = _resolve_active_rig(context, props)
        if arm is None:
            if props.body_mesh is None:
                auto_detect_character_meshes(context)
            if props.body_mesh is None:
                self.report({"ERROR"}, "Assign a Body Mesh (Step 1) or generate NovaCap_Rig first.")
                return {"CANCELLED"}
            if count_markers() == 0:
                auto_place_all_markers(context)
            ok_r, msg_r, arm = build_novacap_rig(context)
            if not ok_r or arm is None:
                self.report({"ERROR"}, msg_r)
                return {"CANCELLED"}

        ok_g, msg_g, h_bones = generate_hair_bones_on_armature(context, arm)
        if not ok_g:
            self.report({"ERROR"}, msg_g)
            return {"CANCELLED"}

        skin_info = skin_all_hair_objects(context, arm)

        # Hide preview guide curves cleanly from BOTH viewport AND render after rig is built!
        hcol = bpy.data.collections.get(HAIR_CURVE_COLLECTION)
        if hcol is not None:
            hcol.hide_viewport = True
            hcol.hide_render = True
            for co in hcol.objects:
                co.hide_render = True

        # Attach 0%-Clip Outside-Surface Safety Shield if enabled
        shield_cnt = 0
        body = _find_body_mesh_fallback(props)
        for h_obj in get_assigned_hair_objects(props, context.scene):
            if h_obj.type == "MESH":
                if getattr(props, "hair_outside_surface_shield", True) and body is not None:
                    if apply_hair_safety_shield(h_obj, body, props, remove=False):
                        shield_cnt += 1
                else:
                    apply_hair_safety_shield(h_obj, body, props, remove=True)

        sync_hair_chains_list(arm, props)
        props.hair_wizard_step = 4
        arm.show_in_front = True

        shield_note = f" | 0%-Clip Shield on {shield_cnt} mesh(es)" if shield_cnt else ""
        full = f"{msg_g} | Bound: {skin_info}{shield_note}. Ready to Simulate & Bake!"
        props.status_message = full
        self.report({"INFO"}, full)
        return {"FINISHED"}


class NOVACAP_OT_hair_wizard_toggle_curves_vis(bpy.types.Operator):
    bl_idname = "novacap.hair_wizard_toggle_curves_vis"
    bl_label = "Show/Hide Guide Curves"
    bl_description = "Toggle viewport visibility of the editable NovaCap_Hair_Curves guide lines"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        hcol = bpy.data.collections.get(HAIR_CURVE_COLLECTION)
        if hcol is None:
            self.report({"WARNING"}, "No Hair Guide Curves in scene.")
            return {"CANCELLED"}
        hcol.hide_viewport = not hcol.hide_viewport
        state = "hidden" if hcol.hide_viewport else "visible"
        self.report({"INFO"}, f"Hair Guide Curves {state}.")
        return {"FINISHED"}
