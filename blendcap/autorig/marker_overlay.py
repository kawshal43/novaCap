"""3D Viewport Visual Overlay for Nova Cap Smart Markers.

Draws directly in the 3D Viewport whenever Smart Markers (`NC_MKR_*`) exist:
  1. Color-coded skeleton preview guide lines connecting markers (instantly reveals floating/wrong markers!).
  2. Crisp color-coded marker rings on every Smart Marker.
  3. Bright glowing target reticle + floating Name & Placement Guide pill on whichever marker the user clicks!
  4. Optional "Show All Names" mode for all primary body markers.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import blf
import bpy
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader

from .markers import (
    get_active_marker_key,
    get_marker_color,
    get_marker_hint,
    get_marker_key_of,
    get_marker_label,
    get_mirror_key,
)

_DRAW_HANDLE = None
_LAST_ERROR_LOGGED = False

# Skeleton guide connections drawn between placed markers so misaligned joints stand out immediately!
_SKELETON_LINKS: Tuple[Tuple[str, str, Tuple[float, float, float, float]], ...] = (
    # Spine / Head (Cyan)
    ("head_top", "neck", (0.25, 0.88, 1.0, 0.65)),
    ("neck", "chin", (0.25, 0.88, 1.0, 0.45)),
    ("neck", "spine_root", (0.25, 0.88, 1.0, 0.65)),
    # Left Arm (Green)
    ("neck", "shoulder_l", (0.28, 0.95, 0.48, 0.70)),
    ("shoulder_l", "elbow_l", (0.28, 0.95, 0.48, 0.78)),
    ("elbow_l", "wrist_l", (0.28, 0.95, 0.48, 0.78)),
    # Right Arm (Green)
    ("neck", "shoulder_r", (0.28, 0.95, 0.48, 0.70)),
    ("shoulder_r", "elbow_r", (0.28, 0.95, 0.48, 0.78)),
    ("elbow_r", "wrist_r", (0.28, 0.95, 0.48, 0.78)),
    # Left Leg (Gold-Orange)
    ("spine_root", "hip_l", (1.0, 0.72, 0.20, 0.75)),
    ("hip_l", "knee_l", (1.0, 0.72, 0.20, 0.82)),
    ("knee_l", "ankle_l", (1.0, 0.72, 0.20, 0.82)),
    ("ankle_l", "toe_l", (1.0, 0.72, 0.20, 0.82)),
    # Right Leg (Gold-Orange)
    ("spine_root", "hip_r", (1.0, 0.72, 0.20, 0.75)),
    ("hip_r", "knee_r", (1.0, 0.72, 0.20, 0.82)),
    ("knee_r", "ankle_r", (1.0, 0.72, 0.20, 0.82)),
    ("ankle_r", "toe_r", (1.0, 0.72, 0.20, 0.82)),
    # Left & Right Fingers (Aqua)
    ("wrist_l", "thumb_base_l", (0.30, 0.95, 0.95, 0.45)),
    ("thumb_base_l", "thumb_tip_l", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_l", "index_base_l", (0.30, 0.95, 0.95, 0.45)),
    ("index_base_l", "index_tip_l", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_l", "middle_base_l", (0.30, 0.95, 0.95, 0.45)),
    ("middle_base_l", "middle_tip_l", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_l", "ring_base_l", (0.30, 0.95, 0.95, 0.45)),
    ("ring_base_l", "ring_tip_l", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_l", "pinky_base_l", (0.30, 0.95, 0.95, 0.45)),
    ("pinky_base_l", "pinky_tip_l", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_r", "thumb_base_r", (0.30, 0.95, 0.95, 0.45)),
    ("thumb_base_r", "thumb_tip_r", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_r", "index_base_r", (0.30, 0.95, 0.95, 0.45)),
    ("index_base_r", "index_tip_r", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_r", "middle_base_r", (0.30, 0.95, 0.95, 0.45)),
    ("middle_base_r", "middle_tip_r", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_r", "ring_base_r", (0.30, 0.95, 0.95, 0.45)),
    ("ring_base_r", "ring_tip_r", (0.30, 0.95, 0.95, 0.55)),
    ("wrist_r", "pinky_base_r", (0.30, 0.95, 0.95, 0.45)),
    ("pinky_base_r", "pinky_tip_r", (0.30, 0.95, 0.95, 0.55)),
)

_PRIMARY_BODY_KEYS = frozenset({
    "head_top", "neck", "chin", "spine_root",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r", "toe_l", "toe_r",
})


def _circle_verts(cx: float, cy: float, r: float, segs: int = 24) -> List[Tuple[float, float]]:
    return [
        (cx + r * math.cos(2.0 * math.pi * i / segs), cy + r * math.sin(2.0 * math.pi * i / segs))
        for i in range(segs)
    ]


def _draw_filled_rect(shader, x0: float, y0: float, x1: float, y1: float, color: Tuple[float, float, float, float]):
    coords = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    indices = [(0, 1, 2), (0, 2, 3)]
    batch = batch_for_shader(shader, "TRIS", {"pos": coords}, indices=indices)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_rect_border(shader, x0: float, y0: float, x1: float, y1: float, color: Tuple[float, float, float, float]):
    coords = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": coords})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_circle_outline(shader, cx: float, cy: float, r: float, color: Tuple[float, float, float, float], segs: int = 28):
    verts = _circle_verts(cx, cy, r, segs)
    verts.append(verts[0])
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": verts})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_filled_disc(shader, cx: float, cy: float, r: float, color: Tuple[float, float, float, float], segs: int = 18):
    ring = _circle_verts(cx, cy, r, segs)
    coords = [(cx, cy)] + ring
    indices = [(0, i + 1, (i + 1) % segs + 1) for i in range(segs)]
    batch = batch_for_shader(shader, "TRIS", {"pos": coords}, indices=indices)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_label_pill(
    shader,
    x: float,
    y: float,
    title: str,
    subtitle: str = "",
    accent_rgba: Tuple[float, float, float, float] = (1.0, 0.82, 0.15, 1.0),
    compact: bool = False,
    ui_scale: float = 1.0,
    region_w: float = 1920.0,
    region_h: float = 1080.0,
):
    """Draw a high-contrast dark pill badge with bright title and optional placement hint subtitle."""
    font_id = 0
    s = max(0.75, min(2.5, float(ui_scale)))
    title_sz = int(round((11 if compact else 14) * s))
    sub_sz = int(round(11 * s))

    blf.size(font_id, title_sz)
    tw, th = blf.dimensions(font_id, title)
    sw, sh = (0.0, 0.0)
    if subtitle:
        blf.size(font_id, sub_sz)
        sw, sh = blf.dimensions(font_id, subtitle)

    pad_x = (6.0 if compact else 10.0) * s
    pad_y = (4.0 if compact else 7.0) * s
    gap = (4.0 * s) if subtitle else 0.0
    box_w = max(tw, sw) + pad_x * 2.0 + 6.0 * s
    box_h = th + sh + gap + pad_y * 2.0

    bx0 = x + (10.0 if compact else 18.0) * s
    if bx0 + box_w > region_w - 8.0:
        bx0 = max(8.0, x - (14.0 if compact else 22.0) * s - box_w)
    by0 = max(8.0, min(region_h - box_h - 8.0, y - box_h * 0.5))
    bx1 = bx0 + box_w
    by1 = by0 + box_h

    # Dark backdrop + bright left accent bar + crisp border
    gpu.state.blend_set("ALPHA")
    _draw_filled_rect(shader, bx0, by0, bx1, by1, (0.06, 0.07, 0.10, 0.90 if not compact else 0.74))
    _draw_filled_rect(shader, bx0, by0, bx0 + 4.0 * s, by1, accent_rgba)
    gpu.state.line_width_set(1.2)
    _draw_rect_border(shader, bx0, by0, bx1, by1, (accent_rgba[0], accent_rgba[1], accent_rgba[2], 0.70))

    # Draw text
    tx = bx0 + pad_x + 4.0 * s
    if subtitle:
        ty_title = by1 - pad_y - th
        ty_sub = by0 + pad_y
    else:
        ty_title = by0 + (box_h - th) * 0.5 + 1.0
        ty_sub = 0.0

    blf.enable(font_id, blf.SHADOW)
    try:
        blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.85)
        blf.shadow_offset(font_id, 1, -1)
    except Exception:
        pass

    blf.size(font_id, title_sz)
    if not compact:
        blf.color(font_id, 1.0, 0.97, 0.86, 1.0)
    else:
        blf.color(font_id, 0.92, 0.95, 1.0, 0.95)
    blf.position(font_id, tx, ty_title, 0.0)
    blf.draw(font_id, title)

    if subtitle:
        blf.size(font_id, sub_sz)
        blf.color(font_id, 0.80, 0.88, 0.98, 0.95)
        blf.position(font_id, tx, ty_sub, 0.0)
        blf.draw(font_id, subtitle)

    blf.disable(font_id, blf.SHADOW)
    # Restore ALPHA blend because blf.draw() resets GPU blend state in Blender 4.x/5.x!
    gpu.state.blend_set("ALPHA")


def _draw_smart_markers_callback():
    global _LAST_ERROR_LOGGED
    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    props = getattr(scene, "novacap_autorig", None)
    if props is None or not getattr(props, "show_marker_overlay", True):
        return
    region = getattr(context, "region", None)
    rv3d = getattr(context, "region_data", None)
    if region is None or rv3d is None:
        return

    try:
        ui_scale = float(context.preferences.system.ui_scale)
    except Exception:
        ui_scale = 1.0
    reg_w = float(getattr(region, "width", 1920))
    reg_h = float(getattr(region, "height", 1080))

    # Fast collect all visible Smart Markers in this scene (supports both custom-prop AND legacy NC_MKR_* names!)
    marker_2d: Dict[str, Tuple[float, float]] = {}
    selected_keys: List[str] = []
    sel_ptrs = {o.as_pointer() for o in getattr(context, "selected_objects", ()) if o is not None}
    act_key = get_active_marker_key(context)

    for obj in scene.objects:
        k = get_marker_key_of(obj)
        if not k or obj.hide_viewport:
            continue
        try:
            if obj.hide_get():
                continue
        except Exception:
            pass
        p2 = view3d_utils.location_3d_to_region_2d(region, rv3d, obj.matrix_world.translation)
        if p2 is None:
            continue
        marker_2d[k] = (float(p2.x), float(p2.y))
        if obj.as_pointer() in sel_ptrs:
            selected_keys.append(k)

    if not marker_2d:
        return

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    try:
        gpu.state.blend_set("ALPHA")

        # 1. Draw crisp color-coded skeleton guide lines between placed markers
        gpu.state.line_width_set(2.0)
        for ka, kb, col in _SKELETON_LINKS:
            pa = marker_2d.get(ka)
            pb = marker_2d.get(kb)
            if pa is not None and pb is not None:
                # Brighten links connected to the currently clicked marker!
                if ka == act_key or kb == act_key:
                    lcol = (1.0, 0.88, 0.25, 0.95)
                    gpu.state.line_width_set(3.0)
                else:
                    lcol = col
                    gpu.state.line_width_set(1.8)
                batch = batch_for_shader(shader, "LINES", {"pos": [pa, pb]})
                shader.bind()
                shader.uniform_float("color", lcol)
                batch.draw(shader)

        # 2. Draw subtle colored dots on every visible Smart Marker
        gpu.state.line_width_set(1.6)
        for k, (mx, my) in marker_2d.items():
            col = get_marker_color(k)
            is_prim = k in _PRIMARY_BODY_KEYS
            r_dot = (4.2 if is_prim else 2.8) * ui_scale
            _draw_filled_disc(shader, mx, my, r_dot, (col[0], col[1], col[2], 0.85))
            _draw_circle_outline(shader, mx, my, r_dot + 2.5 * ui_scale, (col[0], col[1], col[2], 0.48), segs=16)

        # 3. Optional compact labels on all primary body markers if "Show All Names" is ON
        if getattr(props, "show_all_marker_names", False):
            for k in _PRIMARY_BODY_KEYS:
                if k == act_key or k not in marker_2d:
                    continue
                mx, my = marker_2d[k]
                _draw_label_pill(
                    shader, mx, my,
                    title=get_marker_label(k),
                    subtitle="",
                    accent_rgba=get_marker_color(k),
                    compact=True,
                    ui_scale=ui_scale,
                    region_w=reg_w,
                    region_h=reg_h,
                )

        # 4. Highlight ALL selected markers & draw glowing target reticle + Name/Hint pill on clicked marker!
        highlight_keys = list(selected_keys)
        if act_key and act_key in marker_2d and act_key not in highlight_keys:
            highlight_keys.append(act_key)

        # Soft mirror partner highlight ring when X-Mirror Symmetry is ON
        if act_key and getattr(props, "use_symmetry", True):
            mir_k = get_mirror_key(act_key)
            if mir_k and mir_k in marker_2d and mir_k not in highlight_keys:
                mx, my = marker_2d[mir_k]
                gpu.state.line_width_set(2.0)
                _draw_circle_outline(shader, mx, my, 12.0 * ui_scale, (0.30, 0.90, 1.0, 0.80), segs=24)

        for hk in highlight_keys:
            if hk not in marker_2d:
                continue
            hx, hy = marker_2d[hk]
            is_active = (hk == act_key) or (len(highlight_keys) == 1)
            accent = (1.0, 0.84, 0.14, 1.0) if is_active else (0.35, 0.92, 1.0, 0.95)
            r_halo = (15.0 if is_active else 11.0) * ui_scale

            # Outer glowing halo + crisp inner ring + target crosshairs!
            gpu.state.blend_set("ALPHA")
            _draw_filled_disc(shader, hx, hy, r_halo, (accent[0], accent[1], accent[2], 0.24))
            gpu.state.line_width_set(2.8 if is_active else 2.0)
            _draw_circle_outline(shader, hx, hy, r_halo, accent, segs=32)
            _draw_filled_disc(shader, hx, hy, 5.2 * ui_scale, accent)

            if is_active:
                tick_r0, tick_r1 = 15.0 * ui_scale, 22.0 * ui_scale
                ticks = [
                    (hx - tick_r1, hy), (hx - tick_r0, hy),
                    (hx + tick_r0, hy), (hx + tick_r1, hy),
                    (hx, hy - tick_r1), (hx, hy - tick_r0),
                    (hx, hy + tick_r0), (hx, hy + tick_r1),
                ]
                batch_t = batch_for_shader(shader, "LINES", {"pos": ticks})
                shader.bind()
                shader.uniform_float("color", accent)
                batch_t.draw(shader)

                label = get_marker_label(hk)
                hint = get_marker_hint(hk)
                _draw_label_pill(
                    shader, hx, hy,
                    title=label,
                    subtitle=hint,
                    accent_rgba=accent,
                    compact=False,
                    ui_scale=ui_scale,
                    region_w=reg_w,
                    region_h=reg_h,
                )
            else:
                _draw_label_pill(
                    shader, hx, hy,
                    title=get_marker_label(hk),
                    subtitle="",
                    accent_rgba=accent,
                    compact=True,
                    ui_scale=ui_scale,
                    region_w=reg_w,
                    region_h=reg_h,
                )
    except Exception as exc:
        if not _LAST_ERROR_LOGGED:
            _LAST_ERROR_LOGGED = True
            print(f"[Nova Cap Overlay] Draw error: {exc}")
    finally:
        try:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")
        except Exception:
            pass


def tag_view3d_redraw(context=None):
    """Trigger immediate redraw of all open 3D Viewports."""
    try:
        wm = context.window_manager if context is not None else bpy.context.window_manager
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def ensure_marker_overlay_registered():
    """Ensure the 3D Viewport Smart Marker overlay handler is active (safe to call repeatedly)."""
    if _DRAW_HANDLE is None and not bpy.app.background:
        register_marker_overlay()


def register_marker_overlay():
    global _DRAW_HANDLE, _LAST_ERROR_LOGGED
    _LAST_ERROR_LOGGED = False
    if bpy.app.background:
        return
    if _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
            _draw_smart_markers_callback, (), "WINDOW", "POST_PIXEL"
        )
        tag_view3d_redraw()


def unregister_marker_overlay():
    global _DRAW_HANDLE
    if _DRAW_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        except Exception:
            pass
        _DRAW_HANDLE = None
        tag_view3d_redraw()
