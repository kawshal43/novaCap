"""Nova Cap Bridge — Localhost HTTP bridge for Blender 4.2+ / 5.2.

Receives mocap takes (BVH armature, calibrated multi-camera rig A–F, 2D overlay plane,
and ARKit 52 face shape keys) from the external Nova Cap Windows studio app
over 127.0.0.1 and integrates directly with the Nova Cap Blender extension when present.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import math
import os
import queue
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import bpy
from mathutils import Matrix, Vector

BRIDGE_VERSION = "1.4.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 19876
DEFAULT_LIVE_PORT = 19880
DEFAULT_STUDIO_ROOT = r"E:\2026\BlendCap-main\BlendCap-main"

_ARKIT_SAMPLE_KEYS = {
    "jawopen", "eyeblinkleft", "eyeblinkright", "mouthsmileleft",
    "mouthsmileright", "browinnerup", "browdownleft", "browdownright",
    "cheekpuff", "mouthfunnel", "mouthpucker", "noseSneerLeft".lower(),
}

_BVH_TO_BLENDER = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
))


# ---------------------------------------------------------------------------
# Runtime server state
# ---------------------------------------------------------------------------
class _Job:
    def __init__(self, action: str, payload: dict):
        self.action = action
        self.payload = payload
        self.event = threading.Event()
        self.result: dict = {}
        self.status_code: int = 200


_JOB_QUEUE: "queue.Queue[_Job]" = queue.Queue()
_SERVER: ThreadingHTTPServer | None = None
_SERVER_THREAD: threading.Thread | None = None
_SERVER_PORT: int = DEFAULT_PORT
_SERVER_ERROR: str = ""
_LAST_IMPORT: dict = {}


def _get_prefs():
    try:
        addon = bpy.context.preferences.addons.get(__package__)
        return addon.preferences if addon else None
    except Exception:
        return None


def _find_blendcap_pkg() -> str | None:
    try:
        for key in bpy.context.preferences.addons.keys():
            if key in ("novacap", "blendcap") or key.endswith(".novacap") or key.endswith(".blendcap"):
                return key
    except Exception:
        pass
    return None


def _tag_redraw():
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type in ("VIEW_3D", "PROPERTIES", "PREFERENCES"):
                    area.tag_redraw()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main-thread Blender Handlers
# ---------------------------------------------------------------------------
def _handle_health() -> dict:
    return {
        "ok": True,
        "bridge_version": BRIDGE_VERSION,
        "blender_version": ".".join(str(v) for v in bpy.app.version[:2]),
        "blender_version_full": bpy.app.version_string,
        "blend_file": bpy.data.filepath or "",
        "blendcap_enabled": _find_blendcap_pkg() is not None,
        "port": _SERVER_PORT,
        "live_stream": get_live_status(),
    }


def _norm_arkit_name(name: str) -> str:
    """Normalize ARKit shape key names across ARKit, CC4, DAZ, VRM, Faceit & MetaHuman."""
    s = str(name or "").strip().lower()
    if s.startswith("_"):
        s = s.lstrip("_")
    # Convert trailing _l / .l / _r / .r into left / right before stripping separators
    if s.endswith(("_l", ".l", "-l")):
        s = s[:-2] + "left"
    elif s.endswith(("_r", ".r", "-r")):
        s = s[:-2] + "right"
    return "".join(ch for ch in s if ch.isalnum())


def _handle_scene() -> dict:
    scene = bpy.context.scene
    armatures = []
    shapekey_meshes = []
    for obj in scene.objects:
        if obj.type == "ARMATURE":
            armatures.append({
                "name": obj.name,
                "bones": len(obj.data.bones) if obj.data else 0,
            })
        elif obj.type == "MESH" and obj.data and obj.data.shape_keys:
            blocks = obj.data.shape_keys.key_blocks
            norm_names = {_norm_arkit_name(b.name) for b in blocks}
            matches = sum(1 for k in _ARKIT_SAMPLE_KEYS if k in norm_names)
            shapekey_meshes.append({
                "name": obj.name,
                "total_keys": max(0, len(blocks) - 1),
                "arkit_matches": matches,
            })
    shapekey_meshes.sort(key=lambda m: (-m["arkit_matches"], m["name"]))
    active = bpy.context.active_object
    return {
        "ok": True,
        "scene": scene.name,
        "fps": scene.render.fps,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "active_object": active.name if active else "",
        "armatures": armatures,
        "shapekey_meshes": shapekey_meshes,
    }


def _standalone_import_bvh(filepath: str, armature_name: str):
    if armature_name:
        existing = bpy.data.objects.get(armature_name)
        if existing is not None and existing.type == "ARMATURE":
            arm_data = existing.data
            bpy.data.objects.remove(existing, do_unlink=True)
            if arm_data and arm_data.users == 0:
                bpy.data.armatures.remove(arm_data)

    bpy.ops.import_anim.bvh(
        filepath=filepath,
        axis_forward="-Z",
        axis_up="Y",
        global_scale=1.0,
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=True,
    )
    obj = bpy.context.active_object
    if obj and obj.type == "ARMATURE" and armature_name:
        obj.name = armature_name
        if obj.data:
            obj.data.name = armature_name
    return obj


def _build_one_camera_obj(rig, v: dict, cam_name: str, stem: str, video_path: str,
                          start_frame: int, show_footage: bool, target_coll=None):
    if not ("location" in v and "rotation" in v and "lens_mm" in v):
        return None

    cam = bpy.data.objects.get(cam_name)
    if cam is None or cam.type != "CAMERA":
        cam_data = bpy.data.cameras.new(cam_name)
        cam = bpy.data.objects.new(cam_name, cam_data)
        cam["blendcap_camera_for"] = stem
        colls = [target_coll] if target_coll is not None else (
            list(rig.users_collection) if rig else [bpy.context.scene.collection]
        )
        for coll in colls:
            if cam.name not in coll.objects:
                coll.objects.link(cam)
    elif target_coll is not None and cam.name not in target_coll.objects:
        target_coll.objects.link(cam)

    cd = cam.data
    cd.type = "PERSP"
    cd.sensor_fit = "AUTO"
    cd.sensor_width = float(v.get("sensor_mm", 36.0))
    cd.lens = float(v["lens_mm"])

    loc = _BVH_TO_BLENDER @ Vector(v["location"])
    rot = (_BVH_TO_BLENDER @ Matrix(v["rotation"])).to_quaternion()
    bpy.context.view_layer.update()
    mw = rig.matrix_world if rig else Matrix.Identity(4)
    cam.rotation_mode = "XYZ"
    cam.matrix_world = Matrix.LocRotScale(mw @ loc, mw.to_quaternion() @ rot, Vector((1, 1, 1)))

    if show_footage and video_path and os.path.isfile(video_path):
        try:
            cd.background_images.clear()
            img = bpy.data.images.load(video_path, check_existing=True)
            bg = cd.background_images.new()
            bg.source = "IMAGE"
            bg.image = img
            iu = bg.image_user
            iu.frame_start = 1
            iu.frame_offset = int(start_frame or 0)
            iu.frame_duration = max(1, int(v.get("frames", 0) or getattr(img, "frame_duration", 250) or 250))
            iu.use_auto_refresh = True
            bg.alpha = 0.5
            bg.display_depth = "BACK"
            bg.frame_method = "FIT"
            cd.show_background_images = True
        except Exception as err:
            print(f"[Nova Cap Bridge] Camera footage background skipped: {err}")
    return cam


def _standalone_create_cameras(rig, camera_json: str, stem: str, view_sel: str,
                               video_path: str, camera_videos: dict,
                               start_frame: int, show_footage: bool) -> list:
    with open(camera_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    views = data.get("views")
    created = []
    vs = str(view_sel or "a").lower()

    if isinstance(views, dict) and views:
        if vs == "all" and len(views) > 1:
            coll_name = "NovaCap_Studio_Cams"
            coll = bpy.data.collections.get(coll_name)
            if coll is None:
                coll = bpy.data.collections.new(coll_name)
                bpy.context.scene.collection.children.link(coll)
            for vk in sorted(views.keys()):
                vp = (camera_videos or {}).get(vk) or (video_path if vk == "a" else "")
                cobj = _build_one_camera_obj(
                    rig, views[vk], f"{stem}_Cam_{vk.upper()}", stem,
                    vp, start_frame, show_footage, target_coll=coll,
                )
                if cobj is not None:
                    created.append(cobj)
            if created and bpy.context.scene.camera is None:
                bpy.context.scene.camera = created[0]
            return created

        vkey = vs if vs in views else ("a" if "a" in views else sorted(views.keys())[0])
        vp = (camera_videos or {}).get(vkey) or video_path
        cname = f"{stem}_Cam_{vkey.upper()}" if len(views) > 1 else f"{stem}_Camera"
        cobj = _build_one_camera_obj(rig, views[vkey], cname, stem, vp, start_frame, show_footage)
        if cobj is not None:
            created.append(cobj)
        return created

    cobj = _build_one_camera_obj(rig, data, f"{stem}_Camera", stem, video_path, start_frame, show_footage)
    if cobj is not None:
        created.append(cobj)
    return created


def _find_best_arkit_mesh() -> object | None:
    """Auto-find the scene mesh with the most ARKit shape keys when no target mesh was specified."""
    best_obj = None
    best_score = 0
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.data or not obj.data.shape_keys:
            continue
        norms = {_norm_arkit_name(b.name) for b in obj.data.shape_keys.key_blocks}
        score = sum(1 for k in _ARKIT_SAMPLE_KEYS if k in norms)
        if score > best_score:
            best_score = score
            best_obj = obj
    return best_obj if best_score >= 3 else None


def _apply_face_shapekeys(face_npz: str, target_mesh_name: str, face_boost: float) -> tuple[str, int, int]:
    import numpy as np

    obj = bpy.data.objects.get(target_mesh_name) if target_mesh_name else bpy.context.active_object
    if obj is None or obj.type != "MESH" or obj.data.shape_keys is None:
        if not target_mesh_name:
            obj = _find_best_arkit_mesh()
    if obj is None or obj.type != "MESH" or obj.data.shape_keys is None:
        raise ValueError("No mesh with ARKit Shape Keys found in scene.")

    face = np.load(face_npz, allow_pickle=True)
    blendshapes = face["face_blendshapes"]
    bs_names = [str(n) for n in face["blendshape_names"]]
    n_frames = len(blendshapes)

    sk_blocks = obj.data.shape_keys.key_blocks
    sk_map = {sk.name: sk for sk in sk_blocks}
    sk_lower = {sk.name.lower(): sk for sk in sk_blocks}
    sk_norm = {_norm_arkit_name(sk.name): sk for sk in sk_blocks}
    matched: list[tuple[int, object]] = []
    used_sk: set[str] = set()
    for i, bs in enumerate(bs_names):
        sk = (
            sk_map.get(bs)
            or sk_map.get(f"_{bs}")
            or sk_lower.get(bs.lower())
            or sk_norm.get(_norm_arkit_name(bs))
        )
        if sk is not None and sk.name not in used_sk:
            used_sk.add(sk.name)
            matched.append((i, sk))
    if not matched:
        raise ValueError(f"No ARKit Shape Keys matched on '{obj.name}'.")

    vals = blendshapes[:, [i for i, _ in matched]].astype(np.float64) * float(face_boost or 1.0)
    np.clip(vals, 0.0, 1.0, out=vals)

    sk_data = obj.data.shape_keys
    for _idx, sk in matched:
        sk.keyframe_insert(data_path="value", frame=1)

    adt = sk_data.animation_data
    action = adt.action if adt else None
    fcurves = []
    if action:
        slot = getattr(adt, "action_slot", None)
        if slot is not None and hasattr(action, "layers"):
            for layer in action.layers:
                for strip in layer.strips:
                    if hasattr(strip, "channelbag"):
                        try:
                            cb = strip.channelbag(slot)
                            if cb and hasattr(cb, "fcurves"):
                                fcurves.extend(cb.fcurves)
                        except Exception:
                            pass
        elif hasattr(action, "fcurves"):
            fcurves.extend(action.fcurves)

    fc_by_path = {fc.data_path: fc for fc in fcurves}
    frames = np.arange(1, n_frames + 1, dtype=np.float64)
    coords = np.empty(n_frames * 2, dtype=np.float64)
    coords[0::2] = frames

    written = 0
    for col_i, (_bs_idx, sk) in enumerate(matched):
        dp = f'key_blocks["{sk.name}"].value'
        fc = fc_by_path.get(dp)
        if fc is not None:
            kps = fc.keyframe_points
            if len(kps) > 0:
                kps.clear()
            kps.add(n_frames)
            coords[1::2] = vals[:, col_i]
            kps.foreach_set("co", coords)
            fc.update()
            written += 1
        else:
            # Safe fallback if action slot structure differs
            for f_i in range(n_frames):
                sk.value = float(vals[f_i, col_i])
                sk.keyframe_insert(data_path="value", frame=f_i + 1)
            written += 1

    return obj.name, written, n_frames


def _standalone_viewport_overlay(overlay_path: str, source_path: str):
    empty = bpy.data.objects.get("BlendCap_Studio_Overlay")
    if empty is None or empty.type != "EMPTY":
        empty = bpy.data.objects.new("BlendCap_Studio_Overlay", None)
        bpy.context.scene.collection.objects.link(empty)
        empty.empty_display_type = "IMAGE"
        empty.rotation_euler = (math.radians(90), 0, 0)
        empty.scale = (5, 5, 5)
    img = bpy.data.images.load(overlay_path, check_existing=True)
    img.source = "MOVIE"
    empty.data = img
    if hasattr(empty, "image_user"):
        iu = empty.image_user
        iu.use_auto_refresh = True
        iu.use_cyclic = True
        iu.frame_start = 1
        iu.frame_duration = getattr(img, "frame_duration", 0) or 250
    empty["blendcap_source"] = source_path
    return empty


def _handle_import(payload: dict) -> dict:
    global _LAST_IMPORT
    scene = bpy.context.scene
    bcap_pkg = _find_blendcap_pkg()
    res: dict = {"ok": True, "warnings": []}
    imported_rig = None
    stem = str(payload.get("armature_name") or payload.get("clip_name") or "BlendCap_Take").strip()
    clip_name = str(payload.get("clip_name") or stem)

    # 1. Import BVH Armature
    if payload.get("import_bvh") and payload.get("bvh_path"):
        bvh_path = str(payload["bvh_path"])
        if not os.path.isfile(bvh_path):
            return {"ok": False, "error": f"BVH file not found: {bvh_path}"}
        # Ensure Object Mode so bpy.ops.import_anim.bvh never fails poll() when
        # the user is currently in Edit/Pose/Sculpt mode on another rig/mesh.
        try:
            active_obj = bpy.context.active_object
            if active_obj is not None and active_obj.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception as mode_err:
            res["warnings"].append(f"Mode switch note: {mode_err}")

        if bcap_pkg:
            helpers = importlib.import_module(bcap_pkg + ".blendcap.helpers")
            helpers._import_bvh(bvh_path, stem)
            imported_rig = bpy.context.active_object
        else:
            imported_rig = _standalone_import_bvh(bvh_path, stem)

        if imported_rig and imported_rig.type == "ARMATURE":
            imported_rig["blendcap_bvh_path"] = bvh_path
            imported_rig["blendcap_source_video"] = clip_name
            if payload.get("take_dir"):
                imported_rig["blendcap_studio_take"] = str(payload["take_dir"])
            is_face_rig = bool(
                payload.get("face_only")
                or ("Head" in imported_rig.data.bones and "Hips" not in imported_rig.data.bones)
            )
            if is_face_rig:
                imported_rig["blendcap_face_only"] = True
                res["face_only"] = True
            res["armature"] = imported_rig.name

            if payload.get("set_retarget_source") and hasattr(scene, "blendcap_retarget_source"):
                try:
                    scene.blendcap_retarget_source = imported_rig
                    res["retarget_source_set"] = True
                except Exception as err:
                    res["warnings"].append(f"Could not set Retarget Source: {err}")

            target_rig_name = str(payload.get("target_rig") or "").strip()
            if not target_rig_name and hasattr(scene, "novacap_autorig"):
                auto_rig = getattr(scene.novacap_autorig, "generated_rig", None)
                if auto_rig is not None and auto_rig.name in scene.objects and auto_rig != imported_rig:
                    target_rig_name = auto_rig.name
            if target_rig_name and hasattr(scene, "blendcap_retarget_target"):
                t_obj = bpy.data.objects.get(target_rig_name)
                if t_obj is not None and t_obj.type == "ARMATURE":
                    try:
                        scene.blendcap_retarget_target = t_obj
                        res["retarget_target_set"] = t_obj.name
                    except Exception as err:
                        res["warnings"].append(f"Could not set Retarget Target: {err}")

    # 2. Import Capture Camera(s) — supports single view A..F or All Studio Cameras!
    if payload.get("import_camera") and payload.get("camera_json"):
        cam_json = str(payload["camera_json"])
        if os.path.isfile(cam_json):
            video_path = str(payload.get("video_path") or "")
            camera_videos = payload.get("camera_videos") or {}
            view_sel = str(payload.get("camera_view") or "a").lower()
            start_frame = int(payload.get("start_frame") or 0)
            show_footage = bool(payload.get("show_camera_footage", True))
            cams_created = []
            if view_sel != "all" and view_sel in ("a", "b", "c", "d") and bcap_pkg and imported_rig is not None:
                try:
                    scam = importlib.import_module(bcap_pkg + ".blendcap.scene_camera")
                    tmp_fd, tmp_sidecar = tempfile.mkstemp(prefix="bcap_cam_", suffix=".json")
                    os.close(tmp_fd)
                    shutil.copy2(cam_json, tmp_sidecar)
                    ft = {k: {"video": vp, "start": start_frame} for k, vp in camera_videos.items() if vp}
                    if not ft and video_path:
                        ft = {"a": {"video": video_path, "start": start_frame}}
                    job = {"stem": stem, "sidecar": tmp_sidecar, "footage": ft}
                    if scam.remember(imported_rig, job):
                        views = scam.views_of(imported_rig)
                        pick_v = view_sel if view_sel in views else (views[0] if views else "")
                        if pick_v:
                            cam, _created = scam.add_camera(imported_rig, pick_v)
                            if cam is not None:
                                cams_created.append(cam)
                except Exception as err:
                    res["warnings"].append(f"BlendCap camera helper fallback: {err}")
                    cams_created = []
            if not cams_created:
                cams_created = _standalone_create_cameras(
                    imported_rig, cam_json, stem, view_sel,
                    video_path, camera_videos, start_frame, show_footage,
                )
            if cams_created:
                res["camera"] = cams_created[0].name
                res["cameras"] = [c.name for c in cams_created]

    # 3. Apply ARKit Face Shape Keys
    if payload.get("apply_face_shapekeys") and payload.get("face_npz"):
        face_npz = str(payload["face_npz"])
        if os.path.isfile(face_npz):
            try:
                mesh_name, matched_n, n_frames = _apply_face_shapekeys(
                    face_npz,
                    str(payload.get("target_mesh") or ""),
                    float(payload.get("face_boost") or 1.0),
                )
                res["face_mesh"] = mesh_name
                res["face_keys_matched"] = matched_n
                res["face_frames"] = n_frames
                # Update timeline end when Face-Only shape keys are pushed without a BVH
                if n_frames > 0 and imported_rig is None:
                    scene.frame_start = 1
                    scene.frame_end = max(scene.frame_end, n_frames)
            except Exception as err:
                if imported_rig is not None:
                    res["warnings"].append(f"Face Bones BVH ready (no ARKit Shape Key mesh matched: {err})")
                else:
                    return {"ok": False, "error": f"Could not apply ARKit Face Shape Keys: {err}"}

    # 4. Load 2D Overlay Preview Plane
    if payload.get("import_overlay") and payload.get("overlay_path"):
        ovl = str(payload["overlay_path"])
        if os.path.isfile(ovl):
            if bcap_pkg:
                try:
                    mocap_mod = importlib.import_module(bcap_pkg + ".blendcap.mocap")
                    mocap_mod.load_proxy_to_viewport(ovl, str(payload.get("video_path") or ovl), f"{clip_name}_Overlay")
                    res["overlay"] = f"{clip_name}_Overlay"
                except Exception:
                    e = _standalone_viewport_overlay(ovl, str(payload.get("video_path") or ovl))
                    res["overlay"] = e.name
            else:
                e = _standalone_viewport_overlay(ovl, str(payload.get("video_path") or ovl))
                res["overlay"] = e.name

    # 5. Sync Scene FPS
    if payload.get("sync_scene") and payload.get("fps"):
        try:
            fps_val = float(payload["fps"])
            if 1.0 <= fps_val <= 240.0:
                scene.render.fps = int(round(fps_val))
        except Exception:
            pass

    _LAST_IMPORT = {
        "time": time.strftime("%H:%M:%S"),
        "clip": clip_name,
        "armature": res.get("armature", ""),
        "camera": res.get("camera", ""),
        "face_mesh": res.get("face_mesh", ""),
        "face_keys_matched": res.get("face_keys_matched", 0),
    }
    _tag_redraw()
    return res


def _collect_action_fcurves(adt) -> list:
    """Return all F-Curves for an AnimData block across Blender 4.2 (legacy) & 5.x (Slotted Actions)."""
    fcurves = []
    action = adt.action if adt else None
    if action is None:
        return fcurves
    slot = getattr(adt, "action_slot", None)
    if slot is not None and hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbag"):
                    try:
                        cb = strip.channelbag(slot)
                        if cb and hasattr(cb, "fcurves"):
                            fcurves.extend(cb.fcurves)
                    except Exception:
                        pass
    elif hasattr(action, "fcurves"):
        fcurves.extend(action.fcurves)
    return fcurves


# ---------------------------------------------------------------------------
# Phase 2: 60 fps Binary TCP Live Bone + 66-Bone Face + ARKit 52 Stream Client
# ---------------------------------------------------------------------------
class _LiveStreamClient:
    """Background TCP reader + main-thread 60 fps Blender pose/ARKit driver + 1-click baker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.host: str = DEFAULT_HOST
        self.port: int = DEFAULT_LIVE_PORT
        self.connected: bool = False
        self.error: str = ""
        self.clip_name: str = ""
        self.actor_name: str = ""
        self.fps: float = 24.0
        self.total_frames: int = 0
        self.last_frame: int = -1
        self.frames_applied: int = 0
        self.target_mesh_name: str = ""
        self.face_boost: float = 1.0

        # Coalesced main-thread pending data
        self._pending_schema: dict | None = None
        self._pending_pose: tuple[int, float, int, bytes, int, bytes] | None = None
        self._bake_header: dict | None = None
        self._bake_frames: dict[int, tuple[bytes, bytes]] = {}
        self._bake_ready: bool = False

        # Active Blender-side rig cache (main thread only)
        self._armature_name: str = ""
        self._bones_meta: list[dict] = []  # [{name, parent, corr, actual_rest_inv, local_rest_inv}]
        self._arkit_names: list[str] = []
        self._last_bake: dict = {}

    def status(self) -> dict:
        with self._lock:
            return {
                "connected": self.connected,
                "running": self._thread is not None and not self._stop.is_set(),
                "host": self.host,
                "port": self.port,
                "error": self.error,
                "clip_name": self.clip_name,
                "actor": self.actor_name,
                "armature": self._armature_name,
                "fps": self.fps,
                "total_frames": self.total_frames,
                "last_frame": self.last_frame,
                "frames_applied": self.frames_applied,
                "n_bones": len(self._bones_meta),
                "n_arkit": len(self._arkit_names),
                "baking": bool(self._bake_header is not None and not self._bake_ready),
                "last_bake": dict(self._last_bake),
            }

    def connect(
        self,
        host: str = DEFAULT_HOST,
        port: int | None = None,
        target_mesh: str = "",
        face_boost: float = 1.0,
    ) -> dict:
        self.disconnect()
        prefs = _get_prefs()
        p = int(port or (getattr(prefs, "live_port", DEFAULT_LIVE_PORT) if prefs else DEFAULT_LIVE_PORT))
        self.host = str(host or DEFAULT_HOST)
        self.port = p
        self.target_mesh_name = str(target_mesh or "")
        self.face_boost = float(face_boost or 1.0)
        self.error = ""
        self.frames_applied = 0
        self._stop.clear()

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2.5)
            sock.connect((self.host, self.port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(0.25)
        except Exception as exc:
            self.error = str(exc)
            self.connected = False
            return self.status()

        with self._lock:
            self._sock = sock
            self.connected = True
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="NovaCapLiveTCPClient",
            daemon=True,
        )
        self._thread.start()
        if not bpy.app.timers.is_registered(_live_apply_timer):
            bpy.app.timers.register(_live_apply_timer, first_interval=0.016, persistent=True)
        _tag_redraw()
        return self.status()

    def disconnect(self) -> None:
        self._stop.set()
        with self._lock:
            s = self._sock
            self._sock = None
            self.connected = False
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)
        self._thread = None
        if bpy.app.timers.is_registered(_live_apply_timer):
            try:
                bpy.app.timers.unregister(_live_apply_timer)
            except Exception:
                pass
        _tag_redraw()

    def request_bake(self) -> bool:
        with self._lock:
            s = self._sock
            if s is None or not self.connected:
                return False
        try:
            pkt = struct.pack("<I", 5) + b"RBAKE"
            s.sendall(pkt)
            return True
        except OSError as exc:
            self.error = str(exc)
            return False

    def _recv_exact(self, sock: socket.socket, n: int) -> bytes | None:
        chunks = []
        got = 0
        while got < n and not self._stop.is_set():
            try:
                c = sock.recv(n - got)
            except socket.timeout:
                continue
            except OSError:
                return None
            if not c:
                return None
            chunks.append(c)
            got += len(c)
        return b"".join(chunks) if got == n else None

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                sock = self._sock
            if sock is None:
                break
            hdr = self._recv_exact(sock, 4)
            if hdr is None:
                break
            size = struct.unpack("<I", hdr)[0]
            if size < 1 or size > 8 * 1024 * 1024:
                self.error = f"Invalid packet size: {size}"
                break
            body = self._recv_exact(sock, size)
            if body is None:
                break
            tag = body[:1]
            payload = body[1:]

            if tag == b"S":
                try:
                    schema = json.loads(payload.decode("utf-8"))
                    with self._lock:
                        self._pending_schema = schema
                        self.clip_name = str(schema.get("clip_name", ""))
                        self.actor_name = str(schema.get("actor", ""))
                        self.fps = float(schema.get("fps", 24.0))
                        self.total_frames = int(schema.get("total_frames", 0))
                except Exception as exc:
                    self.error = f"Schema parse error: {exc}"
            elif tag == b"P":
                if len(payload) >= 10:
                    frame_idx, fps_val, n_bones = struct.unpack_from("<IfH", payload, 0)
                    off = 10
                    p_len = n_bones * 12 * 4
                    p_bytes = payload[off : off + p_len]
                    off += p_len
                    n_arkit = 0
                    a_bytes = b""
                    if off + 2 <= len(payload):
                        n_arkit = struct.unpack_from("<H", payload, off)[0]
                        off += 2
                        a_bytes = payload[off : off + n_arkit * 4]
                    with self._lock:
                        self._pending_pose = (frame_idx, fps_val, n_bones, p_bytes, n_arkit, a_bytes)
                        self.last_frame = frame_idx
                        self.fps = fps_val
            elif tag == b"H":
                try:
                    bh = json.loads(payload.decode("utf-8"))
                    with self._lock:
                        self._bake_header = bh
                        self._bake_frames = {}
                        self._bake_ready = False
                except Exception as exc:
                    self.error = f"Bake header error: {exc}"
            elif tag == b"D":
                with self._lock:
                    bh = self._bake_header
                if bh is not None:
                    nb = int(bh.get("n_bones", 0))
                    na = int(bh.get("n_arkit", 0))
                    p_len = nb * 12 * 4
                    a_len = na * 4
                    stride = 4 + p_len + a_len
                    pos = 0
                    parsed = {}
                    while pos + stride <= len(payload):
                        f_i = struct.unpack_from("<I", payload, pos)[0]
                        pos += 4
                        pb = payload[pos : pos + p_len]
                        pos += p_len
                        ab = payload[pos : pos + a_len]
                        pos += a_len
                        parsed[f_i] = (pb, ab)
                    with self._lock:
                        self._bake_frames.update(parsed)
            elif tag == b"Z":
                with self._lock:
                    if self._bake_header is not None:
                        self._bake_ready = True

        with self._lock:
            self.connected = False
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None

    def _build_or_reuse_armature(self, schema: dict) -> None:
        bones_spec = schema.get("bones") or []
        self._arkit_names = [str(x) for x in (schema.get("arkit_names") or [])]
        if not bones_spec:
            self._armature_name = ""
            self._bones_meta = []
            return

        actor = str(schema.get("actor") or schema.get("clip_name") or "NovaCap_Live").strip()
        arm_name = f"NovaCap_Live_{actor}" if not actor.startswith("NovaCap_Live") else actor

        # Ensure Object Mode before touching armature Edit Mode
        try:
            active_obj = bpy.context.active_object
            if active_obj is not None and active_obj.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

        existing = bpy.data.objects.get(arm_name)
        if existing is not None and existing.type == "ARMATURE":
            arm_data = existing.data
            bpy.data.objects.remove(existing, do_unlink=True)
            if arm_data and arm_data.users == 0:
                bpy.data.armatures.remove(arm_data)

        arm_data = bpy.data.armatures.new(arm_name)
        arm_obj = bpy.data.objects.new(arm_name, arm_data)
        arm_obj["novacap_live_stream"] = True
        arm_obj["blendcap_source_video"] = str(schema.get("clip_name") or "")
        if schema.get("is_face_only"):
            arm_obj["blendcap_face_only"] = True
        bpy.context.scene.collection.objects.link(arm_obj)
        bpy.context.view_layer.objects.active = arm_obj
        arm_obj.select_set(True)

        bind_mats: list[Matrix] = []
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            ebones = arm_data.edit_bones
            created_eb = []
            for item in bones_spec:
                bname, parent_idx, m12, blen = item[0], int(item[1]), item[2], float(item[3])
                m4 = Matrix((
                    (m12[0], m12[1], m12[2], m12[3]),
                    (m12[4], m12[5], m12[6], m12[7]),
                    (m12[8], m12[9], m12[10], m12[11]),
                    (0.0, 0.0, 0.0, 1.0),
                ))
                bind_mats.append(m4)
                eb = ebones.new(str(bname))
                head = Vector((m12[3], m12[7], m12[11]))
                y_dir = Vector((m12[1], m12[5], m12[9]))
                if y_dir.length < 1e-6:
                    y_dir = Vector((0.0, 0.0, 1.0))
                else:
                    y_dir.normalize()
                eb.head = head
                eb.tail = head + y_dir * max(blen, 0.005)
                z_dir = Vector((m12[2], m12[6], m12[10]))
                if z_dir.length > 1e-6:
                    eb.align_roll(z_dir)
                created_eb.append((eb, parent_idx))

            for eb, parent_idx in created_eb:
                if 0 <= parent_idx < len(created_eb):
                    eb.parent = created_eb[parent_idx][0]
                    eb.use_connect = False
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        # Cache rest matrices & exact bind-to-actual correction matrices
        actual_rests: list[Matrix] = []
        meta: list[dict] = []
        for idx, item in enumerate(bones_spec):
            bname = str(item[0])
            parent_idx = int(item[1])
            b = arm_data.bones[bname]
            actual = b.matrix_local.copy()
            actual_rests.append(actual)
            try:
                corr = bind_mats[idx].inverted() @ actual
            except ValueError:
                corr = Matrix.Identity(4)
            try:
                actual_inv = actual.inverted()
            except ValueError:
                actual_inv = Matrix.Identity(4)
            if 0 <= parent_idx < len(actual_rests):
                local_rest = actual_rests[parent_idx].inverted() @ actual
                try:
                    local_rest_inv = local_rest.inverted()
                except ValueError:
                    local_rest_inv = Matrix.Identity(4)
            else:
                local_rest_inv = actual_inv
            meta.append({
                "name": bname,
                "parent": parent_idx,
                "corr": corr,
                "actual_rest_inv": actual_inv,
                "local_rest_inv": local_rest_inv,
            })

        # Pre-set QUATERNION rotation mode on all pose bones
        for m in meta:
            pb = arm_obj.pose.bones.get(m["name"])
            if pb is not None:
                pb.rotation_mode = "QUATERNION"

        arm_data.display_type = "OCTAHEDRAL"
        self._armature_name = arm_obj.name
        self._bones_meta = meta

    def _compute_basis_loc_quat(self, n_bones: int, p_bytes: bytes) -> list[tuple[Vector, object]]:
        """Decode packed (n_bones, 3, 4) float32 Z-up poses into Blender PoseBone (loc, quat)."""
        meta = self._bones_meta
        count = min(n_bones, len(meta))
        if count <= 0 or len(p_bytes) < count * 48:
            return []
        floats = struct.unpack(f"<{count * 12}f", p_bytes[: count * 48])
        arm_mats: list[Matrix] = []
        out: list[tuple[Vector, object]] = []
        for idx in range(count):
            o = idx * 12
            m4 = Matrix((
                (floats[o + 0], floats[o + 1], floats[o + 2], floats[o + 3]),
                (floats[o + 4], floats[o + 5], floats[o + 6], floats[o + 7]),
                (floats[o + 8], floats[o + 9], floats[o + 10], floats[o + 11]),
                (0.0, 0.0, 0.0, 1.0),
            ))
            m_info = meta[idx]
            m_arm = m4 @ m_info["corr"]
            arm_mats.append(m_arm)
            p_idx = m_info["parent"]
            if 0 <= p_idx < len(arm_mats):
                try:
                    rel = arm_mats[p_idx].inverted() @ m_arm
                except ValueError:
                    rel = Matrix.Identity(4)
                basis = m_info["local_rest_inv"] @ rel
            else:
                basis = m_info["actual_rest_inv"] @ m_arm
            loc, quat, _scl = basis.decompose()
            if not (math.isfinite(loc.x) and math.isfinite(loc.y) and math.isfinite(loc.z)):
                loc = Vector((0.0, 0.0, 0.0))
            if not (math.isfinite(quat.w) and math.isfinite(quat.x) and math.isfinite(quat.y) and math.isfinite(quat.z)):
                quat = Matrix.Identity(3).to_quaternion()
            out.append((loc, quat))
        return out

    def _resolve_arkit_mesh(self):
        if self.target_mesh_name:
            obj = bpy.data.objects.get(self.target_mesh_name)
            if obj is not None and obj.type == "MESH" and obj.data and obj.data.shape_keys:
                return obj
        return _find_best_arkit_mesh()

    def _match_arkit_keys(self, mesh_obj) -> list[tuple[int, object]]:
        if mesh_obj is None or not mesh_obj.data or not mesh_obj.data.shape_keys or not self._arkit_names:
            return []
        sk_blocks = mesh_obj.data.shape_keys.key_blocks
        sk_map = {sk.name: sk for sk in sk_blocks}
        sk_lower = {sk.name.lower(): sk for sk in sk_blocks}
        sk_norm = {_norm_arkit_name(sk.name): sk for sk in sk_blocks}
        matched = []
        used = set()
        for idx, bs in enumerate(self._arkit_names):
            sk = (
                sk_map.get(bs)
                or sk_map.get(f"_{bs}")
                or sk_lower.get(bs.lower())
                or sk_norm.get(_norm_arkit_name(bs))
            )
            if sk is not None and sk.name not in used:
                used.add(sk.name)
                matched.append((idx, sk))
        return matched

    def _apply_live_pose(self, pose_tuple: tuple) -> None:
        frame_idx, _fps_val, n_bones, p_bytes, n_arkit, a_bytes = pose_tuple
        if n_bones > 0 and self._armature_name:
            arm_obj = bpy.data.objects.get(self._armature_name)
            if arm_obj is not None and arm_obj.type == "ARMATURE":
                xforms = self._compute_basis_loc_quat(n_bones, p_bytes)
                for idx, (loc, quat) in enumerate(xforms):
                    pb = arm_obj.pose.bones.get(self._bones_meta[idx]["name"])
                    if pb is not None:
                        pb.rotation_mode = "QUATERNION"
                        pb.location = loc
                        pb.rotation_quaternion = quat

        if n_arkit > 0 and len(a_bytes) >= n_arkit * 4 and self._arkit_names:
            mesh_obj = self._resolve_arkit_mesh()
            matched = self._match_arkit_keys(mesh_obj)
            if matched:
                vals = struct.unpack(f"<{n_arkit}f", a_bytes[: n_arkit * 4])
                boost = float(self.face_boost or 1.0)
                for bs_idx, sk in matched:
                    if bs_idx < n_arkit:
                        v = vals[bs_idx] * boost
                        if not math.isfinite(v):
                            v = 0.0
                        sk.value = max(0.0, min(1.0, v))

        self.frames_applied += 1

    def _bake_to_action(self, header: dict, frames_map: dict[int, tuple[bytes, bytes]]) -> dict:
        import numpy as np

        frame_indices = sorted(frames_map.keys())
        n_f = len(frame_indices)
        if n_f == 0:
            return {"ok": False, "error": "No bake frames received."}

        fps = float(header.get("fps") or self.fps or 24.0)
        n_bones = int(header.get("n_bones", len(self._bones_meta)))
        n_arkit = int(header.get("n_arkit", len(self._arkit_names)))
        clip_name = str(header.get("clip_name") or self.clip_name or "NovaCap_Live")

        frames_1b = np.array([f + 1 for f in frame_indices], dtype=np.float64)
        coords = np.empty(n_f * 2, dtype=np.float64)
        coords[0::2] = frames_1b

        baked_action_name = ""
        baked_bones = 0
        if n_bones > 0 and self._armature_name:
            arm_obj = bpy.data.objects.get(self._armature_name)
            if arm_obj is not None and arm_obj.type == "ARMATURE":
                count = min(n_bones, len(self._bones_meta))
                loc_arr = np.zeros((n_f, count, 3), dtype=np.float64)
                quat_arr = np.zeros((n_f, count, 4), dtype=np.float64)
                quat_arr[:, :, 0] = 1.0

                for fi, f_idx in enumerate(frame_indices):
                    pb_bytes, _ab = frames_map[f_idx]
                    xforms = self._compute_basis_loc_quat(count, pb_bytes)
                    for bi, (loc, quat) in enumerate(xforms):
                        loc_arr[fi, bi] = (loc.x, loc.y, loc.z)
                        q = np.array([quat.w, quat.x, quat.y, quat.z], dtype=np.float64)
                        if fi > 0 and float(np.dot(quat_arr[fi - 1, bi], q)) < 0.0:
                            q = -q
                        quat_arr[fi, bi] = q

                if arm_obj.animation_data is None:
                    arm_obj.animation_data_create()
                act_name = f"{clip_name}_LiveBaked"
                act = bpy.data.actions.new(name=act_name)
                arm_obj.animation_data.action = act
                if hasattr(act, "slots"):
                    slot = act.slots[0] if len(act.slots) > 0 else act.slots.new(id_type="OBJECT", name=arm_obj.name)
                    try:
                        arm_obj.animation_data.action_slot = slot
                    except Exception:
                        pass

                prime_f = int(frames_1b[0])
                for bi in range(count):
                    bname = self._bones_meta[bi]["name"]
                    pb = arm_obj.pose.bones.get(bname)
                    if pb is None:
                        continue
                    pb.rotation_mode = "QUATERNION"
                    pb.location = tuple(loc_arr[0, bi])
                    pb.rotation_quaternion = tuple(quat_arr[0, bi])
                    pb.keyframe_insert(data_path="location", frame=prime_f)
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=prime_f)

                fcs = _collect_action_fcurves(arm_obj.animation_data)
                fc_map = {(fc.data_path, fc.array_index): fc for fc in fcs}
                for bi in range(count):
                    bname = self._bones_meta[bi]["name"]
                    dp_l = f'pose.bones["{bname}"].location'
                    dp_q = f'pose.bones["{bname}"].rotation_quaternion'
                    for ax in range(3):
                        fc = fc_map.get((dp_l, ax))
                        if fc is not None:
                            kps = fc.keyframe_points
                            if len(kps) > 0:
                                kps.clear()
                            kps.add(n_f)
                            coords[1::2] = loc_arr[:, bi, ax]
                            kps.foreach_set("co", coords)
                            fc.update()
                    for ax in range(4):
                        fc = fc_map.get((dp_q, ax))
                        if fc is not None:
                            kps = fc.keyframe_points
                            if len(kps) > 0:
                                kps.clear()
                            kps.add(n_f)
                            coords[1::2] = quat_arr[:, bi, ax]
                            kps.foreach_set("co", coords)
                            fc.update()
                    baked_bones += 1
                baked_action_name = act.name

        baked_face_keys = 0
        baked_face_mesh = ""
        if n_arkit > 0 and self._arkit_names:
            mesh_obj = self._resolve_arkit_mesh()
            matched = self._match_arkit_keys(mesh_obj)
            if matched and mesh_obj is not None:
                arkit_mat = np.zeros((n_f, n_arkit), dtype=np.float64)
                boost = float(self.face_boost or 1.0)
                for fi, f_idx in enumerate(frame_indices):
                    _pb, ab_bytes = frames_map[f_idx]
                    if len(ab_bytes) >= n_arkit * 4:
                        row = np.frombuffer(ab_bytes[: n_arkit * 4], dtype="<f4").astype(np.float64) * boost
                        np.nan_to_num(row, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
                        np.clip(row, 0.0, 1.0, out=row)
                        arkit_mat[fi] = row

                prime_f = int(frames_1b[0])
                for bs_idx, sk in matched:
                    sk.value = float(arkit_mat[0, bs_idx])
                    sk.keyframe_insert(data_path="value", frame=prime_f)

                fcs = _collect_action_fcurves(mesh_obj.data.shape_keys.animation_data)
                fc_by_dp = {fc.data_path: fc for fc in fcs}
                for bs_idx, sk in matched:
                    dp = f'key_blocks["{sk.name}"].value'
                    fc = fc_by_dp.get(dp)
                    if fc is not None:
                        kps = fc.keyframe_points
                        if len(kps) > 0:
                            kps.clear()
                        kps.add(n_f)
                        coords[1::2] = arkit_mat[:, bs_idx]
                        kps.foreach_set("co", coords)
                        fc.update()
                        baked_face_keys += 1
                baked_face_mesh = mesh_obj.name

        scene = bpy.context.scene
        if 1.0 <= fps <= 240.0:
            scene.render.fps = int(round(fps))
        scene.frame_start = 1
        scene.frame_end = max(scene.frame_end, int(frames_1b[-1]))

        res = {
            "ok": True,
            "time": time.strftime("%H:%M:%S"),
            "clip": clip_name,
            "frames": n_f,
            "action": baked_action_name,
            "bones": baked_bones,
            "face_mesh": baked_face_mesh,
            "face_keys": baked_face_keys,
        }
        self._last_bake = res
        return res

    def poll_main_thread(self) -> bool:
        """Apply pending schema, latest live pose, and/or completed bake on Blender's main thread."""
        with self._lock:
            schema = self._pending_schema
            self._pending_schema = None
            pose = self._pending_pose
            self._pending_pose = None
            bake_hdr = None
            bake_frames = None
            if self._bake_ready and self._bake_header is not None:
                bake_hdr = self._bake_header
                bake_frames = dict(self._bake_frames)
                self._bake_header = None
                self._bake_frames.clear()
                self._bake_ready = False

        did_work = False
        if schema is not None:
            self._build_or_reuse_armature(schema)
            did_work = True
        if pose is not None:
            self._apply_live_pose(pose)
            did_work = True
        if bake_hdr is not None and bake_frames is not None:
            self._bake_to_action(bake_hdr, bake_frames)
            did_work = True
        if did_work:
            _tag_redraw()
        return did_work


_LIVE_CLIENT = _LiveStreamClient()


def get_live_status() -> dict:
    return _LIVE_CLIENT.status()


def start_live_stream(host: str = DEFAULT_HOST, port: int | None = None, target_mesh: str = "", face_boost: float = 1.0) -> dict:
    return _LIVE_CLIENT.connect(host=host, port=port, target_mesh=target_mesh, face_boost=face_boost)


def stop_live_stream() -> dict:
    _LIVE_CLIENT.disconnect()
    return _LIVE_CLIENT.status()


def request_live_bake() -> dict:
    ok = _LIVE_CLIENT.request_bake()
    return {"ok": ok, "live_stream": _LIVE_CLIENT.status()}


def _live_apply_timer():
    """60 fps Blender timer draining coalesced TCP live poses and full-take bakes."""
    if not _LIVE_CLIENT.connected and _LIVE_CLIENT._thread is None:
        return None
    try:
        _LIVE_CLIENT.poll_main_thread()
    except Exception as exc:
        _LIVE_CLIENT.error = str(exc)
    return 0.016


def _drain_jobs():
    """Main-thread timer callback executing queued HTTP bridge jobs safely."""
    if _SERVER is None:
        return None
    for _ in range(16):
        try:
            job = _JOB_QUEUE.get_nowait()
        except queue.Empty:
            break
        try:
            if job.action == "health":
                job.result = _handle_health()
            elif job.action == "scene":
                job.result = _handle_scene()
            elif job.action == "import":
                job.result = _handle_import(job.payload)
            elif job.action == "live_status":
                job.result = {"ok": True, "live_stream": get_live_status()}
            elif job.action == "live_connect":
                st = start_live_stream(
                    host=str(job.payload.get("host") or DEFAULT_HOST),
                    port=int(job.payload.get("port") or DEFAULT_LIVE_PORT),
                    target_mesh=str(job.payload.get("target_mesh") or ""),
                    face_boost=float(job.payload.get("face_boost") or 1.0),
                )
                job.result = {"ok": bool(st.get("connected")), "live_stream": st}
            elif job.action == "live_disconnect":
                job.result = {"ok": True, "live_stream": stop_live_stream()}
            elif job.action == "live_bake":
                job.result = request_live_bake()
            else:
                job.status_code = 404
                job.result = {"ok": False, "error": f"Unknown action: {job.action}"}
        except Exception as exc:
            job.status_code = 500
            job.result = {"ok": False, "error": str(exc)}
        finally:
            job.event.set()
    return 0.05


# ---------------------------------------------------------------------------
# Localhost HTTP Server (127.0.0.1 only)
# ---------------------------------------------------------------------------
class _BridgeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # keep Blender console clean

    def _send_json(self, code: int, data: dict):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _dispatch(self, action: str, payload: dict, timeout: float = 55.0):
        job = _Job(action, payload)
        _JOB_QUEUE.put(job)
        if not job.event.wait(timeout=timeout):
            self._send_json(504, {"ok": False, "error": "Blender main thread timed out."})
            return
        self._send_json(job.status_code, job.result)

    def do_GET(self):
        if self.path == "/health":
            self._dispatch("health", {}, timeout=5.0)
        elif self.path == "/scene":
            self._dispatch("scene", {}, timeout=10.0)
        elif self.path == "/live/status":
            self._dispatch("live_status", {}, timeout=5.0)
        else:
            self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self):
        route_map = {
            "/import": ("import", 55.0),
            "/live/connect": ("live_connect", 10.0),
            "/live/disconnect": ("live_disconnect", 10.0),
            "/live/bake": ("live_bake", 15.0),
        }
        if self.path not in route_map:
            self._send_json(404, {"ok": False, "error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw) if raw.strip() else {}
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return
        action, timeout = route_map[self.path]
        self._dispatch(action, payload, timeout=timeout)


def start_server(port: int | None = None) -> bool:
    global _SERVER, _SERVER_THREAD, _SERVER_PORT, _SERVER_ERROR
    if _SERVER is not None:
        return True
    prefs = _get_prefs()
    p = int(port or (prefs.port if prefs else DEFAULT_PORT))
    try:
        srv = _BridgeHTTPServer((DEFAULT_HOST, p), _BridgeHandler)
    except Exception as exc:
        _SERVER_ERROR = str(exc)
        print(f"[Nova Cap Bridge] Failed to bind {DEFAULT_HOST}:{p}: {exc}")
        return False

    _SERVER = srv
    _SERVER_PORT = p
    _SERVER_ERROR = ""
    _SERVER_THREAD = threading.Thread(
        target=srv.serve_forever,
        kwargs={"poll_interval": 0.25},
        daemon=True,
        name="NovaCapBridgeHTTP",
    )
    _SERVER_THREAD.start()
    if not bpy.app.timers.is_registered(_drain_jobs):
        bpy.app.timers.register(_drain_jobs, first_interval=0.05, persistent=True)
    print(f"[Nova Cap Bridge] Listening on http://{DEFAULT_HOST}:{p}")
    _tag_redraw()
    return True


def stop_server():
    global _SERVER, _SERVER_THREAD
    srv = _SERVER
    _SERVER = None
    if srv is not None:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
    _SERVER_THREAD = None
    if bpy.app.timers.is_registered(_drain_jobs):
        try:
            bpy.app.timers.unregister(_drain_jobs)
        except Exception:
            pass
    print("[Nova Cap Bridge] Server stopped.")
    _tag_redraw()


# ---------------------------------------------------------------------------
# Preferences, Operators & 3D Viewport UI Panel
# ---------------------------------------------------------------------------
class NOVACAP_BRIDGE_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    port: bpy.props.IntProperty(  # type: ignore
        name="Bridge Port",
        default=DEFAULT_PORT,
        min=1024,
        max=65535,
        description="Localhost HTTP port (127.0.0.1) for Nova Cap Studio",
    )
    live_port: bpy.props.IntProperty(  # type: ignore
        name="Live Stream TCP Port",
        default=DEFAULT_LIVE_PORT,
        min=1024,
        max=65535,
        description="Localhost 60fps binary TCP bone/face stream port (127.0.0.1)",
    )
    auto_start: bpy.props.BoolProperty(  # type: ignore
        name="Auto-start Bridge when Blender opens",
        default=True,
    )
    studio_root: bpy.props.StringProperty(  # type: ignore
        name="Nova Cap Studio Folder",
        subtype="DIR_PATH",
        default=DEFAULT_STUDIO_ROOT,
        description="Folder containing Launch_Nova_Cap.bat",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "port")
        layout.prop(self, "live_port")
        layout.prop(self, "auto_start")
        layout.prop(self, "studio_root")
        row = layout.row(align=True)
        if _SERVER is not None:
            row.label(text=f"Status: Listening on {DEFAULT_HOST}:{_SERVER_PORT}", icon="CHECKMARK")
            row.operator("novacap_bridge.toggle_server", text="Stop Bridge", icon="PAUSE")
        else:
            row.label(text="Status: Stopped", icon="ERROR")
            row.operator("novacap_bridge.toggle_server", text="Start Bridge", icon="PLAY")


class NOVACAP_BRIDGE_OT_toggle_server(bpy.types.Operator):
    bl_idname = "novacap_bridge.toggle_server"
    bl_label = "Toggle Nova Cap Bridge"
    bl_description = "Start or stop the localhost bridge server for Nova Cap Studio"

    def execute(self, context):
        if _SERVER is not None:
            stop_server()
            self.report({"INFO"}, "Nova Cap Bridge stopped.")
        else:
            if start_server():
                self.report({"INFO"}, f"Nova Cap Bridge listening on {DEFAULT_HOST}:{_SERVER_PORT}")
            else:
                self.report({"ERROR"}, f"Could not start bridge: {_SERVER_ERROR}")
                return {"CANCELLED"}
        return {"FINISHED"}


class NOVACAP_BRIDGE_OT_launch_studio(bpy.types.Operator):
    bl_idname = "novacap_bridge.launch_studio"
    bl_label = "Launch Nova Cap"
    bl_description = "Open the standalone Windows Nova Cap studio app for multi-cam GPU mocap"

    def execute(self, context):
        prefs = _get_prefs()
        root = bpy.path.abspath(prefs.studio_root) if prefs and prefs.studio_root else DEFAULT_STUDIO_ROOT
        bat = os.path.join(root, "Launch_Nova_Cap.bat")
        pyw = os.path.join(root, "venv", "Scripts", "pythonw.exe")
        if os.path.isfile(pyw):
            kwargs = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            subprocess.Popen([pyw, "-m", "studio.launcher"], cwd=root, **kwargs)
            self.report({"INFO"}, "Launched Nova Cap.")
            return {"FINISHED"}
        if os.path.isfile(bat):
            os.startfile(bat)
            self.report({"INFO"}, "Launched Nova Cap.")
            return {"FINISHED"}
        self.report({"ERROR"}, f"Nova Cap not found in {root}")
        return {"CANCELLED"}


class NOVACAP_BRIDGE_OT_import_manifest(bpy.types.Operator):
    bl_idname = "novacap_bridge.import_manifest"
    bl_label = "Import Take JSON"
    bl_description = "Manually import a Nova Cap take.json file"

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")  # type: ignore
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})  # type: ignore

    def invoke(self, context, event):
        prefs = _get_prefs()
        root = bpy.path.abspath(prefs.studio_root) if prefs and prefs.studio_root else DEFAULT_STUDIO_ROOT
        takes_dir = os.path.join(root, "studio_takes")
        if os.path.isdir(takes_dir):
            self.filepath = takes_dir + os.sep
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if not os.path.isfile(self.filepath):
            self.report({"ERROR"}, "Selected file does not exist.")
            return {"CANCELLED"}
        with open(self.filepath, "r", encoding="utf-8") as fh:
            t = json.load(fh)
        payload = {
            "clip_name": t.get("clip_name", ""),
            "take_dir": t.get("take_dir", os.path.dirname(self.filepath)),
            "video_path": t.get("video_path", ""),
            "start_frame": t.get("start_frame", 0),
            "fps": t.get("video_fps", 30.0),
            "import_bvh": bool(t.get("bvh_path")),
            "bvh_path": t.get("bvh_path", ""),
            "armature_name": t.get("bvh_stem") or t.get("clip_name", ""),
            "set_retarget_source": True,
            "import_camera": bool(t.get("camera_json")),
            "camera_json": t.get("camera_json", ""),
            "show_camera_footage": True,
            "import_overlay": False,
            "apply_face_shapekeys": False,
            "sync_scene": True,
        }
        res = _handle_import(payload)
        if not res.get("ok"):
            self.report({"ERROR"}, res.get("error", "Import failed."))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported take '{res.get('armature', t.get('clip_name'))}'")
        return {"FINISHED"}


class NOVACAP_BRIDGE_OT_toggle_live_stream(bpy.types.Operator):
    bl_idname = "novacap_bridge.toggle_live_stream"
    bl_label = "Toggle 60fps Live Stream"
    bl_description = "Connect or disconnect Blender from the Nova Cap Studio 60fps binary TCP bone & face stream"

    def execute(self, context):
        if _LIVE_CLIENT.connected:
            stop_live_stream()
            self.report({"INFO"}, "Live Stream disconnected.")
            return {"FINISHED"}
        st = start_live_stream()
        if st.get("connected"):
            self.report({"INFO"}, f"Live Stream connected to {st['host']}:{st['port']}")
            return {"FINISHED"}
        self.report({"ERROR"}, f"Could not connect Live Stream: {st.get('error', 'Start Live Stream in Studio first')}")
        return {"CANCELLED"}


class NOVACAP_BRIDGE_OT_bake_live_stream(bpy.types.Operator):
    bl_idname = "novacap_bridge.bake_live_stream"
    bl_label = "Bake Live Take to Action"
    bl_description = "Request the full take from Nova Cap Studio and bake it into a Blender 5.2 Slotted Action"

    def execute(self, context):
        if not _LIVE_CLIENT.connected:
            self.report({"ERROR"}, "Connect Live Stream first.")
            return {"CANCELLED"}
        res = request_live_bake()
        if res.get("ok"):
            self.report({"INFO"}, "Requested full-take bake from Nova Cap Studio...")
            return {"FINISHED"}
        self.report({"ERROR"}, "Failed to send bake request.")
        return {"CANCELLED"}


class VIEW3D_PT_novacap_bridge(bpy.types.Panel):
    bl_label = "Nova Cap Bridge"
    bl_idname = "VIEW3D_PT_novacap_bridge"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nova Cap"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        row = box.row(align=True)
        if _SERVER is not None:
            row.label(text=f"Listening: {DEFAULT_HOST}:{_SERVER_PORT}", icon="RADIOBUT_ON")
            row.operator("novacap_bridge.toggle_server", text="", icon="PAUSE")
        else:
            row.label(text="Bridge Stopped", icon="RADIOBUT_OFF")
            row.operator("novacap_bridge.toggle_server", text="Start", icon="PLAY")
            if _SERVER_ERROR:
                box.label(text=_SERVER_ERROR[:48], icon="ERROR")

        # 60 fps Live Bone + Face Stream card
        lbox = layout.box()
        lrow = lbox.row(align=True)
        lst = get_live_status()
        if lst["connected"]:
            lrow.label(text=f"Live 60fps: {lst['port']} (F {max(0, lst['last_frame'])})", icon="PLAY")
            lrow.operator("novacap_bridge.toggle_live_stream", text="", icon="PAUSE")
            if lst.get("armature"):
                lbox.label(text=f"  Rig: {lst['armature']} ({lst['n_bones']}b)")
            lbox.operator("novacap_bridge.bake_live_stream", text="Bake Full Take to Action", icon="REC")
        else:
            lrow.label(text="60fps Live Stream: Idle", icon="LINKED")
            lrow.operator("novacap_bridge.toggle_live_stream", text="Connect", icon="PLAY")
            if lst.get("error"):
                lbox.label(text=lst["error"][:46], icon="INFO")
        if lst.get("last_bake") and lst["last_bake"].get("ok"):
            lb = lst["last_bake"]
            lbox.label(text=f"Baked ({lb['time']}): {lb['frames']}f -> {lb.get('action') or lb.get('face_mesh')}", icon="CHECKMARK")

        col = layout.column(align=True)
        col.scale_y = 1.2
        col.operator("novacap_bridge.launch_studio", text="Launch Nova Cap", icon="WINDOW")
        col.operator("novacap_bridge.import_manifest", text="Import Take JSON…", icon="IMPORT")

        if _LAST_IMPORT:
            info = layout.box()
            info.label(text=f"Last Receive ({_LAST_IMPORT['time']})", icon="CHECKMARK")
            if _LAST_IMPORT.get("armature"):
                info.label(text=f"  Rig: {_LAST_IMPORT['armature']}")
            if _LAST_IMPORT.get("camera"):
                info.label(text=f"  Cam: {_LAST_IMPORT['camera']}")
            if _LAST_IMPORT.get("face_mesh"):
                info.label(text=f"  Face: {_LAST_IMPORT['face_keys_matched']} keys -> {_LAST_IMPORT['face_mesh']}")


_CLASSES = (
    NOVACAP_BRIDGE_Preferences,
    NOVACAP_BRIDGE_OT_toggle_server,
    NOVACAP_BRIDGE_OT_toggle_live_stream,
    NOVACAP_BRIDGE_OT_bake_live_stream,
    NOVACAP_BRIDGE_OT_launch_studio,
    NOVACAP_BRIDGE_OT_import_manifest,
    VIEW3D_PT_novacap_bridge,
)


def _deferred_autostart():
    if bpy.app.background:
        return None
    prefs = _get_prefs()
    if prefs is None or prefs.auto_start:
        start_server()
    return None


def register():
    for cls in _CLASSES:
        try:
            bpy.utils.register_class(cls)
        except ValueError:
            pass
    bpy.app.timers.register(_deferred_autostart, first_interval=0.2)


def unregister():
    stop_live_stream()
    stop_server()
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
