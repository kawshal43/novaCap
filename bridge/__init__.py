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
import subprocess
import sys
import tempfile
import threading
import time

import bpy
from mathutils import Matrix, Vector

BRIDGE_VERSION = "1.3.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 19876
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
        else:
            self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self):
        if self.path != "/import":
            self._send_json(404, {"ok": False, "error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw)
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return
        self._dispatch("import", payload, timeout=55.0)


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
        description="Localhost TCP port (127.0.0.1) for Nova Cap Studio",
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
    stop_server()
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
