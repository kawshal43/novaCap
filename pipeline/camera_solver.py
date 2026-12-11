"""Moving-Camera & Multi-Cam Camera Solver for Nova Cap v3.10.

Supports three clean camera estimation modes outputting a unified `camera_trajectory.npz`:
  1. `static`          — Explicit locked tripod camera (zero false rotation from actor motion)
  2. `visual_odometry` — Mask-aware OpenCV SIFT/ORB + Essential Matrix RANSAC + SO(3) SLERP
                         (works 100% offline TODAY with zero extra model downloads!)
  3. `vggt_omega_opt`  — Neural VGGT-Omega 1B 512px with Phase 1 `VGGT-Omega OPT`
                         (BF16 + SDPA + FRAME_BATCH=8 + camera-token slice + BlockOffload)

Also provides:
  - `apply_camera_trajectory_to_mhr`: stabilizes panning/tilting handheld SAM 3D Body captures
    into a rock-solid world coordinate frame.
  - `solve_multicam_extrinsics`: T-pose-free multi-camera (2-6 views) background calibration.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .gpu_memory import (
    BlockOffload,
    apply_vram_budget,
    configure_vggt_opt,
    is_low_memory_mode,
    meta_load_state_dict,
    run_with_oom_fallback,
)
from .model_registry import SPECS_BY_KEY, inspect_model

# OpenCV (+X right, +Y down, +Z forward) <-> MHR/BVH Y-up (+X right, +Y up, -Z forward)
CV_TO_YUP = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def _project_so3(R: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest exact SO(3) rotation (R^T R = I, det = +1)."""
    U, _s, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    out = U @ Vt
    if np.linalg.det(out) < 0.0:
        U[:, -1] *= -1.0
        out = U @ Vt
    return out


def _camera_interval(n_frames: int, requested: int = 0) -> int:
    if requested > 0:
        return int(requested)
    return max(1, int(math.ceil(max(1, n_frames - 1) / 127.0)))


def _make_intrinsics(width: int, height: int, focal_px: float = 0.0) -> np.ndarray:
    f = float(focal_px) if focal_px and focal_px > 10.0 else float(math.hypot(width, height))
    return np.array(
        [
            [f, 0.0, width * 0.5],
            [0.0, f, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _cv_rt_to_yup_rt(rt_cv: np.ndarray) -> np.ndarray:
    """Convert (F, 4, 4) camera-to-world OpenCV RT matrices to Y-up RT matrices."""
    n = rt_cv.shape[0]
    out = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    # Relative to frame 0 so frame 0 is identity in Y-up
    R0_T = rt_cv[0, :3, :3].T
    for i in range(n):
        R_rel_cv = _project_so3(rt_cv[i, :3, :3] @ R0_T)
        out[i, :3, :3] = CV_TO_YUP @ R_rel_cv @ CV_TO_YUP
        t_rel_cv = rt_cv[i, :3, 3] - rt_cv[0, :3, 3]
        out[i, :3, 3] = CV_TO_YUP @ (R0_T @ t_rel_cv)
    return out.astype(np.float32)


def _save_camera_npz(path: str | Path, payload: dict[str, Any]) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial.npz")
    try:
        np.savez_compressed(str(tmp), **payload)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def build_static_camera_trajectory(
    frames: int,
    width: int,
    height: int,
    focal_px: float = 0.0,
    fps: float = 30.0,
    output_npz: str | Path | None = None,
) -> dict[str, Any]:
    """Explicit static tripod camera trajectory — never guesses camera motion from actor motion."""
    if frames < 1 or width < 1 or height < 1:
        raise ValueError(f"Invalid static camera dimensions: frames={frames}, {width}x{height}")
    rt_cv = np.repeat(np.eye(4, dtype=np.float32)[None], frames, axis=0)
    rt_yup = np.repeat(np.eye(4, dtype=np.float32)[None], frames, axis=0)
    K = np.repeat(_make_intrinsics(width, height, focal_px)[None], frames, axis=0)
    payload = {
        "camera_RT_cv": rt_cv,
        "camera_RT_yup": rt_yup,
        "K": K,
        "gravity_up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "image_size_hw": np.array([height, width], dtype=np.int32),
        "fps": np.float32(fps),
        "mode": np.array("static"),
        "moving_camera": np.bool_(False),
        "sample_indices": np.array([], dtype=np.int64),
        "max_rotation_deg": np.float32(0.0),
    }
    if output_npz is not None:
        _save_camera_npz(output_npz, payload)
    return payload


def _create_feature_detector():
    """Prefer OpenCV SIFT for accurate camera rotation; gracefully fall back to ORB."""
    if hasattr(cv2, "SIFT_create"):
        try:
            return "sift", cv2.SIFT_create(nfeatures=1200), cv2.NORM_L2
        except Exception:
            pass
    return "orb", cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING


def _solve_pure_rotation_ransac(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
    px_thresh: float = 2.5,
) -> tuple[bool, np.ndarray, int, float]:
    """Solve exact SO(3) camera rotation from calibrated bearing rays u2 ~ R_1to2 @ u1 via RANSAC Kabsch.

    Handles pure pan/tilt/roll (where Essential Matrix E = [t]_x R is degenerate because t ~ 0)
    with sub-degree accuracy! Returns (ok, R_cam2_in_cam1, inliers, inlier_ratio).
    """
    n = len(pts1)
    if n < 8:
        return False, np.eye(3, dtype=np.float64), 0, 0.0
    K64 = K.astype(np.float64)
    K_inv = np.linalg.inv(K64)
    p1_h = np.concatenate([pts1, np.ones((n, 1), dtype=np.float64)], axis=1)
    p2_h = np.concatenate([pts2, np.ones((n, 1), dtype=np.float64)], axis=1)
    u1 = (K_inv @ p1_h.T).T
    u2 = (K_inv @ p2_h.T).T
    u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-12)
    u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-12)

    def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        H = a.T @ b
        U, _s, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0.0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        return R

    def _reproj_err(R_1to2: np.ndarray) -> np.ndarray:
        proj = (K64 @ (R_1to2 @ u1.T)).T
        z = np.maximum(proj[:, 2:3], 1e-6)
        uv = proj[:, :2] / z
        return np.linalg.norm(uv - pts2, axis=1)

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    iters = min(80, max(20, n))
    for _ in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        R_cand = _kabsch(u1[idx], u2[idx])
        inl = _reproj_err(R_cand) < px_thresh
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl

    if best_count < 10:
        return False, np.eye(3, dtype=np.float64), best_count, best_count / float(n)

    # Final least-squares Kabsch refinement on all consensus inliers
    R_1to2 = _kabsch(u1[best_inliers], u2[best_inliers])
    final_inl = _reproj_err(R_1to2) < px_thresh
    final_cnt = int(final_inl.sum())
    ratio = final_cnt / float(n)
    R_cam2_in_cam1 = _project_so3(R_1to2.T)
    return True, R_cam2_in_cam1, final_cnt, ratio


def _estimate_pair_rotation(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    K: np.ndarray,
    detector_tuple: tuple[str, Any, int],
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
) -> tuple[bool, np.ndarray, np.ndarray, int]:
    """Estimate relative camera rotation R_b_to_a and unit translation between two frames."""
    kind, det, norm = detector_tuple
    kp1, des1 = det.detectAndCompute(gray_a, mask_a)
    kp2, des2 = det.detectAndCompute(gray_b, mask_b)
    if des1 is None or des2 is None or len(kp1) < 16 or len(kp2) < 16:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0

    matcher = cv2.BFMatcher(norm)
    raw_matches = matcher.knnMatch(des1, des2, k=2)
    ratio = 0.74 if kind == "sift" else 0.78
    good = []
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < 14:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), len(good)

    pts1 = np.float64([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float64([kp2[m.trainIdx].pt for m in good])

    # Check if scene is virtually static (<0.35px median parallax) -> return exact identity!
    disp = np.linalg.norm(pts2 - pts1, axis=1)
    if float(np.median(disp)) < 0.35:
        return True, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), len(good)

    # Model selection: test pure-rotation bearing-ray model FIRST (avoids Essential Matrix t~0 degeneracy
    # on panning tripods & handheld smartphone sweeps!).
    ok_rot, R_pure, rot_inl, rot_ratio = _solve_pure_rotation_ransac(pts1, pts2, K, px_thresh=2.5)
    if ok_rot and rot_ratio >= 0.72:
        ang_deg = math.degrees(Rotation.from_matrix(R_pure).magnitude())
        if ang_deg <= 40.0:
            return True, R_pure, np.zeros(3, dtype=np.float64), rot_inl

    K64 = K.astype(np.float64)
    E, emask = cv2.findEssentialMat(pts1, pts2, K64, method=cv2.RANSAC, prob=0.999, threshold=1.2)
    if E is None or E.shape != (3, 3):
        if ok_rot and rot_inl >= 12:
            ang_deg = math.degrees(Rotation.from_matrix(R_pure).magnitude())
            if ang_deg <= 40.0:
                return True, R_pure, np.zeros(3, dtype=np.float64), rot_inl
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0

    inl_count, R_1to2, t_1to2, _ = cv2.recoverPose(E, pts1, pts2, K64, mask=emask)
    if inl_count < 12:
        if ok_rot and rot_inl >= 12:
            return True, R_pure, np.zeros(3, dtype=np.float64), rot_inl
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), int(inl_count)

    # Sanity bound: reject implausible single-step flips (>40 deg) caused by dynamic occlusion
    ang_deg = math.degrees(Rotation.from_matrix(_project_so3(R_1to2)).magnitude())
    if ang_deg > 40.0:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), int(inl_count)

    # R_1to2 transforms points from cam1 -> cam2; camera-2 pose in cam-1 world is R_1to2.T
    R_cam2_in_cam1 = _project_so3(R_1to2.T)
    t_cam2_in_cam1 = (-R_cam2_in_cam1 @ t_1to2.reshape(3)).astype(np.float64)
    return True, R_cam2_in_cam1, t_cam2_in_cam1, int(inl_count)


def _build_background_mask(h: int, w: int, box: np.ndarray | None) -> np.ndarray | None:
    if box is None or len(box) < 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    # Expand person bbox 10% so moving limbs/shadows stay masked out of background VO
    pad_x = (x2 - x1) * 0.10
    pad_y = (y2 - y1) * 0.10
    ix1 = max(0, int(x1 - pad_x))
    iy1 = max(0, int(y1 - pad_y))
    ix2 = min(w, int(x2 + pad_x))
    iy2 = min(h, int(y2 + pad_y))
    if (ix2 - ix1) * (iy2 - iy1) > 0.85 * h * w:
        return None  # don't mask almost entire frame
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[iy1:iy2, ix1:ix2] = 0
    return mask


def solve_visual_odometry_camera(
    video_path: str | Path,
    output_npz: str | Path | None = None,
    interval: int = 0,
    focal_px: float = 0.0,
    person_boxes: np.ndarray | None = None,
    start_frame: int = 0,
    max_frames: int = 0,
    work_width: int = 640,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Estimate moving-camera rotation & trajectory from background static features (SIFT/ORB + RANSAC + SLERP)."""
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video not found for camera solver: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")
    try:
        total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        s0 = max(0, int(start_frame))
        n_frames = max(1, (total_v - s0) if max_frames <= 0 else min(int(max_frames), max(1, total_v - s0)))

        step = _camera_interval(n_frames, interval)
        sample_idx = sorted(set(range(0, n_frames, step)) | {n_frames - 1})

        scale = min(1.0, float(work_width) / float(max(1, orig_w)))
        ww = max(64, int(round(orig_w * scale)))
        wh = max(64, int(round(orig_h * scale)))
        K_orig = _make_intrinsics(orig_w, orig_h, focal_px)
        K_work = K_orig.copy()
        K_work[0, 0] *= scale
        K_work[1, 1] *= scale
        K_work[0, 2] *= scale
        K_work[1, 2] *= scale

        det_tuple = _create_feature_detector()
        kf_rots: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
        kf_pos: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        inlier_counts: list[int] = []

        prev_gray = None
        prev_mask = None
        cur_R = np.eye(3, dtype=np.float64)
        cur_t = np.zeros(3, dtype=np.float64)

        for k_i, rel_f in enumerate(sample_idx):
            cap.set(cv2.CAP_PROP_POS_FRAMES, s0 + rel_f)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                if k_i > 0:
                    kf_rots.append(cur_R.copy())
                    kf_pos.append(cur_t.copy())
                continue
            if scale < 0.999:
                bgr = cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            box_scaled = None
            if person_boxes is not None and rel_f < len(person_boxes):
                box_scaled = np.asarray(person_boxes[rel_f], dtype=np.float64) * scale
            mask = _build_background_mask(wh, ww, box_scaled)

            if prev_gray is not None:
                ok_p, dR, dt, inl = _estimate_pair_rotation(prev_gray, gray, K_work, det_tuple, prev_mask, mask)
                inlier_counts.append(inl)
                if ok_p:
                    cur_t = cur_t + cur_R @ dt
                    cur_R = _project_so3(cur_R @ dR)
                kf_rots.append(cur_R.copy())
                kf_pos.append(cur_t.copy())

            prev_gray = gray
            prev_mask = mask
            if progress_cb is not None:
                progress_cb(k_i + 1, len(sample_idx), f"Visual Odometry camera keyframe {k_i + 1}/{len(sample_idx)}")
    finally:
        cap.release()

    # Interpolate keyframes -> all n_frames cleanly using SO(3) SLERP + linear translation
    kf_times = np.array(sample_idx[: len(kf_rots)], dtype=np.float64)
    all_times = np.arange(n_frames, dtype=np.float64)
    rt_cv = np.repeat(np.eye(4, dtype=np.float64)[None], n_frames, axis=0)

    if len(kf_rots) >= 2:
        slerp = Slerp(kf_times, Rotation.from_matrix(np.stack(kf_rots, axis=0)))
        all_R = slerp(np.clip(all_times, kf_times[0], kf_times[-1])).as_matrix()
        kf_pos_arr = np.stack(kf_pos, axis=0)
        for ax in range(3):
            rt_cv[:, ax, 3] = np.interp(all_times, kf_times, kf_pos_arr[:, ax])
        rt_cv[:, :3, :3] = all_R
    elif len(kf_rots) == 1:
        rt_cv[:, :3, :3] = kf_rots[0]

    rt_yup = _cv_rt_to_yup_rt(rt_cv)
    rot_mags = [math.degrees(Rotation.from_matrix(_project_so3(rt_yup[i, :3, :3])).magnitude()) for i in range(n_frames)]
    max_rot = float(max(rot_mags)) if rot_mags else 0.0
    moving = max_rot > 1.5

    payload = {
        "camera_RT_cv": rt_cv.astype(np.float32),
        "camera_RT_yup": rt_yup.astype(np.float32),
        "K": np.repeat(K_orig[None], n_frames, axis=0),
        "gravity_up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "image_size_hw": np.array([orig_h, orig_w], dtype=np.int32),
        "fps": np.float32(fps),
        "mode": np.array("visual_odometry"),
        "moving_camera": np.bool_(moving),
        "sample_indices": np.array(sample_idx, dtype=np.int64),
        "max_rotation_deg": np.float32(max_rot),
        "median_inliers": np.float32(float(np.median(inlier_counts)) if inlier_counts else 0.0),
    }
    if output_npz is not None:
        _save_camera_npz(output_npz, payload)
    return payload


def vggt_omega_ready() -> tuple[bool, str]:
    """Check whether VGGT-Omega 1B checkpoint & Python runtime are ready."""
    info = inspect_model(SPECS_BY_KEY["vggt_omega"])
    if not info["installed"]:
        return False, f"VGGT-Omega 1B checkpoint missing ({info['path']}). Import it in AI Model Manager."
    try:
        import importlib.util
        if importlib.util.find_spec("vggt") is None:
            return False, "VGGT-Omega checkpoint found, but upstream `vggt` package is not installed in venv."
    except Exception:
        return False, "Cannot probe `vggt` module."
    return True, "VGGT-Omega 1B OPT ready (BF16 + SDPA + FRAME_BATCH=8)"


def solve_vggt_omega_camera(
    video_path: str | Path,
    output_npz: str | Path | None = None,
    interval: int = 0,
    low_memory: bool | None = None,
    optimize_camera: bool = True,
    start_frame: int = 0,
    max_frames: int = 0,
    strict: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run VGGT-Omega 1B with Phase 1 VGGT-Omega OPT (BF16 + SDPA + FRAME_BATCH=8 + BlockOffload).

    If VGGT-Omega weights/package are not installed and `strict=False`, falls back cleanly to
    `solve_visual_odometry_camera` so moving-camera stabilization still works immediately!
    """
    ok_ready, reason = vggt_omega_ready()
    if not ok_ready:
        if strict:
            raise RuntimeError(reason)
        if progress_cb is not None:
            progress_cb(0, 1, f"VGGT-Omega unavailable ({reason}); using built-in Visual Odometry solver.")
        res = solve_visual_odometry_camera(
            video_path,
            output_npz=output_npz,
            interval=interval,
            start_frame=start_frame,
            max_frames=max_frames,
            progress_cb=progress_cb,
        )
        res["fallback_reason"] = np.array(reason)
        return res

    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    ckpt_path = SPECS_BY_KEY["vggt_omega"].resolve_path()
    low_mem = is_low_memory_mode() if low_memory is None else bool(low_memory)
    apply_vram_budget()

    # Decode sampled frames resized to 512px max side for VGGT-Omega 1B
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        s0 = max(0, int(start_frame))
        n_frames = max(1, (total_v - s0) if max_frames <= 0 else min(int(max_frames), max(1, total_v - s0)))
        step = _camera_interval(n_frames, interval)
        sample_idx = sorted(set(range(0, n_frames, step)) | {n_frames - 1})

        target_w = 518
        target_h = max(14, int(round(orig_h * (target_w / float(orig_w)) / 14.0)) * 14)
        imgs = []
        for rel_f in sample_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s0 + rel_f)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            imgs.append(rgb.astype(np.float32) / 255.0)
    finally:
        cap.release()

    if len(imgs) < 2:
        return build_static_camera_trajectory(n_frames, orig_w, orig_h, fps=fps, output_npz=output_npz)

    tensor_imgs = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).unsqueeze(0)  # (1, S, 3, H, W)

    def _run_vggt(use_low: bool):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = meta_load_state_dict(
            lambda: VGGT(enable_camera=True, enable_depth=False, enable_point=False, enable_track=False),
            ckpt_path,
            strict=False,
        )
        model.eval()
        if optimize_camera:
            configure_vggt_opt(model, enable_bf16=True, frame_batch=8)
        offloader = BlockOffload(model, device=device) if (use_low and device.type == "cuda") else None
        try:
            if offloader is not None:
                offloader.attach()
            else:
                model.to(device)
            with torch.inference_mode():
                agg_out, ps_idx = model.aggregator(tensor_imgs.to(device))
                pose_enc = model.camera_head(agg_out)[-1]
                extri, intri = pose_encoding_to_extri_intri(pose_enc, (target_h, target_w))
            return extri[0].float().cpu().numpy(), intri[0].float().cpu().numpy()
        finally:
            if offloader is not None:
                offloader.detach()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    extri_s, intri_s = run_with_oom_fallback(
        fast_fn=lambda: _run_vggt(low_mem),
        low_mem_fn=lambda: _run_vggt(True),
    )

    # Convert world-to-cam extrinsics (S, 3, 4) -> cam-to-world (S, 4, 4) & scale K back to orig resolution
    kf_rots = []
    kf_pos = []
    sx, sy = orig_w / float(target_w), orig_h / float(target_h)
    K_list = []
    for i in range(len(extri_s)):
        R_w2c = _project_so3(extri_s[i, :3, :3])
        t_w2c = extri_s[i, :3, 3].astype(np.float64)
        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c
        kf_rots.append(R_c2w)
        kf_pos.append(t_c2w)
        Ki = intri_s[i].astype(np.float64).copy()
        Ki[0, 0] *= sx; Ki[0, 2] *= sx
        Ki[1, 1] *= sy; Ki[1, 2] *= sy
        K_list.append(Ki)

    K_med = np.median(np.stack(K_list, axis=0), axis=0).astype(np.float32)
    kf_times = np.array(sample_idx[: len(kf_rots)], dtype=np.float64)
    all_times = np.arange(n_frames, dtype=np.float64)
    rt_cv = np.repeat(np.eye(4, dtype=np.float64)[None], n_frames, axis=0)
    slerp = Slerp(kf_times, Rotation.from_matrix(np.stack(kf_rots, axis=0)))
    rt_cv[:, :3, :3] = slerp(np.clip(all_times, kf_times[0], kf_times[-1])).as_matrix()
    kf_pos_arr = np.stack(kf_pos, axis=0)
    for ax in range(3):
        rt_cv[:, ax, 3] = np.interp(all_times, kf_times, kf_pos_arr[:, ax])

    rt_yup = _cv_rt_to_yup_rt(rt_cv)
    rot_mags = [math.degrees(Rotation.from_matrix(_project_so3(rt_yup[i, :3, :3])).magnitude()) for i in range(n_frames)]
    max_rot = float(max(rot_mags)) if rot_mags else 0.0

    payload = {
        "camera_RT_cv": rt_cv.astype(np.float32),
        "camera_RT_yup": rt_yup.astype(np.float32),
        "K": np.repeat(K_med[None], n_frames, axis=0),
        "gravity_up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "image_size_hw": np.array([orig_h, orig_w], dtype=np.int32),
        "fps": np.float32(fps),
        "mode": np.array("vggt_omega_opt"),
        "moving_camera": np.bool_(max_rot > 1.5),
        "sample_indices": np.array(sample_idx, dtype=np.int64),
        "max_rotation_deg": np.float32(max_rot),
    }
    if output_npz is not None:
        _save_camera_npz(output_npz, payload)
    return payload


def solve_camera_trajectory(
    video_path: str | Path,
    mode: str = "visual_odometry",
    output_npz: str | Path | None = None,
    interval: int = 0,
    focal_px: float = 0.0,
    person_boxes: np.ndarray | None = None,
    start_frame: int = 0,
    max_frames: int = 0,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Unified camera solver entry point (`static` | `visual_odometry` | `vggt_omega_opt` | `auto`)."""
    m = (mode or "static").strip().lower()
    if m == "auto":
        ok_vggt, _ = vggt_omega_ready()
        m = "vggt_omega_opt" if ok_vggt else "visual_odometry"

    if m == "static":
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        try:
            total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        finally:
            cap.release()
        n = max(1, (total_v - max(0, start_frame)) if max_frames <= 0 else min(max_frames, max(1, total_v - max(0, start_frame))))
        return build_static_camera_trajectory(n, w, h, focal_px=focal_px, fps=fps, output_npz=output_npz)

    if m == "vggt_omega_opt":
        return solve_vggt_omega_camera(
            video_path,
            output_npz=output_npz,
            interval=interval,
            start_frame=start_frame,
            max_frames=max_frames,
            strict=False,
            progress_cb=progress_cb,
        )

    return solve_visual_odometry_camera(
        video_path,
        output_npz=output_npz,
        interval=interval,
        focal_px=focal_px,
        person_boxes=person_boxes,
        start_frame=start_frame,
        max_frames=max_frames,
        progress_cb=progress_cb,
    )


def apply_camera_trajectory_to_mhr(
    mhr_npz_path: str | Path,
    camera_npz_path: str | Path,
    out_mhr_npz: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Rotate a single-camera `mhr_frames.npz` into stabilized world coordinates using `camera_trajectory.npz`."""
    mhr_p = Path(mhr_npz_path)
    cam_p = Path(camera_npz_path)
    if not mhr_p.is_file():
        raise FileNotFoundError(f"MHR NPZ not found: {mhr_p}")
    if not cam_p.is_file():
        raise FileNotFoundError(f"Camera trajectory NPZ not found: {cam_p}")

    with np.load(str(mhr_p), allow_pickle=True) as md:
        data = {k: md[k].copy() for k in md.files}
    if bool(data.get("camera_stabilized", False)) and not force:
        return {"ok": True, "skipped": True, "reason": "Already camera-stabilized."}

    with np.load(str(cam_p), allow_pickle=False) as cd:
        rt_yup = np.asarray(cd["camera_RT_yup"], dtype=np.float64)
        rt_cv = np.asarray(cd["camera_RT_cv"], dtype=np.float64)
        cam_mode = str(cd["mode"]) if "mode" in cd else "unknown"
        max_rot_deg = float(cd["max_rotation_deg"]) if "max_rotation_deg" in cd else 0.0

    n_mhr = int(data["global_rots"].shape[0])
    n_cam = int(rt_yup.shape[0])
    idx = np.clip(np.round(np.linspace(0, n_cam - 1, n_mhr)).astype(int), 0, n_cam - 1) if n_cam != n_mhr else np.arange(n_mhr)

    R_yup = rt_yup[idx, :3, :3]  # (F, 3, 3)
    R0_cv_T = rt_cv[0, :3, :3].T
    R_rel_cv = np.einsum("fij,jk->fik", rt_cv[idx, :3, :3], R0_cv_T)

    # Rotate global joint orientations & joint positions in Y-up model frame
    g_rots = np.asarray(data["global_rots"], dtype=np.float64)
    data["global_rots"] = np.einsum("fij,fkjl->fkil", R_yup, g_rots).astype(data["global_rots"].dtype)

    if "joint_coords" in data and data["joint_coords"].ndim == 3:
        jc = np.asarray(data["joint_coords"], dtype=np.float64)
        data["joint_coords"] = np.einsum("fij,fkj->fki", R_yup, jc).astype(data["joint_coords"].dtype)

    if "cam_t" in data and data["cam_t"].ndim == 2 and data["cam_t"].shape[1] >= 3:
        ct = np.asarray(data["cam_t"], dtype=np.float64)
        # Rotate cam_t about frame-0 camera origin so root trajectory stays coherent in world space
        ct0 = ct[0:1, :3].copy()
        ct[:, :3] = np.einsum("fij,fj->fi", R_rel_cv, ct[:, :3])
        # Keep frame 0 anchored cleanly
        ct[:, :3] = ct[:, :3] - (ct[0:1, :3] - ct0)
        data["cam_t"] = ct.astype(data["cam_t"].dtype)

    data["camera_stabilized"] = np.bool_(True)
    data["camera_solver_mode"] = np.array(cam_mode)
    data["camera_max_rotation_deg"] = np.float32(max_rot_deg)

    dst = Path(out_mhr_npz) if out_mhr_npz is not None else mhr_p
    tmp = dst.with_name(dst.stem + ".camstab.npz")
    try:
        np.savez_compressed(str(tmp), **data)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)

    return {
        "ok": True,
        "skipped": False,
        "frames": n_mhr,
        "mode": cam_mode,
        "max_rotation_deg": round(max_rot_deg, 2),
        "output": str(dst),
    }


def solve_multicam_extrinsics(
    video_paths: list[str | Path],
    frame_indices: list[int] | None = None,
    focal_px: float = 0.0,
) -> dict[str, Any]:
    """T-pose-free multi-camera extrinsics solver across 2-6 views via background matching.

    Returns per-camera `R_to_cam0 (3x3)`, `t_unit_to_cam0 (3,)`, `K (3x3)`, and match inliers.
    """
    if len(video_paths) < 2:
        raise ValueError("Multi-camera calibration requires at least 2 camera videos.")

    grays: list[np.ndarray] = []
    Ks: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    for i, vp in enumerate(video_paths):
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera video {i}: {vp}")
        try:
            f_idx = int(frame_indices[i]) if frame_indices and i < len(frame_indices) else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Cannot read frame {f_idx} from {vp}")
            h, w = bgr.shape[:2]
            shapes.append((h, w))
            Ks.append(_make_intrinsics(w, h, focal_px))
            grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        finally:
            cap.release()

    det_tuple = _create_feature_detector()
    cameras_out = [
        {
            "index": 0,
            "R_to_cam0": np.eye(3, dtype=np.float64).tolist(),
            "t_unit_to_cam0": [0.0, 0.0, 0.0],
            "K": Ks[0].tolist(),
            "size_hw": list(shapes[0]),
            "inliers": -1,
            "calibrated": True,
        }
    ]
    for i in range(1, len(grays)):
        ok_p, R_i0, t_i0, inl = _estimate_pair_rotation(grays[0], grays[i], Ks[0], det_tuple)
        cameras_out.append({
            "index": i,
            "R_to_cam0": R_i0.tolist(),
            "t_unit_to_cam0": t_i0.tolist(),
            "K": Ks[i].tolist(),
            "size_hw": list(shapes[i]),
            "inliers": int(inl),
            "calibrated": bool(ok_p),
        })

    return {
        "ok": True,
        "method": "background_essential_ransac",
        "num_cameras": len(cameras_out),
        "cameras": cameras_out,
    }
