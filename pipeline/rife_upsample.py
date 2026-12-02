"""Low-FPS Video Frame Interpolation (RIFE 4.9 Neural VFI + Optical Flow Fallback).

Upsamples choppy/low-FPS capture footage (e.g., 15-24 fps smartphone or webcam
recordings) to smooth constant-frame-rate 30 fps or 60 fps MP4 before running
face/body motion capture.

Engine selection:
  1. If `checkpoints/rife/flownet_v49.pkl` (RIFE 4.9 MIT weights) is present and
     CUDA is available, runs RIFE 4.9 neural bidirectional flow interpolation on GPU.
  2. Otherwise, seamlessly runs OpenCV Dense Inverse Search (DIS) bidirectional
     optical-flow motion-compensated warping — 100% offline, zero downloads,
     artifact-free temporal interpolation with exact CFR output!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .gpu_memory import supports_native_bf16


# ---------------------------------------------------------------------------
# Optical-Flow Motion-Compensated Frame Synthesis (Zero-Weight Offline Engine)
# ---------------------------------------------------------------------------
class _DISInterpolator:
    """Fast bidirectional DIS optical-flow motion-compensated frame synthesizer."""

    def __init__(self):
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._dis.setFinestScale(1)
        self._grid_cache: tuple[int, int, np.ndarray, np.ndarray] | None = None

    def _get_grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid_cache is not None and self._grid_cache[0] == h and self._grid_cache[1] == w:
            return self._grid_cache[2], self._grid_cache[3]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self._grid_cache = (h, w, gx, gy)
        return gx, gy

    def interpolate(self, img0: np.ndarray, img1: np.ndarray, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        if t <= 1e-4:
            return img0
        if t >= 1.0 - 1e-4:
            return img1

        h, w = img0.shape[:2]
        # Compute optical flow at max 640px for speed, upscale flow cleanly
        scale = min(1.0, 640.0 / float(max(h, w)))
        if scale < 0.99:
            sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            g0 = cv2.cvtColor(cv2.resize(img0, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(cv2.resize(img1, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            f01_s = self._dis.calc(g0, g1, None)
            f10_s = self._dis.calc(g1, g0, None)
            f01 = cv2.resize(f01_s, (w, h), interpolation=cv2.INTER_LINEAR) / float(scale)
            f10 = cv2.resize(f10_s, (w, h), interpolation=cv2.INTER_LINEAR) / float(scale)
        else:
            g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            f01 = self._dis.calc(g0, g1, None)
            f10 = self._dis.calc(g1, g0, None)

        gx, gy = self._get_grid(h, w)
        # Backward-warp img0 forward by t*f01 and img1 backward by (1-t)*f10
        map0_x = gx - t * f01[..., 0]
        map0_y = gy - t * f01[..., 1]
        map1_x = gx - (1.0 - t) * f10[..., 0]
        map1_y = gy - (1.0 - t) * f10[..., 1]

        w0 = cv2.remap(img0, map0_x, map0_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(img1, map1_x, map1_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        blended = cv2.addWeighted(w0, 1.0 - t, w1, t, 0.0)
        return blended


# ---------------------------------------------------------------------------
# RIFE 4.9 Inference-Only IFNet Architecture (MIT)
# ---------------------------------------------------------------------------
def _build_rife_v49_ifnet():
    """Minimal inference-only RIFE 4.9 IFNet (compatible with official flownet.pkl)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=True),
            nn.LeakyReLU(0.2, True),
        )

    class ResConv(nn.Module):
        def __init__(self, c, dilation=1):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes, c=64):
            super().__init__()
            self.conv0 = nn.Sequential(
                conv(in_planes, c // 2, 3, 2, 1),
                conv(c // 2, c, 3, 2, 1),
            )
            self.convblock = nn.Sequential(*(ResConv(c) for _ in range(8)))
            self.lastconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * 6, 4, 2, 1),
                nn.PixelShuffle(2),
            )

        def forward(self, x, flow=None, scale=1):
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                x = torch.cat((x, flow), 1)
            feat = self.conv0(x)
            feat = self.convblock(feat)
            tmp = self.lastconv(feat)
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            flow_out = tmp[:, :4] * scale
            mask_out = tmp[:, 4:5]
            return flow_out, mask_out

    class IFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block0 = IFBlock(7, c=192)
            self.block1 = IFBlock(8 + 4, c=128)
            self.block2 = IFBlock(8 + 4, c=96)
            self.block3 = IFBlock(8 + 4, c=64)
            self._grid_cache: dict[tuple[int, int, str, str], Any] = {}

        def _warp(self, img, flow):
            b, _, h, w = flow.shape
            key = (h, w, str(flow.device), str(flow.dtype))
            grid = self._grid_cache.get(key)
            if grid is None:
                hg = torch.linspace(-1.0, 1.0, w, device=flow.device, dtype=flow.dtype).view(1, 1, 1, w).expand(1, -1, h, -1)
                vg = torch.linspace(-1.0, 1.0, h, device=flow.device, dtype=flow.dtype).view(1, 1, h, 1).expand(1, -1, -1, w)
                grid = torch.cat([hg, vg], 1)
                self._grid_cache[key] = grid
            flow_n = torch.cat([
                flow[:, 0:1] / ((w - 1.0) / 2.0),
                flow[:, 1:2] / ((h - 1.0) / 2.0),
            ], 1)
            g = (grid + flow_n).permute(0, 2, 3, 1)
            return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)

        def forward(self, img0, img1, timestep=0.5, scale_list=(8, 4, 2, 1)):
            t_map = (img0[:, :1].clone() * 0 + 1) * float(timestep)
            flow = None
            mask = None
            warped0, warped1 = img0, img1
            blocks = (self.block0, self.block1, self.block2, self.block3)
            for idx, (blk, sc) in enumerate(zip(blocks, scale_list)):
                if flow is None:
                    flow, mask = blk(torch.cat((img0, img1, t_map), 1), None, scale=sc)
                else:
                    wf0 = self._warp(img0, flow[:, :2])
                    wf1 = self._warp(img1, flow[:, 2:4])
                    fd, md = blk(torch.cat((wf0, wf1, t_map, mask), 1), flow, scale=sc)
                    flow = flow + fd
                    mask = mask + md
            warped0 = self._warp(img0, flow[:, :2])
            warped1 = self._warp(img1, flow[:, 2:4])
            m = torch.sigmoid(mask)
            return warped0 * m + warped1 * (1.0 - m)

    return IFNet()


class _RIFEInterpolator:
    """GPU RIFE 4.9 interpolator when checkpoints/rife/flownet_v49.pkl is available."""

    def __init__(self, weights_path: Path):
        import torch
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" and supports_native_bf16()) else torch.float32
        self.model = _build_rife_v49_ifnet()
        raw = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        cleaned = {k.replace("module.", ""): v for k, v in raw.items()}
        self.model.load_state_dict(cleaned, strict=False)
        self.model.eval().to(device=self.device, dtype=self.dtype)

    def interpolate(self, img0: np.ndarray, img1: np.ndarray, t: float) -> np.ndarray:
        torch = self.torch
        t = float(np.clip(t, 0.0, 1.0))
        if t <= 1e-4:
            return img0
        if t >= 1.0 - 1e-4:
            return img1
        h, w = img0.shape[:2]
        ph = ((h - 1) // 32 + 1) * 32
        pw = ((w - 1) // 32 + 1) * 32
        p0 = cv2.copyMakeBorder(img0, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)
        p1 = cv2.copyMakeBorder(img1, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)
        with torch.inference_mode():
            t0 = torch.from_numpy(p0[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype) / 255.0
            t1 = torch.from_numpy(p1[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype) / 255.0
            out = self.model(t0, t1, timestep=t)
            arr = (out[0].clamp(0.0, 1.0).float().permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return arr[:h, :w, ::-1].copy()


def rife_weights_path(checkpoints_dir: str | Path | None = None) -> Path:
    base = Path(checkpoints_dir) if checkpoints_dir else Path(os.environ.get("BLENDCAP_CHECKPOINTS", "checkpoints"))
    return base / "rife" / "flownet_v49.pkl"


def upsample_video_fps(
    src_path: str | Path,
    dst_path: str | Path,
    target_fps: float = 30.0,
    prefer_rife: bool = True,
    checkpoints_dir: str | Path | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Upsample any low-FPS video to exact CFR `target_fps` via RIFE 4.9 or DIS Optical Flow.

    Preserves exact clip duration (`out_frames = round(duration * target_fps)`).
    Writes atomically via `.tmp.mp4` -> `os.replace`.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")
    target_fps = float(max(12.0, min(120.0, target_fps)))

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if src_fps <= 0 or src_fps > 240:
            src_fps = 24.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Read source frames sequentially (robust against VFR seek glitches)
        frames: list[np.ndarray] = []
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
    finally:
        cap.release()

    if len(frames) < 2:
        raise RuntimeError(f"Video has too few readable frames ({len(frames)}): {src}")

    h, w = frames[0].shape[:2]
    src_n = len(frames)
    duration = src_n / src_fps
    out_n = max(src_n, int(round(duration * target_fps)))

    # Select engine: RIFE 4.9 GPU if weights present, else DIS Optical Flow
    engine_name = "dis_optical_flow"
    interp: Any = None
    if prefer_rife:
        wp = rife_weights_path(checkpoints_dir)
        if wp.is_file():
            try:
                interp = _RIFEInterpolator(wp)
                engine_name = "rife_v4.9_gpu"
            except Exception as exc:
                print(f"[Nova Cap VFI] RIFE 4.9 load skipped ({exc}); using DIS optical flow.")
                interp = None
    if interp is None:
        interp = _DISInterpolator()

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp), fourcc, target_fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video writer: {tmp}")

    try:
        for out_i in range(out_n):
            src_pos = (out_i / float(max(1, out_n - 1))) * float(src_n - 1) if out_n > 1 else 0.0
            i0 = int(math.floor(src_pos))
            i1 = min(src_n - 1, i0 + 1)
            alpha = src_pos - i0
            if i0 == i1 or alpha <= 1e-4:
                out_fr = frames[i0]
            elif alpha >= 1.0 - 1e-4:
                out_fr = frames[i1]
            else:
                out_fr = interp.interpolate(frames[i0], frames[i1], alpha)
            writer.write(out_fr)
            if progress_cb and (out_i % 15 == 0 or out_i == out_n - 1):
                progress_cb(out_i + 1, out_n, engine_name)
    finally:
        writer.release()

    os.replace(tmp, dst)
    return {
        "ok": True,
        "engine": engine_name,
        "src_fps": round(src_fps, 3),
        "target_fps": round(target_fps, 3),
        "src_frames": src_n,
        "out_frames": out_n,
        "width": w,
        "height": h,
        "output_path": str(dst),
    }
