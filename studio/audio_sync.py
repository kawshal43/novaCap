"""Standalone PyAV audio decoding, VFR detection, and multi-camera Audio Auto-Sync for Nova Cap.

Ports BlendCap's proven 3-band onset cross-correlation + witness verification algorithm
so Nova Cap can auto-sync 2-6 Body Cameras + Dedicated Android HMC Face Cam + external WAV
tracks directly in Python without requiring Blender's `aud` module or system FFmpeg.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

RATE = 8000                 # samples/sec for onset sync
BLOCK = 8                   # samples per onset value -> 1000 Hz onset track
ONSET_RATE = RATE // BLOCK  # 1000 values/sec
BANDS = ((150.0, 600.0), (600.0, 1800.0), (1800.0, 3800.0))
MAX_SEC = 1200.0
ONSET_SMOOTH = 0.008
ONSET_STEP = 0.020
MIN_SHARED = 2.0
MIN_SHARED_PART = 0.30
MAX_SHARED_NEEDED = 10.0
LAG_Z = 6.0
LAG_Z_SINGLE = 8.5
LAG_RATIO = 1.22
RUNNER_GUARD = 0.10
WITNESS_SEC = (1.5, 8.0)
WITNESS_MAX = 12
WITNESS_WINDOW = 0.35
WITNESS_TOL = 0.065         # 65 ms tolerates indoor room echo + AAC packet jitter (fine motion sync refines <= 5 frames)
WITNESS_Z = 3.8
WITNESS_MIN = 2


def read_audio_mono(
    path: str | Path,
    target_rate: int = RATE,
    max_sec: float = MAX_SEC,
) -> np.ndarray | None:
    """Decode the first audio stream of any video/audio file to mono float32 at `target_rate`."""
    p = str(path)
    if not p or not os.path.isfile(p):
        return None
    try:
        import av
    except ImportError:
        return None

    chunks: list[np.ndarray] = []
    total_samples = 0
    max_samples = int(round(max_sec * target_rate)) if max_sec and max_sec > 0 else 0

    try:
        with av.open(p) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return None
            stream = audio_streams[0]
            resampler = av.audio.resampler.AudioResampler(
                format="flt",
                layout="mono",
                rate=int(target_rate),
            )
            for frame in container.decode(stream):
                out_frames = resampler.resample(frame)
                if not isinstance(out_frames, list):
                    out_frames = [out_frames] if out_frames is not None else []
                for of in out_frames:
                    arr = of.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                    if arr.size:
                        chunks.append(arr)
                        total_samples += arr.size
                if max_samples and total_samples >= max_samples:
                    break
            # Flush resampler
            for of in resampler.resample(None) or []:
                arr = of.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                if arr.size:
                    chunks.append(arr)
                    total_samples += arr.size
    except Exception:
        return None

    if not chunks:
        return None
    data = np.concatenate(chunks)
    if max_samples and data.size > max_samples:
        data = data[:max_samples]
    if data.size < int(target_rate * 0.25):
        return None
    return np.clip(data, -1.0, 1.0).astype(np.float32, copy=False)


def probe_media_extended(path: str | Path) -> dict[str, Any]:
    """Inspect video dimensions, FPS, frame count, audio presence, and VFR jitter."""
    p = str(path)
    info: dict[str, Any] = {
        "path": p,
        "exists": os.path.isfile(p),
        "fps": 30.0,
        "frames": 0,
        "width": 0,
        "height": 0,
        "duration_sec": 0.0,
        "has_audio": False,
        "audio_sr": 0,
        "vfr_warning": False,
        "vfr_detail": "",
    }
    if not info["exists"]:
        return info

    # OpenCV baseline for video frames
    cap = cv2.VideoCapture(p)
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        if fps > 0.5:
            info["fps"] = round(fps, 4)
        info["frames"] = max(0, fc)
        info["width"] = w
        info["height"] = h
        if info["fps"] > 0 and fc > 0:
            info["duration_sec"] = round(fc / info["fps"], 3)

    # PyAV inspection for audio presence & Variable Frame Rate (VFR) check
    try:
        import av

        with av.open(p) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if audio_streams:
                info["has_audio"] = True
                info["audio_sr"] = int(audio_streams[0].rate or 0)
                if info["duration_sec"] <= 0 and container.duration:
                    info["duration_sec"] = round(float(container.duration) / 1_000_000.0, 3)

            video_streams = [s for s in container.streams if s.type == "video"]
            if video_streams:
                vs = video_streams[0]
                tb = float(vs.time_base) if vs.time_base else 0.0
                pts_list: list[float] = []
                for pkt in container.demux(vs):
                    if pkt.pts is not None and tb > 0:
                        pts_list.append(float(pkt.pts) * tb)
                    if len(pts_list) >= 90:
                        break
                if len(pts_list) >= 16:
                    pts_sorted = np.sort(np.asarray(pts_list, dtype=np.float64))
                    dt = np.diff(pts_sorted)
                    dt = dt[dt > 1e-6]
                    if dt.size >= 12:
                        med = float(np.median(dt))
                        if med > 0:
                            rel_dev = np.abs(dt - med) / med
                            # Flag VFR if >15% of frames deviate >12% from median frame interval
                            frac_bad = float(np.mean(rel_dev > 0.12))
                            max_dev = float(np.percentile(rel_dev, 95))
                            if frac_bad > 0.15 and max_dev > 0.15:
                                info["vfr_warning"] = True
                                min_fps = 1.0 / float(np.percentile(dt, 95))
                                max_fps = 1.0 / float(np.percentile(dt, 5))
                                info["vfr_detail"] = (
                                    f"Variable Frame Rate detected ({min_fps:.1f}-{max_fps:.1f} fps). "
                                    "Fine motion sync will help, but CFR recording is recommended."
                                )
    except Exception:
        pass

    return info


def onsets(samples: np.ndarray | None, rate: int = RATE) -> np.ndarray | None:
    """Compute 3-band compressed loudness rise (onset) curves at ONSET_RATE Hz."""
    if samples is None:
        return None
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size < rate:
        return None
    if float(np.max(np.abs(x))) < 1e-4:
        return None
    x = x - x.mean()
    n_fft = 1 << int(np.ceil(np.log2(x.size)))
    spec = np.fft.rfft(x, n_fft)
    freq = np.fft.rfftfreq(n_fft, 1.0 / rate)
    block = max(1, rate // ONSET_RATE)
    n = x.size // block
    if n < 50:
        return None
    smooth = max(1, int(round(ONSET_SMOOTH * ONSET_RATE)))
    step = max(1, int(round(ONSET_STEP * ONSET_RATE)))
    out = np.zeros((len(BANDS), n), dtype=np.float64)
    kernel = np.ones(smooth, dtype=np.float64) / smooth
    for i, (lo, hi) in enumerate(BANDS):
        band = np.fft.irfft(np.where((freq >= lo) & (freq < hi), spec, 0.0), n_fft)[: n * block]
        loud = np.abs(band).reshape(n, block).mean(axis=1)
        loud = np.convolve(loud, kernel, mode="same")
        loud = np.power(loud + 1e-9, 0.3)
        rise = np.zeros(n, dtype=np.float64)
        rise[step:] = loud[step:] - loud[:-step]
        out[i] = np.maximum(rise, 0.0)
    return out


def _slide(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalized FFT cross-correlation over every valid overlap between a and b."""
    na, nb = a.size, b.size
    n = 1 << int(np.ceil(np.log2(na + nb)))
    raw = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    cc = np.concatenate([raw[n - (nb - 1) :], raw[:na]])
    k = np.arange(-(nb - 1), na)
    a0, a1 = np.maximum(k, 0), np.minimum(na, nb + k)
    b0, b1 = np.maximum(-k, 0), np.minimum(nb, na - k)
    ca = np.concatenate([[0.0], np.cumsum(a * a)])
    cb = np.concatenate([[0.0], np.cumsum(b * b)])
    ea = ca[a1] - ca[a0]
    eb = cb[b1] - cb[b0]
    return cc / np.sqrt(ea * eb + 1e-12), a1 - a0


def measure_lag(on_a: np.ndarray | None, on_b: np.ndarray | None, fps: float = 24.0) -> dict[str, Any]:
    """Measure how many seconds camera B started AFTER camera A (negative = B started earlier).

    Sign matches `two_camera_merge.py --sync-offset` directly:
      offset_frames = round(lag_sec * fps)
      positive => Cam A leads Cam B (Cam A started earlier)
    """
    res: dict[str, Any] = {
        "ok": False,
        "confidence": "none",
        "lag_sec": 0.0,
        "offset_frames": 0,
        "why": "",
        "z": 0.0,
        "ratio": 0.0,
        "witnesses": 0,
        "against": 0,
        "pieces": 0,
    }
    if on_a is None or on_b is None:
        res["why"] = "No audio track or silence"
        return res

    na, nb = on_a.shape[1], on_b.shape[1]
    need = int(
        ONSET_RATE
        * min(
            MAX_SHARED_NEEDED,
            max(MIN_SHARED, MIN_SHARED_PART * min(na, nb) / ONSET_RATE),
        )
    )
    need = min(need, min(na, nb) - 10)
    if need < 200 or min(na, nb) < 400:
        res["why"] = "Clip too short for audio sync"
        return res

    score = None
    shared = None
    used = 0
    for i in range(on_a.shape[0]):
        a = on_a[i] - on_a[i].mean()
        b = on_b[i] - on_b[i].mean()
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        s, sh = _slide(a, b)
        score = s if score is None else score + s
        shared = sh
        used += 1
    if not used or score is None or shared is None:
        res["why"] = "Silent audio track"
        return res

    score = (score / used) * np.sqrt(shared / float(max(1, shared.max())))
    valid = shared >= need
    if not valid.any():
        res["why"] = "Insufficient overlap"
        return res

    lags = np.arange(-(nb - 1), na)
    masked = np.where(valid, score, -np.inf)
    k0 = int(np.argmax(masked))
    peak = float(score[k0])

    guard = int(RUNNER_GUARD * ONSET_RATE)
    others = valid.copy()
    others[max(0, k0 - guard) : k0 + guard + 1] = False
    rest = score[others]
    if rest.size < 50:
        res["why"] = "Clip too short"
        return res

    med = float(np.median(rest))
    mad = float(np.median(np.abs(rest - med))) * 1.4826 + 1e-12
    z = (peak - med) / mad
    runner = float(rest.max())
    ratio = peak / runner if runner > 1e-9 else 99.0
    lag = int(lags[k0])
    lag_sec = lag / float(ONSET_RATE)

    res["z"] = round(z, 2)
    res["ratio"] = round(ratio, 2)
    res["lag_sec"] = round(lag_sec, 4)
    res["offset_frames"] = int(round(lag_sec * max(1.0, fps)))

    # Multi-segment witness verification
    win = int(WITNESS_WINDOW * ONSET_RATE)
    a0, a1 = max(lag, 0) + win, min(na, nb + lag) - win
    shared_n = max(0, a1 - a0)
    agree = against = asked = 0
    if shared_n >= int(WITNESS_SEC[0] * ONSET_RATE):
        piece = int(
            ONSET_RATE
            * min(WITNESS_SEC[1], max(WITNESS_SEC[0], shared_n / ONSET_RATE / 6.0))
        )
        count = int(min(WITNESS_MAX, shared_n // max(1, piece)))
        tol = max(WITNESS_TOL, 0.45 / max(fps, 1.0)) * ONSET_RATE
        for j in range(count):
            s0 = (
                a0 + int(round(j * (shared_n - piece) / max(1, count - 1)))
                if count > 1
                else a0
            )
            b_lo = s0 - lag - win
            b_hi = s0 - lag + piece + win
            if b_lo < 0 or b_hi > nb:
                continue
            local = np.zeros(2 * win + 1, dtype=np.float64)
            bands = 0
            for i in range(on_a.shape[0]):
                pa = on_a[i, s0 : s0 + piece]
                pb = on_b[i, b_lo:b_hi]
                pa = pa - pa.mean()
                pb = pb - pb.mean()
                if pa.std() < 1e-9 or pb.std() < 1e-9:
                    continue
                c = np.correlate(pb, pa, mode="valid")
                cs = np.concatenate([[0.0], np.cumsum(pb * pb)])
                eb = cs[piece:] - cs[:-piece]
                local += c[::-1] / np.sqrt((pa * pa).sum() * eb[::-1] + 1e-12)
                bands += 1
            if not bands:
                continue
            asked += 1
            local /= bands
            kk = int(np.argmax(local))
            away = np.ones(local.size, dtype=bool)
            away[max(0, kk - guard // 2) : kk + guard // 2 + 1] = False
            if not away.any():
                continue
            m = float(np.median(local[away]))
            sd = float(np.median(np.abs(local[away] - m))) * 1.4826 + 1e-12
            peak_loc = float(local[kk])
            runner_loc = float(np.max(local[away]))
            zz = (peak_loc - m) / sd
            clear_witness = (zz >= WITNESS_Z) or (peak_loc >= 0.45 and (peak_loc - runner_loc) >= 0.15)
            if clear_witness:
                if abs(kk - win) <= tol:
                    agree += 1
                else:
                    against += 1

    res["witnesses"] = agree
    res["against"] = against
    res["pieces"] = asked

    # Confidence decision:
    # - High: strong global peak + strong runner-up ratio + strong witness consensus
    #   (tolerates a rare stray noisy window when >=75% of voting witnesses agree)
    # - Medium: very strong global peak (clap/short speech) with no conflicting majority
    votes = agree + against
    consensus_ok = (agree >= WITNESS_MIN) and (against == 0 or (agree >= 3 and agree >= 3 * against))
    if z >= LAG_Z and ratio >= LAG_RATIO and consensus_ok:
        res["ok"] = True
        res["confidence"] = "high"
        res["why"] = f"Locked ({agree}/{asked} segments agree, z={z:.1f})"
    elif z >= LAG_Z_SINGLE and ratio >= 1.50 and (against == 0 or agree >= against):
        res["ok"] = True
        res["confidence"] = "medium"
        res["why"] = f"Strong event peak ({agree}/{votes} agree, z={z:.1f}) — verify in Sync Grid"
    else:
        res["ok"] = False
        res["confidence"] = "low"
        if against > 0:
            res["why"] = "Conflicting audio segments — use manual Sync Slide"
        elif ratio < LAG_RATIO:
            res["why"] = "Ambiguous audio (repetitive beat or room hum) — use manual Sync Slide"
        else:
            res["why"] = f"Weak match (z={z:.1f}) — use manual Sync Slide"
    return res


def sync_clips_by_audio(
    ref_path: str,
    targets: dict[str, str],
    fps: float = 24.0,
) -> dict[str, dict[str, Any]]:
    """Sync multiple clips (body cams B-F, HMC face cam, external WAV) against reference Cam A."""
    ref_audio = read_audio_mono(ref_path, target_rate=RATE)
    on_a = onsets(ref_audio, rate=RATE)
    results: dict[str, dict[str, Any]] = {}

    if on_a is None:
        for key in targets:
            results[key] = {
                "ok": False,
                "confidence": "none",
                "lag_sec": 0.0,
                "offset_frames": 0,
                "why": "Reference Camera A has no usable audio track",
                "z": 0.0,
                "ratio": 0.0,
                "witnesses": 0,
            }
        return results

    for key, tpath in targets.items():
        if not tpath or not os.path.isfile(tpath):
            results[key] = {
                "ok": False,
                "confidence": "none",
                "lag_sec": 0.0,
                "offset_frames": 0,
                "why": "File missing",
                "z": 0.0,
                "ratio": 0.0,
                "witnesses": 0,
            }
            continue
        if os.path.normcase(os.path.abspath(tpath)) == os.path.normcase(os.path.abspath(ref_path)):
            results[key] = {
                "ok": True,
                "confidence": "high",
                "lag_sec": 0.0,
                "offset_frames": 0,
                "why": "Same source as Camera A",
                "z": 99.0,
                "ratio": 99.0,
                "witnesses": 12,
            }
            continue
        aud_b = read_audio_mono(tpath, target_rate=RATE)
        on_b = onsets(aud_b, rate=RATE)
        results[key] = measure_lag(on_a, on_b, fps=fps)
    return results


def conform_video_to_cfr(
    src_path: str | Path,
    out_path: str | Path,
    target_fps: float,
    max_width: int = 1920,
    progress_cb=None,
) -> dict[str, Any]:
    """Convert a VFR or mismatched-FPS video to strict Constant Frame Rate using true PTS timestamps.

    Uses PyAV (bundled FFmpeg) so mixed Android phone footage (e.g. 15.8 fps VFR + 30 fps CFR)
    locks frame-for-frame on the exact same timeline without needing system ffmpeg in PATH.
    """
    import av
    from fractions import Fraction

    src = str(src_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fps_out = float(round(target_fps)) if abs(target_fps - round(target_fps)) < 0.15 else float(target_fps)
    fps_frac = Fraction(fps_out).limit_denominator(1001)
    dt_out = 1.0 / float(fps_frac)

    in_c = av.open(src)
    try:
        v_in = next((s for s in in_c.streams if s.type == "video"), None)
        if v_in is None:
            raise ValueError(f"No video stream in {src}")
        a_in = next((s for s in in_c.streams if s.type == "audio"), None)

        src_w, src_h = v_in.width, v_in.height
        if max_width > 0 and src_w > max_width:
            scale = max_width / float(src_w)
            out_w = (int(round(src_w * scale)) // 2) * 2
            out_h = (int(round(src_h * scale)) // 2) * 2
        else:
            out_w = (src_w // 2) * 2
            out_h = (src_h // 2) * 2

        total_dur = float(in_c.duration) / 1_000_000.0 if in_c.duration else 0.0
        est_frames = max(1, int(round(total_dur * float(fps_frac)))) if total_dur > 0 else 0

        out_c = av.open(str(dst), mode="w")
        encoder_used = "libx264"
        try:
            # Prefer NVIDIA NVENC hardware H.264 (~4-6x faster on RTX GPUs),
            # falling back cleanly to libx264 (veryfast) -> mpeg4 with 1-second GOP.
            v_out = None
            if os.environ.get("NOVACAP_NO_NVENC", "0") != "1":
                try:
                    v_try = out_c.add_stream("h264_nvenc", rate=fps_frac)
                    v_try.width = out_w
                    v_try.height = out_h
                    v_try.pix_fmt = "yuv420p"
                    v_try.gop_size = 30
                    v_try.options = {"preset": "p4", "cq": "20", "rc": "vbr"}
                    v_try.codec_context.open()
                    v_out = v_try
                    encoder_used = "h264_nvenc"
                except Exception:
                    out_c.close()
                    out_c = av.open(str(dst), mode="w")
                    v_out = None

            if v_out is None:
                try:
                    v_out = out_c.add_stream("libx264", rate=fps_frac)
                    v_out.options = {"preset": "veryfast", "crf": "20", "g": "30"}
                    v_out.gop_size = 30
                    encoder_used = "libx264"
                except Exception:
                    v_out = out_c.add_stream("mpeg4", rate=fps_frac)
                    v_out.bit_rate = 8_000_000
                    v_out.gop_size = 30
                    encoder_used = "mpeg4"
                v_out.width = out_w
                v_out.height = out_h
                v_out.pix_fmt = "yuv420p"

            a_out = None
            resampler = None
            if a_in is not None:
                a_out = out_c.add_stream("aac", rate=48000)
                a_out.layout = "mono"
                resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=48000)

            tb_v = float(v_in.time_base)
            t0: float | None = None
            prev_bgr: np.ndarray | None = None
            prev_t: float = 0.0
            out_idx = 0
            last_pct = -1

            # Pass 1: Video frames resampled strictly by real PTS timestamp
            for frame in in_c.decode(v_in):
                pts = float(frame.pts) * tb_v if frame.pts is not None else (prev_t + dt_out)
                if t0 is None:
                    t0 = pts
                t_rel = max(0.0, pts - t0)
                bgr = frame.to_ndarray(format="bgr24")
                if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
                    bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

                if prev_bgr is None:
                    # Emit frame 0
                    vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                    vf.pts = out_idx
                    for pkt in v_out.encode(vf):
                        out_c.mux(pkt)
                    out_idx += 1
                    prev_bgr = bgr
                    prev_t = t_rel
                    continue

                # Fill every target CFR tick up to current frame's real timestamp
                while out_idx * dt_out <= t_rel + 0.5 * dt_out:
                    t_tick = out_idx * dt_out
                    pick = prev_bgr if abs(t_tick - prev_t) < abs(t_rel - t_tick) else bgr
                    vf = av.VideoFrame.from_ndarray(pick, format="bgr24")
                    vf.pts = out_idx
                    for pkt in v_out.encode(vf):
                        out_c.mux(pkt)
                    out_idx += 1
                    if progress_cb and est_frames > 0:
                        pct = min(90, int(90 * out_idx / est_frames))
                        if pct != last_pct:
                            last_pct = pct
                            progress_cb(float(pct), f"CFR Conform {out_idx}/{est_frames}")

                prev_bgr = bgr
                prev_t = t_rel

            for pkt in v_out.encode():
                out_c.mux(pkt)

            # Pass 2: Audio stream re-muxed cleanly at 48 kHz mono
            if a_in is not None and a_out is not None and resampler is not None:
                in_c.seek(0)
                a_pts = 0
                for aframe in in_c.decode(a_in):
                    outs = resampler.resample(aframe)
                    if not isinstance(outs, list):
                        outs = [outs] if outs is not None else []
                    for of in outs:
                        of.pts = a_pts
                        a_pts += of.samples
                        for pkt in a_out.encode(of):
                            out_c.mux(pkt)
                for of in resampler.resample(None) or []:
                    of.pts = a_pts
                    a_pts += of.samples
                    for pkt in a_out.encode(of):
                        out_c.mux(pkt)
                for pkt in a_out.encode():
                    out_c.mux(pkt)
        finally:
            out_c.close()
    finally:
        in_c.close()

    if progress_cb:
        progress_cb(100.0, f"CFR Conform complete ({out_idx}f @ {float(fps_frac):.2f} fps via {encoder_used})")
    return {
        "path": str(dst),
        "fps": float(fps_frac),
        "frames": out_idx,
        "width": out_w,
        "height": out_h,
        "encoder": encoder_used,
    }
