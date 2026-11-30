"""Hybrid Android HMC Facial Mocap + wav2arkit ONNX Lip-Sync + ARKit CSV Importer for Nova Cap.

Combines:
  1. Visual HMC face capture (MediaPipe Face Landmarker -> 52 ARKit + 478 landmarks + eye gaze)
  2. Speech-driven neural lip-sync (`myned-ai/wav2arkit_cpu` ONNX -> 52 ARKit @ 30 fps)
  3. Vocal-band Voice Activity Detection (VAD) gate so speech lip-sync sharpens M/B/P/F/V
     and jaw dynamics during dialogue while silent acting/smiles/blinks stay 100% visual!
  4. Non-destructive caching of both streams inside `face_frames.npz` for <0.2s live re-blending.
  5. Direct importer for external Live Link Face / Unreal MetaHuman Animator ARKit 52 CSV files.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import CHECKPOINTS_DIR
from .audio_sync import read_audio_mono

WAV2ARKIT_DIR = CHECKPOINTS_DIR / "wav2arkit"
WAV2ARKIT_ONNX = WAV2ARKIT_DIR / "wav2arkit_cpu.onnx"
WAV2ARKIT_DATA = WAV2ARKIT_DIR / "wav2arkit_cpu.onnx.data"
WAV2ARKIT_SR = 16000
WAV2ARKIT_FPS = 30.0

ARKIT_52_NAMES: list[str] = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
]

# Region classification for hybrid video + audio fusion
UPPER_FACE_SET = {
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "noseSneerLeft", "noseSneerRight",
}

EMOTION_MOUTH_SET = {
    "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight",
    "cheekPuff",
}

SPEECH_LOWER_SET = set(ARKIT_52_NAMES) - UPPER_FACE_SET - EMOTION_MOUTH_SET

_ORT_SESSION = None


def wav2arkit_status() -> dict[str, Any]:
    """Check whether local wav2arkit ONNX weights exist on E:."""
    onnx_ok = WAV2ARKIT_ONNX.is_file()
    data_ok = WAV2ARKIT_DATA.is_file()
    size_mb = 0.0
    if onnx_ok:
        size_mb += WAV2ARKIT_ONNX.stat().st_size / (1024 * 1024)
    if data_ok:
        size_mb += WAV2ARKIT_DATA.stat().st_size / (1024 * 1024)
    return {
        "available": bool(onnx_ok and data_ok),
        "onnx_path": str(WAV2ARKIT_ONNX),
        "size_mb": round(size_mb, 1),
    }


def _register_cuda_dll_dirs():
    """Make PyTorch's bundled CUDA/cuDNN DLLs visible to ONNX Runtime on Windows without importing torch."""
    if os.name != "nt":
        return
    try:
        import sysconfig
        purelib = Path(sysconfig.get_paths()["purelib"])
        for rel in (
            Path("torch") / "lib",
            Path("nvidia") / "cudnn" / "bin",
            Path("nvidia") / "cublas" / "bin",
            Path("nvidia") / "cuda_runtime" / "bin",
        ):
            d = purelib / rel
            if d.is_dir():
                try:
                    os.add_dll_directory(str(d))
                except Exception:
                    pass
                if str(d) not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _get_wav2arkit_session():
    global _ORT_SESSION
    if _ORT_SESSION is not None:
        return _ORT_SESSION
    if not WAV2ARKIT_ONNX.is_file() or not WAV2ARKIT_DATA.is_file():
        raise FileNotFoundError(
            f"wav2arkit ONNX weights missing in {WAV2ARKIT_DIR}. "
            "Expected wav2arkit_cpu.onnx and wav2arkit_cpu.onnx.data."
        )
    _register_cuda_dll_dirs()
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3

    use_cuda = (
        os.environ.get("NOVACAP_WAV2ARKIT_CPU", "0") != "1"
        and "CUDAExecutionProvider" in ort.get_available_providers()
    )
    if use_cuda:
        try:
            _ORT_SESSION = ort.InferenceSession(
                str(WAV2ARKIT_ONNX),
                sess_options=opts,
                providers=[
                    ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
                    "CPUExecutionProvider",
                ],
            )
            return _ORT_SESSION
        except Exception:
            pass

    _ORT_SESSION = ort.InferenceSession(
        str(WAV2ARKIT_ONNX),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return _ORT_SESSION


def _load_wav2arkit_names() -> list[str]:
    cfg_path = WAV2ARKIT_DIR / "config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            names = data.get("blendshape_names") or data.get("blendshapes")
            if isinstance(names, list) and len(names) == 52:
                return [str(n) for n in names]
        except Exception:
            pass
    return list(ARKIT_52_NAMES)


def compute_speech_vad_gate(
    audio_16k: np.ndarray,
    num_frames: int,
    target_fps: float,
    vad_threshold: float = 0.15,
) -> np.ndarray:
    """Compute a smooth per-frame Voice Activity gate in [0, 1] from vocal-band RMS energy."""
    if num_frames <= 0:
        return np.zeros((0,), dtype=np.float32)
    x = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    if x.size < 160:
        return np.zeros((num_frames,), dtype=np.float32)

    # Bandpass 250 Hz - 3600 Hz (human speech formants, ignoring room rumble/AC hum)
    n_fft = 1 << int(np.ceil(np.log2(max(256, x.size))))
    spec = np.fft.rfft(x - x.mean(), n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / WAV2ARKIT_SR)
    vocal = np.fft.irfft(np.where((freqs >= 250.0) & (freqs <= 3600.0), spec, 0.0), n_fft)[: x.size]

    # Per-frame RMS window (~50 ms centered on each video frame)
    half_win = int(round(0.025 * WAV2ARKIT_SR))
    rms = np.zeros(num_frames, dtype=np.float64)
    for f in range(num_frames):
        center = int(round((f + 0.5) / max(1.0, target_fps) * WAV2ARKIT_SR))
        lo = max(0, center - half_win)
        hi = min(vocal.size, center + half_win)
        if hi > lo:
            seg = vocal[lo:hi]
            rms[f] = float(np.sqrt(np.mean(seg * seg)))

    # Robust adaptive normalization (noise floor = p15, speech peak = p95)
    p15 = float(np.percentile(rms, 15))
    p95 = float(np.percentile(rms, 95))
    if p95 < 0.0025:
        # Practically silent track
        return np.zeros((num_frames,), dtype=np.float32)

    denom = max(p95 - p15, 0.004)
    norm = np.clip((rms - p15) / denom, 0.0, 1.5)

    # Soft knee threshold around vad_threshold
    thr = float(np.clip(vad_threshold, 0.02, 0.85))
    soft = np.clip((norm - thr * 0.65) / max(0.08, thr * 0.85), 0.0, 1.0)

    # Asymmetric attack/release smoothing: fast attack (~35 ms), smooth release (~140 ms)
    attack_alpha = min(1.0, 1.0 / max(1.0, 0.035 * target_fps))
    release_alpha = min(1.0, 1.0 / max(1.0, 0.140 * target_fps))
    gate = np.zeros(num_frames, dtype=np.float64)
    cur = 0.0
    for i in range(num_frames):
        target = float(soft[i])
        alpha = attack_alpha if target > cur else release_alpha
        cur += alpha * (target - cur)
        gate[i] = cur
    gate = gaussian_filter1d(gate, sigma=max(0.5, 0.02 * target_fps))
    return np.clip(gate, 0.0, 1.0).astype(np.float32)


def run_wav2arkit_audio(
    audio_source_path: str | Path,
    start_sec: float,
    num_frames: int,
    target_fps: float,
    audio_offset_ms: float = 0.0,
    vad_threshold: float = 0.15,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run local wav2arkit ONNX on a synchronized slice of audio.

    Returns:
        audio_bs: (num_frames, 52) float32 in [0, 1] aligned to `names`
        vad_gate: (num_frames,) float32 in [0, 1]
        names: list of 52 canonical ARKit blendshape names
    """
    names = _load_wav2arkit_names()
    if num_frames <= 0:
        return np.zeros((0, 52), dtype=np.float32), np.zeros((0,), dtype=np.float32), names

    if progress_cb:
        progress_cb(10.0, "Decoding 16 kHz dialogue audio...")

    full_audio = read_audio_mono(audio_source_path, target_rate=WAV2ARKIT_SR)
    if full_audio is None or full_audio.size < 160:
        raise ValueError(f"Could not decode usable audio from: {audio_source_path}")

    dur_sec = num_frames / max(1.0, target_fps)
    s0_sec = float(start_sec) + float(audio_offset_ms) / 1000.0
    s0 = int(round(s0_sec * WAV2ARKIT_SR))
    need_samples = max(int(round(dur_sec * WAV2ARKIT_SR)), 320)

    # Extract exact aligned window with clean zero padding if out of bounds
    seg = np.zeros(need_samples, dtype=np.float32)
    src_lo = max(0, s0)
    dst_lo = max(0, -s0)
    avail = min(full_audio.size - src_lo, need_samples - dst_lo)
    if avail > 0:
        seg[dst_lo : dst_lo + avail] = full_audio[src_lo : src_lo + avail]

    # Normalize gently if very quiet (without amplifying pure silence)
    peak = float(np.max(np.abs(seg)))
    if 0.005 < peak < 0.25:
        seg_norm = seg * (0.45 / peak)
    else:
        seg_norm = seg

    vad_gate = compute_speech_vad_gate(seg, num_frames, target_fps, vad_threshold=vad_threshold)

    if progress_cb:
        progress_cb(30.0, "Running wav2arkit ONNX lip-sync...")

    sess = _get_wav2arkit_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    # Process in 20-second chunks with 0.5s overlap for long studio takes
    chunk_sec = 20.0
    overlap_sec = 0.5
    chunk_n = int(chunk_sec * WAV2ARKIT_SR)
    ov_n = int(overlap_sec * WAV2ARKIT_SR)

    if seg_norm.size <= chunk_n + ov_n:
        inp = seg_norm.reshape(1, -1).astype(np.float32)
        raw_bs = np.asarray(sess.run([out_name], {in_name: inp})[0], dtype=np.float32)
        if raw_bs.ndim == 3:
            raw_bs = raw_bs[0]
    else:
        expected_30 = max(1, int(np.ceil(WAV2ARKIT_FPS * seg_norm.size / WAV2ARKIT_SR)))
        accum = np.zeros((expected_30, 52), dtype=np.float64)
        weights = np.zeros((expected_30, 1), dtype=np.float64)
        step_n = chunk_n - ov_n
        pos = 0
        total_chunks = max(1, int(np.ceil(seg_norm.size / step_n)))
        c_idx = 0
        while pos < seg_norm.size:
            end = min(seg_norm.size, pos + chunk_n)
            piece = seg_norm[pos:end]
            if piece.size < 400:
                break
            out_c = np.asarray(
                sess.run([out_name], {in_name: piece.reshape(1, -1).astype(np.float32)})[0],
                dtype=np.float32,
            )
            if out_c.ndim == 3:
                out_c = out_c[0]
            f0 = int(round((pos / WAV2ARKIT_SR) * WAV2ARKIT_FPS))
            f1 = min(expected_30, f0 + len(out_c))
            take_n = f1 - f0
            if take_n > 0:
                w = np.ones((take_n, 1), dtype=np.float64)
                fade = min(int(overlap_sec * WAV2ARKIT_FPS), take_n // 3)
                if pos > 0 and fade > 1:
                    w[:fade, 0] = np.linspace(0.0, 1.0, fade)
                if end < seg_norm.size and fade > 1:
                    w[-fade:, 0] = np.linspace(1.0, 0.0, fade)
                accum[f0:f1] += out_c[:take_n] * w
                weights[f0:f1] += w
            c_idx += 1
            if progress_cb:
                progress_cb(30.0 + 55.0 * min(1.0, c_idx / total_chunks), f"wav2arkit chunk {c_idx}/{total_chunks}")
            if end >= seg_norm.size:
                break
            pos += step_n
        raw_bs = (accum / np.maximum(weights, 1e-6)).astype(np.float32)

    raw_bs = np.clip(raw_bs, 0.0, 1.0)

    # Resample 30 fps predictions to exact `num_frames` at `target_fps`
    t_out = np.arange(num_frames, dtype=np.float64) / max(1.0, target_fps)
    t_in = np.arange(len(raw_bs), dtype=np.float64) / WAV2ARKIT_FPS
    bs_resampled = np.zeros((num_frames, 52), dtype=np.float32)
    if len(raw_bs) == 1:
        bs_resampled[:] = raw_bs[0]
    elif len(raw_bs) > 1:
        for ch in range(52):
            bs_resampled[:, ch] = np.interp(t_out, t_in, raw_bs[:, ch])

    if progress_cb:
        progress_cb(95.0, "Aligned audio lip-sync ready")
    return np.clip(bs_resampled, 0.0, 1.0), vad_gate, names


def _blend_arrays_by_region(
    video_bs: np.ndarray,
    video_names: list[str],
    audio_bs: np.ndarray,
    audio_names: list[str],
    vad_gate: np.ndarray,
    audio_mix: float = 0.75,
    emotion_preserve: float = 0.85,
) -> np.ndarray:
    """Region-aware VAD-gated blend of MediaPipe video ARKit + wav2arkit audio ARKit."""
    T = len(video_bs)
    out = np.array(video_bs, dtype=np.float32, copy=True)
    aud_map = {n.lower(): idx for idx, n in enumerate(audio_names)}
    mix = float(np.clip(audio_mix, 0.0, 1.0))
    emo_keep = float(np.clip(emotion_preserve, 0.0, 1.0))
    gate = np.clip(np.asarray(vad_gate[:T], dtype=np.float32), 0.0, 1.0)

    if len(audio_bs) < T:
        pad = np.zeros((T - len(audio_bs), audio_bs.shape[1]), dtype=np.float32)
        audio_bs = np.concatenate([audio_bs, pad], axis=0)
    else:
        audio_bs = audio_bs[:T]

    for v_idx, raw_name in enumerate(video_names):
        clean_name = raw_name.lstrip("_")
        a_idx = aud_map.get(clean_name.lower())
        if a_idx is None:
            continue
        v_col = video_bs[:, v_idx]
        a_col = audio_bs[:, a_idx]

        if clean_name in UPPER_FACE_SET:
            # Upper face stays 100% visual from HMC
            out[:, v_idx] = v_col
        elif clean_name in EMOTION_MOUTH_SET:
            # Preserve real smiles/frowns/cheek puffs even while speaking
            w_aud = (1.0 - emo_keep) * mix * gate
            out[:, v_idx] = (1.0 - w_aud) * v_col + w_aud * a_col
        elif clean_name in SPEECH_LOWER_SET:
            # Adaptive speech-gated lip-sync fusion
            w_aud = mix * gate
            out[:, v_idx] = (1.0 - w_aud) * v_col + w_aud * a_col
        else:
            out[:, v_idx] = v_col

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def fuse_face_hybrid(
    video_face_npz: str | Path,
    audio_source_path: str | Path,
    out_npz: str | Path,
    start_sec: float = 0.0,
    audio_mix: float = 0.75,
    vad_threshold: float = 0.15,
    audio_offset_ms: float = 0.0,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Fuse HMC video `face_frames.npz` with `wav2arkit` audio lip-sync into a standard BlendCap NPZ."""
    z = np.load(str(video_face_npz), allow_pickle=True)
    v_bs = np.asarray(z["face_blendshapes"], dtype=np.float32)
    v_names = [str(n) for n in z["blendshape_names"]]
    fps = float(z["fps"]) if "fps" in z.files else 24.0
    T = len(v_bs)

    a_bs, vad_gate, a_names = run_wav2arkit_audio(
        audio_source_path=audio_source_path,
        start_sec=start_sec,
        num_frames=T,
        target_fps=fps,
        audio_offset_ms=audio_offset_ms,
        vad_threshold=vad_threshold,
        progress_cb=progress_cb,
    )

    # Align audio blendshapes into video_names column order for instant re-blend storage
    aud_map = {n.lower(): idx for idx, n in enumerate(a_names)}
    a_aligned = np.zeros_like(v_bs, dtype=np.float32)
    for v_idx, raw_name in enumerate(v_names):
        a_idx = aud_map.get(raw_name.lstrip("_").lower())
        if a_idx is not None:
            a_aligned[:, v_idx] = a_bs[:, a_idx]

    blended = _blend_arrays_by_region(
        v_bs, v_names, a_bs, a_names, vad_gate, audio_mix=audio_mix
    )

    payload = {k: z[k] for k in z.files}
    payload["face_blendshapes"] = blended
    payload["face_blendshapes_video"] = v_bs
    payload["face_blendshapes_audio"] = a_aligned
    payload["speech_vad_gate"] = vad_gate
    payload["hybrid_audio_mix"] = np.float32(audio_mix)
    payload["hybrid_vad_threshold"] = np.float32(vad_threshold)
    payload["hybrid_audio_offset_ms"] = np.float32(audio_offset_ms)
    payload["face_source_mode"] = np.str_("hmc_hybrid")

    # If video had brief face dropouts during speech, keep audio lip-sync alive!
    if "face_detected" in payload:
        det = np.asarray(payload["face_detected"], dtype=bool)
        speech_active = vad_gate > 0.25
        for ch_idx, raw_name in enumerate(v_names):
            if raw_name.lstrip("_") in SPEECH_LOWER_SET:
                missing_during_speech = (~det) & speech_active
                blended[missing_during_speech, ch_idx] = a_aligned[missing_during_speech, ch_idx]
        payload["face_blendshapes"] = blended
        payload["face_detected"] = det | speech_active

    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz), **payload)
    speech_pct = round(100.0 * float(np.mean(vad_gate > 0.25)), 1) if T else 0.0
    return {
        "frames": T,
        "fps": fps,
        "audio_mix": audio_mix,
        "speech_pct": speech_pct,
        "out_npz": str(out_npz),
    }


def reblend_cached_face_npz(
    face_npz: str | Path,
    audio_mix: float = 0.75,
    vad_threshold: float = 0.15,
    audio_offset_frames: int = 0,
) -> dict[str, Any]:
    """Instant (<0.2s) live re-blend using cached video & audio blendshapes inside `face_frames.npz`."""
    p = Path(face_npz)
    if not p.is_file():
        raise FileNotFoundError(f"Face NPZ not found: {p}")
    with np.load(str(p), allow_pickle=True) as z:
        if "face_blendshapes_video" not in z.files or "face_blendshapes_audio" not in z.files:
            raise ValueError("This face capture does not contain dual Video + Audio hybrid tracks.")
        payload = {k: z[k] for k in z.files}

    v_bs = np.asarray(payload["face_blendshapes_video"], dtype=np.float32)
    a_bs = np.asarray(payload["face_blendshapes_audio"], dtype=np.float32)
    v_names = [str(n) for n in payload["blendshape_names"]]
    vad_gate = np.asarray(payload.get("speech_vad_gate", np.ones(len(v_bs), dtype=np.float32)), dtype=np.float32)

    # Optional integer frame shift of audio track
    shift = int(audio_offset_frames)
    if shift != 0 and len(a_bs) > 1:
        a_shifted = np.zeros_like(a_bs)
        g_shifted = np.zeros_like(vad_gate)
        if shift > 0:
            a_shifted[shift:] = a_bs[:-shift]
            g_shifted[shift:] = vad_gate[:-shift]
        else:
            a_shifted[:shift] = a_bs[-shift:]
            g_shifted[:shift] = vad_gate[-shift:]
        a_bs = a_shifted
        vad_gate = g_shifted

    # Rescale VAD gate sensitivity slightly when threshold changes
    if vad_threshold != float(payload.get("hybrid_vad_threshold", 0.15)):
        gamma = float(np.clip(vad_threshold / 0.15, 0.35, 3.0))
        vad_eff = np.power(np.clip(vad_gate, 0.0, 1.0), gamma)
    else:
        vad_eff = vad_gate

    blended = _blend_arrays_by_region(v_bs, v_names, a_bs, v_names, vad_eff, audio_mix=audio_mix)
    payload["face_blendshapes"] = blended
    payload["hybrid_audio_mix"] = np.float32(audio_mix)
    payload["hybrid_vad_threshold"] = np.float32(vad_threshold)

    np.savez_compressed(str(p), **payload)
    return {
        "ok": True,
        "frames": len(blended),
        "audio_mix": round(audio_mix, 3),
        "speech_pct": round(100.0 * float(np.mean(vad_eff > 0.25)), 1) if len(vad_eff) else 0.0,
    }


def build_audio_only_face_npz(
    audio_source_path: str | Path,
    out_npz: str | Path,
    start_sec: float = 0.0,
    num_frames: int = 0,
    target_fps: float = 24.0,
    audio_offset_ms: float = 0.0,
) -> dict[str, Any]:
    """Generate a valid BlendCap `face_frames.npz` purely from speech audio (wav2arkit ONNX)."""
    if num_frames <= 0:
        aud = read_audio_mono(audio_source_path, target_rate=WAV2ARKIT_SR)
        if aud is None:
            raise ValueError(f"Could not read audio from {audio_source_path}")
        num_frames = max(1, int(round((aud.size / WAV2ARKIT_SR - start_sec) * target_fps)))

    a_bs, vad_gate, names = run_wav2arkit_audio(
        audio_source_path=audio_source_path,
        start_sec=start_sec,
        num_frames=num_frames,
        target_fps=target_fps,
        audio_offset_ms=audio_offset_ms,
    )
    T = len(a_bs)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        face_blendshapes=a_bs.astype(np.float32),
        face_blendshapes_audio=a_bs.astype(np.float32),
        speech_vad_gate=vad_gate.astype(np.float32),
        face_landmarks=np.zeros((T, 478, 3), dtype=np.float32),
        eye_gaze=np.zeros((T, 4), dtype=np.float32),
        face_transform=np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy(),
        blendshape_names=np.array(names),
        face_bbox=np.zeros((T, 4), dtype=np.int32),
        face_detected=np.ones((T,), dtype=bool),
        frame_indices=np.arange(T, dtype=np.int32),
        fps=np.array(float(target_fps)),
        face_source_mode=np.str_("audio_only"),
        blendcap_npz_version=np.array(2),
    )
    return {"frames": T, "fps": target_fps, "out_npz": str(out_npz)}


def import_arkit_csv_to_npz(
    csv_path: str | Path,
    out_npz: str | Path,
    target_fps: float = 0.0,
    num_frames: int = 0,
    start_frame: int = 0,
) -> dict[str, Any]:
    """Import an Apple Live Link Face / Unreal MetaHuman Animator / Audio2Face ARKit 52 CSV into `face_frames.npz`."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"ARKit CSV not found: {p}")

    with open(p, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise ValueError("CSV file is empty.")
        clean_header = [h.strip() for h in header]
        lower_idx = {h.lstrip("_").lower(): i for i, h in enumerate(clean_header)}

        col_map: list[tuple[int, int]] = []
        for out_i, name in enumerate(ARKIT_52_NAMES):
            src_i = lower_idx.get(name.lower())
            if src_i is not None:
                col_map.append((out_i, src_i))
        if len(col_map) < 10:
            raise ValueError(
                f"CSV only matched {len(col_map)} ARKit blendshape columns. "
                "Expected standard ARKit 52 names (e.g. jawOpen, eyeBlinkLeft, mouthSmileLeft)."
            )

        rows: list[np.ndarray] = []
        tc_col = lower_idx.get("timecode")
        tc_frames: list[int] = []
        for r in reader:
            if not r or len(r) < 5:
                continue
            vec = np.zeros(52, dtype=np.float32)
            for out_i, src_i in col_map:
                if src_i < len(r):
                    try:
                        vec[out_i] = float(r[src_i])
                    except ValueError:
                        pass
            rows.append(np.clip(vec, 0.0, 1.0))
            if tc_col is not None and tc_col < len(r):
                parts = r[tc_col].replace(";", ":").split(":")
                if len(parts) >= 4:
                    try:
                        tc_frames.append(int(parts[3].split(".")[0]))
                    except ValueError:
                        pass

    if not rows:
        raise ValueError("CSV contained no animation rows.")

    bs = np.stack(rows, axis=0)
    in_fps = float(target_fps) if target_fps and target_fps > 0 else 60.0
    if not target_fps and tc_frames:
        max_f = max(tc_frames)
        if max_f <= 24:
            in_fps = 24.0
        elif max_f <= 30:
            in_fps = 30.0
        else:
            in_fps = 60.0

    # Slice / align if start_frame or num_frames requested
    if start_frame > 0 and start_frame < len(bs):
        bs = bs[start_frame:]
    if num_frames > 0:
        if len(bs) > num_frames:
            bs = bs[:num_frames]
        elif len(bs) < num_frames:
            pad = np.repeat(bs[-1:], num_frames - len(bs), axis=0)
            bs = np.concatenate([bs, pad], axis=0)

    T = len(bs)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        face_blendshapes=bs.astype(np.float32),
        face_landmarks=np.zeros((T, 478, 3), dtype=np.float32),
        eye_gaze=np.zeros((T, 4), dtype=np.float32),
        face_transform=np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy(),
        blendshape_names=np.array(ARKIT_52_NAMES),
        face_bbox=np.zeros((T, 4), dtype=np.int32),
        face_detected=np.ones((T,), dtype=bool),
        frame_indices=np.arange(T, dtype=np.int32),
        fps=np.array(float(in_fps)),
        face_source_mode=np.str_("arkit_csv"),
        blendcap_npz_version=np.array(2),
    )
    return {
        "frames": T,
        "fps": in_fps,
        "matched_columns": len(col_map),
        "out_npz": str(out_npz),
    }


def align_and_slice_face_npz(
    src_npz: str | Path,
    out_npz: str | Path,
    start_frame: int,
    num_frames: int,
) -> dict[str, Any]:
    """Trim or pad a single `face_frames.npz` to match the shared Multi-Cam take frame window."""
    with np.load(str(src_npz), allow_pickle=True) as z:
        T_src = len(np.asarray(z["face_detected"]))
        out: dict[str, Any] = {}
        s0 = max(0, int(start_frame))
        for k in z.files:
            v = np.asarray(z[k])
            if v.ndim > 0 and len(v) == T_src:
                sliced = v[s0 : s0 + num_frames]
                if len(sliced) < num_frames:
                    pad_n = num_frames - len(sliced)
                    if len(sliced) > 0:
                        tail = np.repeat(sliced[-1:], pad_n, axis=0)
                        if k == "face_detected":
                            tail = np.zeros((pad_n,), dtype=bool)
                        sliced = np.concatenate([sliced, tail], axis=0)
                    else:
                        sliced = np.zeros((num_frames,) + v.shape[1:], dtype=v.dtype)
                out[k] = sliced
            else:
                out[k] = v
    out["frame_indices"] = np.arange(num_frames, dtype=np.int32)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz), **out)
    det_pct = round(100.0 * float(np.mean(out["face_detected"])), 1) if num_frames else 0.0
    return {"frames": num_frames, "detected_pct": det_pct, "out_npz": str(out_npz)}
