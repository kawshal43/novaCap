# Nova Cap

**External Multi-Camera GPU Performance Capture Studio (1–6 Body Cameras + Android HMC Hybrid Face) & Live Blender 5.2 Bridge** — built on top of the open-source BlendCap pipeline (`GPL-3.0-or-later`).

Runs fully offline on your local GPU: video in, clean BVH animation + ARKit 52 facial blendshapes + calibrated multi-camera rig straight into Blender.

---

## Features

- **Zero-VRAM External Studio UI** (`Launch_Nova_Cap.bat`): Desktop web studio (`http://127.0.0.1:8765`) with split 2D Video / Live Sync Grid / Interactive **WebGL2 3D Character Stage** (live rigged & textured Nova Cap preview character with `Character` / `X-Ray` / `Bones` view modes, 30-finger + jaw/eye animation, and `Face` close-up camera), live MHR-70 2D HUD, ARKit 52 face meters, Pro Trim Timeline with YOLO detection heatmap, and one-click Cleanup Presets.
- **1–6 Synchronized Body Cameras (`A–F`)**: Single-camera or multi-camera capture with anisotropic 3D fusion, per-camera safety toggles, saved Studio Rig Presets, smart per-camera GPU cache reuse, and automatic PyAV **`h264_nvenc` VFR → CFR conforming** for variable-frame-rate phone footage.
- **RTX GPU Acceleration Engine**: CUDA-Graphed DINOv3 backbone + extended `MHRHead` CUDA Graphs, TF32 Tensor Cores, multi-frame GPU batching (with automatic VRAM OOM fallback), async video prefetch, **Single-Load Multi-Cam Worker** (loads weights once for Cams `A–F`), CUDA `wav2arkit` lip-sync, and selectable **Speed Presets** (`Quality 512px` lossless default · `Fast 384px` · `Turbo 320px`).
- **User-Selectable Face Capture Pipeline**:
  - **Hybrid HMC + Audio (`wav2arkit`)**: Dedicated Android Head-Mounted Camera (MediaPipe upper/full face) fused with speech-gated `wav2arkit` ONNX lip-sync (`< 0.2s` instant live re-blend without re-running video inference).
  - **Dedicated HMC Video**, **Default Body Cams**, **Specific Body Cam (`A–F`)**, **Audio-Only Lip-Sync**, **External ARKit 52 CSV Import** (Live Link Face / MetaHuman Animator), or **Off**.
- **Indoor Audio Auto-Sync**: Echo-resilient PyAV 3-band onset cross-correlation aligning Body Cams `B–F`, HMC Face Cam, and external lav/boom `.wav` tracks against Cam A.
- **Multi-Person & Full Finger Tracking**: Track multiple performers across cameras, with full finger pose capture and dedicated hand-rebuild controls.
- **Built-in Smart Auto-Rigger + Hair Physics (`v3.3.0`)**: Auto-Rig Pro–style 3D viewport cursor marker placement (body, face, 30 fingers, and custom click-to-draw hair chains) that generates Nova Cap's exact native BVH bone hierarchy (`97+` bones including gaze look-at eyes, jaw, upper/lower teeth, 3-bone tongue, facial expression bones, and dynamic `Hair_*` bone chains). Supports **both Combined (1-mesh) and Separate (2-mesh) Eyes & Teeth**, multi-mesh & Blender `CURVES` hair with **100% scalp-locked hairline skinning** and women's hairstyle presets (*Ponytail*, *Twin Tails*, *Long Flowing*, *Bangs + Back*), geodesic closed-mouth lip separation, a **built-in Spring-Verlet + Cloth-Proxy Hair Physics keyframe baker** (with automatic head/neck/chest/shoulder collision), and a bundled 1:1 native retarget preset (`Nova Cap → Nova Cap Auto-Rig`).
- **Built-in Post-Processing & Rig Retargeting**: Foot grounding/locking, depth-noise filtering, smoothing, tracking-failure repair, and FK/IK retargeting onto native Nova Cap Auto-Rigs, Rigify, Auto-Rig Pro, CloudRig, Mixamo, or custom rigs.
- **Overnight Film Batch Queue**: Unattended sequential multi-take processing with Windows idle-sleep prevention.
- **Blender 4.2+ / 5.2 Add-ons (`novacap.zip` & `novacap_bridge.zip`)**: Both extensions appear under the **`Nova Cap`** sidebar tab in Blender — Smart Auto-Rigger, one-click localhost push of BVH armature, auto-retarget wiring, **All Studio Cameras (`A–F`)** collection, 2D overlay plane, and Blender 5.2 slotted-action ARKit 52 shape keys.

---

## How It Works

```mermaid
flowchart LR
    BC["Body Cams A–F"] --> SYNC["PyAV CFR Conform &<br/>Audio Auto-Sync"]
    SYNC --> DET["YOLO11 Detection"] --> MHR["SAM 3D Body<br/>(DINOv3 + MoGe)"]
    MHR --> MERGE["Anisotropic 3D Fusion<br/>& Post-Processing"]
    FC["HMC Video / Body Cam /<br/>Audio / ARKit CSV"] --> FACE["MediaPipe + wav2arkit<br/>Hybrid Face Fusion"]
    MERGE --> OUT["BVH + ARKit 52 +<br/>Multi-Cam Rig"]
    FACE --> OUT
    OUT --> BL["Blender 5.2 Bridge<br/>& FK/IK Retargeting"]
```

### Source Layout

| Path | Role |
|---|---|
| `studio/` | Nova Cap Studio server, PyAV audio sync & CFR conformer, hybrid face fusion, take manager, batch runner, and web UI (`studio/web/`) |
| `save_mhr_data.py`, `save_face_data.py` | GPU body/hand (SAM 3D Body + YOLO11) and facial (MediaPipe) inference workers |
| `npz_to_bvh.py`, `pipeline/` | Multi-camera 3D fusion (`A–F`), multi-person tracking, foot locking, hand rebuild, smoothing, and BVH export |
| `blendcap/`, `novacap.zip` | **Nova Cap** Blender add-on (Smart Auto-Rigger in `blendcap/autorig/`, 1:1 retargeting engine, BVH tools, and `Nova Cap` sidebar tab) |
| `bridge/`, `novacap_bridge.zip` | **Nova Cap Bridge** Blender extension (live localhost studio sync into Blender) |

---

## Quick Start

1. **Launch Nova Cap Studio** (Windows):
   - Double-click `Launch_Nova_Cap.bat` (or `Launch_Nova_Cap_Console.bat` for live terminal logs).
   - Opens the studio UI in your browser at `http://127.0.0.1:8765`.
2. **Install the Blender Add-ons** (Blender 4.2+ / 5.2):
   - Install **`novacap.zip`** (main Nova Cap retargeting & mocap add-on) and **`novacap_bridge.zip`** (live studio bridge) via `Edit → Preferences → Get Extensions → Install from Disk`, or via CLI:
     ```powershell
     blender --command extension install-file -r user_default -e novacap.zip
     blender --command extension install-file -r user_default -e novacap_bridge.zip
     ```
   - Both appear under the **`Nova Cap`** tab in Blender's 3D Viewport sidebar (`N`).
3. **Capture a Take**:
   - Create a take, load 1–6 body camera videos (`A–F`), optionally conform mixed-FPS footage and run **Auto-Sync Audio**, choose your preferred **Face Source**, and click **Run Capture**.

---

## Requirements

| Component | Requirement |
|---|---|
| **OS** | Windows 10/11 (primary studio target) · Linux (core pipeline & Blender add-on) |
| **Blender** | 4.2 or newer (Bridge v1.2 validated on Blender 5.2 LTS) |
| **GPU** | NVIDIA RTX 20 / GTX 16 series or newer, 6–8 GB+ VRAM recommended (CPU fallback supported) |
| **Local Models** | Model weights are kept outside Git in `checkpoints/` (SAM 3D Body + DINOv3, YOLO11, MediaPipe Face Landmarker, and `myned-ai/wav2arkit_cpu` ONNX) |

See [`requirements.txt`](requirements.txt) for Python package dependencies and [`docs/README.md`](docs/README.md) for detailed pipeline reference documentation.

---

## Licensing

Nova Cap is licensed under **GPL-3.0-or-later**, derived from BlendCap (© 2026 Arcomade). See [`LICENSE`](LICENSE) and [`NOTICE.txt`](NOTICE.txt).

Third-party components retain their original licenses (see [`licenses/`](licenses/)):

| Component | Role | License |
|---|---|---|
| Meta SAM 3D Body | Body + hand model | Meta SAM License |
| Meta DINOv3 | Vision backbone | Meta DINOv3 License |
| Ultralytics YOLO11 | Person detection | AGPL-3.0 |
| Fast-SAM-3D-Body | Accelerated inference | MIT |
| MoGe (Microsoft) | Camera field-of-view | MIT / Apache-2.0 |
| MediaPipe (Google) | Facial landmarks | Apache-2.0 |
| `wav2arkit_cpu` (myned-ai) | Audio-to-ARKit 52 lip-sync ONNX | Apache-2.0 |
| ICT-FaceKit (USC ICT) | Face expression basis | MIT |
| PyAV / FFmpeg | Audio extraction, sync & CFR video conforming | BSD / LGPL |
| Three.js (`r170`) | Offline WebGL2 3D character & skeleton preview stage | MIT |
| PyTorch / ONNX Runtime | Inference runtimes | BSD-3-Clause / MIT |
