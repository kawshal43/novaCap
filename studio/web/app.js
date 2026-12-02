/**
 * Nova Cap v3.0 Frontend — Rokoko-style Multi-Cam & Android HMC Studio Controller
 * Synchronizes 2D Video / Multi-Cam Sync Grid, Live 2D MHR-70 HUD, Interactive 3D Stage,
 * Pro Trim Timeline, 2-6 Camera Deck, Hybrid wav2arkit Face, Overnight Batch Queue, and Blender Bridge.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const CAM_LETTERS = "ABCDEF";

  const state = {
    take: null,
    takes: [],
    layout: "split",       // split | video | 3d
    videoTrack: "source",  // source | sync | preview | overlay
    show2dHud: true,

    // Draft Multi-Cam & Face editor state (mirrors active take or new draft)
    draftCameras: [],
    draftFace: {
      mode: "off",
      body_cam_id: "A",
      video_path: "",
      sync_offset: 0,
      sync_confidence: "",
      sync_why: "",
      audio_source: "auto",
      external_audio_path: "",
      arkit_csv_path: "",
      audio_mix: 0.75,
      vad_threshold: 0.15,
      audio_offset_ms: 0,
    },
    rigPresets: [],
    wav2arkitOk: false,
    queueSnap: { running: false, total: 0, done: 0, failed: 0, est_remaining_min: 0, items: [] },

    // Playback
    curFrame: 0,
    totalFrames: 0,
    fps: 24,
    playing: false,
    speed: 1.0,
    trimIn: 0,
    trimOut: 0,
    rafId: null,
    lastTickMs: 0,
    frameAcc: 0,

    // Frame fetch lock
    imgInFlight: false,
    imgPendingFrame: null,
    lastFrameImg: null,
    lastFrameW: 0,
    lastFrameH: 0,

    // Skeleton + heatmap + ARKit face HUD + 16-track ADMM contacts + Phase 4 Actor Tracker
    skel3d: null,
    kp2d: null,
    heatmap: [],
    faceHud: null,
    showFaceHud: true,
    contactsData: null,
    pickTargetMode: false,
    targetClicks: [],
    trackPreview: null,
    trackingData: null,
    videoRect: null,

    // Job + Bridge + Phase 2 Live 60fps Stream
    running: false,
    bridgeConnected: false,
    bridgePort: 19876,
    liveStreaming: false,
    liveFrameInFlight: false,
    livePendingFrame: null,
    logs: [],
  };

  const stage3d = new RokokoStage3D($("stage3dCanvas"));
  const videoCanvas = $("videoCanvas");
  const vctx = videoCanvas.getContext("2d");
  const tlCanvas = $("timelineCanvas");
  const tlCtx = tlCanvas.getContext("2d");

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------
  function toast(msg, kind = "") {
    const host = $("toastHost");
    const el = document.createElement("div");
    el.className = "toast" + (kind ? ` ${kind}` : "");
    el.textContent = msg;
    host.appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  async function api(method, url, body = null) {
    const opts = { method, headers: { Accept: "application/json" } };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function basename(p) {
    return (p || "").split(/[\\/]/).pop() || "";
  }

  function fmtTime(frame, fps) {
    const sec = fps > 0 ? frame / fps : 0;
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
  }

  function fmtEta(sec) {
    if (sec === undefined || sec === null || sec < 0) return "";
    const s = Math.round(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `ETA ${m}:${String(r).padStart(2, "0")}`;
  }

  function appendLog(line) {
    if (!line) return;
    state.logs.push(line);
    if (state.logs.length > 500) state.logs.splice(0, 100);
    const box = $("consoleBox");
    box.textContent = state.logs.join("\n");
    box.scrollTop = box.scrollHeight;
  }

  const FACE_MODE_LABELS = {
    off: "Off (Body Only)",
    body_cams: "Default Body Cam(s)",
    body_cam_pick: "Picked Body Cam",
    hmc_video: "HMC Face Video",
    hmc_hybrid: "HMC + Audio Lip-Sync",
    audio_only: "Audio-Only Lip-Sync",
    arkit_csv: "External ARKit CSV",
  };

  // ---------------------------------------------------------------------------
  // Navigation Rail & Viewport Modes
  // ---------------------------------------------------------------------------
  const PANEL_TITLES = {
    cameras: ["Multi-Cam & HMC Face", "1–6 Body Cameras (A–F) · Audio Sync · Flexible Face Routing"],
    capture: ["Analyze & GPU Capture", "SAM 3D Body · YOLO11 · MoGe-2 · MediaPipe · wav2arkit"],
    post: ["BVH Post-Processing", "Foot Locking · Grounding · Smoothing · Multi-Cam Hand Solver"],
    queue: ["Overnight Batch Queue", "Unattended Multi-Take Studio Rendering (Sleep Prevented)"],
    bridge: ["Nova Cap Bridge (Blender 5.2)", "Live Localhost Push · Armature · All Studio Cams · ARKit 52"],
    takes: ["Takes Library", "Saved Studio Captures & Imported Caches"],
    models: ["AI Model Manager", "FlowHMR · VGGT-Ω OPT · RIFE 4.9 · GeoCalib · Zero-Copy SAM Sharing"],
    console: ["Pipeline Console", "Real-Time Subprocess Output & Diagnostics"],
  };

  function switchPanel(name) {
    document.querySelectorAll(".rail-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.panel === name);
    });
    document.querySelectorAll(".panel-view").forEach((v) => {
      v.classList.toggle("active", v.id === `panel-${name}`);
    });
    const meta = PANEL_TITLES[name] || ["Inspector", ""];
    $("inspectorTitle").textContent = meta[0];
    $("inspectorSub").textContent = meta[1];
    if (name === "takes") loadTakesList();
    if (name === "bridge") pollBridge();
    if (name === "queue") refreshQueue();
    if (name === "cameras") renderCameraDeck();
    if (name === "models") loadModelsInventory();
  }

  document.querySelectorAll(".rail-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchPanel(btn.dataset.panel));
  });
  $("bridgePill").addEventListener("click", () => switchPanel("bridge"));

  function setLayout(layout) {
    state.layout = layout;
    const vp = $("viewports");
    vp.classList.remove("layout-video", "layout-3d");
    if (layout === "video") vp.classList.add("layout-video");
    if (layout === "3d") vp.classList.add("layout-3d");
    document.querySelectorAll("#layoutSwitch .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.layout === layout);
    });
    requestAnimationFrame(() => {
      stage3d.render();
      renderVideoCanvas();
      drawTimeline();
    });
  }

  document.querySelectorAll("#layoutSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setLayout(btn.dataset.layout));
  });

  function setVideoTrack(track) {
    state.videoTrack = track;
    document.querySelectorAll("#videoTrackSwitch .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.track === track);
    });
    const labels = {
      source: "2D SOURCE",
      sync: "MULTI-CAM SYNC GRID",
      preview: "ANALYZE PREVIEW",
      overlay: "MOCAP OVERLAY",
    };
    $("videoHudMode").textContent = labels[track] || "2D VIDEO";
    requestVideoFrame(state.curFrame, true);
  }

  document.querySelectorAll("#videoTrackSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!btn.disabled) setVideoTrack(btn.dataset.track);
    });
  });

  $("btnToggle2dHud").addEventListener("click", () => {
    state.show2dHud = !state.show2dHud;
    $("btnToggle2dHud").classList.toggle("active", state.show2dHud);
    renderVideoCanvas();
  });

  // 3D Camera Presets, Display Mode & Toggles
  document.querySelectorAll("#camPresetSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#camPresetSwitch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      stage3d.setPreset(btn.dataset.cam);
    });
  });
  document.querySelectorAll("#stageModeSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#stageModeSwitch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      stage3d.setDisplayMode(btn.dataset.mode);
    });
  });
  $("btn3dFollow").addEventListener("click", () => {
    stage3d.followRoot = !stage3d.followRoot;
    $("btn3dFollow").classList.toggle("active", stage3d.followRoot);
    stage3d.render();
  });
  $("btn3dHands").addEventListener("click", () => {
    stage3d.showHands = !stage3d.showHands;
    $("btn3dHands").classList.toggle("active", stage3d.showHands);
    stage3d.render();
  });
  $("btn3dShadow").addEventListener("click", () => {
    stage3d.showShadow = !stage3d.showShadow;
    $("btn3dShadow").classList.toggle("active", stage3d.showShadow);
    stage3d.render();
  });

  // ---------------------------------------------------------------------------
  // Video Frame & Live Sync Grid Canvas
  // ---------------------------------------------------------------------------
  function getActiveFrameUrl(globalFrame) {
    const t = state.take;
    if (!t) return "";
    const start = t.start_frame || 0;
    if (state.videoTrack === "sync") {
      return `/api/takes/${encodeURIComponent(t.clip_name)}/sync-grid?frame=${Math.max(0, globalFrame)}&max_w=1280&t=${Date.now()}`;
    }
    if (state.videoTrack === "overlay" && t.has_overlay) {
      return `/api/frame?path=${encodeURIComponent(t.overlay_mp4)}&frame=${Math.max(0, globalFrame - start)}&max_w=1280&t=${Date.now()}`;
    }
    if (state.videoTrack === "preview" && t.has_preview) {
      return `/api/frame?path=${encodeURIComponent(t.preview_mp4)}&frame=${Math.max(0, globalFrame - start)}&max_w=1280&t=${Date.now()}`;
    }
    if (!t.video_path) return "";
    return `/api/frame?path=${encodeURIComponent(t.video_path)}&frame=${Math.max(0, globalFrame)}&max_w=1280&t=${Date.now()}`;
  }

  function requestVideoFrame(frameIdx, force = false) {
    const url = getActiveFrameUrl(frameIdx);
    if (!url) {
      renderVideoCanvas();
      return;
    }
    if (state.imgInFlight && !force) {
      state.imgPendingFrame = frameIdx;
      return;
    }
    state.imgInFlight = true;
    const img = new Image();
    img.onload = () => {
      state.lastFrameImg = img;
      state.lastFrameW = img.naturalWidth;
      state.lastFrameH = img.naturalHeight;
      state.imgInFlight = false;
      renderVideoCanvas();
      if (state.imgPendingFrame !== null) {
        const next = state.imgPendingFrame;
        state.imgPendingFrame = null;
        requestVideoFrame(next);
      }
    };
    img.onerror = () => {
      state.imgInFlight = false;
      if (state.imgPendingFrame !== null) {
        const next = state.imgPendingFrame;
        state.imgPendingFrame = null;
        requestVideoFrame(next);
      }
    };
    img.src = url;
  }

  function renderVideoCanvas() {
    const rect = videoCanvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (videoCanvas.width !== Math.floor(w * dpr) || videoCanvas.height !== Math.floor(h * dpr)) {
      videoCanvas.width = Math.floor(w * dpr);
      videoCanvas.height = Math.floor(h * dpr);
    }

    vctx.save();
    vctx.scale(dpr, dpr);
    vctx.fillStyle = "#07090e";
    vctx.fillRect(0, 0, w, h);

    if (state.lastFrameImg && state.lastFrameW > 0) {
      const scale = Math.min(w / state.lastFrameW, h / state.lastFrameH);
      const dw = state.lastFrameW * scale;
      const dh = state.lastFrameH * scale;
      const dx = (w - dw) * 0.5;
      const dy = (h - dh) * 0.5;
      state.videoRect = { dx, dy, dw, dh };
      vctx.drawImage(state.lastFrameImg, dx, dy, dw, dh);

      if (state.show2dHud && state.videoTrack === "source" && state.kp2d && state.take) {
        const start = state.take.start_frame || 0;
        const rel = state.curFrame - start;
        if (rel >= 0 && rel < state.kp2d.points.length) {
          const pts = state.kp2d.points[rel];
          const srcW = state.take.video_width || state.lastFrameW;
          const srcH = state.take.video_height || state.lastFrameH;
          const sx = dw / srcW;
          const sy = dh / srcH;

          const colMap = { L: "#38bdf8", R: "#a855f7", C: "#e2e8f0", LH: "#2dd4bf", RH: "#c084fc" };
          vctx.lineCap = "round";
          for (const [a, b, grp] of state.kp2d.edges) {
            const pa = pts[a];
            const pb = pts[b];
            if (!pa || !pb) continue;
            if ((pa[0] === 0 && pa[1] === 0) || (pb[0] === 0 && pb[1] === 0)) continue;
            vctx.strokeStyle = colMap[grp] || "#e2e8f0";
            vctx.lineWidth = (grp === "LH" || grp === "RH") ? 1.6 : 2.8;
            vctx.beginPath();
            vctx.moveTo(dx + pa[0] * sx, dy + pa[1] * sy);
            vctx.lineTo(dx + pb[0] * sx, dy + pb[1] * sy);
            vctx.stroke();
          }
          for (let i = 0; i < pts.length; i++) {
            const pt = pts[i];
            if (!pt || (pt[0] === 0 && pt[1] === 0)) continue;
            const r = i >= 21 && i <= 61 ? 1.8 : 3.2;
            vctx.fillStyle = "#ffffff";
            vctx.beginPath();
            vctx.arc(dx + pt[0] * sx, dy + pt[1] * sy, r, 0, Math.PI * 2);
            vctx.fill();
          }
        }
      }

      // Phase 4: Draw SAM 3.1 / Click-to-Track Locked Actor Box & Click Pins
      if (state.videoTrack === "source" && state.take) {
        const srcW = state.take.video_width || state.lastFrameW;
        const srcH = state.take.video_height || state.lastFrameH;
        const sx = dw / Math.max(1, srcW);
        const sy = dh / Math.max(1, srcH);

        // Draw instant click preview candidate boxes + selected box on matching frame
        if (state.trackPreview && state.trackPreview.frame === state.curFrame) {
          const allB = state.trackPreview.all_boxes || [];
          const selI = state.trackPreview.selected_index;
          allB.forEach((b, i) => {
            const isSel = i === selI;
            vctx.save();
            vctx.strokeStyle = isSel ? "#10b981" : "rgba(148,163,184,0.6)";
            vctx.lineWidth = isSel ? 3 : 1.5;
            if (!isSel) vctx.setLineDash([5, 4]);
            vctx.strokeRect(dx + b[0] * sx, dy + b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
            if (isSel) {
              vctx.fillStyle = "rgba(16,185,129,0.88)";
              vctx.fillRect(dx + b[0] * sx, Math.max(dy, dy + b[1] * sy - 18), 108, 17);
              vctx.fillStyle = "#04120c";
              vctx.font = "bold 10px Inter, sans-serif";
              vctx.fillText("TARGET PREVIEW", dx + b[0] * sx + 6, Math.max(dy + 12, dy + b[1] * sy - 6));
            }
            vctx.restore();
          });
        } else if (state.trackingData && state.trackingData.available && state.trackingData.boxes) {
          const tStart = state.trackingData.start_frame || 0;
          const relF = state.curFrame - tStart;
          if (relF >= 0 && relF < state.trackingData.boxes.length && state.trackingData.valid[relF]) {
            const b = state.trackingData.boxes[relF];
            vctx.save();
            vctx.strokeStyle = "#10b981";
            vctx.lineWidth = 2.6;
            vctx.strokeRect(dx + b[0] * sx, dy + b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
            vctx.fillStyle = "rgba(16,185,129,0.9)";
            vctx.fillRect(dx + b[0] * sx, Math.max(dy, dy + b[1] * sy - 18), 96, 17);
            vctx.fillStyle = "#04120c";
            vctx.font = "bold 10px Inter, sans-serif";
            vctx.fillText("LOCKED ACTOR", dx + b[0] * sx + 6, Math.max(dy + 12, dy + b[1] * sy - 6));
            vctx.restore();
          }
        }

        // Draw user click pins on current frame
        for (const c of (state.targetClicks || [])) {
          if (c.frame !== state.curFrame) continue;
          const px = dx + c.x * dw;
          const py = dy + c.y * dh;
          vctx.save();
          vctx.fillStyle = c.label >= 0 ? "#10b981" : "#f43f5e";
          vctx.strokeStyle = "#ffffff";
          vctx.lineWidth = 2;
          vctx.beginPath();
          vctx.arc(px, py, 6, 0, Math.PI * 2);
          vctx.fill();
          vctx.stroke();
          vctx.restore();
        }
      }
    }
    vctx.restore();
  }

  async function handleTargetCanvasPick(ev, label) {
    if (!state.take || !state.videoRect) return;
    const rect = videoCanvas.getBoundingClientRect();
    const cx = ev.clientX - rect.left;
    const cy = ev.clientY - rect.top;
    const { dx, dy, dw, dh } = state.videoRect;
    if (cx < dx || cx > dx + dw || cy < dy || cy > dy + dh) return;
    const nx = Math.max(0, Math.min(1, (cx - dx) / Math.max(1, dw)));
    const ny = Math.max(0, Math.min(1, (cy - dy) / Math.max(1, dh)));
    state.targetClicks.push({ frame: state.curFrame, x: Number(nx.toFixed(4)), y: Number(ny.toFixed(4)), label });
    renderVideoCanvas();
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/track-preview`, {
        frame: state.curFrame,
        clicks: state.targetClicks.filter((c) => c.frame === state.curFrame),
        text_prompt: ($("inTrackerPrompt") && $("inTrackerPrompt").value.trim()) || "person",
      });
      state.trackPreview = res;
      if ($("selTrackerEngine") && $("selTrackerEngine").value === "yolo_auto") {
        $("selTrackerEngine").value = "click_reid";
      }
      if ($("trackerStatusStrip")) {
        $("trackerStatusStrip").className = "info-strip ok";
        $("trackerStatusStrip").textContent = res.selected_box
          ? `Target actor previewed (${res.all_boxes.length} detected on F ${state.curFrame}). Click 🔒 Track Clip to lock all frames!`
          : `No person detected at click point on F ${state.curFrame}.`;
      }
      renderVideoCanvas();
    } catch (err) {
      toast(err.message, "err");
    }
  }

  videoCanvas.addEventListener("click", (ev) => {
    if (!state.take) return;
    if (state.pickTargetMode) {
      stopPlay();
      handleTargetCanvasPick(ev, 1);
      return;
    }
    togglePlay();
  });

  videoCanvas.addEventListener("contextmenu", (ev) => {
    if (state.pickTargetMode && state.take) {
      ev.preventDefault();
      stopPlay();
      handleTargetCanvasPick(ev, -1);
    }
  });

  // ---------------------------------------------------------------------------
  // Pro Interactive Timeline Canvas
  // ---------------------------------------------------------------------------
  let tlDrag = null;

  function frameToX(f, w) {
    const pad = 12;
    const maxF = Math.max(1, state.totalFrames - 1);
    return pad + (Math.max(0, Math.min(f, maxF)) / maxF) * (w - pad * 2);
  }

  function xToFrame(x, w) {
    const pad = 12;
    const maxF = Math.max(1, state.totalFrames - 1);
    const ratio = Math.max(0, Math.min(1, (x - pad) / Math.max(1, w - pad * 2)));
    return Math.round(ratio * maxF);
  }

  function drawTimeline() {
    const rect = tlCanvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(40, Math.floor(rect.width));
    const h = Math.max(30, Math.floor(rect.height));
    if (tlCanvas.width !== Math.floor(w * dpr) || tlCanvas.height !== Math.floor(h * dpr)) {
      tlCanvas.width = Math.floor(w * dpr);
      tlCanvas.height = Math.floor(h * dpr);
    }

    tlCtx.save();
    tlCtx.scale(dpr, dpr);
    tlCtx.fillStyle = "#0d111a";
    tlCtx.fillRect(0, 0, w, h);

    if (state.totalFrames <= 0) {
      tlCtx.fillStyle = "#4b5568";
      tlCtx.font = "11px Segoe UI";
      tlCtx.textAlign = "center";
      tlCtx.fillText("Timeline ready — open a Single or Multi-Cam take to scrub, sync & trim", w * 0.5, h * 0.56);
      tlCtx.restore();
      return;
    }

    const pad = 12;
    const usableW = w - pad * 2;
    const maxF = Math.max(1, state.totalFrames - 1);

    const stepCandidates = [1, 5, 10, 15, 30, 60, 120, 300, 600];
    const desiredTicks = Math.max(4, Math.floor(usableW / 70));
    const tickStep = stepCandidates.find((s) => maxF / s <= desiredTicks) || 600;
    tlCtx.font = "10px Consolas, monospace";
    tlCtx.textAlign = "left";
    for (let f = 0; f <= maxF; f += tickStep) {
      const x = frameToX(f, w);
      tlCtx.strokeStyle = "rgba(255,255,255,0.09)";
      tlCtx.beginPath();
      tlCtx.moveTo(x, 0);
      tlCtx.lineTo(x, h);
      tlCtx.stroke();
      tlCtx.fillStyle = "#64748b";
      tlCtx.fillText(String(f), x + 3, 12);
    }

    const hmY = 18;
    const hmH = 8;
    tlCtx.fillStyle = "rgba(255,255,255,0.04)";
    tlCtx.fillRect(pad, hmY, usableW, hmH);
    if (state.heatmap && state.heatmap.length > 0) {
      const startOff = state.take ? (state.take.start_frame || 0) : 0;
      for (let i = 0; i < state.heatmap.length; i++) {
        const v = state.heatmap[i];
        if (v < 0) continue;
        const x1 = frameToX(startOff + i, w);
        const x2 = Math.max(x1 + 1.5, frameToX(startOff + i + 1, w));
        tlCtx.fillStyle = v === 1 ? "rgba(16, 185, 129, 0.85)" : "rgba(244, 63, 94, 0.85)";
        tlCtx.fillRect(x1, hmY, x2 - x1, hmH);
      }
    }

    const xIn = frameToX(state.trimIn, w);
    const xOut = frameToX(state.trimOut, w);
    const barY = 30;
    const barH = h - 38;
    tlCtx.fillStyle = "rgba(56, 189, 248, 0.16)";
    tlCtx.fillRect(xIn, barY, Math.max(2, xOut - xIn), barH);
    tlCtx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    tlCtx.lineWidth = 1.2;
    tlCtx.strokeRect(xIn, barY, Math.max(2, xOut - xIn), barH);

    // Draw ADMM Contact Tracks (L Foot, R Foot, L/R Palm, Airborne Jumps)
    if (state.contactsData && state.contactsData.tracks) {
      const startOff = state.take ? (state.take.start_frame || 0) : 0;
      const trackDefs = [
        ["left_foot",  "rgba(16, 185, 129, 0.82)", 0],
        ["right_foot", "rgba(245, 158, 11, 0.82)", 1],
        ["left_palm",  "rgba(56, 189, 248, 0.82)", 2],
        ["right_palm", "rgba(167, 139, 250, 0.82)", 2],
      ];
      const laneH = Math.max(3, Math.floor((barH - 6) / 3));
      for (const [tKey, color, lane] of trackDefs) {
        const ivs = state.contactsData.tracks[tKey] || [];
        if (!ivs.length) continue;
        tlCtx.fillStyle = color;
        const ly = barY + 3 + lane * laneH;
        for (const iv of ivs) {
          const sx = frameToX(startOff + iv[0], w);
          const ex = Math.max(sx + 2, frameToX(startOff + iv[1], w));
          tlCtx.fillRect(sx, ly, ex - sx, Math.max(2, laneH - 1));
        }
      }
      const airIvs = state.contactsData.airborne || [];
      if (airIvs.length) {
        tlCtx.fillStyle = "rgba(232, 121, 249, 0.45)";
        for (const iv of airIvs) {
          const sx = frameToX(startOff + iv[0], w);
          const ex = Math.max(sx + 2, frameToX(startOff + iv[1], w));
          tlCtx.fillRect(sx, barY + 1, ex - sx, 3);
        }
      }
    }

    tlCtx.fillStyle = "#38bdf8";
    tlCtx.fillRect(xIn - 3, barY, 6, barH);
    tlCtx.fillRect(xOut - 3, barY, 6, barH);

    const px = frameToX(state.curFrame, w);
    tlCtx.strokeStyle = "#ffffff";
    tlCtx.lineWidth = 2;
    tlCtx.beginPath();
    tlCtx.moveTo(px, 0);
    tlCtx.lineTo(px, h);
    tlCtx.stroke();

    tlCtx.fillStyle = "#ffffff";
    tlCtx.beginPath();
    tlCtx.moveTo(px - 6, 0);
    tlCtx.lineTo(px + 6, 0);
    tlCtx.lineTo(px, 8);
    tlCtx.closePath();
    tlCtx.fill();

    tlCtx.restore();
  }

  tlCanvas.addEventListener("mousedown", (e) => {
    if (state.totalFrames <= 0) return;
    stopPlay();
    const rect = tlCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const xIn = frameToX(state.trimIn, rect.width);
    const xOut = frameToX(state.trimOut, rect.width);
    if (Math.abs(x - xIn) < 9) tlDrag = "in";
    else if (Math.abs(x - xOut) < 9) tlDrag = "out";
    else {
      tlDrag = "playhead";
      seekFrame(xToFrame(x, rect.width));
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (!tlDrag || state.totalFrames <= 0) return;
    const rect = tlCanvas.getBoundingClientRect();
    const f = xToFrame(e.clientX - rect.left, rect.width);
    if (tlDrag === "playhead") seekFrame(f);
    else if (tlDrag === "in") {
      state.trimIn = Math.min(f, state.trimOut);
      updateTrimUI(); drawTimeline();
    } else if (tlDrag === "out") {
      state.trimOut = Math.max(f, state.trimIn);
      updateTrimUI(); drawTimeline();
    }
  });

  window.addEventListener("mouseup", () => {
    if (tlDrag === "in" || tlDrag === "out") persistTrim();
    tlDrag = null;
  });

  // ---------------------------------------------------------------------------
  // Playback Engine
  // ---------------------------------------------------------------------------
  function seekFrame(f) {
    if (state.totalFrames <= 0) return;
    state.curFrame = Math.max(0, Math.min(Math.round(f), state.totalFrames - 1));
    const start = state.take ? (state.take.start_frame || 0) : 0;
    stage3d.setFrame(state.curFrame, start);
    renderFaceHud();
    requestVideoFrame(state.curFrame);
    updateTimecode();
    drawTimeline();
    pushLiveStreamFrame(Math.max(0, state.curFrame - start));
  }

  function updateTimecode() {
    const tc = fmtTime(state.curFrame, state.fps);
    const maxIdx = Math.max(0, state.totalFrames - 1);
    $("timecodeDisplay").innerHTML = `${tc} <span>· F ${state.curFrame} / ${maxIdx} · ${state.fps.toFixed(1)} fps</span>`;
  }

  function togglePlay() {
    if (state.totalFrames <= 0) return;
    if (state.playing) stopPlay();
    else startPlay();
  }

  function startPlay() {
    if (state.playing || state.totalFrames <= 0) return;
    state.playing = true;
    state.lastTickMs = performance.now();
    state.frameAcc = 0;
    $("btnPlay").textContent = "⏸ Pause";
    const stepLoop = (now) => {
      if (!state.playing) return;
      const dt = Math.min(0.1, (now - state.lastTickMs) / 1000);
      state.lastTickMs = now;
      state.frameAcc += dt * state.fps * state.speed;
      if (state.frameAcc >= 1) {
        const adv = Math.floor(state.frameAcc);
        state.frameAcc -= adv;
        let next = state.curFrame + adv;
        if (next > state.trimOut) next = state.trimIn;
        seekFrame(next);
      }
      state.rafId = requestAnimationFrame(stepLoop);
    };
    state.rafId = requestAnimationFrame(stepLoop);
  }

  function stopPlay() {
    state.playing = false;
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    $("btnPlay").textContent = "▶ Play";
  }

  $("btnPlay").addEventListener("click", togglePlay);
  $("btnFirst").addEventListener("click", () => { stopPlay(); seekFrame(state.trimIn); });
  $("btnLast").addEventListener("click", () => { stopPlay(); seekFrame(state.trimOut); });
  $("btnBack1").addEventListener("click", () => { stopPlay(); seekFrame(state.curFrame - 1); });
  $("btnFwd1").addEventListener("click", () => { stopPlay(); seekFrame(state.curFrame + 1); });
  $("btnBack10").addEventListener("click", () => { stopPlay(); seekFrame(state.curFrame - 10); });
  $("btnFwd10").addEventListener("click", () => { stopPlay(); seekFrame(state.curFrame + 10); });

  document.querySelectorAll("#speedSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speed = parseFloat(btn.dataset.speed) || 1;
      document.querySelectorAll("#speedSwitch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  function getTrimPayload() {
    if (state.totalFrames <= 0) return { start_frame: 0, max_frames: 0 };
    if (state.trimIn === 0 && state.trimOut >= state.totalFrames - 1) {
      return { start_frame: 0, max_frames: 0 };
    }
    return { start_frame: state.trimIn, max_frames: Math.max(1, state.trimOut - state.trimIn + 1) };
  }

  function updateTrimUI() {
    if (state.totalFrames <= 0) {
      $("trimSummary").textContent = "No Clip";
    } else {
      const count = Math.max(1, state.trimOut - state.trimIn + 1);
      const isFull = state.trimIn === 0 && state.trimOut >= state.totalFrames - 1;
      $("trimSummary").textContent = isFull
        ? `Full (${count}f · ${fmtTime(count, state.fps)})`
        : `Trim ${state.trimIn}–${state.trimOut} (${count}f · ${fmtTime(count, state.fps)})`;
    }
    updateEstimate();
  }

  async function persistTrim() {
    if (!state.take) return;
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/trim`, getTrimPayload());
      state.take = res.take;
    } catch (e) {
      console.warn("Trim save failed:", e);
    }
  }

  $("btnSetIn").addEventListener("click", () => {
    state.trimIn = Math.min(state.curFrame, state.trimOut);
    updateTrimUI(); drawTimeline(); persistTrim();
  });
  $("btnSetOut").addEventListener("click", () => {
    state.trimOut = Math.max(state.curFrame, state.trimIn);
    updateTrimUI(); drawTimeline(); persistTrim();
  });
  $("btnResetTrim").addEventListener("click", () => {
    state.trimIn = 0;
    state.trimOut = Math.max(0, state.totalFrames - 1);
    updateTrimUI(); drawTimeline(); persistTrim();
  });

  // Keyboard shortcuts
  const toggleShortcuts = (show) => $("shortcutsModal").classList.toggle("show", show);
  $("btnHelpModal").addEventListener("click", () => toggleShortcuts(true));
  $("btnCloseShortcuts").addEventListener("click", () => toggleShortcuts(false));
  $("shortcutsModal").addEventListener("click", (e) => {
    if (e.target === $("shortcutsModal")) toggleShortcuts(false);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { toggleShortcuts(false); return; }
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    else if (e.code === "ArrowLeft") { e.preventDefault(); stopPlay(); seekFrame(state.curFrame - (e.shiftKey ? 10 : 1)); }
    else if (e.code === "ArrowRight") { e.preventDefault(); stopPlay(); seekFrame(state.curFrame + (e.shiftKey ? 10 : 1)); }
    else if (e.key.toLowerCase() === "i") { $("btnSetIn").click(); }
    else if (e.key.toLowerCase() === "o") { $("btnSetOut").click(); }
    else if (e.key === "1") { setLayout("split"); }
    else if (e.key === "2") { setLayout("video"); }
    else if (e.key === "3") { setLayout("3d"); }
    else if (e.key.toLowerCase() === "r") { stage3d.setPreset("persp"); }
    else if (e.key === "?") { toggleShortcuts(true); }
  });

  // ---------------------------------------------------------------------------
  // Multi-Cam Studio Deck (1-6 Body Cams A-F) & User-Selectable Face Routing
  // ---------------------------------------------------------------------------
  function syncCaptureModeUI() {
    const bodyOn = $("chkCapBody").checked;
    const fmode = $("selFaceMode").value;
    const faceOn = fmode !== "off";
    const isFaceOnly = !bodyOn && faceOn;
    const activeMode = bodyOn ? (faceOn ? "both" : "body") : (faceOn ? "face" : "body");

    document.querySelectorAll("#capModeSwitch .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.capmode === activeMode);
    });

    const quickMethodRow = $("rowQuickFaceMethod");
    if (quickMethodRow) quickMethodRow.style.display = faceOn ? "flex" : "none";
    const qSel = $("selQuickFaceMethod");
    if (qSel && faceOn && [...qSel.options].some((o) => o.value === fmode)) {
      qSel.value = fmode;
    }

    // Hide body-only controls in Face-Only mode so the Capture panel stays crystal clear
    const setShow = (id, show, disp = "flex") => {
      const el = $(id);
      if (el) el.style.display = show ? disp : "none";
    };
    setShow("rowRefineHands", bodyOn);
    setShow("rowMultiPerson", bodyOn);
    setShow("rowPreviewFace", bodyOn);
    setShow("cardGpuSpeed", bodyOn, "flex");

    const engTag = $("analyzeEngineTag");
    if (engTag) engTag.textContent = isFaceOnly ? "MediaPipe Face Preview" : "YOLO11 Preview";
    const ovlHint = $("lblOverlayHint");
    if (ovlHint) ovlHint.textContent = isFaceOnly ? "478-point Face Mesh overlay" : "Single or Multiview A–F + Face";

    if (!state.running) {
      $("btnRunAnalyze").textContent = isFaceOnly
        ? "▶ Analyze Face Detection (MediaPipe)"
        : "▶ Run Fast Analyze Preview";
      $("btnRunFull").textContent = isFaceOnly
        ? "● Capture Face Only + Build Face BVH"
        : "● Capture + Build BVH (Full Pipeline)";
      $("btnRunCapOnly").textContent = isFaceOnly ? "Capture Face NPZ Only" : "Capture NPZ Only";
    }
  }

  function applyCaptureMode(mode, persist = true) {
    if (mode === "face") {
      $("chkCapBody").checked = false;
      if ($("selFaceMode").value === "off") {
        $("selFaceMode").value = $("inHmcVideoPath").value.trim()
          ? (state.wav2arkitOk ? "hmc_hybrid" : "hmc_video")
          : "body_cams";
      }
      $("selBvhMode").value = "face";
    } else if (mode === "both") {
      $("chkCapBody").checked = true;
      if ($("selFaceMode").value === "off") {
        $("selFaceMode").value = $("inHmcVideoPath").value.trim()
          ? (state.wav2arkitOk ? "hmc_hybrid" : "hmc_video")
          : "body_cams";
      }
      $("selBvhMode").value = "both";
    } else {
      $("chkCapBody").checked = true;
      $("selFaceMode").value = "off";
      $("selBvhMode").value = "body";
    }
    syncFaceSectionVisibility();
    if (persist) {
      persistLiveFaceConfig(false);
      scheduleSaveSettings();
    }
  }

  document.querySelectorAll("#capModeSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyCaptureMode(btn.dataset.capmode, true));
  });

  if ($("selQuickFaceMethod")) {
    $("selQuickFaceMethod").addEventListener("change", () => {
      $("selFaceMode").value = $("selQuickFaceMethod").value;
      syncFaceSectionVisibility();
      persistLiveFaceConfig(true);
    });
  }

  function syncFaceSectionVisibility() {
    const mode = $("selFaceMode").value;
    $("facePickCamRow").style.display = mode === "body_cam_pick" ? "flex" : "none";
    const showHmc = mode === "hmc_video" || mode === "hmc_hybrid";
    $("faceHmcSection").style.display = showHmc ? "flex" : "none";
    const showHybrid = mode === "hmc_hybrid" || mode === "audio_only";
    $("faceHybridSection").style.display = showHybrid ? "flex" : "none";
    $("faceExtAudioRow").style.display = ($("selFaceAudioSrc").value === "external") ? "flex" : "none";
    $("faceCsvSection").style.display = mode === "arkit_csv" ? "flex" : "none";

    // Sync Capture tab quick toggle & routing summary
    $("chkCapFace").checked = mode !== "off";
    $("lblQuickFaceMode").textContent = FACE_MODE_LABELS[mode] || mode;
    syncCaptureModeUI();
    updateRoutingSummary();
    updateEstimate();
  }

  function updateRoutingSummary() {
    const strip = $("activeRoutingStrip");
    const t = state.take;
    const bodyOn = $("chkCapBody").checked;
    const fmode = $("selFaceMode").value;
    const fLabel = FACE_MODE_LABELS[fmode] || fmode;
    if (!bodyOn) {
      strip.className = "info-strip ok";
      strip.innerHTML = `<strong>Face-Only Mode</strong> · Method: <strong>${fLabel}</strong> <small style="color:var(--text-muted)">(Body skipped · exports Face BVH + ARKit 52)</small>`;
      $("forceRecapRow").style.display = "none";
      return;
    }
    if (t && t.take_type === "multicam" && t.cameras && t.cameras.length >= 2) {
      const en = t.cameras.filter((c) => c.enabled !== false && c.video_path);
      const ids = en.map((c) => c.id).join("");
      strip.className = "info-strip ok";
      strip.innerHTML = `<strong>Multi-Cam (${en.length} active: ${ids})</strong> · Face: <strong>${fLabel}</strong>`;
      $("forceRecapRow").style.display = "flex";
    } else {
      strip.className = "info-strip";
      strip.innerHTML = `<strong>Single Camera</strong> · Face: <strong>${fLabel}</strong> <small style="color:var(--text-muted)">(change in Cameras tab)</small>`;
      $("forceRecapRow").style.display = "none";
    }
  }

  function hydrateCamerasPanelFromTake(take) {
    if (!take) {
      state.draftCameras = [];
      $("inMcTakeName").value = "";
      renderCameraDeck();
      return;
    }
    $("inMcTakeName").value = take.display_name || take.clip_name;
    if (take.cameras && take.cameras.length > 0) {
      state.draftCameras = take.cameras.map((c) => ({ ...c }));
    } else if (take.video_path) {
      state.draftCameras = [{
        id: "A",
        label: "Cam A",
        video_path: take.video_path,
        focal_mm: parseFloat($("inFocalMm").value) || 28.0,
        enabled: true,
        sync_offset: 0,
        sync_confidence: "high",
        sync_why: "Primary camera",
        fps: take.video_fps || 24.0,
        frames: take.video_frames || 0,
        width: take.video_width || 0,
        height: take.video_height || 0,
        has_audio: true,
        vfr_warning: false,
      }];
    } else {
      state.draftCameras = [];
    }

    const fc = take.face_cam || {};
    state.draftFace = {
      mode: fc.mode || "off",
      body_cam_id: fc.body_cam_id || "A",
      video_path: fc.video_path || "",
      sync_offset: fc.sync_offset || 0,
      sync_confidence: fc.sync_confidence || "",
      sync_why: fc.sync_why || "",
      audio_source: fc.audio_source || "auto",
      external_audio_path: fc.external_audio_path || "",
      arkit_csv_path: fc.arkit_csv_path || "",
      audio_mix: fc.audio_mix ?? 0.75,
      vad_threshold: fc.vad_threshold ?? 0.15,
      audio_offset_ms: fc.audio_offset_ms ?? 0,
    };

    $("selFaceMode").value = state.draftFace.mode;
    $("selFaceBodyCam").value = state.draftFace.body_cam_id;
    $("inHmcVideoPath").value = state.draftFace.video_path;
    $("inHmcSyncOffset").value = state.draftFace.sync_offset;
    $("lblHmcSyncMeta").textContent = state.draftFace.sync_why || "Frames vs Cam A";
    $("selFaceAudioSrc").value = state.draftFace.audio_source;
    $("inExtAudioPath").value = state.draftFace.external_audio_path;
    $("inArkitCsvPath").value = state.draftFace.arkit_csv_path;
    $("rngAudioMix").value = state.draftFace.audio_mix;
    $("lblAudioMix").textContent = `${Math.round(state.draftFace.audio_mix * 100)}%`;
    $("rngVadThr").value = state.draftFace.vad_threshold;
    $("lblVadThr").textContent = Number(state.draftFace.vad_threshold).toFixed(2);
    $("inAudioOffsetMs").value = state.draftFace.audio_offset_ms;
    $("btnInstantReblend").style.display = take.has_hybrid_tracks ? "inline-flex" : "none";

    renderCameraDeck();
    syncFaceSectionVisibility();
  }

  function renderCameraDeck() {
    const deck = $("mcCameraDeck");
    const cams = state.draftCameras;
    $("mcCamCountLabel").textContent = `${cams.length} / 6`;
    deck.innerHTML = "";

    if (!cams.length) {
      deck.innerHTML = `<div class="info-strip">Click <strong>+ Add Body Videos (2–6)…</strong> to load studio camera angles (Cam A is reference).</div>`;
      $("mcOverlapStrip").className = "info-strip";
      $("mcOverlapStrip").textContent = "Shared overlap will calculate automatically when cameras are added.";
      return;
    }

    cams.forEach((c, idx) => {
      c.id = CAM_LETTERS[idx] || String(idx + 1);
      const isRef = idx === 0;
      const row = document.createElement("div");
      row.className = "cam-row" + (c.enabled === false ? " muted" : "");

      const confBadge = c.sync_confidence
        ? `<span class="sync-pill ${c.sync_confidence}" title="${c.sync_why || ""}">${isRef ? "REF" : c.sync_confidence.toUpperCase()}</span>`
        : "";
      const vfrBadge = c.vfr_warning
        ? `<span class="sync-pill vfr" title="${c.vfr_detail || "Variable Frame Rate detected"}">VFR!</span>`
        : "";

      row.innerHTML = `
        <div class="cam-row-top">
          <input type="checkbox" class="cam-en-chk" ${c.enabled !== false ? "checked" : ""} title="Enable/Mute camera in this shot (keep safety cams loaded)" />
          <div class="cam-letter ${isRef ? "ref" : ""}">${c.id}</div>
          <div style="flex:1; min-width:0;">
            <div class="cam-file" title="${c.video_path}">${basename(c.video_path) || "No file"}</div>
            <div class="cam-meta">${c.frames || 0}f · ${(c.fps || 24).toFixed(1)}fps ${c.width ? `· ${c.width}×${c.height}` : ""}</div>
          </div>
          ${vfrBadge}${confBadge}
          <button class="take-act-btn del cam-del-btn" title="Remove camera">✕</button>
        </div>
        <div class="cam-row-ctrl">
          <div class="cam-focal-wrap">
            <span>Focal</span>
            <input type="number" class="w-xs cam-focal-in" min="12" max="200" step="0.5" value="${Number(c.focal_mm || 26).toFixed(1)}" />
            <span>mm</span>
          </div>
          ${isRef
            ? `<span class="cam-meta">Sync Reference (0f)</span>`
            : `<div class="sync-stepper" title="Sync Slide (frames vs Cam A)">
                 <button class="icon-btn btn-xs cam-slide-m">-1</button>
                 <input type="number" class="w-xs cam-slide-in" value="${c.sync_offset || 0}" />
                 <button class="icon-btn btn-xs cam-slide-p">+1</button>
               </div>`}
        </div>
      `;

      row.querySelector(".cam-en-chk").addEventListener("change", (ev) => {
        c.enabled = ev.target.checked;
        row.classList.toggle("muted", !c.enabled);
        persistLiveCameraEdit();
      });
      row.querySelector(".cam-focal-in").addEventListener("change", (ev) => {
        c.focal_mm = parseFloat(ev.target.value) || 26.0;
        persistLiveCameraEdit();
      });
      row.querySelector(".cam-del-btn").addEventListener("click", () => {
        state.draftCameras.splice(idx, 1);
        renderCameraDeck();
      });
      if (!isRef) {
        const slideIn = row.querySelector(".cam-slide-in");
        const setSlide = (val) => {
          c.sync_offset = parseInt(val, 10) || 0;
          c.sync_confidence = "manual";
          c.sync_why = "Manual Sync Slide";
          slideIn.value = c.sync_offset;
          persistLiveCameraEdit(true);
        };
        row.querySelector(".cam-slide-m").addEventListener("click", () => setSlide((c.sync_offset || 0) - 1));
        row.querySelector(".cam-slide-p").addEventListener("click", () => setSlide((c.sync_offset || 0) + 1));
        slideIn.addEventListener("change", () => setSlide(slideIn.value));
      }

      deck.appendChild(row);
    });

    // Overlap summary strip + VFR/FPS Conform button
    const sw = state.take && state.take.shared_window;
    const strip = $("mcOverlapStrip");
    const conformBtn = $("btnConformFps");
    if (sw && sw.shared_frames > 0) {
      const warns = sw.warnings || [];
      strip.className = "info-strip " + (warns.length ? "warn" : "ok");
      strip.innerHTML = `Shared Overlap: <strong>${sw.shared_frames}f</strong> (${fmtTime(sw.shared_frames, sw.fps || state.fps)}) · Active: ${(sw.enabled_ids || []).join(", ")}`
        + (warns.length ? `<br/><small>⚠ ${warns[0]}</small>` : "");
      if (conformBtn) conformBtn.style.display = warns.length ? "inline-flex" : "none";
    } else {
      strip.className = "info-strip";
      strip.textContent = "Click 'Save & Activate Camera Setup' to lock cameras and enable live Sync Grid.";
      if (conformBtn) conformBtn.style.display = "none";
    }
  }

  function collectDraftFacePayload() {
    return {
      ...state.draftFace,
      mode: $("selFaceMode").value,
      body_cam_id: $("selFaceBodyCam").value,
      video_path: $("inHmcVideoPath").value.trim().replace(/^"|"$/g, ""),
      sync_offset: parseInt($("inHmcSyncOffset").value, 10) || 0,
      audio_source: $("selFaceAudioSrc").value,
      external_audio_path: $("inExtAudioPath").value.trim().replace(/^"|"$/g, ""),
      arkit_csv_path: $("inArkitCsvPath").value.trim().replace(/^"|"$/g, ""),
      audio_mix: parseFloat($("rngAudioMix").value) || 0.75,
      vad_threshold: parseFloat($("rngVadThr").value) || 0.15,
      audio_offset_ms: parseFloat($("inAudioOffsetMs").value) || 0.0,
    };
  }

  async function persistLiveCameraEdit(refreshSyncGrid = false) {
    if (!state.take) return;
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/cameras`, {
        cameras: state.draftCameras,
      });
      state.take = res.take;
      state.totalFrames = res.take.video_frames || state.totalFrames;
      updateRoutingSummary();
      renderCameraDeck();
      if (refreshSyncGrid && state.videoTrack === "sync") {
        requestVideoFrame(state.curFrame, true);
      }
    } catch {
      // unsaved new draft — user clicks Save & Activate
    }
  }

  async function persistLiveFaceConfig(refreshSyncGrid = false) {
    const fc = collectDraftFacePayload();
    state.draftFace = fc;
    if (!state.take) return;
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/face-config`, {
        face_cam: fc,
      });
      state.take = res.take;
      updateSyncGridButtonState();
      updateRoutingSummary();
      if (refreshSyncGrid && state.videoTrack === "sync") {
        requestVideoFrame(state.curFrame, true);
      }
    } catch (err) {
      toast(err.message, "err");
    }
  }

  $("btnMcPickVideos").addEventListener("click", async () => {
    try {
      const dlg = await api("POST", "/api/dialog/open-videos");
      const paths = dlg.paths || [];
      if (!paths.length) return;
      for (const p of paths) {
        if (state.draftCameras.length >= 6) {
          toast("Maximum 6 body cameras reached.", "err");
          break;
        }
        const pr = await api("POST", "/api/media/probe", { path: p });
        const m = pr.media || {};
        const idx = state.draftCameras.length;
        state.draftCameras.push({
          id: CAM_LETTERS[idx],
          label: `Cam ${CAM_LETTERS[idx]}`,
          video_path: p,
          focal_mm: 26.0,
          enabled: true,
          sync_offset: 0,
          sync_confidence: idx === 0 ? "high" : "",
          sync_why: idx === 0 ? "Reference camera" : "",
          fps: m.fps || 24.0,
          frames: m.frames || 0,
          width: m.width || 0,
          height: m.height || 0,
          has_audio: Boolean(m.has_audio),
          vfr_warning: Boolean(m.vfr_warning),
          vfr_detail: m.vfr_detail || "",
        });
      }
      if (!$("inMcTakeName").value.trim() && state.draftCameras.length) {
        $("inMcTakeName").value = basename(state.draftCameras[0].video_path).replace(/\.[^.]+$/, "") + `_${state.draftCameras.length}cam`;
      }
      renderCameraDeck();
      toast(`Added ${paths.length} camera(s). Click Save & Activate or Auto-Sync.`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnMcNewEmpty").addEventListener("click", () => {
    state.take = null;
    state.draftCameras = [];
    $("inMcTakeName").value = "";
    $("inHmcVideoPath").value = "";
    $("inExtAudioPath").value = "";
    $("inArkitCsvPath").value = "";
    $("inHmcSyncOffset").value = 0;
    renderCameraDeck();
    toast("Started fresh Multi-Cam draft — add 2 to 6 videos.");
  });

  $("btnSaveMultiCamTake").addEventListener("click", async () => {
    if (!state.draftCameras.length) {
      toast("Add at least 1 camera video first.", "err");
      return;
    }
    const btn = $("btnSaveMultiCamTake");
    btn.disabled = true;
    try {
      const existingClip = (state.take && state.draftCameras.length) ? state.take.clip_name : "";
      const res = await api("POST", "/api/takes/multicam", {
        display_name: $("inMcTakeName").value.trim(),
        existing_clip: existingClip,
        cameras: state.draftCameras,
        face_cam: collectDraftFacePayload(),
      });
      const canSyncGrid = res.take.take_type === "multicam" || (res.take.face_cam && res.take.face_cam.video_path);
      await activateTake(res.take, canSyncGrid ? "sync" : "source");
      await loadTakesList();
      toast(`Saved ${res.take.display_name} (${state.draftCameras.length} cam)`, "ok");
    } catch (err) {
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
    }
  });

  $("btnAutoSyncAudio").addEventListener("click", async () => {
    if (!state.draftCameras.length) {
      toast("Add camera videos first.", "err");
      return;
    }
    // Auto-save draft first if not yet saved
    if (!state.take) {
      await $("btnSaveMultiCamTake").click();
      if (!state.take) return;
    } else {
      await persistLiveFaceConfig(false);
    }
    const btn = $("btnAutoSyncAudio");
    btn.disabled = true;
    btn.textContent = "🔊 Syncing audio...";
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/auto-sync`);
      await activateTake(res.take, "sync");
      const locked = Object.values(res.results || {}).filter((r) => r.ok).length;
      const total = Object.keys(res.results || {}).length;
      toast(`Audio sync finished: ${locked}/${total} tracks locked! Check Sync Grid.`, locked > 0 ? "ok" : "err");
    } catch (err) {
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "🔊 Auto-Sync All by Sound";
    }
  });

  $("btnViewSyncGrid").addEventListener("click", () => {
    if (!state.take) { toast("Save & activate cameras first", "err"); return; }
    setVideoTrack("sync");
  });

  $("btnConformFps").addEventListener("click", async () => {
    if (!state.take) return;
    const btn = $("btnConformFps");
    btn.disabled = true;
    btn.textContent = "⚙ Conforming VFR/FPS cameras (PyAV)...";
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/conform-fps`);
      await activateTake(res.take, "sync");
      toast(res.conformed && res.conformed.length ? `Conformed: ${res.conformed.join(", ")}` : "All cameras already matched!", "ok");
    } catch (err) {
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "⚙ Auto-Conform VFR / Mixed FPS Cams to Match Cam A";
    }
  });

  // Face Source selectors & pickers
  $("selFaceMode").addEventListener("change", () => {
    syncFaceSectionVisibility();
    persistLiveFaceConfig(true);
  });
  $("selFaceBodyCam").addEventListener("change", () => persistLiveFaceConfig(false));
  $("selFaceAudioSrc").addEventListener("change", () => {
    syncFaceSectionVisibility();
    persistLiveFaceConfig(false);
  });
  $("inAudioOffsetMs").addEventListener("change", () => persistLiveFaceConfig(false));

  const setHmcOffset = (val) => {
    $("inHmcSyncOffset").value = parseInt(val, 10) || 0;
    state.draftFace.sync_confidence = "manual";
    state.draftFace.sync_why = "Manual HMC Sync Slide";
    $("lblHmcSyncMeta").textContent = "Manual HMC Sync Slide";
    persistLiveFaceConfig(true);
  };
  $("btnHmcSlideMinus").addEventListener("click", () => setHmcOffset((parseInt($("inHmcSyncOffset").value, 10) || 0) - 1));
  $("btnHmcSlidePlus").addEventListener("click", () => setHmcOffset((parseInt($("inHmcSyncOffset").value, 10) || 0) + 1));
  $("inHmcSyncOffset").addEventListener("change", () => setHmcOffset($("inHmcSyncOffset").value));

  $("btnPickHmcVideo").addEventListener("click", async () => {
    const dlg = await api("POST", "/api/dialog/open-video").catch(() => ({}));
    if (!dlg.path) return;
    $("inHmcVideoPath").value = dlg.path;
    if ($("selFaceMode").value === "off" || $("selFaceMode").value === "body_cams") {
      $("selFaceMode").value = state.wav2arkitOk ? "hmc_hybrid" : "hmc_video";
    }
    syncFaceSectionVisibility();
    await persistLiveFaceConfig(true);
    toast(`HMC Face Cam attached: ${basename(dlg.path)}`, "ok");
  });

  $("btnPickExtAudio").addEventListener("click", async () => {
    const dlg = await api("POST", "/api/dialog/open-audio").catch(() => ({}));
    if (!dlg.path) return;
    $("inExtAudioPath").value = dlg.path;
    $("selFaceAudioSrc").value = "external";
    syncFaceSectionVisibility();
    await persistLiveFaceConfig(false);
    toast(`Clean audio attached: ${basename(dlg.path)}`, "ok");
  });

  $("btnPickArkitCsv").addEventListener("click", async () => {
    const dlg = await api("POST", "/api/dialog/open-csv").catch(() => ({}));
    if (!dlg.path) return;
    $("inArkitCsvPath").value = dlg.path;
    $("selFaceMode").value = "arkit_csv";
    syncFaceSectionVisibility();
    await persistLiveFaceConfig(false);
    toast(`ARKit CSV attached: ${basename(dlg.path)}`, "ok");
  });

  $("btnInstantReblend").addEventListener("click", async () => {
    if (!state.take) return;
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/reblend-face`, {
        audio_mix: parseFloat($("rngAudioMix").value) || 0.75,
        vad_threshold: parseFloat($("rngVadThr").value) || 0.15,
        audio_offset_frames: Math.round((parseFloat($("inAudioOffsetMs").value) || 0) / (1000 / Math.max(1, state.fps))),
      });
      state.take = res.take;
      if (res.face_hud) {
        state.faceHud = res.face_hud;
        buildFaceHudDom();
      }
      toast(`Instant re-blend done (mix ${Math.round(res.reblend.audio_mix * 100)}%, speech ${res.reblend.speech_pct}%)`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  // Quick toggle on Capture tab stays synchronized with Cameras tab Face Source!
  $("chkCapFace").addEventListener("change", () => {
    const on = $("chkCapFace").checked;
    if (!on) {
      $("selFaceMode").value = "off";
    } else if ($("selFaceMode").value === "off") {
      if ($("inHmcVideoPath").value.trim()) {
        $("selFaceMode").value = state.wav2arkitOk ? "hmc_hybrid" : "hmc_video";
      } else {
        $("selFaceMode").value = "body_cams";
      }
    }
    syncFaceSectionVisibility();
    persistLiveFaceConfig(false);
  });

  // Rig Presets (save/load 5-cam studio focal lengths once!)
  async function loadRigPresets() {
    try {
      const res = await api("GET", "/api/presets/rig");
      state.rigPresets = res.presets || [];
      const sel = $("selRigPreset");
      sel.innerHTML = "";
      for (const p of state.rigPresets) {
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = p.name;
        sel.appendChild(opt);
      }
    } catch {
      // ignore
    }
  }

  $("btnApplyRigPreset").addEventListener("click", () => {
    const name = $("selRigPreset").value;
    const preset = state.rigPresets.find((p) => p.name === name);
    if (!preset) return;
    const pCams = preset.cameras || [];
    state.draftCameras.forEach((c, idx) => {
      if (pCams[idx]) {
        c.focal_mm = pCams[idx].focal_mm || c.focal_mm;
        c.label = pCams[idx].label || c.label;
        c.enabled = pCams[idx].enabled !== false;
      }
    });
    if (preset.face_cam && preset.face_cam.mode) {
      if (preset.face_cam.audio_mix !== undefined) {
        $("rngAudioMix").value = preset.face_cam.audio_mix;
        $("lblAudioMix").textContent = `${Math.round(preset.face_cam.audio_mix * 100)}%`;
      }
    }
    renderCameraDeck();
    persistLiveCameraEdit();
    toast(`Applied studio rig preset: ${name}`, "ok");
  });

  $("btnSaveRigPreset").addEventListener("click", async () => {
    if (!state.draftCameras.length) { toast("Add cameras first", "err"); return; }
    const name = window.prompt("Save Studio Rig Preset as:", `${state.draftCameras.length}-Cam Studio Rig`);
    if (!name || !name.trim()) return;
    try {
      await api("POST", "/api/presets/rig", {
        name: name.trim(),
        cameras: state.draftCameras,
        face_cam: collectDraftFacePayload(),
      });
      await loadRigPresets();
      $("selRigPreset").value = name.trim();
      toast(`Saved Rig Preset: ${name.trim()}`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  // ---------------------------------------------------------------------------
  // Take Loading, Skeleton Hydration & Takes Library
  // ---------------------------------------------------------------------------
  function updateSyncGridButtonState() {
    const t = state.take;
    const syncBtn = document.querySelector('#videoTrackSwitch [data-track="sync"]');
    const canSync = Boolean(
      t && (
        (t.take_type === "multicam" && t.cameras && t.cameras.length >= 2)
        || (t.face_cam && t.face_cam.video_path)
      )
    );
    syncBtn.disabled = !canSync;
  }

  async function activateTake(take, preferTrack = null) {
    stopPlay();
    state.take = take;
    state.totalFrames = take.video_frames || 0;
    state.fps = take.video_fps || 24.0;
    state.trimIn = take.start_frame || 0;
    state.trimOut = take.max_frames > 0
      ? Math.min(state.totalFrames - 1, state.trimIn + take.max_frames - 1)
      : Math.max(0, state.totalFrames - 1);
    state.curFrame = state.trimIn;

    const camTag = take.take_type === "multicam"
      ? `${(take.cameras || []).filter((c) => c.enabled !== false).length}CAM · `
      : (take.is_face_only ? "FACE ONLY · " : "");
    $("topTakeName").textContent = take.display_name || take.clip_name;
    $("topTakeMeta").textContent = `${camTag}${take.video_width ? `${take.video_width}×${take.video_height} · ` : ""}${state.fps.toFixed(0)}fps`;
    $("videoHudRes").textContent = `${camTag}${take.video_width ? `${take.video_width}×${take.video_height} · ` : ""}${state.fps.toFixed(1)} fps`;
    $("videoEmpty").classList.toggle("hidden", Boolean(take.video_path || take.has_overlay || take.has_preview));

    updateSyncGridButtonState();
    const previewBtn = document.querySelector('#videoTrackSwitch [data-track="preview"]');
    const overlayBtn = document.querySelector('#videoTrackSwitch [data-track="overlay"]');
    previewBtn.disabled = !take.has_preview;
    overlayBtn.disabled = !take.has_overlay;

    let targetTrack = preferTrack || "source";
    if (targetTrack === "sync" && document.querySelector('#videoTrackSwitch [data-track="sync"]').disabled) targetTrack = "source";
    if (targetTrack === "overlay" && !take.has_overlay) targetTrack = "source";
    if (targetTrack === "preview" && !take.has_preview) targetTrack = "source";
    if (!take.video_path && take.has_overlay) targetTrack = "overlay";

    // Analyze summary strip
    const ana = take.analyze_summary || {};
    const aStrip = $("analyzeResultStrip");
    aStrip.className = "info-strip";
    if (typeof ana.coverage_pct === "number") {
      aStrip.classList.add(ana.coverage_pct >= 90 ? "ok" : (ana.coverage_pct >= 65 ? "warn" : "err"));
      if (ana.per_camera_coverage) {
        const per = Object.entries(ana.per_camera_coverage).map(([k, v]) => `${k}:${v}%`).join(" · ");
        aStrip.textContent = `Multi-Cam Analyze OK (Avg ${ana.coverage_pct}%): ${per}`;
      } else {
        const kind = ana.face_only ? "Face Analyze OK" : "Analyze OK";
        aStrip.textContent = `${kind}: ${ana.detected_frames}/${ana.sampled_frames} sampled frames detected (${ana.coverage_pct}% coverage).`;
      }
    } else if (take.has_preview) {
      aStrip.classList.add("ok");
      aStrip.textContent = "Analyze preview ready — click 'Analyze' in top bar to inspect.";
    } else {
      aStrip.textContent = "Run Analyze to verify your performer is cleanly detected across the clip before full GPU capture.";
    }

    // Bridge payload chips + Multi-Cam View dropdown + Face-Only Bridge defaults!
    $("payloadTakeName").textContent = take.clip_name;
    const setChip = (id, ok, txt) => {
      const el = $(id);
      el.classList.toggle("ready", ok);
      el.querySelector(".chip-state").textContent = ok ? txt : "—";
    };
    setChip("chipBvh", take.has_bvh || take.has_face_bvh, take.is_face_only ? "FACE BVH" : "READY");
    setChip("chipCam", take.has_camera, take.camera_views && take.camera_views.length > 1 ? `${take.camera_views.length} CAMS` : "READY");
    setChip("chipFace", take.has_face, take.has_hybrid_tracks ? "HYBRID" : "READY");
    setChip("chipOvl", take.has_overlay, "READY");
    $("inBrName").value = take.bvh_stem || `${take.clip_name}${take.is_face_only ? "_F" : "_BHR"}`;

    const viewSel = $("selBrCamView");
    const views = (take.camera_views && take.camera_views.length) ? take.camera_views : ["a"];
    viewSel.innerHTML = "";
    if (views.length > 1) {
      const optAll = document.createElement("option");
      optAll.value = "all";
      optAll.textContent = `All ${views.length} Studio Cameras (Collection)`;
      viewSel.appendChild(optAll);
    }
    for (const v of views) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = `Camera ${v.toUpperCase()}${v === "a" ? " (Reference)" : ""}`;
      viewSel.appendChild(opt);
    }
    if (take.has_face) {
      $("chkBrFace").checked = true;
    }
    $("btnPushBlender").textContent = take.is_face_only
      ? "🚀 Send Face Data to Blender"
      : "🚀 Send Mocap Data to Blender";
    const btnFaceOnlyPush = $("btnPushFaceOnly");
    if (btnFaceOnlyPush) {
      btnFaceOnlyPush.style.display = (take.has_face && !take.is_face_only) ? "inline-flex" : "none";
    }

    hydrateCamerasPanelFromTake(take);
    if (take.is_face_only) {
      $("chkCapBody").checked = false;
      $("selBvhMode").value = "face";
      if ($("selFaceMode").value === "off") $("selFaceMode").value = "body_cams";
      syncFaceSectionVisibility();
    } else if (take.has_body) {
      $("chkCapBody").checked = true;
      syncCaptureModeUI();
      updateRoutingSummary();
    }
    setVideoTrack(targetTrack);
    updateTrimUI();
    updateTimecode();
    drawTimeline();
    await loadTakeSkeleton(take.clip_name);
  }

  function buildFaceHudDom() {
    const host = $("faceHudBars");
    const btn = $("btnFaceHudToggle");
    if (!state.faceHud || !state.faceHud.labels || !state.faceHud.labels.length) {
      $("faceHudPanel").classList.remove("show");
      btn.style.display = "none";
      host.innerHTML = "";
      return;
    }
    btn.style.display = "inline-flex";
    btn.classList.toggle("active", state.showFaceHud);
    $("faceHudPanel").classList.toggle("show", state.showFaceHud);
    $("faceHudStatus").textContent = `${state.faceHud.detected_frames}/${state.faceHud.total_frames}f`;
    host.innerHTML = state.faceHud.labels.map((lbl, i) => `
      <div class="face-bar-row">
        <span>${lbl}</span>
        <div class="face-bar-track"><div class="face-bar-fill" id="fbar_${i}"></div></div>
        <span class="face-bar-val" id="fval_${i}">0.00</span>
      </div>
    `).join("");
    renderFaceHud();
  }

  function renderFaceHud() {
    if (!state.faceHud || !state.showFaceHud || !state.faceHud.values || !state.faceHud.values.length) return;
    const start = state.take ? (state.take.start_frame || 0) : 0;
    const stride = Math.max(1, state.faceHud.stride || 1);
    const idx = Math.max(0, Math.min(Math.floor(Math.max(0, state.curFrame - start) / stride), state.faceHud.values.length - 1));
    const row = state.faceHud.values[idx];
    for (let i = 0; i < row.length; i++) {
      const v = row[i] || 0;
      const bar = $(`fbar_${i}`);
      const val = $(`fval_${i}`);
      if (bar) bar.style.width = `${Math.round(v * 100)}%`;
      if (val) val.textContent = v.toFixed(2);
    }
    const statusEl = $("faceHudStatus");
    if (statusEl) {
      if (state.faceHud.emotion_top && state.faceHud.emotion_top[idx] && state.faceHud.emotion_labels) {
        const [eIdx, ePct] = state.faceHud.emotion_top[idx];
        const eName = state.faceHud.emotion_labels[eIdx] || "Neutral";
        statusEl.textContent = `${eName} ${ePct}%`;
      } else {
        statusEl.textContent = `${state.faceHud.detected_frames}/${state.faceHud.total_frames}f`;
      }
    }
  }

  $("btnFaceHudToggle").addEventListener("click", () => {
    state.showFaceHud = !state.showFaceHud;
    $("btnFaceHudToggle").classList.toggle("active", state.showFaceHud);
    $("faceHudPanel").classList.toggle("show", state.showFaceHud && Boolean(state.faceHud));
    renderFaceHud();
  });

  async function loadTakeSkeleton(clipName) {
    try {
      const data = await api("GET", `/api/takes/${encodeURIComponent(clipName)}/skeleton`);
      // Discard stale async response if user switched to another take while fetching
      if (!state.take || state.take.clip_name !== clipName) return;
      state.skel3d = data.skeleton_3d || null;
      state.kp2d = data.keypoints_2d || null;
      state.heatmap = data.heatmap || [];
      state.faceHud = data.face_hud || null;

      stage3d.setSkeleton(state.skel3d);
      stage3d.setFaceHud(state.faceHud);
      const start = state.take ? (state.take.start_frame || 0) : 0;
      const isFaceScene = Boolean(
        (state.skel3d && state.skel3d.is_face_only)
        || (!state.skel3d && state.faceHud)
        || (state.take && state.take.is_face_only)
      );
      if (isFaceScene) {
        stage3d.setPreset("face");
        document.querySelectorAll("#camPresetSwitch .seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.cam === "face");
        });
      }
      stage3d.setFrame(state.curFrame, start);

      $("stage3dEmpty").classList.toggle("hidden", Boolean(state.skel3d || state.faceHud));
      if (state.skel3d) {
        const srcTag = state.skel3d.is_face_only
          ? "Face BVH"
          : (state.skel3d.source === "bvh" ? "BVH (Post-Processed)" : "Raw MHR 3D");
        $("stageSourceBadge").textContent = `${srcTag} · ${state.skel3d.total_frames}f`;
      } else if (state.faceHud) {
        $("stageSourceBadge").textContent = `Face ARKit 52 · ${state.faceHud.total_frames}f`;
      } else {
        $("stageSourceBadge").textContent = "Character Ready";
      }
      buildFaceHudDom();
      loadTakeContacts(clipName);
      loadTakeTracking(clipName);
      renderVideoCanvas();
      drawTimeline();
    } catch (err) {
      console.warn("Skeleton fetch skipped:", err);
    }
  }

  async function loadTakeContacts(clipName) {
    try {
      const sens = parseFloat($("rngFootSens").value) || 0.5;
      const res = await api("GET", `/api/takes/${encodeURIComponent(clipName)}/contacts?sensitivity=${sens.toFixed(2)}`);
      if (!state.take || state.take.clip_name !== clipName) return;
      state.contactsData = res.available ? res : null;
      if (res.mode && $("selContactMode")) $("selContactMode").value = res.mode;
      updateContactSummaryUI();
      drawTimeline();
    } catch (_) {
      state.contactsData = null;
    }
  }

  function updateContactSummaryUI() {
    const el = $("contactSummaryBadge");
    if (!el) return;
    if (!state.contactsData || !state.contactsData.tracks) {
      el.textContent = "Capture body first to edit contacts";
      return;
    }
    const lf = (state.contactsData.tracks.left_foot || []).length;
    const rf = (state.contactsData.tracks.right_foot || []).length;
    const air = (state.contactsData.airborne || []).length;
    const tag = state.contactsData.manual ? "Manual" : "Auto";
    el.textContent = `${tag}: L:${lf} R:${rf}${air ? ` · ${air} jump` : ""}`;
  }

  async function editContactTrackRange(isAdd) {
    if (!state.take) { toast("Load a take first", "err"); return; }
    const key = $("selContactTrack").value;
    const startOff = state.take.start_frame || 0;
    const lo = Math.max(0, state.trimIn - startOff);
    const hi = Math.max(lo + 1, state.trimOut - startOff + 1);
    const curOverrides = Object.assign({}, (state.contactsData && state.contactsData.overrides) || {});
    const existing = (curOverrides[key] || (state.contactsData && state.contactsData.tracks && state.contactsData.tracks[key]) || []).map((iv) => [iv[0], iv[1]]);
    if (isAdd) {
      existing.push([lo, hi]);
      curOverrides[key] = existing;
    } else {
      const clipped = [];
      for (const [s, e] of existing) {
        if (e <= lo || s >= hi) clipped.push([s, e]);
        else {
          if (s < lo) clipped.push([s, lo]);
          if (e > hi) clipped.push([hi, e]);
        }
      }
      curOverrides[key] = clipped;
    }
    try {
      const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/contacts`, {
        mode: $("selContactMode").value || "flat",
        overrides: curOverrides,
      });
      state.contactsData = res;
      updateContactSummaryUI();
      drawTimeline();
      toast(isAdd ? `Locked ${key} [${lo}..${hi}] — click Rebuild BVH to apply` : `Cleared ${key} [${lo}..${hi}]`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  if ($("btnContactAddRange")) $("btnContactAddRange").addEventListener("click", () => editContactTrackRange(true));
  if ($("btnContactClearRange")) $("btnContactClearRange").addEventListener("click", () => editContactTrackRange(false));
  if ($("btnContactReset")) {
    $("btnContactReset").addEventListener("click", async () => {
      if (!state.take) return;
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/contacts/reset`);
        state.contactsData = res.available ? res : null;
        if ($("selContactMode")) $("selContactMode").value = "flat";
        updateContactSummaryUI();
        drawTimeline();
        toast("Reset contacts to automatic detection", "ok");
      } catch (err) { toast(err.message, "err"); }
    });
  }
  if ($("btnUpsampleFps")) {
    $("btnUpsampleFps").addEventListener("click", async () => {
      if (!state.take) { toast("Open a video first", "err"); return; }
      const targetFps = parseFloat($("selUpsampleFps").value) || 30;
      const btn = $("btnUpsampleFps");
      btn.disabled = true;
      btn.textContent = "Interpolating…";
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/upsample-fps`, {
          target_fps: targetFps,
          prefer_rife: true,
        });
        await activateTake(res.take, "source");
        await loadTakesList();
        const u = res.upsample || {};
        toast(`Upsampled to ${u.target_fps} fps (${u.out_frames}f via ${u.engine})`, "ok");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "⚡ Upsample";
      }
    });
  }

  async function browseAndOpenVideo(faceOnly = false) {
    try {
      const dlg = await api("POST", "/api/dialog/open-video");
      if (!dlg.path) return;
      const res = await api("POST", "/api/takes/open-video", { video_path: dlg.path, face_only: faceOnly });
      await activateTake(res.take, "source");
      await loadTakesList();
      if (faceOnly) {
        applyCaptureMode("face", false);
        switchPanel("capture");
        toast(`Loaded Face-Only take: ${res.take.display_name || res.take.clip_name}`, "ok");
      } else {
        toast(`Loaded ${res.take.display_name || res.take.clip_name}`, "ok");
      }
    } catch (err) {
      toast(err.message, "err");
    }
  }

  async function browseAndImportCache() {
    try {
      const dlg = await api("POST", "/api/dialog/open-folder");
      if (!dlg.path) return;
      const res = await api("POST", "/api/takes/import-cache", { folder: dlg.path });
      await activateTake(res.take, res.take.has_overlay ? "overlay" : "source");
      await loadTakesList();
      toast(`Imported cache: ${res.take.clip_name}`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function openMultiCamBuilder() {
    switchPanel("cameras");
  }

  $("btnTopOpenVideo").addEventListener("click", () => browseAndOpenVideo(false));
  $("btnEmptyOpenVideo").addEventListener("click", () => browseAndOpenVideo(false));
  $("btnTakesNew").addEventListener("click", () => browseAndOpenVideo(false));
  if ($("btnTopFaceVideo")) $("btnTopFaceVideo").addEventListener("click", () => browseAndOpenVideo(true));
  if ($("btnEmptyFaceVideo")) $("btnEmptyFaceVideo").addEventListener("click", () => browseAndOpenVideo(true));
  if ($("btnTakesNewFace")) $("btnTakesNewFace").addEventListener("click", () => browseAndOpenVideo(true));
  $("btnTopMultiCam").addEventListener("click", openMultiCamBuilder);
  $("btnEmptyMultiCam").addEventListener("click", openMultiCamBuilder);
  $("btnTakesNewMulti").addEventListener("click", () => {
    $("btnMcNewEmpty").click();
    switchPanel("cameras");
  });
  $("btnEmptyImportCache").addEventListener("click", browseAndImportCache);
  $("btnTakesImportCache").addEventListener("click", browseAndImportCache);
  $("btnTakesRefresh").addEventListener("click", loadTakesList);
  $("btnOpenTakeDir").addEventListener("click", async () => {
    const clip = state.take ? state.take.clip_name : "_root";
    await api("POST", `/api/takes/${encodeURIComponent(clip)}/open-folder`).catch(() => {});
  });

  $("inPasteVideoPath").addEventListener("keydown", async (e) => {
    if (e.key !== "Enter") return;
    const raw = $("inPasteVideoPath").value.trim().replace(/^"|"$/g, "");
    if (!raw) return;
    try {
      const res = await api("POST", "/api/takes/open-video", { video_path: raw });
      $("inPasteVideoPath").value = "";
      await activateTake(res.take, "source");
      await loadTakesList();
      toast(`Loaded ${res.take.display_name || res.take.clip_name}`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("inTakesSearch").addEventListener("input", () => renderTakesList());

  async function loadTakesList() {
    try {
      const res = await api("GET", "/api/takes");
      state.takes = res.takes || [];
      renderTakesList();
    } catch (err) {
      console.warn(err);
    }
  }

  function renderTakesList() {
    const list = $("takesList");
    const q = ($("inTakesSearch").value || "").trim().toLowerCase();
    list.innerHTML = "";
    const filtered = state.takes.filter((t) => {
      if (!q) return true;
      return (t.display_name || "").toLowerCase().includes(q)
        || (t.clip_name || "").toLowerCase().includes(q)
        || (t.badges || "").toLowerCase().includes(q);
    });
    if (!filtered.length) {
      list.innerHTML = `<div class="info-strip">${state.takes.length ? "No takes match your filter." : "No saved takes yet. Load a <strong>Single Video</strong> or build a <strong>Multi-Cam</strong> take."}</div>`;
      return;
    }
    for (const t of filtered) {
      const card = document.createElement("div");
      card.className = "take-card" + (state.take && state.take.clip_name === t.clip_name ? " selected" : "");
      const thumbSrc = t.video_path
        ? `/api/thumb?path=${encodeURIComponent(t.video_path)}`
        : (t.overlay_mp4 ? `/api/thumb?path=${encodeURIComponent(t.overlay_mp4)}` : "");
      const badges = [];
      if (t.take_type === "multicam") {
        const nEn = (t.cameras || []).filter((c) => c.enabled !== false).length;
        badges.push(`<span class="mini-badge multi">${nEn}CAM</span>`);
      } else if (t.is_face_only && !t.has_body) {
        badges.push(`<span class="mini-badge face">FACE ONLY</span>`);
      }
      if (t.has_body) badges.push(`<span class="mini-badge body">BODY</span>`);
      if (t.has_face) {
        const fl = t.has_hybrid_tracks ? "HMC+AUD" : "FACE";
        if (!(t.is_face_only && !t.has_body && fl === "FACE")) {
          badges.push(`<span class="mini-badge face">${fl}</span>`);
        }
      }
      if (t.has_bvh) badges.push(`<span class="mini-badge bvh">BVH</span>`);
      if (t.has_camera) badges.push(`<span class="mini-badge cam">CAM</span>`);
      if (!badges.length) badges.push(`<span class="mini-badge">RAW</span>`);
      const label = t.display_name || t.clip_name;

      card.innerHTML = `
        <img class="take-thumb" src="${thumbSrc}" onerror="this.style.opacity=0.2" alt="" />
        <div class="take-info">
          <div class="take-name" title="${label}">${label}</div>
          <div class="take-sub">${t.video_frames || 0}f · ${(t.video_fps || 24).toFixed(0)}fps · ${t.updated_at || ""}</div>
          <div class="badge-row">${badges.join("")}</div>
        </div>
        <div class="take-actions">
          <button class="take-act-btn open" title="Open take folder">📂</button>
          <button class="take-act-btn del" title="Delete take">✕</button>
        </div>
      `;
      card.querySelector(".take-act-btn.open").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await api("POST", `/api/takes/${encodeURIComponent(t.clip_name)}/open-folder`).catch(() => {});
      });
      card.querySelector(".take-act-btn.del").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!window.confirm(`Delete take "${label}" and its generated BVH/NPZ files?`)) return;
        try {
          await api("DELETE", `/api/takes/${encodeURIComponent(t.clip_name)}`);
          if (state.take && state.take.clip_name === t.clip_name) {
            state.take = null;
            state.skel3d = null;
            state.kp2d = null;
            state.faceHud = null;
            state.heatmap = [];
            state.totalFrames = 0;
            stage3d.setSkeleton(null);
            buildFaceHudDom();
            $("topTakeName").textContent = "No Take Loaded";
            $("topTakeMeta").textContent = "";
            $("videoEmpty").classList.remove("hidden");
            $("stage3dEmpty").classList.remove("hidden");
            drawTimeline();
          }
          await loadTakesList();
          toast(`Deleted ${label}`, "ok");
        } catch (err) {
          toast(err.message, "err");
        }
      });
      card.addEventListener("click", async () => {
        await activateTake(t, t.has_overlay ? "overlay" : (t.take_type === "multicam" ? "sync" : "source"));
        renderTakesList();
      });
      list.appendChild(card);
    }
  }

  // ---------------------------------------------------------------------------
  // Live Estimates & Slider Bindings
  // ---------------------------------------------------------------------------
  function updateEstimate() {
    const strip = $("gpuEstimateStrip");
    if (!state.take || state.totalFrames <= 0) {
      strip.textContent = "Load a video or Multi-Cam take to estimate CUDA capture time.";
      return;
    }
    const frames = Math.max(1, state.trimOut - state.trimIn + 1);
    const skip = parseInt($("rngCaptureSkip").value, 10) || 0;
    const eff = Math.max(1, Math.ceil(frames / (skip + 1)));
    const body = $("chkCapBody").checked;
    const refine = $("chkRefineHands").checked;
    const backend = $("selBackend").value;
    const preset = $("selSpeedPreset") ? $("selSpeedPreset").value : "quality";
    const hintEl = $("lblSpeedHint");
    if (hintEl) {
      hintEl.textContent = preset === "turbo"
        ? "320px backbone · max batch speed (~15+ fps body)"
        : preset === "fast"
          ? "384px backbone · ideal for 3–6 cam 3D merge (~11+ fps body)"
          : "Full 512px lossless · Native BF16 + FlashAttn-2 (~8 fps body / ~2.8 fps w/ hands)";
    }
    const nCams = (state.take.take_type === "multicam" && state.take.cameras)
      ? Math.max(1, state.take.cameras.filter((c) => c.enabled !== false).length)
      : 1;

    if (!body) {
      strip.textContent = `Face-only estimate: ~${Math.ceil(frames * 0.04)}s for ${frames} frames (${FACE_MODE_LABELS[$("selFaceMode").value] || "Face"}).`;
      return;
    }
    const presetSpf = preset === "turbo" ? 0.065 : (preset === "fast" ? 0.09 : 0.125);
    const secPerFrame = backend === "CPU" ? 18.0 : (refine ? presetSpf * 2.85 : presetSpf);
    // Single-load multi-cam worker loads checkpoint once (~19s)
    const est = Math.round(eff * nCams * secPerFrame + 19);
    const m = Math.floor(est / 60);
    const s = est % 60;
    const fpsEst = secPerFrame > 0 ? (1.0 / secPerFrame).toFixed(1) : "0";
    strip.textContent = `Est. time: ~${m}m ${String(s).padStart(2, "0")}s (${nCams} cam × ${eff}f @ ~${fpsEst} fps · single-load GPU)`;
  }

  const bindSlider = (id, lblId, fmt) => {
    const el = $(id);
    const lbl = $(lblId);
    const sync = () => { lbl.textContent = fmt(parseFloat(el.value)); };
    el.addEventListener("input", () => { sync(); updateEstimate(); });
    sync();
  };

  bindSlider("rngCaptureSkip", "lblCaptureSkip", (v) => v === 0 ? "0 (Every frame)" : `${v} (${v + 1}× faster)`);
  bindSlider("rngFootSens", "lblFootSens", (v) => v.toFixed(2));
  bindSlider("rngSmoothBody", "lblSmoothBody", (v) => `${v.toFixed(2)}s`);
  bindSlider("rngSmoothRoot", "lblSmoothRoot", (v) => `${v.toFixed(2)}s`);
  bindSlider("rngSmoothVert", "lblSmoothVert", (v) => `${v.toFixed(2)}s`);
  bindSlider("rngSmoothHead", "lblSmoothHead", (v) => `${v.toFixed(2)}s`);
  bindSlider("rngFingerBoost", "lblFingerBoost", (v) => `${v.toFixed(1)}×`);
  bindSlider("rngFaceBoost", "lblFaceBoost", (v) => `${v.toFixed(1)}×`);
  bindSlider("rngAudioMix", "lblAudioMix", (v) => `${Math.round(v * 100)}%`);
  bindSlider("rngVadThr", "lblVadThr", (v) => v.toFixed(2));

  $("chkCapBody").addEventListener("change", () => {
    if (!$("chkCapBody").checked && $("selFaceMode").value === "off") {
      $("selFaceMode").value = $("inHmcVideoPath").value.trim()
        ? (state.wav2arkitOk ? "hmc_hybrid" : "hmc_video")
        : "body_cams";
      $("selBvhMode").value = "face";
      syncFaceSectionVisibility();
      persistLiveFaceConfig(false);
    } else {
      syncCaptureModeUI();
      updateRoutingSummary();
      updateEstimate();
    }
  });
  ["chkRefineHands", "selBackend", "selSpeedPreset"].forEach((id) => $(id).addEventListener("change", updateEstimate));
  $("selFovMode").addEventListener("change", () => {
    $("focalRow").style.display = $("selFovMode").value === "MANUAL" ? "flex" : "none";
  });

  // ---------------------------------------------------------------------------
  // Pipeline Execution & Overnight Batch Queue
  // ---------------------------------------------------------------------------
  function readCapturePayload() {
    const faceMode = $("selFaceMode").value;
    return {
      capture_body: $("chkCapBody").checked,
      capture_face: faceMode !== "off",
      face_mode: faceMode,
      refine_hands: $("chkRefineHands").checked,
      make_overlay: $("chkMakeOverlay").checked,
      backend: $("selBackend").value,
      speed_preset: $("selSpeedPreset") ? $("selSpeedPreset").value : "quality",
      capture_skip: parseInt($("rngCaptureSkip").value, 10) || 0,
      fov_mode: $("selFovMode").value,
      focal_mm: parseFloat($("inFocalMm").value) || 35.0,
      multi_person: $("chkMultiPerson").checked,
      force_recapture: $("chkForceRecap").checked,
      low_memory: $("selResourceMode") ? $("selResourceMode").value === "low_memory" : false,
      resource_safety: $("chkResourceSafety") ? $("chkResourceSafety").checked : true,
      body_engine: $("selBodyEngine") ? $("selBodyEngine").value : "sam3d_fast",
      camera_motion: $("selCameraMotion") ? $("selCameraMotion").value : "static",
      temporal_strength: 0.65,
      tracker_mode: $("selTrackerEngine") ? $("selTrackerEngine").value : "yolo_auto",
      tracker_prompt: ($("inTrackerPrompt") && $("inTrackerPrompt").value.trim()) || "person",
    };
  }

  function readBvhPayload() {
    return {
      export_mode: $("selBvhMode").value,
      include_hands: $("chkBvhHands").checked,
      root_motion: $("chkBvhRoot").checked,
      rest_pose: $("selRestPose").value,
      smoothing_enabled: $("chkSmoothOn").checked,
      smooth_body: parseFloat($("rngSmoothBody").value),
      smooth_root: parseFloat($("rngSmoothRoot").value),
      smooth_vertical: parseFloat($("rngSmoothVert").value),
      smooth_head: parseFloat($("rngSmoothHead").value),
      smooth_face: 0.23,
      foot_lock: $("chkFootLock").checked,
      foot_pin: $("chkFootPin").checked,
      foot_sensitivity: parseFloat($("rngFootSens").value),
      admm_contacts: $("chkAdmmContacts") ? $("chkAdmmContacts").checked : true,
      contact_mode: $("selContactMode") ? $("selContactMode").value : "flat",
      body_grounding: $("chkBodyGround").checked,
      feet_define_floor: $("chkFeetFloor").checked,
      clean_tracking: $("chkCleanTrack").checked,
      hold_cropped_limbs: $("chkHoldCropped").checked,
      hand_solver: $("chkHandSolver").checked,
      finger_boost: parseFloat($("rngFingerBoost").value),
      face_boost: parseFloat($("rngFaceBoost").value),
    };
  }

  const CLEANUP_PRESETS = {
    balanced:   { foot_lock: true,  foot_pin: true,  foot_sens: 0.50, body_ground: false, smooth_on: true, smooth_body: 0.23, smooth_root: 0.27, smooth_vert: 0.08, smooth_head: 0.23, clean: false },
    dance:      { foot_lock: true,  foot_pin: true,  foot_sens: 0.40, body_ground: false, smooth_on: true, smooth_body: 0.12, smooth_root: 0.16, smooth_vert: 0.05, smooth_head: 0.14, clean: true  },
    cinematic:  { foot_lock: true,  foot_pin: true,  foot_sens: 0.65, body_ground: false, smooth_on: true, smooth_body: 0.34, smooth_root: 0.38, smooth_vert: 0.12, smooth_head: 0.32, clean: true  },
    acrobatics: { foot_lock: false, foot_pin: false, foot_sens: 0.35, body_ground: true,  smooth_on: true, smooth_body: 0.14, smooth_root: 0.18, smooth_vert: 0.04, smooth_head: 0.15, clean: true  },
  };

  function applyCleanupPreset(name) {
    const p = CLEANUP_PRESETS[name];
    if (!p) return;
    $("chkFootLock").checked = p.foot_lock;
    $("chkFootPin").checked = p.foot_pin;
    $("rngFootSens").value = p.foot_sens;
    $("chkBodyGround").checked = p.body_ground;
    $("chkSmoothOn").checked = p.smooth_on;
    $("rngSmoothBody").value = p.smooth_body;
    $("rngSmoothRoot").value = p.smooth_root;
    $("rngSmoothVert").value = p.smooth_vert;
    $("rngSmoothHead").value = p.smooth_head;
    $("chkCleanTrack").checked = p.clean;
    ["rngFootSens", "rngSmoothBody", "rngSmoothRoot", "rngSmoothVert", "rngSmoothHead"].forEach((id) => {
      $(id).dispatchEvent(new Event("input"));
    });
    document.querySelectorAll("#cleanupPresets .preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === name);
    });
    scheduleSaveSettings();
    toast(`Preset applied: ${name}`, "ok");
  }

  document.querySelectorAll("#cleanupPresets .preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyCleanupPreset(btn.dataset.preset));
  });

  function updateJobStepper(stageText) {
    const s = (stageText || "").toLowerCase();
    const order = ["analyze", "body", "merge", "face", "overlay", "bvh"];
    let curIdx = -1;
    if (s.includes("analyz") || s.includes("preview")) curIdx = 0;
    else if (s.includes("merge")) curIdx = 2;
    else if (s.includes("face") || s.includes("hybrid") || s.includes("wav2arkit")) curIdx = 3;
    else if (s.includes("overlay") || s.includes("multiview")) curIdx = 4;
    else if (s.includes("bvh")) curIdx = 5;
    else if (s.includes("body") || s.includes("capture") || s.includes("cam ")) curIdx = 1;
    document.querySelectorAll("#jobSteps .step-pill").forEach((el) => {
      const idx = order.indexOf(el.dataset.step);
      el.classList.remove("active", "done");
      if (curIdx >= 0) {
        if (idx === curIdx) el.classList.add("active");
        else if (idx < curIdx && curIdx > 0) el.classList.add("done");
      }
    });
  }

  function setRunningUI(running, stage = "", pct = 0, metrics = "") {
    state.running = running;
    $("jobBanner").classList.toggle("show", running);
    if (stage) {
      $("jobStage").textContent = stage;
      updateJobStepper(stage);
    }
    $("jobFill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
    if (metrics) $("jobMetrics").textContent = metrics;
    ["btnRunAnalyze", "btnRunFull", "btnRunCapOnly", "btnRebuildBvh"].forEach((id) => {
      $(id).disabled = running;
    });
    if (!running) syncCaptureModeUI();
  }

  $("btnRunAnalyze").addEventListener("click", async () => {
    if (!state.take) { toast("Open a video or Multi-Cam take first", "err"); return; }
    stopPlay();
    await persistTrim();
    const capBody = $("chkCapBody").checked;
    try {
      setRunningUI(
        true,
        capBody ? "Starting Fast Analyze (YOLO11)..." : "Starting Face-Only Analyze (MediaPipe)...",
        2,
        "2%"
      );
      await api("POST", "/api/jobs/analyze", {
        clip_name: state.take.clip_name,
        preview_step: parseInt($("inPreviewStep").value, 10) || 10,
        capture_body: capBody,
        include_face: !capBody || $("chkPreviewFace").checked,
        backend: $("selBackend").value,
      });
    } catch (err) {
      setRunningUI(false);
      toast(err.message, "err");
    }
  });

  async function triggerCapture(runBvhAfter) {
    if (!state.take) { toast("Open a video or Multi-Cam take first", "err"); return; }
    stopPlay();
    await persistTrim();
    await persistLiveFaceConfig(false);
    try {
      setRunningUI(true, "Launching Nova Cap CUDA Pipeline...", 1, "1%");
      await api("POST", "/api/jobs/capture", {
        clip_name: state.take.clip_name,
        ...readCapturePayload(),
        run_bvh_after: runBvhAfter,
        bvh: readBvhPayload(),
      });
    } catch (err) {
      setRunningUI(false);
      toast(err.message, "err");
    }
  }

  $("btnRunFull").addEventListener("click", () => triggerCapture(true));
  $("btnRunCapOnly").addEventListener("click", () => triggerCapture(false));

  $("btnAddToQueue").addEventListener("click", async () => {
    if (!state.take) { toast("Load a take first", "err"); return; }
    await persistTrim();
    await persistLiveFaceConfig(false);
    try {
      const res = await api("POST", "/api/queue/add", {
        clip_name: state.take.clip_name,
        capture: readCapturePayload(),
        bvh: readBvhPayload(),
        run_bvh_after: true,
      });
      renderQueue(res.queue);
      toast(`Queued "${state.take.display_name || state.take.clip_name}" for batch capture`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnRebuildBvh").addEventListener("click", async () => {
    if (!state.take) { toast("Load or capture a take first", "err"); return; }
    stopPlay();
    try {
      setRunningUI(true, "Generating BVH...", 5, "5%");
      await api("POST", "/api/jobs/bvh", {
        clip_name: state.take.clip_name,
        ...readBvhPayload(),
      });
    } catch (err) {
      setRunningUI(false);
      toast(err.message, "err");
    }
  });

  $("btnCancelJob").addEventListener("click", async () => {
    await api("POST", "/api/jobs/cancel").catch(() => {});
    toast("Cancelling active job...");
  });

  $("btnClearLog").addEventListener("click", () => {
    state.logs = [];
    $("consoleBox").textContent = "";
  });

  // Overnight Batch Queue UI
  async function refreshQueue() {
    try {
      const res = await api("GET", "/api/queue");
      renderQueue(res.queue);
    } catch {
      // ignore
    }
  }

  function renderQueue(snap) {
    if (!snap) return;
    state.queueSnap = snap;
    const pending = (snap.items || []).filter((i) => i.status === "pending" || i.status === "running").length;
    const badge = $("queueRailBadge");
    badge.style.display = pending > 0 ? "inline-flex" : "none";
    badge.textContent = String(pending);
    $("queueEstLabel").textContent = `~${snap.est_remaining_min || 0} min left`;
    $("btnQueueStart").disabled = snap.running || !snap.items.some((i) => i.status === "pending");
    $("btnQueueStop").disabled = !snap.running;

    const strip = $("queueStatusStrip");
    if (snap.running) {
      strip.className = "info-strip ok";
      strip.textContent = `Running overnight batch queue (${snap.done}/${snap.total} done) — Windows sleep prevented.`;
    } else if (snap.total > 0) {
      strip.className = "info-strip";
      strip.textContent = `${snap.total} take(s) in queue · ${snap.done} done · ${snap.failed} failed · Est. ~${snap.est_remaining_min} min.`;
    } else {
      strip.className = "info-strip";
      strip.textContent = "Queue multiple Single or Multi-Cam shots and run unattended — Windows idle sleep is prevented automatically.";
    }

    const host = $("queueList");
    host.innerHTML = "";
    if (!snap.items || !snap.items.length) {
      host.innerHTML = `<div class="info-strip">Queue is empty. Load a take and click <strong>+ Add to Queue</strong> in the Capture tab.</div>`;
      return;
    }
    for (const it of snap.items) {
      const el = document.createElement("div");
      el.className = `queue-card ${it.status}`;
      const pillCls = it.status === "done" ? "ok" : (it.status === "failed" ? "low" : (it.status === "running" ? "high" : ""));
      el.innerHTML = `
        <div class="queue-top">
          <span class="queue-name">${it.display_name}</span>
          <div style="display:flex; align-items:center; gap:5px;">
            <span class="sync-pill ${pillCls}">${it.status.toUpperCase()}</span>
            ${it.status !== "running" ? `<button class="take-act-btn del q-del" title="Remove">✕</button>` : ""}
          </div>
        </div>
        <div class="queue-sub">${it.camera_count} Cam · Face: ${FACE_MODE_LABELS[it.face_mode] || it.face_mode} · ~${it.est_minutes} min</div>
        ${it.message ? `<div class="queue-sub" style="color:var(--text);">${it.message}</div>` : ""}
      `;
      const delBtn = el.querySelector(".q-del");
      if (delBtn) {
        delBtn.addEventListener("click", async () => {
          const r = await api("DELETE", `/api/queue/${encodeURIComponent(it.item_id)}`).catch(() => null);
          if (r && r.queue) renderQueue(r.queue);
        });
      }
      host.appendChild(el);
    }
  }

  $("btnQueueStart").addEventListener("click", async () => {
    try {
      const r = await api("POST", "/api/queue/start");
      renderQueue(r.queue);
      setRunningUI(true, "Starting Overnight Batch Queue...", 1, "Queue");
      toast("Overnight batch queue started!", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });
  $("btnQueueStop").addEventListener("click", async () => {
    const r = await api("POST", "/api/queue/stop").catch(() => null);
    if (r && r.queue) renderQueue(r.queue);
    toast("Stopping batch queue...");
  });
  $("btnQueueClear").addEventListener("click", async () => {
    const r = await api("POST", "/api/queue/clear").catch(() => null);
    if (r && r.queue) renderQueue(r.queue);
  });

  // ---------------------------------------------------------------------------
  // Blender Bridge Live Polling & Push
  // ---------------------------------------------------------------------------
  async function pollBridge() {
    const port = parseInt($("inBridgePort").value, 10) || 19876;
    state.bridgePort = port;
    try {
      const res = await api("GET", `/api/bridge/status?port=${port}`);
      state.bridgeConnected = Boolean(res.connected);
      const pill = $("bridgePill");
      const box = $("bridgeStatusBox");
      if (res.connected) {
        const h = res.health || {};
        const s = res.scene || {};
        const blendName = h.blend_file ? h.blend_file.split(/[\\/]/).pop() : "Unsaved.blend";
        pill.classList.add("connected");
        $("bridgePillText").textContent = `Blender ${h.blender_version || "5.2"}`;
        box.className = "info-strip ok";
        box.innerHTML = `<strong>Connected</strong> · Blender ${h.blender_version_full || h.blender_version} · Bridge v${h.bridge_version || "1.2"}<br/>Project: ${blendName} · ${h.blendcap_enabled ? "BlendCap Ready" : "Standalone"}`;

        const rigSel = $("selBrTargetRig");
        const prevRig = rigSel.value;
        rigSel.innerHTML = `<option value="">(Keep Current)</option>`;
        for (const a of (s.armatures || [])) {
          const opt = document.createElement("option");
          opt.value = a.name;
          opt.textContent = `${a.name} (${a.bones} bones)`;
          rigSel.appendChild(opt);
        }
        if (prevRig && [...rigSel.options].some((o) => o.value === prevRig)) rigSel.value = prevRig;

        const sel = $("selBrMesh");
        const prev = sel.value;
        const meshes = s.shapekey_meshes || [];
        sel.innerHTML = `<option value="">(Active Mesh in Blender)</option>`;
        for (const m of meshes) {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = `${m.name} (${m.arkit_matches} ARKit keys)`;
          sel.appendChild(opt);
        }
        if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
        else if (meshes.length > 0 && meshes[0].arkit_matches > 0) sel.value = meshes[0].name;
      } else {
        pill.classList.remove("connected");
        $("bridgePillText").textContent = "Blender Offline";
        box.className = "info-strip";
        box.textContent = "Nova Cap Bridge offline — close Blender during heavy multi-cam capture to maximize 8 GB VRAM, then click Launch Blender to push your take.";
      }
    } catch {
      $("bridgePill").classList.remove("connected");
      $("bridgePillText").textContent = "Blender Offline";
    }
  }

  $("btnRefreshBridge").addEventListener("click", pollBridge);
  $("btnLaunchBlender").addEventListener("click", async () => {
    try {
      const res = await api("POST", "/api/bridge/launch");
      toast(res.message || "Launched Blender", "ok");
      setTimeout(pollBridge, 3500);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  async function pushToBlender(faceOnlyPush = false) {
    if (!state.take) { toast("Load or capture a take first", "err"); return; }
    const isFacePush = Boolean(faceOnlyPush || state.take.is_face_only);
    const btn = $("btnPushBlender");
    const btnFace = $("btnPushFaceOnly");
    const resBox = $("bridgePushResult");
    btn.disabled = true;
    if (btnFace) btnFace.disabled = true;
    btn.textContent = isFacePush ? "Sending Face Data to Blender..." : "Streaming to Blender...";
    resBox.style.display = "block";
    resBox.className = "info-strip";
    resBox.textContent = isFacePush
      ? "Sending Face Bones BVH & ARKit 52 blendshape data over 127.0.0.1..."
      : "Sending BVH, studio camera(s), and ARKit face data over 127.0.0.1...";
    try {
      const res = await api("POST", "/api/bridge/push", {
        clip_name: state.take.clip_name,
        port: parseInt($("inBridgePort").value, 10) || 19876,
        face_only_push: isFacePush,
        import_bvh: $("chkBrBvh").checked,
        armature_name: isFacePush && !state.take.is_face_only
          ? `${state.take.clip_name}_F`
          : $("inBrName").value.trim(),
        set_retarget_source: $("chkBrRetarget").checked,
        target_rig: $("selBrTargetRig").value,
        import_camera: isFacePush ? false : $("chkBrCam").checked,
        camera_view: $("selBrCamView").value || "a",
        show_camera_footage: $("chkBrCamBg").checked,
        import_overlay: $("chkBrOvl").checked,
        apply_face_shapekeys: isFacePush ? ($("chkBrFace").checked || !$("chkBrBvh").checked) : $("chkBrFace").checked,
        target_mesh: $("selBrMesh").value,
        face_boost: parseFloat($("rngFaceBoost").value) || 1.0,
        sync_scene: $("chkBrSyncFps").checked,
      });
      const parts = [];
      if (res.armature) parts.push(`Rig: ${res.armature}`);
      if (res.retarget_source_set) parts.push("Source Set");
      if (res.retarget_target_set) parts.push(`Target: ${res.retarget_target_set}`);
      if (res.cameras && res.cameras.length > 1) parts.push(`${res.cameras.length} Studio Cams`);
      else if (res.camera) parts.push(`Cam: ${res.camera}`);
      if (res.face_mesh) parts.push(`Face Keys: ${res.face_keys_matched} → ${res.face_mesh}`);
      if (res.overlay) parts.push("Overlay Loaded");
      const warnTxt = (res.warnings && res.warnings.length) ? ` (${res.warnings.join("; ")})` : "";
      resBox.className = "info-strip ok";
      resBox.textContent = "✓ Imported into Blender — " + (parts.join(" · ") || "Done") + warnTxt;
      toast(isFacePush ? "Face data sent to Blender!" : "Mocap take sent to Blender!", "ok");
    } catch (err) {
      resBox.className = "info-strip err";
      resBox.textContent = `✕ ${err.message}`;
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
      if (btnFace) btnFace.disabled = false;
      btn.textContent = (state.take && state.take.is_face_only)
        ? "🚀 Send Face Data to Blender"
        : "🚀 Send Mocap Data to Blender";
    }
  }

  $("btnPushBlender").addEventListener("click", () => pushToBlender(false));
  if ($("btnPushFaceOnly")) {
    $("btnPushFaceOnly").addEventListener("click", () => pushToBlender(true));
  }

  // ---------------------------------------------------------------------------
  // Phase 2: 60 fps Live Bone/Face TCP + UE5 UDP Stream & Pro FBX/CSV Exports
  // ---------------------------------------------------------------------------
  function pushLiveStreamFrame(frameIdx) {
    if (!state.liveStreaming) return;
    state.livePendingFrame = frameIdx;
    if (state.liveFrameInFlight) return;
    state.liveFrameInFlight = true;
    const sendNext = () => {
      const f = state.livePendingFrame;
      state.livePendingFrame = null;
      if (f === null || !state.liveStreaming) {
        state.liveFrameInFlight = false;
        return;
      }
      fetch("/api/stream/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame: f }),
      })
        .catch(() => {})
        .finally(() => {
          if (state.livePendingFrame !== null && state.liveStreaming) sendNext();
          else state.liveFrameInFlight = false;
        });
    };
    sendNext();
  }

  function updateLiveStreamUI(running, detail = "") {
    state.liveStreaming = Boolean(running);
    const badge = $("liveStreamBadge");
    const btn = $("btnToggleLiveStream");
    const bakeBtn = $("btnBakeLiveStream");
    const box = $("liveStreamStatusBox");
    if (badge) {
      badge.textContent = running ? "LIVE 60fps" : "Idle";
      badge.style.color = running ? "#10b981" : "var(--text-dim)";
    }
    if (btn) {
      btn.textContent = running ? "■ Stop Live Stream" : "⚡ Start 60fps Live Stream";
      btn.className = running ? "btn btn-danger btn-sm" : "btn btn-primary btn-sm";
    }
    if (bakeBtn) bakeBtn.disabled = !running;
    if (box && detail) {
      box.className = running ? "info-strip ok" : "info-strip";
      box.textContent = detail;
    }
  }

  if ($("btnToggleLiveStream")) {
    $("btnToggleLiveStream").addEventListener("click", async () => {
      if (state.liveStreaming) {
        try {
          await api("POST", "/api/stream/stop", {
            disconnect_blender: true,
            bridge_port: parseInt($("inBridgePort").value, 10) || 19876,
          });
          updateLiveStreamUI(false, "Live stream stopped.");
          toast("Live 60fps stream stopped", "ok");
        } catch (err) {
          toast(err.message, "err");
        }
        return;
      }
      if (!state.take) { toast("Load or capture a take first", "err"); return; }
      const tcpPort = parseInt($("inLiveTcpPort").value, 10) || 19888;
      const ue5On = Boolean($("chkLiveUe5Udp") && $("chkLiveUe5Udp").checked);
      const ue5Port = parseInt($("inUe5UdpPort").value, 10) || 11111;
      const startOff = state.take.start_frame || 0;
      const initFrame = Math.max(0, state.curFrame - startOff);
      try {
        const res = await api("POST", "/api/stream/start", {
          clip_name: state.take.clip_name,
          tcp_port: tcpPort,
          enable_tcp: true,
          auto_connect_blender: true,
          bridge_port: parseInt($("inBridgePort").value, 10) || 19876,
          target_mesh: $("selBrMesh").value || "",
          face_boost: parseFloat($("rngFaceBoost").value) || 1.0,
          enable_ue5_udp: ue5On,
          ue5_port: ue5Port,
          initial_frame: initFrame,
          face_only: Boolean(state.take.is_face_only),
        });
        const tcp = res.tcp || {};
        const parts = [`TCP 127.0.0.1:${tcp.port || tcpPort} (${tcp.n_bones || 0}b / ${tcp.n_arkit || 0} ARKit)`];
        if (res.blender_connected) parts.push("Blender Auto-Connected");
        else parts.push("Click Connect in Blender Bridge panel");
        if (ue5On) parts.push(`UE5 UDP :${ue5Port}`);
        updateLiveStreamUI(true, parts.join(" · "));
        toast("60fps Live Stream started!", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
  }

  if ($("btnBakeLiveStream")) {
    $("btnBakeLiveStream").addEventListener("click", async () => {
      try {
        await api("POST", "/api/stream/bake", {
          bridge_port: parseInt($("inBridgePort").value, 10) || 19876,
        });
        toast("Baking full take into Blender 5.2 Action!", "ok");
        if ($("liveStreamStatusBox")) {
          $("liveStreamStatusBox").className = "info-strip ok";
          $("liveStreamStatusBox").textContent = "✓ Full take streamed & baked to Blender 5.2 Slotted Action!";
        }
      } catch (err) {
        toast(err.message, "err");
      }
    });
  }

  if ($("btnExportFbx")) {
    $("btnExportFbx").addEventListener("click", async () => {
      if (!state.take) { toast("Load or capture a take first", "err"); return; }
      const btn = $("btnExportFbx");
      const outBox = $("exportProResult");
      const profile = $("selFbxProfile").value || "ue5_mannequin";
      const addTpose = Boolean($("chkFbxTpose") && $("chkFbxTpose").checked);
      btn.disabled = true;
      btn.textContent = "Exporting FBX…";
      outBox.style.display = "block";
      outBox.className = "info-strip";
      outBox.textContent = `Running headless Blender 5.2 FBX export (${profile})…`;
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/export-fbx`, {
          profile,
          add_tpose: addTpose,
          scale: 1.0,
          include_livelink_csv: Boolean(state.take.has_face && profile === "ue5_mannequin"),
          face_boost: parseFloat($("rngFaceBoost").value) || 1.0,
        });
        const fbx = res.fbx || {};
        const kb = Math.max(1, Math.round((fbx.size_bytes || 0) / 1024));
        const extra = res.livelink_csv && res.livelink_csv.ok ? ` + ${res.livelink_csv.filename}` : "";
        outBox.className = "info-strip ok";
        outBox.textContent = `✓ Exported ${fbx.filename} (${kb} KB · ${fbx.bones || 0} bones · ${fbx.frames || 0}f)${extra}`;
        toast(`FBX exported (${profile})!`, "ok");
      } catch (err) {
        outBox.className = "info-strip err";
        outBox.textContent = `✕ ${err.message}`;
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "📦 Export FBX";
      }
    });
  }

  if ($("btnExportLiveLinkCsv")) {
    $("btnExportLiveLinkCsv").addEventListener("click", async () => {
      if (!state.take) { toast("Load or capture a take first", "err"); return; }
      const btn = $("btnExportLiveLinkCsv");
      const outBox = $("exportProResult");
      btn.disabled = true;
      btn.textContent = "Exporting CSV…";
      outBox.style.display = "block";
      outBox.className = "info-strip";
      outBox.textContent = "Writing 61-channel UE5 MetaHuman Live Link Face CSV…";
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/export-livelink-csv`, {
          face_boost: parseFloat($("rngFaceBoost").value) || 1.0,
        });
        const c = res.csv || {};
        outBox.className = "info-strip ok";
        outBox.textContent = `✓ Exported ${c.filename} (${c.frames}f · ${c.matched_arkit}/52 ARKit + 9 head/eye channels @ ${c.fps}fps)`;
        toast("UE5 Live Link Face CSV exported!", "ok");
      } catch (err) {
        outBox.className = "info-strip err";
        outBox.textContent = `✕ ${err.message}`;
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "🎭 UE5 Face CSV";
      }
    });
  }

  // ---------------------------------------------------------------------------
  // SSE Live Telemetry (GPU + Progress + Queue + Logs)
  // ---------------------------------------------------------------------------
  function applyGpuStats(g) {
    if (!g || !g.available) {
      $("gpuLabel").textContent = "GPU: Offline";
      return;
    }
    $("gpuLabel").textContent = `${g.short_name} · ${g.vram_used_gb.toFixed(1)}/${g.vram_total_gb.toFixed(1)} GB · ${g.gpu_util_pct}% · ${g.temp_c}°C`;
    const fill = $("vramFill");
    fill.style.width = `${Math.round((g.vram_ratio || 0) * 100)}%`;
    fill.style.background = g.vram_ratio < 0.65 ? "#10b981" : (g.vram_ratio < 0.85 ? "#f59e0b" : "#f43f5e");
    $("gpuWarn").classList.toggle("show", !state.running && g.vram_used_gb >= 2.5);
  }

  function connectSSE() {
    const es = new EventSource("/api/events");
    es.addEventListener("snapshot", (ev) => {
      const d = JSON.parse(ev.data);
      if (d.gpu) applyGpuStats(d.gpu);
      if (d.queue) renderQueue(d.queue);
      if (d.logs && d.logs.length) {
        state.logs = d.logs;
        $("consoleBox").textContent = state.logs.join("\n");
      }
      if (d.progress && d.progress.running) {
        setRunningUI(true, `${d.progress.stage} — ${d.progress.detail}`, d.progress.pct, `${Math.round(d.progress.pct)}%`);
      }
    });
    es.addEventListener("gpu", (ev) => applyGpuStats(JSON.parse(ev.data)));
    es.addEventListener("queue", (ev) => renderQueue(JSON.parse(ev.data)));
    es.addEventListener("log", (ev) => appendLog(JSON.parse(ev.data).line));
    es.addEventListener("model_download", (ev) => onModelDownloadEvent(JSON.parse(ev.data)));
    es.addEventListener("progress", (ev) => {
      const p = JSON.parse(ev.data);
      const parts = [`${Math.round(p.pct)}%`];
      if (p.fps > 0) parts.push(`${p.fps.toFixed(2)} fps`);
      const eta = fmtEta(p.eta_sec);
      if (eta) parts.push(eta);
      setRunningUI(true, `${p.stage} — ${p.detail}`, p.pct, parts.join(" · "));
    });
    es.addEventListener("done", async (ev) => {
      const d = JSON.parse(ev.data);
      setRunningUI(Boolean(state.queueSnap && state.queueSnap.running));
      toast(d.message, d.ok ? "ok" : "err");
      if (d.take) {
        // NEVER jump to an old stale overlay/preview video when capture failed!
        const pref = d.ok
          ? (d.take.has_overlay ? "overlay" : (d.take.has_preview ? "preview" : "source"))
          : "source";
        await activateTake(d.take, pref);
        await loadTakesList();
      }
    });
    es.onerror = () => {
      es.close();
      setTimeout(connectSSE, 2000);
    };
  }

  window.addEventListener("resize", () => {
    renderVideoCanvas();
    stage3d.render();
    drawTimeline();
  });

  // ---------------------------------------------------------------------------
  // Phase 3: AI Model Manager, Moving-Camera Solver & Temporal World Refiner
  // ---------------------------------------------------------------------------
  let _modelsInventory = null;

  function onModelDownloadEvent(snap) {
    if (!snap || !snap.key) return;
    if (_modelsInventory) {
      _modelsInventory.downloads = _modelsInventory.downloads || {};
      _modelsInventory.downloads[snap.key] = snap;
      renderModelsList();
    }
    if (snap.state === "done") {
      toast(`${snap.name || snap.key} downloaded & SHA-256 verified!`, "ok");
      loadModelsInventory();
    } else if (snap.state === "error") {
      toast(`${snap.name || snap.key} download failed: ${snap.error}`, "err");
    }
  }

  async function loadModelsInventory() {
    try {
      const res = await api("GET", "/api/models");
      _modelsInventory = res;
      renderModelsList();
    } catch (err) {
      if ($("modelsSummaryBadge")) $("modelsSummaryBadge").textContent = "Error";
      console.warn(err);
    }
  }

  function renderModelsList() {
    const inv = _modelsInventory;
    const host = $("modelsListContainer");
    if (!inv || !host) return;
    const badge = $("modelsSummaryBadge");
    if (badge) badge.textContent = `${inv.installed_count}/${inv.total_count} · ${inv.total_gb} GB`;
    const rd = inv.readiness || {};
    const strip = $("modelsReadinessStrip");
    if (strip) {
      const flags = [
        `SAM 3D: ${rd.sam3d_fast ? "READY" : "MISSING"}`,
        `Temporal Refiner: ${rd.sam3d_temporal ? "READY" : "MISSING"}`,
        `FlowHMR: ${rd.flowhmr ? "READY" : "Optional"}`,
        `VGGT-Ω OPT: ${rd.vggt_omega_opt ? "READY" : "VO Fallback"}`,
        `RIFE 4.9: ${rd.rife49 ? "READY" : "DIS Fallback"}`,
      ];
      strip.textContent = flags.join(" · ");
    }

    const downloads = inv.downloads || {};
    const catLabels = {
      core: "Core Bundled",
      temporal_body: "FlowHMR Temporal Body",
      camera: "Moving & Multi-Cam",
      vfi: "Frame Upsampling",
      tracker: "Person Tracker",
    };
    host.innerHTML = "";
    for (const m of (inv.models || [])) {
      const dl = downloads[m.key];
      const isDl = dl && dl.state === "downloading";
      const card = document.createElement("div");
      card.className = "card";
      card.style.padding = "8px 10px";
      const statusCol = m.installed ? "#10b981" : (isDl ? "#38bdf8" : "#94a3b8");
      const statusTxt = isDl
        ? `Downloading ${Math.round(dl.pct || 0)}%`
        : (m.installed ? `${m.size_mb >= 1024 ? (m.size_mb / 1024).toFixed(2) + " GB" : m.size_mb + " MB"}${m.sha_verified ? " ✓" : ""}` : `Missing (~${m.min_mb >= 1024 ? (m.min_mb / 1024).toFixed(1) + " GB" : Math.round(m.min_mb) + " MB"})`);

      const top = document.createElement("div");
      top.className = "card-title";
      top.style.marginBottom = "3px";
      top.innerHTML = `<span style="font-size:12px;">${m.name}</span><span style="color:${statusCol}; font-size:11px;">${statusTxt}</span>`;
      card.appendChild(top);

      const meta = document.createElement("div");
      meta.style.cssText = "font-size:11px; color:var(--text-dim); margin-bottom:6px; line-height:1.35;";
      meta.textContent = `${catLabels[m.category] || m.category} · ${m.license} — ${m.description}`;
      card.appendChild(meta);

      const actions = document.createElement("div");
      actions.style.cssText = "display:flex; gap:5px; flex-wrap:wrap;";

      if (isDl) {
        const btnC = document.createElement("button");
        btnC.className = "btn btn-danger btn-sm";
        btnC.textContent = "Cancel";
        btnC.addEventListener("click", async () => {
          await api("POST", `/api/models/${encodeURIComponent(m.key)}/cancel`).catch(() => {});
          loadModelsInventory();
        });
        actions.appendChild(btnC);
      } else {
        if (!m.installed && m.can_download) {
          const btnD = document.createElement("button");
          btnD.className = "btn btn-primary btn-sm";
          btnD.textContent = "⬇ Download";
          btnD.addEventListener("click", async () => {
            try {
              await api("POST", `/api/models/${encodeURIComponent(m.key)}/download`, { hf_token: "" });
              toast(`Downloading ${m.name}…`, "ok");
              loadModelsInventory();
            } catch (err) { toast(err.message, "err"); }
          });
          actions.appendChild(btnD);
        }
        if (!m.installed) {
          const btnI = document.createElement("button");
          btnI.className = "btn btn-sm";
          btnI.textContent = "📂 Import File…";
          btnI.title = m.import_hint || "Import local downloaded checkpoint";
          btnI.addEventListener("click", async () => {
            try {
              const dlg = await api("POST", "/api/dialog/open-model-file");
              if (!dlg.path) return;
              await api("POST", `/api/models/${encodeURIComponent(m.key)}/import`, {
                source_path: dlg.path,
                use_hardlink: true,
                verify_sha: true,
              });
              toast(`Imported ${m.name}!`, "ok");
              loadModelsInventory();
            } catch (err) { toast(err.message, "err"); }
          });
          actions.appendChild(btnI);
        }
        if (m.installed) {
          const btnV = document.createElement("button");
          btnV.className = "btn btn-sm";
          btnV.textContent = "✓ Verify";
          btnV.addEventListener("click", async () => {
            btnV.disabled = true;
            btnV.textContent = "Checking…";
            try {
              await api("POST", `/api/models/${encodeURIComponent(m.key)}/verify`);
              toast(`${m.name} SHA-256 OK!`, "ok");
              loadModelsInventory();
            } catch (err) { toast(err.message, "err"); }
            finally { btnV.disabled = false; btnV.textContent = "✓ Verify"; }
          });
          actions.appendChild(btnV);
          if (m.deletable) {
            const btnDel = document.createElement("button");
            btnDel.className = "btn btn-danger btn-sm";
            btnDel.textContent = "Remove";
            btnDel.addEventListener("click", async () => {
              try {
                await api("DELETE", `/api/models/${encodeURIComponent(m.key)}`);
                toast(`Removed ${m.name}`, "ok");
                loadModelsInventory();
              } catch (err) { toast(err.message, "err"); }
            });
            actions.appendChild(btnDel);
          }
        }
      }
      card.appendChild(actions);
      host.appendChild(card);
    }
  }

  if ($("btnRefreshModels")) $("btnRefreshModels").addEventListener("click", loadModelsInventory);

  if ($("btnSolveCameraNow")) {
    $("btnSolveCameraNow").addEventListener("click", async () => {
      if (!state.take) { toast("Load a take first", "err"); return; }
      const btn = $("btnSolveCameraNow");
      const mode = ($("selCameraMotion") && $("selCameraMotion").value !== "static")
        ? $("selCameraMotion").value
        : "visual_odometry";
      btn.disabled = true;
      btn.textContent = "Solving Cam…";
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/solve-camera`, {
          mode,
          apply_to_mhr: true,
        });
        const c = res.camera || {};
        toast(`Camera solved (${c.mode} · max rot ${c.max_rotation_deg || 0}°) — rebuild BVH to apply`, "ok");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "🎥 Stabilize Cam";
      }
    });
  }

  if ($("btnTemporalRefineNow")) {
    $("btnTemporalRefineNow").addEventListener("click", async () => {
      if (!state.take) { toast("Load a take first", "err"); return; }
      const btn = $("btnTemporalRefineNow");
      const camMode = $("selCameraMotion") ? $("selCameraMotion").value : "static";
      btn.disabled = true;
      btn.textContent = "Refining…";
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/temporal-refine`, {
          strength: 0.65,
          camera_mode: camMode,
          remove_depth_pump: true,
          force: true,
        });
        const r = res.refine || {};
        toast(`Temporal refined: jitter -${r.jitter_reduction_pct || 0}%, depth pump -${r.depth_pump_reduction_pct || 0}%!`, "ok");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "✨ Temporal Refine";
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Phase 4: Interactive Click-to-Track & SAM 3.1 Target Person Lock
  // ---------------------------------------------------------------------------
  async function loadTakeTracking(clipName) {
    state.targetClicks = [];
    state.trackPreview = null;
    try {
      const res = await api("GET", `/api/takes/${encodeURIComponent(clipName)}/tracking`);
      if (!state.take || state.take.clip_name !== clipName) return;
      state.trackingData = res.available ? res : null;
      const strip = $("trackerStatusStrip");
      if (strip) {
        if (res.available) {
          strip.className = "info-strip ok";
          strip.textContent = `🔒 Actor locked (${res.valid_frames}/${res.frames}f · ${res.valid_pct}% via ${res.engine}). Body capture will follow this actor.`;
        } else {
          strip.className = "info-strip";
          strip.textContent = "Default YOLO11 auto-select. Click 🎯 Click Actor to lock onto a specific performer in crowds.";
        }
      }
      renderVideoCanvas();
    } catch (_) {
      state.trackingData = null;
    }
  }

  function setPickTargetMode(on) {
    state.pickTargetMode = Boolean(on);
    const btn = $("btnPickTargetClick");
    if (btn) {
      btn.className = state.pickTargetMode ? "btn btn-success btn-sm" : "btn btn-sm";
      btn.textContent = state.pickTargetMode ? "🎯 Picking (Click Video…)" : "🎯 Click Actor";
    }
    videoCanvas.style.cursor = state.pickTargetMode ? "crosshair" : "default";
  }

  if ($("btnPickTargetClick")) {
    $("btnPickTargetClick").addEventListener("click", () => {
      if (!state.take) { toast("Open a video first", "err"); return; }
      setPickTargetMode(!state.pickTargetMode);
      if (state.pickTargetMode) {
        setVideoTrack("source");
        toast("Left-click your performer on the 2D video (Right-click to exclude)", "ok");
      }
    });
  }

  if ($("btnRunPersonTrack")) {
    $("btnRunPersonTrack").addEventListener("click", async () => {
      if (!state.take) { toast("Open a video first", "err"); return; }
      const btn = $("btnRunPersonTrack");
      const selEng = $("selTrackerEngine") ? $("selTrackerEngine").value : "click_reid";
      const engine = selEng === "yolo_auto" ? "click_reid" : selEng;
      const promptTxt = ($("inTrackerPrompt") && $("inTrackerPrompt").value.trim()) || "person";
      btn.disabled = true;
      btn.textContent = "Tracking…";
      setPickTargetMode(false);
      try {
        const res = await api("POST", `/api/takes/${encodeURIComponent(state.take.clip_name)}/track-person`, {
          engine,
          text_prompt: promptTxt,
          clicks: state.targetClicks,
        });
        state.trackingData = res;
        state.trackPreview = null;
        if ($("trackerStatusStrip")) {
          $("trackerStatusStrip").className = "info-strip ok";
          $("trackerStatusStrip").textContent = `🔒 Locked ${res.valid_frames}/${res.frames}f (${res.valid_pct}% via ${res.engine}) — ready for GPU capture!`;
        }
        renderVideoCanvas();
        toast(`Actor locked across ${res.valid_frames} frames!`, "ok");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "🔒 Track Clip";
      }
    });
  }

  if ($("btnClearPersonTrack")) {
    $("btnClearPersonTrack").addEventListener("click", async () => {
      setPickTargetMode(false);
      state.targetClicks = [];
      state.trackPreview = null;
      state.trackingData = null;
      if (state.take) {
        await api("DELETE", `/api/takes/${encodeURIComponent(state.take.clip_name)}/tracking`).catch(() => {});
      }
      if ($("trackerStatusStrip")) {
        $("trackerStatusStrip").className = "info-strip";
        $("trackerStatusStrip").textContent = "Actor lock cleared. Using default YOLO11 auto-select.";
      }
      renderVideoCanvas();
      toast("Cleared actor lock", "ok");
    });
  }

  // ---------------------------------------------------------------------------
  // Persistent User Settings (/api/settings)
  // ---------------------------------------------------------------------------
  const PERSIST_IDS = [
    "inPreviewStep", "chkPreviewFace", "chkCapBody", "chkCapFace",
    "chkRefineHands", "chkMakeOverlay", "chkMultiPerson", "selBackend", "selSpeedPreset",
    "rngCaptureSkip", "selFovMode", "inFocalMm", "selResourceMode", "chkResourceSafety",
    "selBodyEngine", "selCameraMotion", "selTrackerEngine", "inTrackerPrompt",
    "selBvhMode", "selRestPose", "chkBvhHands", "chkBvhRoot", "chkFootLock",
    "chkAdmmContacts", "selContactMode", "chkFootPin", "rngFootSens",
    "chkBodyGround", "chkFeetFloor", "chkSmoothOn", "rngSmoothBody",
    "rngSmoothRoot", "rngSmoothVert", "rngSmoothHead", "chkCleanTrack",
    "chkHoldCropped", "chkHandSolver", "rngFingerBoost", "rngFaceBoost",
    "inBridgePort", "chkBrBvh", "chkBrRetarget", "chkBrCam", "chkBrCamBg",
    "chkBrOvl", "chkBrSyncFps", "chkBrFace",
    "inLiveTcpPort", "inUe5UdpPort", "chkLiveUe5Udp", "selFbxProfile", "chkFbxTpose",
  ];
  let _saveTimer = null;

  function scheduleSaveSettings() {
    clearTimeout(_saveTimer);
    _saveTimer = setTimeout(() => {
      const out = {};
      for (const id of PERSIST_IDS) {
        const el = $(id);
        if (!el) continue;
        out[id] = el.type === "checkbox" ? el.checked : el.value;
      }
      api("POST", "/api/settings", { settings: out }).catch(() => {});
    }, 450);
  }

  async function loadSavedSettings() {
    try {
      const res = await api("GET", "/api/settings");
      const cfg = res.settings || {};
      for (const id of PERSIST_IDS) {
        if (!(id in cfg)) continue;
        const el = $(id);
        if (!el) continue;
        if (el.type === "checkbox") el.checked = Boolean(cfg[id]);
        else el.value = cfg[id];
        if (el.type === "range") el.dispatchEvent(new Event("input"));
      }
      $("focalRow").style.display = $("selFovMode").value === "MANUAL" ? "flex" : "none";
    } catch {
      // fresh install
    }
    for (const id of PERSIST_IDS) {
      const el = $(id);
      if (el) el.addEventListener("change", scheduleSaveSettings);
    }
  }

  async function init() {
    await loadSavedSettings();
    await loadRigPresets();
    try {
      const h = await api("GET", "/api/health");
      state.wav2arkitOk = Boolean(h.wav2arkit && h.wav2arkit.available);
      const wb = $("wav2arkitBadge");
      wb.textContent = state.wav2arkitOk ? "wav2arkit READY" : "wav2arkit OFF";
      wb.className = "mini-badge " + (state.wav2arkitOk ? "ok" : "warn");
      if (h.queue) renderQueue(h.queue);
    } catch {
      // ignore
    }

    const params = new URLSearchParams(window.location.search);
    const qaSnap = params.has("qa_snap");
    const initPanel = params.get("panel");
    if (qaSnap) {
      api("GET", "/api/gpu").then(applyGpuStats).catch(() => {});
    } else {
      connectSSE();
      setInterval(pollBridge, 4500);
    }
    await pollBridge();
    await loadTakesList();
    if (state.takes.length > 0) {
      const t0 = state.takes[0];
      const pref = t0.take_type === "multicam" ? "sync" : "source";
      await activateTake(t0, pref);
    } else {
      syncFaceSectionVisibility();
    }
    if (initPanel && PANEL_TITLES[initPanel]) {
      switchPanel(initPanel);
    }
    drawTimeline();
    stage3d.render();
  }

  init();
})();
