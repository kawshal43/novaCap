/**
 * Rokoko-style interactive 3D Mocap Stage (Zero-VRAM Canvas 3D Projection).
 * Supports Orbit (LMB drag), Pan (RMB or Shift+LMB drag), Zoom (wheel),
 * Follow-Root camera, ground shadow projection, and foot-contact ring pulse.
 */
class RokokoStage3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");

    // Camera spherical orbit state
    this.yaw = 0.42;        // radians around Y
    this.pitch = 0.24;      // elevation radians
    this.distance = 3.6;    // meters
    this.target = [0, 0.92, 0];

    this.followRoot = true;
    this.showHands = true;
    this.showShadow = true;

    this.skel = null;       // {source, fps, total_frames, stride, hip_index, joints, edges, positions}
    this.frameIndex = 0;

    // Mouse interaction
    this._dragMode = null;
    this._lastX = 0;
    this._lastY = 0;

    this._bindEvents();
    this.resize();
    this.render();
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("mousedown", (e) => {
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this._dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    });
    window.addEventListener("mousemove", (e) => {
      if (!this._dragMode) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      if (this._dragMode === "orbit") {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.25, Math.min(1.42, this.pitch + dy * 0.007));
      } else {
        const panScale = this.distance * 0.0018;
        const cosY = Math.cos(this.yaw);
        const sinY = Math.sin(this.yaw);
        this.target[0] -= dx * panScale * cosY;
        this.target[2] += dx * panScale * sinY;
        this.target[1] += dy * panScale;
        this.followRoot = false;
      }
      this.render();
    });
    window.addEventListener("mouseup", () => {
      this._dragMode = null;
    });
    c.addEventListener("dblclick", () => this.setPreset("persp"));
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.1 : 0.91;
      this.distance = Math.max(1.0, Math.min(14.0, this.distance * factor));
      this.render();
    }, { passive: false });
  }

  setPreset(preset) {
    if (preset === "front") {
      this.yaw = 0.0;
      this.pitch = 0.12;
      this.distance = 3.5;
    } else if (preset === "side") {
      this.yaw = Math.PI * 0.5;
      this.pitch = 0.14;
      this.distance = 3.5;
    } else if (preset === "top") {
      this.yaw = 0.0;
      this.pitch = 1.38;
      this.distance = 4.6;
    } else {
      this.yaw = 0.42;
      this.pitch = 0.24;
      this.distance = 3.6;
      this.followRoot = true;
    }
    this.render();
  }

  setSkeleton(skel) {
    this.skel = skel;
    this.frameIndex = 0;
    this.followRoot = true;
    // Auto-frame: close-up zoom for face-only rigs, studio distance for full body
    if (skel && skel.positions && skel.positions.length > 0) {
      const f0 = skel.positions[0];
      let minY = Infinity, maxY = -Infinity;
      for (const p of f0) {
        if (p[1] < minY) minY = p[1];
        if (p[1] > maxY) maxY = p[1];
      }
      const spanY = maxY - minY;
      if (spanY > 0 && spanY < 0.65) {
        this.distance = 1.1;
        this.yaw = 0.25;
        this.pitch = 0.12;
      } else {
        this.distance = 3.6;
        this.yaw = 0.42;
        this.pitch = 0.24;
      }
    }
    this.render();
  }

  setFrame(videoFrame, startFrame = 0) {
    this.frameIndex = Math.max(0, videoFrame - startFrame);
    this.render();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
    }
    this._w = w;
    this._h = h;
    this._dpr = dpr;
  }

  _cameraBasis(target) {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);

    const camPos = [
      target[0] + this.distance * cp * sy,
      target[1] + this.distance * sp,
      target[2] + this.distance * cp * cy,
    ];

    // Forward vector (camera -> target)
    let fx = target[0] - camPos[0];
    let fy = target[1] - camPos[1];
    let fz = target[2] - camPos[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    // Right = normalize(cross(forward, worldUp(0,1,0)))
    let rx = -fz;
    let ry = 0;
    let rz = fx;
    const rl = Math.hypot(rx, ry, rz) || 1;
    rx /= rl; ry /= rl; rz /= rl;

    // Up = cross(right, forward)
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    return { camPos, f: [fx, fy, fz], r: [rx, ry, rz], u: [ux, uy, uz] };
  }

  _project(pt, cam, fovPx, cx, cy) {
    const dx = pt[0] - cam.camPos[0];
    const dy = pt[1] - cam.camPos[1];
    const dz = pt[2] - cam.camPos[2];
    const z = dx * cam.f[0] + dy * cam.f[1] + dz * cam.f[2];
    if (z <= 0.12) return null;
    const x = dx * cam.r[0] + dy * cam.r[1] + dz * cam.r[2];
    const y = dx * cam.u[0] + dy * cam.u[1] + dz * cam.u[2];
    const s = fovPx / z;
    return { x: cx + x * s, y: cy - y * s, z, s };
  }

  render() {
    this.resize();
    const ctx = this.ctx;
    const w = this._w;
    const h = this._h;
    if (!ctx || w < 20 || h < 20) return;

    ctx.save();
    ctx.scale(this._dpr, this._dpr);

    // Obsidian Rokoko studio radial backdrop
    const grad = ctx.createRadialGradient(w * 0.5, h * 0.42, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
    grad.addColorStop(0, "#121724");
    grad.addColorStop(0.55, "#0b0e16");
    grad.addColorStop(1, "#06080d");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Resolve active frame's joint array
    let pts = null;
    if (this.skel && this.skel.positions && this.skel.positions.length > 0) {
      const stride = Math.max(1, this.skel.stride || 1);
      const idx = Math.max(0, Math.min(Math.floor(this.frameIndex / stride), this.skel.positions.length - 1));
      pts = this.skel.positions[idx];
      if (this.followRoot && pts[this.skel.hip_index]) {
        const hp = pts[this.skel.hip_index];
        this.target = [hp[0], Math.max(0.65, hp[1] * 0.92), hp[2]];
      }
    }

    const cam = this._cameraBasis(this.target);
    const fovPx = Math.min(w, h) * 0.96;
    const cx = w * 0.5;
    const cy = h * 0.53;

    // 1. Studio Floor Grid centered near target X/Z
    const gx0 = Math.floor(this.target[0]);
    const gz0 = Math.floor(this.target[2]);
    const half = 4;
    const step = 0.5;
    for (let x = gx0 - half; x <= gx0 + half + 0.001; x += step) {
      const a = this._project([x, 0, gz0 - half], cam, fovPx, cx, cy);
      const b = this._project([x, 0, gz0 + half], cam, fovPx, cx, cy);
      if (!a || !b) continue;
      const isAxis = Math.abs(x) < 0.01;
      const isMajor = Math.abs(x - Math.round(x)) < 0.01;
      ctx.strokeStyle = isAxis ? "rgba(56, 189, 248, 0.35)" : (isMajor ? "rgba(148, 163, 184, 0.16)" : "rgba(148, 163, 184, 0.065)");
      ctx.lineWidth = isAxis ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    for (let z = gz0 - half; z <= gz0 + half + 0.001; z += step) {
      const a = this._project([gx0 - half, 0, z], cam, fovPx, cx, cy);
      const b = this._project([gx0 + half, 0, z], cam, fovPx, cx, cy);
      if (!a || !b) continue;
      const isAxis = Math.abs(z) < 0.01;
      const isMajor = Math.abs(z - Math.round(z)) < 0.01;
      ctx.strokeStyle = isAxis ? "rgba(244, 63, 94, 0.35)" : (isMajor ? "rgba(148, 163, 184, 0.16)" : "rgba(148, 163, 184, 0.065)");
      ctx.lineWidth = isAxis ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    if (!pts) {
      this._drawAxisGizmo(ctx, cam, 36, h - 76);
      ctx.restore();
      return;
    }

    const joints = this.skel.joints;
    const edges = this.skel.edges;
    const proj = pts.map((p) => this._project(p, cam, fovPx, cx, cy));

    // 2. Ground Shadow Silhouette on Y = 0
    if (this.showShadow) {
      ctx.lineCap = "round";
      ctx.strokeStyle = "rgba(0, 0, 0, 0.42)";
      for (const [pIdx, cIdx, grp] of edges) {
        if (!this.showHands && (grp === "LH" || grp === "RH" || grp === "H")) continue;
        const pa = this._project([pts[pIdx][0], 0.002, pts[pIdx][2]], cam, fovPx, cx, cy);
        const pb = this._project([pts[cIdx][0], 0.002, pts[cIdx][2]], cam, fovPx, cx, cy);
        if (!pa || !pb) continue;
        ctx.lineWidth = (grp === "LH" || grp === "RH") ? 1.5 : 4.2;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
    }

    // 3. Foot Contact Rings (Rokoko-style grounded foot indicators)
    for (let i = 0; i < joints.length; i++) {
      const nm = joints[i].name.toLowerCase();
      if ((nm.includes("foot") || nm.includes("toe") || nm.includes("ankle")) && !nm.endsWith("_end")) {
        const y = pts[i][1];
        if (y >= -0.04 && y <= 0.095) {
          const ringCenter = this._project([pts[i][0], 0.003, pts[i][2]], cam, fovPx, cx, cy);
          if (ringCenter) {
            const rad = Math.max(5, Math.min(20, 0.08 * ringCenter.s));
            ctx.strokeStyle = "rgba(16, 185, 129, 0.72)";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.ellipse(ringCenter.x, ringCenter.y, rad, rad * 0.48, 0, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
      }
    }

    // 4. Depth-sorted Bones
    const colorMap = {
      L: "#38bdf8",
      R: "#a855f7",
      C: "#e2e8f0",
      LH: "#2dd4bf",
      RH: "#c084fc",
      H: "#94a3b8",
    };

    const drawEdges = [];
    let headIdx = -1;
    let headEndIdx = -1;
    for (let i = 0; i < joints.length; i++) {
      const ln = joints[i].name.toLowerCase();
      if (ln === "head") headIdx = i;
      else if (ln === "head_end") headEndIdx = i;
    }

    for (const [pIdx, cIdx, grp] of edges) {
      if (!this.showHands && (grp === "LH" || grp === "RH" || grp === "H")) continue;
      // Render stylized head halo instead of an internal Head -> Head_End stick
      if (pIdx === headIdx && cIdx === headEndIdx) continue;
      const a = proj[pIdx];
      const b = proj[cIdx];
      if (!a || !b) continue;
      drawEdges.push({ a, b, grp, z: (a.z + b.z) * 0.5 });
    }
    drawEdges.sort((u, v) => v.z - u.z);

    ctx.lineCap = "round";
    for (const e of drawEdges) {
      const isHand = e.grp === "LH" || e.grp === "RH" || e.grp === "H";
      const baseW = isHand ? 2.1 : 5.4;
      const lw = Math.max(1.2, Math.min(10, baseW * (3.2 / e.z)));
      const col = colorMap[e.grp] || "#cbd5e1";

      // Subtle outer glow
      ctx.strokeStyle = col;
      ctx.globalAlpha = isHand ? 0.82 : 0.94;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(e.a.x, e.a.y);
      ctx.lineTo(e.b.x, e.b.y);
      ctx.stroke();

      // Inner bright core on major limbs
      if (!isHand) {
        ctx.strokeStyle = "rgba(255,255,255,0.45)";
        ctx.lineWidth = Math.max(1, lw * 0.28);
        ctx.beginPath();
        ctx.moveTo(e.a.x, e.a.y);
        ctx.lineTo(e.b.x, e.b.y);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1.0;

    // 5. Depth-sorted Joint Spheres + Head Halo
    const drawJoints = [];
    for (let i = 0; i < joints.length; i++) {
      const j = joints[i];
      if (!this.showHands && (j.group === "LH" || j.group === "RH" || j.group === "H")) continue;
      const ln = j.name.toLowerCase();
      if (ln === "root" || ln === "head_end") continue;
      const p = proj[i];
      if (!p) continue;
      drawJoints.push({ i, j, p });
    }
    drawJoints.sort((u, v) => v.p.z - u.p.z);

    for (const { i, j, p } of drawJoints) {
      const nm = j.name.toLowerCase();
      const isHand = j.group === "LH" || j.group === "RH" || j.group === "H";
      const isHead = nm === "head";
      const col = colorMap[j.group] || "#e2e8f0";
      if (isHead) {
        let hx = p.x;
        let hy = p.y;
        let r = Math.max(8, Math.min(26, 0.105 * p.s));
        if (headEndIdx >= 0 && proj[headEndIdx]) {
          const pe = proj[headEndIdx];
          hx = (p.x + pe.x) * 0.5;
          hy = (p.y + pe.y) * 0.5;
          const dist = Math.hypot(pe.x - p.x, pe.y - p.y);
          r = Math.max(8, Math.min(28, dist * 0.52));
        } else {
          hy = p.y - r * 0.4;
        }
        const hGrad = ctx.createRadialGradient(hx - r * 0.3, hy - r * 0.3, 1, hx, hy, r);
        hGrad.addColorStop(0, "rgba(255, 255, 255, 0.32)");
        hGrad.addColorStop(1, "rgba(148, 163, 184, 0.10)");
        ctx.fillStyle = hGrad;
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(hx, hy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        const r = Math.max(1.5, Math.min(6, (isHand ? 1.8 : 3.7) * (3.2 / p.z)));
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    this._drawAxisGizmo(ctx, cam, 36, h - 76);
    ctx.restore();
  }

  _drawAxisGizmo(ctx, cam, gx, gy) {
    const len = 22;
    const axes = [
      { v: [1, 0, 0], label: "X", col: "#f43f5e" },
      { v: [0, 1, 0], label: "Y", col: "#10b981" },
      { v: [0, 0, 1], label: "Z", col: "#38bdf8" },
    ];
    // Sort back-to-front by camera forward projection
    const projected = axes.map((a) => {
      const px = a.v[0] * cam.r[0] + a.v[1] * cam.r[1] + a.v[2] * cam.r[2];
      const py = a.v[0] * cam.u[0] + a.v[1] * cam.u[1] + a.v[2] * cam.u[2];
      const pz = a.v[0] * cam.f[0] + a.v[1] * cam.f[1] + a.v[2] * cam.f[2];
      return { ...a, x: gx + px * len, y: gy - py * len, z: pz };
    });
    projected.sort((a, b) => b.z - a.z);

    ctx.fillStyle = "rgba(12, 15, 22, 0.72)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(gx, gy, len + 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.lineCap = "round";
    ctx.font = "bold 9px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const a of projected) {
      ctx.strokeStyle = a.col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(a.x, a.y);
      ctx.stroke();
      ctx.fillStyle = a.col;
      ctx.beginPath();
      ctx.arc(a.x, a.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
      const lx = gx + (a.x - gx) * 1.28;
      const ly = gy + (a.y - gy) * 1.28;
      ctx.fillText(a.label, lx, ly);
    }
  }
}

window.RokokoStage3D = RokokoStage3D;
