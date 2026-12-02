/**
 * Nova Cap Interactive 3D Mocap Stage — Three.js WebGL2 Skinned Character + X-Ray Skeleton.
 *
 * Renders the rigged Nova Cap preview character (/static/assets/preview_character.glb)
 * driven live by BVH bone quaternions (or direction-aim IK for raw NPZ captures) plus
 * facial Jaw/Eye/Tongue animation from BVH or ARKit 52 HUD tracks.
 *
 * Modes:
 *   - "character" : Solid studio-lit rigged character + soft floor shadow + foot-contact rings
 *   - "xray"      : Translucent character + glowing internal Nova Cap skeleton overlay
 *   - "bones"     : Pure 3D glowing skeleton + joints + head halo
 *
 * Supports Orbit (LMB drag), Pan (RMB or Shift+LMB drag), Zoom (wheel),
 * Follow-Root camera, camera presets (3/4, Front, Side, Top, Face), and automatic
 * graceful fallback if WebGL2 is unavailable.
 */
class RokokoStage3D {
  constructor(canvas) {
    this.canvas = canvas;

    // Camera spherical orbit state (Y-up right-handed meters)
    this.yaw = 0.36;
    this.pitch = 0.16;
    this.distance = 2.85;
    this.target = [0, 0.90, 0];

    this.followRoot = true;
    this.showHands = true;
    this.showShadow = true;
    this.displayMode = "character"; // "character" | "xray" | "bones"
    this._activePreset = "persp";

    this.skel = null;
    this.faceHud = null;
    this.frameIndex = 0;

    // Mouse interaction state
    this._dragMode = null;
    this._lastX = 0;
    this._lastY = 0;

    // Three.js WebGL2 state (initialized asynchronously from local offline bundle)
    this.THREE = null;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.keyLight = null;
    this.gridGroup = null;
    this.shadowPlane = null;

    // Rigged Character state
    this.charRoot = null;
    this.charMeshes = [];
    this.charOrigMats = new Map();
    this.charBones = new Map();
    this.charOrder = [];
    this.charBindWorldQ = new Map();
    this.charBindLocalQ = new Map();
    this.charBindLocalPos = new Map();
    this.charBindWorldPos = new Map();
    this.charBindDir = new Map();
    this.charHipsParentInv = null;
    this.charHipsY = 0.89;
    this.effectiveBindQ = new Map();
    this.bvhJointMap = new Map();
    this.bvhRotIdxMap = new Map();
    this.heightScale = 1.0;

    // 3D Skeleton overlay & foot contact ring pools
    this.skelGroup = null;
    this.boneMeshes = [];
    this.jointMeshes = [];
    this.headHaloMesh = null;
    this.ringGroup = null;
    this.footRings = [];

    this._ready = false;
    this._destroyed = false;
    this._fallback2d = null;
    this._w = 640;
    this._h = 480;

    this._bindEvents();
    this._initWebGL();
  }

  async _initWebGL() {
    try {
      const [THREE, gltfMod] = await Promise.all([
        import("/static/vendor/three/three.module.min.js"),
        import("/static/vendor/three/GLTFLoader.js"),
      ]);
      if (this._destroyed) return;
      this.THREE = THREE;
      const { GLTFLoader } = gltfMod;

      const renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.16;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      this.renderer = renderer;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0b0f18);
      scene.fog = new THREE.FogExp2(0x0b0f18, 0.065);
      this.scene = scene;

      const camera = new THREE.PerspectiveCamera(38, 1.33, 0.05, 60);
      this.camera = camera;

      // Cinema 3-point studio lighting (warm key + cyan rim + soft cool fill)
      const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1b1e2e, 1.05);
      scene.add(hemi);

      const key = new THREE.DirectionalLight(0xfff4e6, 2.35);
      key.position.set(2.4, 4.4, 3.2);
      key.castShadow = true;
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.camera.near = 0.5;
      key.shadow.camera.far = 14.0;
      key.shadow.camera.left = -2.4;
      key.shadow.camera.right = 2.4;
      key.shadow.camera.top = 2.4;
      key.shadow.camera.bottom = -2.4;
      key.shadow.bias = -0.0005;
      key.shadow.normalBias = 0.015;
      scene.add(key);
      scene.add(key.target);
      this.keyLight = key;

      const rim = new THREE.DirectionalLight(0x38bdf8, 1.15);
      rim.position.set(-2.6, 2.8, -2.6);
      scene.add(rim);

      const fill = new THREE.DirectionalLight(0xc4b5fd, 0.55);
      fill.position.set(-2.2, 1.6, 2.0);
      scene.add(fill);

      // Studio floor shadow receiver + infinite-feel procedural grid
      const shadowGeo = new THREE.PlaneGeometry(24, 24);
      const shadowMat = new THREE.ShadowMaterial({ opacity: 0.44 });
      const shadowPlane = new THREE.Mesh(shadowGeo, shadowMat);
      shadowPlane.rotation.x = -Math.PI * 0.5;
      shadowPlane.position.y = 0.0005;
      shadowPlane.receiveShadow = true;
      scene.add(shadowPlane);
      this.shadowPlane = shadowPlane;

      this.gridGroup = this._buildStudioGrid(THREE);
      scene.add(this.gridGroup);

      // Subtle glossy dark studio floor disc under grid
      const discGeo = new THREE.CircleGeometry(7.5, 48);
      const discMat = new THREE.MeshStandardMaterial({
        color: 0x0f1420,
        roughness: 0.88,
        metalness: 0.08,
      });
      const floorDisc = new THREE.Mesh(discGeo, discMat);
      floorDisc.rotation.x = -Math.PI * 0.5;
      floorDisc.position.y = -0.001;
      floorDisc.receiveShadow = true;
      scene.add(floorDisc);

      // 3D Skeleton & Foot-contact groups
      this.skelGroup = new THREE.Group();
      scene.add(this.skelGroup);
      this.ringGroup = new THREE.Group();
      scene.add(this.ringGroup);
      this._initFootRingPool(THREE);

      this._ready = true;
      this.resize();
      this.render();

      // Load rigged Nova Cap preview character GLB!
      const loader = new GLTFLoader();
      loader.load(
        "/static/assets/preview_character.glb?v=3.11.3",
        (gltf) => {
          if (this._destroyed) return;
          this._setupCharacter(gltf.scene);
          this._recomputeRestAlignment();
          this._applyDisplayMode();
          this.render();
        },
        undefined,
        (err) => {
          console.warn("[Nova Cap 3D] Character GLB load failed, falling back to Bones mode:", err);
          this.displayMode = "bones";
          this.render();
        }
      );
    } catch (err) {
      console.warn("[Nova Cap 3D] WebGL2 init failed, using 2D Canvas fallback:", err);
      this._webglError = String(err && err.message ? err.message : err);
      this._fallback2d = this.canvas.getContext("2d");
      this.resize();
      this.render();
    }
  }

  _buildStudioGrid(THREE) {
    const group = new THREE.Group();
    const half = 6;
    const step = 0.5;

    const minorPts = [];
    const majorPts = [];
    const xAxisPts = [];
    const zAxisPts = [];

    for (let v = -half; v <= half + 0.001; v += step) {
      const isZero = Math.abs(v) < 0.01;
      const isMajor = Math.abs(v - Math.round(v)) < 0.01;
      // Line along Z at x = v
      const tgtZ = isZero ? zAxisPts : (isMajor ? majorPts : minorPts);
      tgtZ.push(v, 0.001, -half, v, 0.001, half);
      // Line along X at z = v
      const tgtX = isZero ? xAxisPts : (isMajor ? majorPts : minorPts);
      tgtX.push(-half, 0.001, v, half, 0.001, v);
    }

    const addLines = (pts, color, opacity) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
      group.add(new THREE.LineSegments(geo, mat));
    };
    addLines(minorPts, 0x94a3b8, 0.085);
    addLines(majorPts, 0x94a3b8, 0.20);
    addLines(xAxisPts, 0xf43f5e, 0.42);
    addLines(zAxisPts, 0x38bdf8, 0.42);
    return group;
  }

  _initFootRingPool(THREE) {
    const geo = new THREE.RingGeometry(0.055, 0.072, 28);
    const mat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.78,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    for (let i = 0; i < 4; i++) {
      const m = new THREE.Mesh(geo, mat);
      m.rotation.x = -Math.PI * 0.5;
      m.position.y = 0.004;
      m.visible = false;
      this.ringGroup.add(m);
      this.footRings.push(m);
    }
  }

  _setupCharacter(root) {
    const THREE = this.THREE;
    this.charRoot = root;
    this.charMeshes = [];
    this.charOrigMats.clear();
    this.charBones.clear();

    // Collect all SkinnedMeshes and configure crisp shadows, materials & disable frustum clipping!
    root.traverse((obj) => {
      if (obj.isMesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        obj.frustumCulled = false;
        this.charMeshes.push(obj);

        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (!mat) continue;
          if (mat.alphaTest > 0 || mat.alphaMap) {
            mat.alphaTest = Math.max(mat.alphaTest || 0, 0.30);
            mat.transparent = false;
            mat.depthWrite = true;
            mat.side = THREE.DoubleSide;
          }
          this.charOrigMats.set(mat, {
            transparent: mat.transparent,
            opacity: mat.opacity,
            depthWrite: mat.depthWrite,
          });
        }
        if (obj.isSkinnedMesh && obj.skeleton) {
          for (const b of obj.skeleton.bones) {
            if (!this.charBones.has(b.name)) {
              this.charBones.set(b.name, b);
            }
          }
        }
      }
    });

    this.scene.add(root);
    root.updateMatrixWorld(true);

    // Build topological top-down traversal order (parents strictly before children)
    const order = [];
    const visited = new Set();
    const visit = (b) => {
      if (visited.has(b.name)) return;
      if (b.parent && b.parent.isBone && this.charBones.has(b.parent.name)) {
        visit(b.parent);
      }
      visited.add(b.name);
      order.push(b);
    };
    for (const b of this.charBones.values()) visit(b);
    this.charOrder = order;

    // Cache exact bind-pose world & local transforms for EVERY bone
    this.charBindWorldQ.clear();
    this.charBindLocalQ.clear();
    this.charBindLocalPos.clear();
    this.charBindWorldPos.clear();
    this.charBindDir.clear();

    for (const b of this.charOrder) {
      const wq = new THREE.Quaternion();
      const wp = new THREE.Vector3();
      b.getWorldQuaternion(wq);
      b.getWorldPosition(wp);
      this.charBindWorldQ.set(b.name, wq);
      this.charBindWorldPos.set(b.name, wp);
      this.charBindLocalQ.set(b.name, b.quaternion.clone());
      this.charBindLocalPos.set(b.name, b.position.clone());
    }

    // Cache Hips parent inverse world matrix (Root bone may have non-identity glTF orientation!)
    const hips = this.charBones.get("Hips");
    if (hips) {
      this.charHipsY = this.charBindWorldPos.get("Hips").y || 0.89;
      if (hips.parent) {
        hips.parent.updateWorldMatrix(true, false);
        this.charHipsParentInv = hips.parent.matrixWorld.clone().invert();
      }
    }

    // Compute primary bind-pose bone direction for each bone (parent -> primary child,
    // or the bone's own world +Y tail axis for leaf bones like *HandIndex3 / *HandPinky3 / *Toe!)
    for (const b of this.charOrder) {
      const childBones = b.children.filter((c) => c.isBone && this.charBones.has(c.name));
      if (!childBones.length) {
        const bw = this.charBindWorldQ.get(b.name);
        if (bw) {
          const leafDir = new THREE.Vector3(0, 1, 0).applyQuaternion(bw);
          if (leafDir.lengthSq() > 1e-8) {
            this.charBindDir.set(b.name, leafDir.normalize());
          }
        }
        continue;
      }
      let pick = null;
      const ln = b.name.toLowerCase();
      if (ln.endsWith("hand")) {
        pick = childBones.find((c) => c.name.toLowerCase().includes("middle1")) || null;
      } else if (ln === "hips") {
        pick = childBones.find((c) => c.name.toLowerCase() === "spine") || null;
      } else if (ln === "spine3") {
        pick = childBones.find((c) => c.name.toLowerCase() === "neck") || null;
      }
      if (!pick) {
        const bp = this.charBindWorldPos.get(b.name);
        let bestLen = -1;
        for (const c of childBones) {
          const d = this.charBindWorldPos.get(c.name).distanceTo(bp);
          if (d > bestLen) {
            bestLen = d;
            pick = c;
          }
        }
      }
      if (pick) {
        const dir = this.charBindWorldPos.get(pick.name).clone().sub(this.charBindWorldPos.get(b.name));
        if (dir.lengthSq() > 1e-8) {
          this.charBindDir.set(b.name, dir.normalize());
        }
      }
    }
  }

  _recomputeRestAlignment() {
    if (!this.THREE || !this.charOrder.length) return;
    const THREE = this.THREE;
    this.effectiveBindQ.clear();
    this.bvhJointMap.clear();
    this.bvhRotIdxMap.clear();
    this.heightScale = 1.0;

    // Default: pure character bind pose
    for (const b of this.charOrder) {
      this.effectiveBindQ.set(b.name, this.charBindWorldQ.get(b.name).clone());
    }
    if (!this.skel || !this.skel.joints) return;

    const joints = this.skel.joints;
    for (let i = 0; i < joints.length; i++) {
      this.bvhJointMap.set(joints[i].name, i);
    }
    if (this.skel.rot_joints) {
      for (let ri = 0; ri < this.skel.rot_joints.length; ri++) {
        const jIdx = this.skel.rot_joints[ri];
        if (joints[jIdx]) {
          this.bvhRotIdxMap.set(joints[jIdx].name, ri);
        }
      }
    }

    if (this.skel.rest_hips_y && this.skel.rest_hips_y > 0.25) {
      const s = this.charHipsY / this.skel.rest_hips_y;
      this.heightScale = Math.max(0.65, Math.min(1.5, s));
    }

    // Axial torso/head bones already stand upright +Y facing +Z in both BVH & GLB!
    // Only shortest-arc-align limb & finger rest axes (bridges A-pose GLB <-> MHR/T-pose BVH cleanly).
    const axialNoAlign = new Set([
      "Root", "Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Head",
      "LeftShoulder", "RightShoulder",
    ]);

    const restDirs = this.skel.rest_dirs || [];
    const handFrames = this.skel.hand_frames || {};
    const tmpBvhDir = new THREE.Vector3();
    const tmpFixQ = new THREE.Quaternion();

    // Exact 3-DOF Hand Frame Alignment (bridges A-pose GLB palm normal <-> BVH rest palm normal
    // so fingers curl strictly inward toward the palm and NEVER bend sideways or cross!)
    const handFixQ = new Map();
    for (const side of ["Left", "Right"]) {
      const hName = `${side}Hand`;
      const bvhHF = handFrames[hName];
      const pHand = this.charBindWorldPos.get(hName);
      const pMid = this.charBindWorldPos.get(`${side}HandMiddle1`);
      const pIdx = this.charBindWorldPos.get(`${side}HandIndex1`);
      const pPnk = this.charBindWorldPos.get(`${side}HandPinky1`);
      if (bvhHF && bvhHF.fwd && bvhHF.across && pHand && pMid && pIdx && pPnk) {
        const fG = pMid.clone().sub(pHand);
        const aRawG = pIdx.clone().sub(pPnk);
        if (fG.lengthSq() > 1e-8 && aRawG.lengthSq() > 1e-8) {
          fG.normalize();
          const aG = aRawG.clone().sub(fG.clone().multiplyScalar(aRawG.dot(fG)));
          const fB = new THREE.Vector3(bvhHF.fwd[0], bvhHF.fwd[1], bvhHF.fwd[2]);
          const aRawB = new THREE.Vector3(bvhHF.across[0], bvhHF.across[1], bvhHF.across[2]);
          if (aG.lengthSq() > 1e-8 && fB.lengthSq() > 1e-8 && aRawB.lengthSq() > 1e-8) {
            aG.normalize();
            const nG = new THREE.Vector3().crossVectors(fG, aG).normalize();
            const mG = new THREE.Matrix4().makeBasis(fG, aG, nG);

            fB.normalize();
            const aB = aRawB.clone().sub(fB.clone().multiplyScalar(aRawB.dot(fB))).normalize();
            const nB = new THREE.Vector3().crossVectors(fB, aB).normalize();
            const mB = new THREE.Matrix4().makeBasis(fB, aB, nB);

            const mFix = mB.clone().multiply(mG.clone().transpose());
            handFixQ.set(side, new THREE.Quaternion().setFromRotationMatrix(mFix).normalize());
          }
        }
      }
    }

    for (const b of this.charOrder) {
      const bindW = this.charBindWorldQ.get(b.name);
      if (axialNoAlign.has(b.name)) {
        this.effectiveBindQ.set(b.name, bindW.clone());
        continue;
      }

      // Hands & all 30 finger bones inherit exact 3-DOF palm-roll alignment FIRST,
      // then apply only the tiny residual swing to match each finger's BVH rest ray!
      const handSide = b.name.startsWith("LeftHand") ? "Left"
        : (b.name.startsWith("RightHand") ? "Right" : null);
      const qHF = handSide ? handFixQ.get(handSide) : null;
      if (qHF) {
        const preW = qHF.clone().multiply(bindW);
        if (b.name === `${handSide}Hand`) {
          this.effectiveBindQ.set(b.name, preW);
          continue;
        }
        const jIdx = this.bvhJointMap.get(b.name);
        const charDir = this.charBindDir.get(b.name);
        if (jIdx !== undefined && charDir && restDirs[jIdx]) {
          const rd = restDirs[jIdx];
          tmpBvhDir.set(rd[0], rd[1], rd[2]);
          if (tmpBvhDir.lengthSq() > 1e-6) {
            tmpBvhDir.normalize();
            const preDir = charDir.clone().applyQuaternion(qHF).normalize();
            const dot = Math.max(-1, Math.min(1, preDir.dot(tmpBvhDir)));
            if (dot > 0.25) {
              tmpFixQ.setFromUnitVectors(preDir, tmpBvhDir);
              this.effectiveBindQ.set(b.name, tmpFixQ.clone().multiply(preW));
              continue;
            }
          }
        }
        this.effectiveBindQ.set(b.name, preW);
        continue;
      }

      const jIdx = this.bvhJointMap.get(b.name);
      const charDir = this.charBindDir.get(b.name);
      if (jIdx !== undefined && charDir && restDirs[jIdx]) {
        const rd = restDirs[jIdx];
        tmpBvhDir.set(rd[0], rd[1], rd[2]);
        if (tmpBvhDir.lengthSq() > 1e-6) {
          tmpBvhDir.normalize();
          const dot = Math.max(-1, Math.min(1, charDir.dot(tmpBvhDir)));
          // Guard against wild 180-deg flip on tiny noisy offsets
          if (dot > 0.15) {
            tmpFixQ.setFromUnitVectors(charDir, tmpBvhDir);
            this.effectiveBindQ.set(b.name, tmpFixQ.clone().multiply(bindW));
            continue;
          }
        }
      }
      this.effectiveBindQ.set(b.name, bindW.clone());
    }
  }

  _resetCharacterToBind() {
    if (!this.charOrder.length) return;
    for (const b of this.charOrder) {
      b.quaternion.copy(this.charBindLocalQ.get(b.name));
      b.position.copy(this.charBindLocalPos.get(b.name));
    }
  }

  _applyPoseToCharacter(frameIdx, pts) {
    if (!this.THREE || !this.charRoot || !this.charOrder.length) return;
    const THREE = this.THREE;

    // Face-Only BVH OR pure Face NPZ (no body): keep character standing upright on floor & animate face live!
    if (!this.skel || !pts || this.skel.is_face_only) {
      this._resetCharacterToBind();
      if ((this.skel && this.skel.is_face_only) || this.faceHud) {
        const posedWorldQ = new Map();
        for (const b of this.charOrder) {
          posedWorldQ.set(b.name, this.charBindWorldQ.get(b.name).clone());
        }
        this._applyFacialAnim(frameIdx, posedWorldQ);
      }
      return;
    }

    const hasRots = Boolean(this.skel.rotations && this.skel.rotations.length > frameIdx);
    const frameRots = hasRots ? this.skel.rotations[frameIdx] : null;
    const posedWorldQ = new Map();
    const rootWorldQ = new THREE.Quaternion();
    const qBvh = new THREE.Quaternion();
    const qTargetW = new THREE.Quaternion();
    const qParentInv = new THREE.Quaternion();

    // 1. Place Hips cleanly in world space (auto-scaled so feet stay grounded on Y=0!)
    const hipsBone = this.charBones.get("Hips");
    const hipPt = (this.skel.hip_index >= 0) ? pts[this.skel.hip_index] : null;
    if (hipsBone && hipPt && this.charHipsParentInv) {
      const worldHip = new THREE.Vector3(
        hipPt[0] * this.heightScale,
        hipPt[1] * this.heightScale,
        hipPt[2] * this.heightScale
      );
      hipsBone.position.copy(worldHip.applyMatrix4(this.charHipsParentInv));
    }

    if (hasRots && frameRots) {
      // 2A. Exact 1:1 BVH world-quaternion driving (Body + 30 Fingers + Head!)
      for (const b of this.charOrder) {
        const nm = b.name;
        let parentWQ = rootWorldQ;
        if (b.parent && b.parent.isBone && posedWorldQ.has(b.parent.name)) {
          parentWQ = posedWorldQ.get(b.parent.name);
        } else if (b.parent) {
          b.parent.getWorldQuaternion(parentWQ);
        }

        if (nm === "Root") {
          b.quaternion.copy(this.charBindLocalQ.get(nm));
          b.position.copy(this.charBindLocalPos.get(nm));
          posedWorldQ.set(nm, this.charBindWorldQ.get(nm).clone());
          continue;
        }

        const rIdx = this.bvhRotIdxMap.get(nm);
        const effBind = this.effectiveBindQ.get(nm);
        if (rIdx !== undefined && effBind && frameRots[rIdx]) {
          // Optional hands toggle: keep fingers in relaxed rest pose if user hides hands
          const isFinger = /Hand(Thumb|Index|Middle|Ring|Pinky)/i.test(nm);
          if (isFinger && !this.showHands) {
            const loc = this.charBindLocalQ.get(nm);
            b.quaternion.copy(loc);
            posedWorldQ.set(nm, parentWQ.clone().multiply(loc));
            continue;
          }
          const rq = frameRots[rIdx];
          qBvh.set(rq[0], rq[1], rq[2], rq[3]);
          qTargetW.copy(qBvh).multiply(effBind);
          qParentInv.copy(parentWQ).invert();
          b.quaternion.copy(qParentInv).multiply(qTargetW);
          posedWorldQ.set(nm, qTargetW.clone());
        } else {
          const loc = this.charBindLocalQ.get(nm);
          b.quaternion.copy(loc);
          posedWorldQ.set(nm, parentWQ.clone().multiply(loc));
        }
      }

      // 3. Facial Animation: Jaw, LeftEye, RightEye, Tongue (BVH face_anim + ARKit HUD blend!)
      this._applyFacialAnim(frameIdx, posedWorldQ);
    } else {
      // 2B. Fallback for raw NPZ captures (positions only -> clean direction-aim IK!)
      this._applyPositionsOnlyIK(pts, posedWorldQ);
      this._applyFacialAnim(frameIdx, posedWorldQ);
    }
  }

  _applyFacialAnim(frameIdx, posedWorldQ) {
    const THREE = this.THREE;
    const fa = (this.skel && this.skel.face_anim) ? this.skel.face_anim : null;

    // Resolve ARKit HUD channels for fallback when BVH face_anim is absent
    let arkitJawOpen = 0.0;
    let arkitTongue = 0.0;
    let arkitBlinkL = 0.0;
    let arkitBlinkR = 0.0;
    let arkitGaze = null;
    if (this.faceHud && this.faceHud.values && this.faceHud.values.length > 0) {
      const fStride = Math.max(1, this.faceHud.stride || 1);
      const fIdx = Math.max(0, Math.min(Math.floor(this.frameIndex / fStride), this.faceHud.values.length - 1));
      const row = this.faceHud.values[fIdx];
      const keys = this.faceHud.keys || [];
      const _getHud = (name) => {
        const idx = keys.indexOf(name);
        return (idx >= 0 && row && row[idx] !== undefined) ? Math.max(0, Math.min(1, row[idx])) : 0.0;
      };
      arkitJawOpen = _getHud("jawOpen");
      arkitTongue = _getHud("tongueOut");
      arkitBlinkL = _getHud("eyeBlinkLeft");
      arkitBlinkR = _getHud("eyeBlinkRight");
      if (this.faceHud.gaze && this.faceHud.gaze[fIdx]) {
        arkitGaze = this.faceHud.gaze[fIdx];
      }
    }

    const headBone = this.charBones.get("Head");
    const headBindW = this.charBindWorldQ.get("Head");
    const headBindPos = this.charBindWorldPos.get("Head");
    const headBindInv = headBindW ? headBindW.clone().invert() : null;
    const headScale = (headBone ? headBone.getWorldScale(new THREE.Vector3()).x : 1.0) || 1.0;

    // 1. Jaw rotation (local +X opens Jaw downward cleanly with LowerTeeth & Tongue!)
    const jawBone = this.charBones.get("Jaw");
    if (jawBone) {
      const bindLoc = this.charBindLocalQ.get("Jaw");
      jawBone.quaternion.copy(bindLoc);
      if (fa && fa.jaw_rot && fa.jaw_rot[frameIdx]) {
        const jq = fa.jaw_rot[frameIdx];
        const qJawHead = new THREE.Quaternion(jq[0], jq[1], jq[2], jq[3]);
        const headW = posedWorldQ.get("Head");
        const jawBindW = this.charBindWorldQ.get("Jaw");
        if (headW && jawBindW && headBindInv) {
          const jawInHeadBind = headBindInv.clone().multiply(jawBindW);
          const qLocal = jawInHeadBind.clone().invert().multiply(qJawHead).multiply(jawInHeadBind);
          jawBone.quaternion.copy(bindLoc).multiply(qLocal);
        }
      } else if (arkitJawOpen > 0.005) {
        const openQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), arkitJawOpen * 0.42);
        jawBone.quaternion.copy(bindLoc).multiply(openQ);
      }
    }

    // 2. Eye gaze (rotate LeftEye / RightEye smoothly around exact eyeball pivots!)
    for (const [bName, fKey, gYawIdx, gPitchIdx] of [
      ["LeftEye", "eye_l_delta", 0, 1],
      ["RightEye", "eye_r_delta", 2, 3],
    ]) {
      const eyeBone = this.charBones.get(bName);
      if (!eyeBone) continue;
      const bindLoc = this.charBindLocalQ.get(bName);
      eyeBone.quaternion.copy(bindLoc);
      if (fa && fa[fKey] && fa[fKey][frameIdx]) {
        const d = fa[fKey][frameIdx]; // [dx (+left), dy (+up), dz] in Head meters at ~0.10m lever
        const yaw = Math.max(-0.55, Math.min(0.55, Math.atan2(d[0], 0.10)));
        const pitch = Math.max(-0.45, Math.min(0.45, Math.atan2(d[1], 0.10)));
        const qYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), yaw);
        const qPitch = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), pitch);
        eyeBone.quaternion.copy(bindLoc).multiply(qYaw).multiply(qPitch);
      } else if (arkitGaze) {
        const yaw = arkitGaze[gYawIdx] || 0;
        const pitch = arkitGaze[gPitchIdx] || 0;
        const qYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), yaw);
        const qPitch = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), pitch);
        eyeBone.quaternion.copy(bindLoc).multiply(qYaw).multiply(qPitch);
      }
    }

    // 3. ALL 33 Facial Expression Bones + Spherical Visor Eyelids (Blinks, Brows, Lips, Snarls, Cheeks, Nose!)
    const _ALL_SURF_NAMES = [
      "LeftUpperLid", "LeftLowerLid", "RightUpperLid", "RightLowerLid",
      "LeftBrow", "LeftBrow1", "LeftBrow2", "LeftBrow3", "LeftBrowInner",
      "RightBrow", "RightBrow1", "RightBrow2", "RightBrow3", "RightBrowInner",
      "UpperLip", "LeftUpperLip", "RightUpperLip",
      "LowerLip", "LeftLowerLip", "RightLowerLip",
      "LeftMouthCorner", "RightMouthCorner",
      "LeftCheekUpper", "RightCheekUpper", "LeftCheekLower", "RightCheekLower",
      "Chin", "Chin1", "Nose", "Nose1", "Nose2", "LeftNostril", "RightNostril",
    ];
    // Reset all facial surface bones & visor eyelids cleanly to bind pose first
    for (const nm of _ALL_SURF_NAMES) {
      const b = this.charBones.get(nm);
      const bp = this.charBindLocalPos.get(nm);
      if (b && bp) b.position.copy(bp);
    }
    const visorPairs = [
      ["LeftUpperLid_Def",  "LeftUpperLid",  arkitBlinkL, -1],
      ["RightUpperLid_Def", "RightUpperLid", arkitBlinkR, -1],
      ["LeftLowerLid_Def",  "LeftLowerLid",  0.0,         +1],
      ["RightLowerLid_Def", "RightLowerLid", 0.0,         +1],
    ];
    for (const [defNm] of visorPairs) {
      const db = this.charBones.get(defNm);
      const dq = this.charBindLocalQ.get(defNm);
      if (db && dq) db.quaternion.copy(dq);
    }

    // Proportional IPD & exact eye-slit height scaling!
    // Stylized/big-eye characters have ~1.6-2.0x taller eye slits relative to IPD,
    // so scaling eyelid closure by charEyeSlit / srcEyeSlit guarantees 100% full blinks!
    let faceScale = 1.0;
    const eyeLP = this.charBindWorldPos.get("LeftEye");
    const eyeRP = this.charBindWorldPos.get("RightEye");
    if (eyeLP && eyeRP && fa && fa.src_ipd && fa.src_ipd > 0.01) {
      const charIpd = eyeLP.distanceTo(eyeRP);
      faceScale = Math.max(0.75, Math.min(1.45, charIpd / fa.src_ipd));
    }
    const ulLP = this.charBindWorldPos.get("LeftUpperLid");
    const llLP = this.charBindWorldPos.get("LeftLowerLid");
    const ulRP = this.charBindWorldPos.get("RightUpperLid");
    const llRP = this.charBindWorldPos.get("RightLowerLid");
    const charSlitL = (ulLP && llLP) ? Math.max(0.008, ulLP.y - llLP.y) : 0.024;
    const charSlitR = (ulRP && llRP) ? Math.max(0.008, ulRP.y - llRP.y) : 0.024;
    const defaultSrcSlit = 0.0128 * ((fa && fa.src_ipd) ? (fa.src_ipd / 0.0658) : 1.0);
    const srcSlitL = (fa && fa.src_eye_slit_l > 0.003) ? fa.src_eye_slit_l : defaultSrcSlit;
    const srcSlitR = (fa && fa.src_eye_slit_r > 0.003) ? fa.src_eye_slit_r : defaultSrcSlit;
    const slitScaleL = Math.max(faceScale, Math.min(2.6, (charSlitL / srcSlitL) * 1.08));
    const slitScaleR = Math.max(faceScale, Math.min(2.6, (charSlitR / srcSlitR) * 1.08));
    let closeFracL = 0.0;
    let closeFracR = 0.0;

    const surfDeltaMap = new Map();
    if (fa && fa.surf_bones && fa.surf_deltas && fa.surf_deltas[frameIdx] && headBindInv && headBindPos) {
      const frameDeltas = fa.surf_deltas[frameIdx];
      // Precompute posed Jaw inverse local matrix so Jaw-parented LowerLip/Chin never double-transform!
      let jawLocalInv = null;
      if (jawBone) {
        jawLocalInv = new THREE.Matrix4()
          .compose(jawBone.position, jawBone.quaternion, jawBone.scale)
          .invert();
      }
      const dWorld = new THREE.Vector3();
      const dHead = new THREE.Vector3();
      const pDesHead = new THREE.Vector3();

      for (let i = 0; i < fa.surf_bones.length; i++) {
        const bName = fa.surf_bones[i];
        const rawD = frameDeltas[i];
        if (!rawD) continue;
        let dx = rawD[0] * faceScale;
        let dy = rawD[1] * faceScale;
        let dz = rawD[2] * faceScale;

        // Exact eye-slit closure scaling for Upper & Lower eyelids
        if (bName === "LeftUpperLid") {
          dy = rawD[1] * slitScaleL;
          if (dy < -charSlitL * 1.08) dy = -charSlitL * 1.08;
          if (rawD[1] < 0) closeFracL = Math.max(0, Math.min(1, -rawD[1] / (srcSlitL * 0.88)));
        } else if (bName === "RightUpperLid") {
          dy = rawD[1] * slitScaleR;
          if (dy < -charSlitR * 1.08) dy = -charSlitR * 1.08;
          if (rawD[1] < 0) closeFracR = Math.max(0, Math.min(1, -rawD[1] / (srcSlitR * 0.88)));
        } else if (bName === "LeftLowerLid") {
          dy = rawD[1] * Math.min(1.65, slitScaleL * 0.85);
        } else if (bName === "RightLowerLid") {
          dy = rawD[1] * Math.min(1.65, slitScaleR * 0.85);
        }

        dWorld.set(dx, dy, dz);
        surfDeltaMap.set(bName, dWorld.clone());

        const b = this.charBones.get(bName);
        const bp = this.charBindLocalPos.get(bName);
        if (!b || !bp) continue;

        dHead.copy(dWorld).applyQuaternion(headBindInv).divideScalar(headScale);
        if (jawBone && b.parent === jawBone && jawLocalInv) {
          const bBindW = this.charBindWorldPos.get(bName);
          if (bBindW) {
            pDesHead.copy(bBindW).sub(headBindPos).applyQuaternion(headBindInv).divideScalar(headScale).add(dHead);
            b.position.copy(pDesHead).applyMatrix4(jawLocalInv);
          }
        } else {
          b.position.copy(bp).add(dHead);
        }
      }

      // Organic lower-lid subtle meet on tight full blinks (orbicularis oculi seal!)
      for (const [llName, cf, cSlit] of [
        ["LeftLowerLid",  Math.max(closeFracL, arkitBlinkL), charSlitL],
        ["RightLowerLid", Math.max(closeFracR, arkitBlinkR), charSlitR],
      ]) {
        if (cf > 0.65) {
          const lift = 0.11 * cSlit * ((cf - 0.65) / 0.35);
          const cur = surfDeltaMap.get(llName) || new THREE.Vector3();
          cur.y = Math.max(cur.y, lift);
          surfDeltaMap.set(llName, cur);
        }
      }
    }

    // Drive spherical Visor Eyelid bones (LeftUpperLid_Def etc.) around exact eyeball sphere centers!
    const vBind = new THREE.Vector3();
    const vMoved = new THREE.Vector3();
    const qVisorW = new THREE.Quaternion();
    const qVisorLoc = new THREE.Quaternion();
    for (const [defNm, ctrlNm, fallbackBlink, lidSign] of visorPairs) {
      const defBone = this.charBones.get(defNm);
      const defBindQ = this.charBindLocalQ.get(defNm);
      const defBindW = this.charBindWorldQ.get(defNm);
      const eyeCenterW = this.charBindWorldPos.get(defNm);
      const lidBindW = this.charBindWorldPos.get(ctrlNm);
      if (!defBone || !defBindQ || !defBindW || !eyeCenterW || !lidBindW) continue;

      const cSlit = defNm.startsWith("Left") ? charSlitL : charSlitR;
      const dW = surfDeltaMap.get(ctrlNm);
      if (dW && dW.lengthSq() > 1e-10) {
        vBind.copy(lidBindW).sub(eyeCenterW);
        vMoved.copy(vBind).add(dW);
        if (vBind.lengthSq() > 1e-8 && vMoved.lengthSq() > 1e-8) {
          qVisorW.setFromUnitVectors(vBind.normalize(), vMoved.normalize());
          qVisorLoc.copy(defBindW).invert().multiply(qVisorW).multiply(defBindW);
          defBone.quaternion.copy(defBindQ).multiply(qVisorLoc);
        }
      } else if (!fa && fallbackBlink > 0.01) {
        // Fallback when previewing raw NPZ without BVH: close upper lid 100% across eye slit
        vBind.copy(lidBindW).sub(eyeCenterW);
        vMoved.copy(vBind);
        vMoved.y += lidSign * fallbackBlink * cSlit * 1.06;
        if (vBind.lengthSq() > 1e-8 && vMoved.lengthSq() > 1e-8) {
          qVisorW.setFromUnitVectors(vBind.normalize(), vMoved.normalize());
          qVisorLoc.copy(defBindW).invert().multiply(qVisorW).multiply(defBindW);
          defBone.quaternion.copy(defBindQ).multiply(qVisorLoc);
        }
      }
    }

    // 4. Tongue motion (BVH tongue_rot or ARKit tongueOut)
    const tgBone = this.charBones.get("Tongue");
    if (tgBone) {
      const bindPos = this.charBindLocalPos.get("Tongue");
      if (bindPos) {
        tgBone.position.copy(bindPos);
        if (arkitTongue > 0.02) {
          tgBone.position.set(bindPos.x, bindPos.y + arkitTongue * 0.015, bindPos.z);
        }
      }
    }
  }

  _applyPositionsOnlyIK(pts, posedWorldQ) {
    const THREE = this.THREE;
    const jMap = this.bvhJointMap;
    const getP = (nm) => {
      const idx = jMap.get(nm);
      if (idx === undefined || !pts[idx]) return null;
      const p = pts[idx];
      return new THREE.Vector3(p[0], p[1], p[2]);
    };

    // Estimate Hips world orientation from LeftUpLeg/RightUpLeg & Spine
    const pL = getP("LeftUpLeg");
    const pR = getP("RightUpLeg");
    const pH = getP("Hips");
    const pS = getP("Spine2") || getP("Spine1") || getP("Spine");
    const hipsBasis = new THREE.Quaternion();
    if (pL && pR && pH && pS) {
      const xAxis = pL.clone().sub(pR).normalize();
      const yAxis = pS.clone().sub(pH).normalize();
      const zAxis = new THREE.Vector3().crossVectors(xAxis, yAxis).normalize();
      const xOrtho = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize();
      const m = new THREE.Matrix4().makeBasis(xOrtho, yAxis, zAxis);
      hipsBasis.setFromRotationMatrix(m);
    }

    const childPairs = {
      Spine: "Spine1", Spine1: "Spine2", Spine2: "Spine3", Spine3: "Neck", Neck: "Head",
      LeftArm: "LeftForeArm", LeftForeArm: "LeftHand",
      RightArm: "RightForeArm", RightForeArm: "RightHand",
      LeftUpLeg: "LeftLeg", LeftLeg: "LeftFoot", LeftFoot: "LeftToe",
      RightUpLeg: "RightLeg", RightLeg: "RightFoot", RightFoot: "RightToe",
    };

    const qParentInv = new THREE.Quaternion();
    const aimQ = new THREE.Quaternion();
    const rootWQ = new THREE.Quaternion();

    for (const b of this.charOrder) {
      const nm = b.name;
      let parentWQ = rootWQ;
      if (b.parent && b.parent.isBone && posedWorldQ.has(b.parent.name)) {
        parentWQ = posedWorldQ.get(b.parent.name);
      } else if (b.parent) {
        b.parent.getWorldQuaternion(parentWQ);
      }

      if (nm === "Hips") {
        const targetW = hipsBasis.clone().multiply(this.charBindWorldQ.get(nm));
        qParentInv.copy(parentWQ).invert();
        b.quaternion.copy(qParentInv).multiply(targetW);
        posedWorldQ.set(nm, targetW);
        continue;
      }

      const childNm = childPairs[nm];
      const pa = getP(nm);
      const pb = childNm ? getP(childNm) : null;
      const bindDir = this.charBindDir.get(nm);
      if (pa && pb && bindDir) {
        const liveDir = pb.clone().sub(pa);
        if (liveDir.lengthSq() > 1e-6) {
          liveDir.normalize();
          aimQ.setFromUnitVectors(bindDir, liveDir);
          const targetW = aimQ.clone().multiply(this.charBindWorldQ.get(nm));
          qParentInv.copy(parentWQ).invert();
          b.quaternion.copy(qParentInv).multiply(targetW);
          posedWorldQ.set(nm, targetW);
          continue;
        }
      }

      const loc = this.charBindLocalQ.get(nm);
      b.quaternion.copy(loc);
      posedWorldQ.set(nm, parentWQ.clone().multiply(loc));
    }
  }

  _rebuildSkeletonPool() {
    if (!this.THREE || !this.skelGroup) return;
    const THREE = this.THREE;
    while (this.skelGroup.children.length > 0) {
      this.skelGroup.remove(this.skelGroup.children[0]);
    }
    this.boneMeshes = [];
    this.jointMeshes = [];
    this.headHaloMesh = null;

    if (!this.skel || !this.skel.joints || !this.skel.edges) return;

    const colorMap = {
      L: 0x38bdf8,
      R: 0xa855f7,
      C: 0xe2e8f0,
      LH: 0x2dd4bf,
      RH: 0xc084fc,
      H: 0x94a3b8,
    };

    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 8, 1);
    const sphGeo = new THREE.SphereGeometry(1, 10, 8);
    const mats = {};
    for (const [k, hex] of Object.entries(colorMap)) {
      mats[k] = new THREE.MeshStandardMaterial({
        color: hex,
        emissive: hex,
        emissiveIntensity: 0.45,
        roughness: 0.35,
        metalness: 0.1,
      });
    }
    const jointMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: 0x38bdf8,
      emissiveIntensity: 0.3,
      roughness: 0.25,
    });

    for (const [pIdx, cIdx, grp] of this.skel.edges) {
      const isHand = grp === "LH" || grp === "RH" || grp === "H";
      const mesh = new THREE.Mesh(cylGeo, mats[grp] || mats.C);
      mesh.userData = { pIdx, cIdx, grp, isHand };
      mesh.castShadow = !isHand;
      this.skelGroup.add(mesh);
      this.boneMeshes.push(mesh);
    }

    for (let i = 0; i < this.skel.joints.length; i++) {
      const j = this.skel.joints[i];
      const ln = j.name.toLowerCase();
      if (ln === "root" || ln === "head_end") continue;
      const isHand = j.group === "LH" || j.group === "RH" || j.group === "H";
      const mesh = new THREE.Mesh(sphGeo, jointMat);
      mesh.userData = { jIdx: i, name: ln, isHand };
      this.skelGroup.add(mesh);
      this.jointMeshes.push(mesh);
    }

    // Translucent stylized Head halo sphere for pure Bones mode
    const haloGeo = new THREE.SphereGeometry(0.105, 18, 14);
    const haloMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      transparent: true,
      opacity: 0.22,
      roughness: 0.3,
      depthWrite: false,
    });
    this.headHaloMesh = new THREE.Mesh(haloGeo, haloMat);
    this.skelGroup.add(this.headHaloMesh);

    this._applyDisplayMode();
  }

  _updateSkeletonMeshes(pts) {
    if (!this.THREE || !this.skelGroup) return;
    const showSkel = (this.displayMode === "bones" || this.displayMode === "xray") && Boolean(pts);
    this.skelGroup.visible = showSkel;
    if (!showSkel) return;

    const THREE = this.THREE;
    const isXray = this.displayMode === "xray";
    const isFaceOnly = Boolean(this.skel && this.skel.is_face_only);
    const s = isFaceOnly ? 1.0 : this.heightScale;
    let faceOffsetY = 0.0;
    let faceOffsetZ = 0.0;
    if (isFaceOnly && this.charBones.has("Head")) {
      const hp = this.charBindWorldPos.get("Head");
      if (hp) {
        faceOffsetY = hp.y - 0.06;
        faceOffsetZ = hp.z + 0.05;
      }
    }
    const va = new THREE.Vector3();
    const vb = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const mid = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);
    const q = new THREE.Quaternion();

    for (const m of this.boneMeshes) {
      const { pIdx, cIdx, isHand } = m.userData;
      if (!this.showHands && isHand) {
        m.visible = false;
        continue;
      }
      const pa = pts[pIdx];
      const pb = pts[cIdx];
      if (!pa || !pb) {
        m.visible = false;
        continue;
      }
      va.set(pa[0] * s, pa[1] * s + faceOffsetY, pa[2] * s + faceOffsetZ);
      vb.set(pb[0] * s, pb[1] * s + faceOffsetY, pb[2] * s + faceOffsetZ);
      dir.subVectors(vb, va);
      const len = dir.length();
      if (len < 0.002) {
        m.visible = false;
        continue;
      }
      m.visible = true;
      mid.addVectors(va, vb).multiplyScalar(0.5);
      m.position.copy(mid);
      q.setFromUnitVectors(up, dir.divideScalar(len));
      m.quaternion.copy(q);
      const rad = isFaceOnly ? 0.0022 : (isHand ? 0.0045 : 0.013);
      m.scale.set(rad, len, rad);
      m.material.depthTest = !isXray;
      m.renderOrder = isXray ? 10 : 0;
    }

    let headPos = null;
    for (const m of this.jointMeshes) {
      const { jIdx, name, isHand } = m.userData;
      if (!this.showHands && isHand) {
        m.visible = false;
        continue;
      }
      const p = pts[jIdx];
      if (!p) {
        m.visible = false;
        continue;
      }
      m.visible = true;
      m.position.set(p[0] * s, p[1] * s + faceOffsetY, p[2] * s + faceOffsetZ);
      const r = isFaceOnly ? 0.0042 : (isHand ? 0.006 : 0.017);
      m.scale.setScalar(r);
      m.material.depthTest = !isXray;
      m.renderOrder = isXray ? 11 : 0;
      if (name === "head") headPos = m.position;
    }

    if (this.headHaloMesh) {
      this.headHaloMesh.visible = this.displayMode === "bones" && Boolean(headPos) && !isFaceOnly;
      if (headPos) {
        this.headHaloMesh.position.set(headPos.x, headPos.y + 0.085, headPos.z);
      }
    }
  }

  _updateFootRings(pts) {
    if (!this.footRings.length) return;
    for (const r of this.footRings) r.visible = false;
    if (!pts || !this.skel || !this.skel.joints || this.skel.is_face_only) return;

    const s = this.heightScale;
    let used = 0;
    for (let i = 0; i < this.skel.joints.length && used < this.footRings.length; i++) {
      const nm = this.skel.joints[i].name.toLowerCase();
      if ((nm.includes("foot") || nm.includes("toe") || nm.includes("ankle")) && !nm.endsWith("_end")) {
        const p = pts[i];
        if (!p) continue;
        const y = p[1] * s;
        if (y >= -0.05 && y <= 0.11) {
          const ring = this.footRings[used++];
          ring.position.set(p[0] * s, 0.004, p[2] * s);
          ring.visible = true;
        }
      }
    }
  }

  _applyDisplayMode() {
    if (!this.charRoot) return;
    const showChar = this.displayMode === "character" || this.displayMode === "xray";
    const isXray = this.displayMode === "xray";
    this.charRoot.visible = showChar;

    for (const obj of this.charMeshes) {
      obj.castShadow = this.showShadow && this.displayMode === "character";
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        const orig = this.charOrigMats.get(mat);
        if (!orig) continue;
        if (isXray) {
          mat.transparent = true;
          mat.opacity = 0.44;
          mat.depthWrite = false;
        } else {
          mat.transparent = orig.transparent;
          mat.opacity = orig.opacity;
          mat.depthWrite = orig.depthWrite;
        }
        mat.needsUpdate = true;
      }
    }
    if (this.shadowPlane) {
      this.shadowPlane.visible = this.showShadow;
    }
  }

  setDisplayMode(mode) {
    if (mode !== "character" && mode !== "xray" && mode !== "bones") return;
    this.displayMode = mode;
    this._applyDisplayMode();
    this.render();
  }

  setFaceHud(faceHud) {
    this.faceHud = faceHud || null;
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
      this.distance = Math.max(0.45, Math.min(14.0, this.distance * factor));
      this.render();
    }, { passive: false });
  }

  setPreset(preset) {
    this._activePreset = preset;
    if (preset === "front") {
      this.yaw = 0.0;
      this.pitch = 0.08;
      this.distance = 2.75;
    } else if (preset === "side") {
      this.yaw = Math.PI * 0.5;
      this.pitch = 0.10;
      this.distance = 2.85;
    } else if (preset === "top") {
      this.yaw = 0.0;
      this.pitch = 1.38;
      this.distance = 4.2;
    } else if (preset === "face") {
      this.yaw = 0.12;
      this.pitch = 0.05;
      this.distance = 0.72;
      this.followRoot = true;
    } else {
      this.yaw = 0.36;
      this.pitch = 0.16;
      this.distance = 2.85;
      this.followRoot = true;
    }
    this.render();
  }

  setSkeleton(skel) {
    this.skel = skel;
    this.frameIndex = 0;
    this.followRoot = true;
    this._recomputeRestAlignment();
    this._rebuildSkeletonPool();

    if (skel && skel.positions && skel.positions.length > 0) {
      const f0 = skel.positions[0];
      let minY = Infinity, maxY = -Infinity;
      for (const p of f0) {
        if (p[1] < minY) minY = p[1];
        if (p[1] > maxY) maxY = p[1];
      }
      const spanY = maxY - minY;
      if (skel.is_face_only || (spanY > 0 && spanY < 0.65)) {
        this._activePreset = "face";
        this.distance = 0.72;
        this.yaw = 0.12;
        this.pitch = 0.05;
      } else {
        this._activePreset = "persp";
        this.distance = 2.85;
        this.yaw = 0.36;
        this.pitch = 0.16;
      }
    } else {
      this._activePreset = "persp";
      this.target = [0, 0.90, 0];
      this.distance = 2.75;
      this.yaw = 0.28;
      this.pitch = 0.14;
    }
    this.render();
  }

  setFrame(videoFrame, startFrame = 0) {
    this.frameIndex = Math.max(0, videoFrame - startFrame);
    this.render();
  }

  resize() {
    if (!this.canvas || !this.canvas.parentElement) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    this._w = w;
    this._h = h;
    if (this.renderer && this.camera) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    } else if (this._fallback2d) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
    }
  }

  render() {
    this.resize();
    if (!this._ready || !this.renderer || !this.scene || !this.camera) {
      if (this._fallback2d) this._renderFallback2d();
      return;
    }

    // Resolve active frame's joint array
    let pts = null;
    let idx = 0;
    if (this.skel && this.skel.positions && this.skel.positions.length > 0) {
      const stride = Math.max(1, this.skel.stride || 1);
      idx = Math.max(0, Math.min(Math.floor(this.frameIndex / stride), this.skel.positions.length - 1));
      pts = this.skel.positions[idx];
    }

    // Drive rigged 3D character + skeleton overlay + foot rings
    this._applyPoseToCharacter(idx, pts);
    this._updateSkeletonMeshes(pts);
    this._updateFootRings(pts);

    // Update shadow toggle cleanly
    if (this.shadowPlane) this.shadowPlane.visible = this.showShadow;

    // Follow camera smoothly on character Hips (or Head in Face close-up preset!)
    if (this.followRoot) {
      if (this._activePreset === "face" && this.charBones.has("Head")) {
        const headB = this.charBones.get("Head");
        this.charRoot.updateMatrixWorld(true);
        const hp = new this.THREE.Vector3();
        headB.getWorldPosition(hp);
        this.target = [hp.x, hp.y + 0.05, hp.z];
      } else if (pts && pts[this.skel.hip_index]) {
        const hp = pts[this.skel.hip_index];
        const s = this.heightScale;
        this.target = [hp[0] * s, Math.max(0.62, hp[1] * s * 0.96), hp[2] * s];
      } else {
        this.target = [0, 0.90, 0];
      }
    }

    // Keep studio grid & directional key light centered near the moving performer
    const gx = Math.floor(this.target[0]);
    const gz = Math.floor(this.target[2]);
    if (this.gridGroup) {
      this.gridGroup.position.set(gx, 0, gz);
    }
    if (this.keyLight) {
      this.keyLight.position.set(this.target[0] + 2.4, 4.4, this.target[2] + 3.2);
      this.keyLight.target.position.set(this.target[0], 0.85, this.target[2]);
      this.keyLight.target.updateMatrixWorld();
    }

    // Position perspective camera from spherical orbit coordinates
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    this.camera.position.set(
      this.target[0] + this.distance * cp * sy,
      this.target[1] + this.distance * sp,
      this.target[2] + this.distance * cp * cy
    );
    this.camera.lookAt(this.target[0], this.target[1], this.target[2]);

    this.renderer.render(this.scene, this.camera);
  }

  _renderFallback2d() {
    const ctx = this._fallback2d;
    if (!ctx) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.fillStyle = "#0b0f18";
    ctx.fillRect(0, 0, w, h);
    if (this._webglError) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("WebGL2 unavailable: " + this._webglError, w * 0.5, h * 0.5);
    }
  }
}

window.RokokoStage3D = RokokoStage3D;
