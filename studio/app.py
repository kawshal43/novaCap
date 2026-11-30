"""BlendCap Studio — External Windows Desktop App for GPU Video Analysis, Mocap & Blender Bridge."""
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import (
    STUDIO_VERSION,
    ROOT_DIR,
    VENV_PYTHON,
    CHECKPOINTS_DIR,
    TAKES_DIR,
    DEFAULT_BRIDGE_HOST,
    DEFAULT_BRIDGE_PORT,
)
from .theme import (
    PALETTE,
    FONT_UI,
    FONT_UI_BOLD,
    FONT_TITLE,
    FONT_SECTION,
    FONT_SMALL,
    FONT_MONO,
    enable_windows_dpi_awareness,
    apply_dark_title_bar,
    configure_ttk_theme,
    make_button,
    StudioCard,
    ScrollableFrame,
)
from .gpu_monitor import GpuMonitor
from .video_player import VideoPreviewWidget, probe_video
from .takes import (
    TakeManifest,
    create_or_open_take,
    list_takes,
    import_existing_cache_folder,
)
from .runner import CaptureConfig, BvhConfig, ProgressEvent, PipelineRunner
from .bridge_client import BridgeClient, launch_blender


def _fmt_eta(sec: float) -> str:
    if sec < 0:
        return ""
    s = int(round(sec))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"ETA {h:d}:{m:02d}:{s:02d}"
    return f"ETA {m:02d}:{s:02d}"


class BlendCapStudioApp:
    """Main external Windows desktop studio application."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"BlendCap Studio v{STUDIO_VERSION} — External GPU Mocap & Blender Bridge")
        self.root.geometry("1420x880")
        self.root.minsize(1120, 720)

        configure_ttk_theme(self.root)
        apply_dark_title_bar(self.root)

        self._ui_queue: queue.Queue = queue.Queue()
        self._gpu_monitor = GpuMonitor(interval=2.0)
        self._runner = PipelineRunner(
            on_log=lambda line: self._ui_queue.put(("log", line)),
            on_progress=lambda ev: self._ui_queue.put(("progress", ev)),
            on_done=lambda ok, msg, take: self._ui_queue.put(("done", (ok, msg, take))),
        )
        self._take: TakeManifest | None = None
        self._bridge_connected = False
        self._bridge_polling = False
        self._bridge_meshes: list[str] = []
        self._action_buttons: list[tk.Button] = []

        self._init_vars()
        self._build_layout()
        self._refresh_takes_list()
        self._update_estimate()

        self._gpu_monitor.start()
        self._poll_ui_queue()
        self._poll_gpu_bar()
        self._schedule_bridge_poll(immediate=True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # State variables
    # ------------------------------------------------------------------
    def _init_vars(self):
        self.var_video_path = tk.StringVar(value="")

        # Capture & Analyze
        self.var_preview_step = tk.IntVar(value=10)
        self.var_preview_face = tk.BooleanVar(value=False)
        self.var_cap_body = tk.BooleanVar(value=True)
        self.var_cap_face = tk.BooleanVar(value=False)
        self.var_refine_hands = tk.BooleanVar(value=False)
        self.var_make_overlay = tk.BooleanVar(value=True)
        self.var_multi_person = tk.BooleanVar(value=False)
        self.var_backend = tk.StringVar(value="GPU (NVIDIA CUDA)")
        self.var_capture_skip = tk.IntVar(value=0)
        self.var_fov_mode = tk.StringVar(value="First Frame (Fast)")
        self.var_focal_mm = tk.DoubleVar(value=35.0)

        # BVH Post-Process
        self.var_bvh_mode = tk.StringVar(value="body")
        self.var_rest_pose = tk.StringVar(value="tpose")
        self.var_bvh_hands = tk.BooleanVar(value=True)
        self.var_bvh_root = tk.BooleanVar(value=True)
        self.var_foot_lock = tk.BooleanVar(value=True)
        self.var_foot_pin = tk.BooleanVar(value=True)
        self.var_foot_sens = tk.DoubleVar(value=0.50)
        self.var_body_ground = tk.BooleanVar(value=False)
        self.var_feet_floor = tk.BooleanVar(value=False)
        self.var_smooth_on = tk.BooleanVar(value=True)
        self.var_smooth_body = tk.DoubleVar(value=0.23)
        self.var_smooth_root = tk.DoubleVar(value=0.27)
        self.var_smooth_vert = tk.DoubleVar(value=0.08)
        self.var_smooth_head = tk.DoubleVar(value=0.23)
        self.var_smooth_face = tk.DoubleVar(value=0.23)
        self.var_clean_track = tk.BooleanVar(value=False)
        self.var_hold_cropped = tk.BooleanVar(value=False)
        self.var_hand_solver = tk.BooleanVar(value=False)
        self.var_finger_boost = tk.DoubleVar(value=1.0)
        self.var_face_boost = tk.DoubleVar(value=1.0)

        # Bridge
        self.var_bridge_port = tk.IntVar(value=DEFAULT_BRIDGE_PORT)
        self.var_br_import_bvh = tk.BooleanVar(value=True)
        self.var_br_armature_name = tk.StringVar(value="")
        self.var_br_set_retarget = tk.BooleanVar(value=True)
        self.var_br_import_cam = tk.BooleanVar(value=True)
        self.var_br_cam_footage = tk.BooleanVar(value=True)
        self.var_br_import_overlay = tk.BooleanVar(value=False)
        self.var_br_apply_face = tk.BooleanVar(value=False)
        self.var_br_target_mesh = tk.StringVar(value="(Active Mesh)")
        self.var_br_sync_scene = tk.BooleanVar(value=True)

        for v in (self.var_cap_body, self.var_refine_hands, self.var_capture_skip, self.var_backend):
            v.trace_add("write", lambda *_: self._update_estimate())

    # ------------------------------------------------------------------
    # Main UI Construction
    # ------------------------------------------------------------------
    def _build_layout(self):
        p = PALETTE
        # 1. Top Header Bar
        header = tk.Frame(self.root, bg=p["bg_panel"], height=54,
                          highlightbackground=p["border"], highlightthickness=1)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=p["bg_panel"])
        brand.pack(side="left", padx=14)
        tk.Label(brand, text="BLENDCAP STUDIO", bg=p["bg_panel"], fg=p["text"],
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(brand, text="  |  External GPU Mocap & Blender Bridge",
                 bg=p["bg_panel"], fg=p["text_dim"], font=FONT_SMALL).pack(side="left", pady=(2, 0))

        # Right side of header: Bridge Status Pill + GPU Telemetry Strip
        self._bridge_pill = tk.Label(
            header,
            text="○ Blender Offline",
            bg=p["bg_card"],
            fg=p["text_dim"],
            font=FONT_UI_BOLD,
            padx=12,
            pady=4,
            highlightbackground=p["border"],
            highlightthickness=1,
        )
        self._bridge_pill.pack(side="right", padx=(8, 14), pady=10)

        gpu_box = tk.Frame(header, bg=p["bg_card"], highlightbackground=p["border"], highlightthickness=1)
        gpu_box.pack(side="right", padx=6, pady=8)
        self._gpu_text = tk.Label(gpu_box, text="GPU: Detecting...", bg=p["bg_card"],
                                  fg=p["text"], font=FONT_SMALL, padx=8)
        self._gpu_text.pack(side="left", pady=4)
        self._vram_canvas = tk.Canvas(gpu_box, width=92, height=10, bg=p["bg_root"],
                                      highlightthickness=1, highlightbackground=p["border"], bd=0)
        self._vram_canvas.pack(side="left", padx=(0, 8), pady=6)
        self._gpu_warn = tk.Label(gpu_box, text="", bg=p["bg_card"], fg=p["warning"], font=FONT_SMALL)
        self._gpu_warn.pack(side="left", padx=(0, 6))

        # 2. Main Split Body
        paned = tk.PanedWindow(
            self.root,
            orient="horizontal",
            bg=p["bg_root"],
            sashwidth=6,
            sashrelief="flat",
            bd=0,
        )
        paned.pack(fill="both", expand=True, padx=10, pady=10)

        left_pane = tk.Frame(paned, bg=p["bg_root"])
        right_pane = tk.Frame(paned, bg=p["bg_root"])
        paned.add(left_pane, minsize=560, stretch="always")
        paned.add(right_pane, minsize=460, width=520, stretch="never")

        self._build_left_pane(left_pane)
        self._build_right_pane(right_pane)

    def _build_left_pane(self, parent: tk.Frame):
        p = PALETTE
        # Video Source Selector Card
        src_card = StudioCard(parent, pad=8)
        src_card.pack(fill="x", pady=(0, 8))

        row = tk.Frame(src_card.body, bg=p["bg_card"])
        row.pack(fill="x")
        tk.Label(row, text="Video Source:", bg=p["bg_card"], fg=p["text_dim"],
                 font=FONT_UI_BOLD).pack(side="left", padx=(0, 8))
        ent = ttk.Entry(row, textvariable=self.var_video_path)
        ent.pack(side="left", fill="x", expand=True, padx=(0, 6))
        make_button(row, "Browse Video…", command=self._browse_video, kind="primary", padx=10, pady=4).pack(side="left", padx=2)
        make_button(row, "Load Cache…", command=self._import_cache_folder, padx=9, pady=4).pack(side="left", padx=2)
        make_button(row, "Open Folder", command=self._open_take_folder, padx=9, pady=4).pack(side="left", padx=(2, 0))

        # Video Preview Player
        self._player = VideoPreviewWidget(parent, on_trim_changed=self._on_trim_changed)
        self._player.pack(fill="both", expand=True, pady=(0, 8))

        # Progress + Console Card
        prog_card = StudioCard(parent, pad=8)
        prog_card.pack(fill="x")

        prow = tk.Frame(prog_card.body, bg=p["bg_card"])
        prow.pack(fill="x", pady=(0, 4))
        self._prog_stage = tk.Label(prow, text="Idle — Ready on CUDA GPU",
                                    bg=p["bg_card"], fg=p["text"], font=FONT_UI_BOLD, anchor="w")
        self._prog_stage.pack(side="left", fill="x", expand=True)
        self._prog_stats = tk.Label(prow, text="", bg=p["bg_card"], fg=p["accent"], font=FONT_MONO)
        self._prog_stats.pack(side="right", padx=(8, 8))
        self._btn_cancel = make_button(prow, "■ Cancel", command=self._cancel_job, kind="danger", padx=10, pady=3)
        self._btn_cancel.pack(side="right")
        self._btn_cancel.configure(state="disabled")

        self._prog_var = tk.DoubleVar(value=0.0)
        self._prog_bar = ttk.Progressbar(
            prog_card.body,
            variable=self._prog_var,
            maximum=100.0,
            style="Studio.Horizontal.TProgressbar",
        )
        self._prog_bar.pack(fill="x", pady=(0, 6))

        # Compact Live Console Log
        log_wrap = tk.Frame(prog_card.body, bg=p["bg_root"], highlightbackground=p["border"], highlightthickness=1)
        log_wrap.pack(fill="x")
        self._log_text = tk.Text(
            log_wrap,
            height=8,
            bg=p["bg_root"],
            fg="#C8D3E6",
            insertbackground=p["text"],
            font=FONT_MONO,
            relief="flat",
            bd=4,
            wrap="word",
            state="disabled",
        )
        log_sb = ttk.Scrollbar(log_wrap, orient="vertical", command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=log_sb.set)
        self._log_text.pack(side="left", fill="both", expand=True)
        log_sb.pack(side="right", fill="y")

    def _build_right_pane(self, parent: tk.Frame):
        p = PALETTE
        self._notebook = ttk.Notebook(parent)
        self._notebook.pack(fill="both", expand=True)

        tab_cap = ScrollableFrame(self._notebook, bg=p["bg_panel"])
        tab_bvh = ScrollableFrame(self._notebook, bg=p["bg_panel"])
        tab_bridge = ScrollableFrame(self._notebook, bg=p["bg_panel"])
        tab_takes = tk.Frame(self._notebook, bg=p["bg_panel"])

        self._notebook.add(tab_cap, text=" 1. Analyze & Capture ")
        self._notebook.add(tab_bvh, text=" 2. BVH Post-Process ")
        self._notebook.add(tab_bridge, text=" 3. Blender Bridge ")
        self._notebook.add(tab_takes, text=" 4. Takes ")

        self._build_tab_capture(tab_cap.inner)
        self._build_tab_bvh(tab_bvh.inner)
        self._build_tab_bridge(tab_bridge.inner)
        self._build_tab_takes(tab_takes)

    # ------------------------------------------------------------------
    # Tab 1: Analyze & Capture
    # ------------------------------------------------------------------
    def _build_tab_capture(self, parent: tk.Frame):
        p = PALETTE

        # Analyze Card
        c_ana = StudioCard(parent, title="Fast Analyze (Subject Detection Preview)")
        c_ana.pack(fill="x", padx=10, pady=(10, 8))

        r1 = tk.Frame(c_ana.body, bg=p["bg_card"])
        r1.pack(fill="x", pady=(0, 6))
        tk.Label(r1, text="Sample every N frames:", bg=p["bg_card"], fg=p["text_dim"]).pack(side="left")
        ttk.Spinbox(r1, from_=1, to=60, width=6, textvariable=self.var_preview_step).pack(side="left", padx=8)
        ttk.Checkbutton(r1, text="Check Face too", variable=self.var_preview_face,
                        style="Card.TCheckbutton").pack(side="left", padx=8)

        btn_ana = make_button(c_ana.body, "▶ Run Fast Analyze Preview", command=self._run_analyze,
                              kind="secondary", pady=7)
        btn_ana.pack(fill="x", pady=(2, 6))
        self._action_buttons.append(btn_ana)

        self._analyze_lbl = tk.Label(
            c_ana.body,
            text="Run Fast Analyze to verify YOLO11 detects your performer before full GPU capture.",
            bg=p["bg_card"],
            fg=p["text_dim"],
            font=FONT_SMALL,
            anchor="w",
            justify="left",
            wraplength=440,
        )
        self._analyze_lbl.pack(fill="x")

        # Capture Targets Card
        c_tgt = StudioCard(parent, title="Mocap Capture Targets")
        c_tgt.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Checkbutton(c_tgt.body, text="Body + Hands (SAM 3D Body on CUDA GPU)",
                        variable=self.var_cap_body, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_tgt.body, text="Face (MediaPipe ARKit 52 Blendshapes + Face Bones)",
                        variable=self.var_cap_face, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_tgt.body, text="Refine Hand Tracking (2× slower, close-up finger detail)",
                        variable=self.var_refine_hands, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_tgt.body, text="Render 2D Skeleton Overlay Video (overlay.mp4)",
                        variable=self.var_make_overlay, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_tgt.body, text="Multi-Person Tracking (--people)",
                        variable=self.var_multi_person, style="Card.TCheckbutton").pack(anchor="w", pady=2)

        # Speed & Camera Settings Card
        c_spd = StudioCard(parent, title="GPU & Speed Settings")
        c_spd.pack(fill="x", padx=10, pady=(0, 8))

        g = tk.Frame(c_spd.body, bg=p["bg_card"])
        g.pack(fill="x")
        g.columnconfigure(1, weight=1)

        tk.Label(g, text="Compute Backend:", bg=p["bg_card"], fg=p["text_dim"]).grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(
            g,
            textvariable=self.var_backend,
            values=("GPU (NVIDIA CUDA)", "AUTO", "CPU Only"),
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=4)

        tk.Label(g, text="Capture Skip (0 = every frame):", bg=p["bg_card"], fg=p["text_dim"]).grid(row=1, column=0, sticky="w", pady=4)
        skip_row = tk.Frame(g, bg=p["bg_card"])
        skip_row.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=4)
        ttk.Spinbox(skip_row, from_=0, to=5, width=6, textvariable=self.var_capture_skip).pack(side="left")
        tk.Label(skip_row, text="  (1 = 2× faster, 2 = 3× faster)", bg=p["bg_card"],
                 fg=p["text_muted"], font=FONT_SMALL).pack(side="left")

        tk.Label(g, text="Camera FOV Mode:", bg=p["bg_card"], fg=p["text_dim"]).grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(
            g,
            textvariable=self.var_fov_mode,
            values=("First Frame (Fast)", "Every Frame", "Manual Focal (mm)"),
            state="readonly",
        ).grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=4)

        tk.Label(g, text="Manual Focal Length (mm):", bg=p["bg_card"], fg=p["text_dim"]).grid(row=3, column=0, sticky="w", pady=4)
        ttk.Spinbox(g, from_=12.0, to=200.0, increment=1.0, width=8,
                    textvariable=self.var_focal_mm).grid(row=3, column=1, sticky="w", padx=(10, 0), pady=4)

        self._est_lbl = tk.Label(
            c_spd.body,
            text="Estimate: Load a video to calculate GPU capture time.",
            bg=p["accent_soft"],
            fg=p["text"],
            font=FONT_SMALL,
            padx=8,
            pady=6,
            anchor="w",
        )
        self._est_lbl.pack(fill="x", pady=(8, 0))

        # Action Buttons Card
        c_act = StudioCard(parent, title="Run Mocap")
        c_act.pack(fill="x", padx=10, pady=(0, 12))

        b_full = make_button(
            c_act.body,
            "● Capture + Generate BVH (Full Pipeline)",
            command=lambda: self._run_capture(run_bvh_after=True),
            kind="primary",
            pady=9,
        )
        b_full.pack(fill="x", pady=(0, 6))
        self._action_buttons.append(b_full)

        b_cap = make_button(
            c_act.body,
            "● Capture Only (NPZ + Overlay)",
            command=lambda: self._run_capture(run_bvh_after=False),
            kind="secondary",
            pady=7,
        )
        b_cap.pack(fill="x")
        self._action_buttons.append(b_cap)

    # ------------------------------------------------------------------
    # Tab 2: BVH Post-Processing
    # ------------------------------------------------------------------
    def _build_tab_bvh(self, parent: tk.Frame):
        p = PALETTE

        c_exp = StudioCard(parent, title="Export & Rest Pose")
        c_exp.pack(fill="x", padx=10, pady=(10, 8))

        g = tk.Frame(c_exp.body, bg=p["bg_card"])
        g.pack(fill="x")
        g.columnconfigure(1, weight=1)

        tk.Label(g, text="Export Mode:", bg=p["bg_card"], fg=p["text_dim"]).grid(row=0, column=0, sticky="w", pady=3)
        ttk.Combobox(g, textvariable=self.var_bvh_mode,
                     values=("body", "both", "face", "hands", "root"),
                     state="readonly").grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=3)

        tk.Label(g, text="Rest Pose:", bg=p["bg_card"], fg=p["text_dim"]).grid(row=1, column=0, sticky="w", pady=3)
        ttk.Combobox(g, textvariable=self.var_rest_pose,
                     values=("tpose", "frame0"),
                     state="readonly").grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=3)

        row_cb = tk.Frame(c_exp.body, bg=p["bg_card"])
        row_cb.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(row_cb, text="Include Finger Bones", variable=self.var_bvh_hands,
                        style="Card.TCheckbutton").pack(side="left", padx=(0, 14))
        ttk.Checkbutton(row_cb, text="Root Locomotion", variable=self.var_bvh_root,
                        style="Card.TCheckbutton").pack(side="left")

        # Foot Locking & Grounding
        c_foot = StudioCard(parent, title="Foot Locking & Grounding")
        c_foot.pack(fill="x", padx=10, pady=(0, 8))

        r1 = tk.Frame(c_foot.body, bg=p["bg_card"])
        r1.pack(fill="x")
        ttk.Checkbutton(r1, text="Foot Lock", variable=self.var_foot_lock,
                        style="Card.TCheckbutton").pack(side="left", padx=(0, 14))
        ttk.Checkbutton(r1, text="Foot Pin (Anti-Footskate)", variable=self.var_foot_pin,
                        style="Card.TCheckbutton").pack(side="left")

        r2 = tk.Frame(c_foot.body, bg=p["bg_card"])
        r2.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(r2, text="Body Grounding", variable=self.var_body_ground,
                        style="Card.TCheckbutton").pack(side="left", padx=(0, 14))
        ttk.Checkbutton(r2, text="Feet Define Floor", variable=self.var_feet_floor,
                        style="Card.TCheckbutton").pack(side="left")

        r3 = tk.Frame(c_foot.body, bg=p["bg_card"])
        r3.pack(fill="x", pady=(6, 0))
        tk.Label(r3, text="Foot Sensitivity:", bg=p["bg_card"], fg=p["text_dim"]).pack(side="left")
        ttk.Spinbox(r3, from_=0.1, to=1.0, increment=0.05, width=7,
                    textvariable=self.var_foot_sens).pack(side="left", padx=8)

        # Smoothing & Cleanup
        c_sm = StudioCard(parent, title="Smoothing & Tracking Cleanup (seconds)")
        c_sm.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Checkbutton(c_sm.body, text="Enable Smoothing", variable=self.var_smooth_on,
                        style="Card.TCheckbutton").pack(anchor="w", pady=(0, 4))

        sg = tk.Frame(c_sm.body, bg=p["bg_card"])
        sg.pack(fill="x")
        for idx, (lbl, var) in enumerate((
            ("Body Rot:", self.var_smooth_body),
            ("Root XZ:", self.var_smooth_root),
            ("Vertical:", self.var_smooth_vert),
            ("Head/Neck:", self.var_smooth_head),
            ("Face:", self.var_smooth_face),
        )):
            r, col = divmod(idx, 2)
            tk.Label(sg, text=lbl, bg=p["bg_card"], fg=p["text_dim"]).grid(row=r, column=col * 2, sticky="w", pady=2)
            ttk.Spinbox(sg, from_=0.0, to=1.0, increment=0.02, width=7, textvariable=var).grid(
                row=r, column=col * 2 + 1, sticky="w", padx=(4, 14), pady=2
            )

        rc = tk.Frame(c_sm.body, bg=p["bg_card"])
        rc.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(rc, text="Clean Tracking Glitches", variable=self.var_clean_track,
                        style="Card.TCheckbutton").pack(side="left", padx=(0, 12))
        ttk.Checkbutton(rc, text="Hold Cropped Limbs", variable=self.var_hold_cropped,
                        style="Card.TCheckbutton").pack(side="left")

        # Hands & Face Boost
        c_hf = StudioCard(parent, title="Hands & Face Amplification")
        c_hf.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Checkbutton(c_hf.body, text="Rebuild Finger Motion (Experimental Hand Solver)",
                        variable=self.var_hand_solver, style="Card.TCheckbutton").pack(anchor="w", pady=(0, 4))

        hf_row = tk.Frame(c_hf.body, bg=p["bg_card"])
        hf_row.pack(fill="x")
        tk.Label(hf_row, text="Finger Curl Boost:", bg=p["bg_card"], fg=p["text_dim"]).pack(side="left")
        ttk.Spinbox(hf_row, from_=1.0, to=4.0, increment=0.2, width=6,
                    textvariable=self.var_finger_boost).pack(side="left", padx=(6, 16))
        tk.Label(hf_row, text="Face Boost:", bg=p["bg_card"], fg=p["text_dim"]).pack(side="left")
        ttk.Spinbox(hf_row, from_=0.5, to=3.0, increment=0.1, width=6,
                    textvariable=self.var_face_boost).pack(side="left", padx=6)

        b_bvh = make_button(parent, "⚙ Generate / Rebuild BVH from Captured NPZ",
                            command=self._run_bvh_only, kind="success", pady=9)
        b_bvh.pack(fill="x", padx=10, pady=(0, 12))
        self._action_buttons.append(b_bvh)

    # ------------------------------------------------------------------
    # Tab 3: Blender Bridge
    # ------------------------------------------------------------------
    def _build_tab_bridge(self, parent: tk.Frame):
        p = PALETTE

        # Connection Card
        c_conn = StudioCard(parent, title="Blender Bridge Connection")
        c_conn.pack(fill="x", padx=10, pady=(10, 8))

        r1 = tk.Frame(c_conn.body, bg=p["bg_card"])
        r1.pack(fill="x", pady=(0, 6))
        tk.Label(r1, text="Port (127.0.0.1):", bg=p["bg_card"], fg=p["text_dim"]).pack(side="left")
        ttk.Spinbox(r1, from_=1024, to=65535, width=7, textvariable=self.var_bridge_port).pack(side="left", padx=8)
        make_button(r1, "↻ Refresh", command=lambda: self._poll_bridge_once(fetch_scene=True),
                    padx=10, pady=4).pack(side="left", padx=4)
        make_button(r1, "🎬 Launch Blender", command=self._launch_blender,
                    kind="secondary", padx=10, pady=4).pack(side="right")

        self._bridge_detail_lbl = tk.Label(
            c_conn.body,
            text="Checking localhost bridge on 127.0.0.1:19876...",
            bg=p["bg_input"],
            fg=p["text_dim"],
            font=FONT_SMALL,
            anchor="w",
            justify="left",
            padx=8,
            pady=6,
            wraplength=430,
        )
        self._bridge_detail_lbl.pack(fill="x")

        # Current Take Artifacts Card
        c_art = StudioCard(parent, title="Ready Mocap Data (Current Take)")
        c_art.pack(fill="x", padx=10, pady=(0, 8))
        self._take_payload_lbl = tk.Label(
            c_art.body,
            text="No take loaded yet.",
            bg=p["bg_card"],
            fg=p["text_dim"],
            font=FONT_MONO,
            anchor="w",
            justify="left",
            wraplength=430,
        )
        self._take_payload_lbl.pack(fill="x")

        # Bridge Push Options Card
        c_opt = StudioCard(parent, title="Import Options in Blender")
        c_opt.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Checkbutton(c_opt.body, text="Import BVH Armature (BlendCap bone shaping + tags)",
                        variable=self.var_br_import_bvh, style="Card.TCheckbutton").pack(anchor="w", pady=2)

        nr = tk.Frame(c_opt.body, bg=p["bg_card"])
        nr.pack(fill="x", pady=(2, 4))
        tk.Label(nr, text="Armature Name (optional):", bg=p["bg_card"], fg=p["text_dim"]).pack(side="left")
        ttk.Entry(nr, textvariable=self.var_br_armature_name).pack(side="left", fill="x", expand=True, padx=(8, 0))

        ttk.Checkbutton(c_opt.body, text="Auto-assign as BlendCap Retargeting Source",
                        variable=self.var_br_set_retarget, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_opt.body, text="Import Matched Capture Camera (lens + world pose)",
                        variable=self.var_br_import_cam, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_opt.body, text="Show Source Video as Camera Background",
                        variable=self.var_br_cam_footage, style="Card.TCheckbutton").pack(anchor="w", padx=(18, 0), pady=2)
        ttk.Checkbutton(c_opt.body, text="Load 2D Skeleton Overlay Plane in 3D Viewport",
                        variable=self.var_br_import_overlay, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        ttk.Checkbutton(c_opt.body, text="Sync Blender Scene FPS & Frame Range",
                        variable=self.var_br_sync_scene, style="Card.TCheckbutton").pack(anchor="w", pady=2)

        ttk.Separator(c_opt.body, orient="horizontal").pack(fill="x", pady=6)
        ttk.Checkbutton(c_opt.body, text="Apply ARKit 52 Face Shape Keys to Mesh:",
                        variable=self.var_br_apply_face, style="Card.TCheckbutton").pack(anchor="w", pady=2)
        self._mesh_combo = ttk.Combobox(
            c_opt.body,
            textvariable=self.var_br_target_mesh,
            values=("(Active Mesh)",),
            state="readonly",
        )
        self._mesh_combo.pack(fill="x", padx=(18, 0), pady=(2, 4))

        # Push Button + Status Result
        self._btn_push = make_button(
            parent,
            "🚀 Send Mocap Data to Blender",
            command=self._push_to_blender,
            kind="bridge",
            pady=11,
        )
        self._btn_push.pack(fill="x", padx=10, pady=(2, 8))

        self._push_result_lbl = tk.Label(
            parent,
            text="",
            bg=p["bg_panel"],
            fg=p["success"],
            font=FONT_SMALL,
            anchor="w",
            justify="left",
            wraplength=440,
        )
        self._push_result_lbl.pack(fill="x", padx=12, pady=(0, 12))

    # ------------------------------------------------------------------
    # Tab 4: Takes Library
    # ------------------------------------------------------------------
    def _build_tab_takes(self, parent: tk.Frame):
        p = PALETTE
        top = tk.Frame(parent, bg=p["bg_panel"])
        top.pack(fill="x", padx=10, pady=(10, 6))
        make_button(top, "↻ Refresh", command=self._refresh_takes_list, padx=10, pady=4).pack(side="left", padx=(0, 6))
        make_button(top, "Load Selected", command=self._load_selected_take, kind="primary", padx=10, pady=4).pack(side="left", padx=2)
        make_button(top, "Import Blendcap_Cache…", command=self._import_cache_folder, padx=10, pady=4).pack(side="left", padx=6)
        make_button(top, "Open Takes Dir", command=self._open_takes_root, padx=10, pady=4).pack(side="right")

        wrap = tk.Frame(parent, bg=p["bg_panel"])
        wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self._takes_tree = ttk.Treeview(
            wrap,
            columns=("clip", "badges", "frames", "updated"),
            show="headings",
            selectmode="browse",
        )
        self._takes_tree.heading("clip", text="Take Name")
        self._takes_tree.heading("badges", text="Data Ready")
        self._takes_tree.heading("frames", text="Frames")
        self._takes_tree.heading("updated", text="Updated")
        self._takes_tree.column("clip", width=165, anchor="w")
        self._takes_tree.column("badges", width=140, anchor="w")
        self._takes_tree.column("frames", width=65, anchor="center")
        self._takes_tree.column("updated", width=120, anchor="e")

        sb = ttk.Scrollbar(wrap, orient="vertical", command=self._takes_tree.yview)
        self._takes_tree.configure(yscrollcommand=sb.set)
        self._takes_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._takes_tree.bind("<Double-1>", lambda _e: self._load_selected_take())
        self._takes_map: dict[str, TakeManifest] = {}

    # ------------------------------------------------------------------
    # Video & Take Handlers
    # ------------------------------------------------------------------
    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Video File for Mocap",
            filetypes=[
                ("Video Files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        self._load_video(path)

    def _load_video(self, path: str):
        meta = probe_video(path)
        if meta.frame_count <= 0:
            messagebox.showerror("Invalid Video", f"OpenCV could not read video frames from:\n{path}")
            return
        take = create_or_open_take(
            path,
            meta={
                "fps": meta.fps,
                "frames": meta.frame_count,
                "width": meta.width,
                "height": meta.height,
            },
        )
        self._activate_take(take, prefer_mode="source")
        self._refresh_takes_list()

    def _import_cache_folder(self):
        folder = filedialog.askdirectory(title="Select BlendCap Capture_* Folder or Take Folder")
        if not folder:
            return
        take = import_existing_cache_folder(folder)
        if take.video_path and os.path.isfile(take.video_path) and take.video_frames <= 0:
            meta = probe_video(take.video_path)
            take.video_fps = meta.fps
            take.video_frames = meta.frame_count
            take.video_width = meta.width
            take.video_height = meta.height
        self._activate_take(take, prefer_mode="overlay")
        self._append_log(f"[Studio] Loaded capture folder: {folder}")

    def _activate_take(self, take: TakeManifest, prefer_mode: str = "source"):
        take.refresh_artifacts()
        self._take = take
        self.var_video_path.set(take.video_path)
        self._player.set_sources(
            source=take.video_path,
            preview=take.preview_mp4,
            overlay=take.overlay_mp4,
            prefer=prefer_mode,
        )
        self._player.set_trim(take.start_frame, take.max_frames)
        self.var_br_armature_name.set(take.bvh_stem or f"{take.clip_name}_BHR")
        self._refresh_take_summary_ui()
        self._update_estimate()

    def _on_trim_changed(self, start_frame: int, max_frames: int):
        if self._take is not None:
            self._take.start_frame = start_frame
            self._take.max_frames = max_frames
            self._take.save()
        self._update_estimate()

    def _refresh_take_summary_ui(self):
        p = PALETTE
        if self._take is None:
            self._take_payload_lbl.configure(text="No take loaded yet.")
            return
        t = self._take
        t.refresh_artifacts()

        # Analyze card summary
        ana = t.analyze_summary or {}
        if "coverage_pct" in ana:
            cov = ana["coverage_pct"]
            det = ana.get("detected_frames", "?")
            tot = ana.get("sampled_frames", "?")
            color = p["success"] if cov >= 90 else (p["warning"] if cov >= 65 else p["danger"])
            self._analyze_lbl.configure(
                text=f"Analyze result: {det}/{tot} sampled frames detected ({cov:.1f}% coverage).",
                fg=color,
            )
        elif t.preview_mp4:
            self._analyze_lbl.configure(text="Analyze preview ready — switch viewport to 'Analyze Preview'.", fg=p["success"])
        else:
            self._analyze_lbl.configure(
                text="Run Fast Analyze to verify YOLO11 detects your performer before full GPU capture.",
                fg=p["text_dim"],
            )

        # Bridge payload summary
        lines = [
            f"Take:     {t.clip_name}",
            f"BVH:      {'OK  ' + Path(t.bvh_path).name if t.bvh_path else '—  (Generate BVH first)'}",
            f"Body NPZ: {'OK  mhr_frames.npz' if t.body_npz else '—'}",
            f"Face NPZ: {'OK  face_frames.npz' if t.face_npz else '—'}",
            f"Camera:   {'OK  camera.json' if t.camera_json else '—'}",
            f"Overlay:  {'OK  ' + Path(t.overlay_mp4).name if t.overlay_mp4 else '—'}",
        ]
        self._take_payload_lbl.configure(text="\n".join(lines), fg=p["text"])

        if t.face_npz and os.path.isfile(t.face_npz) and self.var_bvh_mode.get() == "body":
            pass  # keep user choice intact

    def _update_estimate(self):
        if self._take is None or self._player.get_selected_frame_count() <= 0:
            self._est_lbl.configure(text="Estimate: Load a video to calculate GPU capture time.")
            return
        frames = self._player.get_selected_frame_count()
        skip = max(0, int(self.var_capture_skip.get() or 0))
        eff_frames = max(1, (frames + skip) // (skip + 1))
        backend = self.var_backend.get()
        if not self.var_cap_body.get():
            sec = frames * 0.04
            self._est_lbl.configure(text=f"Face-only estimate: ~{sec:.0f}s for {frames} frames (CPU MediaPipe)")
            return
        if "CPU" in backend:
            sec_per_f = 18.0
        elif self.var_refine_hands.get():
            sec_per_f = 0.55
        else:
            sec_per_f = 0.24
        est_sec = eff_frames * sec_per_f + 12.0  # + model load
        m, s = divmod(int(est_sec), 60)
        self._est_lbl.configure(
            text=f"Est. GPU time: ~{m}m {s:02d}s  ({eff_frames} inferred frames @ ~{sec_per_f:.2f}s/f on RTX 3060 Ti)"
        )

    def _refresh_takes_list(self):
        for iid in self._takes_tree.get_children():
            self._takes_tree.delete(iid)
        self._takes_map.clear()
        for t in list_takes():
            iid = t.take_dir
            self._takes_map[iid] = t
            self._takes_tree.insert(
                "",
                "end",
                iid=iid,
                values=(t.clip_name, t.badges(), t.video_frames or "—", t.updated_at),
            )

    def _load_selected_take(self):
        sel = self._takes_tree.selection()
        if not sel:
            return
        take = self._takes_map.get(sel[0])
        if take is not None:
            self._activate_take(take, prefer_mode="overlay")
            self._notebook.select(2 if take.bvh_path else 0)

    def _open_take_folder(self):
        target = self._take.take_dir if self._take else str(TAKES_DIR)
        Path(target).mkdir(parents=True, exist_ok=True)
        os.startfile(target)

    def _open_takes_root(self):
        TAKES_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(TAKES_DIR))

    # ------------------------------------------------------------------
    # Pipeline Actions
    # ------------------------------------------------------------------
    def _ensure_take_with_video(self) -> TakeManifest | None:
        vpath = self.var_video_path.get().strip()
        if not vpath or not os.path.isfile(vpath):
            messagebox.showwarning("No Video Selected", "Please select a valid video file first.")
            return None
        if self._take is None or os.path.normcase(self._take.video_path) != os.path.normcase(vpath):
            self._load_video(vpath)
        if self._take is not None:
            start_f, max_f = self._player.get_trim_args()
            self._take.start_frame = start_f
            self._take.max_frames = max_f
            self._take.save()
        return self._take

    def _read_capture_config(self) -> CaptureConfig:
        b_label = self.var_backend.get()
        backend = "CPU" if "CPU" in b_label else ("GPU" if "GPU" in b_label else "AUTO")
        f_label = self.var_fov_mode.get()
        fov = "EVERY" if "Every" in f_label else ("MANUAL" if "Manual" in f_label else "FIRST")
        return CaptureConfig(
            capture_body=bool(self.var_cap_body.get()),
            capture_face=bool(self.var_cap_face.get()),
            refine_hands=bool(self.var_refine_hands.get()),
            make_overlay=bool(self.var_make_overlay.get()),
            backend=backend,
            capture_skip=max(0, int(self.var_capture_skip.get() or 0)),
            fov_mode=fov,
            focal_mm=float(self.var_focal_mm.get() or 35.0),
            multi_person=bool(self.var_multi_person.get()),
            preview_step=max(1, int(self.var_preview_step.get() or 10)),
        )

    def _read_bvh_config(self) -> BvhConfig:
        return BvhConfig(
            export_mode=self.var_bvh_mode.get(),
            include_hands=bool(self.var_bvh_hands.get()),
            root_motion=bool(self.var_bvh_root.get()),
            rest_pose=self.var_rest_pose.get(),
            smoothing_enabled=bool(self.var_smooth_on.get()),
            smooth_body=float(self.var_smooth_body.get()),
            smooth_root=float(self.var_smooth_root.get()),
            smooth_vertical=float(self.var_smooth_vert.get()),
            smooth_head=float(self.var_smooth_head.get()),
            smooth_face=float(self.var_smooth_face.get()),
            foot_lock=bool(self.var_foot_lock.get()),
            foot_pin=bool(self.var_foot_pin.get()),
            foot_sensitivity=float(self.var_foot_sens.get()),
            body_grounding=bool(self.var_body_ground.get()),
            feet_define_floor=bool(self.var_feet_floor.get()),
            clean_tracking=bool(self.var_clean_track.get()),
            hold_cropped_limbs=bool(self.var_hold_cropped.get()),
            hand_solver=bool(self.var_hand_solver.get()),
            finger_boost=float(self.var_finger_boost.get()),
            face_boost=float(self.var_face_boost.get()),
        )

    def _set_busy(self, busy: bool, label: str = ""):
        state = "disabled" if busy else "normal"
        for btn in self._action_buttons:
            btn.configure(state=state)
        self._btn_cancel.configure(state="normal" if busy else "disabled")
        if label:
            self._prog_stage.configure(text=label)
        if not busy:
            self._prog_stats.configure(text="")

    def _run_analyze(self):
        take = self._ensure_take_with_video()
        if take is None:
            return
        self._player.close_video()
        cfg = self._read_capture_config()
        cfg.capture_face = bool(self.var_preview_face.get())
        self._prog_var.set(0.0)
        self._set_busy(True, "Analyzing video (YOLO11 Preview)...")
        self._runner.start_analyze(take, cfg)

    def _run_capture(self, run_bvh_after: bool):
        take = self._ensure_take_with_video()
        if take is None:
            return
        self._player.close_video()
        cap_cfg = self._read_capture_config()
        bvh_cfg = self._read_bvh_config()
        if cap_cfg.capture_body and cap_cfg.capture_face and bvh_cfg.export_mode == "body":
            bvh_cfg.export_mode = "both"
            self.var_bvh_mode.set("both")
        elif cap_cfg.capture_face and not cap_cfg.capture_body:
            bvh_cfg.export_mode = "face"
            self.var_bvh_mode.set("face")
        self._prog_var.set(0.0)
        self._set_busy(True, "Starting CUDA mocap pipeline...")
        self._runner.start_capture(take, cap_cfg, bvh_cfg=bvh_cfg, run_bvh_after=run_bvh_after)

    def _run_bvh_only(self):
        if self._take is None:
            messagebox.showwarning("No Take Loaded", "Capture a video or load an existing take first.")
            return
        bvh_cfg = self._read_bvh_config()
        self._prog_var.set(0.0)
        self._set_busy(True, "Generating BVH...")
        self._runner.start_bvh(self._take, bvh_cfg)

    def _cancel_job(self):
        self._runner.cancel()

    # ------------------------------------------------------------------
    # Blender Bridge Operations
    # ------------------------------------------------------------------
    def _client(self) -> BridgeClient:
        return BridgeClient(DEFAULT_BRIDGE_HOST, int(self.var_bridge_port.get() or DEFAULT_BRIDGE_PORT))

    def _schedule_bridge_poll(self, immediate: bool = False):
        if immediate:
            self._poll_bridge_once(fetch_scene=True)
        self.root.after(3500, self._schedule_bridge_poll)

    def _poll_bridge_once(self, fetch_scene: bool = False):
        if self._bridge_polling:
            return
        self._bridge_polling = True
        client = self._client()

        def _worker():
            ok, info = client.health(timeout=1.2)
            scene_data = {}
            if ok and (fetch_scene or not self._bridge_connected):
                ok_s, s = client.scene(timeout=2.0)
                if ok_s:
                    scene_data = s
            self._ui_queue.put(("bridge_status", (ok, info, scene_data)))

        threading.Thread(target=_worker, daemon=True, name="BridgePoll").start()

    def _apply_bridge_status(self, ok: bool, info: dict, scene_data: dict):
        self._bridge_polling = False
        self._bridge_connected = ok
        p = PALETTE
        if ok:
            ver = info.get("blender_version", "?")
            blend = Path(info.get("blend_file") or "Unsaved.blend").name
            bcap = "BlendCap Ready" if info.get("blendcap_enabled") else "Standalone Mode"
            self._bridge_pill.configure(
                text=f"● Blender {ver} Connected",
                bg=p["success_soft"],
                fg=p["success"],
                highlightbackground=p["success"],
            )
            self._bridge_detail_lbl.configure(
                text=f"Connected to Blender {ver} on 127.0.0.1:{info.get('port', self.var_bridge_port.get())}\n"
                     f"Project: {blend}  |  {bcap}",
                fg=p["success"],
            )
            if scene_data:
                meshes = scene_data.get("shapekey_meshes", [])
                vals = ["(Active Mesh)"] + [f"{m['name']} ({m['arkit_matches']} ARKit keys)" for m in meshes]
                self._bridge_meshes = [m["name"] for m in meshes]
                self._mesh_combo.configure(values=vals)
                if self.var_br_target_mesh.get() not in vals:
                    self.var_br_target_mesh.set(vals[1] if len(vals) > 1 else vals[0])
        else:
            self._bridge_pill.configure(
                text="○ Blender Offline",
                bg=p["bg_card"],
                fg=p["text_dim"],
                highlightbackground=p["border"],
            )
            self._bridge_detail_lbl.configure(
                text="Blender Bridge is offline (close Blender during GPU capture to save VRAM, then click Launch Blender to import).",
                fg=p["text_dim"],
            )

    def _launch_blender(self):
        ok, msg = launch_blender()
        self._append_log(f"[Bridge] {msg}")
        if not ok:
            messagebox.showerror("Launch Blender Failed", msg)

    def _push_to_blender(self):
        if self._take is None:
            messagebox.showwarning("No Take", "Load or capture a take first.")
            return
        t = self._take
        t.refresh_artifacts()
        if self.var_br_import_bvh.get() and not t.bvh_path:
            if not (self.var_br_apply_face.get() and t.face_npz):
                messagebox.showwarning("No BVH Yet", "Generate a BVH first (Tab 2) before sending to Blender.")
                return

        mesh_choice = self.var_br_target_mesh.get()
        target_mesh = ""
        if mesh_choice and mesh_choice != "(Active Mesh)":
            target_mesh = mesh_choice.split(" (", 1)[0]

        payload = {
            "clip_name": t.clip_name,
            "take_dir": t.take_dir,
            "video_path": t.video_path,
            "start_frame": t.start_frame,
            "fps": t.video_fps,
            "import_bvh": bool(self.var_br_import_bvh.get() and t.bvh_path),
            "bvh_path": t.bvh_path,
            "armature_name": self.var_br_armature_name.get().strip() or t.bvh_stem or t.clip_name,
            "set_retarget_source": bool(self.var_br_set_retarget.get()),
            "import_camera": bool(self.var_br_import_cam.get() and t.camera_json),
            "camera_json": t.camera_json,
            "show_camera_footage": bool(self.var_br_cam_footage.get()),
            "import_overlay": bool(self.var_br_import_overlay.get() and t.overlay_mp4),
            "overlay_path": t.overlay_mp4,
            "apply_face_shapekeys": bool(self.var_br_apply_face.get() and t.face_npz),
            "face_npz": t.face_npz,
            "target_mesh": target_mesh,
            "face_boost": float(self.var_face_boost.get()),
            "sync_scene": bool(self.var_br_sync_scene.get()),
        }

        self._btn_push.configure(state="disabled", text="Sending to Blender...")
        self._push_result_lbl.configure(text="Pushing mocap data over localhost bridge...", fg=PALETTE["text_dim"])
        client = self._client()

        def _worker():
            ok, res = client.push_take(payload, timeout=60.0)
            self._ui_queue.put(("push_done", (ok, res)))

        threading.Thread(target=_worker, daemon=True, name="BridgePush").start()

    # ------------------------------------------------------------------
    # Periodic UI Queue & Telemetry Pollers
    # ------------------------------------------------------------------
    def _append_log(self, text: str):
        self._log_text.configure(state="normal")
        self._log_text.insert("end", text + "\n")
        # Keep log bounded
        if int(self._log_text.index("end-1c").split(".")[0]) > 600:
            self._log_text.delete("1.0", "150.0")
        self._log_text.see("end")
        self._log_text.configure(state="disabled")

    def _poll_ui_queue(self):
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "progress":
                    ev: ProgressEvent = payload
                    self._prog_var.set(ev.pct)
                    self._prog_stage.configure(text=f"{ev.stage} — {ev.detail}")
                    parts = [f"{ev.pct:4.0f}%"]
                    if ev.fps > 0:
                        parts.append(f"{ev.fps:.2f} fps")
                    eta = _fmt_eta(ev.eta_sec)
                    if eta:
                        parts.append(eta)
                    self._prog_stats.configure(text="  |  ".join(parts))
                elif kind == "done":
                    ok, msg, take = payload
                    self._set_busy(False, f"{'✓' if ok else '✕'} {msg}")
                    self._take = take
                    prefer = "overlay" if take.overlay_mp4 else ("preview" if take.preview_mp4 else "source")
                    self._activate_take(take, prefer_mode=prefer)
                    self._refresh_takes_list()
                    if not ok and "cancel" not in msg.lower():
                        messagebox.showerror("Pipeline Error", msg)
                elif kind == "bridge_status":
                    ok, info, scene_data = payload
                    self._apply_bridge_status(ok, info, scene_data)
                elif kind == "push_done":
                    ok, res = payload
                    self._btn_push.configure(state="normal", text="🚀 Send Mocap Data to Blender")
                    if ok and res.get("ok"):
                        parts = []
                        if res.get("armature"):
                            parts.append(f"Armature: {res['armature']}")
                        if res.get("retarget_source_set"):
                            parts.append("Retarget Source set")
                        if res.get("camera"):
                            parts.append(f"Camera: {res['camera']}")
                        if res.get("face_mesh"):
                            parts.append(f"Face Keys: {res.get('face_keys_matched', 0)} on {res['face_mesh']}")
                        if res.get("overlay"):
                            parts.append("Viewport overlay loaded")
                        summary = "✓ Sent to Blender — " + " · ".join(parts)
                        self._push_result_lbl.configure(text=summary, fg=PALETTE["success"])
                        self._append_log(f"[Bridge] {summary}")
                    else:
                        err = res.get("error", "Could not reach Blender Bridge on 127.0.0.1.")
                        self._push_result_lbl.configure(text=f"✕ {err}", fg=PALETTE["danger"])
                        self._append_log(f"[Bridge ERROR] {err}")
        except queue.Empty:
            pass
        self.root.after(80, self._poll_ui_queue)

    def _poll_gpu_bar(self):
        p = PALETTE
        st = self._gpu_monitor.get()
        if st.available:
            short_name = st.name.replace("NVIDIA GeForce ", "")
            self._gpu_text.configure(
                text=f"{short_name}  |  VRAM {st.vram_used_gb:.1f}/{st.vram_total_gb:.1f} GB  |  GPU {st.gpu_util_pct}%  |  {st.temp_c}°C"
            )
            self._vram_canvas.delete("all")
            w = int(92 * st.vram_ratio)
            bar_col = p["success"] if st.vram_ratio < 0.65 else (p["warning"] if st.vram_ratio < 0.85 else p["danger"])
            self._vram_canvas.create_rectangle(0, 0, w, 10, fill=bar_col, outline="")
            if not self._runner.is_running and st.vram_used_gb >= 2.5:
                self._gpu_warn.configure(text="⚠ High idle VRAM")
            else:
                self._gpu_warn.configure(text="")
        else:
            self._gpu_text.configure(text="GPU: nvidia-smi unavailable")
        self.root.after(1500, self._poll_gpu_bar)

    def _on_close(self):
        if self._runner.is_running:
            if not messagebox.askyesno("Capture Running", "A capture job is still running. Cancel it and exit?"):
                return
            self._runner.cancel()
        self._gpu_monitor.stop()
        self._player.close_video()
        self.root.destroy()


def main():
    enable_windows_dpi_awareness()
    root = tk.Tk()
    BlendCapStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
