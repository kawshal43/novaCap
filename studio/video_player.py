"""OpenCV + Pillow interactive video/overlay preview player with In/Out trim."""
from dataclasses import dataclass
import os
import tkinter as tk
from tkinter import ttk
from typing import Callable

import cv2
from PIL import Image, ImageTk

from .theme import PALETTE, FONT_UI, FONT_UI_BOLD, FONT_SMALL, FONT_MONO, make_button


@dataclass
class VideoMeta:
    path: str
    width: int = 0
    height: int = 0
    fps: float = 30.0
    frame_count: int = 0

    @property
    def duration_sec(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def probe_video(path: str) -> VideoMeta:
    """Inspect a video file with OpenCV and immediately release the handle."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return VideoMeta(path=path)
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return VideoMeta(path=path, width=w, height=h, fps=fps, frame_count=max(0, n))
    finally:
        cap.release()


def _fmt_time(frame: int, fps: float) -> str:
    sec = frame / fps if fps > 0 else 0.0
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


class VideoPreviewWidget(tk.Frame):
    """Zero-VRAM OpenCV + Tk canvas viewport with Source/Preview/Overlay switching & trim."""

    def __init__(self, parent, on_trim_changed: Callable[[int, int], None] | None = None):
        p = PALETTE
        super().__init__(parent, bg=p["bg_card"], highlightbackground=p["border"], highlightthickness=1)
        self._on_trim_changed = on_trim_changed

        self._sources: dict[str, str] = {"source": "", "preview": "", "overlay": ""}
        self._active_mode = "source"
        self._cap: cv2.VideoCapture | None = None
        self._meta = VideoMeta(path="")
        self._source_meta = VideoMeta(path="")
        self._cur_frame = 0
        self._playing = False
        self._after_id: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._last_bgr = None
        self._scrubbing = False

        # Trim range (in Source video frame coordinates; end_frame inclusive)
        self.trim_in = 0
        self.trim_out = 0

        self._build_ui()

    def _build_ui(self):
        p = PALETTE
        # Top bar: mode switcher + resolution info
        top = tk.Frame(self, bg=p["bg_card"])
        top.pack(fill="x", padx=10, pady=(8, 4))

        self._mode_btns: dict[str, tk.Button] = {}
        for mode, label in (
            ("source", "Source Video"),
            ("preview", "Analyze Preview"),
            ("overlay", "Mocap Overlay"),
        ):
            btn = make_button(
                top,
                label,
                command=lambda m=mode: self.switch_mode(m),
                kind="secondary",
                padx=10,
                pady=4,
            )
            btn.pack(side="left", padx=(0, 6))
            self._mode_btns[mode] = btn

        self._info_lbl = tk.Label(
            top,
            text="No video loaded",
            bg=p["bg_card"],
            fg=p["text_dim"],
            font=FONT_SMALL,
            anchor="e",
        )
        self._info_lbl.pack(side="right", fill="x", expand=True)

        # Video canvas
        self._canvas = tk.Canvas(
            self,
            bg=p["canvas_bg"],
            highlightthickness=1,
            highlightbackground=p["border"],
            bd=0,
            height=420,
        )
        self._canvas.pack(fill="both", expand=True, padx=10, pady=4)
        self._canvas.bind("<Configure>", lambda _e: self._render_last_frame())
        self._draw_placeholder("Load a video file to preview, analyze, and capture")

        # Scrubber slider
        scrub_row = tk.Frame(self, bg=p["bg_card"])
        scrub_row.pack(fill="x", padx=10, pady=(4, 2))

        self._scrub_var = tk.DoubleVar(value=0)
        self._scrub = ttk.Scale(
            scrub_row,
            from_=0,
            to=100,
            orient="horizontal",
            variable=self._scrub_var,
            style="Card.Horizontal.TScale",
            command=self._on_scrub,
        )
        self._scrub.pack(fill="x", expand=True)

        # Transport + Trim bar
        ctrl = tk.Frame(self, bg=p["bg_card"])
        ctrl.pack(fill="x", padx=10, pady=(4, 8))

        self._btn_play = make_button(ctrl, "▶ Play", command=self.toggle_play, kind="primary", padx=12, pady=4)
        self._btn_play.pack(side="left", padx=(0, 4))
        make_button(ctrl, "◀ -1", command=lambda: self.step(-1), padx=8, pady=4).pack(side="left", padx=2)
        make_button(ctrl, "+1 ▶", command=lambda: self.step(1), padx=8, pady=4).pack(side="left", padx=2)
        make_button(ctrl, "-10", command=lambda: self.step(-10), padx=7, pady=4).pack(side="left", padx=2)
        make_button(ctrl, "+10", command=lambda: self.step(10), padx=7, pady=4).pack(side="left", padx=2)

        self._frame_lbl = tk.Label(
            ctrl,
            text="Frame 0 / 0  (00:00.00)",
            bg=p["bg_card"],
            fg=p["text"],
            font=FONT_MONO,
        )
        self._frame_lbl.pack(side="left", padx=12)

        # Right side: trim buttons
        make_button(ctrl, "Reset", command=self.reset_trim, padx=8, pady=4).pack(side="right", padx=(4, 0))
        make_button(ctrl, "Set Out ]", command=self.set_trim_out, padx=8, pady=4).pack(side="right", padx=2)
        make_button(ctrl, "[ Set In", command=self.set_trim_in, padx=8, pady=4).pack(side="right", padx=2)

        self._trim_lbl = tk.Label(
            ctrl,
            text="Range: Full Clip",
            bg=p["bg_card"],
            fg=p["text_dim"],
            font=FONT_SMALL,
        )
        self._trim_lbl.pack(side="right", padx=10)
        self._refresh_mode_buttons()

    def _draw_placeholder(self, text: str):
        p = PALETTE
        self._canvas.delete("all")
        w = max(self._canvas.winfo_width(), 400)
        h = max(self._canvas.winfo_height(), 240)
        self._canvas.create_text(
            w // 2,
            h // 2,
            text=text,
            fill=p["text_muted"],
            font=("Segoe UI", 11),
            justify="center",
        )

    def set_sources(self, source: str = "", preview: str = "", overlay: str = "", prefer: str | None = None):
        """Update available video tracks and open the preferred track."""
        self.stop_play()
        self._sources["source"] = source if (source and os.path.isfile(source)) else ""
        self._sources["preview"] = preview if (preview and os.path.isfile(preview)) else ""
        self._sources["overlay"] = overlay if (overlay and os.path.isfile(overlay)) else ""

        if self._sources["source"]:
            self._source_meta = probe_video(self._sources["source"])
            if self.trim_out <= 0 or self.trim_out >= self._source_meta.frame_count:
                self.trim_in = 0
                self.trim_out = max(0, self._source_meta.frame_count - 1)
        else:
            self._source_meta = VideoMeta(path="")
            self.trim_in = 0
            self.trim_out = 0

        target = prefer or self._active_mode
        if not self._sources.get(target):
            for fallback in ("overlay", "preview", "source"):
                if self._sources.get(fallback):
                    target = fallback
                    break
        self._refresh_mode_buttons()
        self._update_trim_label()
        if self._sources.get(target):
            self.switch_mode(target, force_reload=True)
        else:
            self.close_video()
            self._draw_placeholder("Load a video file to preview, analyze, and capture")

    def set_trim(self, start_frame: int, max_frames: int):
        total = self._source_meta.frame_count
        if total <= 0:
            self.trim_in, self.trim_out = 0, 0
        else:
            self.trim_in = max(0, min(start_frame, total - 1))
            if max_frames > 0:
                self.trim_out = max(self.trim_in, min(self.trim_in + max_frames - 1, total - 1))
            else:
                self.trim_out = total - 1
        self._update_trim_label()

    def get_trim_args(self) -> tuple[int, int]:
        """Return (start_frame, max_frames) where max_frames=0 means full remaining clip."""
        total = self._source_meta.frame_count
        if total <= 0:
            return 0, 0
        if self.trim_in == 0 and self.trim_out >= total - 1:
            return 0, 0
        return self.trim_in, max(1, self.trim_out - self.trim_in + 1)

    def get_selected_frame_count(self) -> int:
        total = self._source_meta.frame_count
        if total <= 0:
            return 0
        start, max_f = self.get_trim_args()
        return max_f if max_f > 0 else max(0, total - start)

    def set_trim_in(self):
        if self._active_mode != "source" or self._source_meta.frame_count <= 0:
            return
        self.trim_in = min(self._cur_frame, self.trim_out)
        self._update_trim_label()
        if self._on_trim_changed:
            self._on_trim_changed(*self.get_trim_args())

    def set_trim_out(self):
        if self._active_mode != "source" or self._source_meta.frame_count <= 0:
            return
        self.trim_out = max(self._cur_frame, self.trim_in)
        self._update_trim_label()
        if self._on_trim_changed:
            self._on_trim_changed(*self.get_trim_args())

    def reset_trim(self):
        self.trim_in = 0
        self.trim_out = max(0, self._source_meta.frame_count - 1)
        self._update_trim_label()
        if self._on_trim_changed:
            self._on_trim_changed(*self.get_trim_args())

    def _update_trim_label(self):
        total = self._source_meta.frame_count
        if total <= 0:
            self._trim_lbl.configure(text="Range: —")
            return
        start, max_f = self.get_trim_args()
        if start == 0 and max_f == 0:
            self._trim_lbl.configure(text=f"Range: Full ({total}f · {_fmt_time(total, self._source_meta.fps)})")
        else:
            count = self.get_selected_frame_count()
            self._trim_lbl.configure(
                text=f"Trim: {self.trim_in}–{self.trim_out} ({count}f · {_fmt_time(count, self._source_meta.fps)})"
            )

    def _refresh_mode_buttons(self):
        p = PALETTE
        for mode, btn in self._mode_btns.items():
            avail = bool(self._sources.get(mode))
            if not avail:
                btn.configure(state="disabled", bg=p["bg_panel"], fg=p["text_muted"], highlightbackground=p["border"])
            elif mode == self._active_mode:
                btn.configure(state="normal", bg=p["accent"], fg="#FFFFFF", highlightbackground=p["accent"])
            else:
                btn.configure(state="normal", bg=p["bg_input"], fg=p["text"], highlightbackground=p["border"])

    def switch_mode(self, mode: str, force_reload: bool = False):
        path = self._sources.get(mode, "")
        if not path or not os.path.isfile(path):
            return
        if mode == self._active_mode and not force_reload and self._cap is not None:
            return
        self._active_mode = mode
        self._refresh_mode_buttons()
        self._open_video(path)

    def _open_video(self, path: str):
        self.close_video()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self._draw_placeholder(f"Could not open:\n{os.path.basename(path)}")
            return
        self._cap = cap
        self._meta = probe_video(path)
        self._cur_frame = 0
        max_idx = max(1, self._meta.frame_count - 1)
        self._scrub.configure(from_=0, to=max_idx)
        self._info_lbl.configure(
            text=f"{os.path.basename(path)}   |   {self._meta.width}×{self._meta.height}   |   {self._meta.fps:.2f} fps   |   {self._meta.frame_count} frames"
        )
        self.seek(0)

    def close_video(self):
        self.stop_play()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._last_bgr = None

    def seek(self, frame_idx: int):
        if self._cap is None or self._meta.frame_count <= 0:
            return
        frame_idx = max(0, min(int(frame_idx), self._meta.frame_count - 1))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = self._cap.read()
        if ok and bgr is not None:
            self._cur_frame = frame_idx
            self._last_bgr = bgr
            self._render_last_frame()
            self._scrubbing = True
            self._scrub_var.set(frame_idx)
            self._scrubbing = False
            self._frame_lbl.configure(
                text=f"Frame {frame_idx} / {self._meta.frame_count - 1}  ({_fmt_time(frame_idx, self._meta.fps)})"
            )

    def _on_scrub(self, val):
        if self._scrubbing or self._cap is None:
            return
        self.stop_play()
        self.seek(int(float(val)))

    def step(self, delta: int):
        self.stop_play()
        self.seek(self._cur_frame + delta)

    def toggle_play(self):
        if self._cap is None:
            return
        if self._playing:
            self.stop_play()
        else:
            self._playing = True
            self._btn_play.configure(text="⏸ Pause")
            self._play_tick()

    def stop_play(self):
        self._playing = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if hasattr(self, "_btn_play"):
            self._btn_play.configure(text="▶ Play")

    def _play_tick(self):
        if not self._playing or self._cap is None:
            return
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            # Loop back to start
            self.seek(0)
        else:
            self._cur_frame = min(self._cur_frame + 1, max(0, self._meta.frame_count - 1))
            self._last_bgr = bgr
            self._render_last_frame()
            self._scrubbing = True
            self._scrub_var.set(self._cur_frame)
            self._scrubbing = False
            self._frame_lbl.configure(
                text=f"Frame {self._cur_frame} / {self._meta.frame_count - 1}  ({_fmt_time(self._cur_frame, self._meta.fps)})"
            )
        delay_ms = max(15, int(1000.0 / max(1.0, self._meta.fps)))
        self._after_id = self.after(delay_ms, self._play_tick)

    def _render_last_frame(self):
        if self._last_bgr is None:
            return
        cw = self._canvas.winfo_width()
        ch = self._canvas.winfo_height()
        if cw < 20 or ch < 20:
            return
        fh, fw = self._last_bgr.shape[:2]
        if fw <= 0 or fh <= 0:
            return
        scale = min(cw / fw, ch / fh)
        nw = max(1, int(fw * scale))
        nh = max(1, int(fh * scale))
        rgb = cv2.cvtColor(self._last_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(img)
        self._canvas.delete("all")
        self._canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
