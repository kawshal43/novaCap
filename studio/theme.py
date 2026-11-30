"""Modern dark studio theme and Windows 11 DWM integration (0 MB VRAM)."""
import ctypes
import sys
import tkinter as tk
from tkinter import ttk

# Deep Slate Dark Studio Palette
PALETTE = {
    "bg_root": "#0D1017",
    "bg_panel": "#131822",
    "bg_card": "#1A202E",
    "bg_input": "#222A3B",
    "bg_hover": "#2B364C",
    "border": "#2A3447",
    "border_light": "#384661",
    "text": "#EDF2FA",
    "text_dim": "#8E9BB0",
    "text_muted": "#64728A",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "accent_soft": "#1D355C",
    "bridge": "#8B5CF6",
    "bridge_hover": "#7C3AED",
    "success": "#10B981",
    "success_hover": "#059669",
    "success_soft": "#0E362A",
    "warning": "#F59E0B",
    "warning_soft": "#3D2B0B",
    "danger": "#EF4444",
    "danger_hover": "#DC2626",
    "danger_soft": "#3D1518",
    "canvas_bg": "#080A0F",
}

FONT_UI = ("Segoe UI", 9)
FONT_UI_BOLD = ("Segoe UI", 9, "bold")
FONT_TITLE = ("Segoe UI", 12, "bold")
FONT_SECTION = ("Segoe UI", 10, "bold")
FONT_SMALL = ("Segoe UI", 8)
FONT_MONO = ("Consolas", 9)


def enable_windows_dpi_awareness():
    """Enable crisp HiDPI rendering on Windows 10/11 before creating Tk root."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def apply_dark_title_bar(window: tk.Misc):
    """Apply Windows 11 dark title bar and dark caption color via DWM API."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        val = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE: 20 on Win11/20H1+, 19 on older Win10
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
        # DWMWA_CAPTION_COLOR = 35 (COLORREF is 0x00BBGGRR) -> #0D1017
        caption_bgr = ctypes.c_int(0x0017100D)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 35, ctypes.byref(caption_bgr), ctypes.sizeof(caption_bgr)
        )
    except Exception:
        pass


def configure_ttk_theme(root: tk.Tk):
    """Configure a clean, modern dark ttk style with zero legacy white boxes."""
    p = PALETTE
    root.configure(bg=p["bg_root"])
    root.option_add("*Font", FONT_UI)
    root.option_add("*TCombobox*Listbox.background", p["bg_input"])
    root.option_add("*TCombobox*Listbox.foreground", p["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", p["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(".", background=p["bg_panel"], foreground=p["text"],
                    bordercolor=p["border"], darkcolor=p["bg_card"],
                    lightcolor=p["bg_input"], troughcolor=p["bg_root"],
                    fieldbackground=p["bg_input"], font=FONT_UI)

    style.configure("TFrame", background=p["bg_panel"])
    style.configure("Root.TFrame", background=p["bg_root"])
    style.configure("Card.TFrame", background=p["bg_card"])
    style.configure("TLabel", background=p["bg_panel"], foreground=p["text"])
    style.configure("Card.TLabel", background=p["bg_card"], foreground=p["text"])
    style.configure("Dim.TLabel", background=p["bg_card"], foreground=p["text_dim"], font=FONT_SMALL)
    style.configure("PanelDim.TLabel", background=p["bg_panel"], foreground=p["text_dim"], font=FONT_SMALL)
    style.configure("Section.TLabel", background=p["bg_card"], foreground=p["text"], font=FONT_SECTION)

    # Notebook tabs
    style.configure("TNotebook", background=p["bg_panel"], borderwidth=0, tabmargins=(4, 4, 4, 0))
    style.configure(
        "TNotebook.Tab",
        background=p["bg_card"],
        foreground=p["text_dim"],
        padding=(12, 7),
        borderwidth=0,
        font=FONT_UI_BOLD,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", p["accent_soft"]), ("active", p["bg_hover"])],
        foreground=[("selected", p["text"]), ("active", p["text"])],
    )

    # Inputs
    style.configure(
        "TEntry",
        fieldbackground=p["bg_input"],
        foreground=p["text"],
        insertcolor=p["text"],
        bordercolor=p["border"],
        padding=(6, 4),
    )
    style.configure(
        "TCombobox",
        fieldbackground=p["bg_input"],
        background=p["bg_input"],
        foreground=p["text"],
        arrowcolor=p["text_dim"],
        bordercolor=p["border"],
        padding=(6, 4),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", p["bg_input"]), ("disabled", p["bg_panel"])],
        foreground=[("readonly", p["text"]), ("disabled", p["text_muted"])],
        selectbackground=[("readonly", p["bg_input"])],
        selectforeground=[("readonly", p["text"])],
    )

    style.configure(
        "TSpinbox",
        fieldbackground=p["bg_input"],
        background=p["bg_input"],
        foreground=p["text"],
        arrowcolor=p["text_dim"],
        bordercolor=p["border"],
        padding=(5, 3),
    )

    # Checkbuttons
    style.configure(
        "Card.TCheckbutton",
        background=p["bg_card"],
        foreground=p["text"],
        indicatorbackground=p["bg_input"],
        indicatorforeground=p["accent"],
        font=FONT_UI,
    )
    style.map(
        "Card.TCheckbutton",
        background=[("active", p["bg_card"])],
        foreground=[("disabled", p["text_muted"])],
        indicatorbackground=[("selected", p["accent"]), ("active", p["bg_hover"])],
        indicatorforeground=[("selected", "#FFFFFF")],
    )

    # Scale
    style.configure(
        "Card.Horizontal.TScale",
        background=p["bg_card"],
        troughcolor=p["bg_input"],
        bordercolor=p["border"],
        sliderthickness=14,
    )

    # Progressbar
    style.configure(
        "Studio.Horizontal.TProgressbar",
        background=p["accent"],
        troughcolor=p["bg_input"],
        bordercolor=p["border"],
        lightcolor=p["accent"],
        darkcolor=p["accent"],
        thickness=10,
    )

    # Scrollbar
    style.configure(
        "Vertical.TScrollbar",
        background=p["bg_input"],
        troughcolor=p["bg_panel"],
        bordercolor=p["bg_panel"],
        arrowcolor=p["text_dim"],
        relief="flat",
    )
    style.map("Vertical.TScrollbar", background=[("active", p["bg_hover"])])

    # Treeview (Takes Library)
    style.configure(
        "Treeview",
        background=p["bg_input"],
        fieldbackground=p["bg_input"],
        foreground=p["text"],
        bordercolor=p["border"],
        rowheight=26,
        font=FONT_UI,
    )
    style.configure(
        "Treeview.Heading",
        background=p["bg_card"],
        foreground=p["text_dim"],
        bordercolor=p["border"],
        font=FONT_UI_BOLD,
        padding=(6, 4),
    )
    style.map(
        "Treeview",
        background=[("selected", p["accent_soft"])],
        foreground=[("selected", "#FFFFFF")],
    )
    style.configure("TSeparator", background=p["border"])


def make_button(
    parent,
    text: str,
    command=None,
    kind: str = "secondary",
    width: int | None = None,
    padx: int = 12,
    pady: int = 6,
) -> tk.Button:
    """Create a crisp flat modern dark-studio button with hover states."""
    p = PALETTE
    colors = {
        "primary": (p["accent"], p["accent_hover"], "#FFFFFF"),
        "bridge": (p["bridge"], p["bridge_hover"], "#FFFFFF"),
        "success": (p["success"], p["success_hover"], "#FFFFFF"),
        "danger": (p["danger"], p["danger_hover"], "#FFFFFF"),
        "secondary": (p["bg_input"], p["bg_hover"], p["text"]),
    }
    bg, hover, fg = colors.get(kind, colors["secondary"])
    btn = tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=hover,
        activeforeground=fg,
        disabledforeground=p["text_muted"],
        relief="flat",
        bd=0,
        highlightthickness=1,
        highlightbackground=p["border"] if kind == "secondary" else bg,
        highlightcolor=hover,
        cursor="hand2",
        font=FONT_UI_BOLD if kind != "secondary" else FONT_UI,
        padx=padx,
        pady=pady,
    )
    if width is not None:
        btn.configure(width=width)

    def _on_enter(_e):
        if str(btn["state"]) != "disabled":
            btn.configure(bg=hover)

    def _on_leave(_e):
        if str(btn["state"]) != "disabled":
            btn.configure(bg=bg)

    btn.bind("<Enter>", _on_enter)
    btn.bind("<Leave>", _on_leave)
    btn._studio_bg = bg
    return btn


class StudioCard(tk.Frame):
    """Elevated bordered card container with optional header title."""

    def __init__(self, parent, title: str = "", pad: int = 10):
        p = PALETTE
        super().__init__(
            parent,
            bg=p["bg_card"],
            highlightbackground=p["border"],
            highlightthickness=1,
            bd=0,
        )
        self.body = tk.Frame(self, bg=p["bg_card"])
        self.body.pack(fill="both", expand=True, padx=pad, pady=pad)
        if title:
            hdr = tk.Label(
                self.body,
                text=title,
                bg=p["bg_card"],
                fg=p["text"],
                font=FONT_SECTION,
                anchor="w",
            )
            hdr.pack(fill="x", pady=(0, 6))


class ScrollableFrame(tk.Frame):
    """Vertical mouse-wheel scrollable container for dense control tabs."""

    def __init__(self, parent, bg: str = PALETTE["bg_panel"]):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _on_inner_configure(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfigure(self._win_id, width=event.width)

    def _on_wheel(self, event):
        if event.delta:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _bind_wheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")
