"""Lightweight background NVIDIA GPU telemetry via nvidia-smi (0 VRAM overhead)."""
from dataclasses import dataclass
import subprocess
import sys
import threading
import time


@dataclass
class GpuStats:
    available: bool = False
    name: str = "No NVIDIA GPU detected"
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    gpu_util_pct: int = 0
    temp_c: int = 0

    @property
    def vram_used_gb(self) -> float:
        return self.vram_used_mb / 1024.0

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_mb / 1024.0

    @property
    def vram_free_gb(self) -> float:
        return max(0.0, (self.vram_total_mb - self.vram_used_mb) / 1024.0)

    @property
    def vram_ratio(self) -> float:
        if self.vram_total_mb <= 0:
            return 0.0
        return min(1.0, max(0.0, self.vram_used_mb / self.vram_total_mb))


def query_gpu_once(timeout: float = 2.5) -> GpuStats:
    """Query nvidia-smi without flashing a console window on Windows."""
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            text=True,
            **kwargs,
        ).strip()
        if not out:
            return GpuStats()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 5:
            return GpuStats()
        return GpuStats(
            available=True,
            name=parts[0],
            vram_used_mb=int(float(parts[1])),
            vram_total_mb=int(float(parts[2])),
            gpu_util_pct=int(float(parts[3])),
            temp_c=int(float(parts[4])),
        )
    except Exception:
        return GpuStats()


class GpuMonitor:
    """Daemon poller keeping latest GpuStats fresh without blocking Tk UI."""

    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self._stats = GpuStats()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="GpuMonitor")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def get(self) -> GpuStats:
        with self._lock:
            return self._stats

    def _loop(self):
        while not self._stop.is_set():
            st = query_gpu_once()
            with self._lock:
                self._stats = st
            self._stop.wait(self.interval)
