"""HTTP JSON client for the Blender BlendCap Bridge addon + Blender launcher."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

from . import DEFAULT_BRIDGE_HOST, DEFAULT_BRIDGE_PORT


def find_blender_exe() -> str:
    """Locate the newest installed Blender 4.2+ executable on Windows or PATH."""
    if sys.platform == "win32":
        base = Path(r"C:\Program Files\Blender Foundation")
        if base.is_dir():
            cands = sorted(base.glob("Blender *"), reverse=True)
            for folder in cands:
                exe = folder / "blender.exe"
                if exe.is_file():
                    return str(exe)
    found = shutil.which("blender")
    return found or ""


def launch_blender(blend_file: str = "") -> tuple[bool, str]:
    """Launch Blender as a detached desktop process."""
    exe = find_blender_exe()
    if not exe:
        return False, "Could not locate blender.exe in C:\\Program Files\\Blender Foundation or PATH."
    cmd = [exe]
    if blend_file and os.path.isfile(blend_file):
        cmd.append(blend_file)
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
        return True, f"Launched {exe}"
    except Exception as exc:
        return False, f"Failed to launch Blender: {exc}"


class BridgeClient:
    """Talks to the Blender BlendCap Bridge localhost HTTP server."""

    def __init__(self, host: str = DEFAULT_BRIDGE_HOST, port: int = DEFAULT_BRIDGE_PORT):
        self.host = host
        self.port = int(port)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: float = 3.0) -> tuple[bool, dict]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return True, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
                return False, json.loads(body)
            except Exception:
                return False, {"error": f"HTTP {exc.code}: {exc.reason}"}
        except Exception as exc:
            return False, {"error": str(exc)}

    def health(self, timeout: float = 1.5) -> tuple[bool, dict]:
        return self._request("GET", "/health", timeout=timeout)

    def scene(self, timeout: float = 2.5) -> tuple[bool, dict]:
        return self._request("GET", "/scene", timeout=timeout)

    def push_take(self, payload: dict, timeout: float = 60.0) -> tuple[bool, dict]:
        return self._request("POST", "/import", payload=payload, timeout=timeout)

    def live_status(self, timeout: float = 2.0) -> tuple[bool, dict]:
        return self._request("GET", "/live/status", timeout=timeout)

    def live_connect(
        self,
        host: str = DEFAULT_BRIDGE_HOST,
        port: int = 19880,
        target_mesh: str = "",
        face_boost: float = 1.0,
        timeout: float = 5.0,
    ) -> tuple[bool, dict]:
        return self._request(
            "POST",
            "/live/connect",
            payload={
                "host": host,
                "port": int(port),
                "target_mesh": target_mesh,
                "face_boost": float(face_boost),
            },
            timeout=timeout,
        )

    def live_disconnect(self, timeout: float = 3.0) -> tuple[bool, dict]:
        return self._request("POST", "/live/disconnect", payload={}, timeout=timeout)

    def live_bake(self, timeout: float = 10.0) -> tuple[bool, dict]:
        return self._request("POST", "/live/bake", payload={}, timeout=timeout)
