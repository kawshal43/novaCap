"""Native Windows Desktop Launcher for BlendCap Studio (0 MB GPU VRAM app window)."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

from . import ROOT_DIR, STUDIO_VERSION

DEFAULT_STUDIO_PORT = 19880


def _ensure_stdio_for_pythonw():
    """Under pythonw.exe on Windows, sys.stdout and sys.stderr are None,
    which crashes uvicorn/logging when checking .isatty(). Redirect safely."""
    if sys.stdout is None or sys.stderr is None:
        log_dir = ROOT_DIR / ".tools"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "studio_launcher.log", "w", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file


def _is_studio_alive(port: int) -> bool:
    try:
        import json
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.8) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode("utf-8", errors="ignore"))
            return data.get("version") == STUDIO_VERSION
    except Exception:
        return False


def _find_free_port(start: int = DEFAULT_STUDIO_PORT) -> int:
    for p in range(start, start + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


def _find_app_browser() -> str:
    """Locate Edge or Chrome for native frameless --app desktop window mode."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def _open_desktop_window(url: str) -> subprocess.Popen | None:
    browser = _find_app_browser()
    if not browser:
        webbrowser.open(url)
        return None
    profile_dir = ROOT_DIR / ".tools" / "studio_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        browser,
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1540,940",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--enable-unsafe-swiftshader",
        "--disable-extensions",
        "--no-first-run",
        "--no-default-browser-check",
        "--force-dark-mode",
    ]
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)


def main():
    _ensure_stdio_for_pythonw()
    import uvicorn
    from . import server as studio_server

    headless = "--server-only" in sys.argv
    port = DEFAULT_STUDIO_PORT

    # Reuse running instance if already alive on default port
    if not headless and _is_studio_alive(port):
        _open_desktop_window(f"http://127.0.0.1:{port}")
        return

    port = _find_free_port(DEFAULT_STUDIO_PORT)
    url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        studio_server.app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        log_config=None,       # Never invoke .isatty() on pythonw streams
        access_log=False,
    )
    server = uvicorn.Server(config)

    if headless:
        print(f"[Nova Cap] Server running on {url}", flush=True)
        server.run()
        return

    srv_thread = threading.Thread(target=server.run, daemon=True, name="NovaCapUvicorn")
    srv_thread.start()

    # Wait for FastAPI to come online
    for _ in range(100):
        if _is_studio_alive(port):
            break
        time.sleep(0.1)

    _open_desktop_window(url)

    # Smart lifecycle loop: stay alive while UI is open or a capture/batch job runs;
    # exit cleanly ~10s after the user closes the Nova Cap window.
    st = studio_server.STATE
    try:
        t_boot = time.time()
        while srv_thread.is_alive():
            time.sleep(1.0)
            if st.runner.is_running or st.batch_queue.is_running:
                continue
            if st.ever_connected:
                if st.active_clients == 0 and (time.time() - st.last_disconnect_at) > 10.0:
                    server.should_exit = True
                    break
            else:
                # If browser never connected within 60s, clean up
                if (time.time() - t_boot) > 60.0:
                    server.should_exit = True
                    break
    except KeyboardInterrupt:
        server.should_exit = True
    finally:
        srv_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
