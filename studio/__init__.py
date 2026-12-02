"""Nova Cap — External Windows Studio for Multi-Cam GPU Mocap, Android HMC Face, and Blender Bridge."""
from pathlib import Path

APP_NAME = "Nova Cap"
STUDIO_VERSION = "3.11.0"
ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT_DIR / "venv" / "Scripts" / "python.exe"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
TAKES_DIR = ROOT_DIR / "studio_takes"
DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 19876
CAMERA_LETTERS = "ABCDEF"
MAX_BODY_CAMERAS = 6
