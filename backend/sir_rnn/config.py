"""Shared configuration, deterministic seeding, and device inspection utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT: Path = Path("/home/iwadare/raid/08_SIR_RNN/repo/SIR_Visu_SIRData/data")


def _env_data_root() -> Path:
    raw = os.getenv("SIR_RNN_DATA_ROOT")
    return Path(raw).expanduser().resolve() if raw else DEFAULT_DATA_ROOT


def _env_workspace_dir() -> Path:
    raw = os.getenv("SIR_RNN_WORKSPACE_DIR")
    return Path(raw).expanduser().resolve() if raw else (REPO_ROOT / "workspace")


def _env_api_host() -> str:
    return os.getenv("SIR_RNN_API_HOST", "127.0.0.1")


def _env_api_port() -> int:
    return int(os.getenv("SIR_RNN_API_PORT", "8000"))


def _env_clearml_web_url() -> str:
    return os.getenv(
        "SIR_RNN_CLEARML_WEB_URL",
        os.getenv("CLEARML_WEB_HOST", "http://127.0.0.1:18080"),
    )


def _env_clearml_api_url() -> str:
    return os.getenv(
        "SIR_RNN_CLEARML_API_URL",
        os.getenv("CLEARML_API_HOST", "http://127.0.0.1:18008"),
    )


def _env_clearml_files_url() -> str:
    return os.getenv(
        "SIR_RNN_CLEARML_FILES_URL",
        os.getenv("CLEARML_FILES_HOST", "http://127.0.0.1:18081"),
    )


@dataclass
class AppConfig:
    """Application configuration resolved from environment variables with local-safe defaults."""

    REPO_ROOT: Path = field(default_factory=lambda: REPO_ROOT)
    DEFAULT_DATA_ROOT: Path = field(default_factory=_env_data_root)
    WORKSPACE_DIR: Path = field(default_factory=_env_workspace_dir)
    API_HOST: str = field(default_factory=_env_api_host)
    API_PORT: int = field(default_factory=_env_api_port)
    CLEARML_WEB_URL: str = field(default_factory=_env_clearml_web_url)
    CLEARML_API_URL: str = field(default_factory=_env_clearml_api_url)
    CLEARML_FILES_URL: str = field(default_factory=_env_clearml_files_url)

    def __post_init__(self) -> None:
        self.REPO_ROOT = Path(self.REPO_ROOT)
        self.DEFAULT_DATA_ROOT = Path(self.DEFAULT_DATA_ROOT)
        self.WORKSPACE_DIR = Path(self.WORKSPACE_DIR)
        self.API_PORT = int(self.API_PORT)

    @classmethod
    def from_env(cls) -> AppConfig:
        return cls()

    @property
    def DATA_ROOT(self) -> Path:
        return self.DEFAULT_DATA_ROOT

    @property
    def DB_DIR(self) -> Path:
        return self.WORKSPACE_DIR / "db"

    @property
    def CATALOG_DB_PATH(self) -> Path:
        return self.DB_DIR / "catalog.sqlite3"

    @property
    def DATASETS_DIR(self) -> Path:
        return self.WORKSPACE_DIR / "datasets"

    @property
    def RUNS_DIR(self) -> Path:
        return self.WORKSPACE_DIR / "runs"

    # Snake-case aliases for ergonomic access across submodules
    @property
    def repo_root(self) -> Path:
        return self.REPO_ROOT

    @property
    def default_data_root(self) -> Path:
        return self.DEFAULT_DATA_ROOT

    @property
    def data_root(self) -> Path:
        return self.DEFAULT_DATA_ROOT

    @property
    def workspace_dir(self) -> Path:
        return self.WORKSPACE_DIR

    @property
    def db_dir(self) -> Path:
        return self.DB_DIR

    @property
    def catalog_db_path(self) -> Path:
        return self.CATALOG_DB_PATH

    @property
    def datasets_dir(self) -> Path:
        return self.DATASETS_DIR

    @property
    def runs_dir(self) -> Path:
        return self.RUNS_DIR

    @property
    def api_host(self) -> str:
        return self.API_HOST

    @property
    def api_port(self) -> int:
        return self.API_PORT

    @property
    def clearml_web_url(self) -> str:
        return self.CLEARML_WEB_URL

    @property
    def clearml_api_url(self) -> str:
        return self.CLEARML_API_URL

    @property
    def clearml_files_url(self) -> str:
        return self.CLEARML_FILES_URL

    def ensure_dirs(self) -> AppConfig:
        """Create workspace subdirectories if they do not exist."""
        self.DB_DIR.mkdir(parents=True, exist_ok=True)
        self.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        self.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        return self


def get_config(ensure_dirs: bool = True) -> AppConfig:
    """Instantiate configuration from current environment variables."""
    cfg = AppConfig.from_env()
    if ensure_dirs:
        cfg.ensure_dirs()
    return cfg


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible splits and training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device_info() -> dict[str, Any]:
    """Return runtime compute device, GPU model, VRAM, PyTorch, and CUDA details."""
    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_name: str | None = None
    vram_bytes: int | None = None
    vram_mib: int | None = None
    vram_gb: float | None = None

    if cuda_available and device_count > 0:
        props = torch.cuda.get_device_properties(0)
        device_name = props.name
        vram_bytes = int(props.total_memory)
        vram_mib = int(round(vram_bytes / (1024**2)))
        vram_gb = round(vram_bytes / (1024**3), 2)

    return {
        "cuda_available": cuda_available,
        "device": "cuda" if cuda_available else "cpu",
        "device_count": device_count,
        "device_name": device_name,
        "vram_bytes": vram_bytes,
        "vram_mib": vram_mib,
        "vram_gb": vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available and torch.backends.cudnn.is_available() else None,
    }
