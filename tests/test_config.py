"""Tests for shared AppConfig, seeding, and device inspection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sir_rnn.config import AppConfig, REPO_ROOT, get_device_info, set_global_seed


def test_app_config_defaults_and_env_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SIR_RNN_DATA_ROOT", raising=False)
    monkeypatch.delenv("SIR_RNN_WORKSPACE_DIR", raising=False)
    monkeypatch.delenv("SIR_RNN_CLEARML_WEB_URL", raising=False)
    monkeypatch.delenv("SIR_RNN_CLEARML_API_URL", raising=False)
    monkeypatch.delenv("SIR_RNN_CLEARML_FILES_URL", raising=False)

    cfg = AppConfig()
    assert cfg.REPO_ROOT == Path("/home/iwadare/raid/08_SIR_RNN/repo/SIR_RNN")
    assert cfg.REPO_ROOT == REPO_ROOT
    assert cfg.DEFAULT_DATA_ROOT == Path("/home/iwadare/raid/08_SIR_RNN/repo/SIR_Visu_SIRData/data")
    assert cfg.WORKSPACE_DIR == cfg.REPO_ROOT / "workspace"
    assert cfg.CATALOG_DB_PATH == cfg.REPO_ROOT / "workspace" / "db" / "catalog.sqlite3"
    assert cfg.DATASETS_DIR == cfg.REPO_ROOT / "workspace" / "datasets"
    assert cfg.RUNS_DIR == cfg.REPO_ROOT / "workspace" / "runs"
    assert cfg.API_HOST == "127.0.0.1"
    assert cfg.API_PORT == 8000
    assert cfg.CLEARML_WEB_URL == "http://127.0.0.1:18080"
    assert cfg.CLEARML_API_URL == "http://127.0.0.1:18008"
    assert cfg.CLEARML_FILES_URL == "http://127.0.0.1:18081"

    custom_ws = tmp_path / "custom_workspace"
    custom_data = tmp_path / "custom_data"
    monkeypatch.setenv("SIR_RNN_WORKSPACE_DIR", str(custom_ws))
    monkeypatch.setenv("SIR_RNN_DATA_ROOT", str(custom_data))
    monkeypatch.setenv("SIR_RNN_CLEARML_API_URL", "http://127.0.0.1:28008")

    overridden = AppConfig.from_env().ensure_dirs()
    assert overridden.WORKSPACE_DIR == custom_ws.resolve()
    assert overridden.DEFAULT_DATA_ROOT == custom_data.resolve()
    assert overridden.CLEARML_API_URL == "http://127.0.0.1:28008"
    assert overridden.DB_DIR.is_dir()
    assert overridden.DATASETS_DIR.is_dir()
    assert overridden.RUNS_DIR.is_dir()


def test_set_global_seed_and_device_info() -> None:
    set_global_seed(1234)
    np_a = np.random.rand(4)
    torch_a = torch.rand(4)

    set_global_seed(1234)
    np_b = np.random.rand(4)
    torch_b = torch.rand(4)

    assert np.allclose(np_a, np_b)
    assert torch.allclose(torch_a, torch_b)

    info = get_device_info()
    assert isinstance(info["cuda_available"], bool)
    assert info["device"] in {"cuda", "cpu"}
    assert isinstance(info["torch_version"], str)
    if info["cuda_available"]:
        assert info["device_name"] is not None
        assert info["vram_bytes"] is not None and info["vram_bytes"] > 0
