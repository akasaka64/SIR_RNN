"""Tests for local-only ClearML compose setup and dual ExperimentTracker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml

from sir_rnn.config import AppConfig, REPO_ROOT
from sir_rnn.training.tracking import (
    ExperimentTracker,
    check_clearml_status,
    get_local_run_detail,
    list_local_runs,
)


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        REPO_ROOT=REPO_ROOT,
        WORKSPACE_DIR=tmp_path / "workspace",
        CLEARML_WEB_URL="http://127.0.0.1:18080",
        CLEARML_API_URL="http://127.0.0.1:18008",
        CLEARML_FILES_URL="http://127.0.0.1:18081",
    ).ensure_dirs()


def test_docker_compose_clearml_loopback_ports_and_config(tmp_path: Path) -> None:
    compose_path = REPO_ROOT / "docker" / "clearml" / "docker-compose.clearml.yml"
    setup_script = REPO_ROOT / "docker" / "clearml" / "setup_clearml.sh"
    readme_path = REPO_ROOT / "docker" / "clearml" / "README.md"

    assert compose_path.is_file()
    assert setup_script.is_file()
    assert os.access(setup_script, os.X_OK)
    assert readme_path.is_file()

    raw_compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = raw_compose["services"]
    for required_service in ("apiserver", "webserver", "fileserver", "elasticsearch", "mongo", "redis"):
        assert required_service in services
        assert services[required_service]["networks"] == ["sir_rnn_clearml_net"]

    # Internal datastores must NOT bind any host ports (prevents LAN exposure and cvat_* conflicts)
    for internal_svc in ("elasticsearch", "mongo", "redis", "async_delete"):
        if internal_svc in services:
            assert "ports" not in services[internal_svc]

    # All published ports must be strictly bound to 127.0.0.1
    published_ports: list[str] = []
    for svc_name, svc_def in services.items():
        for port_mapping in svc_def.get("ports", []):
            assert isinstance(port_mapping, str), f"Expected string port mapping in {svc_name}"
            assert port_mapping.startswith("127.0.0.1:"), (
                f"Service {svc_name} port {port_mapping!r} is not bound to 127.0.0.1!"
            )
            published_ports.append(port_mapping)

    assert set(published_ports) == {
        "127.0.0.1:18080:80",
        "127.0.0.1:18008:8008",
        "127.0.0.1:18081:8081",
    }

    assert raw_compose["networks"]["sir_rnn_clearml_net"]["driver"] == "bridge"

    if shutil.which("docker") is not None:
        proc = subprocess.run(
            ["docker", "compose", "-f", str(compose_path), "config"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"docker compose config failed: {proc.stderr}"
        rendered = yaml.safe_load(proc.stdout)
        for svc_name, svc_def in rendered["services"].items():
            for port_obj in svc_def.get("ports", []):
                assert port_obj.get("host_ip") == "127.0.0.1", (
                    f"Rendered service {svc_name} exposed non-loopback port: {port_obj}"
                )

        # Verify setup_clearml.sh --status creates required volume subdirs without pulling images
        custom_data_dir = tmp_path / "clearml_data_test"
        env = {**os.environ, "CLEARML_DATA_DIR": str(custom_data_dir)}
        status_proc = subprocess.run(
            [str(setup_script), "--status"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert status_proc.returncode == 0, status_proc.stderr
        for subdir in ("elastic_7", "mongo_4/db", "mongo_4/configdb", "redis", "fileserver", "logs", "config"):
            assert (custom_data_dir / subdir).is_dir()


def test_check_clearml_status_unreachable_vs_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    empty_conf = tmp_path / "missing_clearml.conf"
    monkeypatch.setenv("CLEARML_CONFIG_FILE", str(empty_conf))

    def _mock_unreachable(req: Any, timeout: float = 1.5) -> Any:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _mock_unreachable)
    offline_status = check_clearml_status(cfg)
    assert offline_status["reachable"] is False
    assert offline_status["configured"] is False
    assert offline_status["ready"] is False
    assert offline_status["web_url"] == "http://127.0.0.1:18080"
    assert offline_status["api_url"] == "http://127.0.0.1:18008"
    assert offline_status["files_url"] == "http://127.0.0.1:18081"
    assert "unreachable" in offline_status["message"].lower()

    class _DummyResponse:
        status = 200

        def __enter__(self) -> _DummyResponse:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

    def _mock_reachable(req: Any, timeout: float = 1.5) -> _DummyResponse:
        assert req.full_url == "http://127.0.0.1:18008/debug.ping"
        return _DummyResponse()

    monkeypatch.setattr("urllib.request.urlopen", _mock_reachable)

    # Reachable but no credentials yet
    no_creds_status = check_clearml_status(cfg)
    assert no_creds_status["reachable"] is True
    assert no_creds_status["configured"] is False
    assert no_creds_status["ready"] is False

    # Configured via ~/clearml.conf (with commented-out dummy line ignored)
    conf_file = tmp_path / "clearml.conf"
    conf_file.write_text(
        """
        api {
            # "access_key" = ""
            credentials {
                "access_key" = "LOCALKEY123"
                "secret_key" = "LOCALSECRET456"
            }
        }
        """,
        encoding="utf-8",
    )
    monkeypatch.setenv("CLEARML_CONFIG_FILE", str(conf_file))
    conf_ready_status = check_clearml_status(cfg)
    assert conf_ready_status["reachable"] is True
    assert conf_ready_status["configured"] is True
    assert conf_ready_status["ready"] is True

    # Configured via environment variables
    monkeypatch.setenv("CLEARML_CONFIG_FILE", str(empty_conf))
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "ENVKEY")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "ENVSECRET")
    env_ready_status = check_clearml_status(cfg)
    assert env_ready_status["ready"] is True


def test_experiment_tracker_offline_lifecycle_and_queries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    monkeypatch.setenv("CLEARML_CONFIG_FILE", str(tmp_path / "nonexistent.conf"))
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=1.5: (_ for _ in ()).throw(urllib.error.URLError("offline")),
    )

    tracker = ExperimentTracker(
        run_id="run_20261127_001",
        run_name="64-eye GRU baseline",
        config=cfg,
        use_clearml=True,
    )
    assert tracker.run_dir == cfg.RUNS_DIR / "run_20261127_001"
    assert tracker.meta_path.is_file()
    assert tracker.history_path.is_file()

    tracker.log_params(
        {
            "dataset_version": "ds_v1",
            "sensor_type": "s64",
            "preprocessing": {"resample_sec": 1.0, "normalization": "train_zscore"},
            "model": {"arch": "gru", "hidden_size": 64, "num_layers": 2},
            "training": {"lr": 1e-3, "batch_size": 16, "epochs": 2},
            "seed": 42,
        }
    )
    tracker.update_progress(0, 2, message="Starting training loop")
    tracker.log_epoch(
        1,
        {"train_loss": np.float64(1.12), "val_loss": 0.94, "val_accuracy": torch.tensor(0.65)},
        total_epochs=2,
    )
    tracker.log_epoch(
        2,
        {"train_loss": 0.78, "val_loss": 0.62, "val_accuracy": 0.85, "val_macro_f1": 0.83},
        total_epochs=2,
    )
    tracker.log_confusion_matrix(
        title="Food Classification (t=30s)",
        series="test",
        matrix=[[5, 1], [0, 6]],
        labels=["rice", "curry"],
        iteration=2,
    )

    evaluation_payload = {
        "timepoint_metrics": [
            {"elapsed_sec": 10, "n_samples": 12, "food_accuracy": 0.58, "food_macro_f1": 0.55},
            {"elapsed_sec": 30, "n_samples": 12, "food_accuracy": 0.92, "food_macro_f1": 0.91},
        ],
        "confusion_matrices": {"30": {"labels": ["rice", "curry"], "matrix": [[5, 1], [0, 6]]}},
        "predictions": [
            {"experiment_id": "exp_01", "true_food": "rice", "pred_food": "rice", "confidence": 0.93}
        ],
    }
    eval_path = tracker.log_evaluation(evaluation_payload)
    assert eval_path == tracker.run_dir / "evaluation.json"
    assert eval_path.is_file()

    # External artifact should be copied into run_dir/artifacts/
    ext_ckpt = tmp_path / "external_best_model.pt"
    ext_ckpt.write_bytes(b"fake-weights")
    copied_ckpt = tracker.log_artifact("best_model", ext_ckpt)
    assert copied_ckpt.is_relative_to(tracker.run_dir)
    assert copied_ckpt.read_bytes() == b"fake-weights"

    # Artifact already inside run_dir stays in place
    in_place_cfg = tracker.run_dir / "preprocess_stats.json"
    in_place_cfg.write_text('{"mean": 25.0}', encoding="utf-8")
    recorded_cfg = tracker.log_artifact("preprocess_stats", in_place_cfg)
    assert recorded_cfg == in_place_cfg.resolve()

    final_meta = tracker.complete(summary={"best_val_accuracy": 0.85, "best_epoch": 2})
    assert final_meta["status"] == "completed"
    assert final_meta["completed_at"] is not None
    assert final_meta["clearml"]["enabled"] is True
    assert final_meta["clearml"]["connected"] is False
    assert final_meta["summary"] == {"best_val_accuracy": 0.85, "best_epoch": 2}

    # Create a second failed run to verify fail() and newest-first ordering
    failed_tracker = ExperimentTracker(
        run_id="run_20261127_002",
        run_name="s1024 LSTM OOM check",
        config=cfg,
        use_clearml=False,
    )
    failed_meta = failed_tracker.fail("NaN loss encountered at epoch 1")
    assert failed_meta["status"] == "failed"
    assert failed_meta["error"] == "NaN loss encountered at epoch 1"
    assert failed_meta["completed_at"] is not None

    runs = list_local_runs(cfg)
    assert [r["run_id"] for r in runs] == ["run_20261127_002", "run_20261127_001"]
    assert runs[1]["has_evaluation"] is True
    assert runs[0]["has_evaluation"] is False

    detail = get_local_run_detail("run_20261127_001", cfg)
    assert detail is not None
    assert detail["status"] == "completed"
    assert detail["params"]["sensor_type"] == "s64"
    assert len(detail["history"]) == 2
    assert detail["history"][1]["val_accuracy"] == pytest.approx(0.85)
    assert detail["evaluation"]["timepoint_metrics"][1]["food_accuracy"] == pytest.approx(0.92)
    assert detail["artifacts"]["best_model"] == str(copied_ckpt)

    # Nonexistent and path-traversal run IDs return None safely
    assert get_local_run_detail("does_not_exist", cfg) is None
    assert get_local_run_detail("../workspace", cfg) is None


def test_experiment_tracker_clearml_mock_and_midrun_exception_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "TEST_KEY")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "TEST_SECRET")

    monkeypatch.setattr(
        "sir_rnn.training.tracking.check_clearml_status",
        lambda config=None, timeout_sec=1.5: {
            "reachable": True,
            "configured": True,
            "ready": True,
            "web_url": cfg.CLEARML_WEB_URL,
            "api_url": cfg.CLEARML_API_URL,
            "files_url": cfg.CLEARML_FILES_URL,
            "message": "Ready",
        },
    )

    mock_logger = MagicMock()
    mock_task = MagicMock()
    mock_task.id = "clearml-task-abc123"
    mock_task.get_output_log_web_page.return_value = (
        "http://127.0.0.1:18080/projects/p1/experiments/clearml-task-abc123/output/log"
    )
    mock_task.get_logger.return_value = mock_logger

    mock_task_cls = MagicMock()
    mock_task_cls.init.return_value = mock_task
    monkeypatch.setattr("clearml.Task", mock_task_cls)

    tracker = ExperimentTracker(
        run_id="run_clearml_ok",
        run_name="ClearML Synced Run",
        config=cfg,
        project_name="SIR_RNN",
        use_clearml=True,
    )

    mock_task_cls.set_credentials.assert_called_once_with(
        api_host="http://127.0.0.1:18008",
        web_host="http://127.0.0.1:18080",
        files_host="http://127.0.0.1:18081",
        key="TEST_KEY",
        secret="TEST_SECRET",
    )
    init_kwargs = mock_task_cls.init.call_args.kwargs
    assert init_kwargs["project_name"] == "SIR_RNN"
    assert init_kwargs["task_name"] == "ClearML Synced Run"
    assert init_kwargs["reuse_last_task_id"] is False
    assert init_kwargs["auto_connect_frameworks"] is False
    assert init_kwargs["auto_connect_arg_parser"] is False
    assert init_kwargs["auto_resource_monitoring"] is False

    assert tracker.metadata["clearml"]["connected"] is True
    assert tracker.metadata["clearml"]["task_id"] == "clearml-task-abc123"

    tracker.log_params({"lr": 0.001, "model": "gru"})
    mock_task.connect.assert_called_once_with({"lr": 0.001, "model": "gru"})

    tracker.log_epoch(1, {"train_loss": 0.9, "val_accuracy": 0.75}, total_epochs=3)
    assert mock_logger.report_scalar.call_count == 2

    tracker.log_confusion_matrix("CM", "val", [[3, 0], [1, 4]], ["rice", "drink"], iteration=1)
    mock_logger.report_confusion_matrix.assert_called_once()

    ckpt = tracker.run_dir / "model.pt"
    ckpt.write_bytes(b"pt-bytes")
    tracker.log_artifact("model_ckpt", ckpt)
    mock_task.upload_artifact.assert_called_with(name="model_ckpt", artifact_object=str(ckpt.resolve()))

    done_meta = tracker.complete(summary={"best_acc": 0.75})
    assert done_meta["status"] == "completed"
    mock_task.close.assert_called_once()

    # Verify fail() invokes task.mark_failed() + task.close()
    mock_fail_task = MagicMock()
    mock_fail_task.id = "clearml-task-fail999"
    mock_fail_task.get_output_log_web_page.return_value = "http://127.0.0.1:18080/exp/fail999"
    mock_task_cls.init.return_value = mock_fail_task

    fail_tracker = ExperimentTracker(run_id="run_clearml_fail", run_name="Fail Run", config=cfg)
    fail_tracker.fail("CUDA out of memory")
    mock_fail_task.mark_failed.assert_called_once()
    mock_fail_task.close.assert_called_once()

    # Verify mid-run ClearML failure never aborts local persistence
    mock_flaky_logger = MagicMock()
    mock_flaky_logger.report_scalar.side_effect = RuntimeError("ClearML API timeout mid-epoch")
    mock_flaky_task = MagicMock()
    mock_flaky_task.id = "clearml-task-flaky"
    mock_flaky_task.get_output_log_web_page.return_value = "http://127.0.0.1:18080/exp/flaky"
    mock_flaky_task.get_logger.return_value = mock_flaky_logger
    mock_task_cls.init.return_value = mock_flaky_task

    flaky_tracker = ExperimentTracker(run_id="run_clearml_flaky", run_name="Flaky ClearML", config=cfg)
    flaky_tracker.log_epoch(1, {"train_loss": 0.55}, total_epochs=2)
    flaky_tracker.log_epoch(2, {"train_loss": 0.42}, total_epochs=2)
    flaky_done = flaky_tracker.complete(summary={"final_loss": 0.42})

    assert flaky_done["status"] == "completed"
    assert flaky_done["clearml"]["connected"] is False
    assert "ClearML warning (log_epoch)" in flaky_done["clearml"]["note"]
    saved_history = json.loads((flaky_tracker.run_dir / "history.json").read_text(encoding="utf-8"))
    assert len(saved_history) == 2
