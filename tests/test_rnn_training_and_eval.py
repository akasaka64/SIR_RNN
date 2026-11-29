"""Automated tests for causal spatial+RNN models, training loop, multi-timepoint eval, and inference."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from sir_rnn.config import AppConfig, set_global_seed
from sir_rnn.dataset import (
    HeatingSequenceDataset,
    PreprocessingConfig,
    create_dataset_version,
    fit_normalization_stats,
)
from sir_rnn.ingest import sync_catalog
from sir_rnn.models import (
    VALID_RNN_TYPES,
    VALID_SPATIAL_ENCODERS,
    ModelConfig,
    SIRSequenceClassifier,
)
from sir_rnn.storage import CatalogDB, ExperimentTimeSeries, load_experiment_timeseries
from sir_rnn.training import (
    ExperimentTracker,
    TrainedModelBundle,
    TrainingCancelledError,
    TrainingConfig,
    evaluate_all_timepoints,
    get_local_run_detail,
    list_available_models,
    load_trained_bundle,
    parse_uploaded_file_to_timeseries,
    predict_timeseries,
    run_training_experiment,
)

REAL_DATA_ROOT = Path("/home/iwadare/raid/08_SIR_RNN/repo/SIR_Visu_SIRData/data")


def _make_synthetic_ts(
    exp_id: str,
    elapsed_sec: list[float] | np.ndarray,
    *,
    modality: str = "ir64",
    base_temp: float = 20.0,
    slope: float = 0.6,
) -> ExperimentTimeSeries:
    el = np.asarray(elapsed_sec, dtype=np.float32)
    h, w = (8, 8) if modality == "ir64" else (32, 32)
    spatial_grad = np.linspace(0.0, 2.0, h * w, dtype=np.float32).reshape(1, h, w)
    frames = base_temp + el[:, None, None] * np.float32(slope) + spatial_grad
    return ExperimentTimeSeries(
        exp_id=exp_id,
        sensor_modality=modality,
        elapsed_sec=el,
        frames=frames.astype(np.float32),
        chamber_thermistor=(24.0 + el * 0.04).astype(np.float32),
        ir_thermistor=(22.0 + el * 0.02).astype(np.float32),
    )


@pytest.mark.parametrize("modality,grid_hw", [("ir64", (8, 8)), ("sr32", (32, 32))])
@pytest.mark.parametrize("spatial_encoder", list(VALID_SPATIAL_ENCODERS))
@pytest.mark.parametrize("rnn_type", list(VALID_RNN_TYPES))
def test_classifier_forward_shapes_and_no_batchnorm(
    modality: str,
    grid_hw: tuple[int, int],
    spatial_encoder: str,
    rnn_type: str,
) -> None:
    cfg = ModelConfig(
        modality=modality,
        in_channels=2,
        aux_dim=3,
        spatial_encoder=spatial_encoder,
        spatial_embed_dim=32,
        rnn_type=rnn_type,
        hidden_dim=48,
        num_layers=2,
        dropout=0.15,
        num_food_classes=4,
        enable_state_head=True,
        num_state_classes=3,
    )
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg

    model = SIRSequenceClassifier(cfg)
    # Strict architectural guarantee: zero BatchNorm layers anywhere in the model
    assert not any(
        isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
        for m in model.modules()
    )
    assert model.rnn.bidirectional is False

    bsz, seq_len = 3, 9
    h, w = grid_hw
    spatial = torch.randn(bsz, seq_len, 2, h, w)
    aux = torch.randn(bsz, seq_len, 3)
    lengths = torch.tensor([9, 4, 6], dtype=torch.long)

    out = model(spatial, aux, lengths=lengths)
    assert out["step_food_logits"].shape == (bsz, seq_len, 4)
    assert out["final_food_logits"].shape == (bsz, 4)
    assert out["step_state_logits"].shape == (bsz, seq_len, 3)
    assert out["final_state_logits"].shape == (bsz, 3)

    # Verify final_food_logits gathers exactly step lengths[i] - 1
    for i, seq_l in enumerate(lengths.tolist()):
        assert torch.allclose(out["final_food_logits"][i], out["step_food_logits"][i, seq_l - 1])
        assert torch.allclose(out["final_state_logits"][i], out["step_state_logits"][i, seq_l - 1])


@pytest.mark.parametrize("modality,grid_hw", [("ir64", (8, 8)), ("sr32", (32, 32))])
@pytest.mark.parametrize("spatial_encoder", list(VALID_SPATIAL_ENCODERS))
@pytest.mark.parametrize("rnn_type", list(VALID_RNN_TYPES))
def test_strict_model_causality_no_future_frame_leakage(
    modality: str,
    grid_hw: tuple[int, int],
    spatial_encoder: str,
    rnn_type: str,
) -> None:
    set_global_seed(1234)
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    for dev_str in devices:
        device = torch.device(dev_str)
        cfg = ModelConfig(
            modality=modality,
            in_channels=2,
            aux_dim=1,
            spatial_encoder=spatial_encoder,
            spatial_embed_dim=64,
            rnn_type=rnn_type,
            hidden_dim=64,
            num_layers=2,
            dropout=0.2,
            num_food_classes=4,
            enable_state_head=True,
            num_state_classes=3,
        )
        model = SIRSequenceClassifier(cfg).to(device)
        model.eval()

        seq_len = 12
        k = 6
        h, w = grid_hw
        spatial_a = torch.randn(1, seq_len, 2, h, w, device=device)
        aux_a = torch.randn(1, seq_len, 1, device=device)

        with torch.no_grad():
            out_a = model(spatial_a, aux_a)
            logits_a = out_a["step_food_logits"]
            state_logits_a = out_a["step_state_logits"]

        spatial_b = spatial_a.clone()
        aux_b = aux_a.clone()
        spatial_b[0, k:, ...] = 999.0
        aux_b[0, k:, :] = 999.0

        with torch.no_grad():
            out_b = model(spatial_b, aux_b)
            logits_b = out_b["step_food_logits"]
            state_logits_b = out_b["step_state_logits"]

        assert torch.allclose(logits_a[0, :k], logits_b[0, :k], atol=1e-6)
        assert torch.allclose(state_logits_a[0, :k], state_logits_b[0, :k], atol=1e-6)
        # Future steps >= k did change when inputs at k: were overwritten
        assert not torch.allclose(logits_a[0, k:], logits_b[0, k:], atol=1e-4)


def test_evaluator_not_started_and_ongoing_vs_ended_counts_and_cancellation(tmp_path: Path) -> None:
    preproc = PreprocessingConfig(modality="ir64", resample_interval_sec=1.0)
    # EXP_A starts at 0s and ends at 15s; EXP_B starts at 0s and ends at 40s; EXP_C starts at 12s and ends at 35s
    ts_a = _make_synthetic_ts("EXP_A", [0.0, 5.0, 15.0], base_temp=10.0)
    ts_b = _make_synthetic_ts("EXP_B", [0.0, 10.0, 25.0, 40.0], base_temp=20.0)
    ts_c = _make_synthetic_ts("EXP_C", [12.0, 20.0, 35.0], base_temp=30.0)
    stats = fit_normalization_stats([ts_a, ts_b, ts_c], preproc)

    ds = HeatingSequenceDataset(
        [ts_a, ts_b, ts_c],
        preproc,
        stats=stats,
        food_targets=[0, 1, 0],
        state_targets=[0, 1, -1],
    )
    model = SIRSequenceClassifier(
        ModelConfig(
            modality="ir64",
            in_channels=preproc.spatial_channels,
            aux_dim=preproc.num_aux_features,
            num_food_classes=2,
        )
    )
    eval_res = evaluate_all_timepoints(
        model,
        ds,
        target_classes=["ごはん", "カレー"],
        eval_timepoints_sec=[10.0, 20.0, 60.0],
        split_name="test",
        exp_state_labels={"EXP_A": "冷凍", "EXP_B": "冷蔵", "EXP_C": ""},
    )

    tp10 = eval_res["timepoints"]["10s"]
    assert tp10["total_experiments"] == 3
    assert tp10["evaluated_count"] == 2
    assert tp10["not_started_count"] == 1
    assert tp10["skipped_exp_ids"] == ["EXP_C"]
    assert tp10["ongoing_count"] == 2
    assert tp10["ended_before_cutoff_count"] == 0
    assert tp10["ongoing_only_metrics"]["count"] == 2

    tp20 = eval_res["timepoints"]["20s"]
    assert tp20["evaluated_count"] == 3
    assert tp20["not_started_count"] == 0
    assert tp20["ended_before_cutoff_count"] == 1  # EXP_A ended at 15s < 20s
    assert tp20["ongoing_count"] == 2
    assert tp20["ongoing_only_metrics"]["count"] == 2
    assert set(tp20["metrics"]["by_state"].keys()) == {"冷凍", "冷蔵", "未設定"}

    tp60 = eval_res["timepoints"]["60s"]
    assert tp60["evaluated_count"] == 3
    assert tp60["ended_before_cutoff_count"] == 3
    assert tp60["ongoing_count"] == 0
    assert tp60["ongoing_only_metrics"] == {"accuracy": None, "macro_f1": None, "count": 0}

    # Verify cancellation marks tracker failed and re-raises cleanly
    workspace = tmp_path / "ws_cancel"
    app_cfg = AppConfig(DEFAULT_DATA_ROOT=REAL_DATA_ROOT, WORKSPACE_DIR=workspace).ensure_dirs()
    db = CatalogDB(app_cfg.CATALOG_DB_PATH)
    sync_catalog(REAL_DATA_ROOT, db)
    ds_ver = create_dataset_version(
        db,
        name="cancel_sr32",
        modality="sr32",
        target_classes=["ごはん", "カレー"],
        config=app_cfg,
    )
    cancel_ev = threading.Event()
    cancel_ev.set()
    tracker = ExperimentTracker("run_cancelled_01", "cancel_test", config=app_cfg, use_clearml=False)
    with pytest.raises(TrainingCancelledError):
        run_training_experiment(
            dataset_version=ds_ver,
            db=db,
            training_config=TrainingConfig(epochs=2, use_clearml=False),
            app_config=app_cfg,
            tracker=tracker,
            cancel_event=cancel_ev,
        )
    failed_detail = get_local_run_detail("run_cancelled_01", config=app_cfg)
    assert failed_detail is not None
    assert failed_detail["status"] == "failed"
    assert "cancelled" in str(failed_detail["error"]).lower()


def test_e2e_gpu_training_timepoint_eval_and_inference_on_real_data(tmp_path: Path) -> None:
    # Snapshot source data checksums to guarantee non-destructive read-only access
    tracked_json_files = sorted(REAL_DATA_ROOT.rglob("*.json"))
    before_hashes = {
        p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in tracked_json_files
    }

    workspace = tmp_path / "workspace"
    app_cfg = AppConfig(DEFAULT_DATA_ROOT=REAL_DATA_ROOT, WORKSPACE_DIR=workspace).ensure_dirs()
    db = CatalogDB(app_cfg.CATALOG_DB_PATH)
    sync_catalog(REAL_DATA_ROOT, db)

    target_classes = ["ごはん", "和惣菜", "ミートボール", "カレー"]
    ds_ver = create_dataset_version(
        db,
        name="ir64_4cls_smoke",
        description="Real-data 4-class ir64 smoke test",
        modality="ir64",
        target_classes=target_classes,
        seed=42,
        config=app_cfg,
    )

    train_cfg = TrainingConfig(
        run_name="smoke_ir64_gru",
        epochs=3,
        batch_size=16,
        learning_rate=2e-3,
        loss_mode="hybrid",
        eval_timepoints_sec=[10.0, 20.0, 30.0, 45.0, 60.0, 90.0],
        seed=42,
        device="auto",
        use_clearml=False,
    )
    model_cfg = ModelConfig(
        modality="ir64",
        spatial_encoder="cnn",
        spatial_embed_dim=64,
        rnn_type="gru",
        hidden_dim=96,
        num_layers=2,
        dropout=0.15,
        num_food_classes=len(target_classes),
    )

    result = run_training_experiment(
        dataset_version=ds_ver,
        db=db,
        model_config=model_cfg,
        training_config=train_cfg,
        run_id="smoke_run_ir64",
        app_config=app_cfg,
    )

    run_dir = Path(result["run_dir"])
    assert (run_dir / "run_meta.json").is_file()
    assert (run_dir / "history.json").is_file()
    assert (run_dir / "evaluation.json").is_file()
    assert (run_dir / "best_model.pt").is_file()

    meta_doc = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    history_doc = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    eval_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))

    assert meta_doc["status"] == "completed"
    if torch.cuda.is_available():
        assert meta_doc["params"]["resolved_device"] == "cuda"
    assert len(history_doc) == 3
    for epoch_idx, entry in enumerate(history_doc, start=1):
        assert entry["epoch"] == epoch_idx
        assert np.isfinite(entry["train_loss"])
        assert 0.0 <= entry["train_acc"] <= 1.0
        assert np.isfinite(entry["val_loss"])
        assert 0.0 <= entry["val_acc"] <= 1.0
        assert 0.0 <= entry["val_macro_f1"] <= 1.0
        assert entry["lr"] > 0.0
        assert entry["epoch_sec"] >= 0.0

    # Validate multi-timepoint evaluation structure on val and test splits
    for split_name in ("val", "test"):
        split_eval = eval_doc["splits"][split_name]
        expected_split_total = len(ds_ver.splits[split_name])
        assert split_eval["timepoint_keys"] == ["10s", "20s", "30s", "45s", "60s", "90s", "full"]

        for tp_key in ("10s", "20s", "30s", "full"):
            tp = split_eval["timepoints"][tp_key]
            assert tp["total_experiments"] == expected_split_total
            assert tp["evaluated_count"] + tp["not_started_count"] == expected_split_total
            assert len(tp["skipped_exp_ids"]) == tp["not_started_count"]
            assert tp["ongoing_count"] + tp["ended_before_cutoff_count"] == tp["evaluated_count"]
            assert tp["ongoing_only_metrics"]["count"] == tp["ongoing_count"]
            assert len(tp["predictions"]) == tp["evaluated_count"]

            cm = tp["metrics"]["confusion_matrix"]
            assert cm["labels"] == target_classes
            cm_arr = np.asarray(cm["matrix"], dtype=int)
            assert cm_arr.shape == (4, 4)
            assert int(cm_arr.sum()) == tp["evaluated_count"]
            assert sum(v["support"] for v in tp["metrics"]["by_state"].values()) == tp["evaluated_count"]

        assert split_eval["timepoints"]["full"]["ended_before_cutoff_count"] == 0
        assert split_eval["timepoints"]["full"]["evaluated_count"] == expected_split_total

    # Verify self-contained checkpoint keys
    raw_ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    for required_key in (
        "run_id",
        "run_name",
        "dataset_version_id",
        "target_classes",
        "state_classes",
        "model_config",
        "preprocessing_config",
        "normalization_stats",
        "training_config",
        "best_epoch",
        "model_state_dict",
    ):
        assert required_key in raw_ckpt

    # Verify list_available_models and load_trained_bundle
    models_list = list_available_models(config=app_cfg)
    assert len(models_list) == 1
    assert models_list[0]["run_id"] == "smoke_run_ir64"
    assert models_list[0]["modality"] == "ir64"
    assert models_list[0]["target_classes"] == target_classes

    bundle = load_trained_bundle("smoke_run_ir64", device="auto", config=app_cfg)
    assert isinstance(bundle, TrainedModelBundle)
    assert bundle.modality == "ir64"
    assert bundle.grid_shape == (8, 8)

    # Catalog experiment inference + causal step-by-step alignment check
    test_exp_id = ds_ver.splits["test"][0]
    real_ts = load_experiment_timeseries(
        db,
        test_exp_id,
        modality="ir64",
        apply_ir_correction=bundle.preproc_config.apply_ir_correction,
    )
    pred_full = predict_timeseries(bundle, real_ts, cutoff_sec=None, include_frames=True)
    assert pred_full["exp_id"] == test_exp_id
    assert pred_full["modality"] == "ir64"
    assert pred_full["grid_shape"] == [8, 8]
    assert pred_full["num_steps"] == len(pred_full["steps"]) == len(pred_full["elapsed_sec"])
    assert len(pred_full["frames"]) == pred_full["num_steps"]
    assert len(pred_full["frames"][0]) == 8 and len(pred_full["frames"][0][0]) == 8
    assert pred_full["final_prediction"]["predicted_class"] in target_classes
    assert abs(sum(pred_full["final_prediction"]["probabilities"].values()) - 1.0) < 1e-4

    # Truncated prediction at 20s must match prefix of full prediction step-for-step!
    pred_20s = predict_timeseries(bundle, real_ts, cutoff_sec=20.0, include_frames=False)
    assert pred_20s["frames"] is None
    k_steps = pred_20s["num_steps"]
    assert 0 < k_steps <= pred_full["num_steps"]
    for idx in range(k_steps):
        assert pred_20s["steps"][idx]["elapsed_sec"] == pred_full["steps"][idx]["elapsed_sec"]
        for cls_name in target_classes:
            assert abs(
                pred_20s["steps"][idx]["probabilities"][cls_name]
                - pred_full["steps"][idx]["probabilities"][cls_name]
            ) < 1e-5

    # Uploaded file parsing (.json record, .log raw hex, and standalone SIR .json) + modality mismatch check
    rec_row = db.get_experiment("EXP_20260725_000631")
    assert rec_row is not None
    rec_path = Path(rec_row.source_path)
    rec_bytes = rec_path.read_bytes()

    up_rec_ts, up_rec_meta = parse_uploaded_file_to_timeseries(
        rec_path.name,
        rec_bytes,
        modality="ir64",
        apply_ir_correction=True,
    )
    assert up_rec_meta["source_kind"] == "record_ir64"
    assert up_rec_ts.grid_shape == (8, 8)
    up_pred = predict_timeseries(bundle, up_rec_ts, include_frames=False)
    assert up_pred["num_steps"] > 0

    # Raw .log upload from logRawData hex payload
    rec_json_obj = json.loads(rec_bytes.decode("utf-8"))
    raw_hex_bytes = str(rec_json_obj["logRawData"]).encode("utf-8")
    up_log_ts, up_log_meta = parse_uploaded_file_to_timeseries(
        "sample_64eye.log",
        raw_hex_bytes,
        modality="ir64",
        apply_ir_correction=True,
    )
    assert up_log_meta["source_kind"] == "ir64_log"
    assert up_log_ts.frame_count == up_rec_ts.frame_count

    # Standalone SIR .json upload (supports both ir64 SRinput and sr32 SR)
    sir_files = sorted((REAL_DATA_ROOT / "SIR_json").glob("*.json"))
    assert sir_files
    sir_bytes = sir_files[0].read_bytes()
    sir_ir_ts, sir_ir_meta = parse_uploaded_file_to_timeseries(
        sir_files[0].name,
        sir_bytes,
        modality="ir64",
    )
    assert sir_ir_meta["source_kind"] == "sir_json"
    assert sir_ir_ts.grid_shape == (8, 8)

    sir_sr_ts, sir_sr_meta = parse_uploaded_file_to_timeseries(
        sir_files[0].name,
        sir_bytes,
        modality="sr32",
    )
    assert sir_sr_meta["source_kind"] == "sir_json"
    assert sir_sr_ts.grid_shape == (32, 32)

    # Passing sr32 series into ir64 bundle or 8x8 log into sr32 parser must raise descriptive ValueError
    with pytest.raises(ValueError, match="Modality mismatch"):
        predict_timeseries(bundle, sir_sr_ts)
    with pytest.raises(ValueError, match="Modality mismatch"):
        parse_uploaded_file_to_timeseries("sample_64eye.log", raw_hex_bytes, modality="sr32")
    with pytest.raises(ValueError, match="Modality mismatch"):
        parse_uploaded_file_to_timeseries(rec_path.name, rec_bytes, modality="sr32")

    # Verify source SIR_Visu_SIRData files were NEVER modified
    after_files = sorted(REAL_DATA_ROOT.rglob("*.json"))
    assert after_files == tracked_json_files
    for p in after_files:
        assert (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) == before_hashes[p]
