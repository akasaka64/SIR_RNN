"""Checkpoint bundle loading, causal step-by-step inference, and uploaded sensor file parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from sir_rnn.config import AppConfig, get_config
from sir_rnn.dataset.preprocessing import (
    DEFAULT_STATE_CLASSES,
    VALID_MODALITY_VALUES,
    VALID_SIR_SCAN_MODES,
    VALID_TIME_ORIGINS,
    NormalizationStats,
    PreprocessingConfig,
    slice_timeseries_causal,
)
from sir_rnn.ingest.ir64_parser import parse_64eye_timeseries
from sir_rnn.ingest.sir_json_parser import parse_sir_timeseries
from sir_rnn.models.classifier import ModelConfig, SIRSequenceClassifier
from sir_rnn.storage.models import ExperimentTimeSeries
from sir_rnn.training.tracking import list_local_runs
from sir_rnn.training.trainer import TrainingConfig, resolve_torch_device

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class TrainedModelBundle:
    """Self-contained loaded model checkpoint with preprocessing and train-only normalization stats."""

    run_id: str
    run_name: str
    dataset_version_id: str
    target_classes: list[str]
    state_classes: list[str]
    model_config: ModelConfig
    preproc_config: PreprocessingConfig
    norm_stats: NormalizationStats
    training_config: TrainingConfig
    best_epoch: int
    checkpoint_path: Path
    device: torch.device
    model: SIRSequenceClassifier

    @property
    def modality(self) -> str:
        return self.model_config.modality

    @property
    def grid_shape(self) -> tuple[int, int]:
        return self.model_config.grid_shape


def _resolve_checkpoint_path(
    run_id_or_path: str | Path,
    config: AppConfig | None = None,
) -> Path:
    if isinstance(run_id_or_path, Path):
        cand = run_id_or_path.expanduser()
        if cand.is_file():
            return cand.resolve()
        if cand.is_dir():
            pt = cand / "best_model.pt"
            if pt.is_file():
                return pt.resolve()
        raise FileNotFoundError(f"Model checkpoint not found at path: {run_id_or_path}")

    raw = str(run_id_or_path).strip()
    if not raw:
        raise ValueError("run_id_or_path must not be empty")

    as_path = Path(raw).expanduser()
    if as_path.is_file():
        return as_path.resolve()
    if as_path.is_dir() and (as_path / "best_model.pt").is_file():
        return (as_path / "best_model.pt").resolve()

    if raw in {".", ".."} or not _SAFE_RUN_ID_RE.match(raw):
        raise FileNotFoundError(f"Model checkpoint or valid run_id not found: {run_id_or_path!r}")

    cfg = config or get_config(ensure_dirs=False)
    run_ckpt = cfg.RUNS_DIR / raw / "best_model.pt"
    if run_ckpt.is_file():
        return run_ckpt.resolve()
    alt_ckpt = cfg.RUNS_DIR / raw / "artifacts" / "best_model.pt"
    if alt_ckpt.is_file():
        return alt_ckpt.resolve()
    raise FileNotFoundError(f"Checkpoint best_model.pt not found for run_id={raw!r} under {cfg.RUNS_DIR}")


def load_trained_bundle(
    run_id_or_path: str | Path,
    *,
    device: str = "auto",
    config: AppConfig | None = None,
) -> TrainedModelBundle:
    """Load a self-contained `best_model.pt` checkpoint by `run_id` or filesystem path."""
    ckpt_path = _resolve_checkpoint_path(run_id_or_path, config=config)
    torch_device = resolve_torch_device(device)
    payload = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint structure in {ckpt_path}")

    model_cfg = ModelConfig.from_dict(dict(payload["model_config"]))
    preproc_cfg = PreprocessingConfig.from_dict(dict(payload["preprocessing_config"]))
    norm_stats = NormalizationStats.from_dict(dict(payload["normalization_stats"]))
    train_cfg = TrainingConfig.from_dict(dict(payload.get("training_config") or {}))

    target_classes = [str(c) for c in payload.get("target_classes", [])]
    state_classes = [str(s) for s in payload.get("state_classes", list(DEFAULT_STATE_CLASSES))]

    model = SIRSequenceClassifier(model_cfg).to(torch_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    return TrainedModelBundle(
        run_id=str(payload.get("run_id") or ckpt_path.parent.name),
        run_name=str(payload.get("run_name") or ckpt_path.parent.name),
        dataset_version_id=str(payload.get("dataset_version_id") or ""),
        target_classes=target_classes,
        state_classes=state_classes,
        model_config=model_cfg,
        preproc_config=preproc_cfg,
        norm_stats=norm_stats,
        training_config=train_cfg,
        best_epoch=int(payload.get("best_epoch", 0)),
        checkpoint_path=ckpt_path,
        device=torch_device,
        model=model,
    )


def list_available_models(config: AppConfig | None = None) -> list[dict[str, Any]]:
    """Scan completed training runs in `RUNS_DIR` with `best_model.pt` and return model summaries."""
    cfg = config or get_config(ensure_dirs=False)
    local_runs = list_local_runs(config=cfg)
    available: list[dict[str, Any]] = []

    for meta in local_runs:
        if meta.get("status") != "completed":
            continue
        run_id = str(meta.get("run_id") or "")
        if not run_id:
            continue
        run_dir = Path(str(meta.get("run_dir") or (cfg.RUNS_DIR / run_id)))
        ckpt_path = run_dir / "best_model.pt"
        if not ckpt_path.is_file():
            continue

        params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
        summary = meta.get("summary") if isinstance(meta.get("summary"), dict) else {}
        model_params = params.get("model") if isinstance(params.get("model"), dict) else {}

        modality = str(params.get("modality") or model_params.get("modality") or "")
        target_classes = params.get("target_classes")
        dataset_version_id = str(params.get("dataset_version_id") or "")

        if not modality or not isinstance(target_classes, list):
            try:
                ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(ckpt_meta, dict):
                    mc = ckpt_meta.get("model_config") or {}
                    modality = modality or str(mc.get("modality") or "ir64")
                    if not isinstance(target_classes, list):
                        target_classes = list(ckpt_meta.get("target_classes") or [])
                    dataset_version_id = dataset_version_id or str(ckpt_meta.get("dataset_version_id") or "")
            except Exception:  # noqa: BLE001
                continue

        best_val_macro_f1 = summary.get("best_val_macro_f1")
        test_full_accuracy = summary.get("test_full_accuracy")
        if test_full_accuracy is None and (run_dir / "evaluation.json").is_file():
            try:
                eval_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
                test_full_accuracy = (
                    eval_doc.get("splits", {})
                    .get("test", {})
                    .get("timepoints", {})
                    .get("full", {})
                    .get("metrics", {})
                    .get("accuracy")
                )
            except (OSError, json.JSONDecodeError):
                pass

        available.append(
            {
                "run_id": run_id,
                "run_name": str(meta.get("run_name") or run_id),
                "modality": modality or "ir64",
                "target_classes": [str(c) for c in (target_classes or [])],
                "dataset_version_id": dataset_version_id,
                "created_at": meta.get("completed_at") or meta.get("started_at"),
                "best_val_macro_f1": float(best_val_macro_f1) if best_val_macro_f1 is not None else None,
                "test_full_accuracy": float(test_full_accuracy) if test_full_accuracy is not None else None,
                "best_epoch": summary.get("best_epoch"),
                "rnn_type": model_params.get("rnn_type"),
                "spatial_encoder": model_params.get("spatial_encoder"),
                "checkpoint_path": str(ckpt_path),
            }
        )

    return available


def predict_timeseries(
    bundle: TrainedModelBundle,
    ts: ExperimentTimeSeries,
    *,
    cutoff_sec: float | None = None,
    include_frames: bool = True,
) -> dict[str, Any]:
    """Run strictly causal step-by-step inference (`0..T-1`) on a heating `ExperimentTimeSeries`."""
    expected_hw = bundle.preproc_config.grid_shape
    if ts.sensor_modality != bundle.modality or ts.grid_shape != expected_hw:
        raise ValueError(
            f"Modality mismatch: model {bundle.run_id!r} expects modality={bundle.modality!r} "
            f"({expected_hw[0]}x{expected_hw[1]}), but input {ts.exp_id!r} has "
            f"sensor_modality={ts.sensor_modality!r} ({ts.grid_shape[0]}x{ts.grid_shape[1]})."
        )

    raw_slice = slice_timeseries_causal(
        ts,
        bundle.preproc_config,
        cutoff_sec=cutoff_sec,
        stats=None,
    )
    norm_slice = slice_timeseries_causal(
        ts,
        bundle.preproc_config,
        cutoff_sec=cutoff_sec,
        stats=bundle.norm_stats,
    )
    if raw_slice is None or norm_slice is None or norm_slice.spatial_frames.shape[0] == 0:
        raise ValueError(
            f"No causal frames available for experiment {ts.exp_id!r} at cutoff_sec={cutoff_sec!r}."
        )

    seq_len = int(norm_slice.spatial_frames.shape[0])
    spatial_t = (
        torch.from_numpy(np.ascontiguousarray(norm_slice.spatial_frames, dtype=np.float32))
        .unsqueeze(0)
        .to(bundle.device)
    )
    aux_t = (
        torch.from_numpy(np.ascontiguousarray(norm_slice.aux_features, dtype=np.float32))
        .unsqueeze(0)
        .to(bundle.device)
    )
    lengths_t = torch.tensor([seq_len], dtype=torch.long, device=bundle.device)

    bundle.model.eval()
    with torch.no_grad():
        outputs = bundle.model(spatial_t, aux_t, lengths=lengths_t)
        step_probs = torch.softmax(outputs["step_food_logits"][0], dim=-1).detach().cpu().numpy()
        state_step_probs: np.ndarray | None = None
        if bundle.model_config.enable_state_head and "step_state_logits" in outputs:
            state_step_probs = torch.softmax(outputs["step_state_logits"][0], dim=-1).detach().cpu().numpy()

    # Channel 0 of raw_slice holds unnormalized temperature frames aligned 1-to-1 with causal steps
    raw_temp_frames = raw_slice.spatial_frames[:, 0, :, :]
    elapsed_list = [round(float(x), 4) for x in raw_slice.elapsed_sec.tolist()]
    target_classes = list(bundle.target_classes)
    state_classes = list(bundle.state_classes)

    steps: list[dict[str, Any]] = []
    for step_idx in range(seq_len):
        probs_vec = step_probs[step_idx]
        pred_idx = int(np.argmax(probs_vec))
        pred_cls = target_classes[pred_idx]
        confidence = round(float(probs_vec[pred_idx]), 6)
        probs_dict = {
            cls_name: round(float(probs_vec[c_idx]), 6)
            for c_idx, cls_name in enumerate(target_classes)
        }
        frame_hw = raw_temp_frames[step_idx]
        step_entry: dict[str, Any] = {
            "step_index": int(step_idx),
            "elapsed_sec": elapsed_list[step_idx],
            "predicted_class": pred_cls,
            "confidence": confidence,
            "probabilities": probs_dict,
            "temp_min": round(float(np.min(frame_hw)), 3),
            "temp_max": round(float(np.max(frame_hw)), 3),
            "temp_mean": round(float(np.mean(frame_hw)), 3),
        }
        if state_step_probs is not None:
            st_vec = state_step_probs[step_idx]
            st_idx = int(np.argmax(st_vec))
            step_entry["predicted_state"] = state_classes[st_idx]
            step_entry["state_confidence"] = round(float(st_vec[st_idx]), 6)
            step_entry["state_probabilities"] = {
                st_name: round(float(st_vec[s_idx]), 6)
                for s_idx, st_name in enumerate(state_classes)
            }
        steps.append(step_entry)

    last_step = steps[-1]
    final_prediction: dict[str, Any] = {
        "predicted_class": last_step["predicted_class"],
        "confidence": last_step["confidence"],
        "probabilities": dict(last_step["probabilities"]),
        "elapsed_sec": last_step["elapsed_sec"],
    }
    if "predicted_state" in last_step:
        final_prediction["predicted_state"] = last_step["predicted_state"]
        final_prediction["state_confidence"] = last_step["state_confidence"]
        final_prediction["state_probabilities"] = dict(last_step["state_probabilities"])

    result: dict[str, Any] = {
        "exp_id": ts.exp_id,
        "modality": bundle.modality,
        "grid_shape": [int(expected_hw[0]), int(expected_hw[1])],
        "target_classes": target_classes,
        "num_steps": seq_len,
        "elapsed_sec": elapsed_list,
        "ended_before_cutoff": bool(raw_slice.ended_before_cutoff),
        "raw_duration_sec": round(float(raw_slice.raw_duration_sec), 4),
        "final_prediction": final_prediction,
        "steps": steps,
        "frames": np.round(raw_temp_frames.astype(np.float64), 3).tolist() if include_frames else None,
    }
    return result


def parse_uploaded_file_to_timeseries(
    filename: str,
    raw_bytes: bytes,
    *,
    modality: str,
    apply_ir_correction: bool = True,
    time_origin: str = "counter",
    sir_scan_mode: str = "mean",
) -> tuple[ExperimentTimeSeries, dict[str, Any]]:
    """Parse an uploaded `.log`, experiment record `.json`, or standalone SIR `.json` into `ExperimentTimeSeries`."""
    if modality not in VALID_MODALITY_VALUES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {VALID_MODALITY_VALUES}")
    if time_origin not in VALID_TIME_ORIGINS:
        raise ValueError(f"Unsupported time_origin {time_origin!r}; expected one of {VALID_TIME_ORIGINS}")
    if sir_scan_mode not in VALID_SIR_SCAN_MODES:
        raise ValueError(f"Unsupported sir_scan_mode {sir_scan_mode!r}; expected one of {VALID_SIR_SCAN_MODES}")
    if not raw_bytes:
        raise ValueError(f"Uploaded file {filename!r} is empty.")

    clean_name = Path(filename or "uploaded").name
    stem_id = Path(clean_name).stem or "uploaded"
    resolved_origin: Literal["counter", "first_frame"] = (
        "first_frame" if time_origin == "first_frame" else "counter"
    )
    resolved_mod: Literal["sr32", "ir64"] = "sr32" if modality == "sr32" else "ir64"

    is_json_candidate = clean_name.lower().endswith(".json") or raw_bytes.lstrip().startswith(b"{")
    if is_json_candidate:
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to decode JSON file {clean_name!r}: {exc}") from exc

        if not isinstance(doc, dict):
            raise ValueError(f"Uploaded JSON {clean_name!r} must have a JSON object at the root.")

        # Case 1: Standalone SIR JSON containing "sets"
        if isinstance(doc.get("sets"), list):
            exp_id = str(doc.get("id") or doc.get("name") or stem_id)
            ts = parse_sir_timeseries(
                doc,
                exp_id=exp_id,
                modality=resolved_mod,
                scan_mode=sir_scan_mode,
                apply_ir_correction=apply_ir_correction,
            )
            if ts.frame_count == 0:
                raise ValueError(
                    f"Uploaded SIR JSON {clean_name!r} contains 0 valid {modality!r} frames "
                    f"({'; '.join(ts.warnings) or 'no active sets'})."
                )
            meta: dict[str, Any] = {
                "filename": clean_name,
                "exp_id": exp_id,
                "source_kind": "sir_json",
                "title": str(doc.get("name") or exp_id),
                "modality": ts.sensor_modality,
                "grid_shape": list(ts.grid_shape),
                "frame_count": ts.frame_count,
                "duration_sec": ts.duration_sec,
                "warnings": list(ts.warnings),
            }
            return ts, meta

        # Case 2: Experiment record JSON containing "logRawData" or "logType"
        if "logRawData" in doc or "logType" in doc:
            exp_id = str(doc.get("id") or stem_id)
            title = str(doc.get("title") or exp_id)
            log_type = str(doc.get("logType") or "").strip().lower()
            log_file = str(doc.get("logFile") or "").strip().lower()
            raw_log = doc.get("logRawData")

            is_embedded_sir = (
                (isinstance(raw_log, dict) and isinstance(raw_log.get("sets"), list))
                or (isinstance(raw_log, str) and raw_log.lstrip().startswith("{"))
                or log_type == "sir"
                or log_file.endswith(".json")
            )

            if is_embedded_sir:
                ts = parse_sir_timeseries(
                    doc,
                    exp_id=exp_id,
                    modality=resolved_mod,
                    scan_mode=sir_scan_mode,
                    apply_ir_correction=apply_ir_correction,
                )
                if ts.frame_count == 0:
                    raise ValueError(
                        f"Uploaded SIR experiment record {clean_name!r} contains 0 valid {modality!r} frames "
                        f"({'; '.join(ts.warnings) or 'no active sets'})."
                    )
                source_kind = "record_sir"
            else:
                if modality == "sr32":
                    raise ValueError(
                        f"Modality mismatch: uploaded 64-eye experiment record {clean_name!r} only contains "
                        f"8x8 ('ir64') data and cannot be evaluated by a 32x32 ('sr32') model."
                    )
                ts = parse_64eye_timeseries(
                    str(raw_log or ""),
                    exp_id=exp_id,
                    time_origin=resolved_origin,
                    apply_ir_correction=apply_ir_correction,
                )
                if ts.frame_count == 0:
                    raise ValueError(
                        f"Uploaded 64-eye experiment record {clean_name!r} contains 0 valid IR packets "
                        f"({'; '.join(ts.warnings) or 'empty logRawData'})."
                    )
                source_kind = "record_ir64"

            foods = doc.get("foods") if isinstance(doc.get("foods"), list) else []
            first_food = foods[0] if foods and isinstance(foods[0], dict) else {}
            meta = {
                "filename": clean_name,
                "exp_id": exp_id,
                "source_kind": source_kind,
                "title": title,
                "raw_food_name": str(first_food.get("name") or doc.get("foodName") or ""),
                "raw_state": str(first_food.get("state") or doc.get("foodState") or ""),
                "modality": ts.sensor_modality,
                "grid_shape": list(ts.grid_shape),
                "frame_count": ts.frame_count,
                "duration_sec": ts.duration_sec,
                "warnings": list(ts.warnings),
            }
            return ts, meta

        raise ValueError(
            f"Unrecognized JSON schema in {clean_name!r}: expected 'sets' (SIR JSON) or 'logRawData' (experiment record)."
        )

    # Case 3: Raw 64-eye .log / .hex / .bin packet log
    if modality == "sr32":
        raise ValueError(
            f"Modality mismatch: uploaded 64-eye log {clean_name!r} only contains 8x8 ('ir64') data "
            f"and cannot be evaluated by a 32x32 ('sr32') model."
        )

    ts = parse_64eye_timeseries(
        raw_bytes,
        exp_id=stem_id,
        time_origin=resolved_origin,
        apply_ir_correction=apply_ir_correction,
    )
    if ts.frame_count == 0:
        raise ValueError(
            f"Uploaded log {clean_name!r} contains 0 valid 64-eye automatic IR packets "
            f"({'; '.join(ts.warnings) or 'invalid packet format'})."
        )

    meta = {
        "filename": clean_name,
        "exp_id": stem_id,
        "source_kind": "ir64_log",
        "title": stem_id,
        "modality": ts.sensor_modality,
        "grid_shape": list(ts.grid_shape),
        "frame_count": ts.frame_count,
        "duration_sec": ts.duration_sec,
        "warnings": list(ts.warnings),
    }
    return ts, meta
