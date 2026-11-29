"""Strictly causal (t <= T) sequence slicing/resampling, train-only normalization, and PyTorch datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from sir_rnn.config import get_config
from sir_rnn.dataset.splitter import VALID_SPLITS
from sir_rnn.storage.catalog_db import CatalogDB
from sir_rnn.storage.models import ExperimentTimeSeries

VALID_MODALITY_VALUES: tuple[str, ...] = ("ir64", "sr32")
VALID_TIME_ORIGINS: tuple[str, ...] = ("counter", "first_frame")
VALID_SIR_SCAN_MODES: tuple[str, ...] = ("mean", "scan1", "scan2", "scan3", "scan4")
DEFAULT_STATE_CLASSES: tuple[str, ...] = ("冷凍", "冷蔵", "常温")

_CAUSAL_EPS: float = 1e-6
_MIN_STD: float = 1e-6
_ELAPSED_SCALE_SEC: float = 300.0


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for causal time-series resampling, feature channels, and sequence bounds."""

    modality: str = "ir64"
    time_origin: str = "counter"
    apply_ir_correction: bool = True
    sir_scan_mode: str = "mean"
    resample_interval_sec: float | None = 1.0
    include_delta_from_start: bool = True
    include_elapsed_feature: bool = True
    include_thermistor_features: bool = False
    max_seq_len: int = 300

    def __post_init__(self) -> None:
        if self.modality not in VALID_MODALITY_VALUES:
            raise ValueError(f"modality must be one of {VALID_MODALITY_VALUES}, got {self.modality!r}")
        if self.time_origin not in VALID_TIME_ORIGINS:
            raise ValueError(f"time_origin must be one of {VALID_TIME_ORIGINS}, got {self.time_origin!r}")
        if self.sir_scan_mode not in VALID_SIR_SCAN_MODES:
            raise ValueError(f"sir_scan_mode must be one of {VALID_SIR_SCAN_MODES}, got {self.sir_scan_mode!r}")
        if int(self.max_seq_len) < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        object.__setattr__(self, "max_seq_len", int(self.max_seq_len))
        if self.resample_interval_sec is not None:
            dt_val = float(self.resample_interval_sec)
            object.__setattr__(self, "resample_interval_sec", dt_val if dt_val > 0.0 else None)

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (8, 8) if self.modality == "ir64" else (32, 32)

    @property
    def spatial_channels(self) -> int:
        return 2 if self.include_delta_from_start else 1

    @property
    def aux_feature_names(self) -> list[str]:
        names: list[str] = []
        if self.include_elapsed_feature:
            names.append("elapsed_scaled")
        if self.include_thermistor_features:
            names.extend(
                [
                    "chamber_thermistor",
                    "ir_thermistor",
                    "chamber_thermistor_avail",
                    "ir_thermistor_avail",
                ]
            )
        return names

    @property
    def num_aux_features(self) -> int:
        return len(self.aux_feature_names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "time_origin": self.time_origin,
            "apply_ir_correction": bool(self.apply_ir_correction),
            "sir_scan_mode": self.sir_scan_mode,
            "resample_interval_sec": self.resample_interval_sec,
            "include_delta_from_start": bool(self.include_delta_from_start),
            "include_elapsed_feature": bool(self.include_elapsed_feature),
            "include_thermistor_features": bool(self.include_thermistor_features),
            "max_seq_len": int(self.max_seq_len),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessingConfig:
        raw_dt = data.get("resample_interval_sec", 1.0)
        return cls(
            modality=str(data.get("modality", "ir64")),
            time_origin=str(data.get("time_origin", "counter")),
            apply_ir_correction=bool(data.get("apply_ir_correction", True)),
            sir_scan_mode=str(data.get("sir_scan_mode", "mean")),
            resample_interval_sec=float(raw_dt) if raw_dt is not None else None,
            include_delta_from_start=bool(data.get("include_delta_from_start", True)),
            include_elapsed_feature=bool(data.get("include_elapsed_feature", True)),
            include_thermistor_features=bool(data.get("include_thermistor_features", False)),
            max_seq_len=int(data.get("max_seq_len", 300)),
        )


@dataclass(frozen=True)
class NormalizationStats:
    """Train-split-only standardization statistics for spatial channels and auxiliary features."""

    channel_mean: list[float]
    channel_std: list[float]
    aux_mean: list[float]
    aux_std: list[float]
    num_train_experiments: int
    num_train_frames: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_mean": [float(x) for x in self.channel_mean],
            "channel_std": [float(x) for x in self.channel_std],
            "aux_mean": [float(x) for x in self.aux_mean],
            "aux_std": [float(x) for x in self.aux_std],
            "num_train_experiments": int(self.num_train_experiments),
            "num_train_frames": int(self.num_train_frames),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizationStats:
        return cls(
            channel_mean=[float(x) for x in data["channel_mean"]],
            channel_std=[max(float(x), _MIN_STD) for x in data["channel_std"]],
            aux_mean=[float(x) for x in data.get("aux_mean", [])],
            aux_std=[max(float(x), _MIN_STD) for x in data.get("aux_std", [])],
            num_train_experiments=int(data["num_train_experiments"]),
            num_train_frames=int(data["num_train_frames"]),
        )


@dataclass
class CausalSlice:
    """Causally truncated (t <= cutoff_sec) and optionally resampled/normalized sequence slice."""

    exp_id: str
    spatial_frames: np.ndarray  # (T, C, H, W) float32
    aux_features: np.ndarray  # (T, F_aux) float32
    elapsed_sec: np.ndarray  # (T,) float32
    raw_duration_sec: float
    ended_before_cutoff: bool


def _apply_normalization(
    spatial_frames: np.ndarray,
    aux_features: np.ndarray,
    config: PreprocessingConfig,
    stats: NormalizationStats,
) -> tuple[np.ndarray, np.ndarray]:
    if len(stats.channel_mean) != spatial_frames.shape[1] or len(stats.channel_std) != spatial_frames.shape[1]:
        raise ValueError(
            f"NormalizationStats channel count ({len(stats.channel_mean)}) "
            f"does not match spatial_frames channels ({spatial_frames.shape[1]})"
        )
    c_mean = np.asarray(stats.channel_mean, dtype=np.float32).reshape(1, -1, 1, 1)
    c_std = np.maximum(np.asarray(stats.channel_std, dtype=np.float32), _MIN_STD).reshape(1, -1, 1, 1)
    norm_spatial = ((spatial_frames - c_mean) / c_std).astype(np.float32, copy=False)

    f_aux = aux_features.shape[1]
    if f_aux == 0:
        return norm_spatial, aux_features

    if len(stats.aux_mean) != f_aux or len(stats.aux_std) != f_aux:
        raise ValueError(
            f"NormalizationStats aux count ({len(stats.aux_mean)}) does not match aux_features ({f_aux})"
        )

    a_mean = np.asarray(stats.aux_mean, dtype=np.float32).reshape(1, -1)
    a_std = np.maximum(np.asarray(stats.aux_std, dtype=np.float32), _MIN_STD).reshape(1, -1)
    norm_aux = ((aux_features - a_mean) / a_std).astype(np.float32)

    # Keep unavailable thermistor slots strictly at 0.0 and binary availability masks untouched
    if config.include_thermistor_features:
        offset = 1 if config.include_elapsed_feature else 0
        c_mask = aux_features[:, offset + 2]
        i_mask = aux_features[:, offset + 3]
        norm_aux[:, offset] = np.where(c_mask > 0.5, norm_aux[:, offset], np.float32(0.0))
        norm_aux[:, offset + 1] = np.where(i_mask > 0.5, norm_aux[:, offset + 1], np.float32(0.0))
        norm_aux[:, offset + 2] = c_mask
        norm_aux[:, offset + 3] = i_mask

    return norm_spatial, norm_aux


def slice_timeseries_causal(
    ts: ExperimentTimeSeries,
    config: PreprocessingConfig,
    *,
    cutoff_sec: float | None = None,
    stats: NormalizationStats | None = None,
) -> CausalSlice | None:
    """Causally slice `ts` using ONLY observations at `elapsed_sec <= cutoff_sec`."""
    if ts.elapsed_sec.size == 0 or ts.frames.shape[0] == 0:
        return None

    # Metadata-only duration report — NEVER enters spatial_frames, aux_features, or elapsed_sec
    raw_duration_sec = float(ts.elapsed_sec[-1])
    ended_before_cutoff = bool(cutoff_sec is not None and raw_duration_sec < float(cutoff_sec) - _CAUSAL_EPS)

    # CRITICAL CAUSALITY INVARIANT: immediately discard all future samples > cutoff_sec
    # before computing frames[0], resampling, channels, aux features, or normalization.
    if cutoff_sec is not None:
        cutoff_val = float(cutoff_sec)
        causal_mask = ts.elapsed_sec <= (cutoff_val + _CAUSAL_EPS)
        if not np.any(causal_mask):
            return None
        elapsed = np.array(ts.elapsed_sec[causal_mask], dtype=np.float32, copy=True)
        frames = np.array(ts.frames[causal_mask], dtype=np.float32, copy=True)
        chamber_th = (
            np.array(ts.chamber_thermistor[causal_mask], dtype=np.float32, copy=True)
            if ts.chamber_thermistor is not None
            else None
        )
        ir_th = (
            np.array(ts.ir_thermistor[causal_mask], dtype=np.float32, copy=True)
            if ts.ir_thermistor is not None
            else None
        )
    else:
        elapsed = np.array(ts.elapsed_sec, dtype=np.float32, copy=True)
        frames = np.array(ts.frames, dtype=np.float32, copy=True)
        chamber_th = (
            np.array(ts.chamber_thermistor, dtype=np.float32, copy=True)
            if ts.chamber_thermistor is not None
            else None
        )
        ir_th = (
            np.array(ts.ir_thermistor, dtype=np.float32, copy=True)
            if ts.ir_thermistor is not None
            else None
        )

    if elapsed.size > 1 and bool(np.any(np.diff(elapsed) < 0)):
        order = np.argsort(elapsed, kind="mergesort")
        elapsed = elapsed[order]
        frames = frames[order]
        if chamber_th is not None:
            chamber_th = chamber_th[order]
        if ir_th is not None:
            ir_th = ir_th[order]

    # Causal zero-order hold resampling onto uniform grid [t_start, t_start + dt, ...]
    if config.resample_interval_sec is not None and config.resample_interval_sec > 0.0:
        dt_sec = float(config.resample_interval_sec)
        t_start = float(elapsed[0])
        t_last = float(elapsed[-1])
        n_steps = int(np.floor((t_last - t_start + _CAUSAL_EPS) / dt_sec)) + 1
        t_grid_f64 = t_start + np.arange(max(1, n_steps), dtype=np.float64) * dt_sec
        if cutoff_sec is not None:
            t_grid_f64 = t_grid_f64[t_grid_f64 <= float(cutoff_sec) + _CAUSAL_EPS]
        t_grid = t_grid_f64.astype(np.float32)

        # Previous-observation lookup: elapsed[idx] <= t_grid, never looking into elapsed > t_grid
        idx = np.searchsorted(elapsed, t_grid, side="right") - 1
        idx = np.clip(idx, 0, len(elapsed) - 1)

        elapsed = t_grid
        frames = frames[idx]
        if chamber_th is not None:
            chamber_th = chamber_th[idx]
        if ir_th is not None:
            ir_th = ir_th[idx]

    # Anchor delta channel strictly at first causal frame before max_seq_len windowing
    initial_frame = frames[0:1].copy()

    if len(elapsed) > config.max_seq_len:
        start_idx = len(elapsed) - config.max_seq_len
        elapsed = elapsed[start_idx:]
        frames = frames[start_idx:]
        if chamber_th is not None:
            chamber_th = chamber_th[start_idx:]
        if ir_th is not None:
            ir_th = ir_th[start_idx:]

    if config.include_delta_from_start:
        delta_frames = frames - initial_frame
        spatial_frames = np.stack([frames, delta_frames], axis=1).astype(np.float32, copy=False)
    else:
        spatial_frames = frames[:, np.newaxis, :, :].astype(np.float32, copy=False)

    aux_cols: list[np.ndarray] = []
    if config.include_elapsed_feature:
        aux_cols.append((elapsed / np.float32(_ELAPSED_SCALE_SEC)).astype(np.float32))

    if config.include_thermistor_features:
        if chamber_th is not None:
            c_valid = np.isfinite(chamber_th)
            c_vals = np.where(c_valid, chamber_th, np.float32(0.0)).astype(np.float32)
            c_mask = c_valid.astype(np.float32)
        else:
            c_vals = np.zeros_like(elapsed, dtype=np.float32)
            c_mask = np.zeros_like(elapsed, dtype=np.float32)

        if ir_th is not None:
            i_valid = np.isfinite(ir_th)
            i_vals = np.where(i_valid, ir_th, np.float32(0.0)).astype(np.float32)
            i_mask = i_valid.astype(np.float32)
        else:
            i_vals = np.zeros_like(elapsed, dtype=np.float32)
            i_mask = np.zeros_like(elapsed, dtype=np.float32)

        aux_cols.extend([c_vals, i_vals, c_mask, i_mask])

    if aux_cols:
        aux_features = np.stack(aux_cols, axis=1).astype(np.float32, copy=False)
    else:
        aux_features = np.zeros((len(elapsed), 0), dtype=np.float32)

    if stats is not None:
        spatial_frames, aux_features = _apply_normalization(spatial_frames, aux_features, config, stats)

    return CausalSlice(
        exp_id=ts.exp_id,
        spatial_frames=spatial_frames,
        aux_features=aux_features,
        elapsed_sec=elapsed,
        raw_duration_sec=raw_duration_sec,
        ended_before_cutoff=ended_before_cutoff,
    )


def fit_normalization_stats(
    train_timeseries: list[ExperimentTimeSeries],
    config: PreprocessingConfig,
) -> NormalizationStats:
    """Fit spatial channel and auxiliary feature standardization statistics strictly on train series."""
    if not train_timeseries:
        raise ValueError("train_timeseries must not be empty when fitting NormalizationStats")

    slices: list[CausalSlice] = []
    for ts in train_timeseries:
        sl = slice_timeseries_causal(ts, config, cutoff_sec=None, stats=None)
        if sl is not None and sl.spatial_frames.shape[0] > 0:
            slices.append(sl)

    if not slices:
        raise ValueError("No valid non-empty training sequences available to fit NormalizationStats")

    num_channels = config.spatial_channels
    channel_sum = np.zeros(num_channels, dtype=np.float64)
    channel_sq_sum = np.zeros(num_channels, dtype=np.float64)
    total_pixels_per_channel = 0
    total_frames = 0

    for sl in slices:
        # sl.spatial_frames: (T, C, H, W)
        t_len, _, h, w = sl.spatial_frames.shape
        total_frames += int(t_len)
        total_pixels_per_channel += int(t_len * h * w)
        arr64 = sl.spatial_frames.astype(np.float64)
        channel_sum += arr64.sum(axis=(0, 2, 3))
        channel_sq_sum += np.square(arr64).sum(axis=(0, 2, 3))

    c_mean = channel_sum / max(1, total_pixels_per_channel)
    c_var = np.maximum(channel_sq_sum / max(1, total_pixels_per_channel) - np.square(c_mean), 0.0)
    c_std = np.maximum(np.sqrt(c_var), _MIN_STD)

    f_aux = config.num_aux_features
    aux_mean: list[float] = []
    aux_std: list[float] = []

    if f_aux > 0:
        all_aux = np.concatenate([sl.aux_features for sl in slices], axis=0).astype(np.float64)
        col_idx = 0
        if config.include_elapsed_feature:
            el_col = all_aux[:, col_idx]
            aux_mean.append(float(el_col.mean()))
            aux_std.append(max(float(el_col.std()), _MIN_STD))
            col_idx += 1

        if config.include_thermistor_features:
            c_vals = all_aux[:, col_idx]
            i_vals = all_aux[:, col_idx + 1]
            c_mask = all_aux[:, col_idx + 2] > 0.5
            i_mask = all_aux[:, col_idx + 3] > 0.5

            if np.any(c_mask):
                aux_mean.append(float(c_vals[c_mask].mean()))
                aux_std.append(max(float(c_vals[c_mask].std()), _MIN_STD))
            else:
                aux_mean.append(0.0)
                aux_std.append(1.0)

            if np.any(i_mask):
                aux_mean.append(float(i_vals[i_mask].mean()))
                aux_std.append(max(float(i_vals[i_mask].std()), _MIN_STD))
            else:
                aux_mean.append(0.0)
                aux_std.append(1.0)

            # Availability mask channels stay unscaled {0.0, 1.0}
            aux_mean.extend([0.0, 0.0])
            aux_std.extend([1.0, 1.0])

    return NormalizationStats(
        channel_mean=[float(x) for x in c_mean],
        channel_std=[float(x) for x in c_std],
        aux_mean=aux_mean,
        aux_std=aux_std,
        num_train_experiments=len(slices),
        num_train_frames=total_frames,
    )


@dataclass
class HeatingSequenceSample:
    """Single tensorized heating experiment slice ready for DataLoader collation."""

    exp_id: str
    spatial: torch.Tensor  # (T, C, H, W) float32
    aux: torch.Tensor  # (T, F_aux) float32
    elapsed_sec: torch.Tensor  # (T,) float32
    food_target: int = -1
    state_target: int = -1
    raw_duration_sec: float = 0.0
    ended_before_cutoff: bool = False
    cutoff_sec: float | None = None

    @property
    def length(self) -> int:
        return int(self.spatial.shape[0])


class HeatingSequenceDataset(Dataset[HeatingSequenceSample]):
    """PyTorch Dataset wrapping causal slices of heating experiments with optional cutoff re-slicing."""

    def __init__(
        self,
        timeseries: Sequence[ExperimentTimeSeries],
        config: PreprocessingConfig,
        *,
        stats: NormalizationStats | None = None,
        food_targets: Sequence[int] | None = None,
        state_targets: Sequence[int] | None = None,
        cutoff_sec: float | None = None,
    ) -> None:
        n = len(timeseries)
        if food_targets is not None and len(food_targets) != n:
            raise ValueError(f"food_targets length ({len(food_targets)}) != timeseries length ({n})")
        if state_targets is not None and len(state_targets) != n:
            raise ValueError(f"state_targets length ({len(state_targets)}) != timeseries length ({n})")

        self.config = config
        self.stats = stats
        self.cutoff_sec = cutoff_sec
        self._source_timeseries = list(timeseries)
        self._food_targets = [int(x) for x in food_targets] if food_targets is not None else [-1] * n
        self._state_targets = [int(x) for x in state_targets] if state_targets is not None else [-1] * n

        self.samples: list[HeatingSequenceSample] = []
        self.skipped_exp_ids: list[str] = []

        for ts, f_tgt, s_tgt in zip(
            self._source_timeseries,
            self._food_targets,
            self._state_targets,
            strict=True,
        ):
            sl = slice_timeseries_causal(ts, config, cutoff_sec=cutoff_sec, stats=stats)
            if sl is None or sl.spatial_frames.shape[0] == 0:
                self.skipped_exp_ids.append(ts.exp_id)
                continue
            self.samples.append(
                HeatingSequenceSample(
                    exp_id=sl.exp_id,
                    spatial=torch.from_numpy(np.ascontiguousarray(sl.spatial_frames, dtype=np.float32)),
                    aux=torch.from_numpy(np.ascontiguousarray(sl.aux_features, dtype=np.float32)),
                    elapsed_sec=torch.from_numpy(np.ascontiguousarray(sl.elapsed_sec, dtype=np.float32)),
                    food_target=f_tgt,
                    state_target=s_tgt,
                    raw_duration_sec=sl.raw_duration_sec,
                    ended_before_cutoff=sl.ended_before_cutoff,
                    cutoff_sec=cutoff_sec,
                )
            )

    def with_cutoff(self, cutoff_sec: float | None) -> HeatingSequenceDataset:
        """Return a new dataset causally sliced at `cutoff_sec` using identical stats and targets."""
        return HeatingSequenceDataset(
            self._source_timeseries,
            self.config,
            stats=self.stats,
            food_targets=self._food_targets,
            state_targets=self._state_targets,
            cutoff_sec=cutoff_sec,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> HeatingSequenceSample:
        return self.samples[index]


def collate_heating_sequences(batch: Sequence[HeatingSequenceSample]) -> dict[str, Any]:
    """Pad variable-length HeatingSequenceSamples into batch-first PyTorch tensors with validity mask."""
    if not batch:
        raise ValueError("Cannot collate an empty batch of HeatingSequenceSamples")

    bsz = len(batch)
    lengths_list = [sample.length for sample in batch]
    t_max = max(lengths_list)
    _, c_dim, height, width = batch[0].spatial.shape
    f_aux = batch[0].aux.shape[1]

    spatial = torch.zeros((bsz, t_max, c_dim, height, width), dtype=torch.float32)
    aux = torch.zeros((bsz, t_max, f_aux), dtype=torch.float32)
    elapsed_sec = torch.zeros((bsz, t_max), dtype=torch.float32)
    mask = torch.zeros((bsz, t_max), dtype=torch.bool)
    lengths = torch.tensor(lengths_list, dtype=torch.long)
    food_targets = torch.tensor([sample.food_target for sample in batch], dtype=torch.long)
    state_targets = torch.tensor([sample.state_target for sample in batch], dtype=torch.long)
    exp_ids = [sample.exp_id for sample in batch]
    ended_before_cutoff = [bool(sample.ended_before_cutoff) for sample in batch]

    for i, sample in enumerate(batch):
        seq_len = sample.length
        spatial[i, :seq_len] = sample.spatial
        if f_aux > 0:
            aux[i, :seq_len] = sample.aux
        elapsed_sec[i, :seq_len] = sample.elapsed_sec
        mask[i, :seq_len] = True

    return {
        "spatial": spatial,
        "aux": aux,
        "lengths": lengths,
        "elapsed_sec": elapsed_sec,
        "mask": mask,
        "food_targets": food_targets,
        "state_targets": state_targets,
        "exp_ids": exp_ids,
        "ended_before_cutoff": ended_before_cutoff,
    }


def _load_snapshot_entry_timeseries(
    db: CatalogDB,
    exp_id: str,
    source_rel_path: str,
    has_sr32: bool,
    config: PreprocessingConfig,
    *,
    data_root: Path | None = None,
) -> ExperimentTimeSeries:
    time_origin_lit: Literal["counter", "first_frame"] = (
        "first_frame" if config.time_origin == "first_frame" else "counter"
    )
    record = db.get_experiment(exp_id)
    if record is not None:
        return db.load_experiment_timeseries(
            exp_id,
            modality=config.modality,
            time_origin=time_origin_lit,
            scan_mode=config.sir_scan_mode,
            apply_ir_correction=config.apply_ir_correction,
            data_root=data_root,
        )

    # Fallback directly to source_rel_path if entry is no longer in CatalogDB
    root = Path(data_root) if data_root is not None else get_config(ensure_dirs=False).DATA_ROOT
    src_file = root / source_rel_path
    if not src_file.is_file():
        raise FileNotFoundError(f"Source file for snapshot entry {exp_id} not found: {src_file}")

    if has_sr32 or source_rel_path.startswith("SIR_json"):
        from sir_rnn.ingest.sir_json_parser import parse_sir_timeseries

        resolved_mod: Literal["sr32", "ir64"] = "sr32" if config.modality == "sr32" else "ir64"
        return parse_sir_timeseries(
            src_file,
            exp_id=exp_id,
            modality=resolved_mod,
            scan_mode=config.sir_scan_mode,
            apply_ir_correction=config.apply_ir_correction,
        )

    from sir_rnn.ingest.ir64_parser import parse_64eye_timeseries

    return parse_64eye_timeseries(
        src_file,
        exp_id=exp_id,
        time_origin=time_origin_lit,
        apply_ir_correction=config.apply_ir_correction,
    )


def build_split_datasets(
    dataset_version: Any,
    db: CatalogDB,
    *,
    preproc_config: PreprocessingConfig | None = None,
    state_classes: list[str] | None = None,
    data_root: Path | None = None,
) -> tuple[dict[str, HeatingSequenceDataset], NormalizationStats, dict[str, ExperimentTimeSeries]]:
    """Load train/val/test datasets, train-only NormalizationStats, and cached ExperimentTimeSeries."""
    if preproc_config is not None:
        resolved_cfg = preproc_config
    else:
        merged_defaults = dict(dataset_version.preprocessing_defaults)
        merged_defaults.setdefault("modality", dataset_version.modality)
        merged_defaults.setdefault("sir_scan_mode", dataset_version.sir_scan_mode)
        resolved_cfg = PreprocessingConfig.from_dict(merged_defaults)

    resolved_state_classes = list(state_classes) if state_classes is not None else list(DEFAULT_STATE_CLASSES)
    food_to_idx = {label: idx for idx, label in enumerate(dataset_version.target_classes)}
    state_to_idx = {label: idx for idx, label in enumerate(resolved_state_classes)}

    timeseries_cache: dict[str, ExperimentTimeSeries] = {}
    for entry in dataset_version.entries:
        timeseries_cache[entry.exp_id] = _load_snapshot_entry_timeseries(
            db,
            entry.exp_id,
            entry.source_rel_path,
            entry.has_sr32,
            resolved_cfg,
            data_root=data_root,
        )

    train_entries = [e for e in dataset_version.entries if e.split == "train"]
    train_ts = [timeseries_cache[e.exp_id] for e in train_entries]
    stats = fit_normalization_stats(train_ts, resolved_cfg)

    datasets: dict[str, HeatingSequenceDataset] = {}
    for split_name in VALID_SPLITS:
        split_entries = [e for e in dataset_version.entries if e.split == split_name]
        split_ts = [timeseries_cache[e.exp_id] for e in split_entries]
        split_food_targets = [food_to_idx.get(e.food_label, -1) for e in split_entries]
        split_state_targets = [state_to_idx.get(e.state_label, -1) for e in split_entries]
        datasets[split_name] = HeatingSequenceDataset(
            split_ts,
            resolved_cfg,
            stats=stats,
            food_targets=split_food_targets,
            state_targets=split_state_targets,
            cutoff_sec=None,
        )

    return datasets, stats, timeseries_cache
