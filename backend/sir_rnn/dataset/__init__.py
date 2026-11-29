"""Leak-free dataset splitting, snapshot versioning, and causal preprocessing."""

from sir_rnn.dataset.preprocessing import (
    DEFAULT_STATE_CLASSES,
    VALID_MODALITY_VALUES,
    VALID_SIR_SCAN_MODES,
    VALID_TIME_ORIGINS,
    CausalSlice,
    HeatingSequenceDataset,
    HeatingSequenceSample,
    NormalizationStats,
    PreprocessingConfig,
    build_split_datasets,
    collate_heating_sequences,
    fit_normalization_stats,
    slice_timeseries_causal,
)
from sir_rnn.dataset.splitter import (
    UNSET_LABEL,
    VALID_SPLITS,
    SplitResult,
    split_experiments_stratified,
)
from sir_rnn.dataset.version_store import (
    DatasetEntry,
    DatasetVersion,
    create_dataset_version,
    get_dataset_version,
    list_dataset_versions,
    preview_dataset_candidates,
)

__all__ = [
    "CausalSlice",
    "DEFAULT_STATE_CLASSES",
    "DatasetEntry",
    "DatasetVersion",
    "HeatingSequenceDataset",
    "HeatingSequenceSample",
    "NormalizationStats",
    "PreprocessingConfig",
    "SplitResult",
    "UNSET_LABEL",
    "VALID_MODALITY_VALUES",
    "VALID_SIR_SCAN_MODES",
    "VALID_SPLITS",
    "VALID_TIME_ORIGINS",
    "build_split_datasets",
    "collate_heating_sequences",
    "create_dataset_version",
    "fit_normalization_stats",
    "get_dataset_version",
    "list_dataset_versions",
    "preview_dataset_candidates",
    "slice_timeseries_causal",
    "split_experiments_stratified",
]

