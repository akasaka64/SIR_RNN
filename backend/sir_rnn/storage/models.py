"""Data models for standardized IR/SIR time series and the non-destructive SQLite catalog."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ExperimentTimeSeries:
    """Standardized heating temperature time series for 64-eye (8x8) or SIR (32x32) data."""

    exp_id: str
    sensor_modality: str
    elapsed_sec: np.ndarray
    frames: np.ndarray
    chamber_thermistor: np.ndarray | None = None
    ir_thermistor: np.ndarray | None = None
    start_info: dict[str, Any] | None = None
    end_info: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.elapsed_sec = np.asarray(self.elapsed_sec, dtype=np.float32).reshape(-1)
        frames_arr = np.asarray(self.frames, dtype=np.float32)
        if frames_arr.ndim != 3:
            raise ValueError(f"frames must have shape (T, H, W), got {frames_arr.shape}")
        if frames_arr.shape[0] != self.elapsed_sec.shape[0]:
            raise ValueError(
                f"frames length ({frames_arr.shape[0]}) must match elapsed_sec length ({self.elapsed_sec.shape[0]})"
            )
        self.frames = frames_arr

        if self.chamber_thermistor is not None:
            ct = np.asarray(self.chamber_thermistor, dtype=np.float32).reshape(-1)
            if ct.shape[0] != self.elapsed_sec.shape[0]:
                raise ValueError("chamber_thermistor length must match elapsed_sec length")
            self.chamber_thermistor = ct

        if self.ir_thermistor is not None:
            it = np.asarray(self.ir_thermistor, dtype=np.float32).reshape(-1)
            if it.shape[0] != self.elapsed_sec.shape[0]:
                raise ValueError("ir_thermistor length must match elapsed_sec length")
            self.ir_thermistor = it

        self.warnings = list(self.warnings)

    @property
    def frame_count(self) -> int:
        return int(self.frames.shape[0])

    @property
    def grid_shape(self) -> tuple[int, int]:
        return int(self.frames.shape[1]), int(self.frames.shape[2])

    @property
    def duration_sec(self) -> float:
        if self.elapsed_sec.size == 0:
            return 0.0
        return float(self.elapsed_sec[-1])


@dataclass
class LabelRule:
    """Mapping rule from raw food/state text to canonical label."""

    kind: str
    raw_text: str
    normalized_label: str
    priority: int = 100
    notes: str = ""
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "raw_text": self.raw_text,
            "normalized_label": self.normalized_label,
            "priority": self.priority,
            "notes": self.notes,
        }


@dataclass
class AnnotationHistoryEntry:
    """Audit trail record for manual label or inclusion edits."""

    exp_id: str
    field_changed: str
    old_value: str | None
    new_value: str | None
    reason: str
    changed_at: str
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "exp_id": self.exp_id,
            "field_changed": self.field_changed,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "reason": self.reason,
            "changed_at": self.changed_at,
        }


@dataclass
class ExperimentImage:
    """On-demand loaded image attachment from a source experiment JSON."""

    key: str
    slot: str
    name: str
    mime_type: str
    data_bytes: bytes
    data_url: str
    comment: str = ""

    @property
    def content(self) -> bytes:
        return self.data_bytes

    def to_dict(self, *, include_data_url: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "key": self.key,
            "slot": self.slot,
            "name": self.name,
            "mime_type": self.mime_type,
            "comment": self.comment,
            "size_bytes": len(self.data_bytes),
        }
        if include_data_url:
            payload["data_url"] = self.data_url
        return payload


@dataclass
class ExperimentRecord:
    """Catalog metadata row with non-destructive override resolution."""

    exp_id: str
    source_path: str
    source_rel_path: str
    source_kind: str
    source_mtime: float
    source_sha256: str
    title: str = ""
    exp_date: str = ""
    operator: str = ""
    machine_type: str = ""
    machine_unit: str = ""
    menu_id: str = ""
    cook_settings: str = ""
    food_count: int = 1
    raw_food_name: str = ""
    raw_state: str = ""
    amount: str = ""
    container_info: str = ""
    pos_info: str = ""
    source_notes: str = ""
    log_file: str = ""
    log_type: str = ""
    ir_sensor_type: str = ""
    has_ir64: bool = False
    has_sr32: bool = False
    frame_count: int = 0
    duration_sec: float = 0.0
    temp_min: float | None = None
    temp_max: float | None = None
    quality_warnings: list[str] = field(default_factory=list)
    available_images: list[dict[str, Any]] = field(default_factory=list)
    auto_food_label: str = ""
    auto_state_label: str = ""
    auto_is_included: bool = True
    auto_exclusion_reason: str = ""
    override_food_label: str | None = None
    override_state_label: str | None = None
    override_is_included: bool | None = None
    override_exclusion_reason: str | None = None
    curator_notes: str = ""
    updated_at: str = ""

    @property
    def quality_warnings_json(self) -> str:
        return json.dumps(self.quality_warnings, ensure_ascii=False)

    @property
    def available_images_json(self) -> str:
        return json.dumps(self.available_images, ensure_ascii=False)

    @property
    def effective_food_label(self) -> str:
        if self.override_food_label is not None:
            return self.override_food_label
        return self.auto_food_label

    @property
    def effective_state_label(self) -> str:
        if self.override_state_label is not None:
            return self.override_state_label
        return self.auto_state_label

    @property
    def effective_is_included(self) -> bool:
        if self.override_is_included is not None:
            return bool(self.override_is_included)
        if not self.effective_food_label:
            return False
        if not self.auto_is_included and self.auto_exclusion_reason == "食品ラベル未確定":
            return True
        return bool(self.auto_is_included)

    @property
    def effective_exclusion_reason(self) -> str:
        if self.effective_is_included:
            return ""
        if self.override_exclusion_reason:
            return self.override_exclusion_reason
        if self.override_is_included is False and not self.auto_exclusion_reason:
            return "手動除外"
        if not self.effective_food_label and not self.auto_exclusion_reason:
            return "食品ラベル未確定"
        return self.auto_exclusion_reason

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "source_path": self.source_path,
            "source_rel_path": self.source_rel_path,
            "source_kind": self.source_kind,
            "source_mtime": self.source_mtime,
            "source_sha256": self.source_sha256,
            "title": self.title,
            "exp_date": self.exp_date,
            "operator": self.operator,
            "machine_type": self.machine_type,
            "machine_unit": self.machine_unit,
            "menu_id": self.menu_id,
            "cook_settings": self.cook_settings,
            "food_count": self.food_count,
            "raw_food_name": self.raw_food_name,
            "raw_state": self.raw_state,
            "amount": self.amount,
            "container_info": self.container_info,
            "pos_info": self.pos_info,
            "source_notes": self.source_notes,
            "log_file": self.log_file,
            "log_type": self.log_type,
            "ir_sensor_type": self.ir_sensor_type,
            "has_ir64": self.has_ir64,
            "has_sr32": self.has_sr32,
            "frame_count": self.frame_count,
            "duration_sec": self.duration_sec,
            "temp_min": self.temp_min,
            "temp_max": self.temp_max,
            "quality_warnings": list(self.quality_warnings),
            "available_images": list(self.available_images),
            "auto_food_label": self.auto_food_label,
            "auto_state_label": self.auto_state_label,
            "auto_is_included": self.auto_is_included,
            "auto_exclusion_reason": self.auto_exclusion_reason,
            "override_food_label": self.override_food_label,
            "override_state_label": self.override_state_label,
            "override_is_included": self.override_is_included,
            "override_exclusion_reason": self.override_exclusion_reason,
            "curator_notes": self.curator_notes,
            "updated_at": self.updated_at,
            "effective_food_label": self.effective_food_label,
            "effective_state_label": self.effective_state_label,
            "effective_is_included": self.effective_is_included,
            "effective_exclusion_reason": self.effective_exclusion_reason,
        }


@dataclass
class CatalogSyncSummary:
    """Summary metrics returned by sync_catalog."""

    total_ingested: int
    records_count: int
    standalone_sir_count: int
    included_count: int
    excluded_count: int
    duplicate_sir_count: int
    food_counts: dict[str, int] = field(default_factory=dict)
    state_counts: dict[str, int] = field(default_factory=dict)
    modality_counts: dict[str, int] = field(default_factory=dict)
    exclusion_reason_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ingested": self.total_ingested,
            "records_count": self.records_count,
            "standalone_sir_count": self.standalone_sir_count,
            "included_count": self.included_count,
            "excluded_count": self.excluded_count,
            "duplicate_sir_count": self.duplicate_sir_count,
            "food_counts": dict(self.food_counts),
            "state_counts": dict(self.state_counts),
            "modality_counts": dict(self.modality_counts),
            "exclusion_reason_counts": dict(self.exclusion_reason_counts),
        }
