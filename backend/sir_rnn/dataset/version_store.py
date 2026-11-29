"""Immutable JSON-backed dataset snapshot versioning and candidate preview utilities."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import statistics
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sir_rnn.config import AppConfig, get_config
from sir_rnn.dataset.preprocessing import PreprocessingConfig, VALID_MODALITY_VALUES, VALID_SIR_SCAN_MODES
from sir_rnn.dataset.splitter import UNSET_LABEL, VALID_SPLITS, split_experiments_stratified
from sir_rnn.storage.catalog_db import CatalogDB
from sir_rnn.storage.models import ExperimentRecord

_SAFE_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _generate_version_id(name: str, datasets_dir: Path) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha256(f"{name}:{stamp}:{uuid.uuid4().hex}".encode("utf-8")).hexdigest()[:6]
    candidate = f"ds_{stamp}_{digest}"
    while (datasets_dir / f"{candidate}.json").exists():
        digest = uuid.uuid4().hex[:6]
        candidate = f"ds_{stamp}_{digest}"
    return candidate


def _validate_version_id(version_id: str) -> str:
    cleaned = version_id.strip()
    if not cleaned or ".." in cleaned or not _SAFE_VERSION_ID_RE.match(cleaned):
        raise ValueError(f"Invalid dataset version_id: {version_id!r}")
    return cleaned


def _duration_summary(durations: list[float]) -> dict[str, float]:
    if not durations:
        return {"min": 0.0, "median": 0.0, "max": 0.0}
    ordered = sorted(float(d) for d in durations)
    return {
        "min": round(ordered[0], 3),
        "median": round(float(statistics.median(ordered)), 3),
        "max": round(ordered[-1], 3),
    }


@dataclass(frozen=True)
class DatasetEntry:
    """Frozen experiment record snapshot inside an immutable DatasetVersion."""

    exp_id: str
    title: str
    source_rel_path: str
    source_sha256: str
    food_label: str
    state_label: str
    split: str
    has_ir64: bool
    has_sr32: bool
    frame_count: int
    duration_sec: float
    machine_type: str = ""
    menu_id: str = ""
    amount: str = ""
    container_info: str = ""

    @classmethod
    def from_record(cls, record: ExperimentRecord, split: str) -> DatasetEntry:
        return cls(
            exp_id=record.exp_id,
            title=record.title,
            source_rel_path=record.source_rel_path,
            source_sha256=record.source_sha256,
            food_label=record.effective_food_label,
            state_label=record.effective_state_label,
            split=split,
            has_ir64=bool(record.has_ir64),
            has_sr32=bool(record.has_sr32),
            frame_count=int(record.frame_count),
            duration_sec=float(record.duration_sec),
            machine_type=record.machine_type,
            menu_id=record.menu_id,
            amount=record.amount,
            container_info=record.container_info,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "title": self.title,
            "source_rel_path": self.source_rel_path,
            "source_sha256": self.source_sha256,
            "food_label": self.food_label,
            "state_label": self.state_label,
            "split": self.split,
            "has_ir64": self.has_ir64,
            "has_sr32": self.has_sr32,
            "frame_count": self.frame_count,
            "duration_sec": self.duration_sec,
            "machine_type": self.machine_type,
            "menu_id": self.menu_id,
            "amount": self.amount,
            "container_info": self.container_info,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetEntry:
        return cls(
            exp_id=str(data["exp_id"]),
            title=str(data.get("title", "")),
            source_rel_path=str(data["source_rel_path"]),
            source_sha256=str(data.get("source_sha256", "")),
            food_label=str(data.get("food_label", "")),
            state_label=str(data.get("state_label", "")),
            split=str(data["split"]),
            has_ir64=bool(data.get("has_ir64", False)),
            has_sr32=bool(data.get("has_sr32", False)),
            frame_count=int(data.get("frame_count", 0)),
            duration_sec=float(data.get("duration_sec", 0.0)),
            machine_type=str(data.get("machine_type", "")),
            menu_id=str(data.get("menu_id", "")),
            amount=str(data.get("amount", "")),
            container_info=str(data.get("container_info", "")),
        )


@dataclass(frozen=True)
class DatasetVersion:
    """Immutable dataset version snapshot stored under WORKSPACE_DIR/datasets/{version_id}.json."""

    version_id: str
    name: str
    description: str
    created_at: str
    modality: str
    sir_scan_mode: str
    target_classes: list[str]
    filter_config: dict[str, Any]
    preprocessing_defaults: dict[str, Any]
    split_seed: int
    split_ratios: dict[str, float]
    splits: dict[str, list[str]]
    entries: list[DatasetEntry]
    summary: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def class_to_idx(self) -> dict[str, int]:
        return {cls_name: idx for idx, cls_name in enumerate(self.target_classes)}

    @property
    def entry_map(self) -> dict[str, DatasetEntry]:
        return {entry.exp_id: entry for entry in self.entries}

    def entries_for_split(self, split: str) -> list[DatasetEntry]:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; expected one of {VALID_SPLITS}")
        return [entry for entry in self.entries if entry.split == split]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "modality": self.modality,
            "sir_scan_mode": self.sir_scan_mode,
            "target_classes": list(self.target_classes),
            "filter_config": dict(self.filter_config),
            "preprocessing_defaults": dict(self.preprocessing_defaults),
            "split_seed": int(self.split_seed),
            "split_ratios": dict(self.split_ratios),
            "splits": {k: list(v) for k, v in self.splits.items()},
            "entries": [e.to_dict() for e in self.entries],
            "summary": dict(self.summary),
            "warnings": list(self.warnings),
        }

    def to_metadata_summary(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "modality": self.modality,
            "sir_scan_mode": self.sir_scan_mode,
            "target_classes": list(self.target_classes),
            "split_seed": int(self.split_seed),
            "split_ratios": dict(self.split_ratios),
            "entry_count": len(self.entries),
            "summary": dict(self.summary),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetVersion:
        raw_splits = data.get("splits", {})
        splits = {s: [str(x) for x in raw_splits.get(s, [])] for s in VALID_SPLITS}
        entries = [DatasetEntry.from_dict(item) for item in data.get("entries", [])]
        return cls(
            version_id=str(data["version_id"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            created_at=str(data["created_at"]),
            modality=str(data["modality"]),
            sir_scan_mode=str(data.get("sir_scan_mode", "mean")),
            target_classes=[str(c) for c in data.get("target_classes", [])],
            filter_config=dict(data.get("filter_config", {})),
            preprocessing_defaults=dict(data.get("preprocessing_defaults", {})),
            split_seed=int(data.get("split_seed", 42)),
            split_ratios={k: float(v) for k, v in data.get("split_ratios", {}).items()},
            splits=splits,
            entries=entries,
            summary=dict(data.get("summary", {})),
            warnings=[str(w) for w in data.get("warnings", [])],
        )


def _filter_candidate_records(
    db: CatalogDB,
    *,
    modality: str,
    target_classes: list[str] | None,
    allowed_states: list[str] | None,
    min_duration_sec: float,
    include_excluded: bool,
) -> tuple[list[ExperimentRecord], list[ExperimentRecord]]:
    if modality not in VALID_MODALITY_VALUES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {VALID_MODALITY_VALUES}")

    pool = db.list_experiments(included_only=not include_excluded)
    target_set = set(target_classes) if target_classes is not None else None
    state_set = set(allowed_states) if allowed_states is not None else None

    matching: list[ExperimentRecord] = []
    for rec in pool:
        if rec.frame_count <= 0:
            continue
        if modality == "ir64" and not rec.has_ir64:
            continue
        if modality == "sr32" and not rec.has_sr32:
            continue
        if not rec.effective_food_label:
            continue
        if target_set is not None and rec.effective_food_label not in target_set:
            continue
        if state_set is not None:
            effective_state = rec.effective_state_label or UNSET_LABEL
            if rec.effective_state_label not in state_set and effective_state not in state_set:
                continue
        if float(rec.duration_sec) < float(min_duration_sec):
            continue
        matching.append(rec)

    return pool, matching


def preview_dataset_candidates(
    db: CatalogDB,
    *,
    modality: str = "ir64",
    target_classes: list[str] | None = None,
    allowed_states: list[str] | None = None,
    min_duration_sec: float = 0.0,
    include_excluded: bool = False,
) -> dict[str, Any]:
    """Preview matching experiments, food×state cross-tabs, and data-insufficiency warnings."""
    cleaned_targets = (
        list(dict.fromkeys(c.strip() for c in target_classes if c.strip()))
        if target_classes is not None
        else None
    )
    pool, matching = _filter_candidate_records(
        db,
        modality=modality,
        target_classes=cleaned_targets,
        allowed_states=allowed_states,
        min_duration_sec=min_duration_sec,
        include_excluded=include_excluded,
    )

    catalog_food_counter = Counter(r.effective_food_label for r in pool if r.effective_food_label)
    available_food_classes = sorted(catalog_food_counter.keys())
    catalog_modality_counts = {
        "ir64": sum(1 for r in pool if r.has_ir64 and r.effective_food_label and r.frame_count > 0),
        "sr32": sum(1 for r in pool if r.has_sr32 and r.effective_food_label and r.frame_count > 0),
    }

    food_counts: dict[str, int] = {}
    if cleaned_targets is not None:
        for cls_name in cleaned_targets:
            food_counts[cls_name] = 0

    state_counter: Counter[str] = Counter()
    food_state_crosstab: dict[str, dict[str, int]] = {}
    food_modality_counts: dict[str, dict[str, int]] = {}

    for rec in matching:
        fl = rec.effective_food_label
        sl = rec.effective_state_label or UNSET_LABEL
        food_counts[fl] = food_counts.get(fl, 0) + 1
        state_counter[sl] += 1

        food_state_crosstab.setdefault(fl, {})
        food_state_crosstab[fl][sl] = food_state_crosstab[fl].get(sl, 0) + 1

        food_modality_counts.setdefault(fl, {"ir64": 0, "sr32": 0})
        if rec.has_ir64:
            food_modality_counts[fl]["ir64"] += 1
        if rec.has_sr32:
            food_modality_counts[fl]["sr32"] += 1

    modality_counts = {
        "ir64": sum(1 for r in matching if r.has_ir64),
        "sr32": sum(1 for r in matching if r.has_sr32),
    }

    warnings: list[str] = []
    if not matching:
        warnings.append("指定された条件に一致する実験データが 0 件です。")

    classes_to_check = cleaned_targets if cleaned_targets is not None else sorted(food_counts.keys())
    for cls_name in classes_to_check:
        cnt = food_counts.get(cls_name, 0)
        if cnt == 0:
            warnings.append(f"対象クラス '{cls_name}' に該当する実験データが 0 件です。")
        elif cnt < 5:
            warnings.append(
                f"対象クラス '{cls_name}' の件数が {cnt} 件と少ないため（5件未満）、分割や評価結果が不安定になる可能性があります。"
            )

    if modality == "sr32" and 0 < len(matching) < 20:
        warnings.append(
            f"超解像 (sr32) の対象データは合計 {len(matching)} 件と少なく、食品クラスや加熱条件の偏りに注意が必要です。"
        )

    positive_counts = [c for c in food_counts.values() if c > 0]
    if len(positive_counts) >= 2 and max(positive_counts) >= 5 * min(positive_counts):
        warnings.append(
            f"クラス間の件数偏りが大きいです（最大 {max(positive_counts)} 件 / 最小 {min(positive_counts)} 件）。"
        )

    return {
        "modality": modality,
        "total_matching": len(matching),
        "records": [r.to_dict() for r in matching],
        "exp_ids": [r.exp_id for r in matching],
        "available_food_classes": available_food_classes,
        "catalog_food_counts": dict(catalog_food_counter),
        "catalog_modality_counts": catalog_modality_counts,
        "modality_counts": modality_counts,
        "food_counts": food_counts,
        "state_counts": dict(sorted(state_counter.items())),
        "food_state_crosstab": {k: dict(sorted(v.items())) for k, v in sorted(food_state_crosstab.items())},
        "food_modality_counts": dict(sorted(food_modality_counts.items())),
        "duration_sec": _duration_summary([r.duration_sec for r in matching]),
        "warnings": warnings,
    }


def create_dataset_version(
    db: CatalogDB,
    *,
    name: str,
    modality: str = "ir64",
    target_classes: list[str],
    description: str = "",
    allowed_states: list[str] | None = None,
    min_duration_sec: float = 0.0,
    sir_scan_mode: str = "mean",
    preprocessing_defaults: dict[str, Any] | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    manual_assignments: dict[str, str] | None = None,
    config: AppConfig | None = None,
) -> DatasetVersion:
    """Create and persist an immutable DatasetVersion JSON snapshot."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Dataset name must not be empty")
    if modality not in VALID_MODALITY_VALUES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {VALID_MODALITY_VALUES}")
    if sir_scan_mode not in VALID_SIR_SCAN_MODES:
        raise ValueError(f"Unsupported sir_scan_mode {sir_scan_mode!r}; expected one of {VALID_SIR_SCAN_MODES}")

    ordered_targets = list(dict.fromkeys(c.strip() for c in target_classes if c.strip()))
    if not ordered_targets:
        raise ValueError("target_classes must contain at least one food class")

    cfg = (config or get_config(ensure_dirs=True)).ensure_dirs()

    preview = preview_dataset_candidates(
        db,
        modality=modality,
        target_classes=ordered_targets,
        allowed_states=allowed_states,
        min_duration_sec=min_duration_sec,
        include_excluded=False,
    )
    _, matching_records = _filter_candidate_records(
        db,
        modality=modality,
        target_classes=ordered_targets,
        allowed_states=allowed_states,
        min_duration_sec=min_duration_sec,
        include_excluded=False,
    )
    if not matching_records:
        raise ValueError("No matching included experiments found for the requested dataset configuration")

    split_result = split_experiments_stratified(
        matching_records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        manual_assignments=manual_assignments,
    )

    merged_preproc_dict = PreprocessingConfig(
        modality=modality,
        sir_scan_mode=sir_scan_mode,
    ).to_dict()
    if preprocessing_defaults:
        merged_preproc_dict.update(preprocessing_defaults)
    merged_preproc_dict["modality"] = modality
    merged_preproc_dict["sir_scan_mode"] = sir_scan_mode
    resolved_preproc = PreprocessingConfig.from_dict(merged_preproc_dict)

    sorted_matching = sorted(matching_records, key=lambda r: r.exp_id)
    entries = [
        DatasetEntry.from_record(rec, split=split_result.exp_to_split[rec.exp_id])
        for rec in sorted_matching
    ]

    split_counts = {s: len(split_result.splits[s]) for s in VALID_SPLITS}
    food_counts = {cls_name: 0 for cls_name in ordered_targets}
    state_counts: Counter[str] = Counter()
    food_state_crosstab: dict[str, dict[str, int]] = {}
    for entry in entries:
        food_counts[entry.food_label] = food_counts.get(entry.food_label, 0) + 1
        sl = entry.state_label or UNSET_LABEL
        state_counts[sl] += 1
        food_state_crosstab.setdefault(entry.food_label, {})
        food_state_crosstab[entry.food_label][sl] = food_state_crosstab[entry.food_label].get(sl, 0) + 1

    summary: dict[str, Any] = {
        "total_entries": len(entries),
        "split_counts": split_counts,
        "food_counts": food_counts,
        "state_counts": dict(sorted(state_counts.items())),
        "class_split_counts": split_result.class_split_counts,
        "state_split_counts": split_result.state_split_counts,
        "food_state_crosstab": {k: dict(sorted(v.items())) for k, v in sorted(food_state_crosstab.items())},
        "duration_sec": _duration_summary([e.duration_sec for e in entries]),
    }

    combined_warnings = list(dict.fromkeys([*preview["warnings"], *split_result.warnings]))
    version_id = _generate_version_id(clean_name, cfg.DATASETS_DIR)
    created_at = _utc_now_iso()

    filter_config: dict[str, Any] = {
        "modality": modality,
        "target_classes": list(ordered_targets),
        "allowed_states": list(allowed_states) if allowed_states is not None else None,
        "min_duration_sec": float(min_duration_sec),
        "manual_assignments": dict(manual_assignments) if manual_assignments else {},
    }
    split_ratios = {
        "train": float(train_ratio),
        "val": float(val_ratio),
        "test": float(test_ratio),
    }

    version = DatasetVersion(
        version_id=version_id,
        name=clean_name,
        description=description.strip(),
        created_at=created_at,
        modality=modality,
        sir_scan_mode=sir_scan_mode,
        target_classes=ordered_targets,
        filter_config=filter_config,
        preprocessing_defaults=resolved_preproc.to_dict(),
        split_seed=int(seed),
        split_ratios=split_ratios,
        splits=split_result.splits,
        entries=entries,
        summary=summary,
        warnings=combined_warnings,
    )

    out_path = cfg.DATASETS_DIR / f"{version_id}.json"
    if out_path.exists():
        raise FileExistsError(f"Dataset version file already exists: {out_path}")
    out_path.write_text(
        json.dumps(version.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return version


def get_dataset_version(version_id: str, config: AppConfig | None = None) -> DatasetVersion:
    """Load an immutable DatasetVersion snapshot by version_id."""
    clean_id = _validate_version_id(version_id)
    cfg = config or get_config(ensure_dirs=False)
    path = cfg.DATASETS_DIR / f"{clean_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset version not found: {clean_id} ({path})")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DatasetVersion.from_dict(raw)


def list_dataset_versions(config: AppConfig | None = None) -> list[dict[str, Any]]:
    """List lightweight metadata summaries for all saved DatasetVersions, sorted newest first."""
    cfg = config or get_config(ensure_dirs=False)
    if not cfg.DATASETS_DIR.is_dir():
        return []

    summaries: list[dict[str, Any]] = []
    for path in cfg.DATASETS_DIR.glob("*.json"):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            version = DatasetVersion.from_dict(raw)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        summaries.append(version.to_metadata_summary())

    summaries.sort(key=lambda item: (item.get("created_at", ""), item.get("version_id", "")), reverse=True)
    return summaries
