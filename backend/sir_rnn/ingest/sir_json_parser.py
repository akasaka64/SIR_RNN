"""SIR JSON parser supporting standalone SIR_json files and embedded records/*.json logs."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sir_rnn.ingest.ir64_parser import (
    DEFAULT_IR_CORRECTION_COEFFICIENTS,
    _js_math_round,
    correct_ir_temperature,
    replace_invalid_64eye_pixels,
)
from sir_rnn.storage.models import ExperimentTimeSeries

DEFAULT_SIR_THERMISTOR_LEVEL: float = 28.0

_SET_KEY_TS_RE = re.compile(r"(\d{8})_(\d{2})(\d{2})(\d{2})_(\d{3})")
_HMS_MS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})")


@dataclass
class SirSetData:
    """Single active measurement set extracted from a SIR JSON log."""

    set_index: int
    key: str
    elapsed_sec: float
    start_time: str | None
    sr_input_scans: list[np.ndarray]  # list of (8, 8) float32 arrays
    sr_input_frame: np.ndarray | None  # aggregated (8, 8) float32 array per scan_mode
    sr_grid: np.ndarray | None  # (32, 32) float32 array when SR.values is present
    scan_nums: list[int] = field(default_factory=list)


@dataclass
class SirParsedLog:
    """Parsed SIR JSON structure with resolved start/end markers and active sets."""

    name: str
    folder: str
    total_sets_count: int
    start_index: int
    end_index: int
    active_sets: list[SirSetData]
    markers: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def parse_timestamp_from_set_key(key: str | None) -> int | None:
    """Match data.js parseTimestampFromSetKey: parse YYYYMMDD_HHMMSS_mmm into epoch milliseconds."""
    if not key:
        return None
    match = _SET_KEY_TS_RE.search(str(key))
    if not match:
        return None
    ymd, hh_s, mm_s, ss_s, ms_s = match.groups()
    try:
        year = int(ymd[0:4])
        month = int(ymd[4:6])
        day = int(ymd[6:8])
        hh = int(hh_s)
        mm = int(mm_s)
        ss = int(ss_s)
        ms = int(ms_s)
        stamp = dt.datetime(year, month, day, hh, mm, ss, ms * 1000, tzinfo=dt.timezone.utc)
    except ValueError:
        return None
    return int(round(stamp.timestamp() * 1000.0))


def parse_time_to_ms(value: str | float | int | None) -> float | None:
    """Match data.js parseTimeToMs: parse HH:MM:SS.mmm or numeric seconds string into milliseconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) * 1000.0 if math.isfinite(float(value)) else None
    text = str(value).strip()
    if not text or text == "-":
        return None
    match = _HMS_MS_RE.search(text)
    if match:
        hh, mm, ss, ms = (int(g) for g in match.groups())
        return float(hh * 3_600_000 + mm * 60_000 + ss * 1_000 + ms)
    try:
        sec = float(text)
    except ValueError:
        return None
    return sec * 1000.0 if math.isfinite(sec) else None


def resolve_sir_marker_index(marker: dict[str, Any] | None, sets: Sequence[dict[str, Any]]) -> int:
    """Match experiment.js _expResolveMarkerIndex (set_key -> set_index -> set_time -> -1)."""
    if not isinstance(marker, dict) or not sets:
        return -1
    raw_idx = marker.get("set_index")
    if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx == -1:
        return -1

    marker_key = str(marker.get("set_key") or "").strip()
    if marker_key and marker_key.lower() != "non":
        lowered = marker_key.lower()
        for idx, item in enumerate(sets):
            if str(item.get("key") or "").strip().lower() == lowered:
                return idx

    if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and 0 <= raw_idx < len(sets):
        return raw_idx

    set_time = marker.get("set_time")
    if isinstance(set_time, str) and set_time.strip():
        marker_ms = parse_time_to_ms(set_time)
        if marker_ms is not None:
            for idx, item in enumerate(sets):
                candidate_time = item.get("start_time") if isinstance(item.get("start_time"), str) else item.get("elapsed_sec")
                set_ms = parse_time_to_ms(candidate_time)
                if set_ms is not None and abs(set_ms - marker_ms) <= 1.0:
                    return idx

    return -1


def aggregate_sr_input_scans(
    scans: Sequence[np.ndarray],
    scan_mode: str = "mean",
    scan_nums: Sequence[int] | None = None,
) -> np.ndarray:
    """Aggregate a set's 8x8 SRinput scans according to scan_mode ('mean' or 'scan1'..'scan4')."""
    if not scans:
        raise ValueError("Cannot aggregate empty SRinput scans list")

    mode = scan_mode.strip().lower()
    if mode == "mean":
        stacked = np.stack([np.asarray(s, dtype=np.float64) for s in scans], axis=0)
        return np.mean(stacked, axis=0).astype(np.float32)

    if mode in {"scan1", "scan2", "scan3", "scan4"}:
        target_num = int(mode[-1])
        if scan_nums and len(scan_nums) == len(scans):
            for idx, num in enumerate(scan_nums):
                if num == target_num:
                    return np.asarray(scans[idx], dtype=np.float32).copy()
        target_idx = target_num - 1
        if 0 <= target_idx < len(scans):
            return np.asarray(scans[target_idx], dtype=np.float32).copy()
        raise ValueError(f"Requested {scan_mode!r}, but set only has {len(scans)} scan(s)")

    raise ValueError(f"Unsupported scan_mode {scan_mode!r}; expected 'mean' or 'scan1'..'scan4'")


def apply_ir_correction_sr(
    sr_grid: np.ndarray | Sequence[float],
    coefficients: Sequence[float] | np.ndarray = DEFAULT_IR_CORRECTION_COEFFICIENTS,
    sir_thermistor_level: float = DEFAULT_SIR_THERMISTOR_LEVEL,
    cols: int = 32,
) -> np.ndarray:
    """Match experiment.js _expApplyIrCorrectionSR: block-scale 8x8 coefficients to 32x32 SR grid."""
    arr = np.asarray(sr_grid, dtype=np.float64)
    orig_shape = arr.shape

    coeffs_arr = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if coeffs_arr.size != 64:
        raise ValueError(f"IR correction coefficients must have 64 values, got {coeffs_arr.size}")
    internal_8x8 = np.array([_js_math_round(float(c) * 256.0) for c in coeffs_arr], dtype=np.float64).reshape(8, 8)

    if arr.ndim == 1:
        if arr.size % cols != 0:
            raise ValueError(f"1D SR array size {arr.size} is not divisible by cols={cols}")
        rows = arr.size // cols
        grid_view = arr.reshape(rows, cols)
    elif arr.ndim == 2:
        rows, cols = arr.shape
        grid_view = arr
    elif arr.ndim == 3:
        _, rows, cols = arr.shape
        grid_view = arr
    else:
        raise ValueError(f"Unsupported SR grid shape: {orig_shape}")

    scale_col = cols / 8.0
    scale_row = rows / 8.0
    row_indices = np.clip((np.arange(rows) / scale_row).astype(int), 0, 7)
    col_indices = np.clip((np.arange(cols) / scale_col).astype(int), 0, 7)
    scaled_internal = internal_8x8[np.ix_(row_indices, col_indices)]
    if arr.ndim == 3:
        scaled_internal = scaled_internal[None, :, :]

    finite_mask = np.isfinite(grid_view)
    safe_diff = np.where(finite_mask, grid_view - float(sir_thermistor_level), 0.0)
    corr = np.clip(np.trunc(scaled_internal * safe_diff / 256.0), -10.0, 10.0)
    corrected = np.clip(grid_view + corr, -40.0, 126.0)
    out = np.where(finite_mask, corrected, grid_view).astype(np.float32)
    return out.reshape(orig_shape)


def _load_sir_json_dict(source: str | bytes | bytearray | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        obj = source
    elif isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"SIR JSON file not found: {source}")
        obj = json.loads(source.read_text(encoding="utf-8"))
    elif isinstance(source, (bytes, bytearray)):
        obj = json.loads(bytes(source).decode("utf-8"))
    elif isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("{"):
            obj = json.loads(stripped)
        else:
            candidate = Path(stripped)
            if not candidate.is_file():
                raise FileNotFoundError(f"SIR JSON file not found: {stripped}")
            obj = json.loads(candidate.read_text(encoding="utf-8"))
    else:
        raise TypeError(f"Unsupported SIR JSON source type: {type(source)!r}")

    if not isinstance(obj, dict):
        raise ValueError("SIR JSON root must be a JSON object")

    # Unwrap records/*.json wrapper when logRawData holds an embedded SIR JSON document
    if "sets" not in obj and ("logRawData" in obj or "logType" in obj or "id" in obj):
        is_sir = obj.get("logType") == "sir" or str(obj.get("logFile") or "").lower().endswith(".json")
        raw_log = obj.get("logRawData")
        if isinstance(raw_log, dict) and "sets" in raw_log:
            return raw_log
        if isinstance(raw_log, str) and raw_log.strip():
            if is_sir or raw_log.lstrip().startswith("{"):
                inner = json.loads(raw_log)
                if isinstance(inner, dict):
                    return inner
        if is_sir:
            return {"sets": [], "markers": {}, "name": str(obj.get("title") or ""), "folder": ""}
        raise ValueError("Provided record JSON does not contain SIR JSON data")

    return obj


def _compute_active_sets_elapsed_sec(
    active_raw_sets: Sequence[dict[str, Any]],
) -> tuple[list[float], list[str]]:
    if not active_raw_sets:
        return [], []

    warnings: list[str] = []
    start_set = active_raw_sets[0]

    # Strategy 1: YYYYMMDD_HHMMSS_mmm timestamp in set["key"]
    key_timestamps = [parse_timestamp_from_set_key(s.get("key")) for s in active_raw_sets]
    if key_timestamps[0] is not None and all(ts is not None for ts in key_timestamps):
        base_ts = key_timestamps[0]
        assert base_ts is not None
        return [round((int(ts) - base_ts) / 1000.0, 6) for ts in key_timestamps if ts is not None], warnings

    # Strategy 2: HH:MM:SS.mmm in start_time
    start_ms_list = [parse_time_to_ms(s.get("start_time")) for s in active_raw_sets]
    if start_ms_list[0] is not None and all(ms is not None for ms in start_ms_list):
        base_ms = float(start_ms_list[0])
        elapsed_from_time: list[float] = []
        day_offset_ms = 0.0
        prev_ms = base_ms
        for ms in start_ms_list:
            assert ms is not None
            cur_ms = float(ms) + day_offset_ms
            # Handle midnight wraparound (e.g. 23:59:59 -> 00:00:01) without hiding small backward jitter
            if cur_ms < prev_ms - 43_200_000.0:
                day_offset_ms += 86_400_000.0
                cur_ms += 86_400_000.0
            prev_ms = cur_ms
            elapsed_from_time.append(round((cur_ms - base_ms) / 1000.0, 6))
        return elapsed_from_time, warnings

    # Strategy 3: numeric elapsed_sec difference relative to start marker set
    elapsed_fields = [
        float(s["elapsed_sec"]) if isinstance(s.get("elapsed_sec"), (int, float)) else parse_time_to_ms(s.get("elapsed_sec"))
        for s in active_raw_sets
    ]
    raw_el_vals: list[float | None] = []
    for s in active_raw_sets:
        ev = s.get("elapsed_sec")
        if isinstance(ev, (int, float)) and math.isfinite(float(ev)):
            raw_el_vals.append(float(ev))
        elif isinstance(ev, str):
            try:
                raw_el_vals.append(float(ev))
            except ValueError:
                raw_el_vals.append(None)
        else:
            raw_el_vals.append(None)
    del elapsed_fields

    if raw_el_vals[0] is not None and all(v is not None for v in raw_el_vals):
        base_el = float(raw_el_vals[0])
        return [round(float(v) - base_el, 6) for v in raw_el_vals if v is not None], warnings

    # Mixed / fallback per-set resolution
    warnings.append("一部のセットで時刻情報が欠損しているためフォールバック計算を使用しました")
    base_ts0 = key_timestamps[0]
    base_ms0 = start_ms_list[0]
    base_el0 = raw_el_vals[0]
    fallback_elapsed: list[float] = []
    for idx in range(len(active_raw_sets)):
        if base_ts0 is not None and key_timestamps[idx] is not None:
            fallback_elapsed.append(round((int(key_timestamps[idx]) - int(base_ts0)) / 1000.0, 6))  # type: ignore[arg-type]
        elif base_ms0 is not None and start_ms_list[idx] is not None:
            fallback_elapsed.append(round((float(start_ms_list[idx]) - float(base_ms0)) / 1000.0, 6))  # type: ignore[arg-type]
        elif base_el0 is not None and raw_el_vals[idx] is not None:
            fallback_elapsed.append(round(float(raw_el_vals[idx]) - float(base_el0), 6))  # type: ignore[arg-type]
        else:
            fallback_elapsed.append(float(idx))
    del start_set
    return fallback_elapsed, warnings


def parse_sir_json(
    source: str | bytes | bytearray | Path | dict[str, Any],
    *,
    scan_mode: str = "mean",
    apply_sr_correction: bool = False,
    apply_si_correction: bool = False,
    sir_thermistor_level: float = DEFAULT_SIR_THERMISTOR_LEVEL,
    coefficients: Sequence[float] | np.ndarray = DEFAULT_IR_CORRECTION_COEFFICIENTS,
) -> SirParsedLog:
    """Parse a standalone or record-embedded SIR JSON into active sets with 8x8 scans and 32x32 SR grids."""
    doc = _load_sir_json_dict(source)
    raw_sets = doc.get("sets")
    all_sets: list[dict[str, Any]] = [s for s in raw_sets if isinstance(s, dict)] if isinstance(raw_sets, list) else []
    markers = doc.get("markers") if isinstance(doc.get("markers"), dict) else {}
    name = str(doc.get("name") or "")
    folder = str(doc.get("folder") or "")
    warnings: list[str] = []

    if not all_sets:
        warnings.append("SIR JSONに有効なセットが含まれていません")
        return SirParsedLog(
            name=name,
            folder=folder,
            total_sets_count=0,
            start_index=0,
            end_index=-1,
            active_sets=[],
            markers=markers,
            warnings=warnings,
        )

    resolved_start = resolve_sir_marker_index(markers.get("start"), all_sets)
    resolved_end = resolve_sir_marker_index(markers.get("end"), all_sets)
    start_idx = resolved_start if resolved_start >= 0 else 0
    end_idx = resolved_end if resolved_end >= 0 else (len(all_sets) - 1)

    if end_idx < start_idx:
        warnings.append(f"終了マーカー位置({end_idx})が開始マーカー位置({start_idx})より前です")
        return SirParsedLog(
            name=name,
            folder=folder,
            total_sets_count=len(all_sets),
            start_index=start_idx,
            end_index=end_idx,
            active_sets=[],
            markers=markers,
            warnings=warnings,
        )

    sliced_raw_sets = all_sets[start_idx : end_idx + 1]
    elapsed_list, time_warnings = _compute_active_sets_elapsed_sec(sliced_raw_sets)
    warnings.extend(time_warnings)

    replaced_pixel_total = 0
    parsed_sets: list[SirSetData] = []

    for rel_i, raw_set in enumerate(sliced_raw_sets):
        orig_idx = start_idx + rel_i
        key = str(raw_set.get("key") or "")
        start_time = str(raw_set["start_time"]) if isinstance(raw_set.get("start_time"), str) else None

        # Parse SRinput scans (8x8)
        sr_input_scans: list[np.ndarray] = []
        scan_nums: list[int] = []
        si_obj = raw_set.get("SRinput")
        if isinstance(si_obj, dict) and isinstance(si_obj.get("scans"), list):
            for scan_idx, sc in enumerate(si_obj["scans"]):
                if not isinstance(sc, dict) or not isinstance(sc.get("pixels"), list):
                    continue
                px_raw = [float(v) if v is not None else float("nan") for v in sc["pixels"]]
                if len(px_raw) != 64:
                    warnings.append(f"セット{orig_idx}のスキャン{scan_idx + 1}の画素数が64ではありません（{len(px_raw)}）")
                    continue
                px_grid, replaced = replace_invalid_64eye_pixels(px_raw)
                replaced_pixel_total += len(replaced)
                if apply_si_correction:
                    px_grid = correct_ir_temperature(
                        px_grid,
                        sir_thermistor_level,
                        coefficients=coefficients,
                    )
                sr_input_scans.append(px_grid)
                raw_scan_num = sc.get("scanNum")
                scan_nums.append(int(raw_scan_num) if isinstance(raw_scan_num, int) else (scan_idx + 1))

        sr_input_frame: np.ndarray | None = None
        if sr_input_scans:
            sr_input_frame = aggregate_sr_input_scans(sr_input_scans, scan_mode=scan_mode, scan_nums=scan_nums)

        # Parse SR super-resolution grid (32x32)
        sr_grid: np.ndarray | None = None
        sr_obj = raw_set.get("SR")
        if isinstance(sr_obj, dict) and isinstance(sr_obj.get("values"), list) and sr_obj["values"]:
            vals = [float(v) if v is not None else float("nan") for v in sr_obj["values"]]
            cols = int(sr_obj.get("cols") or 32)
            rows = int(sr_obj.get("rows") or (len(vals) // cols if cols > 0 else 32))
            if rows * cols == len(vals) and rows > 0 and cols > 0:
                grid = np.asarray(vals, dtype=np.float32).reshape(rows, cols)
                if not np.all(np.isfinite(grid)):
                    warnings.append(f"セット{orig_idx}のSRデータに非有限値が含まれています")
                    finite_vals = grid[np.isfinite(grid)]
                    fill_val = float(np.mean(finite_vals)) if finite_vals.size > 0 else 0.0
                    grid = np.where(np.isfinite(grid), grid, fill_val).astype(np.float32)
                if apply_sr_correction:
                    grid = apply_ir_correction_sr(
                        grid,
                        coefficients=coefficients,
                        sir_thermistor_level=sir_thermistor_level,
                        cols=cols,
                    )
                sr_grid = grid
            else:
                warnings.append(
                    f"セット{orig_idx}のSRデータ要素数({len(vals)})が{rows}x{cols}と一致しません"
                )

        parsed_sets.append(
            SirSetData(
                set_index=orig_idx,
                key=key,
                elapsed_sec=float(elapsed_list[rel_i]),
                start_time=start_time,
                sr_input_scans=sr_input_scans,
                sr_input_frame=sr_input_frame,
                sr_grid=sr_grid,
                scan_nums=scan_nums,
            )
        )

    if replaced_pixel_total > 0:
        warnings.append(f"SRinputの無効画素を4近傍補間しました（計{replaced_pixel_total}箇所）")

    return SirParsedLog(
        name=name,
        folder=folder,
        total_sets_count=len(all_sets),
        start_index=start_idx,
        end_index=end_idx,
        active_sets=parsed_sets,
        markers=markers,
        warnings=warnings,
    )


def parse_sir_timeseries(
    source: str | bytes | bytearray | Path | dict[str, Any],
    *,
    exp_id: str = "",
    modality: Literal["sr32", "ir64"] = "sr32",
    scan_mode: str = "mean",
    apply_ir_correction: bool = False,
    sir_thermistor_level: float = DEFAULT_SIR_THERMISTOR_LEVEL,
    coefficients: Sequence[float] | np.ndarray = DEFAULT_IR_CORRECTION_COEFFICIENTS,
) -> ExperimentTimeSeries:
    """Convert a SIR JSON document into a standardized ExperimentTimeSeries ('sr32' or 'ir64')."""
    if modality not in {"sr32", "ir64"}:
        raise ValueError(f"Unsupported SIR modality {modality!r}; expected 'sr32' or 'ir64'")

    parsed = parse_sir_json(
        source,
        scan_mode=scan_mode,
        apply_sr_correction=(apply_ir_correction and modality == "sr32"),
        apply_si_correction=(apply_ir_correction and modality == "ir64"),
        sir_thermistor_level=sir_thermistor_level,
        coefficients=coefficients,
    )
    warnings = list(parsed.warnings)

    if modality == "sr32":
        valid_sets = [s for s in parsed.active_sets if s.sr_grid is not None and s.sr_grid.shape == (32, 32)]
        empty_shape = (0, 32, 32)
        frames_list = [s.sr_grid for s in valid_sets if s.sr_grid is not None]
    else:
        valid_sets = [s for s in parsed.active_sets if s.sr_input_frame is not None and s.sr_input_frame.shape == (8, 8)]
        empty_shape = (0, 8, 8)
        frames_list = [s.sr_input_frame for s in valid_sets if s.sr_input_frame is not None]

    if parsed.active_sets and len(valid_sets) < len(parsed.active_sets):
        dropped = len(parsed.active_sets) - len(valid_sets)
        warnings.append(f"{modality}データが欠損している{dropped}セットをスキップしました")

    start_meta = {
        "name": parsed.name,
        "folder": parsed.folder,
        "start_index": parsed.start_index,
        "end_index": parsed.end_index,
        "total_sets_count": parsed.total_sets_count,
        "markers": parsed.markers,
    }

    if not valid_sets:
        return ExperimentTimeSeries(
            exp_id=exp_id,
            sensor_modality=modality,
            elapsed_sec=np.zeros((0,), dtype=np.float32),
            frames=np.zeros(empty_shape, dtype=np.float32),
            chamber_thermistor=None,
            ir_thermistor=None,
            start_info=start_meta,
            end_info=None,
            warnings=warnings,
        )

    elapsed = np.array([s.elapsed_sec for s in valid_sets], dtype=np.float32)
    if elapsed.size > 1 and bool(np.any(np.diff(elapsed) < 0)):
        warnings.append("タイムスタンプの逆転（非単調増加）を検出し単調非減少に補正しました")
        elapsed = np.maximum.accumulate(elapsed)

    frames = np.stack(frames_list, axis=0).astype(np.float32)

    return ExperimentTimeSeries(
        exp_id=exp_id,
        sensor_modality=modality,
        elapsed_sec=elapsed,
        frames=frames,
        chamber_thermistor=None,
        ir_thermistor=None,
        start_info=start_meta,
        end_info=None,
        warnings=warnings,
    )
