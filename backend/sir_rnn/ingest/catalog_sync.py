"""Read-only directory scanner, label normalizer, quality checker, and SQLite catalog synchronizer."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from sir_rnn.config import get_config
from sir_rnn.ingest.ir64_parser import parse_64eye_timeseries
from sir_rnn.ingest.sir_json_parser import parse_sir_json
from sir_rnn.storage.catalog_db import CatalogDB
from sir_rnn.storage.models import CatalogSyncSummary, ExperimentRecord

EXCLUSION_DUPLICATE_SIR = "records側に同一SIRログあり"
EXCLUSION_EMPTY_FRAMES = "有効な温度フレームなし"
EXCLUSION_MULTI_FOOD = "複数食品実験（単一食品対象外）"
EXCLUSION_NG_TEST_OLD = "NG・テスト・旧データ"
EXCLUSION_MISSING_LABEL = "食品ラベル未確定"

_LEADING_INT_RE = re.compile(r"(\d+)")
_TRAILING_QTY_RE = re.compile(
    r"[\s_]*\d+(?:\.\d+)?\s*(?:g|kg|ml|cc|l|個|枚|本|パック|杯|人前|袋|皿)$",
    re.IGNORECASE,
)
_IGNORED_TITLE_TOKENS: frozenset[str] = frozenset(
    {
        "sir",
        "直置き",
        "中央",
        "左",
        "右",
        "前",
        "後",
        "奥",
        "手前",
        "ラップ",
        "ラップあり",
        "ラップなし",
        "ふんわりラップ",
        "おしつけラップ",
        "押しつけラップ",
        "ピンとラップ",
        "コンテナ",
        "面積大",
        "面積小",
    }
)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _parse_int_from_count_text(count_text: str) -> int | None:
    norm = unicodedata.normalize("NFKC", count_text).strip()
    match = _LEADING_INT_RE.search(norm)
    return int(match.group(1)) if match else None


def _strip_quantity_suffix(token: str) -> str:
    norm_check = unicodedata.normalize("NFKC", token).strip()
    match = _TRAILING_QTY_RE.search(norm_check)
    if not match:
        return token.strip()
    # Map suffix length back safely when ASCII digits/units are at the end
    raw_match = _TRAILING_QTY_RE.search(token.strip())
    if raw_match:
        return token.strip()[: raw_match.start()].strip()
    return norm_check[: match.start()].strip()


def _extract_unambiguous_food_token(
    text_candidates: list[str],
    food_map: Mapping[str, str],
) -> str:
    """Extract an unambiguous food token from title/filename candidates using known food_map keys."""
    for candidate in text_candidates:
        cleaned = candidate.strip()
        if not cleaned or "＆" in cleaned or "&" in cleaned:
            continue
        if cleaned in food_map:
            return cleaned
        stripped_whole = _strip_quantity_suffix(cleaned)
        if stripped_whole in food_map:
            return stripped_whole

        tokens = [tok.strip() for tok in re.split(r"[_\s]+", cleaned) if tok.strip()]
        matched_tokens: list[str] = []
        matched_norms: set[str] = set()
        for tok in tokens:
            low = tok.lower()
            if low in _IGNORED_TITLE_TOKENS or re.fullmatch(r"(?:no\.?\d+|\d+)", low):
                continue
            if tok in food_map:
                matched_tokens.append(tok)
                matched_norms.add(food_map[tok])
                continue
            stripped = _strip_quantity_suffix(tok)
            if stripped in food_map:
                matched_tokens.append(stripped)
                matched_norms.add(food_map[stripped])

        if len(matched_norms) == 1 and matched_tokens:
            return matched_tokens[0]
    return ""


def _infer_unambiguous_state(
    text_candidates: list[str],
    state_map: Mapping[str, str],
) -> str:
    """Infer raw state ONLY when a single unambiguous state prefix/token is present."""
    sorted_keys = sorted(state_map.keys(), key=len, reverse=True)
    for text in text_candidates:
        cleaned = text.strip()
        if not cleaned or "＆" in cleaned or "&" in cleaned:
            continue
        # Prefer explicit prefix match on food token or underscore-delimited segments
        segments = [cleaned] + [seg.strip() for seg in cleaned.split("_") if seg.strip()]
        matched_raw: list[str] = []
        matched_canonical: set[str] = set()
        for seg in segments:
            if seg.lower() in _IGNORED_TITLE_TOKENS or re.fullmatch(r"\d+", seg):
                continue
            for state_key in sorted_keys:
                if seg.startswith(state_key):
                    matched_raw.append(state_key)
                    matched_canonical.add(state_map[state_key])
        if len(matched_canonical) == 1 and matched_raw:
            return matched_raw[0]
    return ""


def normalize_food_and_state(
    raw_food_name: str,
    raw_state: str,
    food_map: Mapping[str, str],
    state_map: Mapping[str, str],
    *,
    fallback_texts: list[str] | None = None,
    allow_fallback: bool = True,
) -> tuple[str, str, str, str]:
    """Resolve (resolved_raw_food, resolved_raw_state, auto_food_label, auto_state_label)."""
    food_clean = raw_food_name.strip()
    state_clean = raw_state.strip()
    candidates = fallback_texts or []

    auto_food = food_map.get(food_clean, "")
    if not auto_food and food_clean:
        stripped = _strip_quantity_suffix(food_clean)
        auto_food = food_map.get(stripped, "")

    if not auto_food and allow_fallback:
        inferred_food_raw = _extract_unambiguous_food_token(
            ([food_clean] if food_clean else []) + candidates,
            food_map,
        )
        if inferred_food_raw:
            if not food_clean:
                food_clean = inferred_food_raw
            auto_food = food_map[inferred_food_raw]

    auto_state = state_map.get(state_clean, "")
    if not auto_state and allow_fallback:
        inferred_state_raw = _infer_unambiguous_state(
            ([food_clean] if food_clean else []) + candidates,
            state_map,
        )
        if inferred_state_raw:
            if not state_clean:
                state_clean = inferred_state_raw
            auto_state = state_map[inferred_state_raw]

    return food_clean, state_clean, auto_food, auto_state


def _is_ng_test_or_old(source_rel_path: str, title: str) -> bool:
    rel_norm = "/" + source_rel_path.replace("\\", "/").lower()
    if "/old/" in rel_norm:
        return True
    combined_lower = f"{source_rel_path} {title}".lower()
    if "_ng" in combined_lower or "test" in combined_lower:
        return True
    return False


def evaluate_auto_inclusion(
    *,
    is_duplicate_sir: bool,
    frame_count: int,
    is_multi_food: bool,
    source_rel_path: str,
    title: str,
    auto_food_label: str,
) -> tuple[bool, str]:
    """Evaluate catalog auto-inclusion and explicit Japanese exclusion reason."""
    if is_duplicate_sir:
        return False, EXCLUSION_DUPLICATE_SIR
    if frame_count <= 0:
        return False, EXCLUSION_EMPTY_FRAMES
    if is_multi_food:
        return False, EXCLUSION_MULTI_FOOD
    if _is_ng_test_or_old(source_rel_path, title):
        return False, EXCLUSION_NG_TEST_OLD
    if not auto_food_label:
        return False, EXCLUSION_MISSING_LABEL
    return True, ""


def _build_quality_warnings(
    *,
    parser_warnings: list[str],
    frame_count: int,
    duration_sec: float,
    auto_state_label: str,
) -> list[str]:
    warnings = list(parser_warnings)
    if frame_count < 10:
        warnings.append(f"フレーム数が少ないデータです（{frame_count}フレーム < 10）")
    if frame_count > 0 and duration_sec < 15.0:
        warnings.append(f"加熱時間が短いデータです（{duration_sec:.1f}秒 < 15秒）")
    if not auto_state_label:
        warnings.append("食品状態（冷凍・冷蔵・常温）が未設定です")
    return _dedupe_preserve_order(warnings)


def _extract_available_images(exp_id: str, doc: dict[str, Any]) -> list[dict[str, Any]]:
    image_data = doc.get("_imageData")
    if not isinstance(image_data, dict) or not image_data:
        return []

    seen_keys: set[str] = set()
    entries: list[dict[str, Any]] = []

    slot_images = doc.get("slotImages")
    if isinstance(slot_images, dict):
        for slot_name, slot_meta in slot_images.items():
            full_key = f"{exp_id}_slot_{slot_name}"
            actual_key = full_key if full_key in image_data else (slot_name if slot_name in image_data else None)
            if actual_key is None:
                continue
            seen_keys.add(actual_key)
            meta = slot_meta if isinstance(slot_meta, dict) else {}
            entries.append(
                {
                    "key": actual_key,
                    "slot": str(slot_name),
                    "name": str(meta.get("name") or slot_name),
                    "mime_type": str(meta.get("mimeType") or "image/jpeg"),
                    "comment": str(meta.get("comment") or ""),
                }
            )

    extra_images = doc.get("extraImages")
    if isinstance(extra_images, list):
        for extra_meta in extra_images:
            if not isinstance(extra_meta, dict):
                continue
            name = str(extra_meta.get("name") or "")
            full_key = f"{exp_id}_extra_{name}"
            if full_key not in image_data or full_key in seen_keys:
                continue
            seen_keys.add(full_key)
            entries.append(
                {
                    "key": full_key,
                    "slot": "extra",
                    "name": name,
                    "mime_type": str(extra_meta.get("mimeType") or "image/jpeg"),
                    "comment": str(extra_meta.get("comment") or ""),
                }
            )

    for raw_key in image_data:
        key_str = str(raw_key)
        if key_str in seen_keys:
            continue
        seen_keys.add(key_str)
        entries.append(
            {
                "key": key_str,
                "slot": "other",
                "name": key_str,
                "mime_type": "image/jpeg",
                "comment": "",
            }
        )

    return entries


def _sir_fingerprint(sir_doc: dict[str, Any]) -> tuple[str, str, int] | None:
    sets = sir_doc.get("sets")
    if not isinstance(sets, list) or not sets:
        return None
    first_key = str(sets[0].get("key") or "").strip() if isinstance(sets[0], dict) else ""
    last_key = str(sets[-1].get("key") or "").strip() if isinstance(sets[-1], dict) else ""
    if not first_key:
        return None
    return (first_key, last_key, len(sets))


def _detect_multi_food(
    *,
    recorded_fc: int | None,
    food_items: list[dict[str, Any]],
    food_name: str,
    title: str,
) -> tuple[bool, int]:
    non_empty_food_names = [
        str(it.get("food") or it.get("name") or "").strip()
        for it in food_items
        if isinstance(it, dict) and str(it.get("food") or it.get("name") or "").strip()
    ]
    has_multi_delimiter = (
        "＆" in food_name
        or "&" in food_name
        or " / " in food_name
        or "＆" in title
        or "&" in title
    )
    fc_val = recorded_fc if recorded_fc is not None and recorded_fc >= 1 else 1
    is_multi = (fc_val >= 2) or (len(non_empty_food_names) >= 2) or has_multi_delimiter
    effective_fc = max(fc_val, len(non_empty_food_names), 2 if is_multi else 1)
    return is_multi, effective_fc


def _ingest_record_json_file(
    file_path: Path,
    rel_path: str,
    raw_bytes: bytes,
    doc: dict[str, Any],
    food_map: Mapping[str, str],
    state_map: Mapping[str, str],
) -> tuple[ExperimentRecord, set[str], tuple[str, str, int] | None]:
    exp_id = str(doc.get("id") or "").strip()
    if not exp_id:
        digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:10]
        exp_id = f"REC_{digest}_{file_path.stem}"

    stat = file_path.stat()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    title = str(doc.get("title") or file_path.stem).strip()
    exp_date = str(doc.get("expDate") or "").strip()
    operator = str(doc.get("operator") or "").strip()
    machine_type = str(doc.get("machineType") or "").strip()
    machine_unit = str(doc.get("machineUnit") or "").strip()
    menu_id = str(doc.get("menuID") or doc.get("menuId") or "").strip()
    cook_settings = str(doc.get("cookSettings") or "").strip()
    source_notes = "\n".join(
        part.strip()
        for part in (
            str(doc.get("notes") or ""),
            str(doc.get("conditions") or ""),
            str(doc.get("comment") or ""),
        )
        if part and part.strip()
    )

    log_file = str(doc.get("logFile") or "").strip()
    log_type_raw = str(doc.get("logType") or "").strip()
    ir_sensor_type = str(doc.get("irSensorType") or "").strip()
    is_sir = log_type_raw == "sir" or log_file.lower().endswith(".json") or ir_sensor_type == "irHD"
    log_type = "sir" if is_sir else (log_type_raw or ("packet" if doc.get("logRawData") else ""))

    # Determine food_count & extract single-food metadata
    raw_fc = doc.get("foodCount")
    recorded_fc: int | None = int(raw_fc) if isinstance(raw_fc, int) and not isinstance(raw_fc, bool) else None
    if recorded_fc is None and doc.get("count"):
        recorded_fc = _parse_int_from_count_text(str(doc["count"]))

    raw_items = doc.get("foodItems")
    food_items: list[dict[str, Any]] = (
        [it for it in raw_items if isinstance(it, dict)] if isinstance(raw_items, list) else []
    )
    food_name_field = str(doc.get("foodName") or "").strip()
    is_multi_food, food_count = _detect_multi_food(
        recorded_fc=recorded_fc,
        food_items=food_items,
        food_name=food_name_field,
        title=title,
    )

    item0 = food_items[0] if len(food_items) >= 1 else {}
    raw_food_candidate = ""
    raw_state_candidate = ""
    if not is_multi_food and item0:
        raw_food_candidate = str(item0.get("food") or item0.get("name") or "").strip()
        raw_state_candidate = str(item0.get("temp") or item0.get("state") or "").strip()

    if not raw_food_candidate and not is_multi_food:
        # Check basicConditionSnapshots food master if linked
        bcs_foods = (doc.get("basicConditionSnapshots") or {}).get("foods")
        master_id = str(item0.get("foodMasterId") or "")
        if isinstance(bcs_foods, dict) and master_id and isinstance(bcs_foods.get(master_id), dict):
            raw_food_candidate = str(bcs_foods[master_id].get("name") or "").strip()

    if not raw_food_candidate:
        raw_food_candidate = food_name_field
    if not raw_state_candidate:
        raw_state_candidate = str(doc.get("foodState") or "").strip()

    amount = str(item0.get("amount") or doc.get("amount") or "").strip()
    pos_info = str(item0.get("pos") or item0.get("position") or "").strip()
    container_info = str(
        doc.get("container") or item0.get("size") or item0.get("other") or ""
    ).strip()

    raw_food_name, raw_state, auto_food_label, auto_state_label = normalize_food_and_state(
        raw_food_candidate,
        raw_state_candidate,
        food_map,
        state_map,
        fallback_texts=[title, file_path.stem],
        allow_fallback=not is_multi_food,
    )

    # Parse embedded sensor log
    referenced_sir_names: set[str] = set()
    sir_fp: tuple[str, str, int] | None = None
    if log_file:
        referenced_sir_names.add(Path(log_file.replace("\\", "/")).name)

    raw_log_data = doc.get("logRawData")
    has_ir64 = False
    has_sr32 = False
    frame_count = 0
    duration_sec = 0.0
    temp_min: float | None = None
    temp_max: float | None = None
    parser_warnings: list[str] = []

    if is_sir:
        if raw_log_data:
            try:
                sir_inner = (
                    raw_log_data
                    if isinstance(raw_log_data, dict)
                    else json.loads(str(raw_log_data))
                )
                if isinstance(sir_inner, dict):
                    sir_fp = _sir_fingerprint(sir_inner)
                    if sir_inner.get("folder"):
                        referenced_sir_names.add(f"{sir_inner['folder']}.json")
                parsed_sir = parse_sir_json(sir_inner)
                parser_warnings.extend(parsed_sir.warnings)
                sr_grids = [s.sr_grid for s in parsed_sir.active_sets if s.sr_grid is not None]
                si_frames = [s.sr_input_frame for s in parsed_sir.active_sets if s.sr_input_frame is not None]
                has_sr32 = len(sr_grids) > 0
                has_ir64 = len(si_frames) > 0
                frame_count = len(sr_grids) if has_sr32 else len(si_frames)
                if parsed_sir.active_sets:
                    elapsed_arr = np.array([s.elapsed_sec for s in parsed_sir.active_sets], dtype=np.float64)
                    if elapsed_arr.size > 1 and bool(np.any(np.diff(elapsed_arr) < 0)):
                        parser_warnings.append("タイムスタンプの逆転（非単調増加）を検出しました")
                    duration_sec = float(np.max(elapsed_arr)) if elapsed_arr.size > 0 else 0.0
                if sr_grids:
                    stacked_sr = np.stack(sr_grids, axis=0)
                    temp_min = float(np.min(stacked_sr))
                    temp_max = float(np.max(stacked_sr))
                elif si_frames:
                    stacked_si = np.stack(si_frames, axis=0)
                    temp_min = float(np.min(stacked_si))
                    temp_max = float(np.max(stacked_si))
            except Exception as exc:  # noqa: BLE001
                parser_warnings.append(f"SIR JSON解析エラー: {exc}")
        else:
            parser_warnings.append("SIRログデータ(logRawData)が空です")
    else:
        if isinstance(raw_log_data, str) and raw_log_data.strip():
            ts = parse_64eye_timeseries(raw_log_data, exp_id=exp_id, time_origin="counter")
            parser_warnings.extend(ts.warnings)
            frame_count = ts.frame_count
            has_ir64 = frame_count > 0
            duration_sec = ts.duration_sec
            if frame_count > 0:
                temp_min = float(np.min(ts.frames))
                temp_max = float(np.max(ts.frames))
        else:
            parser_warnings.append("64眼ログデータ(logRawData)が空です")

    auto_is_included, auto_exclusion_reason = evaluate_auto_inclusion(
        is_duplicate_sir=False,
        frame_count=frame_count,
        is_multi_food=is_multi_food,
        source_rel_path=rel_path,
        title=title,
        auto_food_label=auto_food_label,
    )
    quality_warnings = _build_quality_warnings(
        parser_warnings=parser_warnings,
        frame_count=frame_count,
        duration_sec=duration_sec,
        auto_state_label=auto_state_label,
    )
    available_images = _extract_available_images(exp_id, doc)

    record = ExperimentRecord(
        exp_id=exp_id,
        source_path=str(file_path.resolve()),
        source_rel_path=rel_path,
        source_kind="record",
        source_mtime=float(stat.st_mtime),
        source_sha256=sha256,
        title=title,
        exp_date=exp_date,
        operator=operator,
        machine_type=machine_type,
        machine_unit=machine_unit,
        menu_id=menu_id,
        cook_settings=cook_settings,
        food_count=food_count,
        raw_food_name=raw_food_name,
        raw_state=raw_state,
        amount=amount,
        container_info=container_info,
        pos_info=pos_info,
        source_notes=source_notes,
        log_file=log_file,
        log_type=log_type,
        ir_sensor_type=ir_sensor_type or ("irHD" if is_sir else "ir64"),
        has_ir64=has_ir64,
        has_sr32=has_sr32,
        frame_count=frame_count,
        duration_sec=duration_sec,
        temp_min=temp_min,
        temp_max=temp_max,
        quality_warnings=quality_warnings,
        available_images=available_images,
        auto_food_label=auto_food_label,
        auto_state_label=auto_state_label,
        auto_is_included=auto_is_included,
        auto_exclusion_reason=auto_exclusion_reason,
    )
    return record, referenced_sir_names, sir_fp


def _ingest_standalone_sir_file(
    file_path: Path,
    rel_path: str,
    raw_bytes: bytes,
    doc: dict[str, Any],
    food_map: Mapping[str, str],
    state_map: Mapping[str, str],
    referenced_sir_names: set[str],
    referenced_sir_fingerprints: set[tuple[str, str, int]],
) -> ExperimentRecord:
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:8]
    exp_id = f"SIR_{digest}_{file_path.stem}"
    stat = file_path.stat()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    sir_name = str(doc.get("name") or "").strip()
    folder_name = str(doc.get("folder") or "").strip()
    title = sir_name or folder_name or file_path.stem

    fp = _sir_fingerprint(doc)
    basename = file_path.name
    is_duplicate = (
        basename in referenced_sir_names
        or any(ref.endswith(basename) for ref in referenced_sir_names)
        or (bool(folder_name) and f"{folder_name}.json" in referenced_sir_names)
        or (fp is not None and fp in referenced_sir_fingerprints)
    )

    is_multi_food = (
        "＆" in title
        or "&" in title
        or "＆" in file_path.stem
        or "&" in file_path.stem
    )
    food_count = 2 if is_multi_food else 1

    raw_food_name, raw_state, auto_food_label, auto_state_label = normalize_food_and_state(
        "",
        "",
        food_map,
        state_map,
        fallback_texts=[sir_name, folder_name, file_path.stem],
        allow_fallback=not is_multi_food,
    )

    # Derive experiment date from first set key if present
    exp_date = ""
    raw_sets = doc.get("sets")
    if isinstance(raw_sets, list) and raw_sets and isinstance(raw_sets[0], dict):
        first_key = str(raw_sets[0].get("key") or "")
        m = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})", first_key)
        if m:
            exp_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}T{m.group(4)}:{m.group(5)}"

    parsed_sir = parse_sir_json(doc)
    parser_warnings = list(parsed_sir.warnings)
    sr_grids = [s.sr_grid for s in parsed_sir.active_sets if s.sr_grid is not None]
    si_frames = [s.sr_input_frame for s in parsed_sir.active_sets if s.sr_input_frame is not None]
    has_sr32 = len(sr_grids) > 0
    has_ir64 = len(si_frames) > 0
    frame_count = len(sr_grids) if has_sr32 else len(si_frames)

    duration_sec = 0.0
    if parsed_sir.active_sets:
        elapsed_arr = np.array([s.elapsed_sec for s in parsed_sir.active_sets], dtype=np.float64)
        if elapsed_arr.size > 1 and bool(np.any(np.diff(elapsed_arr) < 0)):
            parser_warnings.append("タイムスタンプの逆転（非単調増加）を検出しました")
        duration_sec = float(np.max(elapsed_arr)) if elapsed_arr.size > 0 else 0.0

    temp_min: float | None = None
    temp_max: float | None = None
    if sr_grids:
        stacked_sr = np.stack(sr_grids, axis=0)
        temp_min = float(np.min(stacked_sr))
        temp_max = float(np.max(stacked_sr))
    elif si_frames:
        stacked_si = np.stack(si_frames, axis=0)
        temp_min = float(np.min(stacked_si))
        temp_max = float(np.max(stacked_si))

    auto_is_included, auto_exclusion_reason = evaluate_auto_inclusion(
        is_duplicate_sir=is_duplicate,
        frame_count=frame_count,
        is_multi_food=is_multi_food,
        source_rel_path=rel_path,
        title=title,
        auto_food_label=auto_food_label,
    )
    quality_warnings = _build_quality_warnings(
        parser_warnings=parser_warnings,
        frame_count=frame_count,
        duration_sec=duration_sec,
        auto_state_label=auto_state_label,
    )

    return ExperimentRecord(
        exp_id=exp_id,
        source_path=str(file_path.resolve()),
        source_rel_path=rel_path,
        source_kind="sir_json",
        source_mtime=float(stat.st_mtime),
        source_sha256=sha256,
        title=title,
        exp_date=exp_date,
        operator="",
        machine_type="",
        machine_unit="",
        menu_id="",
        cook_settings="",
        food_count=food_count,
        raw_food_name=raw_food_name,
        raw_state=raw_state,
        amount="",
        container_info="",
        pos_info="",
        source_notes=f"folder={folder_name}" if folder_name else "",
        log_file=basename,
        log_type="sir",
        ir_sensor_type="irHD",
        has_ir64=has_ir64,
        has_sr32=has_sr32,
        frame_count=frame_count,
        duration_sec=duration_sec,
        temp_min=temp_min,
        temp_max=temp_max,
        quality_warnings=quality_warnings,
        available_images=[],
        auto_food_label=auto_food_label,
        auto_state_label=auto_state_label,
        auto_is_included=auto_is_included,
        auto_exclusion_reason=auto_exclusion_reason,
    )


def sync_catalog(
    data_root: Path | str | None = None,
    db: CatalogDB | Path | str | None = None,
) -> CatalogSyncSummary:
    """Scan data_root (strictly read-only) and synchronize experiment metadata into SQLite catalog."""
    resolved_root = (
        Path(data_root).expanduser().resolve()
        if data_root is not None
        else get_config(ensure_dirs=True).DATA_ROOT
    )
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Data root directory does not exist: {resolved_root}")

    catalog_db = db if isinstance(db, CatalogDB) else CatalogDB(db)
    food_map = catalog_db.get_label_map("food")
    state_map = catalog_db.get_label_map("state")

    ingested_records: list[ExperimentRecord] = []
    referenced_sir_names: set[str] = set()
    referenced_sir_fingerprints: set[tuple[str, str, int]] = set()

    # Pass 1: Scan records/**/*.json (skipping non-experiment master files like _basic_conditions.json)
    records_dir = resolved_root / "records"
    records_count = 0
    if records_dir.is_dir():
        for rec_file in sorted(records_dir.rglob("*.json")):
            if rec_file.name.startswith("_"):
                continue
            raw_bytes = rec_file.read_bytes()
            doc = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(doc, dict) or ("id" not in doc and "logRawData" not in doc and "foodName" not in doc):
                continue
            rel_posix = rec_file.relative_to(resolved_root).as_posix()
            rec_obj, sir_names, sir_fp = _ingest_record_json_file(
                rec_file,
                rel_posix,
                raw_bytes,
                doc,
                food_map,
                state_map,
            )
            ingested_records.append(rec_obj)
            referenced_sir_names.update(sir_names)
            if sir_fp is not None:
                referenced_sir_fingerprints.add(sir_fp)
            records_count += 1

    # Pass 2: Scan standalone SIR_json/**/*.json and detect duplicates against records/
    sir_dir = resolved_root / "SIR_json"
    standalone_sir_count = 0
    duplicate_sir_count = 0
    if sir_dir.is_dir():
        for sir_file in sorted(sir_dir.rglob("*.json")):
            if sir_file.name.startswith("_"):
                continue
            raw_bytes = sir_file.read_bytes()
            doc = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(doc, dict) or "sets" not in doc:
                continue
            rel_posix = sir_file.relative_to(resolved_root).as_posix()
            sir_obj = _ingest_standalone_sir_file(
                sir_file,
                rel_posix,
                raw_bytes,
                doc,
                food_map,
                state_map,
                referenced_sir_names,
                referenced_sir_fingerprints,
            )
            if sir_obj.auto_exclusion_reason == EXCLUSION_DUPLICATE_SIR:
                duplicate_sir_count += 1
            ingested_records.append(sir_obj)
            standalone_sir_count += 1

    catalog_db.upsert_experiments(ingested_records)
    stats = catalog_db.get_catalog_stats()

    return CatalogSyncSummary(
        total_ingested=len(ingested_records),
        records_count=records_count,
        standalone_sir_count=standalone_sir_count,
        included_count=int(stats["included_count"]),
        excluded_count=int(stats["excluded_count"]),
        duplicate_sir_count=duplicate_sir_count,
        food_counts=dict(stats["food_counts"]),
        state_counts=dict(stats["state_counts"]),
        modality_counts=dict(stats["modality_counts"]),
        exclusion_reason_counts=dict(stats["exclusion_reason_counts"]),
    )
