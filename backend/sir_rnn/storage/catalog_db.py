"""Non-destructive SQLite catalog database for IR/SIR food heating experiments."""

from __future__ import annotations

import base64
import datetime as dt
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from sir_rnn.config import get_config
from sir_rnn.storage.models import (
    AnnotationHistoryEntry,
    ExperimentImage,
    ExperimentRecord,
    ExperimentTimeSeries,
    LabelRule,
)


class _UnsetType:
    """Sentinel distinguishing omitted arguments from explicit None (which clears an override)."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _UnsetType()

# (raw_text, normalized_label, priority, notes)
DEFAULT_FOOD_LABEL_RULES: tuple[tuple[str, str, int, str], ...] = (
    ("ご飯", "ごはん", 10, "SIR_Visu_SIRData標準表記"),
    ("ごはん", "ごはん", 10, "標準分類ラベル"),
    ("冷凍ごはん", "ごはん", 20, "状態付き表記"),
    ("冷凍ご飯", "ごはん", 20, "状態付き表記"),
    ("冷蔵ごはん", "ごはん", 20, "状態付き表記"),
    ("冷蔵ご飯", "ごはん", 20, "状態付き表記"),
    ("常温ごはん", "ごはん", 20, "状態付き表記"),
    ("常温ご飯", "ごはん", 20, "状態付き表記"),
    ("パックごはん", "ごはん", 20, "パック米飯"),
    ("ごはん（パック温め後）", "ごはん", 20, "基本条件マスタ表記"),
    ("ごはん（炊飯）", "ごはん", 20, "基本条件マスタ表記"),
    ("カレー", "カレー", 10, "標準分類ラベル"),
    ("冷凍カレー", "カレー", 20, "状態付き表記"),
    ("冷蔵カレー", "カレー", 20, "状態付き表記"),
    ("常温カレー", "カレー", 20, "状態付き表記"),
    ("和惣菜", "和惣菜", 10, "標準分類ラベル"),
    ("和惣菜（）", "和惣菜", 20, "括弧空欄の表記ゆれ"),
    ("和惣菜（きんぴらごぼう）", "和惣菜", 20, "品目付き表記"),
    ("冷凍和惣菜", "和惣菜", 20, "状態付き表記"),
    ("ミートボール", "ミートボール", 10, "標準分類ラベル"),
    ("冷蔵ミートボール", "ミートボール", 20, "状態付き表記"),
    ("冷凍ミートボール", "ミートボール", 20, "状態付き表記"),
    ("野菜炒め", "野菜炒め", 10, "設計方針案初期候補"),
    ("飲み物", "飲み物", 10, "設計方針案初期候補"),
    ("牛乳", "飲み物", 20, "飲料サブカテゴリ"),
    ("水", "飲み物", 20, "飲料サブカテゴリ"),
    ("お茶", "飲み物", 20, "飲料サブカテゴリ"),
    ("コーヒー", "飲み物", 20, "飲料サブカテゴリ"),
    ("肉じゃが", "肉じゃが", 10, "調理ソフト・SIR実験"),
    ("シュウマイ", "シュウマイ", 10, "調理ソフト・SIR実験"),
    ("冷凍シュウマイ", "シュウマイ", 20, "状態付き表記"),
    ("ハンバーグ", "ハンバーグ", 10, "調理ソフト・SIR実験"),
    ("チルドハンバーグ", "ハンバーグ", 20, "状態付き表記"),
    ("冷蔵ハンバーグ", "ハンバーグ", 20, "状態付き表記"),
    ("冷凍ハンバーグ", "ハンバーグ", 20, "状態付き表記"),
    ("ピラフ", "ピラフ", 10, "調理ソフト・SIR実験"),
    ("冷凍ピラフ", "ピラフ", 20, "状態付き表記"),
)

DEFAULT_STATE_LABEL_RULES: tuple[tuple[str, str, int, str], ...] = (
    ("冷凍", "冷凍", 10, "冷凍状態"),
    ("冷蔵", "冷蔵", 10, "冷蔵状態"),
    ("チルド", "冷蔵", 20, "チルドを冷蔵に統合"),
    ("常温", "常温", 10, "常温状態"),
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS label_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('food', 'state')),
    raw_text TEXT NOT NULL,
    normalized_label TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 100,
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE (kind, raw_text)
);

CREATE TABLE IF NOT EXISTS experiments (
    exp_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    source_rel_path TEXT NOT NULL,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('record', 'sir_json')),
    source_mtime REAL NOT NULL,
    source_sha256 TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    exp_date TEXT NOT NULL DEFAULT '',
    operator TEXT NOT NULL DEFAULT '',
    machine_type TEXT NOT NULL DEFAULT '',
    machine_unit TEXT NOT NULL DEFAULT '',
    menu_id TEXT NOT NULL DEFAULT '',
    cook_settings TEXT NOT NULL DEFAULT '',
    food_count INTEGER NOT NULL DEFAULT 1,
    raw_food_name TEXT NOT NULL DEFAULT '',
    raw_state TEXT NOT NULL DEFAULT '',
    amount TEXT NOT NULL DEFAULT '',
    container_info TEXT NOT NULL DEFAULT '',
    pos_info TEXT NOT NULL DEFAULT '',
    source_notes TEXT NOT NULL DEFAULT '',
    log_file TEXT NOT NULL DEFAULT '',
    log_type TEXT NOT NULL DEFAULT '',
    ir_sensor_type TEXT NOT NULL DEFAULT '',
    has_ir64 INTEGER NOT NULL DEFAULT 0,
    has_sr32 INTEGER NOT NULL DEFAULT 0,
    frame_count INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    temp_min REAL,
    temp_max REAL,
    quality_warnings_json TEXT NOT NULL DEFAULT '[]',
    available_images_json TEXT NOT NULL DEFAULT '[]',
    auto_food_label TEXT NOT NULL DEFAULT '',
    auto_state_label TEXT NOT NULL DEFAULT '',
    auto_is_included INTEGER NOT NULL DEFAULT 1,
    auto_exclusion_reason TEXT NOT NULL DEFAULT '',
    override_food_label TEXT,
    override_state_label TEXT,
    override_is_included INTEGER,
    override_exclusion_reason TEXT,
    curator_notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_experiments_source_rel_path ON experiments(source_rel_path);
CREATE INDEX IF NOT EXISTS idx_experiments_source_kind ON experiments(source_kind);
CREATE INDEX IF NOT EXISTS idx_experiments_auto_food ON experiments(auto_food_label);

CREATE TABLE IF NOT EXISTS annotation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL,
    field_changed TEXT NOT NULL,
    old_value TEXT,
    new_value TEXT,
    reason TEXT NOT NULL DEFAULT '',
    changed_at TEXT NOT NULL,
    FOREIGN KEY (exp_id) REFERENCES experiments(exp_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_annotation_history_exp_id ON annotation_history(exp_id);
"""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _row_to_experiment(row: sqlite3.Row) -> ExperimentRecord:
    raw_override_inc = row["override_is_included"]
    override_inc = None if raw_override_inc is None else bool(int(raw_override_inc))
    warnings = json.loads(row["quality_warnings_json"] or "[]")
    images = json.loads(row["available_images_json"] or "[]")
    return ExperimentRecord(
        exp_id=row["exp_id"],
        source_path=row["source_path"],
        source_rel_path=row["source_rel_path"],
        source_kind=row["source_kind"],
        source_mtime=float(row["source_mtime"]),
        source_sha256=row["source_sha256"],
        title=row["title"],
        exp_date=row["exp_date"],
        operator=row["operator"],
        machine_type=row["machine_type"],
        machine_unit=row["machine_unit"],
        menu_id=row["menu_id"],
        cook_settings=row["cook_settings"],
        food_count=int(row["food_count"]),
        raw_food_name=row["raw_food_name"],
        raw_state=row["raw_state"],
        amount=row["amount"],
        container_info=row["container_info"],
        pos_info=row["pos_info"],
        source_notes=row["source_notes"],
        log_file=row["log_file"],
        log_type=row["log_type"],
        ir_sensor_type=row["ir_sensor_type"],
        has_ir64=bool(row["has_ir64"]),
        has_sr32=bool(row["has_sr32"]),
        frame_count=int(row["frame_count"]),
        duration_sec=float(row["duration_sec"]),
        temp_min=float(row["temp_min"]) if row["temp_min"] is not None else None,
        temp_max=float(row["temp_max"]) if row["temp_max"] is not None else None,
        quality_warnings=warnings if isinstance(warnings, list) else [],
        available_images=images if isinstance(images, list) else [],
        auto_food_label=row["auto_food_label"],
        auto_state_label=row["auto_state_label"],
        auto_is_included=bool(row["auto_is_included"]),
        auto_exclusion_reason=row["auto_exclusion_reason"],
        override_food_label=row["override_food_label"],
        override_state_label=row["override_state_label"],
        override_is_included=override_inc,
        override_exclusion_reason=row["override_exclusion_reason"],
        curator_notes=row["curator_notes"],
        updated_at=row["updated_at"],
    )


def _decode_data_url(data_url: str, fallback_mime: str = "application/octet-stream") -> tuple[bytes, str]:
    text = data_url.strip()
    if text.startswith("data:") and "," in text:
        header, payload = text.split(",", 1)
        meta = header[5:]  # strip "data:"
        parts = meta.split(";")
        mime = parts[0] if parts and parts[0] else fallback_mime
        if "base64" in parts[1:]:
            return base64.b64decode(payload), mime
        return payload.encode("utf-8"), mime
    return base64.b64decode(text), fallback_mime


class CatalogDB:
    """SQLite-backed experiment catalog preserving source files and manual curator overrides."""

    def __init__(self, db_path: Path | str | None = None, *, seed_defaults: bool = True) -> None:
        if db_path is None:
            resolved = get_config(ensure_dirs=True).CATALOG_DB_PATH
        else:
            resolved = Path(db_path).expanduser().resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path: Path = resolved
        self.init_schema()
        if seed_defaults:
            self.seed_default_label_rules()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def seed_default_label_rules(self) -> int:
        inserted = 0
        with self._connect() as conn:
            for raw_text, norm_label, priority, notes in DEFAULT_FOOD_LABEL_RULES:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO label_rules (kind, raw_text, normalized_label, priority, notes)
                    VALUES ('food', ?, ?, ?, ?)
                    """,
                    (raw_text, norm_label, priority, notes),
                )
                inserted += cur.rowcount
            for raw_text, norm_label, priority, notes in DEFAULT_STATE_LABEL_RULES:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO label_rules (kind, raw_text, normalized_label, priority, notes)
                    VALUES ('state', ?, ?, ?, ?)
                    """,
                    (raw_text, norm_label, priority, notes),
                )
                inserted += cur.rowcount
        return inserted

    def list_label_rules(self, kind: str | None = None) -> list[LabelRule]:
        with self._connect() as conn:
            if kind is not None:
                rows = conn.execute(
                    "SELECT * FROM label_rules WHERE kind = ? ORDER BY kind ASC, priority ASC, raw_text ASC",
                    (kind,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM label_rules ORDER BY kind ASC, priority ASC, raw_text ASC"
                ).fetchall()
        return [
            LabelRule(
                id=int(r["id"]),
                kind=r["kind"],
                raw_text=r["raw_text"],
                normalized_label=r["normalized_label"],
                priority=int(r["priority"]),
                notes=r["notes"],
            )
            for r in rows
        ]

    def get_label_map(self, kind: str) -> dict[str, str]:
        rules = self.list_label_rules(kind=kind)
        return {rule.raw_text: rule.normalized_label for rule in rules}

    def upsert_label_rule(
        self,
        kind: str,
        raw_text: str,
        normalized_label: str,
        *,
        priority: int = 100,
        notes: str = "",
    ) -> LabelRule:
        if kind not in {"food", "state"}:
            raise ValueError(f"kind must be 'food' or 'state', got {kind!r}")
        raw_clean = raw_text.strip()
        norm_clean = normalized_label.strip()
        if not raw_clean:
            raise ValueError("raw_text must not be empty")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO label_rules (kind, raw_text, normalized_label, priority, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(kind, raw_text) DO UPDATE SET
                    normalized_label = excluded.normalized_label,
                    priority = excluded.priority,
                    notes = excluded.notes
                """,
                (kind, raw_clean, norm_clean, int(priority), notes),
            )
            row = conn.execute(
                "SELECT * FROM label_rules WHERE kind = ? AND raw_text = ?",
                (kind, raw_clean),
            ).fetchone()
        assert row is not None
        return LabelRule(
            id=int(row["id"]),
            kind=row["kind"],
            raw_text=row["raw_text"],
            normalized_label=row["normalized_label"],
            priority=int(row["priority"]),
            notes=row["notes"],
        )

    def delete_label_rule(self, kind: str, raw_text: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM label_rules WHERE kind = ? AND raw_text = ?",
                (kind, raw_text.strip()),
            )
            return cur.rowcount > 0

    def upsert_experiment(self, record: ExperimentRecord) -> None:
        """Insert or update source/auto metadata while preserving any manual curator overrides."""
        now_iso = record.updated_at or _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    exp_id, source_path, source_rel_path, source_kind, source_mtime, source_sha256,
                    title, exp_date, operator, machine_type, machine_unit, menu_id, cook_settings,
                    food_count, raw_food_name, raw_state, amount, container_info, pos_info, source_notes,
                    log_file, log_type, ir_sensor_type, has_ir64, has_sr32,
                    frame_count, duration_sec, temp_min, temp_max,
                    quality_warnings_json, available_images_json,
                    auto_food_label, auto_state_label, auto_is_included, auto_exclusion_reason,
                    override_food_label, override_state_label, override_is_included,
                    override_exclusion_reason, curator_notes, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(exp_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    source_rel_path = excluded.source_rel_path,
                    source_kind = excluded.source_kind,
                    source_mtime = excluded.source_mtime,
                    source_sha256 = excluded.source_sha256,
                    title = excluded.title,
                    exp_date = excluded.exp_date,
                    operator = excluded.operator,
                    machine_type = excluded.machine_type,
                    machine_unit = excluded.machine_unit,
                    menu_id = excluded.menu_id,
                    cook_settings = excluded.cook_settings,
                    food_count = excluded.food_count,
                    raw_food_name = excluded.raw_food_name,
                    raw_state = excluded.raw_state,
                    amount = excluded.amount,
                    container_info = excluded.container_info,
                    pos_info = excluded.pos_info,
                    source_notes = excluded.source_notes,
                    log_file = excluded.log_file,
                    log_type = excluded.log_type,
                    ir_sensor_type = excluded.ir_sensor_type,
                    has_ir64 = excluded.has_ir64,
                    has_sr32 = excluded.has_sr32,
                    frame_count = excluded.frame_count,
                    duration_sec = excluded.duration_sec,
                    temp_min = excluded.temp_min,
                    temp_max = excluded.temp_max,
                    quality_warnings_json = excluded.quality_warnings_json,
                    available_images_json = excluded.available_images_json,
                    auto_food_label = excluded.auto_food_label,
                    auto_state_label = excluded.auto_state_label,
                    auto_is_included = excluded.auto_is_included,
                    auto_exclusion_reason = excluded.auto_exclusion_reason,
                    updated_at = excluded.updated_at
                """,
                (
                    record.exp_id,
                    record.source_path,
                    record.source_rel_path,
                    record.source_kind,
                    float(record.source_mtime),
                    record.source_sha256,
                    record.title,
                    record.exp_date,
                    record.operator,
                    record.machine_type,
                    record.machine_unit,
                    record.menu_id,
                    record.cook_settings,
                    int(record.food_count),
                    record.raw_food_name,
                    record.raw_state,
                    record.amount,
                    record.container_info,
                    record.pos_info,
                    record.source_notes,
                    record.log_file,
                    record.log_type,
                    record.ir_sensor_type,
                    1 if record.has_ir64 else 0,
                    1 if record.has_sr32 else 0,
                    int(record.frame_count),
                    float(record.duration_sec),
                    record.temp_min,
                    record.temp_max,
                    record.quality_warnings_json,
                    record.available_images_json,
                    record.auto_food_label,
                    record.auto_state_label,
                    1 if record.auto_is_included else 0,
                    record.auto_exclusion_reason,
                    record.override_food_label,
                    record.override_state_label,
                    None if record.override_is_included is None else (1 if record.override_is_included else 0),
                    record.override_exclusion_reason,
                    record.curator_notes,
                    now_iso,
                ),
            )

    def upsert_experiments(self, records: list[ExperimentRecord]) -> None:
        for rec in records:
            self.upsert_experiment(rec)

    def get_experiment(self, exp_id: str) -> ExperimentRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE exp_id = ?", (exp_id,)).fetchone()
        return _row_to_experiment(row) if row is not None else None

    def list_experiments(
        self,
        *,
        included_only: bool = False,
        modality: str | None = None,
        food_label: str | None = None,
        state_label: str | None = None,
        source_kind: str | None = None,
        search: str | None = None,
    ) -> list[ExperimentRecord]:
        query = "SELECT * FROM experiments"
        clauses: list[str] = []
        params: list[Any] = []

        if source_kind is not None:
            clauses.append("source_kind = ?")
            params.append(source_kind)
        if modality == "ir64":
            clauses.append("has_ir64 = 1")
        elif modality == "sr32":
            clauses.append("has_sr32 = 1")
        elif modality is not None:
            raise ValueError(f"Unsupported modality filter {modality!r}")

        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY source_rel_path ASC, exp_id ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        records = [_row_to_experiment(r) for r in rows]

        if included_only:
            records = [r for r in records if r.effective_is_included]
        if food_label is not None:
            records = [r for r in records if r.effective_food_label == food_label]
        if state_label is not None:
            records = [r for r in records if r.effective_state_label == state_label]
        if search:
            needle = search.strip().lower()
            records = [
                r
                for r in records
                if needle in r.exp_id.lower()
                or needle in r.title.lower()
                or needle in r.source_rel_path.lower()
                or needle in r.raw_food_name.lower()
                or needle in r.effective_food_label.lower()
            ]
        return records

    def update_experiment_annotation(
        self,
        exp_id: str,
        *,
        override_food_label: str | None | _UnsetType = UNSET,
        override_state_label: str | None | _UnsetType = UNSET,
        override_is_included: bool | None | _UnsetType = UNSET,
        override_exclusion_reason: str | None | _UnsetType = UNSET,
        curator_notes: str | _UnsetType = UNSET,
        reason: str = "",
    ) -> ExperimentRecord:
        """Apply non-destructive manual overrides and append audit entries to annotation_history."""
        existing = self.get_experiment(exp_id)
        if existing is None:
            raise KeyError(f"Experiment not found in catalog: {exp_id}")

        updates: dict[str, Any] = {}
        audit_entries: list[tuple[str, str | None, str | None]] = []

        if not isinstance(override_food_label, _UnsetType):
            new_food = override_food_label.strip() if isinstance(override_food_label, str) else None
            if new_food != existing.override_food_label:
                updates["override_food_label"] = new_food
                audit_entries.append(("override_food_label", existing.override_food_label, new_food))

        if not isinstance(override_state_label, _UnsetType):
            new_state = override_state_label.strip() if isinstance(override_state_label, str) else None
            if new_state != existing.override_state_label:
                updates["override_state_label"] = new_state
                audit_entries.append(("override_state_label", existing.override_state_label, new_state))

        if not isinstance(override_is_included, _UnsetType):
            new_inc_bool = None if override_is_included is None else bool(override_is_included)
            if new_inc_bool != existing.override_is_included:
                updates["override_is_included"] = None if new_inc_bool is None else (1 if new_inc_bool else 0)
                old_str = None if existing.override_is_included is None else str(existing.override_is_included)
                new_str = None if new_inc_bool is None else str(new_inc_bool)
                audit_entries.append(("override_is_included", old_str, new_str))

        if not isinstance(override_exclusion_reason, _UnsetType):
            new_excl = override_exclusion_reason.strip() if isinstance(override_exclusion_reason, str) else None
            if new_excl != existing.override_exclusion_reason:
                updates["override_exclusion_reason"] = new_excl
                audit_entries.append(("override_exclusion_reason", existing.override_exclusion_reason, new_excl))

        if not isinstance(curator_notes, _UnsetType):
            new_notes = str(curator_notes or "")
            if new_notes != existing.curator_notes:
                updates["curator_notes"] = new_notes
                audit_entries.append(("curator_notes", existing.curator_notes, new_notes))

        if not updates:
            return existing

        changed_at = _utc_now_iso()
        updates["updated_at"] = changed_at
        set_sql = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [exp_id]

        with self._connect() as conn:
            conn.execute(f"UPDATE experiments SET {set_sql} WHERE exp_id = ?", values)
            for field_name, old_val, new_val in audit_entries:
                conn.execute(
                    """
                    INSERT INTO annotation_history (exp_id, field_changed, old_value, new_value, reason, changed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (exp_id, field_name, old_val, new_val, reason, changed_at),
                )

        updated = self.get_experiment(exp_id)
        assert updated is not None
        return updated

    def get_annotation_history(self, exp_id: str | None = None) -> list[AnnotationHistoryEntry]:
        with self._connect() as conn:
            if exp_id is not None:
                rows = conn.execute(
                    "SELECT * FROM annotation_history WHERE exp_id = ? ORDER BY id ASC",
                    (exp_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM annotation_history ORDER BY id ASC").fetchall()
        return [
            AnnotationHistoryEntry(
                id=int(r["id"]),
                exp_id=r["exp_id"],
                field_changed=r["field_changed"],
                old_value=r["old_value"],
                new_value=r["new_value"],
                reason=r["reason"],
                changed_at=r["changed_at"],
            )
            for r in rows
        ]

    def get_catalog_stats(self) -> dict[str, Any]:
        all_exps = self.list_experiments()
        included = [e for e in all_exps if e.effective_is_included]
        excluded = [e for e in all_exps if not e.effective_is_included]

        food_counts = Counter(e.effective_food_label for e in included if e.effective_food_label)
        state_counts = Counter(e.effective_state_label or "未設定" for e in included)
        exclusion_counts = Counter(e.effective_exclusion_reason or "理由未設定" for e in excluded)

        food_by_modality: dict[str, dict[str, int]] = {"ir64": Counter(), "sr32": Counter()}
        for exp in included:
            if exp.has_ir64:
                food_by_modality["ir64"][exp.effective_food_label] += 1
            if exp.has_sr32:
                food_by_modality["sr32"][exp.effective_food_label] += 1

        return {
            "total_count": len(all_exps),
            "records_count": sum(1 for e in all_exps if e.source_kind == "record"),
            "standalone_sir_count": sum(1 for e in all_exps if e.source_kind == "sir_json"),
            "included_count": len(included),
            "excluded_count": len(excluded),
            "with_warnings_count": sum(1 for e in all_exps if e.quality_warnings),
            "modality_counts": {
                "ir64": sum(1 for e in included if e.has_ir64),
                "sr32": sum(1 for e in included if e.has_sr32),
            },
            "food_counts": dict(food_counts),
            "state_counts": dict(state_counts),
            "food_by_modality": {k: dict(v) for k, v in food_by_modality.items()},
            "exclusion_reason_counts": dict(exclusion_counts),
        }

    def _resolve_source_file(self, record: ExperimentRecord, data_root: Path | None = None) -> Path:
        direct = Path(record.source_path)
        if direct.is_file():
            return direct
        root = Path(data_root) if data_root is not None else get_config(ensure_dirs=False).DATA_ROOT
        candidate = root / record.source_rel_path
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Source file for {record.exp_id} not found at {direct} or {candidate}"
        )

    def get_experiment_image(
        self,
        exp_id: str,
        image_key: str,
        *,
        data_root: Path | None = None,
    ) -> ExperimentImage | None:
        """Read a single base64 attachment on demand from source_path without storing blobs in SQLite."""
        record = self.get_experiment(exp_id)
        if record is None:
            raise KeyError(f"Experiment not found in catalog: {exp_id}")

        src_file = self._resolve_source_file(record, data_root=data_root)
        doc = json.loads(src_file.read_text(encoding="utf-8"))
        image_data = doc.get("_imageData")
        if not isinstance(image_data, dict) or not image_data:
            return None

        meta_by_key = {str(item.get("key") or ""): item for item in record.available_images if isinstance(item, dict)}

        resolved_key: str | None = None
        if image_key in image_data:
            resolved_key = image_key
        elif f"{exp_id}_slot_{image_key}" in image_data:
            resolved_key = f"{exp_id}_slot_{image_key}"
        elif f"{exp_id}_extra_{image_key}" in image_data:
            resolved_key = f"{exp_id}_extra_{image_key}"
        else:
            for item in record.available_images:
                if item.get("slot") == image_key or item.get("name") == image_key:
                    cand = str(item.get("key") or "")
                    if cand in image_data:
                        resolved_key = cand
                        break

        if resolved_key is None:
            return None

        raw_url = str(image_data.get(resolved_key) or "")
        if not raw_url:
            return None

        meta = meta_by_key.get(resolved_key, {})
        fallback_mime = str(meta.get("mime_type") or "image/jpeg")
        raw_bytes, mime_type = _decode_data_url(raw_url, fallback_mime=fallback_mime)
        return ExperimentImage(
            key=resolved_key,
            slot=str(meta.get("slot") or ""),
            name=str(meta.get("name") or resolved_key),
            mime_type=mime_type,
            data_bytes=raw_bytes,
            data_url=raw_url,
            comment=str(meta.get("comment") or ""),
        )

    def load_experiment_timeseries(
        self,
        exp_id: str,
        *,
        modality: str | None = None,
        time_origin: Literal["counter", "first_frame"] = "counter",
        scan_mode: str = "mean",
        apply_ir_correction: bool = False,
        sir_thermistor_level: float = 28.0,
        coefficients: tuple[float, ...] | list[float] | None = None,
        data_root: Path | None = None,
    ) -> ExperimentTimeSeries:
        """Load standardized (T, 8, 8) or (T, 32, 32) ExperimentTimeSeries for a cataloged experiment."""
        record = self.get_experiment(exp_id)
        if record is None:
            raise KeyError(f"Experiment not found in catalog: {exp_id}")
        return load_record_timeseries(
            record,
            modality=modality,
            time_origin=time_origin,
            scan_mode=scan_mode,
            apply_ir_correction=apply_ir_correction,
            sir_thermistor_level=sir_thermistor_level,
            coefficients=coefficients,
            data_root=data_root,
        )


def load_record_timeseries(
    record: ExperimentRecord,
    *,
    modality: str | None = None,
    time_origin: Literal["counter", "first_frame"] = "counter",
    scan_mode: str = "mean",
    apply_ir_correction: bool = False,
    sir_thermistor_level: float = 28.0,
    coefficients: tuple[float, ...] | list[float] | None = None,
    data_root: Path | None = None,
) -> ExperimentTimeSeries:
    """Load an ExperimentTimeSeries directly from an ExperimentRecord's source file."""
    from sir_rnn.ingest.ir64_parser import DEFAULT_IR_CORRECTION_COEFFICIENTS, parse_64eye_timeseries
    from sir_rnn.ingest.sir_json_parser import parse_sir_timeseries

    resolved_coeffs = DEFAULT_IR_CORRECTION_COEFFICIENTS if coefficients is None else coefficients
    direct = Path(record.source_path)
    if direct.is_file():
        src_file = direct
    else:
        root = Path(data_root) if data_root is not None else get_config(ensure_dirs=False).DATA_ROOT
        src_file = root / record.source_rel_path
        if not src_file.is_file():
            raise FileNotFoundError(f"Source file not found for {record.exp_id}: {src_file}")

    is_sir_source = record.source_kind == "sir_json" or record.log_type == "sir" or record.has_sr32

    if modality is None:
        resolved_modality: Literal["sr32", "ir64"] = "sr32" if record.has_sr32 else "ir64"
    elif modality in {"ir64", "ir64_sir"}:
        resolved_modality = "ir64"
    elif modality == "sr32":
        resolved_modality = "sr32"
    else:
        raise ValueError(f"Unsupported modality {modality!r}; expected 'ir64' or 'sr32'")

    if resolved_modality == "sr32" and not is_sir_source:
        raise ValueError(
            f"Experiment {record.exp_id} ({record.source_rel_path}) is a 64-eye packet log and has no sr32 data"
        )

    if is_sir_source:
        return parse_sir_timeseries(
            src_file,
            exp_id=record.exp_id,
            modality=resolved_modality,
            scan_mode=scan_mode,
            apply_ir_correction=apply_ir_correction,
            sir_thermistor_level=sir_thermistor_level,
            coefficients=resolved_coeffs,
        )

    return parse_64eye_timeseries(
        src_file,
        exp_id=record.exp_id,
        time_origin=time_origin,
        apply_ir_correction=apply_ir_correction,
        coefficients=resolved_coeffs,
    )


def get_experiment_image(
    db_or_path: CatalogDB | Path | str,
    exp_id: str,
    image_key: str,
    *,
    data_root: Path | None = None,
) -> ExperimentImage | None:
    """Convenience wrapper around CatalogDB.get_experiment_image."""
    db = db_or_path if isinstance(db_or_path, CatalogDB) else CatalogDB(db_or_path)
    return db.get_experiment_image(exp_id, image_key, data_root=data_root)


def load_experiment_timeseries(
    target: CatalogDB | Path | str | ExperimentRecord,
    exp_id: str | None = None,
    *,
    modality: str | None = None,
    time_origin: Literal["counter", "first_frame"] = "counter",
    scan_mode: str = "mean",
    apply_ir_correction: bool = False,
    sir_thermistor_level: float = 28.0,
    coefficients: tuple[float, ...] | list[float] | None = None,
    data_root: Path | None = None,
) -> ExperimentTimeSeries:
    """Convenience loader accepting a CatalogDB, DB path, or ExperimentRecord."""
    if isinstance(target, ExperimentRecord):
        return load_record_timeseries(
            target,
            modality=modality,
            time_origin=time_origin,
            scan_mode=scan_mode,
            apply_ir_correction=apply_ir_correction,
            sir_thermistor_level=sir_thermistor_level,
            coefficients=coefficients,
            data_root=data_root,
        )
    if exp_id is None:
        raise ValueError("exp_id is required when loading from a CatalogDB or database path")
    db = target if isinstance(target, CatalogDB) else CatalogDB(target)
    return db.load_experiment_timeseries(
        exp_id,
        modality=modality,
        time_origin=time_origin,
        scan_mode=scan_mode,
        apply_ir_correction=apply_ir_correction,
        sir_thermistor_level=sir_thermistor_level,
        coefficients=coefficients,
        data_root=data_root,
    )
