"""Automated tests for experiment-level stratified splitting, dataset versioning, and causal preprocessing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from sir_rnn.config import AppConfig
from sir_rnn.dataset import (
    DatasetVersion,
    HeatingSequenceDataset,
    NormalizationStats,
    PreprocessingConfig,
    build_split_datasets,
    collate_heating_sequences,
    create_dataset_version,
    fit_normalization_stats,
    get_dataset_version,
    list_dataset_versions,
    preview_dataset_candidates,
    slice_timeseries_causal,
    split_experiments_stratified,
)
from sir_rnn.ingest import sync_catalog
from sir_rnn.storage import CatalogDB, ExperimentRecord, ExperimentTimeSeries, load_experiment_timeseries

REAL_DATA_ROOT = Path("/home/iwadare/raid/08_SIR_RNN/repo/SIR_Visu_SIRData/data")


def _make_record(
    exp_id: str,
    food_label: str,
    state_label: str = "冷凍",
    *,
    has_ir64: bool = True,
    has_sr32: bool = False,
    duration_sec: float = 120.0,
) -> ExperimentRecord:
    return ExperimentRecord(
        exp_id=exp_id,
        source_path=f"/fake/{exp_id}.json",
        source_rel_path=f"records/{exp_id}.json",
        source_kind="record",
        source_mtime=1.0,
        source_sha256="deadbeef",
        title=f"Title {exp_id}",
        has_ir64=has_ir64,
        has_sr32=has_sr32,
        frame_count=int(duration_sec),
        duration_sec=duration_sec,
        auto_food_label=food_label,
        auto_state_label=state_label,
        auto_is_included=True,
    )


def _make_synthetic_ts(
    exp_id: str,
    elapsed_sec: list[float] | np.ndarray,
    *,
    modality: str = "ir64",
    base_temp: float = 20.0,
    slope: float = 0.5,
    with_thermistors: bool = True,
) -> ExperimentTimeSeries:
    el = np.asarray(elapsed_sec, dtype=np.float32)
    h, w = (8, 8) if modality == "ir64" else (32, 32)
    grid_offset = np.arange(h * w, dtype=np.float32).reshape(1, h, w) * np.float32(0.01)
    frames = base_temp + el[:, None, None] * np.float32(slope) + grid_offset
    chamber = (25.0 + el * 0.05).astype(np.float32) if with_thermistors else None
    ir_th = (22.0 + el * 0.03).astype(np.float32) if with_thermistors else None
    return ExperimentTimeSeries(
        exp_id=exp_id,
        sensor_modality=modality,
        elapsed_sec=el,
        frames=frames.astype(np.float32),
        chamber_thermistor=chamber,
        ir_thermistor=ir_th,
        start_info={"menu_no": 1},
        end_info={"end_reason_code": 1, "end_cook_time_sec": int(el[-1]) if el.size else 0},
    )


def test_splitter_experiment_isolation_reproducibility_and_state_balance() -> None:
    records: list[ExperimentRecord] = []
    # 30 rice (10 frozen, 10 chilled, 10 room), 12 curry (6 frozen, 6 chilled)
    for i in range(10):
        records.append(_make_record(f"RICE_FRZ_{i:02d}", "ごはん", "冷凍"))
        records.append(_make_record(f"RICE_CHL_{i:02d}", "ごはん", "冷蔵"))
        records.append(_make_record(f"RICE_ROM_{i:02d}", "ごはん", "常温"))
    for i in range(6):
        records.append(_make_record(f"CURRY_FRZ_{i:02d}", "カレー", "冷凍"))
        records.append(_make_record(f"CURRY_CHL_{i:02d}", "カレー", "冷蔵"))

    res1 = split_experiments_stratified(records, seed=123)
    # Reversed input order with identical seed must produce identical split result
    res2 = split_experiments_stratified(list(reversed(records)), seed=123)
    assert res1.splits == res2.splits
    assert res1.exp_to_split == res2.exp_to_split
    assert res1.class_split_counts == res2.class_split_counts
    assert res1.state_split_counts == res2.state_split_counts

    # Zero overlap across train/val/test exp_ids and complete coverage
    train_set = set(res1.splits["train"])
    val_set = set(res1.splits["val"])
    test_set = set(res1.splits["test"])
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == {r.exp_id for r in records}

    # Every food class and every state has >= 1 sample in train, val, and test
    for cls_name in ("ごはん", "カレー"):
        counts = res1.class_split_counts[cls_name]
        assert counts["train"] >= 1 and counts["val"] >= 1 and counts["test"] >= 1
    for st_name in ("冷凍", "冷蔵", "常温"):
        st_counts = res1.state_split_counts[st_name]
        assert st_counts["train"] >= 1 and st_counts["val"] >= 1 and st_counts["test"] >= 1

    # Different seed changes membership while preserving class quotas
    res_diff = split_experiments_stratified(records, seed=999)
    assert res_diff.class_split_counts == res1.class_split_counts
    assert res_diff.splits != res1.splits


def test_splitter_small_classes_and_manual_assignments_validation() -> None:
    records = [
        _make_record("SINGLE_1", "肉じゃが", "冷蔵"),
        _make_record("PAIR_1", "シュウマイ", "冷凍"),
        _make_record("PAIR_2", "シュウマイ", "冷蔵"),
        _make_record("TRIO_1", "ハンバーグ", "冷凍"),
        _make_record("TRIO_2", "ハンバーグ", "冷蔵"),
        _make_record("TRIO_3", "ハンバーグ", "常温"),
    ]

    res = split_experiments_stratified(records, seed=42)
    assert res.class_split_counts["肉じゃが"] == {"train": 1, "val": 0, "test": 0}
    assert res.class_split_counts["シュウマイ"] == {"train": 1, "val": 1, "test": 0}
    assert res.class_split_counts["ハンバーグ"] == {"train": 1, "val": 1, "test": 1}
    assert any("肉じゃが" in w and "1 件" in w for w in res.warnings)
    assert any("シュウマイ" in w and "2 件" in w for w in res.warnings)

    # N == 2 with val_ratio == 0 puts 1 in train and 1 in test
    res_no_val = split_experiments_stratified(
        [_make_record("P1", "ピラフ"), _make_record("P2", "ピラフ")],
        train_ratio=0.8,
        val_ratio=0.0,
        test_ratio=0.2,
        seed=42,
    )
    assert res_no_val.class_split_counts["ピラフ"] == {"train": 1, "val": 0, "test": 1}
    assert any("ピラフ" in w for w in res_no_val.warnings)

    # Manual assignments override split and validate inputs
    pinned_res = split_experiments_stratified(
        records,
        seed=42,
        manual_assignments={"SINGLE_1": "test"},
    )
    assert pinned_res.exp_to_split["SINGLE_1"] == "test"

    with pytest.raises(ValueError, match="Invalid split"):
        split_experiments_stratified(records, manual_assignments={"SINGLE_1": "invalid_split"})

    with pytest.raises(ValueError, match="Unknown exp_id"):
        split_experiments_stratified(records, manual_assignments={"NON_EXISTENT": "train"})

    with pytest.raises(ValueError, match="Duplicate exp_id"):
        split_experiments_stratified([records[0], records[0]])


def test_immutable_dataset_version_and_preview_on_real_data(tmp_path: Path) -> None:
    tracked_files = sorted(REAL_DATA_ROOT.rglob("*.json"))
    before_hashes = {
        p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in tracked_files
    }

    workspace = tmp_path / "workspace"
    cfg = AppConfig(DEFAULT_DATA_ROOT=REAL_DATA_ROOT, WORKSPACE_DIR=workspace).ensure_dirs()
    db = CatalogDB(cfg.CATALOG_DB_PATH)
    sync_catalog(REAL_DATA_ROOT, db)

    # Preview initial design-doc candidate classes ("野菜炒め" and "飲み物" have 0 samples)
    preview_ir = preview_dataset_candidates(
        db,
        modality="ir64",
        target_classes=["ごはん", "カレー", "野菜炒め", "飲み物"],
    )
    assert "ごはん" in preview_ir["available_food_classes"]
    assert preview_ir["food_counts"]["ごはん"] == 63
    assert preview_ir["food_counts"]["カレー"] == 7
    assert preview_ir["food_counts"]["野菜炒め"] == 0
    assert preview_ir["food_counts"]["飲み物"] == 0
    assert any("野菜炒め" in w and "0 件" in w for w in preview_ir["warnings"])
    assert any("飲み物" in w and "0 件" in w for w in preview_ir["warnings"])

    # Preview sr32 shortage warning
    preview_sr = preview_dataset_candidates(
        db,
        modality="sr32",
        target_classes=["ごはん", "カレー", "肉じゃが", "シュウマイ"],
    )
    assert 0 < preview_sr["total_matching"] < 20
    assert any("sr32" in w for w in preview_sr["warnings"])
    assert any("肉じゃが" in w for w in preview_sr["warnings"])

    # Create immutable ir64 dataset version
    target_classes = ["ごはん", "和惣菜", "ミートボール", "カレー"]
    ds_v1 = create_dataset_version(
        db,
        name="ir64_4class_v1",
        description="4-class baseline snapshot",
        modality="ir64",
        target_classes=target_classes,
        seed=42,
        config=cfg,
    )
    assert isinstance(ds_v1, DatasetVersion)
    assert (cfg.DATASETS_DIR / f"{ds_v1.version_id}.json").is_file()
    assert len(ds_v1.entries) == 63 + 22 + 19 + 7

    # Zero overlap across saved splits
    tr, va, te = set(ds_v1.splits["train"]), set(ds_v1.splits["val"]), set(ds_v1.splits["test"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)

    # Pick an entry and mutate its food/state/inclusion in CatalogDB AFTER snapshot creation
    mutated_entry = ds_v1.entries[0]
    original_food = mutated_entry.food_label
    original_state = mutated_entry.state_label
    db.update_experiment_annotation(
        mutated_entry.exp_id,
        override_food_label="飲み物",
        override_state_label="常温",
        override_is_included=False,
        reason="Post-snapshot mutation test",
    )
    updated_rec = db.get_experiment(mutated_entry.exp_id)
    assert updated_rec is not None
    assert updated_rec.effective_food_label == "飲み物"
    assert updated_rec.effective_is_included is False

    # Reload DatasetVersion from disk: frozen entries MUST NOT change!
    reloaded_v1 = get_dataset_version(ds_v1.version_id, config=cfg)
    reloaded_entry = reloaded_v1.entry_map[mutated_entry.exp_id]
    assert reloaded_entry.food_label == original_food
    assert reloaded_entry.state_label == original_state
    assert reloaded_v1.entries == ds_v1.entries
    assert reloaded_v1.splits == ds_v1.splits

    # Create a second version (sr32) and verify list_dataset_versions ordering
    ds_v2 = create_dataset_version(
        db,
        name="sr32_rice_curry_v1",
        modality="sr32",
        target_classes=["ごはん", "カレー"],
        sir_scan_mode="mean",
        seed=7,
        config=cfg,
    )
    listed = list_dataset_versions(config=cfg)
    assert len(listed) == 2
    assert {item["version_id"] for item in listed} == {ds_v1.version_id, ds_v2.version_id}
    assert listed[0]["created_at"] >= listed[1]["created_at"]

    # Source SIR_Visu_SIRData files must remain completely untouched
    after_files = sorted(REAL_DATA_ROOT.rglob("*.json"))
    assert after_files == tracked_files
    for p in after_files:
        assert (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) == before_hashes[p]


def test_strict_no_future_leakage_synthetic_and_real_timeseries(tmp_path: Path) -> None:
    # 1. Synthetic test with irregular sampling, thermistors, ZOH resampling, delta, and normalization
    preproc = PreprocessingConfig(
        modality="ir64",
        resample_interval_sec=1.0,
        include_delta_from_start=True,
        include_elapsed_feature=True,
        include_thermistor_features=True,
        max_seq_len=300,
    )
    train_ref_1 = _make_synthetic_ts("TR_1", [0.0, 1.3, 2.7, 5.0, 10.0, 20.0, 35.0], base_temp=15.0)
    train_ref_2 = _make_synthetic_ts("TR_2", [1.0, 2.2, 4.8, 12.0, 25.0, 40.0], base_temp=22.0)
    stats = fit_normalization_stats([train_ref_1, train_ref_2], preproc)

    clean_elapsed = np.array([2.0, 4.4, 7.1, 11.8, 19.3, 20.0, 20.5, 25.0, 40.0], dtype=np.float32)
    ts_clean = _make_synthetic_ts("EVAL_SYN", clean_elapsed, base_temp=18.0, slope=0.8)

    slice_clean = slice_timeseries_causal(ts_clean, preproc, cutoff_sec=20.0, stats=stats)
    assert slice_clean is not None
    assert slice_clean.ended_before_cutoff is False
    assert np.all(slice_clean.elapsed_sec <= 20.0 + 1e-6)

    # Corrupt all frames/thermistors with elapsed_sec > 20.0 AND append extreme future frames + mutate end_info
    corrupted_frames = ts_clean.frames.copy()
    corrupted_chamber = ts_clean.chamber_thermistor.copy()  # type: ignore[union-attr]
    corrupted_ir = ts_clean.ir_thermistor.copy()  # type: ignore[union-attr]
    future_mask = ts_clean.elapsed_sec > 20.0
    corrupted_frames[future_mask] = 99999.0
    corrupted_chamber[future_mask] = 99999.0
    corrupted_ir[future_mask] = -99999.0

    extra_elapsed = np.concatenate([ts_clean.elapsed_sec, np.array([120.0, 240.0], dtype=np.float32)])
    extra_frames = np.concatenate([corrupted_frames, np.full((2, 8, 8), 99999.0, dtype=np.float32)], axis=0)
    extra_chamber = np.concatenate([corrupted_chamber, np.array([99999.0, 99999.0], dtype=np.float32)])
    extra_ir = np.concatenate([corrupted_ir, np.array([99999.0, 99999.0], dtype=np.float32)])

    ts_corrupted = ExperimentTimeSeries(
        exp_id="EVAL_SYN",
        sensor_modality="ir64",
        elapsed_sec=extra_elapsed,
        frames=extra_frames,
        chamber_thermistor=extra_chamber,
        ir_thermistor=extra_ir,
        start_info=ts_clean.start_info,
        end_info={"end_reason_code": 99, "end_cook_time_sec": 99999},
    )

    slice_corrupted = slice_timeseries_causal(ts_corrupted, preproc, cutoff_sec=20.0, stats=stats)
    assert slice_corrupted is not None
    assert np.array_equal(slice_clean.spatial_frames, slice_corrupted.spatial_frames)
    assert np.array_equal(slice_clean.aux_features, slice_corrupted.aux_features)
    assert np.array_equal(slice_clean.elapsed_sec, slice_corrupted.elapsed_sec)

    # Verify zero-order hold strictly uses previous observation (no linear lookahead)
    zoh_cfg = PreprocessingConfig(
        modality="ir64",
        resample_interval_sec=1.0,
        include_delta_from_start=False,
        include_elapsed_feature=False,
        include_thermistor_features=False,
    )
    zoh_frames = np.zeros((2, 8, 8), dtype=np.float32)
    zoh_frames[0] = 10.0
    zoh_frames[1] = 90.0
    ts_zoh = ExperimentTimeSeries(
        exp_id="ZOH_CHECK",
        sensor_modality="ir64",
        elapsed_sec=np.array([0.0, 2.5], dtype=np.float32),
        frames=zoh_frames,
    )
    sl_zoh = slice_timeseries_causal(ts_zoh, zoh_cfg, cutoff_sec=None, stats=None)
    assert sl_zoh is not None
    assert np.allclose(sl_zoh.elapsed_sec, [0.0, 1.0, 2.0])
    # At t=1.0 and t=2.0, t=2.5 has NOT happened yet -> must be exact 10.0, never interpolated toward 90.0!
    assert np.array_equal(sl_zoh.spatial_frames[:, 0, 0, 0], np.array([10.0, 10.0, 10.0], dtype=np.float32))

    # Cutoff before first frame returns None; cutoff after experiment end sets ended_before_cutoff=True
    assert slice_timeseries_causal(ts_clean, preproc, cutoff_sec=1.0, stats=stats) is None
    sl_after_end = slice_timeseries_causal(ts_clean, preproc, cutoff_sec=120.0, stats=stats)
    assert sl_after_end is not None
    assert sl_after_end.ended_before_cutoff is True

    # 2. Real data causality test on both ir64 (64-eye packet) and sr32 (SIR JSON)
    db = CatalogDB(tmp_path / "real_causal.sqlite3")
    sync_catalog(REAL_DATA_ROOT, db)

    real_ir = load_experiment_timeseries(db, "EXP_20260725_000631", modality="ir64")
    real_ir_stats = fit_normalization_stats([real_ir], preproc)
    ir_clean = slice_timeseries_causal(real_ir, preproc, cutoff_sec=20.0, stats=real_ir_stats)
    assert ir_clean is not None

    ir_mut_frames = real_ir.frames.copy()
    ir_mut_ch = real_ir.chamber_thermistor.copy()  # type: ignore[union-attr]
    ir_mut_ith = real_ir.ir_thermistor.copy()  # type: ignore[union-attr]
    ir_future = real_ir.elapsed_sec > 20.0
    assert np.any(ir_future)
    ir_mut_frames[ir_future] = 99999.0
    ir_mut_ch[ir_future] = 99999.0
    ir_mut_ith[ir_future] = 99999.0
    real_ir_corrupted = ExperimentTimeSeries(
        exp_id=real_ir.exp_id,
        sensor_modality="ir64",
        elapsed_sec=np.concatenate([real_ir.elapsed_sec, np.array([900.0], dtype=np.float32)]),
        frames=np.concatenate([ir_mut_frames, np.full((1, 8, 8), 99999.0, dtype=np.float32)], axis=0),
        chamber_thermistor=np.concatenate([ir_mut_ch, np.array([99999.0], dtype=np.float32)]),
        ir_thermistor=np.concatenate([ir_mut_ith, np.array([99999.0], dtype=np.float32)]),
        end_info={"corrupted": True},
    )
    ir_after = slice_timeseries_causal(real_ir_corrupted, preproc, cutoff_sec=20.0, stats=real_ir_stats)
    assert ir_after is not None
    assert np.array_equal(ir_clean.spatial_frames, ir_after.spatial_frames)
    assert np.array_equal(ir_clean.aux_features, ir_after.aux_features)
    assert np.array_equal(ir_clean.elapsed_sec, ir_after.elapsed_sec)

    preproc_sr = PreprocessingConfig(modality="sr32", resample_interval_sec=1.0, include_delta_from_start=True)
    real_sr = load_experiment_timeseries(db, "EXP_20260914_183809", modality="sr32")
    real_sr_stats = fit_normalization_stats([real_sr], preproc_sr)
    sr_clean = slice_timeseries_causal(real_sr, preproc_sr, cutoff_sec=20.0, stats=real_sr_stats)
    assert sr_clean is not None

    sr_mut_frames = real_sr.frames.copy()
    sr_future = real_sr.elapsed_sec > 20.0
    assert np.any(sr_future)
    sr_mut_frames[sr_future] = 99999.0
    real_sr_corrupted = ExperimentTimeSeries(
        exp_id=real_sr.exp_id,
        sensor_modality="sr32",
        elapsed_sec=np.concatenate([real_sr.elapsed_sec, np.array([999.0], dtype=np.float32)]),
        frames=np.concatenate([sr_mut_frames, np.full((1, 32, 32), 99999.0, dtype=np.float32)], axis=0),
    )
    sr_after = slice_timeseries_causal(real_sr_corrupted, preproc_sr, cutoff_sec=20.0, stats=real_sr_stats)
    assert sr_after is not None
    assert np.array_equal(sr_clean.spatial_frames, sr_after.spatial_frames)
    assert np.array_equal(sr_clean.aux_features, sr_after.aux_features)
    assert np.array_equal(sr_clean.elapsed_sec, sr_after.elapsed_sec)


def test_strict_train_only_normalization_stats() -> None:
    cfg = PreprocessingConfig(
        modality="ir64",
        include_delta_from_start=True,
        include_elapsed_feature=True,
        include_thermistor_features=True,
    )
    with pytest.raises(ValueError, match="must not be empty"):
        fit_normalization_stats([], cfg)

    train_a = _make_synthetic_ts("TR_A", [0.0, 1.0, 2.0, 3.0], base_temp=10.0)
    train_b = _make_synthetic_ts("TR_B", [0.0, 1.0, 2.0, 3.0, 4.0], base_temp=30.0)
    val_ts = _make_synthetic_ts("VAL_A", [0.0, 1.0, 2.0], base_temp=25.0)
    test_ts = _make_synthetic_ts("TEST_A", [0.0, 1.0, 2.0], base_temp=28.0)

    stats_before = fit_normalization_stats([train_a, train_b], cfg)
    assert stats_before.num_train_experiments == 2
    assert stats_before.num_train_frames == 4 + 5

    # Massively mutate val/test series; train-only stats workflow must produce identical stats
    val_ts.frames[:] = 500_000.0
    test_ts.frames[:] = -500_000.0
    if val_ts.chamber_thermistor is not None:
        val_ts.chamber_thermistor[:] = 500_000.0

    stats_after = fit_normalization_stats([train_a, train_b], cfg)
    assert stats_before == stats_after
    assert NormalizationStats.from_dict(stats_before.to_dict()) == stats_before


def test_pytorch_dataset_collate_and_build_split_datasets_ir64_and_sr32(tmp_path: Path) -> None:
    # 1. Synthetic variable-length batching check for both ir64 (8x8) and sr32 (32x32)
    for modality, expected_hw in [("ir64", (8, 8)), ("sr32", (32, 32))]:
        cfg = PreprocessingConfig(
            modality=modality,
            resample_interval_sec=1.0,
            include_delta_from_start=True,
            include_elapsed_feature=True,
            include_thermistor_features=(modality == "ir64"),
        )
        ts_short = _make_synthetic_ts("S_SHORT", [0.0, 1.0, 2.0], modality=modality)  # len 3
        ts_long = _make_synthetic_ts("S_LONG", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], modality=modality)  # len 6
        stats = fit_normalization_stats([ts_short, ts_long], cfg)

        ds = HeatingSequenceDataset(
            [ts_short, ts_long],
            cfg,
            stats=stats,
            food_targets=[0, 1],
            state_targets=[2, -1],
        )
        assert len(ds) == 2
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_heating_sequences)
        batch = next(iter(loader))

        h, w = expected_hw
        assert batch["spatial"].shape == (2, 6, 2, h, w)
        assert batch["spatial"].dtype == torch.float32
        assert batch["aux"].shape == (2, 6, cfg.num_aux_features)
        assert batch["aux"].dtype == torch.float32
        assert torch.equal(batch["lengths"], torch.tensor([3, 6], dtype=torch.long))
        assert batch["elapsed_sec"].shape == (2, 6)
        assert batch["mask"].dtype == torch.bool
        assert torch.equal(
            batch["mask"],
            torch.tensor([[True, True, True, False, False, False], [True] * 6], dtype=torch.bool),
        )
        # Padded positions must be strictly zero
        assert torch.all(batch["spatial"][0, 3:] == 0.0)
        assert torch.all(batch["aux"][0, 3:] == 0.0)
        assert torch.equal(batch["food_targets"], torch.tensor([0, 1], dtype=torch.long))
        assert torch.equal(batch["state_targets"], torch.tensor([2, -1], dtype=torch.long))
        assert batch["exp_ids"] == ["S_SHORT", "S_LONG"]
        assert batch["ended_before_cutoff"] == [False, False]

        # Cutoff re-slicing via with_cutoff
        ds_cut = ds.with_cutoff(3.0)
        batch_cut = collate_heating_sequences([ds_cut[0], ds_cut[1]])
        assert batch_cut["spatial"].shape == (2, 4, 2, h, w)
        assert batch_cut["ended_before_cutoff"] == [True, False]

    # 2. End-to-end build_split_datasets on real data for sr32 (fast, 16 SIR experiments)
    workspace = tmp_path / "ws_e2e"
    app_cfg = AppConfig(DEFAULT_DATA_ROOT=REAL_DATA_ROOT, WORKSPACE_DIR=workspace).ensure_dirs()
    db = CatalogDB(app_cfg.CATALOG_DB_PATH)
    sync_catalog(REAL_DATA_ROOT, db)

    ds_ver = create_dataset_version(
        db,
        name="e2e_sr32",
        modality="sr32",
        target_classes=["ごはん", "カレー"],
        seed=42,
        config=app_cfg,
    )
    split_datasets, norm_stats, ts_cache = build_split_datasets(ds_ver, db, data_root=REAL_DATA_ROOT)
    assert set(split_datasets.keys()) == {"train", "val", "test"}
    assert norm_stats.num_train_experiments == len(ds_ver.splits["train"])
    assert len(ts_cache) == len(ds_ver.entries)

    train_batch = collate_heating_sequences([split_datasets["train"][0], split_datasets["train"][1]])
    assert train_batch["spatial"].ndim == 5
    assert train_batch["spatial"].shape[2:] == (2, 32, 32)
    assert torch.all(torch.isfinite(train_batch["spatial"]))
    assert torch.all(torch.isfinite(train_batch["aux"]))
