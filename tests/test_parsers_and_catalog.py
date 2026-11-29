"""Tests for 64-eye packet parser, SIR JSON parser, and non-destructive SQLite catalog."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sir_rnn.ingest import (
    DEFAULT_IR_CORRECTION_COEFFICIENTS,
    EXCLUSION_DUPLICATE_SIR,
    EXCLUSION_EMPTY_FRAMES,
    EXCLUSION_MISSING_LABEL,
    EXCLUSION_MULTI_FOOD,
    EXCLUSION_NG_TEST_OLD,
    apply_ir_correction_sr,
    compute_packet_elapsed_seconds,
    correct_ir_temperature,
    correct_ir_temperature_scalar,
    inspect_64eye_log,
    ir_correction_internal_coefficient,
    parse_64eye_log,
    parse_64eye_timeseries,
    parse_sir_json,
    parse_sir_timeseries,
    replace_invalid_64eye_pixels,
    sync_catalog,
)
from sir_rnn.storage import (
    CatalogDB,
    get_experiment_image,
    load_experiment_timeseries,
)

REAL_DATA_ROOT = Path("/home/iwadare/raid/08_SIR_RNN/repo/SIR_Visu_SIRData/data")


def _make_76byte_packet(counter: int, frame_no: int, payload_73: list[int] | None = None) -> list[int]:
    pkt = [0] * 76
    pkt[0] = counter & 0xFF
    pkt[1] = frame_no & 0xFF
    if payload_73:
        for i, val in enumerate(payload_73[:73]):
            pkt[2 + i] = val & 0xFF
    pkt[75] = 0x0A
    return pkt


def _to_hex_line(packets: list[list[int]], prefix_bytes: list[int] | None = None) -> str:
    flat: list[int] = list(prefix_bytes or [])
    for p in packets:
        flat.extend(p)
    return " ".join(f"{b:02X}" for b in flat)


def test_ir64_synthetic_packets_wraparound_metadata_and_fill(tmp_path: Path) -> None:
    # Build 0x55 start frame at counter=0 with negative chamber_temp_c (-5 C = 0xFFFB)
    p55_payload = [0] * 73
    p55_payload[0] = 0x14  # menu_no low -> 20
    p55_payload[1] = 0x00  # menu_no high
    p55_payload[2] = 3     # seq_no
    p55_payload[3] = 1     # finish_setting
    p55_payload[4] = 30    # chamber_thermistor
    p55_payload[5] = 0x2C  # sprinter_max_sec = 300 (0x012C)
    p55_payload[6] = 0x01
    p55_payload[11] = 0xFB  # chamber_temp_c = -5 (int16 LE)
    p55_payload[12] = 0xFF
    p55_payload[13] = 0x07  # cook_info_flags
    p55_payload[14] = 2     # product_type
    p55_payload[15] = 1     # product_generation
    p55_payload[16] = 0x65  # su_version = 101
    p55_payload[17] = 0x00
    p55_payload[18] = 0xDF  # mu_version = 991 (0x03DF)
    p55_payload[19] = 0x03
    pkt_start = _make_76byte_packet(0, 0x55, p55_payload)

    # First 0x01 packet at counter=7 (7s after heating start), with negative temps (-20, -1, 125)
    temps_1 = [20] * 64
    temps_1[0] = (-20) & 0xFF  # 0xEC -> -20
    temps_1[1] = (-1) & 0xFF   # 0xFF -> -1
    temps_1[63] = 125
    p01_a_payload = list(temps_1) + [
        32,              # byte 66: chamber_thermistor
        (-5) & 0xFF,     # byte 67: ir_thermistor = -5
        0x80,            # byte 68-69: food_point_count = 0x0380 (896)
        0x03,
        0x41,            # byte 70
        0x14,            # byte 71: kubun=4, amount=1
        0x10,            # byte 72-73: iadc=16
        0x00,
        0x02,            # byte 74: partial_zone
    ]
    pkt_ir_1 = _make_76byte_packet(7, 0x01, p01_a_payload)

    # Non-IR known frame 0x20 in between (must be recognized in frames, ignored in 0x01 packets)
    pkt_mcu = _make_76byte_packet(250, 0x20)

    # Second 0x01 packet at counter=255
    pkt_ir_2 = _make_76byte_packet(255, 0x01, [25] * 64 + [33, 24, 0, 0, 0, 0, 0, 0, 0])

    # Third 0x01 packet wrapping around to counter=2 -> elapsed = 2 + 256 = 258s
    pkt_ir_3 = _make_76byte_packet(2, 0x01, [30] * 64 + [34, 25, 10, 0, 0, 0, 0, 0, 0])

    # 0xAA end frame: end_cook_time_sec=258 (0x0102), end_error_no=0, end_reason_code=1 (IR)
    paa_payload = [0] * 73
    paa_payload[5] = 0x02  # packet[7]
    paa_payload[6] = 0x01  # packet[8] -> 258
    paa_payload[7] = 0     # packet[9] -> error 0
    paa_payload[10] = 1    # packet[12] -> reason 1 (IR)
    pkt_end = _make_76byte_packet(3, 0xAA, paa_payload)

    # Include 3 leading junk bytes to verify auto-skip
    hex_text = _to_hex_line([pkt_start, pkt_ir_1, pkt_mcu, pkt_ir_2, pkt_ir_3, pkt_end], prefix_bytes=[0xDE, 0xAD, 0xBE])
    insp = inspect_64eye_log(hex_text)

    assert insp.source_format == "hex"
    assert insp.leading_junk_bytes == 3
    assert any(issue["type"] == "junk" and issue["length"] == 3 for issue in insp.issues)
    assert len(insp.frames) == 6
    assert len(insp.packets) == 3

    assert insp.start_info == {
        "menu_no": 20,
        "seq_no": 3,
        "finish_setting": 1,
        "chamber_thermistor": 30,
        "sprinter_max_sec": 300,
        "chamber_temp_c": -5,
        "cook_info_flags": 7,
        "product_type": 2,
        "product_generation": 1,
        "su_version": 101,
        "mu_version": 991,
    }
    assert insp.end_info is not None
    assert insp.end_info["end_reason_code"] == 1
    assert insp.end_info["end_cook_time_sec"] == 258
    assert insp.end_info["end_error_no"] == 0

    p0, p1, p2 = insp.packets
    assert p0.pixels.shape == (8, 8)
    assert p0.pixels.dtype == np.float32
    assert float(p0.pixels[0, 0]) == -20.0
    assert float(p0.pixels[0, 1]) == -1.0
    assert float(p0.pixels[7, 7]) == 125.0
    assert p0.chamber_thermistor == 32
    assert p0.ir_thermistor == -5
    assert p0.food_point_count == 896
    assert p0.end_reason_code == 1

    # Counter wraparound & non-zero-subtracted counter_elapsed_sec vs relative_elapsed_sec
    assert [p0.counter_elapsed_sec, p1.counter_elapsed_sec, p2.counter_elapsed_sec] == [7.0, 255.0, 258.0]
    assert [p0.relative_elapsed_sec, p1.relative_elapsed_sec, p2.relative_elapsed_sec] == [0.0, 248.0, 251.0]
    assert compute_packet_elapsed_seconds(hex_text) == 258.0

    # Also test binary bytes and file path input, plus time_origin="counter" vs "first_frame"
    raw_bin = bytes(pkt_start + pkt_ir_1 + pkt_ir_2 + pkt_ir_3 + pkt_end)
    bin_path = tmp_path / "synthetic.bin"
    bin_path.write_bytes(raw_bin)

    ts_counter = parse_64eye_timeseries(bin_path, exp_id="SYN_1", time_origin="counter")
    ts_rel = parse_64eye_timeseries(raw_bin, exp_id="SYN_1", time_origin="first_frame")
    assert np.allclose(ts_counter.elapsed_sec, [7.0, 255.0, 258.0])
    assert np.allclose(ts_rel.elapsed_sec, [0.0, 248.0, 251.0])
    assert ts_counter.frames.shape == (3, 8, 8)
    assert np.allclose(ts_counter.chamber_thermistor, [32.0, 33.0, 34.0])  # type: ignore[arg-type]
    assert np.allclose(ts_counter.ir_thermistor, [-5.0, 24.0, 25.0])  # type: ignore[arg-type]

    # 4-neighbor invalid pixel interpolation (matching data.js replaceInvalid64EyePixels)
    grid_with_nan = np.full((8, 8), 20.0, dtype=np.float64)
    grid_with_nan[0, 0] = float("nan")  # corner: neighbors (1,0)=10 and (0,1)=30 -> 20
    grid_with_nan[1, 0] = 10.0
    grid_with_nan[0, 1] = 30.0
    grid_with_nan[3, 4] = float("inf")  # interior: neighbors 12, 16, 20, 24 -> 18
    grid_with_nan[2, 4] = 12.0
    grid_with_nan[4, 4] = 16.0
    grid_with_nan[3, 3] = 20.0
    grid_with_nan[3, 5] = 24.0
    filled, positions = replace_invalid_64eye_pixels(grid_with_nan.reshape(-1))
    assert filled.shape == (8, 8)
    assert filled.dtype == np.float32
    assert np.isclose(filled[0, 0], 20.0)
    assert np.isclose(filled[3, 4], 18.0)
    assert positions == ["1行1列目", "4行5列目"]


def test_ir_temperature_correction_exact_js_semantics() -> None:
    # Verify JS Math.round(c * 256) internal coefficients
    assert ir_correction_internal_coefficient(0.20) == 51    # 51.2 -> 51
    assert ir_correction_internal_coefficient(0.15) == 38    # 38.4 -> 38
    assert ir_correction_internal_coefficient(0.10) == 26    # 25.6 -> 26
    assert ir_correction_internal_coefficient(0.05) == 13    # 12.8 -> 13
    assert ir_correction_internal_coefficient(-0.10) == -26  # -25.6 -> -26

    # Positive difference with positive/negative coefficients and truncation toward zero
    # coeff=0.20 -> internal=51; ir=80, therm=25 -> diff=55 -> 51*55/256 = 10.957 -> trunc=10 -> clamp=10 -> 90
    assert correct_ir_temperature_scalar(80.0, 25.0, 0.20) == 90.0
    # coeff=0.20 -> internal=51; ir=100, therm=20 -> diff=80 -> 51*80/256 = 15.9375 -> clamped to +10 -> 110
    assert correct_ir_temperature_scalar(100.0, 20.0, 0.20) == 110.0
    # coeff=-0.10 -> internal=-26; ir=60, therm=25 -> diff=35 -> -26*35/256 = -3.554 -> trunc=-3 -> 57
    assert correct_ir_temperature_scalar(60.0, 25.0, -0.10) == 57.0
    # Output clamp to [-40, 126]
    assert correct_ir_temperature_scalar(122.0, 20.0, 0.20) == 126.0
    assert correct_ir_temperature_scalar(-38.0, 25.0, 0.20) == -40.0

    # Batch 3D (T, 8, 8) must match element-by-element scalar calculation
    rng = np.random.default_rng(42)
    frames = rng.integers(-25, 125, size=(4, 8, 8)).astype(np.float32)
    therms = np.array([20.0, 25.0, 30.0, -2.0], dtype=np.float32)
    batch_corrected = correct_ir_temperature(frames, therms)
    assert batch_corrected.shape == (4, 8, 8)
    assert batch_corrected.dtype == np.float32
    for t in range(4):
        for r in range(8):
            for c in range(8):
                expected = correct_ir_temperature_scalar(
                    float(frames[t, r, c]),
                    float(therms[t]),
                    DEFAULT_IR_CORRECTION_COEFFICIENTS[r * 8 + c],
                )
                assert float(batch_corrected[t, r, c]) == expected


def test_ir64_parser_on_real_record_files() -> None:
    rice_file = REAL_DATA_ROOT / "records/20260731_再実験/20260727_冷凍ごはん_300g.json"
    ts = parse_64eye_timeseries(rice_file, exp_id="EXP_20260725_000631")
    assert ts.sensor_modality == "ir64"
    assert ts.frame_count > 50
    assert ts.frames.shape == (ts.frame_count, 8, 8)
    assert ts.frames.dtype == np.float32
    assert np.all(np.isfinite(ts.frames))
    assert np.all(np.diff(ts.elapsed_sec) >= 0)
    assert ts.elapsed_sec[0] > 0.0  # 0x01 counter starts several seconds after 0x55 start
    assert ts.start_info is not None

    # Real file with 5 trailing incomplete bytes at EOF must parse cleanly and record warning
    trailing_file = REAL_DATA_ROOT / "records/20260907_カレー/20260903_冷凍カレー500g_ピンとラップ.json"
    ts_trail = parse_64eye_timeseries(trailing_file, exp_id="EXP_TRAIL")
    assert ts_trail.frame_count > 100
    assert any("末尾のパケットが不完全です" in w for w in ts_trail.warnings)


def test_sir_json_parser_synthetic_markers_scans_and_sr_correction() -> None:
    def _make_set(key: str, scan_base: float, sr_base: float) -> dict:
        scans = [
            {"scanNum": i + 1, "position": i * 10.0, "pixels": [scan_base + i] * 64}
            for i in range(4)
        ]
        return {
            "key": key,
            "SRinput": {"rows": 8, "cols": 8, "scan_count": 4, "scans": scans},
            "SR": {"rows": 32, "cols": 32, "values": [sr_base] * 1024},
        }

    synthetic_sir = {
        "name": "synthetic_sir",
        "folder": "20260804_01_test",
        "markers": {
            "start": {"set_key": "20260804_120002_500", "set_index": 1},
            "end": {"set_key": "20260804_120007_000", "set_index": 3},
        },
        "sets": [
            _make_set("20260804_120000_000", 10.0, 15.0),  # before start marker
            _make_set("20260804_120002_500", 20.0, 60.0),  # start_idx = 1 -> t = 0.0s
            _make_set("20260804_120004_750", 30.0, 70.0),  # idx = 2 -> t = 2.25s
            _make_set("20260804_120007_000", 40.0, 80.0),  # end_idx = 3 -> t = 4.5s
            _make_set("20260804_120010_000", 50.0, 90.0),  # after end marker
        ],
    }

    parsed = parse_sir_json(synthetic_sir, scan_mode="mean")
    assert parsed.start_index == 1
    assert parsed.end_index == 3
    assert len(parsed.active_sets) == 3
    assert np.allclose([s.elapsed_sec for s in parsed.active_sets], [0.0, 2.25, 4.5])
    # Mean of [20, 21, 22, 23] is 21.5
    assert parsed.active_sets[0].sr_input_frame is not None
    assert np.allclose(parsed.active_sets[0].sr_input_frame, 21.5)

    # Single scan mode ("scan3" -> scanNum 3 -> 20 + 2 = 22.0)
    ts_si = parse_sir_timeseries(synthetic_sir, exp_id="SIR_SYN", modality="ir64", scan_mode="scan3")
    assert ts_si.frames.shape == (3, 8, 8)
    assert np.allclose(ts_si.frames[0], 22.0)

    # SR 32x32 extraction & block-scaled IR correction (sir_thermistor_level=28)
    ts_sr_raw = parse_sir_timeseries(synthetic_sir, exp_id="SIR_SYN", modality="sr32", apply_ir_correction=False)
    ts_sr_corr = parse_sir_timeseries(synthetic_sir, exp_id="SIR_SYN", modality="sr32", apply_ir_correction=True)
    assert ts_sr_raw.frames.shape == (3, 32, 32)
    assert ts_sr_corr.frames.shape == (3, 32, 32)

    # Top-left 4x4 block uses coeff[0,0]=0.00 -> unchanged (60.0)
    assert np.allclose(ts_sr_corr.frames[0, 0:4, 0:4], 60.0)
    # Row 4..7, Col 0..3 maps to coeff[1,0]=0.20 (internal=51): 60 + trunc(51*(60-28)/256)=60+6=66.0
    assert np.allclose(ts_sr_corr.frames[0, 4:8, 0:4], 66.0)
    # Last 4 columns map to coeff[*,7]=-0.10 (internal=-26): 60 + trunc(-26*(60-28)/256)=60-3=57.0
    assert np.allclose(ts_sr_corr.frames[0, :, 28:32], 57.0)
    assert np.allclose(apply_ir_correction_sr(ts_sr_raw.frames), ts_sr_corr.frames)


def test_sir_json_parser_on_real_standalone_and_embedded_files() -> None:
    standalone_file = REAL_DATA_ROOT / "SIR_json/20260805_調理ソフト実験/20260804_01_ごはん150g.json"
    ts_sr = parse_sir_timeseries(standalone_file, exp_id="SIR_RICE", modality="sr32")
    ts_ir = parse_sir_timeseries(standalone_file, exp_id="SIR_RICE", modality="ir64")
    assert ts_sr.frames.shape == (16, 32, 32)
    assert ts_ir.frames.shape == (16, 8, 8)
    assert ts_sr.elapsed_sec[0] == 0.0
    assert ts_sr.duration_sec > 30.0
    assert np.all(np.diff(ts_sr.elapsed_sec) >= 0)

    embedded_record = REAL_DATA_ROOT / "records/20260907_カレー/20260914_SIR_冷凍カレー500g_おしつけラップ.json"
    ts_emb = parse_sir_timeseries(embedded_record, exp_id="EXP_20260914_183809", modality="sr32")
    assert ts_emb.frames.shape == (191, 32, 32)
    assert ts_emb.duration_sec > 400.0


def test_catalog_sync_real_data_nondestructive_overrides_and_loading(tmp_path: Path) -> None:
    # Snapshot mtimes and sha256 of files in REAL_DATA_ROOT to verify strict non-destructiveness
    tracked_files = sorted(REAL_DATA_ROOT.rglob("*.json"))
    before_hashes = {
        p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in tracked_files
    }

    db_path = tmp_path / "catalog.sqlite3"
    db = CatalogDB(db_path)
    summary = sync_catalog(REAL_DATA_ROOT, db)

    # Verify source directory was never modified or written to
    after_files = sorted(REAL_DATA_ROOT.rglob("*.json"))
    assert after_files == tracked_files
    for p in after_files:
        assert (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) == before_hashes[p]

    # Verify exact ingestion counts: 135 experiment records (_basic_conditions.json skipped) + 11 standalone SIR JSONs
    assert summary.records_count == 135
    assert summary.standalone_sir_count == 11
    assert summary.total_ingested == 146
    assert summary.duplicate_sir_count == 8
    assert summary.included_count == 113
    assert summary.excluded_count == 33

    # Verify exclusion reasons
    assert summary.exclusion_reason_counts[EXCLUSION_DUPLICATE_SIR] == 8
    assert summary.exclusion_reason_counts[EXCLUSION_MULTI_FOOD] == 17
    assert summary.exclusion_reason_counts[EXCLUSION_NG_TEST_OLD] == 6
    assert summary.exclusion_reason_counts[EXCLUSION_EMPTY_FRAMES] == 1
    assert summary.exclusion_reason_counts[EXCLUSION_MISSING_LABEL] == 1

    # Verify single-food normalized counts
    assert summary.food_counts["ごはん"] == 63
    assert summary.food_counts["和惣菜"] == 22
    assert summary.food_counts["ミートボール"] == 19
    assert summary.food_counts["カレー"] == 7
    assert summary.food_counts["シュウマイ"] == 1
    assert summary.food_counts["肉じゃが"] == 1

    # Manual-heating UBS10D SIR experiment MUST NOT be auto-excluded
    manual_sir = db.get_experiment("EXP_20260914_183809")
    assert manual_sir is not None
    assert manual_sir.menu_id == "手動あたため"
    assert manual_sir.effective_is_included is True
    assert manual_sir.effective_food_label == "カレー"
    assert manual_sir.effective_state_label == "冷凍"
    assert manual_sir.has_sr32 is True
    assert manual_sir.has_ir64 is True

    # Verify SQLite DB remains lightweight (no _imageData base64 blobs stored in DB)
    assert db_path.stat().st_size < 1_000_000
    rice_exp = db.get_experiment("EXP_20260725_000631")
    assert rice_exp is not None
    assert len(rice_exp.available_images) > 0
    img = get_experiment_image(db, "EXP_20260725_000631", "pre_food_normal_0")
    assert img is not None
    assert img.mime_type == "image/jpeg"
    assert img.data_bytes.startswith(b"\xff\xd8")  # JPEG SOI marker

    # Verify load_experiment_timeseries for both 64-eye and SIR (sr32 + ir64)
    ts_64 = load_experiment_timeseries(db, "EXP_20260725_000631", modality="ir64")
    assert ts_64.frames.ndim == 3 and ts_64.frames.shape[1:] == (8, 8)
    with pytest.raises(ValueError, match="no sr32 data"):
        load_experiment_timeseries(db, "EXP_20260725_000631", modality="sr32")

    ts_sir_32 = load_experiment_timeseries(db, "EXP_20260914_183809", modality="sr32")
    ts_sir_64 = load_experiment_timeseries(db, "EXP_20260914_183809", modality="ir64")
    assert ts_sir_32.frames.shape == (191, 32, 32)
    assert ts_sir_64.frames.shape == (191, 8, 8)

    # Test non-destructive manual overrides + annotation_history across a second sync_catalog run
    unlabeled_sir = [
        e for e in db.list_experiments(source_kind="sir_json") if e.auto_exclusion_reason == EXCLUSION_MISSING_LABEL
    ][0]
    updated_unlabeled = db.update_experiment_annotation(
        unlabeled_sir.exp_id,
        override_food_label="飲み物",
        override_state_label="冷蔵",
        curator_notes="実験ノート確認により牛乳と判明",
        reason="記録照合によるラベル付与",
    )
    assert updated_unlabeled.effective_food_label == "飲み物"
    assert updated_unlabeled.effective_state_label == "冷蔵"
    assert updated_unlabeled.effective_is_included is True

    # Exclude an included record manually
    excluded_rice = db.update_experiment_annotation(
        "EXP_20260725_000631",
        override_is_included=False,
        override_exclusion_reason="センサー位置テストのため除外",
        reason="キュレーション除外",
    )
    assert excluded_rice.effective_is_included is False
    assert excluded_rice.effective_exclusion_reason == "センサー位置テストのため除外"

    # Re-run sync_catalog: overrides MUST persist untouched!
    summary_after = sync_catalog(REAL_DATA_ROOT, db)
    assert summary_after.food_counts.get("飲み物") == 1
    assert summary_after.food_counts["ごはん"] == 62  # 63 - 1 manually excluded rice

    reloaded_unlabeled = db.get_experiment(unlabeled_sir.exp_id)
    assert reloaded_unlabeled is not None
    assert reloaded_unlabeled.effective_food_label == "飲み物"
    assert reloaded_unlabeled.effective_state_label == "冷蔵"
    assert reloaded_unlabeled.effective_is_included is True
    assert reloaded_unlabeled.curator_notes == "実験ノート確認により牛乳と判明"

    history = db.get_annotation_history(unlabeled_sir.exp_id)
    assert len(history) == 3
    assert {h.field_changed for h in history} == {"override_food_label", "override_state_label", "curator_notes"}
    assert all(h.reason == "記録照合によるラベル付与" for h in history)
