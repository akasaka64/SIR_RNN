"""SIR_Visu_SIRData-compatible 64-eye 76-byte packet log parser and IR temperature correction."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sir_rnn.storage.models import ExperimentTimeSeries

IR64_PACKET_SIZE: int = 76
IR64_TERMINATOR_BYTE: int = 0x0A
IR64_LOG_FRAME_TYPES: frozenset[int] = frozenset({0x01, 0x02, 0x03, 0x04, 0x05, 0x20, 0x55, 0x81, 0xAA})
VALID_FOOD_KUBUN_CODES: frozenset[int] = frozenset({0, 1, 2, 4, 8, 12})

END_REASON_LABELS: dict[int, str] = {
    0: "該当なし",
    1: "IR",
    2: "蒸気",
    3: "時間リミット",
    4: "サーミスタ少量",
    5: "飲み物突沸",
}

DEFAULT_IR_CORRECTION_COEFFICIENTS: tuple[float, ...] = (
    0.00, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.20, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.20, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.20, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.20, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.20, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.20, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
    0.00, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, -0.10,
)

_HEX_TOKEN_RE = re.compile(r"[0-9a-fA-F]{2}")
_HEX_TEXT_RE = re.compile(r"^[\s0-9a-fA-F]+$")


@dataclass
class Ir64FrameHeader:
    """Summary of any recognized 76-byte packet frame in a 64-eye log."""

    counter: int
    frame_no: int
    offset: int
    is_automatic_ir: bool
    end_reason_code: int | None = None


@dataclass
class Ir64Packet:
    """Parsed 0x01 automatic IR temperature packet (8x8 grid + metadata + counter timing)."""

    counter: int
    frame_no: int
    pixels: np.ndarray  # shape (8, 8) float32
    invalid_positions: list[str]
    chamber_thermistor: int
    ir_thermistor: int
    food_point_count: int
    normal_detection_code: int
    counter_elapsed_sec: float = 0.0
    relative_elapsed_sec: float = 0.0
    end_reason_code: int | None = None
    start_info: dict[str, Any] | None = None
    end_info: dict[str, Any] | None = None
    logged_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Ir64LogInspection:
    """Full inspection result matching SIR_Visu_SIRData inspect64EyeLog."""

    packets: list[Ir64Packet]
    frames: list[Ir64FrameHeader]
    leading_junk_bytes: int
    errors: list[str]
    issues: list[dict[str, Any]]
    raw: list[int]
    source_format: Literal["hex", "binary"]
    start_info: dict[str, Any] | None = None
    end_info: dict[str, Any] | None = None


def _js_math_round(value: float) -> int:
    """Match ECMAScript Math.round(x) semantics exactly (ties round toward +Infinity)."""
    fl = math.floor(value)
    return fl + 1 if (value - fl) >= 0.5 else fl


def _signed_int8(byte_val: int) -> int:
    return byte_val - 256 if byte_val > 127 else byte_val


def ir_correction_internal_coefficient(coefficient: float) -> int:
    """Match data.js irCorrectionInternalCoefficient: Math.round(Number(c) * 256)."""
    return _js_math_round(float(coefficient) * 256.0)


def calculate_ir_correction(ir_temp: float, ir_thermistor: float, coefficient: float) -> float:
    """Match data.js calculateIrCorrection (untruncated floating-point correction)."""
    internal = ir_correction_internal_coefficient(coefficient)
    return internal * (float(ir_temp) - float(ir_thermistor)) / 256.0


def correct_ir_temperature_scalar(ir_temp: float, ir_thermistor: float, coefficient: float) -> float:
    """Match data.js correctIrTemperature for a single pixel."""
    if not math.isfinite(ir_temp):
        return float(ir_temp)
    internal = ir_correction_internal_coefficient(coefficient)
    diff = float(ir_temp) - float(ir_thermistor)
    trunc_val = math.trunc(internal * diff / 256.0)
    correction = max(-10, min(10, trunc_val))
    return float(max(-40.0, min(126.0, float(ir_temp) + correction)))


def correct_ir_temperature(
    pixels_8x8: np.ndarray | Sequence[float],
    ir_thermistor: float | np.ndarray | Sequence[float],
    coefficients: Sequence[float] | np.ndarray = DEFAULT_IR_CORRECTION_COEFFICIENTS,
) -> np.ndarray:
    """Apply product-identical IR thermistor temperature correction to (8, 8), (64,), or (T, 8, 8) arrays."""
    arr = np.asarray(pixels_8x8, dtype=np.float64)
    orig_shape = arr.shape

    coeffs_arr = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if coeffs_arr.size != 64:
        raise ValueError(f"IR correction coefficients must have 64 values, got {coeffs_arr.size}")
    internal = np.array([_js_math_round(float(c) * 256.0) for c in coeffs_arr], dtype=np.float64)

    if arr.ndim == 1:
        if arr.size != 64:
            raise ValueError(f"1D pixels array must have 64 elements, got {arr.size}")
        coeff_view = internal
        therm_arr = np.asarray(ir_thermistor, dtype=np.float64)
        if therm_arr.ndim != 0:
            raise ValueError("Scalar ir_thermistor expected for single 1D frame")
        diff = arr - float(therm_arr)
    elif arr.ndim == 2:
        if arr.shape != (8, 8):
            raise ValueError(f"2D pixels array must have shape (8, 8), got {arr.shape}")
        coeff_view = internal.reshape(8, 8)
        therm_arr = np.asarray(ir_thermistor, dtype=np.float64)
        if therm_arr.ndim != 0:
            raise ValueError("Scalar ir_thermistor expected for single (8, 8) frame")
        diff = arr - float(therm_arr)
    elif arr.ndim == 3:
        if arr.shape[1:] != (8, 8):
            raise ValueError(f"3D pixels array must have shape (T, 8, 8), got {arr.shape}")
        coeff_view = internal.reshape(1, 8, 8)
        therm_arr = np.asarray(ir_thermistor, dtype=np.float64)
        if therm_arr.ndim == 0:
            diff = arr - float(therm_arr)
        else:
            therm_vec = therm_arr.reshape(-1)
            if therm_vec.shape[0] != arr.shape[0]:
                raise ValueError(
                    f"ir_thermistor length ({therm_vec.shape[0]}) must match frame count ({arr.shape[0]})"
                )
            diff = arr - therm_vec[:, None, None]
    else:
        raise ValueError(f"Unsupported pixels shape: {orig_shape}")

    finite_mask = np.isfinite(arr)
    safe_diff = np.where(finite_mask, diff, 0.0)
    corr = np.clip(np.trunc(coeff_view * safe_diff / 256.0), -10.0, 10.0)
    corrected = np.clip(arr + corr, -40.0, 126.0)
    out = np.where(finite_mask, corrected, arr).astype(np.float32)
    return out.reshape(orig_shape)


def replace_invalid_64eye_pixels(
    pixels: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Replace non-finite 8x8 pixels using the mean of valid 4-neighbors (matching data.js)."""
    flat = np.asarray(pixels, dtype=np.float64).reshape(-1)
    if flat.size != 64:
        raise ValueError(f"Expected 64 pixels for 64-eye frame, got {flat.size}")

    result = flat.copy()
    replaced_positions: list[str] = []

    if not np.all(np.isfinite(flat)):
        for index in range(64):
            if math.isfinite(float(result[index])):
                continue
            row = index // 8
            col = index % 8
            neighbors: list[float] = []
            for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if 0 <= r < 8 and 0 <= c < 8:
                    val = float(flat[r * 8 + c])
                    if math.isfinite(val):
                        neighbors.append(val)
            if neighbors:
                result[index] = sum(neighbors) / len(neighbors)
                replaced_positions.append(f"{row + 1}行{col + 1}列目")

    return result.reshape(8, 8).astype(np.float32), replaced_positions


def _extract_raw_bytes_and_format(
    source: str | bytes | bytearray | memoryview | Path,
) -> tuple[list[int], Literal["hex", "binary"]]:
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"64-eye log file not found: {source}")
        raw_bytes = source.read_bytes()
        if source.suffix.lower() == ".json":
            obj = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(obj, dict) and "logRawData" in obj:
                return _decode_str_source(str(obj.get("logRawData") or ""))
        return _decode_bytes_source(raw_bytes)

    if isinstance(source, (bytes, bytearray, memoryview)):
        return _decode_bytes_source(bytes(source))

    if isinstance(source, str):
        # Check if string is an existing file path (or looks like a path to a missing .log/.json/.bin file)
        stripped = source.strip()
        if stripped and "\n" not in stripped and "\r" not in stripped and len(stripped) <= 4096:
            if not _HEX_TEXT_RE.fullmatch(stripped):
                candidate = Path(stripped)
                if candidate.is_file():
                    return _extract_raw_bytes_and_format(candidate)
                if candidate.suffix.lower() in {".log", ".bin", ".hex", ".json"} and ("/" in stripped or "\\" in stripped):
                    raise FileNotFoundError(f"64-eye log file not found: {stripped}")
        return _decode_str_source(source)

    raise TypeError(f"Unsupported 64-eye log source type: {type(source)!r}")


def _decode_str_source(text: str) -> tuple[list[int], Literal["hex", "binary"]]:
    if not text:
        return [], "hex"
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "logRawData" in obj:
                text = str(obj.get("logRawData") or "")
        except json.JSONDecodeError:
            pass
    if not text:
        return [], "hex"
    hex_tokens = _HEX_TOKEN_RE.findall(text)
    if _HEX_TEXT_RE.fullmatch(text) and hex_tokens:
        return [int(tok, 16) for tok in hex_tokens], "hex"
    return _decode_bytes_source(text.encode("utf-8"))


def _decode_bytes_source(data: bytes) -> tuple[list[int], Literal["hex", "binary"]]:
    if not data:
        return [], "binary"
    text = data.decode("utf-8", errors="replace")
    hex_tokens = _HEX_TOKEN_RE.findall(text)
    is_hex_text = (
        bool(_HEX_TEXT_RE.fullmatch(text))
        and bool(hex_tokens)
        and (len(hex_tokens) * 3 <= len(text) + 4)
    )
    if is_hex_text:
        return [int(tok, 16) for tok in hex_tokens], "hex"
    return list(data), "binary"


def _parse_start_frame_0x55(packet: Sequence[int]) -> dict[str, Any]:
    raw_chamber_temp = packet[13] | (packet[14] << 8)
    chamber_temp_c = raw_chamber_temp - 0x10000 if raw_chamber_temp > 0x7FFF else raw_chamber_temp
    return {
        "menu_no": packet[2] | (packet[3] << 8),
        "seq_no": packet[4],
        "finish_setting": packet[5],
        "chamber_thermistor": packet[6],
        "sprinter_max_sec": packet[7] | (packet[8] << 8),
        "chamber_temp_c": chamber_temp_c,
        "cook_info_flags": packet[15],
        "product_type": packet[16],
        "product_generation": packet[17],
        "su_version": packet[18] | (packet[19] << 8),
        "mu_version": packet[20] | (packet[21] << 8),
    }


def _parse_end_frame_0xaa(packet: Sequence[int]) -> dict[str, Any]:
    reason_code = packet[12]
    return {
        "end_reason_code": reason_code,
        "end_reason_label": END_REASON_LABELS.get(reason_code, "不明"),
        "end_cook_time_sec": packet[7] | (packet[8] << 8),
        "end_error_no": packet[9],
    }


def inspect_64eye_log(source: str | bytes | bytearray | memoryview | Path) -> Ir64LogInspection:
    """Inspect a 64-eye 76-byte packet log with exact SIR_Visu_SIRData inspect64EyeLog compatibility."""
    raw, source_format = _extract_raw_bytes_and_format(source)
    if not raw:
        return Ir64LogInspection(
            packets=[],
            frames=[],
            leading_junk_bytes=0,
            errors=["ログが空です"],
            issues=[],
            raw=raw,
            source_format=source_format,
        )

    def is_packet_at(offset: int) -> bool:
        return (
            offset + 75 < len(raw)
            and raw[offset + 75] == IR64_TERMINATOR_BYTE
            and raw[offset + 1] in IR64_LOG_FRAME_TYPES
        )

    first_offset = 0
    starts_with_malformed_packet = len(raw) >= IR64_PACKET_SIZE and (
        (raw[75] != IR64_TERMINATOR_BYTE)
        if (raw[1] in IR64_LOG_FRAME_TYPES)
        else (raw[75] == IR64_TERMINATOR_BYTE)
    )
    if not starts_with_malformed_packet:
        while first_offset + IR64_PACKET_SIZE <= len(raw) and not is_packet_at(first_offset):
            first_offset += 1

    first_terminator_offset = -1
    for offset in range(0, len(raw) - 75):
        if raw[offset + 75] == IR64_TERMINATOR_BYTE and (
            raw[offset + 1] in IR64_LOG_FRAME_TYPES or (offset == 0 and starts_with_malformed_packet)
        ):
            first_terminator_offset = offset
            break

    if 0 <= first_terminator_offset < first_offset:
        first_offset = first_terminator_offset
    if first_offset + IR64_PACKET_SIZE > len(raw):
        if starts_with_malformed_packet:
            first_offset = 0
        elif first_terminator_offset >= 0:
            first_offset = first_terminator_offset

    if first_offset + IR64_PACKET_SIZE > len(raw):
        return Ir64LogInspection(
            packets=[],
            frames=[],
            leading_junk_bytes=0,
            errors=["有効な64眼パケットがありません（76バイト形式、既知のフレーム種別、終端0x0Aを確認）"],
            issues=[{"start": 0, "length": len(raw), "type": "ng", "message": "有効な64眼パケットがありません"}],
            raw=raw,
            source_format=source_format,
        )

    packets: list[Ir64Packet] = []
    frames: list[Ir64FrameHeader] = []
    errors: list[str] = []
    issues: list[dict[str, Any]] = (
        [{"start": 0, "length": first_offset, "type": "junk", "message": "先頭のゴミデータ（自動スキップ）"}]
        if first_offset > 0
        else []
    )

    pending_automatic_packets: list[Ir64Packet] = []
    current_start_info: dict[str, Any] | None = None
    first_start_info: dict[str, Any] | None = None
    last_end_info: dict[str, Any] | None = None

    for offset in range(first_offset, len(raw), IR64_PACKET_SIZE):
        if offset + IR64_PACKET_SIZE > len(raw):
            rem_len = len(raw) - offset
            message = f"末尾のパケットが不完全です（{rem_len}/76バイト）"
            errors.append(message)
            issues.append({"start": offset, "length": rem_len, "type": "ng", "message": message})
            break

        packet = raw[offset : offset + IR64_PACKET_SIZE]
        if packet[75] != IR64_TERMINATOR_BYTE:
            message = f"{offset + 75}バイト目のパケット終端が0x0Aではありません"
            errors.append(message)
            issues.append({"start": offset + 75, "length": 1, "type": "ng", "message": message})

        frame_no = packet[1]
        if frame_no not in IR64_LOG_FRAME_TYPES:
            hex_val = f"0x{frame_no:02X}"
            message = f"{offset + 1}バイト目（パケット第2バイト）の値{frame_no}（{hex_val}）は未定義のフレーム種別です"
            errors.append(message)
            issues.append({"start": offset + 1, "length": 1, "type": "ng", "message": message})
            continue

        end_info = _parse_end_frame_0xaa(packet) if frame_no == 0xAA else None
        end_reason_code = end_info["end_reason_code"] if end_info is not None else None
        frames.append(
            Ir64FrameHeader(
                counter=packet[0],
                frame_no=frame_no,
                offset=offset,
                is_automatic_ir=(frame_no == 0x01),
                end_reason_code=end_reason_code,
            )
        )

        if frame_no != 0x01:
            if frame_no == 0xAA and end_info is not None:
                last_end_info = dict(end_info)
                for auto_pkt in pending_automatic_packets:
                    auto_pkt.end_reason_code = end_info["end_reason_code"]
                    auto_pkt.end_info = dict(end_info)
                    auto_pkt.logged_info["end_cook_time_sec"] = end_info["end_cook_time_sec"]
                    auto_pkt.logged_info["end_error_no"] = end_info["end_error_no"]
                pending_automatic_packets = []
                current_start_info = None
            elif frame_no == 0x55:
                pending_automatic_packets = []
                current_start_info = _parse_start_frame_0x55(packet)
                if first_start_info is None:
                    first_start_info = dict(current_start_info)
            elif frame_no in {0x02, 0x03, 0x04, 0x05}:
                pending_automatic_packets = []
                current_start_info = None
            continue

        signed_temps = [_signed_int8(val) for val in packet[2:66]]
        filled_pixels, replaced_positions = replace_invalid_64eye_pixels(signed_temps)
        food_point_count = packet[68] | (packet[69] << 8)
        normal_detection_code = (packet[70] >> 6) & 0x03
        raw_kubun = packet[71] & 0x0F
        valid_kubun = raw_kubun in VALID_FOOD_KUBUN_CODES

        start_snapshot = dict(current_start_info) if current_start_info is not None else None
        auto_packet = Ir64Packet(
            counter=packet[0],
            frame_no=frame_no,
            pixels=filled_pixels,
            invalid_positions=replaced_positions,
            chamber_thermistor=packet[66],
            ir_thermistor=_signed_int8(packet[67]),
            food_point_count=food_point_count,
            normal_detection_code=normal_detection_code,
            end_reason_code=None,
            start_info=start_snapshot,
            end_info=None,
            logged_info={
                "food_kind_code": packet[70] & 0x0F,
                "econavi_state": (packet[70] >> 4) & 0x03,
                "detection_code": normal_detection_code,
                "food_kubun_code": raw_kubun if valid_kubun else None,
                "amount_code": ((packet[71] >> 4) & 0x03) if valid_kubun else 0,
                "iadc_count": packet[72] | (packet[73] << 8),
                "partial_zone": packet[74],
                "start_info": start_snapshot,
                "end_cook_time_sec": None,
                "end_error_no": None,
            },
        )
        packets.append(auto_packet)
        pending_automatic_packets.append(auto_packet)

    # Populate counter_elapsed_sec (with +256 wraparound, NOT zero-subtracted) and relative_elapsed_sec
    if packets:
        wrap_offset = 0
        prev_counter: int | None = None
        for pkt in packets:
            if prev_counter is not None and pkt.counter < prev_counter:
                wrap_offset += 256
            prev_counter = pkt.counter
            pkt.counter_elapsed_sec = float(pkt.counter + wrap_offset)

        first_0x01_elapsed = packets[0].counter_elapsed_sec
        for pkt in packets:
            pkt.relative_elapsed_sec = float(pkt.counter_elapsed_sec - first_0x01_elapsed)

    if not frames and not errors:
        message = "有効な64眼フレームがありません"
        errors.append(message)
        issues.append({"start": first_offset, "length": len(raw) - first_offset, "type": "ng", "message": message})

    return Ir64LogInspection(
        packets=packets,
        frames=frames,
        leading_junk_bytes=first_offset,
        errors=errors,
        issues=issues,
        raw=raw,
        source_format=source_format,
        start_info=first_start_info,
        end_info=last_end_info,
    )


def parse_64eye_log(source: str | bytes | bytearray | memoryview | Path) -> list[Ir64Packet]:
    """Return parsed 0x01 automatic IR packets from a 64-eye log."""
    return inspect_64eye_log(source).packets


def compute_packet_elapsed_seconds(
    source: str | bytes | bytearray | memoryview | Path | Sequence[Ir64Packet],
) -> float | None:
    """Match experiment.js _expComputePacketElapsedSeconds (final counter_elapsed_sec with wraparound)."""
    if isinstance(source, (str, bytes, bytearray, memoryview, Path)):
        packets = parse_64eye_log(source)
    else:
        packets = list(source)
    if not packets:
        return None
    return float(packets[-1].counter_elapsed_sec)


def parse_64eye_timeseries(
    source: str | bytes | bytearray | memoryview | Path,
    *,
    exp_id: str = "",
    time_origin: Literal["counter", "first_frame"] = "counter",
    apply_ir_correction: bool = False,
    coefficients: Sequence[float] | np.ndarray = DEFAULT_IR_CORRECTION_COEFFICIENTS,
) -> ExperimentTimeSeries:
    """Parse a 64-eye 76-byte log into a standardized ExperimentTimeSeries."""
    if time_origin not in {"counter", "first_frame"}:
        raise ValueError(f"time_origin must be 'counter' or 'first_frame', got {time_origin!r}")

    inspection = inspect_64eye_log(source)
    warnings: list[str] = []

    if inspection.leading_junk_bytes > 0:
        warnings.append(f"先頭のゴミデータ {inspection.leading_junk_bytes} バイトを自動スキップしました")
    for err in inspection.errors:
        warnings.append(err)

    packets = inspection.packets
    if not packets:
        return ExperimentTimeSeries(
            exp_id=exp_id,
            sensor_modality="ir64",
            elapsed_sec=np.zeros((0,), dtype=np.float32),
            frames=np.zeros((0, 8, 8), dtype=np.float32),
            chamber_thermistor=np.zeros((0,), dtype=np.float32),
            ir_thermistor=np.zeros((0,), dtype=np.float32),
            start_info=inspection.start_info,
            end_info=inspection.end_info,
            warnings=warnings,
        )

    total_replaced = sum(len(pkt.invalid_positions) for pkt in packets)
    if total_replaced > 0:
        warnings.append(f"無効画素を4近傍補間しました（計{total_replaced}箇所）")

    raw_elapsed = np.array(
        [pkt.counter_elapsed_sec if time_origin == "counter" else pkt.relative_elapsed_sec for pkt in packets],
        dtype=np.float32,
    )
    if raw_elapsed.size > 1 and bool(np.any(np.diff(raw_elapsed) < 0)):
        warnings.append("タイムスタンプの逆転（非単調増加）を検出し単調非減少に補正しました")
        raw_elapsed = np.maximum.accumulate(raw_elapsed)

    frames = np.stack([pkt.pixels for pkt in packets], axis=0).astype(np.float32)
    chamber_therm = np.array([pkt.chamber_thermistor for pkt in packets], dtype=np.float32)
    ir_therm = np.array([pkt.ir_thermistor for pkt in packets], dtype=np.float32)

    if apply_ir_correction:
        frames = correct_ir_temperature(frames, ir_therm, coefficients=coefficients)

    return ExperimentTimeSeries(
        exp_id=exp_id,
        sensor_modality="ir64",
        elapsed_sec=raw_elapsed,
        frames=frames,
        chamber_thermistor=chamber_therm,
        ir_thermistor=ir_therm,
        start_info=inspection.start_info,
        end_info=inspection.end_info,
        warnings=warnings,
    )
