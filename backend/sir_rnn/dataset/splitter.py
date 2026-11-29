"""Experiment-level stratified Train/Val/Test splitter preventing intra-experiment time leakage."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from sir_rnn.storage.models import ExperimentRecord

VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
UNSET_LABEL: str = "未設定"


@dataclass
class SplitResult:
    """Result of experiment-level stratified splitting."""

    splits: dict[str, list[str]]
    exp_to_split: dict[str, str]
    class_split_counts: dict[str, dict[str, int]]
    state_split_counts: dict[str, dict[str, int]]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "splits": {k: list(v) for k, v in self.splits.items()},
            "exp_to_split": dict(self.exp_to_split),
            "class_split_counts": {k: dict(v) for k, v in self.class_split_counts.items()},
            "state_split_counts": {k: dict(v) for k, v in self.state_split_counts.items()},
            "warnings": list(self.warnings),
        }


def _compute_class_split_quotas(
    n_unpinned: int,
    r_train: float,
    r_val: float,
    r_test: float,
    food_label: str,
    warnings: list[str],
) -> dict[str, int]:
    """Compute exact (train, val, test) counts for n_unpinned records in a single food class."""
    quotas = {"train": 0, "val": 0, "test": 0}
    if n_unpinned <= 0:
        return quotas

    ratios = {"train": r_train, "val": r_val, "test": r_test}
    active_splits = [s for s in VALID_SPLITS if ratios[s] > 0.0]

    if n_unpinned == 1:
        chosen = "train" if r_train > 0.0 else active_splits[0]
        quotas[chosen] = 1
        warnings.append(
            f"食品クラス '{food_label}' の未固定データが 1 件のみのため、{chosen} にのみ割り当てました（他分割は 0 件）。"
        )
        return quotas

    if n_unpinned == 2:
        if r_train > 0.0 and r_val > 0.0:
            quotas["train"] = 1
            quotas["val"] = 1
            warnings.append(
                f"食品クラス '{food_label}' の未固定データが 2 件のため、train に 1 件・val に 1 件を割り当てました（test は 0 件）。"
            )
        elif r_train > 0.0 and r_test > 0.0:
            quotas["train"] = 1
            quotas["test"] = 1
            warnings.append(
                f"食品クラス '{food_label}' の未固定データが 2 件（val_ratio=0）のため、train に 1 件・test に 1 件を割り当てました。"
            )
        elif len(active_splits) == 1:
            quotas[active_splits[0]] = 2
            warnings.append(
                f"食品クラス '{food_label}' の未固定データ 2 件をすべて {active_splits[0]} に割り当てました。"
            )
        else:
            quotas[active_splits[0]] = 1
            quotas[active_splits[1]] = 1
            warnings.append(
                f"食品クラス '{food_label}' の未固定データが 2 件のため、{active_splits[0]} と {active_splits[1]} に 1 件ずつ割り当てました。"
            )
        return quotas

    # n_unpinned >= 3
    raw = {s: n_unpinned * ratios[s] for s in VALID_SPLITS}
    for s in VALID_SPLITS:
        if ratios[s] > 0.0:
            quotas[s] = max(1, int(math.floor(raw[s])))
        else:
            quotas[s] = 0

    # Reduce if floor-clamping exceeded n_unpinned (e.g. N=3 with 0.7/0.15/0.15 -> 2+1+1=4 -> 1+1+1=3)
    while sum(quotas.values()) > n_unpinned:
        reducible = [s for s in VALID_SPLITS if quotas[s] > 1]
        if not reducible:
            break
        victim = max(reducible, key=lambda s: (quotas[s] - raw[s], -VALID_SPLITS.index(s)))
        quotas[victim] -= 1

    # Distribute remaining samples by largest remainder
    priority = {"train": 3, "val": 2, "test": 1}
    while sum(quotas.values()) < n_unpinned:
        recipient = max(active_splits, key=lambda s: (raw[s] - quotas[s], priority[s]))
        quotas[recipient] += 1

    return quotas


def _build_interleaved_slot_schedule(quotas: dict[str, int]) -> list[str]:
    """Generate an evenly spaced sequence of split labels matching `quotas` so state strata spread evenly."""
    total = sum(quotas.values())
    if total <= 0:
        return []

    placed = {"train": 0, "val": 0, "test": 0}
    # Favor rare splits on exact ties so val/test slots sit inside smaller state strata as well
    tie_order = {"val": 3, "test": 2, "train": 1}
    schedule: list[str] = []

    for step in range(total):
        candidates = [s for s in VALID_SPLITS if placed[s] < quotas[s]]
        chosen = max(
            candidates,
            key=lambda s: (((step + 1) * quotas[s]) / total - placed[s], tie_order[s]),
        )
        schedule.append(chosen)
        placed[chosen] += 1

    return schedule


def split_experiments_stratified(
    records: list[ExperimentRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    manual_assignments: dict[str, str] | None = None,
) -> SplitResult:
    """Split experiments strictly by `exp_id`, stratified by food label and interleaved by state label."""
    if train_ratio < 0.0 or val_ratio < 0.0 or test_ratio < 0.0:
        raise ValueError("Split ratios must be non-negative")
    ratio_sum = float(train_ratio + val_ratio + test_ratio)
    if ratio_sum <= 0.0 or not math.isfinite(ratio_sum):
        raise ValueError("Sum of split ratios must be positive and finite")

    r_train = float(train_ratio) / ratio_sum
    r_val = float(val_ratio) / ratio_sum
    r_test = float(test_ratio) / ratio_sum

    seen_ids: set[str] = set()
    for rec in records:
        if not rec.exp_id:
            raise ValueError("ExperimentRecord exp_id must not be empty")
        if rec.exp_id in seen_ids:
            raise ValueError(f"Duplicate exp_id in records: {rec.exp_id!r}")
        seen_ids.add(rec.exp_id)

    pinned: dict[str, str] = {}
    if manual_assignments:
        for exp_id, split_name in manual_assignments.items():
            if split_name not in VALID_SPLITS:
                raise ValueError(
                    f"Invalid split {split_name!r} for exp_id {exp_id!r}; expected one of {VALID_SPLITS}"
                )
            if exp_id not in seen_ids:
                raise ValueError(f"Unknown exp_id in manual_assignments: {exp_id!r}")
            pinned[exp_id] = split_name

    rng = random.Random(seed)
    warnings: list[str] = []
    exp_to_split: dict[str, str] = dict(pinned)

    # Sort deterministically so caller list order never alters results
    sorted_records = sorted(
        records,
        key=lambda r: (r.effective_food_label or UNSET_LABEL, r.effective_state_label or UNSET_LABEL, r.exp_id),
    )

    by_food: dict[str, list[ExperimentRecord]] = {}
    for rec in sorted_records:
        food_key = rec.effective_food_label or UNSET_LABEL
        by_food.setdefault(food_key, []).append(rec)

    for food_key in sorted(by_food.keys()):
        class_records = by_food[food_key]
        unpinned = [r for r in class_records if r.exp_id not in pinned]
        if not unpinned:
            continue

        # Group by state label, shuffle deterministically within each (food, state) stratum
        by_state: dict[str, list[ExperimentRecord]] = {}
        for rec in unpinned:
            state_key = rec.effective_state_label or UNSET_LABEL
            by_state.setdefault(state_key, []).append(rec)

        state_keys = sorted(by_state.keys())
        rng.shuffle(state_keys)

        ordered_unpinned: list[ExperimentRecord] = []
        for sk in state_keys:
            group = list(by_state[sk])
            rng.shuffle(group)
            ordered_unpinned.extend(group)

        quotas = _compute_class_split_quotas(
            len(ordered_unpinned),
            r_train,
            r_val,
            r_test,
            food_key,
            warnings,
        )
        schedule = _build_interleaved_slot_schedule(quotas)
        for rec, assigned_split in zip(ordered_unpinned, schedule, strict=True):
            exp_to_split[rec.exp_id] = assigned_split

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    class_split_counts: dict[str, dict[str, int]] = {}
    state_split_counts: dict[str, dict[str, int]] = {}

    for rec in sorted(records, key=lambda r: r.exp_id):
        sp = exp_to_split[rec.exp_id]
        splits[sp].append(rec.exp_id)

        food_key = rec.effective_food_label or UNSET_LABEL
        if food_key not in class_split_counts:
            class_split_counts[food_key] = {"train": 0, "val": 0, "test": 0}
        class_split_counts[food_key][sp] += 1

        state_key = rec.effective_state_label or UNSET_LABEL
        if state_key not in state_split_counts:
            state_split_counts[state_key] = {"train": 0, "val": 0, "test": 0}
        state_split_counts[state_key][sp] += 1

    return SplitResult(
        splits=splits,
        exp_to_split=exp_to_split,
        class_split_counts=dict(sorted(class_split_counts.items())),
        state_split_counts=dict(sorted(state_split_counts.items())),
        warnings=warnings,
    )
