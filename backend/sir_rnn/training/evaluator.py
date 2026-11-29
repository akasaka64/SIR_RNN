"""Strictly causal multi-timepoint sequence evaluator for food and state classification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sir_rnn.dataset.preprocessing import (
    DEFAULT_STATE_CLASSES,
    HeatingSequenceDataset,
    collate_heating_sequences,
)
from sir_rnn.dataset.splitter import UNSET_LABEL
from sir_rnn.models.classifier import SIRSequenceClassifier


def format_timepoint_key(cutoff_sec: float | None) -> str:
    """Format an elapsed-seconds cutoff into a canonical key such as '10s', '12.5s', or 'full'."""
    if cutoff_sec is None:
        return "full"
    fval = float(cutoff_sec)
    if fval.is_integer():
        return f"{int(round(fval))}s"
    return f"{fval:g}s"


def _compute_classification_metrics_from_indices(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    *,
    losses: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute confusion matrix, per-class metrics, accuracy, balanced accuracy, and macro-F1."""
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid_pairs = [
        (int(t), int(p))
        for t, p in zip(y_true, y_pred, strict=True)
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes
    ]

    for t_idx, p_idx in valid_pairs:
        cm[t_idx, p_idx] += 1

    per_class: dict[str, dict[str, int | float]] = {}
    recalls_present: list[float] = []
    f1s_active: list[float] = []

    for c_idx, cls_name in enumerate(class_names):
        tp = int(cm[c_idx, c_idx])
        support = int(cm[c_idx, :].sum())
        pred_count = int(cm[:, c_idx].sum())

        precision = float(tp / pred_count) if pred_count > 0 else 0.0
        recall = float(tp / support) if support > 0 else 0.0
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

        per_class[str(cls_name)] = {
            "support": support,
            "correct": tp,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        if support > 0:
            recalls_present.append(recall)
        if support > 0 or pred_count > 0:
            f1s_active.append(f1)

    total_valid = len(valid_pairs)
    if total_valid == 0:
        return {
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "loss": None,
            "per_class": per_class,
            "confusion_matrix": {
                "labels": [str(c) for c in class_names],
                "matrix": cm.astype(int).tolist(),
            },
        }

    total_correct = int(np.trace(cm))
    accuracy = round(float(total_correct / total_valid), 6)
    balanced_accuracy = round(float(np.mean(recalls_present)), 6) if recalls_present else 0.0
    macro_f1 = round(float(np.mean(f1s_active)), 6) if f1s_active else 0.0
    mean_loss = round(float(np.mean(losses)), 6) if losses else None

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "loss": mean_loss,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [str(c) for c in class_names],
            "matrix": cm.astype(int).tolist(),
        },
    }


def evaluate_dataset_at_cutoff(
    model: SIRSequenceClassifier,
    split_dataset: HeatingSequenceDataset,
    *,
    target_classes: Sequence[str],
    cutoff_sec: float | None = None,
    state_classes: Sequence[str] = DEFAULT_STATE_CLASSES,
    exp_state_labels: Mapping[str, str] | None = None,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Causally evaluate `split_dataset` strictly truncated at `elapsed_sec <= cutoff_sec`."""
    resolved_device = torch.device(device)
    target_list = [str(c) for c in target_classes]
    state_list = [str(s) for s in state_classes]
    tp_key = format_timepoint_key(cutoff_sec)
    cutoff_val = float(cutoff_sec) if cutoff_sec is not None else None

    eval_ds = split_dataset.with_cutoff(cutoff_val)
    evaluated_count = len(eval_ds)
    skipped_exp_ids = list(eval_ds.skipped_exp_ids)
    total_experiments = evaluated_count + len(skipped_exp_ids)
    not_started_count = total_experiments - evaluated_count

    if evaluated_count == 0:
        empty_metrics = _compute_classification_metrics_from_indices([], [], target_list)
        empty_metrics["by_state"] = {}
        result: dict[str, Any] = {
            "timepoint_key": tp_key,
            "cutoff_sec": cutoff_val,
            "total_experiments": total_experiments,
            "evaluated_count": 0,
            "not_started_count": not_started_count,
            "skipped_exp_ids": skipped_exp_ids,
            "ongoing_count": 0,
            "ended_before_cutoff_count": 0,
            "metrics": empty_metrics,
            "ongoing_only_metrics": {
                "accuracy": None,
                "macro_f1": None,
                "count": 0,
            },
            "predictions": [],
        }
        if model.config.enable_state_head:
            result["state_head_metrics"] = _compute_classification_metrics_from_indices([], [], state_list)
        return result

    was_training = model.training
    model.eval()

    loader = DataLoader(
        eval_ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=collate_heating_sequences,
    )

    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    sample_losses: list[float] = []

    y_true_ongoing: list[int] = []
    y_pred_ongoing: list[int] = []

    state_true_all: list[int] = []
    state_pred_all: list[int] = []
    state_losses: list[float] = []

    by_state_counts: dict[str, list[int]] = {}  # state_label -> [support, correct]
    predictions: list[dict[str, Any]] = []
    ongoing_count = 0
    ended_before_cutoff_count = 0

    try:
        with torch.no_grad():
            for batch in loader:
                spatial = batch["spatial"].to(resolved_device)
                aux = batch["aux"].to(resolved_device)
                lengths = batch["lengths"].to(resolved_device)
                food_targets = batch["food_targets"].to(resolved_device)
                state_targets = batch["state_targets"].to(resolved_device)
                elapsed_batch = batch["elapsed_sec"]
                exp_ids: list[str] = batch["exp_ids"]
                ended_flags: list[bool] = batch["ended_before_cutoff"]

                outputs = model(spatial, aux, lengths=lengths)
                final_logits = outputs["final_food_logits"]
                probs_batch = torch.softmax(final_logits, dim=-1).detach().cpu().numpy()
                preds_batch = np.argmax(probs_batch, axis=-1)

                valid_food_mask = (food_targets >= 0) & (food_targets < len(target_list))
                per_sample_ce = torch.zeros((len(exp_ids),), dtype=torch.float32, device=resolved_device)
                if bool(torch.any(valid_food_mask)):
                    per_sample_ce[valid_food_mask] = F.cross_entropy(
                        final_logits[valid_food_mask],
                        food_targets[valid_food_mask],
                        reduction="none",
                    )
                per_sample_ce_cpu = per_sample_ce.detach().cpu().numpy()
                food_targets_cpu = food_targets.detach().cpu().numpy()
                state_targets_cpu = state_targets.detach().cpu().numpy()
                lengths_cpu = lengths.detach().cpu().numpy()

                state_probs_batch: np.ndarray | None = None
                state_preds_batch: np.ndarray | None = None
                state_ce_cpu: np.ndarray | None = None
                if model.config.enable_state_head and "final_state_logits" in outputs:
                    final_state_logits = outputs["final_state_logits"]
                    state_probs_batch = torch.softmax(final_state_logits, dim=-1).detach().cpu().numpy()
                    state_preds_batch = np.argmax(state_probs_batch, axis=-1)
                    valid_st_mask = (state_targets >= 0) & (state_targets < len(state_list))
                    st_ce = torch.zeros((len(exp_ids),), dtype=torch.float32, device=resolved_device)
                    if bool(torch.any(valid_st_mask)):
                        st_ce[valid_st_mask] = F.cross_entropy(
                            final_state_logits[valid_st_mask],
                            state_targets[valid_st_mask],
                            reduction="none",
                        )
                    state_ce_cpu = st_ce.detach().cpu().numpy()

                for i, exp_id in enumerate(exp_ids):
                    f_tgt = int(food_targets_cpu[i])
                    s_tgt = int(state_targets_cpu[i])
                    pred_idx = int(preds_batch[i])
                    ended = bool(ended_flags[i])
                    seq_len = int(lengths_cpu[i])
                    last_el = float(elapsed_batch[i, max(0, seq_len - 1)].item())

                    if ended:
                        ended_before_cutoff_count += 1
                    else:
                        ongoing_count += 1

                    # Resolve display state_label for breakdown and per-experiment reporting
                    resolved_state_lbl = ""
                    if exp_state_labels is not None:
                        resolved_state_lbl = str(exp_state_labels.get(exp_id, "") or "")
                    if not resolved_state_lbl:
                        if 0 <= s_tgt < len(state_list):
                            resolved_state_lbl = state_list[s_tgt]
                        else:
                            resolved_state_lbl = UNSET_LABEL

                    true_label_str = target_list[f_tgt] if 0 <= f_tgt < len(target_list) else ""
                    pred_label_str = target_list[pred_idx]
                    is_correct = bool(f_tgt == pred_idx and 0 <= f_tgt < len(target_list))

                    if 0 <= f_tgt < len(target_list):
                        y_true_all.append(f_tgt)
                        y_pred_all.append(pred_idx)
                        sample_losses.append(float(per_sample_ce_cpu[i]))

                        st_bucket = by_state_counts.setdefault(resolved_state_lbl, [0, 0])
                        st_bucket[0] += 1
                        if is_correct:
                            st_bucket[1] += 1

                        if not ended:
                            y_true_ongoing.append(f_tgt)
                            y_pred_ongoing.append(pred_idx)

                    probs_map = {
                        cls_name: round(float(probs_batch[i, c_idx]), 6)
                        for c_idx, cls_name in enumerate(target_list)
                    }
                    pred_item: dict[str, Any] = {
                        "exp_id": exp_id,
                        "true_label": true_label_str,
                        "pred_label": pred_label_str,
                        "correct": is_correct,
                        "confidence": round(float(probs_batch[i, pred_idx]), 6),
                        "probabilities": probs_map,
                        "state_label": resolved_state_lbl,
                        "last_elapsed_sec": round(last_el, 4),
                        "ended_before_cutoff": ended,
                    }

                    if (
                        state_probs_batch is not None
                        and state_preds_batch is not None
                        and state_ce_cpu is not None
                    ):
                        st_pred_idx = int(state_preds_batch[i])
                        pred_item["true_state_label"] = state_list[s_tgt] if 0 <= s_tgt < len(state_list) else ""
                        pred_item["pred_state_label"] = state_list[st_pred_idx]
                        pred_item["state_probabilities"] = {
                            st_name: round(float(state_probs_batch[i, s_idx]), 6)
                            for s_idx, st_name in enumerate(state_list)
                        }
                        if 0 <= s_tgt < len(state_list):
                            state_true_all.append(s_tgt)
                            state_pred_all.append(st_pred_idx)
                            state_losses.append(float(state_ce_cpu[i]))

                    predictions.append(pred_item)
    finally:
        if was_training:
            model.train()

    primary_metrics = _compute_classification_metrics_from_indices(
        y_true_all,
        y_pred_all,
        target_list,
        losses=sample_losses,
    )
    by_state: dict[str, dict[str, int | float]] = {}
    for st_key in sorted(by_state_counts.keys()):
        sup, corr = by_state_counts[st_key]
        by_state[st_key] = {
            "support": int(sup),
            "correct": int(corr),
            "accuracy": round(float(corr / sup), 6) if sup > 0 else 0.0,
        }
    primary_metrics["by_state"] = by_state

    if y_true_ongoing:
        ongoing_full = _compute_classification_metrics_from_indices(
            y_true_ongoing,
            y_pred_ongoing,
            target_list,
        )
        ongoing_only_metrics: dict[str, Any] = {
            "accuracy": ongoing_full["accuracy"],
            "macro_f1": ongoing_full["macro_f1"],
            "count": len(y_true_ongoing),
        }
    else:
        ongoing_only_metrics = {
            "accuracy": None,
            "macro_f1": None,
            "count": 0,
        }

    payload: dict[str, Any] = {
        "timepoint_key": tp_key,
        "cutoff_sec": cutoff_val,
        "total_experiments": total_experiments,
        "evaluated_count": evaluated_count,
        "not_started_count": not_started_count,
        "skipped_exp_ids": skipped_exp_ids,
        "ongoing_count": ongoing_count,
        "ended_before_cutoff_count": ended_before_cutoff_count,
        "metrics": primary_metrics,
        "ongoing_only_metrics": ongoing_only_metrics,
        "predictions": predictions,
    }

    if model.config.enable_state_head:
        payload["state_head_metrics"] = _compute_classification_metrics_from_indices(
            state_true_all,
            state_pred_all,
            state_list,
            losses=state_losses,
        )

    return payload


def evaluate_all_timepoints(
    model: SIRSequenceClassifier,
    split_dataset: HeatingSequenceDataset,
    *,
    target_classes: Sequence[str],
    eval_timepoints_sec: Sequence[float] = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0),
    split_name: str = "test",
    state_classes: Sequence[str] = DEFAULT_STATE_CLASSES,
    exp_state_labels: Mapping[str, str] | None = None,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate a split dataset across all requested elapsed-second cutoffs plus `'full'` (`None`)."""
    ordered_cutoffs: list[float | None] = []
    seen_keys: set[str] = set()
    for raw_t in sorted(float(t) for t in eval_timepoints_sec):
        if raw_t <= 0.0:
            continue
        key = format_timepoint_key(raw_t)
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_cutoffs.append(raw_t)
    ordered_cutoffs.append(None)

    timepoints_dict: dict[str, dict[str, Any]] = {}
    timepoint_keys: list[str] = []

    for cutoff in ordered_cutoffs:
        tp_res = evaluate_dataset_at_cutoff(
            model,
            split_dataset,
            target_classes=target_classes,
            cutoff_sec=cutoff,
            state_classes=state_classes,
            exp_state_labels=exp_state_labels,
            batch_size=batch_size,
            device=device,
        )
        tp_key = str(tp_res["timepoint_key"])
        timepoint_keys.append(tp_key)
        timepoints_dict[tp_key] = tp_res

    return {
        "split": str(split_name),
        "target_classes": [str(c) for c in target_classes],
        "timepoint_keys": timepoint_keys,
        "timepoints": timepoints_dict,
    }
