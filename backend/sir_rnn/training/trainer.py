"""GPU/CPU training loop, masked hybrid causal loss, and self-contained checkpoint bundling."""

from __future__ import annotations

import dataclasses
import datetime as dt
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from sir_rnn.config import AppConfig, get_config, set_global_seed
from sir_rnn.dataset.preprocessing import (
    DEFAULT_STATE_CLASSES,
    PreprocessingConfig,
    build_split_datasets,
    collate_heating_sequences,
)
from sir_rnn.dataset.splitter import VALID_SPLITS
from sir_rnn.dataset.version_store import DatasetVersion
from sir_rnn.models.classifier import ModelConfig, SIRSequenceClassifier
from sir_rnn.storage.catalog_db import CatalogDB
from sir_rnn.training.evaluator import evaluate_all_timepoints, evaluate_dataset_at_cutoff
from sir_rnn.training.tracking import ExperimentTracker

VALID_LOSS_MODES: tuple[str, ...] = ("hybrid", "all_steps", "last_step")
DEFAULT_EVAL_TIMEPOINTS_SEC: tuple[float, ...] = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0)


class TrainingCancelledError(RuntimeError):
    """Raised when an active training run is cancelled via `cancel_event`."""


def resolve_torch_device(device: str = "auto") -> torch.device:
    """Resolve `'auto'`, `'cuda'`, or `'cpu'` to a concrete `torch.device`."""
    cleaned = str(device or "auto").strip().lower()
    if cleaned == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cleaned.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device!r}, but CUDA is not available.")
    return torch.device(cleaned)


def _generate_run_id(runs_dir: Path) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    candidate = f"run_{stamp}_{suffix}"
    while (runs_dir / candidate).exists():
        candidate = f"run_{stamp}_{uuid.uuid4().hex[:6]}"
    return candidate


@dataclass
class TrainingConfig:
    """Hyperparameters and runtime options for sequence classifier training."""

    run_name: str = ""
    dataset_version_id: str = ""
    epochs: int = 40
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_class_weights: bool = True
    loss_mode: str = "hybrid"
    eval_timepoints_sec: list[float] = field(
        default_factory=lambda: list(DEFAULT_EVAL_TIMEPOINTS_SEC)
    )
    seed: int = 42
    device: str = "auto"
    use_clearml: bool = True

    def __post_init__(self) -> None:
        self.run_name = str(self.run_name or "")
        self.dataset_version_id = str(self.dataset_version_id or "")
        self.epochs = int(self.epochs)
        self.batch_size = int(self.batch_size)
        self.learning_rate = float(self.learning_rate)
        self.weight_decay = float(self.weight_decay)
        self.grad_clip_norm = float(self.grad_clip_norm)
        self.use_class_weights = bool(self.use_class_weights)
        self.loss_mode = str(self.loss_mode)
        self.eval_timepoints_sec = [float(t) for t in self.eval_timepoints_sec]
        self.seed = int(self.seed)
        self.device = str(self.device or "auto").strip().lower()
        self.use_clearml = bool(self.use_clearml)

        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.grad_clip_norm < 0.0:
            raise ValueError(f"grad_clip_norm must be >= 0, got {self.grad_clip_norm}")
        if self.loss_mode not in VALID_LOSS_MODES:
            raise ValueError(f"loss_mode must be one of {VALID_LOSS_MODES}, got {self.loss_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "dataset_version_id": self.dataset_version_id,
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "grad_clip_norm": float(self.grad_clip_norm),
            "use_class_weights": bool(self.use_class_weights),
            "loss_mode": self.loss_mode,
            "eval_timepoints_sec": [float(t) for t in self.eval_timepoints_sec],
            "seed": int(self.seed),
            "device": self.device,
            "use_clearml": bool(self.use_clearml),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        raw_tp = data.get("eval_timepoints_sec", list(DEFAULT_EVAL_TIMEPOINTS_SEC))
        return cls(
            run_name=str(data.get("run_name", "")),
            dataset_version_id=str(data.get("dataset_version_id", "")),
            epochs=int(data.get("epochs", 40)),
            batch_size=int(data.get("batch_size", 16)),
            learning_rate=float(data.get("learning_rate", 1e-3)),
            weight_decay=float(data.get("weight_decay", 1e-4)),
            grad_clip_norm=float(data.get("grad_clip_norm", 1.0)),
            use_class_weights=bool(data.get("use_class_weights", True)),
            loss_mode=str(data.get("loss_mode", "hybrid")),
            eval_timepoints_sec=[float(t) for t in raw_tp] if raw_tp is not None else list(DEFAULT_EVAL_TIMEPOINTS_SEC),
            seed=int(data.get("seed", 42)),
            device=str(data.get("device", "auto")),
            use_clearml=bool(data.get("use_clearml", True)),
        )


def compute_balanced_class_weights(
    train_targets: Sequence[int],
    num_classes: int,
) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights strictly from `train` split targets."""
    counts = np.zeros((num_classes,), dtype=np.float64)
    for tgt in train_targets:
        idx = int(tgt)
        if 0 <= idx < num_classes:
            counts[idx] += 1.0

    present_mask = counts > 0.0
    num_present = int(np.sum(present_mask))
    total_valid = float(np.sum(counts))
    if num_present == 0 or total_valid <= 0.0:
        return torch.ones((num_classes,), dtype=torch.float32)

    weights = np.ones((num_classes,), dtype=np.float64)
    weights[present_mask] = total_valid / (float(num_present) * counts[present_mask])
    return torch.tensor(weights, dtype=torch.float32)


def compute_sequence_classification_loss(
    step_logits: torch.Tensor,
    final_logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_mode: str = "hybrid",
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute masked all-step, final-step, or hybrid (0.5 * all_steps + 0.5 * final_step) CE loss."""
    valid_sample_mask = targets >= 0
    if not bool(torch.any(valid_sample_mask)):
        return final_logits.sum() * 0.0

    filtered_step_logits = step_logits[valid_sample_mask]
    filtered_final_logits = final_logits[valid_sample_mask]
    filtered_targets = targets[valid_sample_mask]
    filtered_mask = mask[valid_sample_mask]

    final_ce = F.cross_entropy(filtered_final_logits, filtered_targets, weight=class_weights)
    if loss_mode == "last_step":
        return final_ce

    seq_len = filtered_step_logits.shape[1]
    expanded_targets = filtered_targets.unsqueeze(1).expand(-1, seq_len)
    valid_step_logits = filtered_step_logits[filtered_mask]
    valid_step_targets = expanded_targets[filtered_mask]
    masked_all_steps_ce = F.cross_entropy(valid_step_logits, valid_step_targets, weight=class_weights)

    if loss_mode == "all_steps":
        return masked_all_steps_ce
    if loss_mode == "hybrid":
        return 0.5 * masked_all_steps_ce + 0.5 * final_ce
    raise ValueError(f"Unsupported loss_mode {loss_mode!r}; expected one of {VALID_LOSS_MODES}")


def _resolve_configs_for_dataset(
    dataset_version: DatasetVersion,
    preproc_config: PreprocessingConfig | None,
    model_config: ModelConfig | None,
    training_config: TrainingConfig | None,
    state_classes: list[str],
) -> tuple[PreprocessingConfig, ModelConfig, TrainingConfig]:
    if preproc_config is not None:
        if preproc_config.modality != dataset_version.modality:
            raise ValueError(
                f"preproc_config.modality ({preproc_config.modality!r}) does not match "
                f"dataset_version.modality ({dataset_version.modality!r})"
            )
        resolved_preproc = preproc_config
    else:
        merged_defaults = dict(dataset_version.preprocessing_defaults)
        merged_defaults["modality"] = dataset_version.modality
        merged_defaults.setdefault("sir_scan_mode", dataset_version.sir_scan_mode)
        resolved_preproc = PreprocessingConfig.from_dict(merged_defaults)

    num_food = len(dataset_version.target_classes)
    num_state = len(state_classes)
    if model_config is None:
        resolved_model = ModelConfig(
            modality=resolved_preproc.modality,
            in_channels=resolved_preproc.spatial_channels,
            aux_dim=resolved_preproc.num_aux_features,
            num_food_classes=num_food,
            num_state_classes=num_state,
        )
    else:
        resolved_model = dataclasses.replace(
            model_config,
            modality=resolved_preproc.modality,
            in_channels=resolved_preproc.spatial_channels,
            aux_dim=resolved_preproc.num_aux_features,
            num_food_classes=num_food,
            num_state_classes=num_state,
        )

    base_train = training_config or TrainingConfig()
    resolved_train = dataclasses.replace(
        base_train,
        dataset_version_id=dataset_version.version_id,
    )
    return resolved_preproc, resolved_model, resolved_train


def run_training_experiment(
    *,
    dataset_version: DatasetVersion,
    db: CatalogDB,
    preproc_config: PreprocessingConfig | None = None,
    model_config: ModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    run_id: str | None = None,
    app_config: AppConfig | None = None,
    tracker: ExperimentTracker | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute leak-free causal RNN training, checkpoint bundling, and multi-timepoint evaluation."""
    resolved_app_cfg = (app_config or get_config(ensure_dirs=True)).ensure_dirs()
    state_classes = list(DEFAULT_STATE_CLASSES)

    initial_train_cfg = training_config or TrainingConfig()
    resolved_run_id = tracker.run_id if tracker is not None else (run_id or _generate_run_id(resolved_app_cfg.RUNS_DIR))
    default_run_name = (
        initial_train_cfg.run_name.strip()
        or f"{dataset_version.modality}_{(model_config.rnn_type if model_config else 'gru')}_{resolved_run_id}"
    )

    active_tracker = tracker or ExperimentTracker(
        run_id=resolved_run_id,
        run_name=default_run_name,
        config=resolved_app_cfg,
        use_clearml=initial_train_cfg.use_clearml,
    )

    try:
        resolved_preproc, resolved_model_cfg, resolved_train_cfg = _resolve_configs_for_dataset(
            dataset_version,
            preproc_config,
            model_config,
            initial_train_cfg,
            state_classes,
        )
        if not resolved_train_cfg.run_name.strip():
            resolved_train_cfg = dataclasses.replace(resolved_train_cfg, run_name=active_tracker.run_name)

        set_global_seed(resolved_train_cfg.seed)
        device = resolve_torch_device(resolved_train_cfg.device)

        active_tracker.update_progress(0, resolved_train_cfg.epochs, "Loading and preprocessing dataset splits")
        split_datasets, norm_stats, _ = build_split_datasets(
            dataset_version,
            db,
            preproc_config=resolved_preproc,
            state_classes=state_classes,
            data_root=resolved_app_cfg.DATA_ROOT,
        )

        train_dataset = split_datasets["train"]
        val_dataset = split_datasets["val"]
        test_dataset = split_datasets["test"]
        if len(train_dataset) == 0:
            raise ValueError(f"Training split is empty for dataset version {dataset_version.version_id!r}.")

        split_counts = {sp: len(split_datasets[sp]) for sp in VALID_SPLITS}
        exp_state_labels = {entry.exp_id: entry.state_label for entry in dataset_version.entries}

        active_tracker.log_params(
            {
                "dataset_version_id": dataset_version.version_id,
                "dataset_name": dataset_version.name,
                "modality": resolved_model_cfg.modality,
                "target_classes": list(dataset_version.target_classes),
                "state_classes": state_classes,
                "split_counts": split_counts,
                "preprocessing": resolved_preproc.to_dict(),
                "model": resolved_model_cfg.to_dict(),
                "training": resolved_train_cfg.to_dict(),
                "seed": resolved_train_cfg.seed,
                "resolved_device": str(device),
            }
        )

        train_food_targets = [sample.food_target for sample in train_dataset.samples]
        food_class_weights: torch.Tensor | None = None
        if resolved_train_cfg.use_class_weights:
            food_class_weights = compute_balanced_class_weights(
                train_food_targets,
                num_classes=resolved_model_cfg.num_food_classes,
            ).to(device)

        state_class_weights: torch.Tensor | None = None
        if resolved_model_cfg.enable_state_head and resolved_train_cfg.use_class_weights:
            train_state_targets = [
                sample.state_target for sample in train_dataset.samples if sample.state_target >= 0
            ]
            if train_state_targets:
                state_class_weights = compute_balanced_class_weights(
                    train_state_targets,
                    num_classes=resolved_model_cfg.num_state_classes,
                ).to(device)

        model = SIRSequenceClassifier(resolved_model_cfg).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=resolved_train_cfg.learning_rate,
            weight_decay=resolved_train_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, resolved_train_cfg.epochs),
            eta_min=resolved_train_cfg.learning_rate * 0.01,
        )

        loader_gen = torch.Generator()
        loader_gen.manual_seed(resolved_train_cfg.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=resolved_train_cfg.batch_size,
            shuffle=True,
            generator=loader_gen,
            collate_fn=collate_heating_sequences,
        )

        checkpoint_path: Path = active_tracker.run_dir / "best_model.pt"
        has_val = len(val_dataset) > 0
        best_epoch = 0
        best_val_macro_f1 = float("-inf")
        best_val_loss = float("inf")
        best_val_acc: float | None = None
        best_train_loss = float("inf")

        for epoch in range(1, resolved_train_cfg.epochs + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise TrainingCancelledError(f"Training cancelled before epoch {epoch}")

            epoch_t0 = time.perf_counter()
            active_tracker.update_progress(
                epoch - 1,
                resolved_train_cfg.epochs,
                f"Training epoch {epoch}/{resolved_train_cfg.epochs}",
            )

            model.train()
            running_loss_sum = 0.0
            running_correct = 0
            running_samples = 0

            for batch in train_loader:
                if cancel_event is not None and cancel_event.is_set():
                    raise TrainingCancelledError(f"Training cancelled during epoch {epoch}")

                spatial = batch["spatial"].to(device)
                aux = batch["aux"].to(device)
                lengths = batch["lengths"].to(device)
                mask = batch["mask"].to(device)
                food_targets = batch["food_targets"].to(device)
                state_targets = batch["state_targets"].to(device)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(spatial, aux, lengths=lengths)

                loss = compute_sequence_classification_loss(
                    outputs["step_food_logits"],
                    outputs["final_food_logits"],
                    food_targets,
                    mask,
                    loss_mode=resolved_train_cfg.loss_mode,
                    class_weights=food_class_weights,
                )
                if resolved_model_cfg.enable_state_head and "step_state_logits" in outputs:
                    if bool(torch.any(state_targets >= 0)):
                        st_loss = compute_sequence_classification_loss(
                            outputs["step_state_logits"],
                            outputs["final_state_logits"],
                            state_targets,
                            mask,
                            loss_mode=resolved_train_cfg.loss_mode,
                            class_weights=state_class_weights,
                        )
                        loss = loss + 0.3 * st_loss

                loss.backward()
                if resolved_train_cfg.grad_clip_norm > 0.0:
                    clip_grad_norm_(model.parameters(), max_norm=resolved_train_cfg.grad_clip_norm)
                optimizer.step()

                bsz = int(food_targets.shape[0])
                running_loss_sum += float(loss.detach().item()) * bsz
                preds = torch.argmax(outputs["final_food_logits"].detach(), dim=-1)
                running_correct += int((preds == food_targets).sum().item())
                running_samples += bsz

            train_loss = round(running_loss_sum / max(1, running_samples), 6)
            train_acc = round(running_correct / max(1, running_samples), 6)

            val_loss: float | None = None
            val_acc: float | None = None
            val_macro_f1: float | None = None
            if has_val:
                val_full = evaluate_dataset_at_cutoff(
                    model,
                    val_dataset,
                    target_classes=dataset_version.target_classes,
                    cutoff_sec=None,
                    state_classes=state_classes,
                    exp_state_labels=exp_state_labels,
                    batch_size=resolved_train_cfg.batch_size,
                    device=device,
                )
                val_metrics = val_full["metrics"]
                val_loss = val_metrics["loss"]
                val_acc = val_metrics["accuracy"]
                val_macro_f1 = val_metrics["macro_f1"]

            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            epoch_sec = round(time.perf_counter() - epoch_t0, 4)

            is_new_best = False
            if best_epoch == 0:
                is_new_best = True
            elif has_val and val_macro_f1 is not None and val_loss is not None:
                if val_macro_f1 > best_val_macro_f1 + 1e-12:
                    is_new_best = True
                elif abs(val_macro_f1 - best_val_macro_f1) <= 1e-12 and val_loss < best_val_loss:
                    is_new_best = True
            else:
                if train_loss < best_train_loss:
                    is_new_best = True

            if is_new_best:
                best_epoch = epoch
                best_train_loss = train_loss
                if val_macro_f1 is not None:
                    best_val_macro_f1 = float(val_macro_f1)
                if val_loss is not None:
                    best_val_loss = float(val_loss)
                best_val_acc = float(val_acc) if val_acc is not None else None

                checkpoint_payload: dict[str, Any] = {
                    "run_id": active_tracker.run_id,
                    "run_name": active_tracker.run_name,
                    "dataset_version_id": dataset_version.version_id,
                    "target_classes": list(dataset_version.target_classes),
                    "state_classes": list(state_classes),
                    "model_config": resolved_model_cfg.to_dict(),
                    "preprocessing_config": resolved_preproc.to_dict(),
                    "normalization_stats": norm_stats.to_dict(),
                    "training_config": resolved_train_cfg.to_dict(),
                    "best_epoch": int(best_epoch),
                    "model_state_dict": {
                        key: tensor.detach().cpu().clone()
                        for key, tensor in model.state_dict().items()
                    },
                }
                torch.save(checkpoint_payload, checkpoint_path)

            active_tracker.log_epoch(
                epoch,
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_macro_f1,
                    "lr": current_lr,
                    "epoch_sec": epoch_sec,
                },
                total_epochs=resolved_train_cfg.epochs,
            )

        if cancel_event is not None and cancel_event.is_set():
            raise TrainingCancelledError("Training cancelled before post-training evaluation")

        active_tracker.update_progress(
            resolved_train_cfg.epochs,
            resolved_train_cfg.epochs,
            "Evaluating best checkpoint across causal timepoints",
        )

        # Reload best checkpoint weights strictly before multi-timepoint evaluation
        best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        model.eval()

        val_timepoint_eval = evaluate_all_timepoints(
            model,
            val_dataset,
            target_classes=dataset_version.target_classes,
            eval_timepoints_sec=resolved_train_cfg.eval_timepoints_sec,
            split_name="val",
            state_classes=state_classes,
            exp_state_labels=exp_state_labels,
            batch_size=resolved_train_cfg.batch_size,
            device=device,
        )
        test_timepoint_eval = evaluate_all_timepoints(
            model,
            test_dataset,
            target_classes=dataset_version.target_classes,
            eval_timepoints_sec=resolved_train_cfg.eval_timepoints_sec,
            split_name="test",
            state_classes=state_classes,
            exp_state_labels=exp_state_labels,
            batch_size=resolved_train_cfg.batch_size,
            device=device,
        )

        for tp_key in test_timepoint_eval["timepoint_keys"]:
            tp_entry = test_timepoint_eval["timepoints"][tp_key]
            cm_obj = tp_entry["metrics"]["confusion_matrix"]
            active_tracker.log_confusion_matrix(
                title="test_confusion_matrix",
                series=tp_key,
                matrix=cm_obj["matrix"],
                labels=cm_obj["labels"],
                iteration=int(best_epoch),
            )

        evaluation_payload: dict[str, Any] = {
            "run_id": active_tracker.run_id,
            "run_name": active_tracker.run_name,
            "dataset_version_id": dataset_version.version_id,
            "modality": resolved_model_cfg.modality,
            "target_classes": list(dataset_version.target_classes),
            "state_classes": list(state_classes),
            "best_epoch": int(best_epoch),
            "eval_timepoints_sec": [float(t) for t in resolved_train_cfg.eval_timepoints_sec],
            "splits": {
                "val": val_timepoint_eval,
                "test": test_timepoint_eval,
            },
        }
        active_tracker.log_evaluation(evaluation_payload)
        active_tracker.log_artifact("best_model", checkpoint_path)

        test_full_metrics = test_timepoint_eval["timepoints"]["full"]["metrics"]
        summary: dict[str, Any] = {
            "best_epoch": int(best_epoch),
            "best_train_loss": float(best_train_loss),
            "best_val_macro_f1": round(best_val_macro_f1, 6) if has_val and np.isfinite(best_val_macro_f1) else None,
            "best_val_loss": round(best_val_loss, 6) if has_val and np.isfinite(best_val_loss) else None,
            "best_val_acc": round(best_val_acc, 6) if best_val_acc is not None else None,
            "test_full_accuracy": test_full_metrics["accuracy"],
            "test_full_macro_f1": test_full_metrics["macro_f1"],
            "test_timepoint_accuracy": {
                tp_key: test_timepoint_eval["timepoints"][tp_key]["metrics"]["accuracy"]
                for tp_key in test_timepoint_eval["timepoint_keys"]
            },
            "checkpoint_path": str(checkpoint_path),
        }
        active_tracker.update_progress(
            resolved_train_cfg.epochs,
            resolved_train_cfg.epochs,
            "Completed",
        )
        completed_meta = active_tracker.complete(summary)

        return {
            "run_id": active_tracker.run_id,
            "run_name": active_tracker.run_name,
            "run_dir": str(active_tracker.run_dir),
            "checkpoint_path": str(checkpoint_path),
            "best_epoch": int(best_epoch),
            "summary": summary,
            "evaluation": evaluation_payload,
            "metadata": completed_meta,
        }
    except Exception as exc:
        active_tracker.fail(str(exc))
        raise
