"""Configurable strictly causal spatial encoder + unidirectional RNN sequence classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from sir_rnn.dataset.preprocessing import VALID_MODALITY_VALUES

VALID_SPATIAL_ENCODERS: tuple[str, ...] = ("cnn", "mlp")
VALID_RNN_TYPES: tuple[str, ...] = ("gru", "lstm", "rnn")


def _make_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Create a per-frame GroupNorm (never BatchNorm) so frames never leak across time or batch."""
    for groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return nn.GroupNorm(num_groups=groups, num_channels=num_channels)
    return nn.GroupNorm(num_groups=1, num_channels=num_channels)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for causal frame-local spatial encoder and unidirectional RNN classifier."""

    modality: str = "ir64"
    in_channels: int = 2
    aux_dim: int = 1
    spatial_encoder: str = "cnn"
    spatial_embed_dim: int = 64
    rnn_type: str = "gru"
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    num_food_classes: int = 4
    enable_state_head: bool = False
    num_state_classes: int = 3

    def __post_init__(self) -> None:
        if self.modality not in VALID_MODALITY_VALUES:
            raise ValueError(f"modality must be one of {VALID_MODALITY_VALUES}, got {self.modality!r}")
        if self.spatial_encoder not in VALID_SPATIAL_ENCODERS:
            raise ValueError(
                f"spatial_encoder must be one of {VALID_SPATIAL_ENCODERS}, got {self.spatial_encoder!r}"
            )
        if self.rnn_type not in VALID_RNN_TYPES:
            raise ValueError(f"rnn_type must be one of {VALID_RNN_TYPES}, got {self.rnn_type!r}")
        if int(self.in_channels) < 1:
            raise ValueError(f"in_channels must be >= 1, got {self.in_channels}")
        if int(self.aux_dim) < 0:
            raise ValueError(f"aux_dim must be >= 0, got {self.aux_dim}")
        if int(self.spatial_embed_dim) < 1:
            raise ValueError(f"spatial_embed_dim must be >= 1, got {self.spatial_embed_dim}")
        if int(self.hidden_dim) < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if int(self.num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if int(self.num_food_classes) < 1:
            raise ValueError(f"num_food_classes must be >= 1, got {self.num_food_classes}")
        if int(self.num_state_classes) < 1:
            raise ValueError(f"num_state_classes must be >= 1, got {self.num_state_classes}")

        object.__setattr__(self, "in_channels", int(self.in_channels))
        object.__setattr__(self, "aux_dim", int(self.aux_dim))
        object.__setattr__(self, "spatial_embed_dim", int(self.spatial_embed_dim))
        object.__setattr__(self, "hidden_dim", int(self.hidden_dim))
        object.__setattr__(self, "num_layers", int(self.num_layers))
        object.__setattr__(self, "dropout", float(self.dropout))
        object.__setattr__(self, "num_food_classes", int(self.num_food_classes))
        object.__setattr__(self, "enable_state_head", bool(self.enable_state_head))
        object.__setattr__(self, "num_state_classes", int(self.num_state_classes))

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (8, 8) if self.modality == "ir64" else (32, 32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "in_channels": int(self.in_channels),
            "aux_dim": int(self.aux_dim),
            "spatial_encoder": self.spatial_encoder,
            "spatial_embed_dim": int(self.spatial_embed_dim),
            "rnn_type": self.rnn_type,
            "hidden_dim": int(self.hidden_dim),
            "num_layers": int(self.num_layers),
            "dropout": float(self.dropout),
            "num_food_classes": int(self.num_food_classes),
            "enable_state_head": bool(self.enable_state_head),
            "num_state_classes": int(self.num_state_classes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(
            modality=str(data.get("modality", "ir64")),
            in_channels=int(data.get("in_channels", 2)),
            aux_dim=int(data.get("aux_dim", 1)),
            spatial_encoder=str(data.get("spatial_encoder", "cnn")),
            spatial_embed_dim=int(data.get("spatial_embed_dim", 64)),
            rnn_type=str(data.get("rnn_type", "gru")),
            hidden_dim=int(data.get("hidden_dim", 128)),
            num_layers=int(data.get("num_layers", 2)),
            dropout=float(data.get("dropout", 0.2)),
            num_food_classes=int(data.get("num_food_classes", 4)),
            enable_state_head=bool(data.get("enable_state_head", False)),
            num_state_classes=int(data.get("num_state_classes", 3)),
        )


class _CNNSpatialEncoder(nn.Module):
    """Frame-local CNN spatial encoder using GroupNorm + quadrant AvgPool(2x2) + peak MaxPool(1x1)."""

    def __init__(
        self,
        *,
        modality: str,
        in_channels: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        c1 = 32
        c2 = 64
        if modality == "ir64":
            # 8x8 -> 8x8 -> 8x8
            self.conv_blocks = nn.Sequential(
                nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
                _make_group_norm(c1),
                nn.GELU(),
                nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False),
                _make_group_norm(c2),
                nn.GELU(),
            )
        elif modality == "sr32":
            # 32x32 -> 16x16 -> 8x8 via stride-2 Conv2d downsampling
            self.conv_blocks = nn.Sequential(
                nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
                _make_group_norm(c1),
                nn.GELU(),
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
                _make_group_norm(c2),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unsupported modality for CNN encoder: {modality!r}")

        self.quadrant_avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.peak_max_pool = nn.AdaptiveMaxPool2d((1, 1))
        pooled_dim = c2 * (2 * 2 + 1 * 1)
        self.proj = nn.Sequential(
            nn.Linear(pooled_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (N, C, H, W)
        feat = self.conv_blocks(frames)
        quad = self.quadrant_avg_pool(feat).flatten(start_dim=1)
        peak = self.peak_max_pool(feat).flatten(start_dim=1)
        combined = torch.cat([quad, peak], dim=-1)
        return self.proj(combined)


class _MLPSpatialEncoder(nn.Module):
    """Frame-local MLP spatial encoder using LayerNorm (never BatchNorm)."""

    def __init__(
        self,
        *,
        in_channels: int,
        grid_shape: tuple[int, int],
        embed_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        flat_dim = in_channels * grid_shape[0] * grid_shape[1]
        mid_dim = max(embed_dim * 2, 128)
        self.net = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flat_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class SIRSequenceClassifier(nn.Module):
    """Strictly causal spatial + unidirectional RNN food (and optional state) sequence classifier."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        if config.spatial_encoder == "cnn":
            self.spatial_encoder: nn.Module = _CNNSpatialEncoder(
                modality=config.modality,
                in_channels=config.in_channels,
                embed_dim=config.spatial_embed_dim,
            )
        else:
            self.spatial_encoder = _MLPSpatialEncoder(
                in_channels=config.in_channels,
                grid_shape=config.grid_shape,
                embed_dim=config.spatial_embed_dim,
                dropout=config.dropout,
            )

        rnn_input_dim = config.spatial_embed_dim + config.aux_dim
        rnn_dropout = config.dropout if config.num_layers > 1 else 0.0
        rnn_cls_map: dict[str, type[nn.RNNBase]] = {
            "gru": nn.GRU,
            "lstm": nn.LSTM,
            "rnn": nn.RNN,
        }
        rnn_cls = rnn_cls_map[config.rnn_type]
        self.rnn = rnn_cls(
            input_size=rnn_input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=False,
        )

        self.head_dropout = nn.Dropout(config.dropout)
        self.food_head = nn.Linear(config.hidden_dim, config.num_food_classes)
        self.state_head: nn.Linear | None = (
            nn.Linear(config.hidden_dim, config.num_state_classes)
            if config.enable_state_head
            else None
        )

    def encode_frames(self, spatial: torch.Tensor) -> torch.Tensor:
        """Encode each frame independently without cross-frame or cross-batch dependencies."""
        if spatial.ndim != 5:
            raise ValueError(f"spatial must have shape (B, T, C, H, W), got {tuple(spatial.shape)}")
        bsz, seq_len, channels, height, width = spatial.shape
        expected_h, expected_w = self.config.grid_shape
        if channels != self.config.in_channels:
            raise ValueError(
                f"Expected in_channels={self.config.in_channels}, got {channels} in {tuple(spatial.shape)}"
            )
        if (height, width) != (expected_h, expected_w):
            raise ValueError(
                f"Modality {self.config.modality!r} expects spatial grid {(expected_h, expected_w)}, "
                f"got {(height, width)}"
            )
        flat_frames = spatial.reshape(bsz * seq_len, channels, height, width)
        flat_emb = self.spatial_encoder(flat_frames)
        return flat_emb.reshape(bsz, seq_len, self.config.spatial_embed_dim)

    def forward(
        self,
        spatial: torch.Tensor,
        aux: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run strictly causal forward pass returning step-wise and final valid-step logits."""
        spatial_emb = self.encode_frames(spatial)
        bsz, seq_len, _ = spatial_emb.shape
        if seq_len < 1:
            raise ValueError("Sequence length T must be >= 1")

        if self.config.aux_dim > 0:
            if aux is None:
                raise ValueError(f"Model expects aux tensor with aux_dim={self.config.aux_dim}, got None")
            if aux.ndim != 3 or aux.shape[:2] != (bsz, seq_len) or aux.shape[2] != self.config.aux_dim:
                raise ValueError(
                    f"Expected aux shape {(bsz, seq_len, self.config.aux_dim)}, got {tuple(aux.shape)}"
                )
            rnn_input = torch.cat([spatial_emb, aux], dim=-1)
        else:
            rnn_input = spatial_emb

        if lengths is not None:
            if lengths.ndim != 1 or lengths.shape[0] != bsz:
                raise ValueError(f"Expected lengths shape {(bsz,)}, got {tuple(lengths.shape)}")
            cpu_lengths = lengths.detach().to(device="cpu", dtype=torch.long)
            if bool(torch.any(cpu_lengths < 1)) or int(cpu_lengths.max().item()) > seq_len:
                raise ValueError(
                    f"All lengths must be in [1, {seq_len}], got min={int(cpu_lengths.min().item())}, "
                    f"max={int(cpu_lengths.max().item())}"
                )
            packed = pack_padded_sequence(
                rnn_input,
                cpu_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.rnn(packed)
            rnn_out, _ = pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=seq_len,
            )
            last_indices = (lengths.to(device=spatial.device, dtype=torch.long) - 1).clamp(min=0)
        else:
            rnn_out, _ = self.rnn(rnn_input)
            last_indices = torch.full((bsz,), seq_len - 1, device=spatial.device, dtype=torch.long)

        dropped_hidden = self.head_dropout(rnn_out)
        step_food_logits = self.food_head(dropped_hidden)
        batch_indices = torch.arange(bsz, device=spatial.device)
        final_food_logits = step_food_logits[batch_indices, last_indices]

        outputs: dict[str, torch.Tensor] = {
            "step_food_logits": step_food_logits,
            "final_food_logits": final_food_logits,
        }

        if self.state_head is not None:
            step_state_logits = self.state_head(dropped_hidden)
            final_state_logits = step_state_logits[batch_indices, last_indices]
            outputs["step_state_logits"] = step_state_logits
            outputs["final_state_logits"] = final_state_logits

        return outputs
