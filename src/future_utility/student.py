from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FutureUtilityScorer(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        prior_dim: int = 0,
        scorer_dim: int = 128,
        layer_indices: Sequence[int] = (0,),
        shared_layers: bool = False,
    ) -> None:
        super().__init__()
        self.layer_indices = tuple(layer_indices)
        self.shared_layers = shared_layers
        self.hidden_dim = hidden_dim
        self.prior_dim = prior_dim
        self.scorer_dim = scorer_dim
        input_dim = hidden_dim + prior_dim
        if shared_layers:
            self.shared = _make_layer(input_dim, scorer_dim)
            self.layers = nn.ModuleDict()
        else:
            self.shared = None
            self.layers = nn.ModuleDict(
                {str(layer_idx): _make_layer(input_dim, scorer_dim) for layer_idx in self.layer_indices}
            )

    def forward_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        candidate_indices: torch.Tensor,
        priors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise ValueError(f"hidden_states expected rank 3, got shape {tuple(hidden_states.shape)}")
        if candidate_indices.dim() != 1:
            raise ValueError(
                f"candidate_indices expected rank 1, got shape {tuple(candidate_indices.shape)}"
            )
        candidates = candidate_indices.to(device=hidden_states.device, dtype=torch.long)
        selected = hidden_states.index_select(dim=1, index=candidates).to(torch.float32)
        features = selected if priors is None else torch.cat([selected, priors.to(selected)], dim=-1)
        layer = self.shared if self.shared is not None else self.layers[str(layer_idx)]
        return layer(features).squeeze(-1)

    def save_pretrained(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        config = {
            "hidden_dim": self.hidden_dim,
            "prior_dim": self.prior_dim,
            "scorer_dim": self.scorer_dim,
            "layer_indices": list(self.layer_indices),
            "shared_layers": self.shared_layers,
        }
        (out / "config.json").write_text(json.dumps(config, indent=2))
        torch.save(self.state_dict(), out / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> FutureUtilityScorer:
        root = Path(model_dir)
        raw_config = json.loads((root / "config.json").read_text())
        model = cls(
            hidden_dim=int(raw_config["hidden_dim"]),
            prior_dim=int(raw_config["prior_dim"]),
            scorer_dim=int(raw_config["scorer_dim"]),
            layer_indices=tuple(int(layer_idx) for layer_idx in raw_config["layer_indices"]),
            shared_layers=bool(raw_config["shared_layers"]),
        )
        state = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model


def pairwise_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    margin: float = 0.05,
    top_ratio: float = 0.2,
    bottom_ratio: float = 0.4,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shape mismatch: {tuple(pred.shape)} != {tuple(target.shape)}")
    width = target.size(-1)
    k_top = max(1, int(round(width * top_ratio)))
    k_bottom = max(1, int(round(width * bottom_ratio)))
    top_idx = torch.topk(target, k=k_top, largest=True, dim=-1).indices
    bottom_idx = torch.topk(target, k=k_bottom, largest=False, dim=-1).indices
    top_target = target.gather(dim=-1, index=top_idx).unsqueeze(-1)
    bottom_target = target.gather(dim=-1, index=bottom_idx).unsqueeze(-2)
    top_pred = pred.gather(dim=-1, index=top_idx).unsqueeze(-1)
    bottom_pred = pred.gather(dim=-1, index=bottom_idx).unsqueeze(-2)
    valid = (top_target > bottom_target) & (top_idx.unsqueeze(-1) != bottom_idx.unsqueeze(-2))
    losses = F.relu(margin - (top_pred - bottom_pred)).masked_select(valid)
    if losses.numel() == 0:
        return pred.sum() * 0.0
    return losses.mean()


def distillation_loss(
    pred_scores: torch.Tensor,
    teacher_labels: torch.Tensor,
    *,
    rank_weight: float = 0.1,
) -> torch.Tensor:
    pred_labels = F.softmax(pred_scores, dim=-1)
    kl = F.kl_div(pred_labels.clamp_min(1e-12).log(), teacher_labels, reduction="batchmean")
    mse = F.mse_loss(pred_labels, teacher_labels)
    rank = pairwise_ranking_loss(pred_labels, teacher_labels)
    return kl + mse + (rank_weight * rank)


def _make_layer(input_dim: int, scorer_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, scorer_dim),
        nn.GELU(),
        nn.Linear(scorer_dim, 1),
    )
