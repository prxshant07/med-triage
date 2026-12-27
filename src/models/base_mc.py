# src/models/base_mc.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UncertaintyOutput:
    mean_probs: torch.Tensor          # [B, C]
    predictive_entropy: torch.Tensor  # [B]
    mutual_information: torch.Tensor  # [B] (for multiclass) or variance mean (for multilabel)
    raw_pass_probs: torch.Tensor      # [T, B, C]


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep Dropout active during inference while keeping BatchNorm frozen in eval mode."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            module.train()


class MCDropoutClassifier(nn.Module):
    """Wraps a timm/torchvision backbone with a Dropout head for MC inference."""

    def __init__(
        self,
        backbone: nn.Module,
        in_features: int,
        num_classes: int,
        dropout_p: float = 0.3,
        multi_label: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.multi_label = multi_label
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
        self.register_buffer("temperature", torch.ones(1))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(x)

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        mc_passes: int = 20,
        eps: float = 1e-8,
    ) -> UncertaintyOutput:
        enable_mc_dropout(self)
        temp = self.temperature.clamp(min=1e-3)

        pass_probs = []
        for _ in range(mc_passes):
            logits = self.forward_logits(x) / temp
            if self.multi_label:
                probs = torch.sigmoid(logits)
            else:
                probs = F.softmax(logits, dim=-1)
            pass_probs.append(probs)

        # [T, B, C]
        stacked = torch.stack(pass_probs, dim=0)
        mean_probs = stacked.mean(dim=0)

        if self.multi_label:
            p = mean_probs.clamp(eps, 1.0 - eps)
            entropy_per_label = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
            predictive_entropy = entropy_per_label.mean(dim=-1)
            mutual_information = stacked.var(dim=0).mean(dim=-1)
        else:
            # Total uncertainty: H(E[p])
            predictive_entropy = -(mean_probs.clamp_min(eps) * torch.log(mean_probs.clamp_min(eps))).sum(dim=-1)
            # Aleatoric / data uncertainty: E[H(p)]
            per_pass_entropy = -(stacked.clamp_min(eps) * torch.log(stacked.clamp_min(eps))).sum(dim=-1)
            expected_entropy = per_pass_entropy.mean(dim=0)
            # Epistemic uncertainty (Mutual Information): I(y, w | x) = H(E[p]) - E[H(p)]
            mutual_information = (predictive_entropy - expected_entropy).clamp_min(0.0)

        return UncertaintyOutput(
            mean_probs=mean_probs,
            predictive_entropy=predictive_entropy,
            mutual_information=mutual_information,
            raw_pass_probs=stacked,
        )